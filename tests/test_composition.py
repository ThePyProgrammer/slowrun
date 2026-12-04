"""Behavior and source comparisons for the GPT building-block API."""

import ast
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.backends import SDPA
from slowrun.experiment import DataSpec, RuntimeSpec, build_batches
from slowrun.models.parameters import RoleLinear
from slowrun.nn.attention import flash_attn_func
from slowrun.nn.modifiers import shift_keys
from slowrun.training.config import MetaGradientSpec, ObjectiveSpec, ScheduleSpec, TrainingSpec
from slowrun.training.objectives import CrossEntropy, SharedHeadMTP
from slowrun.training.parameter_groups import build_optimizer
from slowrun.training.trainer import Trainer


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def small_spec(**kwargs):
    return S.GPT(
        vocab_size=31,
        width=32,
        depth=4,
        context_length=8,
        block=S.Block(attention=S.Attention(heads=4)),
        **kwargs
    )


def reference_model(directory, spec):
    """Compile only trusted model declarations, never the runner's module scope."""
    source = (Path(__file__).resolve().parents[1] / 'scripts' / directory
              / 'train.py').read_text(encoding='utf-8')
    wanted = {
        'norm', 'has_ve', 'apply_rotary_emb', 'CausalSelfAttention', 'MLP', 'Block',
        'CastedLinearT', 'GPT'
    }
    nodes = [
        node for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    namespace = dict(
        torch=torch,
        nn=nn,
        F=F,
        math=math,
        flash_attn=SimpleNamespace(flash_attn_func=flash_attn_func),
        print0=lambda *args: None,
        TRAIN_BACKPROP_ITERATIONS=1
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(directory), 'exec'), namespace)
    attention = spec.block.attention
    xsa = next((op for op in attention.post_attention if isinstance(op, S.LearnableXSA)), None)
    cfg = SimpleNamespace(
        vocab_size=spec.vocab_size,
        n_embd=spec.width,
        n_layer=spec.depth,
        n_head=attention.heads,
        n_kv_head=attention.kv_heads or attention.heads,
        sequence_len=spec.context_length,
        window_pattern='SSSL',
        dropout=0.0,
        xsa_mode=xsa.layers if xsa else 'off',
        xsa_eps=1e-4,
        num_iterations=spec.topology.passes if isinstance(spec.topology, S.Recurrent) else 1
    )
    return namespace['GPT'](cfg)


def copy_reference(reference, model):
    """Return matching parameter pairs, including the source's transposed head."""
    pairs = [(model.embedding.weight, reference.transformer.wte.weight, False)]
    transposed = reference.lm_head.weight.shape != model.head.weight.shape
    pairs.append((model.head.weight, reference.lm_head.weight, transposed))
    for index, block in enumerate(model.blocks):
        original = reference.transformer.h[index]
        for name in ('c_q', 'c_k', 'c_v', 'c_proj'):
            pairs.append(
                (getattr(block.attention, name).weight, getattr(original.attn, name).weight, False)
            )
        for name in ('c_fc', 'c_gate', 'c_proj'):
            if hasattr(block.mlp, name):
                pairs.append(
                    (getattr(block.mlp, name).weight, getattr(original.mlp, name).weight, False)
                )
        pairs.extend(
            (
                (block.residual.scale, reference.resid_lambdas[index], False),
                (block.residual.anchor_scale, reference.x0_lambdas[index], False)
            )
        )
        value = block.attention.value_residual
        if value is not None:
            pairs.extend(
                (
                    (value.projection.weight, reference.ve_projs[str(index)].weight, False),
                    (value.gate.weight, original.attn.ve_gate.weight, False)
                )
            )
        for operation in block.attention.post_attention:
            if type(operation).__name__ == 'HeadGate':
                pairs.append((operation.gate.weight, original.attn.attn_gate.weight, False))
            else:
                pairs.append((operation.alpha, reference.xsa_alphas[index], False))
    if model.execution.skip_weights is not None:
        for edge, (source, _) in enumerate(model.execution.pairs):
            pairs.append(
                (
                    model.execution.skip_weights[edge],
                    reference.skip_weights[spec_encoder_count(model) - 1 - source], False
                )
            )
    with torch.no_grad():
        for destination, source, transpose in pairs:
            destination.copy_(source.T if transpose else source)
    return pairs


def spec_encoder_count(model):
    return model.spec.depth // 2


class SourceParityTests(unittest.TestCase):

    def test_archived_architectures_match_with_the_same_weights(self):
        names = (
            'tiny_record_01', 'tiny_record_02', 'tiny_record_03', 'tiny_record_04',
            'tiny_record_06', 'tiny_record_11', 'tiny_record_12', 'tiny_record_13',
            'tiny_record_14', 'tiny_record_15', 'tiny_current'
        )
        for name in names:
            with self.subTest(recipe=name):
                recipe = recipes.get(name)
                spec = recipe.model_spec(
                    width=32, depth=4, heads=4, context_length=8, vocab_size=31
                )
                torch.manual_seed(123)
                reference = reference_model(recipe.source['directory'], spec).float().eval()
                with torch.no_grad():
                    for parameter in reference.parameters():
                        parameter.normal_(0, 0.1)
                model = build_gpt(spec).eval()
                copy_reference(reference, model)
                x = torch.randint(31, (2, 8))
                expected, actual = reference(x), model(x)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                # Input embeddings receive gradients through all selected pathways.
                coefficients = torch.randn_like(actual)
                (actual * coefficients).sum().backward()
                (expected * coefficients).sum().backward()
                torch.testing.assert_close(
                    model.embedding.weight.grad,
                    reference.transformer.wte.weight.grad,
                    rtol=5e-4,
                    atol=5e-4
                )
                source_gradient = reference.lm_head.weight.grad
                if source_gradient.shape != model.head.weight.shape:
                    source_gradient = source_gradient.T
                torch.testing.assert_close(
                    model.head.weight.grad, source_gradient, rtol=5e-4, atol=5e-4
                )


class CompositionTests(unittest.TestCase):

    def test_nested_specs_round_trip_and_replace_without_mutating_original(self):
        original = recipes.tiny_current.model_spec(
            width=32, depth=4, heads=4, context_length=8, vocab_size=31
        )
        restored = S.from_dict(json.loads(json.dumps(original.to_dict())))

        self.assertEqual(restored, original)
        variant = replace(original, block=replace(original.block, mlp=S.SquaredReLU()))
        first, second = build_gpt(original), build_gpt(variant)
        self.assertTrue(hasattr(first.blocks[0].mlp, 'c_gate'))
        self.assertFalse(hasattr(second.blocks[0].mlp, 'c_gate'))
        self.assertIsNot(first.blocks[0].mlp.c_fc.weight, first.blocks[1].mlp.c_fc.weight)

    def test_disabled_components_register_no_unused_technique_parameters(self):
        model = build_gpt(small_spec())
        roles = {info.role for info in model.parameter_info()}
        self.assertFalse(roles & {'head_gate', 'xsa', 'skip', 'anchor_scale', 'value_projection'})
        self.assertIsNone(model.execution.skip_weights)

    def test_custom_mlp_factory_and_explicit_per_layer_blocks(self):
        spec = small_spec()
        custom = lambda width: nn.Sequential(nn.Linear(width, width), nn.Tanh())
        spec = replace(
            spec, block=(replace(spec.block, mlp=custom), spec.block, spec.block, spec.block)
        )
        model = build_gpt(spec)
        loss = CrossEntropy()(model, torch.randint(31, (2, 8)), torch.randint(31, (2, 8)))
        loss.backward()
        build_optimizer(model).step()

        self.assertEqual(model.describe()['layers'][0]['mlp'], 'Sequential')
        with self.assertRaises(TypeError):
            spec.to_dict()

    def test_recurrent_topology_shares_parameters_but_not_activation_state(self):
        plain = build_gpt(small_spec(topology=S.UNet()))
        recurrent = build_gpt(
            small_spec(topology=S.Recurrent(S.UNet(), passes=3, backprop_passes=1))
        )

        self.assertEqual(
            sum(p.numel() for p in plain.parameters()),
            sum(p.numel() for p in recurrent.parameters())
        )
        x = torch.randint(31, (2, 8))
        recurrent.eval()
        first, second = recurrent(x), recurrent(x)
        torch.testing.assert_close(first, second)
        recurrent.train()
        recurrent(x, passes=2).mean().backward()
        self.assertTrue(
            all(p.grad is None or torch.isfinite(p.grad).all() for p in recurrent.parameters())
        )

    def test_odd_depth_unet_has_explicit_symmetric_skips(self):
        spec = replace(small_spec(topology=S.UNet()), depth=5)
        model = build_gpt(spec)
        self.assertEqual(model.execution.pairs, ((0, 4), (1, 3)))
        self.assertEqual(model(torch.ones(1, 8, dtype=torch.long)).shape, (1, 8, 31))

    def test_invalid_components_fail_before_model_allocation(self):
        base = small_spec()
        bad = (
            replace(base, width=31), replace(base, topology=S.UNet(((3, 1), ))),
            replace(
                base,
                block=replace(base.block, attention=replace(base.block.attention, kv_heads=3))
            ),
            replace(
                base,
                block=replace(
                    base.block, attention=replace(base.block.attention, position=S.RoPE(0.3))
                )
            )
        )
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                build_gpt(spec)

    def test_tied_embedding_is_assigned_once(self):
        model = build_gpt(small_spec(tie_embeddings=True))
        self.assertIs(model.embedding.weight, model.head.weight)
        optimizer = build_optimizer(model)
        parameters = [p for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        info = next(
            info for info in model.parameter_info() if info.parameter is model.embedding.weight
        )
        self.assertEqual(info.role, 'tied_embedding')
        self.assertEqual(len(info.aliases), 2)

    def test_xsa_zero_values_have_finite_gradients(self):
        from slowrun.nn.modifiers import LearnableXSA
        operation = LearnableXSA(4, S.LearnableXSA())
        v = torch.zeros(1, 2, 4, 8, requires_grad=True)
        operation(torch.ones_like(v), v, torch.ones(1, 2, 32)).sum().backward()

        self.assertTrue(torch.isfinite(v.grad).all())


class ObjectiveAndMetadataTests(unittest.TestCase):

    def test_shared_head_mtp_matches_explicit_offset_losses(self):
        model = build_gpt(small_spec())
        x, y = torch.randint(31, (2, 8)), torch.randint(31, (2, 8))
        scores = model.head(model.forward_features(x), padded=True).flatten(0, 1)
        expected = (
            F.cross_entropy(scores, y.flatten(), reduction='sum')
            + 0.5 * F.cross_entropy(scores[:-1], y.flatten()[1:], reduction='sum')
        ) / y.numel()
        actual = SharedHeadMTP((1, 0.5))(model, x, y)

        torch.testing.assert_close(actual, expected)

    def test_document_mtp_does_not_cross_rows_or_document_boundaries(self):
        model = build_gpt(small_spec())
        x = torch.randint(31, (2, 8))
        ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [2] * 8])
        objective = SharedHeadMTP((0, 1), alignment='document')
        losses = objective.token_losses(model, x, x, document_ids=ids)

        self.assertEqual(losses[0, 3].item(), 0)
        self.assertEqual(losses[0, 7].item(), 0)
        self.assertEqual(losses[1, 7].item(), 0)

    def test_document_attention_cannot_read_previous_document(self):
        torch.manual_seed(1)
        spec = recipes.tiny_current.model_spec(
            width=32, depth=4, heads=4, context_length=8, vocab_size=31
        )
        model = build_gpt(spec).eval()
        with torch.no_grad():
            for block in model.blocks:
                block.attention.c_proj.weight.normal_(std=0.1)
                block.mlp.c_proj.weight.normal_(std=0.1)
        x = torch.randint(31, (1, 8))
        changed = x.clone()
        changed[:, :4] = (changed[:, :4] + 1) % 31
        ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

        torch.testing.assert_close(
            model(x, document_ids=ids)[:, 4:],
            model(changed, document_ids=ids)[:, 4:]
        )

    def test_key_shift_resets_at_boundaries(self):
        k = torch.arange(8.).view(1, 4, 1, 2)
        ids = torch.tensor([[0, 0, 1, 1]])
        shifted = shift_keys(k, 1, ids)
        self.assertEqual(shifted[0, :, 0, 1].tolist(), [1, 1, 5, 5])

    def test_all_collected_recipes_build_independent_components(self):
        self.assertEqual(len(recipes.list_recipes()), 19)
        for name in recipes.list_recipes():
            recipe = recipes.get(name)
            spec = recipe.model_spec(width=32, depth=2, heads=4, context_length=8, vocab_size=31)
            model = build_gpt(spec)
            self.assertEqual(model(torch.zeros(1, 8, dtype=torch.long)).shape, (1, 8, 31))
            recipe.training_spec().validate()

    def test_document_batches_carry_masks_and_train_with_metadata(self):
        spec = small_spec()
        data = dict(tokens=torch.arange(72) % 31, doc_starts=torch.tensor([0, 19, 43]))
        batches = build_batches(data, spec, DataSpec(batch_size=2, document_attention=True))
        batch = next(batches.batches())

        self.assertIn('document_ids', batch)
        model = build_gpt(spec)
        training = TrainingSpec(epochs=1, meta=MetaGradientSpec(every=1))
        entry = Trainer(model, training).step([batch])
        self.assertTrue(entry['meta_applied'])
        self.assertTrue(math.isfinite(entry['loss']))

    def test_fit_runs_schedules_ema_and_checkpoint_average(self):
        model = build_gpt(small_spec(topology=S.Recurrent(S.UNet())))
        batches = [(torch.randint(31, (2, 8)), torch.randint(31, (2, 8))) for _ in range(2)]
        training = TrainingSpec(
            epochs=2,
            ema_every=1,
            objective=ObjectiveSpec(kind='mtp'),
            schedule=ScheduleSpec(swa_last_epochs=2),
            meta=MetaGradientSpec(every=1)
        )
        trainer = Trainer(model, training)
        result = trainer.fit(batches)

        self.assertEqual(result.steps, 4)
        self.assertEqual(result.history[0]['passes'], 1)
        self.assertEqual(result.history[-1]['passes'], 2)
        self.assertEqual(set(trainer.parameter_averages()), {'ema', 'recency_average'})


if __name__ == '__main__':
    unittest.main()
