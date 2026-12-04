"""Independent activation-mixing references for the lightweight IHA port."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt, recipes, specs as S
from slowrun.models.checkpoint import load_model, save_model
from slowrun.nn.head_mixing import HeadMixing
from slowrun.nn.modifiers import shift_keys
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.training import Trainer
from slowrun.training.adapters import lora_adapters
from slowrun.training.config import OptimizerSpec, TrainingSpec
from slowrun.training.parameter_groups import build_optimizer

REPOSITORY = Path(__file__).resolve().parents[1]


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def spec(*, enabled=True, kv_heads=4, mix_values=True, topology=None):
    return S.GPT(
        vocab_size=31,
        width=32,
        depth=2,
        context_length=8,
        block=S.Block(
            attention=S.Attention(
                heads=4,
                kv_heads=kv_heads,
                head_mixing=S.HeadMixing(mix_values=mix_values) if enabled else None
            )
        ),
        topology=topology or S.Sequential(),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def explicit_mix(values, mix, heads):
    """Independent reference: sum already-projected activations, never weights."""
    # [..., heads * head_width] -> [..., input_head, head_width]; mix[output_head, input_head].
    values = values.reshape(*values.shape[:-1], heads, -1)
    return torch.stack(
        [sum(mix[i, j] * values[..., j, :] for j in range(heads)) for i in range(heads)], dim=-2
    ).flatten(-2)


def explicit_attention(attention, x, anchor, positions, documents):
    # x/anchor: [batch, time, width]; Q has query heads while K/V retain kv_heads.
    b, t, _ = x.shape
    mixing = attention.head_mixing
    q = explicit_mix(attention.c_q(x), mixing.q_mix,
                     attention.heads).view(b, t, attention.heads, attention.head_dim)
    k = explicit_mix(attention.c_k(x), mixing.k_mix,
                     attention.kv_heads).view(b, t, attention.kv_heads, attention.head_dim)
    v = attention.c_v(x)
    if mixing.v_mix is not None:
        v = explicit_mix(v, mixing.v_mix, attention.kv_heads)
    v = v.view(b, t, attention.kv_heads, attention.head_dim)
    if attention.value_residual is not None:
        v = attention.value_residual(v, x, anchor)
    if attention.position is not None:
        q, k = attention.position(q, k, positions)
    q, k = attention.q_norm(q), attention.k_norm(k)
    if attention.key_shift is not None:
        k = shift_keys(k, attention.key_shift, documents)
    y = attention.backend(q, k, v, window_size=(-1, -1), document_ids=documents)
    for operation in attention.post_attention:
        y = operation(y, v, x)
    return attention.dropout(attention.c_proj(y.reshape(b, t, -1)))


class HeadMixingTests(unittest.TestCase):

    def test_disabled_has_no_extra_parameters_or_state_and_old_specs_load(self):
        model = build_gpt(spec(enabled=False))
        self.assertFalse(any('head_mixing' in name for name in model.state_dict()))
        self.assertFalse(any(info.role == 'head_mix' for info in model.parameter_info()))
        self.assertIsNone(model.describe()['layers'][0]['head_mixing'])
        payload = model.spec.to_dict()
        del payload['block']['attention']['head_mixing']
        restored = build_gpt(S.from_dict(payload))
        self.assertEqual(set(restored.state_dict()), set(model.state_dict()))

    def test_identity_preserves_initialization_rng_logits_and_projection_gradients(self):
        for kv_heads in (4, 2, 1):
            with self.subTest(kv_heads=kv_heads):
                torch.manual_seed(17)
                baseline = build_gpt(spec(enabled=False, kv_heads=kv_heads)).eval()
                baseline_rng = torch.random.get_rng_state()
                torch.manual_seed(17)
                mixed = build_gpt(spec(kv_heads=kv_heads)).eval()
                self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
                for name, p in baseline.named_parameters():
                    torch.testing.assert_close(
                        dict(mixed.named_parameters())[name], p, rtol=0, atol=0
                    )
                x = torch.randint(31, (2, 8))
                expected, actual = baseline(x), mixed(x)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                weights = torch.randn_like(actual)
                (expected * weights).sum().backward()
                (actual * weights).sum().backward()
                for name, p in baseline.named_parameters():
                    if p.grad is not None:
                        torch.testing.assert_close(
                            dict(mixed.named_parameters())[name].grad, p.grad, rtol=1e-5, atol=1e-6
                        )
                self.assertGreater(
                    float(mixed.blocks[0].attention.head_mixing.q_mix.grad.norm()), 0
                )

    def test_nonidentity_projection_outputs_and_all_gradients_match_activation_reference(self):
        for kv_heads in (4, 2, 1):
            for mix_values in (True, False):
                with self.subTest(kv_heads=kv_heads, mix_values=mix_values):
                    torch.manual_seed(21)
                    model = build_gpt(spec(kv_heads=kv_heads, mix_values=mix_values))
                    a = model.blocks[0].attention
                    reference = copy.deepcopy(a)
                    for module in (a, reference):
                        with torch.no_grad():
                            for p in module.head_mixing.parameters():
                                p.copy_(
                                    torch.eye(p.size(0))
                                    + 0.1 * torch.arange(p.numel()).reshape_as(p) / p.numel()
                                )
                    x = torch.randn(2, 7, 32, requires_grad=True)
                    z = x.detach().clone().requires_grad_()
                    actual = a.head_mixing(x, a.c_q, a.c_k, a.c_v)
                    expected = (
                        explicit_mix(reference.c_q(z), reference.head_mixing.q_mix, 4),
                        explicit_mix(reference.c_k(z), reference.head_mixing.k_mix, kv_heads),
                        explicit_mix(reference.c_v(z), reference.head_mixing.v_mix, kv_heads)
                        if mix_values else reference.c_v(z)
                    )
                    coefficients = [torch.randn_like(y) for y in actual]
                    # Mean scalar probes have the same scale convention as the
                    # training loss; do not amplify FP32 reduction-order noise.
                    sum((y * c).mean() for y, c in zip(actual, coefficients)).backward()
                    sum((y * c).mean() for y, c in zip(expected, coefficients)).backward()
                    for actual_y, expected_y in zip(actual, expected):
                        torch.testing.assert_close(actual_y, expected_y, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(x.grad, z.grad, rtol=1e-5, atol=1e-6)
                    for name, p in a.named_parameters():
                        if p.grad is not None:
                            torch.testing.assert_close(
                                p.grad,
                                dict(reference.named_parameters())[name].grad,
                                rtol=1e-5,
                                atol=1e-6
                            )

    def test_double_precision_unnormalized_gradient_probe_confirms_projection_algebra(self):
        torch.manual_seed(29)
        a = build_gpt(spec(kv_heads=2)).blocks[0].attention.double()
        with torch.no_grad():
            for p in a.head_mixing.parameters():
                p.add_(0.1 * torch.randn_like(p))
        reference = copy.deepcopy(a)
        x = torch.randn(2, 7, 32, dtype=torch.float64, requires_grad=True)
        z = x.detach().clone().requires_grad_()
        actual = a.head_mixing(x, a.c_q, a.c_k, a.c_v)
        expected = (
            explicit_mix(reference.c_q(z), reference.head_mixing.q_mix,
                         4), explicit_mix(reference.c_k(z), reference.head_mixing.k_mix, 2),
            explicit_mix(reference.c_v(z), reference.head_mixing.v_mix, 2)
        )
        coefficients = [torch.randn_like(y) for y in actual]
        sum((y * c).sum() for y, c in zip(actual, coefficients)).backward()
        sum((y * c).sum() for y, c in zip(expected, coefficients)).backward()

        torch.testing.assert_close(x.grad, z.grad, rtol=1e-10, atol=1e-12)
        for name, p in a.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(
                    p.grad, dict(reference.named_parameters())[name].grad, rtol=1e-10, atol=1e-12
                )

    def test_full_attention_order_with_value_residual_rope_norm_shift_xsa_gates_and_documents(self):
        base = spec(kv_heads=2)
        attention = replace(
            base.block.attention,
            qk_norm=S.RMSNorm(),
            value_residual=S.ValueResidual(channels=4, layers='all'),
            key_shift=S.KeyShift(start_fraction=0.5, layers='all'),
            post_attention=(S.LearnableXSA(initial=0.1), S.HeadGate(channels=4))
        )
        a = build_gpt(replace(base, block=replace(base.block,
                                                  attention=attention))).blocks[0].attention.eval()
        with torch.no_grad():
            for p in a.head_mixing.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        reference = copy.deepcopy(a)
        x = torch.randn(2, 8, 32, requires_grad=True)
        z = x.detach().clone().requires_grad_()
        anchor = torch.randn_like(x)
        positions = torch.arange(8)
        docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]).expand(2, -1)
        actual = a(x, anchor, positions, docs)
        expected = explicit_attention(reference, z, anchor, positions, docs)

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        weights = torch.randn_like(actual)
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        torch.testing.assert_close(x.grad, z.grad, rtol=1e-5, atol=1e-6)
        for name, p in a.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(
                    p.grad, dict(reference.named_parameters())[name].grad, rtol=1e-5, atol=1e-6
                )

    def test_optimizer_role_is_unique_adamw_zero_decay_and_has_source_lr_policy(self):
        model = build_gpt(spec(kv_heads=2))
        config = OptimizerSpec(lr_multiplier=0.25, head_mix_lr=0.03, weight_decay=0.8)
        optimizer = build_optimizer(model, config)
        mixes = {id(info.parameter) for info in model.parameter_info() if info.role == 'head_mix'}
        group = next(g for g in optimizer.param_groups if g.get('role') == 'head_mix')

        self.assertEqual({id(p) for p in group['params']}, mixes)
        self.assertEqual(group['kind'], 'adamw')
        self.assertEqual(group['lr'], 0.03)
        self.assertEqual(group['weight_decay'], 0)
        self.assertEqual(group['betas'], (0.8, 0.95))
        seen = [id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(seen), len(set(seen)))
        # Zero gradients with nonzero global decay must not decay any mix entry.
        original = [p.detach().clone() for p in group['params']]
        for p in group['params']:
            p.grad = torch.zeros_like(p)
        optimizer.step()
        for p, old in zip(group['params'], original):
            torch.testing.assert_close(p, old, rtol=0, atol=0)
        trainer = Trainer(model, TrainingSpec(optimizer=config))
        tokens = torch.randint(31, (2, 9))
        trainer.step([(tokens[:, :-1], tokens[:, 1:])], step=1, total_steps=4)
        group = next(g for g in trainer.optimizer.param_groups if g.get('role') == 'head_mix')
        self.assertEqual(group['weight_decay'], 0)
        for value in (-0.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                build_optimizer(model, replace(config, head_mix_lr=value))

    def test_spec_checkpoint_initialization_and_description_round_trip(self):
        original = spec(kv_heads=2, mix_values=False, topology=S.Recurrent(S.UNet(), passes=2))
        self.assertEqual(S.from_dict(json.loads(json.dumps(original.to_dict()))), original)
        model = build_gpt(original).eval()
        self.assertIsNone(model.blocks[0].attention.head_mixing.v_mix)
        self.assertFalse(any(name.endswith('v_mix') for name in model.state_dict()))
        with torch.no_grad():
            model.blocks[0].attention.head_mixing.q_mix.fill_(0.5)
        model.reset_parameters()
        for block in model.blocks:
            for p in block.attention.head_mixing.parameters():
                torch.testing.assert_close(p, torch.eye(p.size(0)), rtol=0, atol=0)
        tokens = torch.randint(31, (1, 8))
        expected = model(tokens)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'iha.pt'
            save_model(path, model)
            loaded = load_model(path).eval()
            torch.testing.assert_close(loaded(tokens), expected, rtol=0, atol=0)
            self.assertEqual(loaded.describe()['layers'][0]['head_mixing'], dict(mix_values=False))
        for name in ('tiny_baseline', 'tiny_current'):
            frozen = recipes.get(name).model_spec()
            self.assertIsNone(frozen.block.attention.head_mixing)

    def test_invalid_specs_fail_before_allocation_and_adapters_are_not_silently_ignored(self):
        for value in (True, S.HeadMixing(mix_values='yes')):
            with patch('slowrun.models.builder.GPT') as allocate:
                with self.assertRaises(ValueError):
                    build_gpt(
                        replace(spec(), block=S.Block(attention=S.Attention(head_mixing=value)))
                    )
                allocate.assert_not_called()
        model = build_gpt(spec()).eval()
        originals = list(model.parameters())
        with lora_adapters(model):
            with self.assertRaisesRegex(ValueError, 'without adapters or hooks'):
                model(torch.ones(1, 8, dtype=torch.long))

        self.assertEqual([id(p) for p in model.parameters()], [id(p) for p in originals])
        # Hooked projection calls are rejected rather than quietly bypassed.
        handle = model.blocks[0].attention.c_q.register_forward_hook(lambda m, a, y: y)
        try:
            with self.assertRaisesRegex(ValueError, 'without adapters or hooks'):
                model(torch.ones(1, 8, dtype=torch.long))
        finally:
            handle.remove()

    def test_frozen_text_diagnostic_learns_with_mixing_enabled(self):
        baseline, datasets, byte_counts = diagnostic_protocol(REPOSITORY)
        payload = baseline.to_dict()
        architecture = S.from_dict(payload['model'])
        architecture = replace(
            architecture,
            block=replace(
                architecture.block,
                attention=replace(architecture.block.attention, head_mixing=S.HeadMixing())
            )
        )
        payload['model'] = architecture.to_dict()
        protocol = StudyProtocol.from_dict(payload)
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / 'protocol.json')
            result = run_study(
                path, datasets, byte_counts, Path(temporary) / 'run', repository=REPOSITORY
            )
            self.assertEqual(result['status'], 'complete')
            self.assertLess(
                result['final_training_ce']['val_loss'], result['initial_training_ce']['val_loss']
            )
            trained = load_model(Path(temporary) / 'run/live.pt')
            self.assertGreater(
                float(
                    (trained.blocks[0].attention.head_mixing.q_mix.detach() - torch.eye(4)).norm()
                ), 0
            )


if __name__ == '__main__':
    unittest.main()
