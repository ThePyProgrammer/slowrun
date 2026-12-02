"""Source-formula, topology and probability invariants for block survival."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from slowrun import build_gpt, recipes, specs as S
from slowrun.models.checkpoint import load_model, save_model
from slowrun.nn.transformer import DecoderBlock


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def spec(rate=None, **kwargs):
    return S.GPT(
        vocab_size=31,
        width=16,
        depth=3,
        context_length=8,
        block=S.Block(
            attention=S.Attention(heads=4),
            stochastic_depth=S.StochasticDepth(rate) if rate is not None else None
        ),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1),
        **kwargs
    )


class AffineAttention(nn.Module):

    def __init__(self, gain):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(gain, dtype=torch.float64))

    def forward(self, x, anchor, positions, document_ids=None):
        return self.gain * x + 0.3 * anchor


class AffineMLP(nn.Module):

    def __init__(self, gain):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(gain, dtype=torch.float64))

    def forward(self, x):
        return self.gain * x


class OneAttention(nn.Module):

    def forward(self, x, *args):
        return torch.ones_like(x)


class ZeroMLP(nn.Module):

    def forward(self, x):
        return torch.zeros_like(x)


class StochasticDepthTests(unittest.TestCase):

    def test_disabled_zero_initialization_outputs_gradients_and_rng_are_exact(self):
        models = []
        for rate in (None, 0.0, 0.1):
            torch.manual_seed(123)
            models.append(build_gpt(spec(rate)))
            if len(models) == 1:
                initial_rng = torch.get_rng_state().clone()
            else:
                self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))
        baseline, zero, enabled = models
        for other in (zero, enabled):
            self.assertEqual(baseline.state_dict().keys(), other.state_dict().keys())
            for key, value in baseline.state_dict().items():
                self.assertTrue(torch.equal(value, other.state_dict()[key]), key)
        tokens = torch.arange(16).view(2, 8) % 31
        results = []
        for model in (baseline, zero):
            torch.manual_seed(456)
            before = torch.get_rng_state().clone()
            output = model(tokens)
            output.square().sum().backward()
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            results.append(output)

        self.assertTrue(torch.equal(*results))
        for left, right in zip(baseline.parameters(), zero.parameters()):
            self.assertTrue(torch.equal(left.grad, right.grad))
        baseline.eval()
        enabled.eval()
        before = torch.get_rng_state().clone()
        expected = baseline(tokens)
        self.assertTrue(torch.equal(expected, enabled(tokens)))
        self.assertTrue(torch.equal(enabled(tokens), enabled(tokens)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_injected_masks_match_independent_source_formula_and_gradients(self):
        block_spec = replace(spec(0.2).block, residual=S.EmbeddingMix(1.1, 0.2))
        for draw in (0.0, 0.2, 0.9):
            with self.subTest(draw=draw):
                torch.manual_seed(21)
                block = DecoderBlock(
                    16, 8, 3, 2, block_spec,
                    build_gpt(spec()).blocks[0].attention.backend
                ).double()
                reference = copy.deepcopy(block)
                x = torch.randn(2, 4, 16, dtype=torch.float64, requires_grad=True)
                anchor = torch.randn_like(x, requires_grad=True)
                rx = x.detach().clone().requires_grad_()
                ra = anchor.detach().clone().requires_grad_()
                positions = torch.arange(4)
                docs = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0]])
                with patch(
                    'slowrun.nn.transformer.torch.rand', return_value=torch.tensor(draw)
                ) as rng:
                    actual = block(x, anchor, positions, docs)
                rng.assert_called_once_with((), device=x.device)
                # Independent transcription of upstream Block, with external
                # embedding mix explicitly placed before its identity boundary.
                identity = reference.residual(rx, ra)
                updated = identity + reference.attention(
                    reference.attention_norm(identity), ra, positions, docs
                )
                updated = updated + reference.mlp(reference.mlp_norm(updated))
                keep = float(draw >= 0.2)
                expected = identity + keep * (updated - identity)
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
                probe = torch.randn_like(actual)
                (actual * probe).sum().backward()
                (expected * probe).sum().backward()
                for left, right in [
                    (x, rx), (anchor, ra), *zip(block.parameters(), reference.parameters())
                ]:
                    torch.testing.assert_close(left.grad, right.grad, rtol=1e-10, atol=1e-12)
                if not keep:
                    # Parameters originate in FP32 before conversion to FP64;
                    # compare their actual stored values, not decimal literals.
                    torch.testing.assert_close(
                        actual,
                        block.residual.scale.detach() * x
                        + block.residual.anchor_scale.detach() * anchor,
                        rtol=1e-10,
                        atol=1e-12
                    )
                    for parameter in (*block.attention.parameters(), *block.mlp.parameters()):
                        self.assertEqual(parameter.grad.count_nonzero().item(), 0)
                    self.assertGreater(block.residual.scale.grad.abs().item(), 0)
                    self.assertGreater(block.residual.anchor_scale.grad.abs().item(), 0)
                else:
                    torch.testing.assert_close(actual, updated, rtol=1e-10, atol=1e-12)

    def test_unet_recurrence_matches_explicit_pass_oracle_and_detachment(self):
        config = spec(
            0.3, topology=S.Recurrent(body=S.UNet(), passes=3, backprop_passes=1, norm=None)
        )
        config = replace(
            config,
            depth=4,
            block=replace(config.block, norm=None, residual=S.EmbeddingMix(1.1, 0.2))
        )
        model = build_gpt(config).double()
        blocks, execution = model.blocks, model.execution
        modes = []
        for index, block in enumerate(blocks):
            block.attention = AffineAttention(0.1 * (index + 1))
            block.mlp = AffineMLP(0.05 * (index + 1))
            block.register_forward_pre_hook(
                lambda module, args: modes.append(torch.is_grad_enabled())
            )
        parameters = list(blocks.parameters()) + [execution.skip_weights]
        reference_params = [p.detach().clone().requires_grad_() for p in parameters]
        x = torch.tensor([[[0.4, -0.2]]], dtype=torch.float64, requires_grad=True)
        rx = x.detach().clone().requires_grad_()
        draws = [0.0, 0.99, 0.99, 0.99, 0.0, 0.99, 0.0, 0.99, 0.99]
        with patch(
            'slowrun.nn.transformer.torch.rand', side_effect=[torch.tensor(d) for d in draws]
        ) as rng:
            actual = execution(blocks, x, torch.arange(1))

        self.assertEqual(rng.call_count, 9)
        self.assertEqual(modes, [False] * 8 + [True] * 4)
        # Independent scalar arithmetic: skips 0 -> 3 and 1 -> 2, original
        # anchor, two detached passes, and draws only at indices 1, 2, 3.
        z = rx
        for pass_index in range(3):
            with torch.set_grad_enabled(pass_index == 2):
                saved = {}
                for index in range(4):
                    scale, anchor_scale, attn_gain, mlp_gain = reference_params[index * 4:index * 4
                                                                                + 4]
                    if index == 2:
                        z = z + reference_params[-1][1] * saved[1]
                    if index == 3:
                        z = z + reference_params[-1][0] * saved[0]
                    identity = scale * z + anchor_scale * rx
                    a = identity + attn_gain * identity + 0.3 * rx
                    update = a + mlp_gain * a
                    keep = 1.0 if index == 0 else float(
                        draws[pass_index * 3 + index - 1] >= 0.1 * index
                    )
                    z = identity + keep * (update - identity)
                    if index < 2:
                        saved[index] = z
            if pass_index < 2:
                z = z.detach()
        torch.testing.assert_close(actual, z, rtol=1e-10, atol=1e-12)
        actual.sum().backward()
        z.sum().backward()
        for left, right in [(x, rx), *zip(parameters, reference_params)]:
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-10, atol=1e-12)
        # Dropped last-pass block 1 still mixes the anchor and remains in the
        # graph, while attention and MLP parameter gradients are exactly zero.
        self.assertEqual(blocks[1].attention.gain.grad.item(), 0)
        self.assertEqual(blocks[1].mlp.gain.grad.item(), 0)
        self.assertGreater(blocks[1].residual.anchor_scale.grad.abs().item(), 0)

    def test_depth_schedule_and_fixed_seed_mask_statistics(self):
        # Sampling rule fixed in docs/validation/regularization/stochastic_depth/protocol.md.
        for maximum in (0.025, 0.05, 0.1):
            model = build_gpt(spec(maximum))
            for index, block in enumerate(model.blocks):
                block.attention_norm = nn.Identity()
                block.mlp_norm = nn.Identity()
                block.attention = OneAttention()
                block.mlp = ZeroMLP()
                self.assertEqual(block.drop_prob, maximum * index / 2)
                torch.manual_seed(20261129)
                before = torch.get_rng_state().clone()
                x = torch.zeros(2, 2, 2)
                drops = 0
                with torch.no_grad():
                    for _ in range(10000):
                        y = block(x, x, torch.arange(2))
                        self.assertTrue(
                            torch.equal(y, torch.zeros_like(y))
                            or torch.equal(y, torch.ones_like(y))
                        )
                        drops += int(y[0, 0, 0] == 0)
                self.assertLessEqual(abs(drops / 10000 - block.drop_prob), 0.015)
                if index == 0:
                    self.assertEqual(drops, 0)
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
        one = replace(spec(0.1), depth=1)

        self.assertEqual(build_gpt(one).blocks[0].drop_prob, 0)
        mixed = replace(spec(), block=(spec().block, spec(0.2).block, spec(0.1).block))
        self.assertEqual([b.drop_prob for b in build_gpt(mixed).blocks], [0, 0.1, 0.1])

    def test_mask_is_drawn_before_attention_dropout(self):
        config = spec(0.2)
        config = replace(
            config,
            block=replace(config.block, attention=replace(config.block.attention, dropout=0.3))
        )
        block = build_gpt(config).blocks[-1]
        events = []
        block.attention.register_forward_pre_hook(lambda *args: events.append('attention'))

        def draw(*args, **kwargs):
            events.append('mask')
            return torch.tensor(0.9)

        with patch('slowrun.nn.transformer.torch.rand', side_effect=draw):
            block(torch.ones(2, 4, 16), torch.ones(2, 4, 16), torch.arange(4))

        self.assertEqual(events, ['mask', 'attention'])

    def test_validation_codec_checkpoint_descriptions_and_legacy_recipes(self):
        for rate in (-0.1, 1, float('nan'), float('inf'), True, '0.1', None):
            config = replace(
                spec(), block=replace(spec().block, stochastic_depth=S.StochasticDepth(rate))
            )
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                build_gpt(config)
        with self.assertRaises(ValueError):
            build_gpt(replace(spec(), block=replace(spec().block, stochastic_depth=0.1)))
        config = spec(0.05, topology=S.Recurrent(body=S.UNet(), passes=2))
        decoded = S.from_dict(json.loads(json.dumps(config.to_dict())))

        self.assertEqual(config, decoded)
        model = build_gpt(decoded).eval()
        description = model.describe()
        self.assertEqual(
            [layer['stochastic_depth']['drop_rate'] for layer in description['layers']],
            [0, 0.025, 0.05]
        )
        self.assertEqual(
            description['layers'][1]['stochastic_depth']['mask'], 'scalar_per_invocation'
        )
        self.assertFalse(description['layers'][1]['stochastic_depth']['rescale'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_model(path, model)
            restored = load_model(path).eval()
            tokens = torch.arange(8).view(1, 8)
            self.assertEqual(model.spec, restored.spec)
            self.assertTrue(torch.equal(model(tokens), restored(tokens)))
        legacy = spec().to_dict()
        del legacy['block']['stochastic_depth']
        self.assertIsNone(S.from_dict(legacy).block.stochastic_depth)
        # All catalog recipes remain opt-out, including heterogeneous stacks.
        for name in recipes.list_recipes():
            config = recipes.get(name).model_spec()
            layers = config.block if isinstance(config.block, tuple) else (config.block, )
            self.assertTrue(all(layer.stochastic_depth is None for layer in layers))


if __name__ == '__main__':
    unittest.main()
