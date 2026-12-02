"""Independent masked update algebra, topology/ownership and persistence invariants."""

import copy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from slowrun import build_gpt, specs as S
from slowrun.experiment import RuntimeSpec
from slowrun.models.checkpoint import save_model, load_model
from slowrun.models.parameters import RoleLinear
from slowrun.models.sparsity import install_fixed_masks, masked_parameters, sparsity_report, validate_fixed_masks
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.allocation import AllocationCell, parameter_count
from slowrun.training import (
    Trainer, TrainingSpec, ObjectiveSpec, SharpnessSpec, MetaGradientSpec, TeacherArtifact
)
from slowrun.training.averaging import load_parameters
from slowrun.training.optim import MuonAdamW, POLAR_COEFFS
from test_distillation import fixture, student_spec


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def sparse_spec(rate=0.5, **kwargs):
    return replace(student_spec(), sparsity=S.FixedSparsity(rate=rate), **kwargs)


def muon_reference(weight, gradient, momentum, variance, mask, *, beta, lr, wd, equilibrate):
    """Independent NumPy dense polynomial algebra and masked energy normalization."""
    # Physical tensors are [rows, cols]; variance keeps [rows, 1] or [1, cols].
    w = weight.copy()
    w[~mask] = 0
    g = gradient.copy()
    g[~mask] = 0
    old = momentum.copy()
    old[~mask] = 0
    m = beta * old + (1 - beta) * g
    n = (1 - beta) * g + beta * m
    if equilibrate:
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
    x = n / (1.02 * np.linalg.norm(n) + 1e-6)
    for a, b, c in POLAR_COEFFS:
        if x.shape[0] > x.shape[1]:
            gram = x.T @ x
            x = a * x + b * (x @ gram) + c * (x @ gram @ gram)
        else:
            gram = x @ x.T
            x = a * x + b * (gram @ x) + c * (gram @ gram @ x)

    # Mask again after dense polar mixing, then preserve the masked Frobenius norm.
    x[~mask] = 0
    axis = -1 if x.shape[0] >= x.shape[1] else -2
    stat = np.mean(x * x, axis=axis, keepdims=True)
    v = 0.95 * variance + 0.05 * stat
    scale = 1 / np.sqrt(np.maximum(v, 1e-10))
    direction = x * scale * np.linalg.norm(x) / max(np.linalg.norm(x * scale), 1e-10)
    rate = lr * np.sqrt(max(1, w.shape[0] / w.shape[1]))
    cautious = direction * w >= 0
    result = w - rate * direction - rate * wd * w * cautious
    result[~mask] = 0
    return result, m, v


class FixedSparsityTests(unittest.TestCase):

    def test_fused_head_mixing_masks_before_fusion_and_matches_activation_gradients(self):
        from test_head_mixing import explicit_mix
        for mix_values in (True, False):
            spec = sparse_spec(
                block=S.Block(
                    attention=S.
                    Attention(heads=4, kv_heads=2, head_mixing=S.HeadMixing(mix_values=mix_values))
                )
            )
            torch.manual_seed(80)
            model = build_gpt(spec)
            a = model.blocks[0].attention
            with torch.no_grad():
                for p in a.head_mixing.parameters():
                    p.add_(0.15 * torch.randn_like(p))
            reference = copy.deepcopy(a)
            x = torch.randn(2, 4, spec.width, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            actual = a.head_mixing(x, a.c_q, a.c_k, a.c_v)
            mixing = reference.head_mixing
            expected = (
                explicit_mix(reference.c_q(y), mixing.q_mix,
                             4), explicit_mix(reference.c_k(y), mixing.k_mix, 2),
                explicit_mix(reference.c_v(y), mixing.v_mix, 2) if mix_values else reference.c_v(y)
            )
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            weights = [torch.randn_like(z) for z in actual]
            sum((z * w).sum() for z, w in zip(actual, weights)).backward()
            sum((z * w).sum() for z, w in zip(expected, weights)).backward()
            torch.testing.assert_close(x.grad, y.grad, rtol=1e-5, atol=1e-6)
            other = dict(reference.named_parameters())
            for name, p in a.named_parameters():
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, other[name].grad, rtol=1e-5, atol=1e-6)
            for p, mask in masked_parameters(model).items():
                if p.grad is not None:
                    self.assertFalse(bool(torch.any(p.grad[~mask])))

    def assert_tree_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_fixed_counts_init_reproducibility_and_isolated_rng(self):
        torch.manual_seed(42)
        dense = build_gpt(student_spec())
        after = torch.get_rng_state().clone()
        torch.manual_seed(42)
        sparse = build_gpt(sparse_spec())

        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        report = sparsity_report(sparse)
        self.assertEqual(report['total_parameters'], sum(p.numel() for p in dense.parameters()))
        self.assertEqual(
            report['structural_active_parameters'],
            report['total_parameters'] - report['inactive_parameters']
        )
        for (name, p), (other, q) in zip(dense.named_parameters(), sparse.named_parameters()):
            self.assertEqual(name, other)
            mask = masked_parameters(sparse).get(q)
            if mask is None:
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            else:
                self.assertEqual(int((~mask).sum()), p.numel() // 2)
                torch.testing.assert_close(p[mask], q[mask], rtol=0, atol=0)
                self.assertEqual(int(torch.count_nonzero(q[~mask])), 0)
        same = build_gpt(sparse_spec())
        self.assertEqual(report['masks'], sparsity_report(same)['masks'])
        different = build_gpt(replace(sparse_spec(), sparsity=S.FixedSparsity(seed=1730)))
        self.assertNotEqual(report['masks'], sparsity_report(different)['masks'])

    def test_masked_linear_forward_input_weight_and_bias_gradients_match_scalar_reference(self):
        model = nn.Sequential(RoleLinear(3, 2, bias=True))
        install_fixed_masks(model, S.FixedSparsity(rate=0.5))
        layer = model[0]
        w = layer.weight.detach().clone().requires_grad_()
        bias = layer.bias.detach().clone().requires_grad_()
        x = torch.tensor([[0.3, -0.2, 0.7], [-0.1, 0.8, -0.5]], requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected = torch.stack(
            [
                torch.stack(
                    [
                        bias[i]
                        + sum(w[i, j] * row[j] for j in range(3) if bool(layer.weight_mask[i, j]))
                        for i in range(2)
                    ]
                ) for row in y
            ]
        )
        actual = model(x)

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(layer.weight.grad, w.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(layer.bias.grad, bias.grad, rtol=1e-5, atol=1e-6)
        self.assertEqual(int(torch.count_nonzero(layer.weight.grad[~layer.weight_mask])), 0)

    def test_masked_muon_updates_momentum_variance_cautious_decay_and_errors_match_numpy(self):
        for shape in ((3, 2), (2, 3)):
            for equilibrate in (False, True):
                rng = np.random.default_rng(31)
                w = rng.normal(0, 0.2, shape)
                g = rng.normal(0, 0.3, shape)
                m = rng.normal(0, 0.1, shape)
                mask = np.array([[True, False, True], [True, True, False]]).reshape(shape)
                dim = shape[0] if shape[0] >= shape[1] else shape[1]
                v = np.full((dim, 1) if shape[0] >= shape[1] else (1, dim), 0.03)
                p = nn.Parameter(torch.tensor(w, dtype=torch.float32))
                tensor_mask = torch.tensor(mask)
                optimizer = MuonAdamW(
                    [dict(params=[p], kind='muon', lr=0.03, weight_decay=0.2, momentum=0.8)],
                    row_equilibrate=equilibrate,
                    parameter_masks={p: tensor_mask}
                )
                optimizer.state[p] = dict(
                    momentum=torch.tensor(m, dtype=torch.float32),
                    variance=torch.tensor(v, dtype=torch.float32)
                )
                for _ in range(3):
                    p.grad = torch.tensor(g, dtype=torch.float32)
                    w, m, v = muon_reference(
                        w, g, m, v, mask, beta=0.8, lr=0.03, wd=0.2, equilibrate=equilibrate
                    )
                    optimizer.step()
                    torch.testing.assert_close(
                        p, torch.tensor(w, dtype=torch.float32), rtol=1e-5, atol=1e-6
                    )
                    torch.testing.assert_close(
                        optimizer.state[p]['momentum'],
                        torch.tensor(m, dtype=torch.float32),
                        rtol=1e-5,
                        atol=1e-6
                    )
                    torch.testing.assert_close(
                        optimizer.state[p]['variance'],
                        torch.tensor(v, dtype=torch.float32),
                        rtol=1e-5,
                        atol=1e-6
                    )
                    for value in (p, p.grad, optimizer.state[p]['momentum']):
                        self.assertEqual(int(torch.count_nonzero(value[~tensor_mask])), 0)
                before = p.detach().clone()

                def fail():
                    with torch.no_grad():
                        p[~tensor_mask] = 99
                        optimizer.state[p]['momentum'][~tensor_mask] = 77
                    raise RuntimeError('closure failure')

                with self.assertRaisesRegex(RuntimeError, 'closure failure'):
                    optimizer.step(fail)
                torch.testing.assert_close(p, before, rtol=0, atol=0)
                self.assertEqual(
                    int(torch.count_nonzero(optimizer.state[p]['momentum'][~tensor_mask])), 0
                )

    def test_masked_adamw_reference_unused_parameters_and_state_reload(self):
        p = nn.Parameter(torch.tensor([[0.2, -0.3, 0.4, 0.1]]))
        unused = nn.Parameter(torch.tensor([0.4, 0.2]))
        mask = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
        opt = MuonAdamW(
            [dict(params=[p, unused], kind='adamw', lr=0.01, weight_decay=0.2, betas=(0.8, 0.95))],
            parameter_masks={p: mask}
        )
        w = p.detach().numpy().copy().astype(np.float64)
        m = np.zeros_like(w)
        v = m.copy()
        gradient = np.array([[0.7, 8., -0.4, 9.]])
        for step in (1, 2):
            g = gradient.copy()
            g[~mask.numpy()] = 0
            m = 0.8 * m + 0.2 * g
            v = 0.95 * v + 0.05 * g * g
            w = w * (1 - 0.01 * 0.2) - 0.01 / (1 - 0.8 ** step
                                               ) * m / (np.sqrt(v / (1 - 0.95 ** step)) + 1e-10)
            p.grad = torch.tensor(gradient, dtype=torch.float32)
            opt.step()
            torch.testing.assert_close(
                p, torch.tensor(w, dtype=torch.float32), rtol=1e-5, atol=1e-6
            )

        self.assertNotIn(unused, opt.state)
        self.assertEqual(float(unused[0].detach()), float(torch.tensor(0.4)))
        saved = copy.deepcopy(opt.state_dict())
        slot = saved['state'][0]
        slot['m'][~mask] = 12
        slot['v'][~mask] = 20
        opt.load_state_dict(saved)
        self.assertEqual(int(torch.count_nonzero(opt.state[p]['m'][~mask])), 0)
        self.assertEqual(int(torch.count_nonzero(opt.state[p]['v'][~mask])), 0)
        self.assertEqual(opt.state[p]['step'], 2)

    def test_zero_sparsity_exact_native_optimizer_gradient_update_dropout_rng_and_state_parity(
        self
    ):
        torch.manual_seed(48)
        a = build_gpt(student_spec(dropout=0.2))
        torch.manual_seed(48)
        b = build_gpt(sparse_spec(0, block=student_spec(dropout=0.2).block))
        first = Trainer(a)
        second = Trainer(b)
        batch = dict(tokens=torch.tensor([[1, 2, 3, 4]]), targets=torch.tensor([[2, 3, 4, 5]]))

        self.assertEqual(a.state_dict().keys(), b.state_dict().keys())
        self.assertFalse(masked_parameters(b))
        for step in range(3):
            rng = torch.get_rng_state().clone()
            x = first.step([batch], step=step, total_steps=4)
            after = torch.get_rng_state().clone()
            torch.set_rng_state(rng)
            with patch('torch.randperm', side_effect=AssertionError('Zero sparsity sampled masks')):
                y = second.step([batch], step=step, total_steps=4)
            self.assertEqual(x['loss'], y['loss'])
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
            self.assert_tree_equal(a.state_dict(), b.state_dict())
            self.assert_tree_equal(first.optimizer.state_dict(), second.optimizer.state_dict())
            for p, q in zip(a.parameters(), b.parameters()):
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        r = sparsity_report(b)
        self.assertEqual(r['total_parameters'], r['structural_active_parameters'])

    def test_recurrence_tied_exclusions_averages_checkpoints_and_reset_preserve_topology(self):
        from slowrun.training import ScheduleSpec
        model = build_gpt(
            sparse_spec(
                topology=S.Recurrent(body=S.UNet(), passes=2, backprop_passes=1),
                tie_embeddings=True
            )
        )
        masks = sparsity_report(model)['masks']

        self.assertEqual(len(masks), 12)
        self.assertFalse(any(m['parameter'].startswith(('embedding', 'head')) for m in masks))
        batch = dict(tokens=torch.tensor([[1, 2, 3, 4]]), targets=torch.tensor([[2, 3, 4, 5]]))
        trainer = Trainer(
            model, TrainingSpec(epochs=3, ema_every=1, schedule=ScheduleSpec(swa_last_epochs=1))
        )
        trainer.fit([batch] * 2)
        for values in trainer.parameter_averages().values():
            load_parameters(model, values)
            validate_fixed_masks(model)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            save_model(path, model, optimizer=trainer.optimizer)
            restored = load_model(path)
            self.assert_tree_equal(model.state_dict(), restored.state_dict())
            self.assertEqual(masks, sparsity_report(restored)['masks'])
            restored.reset_parameters()
            validate_fixed_masks(restored)
            self.assertEqual(masks, sparsity_report(restored)['masks'])

    def test_invalid_mask_specs_buffers_and_checkpoints_fail_before_writes(self):
        for kwargs in (
            dict(rate=-1), dict(rate=float('nan')), dict(seed=True), dict(roles=('embedding', )),
            dict(layout='structured')
        ):
            with self.assertRaises(ValueError):
                build_gpt(replace(student_spec(), sparsity=S.FixedSparsity(**kwargs)))
        model = build_gpt(sparse_spec())
        original = copy.deepcopy(model.state_dict())
        mask_key = next(k for k in original if k.endswith('weight_mask'))
        for kind in ('dtype', 'shape', 'topology', 'missing', 'weight'):
            state = copy.deepcopy(original)
            if kind == 'dtype':
                state[mask_key] = state[mask_key].float()
            elif kind == 'shape':
                state[mask_key] = state[mask_key].flatten()
            elif kind == 'topology':
                state[mask_key].flatten()[0] = ~state[mask_key].flatten()[0]
            elif kind == 'missing':
                state.pop(mask_key)
            else:
                state[mask_key.removesuffix('_mask')][~state[mask_key]] = 1
            with self.assertRaises(ValueError):
                model.load_state_dict(state)
            self.assert_tree_equal(model.state_dict(), original)
        with self.assertRaisesRegex(ValueError, 'assign=False'):
            model.load_state_dict(original, assign=True)
        mask = next(iter(masked_parameters(model).values()))
        mask.flatten()[0] = ~mask.flatten()[0]
        with self.assertRaisesRegex(ValueError, 'topology'):
            validate_fixed_masks(model)

    def test_shared_selected_owners_reject_and_reused_modules_have_one_mask(self):
        a = RoleLinear(3, 3)
        b = RoleLinear(3, 3)
        b.weight = a.weight
        model = nn.Sequential(a, b)
        with self.assertRaisesRegex(ValueError, 'authoritative'):
            install_fixed_masks(model, S.FixedSparsity())

        self.assertIsNone(a.weight_mask)
        self.assertIsNone(b.weight_mask)
        shared = RoleLinear(3, 3)
        reused = nn.Sequential(shared, shared)
        install_fixed_masks(reused, S.FixedSparsity())
        self.assertEqual(len(masked_parameters(reused)), 1)
        self.assertEqual(len(sparsity_report(reused)['masks']), 1)
        state = copy.deepcopy(reused.state_dict())
        state['1.weight_mask'].flatten()[0] = ~state['1.weight_mask'].flatten()[0]
        with self.assertRaises(ValueError):
            validate_fixed_masks(reused, state, state_dict=True)

    def test_meta_counting_allocates_no_real_masks_or_rng_and_all_masked_endpoint(self):
        spec = sparse_spec()
        rng = torch.get_rng_state().clone()
        with patch('torch.randperm', side_effect=AssertionError('Meta drew masks')):
            with torch.device('meta'):
                model = build_gpt(spec)
            report = sparsity_report(model)
            count = parameter_count(spec)
            explicit = build_gpt(spec, device='meta')
            self.assertTrue(all(p.is_meta for p in explicit.parameters()))
            self.assertEqual(sparsity_report(explicit)['mask_buffer_bytes'], 0)

        self.assertTrue(report['metadata_only'])
        self.assertEqual(report['mask_buffer_bytes'], 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(count, report['total_parameters'])
        zero = build_gpt(sparse_spec(1))
        validate_fixed_masks(zero)
        for p, mask in masked_parameters(zero).items():
            self.assertEqual(int(torch.count_nonzero(p)), 0)
            self.assertFalse(bool(mask.any()))

    def test_runtime_other_policies_custom_optimizer_and_allocation_adapter_reject(self):
        model = build_gpt(sparse_spec())
        for runtime in (
            RuntimeSpec(precision='bf16'), RuntimeSpec(compile=True), RuntimeSpec(device='cuda')
        ):
            with self.assertRaisesRegex(ValueError, 'CPU FP32'):
                Trainer(model, runtime=runtime)
        for cfg in (
            TrainingSpec(meta=MetaGradientSpec(every=1)),
            TrainingSpec(objective=ObjectiveSpec(kind='mtp')),
            TrainingSpec(step_strategy=SharpnessSpec())
        ):
            with self.assertRaisesRegex(ValueError, 'plain Torch CE'):
                Trainer(model, cfg)
        with self.assertRaisesRegex(ValueError, 'native MuonAdamW'):
            Trainer(model, optimizer=torch.optim.SGD(model.parameters(), lr=0.01))
        with self.assertRaisesRegex(ValueError, 'soup'):
            Trainer(model, soup=object())
        with self.assertRaisesRegex(ValueError, 'CPU FP32'):
            build_gpt(sparse_spec(), dtype=torch.float64)
        root = Path(__file__).resolve().parents[1]
        protocol, datasets, _ = fixture(root)
        raw = protocol.to_dict()
        raw['model'] = sparse_spec().to_dict()
        with self.assertRaisesRegex(ValueError, 'plain CPU'):
            AllocationCell.from_protocol(
                'one', 'rung', StudyProtocol.from_dict(raw), datasets, phase='fitting'
            )

    def test_recorded_learning_metadata_invariant_counts_and_sparse_scorer_rejection(self):
        root = Path(__file__).resolve().parents[1]
        protocol, data, counts = fixture(root)
        raw = protocol.to_dict()
        raw['model'] = sparse_spec().to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = StudyProtocol.from_dict(raw).freeze(folder / 'protocol.json')
            result = run_study(path, data, counts, folder / 'run', repository=root)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['fixed_sparsity']['completed_mask_checks'], 4)
            self.assertLess(
                result['fixed_sparsity']['model']['structural_active_parameters'],
                result['fixed_sparsity']['model']['total_parameters']
            )
            restored = load_model(folder / 'run/live.pt')
            validate_fixed_masks(restored)
            with self.assertRaisesRegex(ValueError, 'plain CE'):
                TeacherArtifact.from_study(path, folder / 'run')

    def test_example_freezes_six_protocols_with_exact_capacity_matches_without_training(self):
        root = Path(__file__).resolve().parents[1]
        definition = importlib.util.spec_from_file_location(
            'sparse_example', root / 'examples/fixed_sparsity_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'plan'
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, protocols, data, counts = example.freeze_workflow(folder, root)
            self.assertEqual(set(protocols), set(example.CELLS))
            self.assertFalse(plan['training_launched'])
            self.assertEqual(json.loads((folder / 'plan.json').read_text())['plan'], plan)
            for suffix in ('25', '50'):
                self.assertEqual(
                    plan['capacity']['sparse' + suffix]['structural_active_parameters'],
                    plan['capacity']['dense_match' + suffix]['total_parameters']
                )
            changed = json.loads((folder / 'plan.json').read_text())
            changed['plan']['order'].reverse()
            (folder / 'plan.json').write_text(json.dumps(changed))
            with patch.object(
                example, 'run_study', side_effect=AssertionError('Tampered plan trained')
            ) as training:
                with self.assertRaisesRegex(ValueError, 'plan or source changed'):
                    example.execute(folder, root, plan, protocols, data, counts)
                training.assert_not_called()


if __name__ == '__main__':
    unittest.main()
