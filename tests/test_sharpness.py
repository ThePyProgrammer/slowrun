"""Analytic nonlinear references, shadow-state invariants and strategy accounting."""

import copy
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from slowrun import build_gpt, specs as S
from slowrun.experiment import RuntimeSpec
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import (
    SharpnessSpec, TrainingSpec, Trainer, ObjectiveSpec, MetaGradientSpec, EntropyDropoutSpec,
    OptimizerSpec, sharpness_gradients, temporary_adaptation
)
from slowrun.training.objectives import CrossEntropy
from slowrun.training.schedules import muon_momentum
from test_distillation import fixture, student_spec


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


class Nonlinear(nn.Module):

    def __init__(self, dropout=0):
        super().__init__()
        self.weights = nn.Parameter(torch.tensor([0.6, -0.4]))
        self.unused = nn.Parameter(torch.tensor([0.7]))
        self.register_buffer('counter', torch.tensor(0.))
        self.bump = False
        self.dropout = dropout
        self.seen = []
        self.execution = SimpleNamespace(passes=1, backprop_passes=1, recurrent=False)
        self.spec = SimpleNamespace(vocab_size=3, context_length=4)

    def forward(self, tokens, *, passes=None, **kwargs):
        x = tokens.float()
        mask = F.dropout(torch.ones_like(x), self.dropout, self.training)
        self.seen.append(mask.detach().clone())
        x = x * mask
        a, b = self.weights.unbind()
        raw = torch.stack((a * a * x + b, a * b * x * x + b.sin(), (a * x).sin() - b * b * x), -1)
        if self.bump:
            self.counter.add_(1)
        return 1.7 * torch.tanh((raw + self.counter * 0.001) / 1.7)


def batches():
    return [
        dict(
            tokens=torch.tensor([[0.3, 0.9]]),
            targets=torch.tensor([[0, -1]]),
            loss_mask=torch.tensor([[1, 1]], dtype=torch.bool)
        ),
        dict(
            tokens=torch.tensor([[-0.7, 1.1]]),
            targets=torch.tensor([[2, 1]]),
            loss_mask=torch.tensor([[1, 1]], dtype=torch.bool)
        )
    ]


def analytic(theta, parts, kind, rho, epsilon=1e-12):
    """Independent scalar formulas for logits, Jacobian and masked CE residual."""

    def outputs_jacobian(values, x):
        a, b = map(float, values)
        raw = [a * a * x + b, a * b * x * x + math.sin(b), math.sin(a * x) - b * b * x]
        jac = [
            [2 * a * x, 1], [b * x * x, a * x * x + math.cos(b)], [x * math.cos(a * x), -2 * b * x]
        ]
        logits = [1.7 * math.tanh(z / 1.7) for z in raw]
        derivative = [[(1 - math.tanh(z / 1.7) ** 2) * v for v in row] for z, row in zip(raw, jac)]
        return torch.tensor(logits), torch.tensor(derivative)

    records = []
    for batch in parts:
        for x, y, valid in zip(
            batch['tokens'].flatten(), batch['targets'].flatten(), batch['loss_mask'].flatten()
        ):
            if y != -1 and valid:
                logits, jac = outputs_jacobian(theta, float(x))
                residual = logits.softmax(-1)
                residual[int(y)] -= 1
                records.append((float(x), int(y), residual, jac))
    # Per-token Jacobian [3 logits, 2 parameters] contracts residual [3] to gradient [2].
    n = len(records)
    g = sum(jac.T @ r / n for _, _, r, jac in records)
    perturbed = theta + g * (rho / max(float(g.double().norm()), epsilon))
    h = torch.zeros_like(theta)
    for x, y, r, _ in records:
        logits, jac = outputs_jacobian(perturbed, x)
        if kind == 'sam':
            r = logits.softmax(-1)
            r[y] -= 1
        h += jac.T @ r / n
    return g, h


def jacobian_reference(model, parts, rho):
    """Explicit per-output Jacobians; no strategy helper or functional_call."""
    # selected/residual: [valid_targets, vocab]; each scalar output Jacobian has
    # the corresponding parameter's physical shape. Sum outputs with fixed clean residuals.
    params = list(model.parameters())
    total = sum(int(((p['targets'] != -1) & p['loss_mask']).sum()) for p in parts)
    grads = [torch.zeros_like(p) for p in params]
    saved = []
    for batch in parts:
        logits = model(batch['tokens'], document_ids=batch.get('document_ids'))
        valid = (batch['targets'] != -1) & batch['loss_mask']
        selected = logits[valid]
        residual = selected.detach().softmax(-1)
        residual[torch.arange(len(selected)), batch['targets'][valid]] -= 1
        residual /= total
        saved.append(residual)
        for row in range(len(selected)):
            for column in range(selected.size(-1)):
                jac = torch.autograd.grad(
                    selected[row, column], params, retain_graph=True, allow_unused=True
                )
                for i, value in enumerate(jac):
                    if value is not None:
                        grads[i] += value * residual[row, column]
    norm = torch.stack([g.double().square().sum() for g in grads]).sum().sqrt()
    with torch.no_grad():
        for p, g in zip(params, grads):
            p.add_(g, alpha=rho / max(float(norm), 1e-12))
    outer = [torch.zeros_like(p) for p in params]
    for batch, residual in zip(parts, saved):
        selected = model(batch['tokens'],
                         document_ids=batch.get('document_ids'))[(batch['targets'] != -1)
                                                                 & batch['loss_mask']]
        for row in range(len(selected)):
            for column in range(selected.size(-1)):
                jac = torch.autograd.grad(
                    selected[row, column], params, retain_graph=True, allow_unused=True
                )
                for i, value in enumerate(jac):
                    if value is not None:
                        outer[i] += value * residual[row, column]
    return outer


class SharpnessTests(unittest.TestCase):

    def test_analytic_nonzero_functional_and_sam_gradients_with_softcap_masks(self):
        for kind in ('functional_sam', 'sam'):
            model = Nonlinear()
            before = [p.detach().clone() for p in model.parameters()]
            state = {}
            clean, expected = analytic(model.weights.detach(), batches(), kind, 0.3)
            sharpness_gradients(model, batches(), SharpnessSpec(kind=kind, rho=0.3), state=state)
            torch.testing.assert_close(model.weights.grad, expected, rtol=1e-5, atol=1e-6)
            self.assertIsNone(model.unused.grad)
            self.assertTrue(state['original_tensors_unchanged'])
            self.assertEqual(state['original_fingerprint'], state['final_fingerprint'])
            self.assertAlmostEqual(
                state['clean_gradient_norm'], float(clean.double().norm()), places=6
            )
            for p, q in zip(model.parameters(), before):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_complete_sgd_momentum_decay_update_matches_hand_reference_and_state_once(self):
        model = Nonlinear()
        initial = model.weights.detach().clone()
        warm = torch.tensor([0.07, -0.03])
        _, h = analytic(initial, batches(), 'functional_sam', 0.3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.8, weight_decay=0.04)
        optimizer.state[model.weights]['momentum_buffer'] = warm.clone()
        trainer = Trainer(
            model,
            TrainingSpec(
                step_strategy=SharpnessSpec(rho=0.3), optimizer=OptimizerSpec(weight_decay=0.04)
            ),
            optimizer=optimizer
        )

        def observe(*args):
            self.assertTrue(torch.equal(optimizer.state[model.weights]['momentum_buffer'], warm))

        trainer.batch_observer = observe
        expected_momentum = muon_momentum(0) * warm + h + 0.04 * initial
        with patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            row = trainer.step(batches(), total_steps=4)

        self.assertEqual(step.call_count, 1)
        self.assertTrue(row['optimizer_updated'])
        torch.testing.assert_close(
            model.weights, initial - 0.02 * expected_momentum, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            optimizer.state[model.weights]['momentum_buffer'],
            expected_momentum,
            rtol=1e-5,
            atol=1e-6
        )
        self.assertNotIn(model.unused, optimizer.state)

    def test_functional_sam_ordinary_sam_and_support_query_descent_are_distinct(self):
        fs = Nonlinear()
        sam = copy.deepcopy(fs)
        meta = copy.deepcopy(fs)
        sharpness_gradients(fs, batches(), SharpnessSpec(rho=0.3))
        sharpness_gradients(sam, batches(), SharpnessSpec(kind='sam', rho=0.3))
        objective = CrossEntropy()
        parts = batches()
        objective(meta, parts[0]['tokens'], parts[0]['targets']).backward()
        with temporary_adaptation(list(meta.parameters()), 0.3):
            objective(meta, parts[1]['tokens'], parts[1]['targets']).backward()

        self.assertGreater(float((fs.weights.grad - sam.weights.grad).norm()), 1e-3)
        self.assertGreater(float((fs.weights.grad - meta.weights.grad).norm()), 1e-3)

    def test_gpt_explicit_jacobian_accumulation_ties_and_recurrence(self):
        parts = [
            dict(
                tokens=torch.tensor([[0, 1, 2]]),
                targets=torch.tensor([[1, 2, -1]]),
                loss_mask=torch.ones(1, 3, dtype=torch.bool),
                document_ids=torch.tensor([[0, 0, 0]])
            ),
            dict(
                tokens=torch.tensor([[1, 2, 3]]),
                targets=torch.tensor([[2, 3, 4]]),
                loss_mask=torch.tensor([[1, 0, 1]], dtype=torch.bool),
                document_ids=torch.tensor([[1, 1, 1]])
            )
        ]
        for topology, tied in (
            (S.Sequential(), False), (S.Recurrent(passes=2, backprop_passes=1), True)
        ):
            torch.manual_seed(23)
            spec = replace(
                student_spec(),
                vocab_size=5,
                width=8,
                depth=1,
                context_length=3,
                pad_vocab_to=8,
                block=S.Block(attention=S.Attention(heads=1), residual=S.EmbeddingMix()),
                topology=topology,
                tie_embeddings=tied
            )
            model = build_gpt(spec)
            reference = copy.deepcopy(model)
            expected = jacobian_reference(reference, parts, 0.05)
            sharpness_gradients(model, parts, SharpnessSpec(), passes=model.execution.passes)
            for p, q in zip(model.parameters(), expected):
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q, rtol=1e-5, atol=1e-6)

    def test_zero_radius_exact_full_trainer_loss_grad_update_dropout_rng_parity(self):
        torch.manual_seed(13)
        a = build_gpt(student_spec(dropout=0.2))
        b = copy.deepcopy(a)
        ordinary = Trainer(a, TrainingSpec(), optimizer=torch.optim.SGD(a.parameters(), lr=0.01))
        zero = Trainer(
            b,
            TrainingSpec(step_strategy=SharpnessSpec(rho=0)),
            optimizer=torch.optim.SGD(b.parameters(), lr=0.01)
        )
        batch = dict(tokens=torch.tensor([[1, 2, 3, 4]]), targets=torch.tensor([[2, 3, 4, 5]]))
        rng = torch.get_rng_state().clone()
        x = ordinary.step([batch], total_steps=4)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        with patch(
            'slowrun.training.trainer.sharpness_gradients',
            side_effect=AssertionError('Zero used shadows')
        ):
            y = zero.step([batch], total_steps=4)

        self.assertEqual(x['loss'], y['loss'])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        self.assertEqual(y['step_strategy']['probe_forward_calls'], 0)

    def test_probe_dropout_replay_advances_one_clean_sweep_and_buffers_are_private(self):
        model = Nonlinear(dropout=0.3)
        model.bump = True
        reference = copy.deepcopy(model)
        rng = torch.get_rng_state().clone()
        for batch in batches():
            CrossEntropy()(
                reference, batch['tokens'], batch['targets'], loss_mask=batch['loss_mask']
            ).backward()
        expected = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        sharpness_gradients(model, batches(), SharpnessSpec(rho=0.3))

        self.assertTrue(torch.equal(expected, torch.get_rng_state()))
        self.assertEqual(float(model.counter), 0)
        self.assertEqual(len(model.seen), 4)
        self.assertTrue(torch.equal(model.seen[0], model.seen[2]))
        self.assertTrue(torch.equal(model.seen[1], model.seen[3]))

    def test_forward_reverse_and_nonfinite_failures_preserve_parameters_rng_and_optimizer_state(
        self
    ):
        for phase in ('clean_forward', 'probe_forward', 'clean_reverse', 'probe_reverse'):
            model = Nonlinear(dropout=0.2)
            model.bump = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            trainer = Trainer(
                model, TrainingSpec(step_strategy=SharpnessSpec(rho=0.3)), optimizer=optimizer
            )
            initial = {k: v.clone() for k, v in model.state_dict().items()}
            owned = [id(p) for p in model.parameters()]
            rng = torch.get_rng_state().clone()
            forward = model.forward
            calls = 0

            def fail(*args, **kwargs):
                nonlocal calls
                calls += 1
                selected = calls == (1 if phase.startswith('clean') else 2)
                if selected and phase.endswith('forward'):
                    raise RuntimeError('injected forward')
                value = forward(*args, **kwargs)
                if selected:
                    if phase == 'clean_reverse':

                        def backward(g):
                            raise RuntimeError('injected reverse')

                        value.register_hook(backward)
                    else:
                        value.register_hook(lambda g: torch.full_like(g, float('inf')))
                return value

            with patch.object(model, 'forward', side_effect=fail), patch.object(
                optimizer, 'step', side_effect=AssertionError('Optimizer called on failure')
            ):
                with self.assertRaises((RuntimeError, FloatingPointError)):
                    trainer.step([batches()[1]], total_steps=4)
            self.assertEqual([id(p) for p in model.parameters()], owned)
            for k, v in model.state_dict().items():
                torch.testing.assert_close(v, initial[k], rtol=0, atol=0)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(optimizer.state)
            self.assertEqual(trainer.step_strategy_state['status'], 'failed')
            self.assertTrue(trainer.step_strategy_state['original_tensors_unchanged'])

    def test_unsupported_modes_config_and_foreign_optimizer_parameters_reject(self):
        for change in (
            dict(rho=-1), dict(rho=float('nan')), dict(epsilon=0), dict(kind='meta'),
            dict(preconditioner='adam')
        ):
            with self.assertRaises(ValueError):
                SharpnessSpec(**change).validate()
        cfg = TrainingSpec(step_strategy=SharpnessSpec())
        for runtime in (
            RuntimeSpec(precision='bf16'), RuntimeSpec(compile=True), RuntimeSpec(device='cuda')
        ):
            with self.assertRaisesRegex(ValueError, 'CPU FP32'):
                Trainer(Nonlinear(), cfg, runtime)
        for change in (
            dict(meta=MetaGradientSpec(every=1)), dict(objective=ObjectiveSpec(kind='mtp')),
            dict(entropy_dropout=EntropyDropoutSpec(max_rate=0)),
            dict(objective=ObjectiveSpec(backend='fp8'))
        ):
            with self.assertRaisesRegex(ValueError, 'plain Torch CE'):
                replace(cfg, **change).validate()
        model = Nonlinear()
        handle = model.weights.register_hook(lambda g: g)
        try:
            with self.assertRaisesRegex(ValueError, 'backward hooks'):
                Trainer(model, cfg)
        finally:
            handle.remove()
        with self.assertRaisesRegex(ValueError, 'original model'):
            Trainer(model, cfg, optimizer=torch.optim.SGD([nn.Parameter(torch.zeros(2))], lr=0.01))

    def test_codec_checkpoint_counts_and_failed_attempt_phase_record(self):
        root = Path(__file__).resolve().parents[1]
        protocol, data, counts = fixture(root)
        cfg = TrainingSpec(epochs=2, accumulation_steps=2, step_strategy=SharpnessSpec())
        self.assertEqual(training_from_dict(asdict(cfg)), cfg)
        legacy = asdict(cfg)
        legacy.pop('step_strategy')
        self.assertIsNone(training_from_dict(legacy).step_strategy)
        raw = protocol.to_dict()
        raw['training'] = asdict(cfg)
        raw['model'] = student_spec().to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = StudyProtocol.from_dict(raw).freeze(directory / 'protocol.json')
            result = run_study(path, data, counts, directory / 'run', repository=root)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['objective_calls'], 12)
            self.assertEqual(result['step_strategy']['clean_reverse_calls'], 6)
            self.assertEqual(result['step_strategy']['probe_reverse_calls'], 6)
            saved = torch.load(directory / 'run/live.pt', weights_only=True)
            self.assertEqual(
                saved['metadata']['training']['step_strategy']['kind'], 'functional_sam'
            )
            with patch(
                'slowrun.training.sharpness.functional_call',
                side_effect=RuntimeError('saved failure')
            ):
                with self.assertRaisesRegex(RuntimeError, 'saved failure'):
                    run_study(path, data, counts, directory / 'failed', repository=root)
            failed = json.loads((directory / 'failed/result.json').read_text())
            state = failed['step_strategy']['last_state']
            self.assertEqual(failed['status'], 'failed')
            self.assertEqual(state['phase'], 'clean_forward')
            self.assertTrue(state['original_tensors_unchanged'])

    def test_small_gradient_norm_clamp_unused_parameter_and_functional_residual_storage(self):
        model = Nonlinear()
        state = {}
        _, expected = analytic(model.weights.detach(), batches(), 'functional_sam', 0.3, epsilon=10)
        sharpness_gradients(model, batches(), SharpnessSpec(rho=0.3, epsilon=10), state=state)

        torch.testing.assert_close(model.weights.grad, expected, rtol=1e-5, atol=1e-6)
        self.assertLess(state['actual_displacement_norm'], 0.3)
        self.assertIsNone(model.unused.grad)
        self.assertGreater(state['detached_residual_bytes'], 0)

    def test_observer_sees_original_inputs_twice_and_accumulated_norm_matches_combined_batch(self):
        model = Nonlinear()
        combined = copy.deepcopy(model)
        parts = batches()
        observed = []
        sharpness_gradients(
            model, parts, SharpnessSpec(rho=0.3), observer=lambda b: observed.append(b)
        )
        joined = {key: torch.cat([b[key] for b in parts]) for key in parts[0]}
        sharpness_gradients(combined, [joined], SharpnessSpec(rho=0.3))

        torch.testing.assert_close(model.weights.grad, combined.weights.grad, rtol=1e-5, atol=1e-6)
        self.assertEqual([id(b) for b in observed], [id(b) for b in parts] * 2)

    def test_example_freezes_all_five_protocols_before_training_and_rejects_tampering(self):
        root = Path(__file__).resolve().parents[1]
        definition = importlib.util.spec_from_file_location(
            'sharpness_example', root / 'examples/functional_sam_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'plan'
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, protocols, data, counts = example.freeze_workflow(directory, root)
            self.assertEqual(set(protocols), set(example.CELLS))
            self.assertFalse(plan['training_launched'])
            self.assertEqual(json.loads((directory / 'plan.json').read_text())['plan'], plan)
            self.assertEqual(protocols['baseline_workmatched'].to_dict()['training']['epochs'], 12)
            changed = json.loads((directory / 'functional/protocol.json').read_text())
            changed['protocol']['seed'] = 43
            changed['protocol_sha256'] = StudyProtocol.from_dict(changed['protocol']).sha256
            (directory / 'functional/protocol.json').write_text(json.dumps(changed))
            with patch.object(
                example, 'run_study', side_effect=AssertionError('Tampered protocol trained')
            ) as training:
                with self.assertRaisesRegex(ValueError, 'protocol changed'):
                    example.execute(directory, root, plan, protocols, data, counts)
                training.assert_not_called()


if __name__ == '__main__':
    unittest.main()
