"""Independent two-forward references, exact CE fallback and work accounting."""

import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.experiment import DataSpec, FIMSpec, R2LSpec, RuntimeSpec, build_batches
from slowrun.models.checkpoint import load_model, save_model
from slowrun.studies import StudyProtocol, content_hash, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import CorruptionSpec, InputCorruption, MIRSpec, MaskedInputRegularization, Trainer
from slowrun.training.config import MetaGradientSpec, ObjectiveSpec, TrainingSpec
from slowrun.training.objectives import CrossEntropy, build_objective


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def spec(*, dropout=0, topology=None):
    return S.GPT(
        vocab_size=17,
        width=16,
        depth=2,
        context_length=8,
        block=S.Block(attention=S.Attention(heads=4, dropout=dropout)),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1),
        topology=topology or S.Sequential()
    )


def batch():
    return dict(
        tokens=torch.tensor([[0, 2, 3, 4, 5, 6], [7, 8, 1, 9, 10, 11]]),
        targets=torch.tensor([[2, 3, -1, 5, 6, 7], [8, 1, 9, 10, 11, -1]]),
        document_ids=torch.tensor([[0, 0, 0, 1, 1, 1], [2, 2, 2, -1, 3, 3]]),
        positions=torch.arange(6),
        loss_mask=torch.tensor([[1, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    )


def mir_spec(**kwargs):
    return replace(MIRSpec(17, 16, (0, 1, 16)), **kwargs)


def manual_ce(model, b):
    # [B, T, vocab] -> [B*T, vocab] CE -> [B, T], then average valid target slots.
    # Explicit independent forward/reduction, not the MIR or CE wrapper.
    logits = model(b['tokens'], positions=b.get('positions'), document_ids=b.get('document_ids'))
    terms = F.cross_entropy(
        logits.flatten(0, 1), b['targets'].flatten(), ignore_index=-1, reduction='none'
    ).view_as(b['targets'])
    valid = b['targets'] != -1
    if b.get('loss_mask') is not None:
        valid = valid & b['loss_mask']
    return terms[valid].sum() / valid.sum()


class MIRTests(unittest.TestCase):

    def test_manual_two_forward_loss_parameter_and_input_feature_gradients(self):
        for rate in (0, 0.25, 1):
            with self.subTest(rate=rate):
                torch.manual_seed(31)
                model = build_gpt(spec())
                reference = copy.deepcopy(model)
                settings = mir_spec(min_rate=rate, max_rate=rate)
                objective = MaskedInputRegularization(settings)
                b = batch()
                original = {k: v.clone() for k, v in b.items()}
                features, ref_features = [], []

                def capture(output_list):

                    def hook(module, args, output):
                        output.retain_grad()
                        output_list.append(output)

                    return hook

                model.embedding.register_forward_hook(capture(features))
                reference.embedding.register_forward_hook(capture(ref_features))
                masked = objective.mask_batch(b, step=2)
                actual = objective(
                    model,
                    b['tokens'],
                    b['targets'],
                    loss_mask=b['loss_mask'],
                    document_ids=b['document_ids'],
                    positions=b['positions'],
                    identity=dict(step=2)
                )
                clean = manual_ce(reference, b)
                noisy = manual_ce(reference, masked.batch)
                expected = clean + settings.weight * noisy
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                self.assertGreater(
                    abs(
                        float(actual.detach()) - float((expected / (1 + settings.weight)).detach())
                    ), 0.1
                )
                actual.backward()
                expected.backward()
                for left, right in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, rtol=1e-5, atol=1e-6)
                for left, right in zip(features, ref_features):
                    torch.testing.assert_close(left.grad, right.grad, rtol=1e-5, atol=1e-6)
                self.assertEqual(len(features), 2)
                self.assertTrue(all(torch.equal(b[k], original[k]) for k in b))
                self.assertAlmostEqual(objective.last_metrics['total_loss'], float(actual.detach()))

    def test_lambda_zero_is_exact_ce_with_dropout_no_noise_or_extra_forward(self):
        torch.manual_seed(82)
        base = build_gpt(spec(dropout=0.2))
        zero = copy.deepcopy(base)
        rows = []
        states = []
        counts = []
        for model, objective in (
            (base, ObjectiveSpec()), (zero, ObjectiveSpec(mir=mir_spec(weight=0)))
        ):
            calls = []
            model.register_forward_hook(lambda *args: calls.append(1))
            trainer = Trainer(
                model,
                TrainingSpec(epochs=1, objective=objective),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.01)
            )
            torch.manual_seed(9)
            with patch.object(
                MaskedInputRegularization,
                'mask_batch',
                side_effect=AssertionError('zero sampled noise')
            ):
                rows.append(trainer.step([batch()], total_steps=2))
            states.append(torch.get_rng_state().clone())
            counts.append(len(calls))

        self.assertEqual(counts, [1, 1])
        self.assertEqual(rows[0], rows[1])
        self.assertTrue(torch.equal(*states))
        for left, right in zip(base.parameters(), zero.parameters()):
            self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(left.grad, right.grad))
        self.assertIsInstance(build_objective(ObjectiveSpec(mir=mir_spec(weight=0))), CrossEntropy)

    def test_per_row_masking_identity_aliases_and_override_validation(self):
        objective = MaskedInputRegularization(mir_spec())
        b = batch()
        original = {k: v.clone() for k, v in b.items()}
        before = torch.get_rng_state().clone()
        first = objective.mask_batch(b, rank=0, epoch=2, step=4, stream=1)

        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(200)
        repeated = objective.mask_batch(b, rank=0, epoch=2, step=4, stream=1)
        self.assertTrue(torch.equal(first.rates, repeated.rates))
        self.assertTrue(torch.equal(first.batch['tokens'], repeated.batch['tokens']))
        self.assertTrue(((first.rates >= 0) & (first.rates <= 0.5)).all())
        seeds = {first.rate_seed}
        for field in ('rank', 'epoch', 'step', 'stream'):
            identity = dict(rank=0, epoch=2, step=4, stream=1)
            identity[field] += 1
            other = objective.mask_batch(b, **identity)
            self.assertNotIn(other.rate_seed, seeds)
            seeds.add(other.rate_seed)
        for key in b:
            self.assertTrue(torch.equal(b[key], original[key]))
            if key != 'tokens':
                self.assertIs(first.batch[key], b[key])
        corruption = InputCorruption(mir_spec().masking_spec(), model_vocab_size=17)
        selected = corruption.apply(b, rates=torch.tensor([0.0, 1.0]))
        self.assertEqual(selected.selected_tokens, 3)
        self.assertTrue(torch.equal(selected.batch['tokens'][0], b['tokens'][0]))
        self.assertEqual(selected.batch['tokens'][1].tolist(), [16, 16, 1, 9, 16, 11])
        with patch(
            'slowrun.training.corruption.torch.Generator',
            side_effect=AssertionError('zero made RNG')
        ):
            self.assertIs(corruption.apply(b, rates=torch.zeros(2)).batch, b)
        for rates in (
            torch.ones(3), torch.ones(2, dtype=torch.int64), torch.tensor([0.0, 1.1]),
            torch.tensor([float('nan'), 0.0])
        ):
            with self.assertRaises(ValueError):
                corruption.apply(b, rates=rates)
        shared = torch.tensor([[2, 3, 4, 5]])
        aliased = dict(tokens=shared[:, :-1], targets=shared[:, 1:])
        result = MaskedInputRegularization(mir_spec(min_rate=1, max_rate=1)).mask_batch(aliased)
        self.assertEqual(shared.tolist(), [[2, 3, 4, 5]])
        self.assertEqual(result.batch['targets'].tolist(), [[3, 4, 5]])

    def test_partial_accumulation_matches_manual_weighted_update_and_branch_logs(self):
        torch.manual_seed(4)
        model = build_gpt(spec())
        reference = copy.deepcopy(model)
        b = batch()
        second = {k: v[:1] if v.ndim > 1 else v for k, v in b.items()}
        settings = mir_spec(min_rate=0.25, max_rate=0.25)
        seen = []
        trainer = Trainer(
            model,
            TrainingSpec(epochs=1, accumulation_steps=4, objective=ObjectiveSpec(mir=settings)),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            batch_observer=lambda bb, obj, passes: seen.append((obj.mir_branch, bb))
        )
        counts = [int(((bb['targets'] != -1) & bb['loss_mask']).sum()) for bb in (b, second)]
        objective = MaskedInputRegularization(settings)
        expected = 0
        for stream, (bb, count) in enumerate(zip((b, second), counts)):
            masked = objective.mask_batch(bb, stream=stream)
            expected = expected + (
                manual_ce(reference, bb) + settings.weight * manual_ce(reference, masked.batch)
            ) * count / sum(counts)
        expected.backward()
        originals = [p.detach().clone() for p in reference.parameters()]
        row = trainer.step([b, second], total_steps=2)

        self.assertEqual([name for name, _ in seen], ['clean', 'masked', 'clean', 'masked'])
        self.assertEqual(row['tokens'], sum(counts))
        self.assertEqual(row['mir']['clean_forward_calls'], 2)
        self.assertEqual(row['mir']['masked_forward_calls'], 2)
        self.assertEqual(row['mir']['masked_target_predictions'], sum(counts))
        self.assertAlmostEqual(row['loss'], float(expected.detach()), places=5)
        for p, ref, original in zip(model.parameters(), reference.parameters(), originals):
            torch.testing.assert_close(p.grad, ref.grad, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(p, original - 0.01 * ref.grad, rtol=1e-5, atol=1e-6)
        for call, count in zip(row['mir']['calls'], counts):
            self.assertEqual(call['valid_targets'], count)
            self.assertGreaterEqual(call['clean_forward_loss_seconds'], 0)
            self.assertEqual(call['identity']['stream'], call['stream'])
        self.assertAlmostEqual(
            row['mir']['clean_ce'] + settings.weight * row['mir']['masked_ce'],
            row['loss'],
            places=5
        )

    def test_recurrent_branches_execute_and_account_for_the_same_active_passes(self):
        model = build_gpt(spec(topology=S.Recurrent(passes=2, backprop_passes=1)))
        modes = []
        seen = []
        for block in model.blocks:
            block.register_forward_pre_hook(lambda *args: modes.append(torch.is_grad_enabled()))
        trainer = Trainer(
            model,
            TrainingSpec(
                epochs=1, recurrence_transition_fraction=1, objective=ObjectiveSpec(mir=mir_spec())
            ),
            batch_observer=lambda b, obj, passes: seen.append(
                (obj.mir_branch, b['tokens'].numel(), passes)
            )
        )
        row = trainer.step([batch()], total_steps=1)

        self.assertEqual(row['passes'], 2)
        self.assertEqual(modes, [False, False, True, True] * 2)
        self.assertEqual([x[0] for x in seen], ['clean', 'masked'])
        self.assertEqual(sum(size * passes for _, size, passes in seen), 48)
        self.assertEqual(sum(size * min(1, passes) for _, size, passes in seen), 24)

    def test_invalid_specs_and_unsupported_precision_objective_meta_and_data_fail(self):
        invalid = [dict(weight=x) for x in (-1, float('nan'), True)]
        invalid += [
            dict(min_rate=-0.1),
            dict(min_rate=0.8, max_rate=0.2),
            dict(max_rate=1.1),
            dict(max_rate=True),
            dict(mask_token_id=15),
            dict(mask_token_id=20),
            dict(vocab_size=20),
            dict(seed=-1)
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Trainer(
                    build_gpt(spec()),
                    TrainingSpec(objective=ObjectiveSpec(mir=mir_spec(**kwargs)))
                )
        for settings in (
            TrainingSpec(objective=ObjectiveSpec(kind='mtp', mir=mir_spec())),
            TrainingSpec(objective=ObjectiveSpec(backend='fp8', mir=mir_spec())),
            TrainingSpec(objective=ObjectiveSpec(mir=mir_spec()), meta=MetaGradientSpec(every=1)),
            TrainingSpec(
                objective=ObjectiveSpec(mir=mir_spec()), corruption=CorruptionSpec(17, (16, ))
            ), TrainingSpec(objective=ObjectiveSpec(mir=0.2))
        ):
            with self.assertRaises(ValueError):
                Trainer(build_gpt(spec()), settings)
        with self.assertRaises(ValueError):
            Trainer(
                build_gpt(spec()).double(), TrainingSpec(objective=ObjectiveSpec(mir=mir_spec()))
            )
        with self.assertRaises(ValueError):
            Trainer(
                build_gpt(spec()), TrainingSpec(objective=ObjectiveSpec(mir=mir_spec())),
                RuntimeSpec(precision='bf16')
            )
        with torch.autocast('cpu', dtype=torch.bfloat16), self.assertRaises(ValueError):
            b = batch()
            MaskedInputRegularization(mir_spec())(build_gpt(spec()), b['tokens'], b['targets'])
        cache = dict(tokens=torch.arange(60) % 8, doc_starts=torch.tensor([0, 30]))
        for policy in (dict(r2l=R2LSpec(13, 14, 15)), dict(fim=FIMSpec(10, 11, 12, 13, 14))):
            loader = build_batches(
                cache, spec(), DataSpec(batch_size=1, document_attention=True, **policy)
            )
            trainer = Trainer(
                build_gpt(spec()), TrainingSpec(objective=ObjectiveSpec(mir=mir_spec()))
            )
            with self.assertRaises(ValueError):
                trainer.fit(loader)

    def test_recorded_curves_use_calibration_and_leave_final_report_separate(self):
        from test_studies import fixture
        protocol, datasets, bytes_ = fixture()
        payload = protocol.to_dict()
        payload['validation']['curve_every_epochs'] = 1
        protocol = StudyProtocol.from_dict(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = protocol.freeze(Path(directory) / 'protocol.json')
            with patch.object(
                datasets['report'], 'batches', wraps=datasets['report'].batches
            ) as report_batches:
                result = run_study(
                    path,
                    datasets,
                    bytes_,
                    Path(directory) / 'run',
                    repository=Path(__file__).resolve().parents[1]
                )
            self.assertEqual(report_batches.call_count, 1)
            self.assertEqual([p['epoch'] for p in result['learning_curves']], [0, 1, 2])
            self.assertEqual([p['updates'] for p in result['learning_curves']], [0, 2, 4])
            self.assertTrue(
                all(
                    p['checkpoint'] == 'live' and 'calibration' in p
                    for p in result['learning_curves']
                )
            )
            self.assertGreater(result['timings']['learning_curves_seconds'], 0)
            self.assertEqual(
                json.loads((Path(directory) / 'run/learning_curves.json').read_text()),
                result['learning_curves']
            )
        for invalid in (-1, True, 0.5):
            payload = protocol.to_dict()
            payload['validation']['curve_every_epochs'] = invalid
            with self.assertRaises(ValueError):
                StudyProtocol.from_dict(payload)

    def test_codec_checkpoints_defaults_and_four_frozen_controls(self):
        settings = TrainingSpec(objective=ObjectiveSpec(mir=mir_spec()))
        self.assertEqual(training_from_dict(json.loads(json.dumps(asdict(settings)))), settings)
        legacy = asdict(TrainingSpec())
        del legacy['objective']['mir']
        self.assertIsNone(training_from_dict(legacy).objective.mir)
        for name in recipes.list_recipes():
            self.assertIsNone(recipes.get(name).training_spec().objective.mir)
        with tempfile.TemporaryDirectory() as directory:
            model = build_gpt(spec()).eval()
            path = Path(directory) / 'model.pt'
            save_model(path, model, metadata=dict(training=asdict(settings)))
            restored = load_model(path).eval()
            self.assertTrue(torch.equal(model(batch()['tokens']), restored(batch()['tokens'])))
            self.assertEqual(
                torch.load(path, weights_only=True)['metadata']['training']['objective']['mir']
                ['mask_token_id'], 16
            )
            from examples.mir_study import freeze_matrix
            output = Path(directory) / 'matrix'
            protocols, _, bytes_, manifest = freeze_matrix(
                output,
                Path(__file__).resolve().parents[1]
            )
            saved = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(content_hash(manifest), saved['manifest_sha256'])
            self.assertEqual(set(protocols), {'ce', 'mir0', 'mir', 'ce_equal_passes'})
            self.assertEqual(bytes_.tolist(), [1] * 256 + [0])
            self.assertEqual(
                {g['kind']
                 for g in manifest['comparisons']},
                {'equal_updates', 'equal_forward_calls', 'equal_wall_time'}
            )
            for entry in manifest['entries']:
                p = StudyProtocol.load(output / entry['protocol_file'])
                self.assertEqual(p.sha256, entry['protocol_sha256'])
                self.assertEqual(p.to_dict()['validation']['curve_every_epochs'], 1)
                self.assertFalse((output / entry['name'] / 'run').exists())


if __name__ == '__main__':
    unittest.main()
