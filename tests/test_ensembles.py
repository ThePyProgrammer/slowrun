"""Independent references, provenance failures and calibration/report isolation."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt, specs as S
from slowrun.evaluation import (
    CheckpointMember, EnsembleContract, TokenLogProbs, FitSpec, EnsembleSelection, cache_checkpoint,
    fit_ensemble, evaluate_ensemble, ensemble_metrics, evaluate_model
)
from slowrun.evaluation.ensembles import _collect, mixture_log_probs
from slowrun.models.checkpoint import save_model
from slowrun.studies.__main__ import diagnostic_inputs, diagnostic_protocol


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def fixture(
    index=0,
    probabilities=(0.8, 0.2),
    *,
    role='calibration',
    metadata=None,
    targets=None,
    byte_counts=None,
    logs=None
):
    datasets, _ = diagnostic_inputs()
    contract = EnsembleContract.create(
        context_length=16,
        batch_size=2,
        document_attention=True,
        tokenizer_sha256=datasets[role].tokenizer_sha256,
        byte_counts=torch.ones(256, dtype=torch.long)
    )
    meta = dict(
        schema_version=1,
        role=role,
        contract=contract.to_dict(),
        split=datasets[role].identity(),
        batches_sha256='a' * 64,
        member=asdict(
            CheckpointMember(
                str(index), f'{index}.pt',
                str(index + 1) * 64, contract.tokenizer_sha256
            )
        )
    )
    if metadata:
        metadata(meta)
    logs = torch.tensor(probabilities, dtype=torch.float64).log() if logs is None else logs
    return TokenLogProbs.create(
        meta, logs,
        torch.tensor([1, 2]) if targets is None else targets,
        torch.ones(2, dtype=torch.long) if byte_counts is None else byte_counts
    )


class EnsembleReferenceTests(unittest.TestCase):

    def test_probability_not_logit_or_parameter_average_and_special_byte_accounting(self):
        a = fixture(byte_counts=torch.tensor([0, 2]))
        b = fixture(1, (0.4, 0.9), byte_counts=torch.tensor([0, 2]))
        result = ensemble_metrics([a, b], [0.25, 0.75], chunk_size=1)
        expected = [-math.log(0.25 * 0.8 + 0.75 * 0.4), -math.log(0.25 * 0.2 + 0.75 * 0.9)]

        self.assertAlmostEqual(result['val_loss'], sum(expected) / 2, places=12)
        self.assertAlmostEqual(result['val_bpb'], expected[1] / (2 * math.log(2)), places=12)
        self.assertEqual((result['evaluated_tokens'], result['evaluated_bytes']), (2, 2))
        for weights, member in (([1, 0], a), ([0, 1], b)):
            self.assertEqual(ensemble_metrics([a, b], weights), ensemble_metrics([member], [1]))
        extreme = fixture(logs=torch.tensor([-10000., -20000.], dtype=torch.float64))
        torch.testing.assert_close(
            mixture_log_probs([extreme], [1]), extreme.log_probs, rtol=1e-10, atol=1e-12
        )

    def test_fit_simplex_monotonic_deterministic_and_no_report_gain_guarantee(self):
        calibration = [fixture(probabilities=(0.9, 0.8)), fixture(1, (0.1, 0.2))]
        first, second = fit_ensemble(calibration), fit_ensemble(calibration)
        self.assertEqual(first.to_dict()['weights'], second.to_dict()['weights'])
        chosen = first.to_dict()
        self.assertGreater(chosen['weights'][0], 0.999)
        self.assertAlmostEqual(sum(chosen['weights']), 1, places=12)
        self.assertTrue(all(math.isfinite(w) and w >= 0 for w in chosen['weights']))
        history = chosen['calibration_loss_history']
        self.assertTrue(all(b <= a + 1e-10 for a, b in zip(history, history[1:])))
        report = [
            fixture(probabilities=(0.1, 0.2), role='report'),
            fixture(1, (0.9, 0.8), role='report')
        ]
        uniform = fit_ensemble(calibration, FitSpec(method='uniform'))
        self.assertGreater(
            evaluate_ensemble(first, report)['val_loss'],
            evaluate_ensemble(uniform, report)['val_loss']
        )
        limited = fit_ensemble(calibration, FitSpec(max_iterations=1, tolerance=0))
        self.assertFalse(limited.to_dict()['converged'])

    def test_fitter_rejects_report_role_before_any_tensor_access(self):

        class ReportTrap:
            metadata = {'role': 'report'}

            def validate(self):
                raise AssertionError('Report arrays touched')

        with self.assertRaisesRegex(ValueError, 'calibration caches only'):
            fit_ensemble([ReportTrap()])
        with self.assertRaises(ValueError):
            fit_ensemble([])
        for weights in ([float('nan'), 0], [-0.1, 1.1], [0, 0], [1], [0.4, 0.4]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                ensemble_metrics([fixture(), fixture(1)], weights)

    def test_alignment_rejects_inputs_target_order_masks_tokenizers_splits_and_duplicates(self):
        a = fixture()
        changes = [
            lambda m: m.update(batches_sha256='b' * 64),
            lambda m: m['split'].update(start_token=999),
            lambda m: m['contract'].update(batch_size=3)
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_ensemble([a, fixture(1, metadata=change)])
        with self.assertRaises(ValueError):
            fit_ensemble([a, fixture(1, targets=torch.tensor([2, 1]))])
        with self.assertRaises(ValueError):
            fit_ensemble([a, a])
        with self.assertRaises(ValueError):
            fixture(metadata=lambda m: m['member'].update(tokenizer_sha256='d' * 64))
        with self.assertRaises(ValueError):
            fixture(logs=torch.tensor([float('-inf'), -1]))
        with self.assertRaises(ValueError):
            fixture(logs=torch.tensor([0.1, -1]))
        a.log_probs[0] -= 1
        with self.assertRaisesRegex(ValueError, 'changed after creation'):
            fit_ensemble([a])

    def test_selection_and_cache_roundtrip_integrity_and_report_overlap(self):
        cache = fixture()
        selection = fit_ensemble([cache])
        with tempfile.TemporaryDirectory() as tmp:
            cp, sp = Path(tmp) / 'cache.pt', Path(tmp) / 'selection.json'
            cache.save(cp)
            selection.save(sp)
            self.assertEqual(TokenLogProbs.load(cp).sha256, cache.sha256)
            self.assertEqual(EnsembleSelection.load(sp).sha256, selection.sha256)
            with self.assertRaises(FileExistsError):
                cache.save(cp)
            value = json.loads(sp.read_text())
            value['selection']['weights'] = [0.5]
            sp.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                EnsembleSelection.load(sp)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            evaluate_ensemble(
                selection, [
                    fixture(
                        role='report',
                        metadata=lambda m: m['split'].update(cache.metadata['split'])
                    )
                ]
            )
        with self.assertRaisesRegex(ValueError, 'candidate order'):
            evaluate_ensemble(selection, [fixture(1, role='report')])


class CheckpointScoringTests(unittest.TestCase):

    def setUp(self):
        protocol, self.datasets, self.bytes = diagnostic_protocol(Path.cwd())
        from slowrun.experiment import DataSpec
        self.data = DataSpec(**protocol.to_dict()['data'])
        self.spec = S.GPT(
            vocab_size=256,
            width=16,
            depth=1,
            context_length=16,
            block=S.Block(attention=S.Attention(heads=4))
        )
        self.contract = EnsembleContract.create(
            context_length=16,
            batch_size=2,
            document_attention=True,
            tokenizer_sha256=self.datasets['calibration'].tokenizer_sha256,
            byte_counts=self.bytes
        )

    def member(self, path, model, index='first'):
        save_model(path, model)
        return CheckpointMember.from_path(
            path, member_id=index, tokenizer_sha256=self.contract.tokenizer_sha256
        )

    def test_independent_sizes_snapshots_singleton_evaluator_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = [build_gpt(self.spec), build_gpt(replace(self.spec, width=24, depth=2))]
            members = [
                self.member(Path(tmp) / f'{i}.pt', model, str(i)) for i, model in enumerate(models)
            ]
            rng = torch.get_rng_state().clone()
            caches = [
                cache_checkpoint(
                    m,
                    self.datasets['calibration'],
                    self.data,
                    self.bytes,
                    self.contract,
                    role='calibration'
                ) for m in members
            ]
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            expected = evaluate_model(
                models[0], self.datasets['calibration'].batches(self.spec, self.data).batches(),
                self.bytes
            )
            result = ensemble_metrics(caches[:1], [1])
            for key in ('val_loss', 'val_bpb'):
                torch.testing.assert_close(
                    torch.tensor(result[key]), torch.tensor(expected[key]), rtol=1e-5, atol=1e-6
                )
            self.assertEqual(
                caches[0].metadata['batches_sha256'], caches[1].metadata['batches_sha256']
            )
            fit_ensemble(caches)
            # A second file from the same architecture/run is also a valid snapshot.
            with torch.no_grad():
                next(models[0].parameters()).add_(0.01)
            snapshot = self.member(Path(tmp) / 'snapshot.pt', models[0], 'snapshot')
            fit_ensemble(
                [
                    caches[0],
                    cache_checkpoint(
                        snapshot,
                        self.datasets['calibration'],
                        self.data,
                        self.bytes,
                        self.contract,
                        role='calibration'
                    )
                ]
            )
            Path(members[0].path).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                cache_checkpoint(
                    members[0],
                    self.datasets['calibration'],
                    self.data,
                    self.bytes,
                    self.contract,
                    role='calibration'
                )

    def test_restore_mixed_modes_weights_grad_flags_after_forward_exception_and_hash_all_inputs(
        self
    ):
        model = build_gpt(self.spec).train()
        model.blocks[0].eval()
        next(model.parameters()).requires_grad_(False)
        modes = [m.training for m in model.modules()]
        parameters = [(p.clone(), p.requires_grad) for p in model.parameters()]
        batches = list(self.datasets['calibration'].batches(self.spec, self.data).batches())
        original = _collect(model, batches, self.bytes, self.contract)
        from slowrun.training.trainer import normalise_batch
        for key in ('tokens', 'targets', 'loss_mask', 'positions', 'document_ids'):
            changed = [{k: v.clone() for k, v in normalise_batch(b).items()} for b in batches]
            if key == 'loss_mask':
                changed[0][key] = torch.ones_like(changed[0]['targets'], dtype=torch.bool)
            elif key == 'positions':
                changed[0][key] = torch.arange(16).expand_as(changed[0]['tokens']).clone()
            else:
                changed[0][key][0, 0] += 1
            hashed = _collect(model, changed, self.bytes, self.contract)
            self.assertNotEqual(hashed[3], original[3])
        with patch.object(model, 'forward', side_effect=RuntimeError('deliberate')):
            with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                _collect(model, batches, self.bytes, self.contract)

        self.assertEqual([m.training for m in model.modules()], modes)
        for p, (value, grad) in zip(model.parameters(), parameters):
            torch.testing.assert_close(p, value, rtol=0, atol=0)
            self.assertEqual(p.requires_grad, grad)

    def test_incompatible_context_windows_precision_bytes_and_load_failure_restore_rng(self):
        variants = [
            replace(self.spec, context_length=8),
            replace(
                self.spec,
                block=replace(
                    self.spec.block,
                    attention=replace(
                        self.spec.block.attention,
                        windows=S.WindowPattern(pattern='S', short_fraction=0.5, last_full=False)
                    )
                )
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, spec in enumerate(variants):
                member = self.member(Path(tmp) / f'{i}.pt', build_gpt(spec), str(i))
                with self.assertRaisesRegex(ValueError, 'full windows'):
                    cache_checkpoint(
                        member,
                        self.datasets['calibration'],
                        self.data,
                        self.bytes,
                        self.contract,
                        role='calibration'
                    )
            member = self.member(Path(tmp) / 'normal.pt', build_gpt(self.spec))
            with self.assertRaises(ValueError):
                cache_checkpoint(
                    member,
                    self.datasets['calibration'],
                    self.data,
                    self.bytes * 2,
                    self.contract,
                    role='calibration'
                )
            rng = torch.get_rng_state().clone()

            def failure(*args, **kwargs):
                torch.rand(4)
                raise RuntimeError('load failed')

            with patch('slowrun.evaluation.ensembles.load_model', side_effect=failure):
                with self.assertRaisesRegex(RuntimeError, 'load failed'):
                    cache_checkpoint(
                        member,
                        self.datasets['calibration'],
                        self.data,
                        self.bytes,
                        self.contract,
                        role='calibration'
                    )
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))


class EnsembleExampleTests(unittest.TestCase):

    def test_dry_run_freezes_both_members_and_pipeline_saves_weights_before_report(self):
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            'checkpoint_example', root / 'examples/checkpoint_ensemble_study.py'
        )
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'diagnostic'
            with patch(
                'slowrun.models.build_gpt', side_effect=AssertionError('Dry run allocated a model')
            ):
                protocols, datasets, counts = example.freeze_members(output, root)
            self.assertEqual([p.to_dict()['seed'] for p in protocols.values()], [42, 43])
            for name, p in protocols.items():
                directory = output / name / 'run'
                directory.mkdir()
                save_model(directory / 'live.pt', build_gpt(S.from_dict(p.to_dict()['model'])))
                example.write(
                    directory / 'artifacts.json', {'final_serialization_and_hashing_seconds': 0.0}
                )
            original = example.cache_checkpoint

            def guard(*args, **kwargs):
                if kwargs['role'] == 'report':
                    self.assertTrue((output / 'uniform_selection.json').exists())
                    self.assertTrue((output / 'fitted_selection.json').exists())
                return original(*args, **kwargs)

            results = {
                name: {
                    'timings': {
                        'wall_through_scoring_seconds': 0.0
                    }
                }
                for name in protocols
            }
            with patch.object(example, 'cache_checkpoint', side_effect=guard):
                result = example.run_ensemble(output, root, protocols, datasets, counts, results)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(len(result['caches']), 4)
            self.assertEqual(set(result['report_metrics']), {'uniform', 'fitted'})
            manifest = json.loads((output / 'artifacts.json').read_text())
            from slowrun.data.io import sha256_file
            self.assertTrue(
                all(
                    sha256_file(output / path) == digest
                    for path, digest in manifest['sha256'].items()
                )
            )


if __name__ == '__main__':
    unittest.main()
