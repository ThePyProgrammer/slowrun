"""Frozen source-runner launch, cache/code guards and recorded learning evidence."""

import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist

from slowrun.data.io import sha256_file
from slowrun.distributed.plan import diagnostic_request, freeze_diagnostic, freeze_plan, load_plan
from slowrun.distributed.run import run_plan
from slowrun.studies import content_hash
from slowrun.studies.protocol import tensor_identity
from test_distributed import launch_workers

ROOT = Path(__file__).resolve().parents[1]


def plan_worker(rank, folder):
    torch.set_num_threads(1)
    folder = Path(folder)
    run_plan(
        folder / 'plan.json',
        repository=ROOT,
        rank=rank,
        world_size=2,
        local_rank=rank,
        init_method=(folder / 'rendezvous').as_uri()
    )
    (folder / f'teardown{rank}.txt').write_text(str(not dist.is_initialized()))


class DistributedPlanTests(unittest.TestCase):

    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_frozen_split_identity_rejects_duplicates_overlap_and_missing_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            request, _ = diagnostic_request(folder / 'inputs', repository=ROOT, calibration=True)
            duplicate = deepcopy(request)
            duplicate['caches']['report'] = request['caches']['train']
            duplicate['dataset_provenance']['report'] = dict(
                request['dataset_provenance']['train'], start_token=10_000
            )
            with self.assertRaisesRegex(ValueError, 'must not overlap'):
                freeze_plan(folder / 'duplicate', duplicate, repository=ROOT)

            converted = torch.load(request['caches']['train'], weights_only=True)
            converted['tokens'] = converted['tokens'].int()
            converted_path = folder / 'reencoded.pt'
            torch.save(converted, converted_path)
            duplicate['caches']['report'] = str(converted_path)
            duplicate['dataset_provenance']['report']['tokens_sha256'] = tensor_identity(
                converted['tokens']
            )['sha256']
            with self.assertRaisesRegex(ValueError, 'must not overlap'):
                freeze_plan(folder / 'duplicate_reencoded', duplicate, repository=ROOT)
            for case, mutate, message in (
                (
                    'overlap',
                    lambda req: req['dataset_provenance']['calibration'].update(start_token=1),
                    'must not overlap'
                ),
                ('tokenizer', lambda req: req.pop('tokenizer_provenance'), 'Tokenizer provenance'),
                ('dataset', lambda req: req.pop('dataset_provenance'), 'Dataset provenance'), (
                    'wrong-data',
                    lambda req: req['dataset_provenance']['report'].update(unique_tokens=1),
                    'differs from the actual'
                )
            ):
                with self.subTest(case=case):
                    rejected = deepcopy(request)
                    mutate(rejected)
                    output = folder / case
                    with self.assertRaisesRegex(ValueError, message):
                        freeze_plan(output, rejected, repository=ROOT)
                    self.assertFalse((output / 'plan.json').exists())

    def test_full_dry_plan_cache_and_code_tampering_fail_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'plan'
            plan = freeze_diagnostic(folder, repository=ROOT)
            self.assertEqual(plan, load_plan(folder / 'plan.json', repository=ROOT))
            self.assertEqual(plan['nominal_updates'], 18)
            self.assertFalse((folder / 'run').exists())
            self.assertFalse(dist.is_initialized())
            envelope = json.loads((folder / 'plan.json').read_text())
            envelope['plan']['training']['epochs'] = 7
            (folder / 'plan.json').write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, 'plan changed'):
                load_plan(folder / 'plan.json', repository=ROOT)
            envelope['plan'] = plan
            envelope['plan_sha256'] = content_hash(plan)
            (folder / 'plan.json').write_text(json.dumps(envelope))
            cache = Path(plan['caches']['train']['path'])
            cache.write_bytes(cache.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'cache changed'):
                load_plan(folder / 'plan.json', repository=ROOT)

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_recorded_two_rank_source_stream_learns_and_retains_complete_manifests(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'plan'
            plan = freeze_diagnostic(folder, repository=ROOT)
            launch_workers(plan_worker, folder, timeout=75)
            result = json.loads((folder / 'run/result.json').read_text())
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['plan_sha256'], content_hash(plan))
            for rank, row in enumerate(result['ranks']):
                self.assertEqual(row['applied_updates'], 18)
                self.assertTrue(row['learned'])
                self.assertEqual(row['input_token_presentations'], 2304)
                self.assertEqual(row['valid_training_targets'], 2304)
                self.assertEqual(row['microbatches'], 72)
                self.assertEqual(row['objective_calls'], 72)
                self.assertEqual((folder / f'teardown{rank}.txt').read_text(), 'True')
                self.assertEqual(
                    row['numerics'] if 'numerics' in row else row['history'][0]['numerics'],
                    'fp32_reference'
                )
            artifacts = json.loads((folder / 'run/artifacts.json').read_text())
            for name, digest in artifacts['sha256'].items():
                self.assertEqual(sha256_file(folder / 'run' / name), digest)
            checkpoint = json.loads((folder / 'run/checkpoint/manifest.json').read_text())
            self.assertFalse(checkpoint['complete_resume'])
            self.assertEqual(checkpoint['world_size'], 2)
            for name, digest in checkpoint['sha256'].items():
                self.assertEqual(sha256_file(folder / 'run/checkpoint' / name), digest)


if __name__ == '__main__':
    unittest.main()
