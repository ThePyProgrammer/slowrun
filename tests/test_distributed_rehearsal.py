"""End-to-end CPU evidence rehearsal, including real failed-worker retries."""

import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist

from slowrun.distributed.rehearsal import launch_cpu_plan, prepare_rehearsal, run_rehearsal

ROOT = Path(__file__).resolve().parents[1]


def wait_for_termination(rank):
    mp.Event().wait()


def fail_one_worker(rank):
    if rank == 0:
        raise RuntimeError('injected worker failure')
    wait_for_termination(rank)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
class DistributedRehearsalTests(unittest.TestCase):

    def test_calibrate_confirm_and_retry_without_overwriting_failed_attempts(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'rehearsal'
            prepare_rehearsal(output, repository=ROOT)
            baseline = output / 'plans/calibration/baseline'
            timed = baseline / 'attempts/0001'
            failed = baseline / 'attempts/0002'
            timed_ledger = launch_cpu_plan(
                baseline / 'plan.json',
                timed,
                repository=ROOT,
                timeout_seconds=0.25,
                worker_hook=wait_for_termination
            )
            failed_ledger = launch_cpu_plan(
                baseline / 'plan.json',
                failed,
                repository=ROOT,
                timeout_seconds=90,
                worker_hook=fail_one_worker
            )
            self.assertEqual(timed_ledger['status'], 'timed_out')
            self.assertEqual(failed_ledger['status'], 'failed')
            self.assertIn('injected worker failure', (failed / 'rank0.log').read_text())
            for attempt in (timed, failed):
                self.assertTrue((attempt / 'rank1.log').is_file())
                self.assertFalse((attempt / 'run/result.json').exists())

            result = run_rehearsal(output, repository=ROOT)
            self.assertEqual(result, run_rehearsal(output, repository=ROOT))
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(read_json(timed / 'launcher.json'), timed_ledger)
            self.assertEqual(read_json(failed / 'launcher.json'), failed_ledger)
            self.assertEqual(
                result['selection']['calibration']['baseline']['attempt'],
                'plans/calibration/baseline/attempts/0003'
            )
            self.assertEqual(
                set(result['selection']['calibration']), {'baseline', 'iha', 'stochastic_depth'}
            )
            self.assertEqual(set(result['report']), {'baseline', result['selection']['selected']})
            for split, cells in (
                ('calibration', result['selection']['calibration']), ('report', result['report'])
            ):
                for cell in cells.values():
                    rank = read_json(output / cell['attempt'] / 'run/rank0.json')
                    self.assertIn(f'{split}_metrics', rank)
                    self.assertNotIn(
                        f"{'calibration' if split == 'report' else 'report'}_metrics", rank
                    )
                    self.assertEqual(rank['applied_updates'], 4)

            completed = output / result['selection']['calibration']['baseline']['attempt']
            shard = completed / 'run/checkpoint/optimizer_rank1.pt'
            shard.rename(shard.with_suffix('.saved'))
            with self.assertRaisesRegex(
                ValueError, 'artifact is missing or changed:.*optimizer_rank1'
            ):
                run_rehearsal(output, repository=ROOT)
            self.assertFalse((baseline / 'attempts/0004').exists())
