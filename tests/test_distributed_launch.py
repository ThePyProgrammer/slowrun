"""Exercise transfer integrity and the real offline process launch path."""

import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from slowrun.data.io import sha256_file
from slowrun.distributed.h100_inputs import stage_h100_inputs, verify_h100_inputs
from slowrun.distributed.launch import launch_attempt
from slowrun.distributed.plan import diagnostic_request, freeze_plan, write_json
from slowrun.distributed.preflight import freeze_preflight
from slowrun.experiment import RuntimeSpec

ROOT = Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):

    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_dry_launch_verifies_inputs_and_failed_attempt_can_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request, _ = diagnostic_request(root / 'inputs', repository=ROOT)
            request.update(max_wall_seconds=1, max_steps=1, score_training_cache=False)
            freeze_plan(root / 'plan', request, repository=ROOT)
            path = root / 'plan/plan.json'
            attempt = root / 'attempts/01'
            preview = launch_attempt(path, attempt, repository=ROOT)
            self.assertEqual(preview['status'], 'dry_run')
            self.assertEqual([worker['env']['RANK'] for worker in preview['workers']], ['0', '1'])
            self.assertFalse(attempt.exists())
            command = [sys.executable, '-c', 'from time import sleep\nprint("started")\nsleep(30)']
            with patch('slowrun.distributed.launch._command', return_value=command):
                expired = launch_attempt(path, attempt, repository=ROOT, start=True)
            self.assertEqual(expired['status'], 'timed_out')
            self.assertTrue(all(code is not None for code in expired['exit_codes']))
            self.assertIn('started', (attempt / 'worker0.log').read_text(encoding='utf-8'))
            with self.assertRaises(FileExistsError):
                launch_attempt(path, attempt, repository=ROOT, start=True)
            ledger = (attempt / 'launcher.json').read_bytes()
            with patch(
                'slowrun.distributed.launch._command',
                return_value=[sys.executable, '-c', 'raise SystemExit(2)']
            ):
                failed = launch_attempt(path, root / 'attempts/02', repository=ROOT, start=True)
            self.assertEqual(failed['status'], 'failed')
            self.assertIn(2, failed['exit_codes'])
            self.assertEqual((attempt / 'launcher.json').read_bytes(), ledger)
            Path(request['caches']['train']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'input cache changed'):
                launch_attempt(path, root / 'attempts/03', repository=ROOT)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux scheduler signal handling')
    def test_scheduler_sigterm_stops_workers_and_records_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request, _ = diagnostic_request(root / 'inputs', repository=ROOT)
            freeze_plan(root / 'plan', request, repository=ROOT)
            attempt = root / 'cancelled'
            worker = 'import subprocess, sys, time\n' \
                     'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n' \
                     'print(child.pid, flush=True)\ntime.sleep(30)'
            supervisor = '''
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from slowrun.distributed.launch import launch_attempt
torch.set_num_threads(1)
with patch('slowrun.distributed.launch._command', return_value=[sys.executable, '-c', sys.argv[3]]):
    result = launch_attempt(sys.argv[1], sys.argv[2], repository=Path.cwd(), start=True)
raise SystemExit(result['status'] != 'interrupted')
'''
            with subprocess.Popen(
                [
                    sys.executable, '-c', supervisor,
                    str(root / 'plan/plan.json'),
                    str(attempt), worker
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            ) as process:
                try:
                    logs = [attempt / f'worker{rank}.log' for rank in range(2)]
                    deadline = perf_counter() + 15
                    while not all(path.is_file() and path.stat().st_size for path in logs):
                        if process.poll() is not None or perf_counter() >= deadline:
                            self.fail('Supervisor did not start both rank workers')
                        sleep(.05)
                    children = [int(path.read_text().strip()) for path in logs]
                    process.send_signal(signal.SIGTERM)
                    output, _ = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, output)
                finally:
                    if process.poll() is None:
                        process.kill()
            receipt = json.loads((attempt / 'launcher.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['status'], 'interrupted')
            self.assertEqual(receipt['exit_codes'], [-signal.SIGKILL] * 2)
            for child in children:
                stat = Path(f'/proc/{child}/stat')
                # A killed grandchild can remain a zombie until the host reaps it.
                try:
                    state = stat.read_text().rsplit(')', 1)[1].split()[0]
                except FileNotFoundError:
                    continue
                self.assertIn(state, ('X', 'Z'))

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_supervised_workers_keep_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request, _ = diagnostic_request(root / 'inputs', repository=ROOT)
            request.update(max_steps=1, score_training_cache=False)
            freeze_plan(root / 'plan', request, repository=ROOT)
            attempt = root / 'attempt'
            result = launch_attempt(root / 'plan/plan.json', attempt, repository=ROOT, start=True)
            log = (attempt / 'worker0.log').read_text(encoding='utf-8')
            self.assertEqual(result['status'], 'complete', log)
            self.assertEqual(result['exit_codes'], [0, 0])
            self.assertEqual(
                result['artifact_sha256']['result.json'], sha256_file(attempt / 'run/result.json')
            )
            self.assertEqual(
                result['artifact_sha256']['artifacts.json'],
                sha256_file(attempt / 'run/artifacts.json')
            )

            freeze_preflight(
                root / 'preflight',
                repository=ROOT,
                request=dict(
                    runtime=vars(RuntimeSpec()),
                    world_size=2,
                    batch_size=2,
                    steps=1,
                    seed=42,
                    schedule_updates=100,
                    fp8=False,
                    full_size=False,
                    rtol=1e-3,
                    atol=5e-4,
                    max_wall_seconds=90
                )
            )
            attempt = root / 'preflight-attempt'
            result = launch_attempt(
                root / 'preflight/preflight.json',
                attempt,
                repository=ROOT,
                preflight=True,
                start=True
            )
            log = (attempt / 'worker0.log').read_text(encoding='utf-8')
            self.assertEqual(result['status'], 'complete', log)
            self.assertEqual(set(result['artifact_sha256']), {'rank0.json', 'rank1.json'})

    def test_bundle_is_relocatable_and_rejects_mismatched_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = {}
            for name in ('train.pt', 'report.pt', 'byte_counts.pt', 'encoder.json', 'vocab.bpe'):
                source = root / name
                source.write_text(name, encoding='utf-8')
                assets[name] = sha256_file(source)
            inputs = root / 'inputs.json'
            write_json(
                inputs,
                dict(
                    tokenizer_provenance=dict(
                        assets_sha256={
                            name: assets[name]
                            for name in ('encoder.json', 'vocab.bpe')
                        }
                    ),
                    dataset_provenance={
                        role: dict(file_sha256=assets[f'{role}.pt'])
                        for role in ('train', 'report')
                    },
                    caches={role: str(root / f'{role}.pt')
                            for role in ('train', 'report')},
                    byte_counts=str(root / 'byte_counts.pt'),
                    byte_counts_sha256=assets['byte_counts.pt'],
                    batch_size=32,
                    world_size=8,
                    context_length=2048,
                    epochs=15,
                    accumulation_steps=1,
                    total_batch_tokens=524288,
                    manifest_sha256='fixture',
                    expected_updates=2850,
                    complete_global_microbatches_per_epoch=dict(train=190, report=19)
                )
            )
            with patch(
                'slowrun.distributed.h100_inputs.GPT2_ASSETS',
                {name: assets[name]
                 for name in ('encoder.json', 'vocab.bpe')}
            ):
                manifest = stage_h100_inputs(inputs, root, root / 'bundle')
            transferred = (root / 'bundle').rename(root / 'transferred')
            output = root / 'request.json'
            verify_h100_inputs(
                transferred, expected_sha256=manifest['sha256'], request_output=output
            )
            draft = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(Path(draft['caches']['train']), transferred / 'fineweb/train.pt')
            self.assertIsNone(draft['max_wall_seconds'])
            self.assertFalse(draft['score_training_cache'])
            self.assertNotIn(str(root), (transferred / 'bundle.json').read_text(encoding='utf-8'))
            with self.assertRaisesRegex(ValueError, 'bundle identity'):
                verify_h100_inputs(transferred, expected_sha256='0' * 64)
            (transferred / 'fineweb/train.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Missing or changed local asset'):
                verify_h100_inputs(transferred, expected_sha256=manifest['sha256'])
