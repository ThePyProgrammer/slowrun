"""Offline coverage for source preflight, campaign stage gates and timed stops."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from slowrun.data.io import sha256_file
from slowrun.distributed.campaign import (
    freeze_campaign, freeze_campaign_cell, launch_campaign_cell, report_campaign, select_campaign
)
from slowrun.distributed.collectives import DistributedError
from slowrun.distributed.plan import diagnostic_request, freeze_plan, require_h100, write_json
from slowrun.distributed.preflight import _reference_loss, freeze_preflight, run_preflight
from slowrun.distributed.run import run_plan
from slowrun.experiment import RuntimeSpec
from slowrun.studies import content_hash
from slowrun.training.config import ObjectiveSpec
from test_distributed import launch_workers

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def preflight_worker(rank, folder):
    torch.set_num_threads(1)
    folder = Path(folder)
    run_preflight(
        folder / 'preflight.json',
        repository=ROOT,
        rank=rank,
        world_size=2,
        local_rank=rank,
        init_method=(folder / 'rendezvous').as_uri()
    )


def timed_worker(rank, folder):
    from time import perf_counter

    torch.set_num_threads(1)
    folder = Path(folder)
    counter = 0

    def clock():
        # Change elapsed time only when the slow rank checks the training boundary.
        import sys
        nonlocal counter
        if rank == 1 and sys._getframe(1).f_code.co_name == 'budget_stop':
            counter += 1
            if counter > 1:
                return perf_counter() + 30
        return perf_counter()

    with patch('slowrun.distributed.run.perf_counter', new=clock):
        outcome = run_plan(
            folder / 'plan.json',
            repository=ROOT,
            rank=rank,
            world_size=2,
            local_rank=rank,
            init_method=(folder / 'rendezvous').as_uri()
        )
    assert outcome['training_stop_reason'] == 'training_budget'


def record_cell(root, name, cell, code, score, *, hardware=None, supervised=False):
    """Make a deterministic result fixture bound to its exact cell request."""
    folder = root / name
    attempt = folder / 'attempts/01' if supervised else folder
    run = attempt / 'run'
    (run / 'checkpoint').mkdir(parents=True)
    plan = dict(
        code=code,
        request=cell['request'],
        hardware=hardware if hardware is not None else {'devices': ['CPU', 'CPU']}
    )
    digest = content_hash(plan)
    write_json(folder / 'plan.json', dict(plan=plan, plan_sha256=digest))
    split = cell['request']['evaluation_split']
    metrics = dict(val_loss=score, val_bpb=score * 1.4, evaluated_tokens=64, evaluated_bytes=64)
    rank = dict(
        status='complete',
        applied_updates=cell['request']['max_steps'] or 3,
        training_seconds=1,
        wall_seconds=2,
        **{f'{split}_metrics': metrics}
    )
    write_json(run / 'result.json', dict(status='complete', plan_sha256=digest, ranks=[rank, rank]))
    write_json(run / 'checkpoint/manifest.json', {})
    (run / 'checkpoint/weights.pt').write_bytes(b'weights fixture')
    write_json(
        run / 'artifacts.json',
        dict(
            sha256={
                rel: sha256_file(run / rel)
                for rel in ('result.json', 'checkpoint/manifest.json', 'checkpoint/weights.pt')
            }
        )
    )
    if supervised:
        write_json(
            attempt / 'launcher.json',
            dict(
                status='complete',
                plan_sha256=digest,
                artifact_sha256={
                    name: sha256_file(run / name)
                    for name in ('result.json', 'artifacts.json')
                }
            )
        )


class H100PreparationTests(unittest.TestCase):

    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_fp8_reference_averages_token_losses_at_the_frozen_schedule_position(self):
        objective = ObjectiveSpec(kind='mtp', backend='fp8')
        tokens = torch.tensor([[3, 5, 7]])
        targets = torch.tensor([[5, 7, 2]])
        unreduced = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

        def source(x, y, *, num_iterations, mtp_weights):
            self.assertIs(x, tokens)
            self.assertIs(y, targets)
            self.assertEqual(num_iterations, 2)
            # Both auxiliary weights remain active after two updates of the full schedule.
            torch.testing.assert_close(
                mtp_weights,
                torch.tensor([1.0, 0.5, 0.25 * (1 - (2 / 2850) / (objective.anneal_fraction / 2))])
            )
            return unreduced

        loss = _reference_loss(source, objective, tokens, targets, passes=2, step=2, horizon=2850)
        self.assertEqual(loss.item(), 2.0)
        loss.backward()
        torch.testing.assert_close(unreduced.grad, torch.full((3, ), 1 / 3))

    def test_hardware_campaign_requires_eight_h100_devices(self):
        require_h100({'devices': ['NVIDIA H100-SXM5-80GB'] * 8})
        with self.assertRaisesRegex(ValueError, 'eight NVIDIA H100'):
            require_h100({'devices': ['NVIDIA H100 80GB HBM3'] * 7 + ['NVIDIA A100-SXM4-80GB']})

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_source_model_and_reference_optimizer_across_two_ranks(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'preflight'
            freeze_preflight(
                output,
                repository=ROOT,
                request=dict(
                    runtime=vars(RuntimeSpec()),
                    world_size=2,
                    batch_size=2,
                    steps=3,
                    seed=42,
                    schedule_updates=100,
                    fp8=False,
                    full_size=False,
                    rtol=1e-3,
                    atol=5e-4,
                    max_wall_seconds=120,
                )
            )
            launch_workers(preflight_worker, output, timeout=120)
            digests = set()
            for rank in range(2):
                result = read(output / 'preflight_run' / f'rank{rank}.json')
                digests.add(result['replica_sha256'])
                self.assertEqual(result['status'], 'complete')
                self.assertEqual([row['step'] for row in result['updates']], [1, 2, 3])
                self.assertEqual(
                    set(result['updates'][-1]['max_abs']),
                    {'predictions', 'loss', 'gradients', 'optimizer_state', 'weights'}
                )
            self.assertEqual(len(digests), 1)

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_preflight_rejects_overrun_on_the_final_update(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'preflight'
            freeze_preflight(
                output,
                repository=ROOT,
                request=dict(
                    runtime=vars(RuntimeSpec()),
                    world_size=1,
                    batch_size=2,
                    steps=1,
                    seed=42,
                    schedule_updates=100,
                    fp8=False,
                    full_size=False,
                    rtol=1e-3,
                    atol=5e-4,
                    max_wall_seconds=5
                )
            )
            with patch(
                'slowrun.distributed.preflight.compare_in_group', return_value={'updates': []}
            ), patch('slowrun.distributed.preflight.perf_counter', side_effect=(0, 1, 6, 6)):
                with self.assertRaisesRegex(DistributedError, 'preflight final budget'):
                    run_preflight(output / 'preflight.json', repository=ROOT)
            result = read(output / 'preflight_run/rank0.json')
            self.assertEqual(result['status'], 'failed')
            self.assertGreater(result['wall_seconds'], 5)

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_planned_time_stop_uses_one_rank_signal_and_keeps_a_complete_result(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request, _ = diagnostic_request(root / 'inputs', repository=ROOT)
            request.update(
                training_budget=dict(seconds=20, step_reserve_seconds=1),
                score_training_cache=False
            )
            plan = freeze_plan(root / 'job', request, repository=ROOT)
            self.assertIsNone(plan['expected_updates'])
            launch_workers(timed_worker, root / 'job', timeout=90)
            result = read(root / 'job/run/result.json')
            self.assertEqual(result['status'], 'complete')
            self.assertEqual([row['applied_updates'] for row in result['ranks']], [1, 1])
            self.assertEqual(
                [row['training_stop_reason'] for row in result['ranks']],
                ['training_budget', 'training_budget']
            )

    def test_campaign_has_matched_controls_and_gates_report_on_frozen_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            screen, _ = diagnostic_request(root / 'inputs', repository=ROOT, calibration=True)
            screen['training']['objective']['kind'] = 'mtp'
            report = deepcopy(screen)
            for field in ('caches', 'dataset_provenance'):
                del report[field]['calibration']
            path = root / 'campaign.json'
            protocol = freeze_campaign(
                path,
                dict(
                    screen_request=screen,
                    report_request=report,
                    screen_seed=12,
                    report_seeds=[21, 22, 23],
                    screen_updates=4,
                    report_updates=6,
                    training_budget=dict(seconds=2, step_reserve_seconds=.25),
                    protected_token_ids=[],
                    authorized_campaign_seconds=250
                ),
                repository=ROOT
            )
            self.assertEqual(len(protocol['cells']), 70)
            key = 'updates-21-iha'
            with self.assertRaisesRegex(ValueError, 'require the frozen selection'):
                freeze_campaign_cell(path, key, root / 'blocked', repository=ROOT)

            dispatch_root = root / 'dispatch'
            cell_name = 'screen-12-base-ce'
            freeze_campaign_cell(path, cell_name, dispatch_root / cell_name, repository=ROOT)
            scheduler = root / 'scheduler.json'
            accounting = dict(
                campaign_sha256=content_hash(protocol),
                attempt_wall_seconds={},
                other_wall_seconds=10
            )
            scheduler.write_text(json.dumps(accounting), encoding='utf-8')

            def dispatch(start=False):
                return launch_campaign_cell(
                    path, cell_name, dispatch_root, '03', scheduler, repository=ROOT, start=start
                )

            preview = dispatch()
            self.assertEqual(preview['status'], 'dry_run')
            self.assertFalse((dispatch_root / cell_name / 'attempts').exists())
            lock = dispatch_root / '.launch-lock'
            lock.mkdir()
            with self.assertRaises(FileExistsError):
                dispatch(start=True)
            lock.rmdir()

            attempts = dispatch_root / cell_name / 'attempts'
            (attempts / '01').mkdir(parents=True)
            write_json(
                attempts / '01/launcher.json', dict(status='timed_out', process_wall_seconds=22)
            )
            (attempts / '02').mkdir()
            with self.assertRaisesRegex(ValueError, 'Missing scheduler wall'):
                dispatch()
            for seconds, message in ((21, 'below recorded process wall'), (60, 'cannot cover')):
                accounting['attempt_wall_seconds'] = {
                    f'{cell_name}/01': seconds,
                    f'{cell_name}/02': 5
                }
                scheduler.write_text(json.dumps(accounting), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    dispatch()
            accounting['attempt_wall_seconds'][f'{cell_name}/01'] = 23
            scheduler.write_text(json.dumps(accounting), encoding='utf-8')
            self.assertEqual(
                dispatch()['campaign_budget']['scheduler_wall_seconds_before_launch'], 38
            )
            write_json(
                attempts / '02/launcher.json',
                dict(
                    status='interrupted',
                    process_wall_seconds=4,
                    wall_seconds=4.5,
                    campaign_budget=dict(
                        campaign_sha256=accounting['campaign_sha256'],
                        scheduler_wall_seconds_before_launch=35
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, 'below already recorded campaign wall'):
                dispatch()
            accounting['other_wall_seconds'] = 12
            scheduler.write_text(json.dumps(accounting), encoding='utf-8')
            self.assertEqual(
                dispatch()['campaign_budget']['scheduler_wall_seconds_before_launch'], 40
            )

            for name, cell in protocol['cells'].items():
                if cell['mode'] == 'screen':
                    score = 1.5 if cell['variant'] in ('iha', 'corrupt-ce-05') else 2.0
                    record_cell(
                        root / 'screen',
                        name,
                        cell,
                        protocol['code'],
                        score,
                        supervised=name == cell_name
                    )
                    hardware = {
                        'devices': ['CPU', 'CPU'],
                        'test_host': 'different'
                    } if cell['variant'] == 'iha' else None
                    record_cell(
                        root / 'mixed', name, cell, protocol['code'], score, hardware=hardware
                    )
            with self.assertRaisesRegex(ValueError, 'different frozen hardware fingerprints'):
                select_campaign(path, root / 'mixed', root / 'invalid.json', repository=ROOT)
            selection = root / 'selection.json'
            chosen = select_campaign(path, root / 'screen', selection, repository=ROOT)
            self.assertEqual(chosen['selected'], {'iha': 'iha', 'corruption': 'corrupt-ce-05'})
            with self.assertRaisesRegex(ValueError, 'outside the frozen selection'):
                freeze_campaign_cell(
                    path,
                    'updates-21-depth-025',
                    root / 'blocked',
                    repository=ROOT,
                    selection=selection,
                    screening_results=root / 'screen'
                )
            weights = root / 'screen/screen-12-base-mtp/run/checkpoint/weights.pt'
            original_weights = weights.read_bytes()
            weights.write_bytes(b'changed checkpoint')
            plan = freeze_campaign_cell(
                path,
                key,
                root / 'selected',
                repository=ROOT,
                selection=selection,
                screening_results=root / 'screen'
            )
            self.assertEqual(plan['expected_updates'], 6)
            self.assertEqual(plan['request']['evaluation_split'], 'report')
            with self.assertRaisesRegex(
                ValueError, 'artifact is missing or changed: checkpoint/weights.pt'
            ):
                report_campaign(
                    path,
                    selection,
                    root / 'screen',
                    root / 'report',
                    root / 'summary.json',
                    repository=ROOT
                )
            weights.write_bytes(original_weights)
            manifest = weights.parent.parent / 'artifacts.json'
            original_manifest = manifest.read_bytes()
            manifest.write_bytes(original_manifest + b'\n')
            with self.assertRaisesRegex(ValueError, 'Frozen selection differs'):
                freeze_campaign_cell(
                    path,
                    key,
                    root / 'changed-inventory',
                    repository=ROOT,
                    selection=selection,
                    screening_results=root / 'screen'
                )
            manifest.write_bytes(original_manifest)

            for name, cell in protocol['cells'].items():
                if cell['mode'] != 'screen' and cell['variant'] in (
                    'iha', 'corrupt-ce-05', 'base-ce', 'base-mtp'
                ):
                    score = 1.9 if cell['variant'] == 'iha' else 2.0
                    record_cell(root / 'report', name, cell, protocol['code'], score)
            failed = root / 'report/updates-21-iha/attempts/01'
            failed.mkdir(parents=True)
            write_json(failed / 'rank0.json', dict(status='failed', wall_seconds=3))
            (failed / 'rank1.json').write_text('{"status":', encoding='utf-8')
            result = report_campaign(
                path,
                selection,
                root / 'screen',
                root / 'report',
                root / 'summary.json',
                repository=ROOT
            )
            self.assertEqual(len(result['cells']), 24)
            self.assertEqual(result['observed_rank_wall_seconds'], 71)
            self.assertEqual(
                result['cells']['updates-21-iha']['incomplete_attempts'][0]['rank_status'],
                ['failed']
            )
            self.assertEqual(
                result['cells']['updates-21-iha']['incomplete_attempts'][0]['partial_rank_records'],
                ['rank1.json']
            )
            self.assertTrue(result['effects']['iha']['promotion_rule_met'])
            self.assertFalse(result['effects']['corruption']['promotion_rule_met'])
            self.assertEqual(
                result['effects']['corruption']['time']['pairs'][0]['baseline'], 'time-21-base-ce'
            )
