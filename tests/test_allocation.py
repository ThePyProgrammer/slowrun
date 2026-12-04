"""Independent toy enumeration, local fit references and provenance invariants."""

from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt, specs as S
from slowrun.studies import StudyProtocol
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.allocation import (
    UNITS, AllocationCell, AllocationRecord, CalibrationObservation, CalibrationScore,
    CostComponents, dense_work, parameter_count, fit_transfer, predict_hyperparameters, fit_runtime,
    predict_runtime, fit_loss, predict_loss, suggest_allocation
)


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def toy():
    cells = []
    observations = []
    scores = []
    for n, r in product((100, 400), (2, 8)):
        for lr, wd in product((0.5, 1.0), (0., 0.1)):
            cell = AllocationCell(
                f'{n}/{r}/{lr}/{wd}', f'{n}/{r}', n, r, lr, wd, 42, 'fitting', r * 1000,
                dense_work(n, r * 1000), 'a' * 64, 'b' * 64
            ).validate()
            # Joint optimum moves with N; epochs control loss, not HPs here.
            opt_lr = 0.5 if n == 100 else 1.0
            value = 3 - 0.2 * math.log(n / 100) - 0.1 * math.log(r / 2) + (
                math.log(lr / opt_lr)
            ) ** 2 + wd ** 2
            cells.append(cell)
            observations.append(
                CalibrationObservation(cell, value, 1 + cell.work_flops / 1e7, 'c' * 64, 'd' * 64)
            )
        for m in (1, 2):
            scores.append(
                CalibrationScore(
                    n, r, m, 3 - 0.2 * math.log(n / 100) - 0.1 * math.log(r / 2) - 0.3 *
                    (1 - 1 / m), 'b' * 64, 'c' * 64
                )
            )
    return cells, observations, scores


class AllocationTests(unittest.TestCase):

    def test_exact_parameter_counts_include_padding_ties_without_rng_or_storage(self):
        for tied in (False, True):
            spec = S.GPT(
                vocab_size=17,
                width=16,
                depth=2,
                context_length=8,
                tie_embeddings=tied,
                block=S.Block(attention=S.Attention(heads=2))
            )
            rng = torch.get_rng_state().clone()
            count = parameter_count(spec)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            model = build_gpt(spec)
            self.assertEqual(count, sum(p.numel() for p in model.parameters()))
            # Non-embedding paper counts cannot be silently substituted.
            self.assertGreater(
                count,
                sum(
                    p.numel() for name, p in model.named_parameters() if name != 'embedding.weight'
                )
            )

        self.assertEqual(
            dense_work(
                10,
                20,
                recurrent_passes=2,
                objective_forwards=2,
                teacher_flops=7,
                auxiliary_flops=3
            ), 4810
        )
        for kwargs in (
            {
                'parameters': -1,
                'input_presentations': 2
            }, {
                'parameters': 1.0,
                'input_presentations': 2
            }, {
                'parameters': 1,
                'input_presentations': 2,
                'teacher_flops': -1
            }
        ):
            with self.assertRaises(ValueError):
                dense_work(**kwargs)

    def test_protocol_adapter_actual_counts_units_and_unsupported_work(self):
        protocol, datasets, _ = diagnostic_protocol(Path.cwd())
        count = parameter_count(S.from_dict(protocol.to_dict()['model']))
        cell = AllocationCell.from_protocol(
            'one', 'rung', protocol, datasets, phase='fitting', declared_parameters=count
        )

        self.assertEqual(cell.parameters, count)
        self.assertEqual(cell.input_presentations, 2304)
        for value in (count + 1, count / 1e6):
            with self.assertRaisesRegex(ValueError, 'parameter count'):
                AllocationCell.from_protocol(
                    'one', 'rung', protocol, datasets, phase='fitting', declared_parameters=value
                )
        for kwargs in (
            {
                'parameter_unit': 'millions'
            }, {
                'time_unit': 'milliseconds'
            }, {
                'work_unit': 'TFLOPs'
            }
        ):
            with self.assertRaises(ValueError):
                replace(cell, **kwargs).validate()
        raw = protocol.to_dict()
        raw['training']['meta']['every'] = 1
        with self.assertRaisesRegex(ValueError, 'plain CPU'):
            AllocationCell.from_protocol(
                'one', 'rung', StudyProtocol.from_dict(raw), datasets, phase='fitting'
            )
        raw = protocol.to_dict()
        raw['training']['attention_windows'] = dict(
            stages=[dict(start_update=0, short_window=4, long_window=8)], last_full=True
        )
        with self.assertRaisesRegex(ValueError, 'plain CPU'):
            AllocationCell.from_protocol(
                'one', 'rung', StudyProtocol.from_dict(raw), datasets, phase='fitting'
            )
        raw = protocol.to_dict()
        raw['training']['step_strategy'] = dict(kind='functional_sam', rho=0.05)
        with self.assertRaisesRegex(ValueError, 'plain CPU'):
            AllocationCell.from_protocol(
                'one', 'rung', StudyProtocol.from_dict(raw), datasets, phase='fitting'
            )

    def test_joint_transfer_runtime_and_loss_match_analytic_references(self):
        cells, obs, scores = toy()
        transfer = fit_transfer(obs, lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        runtime = fit_runtime(obs)
        loss = fit_loss(scores)
        n, r = 200, 4
        predicted = predict_hyperparameters(transfer, n, r)

        self.assertAlmostEqual(predicted['continuous_lr_multiplier'], math.sqrt(0.5), places=12)
        self.assertAlmostEqual(predicted['continuous_weight_decay'], 0, places=12)
        self.assertEqual(predicted['weight_decay'], 0)
        c = replace(cells[0], parameters=n, epochs=r, work_flops=dense_work(n, r * 1000))
        self.assertAlmostEqual(
            predict_runtime(runtime, c)['seconds'], 1 + c.work_flops / 1e7, places=12
        )
        self.assertAlmostEqual(
            predict_loss(loss, n, r, 2)['ce'],
            3 - 0.2 * math.log(2) - 0.1 * math.log(2) - 0.15,
            places=12
        )
        # Negative quality slopes are valid, negative physical costs are not.
        self.assertLess(loss.to_dict()['coefficients'][1], 0)
        payload = runtime.to_dict()
        payload['coefficients'][0] = -1
        with self.assertRaises(ValueError):
            predict_runtime(AllocationRecord.create(payload), c)

    def test_insufficient_rectangle_joint_grid_rank_and_range_rejected(self):
        cells, obs, scores = toy()
        with self.assertRaises(ValueError):
            fit_transfer(obs[:4], lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        with self.assertRaises(ValueError):
            fit_transfer(obs[:-1], lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        with self.assertRaises(ValueError):
            fit_runtime(obs[:4])
        with self.assertRaises(ValueError):
            fit_loss(scores[:-1])
        transfer = fit_transfer(obs, lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        runtime = fit_runtime(obs)
        loss = fit_loss(scores)
        for n, r in ((99, 2), (401, 2), (200, 9)):
            with self.assertRaises(ValueError):
                predict_hyperparameters(transfer, n, r)
        with self.assertRaises(ValueError):
            predict_loss(loss, 200, 4, 3)
        with self.assertRaises(ValueError):
            predict_runtime(runtime, replace(cells[0], work_flops=1e20))
        with self.assertRaises(ValueError):
            fit_runtime([replace(o, wall_seconds=-1) for o in obs])
        with self.assertRaises(ValueError):
            fit_transfer(
                [replace(obs[0], calibration_ce=float('nan')), *obs[1:]],
                lr_grid=[0.5, 1],
                decay_grid=[0, 0.1]
            )

    def test_report_and_heldout_traps_rejected_before_reading_values(self):

        class Trap:
            split_role = 'report'

            @property
            def cell(self):
                raise AssertionError('Report values accessed')

        class HeldoutTrap:
            split_role = 'calibration'
            cell = type('Heldout', (), {'phase': 'heldout'})()

            def validate(self):
                raise AssertionError('Held-out fit value accessed')

        for trap in (Trap(), HeldoutTrap()):
            with self.assertRaisesRegex(ValueError, 'fitting-rung'):
                fit_runtime([trap])
            with self.assertRaisesRegex(ValueError, 'fitting-rung'):
                fit_transfer([trap], lr_grid=[0.5, 1], decay_grid=[0, 0.1])

        class ScoreTrap:
            phase = 'heldout'

            @property
            def calibration_ce(self):
                raise AssertionError('Held-out score accessed')

        with self.assertRaisesRegex(ValueError, 'fitting-rung'):
            fit_loss([ScoreTrap()])

        class ReportCacheTrap:
            metadata = {'role': 'report'}

            def validate(self):
                raise AssertionError('Report tensor touched')

        with self.assertRaisesRegex(ValueError, 'calibration caches'):
            CalibrationObservation.from_cache(toy()[0][0], ReportCacheTrap(), wall_seconds=1)

    def test_exhaustive_reference_budget_ceiling_and_ledger(self):
        cells, obs, scores = toy()
        transfer = fit_transfer(obs, lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        runtime = fit_runtime(obs)
        loss = fit_loss(scores)
        extras = {
            (c.cell_id, m): CostComponents(0.1 * m, 0.05, 0.02, 0, 0)
            for c, m in product(cells, (1, 2))
        }
        for ceiling in (0.01, 1.39, 2.0, 5.0, 20):
            result = suggest_allocation(
                cells, [1, 2], transfer, runtime, loss, production_seconds=ceiling, extras=extras
            ).to_dict()
            reference = []
            for c, m in product(cells, (1, 2)):
                best_lr = 0.5 if c.parameters == 100 else 1
                if c.lr_multiplier != best_lr or c.weight_decay != 0:
                    continue
                cost = m * (1 + c.work_flops / 1e7) + 0.1 * m + 0.07
                ce = 3 - 0.2 * math.log(c.parameters / 100) - 0.1 * math.log(c.epochs / 2
                                                                             ) - 0.3 * (1 - 1 / m)
                if cost <= ceiling:
                    reference.append((ce, cost, f'{c.cell_id}/M{m}'))
            if reference:
                self.assertEqual(result['selected']['candidate_id'], min(reference)[2])
                self.assertLessEqual(result['selected']['predicted']['total_seconds'], ceiling)
            else:
                self.assertIsNone(result['selected'])
            self.assertEqual(len(result['ledger']), 32)
            self.assertTrue(all(row['measured'] is None for row in result['ledger']))
        with self.assertRaisesRegex(ValueError, 'contributions'):
            suggest_allocation(
                cells, [1, 2], transfer, runtime, loss, production_seconds=5, extras={}
            )
        extras[(cells[0].cell_id, 1)] = CostComponents(-1, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            suggest_allocation(
                cells, [1, 2], transfer, runtime, loss, production_seconds=5, extras=extras
            )

    def test_persistence_detaches_and_detects_tampering_contract_mismatch(self):
        cells, obs, scores = toy()
        runtime = fit_runtime(obs)
        copy = runtime.to_dict()
        copy['coefficients'][0] = 999

        self.assertNotEqual(runtime.to_dict()['coefficients'][0], 999)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fit.json'
            runtime.save(path)
            self.assertEqual(AllocationRecord.load(path), runtime)
            with self.assertRaises(FileExistsError):
                runtime.save(path)
            raw = json.loads(path.read_text())
            raw['record']['coefficients'][0] = 999
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, 'changed'):
                AllocationRecord.load(path)
        with self.assertRaisesRegex(ValueError, 'contract'):
            fit_runtime(
                [replace(obs[0], cell=replace(obs[0].cell, recipe_sha256='e' * 64)), *obs[1:]]
            )
        with self.assertRaises(ValueError):
            predict_runtime(runtime, replace(cells[0], recipe_sha256='e' * 64))

    def test_exact_budget_boundary_and_deterministic_ties(self):
        cells, obs, scores = toy()
        transfer = fit_transfer(obs, lr_grid=[0.5, 1], decay_grid=[0, 0.1])
        runtime = fit_runtime(obs)
        payload = runtime.to_dict()
        payload.update(coefficients=[1, 0], errors=dict(mae=0, max_abs=0))
        runtime = AllocationRecord.create(payload)
        loss = fit_loss(scores)
        raw = loss.to_dict()
        raw.update(coefficients=[2, 0, 0, 0], errors=dict(mae=0, max_abs=0))
        loss = AllocationRecord.create(raw)
        extras = {(c.cell_id, 1): CostComponents(0, 0, 0, 0, 0) for c in cells}
        a = suggest_allocation(
            cells, [1], transfer, runtime, loss, production_seconds=1, extras=extras
        ).to_dict()
        b = suggest_allocation(
            list(reversed(cells)), [1],
            transfer,
            runtime,
            loss,
            production_seconds=1,
            extras=extras
        ).to_dict()

        self.assertEqual(a['selected']['candidate_id'], b['selected']['candidate_id'])
        self.assertEqual(a['selected']['predicted']['total_seconds'], 1)
        self.assertIsNone(
            suggest_allocation(
                cells, [1],
                transfer,
                runtime,
                loss,
                production_seconds=0.999999999999,
                extras=extras
            ).to_dict()['selected']
        )


class AllocationExampleTests(unittest.TestCase):

    def example(self):
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            'allocation_example', root / 'examples/allocation_study.py'
        )
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        return example, root

    def test_dry_run_freezes_all_cells_and_separates_estimates_from_measurements(self):
        example, root = self.example()
        with tempfile.TemporaryDirectory() as tmp:
            rng = torch.get_rng_state().clone()
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, protocols, cells, _, _ = example.freeze_plan(Path(tmp) / 'plan', root)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(len(cells), 40)
            self.assertEqual(len([c for c in cells.values() if c.phase == 'heldout']), 8)
            self.assertEqual(len({c.recipe_sha256 for c in cells.values()}), 1)
            self.assertEqual(AllocationRecord.load(Path(tmp) / 'plan/plan.json'), plan)
            for entry in plan.to_dict()['entries']:
                self.assertIsNone(entry['measured'])
                self.assertIn('Unmeasured', entry['predicted']['source'])
                self.assertEqual(
                    StudyProtocol.load(Path(tmp) / 'plan' / entry['protocol_file']),
                    protocols[entry['cell']['cell_id']]
                )

    def test_budget_pruning_and_failed_attempts_remain_in_saved_ledger(self):
        example, root = self.example()
        for kind in ('budget', 'exception'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'plan'
                plan, protocols, cells, data, counts = example.freeze_plan(output, root)

                class Budget:
                    seconds = 180
                    elapsed = 171 if kind == 'budget' else 0

                    def check(self):
                        pass

                with patch.object(example, 'WallBudget', return_value=Budget()), patch.object(
                    example, 'run_study', side_effect=RuntimeError('deliberate')
                ) as training:
                    with self.assertRaises((RuntimeError, example.StudyBudgetExceeded)):
                        example.execute(output, root, plan, protocols, cells, data, counts)
                result = json.loads((output / 'result.json').read_text())
                self.assertEqual(len(result['ledger']), 40)
                self.assertEqual(result['ledger_counts']['pruned'], 39)
                if kind == 'budget':
                    self.assertEqual(result['status'], 'budget_exceeded')
                    training.assert_not_called()
                    self.assertEqual(result['ledger_counts']['budget_pruned'], 1)
                else:
                    self.assertEqual(result['status'], 'failed')
                    training.assert_called_once()
                    self.assertEqual(result['ledger_counts']['failed'], 1)
                    failed = next(row for row in result['ledger'] if row['status'] == 'failed')
                    self.assertIn('attempted_wall_seconds', failed)


if __name__ == '__main__':
    unittest.main()
