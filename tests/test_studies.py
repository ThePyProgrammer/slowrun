"""Protocol integrity, independent accounting, selection, and failure records."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt, specs as S
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.models.checkpoint import load_model
from slowrun.studies import StudyData, StudyProtocol, content_hash, run_study, validate_completion
from slowrun.studies.__main__ import diagnostic_protocol
from slowrun.studies.protocol import code_identity
from slowrun.studies.runner import StudyBudgetExceeded, WallBudget, _auxiliary_targets
from slowrun.training import Trainer
from slowrun.training.config import MetaGradientSpec, ObjectiveSpec, TrainingSpec
from slowrun.training.objectives import SharedHeadMTP

REPOSITORY = Path(__file__).resolve().parents[1]


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def fixture(*, training=None, candidates=("live", ), selection="fixed", soup=None):
    # Three rows of five raw tokens: four input positions per row. Document
    # boundaries at 3 and 8 each remove one target => ten valid targets/epoch.
    datasets = {}
    for name, offset in (("train", 0), ("report", 15), ("calibration", 30)):
        datasets[name] = StudyData(
            dict(tokens=torch.arange(1 + offset, 16 + offset), doc_starts=torch.tensor([0, 3, 8])),
            corpus_id="counting-corpus",
            dataset_revision="v1",
            tokenizer_sha256=content_hash("test-tokenizer"),
            start_token=offset
        )
    byte_counts = torch.ones(64, dtype=torch.int64)
    model = S.GPT(
        vocab_size=64,
        width=16,
        depth=2,
        context_length=4,
        block=S.Block(attention=S.Attention(heads=2)),
        topology=S.Recurrent(passes=2)
    )
    training = training or TrainingSpec(
        epochs=2, accumulation_steps=2, recurrence_transition_fraction=1.0
    )
    data = DataSpec(
        batch_size=1,
        document_attention=True,
        document_shuffle=False,
        train_tokens=15,
        val_tokens=15
    )
    protocol = StudyProtocol.create(
        model=model,
        training=training,
        data=data,
        runtime=RuntimeSpec(),
        datasets=datasets,
        byte_counts=byte_counts,
        repository=REPOSITORY,
        source_commit=code_identity(REPOSITORY)["commit"],
        max_wall_seconds=60,
        candidates=candidates,
        selection=selection,
        soup=soup
    )
    return protocol, datasets, byte_counts


class ProtocolTests(unittest.TestCase):

    def test_package_provenance_cannot_be_taken_from_another_checkout(self):
        with tempfile.TemporaryDirectory() as temporary, self.assertRaisesRegex(
            ValueError, "running package must come from"
        ):
            code_identity(temporary)

    def test_round_trip_and_immutable_snapshot(self):
        protocol, _, _ = fixture()
        snapshot = protocol.to_dict()
        snapshot["training"]["epochs"] = 999
        self.assertEqual(protocol.to_dict()["training"]["epochs"], 2)
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            restored = StudyProtocol.load(path)
            self.assertEqual(restored, protocol)
            self.assertEqual(restored.sha256, protocol.sha256)
            with self.assertRaises(FileExistsError):
                protocol.freeze(path)

    def test_frozen_file_tampering_is_rejected(self):
        protocol, _, _ = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            value = json.loads(path.read_text())
            value["protocol"]["seed"] = 17
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                StudyProtocol.load(path)

    def test_batch_accounting_hardware_and_selection_claims_are_rejected(self):
        protocol, _, _ = fixture()
        for key, value, message in (
            ("global_tokens_per_update", 999, "global batch"),
            ("claim", "tiny_track", "hardware claim"), ("world_size", 8, "hardware claim")
        ):
            snapshot = protocol.to_dict()
            snapshot[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                StudyProtocol.from_dict(snapshot)
        snapshot = protocol.to_dict()
        snapshot["selection"]["kind"] = "minimum_report_ce"
        with self.assertRaisesRegex(ValueError, "report-selected"):
            StudyProtocol.from_dict(snapshot)

    def test_source_overlap_and_missing_calibration_are_rejected(self):
        protocol, _, _ = fixture()
        snapshot = protocol.to_dict()
        snapshot["splits"]["report"]["start_token"] = 14
        with self.assertRaisesRegex(ValueError, "overlap"):
            StudyProtocol.from_dict(snapshot)
        snapshot = protocol.to_dict()
        del snapshot["splits"]["calibration"]
        snapshot["selection"]["kind"] = "calibration_min_ce"
        with self.assertRaisesRegex(ValueError, "independent calibration"):
            StudyProtocol.from_dict(snapshot)

    def test_duplicate_content_and_fractional_byte_counts_are_rejected(self):
        protocol, _, _ = fixture()
        snapshot = protocol.to_dict()
        snapshot["splits"]["report"]["tokens_sha256"] = snapshot["splits"]["train"]["tokens_sha256"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            StudyProtocol.from_dict(snapshot)
        snapshot = protocol.to_dict()
        snapshot["byte_counts"]["dtype"] = "torch.float32"
        with self.assertRaisesRegex(ValueError, "integer vector"):
            StudyProtocol.from_dict(snapshot)

    def test_unfrozen_run_is_rejected(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary, self.assertRaisesRegex(
            ValueError, "frozen protocol file"
        ):
            run_study(protocol, datasets, counts, Path(temporary) / "run", repository=REPOSITORY)

    def test_changed_data_and_code_fail_before_model_allocation(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            datasets["report"].payload["tokens"][0] += 1
            with patch("slowrun.studies.runner.build_gpt") as build:
                with self.assertRaisesRegex(ValueError, "split/cache hash"):
                    run_study(
                        path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY
                    )
                build.assert_not_called()
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            with patch("slowrun.studies.runner.code_identity", return_value={}
                       ), self.assertRaisesRegex(ValueError, "revision or dirty diff"):
                run_study(path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY)

    def test_changed_hardware_byte_table_and_distributed_environment_are_rejected(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            with patch("slowrun.studies.runner.hardware_identity",
                       return_value={}), self.assertRaisesRegex(ValueError, "Hardware or runtime"):
                run_study(path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY)
            with self.assertRaisesRegex(ValueError, "byte table"):
                run_study(
                    path, datasets, counts + 1, Path(temporary) / "run", repository=REPOSITORY
                )
            with patch.dict("os.environ",
                            WORLD_SIZE="8"), self.assertRaisesRegex(ValueError, "single-device"):
                run_study(path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY)


class RecordingTests(unittest.TestCase):

    def test_wall_budget_has_an_explicit_work_boundary(self):
        now = [10.0]
        budget = WallBudget(2.0, clock=lambda: now[0])
        now[0] = 12.0
        budget.check()
        now[0] = 12.1
        with self.assertRaises(StudyBudgetExceeded):
            budget.check()

        self.assertAlmostEqual(budget.elapsed, 2.1)

    def test_independent_counts_include_accumulation_tail_masks_and_recurrence(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            directory = Path(temporary) / "run"
            result = run_study(path, datasets, counts, directory, repository=REPOSITORY)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["unique_training_tokens"], 15)
            self.assertEqual(result["input_token_presentations"], 24)
            self.assertEqual(result["valid_training_targets"], 20)
            self.assertEqual(result["microbatches"], 6)
            self.assertEqual(result["planned_updates"], 4)
            self.assertEqual(result["applied_updates"], 4)
            self.assertEqual(result["recurrent_forward_token_visits"], 48)
            self.assertEqual(result["backprop_token_visits"], 24)
            self.assertEqual(result["auxiliary_target_predictions"], 0)
            self.assertEqual(result["report_metrics"]["evaluated_tokens"], 10)
            self.assertEqual(result["selected_candidate"], "live")
            restored = load_model(directory / "live.pt")
            self.assertEqual(restored.spec.to_dict(), protocol.to_dict()["model"])
            from slowrun.data.io import sha256_file
            hashes = json.loads((directory / "artifacts.json").read_text())["sha256"]
            for name, expected in hashes.items():
                self.assertEqual(sha256_file(directory / name), expected)
            journal = [
                json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()
            ]
            self.assertEqual(journal, json.loads((directory / "history.json").read_text()))

    def test_early_stop_cannot_be_reported_as_full_schedule(self):
        protocol, datasets, counts = fixture()
        value = protocol.to_dict()
        value["budget"]["max_updates"] = 1
        protocol = StudyProtocol.from_dict(value)
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            result = run_study(
                path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY
            )
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["applied_updates"], 1)
            self.assertIsNone(result["report_metrics"])
            with self.assertRaisesRegex(ValueError, "incomplete schedule"):
                validate_completion(
                    planned_updates=4,
                    attempted_updates=1,
                    applied_updates=1,
                    claimed_status="complete"
                )

    def test_over_budget_attempt_leaves_failure_records(self):
        protocol, datasets, counts = fixture()
        value = protocol.to_dict()
        value["budget"]["max_wall_seconds"] = 1e-12
        protocol = StudyProtocol.from_dict(value)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = protocol.freeze(root / "protocol.json")
            with self.assertRaises(StudyBudgetExceeded):
                run_study(path, datasets, counts, root / "run", repository=REPOSITORY)
            result = json.loads((root / "run/result.json").read_text())
            self.assertEqual(result["status"], "budget_exceeded")
            self.assertIsNone(result["report_metrics"])
            self.assertGreater(result["timings"]["wall_through_scoring_seconds"], 0)
            self.assertTrue((root / "run/artifacts.json").exists())

    def test_nonfinite_objective_is_retained_as_failure_not_success(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = protocol.freeze(root / "protocol.json")
            with patch.object(Trainer, "step",
                              return_value=dict(loss=float("nan")
                                                )), self.assertRaises(FloatingPointError):
                run_study(path, datasets, counts, root / "run", repository=REPOSITORY)
            result = json.loads((root / "run/result.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["attempted_updates"], 1)
            self.assertEqual(result["applied_updates"], 0)
            self.assertIsNone(result["report_metrics"])

    def test_calibration_selection_precedes_one_report_evaluation(self):
        training = TrainingSpec(epochs=1, accumulation_steps=2, ema_every=1)
        protocol, datasets, counts = fixture(
            training=training, candidates=("live", "ema"), selection="calibration_min_ce"
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            with patch.object(
                datasets["report"], "batches", wraps=datasets["report"].batches
            ) as reporting:
                result = run_study(
                    path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY
                )
                self.assertEqual(reporting.call_count, 1)
            self.assertEqual(
                result["selected_candidate"],
                min(
                    result["calibration_metrics"],
                    key=lambda k: result["calibration_metrics"][k]["val_loss"]
                )
            )
            self.assertEqual(set(result["calibration_metrics"]), {"live", "ema"})
            self.assertEqual(result["checkpoints"]["live"]["operation"], "live_weights")
            self.assertEqual(result["checkpoints"]["ema"]["operation"], "parameter_average")

    def test_mtp_training_records_auxiliary_work_but_reports_only_next_token_ce(self):
        training = TrainingSpec(
            epochs=1,
            accumulation_steps=2,
            objective=ObjectiveSpec(
                kind="mtp",
                predict=2,
                weights=(1.0, 0.5),
                alignment="document",
                anneal_fraction=1.0
            )
        )
        protocol, datasets, counts = fixture(training=training)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = protocol.freeze(root / "protocol.json")
            result = run_study(path, datasets, counts, root / "run", repository=REPOSITORY)
            self.assertEqual(result["auxiliary_target_predictions"], 5)
            restored = load_model(root / "run/live.pt").eval()
            total, n = 0.0, 0
            with torch.no_grad():
                loader = datasets["report"].batches(
                    restored.spec, DataSpec(**protocol.to_dict()["data"])
                )
                for batch in loader.batches():
                    logits = restored(batch["tokens"], document_ids=batch["document_ids"])
                    labels = batch["targets"]
                    mask = labels != -1
                    total += torch.nn.functional.cross_entropy(
                        logits[mask], labels[mask], reduction="sum"
                    ).item()
                    n += int(mask.sum())
            self.assertAlmostEqual(result["report_metrics"]["val_loss"], total / n, places=6)

    def test_nonfinite_evaluation_and_interruptions_leave_valid_json_failure_records(self):
        for error in (FloatingPointError("nonfinite evaluation"), KeyboardInterrupt()):
            protocol, datasets, counts = fixture()
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                path = protocol.freeze(root / "protocol.json")
                with patch("slowrun.studies.runner.evaluate_model",
                           side_effect=error), self.assertRaises(type(error)):
                    run_study(path, datasets, counts, root / "run", repository=REPOSITORY)
                result = json.loads((root / "run/result.json").read_text())
                self.assertIn(result["status"], ("failed", "interrupted"))
                self.assertIsNone(result["report_metrics"])

    def test_probability_mixture_keeps_member_weights_and_operation(self):
        soup = dict(
            horizon=2,
            blocks=[dict(start=1, stop=2, basis=[[1.0, 0.0], [0.0, 1.0]])],
            members=[dict(name="a", coef=[[1.0, 0.0]]),
                     dict(name="b", coef=[[0.0, 1.0]])],
            weights=[0.25, 0.75]
        )
        protocol, datasets, counts = fixture(
            training=TrainingSpec(epochs=1, accumulation_steps=2),
            candidates=("live", "probability_mixture"),
            soup=soup
        )
        value = protocol.to_dict()
        value["selection"]["fixed_candidate"] = "probability_mixture"
        protocol = StudyProtocol.from_dict(value)
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            result = run_study(
                path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY
            )
            mixture = result["checkpoints"]["probability_mixture"]
            self.assertEqual(mixture["operation"], "probability_average")
            self.assertEqual(mixture["weights"], [0.25, 0.75])
            self.assertEqual(len(mixture["members"]), 2)
            self.assertEqual(result["report_metrics"]["evaluation_mode"], "probability_mixture")

    def test_auxiliary_terms_use_target_and_document_masks(self):
        batch = dict(
            tokens=torch.tensor([[1, 2, 3, 4]]),
            targets=torch.tensor([[2, -1, 4, 5]]),
            document_ids=torch.tensor([[0, 0, 1, 1]]),
            loss_mask=torch.tensor([[True, True, True, False]])
        )
        # At +1 only base index 2 -> label 5 survives; +2 crosses a document.
        self.assertEqual(
            _auxiliary_targets(batch, SharedHeadMTP((1, 0.5, 0.25), alignment="document")), 1
        )
        self.assertEqual(
            _auxiliary_targets(batch, SharedHeadMTP((1, 0.5, 0.25), alignment="upstream_flat")), 2
        )

    def test_observer_does_not_change_accumulated_meta_update(self):
        protocol, datasets, _ = fixture()
        model = build_gpt(S.from_dict(protocol.to_dict()["model"]))
        other = build_gpt(model.spec)
        other.load_state_dict(model.state_dict())
        training = TrainingSpec(epochs=1, accumulation_steps=2, meta=MetaGradientSpec(every=1))
        seen = []
        first = Trainer(model, training)
        second = Trainer(
            other,
            training,
            batch_observer=lambda batch, objective, passes: seen.append(batch["tokens"].numel())
        )
        batches = list(
            datasets["train"].batches(
                model.spec, DataSpec(batch_size=1, document_attention=True, document_shuffle=False)
            ).batches()
        )[:2]
        first.step(batches)
        second.step(batches)

        self.assertEqual(sum(seen), 8)
        for a, b in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_authored_text_example_learns_and_keeps_report_separate(self):
        protocol, datasets, counts = diagnostic_protocol(REPOSITORY, select_on_calibration=True)
        with tempfile.TemporaryDirectory() as temporary:
            path = protocol.freeze(Path(temporary) / "protocol.json")
            result = run_study(
                path, datasets, counts, Path(temporary) / "run", repository=REPOSITORY
            )
            self.assertEqual(result["status"], "complete")
            self.assertLess(
                result["final_training_ce"]["val_loss"], result["initial_training_ce"]["val_loss"]
            )
            self.assertEqual(result["claim"], "diagnostic")
            self.assertEqual(result["metrics"]["primary"], "next_token_ce_nats_per_token")


if __name__ == "__main__":
    unittest.main()
