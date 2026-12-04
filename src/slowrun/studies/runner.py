"""Recorded single-device studies delegating learning to the existing Trainer."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from slowrun import build_gpt, specs as S
from slowrun.data.io import sha256_file
from slowrun.evaluation.composable import evaluate_model
from slowrun.evaluation.mixtures import evaluate_soup
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.models.checkpoint import save_model
from slowrun.runtime import seed_everything, synchronize
from slowrun.training import Trainer
from slowrun.training.averaging import load_parameters, parameter_snapshot
from slowrun.training.soup import TrajectorySoup
from slowrun.training.trainer import normalise_batch

from .protocol import StudyProtocol, code_identity, hardware_identity, tensor_identity, training_from_dict


class StudyBudgetExceeded(RuntimeError):
    pass


class WallBudget:
    """Check at work boundaries; cannot interrupt an individual Torch operation."""

    def __init__(self, seconds, *, clock=perf_counter, start=None, parent=None):
        self.seconds, self.clock = seconds, clock
        self.parent = parent
        self.start = clock() if start is None else start

    @property
    def elapsed(self):
        return self.clock() - self.start

    def check(self):
        if self.elapsed > self.seconds:
            raise StudyBudgetExceeded("Frozen wall budget exceeded at a work boundary")
        if self.parent is not None:
            self.parent.check()


def _write_json(path, value):
    # Replace a complete file, never leave half-written successful results.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _auxiliary_targets(batch, objective):
    """Count actual valid offset terms under existing MTP reduction semantics."""
    if not hasattr(objective, "weights"):
        return 0
    targets = batch["targets"]
    valid = targets != -1
    if batch.get("loss_mask") is not None:
        valid = valid & batch["loss_mask"].bool()
    count = 0
    # Mirror the objective's actual alignment: flattened B*T anchors may cross rows;
    # document mode shifts time within each row and excludes mismatched document IDs.
    for offset, weight in enumerate(objective.weights[1:], 1):
        if not weight:
            continue
        if objective.alignment == "upstream_flat":
            n = targets.numel() - offset
            if n > 0:
                count += int((valid.flatten()[:n] & (targets.flatten()[offset:] != -1)).sum())
        else:
            n = targets.size(1) - offset
            if n > 0:
                mask = valid[:, :n] & (targets[:, offset:] != -1)
                if batch.get("document_ids") is not None:
                    ids = batch["document_ids"]
                    mask = mask & (ids[:, :n] == ids[:, offset:]) & (ids[:, :n] >= 0)
                count += int(mask.sum())
    return count


class _RecordedTrainer(Trainer):

    def __init__(self, *args, directory, budget, **kwargs):
        self.directory, self.budget = directory, budget
        self.rows, self.attempted = [], 0
        super().__init__(*args, batch_observer=self.observe, **kwargs)

    def observe(self, batch, objective, passes):
        self.budget.check()
        size = batch["tokens"].numel()
        self.work["objective_calls"] += 1
        self.work["forward_input_tokens"] += size
        self.work["recurrent_forward_token_visits"] += size * passes
        self.work["backprop_token_visits"
                  ] += size * min(self.model.execution.backprop_passes, passes)
        self.work["auxiliary_target_predictions"] += _auxiliary_targets(batch, objective)
        self.work["objective_weights"] = list(getattr(objective, "weights", (1.0, )))

    def step(self, batches, **kwargs):
        self.budget.check()
        self.attempted += 1
        self.work = dict(
            microbatches=len(batches),
            input_token_presentations=sum(normalise_batch(b)["tokens"].numel() for b in batches),
            objective_calls=0,
            forward_input_tokens=0,
            recurrent_forward_token_visits=0,
            backprop_token_visits=0,
            auxiliary_target_predictions=0
        )
        synchronize(self.device)
        start = perf_counter()
        row = super().step(batches, **kwargs)
        synchronize(self.device)
        if not math.isfinite(row["loss"]):
            raise FloatingPointError("Nonfinite training objective; do not label the run complete")
        row.update(self.work, seconds=perf_counter() - start)
        row["epoch"] = kwargs.get("step", 0) // kwargs.get("steps_per_epoch", 1) + 1
        self.rows.append(row)
        with (self.directory / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
        self.budget.check()
        return row


def validate_completion(*, planned_updates, attempted_updates, applied_updates, claimed_status):
    if (
        claimed_status == "complete"
        and (attempted_updates != planned_updates or applied_updates != planned_updates)
    ):
        raise ValueError(
            "An incomplete schedule or skipped optimizer update cannot be labeled complete"
        )


def run_study(protocol_path, datasets, byte_counts, directory, *, repository, shared_budget=None):
    """Execute a frozen finite study; write failure artifacts and re-raise errors.

    Only final candidates listed before execution can be selected, and report
    data never participates in selection. This is not a distributed runner.
    """
    wall_start = perf_counter()
    protocol = StudyProtocol.load(protocol_path)
    p = protocol.to_dict()
    if (
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
    ):
        raise ValueError(
            "This recorded runner is single-device; use the distributed runner separately"
        )
    runtime = RuntimeSpec(**p["runtime"])
    if code_identity(repository) != p["provenance"]["package"]:
        raise ValueError("Package revision or dirty diff changed after protocol freeze")
    if hardware_identity(runtime) != p["hardware"]:
        raise ValueError("Hardware or runtime changed after protocol freeze")
    if (
        set(datasets) != set(p["splits"])
        or any(datasets[name].identity() != identity for name, identity in p["splits"].items())
    ):
        raise ValueError("Dataset split/cache hash changed after protocol freeze")
    if tensor_identity(byte_counts) != p["byte_counts"]:
        raise ValueError("Tokenizer byte table changed after protocol freeze")
    model_spec = S.from_dict(p["model"])
    training, data = training_from_dict(p["training"]), DataSpec(**p["data"])
    if (
        byte_counts.ndim != 1 or byte_counts.numel() != model_spec.vocab_size
        or byte_counts.dtype not in (torch.int32, torch.int64) or (byte_counts < 0).any()
        or not (byte_counts > 0).any()
    ):
        raise ValueError("Supply a nonnegative byte count for every real vocabulary token")
    for transform in data.transform_specs:
        if torch.any(byte_counts[list(transform.reserved_ids)] != 0):
            raise ValueError(
                "Document-transform marker/padding IDs must have zero tokenizer byte counts"
            )
    if (
        training.objective.mir is not None
        and byte_counts[training.objective.mir.mask_token_id] != 0
    ):
        raise ValueError("MIR mask token must have zero tokenizer byte count")

    # Enter recording only after frozen code/hardware/input identities pass preflight.
    preflight_seconds = perf_counter() - wall_start
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _write_json(directory / "config.json", dict(protocol=p, protocol_sha256=protocol.sha256))
    (directory / "history.jsonl").touch()
    budget = WallBudget(p["budget"]["max_wall_seconds"], start=wall_start, parent=shared_budget)
    report = dict(
        protocol_sha256=protocol.sha256,
        claim=p["claim"],
        status="running",
        started_utc=datetime.now(timezone.utc).isoformat(),
        metrics=p["metrics"],
        unique_training_tokens=p["splits"]["train"]["unique_tokens"],
        selection=p["selection"],
        planned_candidates=p["candidates"],
        timings=dict(preflight_seconds=preflight_seconds),
        compilation=p["validation"]["compilation"],
        external_work=dict(
            data_preparation_seconds=None,
            teacher_seconds=0.0,
            entropy_scoring_seconds=0.0,
            note="Data preparation precedes this API and is not timed; teacher/entropy methods are not supported."
        ),
        source_fidelity="portable single-device run; no leaderboard reproduction claim",
        initial_training_ce=None,
        final_training_ce=None,
        selected_candidate=None,
        calibration_metrics={},
        report_metrics=None,
        checkpoints={}
    )
    trainer = None
    if shared_budget is not None:
        report['shared_budget_seconds'] = shared_budget.seconds
    train_data = None
    curve_interval = p["validation"].get("curve_every_epochs", 0)
    if curve_interval:
        report["learning_curves"] = []
        report["timings"]["learning_curves_seconds"] = 0.0
    stage = "setup"
    try:
        budget.check()
        seed_everything(p["seed"])
        if runtime.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(torch.device(runtime.device))
        model = build_gpt(model_spec, backend=runtime.attention_backend)
        soup = TrajectorySoup(p["soup"], model) if p["soup"] is not None else None
        trainer = _RecordedTrainer(
            model, training, runtime, soup=soup, directory=directory, budget=budget
        )
        report["resolved_model"] = model.describe()
        train_data = datasets["train"].batches(
            model_spec,
            data,
            training=True,
            include_source_indices=training.entropy_dropout is not None
            and training.entropy_dropout.max_rate > 0
        )
        per_epoch = math.ceil(train_data.num_batches / training.accumulation_steps)
        planned = per_epoch * training.epochs
        report.update(planned_updates=planned, microbatches_per_epoch=train_data.num_batches)
        if training.attention_windows is not None:
            training.attention_windows.validate(
                context_length=model_spec.context_length, total_steps=planned
            )
        if (
            training.objective.distillation is not None
            and training.objective.distillation.perturbation is not None
        ):
            training.objective.distillation.perturbation.validate(total_steps=planned)
        if soup is not None and soup.horizon != planned:
            raise ValueError("Frozen soup horizon must equal the complete study schedule")
        synchronize(trainer.device)
        report["timings"]["setup_seconds"] = budget.elapsed - preflight_seconds
        budget.check()

        def checked_metrics(metrics):
            if any(
                isinstance(value, (int, float)) and not math.isfinite(value)
                for value in metrics.values()
            ):
                raise FloatingPointError("Nonfinite next-token evaluation metric")
            return metrics

        def evaluate(name):
            budget.check()
            loader = datasets[name].batches(model_spec, data, training=False)
            return checked_metrics(
                evaluate_model(
                    model,
                    loader.batches(),
                    byte_counts,
                    device=trainer.device,
                    dtype=trainer.dtype
                )
            )

        stage = "initial_diagnostic"
        start = perf_counter()
        report["initial_training_ce"] = evaluate("train")
        synchronize(trainer.device)
        report["timings"]["initial_diagnostic_seconds"] = perf_counter() - start
        budget.check()
        if curve_interval:
            start = perf_counter()
            report["learning_curves"].append(
                dict(
                    epoch=0,
                    updates=0,
                    checkpoint="live",
                    clean_training=report["initial_training_ce"],
                    calibration=evaluate("calibration")
                )
            )
            synchronize(trainer.device)
            report["timings"]["learning_curves_seconds"] += perf_counter() - start

        def record_curve(epoch, fit_result):
            if epoch % curve_interval and epoch != training.epochs:
                return
            start = perf_counter()
            report["learning_curves"].append(
                dict(
                    epoch=epoch,
                    updates=fit_result.steps,
                    checkpoint="live",
                    clean_training=evaluate("train"),
                    calibration=evaluate("calibration")
                )
            )
            synchronize(trainer.device)
            report["timings"]["learning_curves_seconds"] += perf_counter() - start
            budget.check()

        stage = "training"
        start = perf_counter()
        fit = trainer.fit(
            train_data,
            max_steps=p["budget"]["max_updates"],
            epoch_observer=record_curve if curve_interval else None
        )
        if trainer.teacher is not None:
            trainer.teacher.verify_state()
        synchronize(trainer.device)
        report["timings"]["fit_seconds"] = perf_counter() - start
        applied = sum(row["optimizer_updated"] for row in trainer.rows)
        report["status"
               ] = "complete" if applied == planned and fit.steps == planned else "incomplete"
        validate_completion(
            planned_updates=planned,
            attempted_updates=fit.steps,
            applied_updates=applied,
            claimed_status=report["status"]
        )
        budget.check()

        # Final candidates are scored only after the entire planned update horizon completes.
        if report["status"] == "complete":
            stage = "candidate_selection_and_scoring"
            start = perf_counter()
            live = parameter_snapshot(model)
            snapshots = {"live": live, **trainer.parameter_averages()}
            if set(p["candidates"]
                   ) - (set(snapshots) | ({"probability_mixture"} if soup is not None else set())):
                raise ValueError("A frozen candidate has no completed parameter average")

            def install(kind):
                if kind != "probability_mixture":
                    load_parameters(model, snapshots[kind])
                else:
                    load_parameters(model, live)

            def score(kind, split):
                install(kind)
                if kind == "probability_mixture":
                    loader = datasets[split].batches(model_spec, data, training=False)
                    return checked_metrics(
                        evaluate_soup(model, soup, loader.batches(), byte_counts)
                    )
                return evaluate(split)

            try:
                for kind in p["candidates"]:
                    budget.check()
                    if kind == "probability_mixture":
                        paths = []
                        for index in range(len(soup.weights)):
                            soup.load_member(index)
                            path = directory / f"mixture_member_{index:03d}.pt"
                            metadata = dict(protocol_sha256=protocol.sha256, member=index)
                            if data.transform_specs:
                                metadata["data"] = p["data"]
                            if (
                                training.objective.mir is not None
                                or training.attention_windows is not None
                                or training.objective.distillation is not None
                                or training.entropy_dropout is not None
                                or training.step_strategy is not None
                            ):
                                metadata["training"] = p["training"]
                            if training.attention_windows is not None:
                                metadata['attention_window_state'] = trainer.attention_window_state
                            save_model(path, model, metadata=metadata)
                            paths.append(dict(file=path.name, sha256=sha256_file(path)))
                        report["checkpoints"][kind] = dict(
                            operation="probability_average", weights=soup.weights, members=paths
                        )
                    else:
                        install(kind)
                        path = directory / f"{kind}.pt"
                        metadata = dict(protocol_sha256=protocol.sha256, candidate=kind)
                        if data.transform_specs:
                            metadata["data"] = p["data"]
                        if (
                            training.objective.mir is not None
                            or training.attention_windows is not None
                            or training.objective.distillation is not None
                            or training.entropy_dropout is not None
                            or training.step_strategy is not None
                        ):
                            metadata["training"] = p["training"]
                        if training.attention_windows is not None:
                            metadata['attention_window_state'] = trainer.attention_window_state
                        save_model(path, model, metadata=metadata)
                        report["checkpoints"][kind] = dict(
                            operation="live_weights" if kind == "live" else "parameter_average",
                            file=path.name,
                            sha256=sha256_file(path)
                        )
                if p["selection"]["kind"] == "calibration_min_ce":
                    report["calibration_metrics"] = {
                        kind: score(kind, "calibration")
                        for kind in p["candidates"]
                    }
                    selected = min(
                        p["candidates"],
                        key=lambda kind: report["calibration_metrics"][kind]["val_loss"]
                    )
                else:
                    selected = p["selection"]["fixed_candidate"]
                report["selected_candidate"] = selected
                # Candidate is fixed before report data is scored.
                report["final_training_ce"] = score(selected, "train")
                report["report_metrics"] = score(selected, "report")
            finally:
                load_parameters(model, live)
            synchronize(trainer.device)
            report["timings"]["selection_scoring_and_checkpoint_seconds"] = perf_counter() - start
            budget.check()
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report.update(
            status="budget_exceeded" if isinstance(error, StudyBudgetExceeded) else status,
            failure=dict(stage=stage, type=type(error).__name__, message=str(error))
        )
        raise
    finally:
        rows = trainer.rows if trainer is not None else []
        if model_spec.sparsity is not None:
            from slowrun.models.sparsity import sparsity_report
            sparse_model = trainer.model if trainer is not None else None
            report['fixed_sparsity'] = dict(
                config=p['model']['sparsity'],
                model=sparsity_report(sparse_model) if sparse_model is not None else None,
                completed_mask_checks=sum(
                    bool(row.get('fixed_sparsity', {}).get('inactive_weights_zero')) for row in rows
                ),
                note='Structural active capacity is not numeric nonzero count, allocated storage or sparse-kernel FLOPs. Dense execution; completed rows only.'
            )
        if training.step_strategy is not None:
            from slowrun.training.sharpness import COUNTERS
            report['step_strategy'] = dict(
                config=p['training']['step_strategy'],
                last_state=trainer.step_strategy_state if trainer is not None else None,
                **{
                    key: sum(row.get('step_strategy', {}).get(key, 0) for row in rows)
                    for key in (*COUNTERS, 'strategy_seconds', 'clean_seconds', 'probe_seconds')
                },
                note='Counters cover completed updates; last_state retains failed-attempt phase/work. Row loss is clean CE. Functional probe is a VJP, not perturbed CE. Snapshots/shadows/timers overlap enclosing update wall; no FLOP or peak-memory certification.'
            )
        if training.entropy_dropout is not None:
            policy = trainer.entropy_dropout if trainer is not None else None
            report['entropy_dropout'] = dict(
                config=p['training']['entropy_dropout'],
                policy=policy.report() if policy else None,
                **{
                    key: sum(row.get('entropy_dropout', {}).get(key, 0) for row in rows)
                    for key in (
                        'eligible_positions', 'gated_positions', 'selected_positions',
                        'preparation_seconds'
                    )
                },
                note='Completed rows only; clean evaluator never masks inputs. Scorer/cache costs outside student wall, setup and masking already inside.'
            )
            if policy is not None:
                info = policy.report()
                report['external_work'].update(
                    entropy_scoring_seconds=info['cache_generation_seconds'],
                    scorer_training_seconds=info['scorer_training_seconds'],
                    note='Original scorer training and full cache generation outside student wall; cache verification/setup and masks already inside wall. Do not add in-wall components twice.'
                )
        if training.objective.distillation is not None:
            teacher = trainer.teacher if trainer is not None else None
            report['distillation'] = dict(
                config=p['training']['objective']['distillation'],
                teacher=teacher.report() if teacher is not None else None,
                teacher_forward_calls=sum(
                    row.get('distillation', {}).get('teacher_forward_calls', 0) for row in rows
                ),
                teacher_input_tokens=sum(
                    row.get('distillation', {}).get('teacher_input_tokens', 0) for row in rows
                ),
                teacher_recurrent_token_visits=sum(
                    row.get('distillation', {}).get('teacher_recurrent_token_visits', 0)
                    for row in rows
                ),
                note='Rows cover completed student updates; provider stats include teacher calls in failed student attempts. Clean evaluation never calls the teacher.'
            )
            if training.objective.distillation.perturbation is not None:
                report['distillation']['perturbation'] = dict(
                    **{
                        key:
                        sum(
                            row.get('distillation', {}).get('perturbation', {}).get(key, 0)
                            for row in rows
                        )
                        for key in ('preparation_seconds', 'extra_embedding_lookups')
                    },
                    note='Completed rows only; random embedding lookups are auxiliary work, not new corpus tokens. Historical clean_ce means original-label CE on the recorded clean/perturbed student input.'
                )
            report['external_work'].update(
                teacher_training_seconds=teacher.info['original_training_seconds']
                if teacher is not None else 0.0,
                teacher_seconds=(
                    teacher.info['original_training_seconds'] + teacher.load_seconds
                    + teacher.stats['inference_seconds']
                ) if teacher is not None else 0.0,
                note='Original teacher training is outside student wall; teacher load/inference is already inside student wall. Do not add it twice. Entropy scoring is unsupported.'
            )
        if training.attention_windows is not None:
            report['attention_windows'] = dict(
                schedule=p['training']['attention_windows'],
                schedule_sha256=training.attention_windows.sha256,
                last_state=trainer.attention_window_state if trainer is not None else None,
                preparation_seconds=sum(
                    row['attention_windows']['preparation_seconds'] for row in rows
                ),
                evaluation='immutable architecture windows; training override ignored in eval mode',
                compiled_stage_cost='pending_not_executed',
                hardware_validation='Portable CPU reference coverage; no GPU kernel or compilation cost certification'
            )
        report.update(
            attempted_updates=trainer.attempted if trainer is not None else 0,
            recorded_updates=len(rows),
            applied_updates=sum(row["optimizer_updated"] for row in rows)
        )
        for key in (
            "microbatches", "input_token_presentations", "forward_input_tokens",
            "recurrent_forward_token_visits", "backprop_token_visits", "objective_calls",
            "auxiliary_target_predictions"
        ):
            report[key] = sum(row[key] for row in rows)
        report["valid_training_targets"] = sum(row["tokens"] for row in rows)
        if train_data is not None and hasattr(train_data, "accounting"):
            report["training_data_accounting"] = train_data.accounting()
        if training.corruption is not None:
            report["corruption"] = dict(
                policy=p["training"]["corruption"],
                rank=0,
                rng_policy="v1: isolated CPU SHA256(seed, rank, epoch, step, stream)",
                eligible_tokens=sum(row.get("corruption_eligible_tokens", 0) for row in rows),
                selected_tokens=sum(row.get("corruption_selected_tokens", 0) for row in rows),
                changed_tokens=sum(row.get("corruption_changed_tokens", 0) for row in rows)
            )
        if training.objective.mir is not None:
            mir_rows = [row["mir"] for row in rows if "mir" in row]
            report["mir"] = dict(
                config=p["training"]["objective"]["mir"],
                clean_forward_calls=(
                    sum(row["clean_forward_calls"]
                        for row in mir_rows) if mir_rows else report["objective_calls"]
                ),
                clean_target_predictions=report["valid_training_targets"],
                masked_target_predictions=sum(row["masked_target_predictions"] for row in mir_rows),
                **{
                    key: sum(row[key] for row in mir_rows)
                    for key in (
                        "masked_forward_calls", "eligible_tokens", "selected_tokens",
                        "changed_tokens", "preparation_seconds", "clean_forward_loss_seconds",
                        "masked_forward_loss_seconds"
                    )
                },
                timing_scope="Synchronized preparation/forward+loss only, not per-branch backward; outer step/fit includes backward/update"
            )
            if not mir_rows:
                report["mir"]["clean_forward_loss_seconds"
                              ] = None  # Plain-CE fallback has no branch timer.
        report["timings"].update(
            updates_including_lazy_compile_seconds=sum(row["seconds"] for row in rows),
            first_update_seconds=rows[0]["seconds"] if rows else None,
            wall_through_scoring_seconds=budget.elapsed
        )
        if training.objective.distillation is not None:
            report['distillation']['charged_method_seconds'] = budget.elapsed + report[
                'external_work']['teacher_training_seconds']
        report["peak_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(trainer.device)
            if trainer is not None and trainer.device.type == "cuda" else None
        )
        report["peak_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(trainer.device)
            if trainer is not None and trainer.device.type == "cuda" else None
        )
        report[
            "accounting_scope"
        ] = "Completed objective/update records; a failed in-flight attempt may have consumed additional uncounted work. Timings are empirical."

        # Preserve partial/failure work honestly, then hash the published artifacts separately.
        start = perf_counter()
        _write_json(directory / "history.json", rows)
        if curve_interval:
            _write_json(directory / "learning_curves.json", report["learning_curves"])
        _write_json(directory / "result.json", report)
        hashes = {
            path.name: sha256_file(path)
            for path in sorted(directory.iterdir()) if path.is_file()
        }
        _write_json(
            directory / "artifacts.json",
            dict(
                protocol_sha256=protocol.sha256,
                sha256=hashes,
                final_serialization_and_hashing_seconds=perf_counter() - start
            )
        )
    return report
