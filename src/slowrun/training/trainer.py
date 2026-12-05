"""Optional single-device training orchestration for composable GPT models.

Every component is separately usable in a handwritten loop. The Trainer owns
optimizer/scaler/averaging state; no architecture or data path is hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
import math
import os
from time import perf_counter
from types import SimpleNamespace

import torch

from slowrun.experiment import RuntimeSpec
from slowrun.runtime import amp_context, resolve_device

from .averaging import ParameterEMA, parameter_snapshot
from .config import TrainingSpec
from .corruption import InputCorruption
from .meta import temporary_adaptation
from .mir import MaskedInputRegularization
from .distillation import DistillationObjective, validate_distillation_runtime
from .teacher import FrozenTeacher
from .entropy_dropout import EntropyInputDropout, validate_entropy_runtime
from .sharpness import sharpness_gradients, validate_sharpness_runtime, COUNTERS
from .sparsity import validate_sparse_runtime
from .objectives import build_objective
from .parameter_groups import build_optimizer
from .schedules import learning_rate_multiplier, muon_momentum
from .windows import resolve_attention_windows, temporary_attention_windows, validate_window_runtime


def normalise_batch(batch):
    if isinstance(batch, dict):
        if set(batch) - {
            "tokens", "targets", "document_ids", "positions", "loss_mask", "source_indices"
        }:
            raise ValueError("Unknown batch metadata")
        return dict(batch)
    return dict(tokens=batch[0], targets=batch[1])


def loss_tokens(batch):
    # Count valid [batch, time] target slots after both ignore labels and caller masks.
    valid = batch["targets"] != -1
    if batch.get("loss_mask") is not None:
        valid = valid & batch["loss_mask"].bool()
    return int(valid.sum())


def schedule_values(training, step, total_steps, steps_per_epoch):
    schedule, optimizer = training.schedule, training.optimizer
    lr = learning_rate_multiplier(
        step,
        total_steps,
        warmup_ratio=schedule.warmup_ratio,
        warmdown_ratio=schedule.warmdown_ratio,
        final_fraction=schedule.final_fraction
    )
    start = total_steps - min(schedule.swa_last_epochs, training.epochs) * steps_per_epoch
    if schedule.swa_last_epochs and step >= start:
        position = (step - start) % steps_per_epoch
        lr = 0.05 + (max(lr, 0.05)
                     - 0.05) * (1 + math.cos(math.pi * position / steps_per_epoch)) / 2
    wd = optimizer.weight_decay
    if schedule.weight_decay_schedule:
        epoch = step / steps_per_epoch
        if schedule.wd_phase2_epoch <= schedule.wd_phase1_epoch:
            raise ValueError("Weight decay phase epochs must increase")
        if epoch > schedule.wd_phase2_epoch:
            fraction = min(
                1.0, (epoch - schedule.wd_phase2_epoch)
                / max(1e-9, training.epochs - schedule.wd_phase2_epoch)
            )
            wd = schedule.wd_mid + fraction * (schedule.wd_end - schedule.wd_mid)
        elif epoch > schedule.wd_phase1_epoch:
            fraction = (epoch - schedule.wd_phase1_epoch
                        ) / (schedule.wd_phase2_epoch - schedule.wd_phase1_epoch)
            wd += fraction * (schedule.wd_mid - wd)
    return lr, wd


@dataclass
class FitResult:
    history: list[dict] = field(default_factory=list)
    validation: list[dict] = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    stop_reason: str | None = None


class Trainer:

    def __init__(
        self,
        model,
        training=None,
        runtime=None,
        *,
        optimizer=None,
        soup=None,
        batch_observer=None,
        corruption_rank=0,
        teacher=None
    ):
        if (
            int(os.environ.get('WORLD_SIZE', '1')) > 1
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)
        ):
            raise ValueError(
                'Trainer is single-device; use slowrun.distributed.DistributedTrainer inside a multi-rank process group'
            )
        self.model = model
        self.training = (training or TrainingSpec()).validate()
        if type(corruption_rank) is not int or not 0 <= corruption_rank < 2 ** 63:
            raise ValueError("corruption_rank must be a nonnegative 63-bit integer")
        self.corruption_rank = corruption_rank
        self.corruption = (
            InputCorruption(self.training.corruption, model_vocab_size=model.spec.vocab_size)
            if self.training.corruption is not None else None
        )
        self.runtime = runtime or RuntimeSpec()
        validate_sparse_runtime(model.spec, self.training, self.runtime, soup=soup)
        validate_distillation_runtime(self.training, self.runtime)
        validate_entropy_runtime(self.training, self.runtime)
        validate_sharpness_runtime(self.training, self.runtime, model)
        self.step_strategy_state = None
        validate_window_runtime(self.training.attention_windows, model.spec, self.runtime)
        self.attention_window_state = None
        self.device, self.dtype = resolve_device(self.runtime)
        if self.training.objective.mir is not None:
            self.training.objective.mir.validate(model_vocab_size=model.spec.vocab_size)
            if (
                self.dtype != torch.float32 or
                any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters())
            ):
                raise ValueError(
                    "MIR's initial contract requires FP32 parameters and runtime precision"
                )
        self.model.to(self.device)
        self.entropy_dropout = (
            EntropyInputDropout(self.training.entropy_dropout, model)
            if self.training.entropy_dropout is not None else None
        )
        self.teacher = None
        distillation = self.training.objective.distillation
        if distillation is not None and distillation.perturbation is not None:
            distillation.perturbation.validate(vocab_size=model.spec.vocab_size)
        if distillation is not None and distillation.alpha > 0:
            self.teacher = teacher or FrozenTeacher(
                distillation.teacher,
                model.spec,
                tokenizer_sha256=distillation.tokenizer_sha256,
                training_cache_sha256=distillation.training_cache_sha256
            )
            if self.teacher.artifact != distillation.teacher:
                raise ValueError('Runtime teacher differs from frozen config')
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('Distillation student parameters must be FP32')
        self.optimizer = optimizer or build_optimizer(model, self.training.optimizer)
        from slowrun.models.sparsity import enabled, masked_parameters, validate_fixed_masks
        if enabled(model.spec):
            from .optim import MuonAdamW
            expected = masked_parameters(model)
            if (
                not isinstance(self.optimizer, MuonAdamW)
                or self.optimizer.parameter_masks.keys() != expected.keys() or
                any(self.optimizer.parameter_masks[p] is not mask for p, mask in expected.items())
            ):
                raise ValueError(
                    'Fixed sparsity requires native MuonAdamW with authoritative model masks'
                )
            validate_fixed_masks(model)
        if self.training.step_strategy is not None:
            owned = {id(p) for p in model.parameters()}
            if any(
                id(p) not in owned for group in self.optimizer.param_groups for p in group['params']
            ):
                raise ValueError('Sharpness optimizer must own only original model parameters')
        if distillation is not None:
            student_ids = {id(p) for p in self.model.parameters()}
            if any(
                id(p) not in student_ids for group in self.optimizer.param_groups
                for p in group['params']
            ):
                raise ValueError('Only student parameters may enter the distillation optimizer')
            if (
                self.teacher is not None
                and student_ids & {id(p)
                                   for p in self.teacher.model.parameters()}
            ):
                raise ValueError('Teacher and student parameter ownership must be disjoint')
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            group.setdefault("initial_wd", group.get("weight_decay", 0.0))

        # Construct execution/scaler state only after policy and optimizer ownership checks.
        self.runner = torch.compile(model) if self.runtime.compile else model
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda" and self.dtype == torch.float16
        )
        self.soup, self.ema, self.swa = soup, None, []
        # Optional accounting hook: called for each actual objective invocation,
        # including support/query parts. Observers must not mutate their inputs.
        self.batch_observer = batch_observer

    def step(self, batches, *, step=0, total_steps=1, steps_per_epoch=1, epoch=None):
        schedule = self.training.attention_windows
        if schedule is None:
            return self._step(
                batches,
                step=step,
                total_steps=total_steps,
                steps_per_epoch=steps_per_epoch,
                epoch=epoch
            )
        start = perf_counter()
        state = resolve_attention_windows(self.model, schedule, step=step, total_steps=total_steps)
        batches = list(batches)
        lengths = sorted({normalise_batch(batch)['tokens'].size(1) for batch in batches})
        state['backend_windows_by_length'] = [
            dict(
                sequence_length=length,
                per_layer=[
                    [-1, -1] if window >= length else [window, 0] for window in state['per_layer']
                ]
            ) for length in lengths
        ]
        state['preparation_seconds'] = perf_counter() - start
        self.attention_window_state = dict(
            **state, status='attempted', optimizer_updated=False, restored=False
        )
        try:
            with temporary_attention_windows(self.model, state['per_layer']):
                row = self._step(
                    batches,
                    step=step,
                    total_steps=total_steps,
                    steps_per_epoch=steps_per_epoch,
                    epoch=epoch
                )
        except BaseException:
            self.attention_window_state.update(status='failed', restored=True)
            raise
        self.attention_window_state.update(
            status='complete', optimizer_updated=row['optimizer_updated'], restored=True
        )
        row['attention_windows'] = dict(self.attention_window_state)
        return row

    def _step(self, batches, *, step=0, total_steps=1, steps_per_epoch=1, epoch=None):
        from slowrun.models.sparsity import enabled, validate_fixed_masks
        sparse = enabled(self.model.spec)
        if sparse:
            validate_fixed_masks(self.model)
        distillation = self.training.objective.distillation
        if distillation is not None and distillation.perturbation is not None:
            distillation.perturbation.validate(total_steps=total_steps)
        batches = [normalise_batch(batch) for batch in batches]
        batches = [
            {
                key: tensor.to(self.device)
                for key, tensor in batch.items() if tensor is not None
            } for batch in batches
        ]
        corruption_record = {}
        if self.corruption is not None:
            epoch = step // steps_per_epoch + 1 if epoch is None else epoch
            prepared = [
                self.corruption.apply(
                    batch, rank=self.corruption_rank, epoch=epoch, step=step, stream=i
                ) for i, batch in enumerate(batches)
            ]
            batches = [result.batch for result in prepared]
            corruption_record = dict(
                corruption_eligible_tokens=sum(r.eligible_tokens for r in prepared),
                corruption_selected_tokens=sum(r.selected_tokens for r in prepared),
                corruption_changed_tokens=sum(r.changed_tokens for r in prepared),
                corruption_identity=dict(
                    base_seed=self.training.corruption.seed,
                    rank=self.corruption_rank,
                    epoch=epoch,
                    step=step,
                    stream_seeds=[r.seed for r in prepared]
                )
            )

        # Normalize against the whole accumulation group, including support/query splits below.
        total_tokens = sum(loss_tokens(batch) for batch in batches)
        if not total_tokens:
            raise ValueError("An optimizer step needs valid targets")

        lr, wd = schedule_values(self.training, step, total_steps, steps_per_epoch)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr
            group["weight_decay"] = wd if group["initial_wd"] > 0 else 0.0
            group["momentum"] = muon_momentum(step)
        passes = self.model.execution.passes
        if (
            self.model.execution.recurrent
            and step / max(total_steps, 1) < 1 - self.training.recurrence_transition_fraction
        ):
            passes = 1
        objective = build_objective(
            self.training.objective, step=step, total_steps=total_steps, teacher=self.teacher
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        loss_sum = 0.0
        mir_calls = []
        distillation_calls = []
        entropy_calls = []
        if isinstance(objective, MaskedInputRegularization):
            epoch = step // steps_per_epoch + 1 if epoch is None else epoch

        def backward(parts):
            nonlocal loss_sum
            for stream, batch in enumerate(parts):
                count = loss_tokens(batch)
                if not count:
                    continue
                if (
                    self.batch_observer is not None
                    and not isinstance(objective, MaskedInputRegularization)
                ):
                    self.batch_observer(batch, objective, passes)
                kwargs = {
                    key: value
                    for key, value in batch.items()
                    if key not in ("tokens", "targets", "source_indices")
                }
                with amp_context(self.device, self.dtype):
                    if self.entropy_dropout is not None:
                        loss = self.entropy_dropout.loss(
                            objective,
                            self.runner,
                            batch,
                            step=step,
                            total_steps=total_steps,
                            rank=self.corruption_rank,
                            stream=stream,
                            passes=passes
                        )
                        entropy_calls.append(
                            dict(stream=stream, **self.entropy_dropout.last_metrics)
                        )
                    elif isinstance(objective, MaskedInputRegularization):
                        identity = dict(
                            rank=self.corruption_rank, epoch=epoch, step=step, stream=stream
                        )
                        loss = objective(
                            self.runner,
                            batch["tokens"],
                            batch["targets"],
                            passes=passes,
                            identity=identity,
                            branch_observer=self.batch_observer,
                            **kwargs
                        )
                        mir_calls.append(
                            dict(
                                stream=stream,
                                valid_targets=count,
                                identity=identity,
                                **objective.last_metrics
                            )
                        )
                    elif isinstance(objective, DistillationObjective):
                        loss = objective(
                            self.runner,
                            batch["tokens"],
                            batch["targets"],
                            passes=passes,
                            noise_identity=dict(rank=self.corruption_rank, stream=stream),
                            **kwargs
                        )
                        distillation_calls.append(dict(stream=stream, **objective.last_metrics))
                    else:
                        loss = objective(
                            self.runner, batch["tokens"], batch["targets"], passes=passes, **kwargs
                        )
                # Weight each mean loss by its valid targets, not by microbatch count.
                fraction = count / total_tokens
                self.scaler.scale(loss * fraction).backward()
                loss_sum += float(loss.detach()) * fraction

        # Choose one gradient strategy; meta splits sequence rows across microbatch boundaries.
        meta = self.training.meta
        sequence_count = sum(batch["tokens"].size(0) for batch in batches)
        applied = False
        strategy = self.training.step_strategy
        if strategy is not None and strategy.rho > 0:
            self.step_strategy_state = {}
            observer = (
                lambda batch: self.batch_observer(batch, objective, passes)
            ) if self.batch_observer is not None else None
            loss_sum = sharpness_gradients(
                self.model,
                batches,
                strategy,
                passes=passes,
                observer=observer,
                state=self.step_strategy_state
            )
        elif meta.every and step % meta.every == 0 and sequence_count >= 2:
            cut, seen, support, query = sequence_count // 2, 0, [], []
            for batch in batches:
                n = max(0, min(batch["tokens"].size(0), cut - seen))
                if n:
                    support.append(
                        {
                            key: value[:n] if value.ndim > 1 else value
                            for key, value in batch.items()
                        }
                    )
                if n < batch["tokens"].size(0):
                    query.append(
                        {
                            key: value[n:] if value.ndim > 1 else value
                            for key, value in batch.items()
                        }
                    )
                seen += batch["tokens"].size(0)
            backward(support)
            plastic = [
                info.parameter for info in self.model.parameter_info()
                if info.parameter.ndim == 2 and (meta.scope == "all" or info.scope == "mlp")
                and info.role in ("projection", "output_projection", "value_projection")
            ]
            with temporary_adaptation(plastic, meta.distance) as applied:
                backward(query)
        else:
            backward(batches)

        # Unscale before clipping. Averaging/soup advance only after a real optimizer update.
        self.scaler.unscale_(self.optimizer)
        if self.training.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.training.grad_clip)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        updated = self.scaler.get_scale() >= scale
        if sparse:
            validate_fixed_masks(self.model)
        if updated:
            if self.ema is not None and (step + 1) % self.training.ema_every == 0:
                self.ema.update(self.model)
            if self.soup is not None:
                self.soup.update(step + 1)
        elif self.soup is not None:
            raise RuntimeError("A skipped optimizer update invalidates the frozen soup trajectory")

        # Record actual branch work separately from the target-weighted objective value.
        if mir_calls:
            weighted = lambda key: sum(
                call[key] * call["valid_targets"] / total_tokens for call in mir_calls
            )
            corruption_record["mir"] = dict(
                weight=self.training.objective.mir.weight,
                clean_ce=weighted("clean_ce"),
                masked_ce=weighted("masked_ce"),
                weighted_masked_ce=weighted("weighted_masked_ce"),
                total_loss=loss_sum,
                clean_target_predictions=total_tokens,
                masked_target_predictions=total_tokens,
                **{
                    key: sum(call[key] for call in mir_calls)
                    for key in (
                        "eligible_tokens", "selected_tokens", "changed_tokens",
                        "preparation_seconds", "clean_forward_loss_seconds",
                        "masked_forward_loss_seconds", "clean_forward_calls", "masked_forward_calls"
                    )
                },
                calls=mir_calls
            )
        if self.training.objective.distillation is not None:
            spec = self.training.objective.distillation
            alpha = spec.effective_alpha(step, total_steps)
            weighted = lambda key: sum(
                call[key] * call['valid_targets'] / total_tokens for call in distillation_calls
            )
            corruption_record['distillation'] = dict(
                alpha=alpha,
                temperature=spec.temperature,
                temperature_squared=spec.temperature_squared,
                clean_ce=weighted('clean_ce') if distillation_calls else loss_sum,
                forward_kl=weighted('forward_kl') if distillation_calls else None,
                scaled_kl=weighted('scaled_kl') if distillation_calls else 0.0,
                weighted_ce=weighted('weighted_ce') if distillation_calls else loss_sum,
                weighted_kl=weighted('weighted_kl') if distillation_calls else 0.0,
                total_loss=loss_sum,
                **{
                    key: sum(call[key] for call in distillation_calls)
                    for key in (
                        'teacher_forward_calls', 'teacher_input_tokens',
                        'teacher_recurrent_token_visits', 'teacher_inference_seconds',
                        'student_forward_loss_seconds'
                    )
                },
                calls=distillation_calls
            )
            if spec.perturbation is not None:
                corruption_record['distillation']['perturbation'] = dict(
                    stage='early' if step < spec.perturbation.until_update else 'clean',
                    hard_target_ce_input='perturbed' if any(
                        call.get('perturbation', {}).get('student') is not None
                        for call in distillation_calls
                    ) else 'clean',
                    **{
                        key:
                        sum(
                            call.get('perturbation', {}).get(key, 0) for call in distillation_calls
                        )
                        for key in ('preparation_seconds', 'extra_embedding_lookups')
                    }
                )
        if entropy_calls:
            corruption_record['entropy_dropout'] = dict(
                mode=self.training.entropy_dropout.mode,
                **{
                    key: sum(call[key] for call in entropy_calls)
                    for key in (
                        'eligible_positions', 'gated_positions', 'selected_positions',
                        'preparation_seconds'
                    )
                },
                calls=entropy_calls
            )
        if strategy is not None:
            if strategy.rho == 0:
                calls = sum(loss_tokens(batch) > 0 for batch in batches)
                self.step_strategy_state = dict(
                    kind=strategy.kind,
                    rho=0,
                    status='complete',
                    phase='baseline_bypass',
                    clean_forward_calls=calls,
                    clean_reverse_calls=calls,
                    probe_forward_calls=0,
                    probe_reverse_calls=0,
                    original_tensors_unchanged=True,
                    strategy_seconds=0.0
                )
            self.step_strategy_state['optimizer_updated'] = updated
            corruption_record['step_strategy'] = dict(self.step_strategy_state)
        if sparse:
            corruption_record['fixed_sparsity'] = dict(
                inactive_weights_zero=True,
                optimizer_masks_enforced=True,
                policy=self.model.spec.sparsity.optimizer_policy
            )
        return dict(
            step=step + 1,
            loss=loss_sum,
            tokens=total_tokens,
            passes=passes,
            lr_multiplier=lr,
            weight_decay=wd,
            meta_applied=bool(applied),
            optimizer_updated=updated,
            **corruption_record
        )

    def fit(
        self,
        data,
        *,
        steps_per_epoch=None,
        validation=None,
        byte_counts=None,
        max_steps=None,
        epoch_observer=None
    ):
        from slowrun.experiment import validate_transform_training
        if getattr(data, "transform_spec", None) is not None:
            from slowrun.models.sparsity import enabled
            if enabled(self.model.spec):
                raise ValueError('Fixed sparsity does not support data transforms')
            if self.training.step_strategy is not None:
                raise ValueError('Sharpness strategies do not support data transforms')
            if self.entropy_dropout is not None:
                raise ValueError('Entropy dropout does not support data transforms')
            if self.training.objective.distillation is not None:
                raise ValueError('Distillation does not support transformed training batches')
            validate_transform_training(data.transform_spec, self.training)
        if steps_per_epoch is None:
            count = getattr(data, "num_batches", getattr(data, "num_steps", None))
            count = len(data) if count is None and hasattr(data, "__len__") else count
            if count is None:
                raise ValueError("Supply steps_per_epoch for an unsized batch source")
            steps_per_epoch = math.ceil(count / self.training.accumulation_steps)
        if steps_per_epoch < 1 or (max_steps is not None and max_steps < 1):
            raise ValueError("Step counts must be positive")

        # Keep schedules on the original horizon even when max_steps limits this invocation.
        total = steps_per_epoch * self.training.epochs
        distillation = self.training.objective.distillation
        if distillation is not None and distillation.perturbation is not None:
            distillation.perturbation.validate(total_steps=total)
        validate_window_runtime(
            self.training.attention_windows, self.model.spec, self.runtime, total_steps=total
        )
        target = min(total, max_steps) if max_steps is not None else total
        if self.soup is not None and (target != self.soup.horizon or total != target):
            raise ValueError("Frozen soup profiles require their exact complete training horizon")
        if self.training.ema_every:
            beta = self.training.ema_decay_per_epoch ** (self.training.ema_every / steps_per_epoch)
            self.ema = ParameterEMA(self.model, beta, device="cpu")
        if (
            not hasattr(data, "batches") and not hasattr(data, "num_steps") and not callable(data)
            and iter(data) is data and self.training.epochs > 1
        ):
            raise ValueError("Multiple epochs require a reusable iterable or a callable(epoch)")

        result = FitResult()
        for epoch in range(1, self.training.epochs + 1):
            if hasattr(data, "batches"):
                iterator = iter(data.batches(epoch))
            elif hasattr(data, "num_steps"):
                iterator = islice(iter(data), data.num_steps)
            else:
                iterator = iter(data(epoch) if callable(data) else data)
            for _ in range(steps_per_epoch):
                group = list(islice(iterator, self.training.accumulation_steps))
                if not group:
                    raise ValueError("Batch source exhausted before the declared epoch length")
                entry = self.step(
                    group, step=result.steps, total_steps=total, steps_per_epoch=steps_per_epoch
                )
                entry["epoch"] = epoch
                result.history.append(entry)
                result.steps += 1
                result.tokens += entry["tokens"]
                if result.steps >= target:
                    break
            if (
                self.training.schedule.swa_last_epochs
                and epoch > self.training.epochs - self.training.schedule.swa_last_epochs
            ):
                self.swa.append(parameter_snapshot(self.model))
            if validation is not None:
                from slowrun.evaluation.composable import evaluate_model
                batches = (
                    validation.batches() if hasattr(validation, "batches") else
                    validation() if callable(validation) else iter(validation)
                )
                metrics = evaluate_model(
                    self.model, batches, byte_counts, device=self.device, dtype=self.dtype
                )
                result.validation.append(dict(epoch=epoch, **metrics))
            if epoch_observer is not None:
                epoch_observer(epoch, result)
            if result.steps >= target:
                break
        return result

    def parameter_averages(self):
        result = {}
        if self.ema is not None and self.ema.updates:
            result["ema"] = self.ema.corrected()
        if self.swa:
            total = sum(range(1, len(self.swa) + 1))
            result["recency_average"] = {
                name:
                sum(
                    snapshot[name] * ((index + 1) / total)
                    for index, snapshot in enumerate(self.swa)
                )
                for name in self.swa[0]
            }
        return result
