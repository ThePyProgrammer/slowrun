"""Source-style local backward followed by optimizer-owned synchronization.

Adapted from Q Labs tiny/train.py at ee822184ef48d5dc7390f717fe61ae4df32f0526.
See slowrun/THIRD_PARTY_NOTICES. No DDP wrapper and no mandatory CUDA import.
"""

from dataclasses import asdict
from itertools import islice
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from slowrun.experiment import RuntimeSpec
from slowrun.runtime import amp_context
from slowrun.training.averaging import parameter_snapshot
from slowrun.training.config import TrainingSpec
from slowrun.training.corruption import InputCorruption
from slowrun.training.objectives import build_objective, CrossEntropy
from slowrun.training.parameter_groups import build_parameter_groups
from slowrun.training.trainer import FitResult, loss_tokens, normalise_batch
from slowrun.evaluation.metrics import LossMetrics
from slowrun.data.io import sha256_file
from .collectives import DistributedError, all_equal, control_device, phase
from .config import DistributedConfig, SOURCE_COMMIT
from .data import SourcePackedStream
from .optim import ShardedMuonAdamW


class _CompiledMethods:
    """Compile custom feature dispatch explicitly; it is not module.forward."""

    def __init__(self, model):
        self.forward = torch.compile(model, dynamic=False)
        self.forward_features = torch.compile(model.forward_features, dynamic=False)
        self.head = model.head

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def source_schedule(training, step, total_steps):
    """Source step-rounded boundaries, including source's fractional epoch length."""
    s = training.schedule
    horizon = total_steps
    per_epoch = horizon / training.epochs
    warmup = round(s.warmup_ratio * horizon)
    warmdown = round(s.warmdown_ratio * horizon)
    if warmup > 0 and step < warmup:
        lr = (step + 1) / warmup
    elif warmdown <= 0 or step <= horizon - warmdown:
        lr = 1.0
    else:
        progress = (horizon - step) / warmdown
        lr = progress + (1 - progress) * s.final_fraction

    # Restart the final learning-rate cycle once per fractional source epoch.
    start = horizon - s.swa_last_epochs * per_epoch
    if s.swa_last_epochs > 0 and step >= start:
        position = (step - start) % per_epoch
        lr = 0.05 + (max(lr, 0.05) - 0.05) * (1 + math.cos(math.pi * position / per_epoch)) / 2

    wd = training.optimizer.weight_decay
    if s.weight_decay_schedule:
        first = round(s.wd_phase1_epoch / training.epochs * horizon)
        second = round(s.wd_phase2_epoch / training.epochs * horizon)
        if not 0 <= first < second <= horizon:
            raise ValueError('Source WD boundaries must increase inside the horizon')
        if step <= first:
            pass
        elif step <= second:
            wd = wd + (s.wd_mid - wd) * (step - first) / (second - first)
        elif second < horizon:
            wd = s.wd_mid + (s.wd_end - s.wd_mid) * min(1, (step - second) / (horizon - second))
        else:
            wd = s.wd_mid

    momentum = (1 - min(step / 300, 1)) * 0.85 + min(step / 300, 1) * 0.95
    return lr, wd, momentum


class DistributedTrainer:

    def __init__(
        self, model, training=None, runtime=None, *, config=None, optimizer=None, soup=None
    ):
        if not dist.is_initialized():
            raise ValueError('Enter distributed_session before DistributedTrainer')
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.model = model
        self.training = training or TrainingSpec()
        self.runtime = runtime or RuntimeSpec()
        self.config = config or DistributedConfig()
        self.failed = False
        self.failure = None
        self.rows = []
        self.ema = None
        self.ema_updates = 0
        self.ema_beta = None
        self.swa = []
        self._source_progress = None
        self._pending_resume = None

        phase('runner configuration', lambda: self._validate(optimizer, soup))
        runtime = asdict(self.runtime)
        runtime['device'] = torch.device(self.runtime.device).type
        all_equal(
            dict(
                model=model.spec.to_dict(),
                training=asdict(self.training),
                runtime=runtime,
                config=asdict(self.config)
            ), 'model/training/runtime configuration'
        )
        self.device = control_device()
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32

        def prepare_model():
            if (
                self.runtime.device.startswith('cuda')
                and torch.device(self.runtime.device).index not in (None, self.device.index)
            ):
                raise ValueError('Runtime CUDA device must match local process-group device')
            self.model.to(self.device)
            if any(p.dtype != torch.float32 for p in self.model.parameters()):
                raise ValueError(
                    'Supply FP32 model weights before applying the source CUDA embedding policy'
                )
            if self.device.type == 'cuda':
                self.model.embedding.to(dtype=torch.bfloat16)

        phase('model preparation', prepare_model)
        all_equal(
            [(n, list(p.shape), str(p.dtype)) for n, p in self.model.named_parameters()],
            'parameter layout'
        )
        all_equal(
            [(n, list(b.shape), str(b.dtype)) for n, b in self.model.named_buffers()],
            'buffer layout'
        )
        # Broadcast physical parameters/buffers in the agreed order, then synchronize RNG state.
        with torch.no_grad():
            for tensor in list(self.model.parameters()) + list(self.model.buffers()):
                value = tensor.detach().contiguous()
                dist.broadcast(value, src=0)
                tensor.copy_(value)
        # Preserve rank zero's post-initialization streams instead of reseeding
        # after model construction (which would change source dropout draws).
        cpu_rng = torch.get_rng_state().to(self.device)
        dist.broadcast(cpu_rng, src=0)
        torch.set_rng_state(cpu_rng.cpu())
        if self.device.type == 'cuda':
            cuda_rng = torch.cuda.get_rng_state(self.device).to(self.device)
            dist.broadcast(cuda_rng, src=0)
            torch.cuda.set_rng_state(cuda_rng.cpu(), self.device)

        groups = phase(
            'parameter roles', lambda: build_parameter_groups(self.model, self.training.optimizer)
        )
        groups.sort(
            key=lambda g:
            (g['kind'] == 'muon', tuple(g['params'][0].shape) if g['kind'] == 'muon' else ())
        )
        names = {id(p): n for n, p in self.model.named_parameters()}
        readouts = [
            info.parameter for info in self.model.parameter_info() if info.role == 'readout'
        ]
        self.optimizer = ShardedMuonAdamW(
            groups,
            names=names,
            numerics=self.config.numerics,
            compile_updates=self.runtime.compile,
            transposed_parameters=readouts
        )
        self.runner = _CompiledMethods(model) if self.runtime.compile else model
        self.corruption = InputCorruption(
            self.training.corruption, model_vocab_size=model.spec.vocab_size
        ) if self.training.corruption is not None else None

    def _validate(self, optimizer, soup):
        self.config.validate()
        self.training.validate()
        t = self.training
        r = self.runtime
        device = torch.device(r.device)
        if self.model.backend_name != r.attention_backend:
            raise ValueError('Model backend differs from frozen runtime')
        if optimizer is not None or soup is not None:
            raise ValueError(
                'Distributed runner owns its source sharded optimizer; custom optimizers/soup unsupported'
            )
        if (
            (
                device.type == 'cpu' and (
                    dist.get_backend() != 'gloo' or r.precision != 'fp32' or r.compile
                    or r.attention_backend != 'sdpa'
                )
            ) or (
                device.type == 'cuda' and (
                    dist.get_backend() != 'nccl' or r.precision != 'bf16'
                    or self.config.numerics != 'source'
                )
            ) or device.type not in ('cpu', 'cuda')
        ):
            raise ValueError(
                'Use eager CPU FP32 SDPA/Gloo or source BF16 CUDA/NCCL; no FP16 scaler or CPU compile'
            )
        if device.type == 'cuda' and self.model.spec.tie_embeddings:
            raise ValueError(
                'Source CUDA embedding dtype policy with tied readout is not validated'
            )
        if (
            t.objective.mir is not None or t.objective.distillation is not None
            or t.entropy_dropout is not None or t.step_strategy is not None
            or t.attention_windows is not None or t.grad_clip is not None
            or self.model.spec.sparsity is not None and self.model.spec.sparsity.rate > 0
            or t.optimizer.row_equilibrate
        ):
            raise ValueError(
                'Distributed source runner does not support these training policies, sparsity or row equilibration'
            )
        if t.objective.kind not in ('ce', 'mtp') or t.objective.backend not in ('torch', 'fp8'):
            raise ValueError('Distributed source runner supports CE or shared-head MTP')
        if (
            t.objective.backend == 'fp8' and (
                t.objective.kind != 'mtp' or device.type != 'cuda'
                or t.objective.alignment != 'upstream_flat'
            )
        ):
            raise ValueError('FP8 MTP requires CUDA/Hopper and source upstream_flat alignment')
        if t.meta.every and self.config.normalization != 'source_rank_mean':
            raise ValueError('Source local meta requires source_rank_mean normalization')

    def _prepare(self, batches):
        batches = [normalise_batch(batch) for batch in batches]
        if not batches:
            raise ValueError('Every rank must supply at least one microbatch')
        result = []
        for batch in batches:
            batch = {k: v.to(self.device) for k, v in batch.items() if v is not None}
            # Inputs and next-token targets: [sequences, time]; -1 marks ignored targets.
            x, y = batch['tokens'], batch['targets']
            if (
                x.ndim != 2 or x.shape != y.shape or x.dtype not in (torch.int32, torch.int64)
                or y.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError('Inputs/targets must be matching integer matrices')
            if (
                x.numel() == 0 or x.min() < 0 or x.max() >= self.model.spec.vocab_size
                or y.min() < -1 or y.max() >= self.model.spec.vocab_size
            ):
                raise ValueError('Input/target token outside logical vocabulary')
            if batch.get('loss_mask') is not None and batch['loss_mask'].shape != y.shape:
                raise ValueError('Loss mask shape differs')
            if self.config.normalization == 'source_rank_mean' and not loss_tokens(batch):
                raise ValueError(
                    'Source rank-mean microbatches need valid targets; select global_valid_tokens explicitly'
                )
            result.append(batch)
        return result

    def _loss(self, objective, batch, passes):
        kwargs = {
            k: v
            for k, v in batch.items() if k not in ('tokens', 'targets', 'source_indices')
        }
        with amp_context(self.device, self.dtype):
            return objective(
                self.runner, batch['tokens'], batch['targets'], passes=passes, **kwargs
            )

    def _meta(self, objective, batch, passes, eta):
        # Split sequences, keeping each [time] row intact on this rank.
        half = batch['tokens'].size(0) // 2
        if not half:
            raise ValueError('Source local meta needs at least two sequences on every rank')
        support = {k: v[:half] if v.ndim > 1 else v for k, v in batch.items()}
        query = {k: v[half:] if v.ndim > 1 else v for k, v in batch.items()}
        plastic = [
            i.parameter for i in self.model.parameter_info() if i.parameter.ndim == 2 and i.role in
            ('projection', 'output_projection', 'value_projection',
             'value_gate') and (self.training.meta.scope == 'all' or i.scope == 'mlp')
        ]
        # One L2 norm covers all selected local gradients. Query backward accumulates
        # gradients, but the finally block restores the original parameter values.
        snapshots = [p.detach().clone() for p in plastic]
        try:
            support_loss = self._loss(objective, support, passes)
            (0.5 * support_loss).backward()
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in plastic]
            if plastic:
                norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))
                                                ).clamp_min(1e-12)
                with torch.no_grad():
                    torch._foreach_add_(plastic, grads, alpha=-eta / float(norm))
            query_loss = self._loss(objective, query, passes)
            (0.5 * query_loss).backward()
            return 0.5 * float(support_loss.detach() + query_loss.detach())
        finally:
            with torch.no_grad():
                for p, value in zip(plastic, snapshots):
                    p.copy_(value)

    def step(self, batches, *, step=0, total_steps=1, steps_per_epoch=None, epoch=1):
        if self.failed:
            raise DistributedError('Failed distributed trainer cannot continue')
        if self._pending_resume is not None:
            raise ValueError('Resume the saved source schedule through fit')
        try:
            return self._step(batches, step, total_steps, epoch)
        except BaseException as error:
            self.optimizer.zero_grad(set_to_none=True)
            self.failed = True
            self.failure = dict(
                step=step,
                status='failed',
                type=type(error).__name__,
                message=str(error),
                optimizer_atomic_rollback=False
            )
            raise

    def _step(self, batches, step, total_steps, epoch):
        all_equal((step, total_steps, epoch), 'step/horizon/epoch')
        if type(step) is not int or type(total_steps) is not int or step < 0 or total_steps < 1:
            raise ValueError('Invalid step/horizon')
        batches = phase('batch preparation', lambda: self._prepare(batches))
        sizes = [None] * self.world_size
        dist.all_gather_object(
            sizes,
            dict(
                microbatches=len(batches),
                valid=sum(loss_tokens(b) for b in batches),
                inputs=sum(b['tokens'].numel() for b in batches)
            )
        )
        if (
            self.config.normalization == 'source_rank_mean'
            and len({s['microbatches']
                     for s in sizes}) != 1
        ):
            raise DistributedError('Source rank-mean accumulation counts differ between ranks')
        global_valid = sum(s['valid'] for s in sizes)
        if not global_valid:
            raise DistributedError('Global batch has no valid targets')

        # Resolve update controls and the objective before local backward calls.
        lr, wd, momentum = source_schedule(self.training, step, total_steps)
        for g in self.optimizer.param_groups:
            g['lr'] = g['initial_lr'] * lr
            g['weight_decay'] = g[
                'initial_wd'
            ] * wd / self.training.optimizer.weight_decay if self.training.optimizer.weight_decay > 0 else 0.0
            g['momentum'] = momentum
        passes = self.model.execution.passes
        if (
            self.model.execution.recurrent
            and step / total_steps < 1 - self.training.recurrence_transition_fraction
        ):
            passes = 1
        objective = build_objective(self.training.objective, step=step, total_steps=total_steps)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        meta = bool(
            self.training.meta.every and step % self.training.meta.every == 0
            and self.training.accumulation_steps == 1 and len(batches) == 1
        )
        calls = 0

        def backward():
            nonlocal calls
            prepared = batches
            if self.corruption is not None:
                prepared = [
                    self.corruption.apply(b, rank=self.rank, epoch=epoch, step=step, stream=i).batch
                    for i, b in enumerate(batches)
                ]
            if meta:
                calls = 2
                eta = self.training.meta.distance * (
                    lr if self.config.meta_step_schedule == 'lr' else 1
                )
                return self._meta(objective, prepared[0], passes, eta)
            loss_value = 0.0
            for batch in prepared:
                count = loss_tokens(batch)
                if not count:
                    continue
                loss = self._loss(objective, batch, passes)
                # The optimizer averages ranks: global-token mode compensates with world_size.
                # Source mode weights every rank and local microbatch equally.
                fraction = 1 / len(
                    prepared
                ) if self.config.normalization == 'source_rank_mean' else self.world_size * count / global_valid
                (loss * fraction).backward()
                loss_value += float(loss.detach()) * fraction
                calls += 1
            return loss_value

        local_loss = phase('forward/backward', backward)
        phase(
            'finite loss', lambda: None if math.isfinite(local_loss) else
            (_ for _ in ()).throw(ValueError('Nonfinite objective'))
        )

        # The optimizer owns gradient synchronization; metric reductions follow it.
        self.optimizer.step()
        if self.ema is not None and step % self.training.ema_every == 0:
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    self.ema[name].lerp_(p.detach(), 1 - self.ema_beta)
            self.ema_updates += 1
        totals = torch.tensor([local_loss, calls], dtype=torch.float64, device=self.device)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        row = dict(
            step=step + 1,
            epoch=epoch,
            loss=float(totals[0]) / self.world_size,
            tokens=global_valid,
            input_token_presentations=sum(s['inputs'] for s in sizes),
            microbatches=sum(s['microbatches'] for s in sizes),
            objective_calls=int(totals[1]),
            passes=passes,
            optimizer_updated=True,
            meta_applied=meta,
            lr_multiplier=lr,
            weight_decay=wd,
            normalization=self.config.normalization,
            numerics=self.config.numerics,
            source_commit=SOURCE_COMMIT,
            collective_counts=dict(self.optimizer.collective_counts)
        )
        row[
            'collective_counts_scope'
        ] = 'Optimizer gradient/parameter collectives only; excludes presence, phase, metadata and metric guards.'
        self.optimizer.zero_grad(set_to_none=True)
        self.rows.append(row)
        return row

    def fit(
        self,
        data,
        *,
        steps_per_epoch=None,
        max_steps=None,
        validation=None,
        byte_counts=None,
        epoch_observer=None,
        resume=False,
        stop_before_step=None
    ):
        if getattr(data, 'transform_spec', None) is not None:
            raise ValueError('Distributed transforms are not validated')
        stream = isinstance(data, SourcePackedStream)
        self._source_progress = None

        def resolve():
            if resume:
                if self._pending_resume is None or self._pending_resume[0] is not data:
                    raise ValueError(
                        'Load a resumable checkpoint with this source stream before fit'
                    )
                if data.batches_read != self._pending_resume[1]['cursor']:
                    raise ValueError('Source stream advanced after the checkpoint was loaded')
            elif self._pending_resume is not None:
                raise ValueError('This trainer has a pending checkpoint; pass resume=True')
            if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
                raise ValueError('max_steps must be positive')
            if stream:
                if data.rank != self.rank or data.world_size != self.world_size:
                    raise ValueError('Source stream shard mismatch')
                return max(
                    1,
                    round(
                        data.total_tokens * self.training.epochs /
                        (data.B * data.T * self.world_size * self.training.accumulation_steps)
                    )
                )
            count = getattr(data, 'num_batches', len(data) if hasattr(data, '__len__') else None)
            per = steps_per_epoch if steps_per_epoch is not None else math.ceil(
                count / self.training.accumulation_steps
            ) if count else 0
            if not per:
                raise ValueError('Supply a sized finite source or steps_per_epoch')
            return per * self.training.epochs

        total = phase('fit horizon', resolve)
        all_equal(total, 'planned horizon')
        start_step = 0
        if resume:
            progress = self._pending_resume[1]
            start_step = progress['step']
            all_equal((start_step, progress['cursor'], total), 'resume cursor and schedule')
            self._pending_resume = None
        elif self.training.ema_every:
            self.ema_beta = self.training.ema_decay_per_epoch ** (
                self.training.ema_every / (total / self.training.epochs)
            )
            self.ema = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
            self.ema_updates = 0
        result = FitResult()

        def stop_at_boundary():
            if stop_before_step is None:
                return False
            local = phase('planned stop', lambda: bool(stop_before_step(result.steps)))
            stop = torch.tensor(int(local), device=self.device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                result.stop_reason = 'training_budget'
                return True
            return False

        def finish_epoch(epoch):
            if self.training.schedule.swa_last_epochs:
                self.swa.append(parameter_snapshot(self.model))
                self.swa = self.swa[-self.training.schedule.swa_last_epochs:]
            if validation is not None:
                batches = validation.batches() if hasattr(validation, 'batches') else validation(
                ) if callable(validation) else iter(validation)
                result.validation.append(dict(epoch=epoch, **self.evaluate(batches, byte_counts)))
            if epoch_observer is not None:
                phase('epoch observer', lambda: epoch_observer(epoch, result))

        # Source accumulation groups may cross an estimated epoch boundary.
        if stream:
            current = phase('source prefetch', lambda: next(data))
            epoch = current[2]
            while epoch <= self.training.epochs and (max_steps is None or result.steps < max_steps):
                if stop_at_boundary():
                    break

                def collect():
                    nonlocal current
                    group = []
                    for _ in range(self.training.accumulation_steps):
                        group.append(current[:2])
                        current = next(data)
                    return group

                group = phase('source accumulation', collect)
                row = self.step(
                    group, step=start_step + result.steps, total_steps=total, epoch=epoch
                )
                result.history.append(row)
                result.steps += 1
                result.tokens += row['tokens']
                next_epoch = torch.tensor(current[2], device=self.device)
                dist.all_reduce(next_epoch, op=dist.ReduceOp.MAX)
                if next_epoch.item() != epoch:
                    finish_epoch(epoch)
                    epoch = int(next_epoch)
            if result.steps:
                # The live stream has already read the first batch for the next update.
                # Replay starts one batch earlier so that fit prefetches the same row.
                self._source_progress = (
                    data, start_step + result.steps, data.batches_read - 1, total
                )
        else:
            per = total // self.training.epochs
            for epoch in range(1, self.training.epochs + 1):
                iterator = phase(
                    'epoch iterator', lambda: iter(
                        data.batches(epoch) if hasattr(data, 'batches') else data(epoch)
                        if callable(data) else data
                    )
                )
                for _ in range(per):
                    if stop_at_boundary():
                        break
                    group = phase(
                        'finite accumulation',
                        lambda: list(islice(iterator, self.training.accumulation_steps))
                    )
                    row = self.step(group, step=result.steps, total_steps=total, epoch=epoch)
                    result.history.append(row)
                    result.steps += 1
                    result.tokens += row['tokens']
                    if max_steps is not None and result.steps >= max_steps:
                        break
                if result.stop_reason is not None:
                    break
                finish_epoch(epoch)
                if max_steps is not None and result.steps >= max_steps:
                    break
        return result

    def parameter_averages(self):
        # Correct EMA by actual update count; SWA weights recent snapshots more heavily.
        result = {}
        if self.ema_updates:
            result['ema'] = {
                n: p / (1 - self.ema_beta ** self.ema_updates)
                for n, p in self.ema.items()
            }
        if self.swa:
            denominator = sum(range(1, len(self.swa) + 1))
            result['recency_average'] = {
                n: sum(s[n] * ((i + 1) / denominator) for i, s in enumerate(self.swa))
                for n in self.swa[0]
            }
        return result

    @torch.no_grad()
    def evaluate(self, batches, byte_counts):
        # Reduce accumulated loss/byte totals, rather than averaging rank means.
        metrics = LossMetrics()
        was_training = self.model.training
        self.model.eval()

        def local():
            if byte_counts is None:
                raise ValueError('Tokenizer byte counts are required')
            for raw in batches:
                batch = normalise_batch(raw)
                batch = {k: v.to(self.device) for k, v in batch.items() if v is not None}
                x, y = batch.pop('tokens'), batch.pop('targets')
                mask = batch.pop('loss_mask', None)
                batch.pop('source_indices', None)
                with amp_context(self.device, self.dtype):
                    losses = CrossEntropy().token_losses(self.model, x, y, **batch)
                if not torch.isfinite(losses).all():
                    raise ValueError('Nonfinite evaluation loss')
                if mask is not None:
                    y = y.masked_fill(~mask.bool(), -1)
                metrics.update(losses, y, byte_counts)

        try:
            phase('evaluation', local)
            return metrics.compute(distributed=True, device=self.device)
        finally:
            self.model.train(was_training)

    def _resume_environment(self):
        return dict(
            training=asdict(self.training),
            runtime=asdict(self.runtime),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            matmul_precision=torch.get_float32_matmul_precision(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()
        )

    def _resume_payload(self, stream):
        if (
            self.device.type != 'cpu' or not isinstance(stream, SourcePackedStream) or self.failed
            or self._source_progress is None or self._source_progress[0] is not stream
        ):
            raise ValueError(
                'Resume checkpoints require a completed update boundary of a CPU source fit'
            )
        _, step, cursor, total = self._source_progress
        if (
            stream.batches_read != cursor + 1 or self.rows[-1]['step'] != step
            or cursor != step * self.training.accumulation_steps
        ):
            raise ValueError('The trainer or stream advanced since the resumable fit')
        return dict(
            environment=self._resume_environment(),
            stream=stream.resume_identity(),
            step=step,
            cursor=cursor,
            total_steps=total,
            rng=torch.get_rng_state(),
            ema=self.ema,
            ema_beta=self.ema_beta,
            ema_updates=self.ema_updates,
            swa=self.swa,
            collective_counts=self.optimizer.collective_counts
        )

    def _validate_resume(self, stream, state):
        if self.device.type != 'cpu' or not isinstance(stream, SourcePackedStream):
            raise ValueError('Exact resume requires a CPU source stream')
        if (
            stream.rank != self.rank or stream.world_size != self.world_size
            or stream.resume_identity() != state['stream']
            or self._resume_environment() != state['environment']
        ):
            raise ValueError('Resume source stream, training or runtime differs')
        microbatches = stream.num_steps * self.training.epochs
        accumulation = self.training.accumulation_steps
        horizon = max(1, round(microbatches / accumulation))
        if (
            type(state['step']) is not int
            or not 0 < state['step'] <= math.ceil(microbatches / accumulation)
            or state['cursor'] != state['step'] * accumulation or state['total_steps'] != horizon
        ):
            raise ValueError('Invalid resume update cursor or schedule horizon')
        torch.Generator().set_state(state['rng'])
        parameters = dict(self.model.named_parameters())
        averages = list(state['swa'])
        if self.training.ema_every:
            expected_updates = (state['step'] - 1) // self.training.ema_every + 1
            expected_beta = self.training.ema_decay_per_epoch ** (
                self.training.ema_every / (horizon / self.training.epochs)
            )
            if state['ema_updates'] != expected_updates or state['ema_beta'] != expected_beta:
                raise ValueError('Invalid resume EMA cadence')
            averages.append(state['ema'])
        elif state['ema'] is not None or state['ema_updates'] != 0 or state['ema_beta'] is not None:
            raise ValueError('Unexpected resume EMA state')
        if len(state['swa']) > self.training.schedule.swa_last_epochs or any(
            values is None or values.keys() != parameters.keys() or any(
                values[name].shape != p.shape or values[name].dtype != p.dtype
                for name, p in parameters.items()
            ) for values in averages
        ):
            raise ValueError('Invalid resume averaging state')

    def save_checkpoint(self, directory, *, metadata=None, stream=None):
        # Every rank writes its optimizer shard before rank zero publishes the manifest.
        directory = Path(directory)
        if stream is not None:
            resume_state = phase(
                'resume checkpoint validation', lambda: self._resume_payload(stream)
            )
            all_equal(
                (resume_state['step'], resume_state['cursor'], resume_state['total_steps']),
                'checkpoint update and source cursor'
            )

        def shard():
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / 'manifest.json').exists():
                raise ValueError('Checkpoint destination is already complete')
            torch.save(self.optimizer.state_dict(), directory / f'optimizer_rank{self.rank}.pt')
            if stream is not None:
                torch.save(resume_state, directory / f'resume_rank{self.rank}.pt')

        phase('checkpoint shards', shard)

        def finish():
            if self.rank:
                return
            torch.save(
                dict(
                    format='slowrun-distributed-v1',
                    spec=self.model.spec.to_dict(),
                    state_dict={
                        n: v.detach().cpu()
                        for n, v in self.model.state_dict().items()
                    },
                    parameter_dtypes={
                        n: str(p.dtype)
                        for n, p in self.model.named_parameters()
                    },
                    averages=self.parameter_averages(),
                    metadata=metadata or {}
                ), directory / 'model.pt'
            )
            files = ['model.pt'] + [f'optimizer_rank{i}.pt' for i in range(self.world_size)]
            if stream is not None:
                files += [f'resume_rank{i}.pt' for i in range(self.world_size)]
            manifest = dict(
                schema_version=2 if stream is not None else 1,
                world_size=self.world_size,
                config=asdict(self.config),
                source_commit=SOURCE_COMMIT,
                sha256={n: sha256_file(directory / n)
                        for n in files},
                complete_resume=stream is not None
            )
            (directory
             / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

        phase('checkpoint manifest', finish)
        return directory / 'manifest.json'

    def load_checkpoint(self, directory, *, stream=None):
        directory = Path(directory)

        def prepare():
            manifest = json.loads((directory / 'manifest.json').read_text())
            if (
                manifest['world_size'] != self.world_size
                or manifest['config'] != asdict(self.config)
            ):
                raise ValueError('Checkpoint world/config differs')
            resume_files = {f'resume_rank{i}.pt' for i in range(self.world_size)}
            expected_files = {'model.pt'
                              } | {f'optimizer_rank{i}.pt'
                                   for i in range(self.world_size)}
            if manifest.get('complete_resume'):
                expected_files |= resume_files
            if manifest['sha256'].keys() != expected_files or manifest['schema_version'] != (
                2 if manifest.get('complete_resume') else 1
            ):
                raise ValueError('Checkpoint manifest file set or schema differs')
            for name, digest in manifest['sha256'].items():
                if Path(name).name != name or sha256_file(directory / name) != digest:
                    raise ValueError('Checkpoint checksum/path mismatch')
            payload = torch.load(
                directory / 'model.pt', weights_only=True, map_location=self.device
            )
            shard = torch.load(
                directory / f'optimizer_rank{self.rank}.pt',
                weights_only=True,
                map_location=self.device
            )
            if (
                payload['format'] != 'slowrun-distributed-v1'
                or payload['spec'] != self.model.spec.to_dict()
                or shard.get('distributed_layout') != self.optimizer._layout()
            ):
                raise ValueError('Checkpoint spec/shard layout differs')
            state = self.model.state_dict()
            if (
                state.keys() != payload['state_dict'].keys() or any(
                    v.shape != payload['state_dict'][n].shape
                    or v.dtype != payload['state_dict'][n].dtype for n, v in state.items()
                )
            ):
                raise ValueError('Checkpoint tensor shape/dtype differs')
            self.optimizer.validate_state_dict(shard)
            resume_state = None
            if stream is not None:
                if not manifest.get('complete_resume'):
                    raise ValueError('Checkpoint does not contain complete resume state')
                resume_state = torch.load(
                    directory / f'resume_rank{self.rank}.pt', weights_only=True, map_location='cpu'
                )
                self._validate_resume(stream, resume_state)
            return payload, shard, resume_state

        payload, shard, resume_state = phase('checkpoint load validation', prepare)
        if resume_state is not None:
            all_equal(
                (resume_state['step'], resume_state['cursor'], resume_state['total_steps']),
                'loaded update and source cursor'
            )

        def apply():
            if resume_state is not None:
                stream.restore_cursor(resume_state['cursor'])
            self.model.load_state_dict(payload['state_dict'])
            self.optimizer._load_validated_state_dict(shard)
            self._pending_resume = None
            self._source_progress = None
            if resume_state is not None:
                self.ema = resume_state['ema']
                self.ema_beta = resume_state['ema_beta']
                self.ema_updates = resume_state['ema_updates']
                self.swa = resume_state['swa']
                self.optimizer.collective_counts = resume_state['collective_counts']
                torch.set_rng_state(resume_state['rng'])
                self._pending_resume = (stream, resume_state)

        phase('checkpoint load', apply)
        return payload['metadata']
