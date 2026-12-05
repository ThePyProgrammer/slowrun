"""Compare the pinned Tiny forward/backward and optimizer against the runner."""

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.distributed as dist

from slowrun import build_gpt, recipes, specs as S
from slowrun.backends import resolve_backend
from slowrun.experiment import RuntimeSpec
from slowrun.runtime import amp_context
from slowrun.studies import code_identity, content_hash
from slowrun.training.config import ObjectiveSpec
from slowrun.training.objectives import build_objective, objective_weights
from .collectives import all_equal, distributed_session, phase
from .config import DistributedConfig, SOURCE_COMMIT, SOURCE_SHA256
from .plan import runtime_identity, write_json
from .source_reference import copy_reference, reference_model
from .trainer import DistributedTrainer, source_schedule


class _Completed:
    """Future shape needed by the source optimizer's synchronous CPU adapter."""

    def get_future(self):
        return self

    def wait(self):
        pass


class _GlooReference:
    ReduceOp = dist.ReduceOp
    get_rank = staticmethod(dist.get_rank)
    get_world_size = staticmethod(dist.get_world_size)

    @staticmethod
    def all_reduce(value, *, op, async_op):
        # The source requests AVG; Gloo references use SUM followed by division.
        dist.all_reduce(value)
        value.div_(dist.get_world_size())
        return _Completed()

    @staticmethod
    def reduce_scatter_tensor(output, source, *, op, async_op):
        source = source.clone()
        _GlooReference.all_reduce(source, op=op, async_op=async_op)
        output.copy_(source.chunk(dist.get_world_size())[dist.get_rank()])
        return _Completed()

    @staticmethod
    def all_gather_into_tensor(output, source, *, async_op):
        # Keep the send buffer separate from views into the destination.
        dist.all_gather_into_tensor(output, source.contiguous().clone())
        return _Completed()


def freeze_preflight(output, *, repository, request):
    runtime = RuntimeSpec(**request['runtime'])
    world, batch, steps, seed = (
        request[key] for key in ('world_size', 'batch_size', 'steps', 'seed')
    )
    if (
        any(type(value) is not int or value < 1 for value in (world, batch, steps)) or steps > 8
        or type(seed) is not int or not 0 <= seed < 2 ** 63 - world or any(
            not math.isfinite(request[key]) or request[key] <= 0
            for key in ('rtol', 'atol', 'max_wall_seconds')
        ) or world > 8 or batch > 32 or type(request['schedule_updates']) is not int
        or request['schedule_updates'] < max(20, steps)
    ):
        raise ValueError(
            'Preflight requires bounded shapes, 1–8 steps, a seed and explicit tolerances'
        )
    if runtime.device == 'cpu':
        if runtime != RuntimeSpec() or request['full_size'] or request['fp8']:
            raise ValueError('CPU preflight uses small eager FP32 SDPA and next-token CE')
    elif (
        runtime.device != 'cuda' or runtime.precision != 'bf16'
        or runtime.attention_backend not in ('sdpa', 'fa3')
        or request['fp8'] and not request['full_size']
    ):
        raise ValueError('CUDA preflight requires BF16 and a full-size head for FP8')
    hardware = runtime_identity(runtime.device, world)
    if (runtime.attention_backend == 'fa3'
        or request['fp8']) and any(capability[0] != 9 for capability in hardware['capabilities']):
        raise ValueError('FA3 and FP8 preflight require Hopper on every rank')

    size = {} if request['full_size'] else dict(
        width=32, depth=4, heads=4, context_length=16, vocab_size=64
    )
    spec = recipes.tiny_current.model_spec(**size)
    spec = replace(
        spec, block=replace(spec.block, attention=replace(spec.block.attention, dropout=0))
    )
    protocol = dict(
        schema_version=1,
        request=request,
        code=code_identity(repository),
        hardware=hardware,
        source_commit=SOURCE_COMMIT,
        source_sha256=SOURCE_SHA256,
        model=spec.to_dict(),
        scope='Synthetic shifted tokens, dropout disabled, matched dtypes and optimizer coordinates. Optimizers receive the same independently checked source gradients.'
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'preflight.json', dict(protocol=protocol, sha256=content_hash(protocol)))


def _compare(actual, expected, tolerance, stage):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f'{stage} shape or dtype differs')
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError(f'{stage} contains a nonfinite value')
    actual, expected = actual.detach().float(), expected.detach().float()
    error = (actual - expected).abs()
    if not torch.all(error <= tolerance['atol'] + tolerance['rtol'] * expected.abs()):
        raise ValueError(
            f'{stage} exceeded frozen tolerances; max absolute error {float(error.max()):.8g}'
        )
    return float(error.max())


def _source_group_pairs(pairs, optimizer, reference_class):
    coordinates = {id(pair.local): pair for pair in pairs}
    shadow = {}
    named_groups = []
    for group in optimizer.param_groups:
        params = []
        for parameter in group['params']:
            pair = coordinates.get(id(parameter))
            if pair is None:
                raise ValueError(f'No source mapping for {optimizer.names[id(parameter)]}')
            # Keep source readout coordinates and use an owned tensor for each unpacked scalar.
            raw = pair.source_coordinate(pair.source)
            value = torch.nn.Parameter(raw.detach().clone(memory_format=torch.contiguous_format))
            shadow[id(parameter)] = value
            params.append(value)
        named_groups.append(dict(group, params=params))
    return reference_class(named_groups), shadow


def _check_deadline(deadline):
    if perf_counter() > deadline:
        raise TimeoutError('Preflight exceeded the frozen wall ceiling')


def _reference_loss(source, objective, tokens, targets, *, passes, step, horizon):
    weights = None
    if objective.backend == 'fp8':
        weights = targets.new_tensor(
            objective_weights(objective, step, horizon), dtype=torch.float32
        )
    # The pinned training loop averages the FP8 kernel's per-token losses before backward.
    return source(tokens, targets, num_iterations=passes, mtp_weights=weights).mean()


def compare_in_group(spec, request, *, repository, deadline):
    """Compare local predictions, losses, gradients, updated weights and owner states."""
    device = torch.device('cuda', torch.cuda.current_device()
                          ) if dist.get_backend() == 'nccl' else torch.device('cpu')
    runtime = RuntimeSpec(**request['runtime'])
    fp8 = request['fp8']
    objective_spec = recipes.tiny_current.training_spec(objective_backend='fp8'
                                                        ).objective if fp8 else ObjectiveSpec()
    training = recipes.tiny_current.training_spec(objective=objective_spec)
    torch.manual_seed(request['seed'])
    candidate = DistributedTrainer(
        build_gpt(spec, backend=runtime.attention_backend),
        training,
        runtime,
        config=DistributedConfig(seed=request['seed'])
    )
    backend = resolve_backend(runtime.attention_backend)

    def attention(q, k, v, *, causal, window_size):
        return backend(q, k, v, window_size=window_size)

    def prepare_reference():
        namespace = dict(
            dist=_GlooReference if device.type == 'cpu' else dist,
            flash_attn=SimpleNamespace(flash_attn_func=attention)
        )
        if fp8:
            from slowrun.backends.fp8 import _load_kernel
            namespace.update(
                FusedSoftcappedCrossEntropy=_load_kernel(device.index).FusedSoftcappedCrossEntropy,
                CE_KERNEL_VOCAB_SIZE=50304,
                MTP_X_S=100 / 448,
                MTP_W_S=1.6 / 448,
                MTP_GRAD_S=0.75 / 448
            )
        model, source = reference_model(
            repository, 'current', spec, namespace=namespace, optimizer=True
        )
        # Match the composable runner's parameter dtypes, including its FP32 readout.
        model = model.to(device=device, dtype=torch.float32)
        model.init_weights()
        if runtime.compile:
            for name in ('adamw_step_fused', 'muon_step_fused'):
                source[name] = torch.compile(source[name], dynamic=False, fullgraph=True)
        pairs = copy_reference(model, candidate.model)
        optimizer, shadow = _source_group_pairs(pairs, candidate.optimizer, source['DistMuonAdamW'])
        forward = torch.compile(model, dynamic=False) if runtime.compile else model
        return forward, pairs, optimizer, shadow

    source, pairs, reference_optimizer, shadow = phase(
        'preflight source mapping', prepare_reference
    )
    parameters = dict(candidate.model.named_parameters())
    names = {id(value): name for name, value in parameters.items()}
    generator = torch.Generator().manual_seed(request['seed'] + candidate.rank)
    rows = []
    steps = request['steps']
    horizon = request['schedule_updates']
    tolerance = {key: request[key] for key in ('rtol', 'atol')}
    passes = candidate.model.execution.passes
    for step in range(steps):
        step_start = perf_counter()

        def setup():
            _check_deadline(deadline)
            candidate.optimizer.zero_grad(set_to_none=True)
            source.zero_grad(set_to_none=True)
            tokens = torch.randint(
                spec.vocab_size, (request['batch_size'], spec.context_length + 1),
                generator=generator
            ).to(device)
            return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

        x, y = phase('preflight input preparation', setup)

        def local_backward():
            with amp_context(device, candidate.dtype):
                with torch.no_grad():
                    predictions = candidate.runner(x[:1], passes=passes)
                    source_predictions = source(x[:1], num_iterations=passes)
                    logits_error = _compare(
                        predictions, source_predictions, tolerance, 'predictions'
                    )
                local_loss = build_objective(objective_spec, step=step, total_steps=horizon
                                             )(candidate.runner, x, y, passes=passes)
            local_loss.backward()
            with amp_context(device, candidate.dtype):
                source_loss = _reference_loss(
                    source, objective_spec, x, y, passes=passes, step=step, horizon=horizon
                )
            source_loss.backward()
            loss_error = _compare(local_loss, source_loss, tolerance, 'loss')
            gradient_error = 0.0
            for pair in pairs:
                expected = pair.source_coordinate(pair.source.grad)
                actual = pair.local_coordinate(pair.local.grad)
                gradient_error = max(
                    gradient_error,
                    _compare(actual, expected, tolerance, f'gradient {names[id(pair.local)]}')
                )
                shadow[id(pair.local)].grad = expected.detach().contiguous().clone()
                # Identical optimizer input isolates update arithmetic from amplified
                # rounding differences in the independently checked backward pass.
                actual.copy_(expected)
            return dict(predictions=logits_error, loss=loss_error, gradients=gradient_error)

        errors = phase('preflight forward/backward', local_backward)
        # Use the same scheduled controls for both optimizers. The source kernels and collectives
        # run independently, with the same group/coordinate layout defined by the matched model.
        lr, wd, momentum = source_schedule(training, step, horizon)
        for local, original in zip(
            candidate.optimizer.param_groups, reference_optimizer.param_groups
        ):
            decay = local['initial_wd'] * wd / training.optimizer.weight_decay
            for group in (local, original):
                group.update(lr=local['initial_lr'] * lr, weight_decay=decay, momentum=momentum)
        reference_optimizer.step()
        candidate.optimizer.step()

        @torch.no_grad()
        def check_update():
            weight_error = state_error = 0.0
            for pair in pairs:
                expected = shadow[id(pair.local)]
                name = names[id(pair.local)]
                pair.update_source(expected)
                weight_error = max(
                    weight_error,
                    _compare(
                        pair.local_coordinate(pair.local), expected, tolerance, f'weights {name}'
                    )
                )
                actual_state = candidate.optimizer.state.get(pair.local, {})
                source_state = reference_optimizer.state.get(expected, {})
                if actual_state.keys() != source_state.keys():
                    raise ValueError(f'Optimizer state keys differ for {name}')
                for field, value in actual_state.items():
                    reference = source_state[field]
                    if isinstance(value, torch.Tensor):
                        state_error = max(
                            state_error, _compare(value, reference, tolerance, f'{name} {field}')
                        )
                    elif value != reference:
                        raise ValueError(f'Optimizer counter differs for {name}')
            return dict(weights=weight_error, optimizer_state=state_error)

        errors.update(phase('preflight weights and optimizer state', check_update))
        rows.append(dict(step=step + 1, max_abs=errors, seconds=perf_counter() - step_start))

    def replica_digest():
        digest = hashlib.sha256()
        for parameter in parameters.values():
            # View raw bytes to preserve BF16 values without a float conversion.
            raw = parameter.detach().reshape(-1).contiguous().view(torch.uint8)
            digest.update(memoryview(raw.cpu().numpy()))
        return digest.hexdigest()

    replicas = all_equal(
        phase('preflight replica digest', replica_digest), 'post-update replica digest'
    )
    return dict(updates=rows, replica_sha256=replicas)


def load_preflight(path, *, repository):
    envelope = json.loads(Path(path).read_text(encoding='utf-8'))
    protocol = envelope['protocol']
    if envelope['sha256'] != content_hash(protocol
                                          ) or protocol['code'] != code_identity(repository):
        raise ValueError('Preflight protocol or code identity changed')
    request = protocol['request']
    if runtime_identity(request['runtime']['device'],
                        request['world_size']) != protocol['hardware']:
        raise ValueError('Preflight runtime differs from its frozen identity')
    return protocol


def run_preflight(
    path,
    *,
    repository,
    rank=None,
    world_size=None,
    local_rank=None,
    init_method=None,
    run_directory=None
):
    start = perf_counter()
    path = Path(path).resolve()
    protocol = load_preflight(path, repository=repository)
    protocol_sha256 = content_hash(protocol)
    request = protocol['request']
    deadline = start + request['max_wall_seconds']
    rank = int(os.environ.get('RANK', 0 if rank is None else rank))
    world_size = int(os.environ.get('WORLD_SIZE', 1 if world_size is None else world_size))
    local_rank = int(os.environ.get('LOCAL_RANK', 0 if local_rank is None else local_rank))
    if world_size != request['world_size']:
        raise ValueError('Preflight launch world size differs')
    output = path.parent / 'preflight_run' if run_directory is None else Path(run_directory
                                                                              ).resolve()
    if init_method is None:
        init_method = 'env://' if 'RANK' in os.environ else (path.parent / 'rendezvous').as_uri()
    with distributed_session(
        device=request['runtime']['device'],
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        init_method=init_method,
        timeout_seconds=request['max_wall_seconds']
    ):
        phase('preflight output creation', lambda: output.mkdir() if rank == 0 else None)
        result = dict(status='failed', rank=rank, protocol_sha256=protocol_sha256)
        try:
            phase('preflight setup budget', lambda: _check_deadline(deadline))
            result.update(
                compare_in_group(
                    S.from_dict(protocol['model']),
                    request,
                    repository=repository,
                    deadline=deadline
                )
            )
            phase('preflight final budget', lambda: _check_deadline(deadline))
            result['status'] = 'complete'
        except BaseException as exc:
            result['failure'] = dict(type=type(exc).__name__, message=str(exc))
            raise
        finally:
            result['wall_seconds'] = perf_counter() - start
            write_json(output / f'rank{rank}.json', result)
    return result
