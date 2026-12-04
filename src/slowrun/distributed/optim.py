"""Source-traced ZeRO-2-style optimizer from Q Labs Slowrun tiny/train.py.

Pinned source ee822184ef48d5dc7390f717fe61ae4df32f0526, lines752-954.
MIT attribution: slowrun/THIRD_PARTY_NOTICES. No DDP gradient reduction.
"""

import copy

import torch
import torch.distributed as dist

from slowrun.training.optim import POLAR_COEFFS
from .collectives import DistributedError, all_equal, phase


def adamw_update(p, grad, m, v, step, lr, beta1, beta2, eps, wd):
    # All tensors share the owned parameter slice; step advances only when active.
    p.mul_(1 - lr * wd)
    m.lerp_(grad, 1 - beta1)
    v.lerp_(grad.square(), 1 - beta2)
    bias1 = 1 - beta1 ** step
    bias2 = 1 - beta2 ** step
    p.add_(m / ((v / bias2).sqrt() + eps), alpha=-(lr / bias1))


def muon_update(
    grads,
    params,
    momentum_buffer,
    variance_buffer,
    momentum_t,
    lr_t,
    wd_t,
    beta2_t,
    active_mask,
    ns_steps,
    red_dim,
    *,
    numerics='source'
):
    # Preserve the source's operation order and dtype conversions, including BF16 scalars.
    # grads/params/momentum: [owned_matrices, rows, cols]; active: [owned_matrices, 1, 1].
    momentum = momentum_t.to(grads.dtype)
    active = active_mask.to(grads.dtype)
    update = (1 - momentum) * active
    momentum_buffer.mul_(1 - update).add_(grads * update)
    g = grads.lerp(momentum_buffer, momentum) * active

    # Normalize each matrix, then form the smaller square Gram matrix per owner.
    x = g.to(torch.bfloat16 if numerics == 'source' else torch.float32)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS[:ns_steps]:
        if g.size(-2) > g.size(-1):
            gram = x.mT @ x
            x = a * x + x @ (b * gram + c * (gram @ gram))
        else:
            gram = x @ x.mT
            x = a * x + (b * gram + c * (gram @ gram)) @ x
    # Keep the reduced axis: variance is [owned, rows, 1] or [owned, 1, cols].
    # norm/new_norm are [owned, 1, 1], preserving each matrix's overall update norm.
    g = x
    beta2 = beta2_t.to(g.dtype)
    mean = g.float().square().mean(dim=red_dim, keepdim=True)
    count = g.size(red_dim)
    norm = (mean.sum(dim=(-2, -1), keepdim=True) * count).sqrt()
    variance_update = (1 - beta2) * active.to(variance_buffer.dtype)
    variance_buffer.mul_(1 - variance_update).add_(mean.to(variance_buffer.dtype) * variance_update)
    scale = variance_buffer.clamp_min(1e-10).rsqrt()
    new_norm = (mean * count * scale.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = scale * (norm / new_norm.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # The sign agreement mask gates decay coordinate by coordinate; inactive owners freeze.
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    cautious = (g * params) >= 0
    params.sub_((lr * g + lr * wd * params * cautious) * active)


class ShardedMuonAdamW(torch.optim.Optimizer):
    """Original matrix/first-axis ownership, plus agreed presence/finite guards."""

    def __init__(
        self,
        groups,
        *,
        names=None,
        numerics='source',
        compile_updates=False,
        transposed_parameters=()
    ):
        if not dist.is_initialized():
            raise ValueError('Enter distributed_session before constructing the optimizer')
        if numerics not in ('source', 'fp32_reference'):
            raise ValueError('Unknown distributed optimizer numerics')
        groups = [dict(g, params=list(g['params'])) for g in groups]
        for g in groups:
            g.setdefault('eps', 1e-10)
            g.setdefault('beta2', 0.95)
            g.setdefault('ns_steps', 5)

        super().__init__(groups, {})
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.numerics = numerics
        self.transposed_parameters = {id(p) for p in transposed_parameters}
        self.names = dict(names or {})
        self.collective_counts = {}
        self.failed = False

        # Agree on layout and controls before compiling or issuing gradient collectives.
        phase('optimizer layout', self._validate)
        all_equal(self._layout(include_rank=False), 'optimizer group/parameter layout')
        all_equal(self._controls(), 'initial optimizer controls')
        self.adam_kernel = torch.compile(
            adamw_update, dynamic=False, fullgraph=True
        ) if compile_updates else adamw_update
        self.muon_kernel = torch.compile(
            muon_update, dynamic=False, fullgraph=True
        ) if compile_updates else muon_update

    def _validate(self):
        seen = set()
        for g in self.param_groups:
            if not g['params'] or g['kind'] not in ('adamw', 'muon'):
                raise ValueError('Nonempty AdamW/Muon groups required')
            if g.get('row_equilibrate', False):
                raise ValueError('Source distributed Muon does not use row equilibration')
            first = g['params'][0]
            for p in g['params']:
                if (
                    id(p) in seen or p.is_meta or not p.is_contiguous()
                    or p.dtype not in (torch.float32, torch.bfloat16)
                ):
                    raise ValueError('Unique contiguous real FP32/BF16 parameters required')
                seen.add(id(p))
                if id(p) in self.transposed_parameters and (p.ndim != 2 or g['kind'] != 'adamw'):
                    raise ValueError(
                        'Source transpose mapping applies only to matrix Adam parameters'
                    )
                if (
                    g['kind'] == 'muon' and (
                        p.ndim != 2 or p.shape != first.shape or p.dtype != first.dtype
                        or p.device != first.device
                    )
                ):
                    raise ValueError('Muon groups require homogeneous matrices')
                if p.ndim == 0 and p.numel() >= 1024:
                    raise ValueError('Large Adam parameter must have a first dimension')
                if dist.get_backend() == 'gloo' and p.device.type != 'cpu':
                    raise ValueError('Gloo reference requires CPU parameters')
                if (
                    dist.get_backend() == 'nccl'
                    and p.device != torch.device('cuda', torch.cuda.current_device())
                ):
                    raise ValueError('NCCL parameters must use the local CUDA device')
                if (
                    self.numerics == 'fp32_reference'
                    and (p.device.type != 'cpu' or p.dtype != torch.float32)
                ):
                    raise ValueError('fp32_reference numerics requires CPU FP32 parameters')

    def _layout(self, *, include_rank=True):
        groups = []
        for g in self.param_groups:
            groups.append(
                dict(
                    kind=g['kind'],
                    parameters=[
                        dict(
                            name=self.names.get(id(p), str(i)),
                            shape=list(p.shape),
                            dtype=str(p.dtype),
                            optimizer_shape=list(
                                p.T.shape if id(p) in self.transposed_parameters else p.shape
                            )
                        ) for i, p in enumerate(g['params'])
                    ],
                    betas=list(g.get('betas', ())),
                    eps=g['eps'],
                    ns_steps=g['ns_steps'],
                    beta2=g['beta2']
                )
            )
        return dict(
            schema_version=1,
            rank=self.rank if include_rank else None,
            world_size=self.world_size,
            numerics=self.numerics,
            groups=groups
        )

    def _controls(self):
        return [
            {
                k: g.get(k)
                for k in ('lr', 'weight_decay', 'momentum', 'betas', 'eps', 'beta2', 'ns_steps')
            } for g in self.param_groups
        ]

    def state_dict(self):
        value = super().state_dict()
        value['distributed_layout'] = self._layout()
        return value

    def validate_state_dict(self, state_dict):
        if state_dict.get('distributed_layout') != self._layout():
            raise ValueError('Optimizer shard rank/world/numerics/layout mismatch')
        if len(state_dict.get('param_groups', ())) != len(self.param_groups):
            raise ValueError('Optimizer shard groups differ')

        # Reconstruct this rank's expected state shapes before accepting saved tensors.
        expected = {}
        for saved, g in zip(state_dict['param_groups'], self.param_groups):
            ps = g['params']
            if len(saved['params']) != len(ps):
                raise ValueError('Optimizer shard parameter count differs')
            for index, p in zip(saved['params'], ps):
                if g['kind'] == 'muon':
                    if p is not ps[0]:
                        continue
                    count = (len(ps) + self.world_size - 1) // self.world_size
                    reduced = (count, p.shape[-2],
                               1) if p.shape[-2] >= p.shape[-1] else (count, 1, p.shape[-1])
                    expected[index] = (
                        p.dtype,
                        dict(momentum_buffer=(count, *p.shape), second_momentum_buffer=reduced)
                    )
                else:
                    source = p.T if id(p) in self.transposed_parameters else p
                    shape = tuple(source.shape)
                    if p.numel() >= 1024 and shape[0] % self.world_size == 0:
                        shape = (shape[0] // self.world_size, *shape[1:])
                    expected[index] = (p.dtype, dict(exp_avg=shape, exp_avg_sq=shape))
        for index, state in state_dict.get('state', {}).items():
            if index not in expected:
                raise ValueError('Unknown optimizer shard state owner')
            dtype, fields = expected[index]
            if set(state) - {'step'} != set(fields):
                raise ValueError('Optimizer shard state fields differ')
            if 'step' in state and (type(state['step']) is not int or state['step'] < 1):
                raise ValueError('Invalid Adam step counter')
            for name, shape in fields.items():
                value = state[name]
                if (
                    not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != dtype or not torch.isfinite(value).all()
                ):
                    raise ValueError('Optimizer shard state shape/dtype/finite check failed')

    def load_state_dict(self, state_dict):
        self.validate_state_dict(state_dict)
        return self._load_validated_state_dict(state_dict)

    def _load_validated_state_dict(self, state_dict):
        value = copy.copy(state_dict)
        value.pop('distributed_layout')
        return super().load_state_dict(value)

    def _reduce(self, output, input=None):
        op = dist.ReduceOp.AVG if dist.get_backend() == 'nccl' else dist.ReduceOp.SUM
        kind = 'reduce_scatter' if input is not None else 'all_reduce'
        self.collective_counts[kind] = self.collective_counts.get(kind, 0) + 1
        work = (
            dist.reduce_scatter_tensor(output, input, op=op, async_op=True)
            if input is not None else dist.all_reduce(output, op=op, async_op=True)
        )
        return work, output

    def _wait(self, pending):
        work, value = pending
        work.wait()
        # NCCL already averaged; Gloo's SUM needs division after completion.
        if dist.get_backend() != 'nccl':
            value.div_(self.world_size)
        return value

    def _gather(self, output, input):
        self.collective_counts['all_gather'] = self.collective_counts.get('all_gather', 0) + 1
        return dist.all_gather_into_tensor(output, input.contiguous(), async_op=True)

    @torch.no_grad()
    def step(self, closure=None):
        if self.failed:
            raise DistributedError('Failed distributed optimizer cannot continue')
        if closure is not None:
            raise ValueError('Distributed optimizer closures are unsupported')
        try:
            return self._step()
        except BaseException:
            self.failed = True
            raise

    @torch.no_grad()
    def _step(self):
        all_equal(self._controls(), 'optimizer step controls')
        params = [p for g in self.param_groups for p in g['params']]

        def validate_gradients():
            if any(
                p.grad is not None and
                (p.grad.is_sparse or p.grad.shape != p.shape or not torch.isfinite(p.grad).all())
                for p in params
            ):
                raise ValueError(
                    'Nonfinite or unsupported distributed gradient; no rank may update'
                )

        phase('finite gradients', validate_gradients)

        # A parameter present on any rank participates everywhere; missing local grads are zero.
        presence = torch.tensor(
            [int(p.grad is not None) for p in params], dtype=torch.int32, device=params[0].device
        )
        dist.all_reduce(presence, op=dist.ReduceOp.MAX)
        active = {id(p): bool(flag) for p, flag in zip(params, presence.tolist())}

        # Launch all reductions first. Adam shards the logical first axis; Muon owns
        # whole matrices, padded to [ceil(matrix_count / world) * world, rows, cols].
        reductions = []
        for g in self.param_groups:
            ps = g['params']
            if g['kind'] == 'adamw':
                infos = []
                for p in ps:
                    if not active[id(p)]:
                        continue
                    source = p.T if id(p) in self.transposed_parameters else p
                    # Readout storage is [vocabulary, width], but source Adam uses [width, vocabulary].
                    grad = p.grad if p.grad is not None else torch.zeros_like(p)
                    if id(p) in self.transposed_parameters:
                        grad = grad.T.contiguous()
                    small = p.numel() < 1024 or source.shape[0] % self.world_size != 0
                    shard = grad if small else torch.empty_like(
                        grad[:source.shape[0] // self.world_size]
                    )
                    pending = self._reduce(shard, None if small else grad)
                    infos.append((p, source, small, pending))
                reductions.append(infos)
            else:
                chunk = (len(ps) + self.world_size - 1) // self.world_size
                padded = chunk * self.world_size
                p = ps[0]
                stacked = torch.zeros((padded, *p.shape), dtype=p.dtype, device=p.device)
                mask = torch.zeros((padded, 1, 1), dtype=torch.bool, device=p.device)
                for i, p in enumerate(ps):
                    if p.grad is not None:
                        stacked[i].copy_(p.grad)
                    mask[i].fill_(active[id(p)])
                shard = torch.empty((chunk, *p.shape), dtype=p.dtype, device=p.device)
                reductions.append((self._reduce(shard, stacked), stacked, mask, chunk))

        # Consume reduced gradients, update only owned slices, then launch gathers.
        gathers = []
        for g, info in zip(self.param_groups, reductions):
            if g['kind'] == 'adamw':
                for p, source, small, pending in info:
                    grad = self._wait(pending)
                    size = source.shape[0] // self.world_size if not small else 0
                    owned = source if small else source[self.rank * size:(self.rank + 1) * size]
                    state = self.state[p]
                    if not state:
                        state.update(
                            step=0,
                            exp_avg=torch.zeros_like(owned, memory_format=torch.contiguous_format),
                            exp_avg_sq=torch.zeros_like(
                                owned, memory_format=torch.contiguous_format
                            )
                        )
                    state['step'] += 1
                    controls = [
                        torch.tensor(float(x))
                        for x in (state['step'], g['lr'], *g['betas'], g['eps'], g['weight_decay'])
                    ]
                    self.adam_kernel(owned, grad, state['exp_avg'], state['exp_avg_sq'], *controls)
                    if not small:
                        target = torch.empty_like(source, memory_format=torch.contiguous_format
                                                  ) if id(p) in self.transposed_parameters else p
                        gathers.append(
                            (
                                self._gather(target, owned),
                                target.T if id(p) in self.transposed_parameters else None,
                                [p] if id(p) in self.transposed_parameters else None
                            )
                        )
            else:
                pending, stacked, mask, chunk = info
                grad = self._wait(pending)
                ps = g['params']
                p = ps[0]
                start = self.rank * chunk
                count = min(chunk, max(0, len(ps) - start))
                state = self.state[p]
                if not state:
                    reduced = (chunk, p.shape[-2],
                               1) if p.shape[-2] >= p.shape[-1] else (chunk, 1, p.shape[-1])
                    state.update(
                        momentum_buffer=torch.zeros(
                            (chunk, *p.shape), dtype=p.dtype, device=p.device
                        ),
                        second_momentum_buffer=torch.zeros(reduced, dtype=p.dtype, device=p.device)
                    )
                updated = torch.zeros((chunk, *p.shape), dtype=p.dtype, device=p.device)
                if count:
                    owned = torch.stack(ps[start:start + count])
                    controls = [
                        torch.tensor(float(x)) for x in (
                            g['momentum'], g['lr'] * max(1.0, p.shape[-2] / p.shape[-1]) ** 0.5,
                            g['weight_decay'], g['beta2']
                        )
                    ]
                    self.muon_kernel(
                        grad[:count],
                        owned,
                        state['momentum_buffer'][:count],
                        state['second_momentum_buffer'][:count],
                        *controls,
                        mask[start:start + count],
                        g['ns_steps'],
                        -1 if p.shape[-2] >= p.shape[-1] else -2,
                        numerics=self.numerics
                    )
                    updated[:count].copy_(owned)
                gathers.append((self._gather(stacked, updated), stacked, ps))

        # Publish gathered owners back to physical parameter storage before the finite guard.
        for work, stacked, ps in gathers:
            work.wait()
            if ps is not None:
                if len(ps) == 1 and id(ps[0]) in self.transposed_parameters:
                    ps[0].copy_(stacked)
                else:
                    torch._foreach_copy_(ps, list(stacked[:len(ps)].unbind(0)))
        phase('finite updated parameters', lambda: self._check_finite(params))

    def _check_finite(self, params):
        values = list(params) + [
            v for state in self.state.values()
            for v in state.values() if isinstance(v, torch.Tensor)
        ]
        if any(not torch.isfinite(p).all() for p in values):
            raise ValueError(
                'Nonfinite updated parameters/state; distributed optimizer is fail-stop, not rolled back'
            )
