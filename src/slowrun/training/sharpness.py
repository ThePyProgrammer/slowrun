"""Functional-SAM equation11, Singh et al., arXiv:2502.02407v1 §4.1/appendixC.

Independent PyTorch implementation of the functional VJP, with copied state.
Ordinary SAM is a separately named diagnostic. No preconditioning or Hessians.
"""

import hashlib
import json
import os
from time import perf_counter

import torch
from torch.func import functional_call
from torch.nn import functional as F

from .teacher import tensor_hash

COUNTERS = (
    'clean_forward_calls', 'probe_forward_calls', 'clean_reverse_calls', 'probe_reverse_calls'
)


def validate_sharpness_runtime(training, runtime, model=None):
    if training.step_strategy is None:
        return
    training.validate()
    if (
        runtime.device != 'cpu' or runtime.precision != 'fp32' or runtime.compile
        or runtime.attention_backend != 'sdpa' or int(os.environ.get('WORLD_SIZE', '1')) != 1
        or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
    ):
        raise ValueError('Sharpness strategies require single-device eager CPU FP32 SDPA')
    if (
        model is not None and (
            any(p.dtype != torch.float32
                for p in model.parameters()) or any(p._backward_hooks for p in model.parameters())
        )
    ):
        raise ValueError(
            'Sharpness strategies need FP32 parameters without parameter backward hooks'
        )


def _finite(values, what):
    if any(v is not None and not torch.isfinite(v).all() for v in values):
        raise FloatingPointError('Nonfinite ' + what + '; outer optimizer was not called')


def _ce(logits, batch):
    valid = batch['targets'] != -1
    if batch.get('loss_mask') is not None:
        valid &= batch['loss_mask'].bool()
    losses = F.cross_entropy(
        logits.flatten(0, 1), batch['targets'].flatten(), ignore_index=-1, reduction='none'
    ).view_as(valid)
    return losses[valid].mean()


def _fingerprint(named):
    return hashlib.sha256(
        json.dumps([(name, tensor_hash(t)) for name, t in named], separators=(',', ':')).encode()
    ).hexdigest()


def sharpness_gradients(model, batches, spec, *, passes=None, observer=None, state=None):
    """Assign detached outer gradients only after every probe succeeds.

    The caller owns the one outer optimizer update. Live parameter/buffer tensors
    are never perturbed; functional_call substitutions are scoped by PyTorch.
    """
    spec.validate()
    if spec.rho == 0:
        raise ValueError('Zero radius must use the ordinary Trainer path')
    start = perf_counter()
    state = {} if state is None else state
    state.update(
        kind=spec.kind,
        rho=spec.rho,
        status='attempted',
        phase='snapshot',
        optimizer_updated=False,
        **{key: 0
           for key in COUNTERS},
        calls=[],
        clean_seconds=0.0,
        probe_seconds=0.0
    )
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    originals = [*params.items(), *[('buffer:' + name, t) for name, t in buffers.items()]]
    snapshots = [t.detach().clone() for _, t in originals]
    entry_rng = torch.get_rng_state().clone()
    fingerprint = _fingerprint(originals)
    state['original_fingerprint'] = fingerprint
    state['snapshot_tensor_bytes'] = sum(t.numel() * t.element_size() for t in snapshots)
    trainable = [name for name, p in params.items() if p.requires_grad]
    if not trainable:
        raise ValueError('Sharpness requires trainable parameters')
    counts = []
    for batch in batches:
        valid = batch['targets'] != -1
        if batch.get('loss_mask') is not None:
            valid &= batch['loss_mask'].bool()
        counts.append(int(valid.sum()))
    total = sum(counts)
    if total < 1:
        raise ValueError('Sharpness requires valid original targets')

    # Shadow tensors retain physical parameter shapes; live weights/buffers remain untouched.
    clean = {name: p.detach().clone().requires_grad_(p.requires_grad) for name, p in params.items()}
    accumulated = {name: None for name in trainable}
    residuals = []
    rngs = []
    loss_sum = 0.0

    def forward(weights, batch, phase):
        state['phase'] = phase + '_forward'
        state[phase + '_forward_calls'] += 1
        if observer is not None:
            observer(batch)
        kwargs = {
            k: v
            for k, v in batch.items()
            if k not in ('tokens', 'targets', 'loss_mask', 'source_indices')
        }
        copied_buffers = {name: b.detach().clone() for name, b in buffers.items()}
        logits = functional_call(
            model, (weights, copied_buffers), (batch['tokens'], ),
            dict(passes=passes, **kwargs),
            strict=True
        )
        _finite([logits], phase + ' logits')
        return logits

    try:
        clean_start = perf_counter()
        for stream, (batch, count) in enumerate(zip(batches, counts)):
            if not count:
                residuals.append(None)
                rngs.append(None)
                continue
            rngs.append(torch.get_rng_state().clone())
            logits = forward(clean, batch, 'clean')
            loss = _ce(logits, batch) * (count / total)
            _finite([loss], 'clean loss')
            state['phase'] = 'clean_reverse'
            state['clean_reverse_calls'] += 1
            grads = torch.autograd.grad(
                loss, [clean[name] for name in trainable] + [logits], allow_unused=True
            )
            _finite(grads, 'clean gradients')
            for name, g in zip(trainable, grads[:-1]):
                if g is not None:
                    accumulated[name] = g.detach().clone(
                    ) if accumulated[name] is None else accumulated[name] + g.detach()
            residuals.append(grads[-1].detach() if spec.kind == 'functional_sam' else None)
            loss_sum += float(loss.detach())
            state['calls'].append(
                dict(
                    stream=stream,
                    valid_targets=count,
                    input_tokens=batch['tokens'].numel(),
                    original_inputs_sha256=tensor_hash(batch['tokens']),
                    original_labels_sha256=tensor_hash(batch['targets']),
                    clean_rng_sha256=tensor_hash(rngs[-1])
                )
            )

        # Each residual is d(weighted CE)/d(logits): [batch, time, logical_vocab].
        # The direction norm reduces every trainable parameter coordinate to one scalar.
        state['clean_seconds'] = perf_counter() - clean_start
        state['phase'] = 'direction'
        norm = torch.stack(
            [g.double().square().sum() for g in accumulated.values() if g is not None]
        ).sum().sqrt()
        _finite([norm], 'gradient norm')
        state['clean_gradient_norm'] = float(norm)
        scale = spec.rho / max(float(norm), spec.epsilon)
        probe = {name: p.detach().clone() for name, p in params.items()}
        for name in trainable:
            if accumulated[name] is not None:
                probe[name].add_(accumulated[name], alpha=scale)
            probe[name].requires_grad_(True)
        _finite(probe.values(), 'perturbed parameters')
        state['actual_displacement_norm'] = float(
            torch.stack(
                [
                    (probe[name].detach() - params[name].detach()).double().square().sum()
                    for name in trainable
                ]
            ).sum().sqrt()
        )
        state['detached_residual_bytes'] = sum(
            r.numel() * r.element_size() for r in residuals if r is not None
        )
        state['shadow_parameter_bytes'] = 2 * sum(
            p.numel() * p.element_size() for p in params.values()
        )

        # Replay each clean RNG stream at perturbed shadow weights. Functional SAM uses
        # the fixed clean residual as a vector-Jacobian product; SAM differentiates probe CE.
        outer = {name: None for name in trainable}
        probe_ce = 0.0
        probe_start = perf_counter()
        for stream, (batch, count) in enumerate(zip(batches, counts)):
            if not count:
                continue
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(rngs[stream])
                logits = forward(probe, batch, 'probe')
                state['phase'] = 'probe_reverse'
                state['probe_reverse_calls'] += 1
                if spec.kind == 'functional_sam':
                    grads = torch.autograd.grad(
                        logits, [probe[name] for name in trainable],
                        grad_outputs=residuals[stream],
                        allow_unused=True
                    )
                else:
                    loss = _ce(logits, batch) * (count / total)
                    _finite([loss], 'probe loss')
                    probe_ce += float(loss.detach())
                    grads = torch.autograd.grad(
                        loss, [probe[name] for name in trainable], allow_unused=True
                    )
                _finite(grads, 'probe gradients')
                for name, g in zip(trainable, grads):
                    if g is not None:
                        outer[name] = g.detach().clone(
                        ) if outer[name] is None else outer[name] + g.detach()
        state['probe_seconds'] = perf_counter() - probe_start

        # Publish detached gradients only after every probe succeeded and passed finite checks.
        _finite(outer.values(), 'accumulated outer gradients')
        for name in trainable:
            params[name].grad = outer[name]
        state.update(
            status='complete',
            phase='ready_for_outer_update',
            clean_ce=loss_sum,
            probe_ce=probe_ce if spec.kind == 'sam' else None,
            valid_targets=total,
            post_clean_rng_sha256=tensor_hash(torch.get_rng_state())
        )
        return loss_sum
    except BaseException as error:
        for p in params.values():
            p.grad = None
        torch.set_rng_state(entry_rng)
        state.update(
            status='failed',
            failure=dict(type=type(error).__name__, message=str(error)),
            entry_rng_restored=True
        )
        raise
    finally:
        unchanged = all(torch.equal(t, snapshot) for (_, t), snapshot in zip(originals, snapshots))
        state['original_tensors_unchanged'] = unchanged
        state['final_fingerprint'] = _fingerprint(originals)
        state['strategy_seconds'] = perf_counter() - start
        if not unchanged:
            with torch.no_grad():
                for (_, tensor), snapshot in zip(originals, snapshots):
                    tensor.copy_(snapshot)
            for p in params.values():
                p.grad = None
            torch.set_rng_state(entry_rng)
            raise ValueError(
                'Unexpected live tensor mutation was restored; no outer optimizer update allowed'
            )
