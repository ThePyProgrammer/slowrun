"""Portable two-forward masked-input regularization with isolated noise streams."""

from dataclasses import dataclass
import hashlib
from time import perf_counter

import torch

from slowrun.runtime import synchronize

from .corruption import CorruptionResult, InputCorruption, corruption_seed
from .objectives import CrossEntropy


@dataclass(frozen=True)
class MaskedBatch:
    batch: dict
    rates: torch.Tensor
    rate_seed: int | None
    corruption: CorruptionResult


class MaskedInputRegularization:
    """Unnormalized clean CE + lambda * masked CE, with one optimizer update.

    last_metrics stores detached observations only. Identity is explicit rather
    than advanced by validation or mutable RNG state. Both forward graphs are
    retained until the caller backpropagates the returned sum.
    """

    def __init__(self, spec):
        self.spec = spec.validate()
        self.corruption = InputCorruption(spec.masking_spec(), model_vocab_size=spec.vocab_size)
        self.clean, self.masked = CrossEntropy(), CrossEntropy()
        self.clean.mir_branch, self.masked.mir_branch = "clean", "masked"
        self.last_metrics = {}

    def mask_batch(self, batch, *, rank=0, epoch=1, step=0, stream=0):
        # Sample one rate per [batch] row; InputCorruption broadcasts it over time.
        base = corruption_seed(self.spec.seed, rank=rank, epoch=epoch, step=step, stream=stream)
        if self.spec.min_rate == self.spec.max_rate:
            rates = torch.full(
                (batch["tokens"].size(0), ), self.spec.min_rate, dtype=torch.float32, device="cpu"
            )
            rate_seed = None
        else:
            payload = f"slowrun-mir-rate-v1:{base}".encode()
            rate_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & (2 ** 63 - 1)
            generator = torch.Generator(device="cpu").manual_seed(rate_seed)
            rates = self.spec.min_rate + (self.spec.max_rate - self.spec.min_rate) * torch.rand(
                (batch["tokens"].size(0), ), generator=generator, dtype=torch.float32, device="cpu"
            )
        result = self.corruption.apply(
            batch, rank=rank, epoch=epoch, step=step, stream=stream, rates=rates
        )
        return MaskedBatch(result.batch, rates, rate_seed, result)

    def __call__(
        self,
        model,
        tokens,
        targets,
        *,
        loss_mask=None,
        identity=None,
        branch_observer=None,
        **kwargs
    ):
        batch = dict(
            tokens=tokens,
            targets=targets,
            **{
                key: value
                for key, value in kwargs.items()
                if key in ("positions", "document_ids") and value is not None
            }
        )
        if loss_mask is not None:
            batch["loss_mask"] = loss_mask
        passes = kwargs.get("passes", getattr(getattr(model, "execution", None), "passes", 1))
        if self.spec.weight == 0:
            if branch_observer is not None:
                branch_observer(batch, self.clean, passes)
            return self.clean(model, tokens, targets, loss_mask=loss_mask, **kwargs)
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            raise ValueError("MIR's initial numerical contract requires FP32 without autocast")
        if (
            hasattr(model, "parameters")
            and any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters())
        ):
            raise ValueError("MIR requires FP32 model parameters")
        if hasattr(model, "spec"):
            self.spec.validate(model_vocab_size=model.spec.vocab_size)

        # Prepare noise once; both branches predict the same original [batch, time] targets.
        synchronize(tokens.device)
        start = perf_counter()
        masked = self.mask_batch(batch, **(identity or {}))
        synchronize(tokens.device)
        preparation_seconds = perf_counter() - start
        if branch_observer is not None:
            branch_observer(batch, self.clean, passes)
        start = perf_counter()
        clean_loss = self.clean(model, tokens, targets, loss_mask=loss_mask, **kwargs)
        synchronize(tokens.device)
        clean_seconds = perf_counter() - start
        if branch_observer is not None:
            branch_observer(masked.batch, self.masked, passes)
        start = perf_counter()
        masked_loss = self.masked(
            model, masked.batch["tokens"], targets, loss_mask=loss_mask, **kwargs
        )
        synchronize(tokens.device)
        masked_seconds = perf_counter() - start

        # Preserve both graphs for the caller's single backward/update; metrics are detached.
        loss = clean_loss + self.spec.weight * masked_loss
        self.last_metrics = dict(
            clean_ce=float(clean_loss.detach()),
            masked_ce=float(masked_loss.detach()),
            weight=self.spec.weight,
            weighted_masked_ce=float(masked_loss.detach()) * self.spec.weight,
            total_loss=float(loss.detach()),
            sampled_rates=masked.rates.tolist(),
            rate_seed=masked.rate_seed,
            mask_seed=masked.corruption.seed,
            eligible_tokens=masked.corruption.eligible_tokens,
            selected_tokens=masked.corruption.selected_tokens,
            changed_tokens=masked.corruption.changed_tokens,
            preparation_seconds=preparation_seconds,
            clean_forward_loss_seconds=clean_seconds,
            masked_forward_loss_seconds=masked_seconds,
            clean_forward_calls=1,
            masked_forward_calls=1,
            timing_scope="Noise preparation and synchronized forward+loss only; backward/update counted by outer step"
        )
        return loss
