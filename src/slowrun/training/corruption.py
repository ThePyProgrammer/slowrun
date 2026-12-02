"""Stateless, isolated input noise. Original labels and metadata remain untouched."""

from dataclasses import dataclass
import hashlib
import json

import torch

from .config import CorruptionSpec


def corruption_seed(seed, *, rank, epoch, step, stream):
    """Version-1 stream identity, independent of global RNG and validation calls."""
    identity = (seed, rank, epoch, step, stream)
    if any(type(i) is not int or i < 0 or i >= 2 ** 63 for i in identity) or epoch < 1:
        raise ValueError("Corruption identity needs nonnegative 63-bit integers and epoch >= 1")
    payload = json.dumps(["slowrun-input-corruption-v1", *identity], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & (2 ** 63 - 1)


@dataclass(frozen=True)
class CorruptionResult:
    batch: dict
    selected_mask: torch.Tensor | None
    eligible_tokens: int
    changed_tokens: int
    seed: int | None

    @property
    def selected_tokens(self):
        return int(self.selected_mask.sum()) if self.selected_mask is not None else 0


class InputCorruption:
    """Apply one policy to a normalized batch with caller-supplied stream identity.

    IDs are a contiguous tokenizer vocabulary. protected_ids must enumerate its
    special/delimiter/padding IDs; their semantic meaning cannot be inferred.
    CPU generators guarantee that noise never consumes model/device RNG streams.
    """

    def __init__(self, spec: CorruptionSpec, *, model_vocab_size):
        self.spec = spec.validate(model_vocab_size=model_vocab_size)
        allowed = torch.ones(spec.vocab_size, dtype=torch.bool, device="cpu")
        allowed[list(spec.protected_ids)] = False
        self.replacement_ids = torch.arange(spec.vocab_size, device="cpu")[allowed]

    def apply(self, batch, *, rank=0, epoch=1, step=0, stream=0, rates=None):
        seed = corruption_seed(self.spec.seed, rank=rank, epoch=epoch, step=step, stream=stream)
        tokens, targets = batch["tokens"], batch["targets"]
        if (
            tokens.ndim != 2 or tokens.dtype not in (torch.int32, torch.int64)
            or targets.shape != tokens.shape or targets.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "Corruption expects equally shaped integer (batch, time) tokens and targets"
            )
        if (
            torch.any((tokens < 0) | (tokens >= self.spec.vocab_size))
            or torch.any((targets < -1) | (targets >= self.spec.vocab_size))
        ):
            raise ValueError("Batch IDs must be real tokenizer IDs (targets may also be -1)")
        eligible = targets != -1
        for special_id in self.spec.protected_ids:
            eligible = eligible & (tokens != special_id)
        for name in ("loss_mask", "document_ids"):
            metadata = batch.get(name)
            if metadata is not None:
                if metadata.shape != tokens.shape:
                    raise ValueError(f"{name} must match the input shape for corruption")
                eligible = eligible & (metadata.bool() if name == "loss_mask" else metadata >= 0)

        # Eligibility is [batch, time]. Optional [batch, 1] rates broadcast only over time.
        eligible_cpu = eligible.cpu()
        count = int(eligible_cpu.sum())
        if rates is not None:
            if (
                not isinstance(rates, torch.Tensor)
                or rates.dtype not in (torch.float32, torch.float64)
                or rates.shape not in ((tokens.size(0), ), (tokens.size(0), 1))
                or not torch.isfinite(rates).all() or torch.any((rates < 0) | (rates > 1))
            ):
                raise ValueError("Rate override must be a finite floating per-row tensor in [0,1]")
            effective_rate = rates.detach().to(device="cpu", dtype=torch.float32).reshape(-1, 1)
            zero_rate = not bool(effective_rate.any())
        else:
            effective_rate, zero_rate = self.spec.rate, self.spec.rate == 0
        if zero_rate:
            return CorruptionResult(batch, None, count, 0, None)
        output = dict(batch, tokens=tokens.clone())
        if not count:
            return CorruptionResult(output, None, 0, 0, None)

        # Draw a full fixed layout from an isolated stream, then restrict writes to eligible slots.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        selected = (
            torch.rand(tokens.shape, generator=generator, device="cpu", dtype=torch.float32)
            < effective_rate
        ) & eligible_cpu
        if self.spec.kind == "replace":
            indices = torch.randint(
                len(self.replacement_ids), tokens.shape, generator=generator, device="cpu"
            )
            replacements = self.replacement_ids[indices]
        else:
            replacements = torch.full(
                tokens.shape, self.spec.mask_token_id, dtype=torch.int64, device="cpu"
            )
        selected = selected.to(tokens.device)
        output["tokens"][selected] = replacements.to(device=tokens.device,
                                                     dtype=tokens.dtype)[selected]
        changed = int((output["tokens"] != tokens).sum())
        return CorruptionResult(output, selected, count, changed, seed)
