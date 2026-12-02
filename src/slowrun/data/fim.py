"""Document-local bounded FIM fragments with explicit labels and token ledgers."""

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from .io import load_tensors


@dataclass(frozen=True)
class FIMResult:
    tokens: torch.Tensor
    roles: torch.Tensor  # 1 original token, 2 inserted control


@dataclass(frozen=True)
class FIMChoice:
    mode: str
    a: int | None = None
    b: int | None = None
    reason: str = "rate"


def _body(tokens, spec):
    if tokens.ndim != 1 or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("FIM content must be a one-dimensional integer tensor")
    if torch.isin(tokens, torch.tensor(spec.marker_ids, device=tokens.device,
                                       dtype=tokens.dtype)).any():
        raise ValueError("FIM markers must be absent from natural source content")
    protected = set((*spec.protected_ids, spec.padding_id))
    lo, hi = 0, tokens.numel()
    while lo < hi and int(tokens[lo]) in protected:
        lo += 1
    while hi > lo and int(tokens[hi - 1]) in protected:
        hi -= 1
    interior = torch.isin(
        tokens[lo:hi], torch.tensor(tuple(protected), device=tokens.device, dtype=tokens.dtype)
    ).any()
    return lo, hi, bool(interior)


def fim_permutation(tokens, spec, *, a, b, mode="psm"):
    """Manual PSM/SPM oracle surface; cuts index the body after edge delimiters.

    Manual cuts may be equal or at n for defined empty segments. Automatic
    sampling deliberately follows the pinned author's distinct indices in [0,n).
    """
    spec.validate()
    lo, hi, interior = _body(tokens, spec)
    if (
        interior or mode not in ("psm", "spm") or type(a) is not int or type(b) is not int
        or not 0 <= a <= b <= hi - lo
    ):
        raise ValueError("Invalid FIM mode/cuts or internal protected delimiter")
    # All pieces are 1D token spans; cuts apply only to the body inside protected edges.
    prefix, middle, suffix = tokens[lo:lo + a], tokens[lo + a:lo + b], tokens[lo + b:hi]
    first, second = (prefix, suffix) if mode == "psm" else (suffix, prefix)
    pieces = (
        tokens[:lo], tokens.new_tensor([spec.prefix_id]
                                       ), first, tokens.new_tensor([spec.suffix_id]), second,
        tokens.new_tensor([spec.middle_id]), middle, tokens[hi:]
    )
    roles = [torch.full_like(piece, 2 if i in (1, 3, 5) else 1) for i, piece in enumerate(pieces)]
    return FIMResult(torch.cat(pieces), torch.cat(roles))


def fim_choice(tokens, spec, *, epoch=1, document_id=0, fragment_id=0):
    """Stateless CPU route/pivots shared by all rank shards."""
    spec.validate()
    if (
        any(type(i) is not int or not 0 <= i < 2 ** 63 for i in (epoch, document_id, fragment_id))
        or epoch < 1
    ):
        raise ValueError("FIM identity requires epoch >= 1 and nonnegative doc/fragment IDs")
    lo, hi, interior = _body(tokens, spec)
    if spec.probability == 0:
        return FIMChoice("forward", reason="off")
    if interior:
        return FIMChoice("forward", reason="protected")
    if hi - lo < 2:
        return FIMChoice("forward", reason="short")
    payload = json.dumps(
        ["slowrun-fim-v1", spec.seed, epoch, document_id, fragment_id], separators=(",", ":")
    )
    seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & (2 ** 63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draw = float(torch.rand((), generator=generator, device="cpu", dtype=torch.float32))
    mode = "psm" if draw < spec.psm_rate else "spm" if draw < spec.probability else "forward"
    if mode == "forward":
        return FIMChoice(mode)
    cuts = torch.randperm(hi - lo, generator=generator, device="cpu")[:2].sort().values.tolist()
    return FIMChoice(mode, *cuts)


class FIMBatches:
    """One document-local fragment per row, complete global batches only.

    DataSpec/build_batches supplies the exact disabled/evaluation path. The
    transform_spec/accounting interface is shared with R2L, not its row format.
    """

    def __init__(self, data, model_spec, data_spec, *, rank=0, world_size=1):
        data_spec.validate(vocab_size=model_spec.vocab_size)
        self.spec = self.transform_spec = data_spec.fim
        if self.spec is None or self.spec.probability == 0:
            raise ValueError("Use build_batches for the exact zero/off loader")
        self.sequence_len, self.batch_size = model_spec.context_length, data_spec.batch_size
        if (
            self.sequence_len < 5
            or any(type(i) is not int for i in (self.batch_size, rank, world_size))
            or self.batch_size < 1 or world_size < 1 or not 0 <= rank < world_size
        ):
            raise ValueError("FIM needs context >= 5 and valid batch/rank dimensions")
        data = load_tensors(data) if isinstance(data, (str, Path)) else data
        tokens, starts = data["tokens"], data["doc_starts"]
        if (
            tokens.ndim != 1 or starts.ndim != 1 or not tokens.numel() or not starts.numel()
            or tokens.dtype not in (torch.int32, torch.int64)
            or starts.dtype not in (torch.int32, torch.int64) or int(starts[0]) != 0
            or int(starts[-1]) >= tokens.numel() or torch.any(starts[1:] <= starts[:-1])
        ):
            raise ValueError(
                "FIM caches require flat integer tokens and nonempty increasing document starts"
            )
        if torch.any((tokens < 0) | (tokens >= model_spec.vocab_size)):
            raise ValueError("FIM source IDs must belong to the real model vocabulary")
        if torch.isin(
            tokens, torch.tensor(self.spec.marker_ids, dtype=tokens.dtype, device=tokens.device)
        ).any():
            raise ValueError("FIM marker IDs must be absent from the natural source cache")
        self.tokens = tokens.to(device="cpu", dtype=torch.int64)
        self.docs = self.tokens.tensor_split(starts[1:].tolist())
        self.capacity = self.sequence_len - 3
        self.fragments = [list(doc.split(self.capacity)) for doc in self.docs]
        self.fragment_count = sum(len(parts) for parts in self.fragments)
        self.rank, self.world_size = rank, world_size
        self.num_batches = self.fragment_count // (self.batch_size * world_size)
        if not self.num_batches:
            raise ValueError("Not enough FIM fragments for a complete global batch")
        self.retained_rows = self.num_batches * self.batch_size * world_size
        self.shuffle = data_spec.document_shuffle
        self.order, self.next_epoch, self.epoch_records = list(range(len(self.docs))), 1, []

    def batches(self, epoch=1):
        if self.shuffle:
            if epoch != self.next_epoch:
                raise ValueError("Consume FIM training epochs in order")
            if epoch > 1:
                permutation = torch.randperm(
                    len(self.docs),
                    generator=torch.Generator(device="cpu").manual_seed(epoch),
                    device="cpu"
                )
                self.order = [self.order[i] for i in permutation.tolist()]
            self.next_epoch += 1
        record = dict(
            epoch=epoch,
            source_tokens=self.tokens.numel(),
            source_documents=len(self.docs),
            fragments_planned=self.fragment_count,
            retained_fragments=self.retained_rows,
            original_tokens_retained=0,
            original_tokens_dropped_tail=0,
            controls_inserted_planned=0,
            controls_dropped_tail=0,
            psm_fragments_planned=0,
            spm_fragments_planned=0,
            forward_fragments_planned=0,
            short_fallback_fragments_planned=0,
            protected_fallback_fragments_planned=0,
            yielded_batches=0,
            input_presentations=0,
            natural_input_presentations=0,
            control_input_presentations=0,
            padding_input_presentations=0,
            natural_targets=0,
            control_target_slots_ignored=0,
            padding_target_slots_ignored=0,
            psm_fragments_yielded=0,
            spm_fragments_yielded=0,
            forward_fragments_yielded=0
        )
        rows, docs, roles, modes = [], [], [], []
        digest = hashlib.sha256()
        for doc_id in self.order:
            for fragment_id, fragment in enumerate(self.fragments[doc_id]):
                choice = fim_choice(
                    fragment, self.spec, epoch=epoch, document_id=doc_id, fragment_id=fragment_id
                )
                digest.update(
                    json.dumps(
                        [doc_id, fragment_id, choice.mode, choice.a, choice.b, choice.reason]
                    ).encode()
                )
                record[choice.mode + "_fragments_planned"] += 1
                if choice.reason in ("short", "protected"):
                    record[choice.reason + "_fallback_fragments_planned"] += 1
                if choice.mode == "forward":
                    transformed = FIMResult(
                        torch.cat((fragment.new_tensor([self.spec.forward_id]), fragment)),
                        torch.cat((fragment.new_tensor([2]), torch.ones_like(fragment)))
                    )
                else:
                    transformed = fim_permutation(
                        fragment, self.spec, a=choice.a, b=choice.b, mode=choice.mode
                    )
                controls = int((transformed.roles == 2).sum())
                record["controls_inserted_planned"] += controls
                if len(rows) >= self.retained_rows:
                    record["original_tokens_dropped_tail"] += fragment.numel()
                    record["controls_dropped_tail"] += controls
                    continue
                record["original_tokens_retained"] += fragment.numel()
                row = torch.full(
                    (self.sequence_len + 1, ),
                    self.spec.padding_id,
                    dtype=torch.int64,
                    device="cpu"
                )
                role = torch.zeros_like(row)
                doc = torch.full_like(row, -1)
                n = transformed.tokens.numel()
                row[:n], role[:n], doc[:n] = transformed.tokens, transformed.roles, doc_id
                rows.append(row)
                roles.append(role)
                docs.append(doc)
                modes.append(choice.mode)
        record["choice_sha256"] = digest.hexdigest()
        self.epoch_records.append(record)

        # Stack [retained_rows, sequence_len + 1]; score only natural targets with
        # matching nonnegative document IDs, excluding inserted controls and padding.
        rows, docs, roles = map(torch.stack, (rows, docs, roles))
        targets = rows[:, 1:].clone()
        valid = (roles[:, 1:] == 1) & (docs[:, :-1] == docs[:, 1:]) & (docs[:, 1:] >= 0)
        targets[~valid] = -1
        order = (
            torch.randperm(
                self.retained_rows,
                generator=torch.Generator(device="cpu").manual_seed(epoch + 1000),
                device="cpu"
            ) if self.shuffle else torch.arange(self.retained_rows, device="cpu")
        )
        for index in range(self.num_batches):
            start = (index * self.world_size + self.rank) * self.batch_size
            selected = order[start:start + self.batch_size]
            input_roles, target_roles = roles[selected, :-1], roles[selected, 1:]
            record["yielded_batches"] += 1
            record["input_presentations"] += input_roles.numel()
            for name, value in (("natural", 1), ("control", 2), ("padding", 0)):
                record[name + "_input_presentations"] += int((input_roles == value).sum())
            record["natural_targets"] += int(valid[selected].sum())
            record["control_target_slots_ignored"] += int((target_roles == 2).sum())
            record["padding_target_slots_ignored"] += int((target_roles == 0).sum())
            for row_id in selected.tolist():
                record[modes[row_id] + "_fragments_yielded"] += 1
            yield dict(
                tokens=rows[selected, :-1].contiguous(),
                targets=targets[selected].contiguous(),
                document_ids=docs[selected, :-1].contiguous(),
                positions=torch.arange(self.sequence_len)
            )

    def accounting(self):
        fields = (
            "yielded_batches", "input_presentations", "natural_input_presentations",
            "control_input_presentations", "padding_input_presentations", "natural_targets",
            "control_target_slots_ignored", "padding_target_slots_ignored", "psm_fragments_yielded",
            "spm_fragments_yielded", "forward_fragments_yielded"
        )
        return dict(
            scope="Yielded batches per rank, not certified optimizer work; planned source/tail/route counts are global",
            unique_natural_source_tokens=self.tokens.numel(),
            rank=self.rank,
            world_size=self.world_size,
            totals={key: sum(record[key] for record in self.epoch_records)
                    for key in fields},
            epochs=copy.deepcopy(self.epoch_records)
        )
