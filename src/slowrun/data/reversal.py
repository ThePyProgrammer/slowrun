"""Document-local protected-span reversal and direction-conditioned row packing."""

import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from .io import load_tensors


def reverse_document(tokens, protected_ids=()):
    """Reverse maximal content spans, retaining protected delimiters in place."""
    if tokens.ndim != 1 or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Document content must be a one-dimensional integer tensor")
    output = tokens.clone()
    if not protected_ids:
        return tokens.flip(0)
    protected = torch.tensor(tuple(protected_ids), dtype=tokens.dtype, device=tokens.device)
    stops = torch.nonzero(torch.isin(tokens, protected), as_tuple=False).flatten().tolist()

    # Reverse each 1D span independently; protected delimiter indices stay fixed.
    start = 0
    for stop in (*stops, tokens.numel()):
        output[start:stop] = tokens[start:stop].flip(0)
        start = stop + 1
    return output


def reversal_choice(spec, epoch, document_id):
    """Same whole-document choice on every rank, independent of model RNG."""
    if any(type(i) is not int or not 0 <= i < 2 ** 63 for i in (epoch, document_id)) or epoch < 1:
        raise ValueError("R2L identity needs epoch >= 1 and nonnegative document ID")
    if spec.probability in (0, 1):
        return bool(spec.probability)
    payload = json.dumps(["slowrun-r2l-v1", spec.seed, epoch, document_id], separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & (2 ** 63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return bool(
        torch.rand((), generator=generator, device="cpu", dtype=torch.float32) < spec.probability
    )


class R2LBatches:
    """Finite enabled-training loader; use build_batches for exact zero/off paths.

    Prefix each document and each row, protecting continuation conditioning.
    Direction targets and padding are ignored; original source tokens are not
    new data. Accounting records yielded batches, not successful optimizer work.
    """

    def __init__(self, data, model_spec, data_spec, *, rank=0, world_size=1):
        data_spec.validate(vocab_size=model_spec.vocab_size)
        self.spec = data_spec.r2l
        self.transform_spec = self.spec
        if self.spec is None or self.spec.probability == 0:
            raise ValueError("Use build_batches for the unchanged zero/off loader")
        data = load_tensors(data) if isinstance(data, (str, Path)) else data
        tokens, starts = data["tokens"], data["doc_starts"]
        if (
            tokens.ndim != 1 or starts.ndim != 1 or not tokens.numel() or not starts.numel()
            or tokens.dtype not in (torch.int32, torch.int64)
            or starts.dtype not in (torch.int32, torch.int64) or int(starts[0]) != 0
            or int(starts[-1]) >= tokens.numel() or torch.any(starts[1:] <= starts[:-1])
        ):
            raise ValueError(
                "R2L caches need integer flat tokens and strictly increasing nonempty document starts"
            )
        if torch.any((tokens < 0) | (tokens >= model_spec.vocab_size)):
            raise ValueError("Source IDs must belong to the model's real vocabulary")
        if torch.any((tokens == self.spec.forward_id) | (tokens == self.spec.reverse_id)):
            raise ValueError(
                "Direction IDs must be reserved and absent from natural source documents"
            )
        self.tokens = tokens.to(device="cpu", dtype=torch.int64)
        self.docs = self.tokens.tensor_split(starts[1:].tolist())
        self.batch_size, self.sequence_len = data_spec.batch_size, model_spec.context_length
        if (
            any(type(i) is not int for i in (self.batch_size, rank, world_size))
            or self.batch_size < 1 or world_size < 1 or not 0 <= rank < world_size
        ):
            raise ValueError("Invalid R2L batch dimensions or rank")
        self.rank, self.world_size = rank, world_size
        rows = math.ceil((self.tokens.numel() + len(self.docs)) / self.sequence_len)
        self.num_batches = rows // (self.batch_size * world_size)
        if not self.num_batches:
            raise ValueError("Not enough R2L rows for a complete global batch")
        self.retained_rows = self.num_batches * self.batch_size * world_size
        self.shuffle = data_spec.document_shuffle
        self.order, self.next_epoch = list(range(len(self.docs))), 1
        self.epoch_records = []

    def batches(self, epoch=1):
        if self.shuffle:
            if epoch != self.next_epoch:
                raise ValueError("Consume R2L training epochs in order")
            if epoch > 1:
                permutation = torch.randperm(
                    len(self.docs),
                    generator=torch.Generator(device="cpu").manual_seed(epoch),
                    device="cpu"
                )
                self.order = [self.order[i] for i in permutation.tolist()]
            self.next_epoch += 1
        choices = [reversal_choice(self.spec, epoch, i) for i in range(len(self.docs))]
        direction = [
            self.spec.reverse_id if reverse else self.spec.forward_id for reverse in choices
        ]
        token_parts, id_parts, role_parts = [], [], []
        for i in self.order:
            content = (
                reverse_document(self.docs[i],
                                 (*self.spec.protected_ids,
                                  *self.spec.reserved_ids)) if choices[i] else self.docs[i]
            )
            token_parts.append(torch.cat((torch.tensor([direction[i]]), content)))
            id_parts.append(torch.full((content.numel() + 1, ), i, dtype=torch.int64))
            # Roles: 0 padding, 1 original source, 2 document prefix, 3 row prefix.
            role_parts.append(torch.cat((torch.tensor([2]), torch.ones_like(content))))
        stream, ids, roles = map(torch.cat, (token_parts, id_parts, role_parts))
        capacity = self.retained_rows * self.sequence_len
        consumed = min(capacity, stream.numel())
        record = dict(
            epoch=epoch,
            source_tokens=self.tokens.numel(),
            source_documents=len(self.docs),
            packed_rows_planned=self.retained_rows,
            payload_padding_slots_planned=max(0, capacity - stream.numel()),
            reversed_documents=sum(choices),
            direction_sha256=hashlib.sha256(bytes(choices)).hexdigest(),
            original_tokens_retained=int((roles[:consumed] == 1).sum()),
            original_tokens_dropped_tail=int((roles[consumed:] == 1).sum()),
            document_prefixes_added=len(self.docs),
            document_prefixes_dropped_tail=int((roles[consumed:] == 2).sum()),
            yielded_batches=0,
            input_presentations=0,
            natural_input_presentations=0,
            document_prefix_input_presentations=0,
            row_prefix_input_presentations=0,
            padding_input_presentations=0,
            natural_targets=0,
            control_target_slots_ignored=0,
            padding_target_slots_ignored=0
        )
        self.epoch_records.append(record)

        def payload(values, padding):
            result = torch.full((capacity, ), padding, dtype=torch.int64)
            result[:consumed] = values[:consumed]
            return result.view(self.retained_rows, self.sequence_len)

        stream, ids, roles = payload(stream, self.spec.padding_id), payload(ids,
                                                                            -1), payload(roles, 0)
        # Add one direction token per [retained_rows, sequence_len] payload row.
        # The resulting [rows, sequence_len + 1] matrices shift into inputs/targets.
        headers = torch.tensor(direction, dtype=torch.int64)[ids[:, 0]]
        rows = torch.cat((headers[:, None], stream), dim=1)
        documents = torch.cat((ids[:, :1], ids), dim=1)
        row_roles = torch.cat((torch.full_like(roles[:, :1], 3), roles), dim=1)

        # Controls and padding are inputs only; targets must stay within the same document.
        targets = rows[:, 1:].clone()
        valid = (
            (row_roles[:, 1:] == 1) & (documents[:, :-1] == documents[:, 1:])
            & (documents[:, 1:] >= 0)
        )
        targets[~valid] = -1
        order = (
            torch.randperm(
                self.retained_rows,
                generator=torch.Generator(device="cpu").manual_seed(epoch + 1000),
                device="cpu"
            ) if self.shuffle else torch.arange(self.retained_rows)
        )
        for index in range(self.num_batches):
            start = (index * self.world_size + self.rank) * self.batch_size
            selected = order[start:start + self.batch_size]
            input_roles, target_roles = row_roles[selected, :-1], row_roles[selected, 1:]
            record["yielded_batches"] += 1
            record["input_presentations"] += input_roles.numel()
            record["natural_input_presentations"] += int((input_roles == 1).sum())
            record["document_prefix_input_presentations"] += int((input_roles == 2).sum())
            record["row_prefix_input_presentations"] += int((input_roles == 3).sum())
            record["padding_input_presentations"] += int((input_roles == 0).sum())
            record["natural_targets"] += int(valid[selected].sum())
            record["control_target_slots_ignored"] += int((target_roles == 2).sum())
            record["padding_target_slots_ignored"] += int((target_roles == 0).sum())
            yield dict(
                tokens=rows[selected, :-1].contiguous(),
                targets=targets[selected].contiguous(),
                document_ids=documents[selected, :-1].contiguous(),
                positions=torch.arange(self.sequence_len)
            )

    def accounting(self):
        fields = (
            "yielded_batches", "input_presentations", "natural_input_presentations",
            "document_prefix_input_presentations", "row_prefix_input_presentations",
            "padding_input_presentations", "natural_targets", "control_target_slots_ignored",
            "padding_target_slots_ignored"
        )
        return dict(
            scope="Yielded batches per rank, not certified optimizer work; source/tail counts describe planned full-epoch global packing",
            unique_natural_source_tokens=self.tokens.numel(),
            rank=self.rank,
            world_size=self.world_size,
            totals={key: sum(record[key] for record in self.epoch_records)
                    for key in fields},
            epochs=copy.deepcopy(self.epoch_records)
        )
