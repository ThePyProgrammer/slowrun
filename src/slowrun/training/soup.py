"""Frozen block-sketch trajectory averages from Tiny Track PRs #102 and #105.

This tracks parameter averages; evaluation combines their probabilities, not
their weights. See slowrun/THIRD_PARTY_NOTICES and recipes' source metadata.
"""

import copy
import math

import torch
import torch.distributed as dist


class TrajectorySoup:

    def __init__(self, spec, model, *, rank=0, world_size=1, device="cpu"):
        self.spec = copy.deepcopy(spec)
        self.blocks, self.horizon = self.spec["blocks"], self.spec["horizon"]
        self.weights = self.spec["weights"]
        self.names = [member["name"] for member in self.spec["members"]]
        self.coefficients = [member["coef"] for member in self.spec["members"]]
        if not self.blocks or not self.names or len(self.weights) != len(self.names):
            raise ValueError("Soup requires blocks, members, and matching mixture weights")
        if any(not math.isfinite(w) or w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError("Mixture weights must be finite, nonnegative, and nonzero")
        self.basis_size = len(self.blocks[0]["basis"][0])
        next_step = 1
        for index, block in enumerate(self.blocks):
            if (
                block["start"] != next_step or block["stop"] < block["start"]
                or len(block["basis"]) != block["stop"] - block["start"] + 1
            ):
                raise ValueError("Soup blocks must cover consecutive 1-based steps")
            if any(
                len(row) != self.basis_size or any(not math.isfinite(x) for x in row)
                for row in block["basis"]
            ):
                raise ValueError("Invalid sketch basis")
            for coefficients in self.coefficients:
                if (
                    len(coefficients) != len(self.blocks)
                    or len(coefficients[index]) != self.basis_size
                    or any(not math.isfinite(x) for x in coefficients[index])
                ):
                    raise ValueError("Invalid member coefficients")
            next_step = block["stop"] + 1
        if next_step != self.horizon + 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid horizon or rank configuration")
        if (
            world_size > 1 and (
                not dist.is_initialized() or dist.get_world_size() != world_size
                or dist.get_rank() != rank
            )
        ):
            raise ValueError("Sharded soup requires a matching initialized process group")

        # Flatten logical parameter storage into contiguous rank-owned coordinate intervals.
        self.params, self.world_size = list(model.parameters()), world_size
        self.total = sum(p.numel() for p in self.params)
        self.chunk = math.ceil(self.total / world_size)
        self.start, self.end = min(rank * self.chunk,
                                   self.total), min((rank + 1) * self.chunk, self.total)
        self.plan, offset = [], 0
        for parameter in self.params:
            low, high = max(offset, self.start), min(offset + parameter.numel(), self.end)
            if low < high:
                self.plan.append(
                    (parameter, low - offset, high - offset, low - self.start, high - self.start)
                )
            offset += parameter.numel()

        # Each basis/member is a vector of this rank's owned coordinates, not a model copy.
        self.live = torch.zeros(self.end - self.start, dtype=torch.float32, device=device)
        self.sketch = [torch.zeros_like(self.live) for _ in range(self.basis_size)]
        self.members = [torch.zeros_like(self.live) for _ in self.names]
        self.block, self.position = 0, 0

    @property
    def done(self):
        return self.block == len(self.blocks)

    @torch.no_grad()
    def update(self, step):
        if self.done or step != self.blocks[self.block]["start"] + self.position:
            raise ValueError("Soup updates must visit every frozen step exactly once")
        block = self.blocks[self.block]
        for parameter, s0, s1, d0, d1 in self.plan:
            self.live[d0:d1].copy_(parameter.detach().reshape(-1)[s0:s1].float())
        for basis, weight in zip(self.sketch, block["basis"][self.position]):
            basis.add_(self.live, alpha=weight)
        self.position += 1

        # Fold the completed block's basis into members, then reuse zeroed sketch storage.
        if step == block["stop"]:
            for member, coefficients in zip(self.members, self.coefficients):
                for basis, weight in zip(self.sketch, coefficients[self.block]):
                    member.add_(basis, alpha=weight)
            for basis in self.sketch:
                basis.zero_()
            self.block, self.position = self.block + 1, 0

    @torch.no_grad()
    def load_member(self, index):
        if not self.done or not 0 <= index < len(self.members):
            raise ValueError("Complete the frozen trajectory before loading a valid member")
        padded = torch.zeros(self.chunk, dtype=torch.float32, device=self.live.device)
        padded[:self.end - self.start] = self.members[index]
        if self.world_size > 1:
            parts = [torch.empty_like(padded) for _ in range(self.world_size)]
            dist.all_gather(parts, padded)
            full = torch.cat(parts)[:self.total]
        else:
            full = padded[:self.total]

        # Remove rank padding before restoring every parameter's physical shape.
        offset = 0
        for parameter in self.params:
            parameter.copy_(full[offset:offset + parameter.numel()].view_as(parameter))
            offset += parameter.numel()
