"""Objectives consume features and a shared readout, independently of GPT layout."""

import math

import torch
from torch.nn import functional as F

from .config import MIRSpec, ObjectiveSpec


class CrossEntropy:

    def token_losses(self, model, tokens, targets, **kwargs):
        logits = model(tokens, **kwargs)
        # [batch, time, vocab] -> [batch * time, vocab] for CE; restore
        # [batch, time] losses so ignored labels/masks keep their anchor layout.
        return F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=-1, reduction="none"
        ).view_as(targets)

    def __call__(self, model, tokens, targets, *, loss_mask=None, **kwargs):
        return reduce_loss(self.token_losses(model, tokens, targets, **kwargs), targets, loss_mask)


def reduce_loss(losses, targets, loss_mask=None):
    # Boolean selection merges all target axes into one valid-target vector.
    mask = targets != -1
    if loss_mask is not None:
        if loss_mask.shape != targets.shape:
            raise ValueError("Loss mask must have the target shape")
        mask = mask & loss_mask.bool()
    if not mask.any():
        raise ValueError("An objective requires at least one valid target")

    return losses[mask].mean()


class SharedHeadMTP(CrossEntropy):
    """A single readout with shifted targets; no extra prediction heads.

    upstream_flat includes offsets crossing row boundaries, matching the archived
    fused kernel. document alignment stays within each row and, when provided,
    each document. Neither mode scores missing tail predictions.
    """

    def __init__(self, weights=(1.0, 0.5, 0.25), *, alignment="upstream_flat"):
        if alignment not in ("upstream_flat", "document"):
            raise ValueError("MTP alignment must be upstream_flat or document")
        if not weights or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("MTP weights must be finite and nonnegative")
        self.weights, self.alignment = tuple(weights), alignment

    def token_losses(self, model, tokens, targets, **kwargs):
        # Features: [batch, time, model_width]; logits retain batch/time and
        # use padded vocab only for the source flattened-offset convention.
        features = model.forward_features(tokens, **kwargs)
        logits = model.head(features, padded=self.alignment == "upstream_flat")
        losses = logits.sum(-1) * 0.0
        document_ids = kwargs.get("document_ids")

        for offset, weight in enumerate(self.weights):
            if self.alignment == "upstream_flat":
                # Flatten to tokens N = batch * time; score N-offset anchors
                # against shifted labels, including crossings between rows.
                count = targets.numel() - offset
                if count <= 0:
                    break
                scores, labels = logits.flatten(0, 1)[:count], targets.flatten()[offset:]
                term = F.cross_entropy(scores, labels, ignore_index=-1, reduction="none")
                # Missing tail predictions contribute zeros at their anchors.
                losses = losses + F.pad(term * weight, (0, offset)).view_as(targets)
            else:
                # Keep rows separate: labels/term are [batch, time-offset].
                count = targets.size(1) - offset
                if count <= 0:
                    break
                labels = targets[:, offset:]
                term = F.cross_entropy(
                    logits[:, :count].reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-1,
                    reduction="none"
                ).view_as(labels)
                if document_ids is not None:
                    # Equal nonnegative IDs prevent cross-document offsets;
                    # this [batch, time-offset] mask matches term, not vocab.
                    valid = (document_ids[:, :count]
                             == document_ids[:, offset:]) & (document_ids[:, :count] >= 0)
                    term = term * valid
                losses = losses + F.pad(term * weight, (0, offset))

        return losses


def objective_weights(spec, step=0, total_steps=1):
    if not 1 <= spec.predict <= len(spec.weights) or not 0 < spec.anneal_fraction <= 1:
        raise ValueError("Invalid MTP prediction count or annealing fraction")
    weights = [spec.weights[0]]
    fraction = step / max(1, total_steps)
    for offset in range(1, spec.predict):
        start = (spec.predict - 1 - offset) / (spec.predict - 1) * spec.anneal_fraction
        end = (spec.predict - offset) / (spec.predict - 1) * spec.anneal_fraction
        weights.append(spec.weights[offset] * min(1.0, max(0.0, (end - fraction) / (end - start))))
    return tuple(weights)


def build_objective(spec=None, *, step=0, total_steps=1, teacher=None):
    spec = spec or ObjectiveSpec()
    if spec.distillation is not None:
        spec.distillation.validate()
        if spec.kind != 'ce' or spec.backend != 'torch' or spec.mir is not None:
            raise ValueError('Distillation requires plain Torch CE')
        alpha = spec.distillation.effective_alpha(step, total_steps)
        if alpha == 0:
            return CrossEntropy()
        from .distillation import DistillationObjective
        return DistillationObjective(
            spec.distillation, teacher, alpha, step=step, total_steps=total_steps
        )
    if spec.mir is not None:
        if not isinstance(spec.mir, MIRSpec):
            raise ValueError("mir must be an MIRSpec or None")
        spec.mir.validate()
        if spec.kind != "ce" or spec.backend != "torch":
            raise ValueError("MIR supports only Torch CE")
        if spec.mir.weight > 0:
            from .mir import MaskedInputRegularization
            return MaskedInputRegularization(spec.mir)
    if spec.kind == "ce":
        return CrossEntropy()
    if spec.kind != "mtp":
        raise ValueError("Objective kind must be ce or mtp")
    weights = objective_weights(spec, step, total_steps)
    if spec.backend == "fp8":
        from slowrun.backends.fp8 import FP8SharedHeadMTP
        return FP8SharedHeadMTP(weights, alignment=spec.alignment)
    if spec.backend != "torch":
        raise ValueError("Objective backend must be torch or fp8")
    return SharedHeadMTP(weights, alignment=spec.alignment)
