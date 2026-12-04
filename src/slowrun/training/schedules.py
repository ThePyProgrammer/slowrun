"""Pure learning-rate, weight-decay, recurrence, and MTP schedules.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def iteration_count(cfg, step, total):
    """Portable recipe's two-stage recurrence count."""
    if cfg.num_iterations == 1:
        return 1
    return cfg.num_iterations if step / max(total, 1) >= 1 - cfg.iteration_transition_ratio else 1


def mtp_schedule(cfg, step, total):
    """Return fixed-length MTP weights; furthest offsets anneal first."""
    initial, result = (1.0, 0.5, 0.25, 0.125), [1.0]
    fraction, n = step / max(1, total), cfg.mtp_predict
    for k in range(1, n):
        start = (n - 1 - k) / (n - 1) * cfg.mtp_anneal_frac
        end = (n - k) / (n - 1) * cfg.mtp_anneal_frac
        result.append(initial[k] * min(1.0, max(0.0, (end - fraction) / (end - start))))
    return result


def schedule(cfg, step, total, steps_per_epoch):
    """Return the portable recipe's LR multiplier and absolute weight decay."""
    if total <= 0 or steps_per_epoch <= 0:
        raise ValueError("Total steps and steps per epoch must be positive")
    warmdown = round(cfg.warmdown_ratio * total)
    lr_mult = 1.0 if warmdown <= 0 or step <= total - warmdown else max(
        0.0, (total - step) / warmdown
    )
    swa_start = total - min(cfg.swa_last_epochs, cfg.num_epochs) * steps_per_epoch
    if cfg.swa_last_epochs and step >= swa_start:
        pos = (step - swa_start) % steps_per_epoch
        lr_mult = 0.05 + (max(lr_mult, 0.05)
                          - 0.05) * (1 + math.cos(math.pi * pos / steps_per_epoch)) / 2
    epoch = step / steps_per_epoch
    # Preserve absolute WD phase epochs; short smoke runs need not reach the final ramp.
    if epoch <= cfg.wd_phase1_epoch:
        wd = cfg.weight_decay
    elif epoch <= cfg.wd_phase2_epoch:
        mix = (epoch - cfg.wd_phase1_epoch) / (cfg.wd_phase2_epoch - cfg.wd_phase1_epoch)
        wd = cfg.weight_decay + mix * (cfg.wd_mid - cfg.weight_decay)
    else:
        mix = min(
            1, (epoch - cfg.wd_phase2_epoch) / max(1e-9, cfg.num_epochs - cfg.wd_phase2_epoch)
        )
        wd = cfg.wd_mid + mix * (cfg.wd_end - cfg.wd_mid)
    return lr_mult, wd


@dataclass(frozen=True)
class IterationScheduleStage:
    start_frac: float
    end_frac: float
    iterations: int


@dataclass(frozen=True)
class IterationSchedule:
    stages: tuple[IterationScheduleStage, ...]
    avg_iterations: float


def build_iteration_schedule(
    schedule_name,
    min_iterations,
    max_iterations,
    n_layer,
    transition_ratio,
):
    """Build the upstream constant or late-transition recurrence schedule."""
    if schedule_name not in ("constant", "late-transition"):
        raise ValueError("Schedule must be constant or late-transition")
    if max_iterations < 1:
        raise ValueError("--num-iterations must be >= 1")
    if n_layer <= 0:
        raise ValueError("--n_layer must be > 0")

    if schedule_name == "constant":
        avg_iterations = float(max_iterations)
        return IterationSchedule(
            stages=(IterationScheduleStage(0.0, 1.0, max_iterations), ),
            avg_iterations=avg_iterations,
        )

    if min_iterations < 1:
        raise ValueError("--min-iterations must be >= 1")
    if min_iterations > max_iterations:
        raise ValueError("--min-iterations must be <= --num-iterations")

    transition_duration = min(max(transition_ratio, 0.0), 1.0)

    if min_iterations == max_iterations or transition_duration >= 1.0 - 1e-9:
        stages = (IterationScheduleStage(0.0, 1.0, max_iterations), )
    elif transition_duration <= 1e-9:
        stages = (IterationScheduleStage(0.0, 1.0, min_iterations), )
    else:
        transition_start = 1.0 - transition_duration
        stages = (
            IterationScheduleStage(0.0, transition_start, min_iterations),
            IterationScheduleStage(transition_start, 1.0, max_iterations),
        )
    avg_iterations = sum((stage.end_frac - stage.start_frac) * stage.iterations for stage in stages)
    return IterationSchedule(
        stages=stages,
        avg_iterations=avg_iterations,
    )


def get_scheduled_iterations(schedule, step, total_steps):
    if total_steps <= 0:
        return schedule.stages[-1].iterations
    frac = min(max(step / total_steps, 0.0), 1.0)
    for stage in schedule.stages:
        if frac < stage.end_frac or stage is schedule.stages[-1]:
            return stage.iterations
    return schedule.stages[-1].iterations


def format_iteration_schedule(schedule):
    return ", ".join(
        f"{stage.start_frac:.3f}-{stage.end_frac:.3f}: {stage.iterations}x"
        for stage in schedule.stages
    )


def iteration_schedule_counts(schedule):
    return tuple(dict.fromkeys(stage.iterations for stage in schedule.stages))


def get_expected_scheduled_iterations(schedule, step, total_steps):
    return float(get_scheduled_iterations(schedule, step, total_steps))


def learning_rate_multiplier(
    step, total_steps, *, warmup_ratio=0.0, warmdown_ratio=0.4, final_fraction=0.0
):
    """Upstream linear warmup, hold, and linear warmdown schedule."""
    if total_steps < 1 or step < 0:
        raise ValueError("Use positive total steps and a nonnegative step")
    if not (0 <= warmup_ratio <= 1 and 0 <= warmdown_ratio <= 1 and 0 <= final_fraction <= 1):
        raise ValueError("Schedule fractions must be in [0, 1]")
    warmup = round(warmup_ratio * total_steps)
    warmdown = round(warmdown_ratio * total_steps)
    if warmup and step < warmup:
        return (step + 1) / warmup
    if not warmdown or step <= total_steps - warmdown:
        return 1.0
    progress = max(0.0, (total_steps - step) / warmdown)
    return progress + (1 - progress) * final_fraction


def muon_momentum(step, warmup_steps=300, start=0.85, end=0.95):
    """Linearly ramp Muon momentum, as in the upstream training loop."""
    if step < 0 or warmup_steps < 1:
        raise ValueError("Use a nonnegative step and positive momentum warmup")
    fraction = min(step / warmup_steps, 1)
    return start + fraction * (end - start)
