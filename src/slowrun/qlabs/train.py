"""Portable Tiny Track training recipe, meta-gradient update, and device fit probe.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from slowrun.data import PackedData
from slowrun.data.io import sha256_file
from slowrun.evaluation import evaluate
from slowrun.runtime import amp_context, gradient_accumulation_steps, resolve_device, seed_everything, synchronize
from slowrun.runtime.logging import module_summary
from slowrun.training.averaging import ParameterEMA, average_checkpoints, load_parameters, parameter_snapshot
from slowrun.training.meta import split_episode, temporary_adaptation
from slowrun.training.schedules import iteration_count, mtp_schedule, schedule

from .model import GPT
from .optim import build_optimizer
from .provenance import UPSTREAM_COMMIT


def train_update(model, raw_model, optimizer, batches, cfg, step, total, device, dtype, scaler):
    optimizer.zero_grad(set_to_none=True)
    count = sum(x.numel() for x, _ in batches)
    iterations, weights = iteration_count(cfg, step, total), mtp_schedule(cfg, step, total)
    logged_loss = 0.0

    def backward(parts):
        nonlocal logged_loss
        for x_cpu, y_cpu in parts:
            x, y = x_cpu.to(device), y_cpu.to(device)
            with amp_context(device, dtype):
                loss = model(x, y, iterations=iterations, mtp_weights=weights)
            # Complete unmasked [batch, time] rows: weight mean losses by actual input count.
            fraction = x.numel() / count
            scaler.scale(loss * fraction).backward()
            logged_loss += loss.detach().item() * fraction

    mg_applied = False
    if cfg.mg_every and step % cfg.mg_every == 0 and sum(x.size(0) for x, _ in batches) >= 2:
        support, query = split_episode(batches)
        backward(support)
        plastic = [p for block in raw_model.blocks for p in block.mlp.parameters()]
        with temporary_adaptation(plastic, cfg.mg_step_norm) as mg_applied:
            backward(query)
    else:
        backward(batches)

    # Temporary meta adaptation has restored weights before the single outer scaler step.
    scaler.unscale_(optimizer)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return dict(
        train_objective=logged_loss,
        processed_tokens=count,
        iterations=iterations,
        mg_applied=mg_applied,
        mtp_weights=weights,
        optimizer_step_applied=scaler.get_scale() >= old_scale
    )


def train(cfg, train_path, val_path, byte_counts):
    cfg.validate()
    seed_everything(cfg.seed)
    device, dtype = resolve_device(cfg)
    directory = Path(cfg.run_dir)
    if (directory / "result.json").exists() or (directory / "config.json").exists():
        raise FileExistsError(f"Choose a new run_dir; {directory} already contains a run")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    raw_model = GPT(cfg).to(device)
    module_summary(raw_model)
    optimizer = build_optimizer(raw_model, cfg)
    model = torch.compile(raw_model, dynamic=False) if cfg.use_compile else raw_model
    train_data, val_data = PackedData(train_path, cfg, True), PackedData(val_path, cfg, False)
    accum = gradient_accumulation_steps(
        cfg.effective_tokens, cfg.device_batch_size, cfg.sequence_len
    )
    per_epoch = math.ceil(train_data.num_batches / accum)
    total = per_epoch * cfg.num_epochs
    target = min(total, cfg.max_steps) if cfg.max_steps else total
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and dtype == torch.float16)
    beta = cfg.ema_decay_per_epoch ** (
        cfg.update_ema_every / per_epoch
    ) if cfg.update_ema_every else 0
    ema = ParameterEMA(raw_model, beta, cfg.ema_device) if cfg.update_ema_every else None
    print(
        f"{device} / {dtype}; microbatch={cfg.device_batch_size * cfg.sequence_len:,} tokens; accum={accum}"
    )
    print(
        f"{target} planned updates; smaller final updates count actual tokens. Not a leaderboard run."
    )
    initial = evaluate(model, val_data, byte_counts, cfg, device, dtype, cfg.num_iterations)
    print("Initial clean validation:", initial)
    history, validation, times, late_paths = [], [], [], []
    processed = 0
    step = 0
    best_loss = float("inf")
    best_kind = None
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def assess(kind, epoch):
        nonlocal best_loss, best_kind
        metrics = evaluate(model, val_data, byte_counts, cfg, device, dtype, cfg.num_iterations)
        entry = dict(kind=kind, epoch=epoch, step=step, processed_tokens=processed, **metrics)
        validation.append(entry)
        print(f"{kind}: CE={metrics['val_loss']:.5f}, BPB={metrics['val_bpb']:.5f}")
        if metrics["val_loss"] < best_loss:
            best_loss, best_kind = metrics["val_loss"], kind
            torch.save(
                dict(
                    config=asdict(cfg),
                    parameters=parameter_snapshot(raw_model),
                    upstream=UPSTREAM_COMMIT,
                    metrics=entry
                ), directory / "best.pt"
            )
        return entry

    for epoch in range(1, cfg.num_epochs + 1):
        batches = iter(train_data.batches(epoch))
        while step < target:
            group = []
            for _ in range(accum):
                pair = next(batches, None)
                if pair is None:
                    break
                group.append(pair)
            if not group:
                break
            lr_mult, wd = schedule(cfg, step, total, per_epoch)
            for param_group in optimizer.param_groups:
                param_group["lr"] = param_group["initial_lr"] * lr_mult
                param_group["weight_decay"] = (wd if param_group["initial_wd"] > 0 else 0.0)
                param_group["momentum"] = 0.85 + min(step / 300, 1) * 0.1
            model.train()
            synchronize(device)
            tick = time.perf_counter()
            entry = train_update(
                model, raw_model, optimizer, group, cfg, step, total, device, dtype, scaler
            )
            step += 1
            if ema is not None and step % cfg.update_ema_every == 0:
                ema.update(raw_model)
            synchronize(device)
            seconds = time.perf_counter() - tick
            times.append(seconds)
            processed += entry["processed_tokens"]
            entry.update(
                step=step,
                epoch=epoch,
                seconds=seconds,
                lr_multiplier=lr_mult,
                weight_decay=wd,
                tokens_per_second=entry["processed_tokens"] / seconds
            )
            history.append(entry)
            if step == 1 or step % 10 == 0 or step == target:
                print(
                    f"step {step}/{target} objective={entry['train_objective']:.4f} "
                    f"{entry['tokens_per_second']:,.0f} tok/s, recurrence={entry['iterations']}, MG={entry['mg_applied']}"
                )
        assess("live", epoch)
        if (
            cfg.swa_last_epochs
            and epoch > cfg.num_epochs - min(cfg.swa_last_epochs, cfg.num_epochs)
        ):
            path = directory / f"late_epoch_{epoch:03d}.pt"
            torch.save(parameter_snapshot(raw_model), path)
            late_paths.append(path)
        if step >= target:
            break

    # Assess declared parameter averages, restoring live weights before final serialization.
    live = parameter_snapshot(raw_model)
    if ema is not None and ema.updates:
        load_parameters(raw_model, ema.corrected())
        assess("ema", epoch)
    if len(late_paths) >= 2:
        load_parameters(raw_model, average_checkpoints(late_paths))
        assess("recency_weight_average", epoch)
    load_parameters(raw_model, live)
    elapsed = time.perf_counter() - start
    steady = history[1:] if len(history) > 1 else history
    rate = sum(h["processed_tokens"] for h in steady) / sum(h["seconds"] for h in steady)
    result = dict(
        upstream=UPSTREAM_COMMIT,
        checked="2026-10-19",
        mode="portable_study_not_record",
        config=asdict(cfg),
        hardware=str(device),
        dtype=str(dtype),
        parameters=sum(p.numel() for p in raw_model.parameters()),
        processed_tokens=processed,
        unique_source_tokens=int(train_data.tokens.numel()),
        steps=step,
        optimizer_updates_applied=sum(h["optimizer_step_applied"] for h in history),
        training_seconds=sum(times),
        wall_seconds=elapsed,
        steady_tokens_per_second=rate,
        estimated_1000_full_updates_minutes=1000 * cfg.effective_tokens / rate / 60,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device)
        / 2 ** 30 if device.type == "cuda" else None,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device)
        / 2 ** 30 if device.type == "cuda" else None,
        initial=initial,
        best_val_loss=best_loss,
        best_kind=best_kind,
        validation=validation,
        data_sha256={
            "train": sha256_file(train_path),
            "val": sha256_file(val_path)
        }
    )
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    with (directory / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "best_val_loss", "best_kind", "processed_tokens", "wall_seconds",
                    "estimated_1000_full_updates_minutes"
                )
            },
            indent=2
        )
    )
    return raw_model, result, history


def probe(cfg, warmup=2, measured=5):
    if measured < 1 or warmup < 0:
        raise ValueError("Use nonnegative warmup and at least one measured update")
    cfg.validate()
    device, dtype = resolve_device(cfg)
    if device.type != "cuda":
        raise ValueError("Run the fit probe on the actual Colab CUDA GPU")
    seed_everything(cfg.seed)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = optimizer = runner = ema = None
    try:
        model = GPT(cfg).to(device)
        runner = torch.compile(model, dynamic=False) if cfg.use_compile else model
        optimizer = build_optimizer(model, cfg)
        ema = ParameterEMA(model, 0.9, cfg.ema_device) if cfg.update_ema_every else None
        accum = gradient_accumulation_steps(
            cfg.effective_tokens, cfg.device_batch_size, cfg.sequence_len
        )
        batches = [
            (
                torch.randint(cfg.vocab_size, (cfg.device_batch_size, cfg.sequence_len)),
                torch.randint(cfg.vocab_size, (cfg.device_batch_size, cfg.sequence_len))
            ) for _ in range(accum)
        ]
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
        durations = []
        for step in range(warmup + measured):
            synchronize(device)
            tick = time.perf_counter()
            # Exercise the early stage with all MTP offsets still active.
            train_update(runner, model, optimizer, batches, cfg, 0, 1, device, dtype, scaler)
            if ema is not None:
                ema.update(model)
            synchronize(device)
            if step >= warmup:
                durations.append(time.perf_counter() - tick)
        # The late recurrence stage is a separate graph; measure it explicitly as well.
        stage_cfg = replace(cfg, iteration_transition_ratio=1.0)
        late_durations = []
        for step in range(warmup + measured):
            synchronize(device)
            tick = time.perf_counter()
            train_update(runner, model, optimizer, batches, stage_cfg, 0, 1, device, dtype, scaler)
            if ema is not None:
                ema.update(model)
            synchronize(device)
            if step >= warmup:
                late_durations.append(time.perf_counter() - tick)
        worst = max(sum(durations) / measured, sum(late_durations) / measured)
        result = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            dtype=str(dtype),
            microbatch_tokens=cfg.device_batch_size * cfg.sequence_len,
            accumulation=accum,
            effective_tokens=cfg.effective_tokens,
            early_step_seconds=sum(durations) / measured,
            late_step_seconds=sum(late_durations) / measured,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2 ** 30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2 ** 30,
            total_vram_gib=torch.cuda.get_device_properties(device).total_memory / 2 ** 30,
            conservative_tokens_per_second=cfg.effective_tokens / worst,
            estimate_1000_updates_minutes=1000 * worst / 60
        )
        print(json.dumps(result, indent=2))
        return result
    except torch.cuda.OutOfMemoryError:
        print(
            "OOM: reduce microbatch size, then sequence length/model size. Keep effective tokens divisible."
        )
        return None
    finally:
        del runner, model, optimizer, ema
        gc.collect()
        torch.cuda.empty_cache()
