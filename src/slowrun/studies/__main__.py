"""Create an offline protocol; training runs only with --run."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from slowrun import specs as S
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.training.config import OptimizerSpec, ScheduleSpec, TrainingSpec

from . import StudyData, StudyProtocol, code_identity, content_hash, run_study


def diagnostic_inputs():
    """Authored ASCII text with a fixed byte tokenizer, not random targets."""
    texts = dict(
        train=("a cat sits on the mat.\na dog waits by the door.\na cat waits by the door.\n" * 6),
        calibration=("a dog sits on the mat.\na cat sits by the door.\n" * 3),
        report=("a cat waits on the mat.\na dog sits by the door.\n" * 3),
    )
    tokenizer = content_hash(dict(kind="ascii-byte", vocabulary_size=256, bytes_per_token=1))
    offset, datasets = 0, {}
    for name, text in texts.items():
        tokens = torch.tensor(list(text.encode("ascii")), dtype=torch.int64)
        starts = [0] + [
            i + 1
            for i, byte in enumerate(text.encode("ascii")) if byte == 10 and i + 1 < len(tokens)
        ]
        datasets[name] = StudyData(
            dict(tokens=tokens, doc_starts=torch.tensor(starts)),
            corpus_id="slowrun-authored-ascii-v1",
            dataset_revision="authored-ascii-v1",
            tokenizer_sha256=tokenizer,
            start_token=offset
        )
        offset += tokens.numel()
    return datasets, torch.ones(256, dtype=torch.int64)


def diagnostic_protocol(repository, *, max_wall_seconds=60.0, select_on_calibration=False):
    datasets, byte_counts = diagnostic_inputs()
    model = S.GPT(
        vocab_size=256,
        width=32,
        depth=2,
        context_length=16,
        block=S.Block(attention=S.Attention(heads=4))
    )
    training = TrainingSpec(
        epochs=6,
        accumulation_steps=2,
        ema_every=1,
        optimizer=OptimizerSpec(
            matrix_lr=0.03, embedding_lr=0.03, readout_lr=0.02, scalar_lr=0.01, weight_decay=0.0
        ),
        schedule=ScheduleSpec(warmdown_ratio=0.3, swa_last_epochs=2)
    )
    data = DataSpec(
        batch_size=2,
        document_attention=True,
        train_tokens=datasets["train"].payload["tokens"].numel(),
        val_tokens=datasets["report"].payload["tokens"].numel()
    )
    protocol = StudyProtocol.create(
        model=model,
        training=training,
        data=data,
        runtime=RuntimeSpec(),
        datasets=datasets,
        byte_counts=byte_counts,
        repository=repository,
        source_commit=code_identity(repository)["commit"],
        seed=42,
        max_wall_seconds=max_wall_seconds,
        candidates=("live", "ema", "recency_average"),
        selection="calibration_min_ce" if select_on_calibration else "fixed",
        decision_rule="Diagnostic criterion: final training next-token CE must be lower than initial training CE. No FineWeb or Tiny claim."
    )
    return protocol, datasets, byte_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--run", action="store_true", help="Explicitly run the short authored-text CPU diagnostic"
    )
    parser.add_argument("--select-on-calibration", action="store_true")
    parser.add_argument("--max-wall-seconds", type=float, default=60.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.output or Path("runs") / (
        "study_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    protocol, datasets, byte_counts = diagnostic_protocol(
        args.repository,
        max_wall_seconds=args.max_wall_seconds,
        select_on_calibration=args.select_on_calibration
    )
    path = protocol.freeze(output / "protocol.json")
    print(
        json.dumps(
            dict(
                mode="frozen_dry_run",
                protocol=str(path),
                protocol_sha256=protocol.sha256,
                training_launched=False
            )
        ),
        flush=True
    )
    if args.run:
        result = run_study(path, datasets, byte_counts, output / "run", repository=args.repository)
        print(
            json.dumps(
                dict(
                    status=result["status"],
                    directory=str(output / "run"),
                    planned_updates=result["planned_updates"],
                    applied_updates=result["applied_updates"],
                    initial_train_ce=result["initial_training_ce"]["val_loss"],
                    final_train_ce=result["final_training_ce"]["val_loss"]
                    if result["final_training_ce"] else None,
                    selected=result["selected_candidate"],
                    report=result["report_metrics"],
                    wall_seconds=result["timings"]["wall_through_scoring_seconds"]
                )
            ),
            flush=True
        )


if __name__ == "__main__":
    main()
