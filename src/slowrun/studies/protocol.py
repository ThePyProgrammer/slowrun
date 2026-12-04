"""Versioned, content-addressed plans for finite portable studies.

No models are allocated or data downloaded when a protocol is loaded. A frozen
file describes an experiment; it does not certify dataset provenance or hardware.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import torch

from slowrun import specs as S
from slowrun.experiment import DataSpec, EvaluationSpec, RuntimeSpec, validate_transform_training
from slowrun.runtime import resolve_device
from slowrun.training.config import (
    CorruptionSpec,
    EntropyDropoutSpec,
    SharpnessSpec,
    MetaGradientSpec,
    ObjectiveSpec,
    OptimizerSpec,
    ScheduleSpec,
    TrainingSpec,
)
from slowrun.training.objectives import build_objective
from slowrun.training.windows import AttentionWindowSchedule, validate_window_runtime
from slowrun.training.distillation import validate_distillation_runtime


def canonical_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def content_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def tensor_identity(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(memoryview(tensor.numpy()).cast("B")).hexdigest()
    return dict(dtype=str(tensor.dtype), shape=list(tensor.shape), sha256=digest)


def code_identity(repository):
    """Hash the tracked diff and nonignored untracked files, without saving secrets."""
    repository = Path(repository).resolve()
    package = Path(__file__).resolve().parents[1]
    if package != (repository / "src" / "slowrun").resolve():
        raise ValueError(
            "The running package must come from repository/src/slowrun; install that checkout in editable mode"
        )

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repository), *args], stderr=subprocess.DEVNULL
        )

    commit = git("rev-parse", "HEAD").decode().strip()
    difference = git("diff", "--binary", "HEAD", "--")
    untracked = []
    for name in sorted(git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")):
        if name:
            path = repository / name.decode("utf-8")
            untracked.append(
                dict(
                    path=name.decode("utf-8"), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            )
    return dict(
        commit=commit,
        dirty_diff_sha256=content_hash(
            dict(tracked_diff_sha256=hashlib.sha256(difference).hexdigest(), untracked=untracked)
        ),
        dirty=bool(difference or untracked)
    )


def hardware_identity(runtime):
    device, dtype = resolve_device(runtime)
    if runtime.device == "auto" or runtime.precision == "auto":
        raise ValueError("Freeze an explicit device and precision, not auto")
    return dict(
        device=str(device),
        amp_dtype=str(dtype),
        parameter_dtype="torch.float32",
        device_name=torch.cuda.get_device_name(device)
        if device.type == "cuda" else platform.processor() or "CPU",
        python=sys.version,
        torch=torch.__version__,
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        world_size=1
    )


def training_from_dict(value):
    value = dict(value)
    if value.get('step_strategy') is not None:
        value['step_strategy'] = SharpnessSpec(**value['step_strategy'])
    if value.get('entropy_dropout') is not None:
        value['entropy_dropout'] = EntropyDropoutSpec(**value['entropy_dropout'])
    if value.get('attention_windows') is not None:
        value['attention_windows'] = AttentionWindowSchedule(**value['attention_windows'])
    if value.get("corruption") is not None:
        value["corruption"] = CorruptionSpec(**value["corruption"])
    for key, cls in (
        ("optimizer", OptimizerSpec), ("objective", ObjectiveSpec), ("schedule", ScheduleSpec),
        ("meta", MetaGradientSpec)
    ):
        nested = dict(value[key])
        if key == "objective":
            nested["weights"] = tuple(nested["weights"])
        value[key] = cls(**nested)
    return TrainingSpec(**value).validate()


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _sha(value, name):
    if (
        not isinstance(value, str) or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{name} must be a SHA-256 digest")


def validate_study_splits(splits):
    """Check source ranges, exact duplicate content and shared tokenizer identity."""
    splits = list(splits)
    for split in splits:
        if not split["corpus_id"] or not split["dataset_revision"]:
            raise ValueError("Split corpus identity and revision are required")
        _positive_integer(split["unique_tokens"], "unique_tokens")
        if type(split["start_token"]) is not int or split["start_token"] < 0:
            raise ValueError("Invalid split source range")
        for key in (
            "cache_sha256", "tokens_sha256", "document_boundaries_sha256", "tokenizer_sha256"
        ):
            _sha(split[key], key)
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            same_source = left["corpus_id"] == right["corpus_id"]
            overlap = max(left["start_token"], right["start_token"]) < min(
                left["start_token"] + left["unique_tokens"],
                right["start_token"] + right["unique_tokens"]
            )
            if (
                left["tokens_sha256"] == right["tokens_sha256"]
                or left["cache_sha256"] == right["cache_sha256"] or (same_source and overlap)
            ):
                raise ValueError("Train, calibration and report splits must not overlap")
            if left["tokenizer_sha256"] != right["tokenizer_sha256"]:
                raise ValueError("Splits must use the same tokenizer")


@dataclass(frozen=True)
class StudyProtocol:
    """An immutable canonical snapshot. to_dict returns a detached copy."""

    _json: str

    @classmethod
    def create(
        cls,
        *,
        model,
        training,
        data,
        runtime,
        datasets,
        byte_counts,
        repository,
        source_commit,
        seed=42,
        claim="diagnostic",
        max_wall_seconds=60.0,
        max_updates=None,
        candidates=("live", ),
        selection="fixed",
        fixed_candidate="live",
        soup=None,
        decision_rule="Report the fixed diagnostic; no benchmark gain claim.",
        tolerances=None,
        curve_every_epochs=0
    ):
        data.validate(vocab_size=model.vocab_size, context_length=model.context_length)
        if training.attention_windows is not None:
            training.validate()
            count = datasets['train'].batches(model, data, training=True).num_batches
            total = math.ceil(count / training.accumulation_steps) * training.epochs
            validate_window_runtime(training.attention_windows, model, runtime, total_steps=total)
        if (
            training.objective.distillation is not None
            and training.objective.distillation.perturbation is not None
        ):
            count = datasets['train'].batches(model, data, training=True).num_batches
            total = math.ceil(count / training.accumulation_steps) * training.epochs
            training.objective.distillation.perturbation.validate(
                vocab_size=model.vocab_size, total_steps=total
            )
        for transform in data.transform_specs:
            if (
                byte_counts.ndim != 1 or byte_counts.numel() != model.vocab_size
                or torch.any(byte_counts[list(transform.reserved_ids)] != 0)
            ):
                raise ValueError(
                    "Document-transform marker/padding IDs must have zero tokenizer byte counts"
                )
        if training.objective.mir is not None:
            mir = training.objective.mir.validate(model_vocab_size=model.vocab_size)
            if (
                byte_counts.ndim != 1 or byte_counts.numel() != model.vocab_size
                or byte_counts[mir.mask_token_id] != 0
            ):
                raise ValueError("MIR mask token must have zero tokenizer byte count")

        # Bind resolved policy choices to actual input/code identities before canonicalization.
        splits = {name: dataset.identity() for name, dataset in datasets.items()}
        payload = dict(
            schema_version=1,
            claim=claim,
            seed=seed,
            provenance=dict(package=code_identity(repository), source_commit=source_commit),
            model=model.to_dict(),
            training=asdict(training),
            data=asdict(data),
            runtime=asdict(runtime),
            evaluation=asdict(EvaluationSpec()),
            hardware=hardware_identity(runtime),
            splits=splits,
            byte_counts=tensor_identity(byte_counts),
            global_tokens_per_update=(
                data.batch_size * model.context_length * training.accumulation_steps
            ),
            world_size=1,
            budget=dict(max_wall_seconds=max_wall_seconds, max_updates=max_updates),
            candidates=list(candidates),
            selection=dict(kind=selection, fixed_candidate=fixed_candidate),
            soup=soup,
            metrics=dict(primary="next_token_ce_nats_per_token", secondary="bits_per_byte"),
            validation=dict(
                tolerances=tolerances or dict(rtol=1e-5, atol=1e-6),
                decision_rule=decision_rule,
                curve_every_epochs=curve_every_epochs,
                stop_rules=["wall budget exceeded", "nonfinite loss", "OOM or exception"],
                timer="wall starts before frozen-file validation and includes preflight, setup, training, selection, scoring and checkpoints; final artifact serialization/hashing separately recorded; supplied data preparation excluded",
                compilation="none"
                if not runtime.compile else "not isolated; included in first update and setup"
            ),
            rng_policy="seed_everything once before model construction; loader epoch seeds follow existing loaders"
            + (
                "; input corruption v1 uses isolated CPU generators keyed by configured seed/rank/epoch/step/stream"
                if training.corruption is not None else ""
            )
        )
        if data.r2l is not None:
            payload[
                "rng_policy"
            ] += "; R2L v1 CPU SHA256(seed, epoch, original doc ID), shared across ranks; zero/eval bypass"
        if data.fim is not None:
            payload[
                "rng_policy"
            ] += "; FIM v1 CPU SHA256(seed, epoch, original doc ID, fragment ID), shared across ranks; zero/eval bypass"
        if training.objective.mir is not None:
            payload[
                "rng_policy"
            ] += "; MIR v1 isolated CPU per-row rate/mask streams keyed by seed/rank/epoch/step/microbatch; lambda0 skips noise"
        if training.objective.distillation is not None:
            payload[
                'rng_policy'
            ] += '; distillation v1 alpha0 skips teacher loading/inference; private eval/no-grad teacher load/inference preserves CPU RNG'
            if training.objective.distillation.perturbation is not None:
                payload[
                    'rng_policy'
                ] += '; token noise v1 isolated CPU SHA256(seed,rank,step,microbatch,side,substream); zero/disabled/late bypass; independent teacher/student streams'
        if training.entropy_dropout is not None:
            payload[
                'rng_policy'
            ] += '; entropy dropout v1 isolated CPU SHA256(seed,rank,step,microbatch,substream); zero bypass; random placement exactly matches targeted per-row counts'
        if training.step_strategy is not None:
            payload[
                'rng_policy'
            ] += '; sharpness v1 probe replays each clean CPU microbatch state; success advances one clean sweep; failure restores entry RNG; rho0 ordinary path'
        if model.sparsity is not None:
            payload[
                'rng_policy'
            ] += '; fixed sparsity v1 isolated CPU SHA256(seed,canonical parameter name,shape), exact per-matrix count; rate0 no masks/draws'
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload):
        protocol = cls(canonical_json(payload))
        protocol.validate()
        return protocol

    def to_dict(self):
        return json.loads(self._json)

    @property
    def sha256(self):
        return hashlib.sha256(self._json.encode("utf-8")).hexdigest()

    def validate(self):
        p = self.to_dict()
        required = {
            "schema_version", "claim", "seed", "provenance", "model", "training", "data", "runtime",
            "evaluation", "hardware", "splits", "byte_counts", "global_tokens_per_update",
            "world_size", "budget", "candidates", "selection", "soup", "metrics", "validation",
            "rng_policy"
        }
        if set(p) != required or type(p["schema_version"]) is not int or p["schema_version"] != 1:
            raise ValueError("Unknown or incomplete study protocol schema")
        if (
            p["claim"] not in ("diagnostic", "portable_study") or type(p["world_size"]) is not int
            or p["world_size"] != 1
        ):
            raise ValueError(
                "This runner cannot certify a Tiny Track or distributed hardware claim"
            )
        if type(p["seed"]) is not int or not 0 <= p["seed"] < 2 ** 32:
            raise ValueError("Seed must fit the NumPy/PyTorch seed contract")
        model = S.from_dict(p["model"]).validate()
        training = training_from_dict(p["training"])
        if training.corruption is not None:
            training.corruption.validate(model_vocab_size=model.vocab_size)
        data, runtime = DataSpec(**p["data"]), RuntimeSpec(**p["runtime"])
        from slowrun.training.sparsity import validate_sparse_runtime
        from slowrun.models.sparsity import enabled
        validate_sparse_runtime(model, training, runtime, soup=p['soup'])
        if enabled(model) and data.transform_specs:
            raise ValueError('Fixed sparsity studies do not support data transforms')
        validate_distillation_runtime(training, runtime)
        from slowrun.training.sharpness import validate_sharpness_runtime
        validate_sharpness_runtime(training, runtime)
        if training.step_strategy is not None and data.transform_specs:
            raise ValueError('Sharpness strategies do not support data transforms')
        from slowrun.training.entropy_dropout import validate_entropy_runtime
        validate_entropy_runtime(training, runtime)
        if training.entropy_dropout is not None:
            cfg = training.entropy_dropout.validate(vocab_size=model.vocab_size)
            if data.transform_specs or not data.document_attention:
                raise ValueError('Entropy dropout requires untransformed document attention')
            if cfg.max_rate > 0:
                cfg.cache.verify(p)
        if training.objective.distillation is not None:
            if data.transform_specs:
                raise ValueError('Distillation does not support data transforms')
            config = training.objective.distillation
            if config.perturbation is not None:
                config.perturbation.validate(vocab_size=model.vocab_size)
            if config.alpha > 0:
                if (
                    config.tokenizer_sha256 != p['splits']['train']['tokenizer_sha256']
                    or config.training_cache_sha256 != p['splits']['train']['cache_sha256']
                ):
                    raise ValueError(
                        'Student actual split/tokenizer differs from distillation declaration'
                    )
                config.teacher.verify_student(p)
        validate_window_runtime(training.attention_windows, model, runtime)
        data.validate(vocab_size=model.vocab_size, context_length=model.context_length)
        if data.active_transform is not None:
            validate_transform_training(data.active_transform, training)
        if training.objective.mir is not None:
            training.objective.mir.validate(model_vocab_size=model.vocab_size)
            if runtime.precision != "fp32":
                raise ValueError("MIR studies require explicit FP32 precision")
        if data.format != "documents" or data.batch_size < 1:
            raise ValueError("Recorded studies currently require document-format finite batches")
        if runtime.device == "auto" or runtime.precision == "auto":
            raise ValueError("Device and precision must be resolved before freezing")
        if p["evaluation"] != asdict(EvaluationSpec()):
            raise ValueError(
                "This runner supports only the unchanged standard next-token evaluator"
            )
        build_objective(training.objective)
        expected = data.batch_size * model.context_length * training.accumulation_steps
        if (
            type(p["global_tokens_per_update"]) is not int
            or p["global_tokens_per_update"] != expected
        ):
            raise ValueError("Invalid global batch accounting")
        seconds = p["budget"]["max_wall_seconds"]
        if (
            isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0
        ):
            raise ValueError("A finite positive wall budget must be frozen")
        if p["budget"]["max_updates"] is not None:
            _positive_integer(p["budget"]["max_updates"], "max_updates")
        if (
            not {"train", "report"} <= p["splits"].keys()
            or set(p["splits"]) - {"train", "calibration", "report"}
        ):
            raise ValueError("Declare train/report and optional independent calibration splits")
        interval = p["validation"].get("curve_every_epochs", 0)
        if type(interval) is not int or interval < 0:
            raise ValueError("curve_every_epochs must be a nonnegative integer")
        if interval and "calibration" not in p["splits"]:
            raise ValueError(
                "Learning curves require independent calibration data, never report data"
            )
        validate_study_splits(p["splits"].values())
        if (
            p["data"]["train_tokens"] != p["splits"]["train"]["unique_tokens"]
            or p["data"]["val_tokens"] != p["splits"]["report"]["unique_tokens"]
        ):
            raise ValueError("Data token budgets must match the declared split positions")

        # Candidate selection is declared separately from disjoint final report scoring.
        candidates = p["candidates"]
        if (
            not candidates or len(set(candidates)) != len(candidates)
            or set(candidates) - {"live", "ema", "recency_average", "probability_mixture"}
        ):
            raise ValueError("Declare unique supported final candidates")
        if (
            ("ema" in candidates and not training.ema_every)
            or ("recency_average" in candidates and not training.schedule.swa_last_epochs)
        ):
            raise ValueError("Candidate averaging must be enabled in training")
        if "probability_mixture" in candidates and p["soup"] is None:
            raise ValueError("A probability mixture requires its frozen trajectory profile")
        if p["selection"]["kind"] == "fixed":
            if p["selection"]["fixed_candidate"] not in candidates:
                raise ValueError("The preselected candidate must be in the candidate set")
        elif p["selection"]["kind"] == "calibration_min_ce":
            if "calibration" not in p["splits"]:
                raise ValueError(
                    "Candidate selection requires independent calibration data, never report data"
                )
        else:
            raise ValueError("Selection must be fixed or calibration_min_ce, never report-selected")
        provenance = p["provenance"]
        for commit in (provenance["package"]["commit"], provenance["source_commit"]):
            if (
                not isinstance(commit, str) or len(commit) != 40
                or any(c not in "0123456789abcdef" for c in commit)
            ):
                raise ValueError("Record full package and source Git revisions")
        _sha(provenance["package"]["dirty_diff_sha256"], "dirty diff")
        if p["hardware"]["world_size"] != 1 or p["hardware"]["parameter_dtype"] != "torch.float32":
            raise ValueError("Unsupported hardware/parameter precision claim")
        if p["metrics"] != dict(primary="next_token_ce_nats_per_token", secondary="bits_per_byte"):
            raise ValueError("Do not substitute auxiliary objective loss for next-token reporting")
        if (
            p["byte_counts"]["shape"] != [model.vocab_size]
            or p["byte_counts"]["dtype"] not in ("torch.int32", "torch.int64")
        ):
            raise ValueError("Byte counts must be an integer vector over the real vocabulary")
        _sha(p["byte_counts"]["sha256"], "byte counts")
        if not p["validation"]["decision_rule"] or not p["rng_policy"]:
            raise ValueError("Decision and RNG rules must be frozen")
        for value in p["validation"]["tolerances"].values():
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid numerical tolerance")

    def freeze(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            json.dump(
                dict(protocol=self.to_dict(), protocol_sha256=self.sha256),
                file,
                indent=2,
                allow_nan=False
            )
        return path

    @classmethod
    def load(cls, path):
        if not isinstance(path, (str, Path)):
            raise ValueError("Run a frozen protocol file, not an unfrozen configuration")
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        protocol = cls.from_dict(value["protocol"])
        if value["protocol_sha256"] != protocol.sha256:
            raise ValueError("Frozen protocol hash mismatch")
        return protocol
