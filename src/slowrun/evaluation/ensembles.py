"""Calibration-only probability ensembles over independently hashed checkpoints."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from slowrun.data.io import sha256_file
from slowrun.models.checkpoint import load_model
from slowrun.training.trainer import normalise_batch


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _tensor_hash(value):
    value = value.detach().cpu().contiguous()
    return _hash(
        dict(
            dtype=str(value.dtype),
            shape=list(value.shape),
            bytes=hashlib.sha256(memoryview(value.numpy()).cast("B")).hexdigest()
        )
    )


def _sha(value):
    if (
        not isinstance(value, str) or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("A full SHA-256 identity is required")


@dataclass(frozen=True)
class CheckpointMember:
    member_id: str
    path: str
    sha256: str
    tokenizer_sha256: str

    @classmethod
    def from_path(cls, path, *, member_id, tokenizer_sha256):
        member = cls(member_id, Path(path).as_posix(), sha256_file(path), tokenizer_sha256)
        member.validate()
        return member

    def validate(self):
        if not self.member_id or not isinstance(self.member_id, str):
            raise ValueError("Member ID must be a nonempty string")
        _sha(self.sha256)
        _sha(self.tokenizer_sha256)


@dataclass(frozen=True)
class EnsembleContract:
    context_length: int
    batch_size: int
    document_attention: bool
    tokenizer_sha256: str
    vocab_size: int
    byte_counts_sha256: str

    @classmethod
    def create(
        cls, *, context_length, batch_size, document_attention, tokenizer_sha256, byte_counts
    ):
        if (
            byte_counts.ndim != 1 or byte_counts.dtype not in (torch.int32, torch.int64)
            or torch.any(byte_counts < 0) or not torch.any(byte_counts > 0)
        ):
            raise ValueError(
                "Supply a nonnegative real-vocabulary byte table containing text bytes"
            )
        result = cls(
            context_length, batch_size, document_attention, tokenizer_sha256, byte_counts.numel(),
            _tensor_hash(byte_counts)
        )
        result.validate()
        return result

    def validate(self):
        if any(
            type(i) is not int or i < 1
            for i in (self.context_length, self.batch_size, self.vocab_size)
        ):
            raise ValueError("Positive context, batch and real vocabulary dimensions are required")
        if type(self.document_attention) is not bool:
            raise ValueError("Document attention must be an explicit bool")
        _sha(self.tokenizer_sha256)
        _sha(self.byte_counts_sha256)

    def to_dict(self):
        self.validate()
        return dict(
            **asdict(self),
            evaluator="standard_fixed_chunks",
            window="full_context",
            backend="sdpa",
            inference_dtype="float32",
            cache_dtype="float64"
        )

    @classmethod
    def from_dict(cls, value):
        result = cls(**{key: value[key] for key in cls.__dataclass_fields__})
        if result.to_dict() != value:
            raise ValueError("Unsupported ensemble scoring contract")
        return result


def _split(identity):
    required = (
        "corpus_id", "dataset_revision", "tokenizer_sha256", "start_token", "unique_tokens",
        "cache_sha256", "tokens_sha256", "document_boundaries_sha256"
    )
    if any(key not in identity for key in required):
        raise ValueError("Complete source split provenance is required")
    if (
        not identity["corpus_id"] or not identity["dataset_revision"]
        or type(identity["start_token"]) is not int or identity["start_token"] < 0
        or type(identity["unique_tokens"]) is not int or identity["unique_tokens"] < 1
    ):
        raise ValueError("Invalid source split range")
    for key in ("tokenizer_sha256", "cache_sha256", "tokens_sha256", "document_boundaries_sha256"):
        _sha(identity[key])


@dataclass(frozen=True)
class TokenLogProbs:
    metadata_json: str
    log_probs: torch.Tensor
    targets: torch.Tensor
    target_bytes: torch.Tensor
    sha256: str

    @property
    def metadata(self):
        return json.loads(self.metadata_json)

    @classmethod
    def create(cls, metadata, log_probs, targets, target_bytes):
        arrays = (
            log_probs.detach().cpu().double().clone(), targets.detach().cpu().long().clone(),
            target_bytes.detach().cpu().long().clone()
        )
        text = _json(metadata)
        digest = _hash(dict(metadata=metadata, arrays=[_tensor_hash(a) for a in arrays]))
        result = cls(text, *arrays, digest)
        result.validate()
        return result

    def validate(self):
        meta = self.metadata
        if meta.get("schema_version") != 1 or meta.get("role") not in ("calibration", "report"):
            raise ValueError("Cache must identify its calibration/report role")
        _split(meta["split"])
        _sha(meta["batches_sha256"])
        contract = meta["contract"]
        EnsembleContract.from_dict(contract)
        CheckpointMember(**meta["member"]).validate()
        if (
            contract["tokenizer_sha256"] != meta["split"]["tokenizer_sha256"]
            or contract["tokenizer_sha256"] != meta["member"]["tokenizer_sha256"]
        ):
            raise ValueError("Cache tokenizer declarations disagree")
        _sha(meta["member"]["sha256"])
        arrays = (self.log_probs, self.targets, self.target_bytes)
        if (
            any(a.device.type != "cpu" or a.ndim != 1 for a in arrays) or not self.log_probs.numel()
            or len({a.numel()
                    for a in arrays}) != 1 or self.log_probs.dtype != torch.float64
            or self.targets.dtype != torch.int64 or self.target_bytes.dtype != torch.int64
            or not torch.isfinite(self.log_probs).all() or torch.any(self.log_probs > 1e-7)
            or torch.any((self.targets < 0) | (self.targets >= contract["vocab_size"]))
            or torch.any(self.target_bytes < 0) or int(self.target_bytes.sum()) == 0
        ):
            raise ValueError("Invalid finite correct-target log probabilities/targets/bytes")
        digest = _hash(dict(metadata=meta, arrays=[_tensor_hash(a) for a in arrays]))
        if digest != self.sha256:
            raise ValueError("Cache tensors or metadata changed after creation")
        return self

    def save(self, path):
        self.validate()
        with Path(path).open("xb") as file:
            torch.save(
                dict(
                    metadata_json=self.metadata_json,
                    log_probs=self.log_probs,
                    targets=self.targets,
                    target_bytes=self.target_bytes,
                    sha256=self.sha256
                ), file
            )

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**payload).validate()


@torch.no_grad()
def _collect(model, batches, byte_counts, contract):
    """Score without altering weights/gradient flags or mixed module modes."""
    modes = [(module, module.training) for module in model.modules()]
    log_probs, targets, target_bytes, identities = [], [], [], []
    calls = visits = 0
    try:
        model.eval()
        for raw in batches:
            batch = {k: v.detach().cpu() for k, v in normalise_batch(raw).items() if v is not None}
            x, y = batch["tokens"], batch["targets"]
            if (
                x.shape != y.shape or x.ndim != 2 or not 0 < x.size(0) <= contract.batch_size
                or not 0 < x.size(1) <= contract.context_length
                or y.dtype not in (torch.int32, torch.int64)
                or torch.any((y < -1) | (y >= contract.vocab_size))
                or ("document_ids" in batch) != contract.document_attention
            ):
                raise ValueError("Batch differs from the frozen context/document/target contract")
            identities.append({k: _tensor_hash(v) for k, v in sorted(batch.items())})
            valid = y != -1
            if "loss_mask" in batch:
                if batch["loss_mask"].shape != y.shape:
                    raise ValueError("Loss mask must match targets")
                valid = valid & batch["loss_mask"].bool()
            kwargs = {k: v for k, v in batch.items() if k not in ("tokens", "targets", "loss_mask")}
            logits = model(x, **kwargs)
            calls += 1
            visits += x.numel()
            if logits.shape != (*y.shape, contract.vocab_size) or not torch.isfinite(logits).all():
                raise ValueError("Model returned incompatible or nonfinite real-vocabulary logits")
            # [B, T, V] -> [valid_targets, V]; gather the original label's probability only.
            selected = y[valid].long()
            log_probs.append(
                logits.float().log_softmax(-1)[valid].gather(1, selected[:,
                                                                         None]).squeeze(1).double()
            )
            targets.append(selected)
            target_bytes.append(byte_counts[selected].long())
        if not log_probs:
            raise ValueError("Scoring requires finite nonempty batches")
        return (
            torch.cat(log_probs), torch.cat(targets), torch.cat(target_bytes), _hash(identities),
            dict(
                forward_calls=calls,
                input_token_visits=visits,
                recurrent_input_token_visits=visits
                * getattr(getattr(model, "execution", None), "passes", 1)
            )
        )
    finally:
        for module, flag in modes:
            module.training = flag


def cache_checkpoint(member, dataset, data_spec, byte_counts, contract, *, role):
    """Load an isolated CPU FP32 member and bind scores to actual StudyData/batches."""
    member.validate()
    contract.validate()
    identity = dataset.identity()
    _split(identity)
    if (
        role not in ("calibration", "report")
        or member.tokenizer_sha256 != identity["tokenizer_sha256"]
        or contract.tokenizer_sha256 != identity["tokenizer_sha256"]
        or _tensor_hash(byte_counts) != contract.byte_counts_sha256
        or byte_counts.numel() != contract.vocab_size or data_spec.format != "documents"
        or data_spec.batch_size != contract.batch_size
        or data_spec.document_attention != contract.document_attention
    ):
        raise ValueError(
            "Member, source, byte table or data settings disagree with the scoring contract"
        )
    if sha256_file(member.path) != member.sha256:
        raise ValueError("Checkpoint changed after member declaration")
    with torch.random.fork_rng(devices=[]):
        start = perf_counter()
        model = load_model(member.path, backend="sdpa", device="cpu")
        load_seconds = perf_counter() - start
        if (
            model.spec.vocab_size != contract.vocab_size
            or model.spec.context_length != contract.context_length
            or any(block.attention.window < contract.context_length for block in model.blocks)
            or any(p.dtype != torch.float32 for p in model.parameters())
        ):
            raise ValueError(
                "Members require matching real vocabulary/context, full windows and FP32 parameters"
            )
        if sha256_file(member.path) != member.sha256:
            raise ValueError("Checkpoint changed while loading")
        start = perf_counter()
        values, targets, counts, batch_hash, costs = _collect(
            model,
            dataset.batches(model.spec, data_spec, training=False).batches(), byte_counts, contract
        )
        costs.update(
            checkpoint_load_seconds=load_seconds,
            inference_seconds=perf_counter() - start,
            tensor_storage_bytes=sum(
                a.numel() * a.element_size() for a in (values, targets, counts)
            )
        )
        metadata = dict(
            schema_version=1,
            member=asdict(member),
            role=role,
            split=identity,
            contract=contract.to_dict(),
            batches_sha256=batch_hash,
            model=model.spec.to_dict(),
            costs=costs
        )
        return TokenLogProbs.create(metadata, values, targets, counts)


def _member_key(cache):
    member = cache.metadata["member"]
    return (member["member_id"], member["sha256"])


def _aligned(caches):
    if not caches:
        raise ValueError("An ensemble needs at least one member")
    for cache in caches:
        cache.validate()
    keys = [_member_key(c) for c in caches]
    if len({k[0] for k in keys}) != len(keys) or len({k[1] for k in keys}) != len(keys):
        raise ValueError("Candidate IDs and checkpoint hashes must be unique")
    first = caches[0]
    reference = first.metadata
    for cache in caches[1:]:
        meta = cache.metadata
        if (
            any(meta[k] != reference[k] for k in ("role", "split", "contract", "batches_sha256"))
            or not torch.equal(cache.targets, first.targets)
            or not torch.equal(cache.target_bytes, first.target_bytes)
        ):
            raise ValueError(
                "Member scores disagree on split, tokens/order, masks, tokenizer, windows or byte table"
            )
    return first


def _weights(weights, n):
    result = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
    if (
        result.shape != (n, ) or not torch.isfinite(result).all() or torch.any(result < 0)
        or abs(float(result.sum()) - 1) > 1e-6
    ):
        raise ValueError("Weights must be finite/nonnegative and sum to one within 1e-6")
    return result / result.sum()


def mixture_log_probs(caches, weights, *, chunk_size=65536):
    _aligned(caches)
    weights = _weights(weights, len(caches))
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    return _mixture(caches, weights, chunk_size)


def _mixture(caches, weights, chunk_size):
    """Internal reduction over caches already checked at the public boundary."""
    # joint: [active_members, chunk_targets]; logsumexp reduces members, retaining targets.
    first = caches[0]
    active = [i for i, w in enumerate(weights) if w > 0]
    parts = []
    for start in range(0, first.log_probs.numel(), chunk_size):
        joint = torch.stack(
            [caches[i].log_probs[start:start + chunk_size] + weights[i].log() for i in active]
        )
        parts.append(joint.logsumexp(0))
    return torch.cat(parts)


def ensemble_metrics(caches, weights, *, chunk_size=65536):
    logs = mixture_log_probs(caches, weights, chunk_size=chunk_size)
    first = caches[0]
    losses = -logs
    positive = first.target_bytes > 0
    return dict(
        val_loss=float(losses.mean()),
        val_bpb=float(losses[positive].sum()) / (math.log(2) * int(first.target_bytes.sum())),
        evaluated_tokens=losses.numel(),
        evaluated_bytes=int(first.target_bytes.sum())
    )


@dataclass(frozen=True)
class FitSpec:
    method: str = "em"
    max_iterations: int = 256
    tolerance: float = 1e-10
    chunk_size: int = 65536
    seed: int = 42  # Recorded provenance; EM is deterministic and draws no RNG.

    def validate(self):
        if (
            self.method not in ("em", "uniform") or type(self.max_iterations) is not int
            or self.max_iterations < 1 or type(self.chunk_size) is not int or self.chunk_size < 1
            or type(self.seed) is not int or self.seed < 0
            or type(self.tolerance) not in (int, float) or not math.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("Invalid ensemble fitting configuration")


@dataclass(frozen=True)
class EnsembleSelection:
    _json: str

    def to_dict(self):
        return json.loads(self._json)

    @property
    def sha256(self):
        return hashlib.sha256(self._json.encode()).hexdigest()

    @classmethod
    def from_dict(cls, value):
        if value.get("schema_version") != 1:
            raise ValueError("Unknown ensemble selection schema")
        members = value["members"]
        if (
            not members or any(
                len(member) != 2 or not isinstance(member[0], str) or not member[0]
                for member in members
            ) or len({m[0]
                      for m in members}) != len(members) or len({m[1]
                                                                 for m in members}) != len(members)
        ):
            raise ValueError("Selection requires unique member IDs/hashes")
        for member in members:
            _sha(member[1])
        if len(value["calibration_cache_sha256"]) != len(members):
            raise ValueError("One calibration cache identity per member is required")
        for digest in value["calibration_cache_sha256"]:
            _sha(digest)
        EnsembleContract.from_dict(value["contract"])
        _weights(value["weights"], len(value["members"]))
        _split(value["calibration_split"])
        if value["contract"]["tokenizer_sha256"] != value["calibration_split"]["tokenizer_sha256"]:
            raise ValueError("Selection tokenizer differs from calibration")
        FitSpec(**value["fit_spec"]).validate()
        return cls(_json(value))

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as file:
            json.dump(
                dict(selection=self.to_dict(), selection_sha256=self.sha256),
                file,
                indent=2,
                allow_nan=False
            )

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        result = cls.from_dict(value["selection"])
        if result.sha256 != value["selection_sha256"]:
            raise ValueError("Selection changed after freezing")
        return result


def fit_ensemble(calibration_caches, spec=None):
    """Fit only calibration-role arrays; this API has no report-array argument."""
    start_time = perf_counter()
    spec = spec or FitSpec()
    spec.validate()
    if any(c.metadata["role"] != "calibration" for c in calibration_caches):
        raise ValueError("Weight fitting accepts calibration caches only")
    first = _aligned(calibration_caches)
    weights = torch.full(
        (len(calibration_caches), ), 1 / len(calibration_caches), dtype=torch.float64
    )

    def nll(weights):
        return float(-_mixture(calibration_caches, weights, spec.chunk_size).mean())

    history = [nll(weights)]
    converged = spec.method == "uniform"
    if spec.method == "em":
        for _ in range(spec.max_iterations):
            # Responsibilities normalize the [members, targets] joint over members,
            # then sum targets to produce one EM weight update per member.
            totals = torch.zeros_like(weights)
            for start in range(0, first.log_probs.numel(), spec.chunk_size):
                joint = torch.stack(
                    [c.log_probs[start:start + spec.chunk_size] for c in calibration_caches]
                ) + weights.log()[:, None]
                totals += (joint - joint.logsumexp(0)).exp().sum(1)
            updated = totals / totals.sum()
            loss = nll(updated)
            if loss > history[-1] + 1e-10:
                raise FloatingPointError("EM calibration loss increased")
            change = abs(history[-1] - loss)
            weights = updated
            history.append(loss)
            if change <= spec.tolerance:
                converged = True
                break
    return EnsembleSelection.from_dict(
        dict(
            schema_version=1,
            members=[list(_member_key(c)) for c in calibration_caches],
            weights=weights.tolist(),
            contract=first.metadata["contract"],
            calibration_split=first.metadata["split"],
            calibration_cache_sha256=[c.sha256 for c in calibration_caches],
            fit_spec=asdict(spec),
            calibration_loss_history=history,
            iterations=len(history) - 1,
            converged=converged,
            selection_seconds=perf_counter() - start_time
        )
    )


def evaluate_ensemble(selection, report_caches):
    """Score an already frozen selection on a disjoint report-role split."""
    if any(c.metadata["role"] != "report" for c in report_caches):
        raise ValueError("Final scoring requires report caches")
    first = _aligned(report_caches)
    chosen = EnsembleSelection.from_dict(selection.to_dict()).to_dict()
    if (
        chosen["members"] != [list(_member_key(c)) for c in report_caches]
        or chosen["contract"] != first.metadata["contract"]
    ):
        raise ValueError("Report candidate order or evaluator differs from the frozen selection")
    calibration, report = chosen["calibration_split"], first.metadata["split"]
    overlap = (
        calibration["corpus_id"] == report["corpus_id"]
        and max(calibration["start_token"], report["start_token"]) < min(
            calibration["start_token"] + calibration["unique_tokens"],
            report["start_token"] + report["unique_tokens"]
        )
    )
    if overlap or any(calibration[k] == report[k] for k in ("tokens_sha256", "cache_sha256")):
        raise ValueError("Calibration and report sources must be disjoint")
    return dict(
        **ensemble_metrics(
            report_caches, chosen["weights"], chunk_size=chosen["fit_spec"]["chunk_size"]
        ),
        selection_sha256=selection.sha256,
        evaluation_mode="independent_probability_ensemble"
    )
