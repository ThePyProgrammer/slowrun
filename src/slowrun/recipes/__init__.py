"""Source-traced Tiny Track recipes assembled from the public building blocks.

Recipes are frozen starting points, not alternative model implementations. Model
specs, training specs, data policies, and evaluation choices can be replaced
independently. Importing recipes allocates no model and downloads no data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.resources import files
import json

from slowrun import specs as S
from slowrun.experiment import DataSpec, EvaluationSpec, RuntimeSpec
from slowrun.training.config import (
    MetaGradientSpec,
    ObjectiveSpec,
    OptimizerSpec,
    ScheduleSpec,
    TrainingSpec,
)


@dataclass(frozen=True)
class Recipe:
    name: str
    source: dict

    @property
    def stage(self):
        if self.source.get("number") == 67:
            return 10
        return self.source.get("record", 15)

    def model_spec(
        self,
        *,
        width=None,
        depth=None,
        heads=None,
        kv_heads=None,
        context_length=2048,
        vocab_size=50257,
        **overrides
    ):
        defaults, stage = self.source["defaults"], self.stage
        width = (defaults.get("--n_embd") or 768) if width is None else width
        depth = defaults.get("--n_layer", 16) if depth is None else depth
        heads = (defaults.get("--n_head") or 6) if heads is None else heads
        operations = []
        if stage >= 11:
            operations.append(
                S.LearnableXSA(
                    layers="all" if stage >= 13 else "first6", stable=self.source["stable_xsa"]
                )
            )
        if stage >= 4:
            operations.append(S.HeadGate())
        attention = S.Attention(
            heads=heads,
            kv_heads=kv_heads,
            position=S.RoPE(0.5 if stage >= 6 else 1.0, cache_dtype="bfloat16"),
            qk_norm=S.RMSNorm(),
            value_residual=S.ValueResidual(),
            key_shift=S.KeyShift() if stage >= 6 else None,
            windows=S.WindowPattern(),
            post_attention=tuple(operations),
            dropout=defaults.get("--dropout", 0.1),
        )

        # Assemble the execution graph independently of attention/MLP component choices.
        topology = S.UNet() if stage >= 3 else S.Sequential()
        if stage in (12, 14, 15):
            topology = S.Recurrent(topology, passes=defaults.get("--num-iterations", 2))
        spec = S.GPT(
            vocab_size=vocab_size,
            width=width,
            depth=depth,
            context_length=context_length,
            block=S.Block(
                attention=attention,
                mlp=S.SwiGLU() if stage >= 2 else S.SquaredReLU(),
                residual=S.EmbeddingMix(1.1 if stage >= 6 else 1.0, 0.1)
            ),
            topology=topology
        )
        return replace(spec, **overrides).validate()

    def training_spec(self, *, objective_backend="torch", **overrides):
        defaults, stage = self.source["defaults"], self.stage
        swa = defaults.get("--swa-last-epochs", 0)
        optimizer = OptimizerSpec(
            matrix_lr=defaults.get("--matrix-lr", 0.04),
            embedding_lr=defaults.get("--embedding-lr", 0.15),
            readout_lr=defaults.get("--unembedding-lr", 0.001),
            scalar_lr=defaults.get("--scalar-lr", 0.25),
            lr_multiplier=defaults.get("--lr_multiplier") or 1.0,
            weight_decay=defaults.get("--weight-decay", 0.8),
        )
        objective = ObjectiveSpec(
            kind="mtp" if stage >= 13 else "ce",
            predict=defaults.get("--mtp-predict", 3),
            backend=objective_backend
        )
        schedule = ScheduleSpec(
            warmup_ratio=defaults.get("--warmup-ratio", 0.0),
            warmdown_ratio=defaults.get("--warmdown-ratio", 0.5),
            weight_decay_schedule=stage >= 7,
            swa_last_epochs=swa,
            wd_phase1_epoch=defaults.get("--wd-phase1-epoch", 2),
            wd_phase2_epoch=defaults.get("--wd-phase2-epoch", 8),
            wd_mid=defaults.get("--wd-mid", 0.1),
            wd_end=defaults.get("--wd-end", 0.93)
        )
        spec = TrainingSpec(
            epochs=defaults.get("--num-epochs", 16),
            optimizer=optimizer,
            objective=objective,
            schedule=schedule,
            ema_every=defaults.get("--update-ema-every", 0) if stage >= 8 else 0,
            meta=MetaGradientSpec(every=defaults.get("--mg-every", 0))
        )
        return replace(spec, **overrides).validate()

    def data_spec(self, **overrides):
        return replace(
            DataSpec(
                batch_size=self.source["defaults"].get("--device-batch-size", 32),
                format="documents" if self.stage >= 10 else "chunks",
                document_shuffle=self.stage >= 10,
                document_attention=self.source.get("number") == 67
            ), **overrides
        )

    def evaluation_spec(self, **overrides):
        number = self.source.get("number")
        return replace(
            EvaluationSpec(
                mode="ttt" if number == 67 else "mixture" if number in (102, 105) else "standard"
            ), **overrides
        )

    def runtime_spec(self, **overrides):
        return RuntimeSpec(**overrides)

    def soup_spec(self):
        number = self.source.get("number")
        if number not in (102, 105):
            raise ValueError("Only the soup PR recipes have frozen mixture configurations")
        return json.loads(
            files(__package__).joinpath(f"soup_{number}.json").read_text(encoding="utf-8")
        )


_SOURCES = json.loads(files(__package__).joinpath("catalog.json").read_text(encoding="utf-8"))
_RECIPES = {}
for _source in _SOURCES:
    _name = (
        f"tiny_record_{_source['record']:02d}" if "record" in _source else
        f"tiny_pr_{_source['number']}" if "number" in _source else "tiny_current"
    )
    _RECIPES[_name] = Recipe(_name, _source)

tiny_baseline = _RECIPES["tiny_record_01"]
tiny_swiglu = _RECIPES["tiny_record_02"]
tiny_unet = _RECIPES["tiny_record_03"]
tiny_record_15 = _RECIPES["tiny_record_15"]
tiny_current = _RECIPES["tiny_current"]
tiny_pr_67 = _RECIPES["tiny_pr_67"]
tiny_pr_102 = _RECIPES["tiny_pr_102"]
tiny_pr_105 = _RECIPES["tiny_pr_105"]

_ALIASES = {
    "tiny_baseline": "tiny_record_01",
    "tiny_swiglu": "tiny_record_02",
    "tiny_unet": "tiny_record_03"
}


def get(name):
    name = _ALIASES.get(name, name)
    if name not in _RECIPES:
        raise ValueError(f"Unknown recipe {name!r}; available: {list_recipes()}")
    return _RECIPES[name]


def list_recipes():
    return tuple(_RECIPES)
