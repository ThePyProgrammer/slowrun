"""Parameter grouping for the Tiny Track GPT recipe.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

from slowrun.training.optim import MuonAdamW


def build_optimizer(model, cfg):
    gates = [b.attn.attn_gate.weight for b in model.blocks]
    gate_ids = {id(p) for p in gates}
    matrices = [
        p for p in list(model.blocks.parameters()) + list(model.ve_projs.parameters())
        if id(p) not in gate_ids
    ]
    groups = []

    def add(kind, params, lr, betas=(0.8, 0.95), wd=0):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append(
                dict(
                    kind=kind,
                    params=params,
                    lr=lr * cfg.lr_multiplier,
                    initial_lr=lr * cfg.lr_multiplier,
                    weight_decay=wd,
                    initial_wd=wd,
                    betas=betas,
                    momentum=0.95
                )
            )

    add("adamw", model.lm_head.parameters(), cfg.unembedding_lr, wd=cfg.weight_decay)
    add("adamw", model.wte.parameters(), cfg.embedding_lr, wd=cfg.weight_decay)
    add("adamw", [model.resid_lambdas], cfg.scalar_lr * 0.01)
    add("adamw", [model.x0_lambdas], cfg.scalar_lr, (0.96, 0.95))
    add("adamw", [model.skip_weights], cfg.scalar_lr * 0.01)
    add("adamw", gates, cfg.scalar_lr, (0.9, 0.99))
    add("adamw", [model.xsa_alphas], cfg.scalar_lr, (0.9, 0.95))
    for shape in sorted({p.shape for p in matrices}):
        add("muon", [p for p in matrices if p.shape == shape], cfg.matrix_lr, wd=cfg.weight_decay)

    # Check exact identity coverage after shape/role bucketing; shared parameters appear once.
    assigned = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(assigned) != len(set(assigned)) or set(assigned) != expected:
        raise RuntimeError("Optimizer parameters are duplicated or missing")
    return MuonAdamW(groups, row_equilibrate=cfg.muon_eq_r)
