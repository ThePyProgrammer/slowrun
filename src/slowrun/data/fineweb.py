"""Prepare and verify the portable FineWeb training/validation cache.

Adapted from Q Labs Slowrun; see slowrun/THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .constants import BOS_ID, CANONICAL_VAL_TOKENS, UPSTREAM_DATA_COMMIT
from .io import sha256_file


def prepare_data(cfg, root="fineweb_data_current", *, dataset_revision=None):
    """Study cache; reserves the full official validation prefix even for small runs."""
    import tiktoken
    from datasets import load_dataset
    from tqdm.auto import tqdm
    if cfg.val_tokens > CANONICAL_VAL_TOKENS or cfg.train_tokens > 100_000_000:
        raise ValueError("Study data must remain within the official token budget")
    encoder = tiktoken.get_encoding("gpt2")
    spec = dict(
        dataset="HuggingFaceFW/fineweb",
        name="sample-10BT",
        split="train",
        revision=dataset_revision,
        tokenizer="gpt2",
        validation_prefix=CANONICAL_VAL_TOKENS,
        train_tokens=cfg.train_tokens,
        val_tokens=cfg.val_tokens,
        storage_dtype="int32",
        cache_version=3
    )
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(root) / key
    manifest_path = directory / "manifest.json"
    paths = [directory / "train.pt", directory / "val.pt"]
    if manifest_path.exists() and all(p.exists() for p in paths):
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("spec") == spec
            and all(sha256_file(p) == manifest["sha256"][p.name] for p in paths)
        ):
            print("Reusing verified cache:", directory)
            return tuple(paths)

    # Cache misses traverse the dataset once: reserve validation before collecting training.
    directory.mkdir(parents=True, exist_ok=True)
    kwargs = dict(name="sample-10BT", split="train", streaming=True)
    if dataset_revision:
        kwargs["revision"] = dataset_revision
    dataset = load_dataset("HuggingFaceFW/fineweb", **kwargs)
    iterator = iter(dataset)

    def collect(budget, keep, label):
        # Preallocation avoids a 100M-element Python-int list on Colab.
        buf, starts, consumed, stored = np.empty(keep, dtype=np.uint16), [], 0, 0
        bar = tqdm(total=budget, desc=label, unit="tok")
        for doc in iterator:
            ids = [BOS_ID] + encoder.encode_ordinary(doc["text"])
            take = min(len(ids), budget - consumed)
            save = min(take, max(0, keep - stored))
            if save:
                starts.append(stored)
                buf[stored:stored + save] = ids[:save]
                stored += save
            consumed += take
            bar.update(take)
            if consumed == budget:
                break
        bar.close()
        if consumed != budget or stored != keep:
            raise ValueError("Dataset ended before the requested token budget")
        # Older PyTorch cannot serialize uint16; keep a compact, portable int32 cache.
        return dict(
            tokens=torch.from_numpy(buf.astype(np.int32)),
            doc_starts=torch.tensor(starts),
            bos_id=BOS_ID,
            seq_shuffle_seed=42 if label == "val prefix" else 43,
            seq_size=2049
        )

    # Train always begins after the SAME 10M-token document traversal as upstream.
    validation = collect(CANONICAL_VAL_TOKENS, cfg.val_tokens, "val prefix")
    training = collect(cfg.train_tokens, cfg.train_tokens, "train")
    for path, content in zip(paths, (training, validation)):
        torch.save(content, path)
    manifest = dict(
        spec=spec, sha256={p.name: sha256_file(p)
                           for p in paths}, upstream=UPSTREAM_DATA_COMMIT
    )
    manifest_path.write_text(json.dumps(manifest, indent=2))
    del iterator, dataset
    return tuple(paths)
