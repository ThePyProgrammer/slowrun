"""Verify existing Slowrun FineWeb caches and GPT-2 assets without a download."""

import json
import math
from pathlib import Path
import re

import torch

from slowrun.data.constants import BOS_ID, CANONICAL_VAL_TOKENS, UPSTREAM_DATA_COMMIT
from slowrun.data.io import load_tensors, sha256_file
from slowrun.studies import StudyData, content_hash
from .data import complete_global_microbatches
from .plan import write_json

# Canonical GPT-2 asset digests as pinned by tiktoken's gpt2 encoding.
GPT2_ASSETS = {
    'vocab.bpe': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
    'encoder.json': '196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'
}
CANONICAL_TRAIN_TOKENS = 100_000_000


def _verify_asset(path, digest):
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f'Missing or changed local asset: {path}')
    return path


def inspect_fineweb(
    cache, tokenizer_assets, output, *, epochs, batch_size, context_length, world_size,
    accumulation_steps
):
    """Prepare the data fields of a benchmark request on a CPU machine."""
    from tiktoken.load import data_gym_to_mergeable_bpe_ranks

    if any(
        type(x) is not int or x < 1
        for x in (epochs, batch_size, context_length, world_size, accumulation_steps)
    ):
        raise ValueError('Epoch, batch, context, world and accumulation must be positive integers')
    cache, tokenizer_assets, output = (
        Path(path).resolve() for path in (cache, tokenizer_assets, output)
    )
    manifest_path = cache / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    spec = manifest['spec']
    expected_spec = dict(
        dataset='HuggingFaceFW/fineweb',
        name='sample-10BT',
        split='train',
        tokenizer='gpt2',
        validation_prefix=CANONICAL_VAL_TOKENS,
        val_tokens=CANONICAL_VAL_TOKENS,
        train_tokens=CANONICAL_TRAIN_TOKENS,
        cache_version=3,
        storage_dtype='int32'
    )
    revision = spec.get('revision')
    if (
        any(spec.get(key) != value for key, value in expected_spec.items())
        or manifest.get('upstream') != UPSTREAM_DATA_COMMIT or not isinstance(revision, str)
        or not re.fullmatch('[0-9a-f]{40}', revision)
    ):
        raise ValueError('Expected the canonical 100M/10M manifest with a pinned FineWeb revision')

    assets = {
        name: _verify_asset(tokenizer_assets / name, digest)
        for name, digest in GPT2_ASSETS.items()
    }
    ranks = data_gym_to_mergeable_bpe_ranks(
        str(assets['vocab.bpe']),
        str(assets['encoder.json']),
        vocab_bpe_hash=GPT2_ASSETS['vocab.bpe'],
        encoder_json_hash=GPT2_ASSETS['encoder.json']
    )
    if len(ranks) != BOS_ID or sorted(ranks.values()) != list(range(BOS_ID)):
        raise ValueError('Invalid GPT-2 vocabulary ranks')
    byte_counts = torch.zeros(BOS_ID + 1, dtype=torch.int64)
    for token_bytes, token_id in ranks.items():
        byte_counts[token_id] = len(token_bytes)
    tokenizer = dict(name='gpt2', assets_sha256=GPT2_ASSETS, bos_eot_token=BOS_ID)
    tokenizer['sha256'] = content_hash(tokenizer)

    caches, provenance, packed = {}, {}, {}
    # The offsets refer to the concatenation of the canonical validation and training caches.
    for role, filename, start, expected in (
        ('report', 'val.pt', 0, CANONICAL_VAL_TOKENS),
        ('train', 'train.pt', CANONICAL_VAL_TOKENS, CANONICAL_TRAIN_TOKENS)
    ):
        path = _verify_asset(cache / filename, manifest['sha256'][filename])
        payload = load_tensors(path)
        dataset = StudyData(
            payload,
            corpus_id='fineweb-sample-10BT:canonical-cache',
            dataset_revision=revision,
            tokenizer_sha256=tokenizer['sha256'],
            start_token=start
        )
        tokens, boundaries = payload['tokens'], payload['doc_starts']
        if (
            tokens.numel() != expected or tokens.dtype != torch.int32 or tokens.min() < 0
            or tokens.max() > BOS_ID or payload.get('bos_id') != BOS_ID
            or not torch.all(tokens[boundaries.long()] == BOS_ID)
        ):
            raise ValueError(f'Invalid canonical FineWeb {role} tokens or BOS metadata')
        microbatches = complete_global_microbatches(
            expected, batch_size, context_length, world_size
        )
        if not microbatches:
            raise ValueError(f'No complete global microbatch in {role}')
        caches[role] = str(path)
        provenance[role] = dict(dataset.identity(), file_sha256=manifest['sha256'][filename])
        packed[role] = microbatches
        del dataset, payload, tokens, boundaries

    global_batch = batch_size * context_length * world_size * accumulation_steps
    full_microbatches = packed['train'] * epochs
    output.mkdir(parents=True, exist_ok=False)
    byte_path = output / 'byte_counts.pt'
    torch.save(byte_counts, byte_path)
    record = dict(
        schema_version=1,
        manifest_sha256=sha256_file(manifest_path),
        caches=caches,
        tokenizer_provenance=tokenizer,
        dataset_provenance=provenance,
        byte_counts=str(byte_path),
        byte_counts_sha256=sha256_file(byte_path),
        batch_size=batch_size,
        world_size=world_size,
        total_batch_tokens=global_batch,
        context_length=context_length,
        epochs=epochs,
        accumulation_steps=accumulation_steps,
        complete_global_microbatches_per_epoch=packed,
        nominal_updates=max(1, round(full_microbatches / accumulation_steps)),
        expected_updates=math.ceil(full_microbatches / accumulation_steps),
        training_launched=False
    )
    write_json(output / 'fineweb_inputs.json', record)
    return record
