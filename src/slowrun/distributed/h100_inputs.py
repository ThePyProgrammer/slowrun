"""Bundle verified FineWeb inputs and a relocatable #37 baseline request draft."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha1
import json
from pathlib import Path
from shutil import copyfile

from slowrun import recipes
from slowrun.data.io import sha256_file
from slowrun.experiment import RuntimeSpec
from slowrun.studies import content_hash
from .config import DistributedConfig, SOURCE_COMMIT, SOURCE_SHA256
from .fineweb import GPT2_ASSETS, _verify_asset
from .plan import write_json


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stage_h100_inputs(inputs, tokenizer_assets, output, *, screening_inputs=None):
    """Copy the already inspected files and bind their relative paths and identities."""
    record = _read(inputs)
    tokenizer = record['tokenizer_provenance']
    if tokenizer['assets_sha256'] != GPT2_ASSETS:
        raise ValueError('Expected the verified GPT-2 assets')
    recipe = recipes.tiny_current
    model = recipe.model_spec()
    training = recipe.training_spec(objective_backend='fp8')
    profile = dict(
        batch_size=32,
        world_size=8,
        context_length=model.context_length,
        epochs=training.epochs,
        accumulation_steps=training.accumulation_steps,
        total_batch_tokens=32 * 8 * model.context_length
    )
    if any(record[key] != value for key, value in profile.items()):
        raise ValueError('Verified inputs were inspected for a different Tiny baseline profile')

    screening = _read(screening_inputs) if screening_inputs is not None else None
    if screening is not None and screening['canonical_inputs_sha256'] != sha256_file(inputs):
        raise ValueError('Screening inputs were derived from a different canonical record')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    files = {}

    def stage(source, name, digest):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
        _verify_asset(target, digest)
        files[name] = digest
        return name

    caches = {
        role: stage(record['caches'][role], f'fineweb/{role}.pt', item['file_sha256'])
        for role, item in record['dataset_provenance'].items()
    }
    byte_counts = stage(record['byte_counts'], 'byte_counts.pt', record['byte_counts_sha256'])
    for name, digest in GPT2_ASSETS.items():
        # tiktoken's on-disk key is SHA-1 of the download URL. Integrity still uses pinned SHA-256.
        url = f'https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/{name}'
        stage(
            Path(tokenizer_assets) / name, f'tiktoken_cache/{sha1(url.encode()).hexdigest()}',
            digest
        )

    config = asdict(DistributedConfig())
    config['timeout_seconds'] = None
    request = dict(
        purpose='Eight-H100 Tiny source-runner baseline draft',
        model=model.to_dict(),
        training=asdict(training),
        runtime=asdict(RuntimeSpec('cuda', 'bf16', 'fa3', True)),
        distributed=config,
        world_size=profile['world_size'],
        batch_size=profile['batch_size'],
        total_batch_tokens=profile['total_batch_tokens'],
        document_shuffle=True,
        max_wall_seconds=None,
        candidate='live',
        evaluation_split='report',
        score_training_cache=False,
        caches=caches,
        byte_counts=byte_counts,
        byte_counts_sha256=record['byte_counts_sha256'],
        dataset_provenance=record['dataset_provenance'],
        tokenizer_provenance=tokenizer
    )
    payload = dict(
        schema_version=1,
        source_commit=SOURCE_COMMIT,
        source_sha256=SOURCE_SHA256,
        fineweb_manifest_sha256=record['manifest_sha256'],
        complete_global_microbatches_per_epoch=record['complete_global_microbatches_per_epoch'],
        expected_updates=record['expected_updates'],
        files=files,
        baseline_request_draft=request
    )
    if screening is not None:
        screen = deepcopy(screening['screen'])
        screen['byte_counts'] = byte_counts
        screen['caches']['report'] = caches['report']
        for role in ('train', 'calibration'):
            screen['caches'][role] = stage(
                screen['caches'][role], f'screening/{role}.pt',
                screen['dataset_provenance'][role]['file_sha256']
            )
        payload['screening_data'] = screen
    # Round-trip tuples in resolved specs so the digest binds the actual JSON representation.
    payload = json.loads(json.dumps(payload, allow_nan=False))
    envelope = dict(bundle=payload, sha256=content_hash(payload))
    write_json(root / 'bundle.json', envelope)
    return envelope


def verify_h100_inputs(bundle, *, expected_sha256, request_output=None, screening_output=None):
    """Verify transferred bytes and optionally resolve request paths on the receiving host."""
    root = Path(bundle).resolve()
    envelope = _read(root / 'bundle.json')
    payload = envelope['bundle']
    if (
        payload['schema_version'] != 1 or envelope['sha256'] != expected_sha256
        or content_hash(payload) != expected_sha256
    ):
        raise ValueError('H100 bundle identity differs from the staged digest')
    verified = {}
    for name, digest in payload['files'].items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root):
            raise ValueError('Bundle paths must stay inside the bundle')
        verified[name] = str(_verify_asset(path, digest))

    def resolve(request, output):
        request = deepcopy(request)
        request['caches'] = {role: verified[name] for role, name in request['caches'].items()}
        request['byte_counts'] = verified[request['byte_counts']]
        write_json(output, request)

    if screening_output is not None and 'screening_data' not in payload:
        raise ValueError('This bundle does not include screening inputs')
    if request_output is not None:
        resolve(payload['baseline_request_draft'], request_output)
    if screening_output is not None:
        resolve(payload['screening_data'], screening_output)
    return envelope
