"""Offline verifier contracts using a miniature cache and tokenizer fixture."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun.data.constants import UPSTREAM_DATA_COMMIT
from slowrun.data.io import sha256_file
from slowrun.distributed.fineweb import inspect_fineweb


class FineWebInspectionTests(unittest.TestCase):

    def test_verifies_local_inputs_and_accounts_for_accumulation_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for name in ('encoder.json', 'vocab.bpe'):
                path = root / name
                path.write_text(name, encoding='utf-8')
                paths[name] = sha256_file(path)
            hashes = {}
            for name, tokens in (
                ('train.pt', [3, 1, 2, 3, 0, 1, 3, 2, 1]), ('val.pt', [3, 1, 0, 3, 2, 0])
            ):
                path = root / name
                torch.save(
                    dict(
                        tokens=torch.tensor(tokens, dtype=torch.int32),
                        doc_starts=torch.arange(0, len(tokens), 3),
                        bos_id=3
                    ), path
                )
                hashes[name] = sha256_file(path)
            manifest = dict(
                upstream=UPSTREAM_DATA_COMMIT,
                sha256=hashes,
                spec=dict(
                    dataset='HuggingFaceFW/fineweb',
                    name='sample-10BT',
                    split='train',
                    revision='a' * 40,
                    tokenizer='gpt2',
                    validation_prefix=6,
                    val_tokens=6,
                    train_tokens=9,
                    cache_version=3,
                    storage_dtype='int32'
                )
            )
            (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            with patch.multiple(
                'slowrun.distributed.fineweb',
                GPT2_ASSETS=paths,
                BOS_ID=3,
                CANONICAL_VAL_TOKENS=6,
                CANONICAL_TRAIN_TOKENS=9
            ), patch(
                'tiktoken.load.data_gym_to_mergeable_bpe_ranks',
                return_value={
                    b'a': 0,
                    b'b': 1,
                    b'aa': 2
                }
            ) as ranks:
                build = dict(
                    epochs=1, batch_size=1, context_length=2, world_size=1, accumulation_steps=2
                )
                record = inspect_fineweb(root, root, root / 'verified', **build)
                self.assertEqual(
                    record['complete_global_microbatches_per_epoch'], {
                        'train': 3,
                        'report': 2
                    }
                )
                self.assertEqual(record['expected_updates'], 2)
                self.assertEqual(record['dataset_provenance']['train']['start_token'], 6)
                self.assertEqual(
                    torch.load(record['byte_counts'], weights_only=True).tolist(), [1, 1, 2, 0]
                )
                self.assertEqual(record['byte_counts_sha256'], sha256_file(record['byte_counts']))
                self.assertEqual(Path(ranks.call_args.args[0]), root / 'vocab.bpe')
                (root / 'train.pt').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Missing or changed local asset'):
                    inspect_fineweb(root, root, root / 'bad', **build)
                self.assertFalse((root / 'bad').exists())
