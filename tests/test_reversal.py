"""Independent document/packing/label oracles for direction-conditioned training."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.data.reversal import reverse_document, reversal_choice
from slowrun.experiment import DataSpec, R2LSpec, build_batches
from slowrun.models.checkpoint import load_model, save_model
from slowrun.studies import StudyProtocol, content_hash
from slowrun.training import CorruptionSpec, ObjectiveSpec, Trainer, TrainingSpec
from slowrun.training.objectives import CrossEntropy, SharedHeadMTP


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def model_spec():
    return S.GPT(
        vocab_size=13,
        width=16,
        depth=2,
        context_length=4,
        pad_vocab_to=16,
        block=S.Block(attention=S.Attention(heads=4)),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def data_spec(probability=1, **kwargs):
    return DataSpec(
        batch_size=1,
        document_attention=True,
        document_shuffle=False,
        r2l=R2LSpec(10, 11, 12, probability=probability, protected_ids=(0, 9)),
        **kwargs
    )


def source():
    return dict(tokens=torch.tensor([0, 2, 3, 9, 4, 5, 6]), doc_starts=torch.tensor([0, 4]))


class ReversalTests(unittest.TestCase):

    def test_protected_span_reversal_is_exact_and_preserves_multiset(self):
        examples = [
            ([], []), ([4], [4]), ([0, 9], [0, 9]), ([0, 2, 3, 4, 9], [0, 4, 3, 2, 9]),
            ([0, 2, 3, 9, 4, 5, 9], [0, 3, 2, 9, 5, 4, 9])
        ]
        for original, expected in examples:
            tokens = torch.tensor(original, dtype=torch.int64)
            result = reverse_document(tokens, (0, 9))
            self.assertEqual(result.tolist(), expected)
            self.assertEqual(tokens.tolist(), original)
            self.assertEqual(sorted(result.tolist()), sorted(original))
            self.assertTrue(torch.equal(reverse_document(result, (0, 9)), tokens))

        self.assertEqual(reverse_document(torch.tensor([1, 2, 3])).tolist(), [3, 2, 1])
        with self.assertRaises(ValueError):
            reverse_document(torch.ones(2, 2))

    def test_packed_rows_targets_and_ledger_match_hand_enumeration(self):
        loader = build_batches(source(), model_spec(), data_spec())
        batches = list(loader.batches())
        # Independent literal rows for reversed docs [0,3,2,9] and [6,5,4].
        xs = [[11, 11, 0, 3], [11, 9, 11, 6], [11, 4, 12, 12]]
        ys = [[-1, 0, 3, 2], [9, -1, 6, 5], [4, -1, -1, -1]]
        docs = [[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, -1, -1]]
        for b, x, y, d in zip(batches, xs, ys, docs):
            self.assertEqual(b['tokens'].tolist(), [x])
            self.assertEqual(b['targets'].tolist(), [y])
            self.assertEqual(b['document_ids'].tolist(), [d])
            self.assertEqual(b['positions'].tolist(), [0, 1, 2, 3])
        ledger = loader.accounting()
        expected = dict(
            yielded_batches=3,
            input_presentations=12,
            natural_input_presentations=5,
            document_prefix_input_presentations=2,
            row_prefix_input_presentations=3,
            padding_input_presentations=2,
            natural_targets=7,
            control_target_slots_ignored=2,
            padding_target_slots_ignored=3
        )

        self.assertEqual(ledger['totals'], expected)
        epoch = ledger['epochs'][0]
        self.assertEqual(epoch['reversed_documents'], 2)
        self.assertEqual(epoch['original_tokens_retained'], 7)
        self.assertEqual(epoch['original_tokens_dropped_tail'], 0)
        # Incomplete global batch: only the first two rows survive; token 4 drops.
        trimmed = build_batches(source(), model_spec(), replace(data_spec(), batch_size=2))
        b = list(trimmed.batches())
        self.assertEqual(len(b), 1)
        self.assertEqual(b[0]['tokens'].tolist(), xs[:2])
        self.assertEqual(trimmed.accounting()['epochs'][0]['original_tokens_dropped_tail'], 1)
        self.assertEqual(trimmed.accounting()['totals']['natural_targets'], 6)

    def test_zero_probability_and_all_evaluation_match_original_loader_exactly(self):
        cache = dict(tokens=torch.arange(100) % 7, doc_starts=torch.tensor([0, 13, 40, 75]))
        for document_attention in (False, True):
            baseline = DataSpec(batch_size=1, document_attention=document_attention)
            zero = replace(baseline, r2l=data_spec(0).r2l)
            for training in (True, False):
                left = build_batches(cache, model_spec(), baseline, training=training)
                right = build_batches(cache, model_spec(), zero, training=training)
                for epoch in (1, 2):
                    before = torch.get_rng_state().clone()
                    a, b = list(left.batches(epoch)), list(right.batches(epoch))
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        if isinstance(x, dict):
                            self.assertEqual(x.keys(), y.keys())
                            self.assertTrue(all(torch.equal(x[k], y[k]) for k in x))
                        else:
                            self.assertTrue(all(torch.equal(xx, yy) for xx, yy in zip(x, y)))
        baseline = replace(data_spec(), r2l=None)
        original = list(build_batches(cache, model_spec(), baseline, training=False).batches())
        enabled_eval = list(
            build_batches(cache, model_spec(), data_spec(0.5), training=False).batches()
        )

        self.assertTrue(
            all(torch.equal(x[k], y[k]) for x, y in zip(original, enabled_eval) for k in x)
        )

    def test_epoch_rng_and_rank_shards_share_one_coherent_global_stream(self):
        policy = data_spec(0.5).r2l
        before = torch.get_rng_state().clone()
        first = [reversal_choice(policy, 1, i) for i in range(128)]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(100)
        self.assertEqual(first, [reversal_choice(policy, 1, i) for i in range(128)])
        self.assertNotEqual(first, [reversal_choice(policy, 2, i) for i in range(128)])
        self.assertTrue(any(first) and not all(first))
        cache = dict(tokens=torch.tensor([2, 3] * 128), doc_starts=torch.arange(0, 256, 2))
        settings = replace(data_spec(0.5), document_shuffle=True)
        full = build_batches(cache, model_spec(), replace(settings, batch_size=2))
        shards = [
            build_batches(cache, model_spec(), settings, rank=i, world_size=2) for i in range(2)
        ]
        for epoch in (1, 2):
            combined = list(full.batches(epoch))
            a, b = [list(s.batches(epoch)) for s in shards]
            for expected, left, right in zip(combined, a, b):
                for key in ('tokens', 'targets', 'document_ids'):
                    self.assertTrue(torch.equal(expected[key], torch.cat((left[key], right[key]))))
                self.assertTrue(torch.equal(expected['positions'], left['positions']))
            digests = [s.accounting()['epochs'][-1]['direction_sha256'] for s in [full, *shards]]
            self.assertEqual(len(set(digests)), 1)
        for key, value in full.accounting()['totals'].items():
            self.assertEqual(
                value,
                sum(s.accounting()['totals'][key] for s in shards)
                if key != 'yielded_batches' else shards[0].accounting()['totals'][key]
            )

    def test_ce_document_mtp_match_independent_scalar_loss_and_gradient(self):
        batches = list(build_batches(source(), model_spec(), data_spec()).batches())

        class Fixed:

            def __init__(self, logits):
                self.logits = logits

            def __call__(self, *args, **kwargs):
                return self.logits

            def forward_features(self, *args, **kwargs):
                return self.logits

            def head(self, features, **kwargs):
                return features

        for b in batches:
            labels, ids = b['targets'], b['document_ids']
            for weights in ((1.0, ), (1.0, 0.5, 0.25)):
                actual_logits = torch.randn(1, 4, 13, dtype=torch.float64, requires_grad=True)
                reference = actual_logits.detach().clone().requires_grad_()
                objective = CrossEntropy(
                ) if len(weights) == 1 else SharedHeadMTP(weights, alignment='document')
                actual = objective(Fixed(actual_logits), b['tokens'], labels, document_ids=ids)
                terms = []
                for col in range(4):
                    if labels[0, col] < 0:
                        continue
                    value = reference[0, col].sum() * 0
                    for offset, weight in enumerate(weights):
                        target = col + offset
                        if target >= 4 or labels[0, target] < 0:
                            continue
                        if len(weights) > 1 and (ids[0, col] < 0 or ids[0, col] != ids[0, target]):
                            continue
                        value = value - weight * F.log_softmax(reference[0, col],
                                                               dim=-1)[labels[0, target]]
                    terms.append(value)
                expected = torch.stack(terms).mean()
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
                actual.backward()
                expected.backward()
                torch.testing.assert_close(
                    actual_logits.grad, reference.grad, rtol=1e-10, atol=1e-12
                )

    def test_invalid_specs_and_caches_fail_explicitly(self):
        invalid = [dict(probability=p) for p in (-1, 1.1, float('nan'), float('inf'), True, '0.5')]
        invalid += [
            dict(forward_id=16),
            dict(forward_id=True),
            dict(reverse_id=10),
            dict(padding_id=-1),
            dict(protected_ids=(0, 0)),
            dict(seed=-1),
            dict(seed=True)
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_batches(
                    source(), model_spec(),
                    replace(data_spec(), r2l=replace(data_spec().r2l, **kwargs))
                )
        for settings in (
            replace(data_spec(), document_attention=False), replace(data_spec(), format='chunks'),
            replace(data_spec(), r2l=0.1)
        ):
            with self.assertRaises(ValueError):
                build_batches(source(), model_spec(), settings)
        for cache in (
            dict(tokens=torch.tensor([10, 2]), doc_starts=torch.tensor([0])),
            dict(tokens=torch.tensor([11, 2]), doc_starts=torch.tensor([0])),
            dict(tokens=torch.tensor([], dtype=torch.int64), doc_starts=torch.tensor([0])),
            dict(tokens=torch.tensor([2, 3]), doc_starts=torch.tensor([0, 0])),
            dict(tokens=torch.tensor([2, 16]), doc_starts=torch.tensor([0]))
        ):
            with self.assertRaises(ValueError):
                build_batches(cache, model_spec(), data_spec())
        with self.assertRaises(ValueError):
            reversal_choice(data_spec().r2l, 0, 0)

    def test_codec_checkpoint_and_frozen_matrix_preserve_token_mapping(self):
        settings = data_spec(0.5)
        self.assertEqual(DataSpec(**json.loads(json.dumps(asdict(settings)))), settings)
        legacy = asdict(DataSpec())
        del legacy['r2l']
        self.assertIsNone(DataSpec(**legacy).r2l)
        for name in recipes.list_recipes():
            self.assertIsNone(recipes.get(name).data_spec().r2l)
        model = build_gpt(model_spec()).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_model(path, model, metadata=dict(data=asdict(settings)))
            restored = load_model(path).eval()
            self.assertEqual(restored.spec.vocab_size, 13)
            self.assertTrue(
                torch.equal(
                    model(torch.tensor([[10, 2, 3]])), restored(torch.tensor([[10, 2, 3]]))
                )
            )
            self.assertEqual(
                torch.load(path, weights_only=True)['metadata']['data']['r2l']['reverse_id'], 11
            )
            from examples.r2l_study import freeze_matrix
            output = Path(directory) / 'matrix'
            protocols, _, byte_counts, manifest = freeze_matrix(
                output,
                Path(__file__).resolve().parents[1]
            )
            saved = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(content_hash(manifest), saved['manifest_sha256'])
            self.assertEqual(set(protocols), {'ce_off', 'ce_r2l50', 'mtp_off', 'mtp_r2l50'})
            self.assertEqual(byte_counts.tolist(), [1] * 256 + [0] * 3)
            for entry in manifest['entries']:
                protocol = StudyProtocol.load(output / entry['protocol_file'])
                self.assertEqual(protocol.sha256, entry['protocol_sha256'])
                self.assertFalse((output / entry['name'] / 'run').exists())
            payload = protocols['mtp_r2l50'].to_dict()
            payload['training']['objective']['alignment'] = 'upstream_flat'
            with self.assertRaises(ValueError):
                StudyProtocol.from_dict(payload)
            payload = protocols['ce_r2l50'].to_dict()
            payload['training']['objective']['backend'] = 'fp8'
            with self.assertRaises(ValueError):
                StudyProtocol.from_dict(payload)
            payload = protocols['ce_r2l50'].to_dict()
            payload['training']['corruption'] = asdict(CorruptionSpec(259, ()))
            with self.assertRaises(ValueError):
                StudyProtocol.from_dict(payload)

    def test_fit_checks_objective_contract_and_counts_only_yielded_batches(self):
        settings = data_spec()
        for objective in (
            ObjectiveSpec(kind='mtp'),
            ObjectiveSpec(kind='mtp', alignment='document', backend='fp8')
        ):
            loader = build_batches(source(), model_spec(), settings)
            trainer = Trainer(build_gpt(model_spec()), replace(TrainingSpec(), objective=objective))
            with patch.object(trainer, 'step', side_effect=AssertionError('executed')
                              ), self.assertRaises(ValueError):
                trainer.fit(loader)
        loader = build_batches(source(), model_spec(), settings)
        trainer = Trainer(
            build_gpt(model_spec()), replace(TrainingSpec(), corruption=CorruptionSpec(13, ()))
        )
        with self.assertRaises(ValueError):
            trainer.fit(loader)
        loader = build_batches(source(), model_spec(), settings)
        trainer = Trainer(build_gpt(model_spec()), TrainingSpec(epochs=1, accumulation_steps=2))
        result = trainer.fit(loader, max_steps=1)

        self.assertEqual(result.steps, 1)
        totals = loader.accounting()['totals']
        self.assertEqual(totals['yielded_batches'], 2)
        self.assertEqual(totals['input_presentations'], 8)
        self.assertEqual(totals['natural_targets'], result.tokens)
        self.assertEqual(totals['natural_targets'], 6)


if __name__ == '__main__':
    unittest.main()
