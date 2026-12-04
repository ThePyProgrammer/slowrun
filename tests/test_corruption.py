"""Label-preserving noise, stream isolation and independent objective references."""

import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.evaluation.composable import evaluate_model
from slowrun.studies import StudyProtocol, content_hash
from slowrun.studies.protocol import training_from_dict
from slowrun.training import CorruptionSpec, InputCorruption, Trainer, corruption_seed
from slowrun.training.config import MetaGradientSpec, ObjectiveSpec, TrainingSpec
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
        context_length=8,
        pad_vocab_to=16,
        block=S.Block(attention=S.Attention(heads=4, dropout=0.1)),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def batch():
    return dict(
        tokens=torch.tensor([[0, 2, 3, 4, 5, 6], [7, 8, 1, 9, 10, 11]]),
        targets=torch.tensor([[2, 3, -1, 5, 6, 7], [8, 1, 9, 10, 11, -1]]),
        document_ids=torch.tensor([[0, 0, 0, 1, 1, 1], [2, 2, 2, -1, 3, 3]]),
        positions=torch.arange(6),
        loss_mask=torch.tensor([[1, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    )


class CorruptionTests(unittest.TestCase):

    def test_exact_protection_cloning_aliases_and_metadata_in_both_modes(self):
        original = batch()
        expected_eligible = torch.tensor(
            [[False, True, False, True, False, True], [True, True, False, False, True, False]]
        )
        snapshot = {k: v.clone() for k, v in original.items()}
        for kind in ('replace', 'mask'):
            policy = CorruptionSpec(
                13, (0, 1, 12), rate=1, kind=kind, mask_token_id=12 if kind == 'mask' else None
            )
            result = InputCorruption(policy, model_vocab_size=13).apply(original)
            self.assertTrue(torch.equal(result.selected_mask, expected_eligible))
            self.assertEqual(result.eligible_tokens, 6)
            self.assertEqual(result.selected_tokens, 6)
            self.assertNotEqual(result.batch['tokens'].data_ptr(), original['tokens'].data_ptr())
            self.assertTrue(
                torch.equal(
                    result.batch['tokens'][~expected_eligible],
                    original['tokens'][~expected_eligible]
                )
            )
            for key in original:
                self.assertTrue(torch.equal(original[key], snapshot[key]), key)
                if key != 'tokens':
                    self.assertIs(result.batch[key], original[key])
            changed = result.batch['tokens'][expected_eligible]
            if kind == 'mask':
                self.assertTrue(torch.equal(changed, torch.full_like(changed, 12)))
            else:
                self.assertFalse(torch.isin(changed, torch.tensor([0, 1, 12, 13, 14, 15])).any())
        shared = torch.tensor([[2, 3, 4, 5, 6]])
        aliased = dict(tokens=shared[:, :-1], targets=shared[:, 1:])
        before = shared.clone()
        result = InputCorruption(
            CorruptionSpec(13, (12, ), rate=1, kind='mask', mask_token_id=12), model_vocab_size=13
        ).apply(aliased)

        self.assertTrue(torch.equal(shared, before))
        self.assertTrue(torch.equal(result.batch['targets'], torch.tensor([[3, 4, 5, 6]])))
        self.assertTrue((result.batch['tokens'] == 12).all())

    def test_identity_streams_are_repeatable_isolated_and_global_rng_neutral(self):
        policy = InputCorruption(CorruptionSpec(13, (0, 1, 12), rate=0.5), model_vocab_size=13)
        source = dict(tokens=torch.full((8, 128), 2), targets=torch.full((8, 128), 3))
        identity = dict(rank=0, epoch=1, step=3, stream=0)
        before = torch.get_rng_state().clone()
        first = policy.apply(source, **identity)

        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(100)
        # Actual clean evaluation cannot advance or otherwise perturb this RNG.
        model = build_gpt(model_spec()).eval()
        evaluate_model(
            model, [(torch.tensor([[2, 3, 4]]), torch.tensor([[3, 4, 5]]))],
            torch.ones(13, dtype=torch.int64)
        )
        repeated = policy.apply(source, **identity)
        self.assertEqual(first.seed, repeated.seed)
        self.assertTrue(torch.equal(first.selected_mask, repeated.selected_mask))
        self.assertTrue(torch.equal(first.batch['tokens'], repeated.batch['tokens']))
        seeds = {first.seed}
        for field in identity:
            other = policy.apply(source, **dict(identity, **{field: identity[field] + 1}))
            self.assertNotIn(other.seed, seeds)
            seeds.add(other.seed)
            self.assertFalse(torch.equal(first.selected_mask, other.selected_mask))
        zero = InputCorruption(replace(policy.spec, rate=0), model_vocab_size=13)
        before = torch.get_rng_state().clone()
        with patch(
            'slowrun.training.corruption.torch.Generator',
            side_effect=AssertionError('zero created RNG')
        ):
            result = zero.apply(source)
        self.assertIs(result.batch, source)
        self.assertIsNone(result.seed)
        self.assertEqual(result.selected_tokens, 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_fixed_seed_binomial_counts_and_real_vocabulary(self):
        # Frozen six-sigma tolerance in input_corruption_protocol.md.
        n, vocab, protected = 100000, 13, (0, 1, 12)
        source = dict(tokens=torch.full((100, 1000), 2), targets=torch.full((100, 1000), 3))
        for kind in ('replace', 'mask'):
            for rate in (0, 0.05, 0.15, 1):
                with self.subTest(kind=kind, rate=rate):
                    policy = CorruptionSpec(
                        vocab,
                        protected,
                        rate=rate,
                        kind=kind,
                        seed=20261129,
                        mask_token_id=12 if kind == 'mask' else None
                    )
                    result = InputCorruption(policy, model_vocab_size=vocab).apply(source)
                    for count, p in (
                        (result.selected_tokens, rate),
                        (result.changed_tokens, rate * (1 - 1 / 10) if kind == 'replace' else rate)
                    ):
                        self.assertLessEqual(abs(count - n * p), 6 * math.sqrt(n * p * (1 - p)) + 1)
                    self.assertTrue((result.batch['tokens'] < vocab).all())
                    if kind == 'replace':
                        self.assertFalse(
                            torch.isin(result.batch['tokens'], torch.tensor(protected)).any()
                        )
        # A one-ID content vocabulary selects every position yet changes none.
        result = InputCorruption(CorruptionSpec(2, (0, ), rate=1), model_vocab_size=2).apply(
            dict(
                tokens=torch.ones(1, 10, dtype=torch.int64),
                targets=torch.ones(1, 10, dtype=torch.int64)
            )
        )

        self.assertEqual(result.selected_tokens, 10)
        self.assertEqual(result.changed_tokens, 0)

    def test_invalid_configuration_and_batch_fail_before_optimizer_updates(self):
        base = CorruptionSpec(13, (0, 1, 12))
        invalid = [dict(rate=r) for r in (-0.1, 1.1, float('nan'), float('inf'), True, '0.1')]
        invalid += [
            dict(vocab_size=16),
            dict(protected_ids=(0, 13)),
            dict(protected_ids=(0, 0)),
            dict(protected_ids=(True, )),
            dict(kind='other'),
            dict(kind='mask'),
            dict(kind='mask', mask_token_id=15),
            dict(kind='mask', mask_token_id=2),
            dict(seed=-1),
            dict(seed=True)
        ]
        model = build_gpt(model_spec())
        snapshot = copy.deepcopy(model.state_dict())
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Trainer(model, replace(TrainingSpec(), corruption=replace(base, **kwargs)))
        with self.assertRaises(ValueError):
            Trainer(
                model,
                replace(
                    TrainingSpec(),
                    corruption=base,
                    objective=ObjectiveSpec(kind='mtp', backend='fp8')
                )
            )
        with self.assertRaises(ValueError):
            Trainer(model, replace(TrainingSpec(), corruption=0.1))
        trainer = Trainer(model, replace(TrainingSpec(), corruption=base))
        for key, value in [
            ('tokens', torch.tensor([[13, 2]])), ('targets', torch.tensor([[-2, 3]]))
        ]:
            b = dict(tokens=torch.tensor([[2, 3]]), targets=torch.tensor([[3, 4]]))
            b[key] = value
            with patch.object(trainer.optimizer, 'step', side_effect=AssertionError('updated')
                              ), self.assertRaises(ValueError):
                trainer.step([b])
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, snapshot[key]))
        for identity in (dict(rank=-1), dict(epoch=0), dict(step=True), dict(stream=2 ** 63)):
            with self.assertRaises(ValueError):
                corruption_seed(42, **dict(dict(rank=0, epoch=1, step=0, stream=0), **identity))

    def test_independent_ce_mtp_losses_and_gradients_keep_original_labels(self):

        class FixedLogits:

            def __init__(self, logits):
                self.logits, self.seen_tokens = logits, None

            def __call__(self, tokens, **kwargs):
                self.seen_tokens = tokens
                return self.logits

            def forward_features(self, tokens, **kwargs):
                self.seen_tokens = tokens
                return self.logits

            def head(self, features, **kwargs):
                return features

        source = batch()
        result = InputCorruption(
            CorruptionSpec(13, (0, 1, 12), rate=1, kind='mask', mask_token_id=12),
            model_vocab_size=13
        ).apply(source)
        labels, mask, docs = source['targets'], source['loss_mask'], source['document_ids']
        torch.manual_seed(42)
        initial = torch.randn(2, 6, 13, dtype=torch.float64)
        for alignment in ('ce', 'upstream_flat', 'document'):
            logits = initial.clone().requires_grad_()
            reference = initial.clone().requires_grad_()
            weights = (1.0, ) if alignment == 'ce' else (1.0, 0.5, 0.25)
            objective = CrossEntropy(
            ) if alignment == 'ce' else SharedHeadMTP(weights, alignment=alignment)
            model = FixedLogits(logits)
            actual = objective(
                model,
                result.batch['tokens'],
                result.batch['targets'],
                document_ids=docs,
                loss_mask=mask
            )
            terms = []
            # Independent scalar enumeration of existing per-anchor reduction:
            # average over valid base targets, not over auxiliary predictions.
            for row in range(2):
                for col in range(6):
                    if labels[row, col] < 0 or not mask[row, col]:
                        continue
                    term = reference[row, col].sum() * 0
                    for offset, weight in enumerate(weights):
                        flat = row * 6 + col + offset
                        rr, cc = divmod(flat,
                                        6) if alignment == 'upstream_flat' else (row, col + offset)
                        if rr >= 2 or cc >= 6 or labels[rr, cc] < 0:
                            continue
                        if (
                            alignment == 'document'
                            and (docs[row, col] < 0 or docs[row, col] != docs[rr, cc])
                        ):
                            continue
                        term = term - weight * F.log_softmax(reference[row, col],
                                                             dim=-1)[labels[rr, cc]]
                    terms.append(term)
            expected = torch.stack(terms).mean()
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
            actual.backward()
            expected.backward()
            torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-10, atol=1e-12)
            self.assertIs(model.seen_tokens, result.batch['tokens'])
            self.assertTrue(torch.equal(result.batch['targets'], labels))

    def test_zero_rate_training_parity_and_accumulated_meta_slicing(self):
        source = batch()
        torch.manual_seed(87)
        model = build_gpt(model_spec())
        baseline, zero = copy.deepcopy(model), copy.deepcopy(model)
        training = replace(TrainingSpec(), epochs=1, accumulation_steps=2)
        rows, states = [], []
        for candidate, settings in (
            (baseline, training),
            (zero, replace(training, corruption=CorruptionSpec(13, (0, 1, 12), rate=0)))
        ):
            trainer = Trainer(candidate, settings)
            torch.manual_seed(100)
            rows.append(trainer.step([source, source], total_steps=2))
            states.append(torch.get_rng_state().clone())
        for key in rows[0]:
            self.assertEqual(rows[0][key], rows[1][key])

        self.assertTrue(torch.equal(*states))
        for left, right in zip(baseline.parameters(), zero.parameters()):
            self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(left.grad, right.grad))
        seen = []
        policy = CorruptionSpec(13, (0, 1, 12), rate=1, kind='mask', mask_token_id=12)
        trainer = Trainer(
            model,
            replace(training, corruption=policy, meta=MetaGradientSpec(every=1)),
            batch_observer=lambda b, obj, passes: seen.append({
                k: v.clone()
                for k, v in b.items()
            })
        )
        row = trainer.step([source, source], step=2, total_steps=4, steps_per_epoch=2)
        self.assertTrue(row['meta_applied'])
        self.assertEqual(row['corruption_identity']['epoch'], 2)
        expected = InputCorruption(policy,
                                   model_vocab_size=13).apply(source, epoch=2, step=2, stream=0)
        self.assertEqual(len(seen), 2)  # two original microbatches split at their boundary
        for b in seen:
            for key in source:
                self.assertTrue(torch.equal(b[key], expected.batch[key]), key)
        self.assertEqual(row['corruption_selected_tokens'], 12)
        self.assertEqual(row['corruption_changed_tokens'], 12)
        self.assertEqual(
            row['corruption_identity']['stream_seeds'],
            [corruption_seed(42, rank=0, epoch=2, step=2, stream=i) for i in (0, 1)]
        )
        # Also split inside one original microbatch: the halves must inherit
        # the same precomputed stream, rather than redrawing support/query noise.
        seen.clear()
        expected = InputCorruption(policy,
                                   model_vocab_size=13).apply(source, epoch=7, step=3, stream=0)
        with patch.object(trainer.corruption, 'apply', wraps=trainer.corruption.apply) as apply:
            row = trainer.step([source], step=3, total_steps=5, epoch=7)
        self.assertEqual(apply.call_count, 1)
        self.assertEqual(row['corruption_identity']['epoch'], 7)
        self.assertEqual(len(seen), 2)
        for key, value in source.items():
            combined = torch.cat([b[key] for b in seen]) if value.ndim > 1 else seen[0][key]
            self.assertTrue(torch.equal(combined, expected.batch[key]), key)

    def test_training_codec_legacy_defaults_and_full_matrix_freeze(self):
        config = replace(
            TrainingSpec(),
            corruption=CorruptionSpec(13, (0, 1, 12), kind='mask', mask_token_id=12)
        )

        self.assertEqual(training_from_dict(json.loads(json.dumps(asdict(config)))), config)
        legacy = asdict(TrainingSpec())
        del legacy['corruption']
        self.assertIsNone(training_from_dict(legacy).corruption)
        for name in recipes.list_recipes():
            self.assertIsNone(recipes.get(name).training_spec().corruption)
        from examples.corruption_study import freeze_matrix
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'matrix'
            protocols, _, _, manifest = freeze_matrix(output, Path(__file__).resolve().parents[1])
            self.assertEqual(len(protocols), 6)
            self.assertEqual(
                {(e['objective'], e['replacement_rate'])
                 for e in manifest['entries']},
                {(k, r)
                 for k in ('ce', 'mtp')
                 for r in (0, 0.05, 0.15)}
            )
            saved = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(content_hash(saved['manifest']), saved['manifest_sha256'])
            for entry in manifest['entries']:
                p = StudyProtocol.load(output / entry['protocol_file'])
                self.assertEqual(p.sha256, entry['protocol_sha256'])
                self.assertFalse((output / entry['name'] / 'run').exists())
                objective = p.to_dict()['training']['objective']
                self.assertEqual(objective['anneal_fraction'], 0.66)
                self.assertEqual(objective['alignment'], 'upstream_flat')


if __name__ == '__main__':
    unittest.main()
