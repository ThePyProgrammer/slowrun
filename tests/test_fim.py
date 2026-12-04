"""Literal FIM permutations, row/label ledgers and independent objective oracles."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.data.fim import FIMChoice, fim_choice, fim_permutation
from slowrun.experiment import DataSpec, FIMSpec, R2LSpec, build_batches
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
        vocab_size=20,
        width=16,
        depth=2,
        context_length=8,
        pad_vocab_to=16,
        block=S.Block(attention=S.Attention(heads=4)),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def data_spec(psm=1, spm=0):
    return DataSpec(
        batch_size=1,
        document_attention=True,
        document_shuffle=False,
        fim=FIMSpec(10, 11, 12, 13, 14, psm_rate=psm, spm_rate=spm, protected_ids=(0, 9))
    )


def source():
    return dict(tokens=torch.tensor([0, 2, 3, 4, 9, 5, 6]), doc_starts=torch.tensor([0, 5]))


def injected_choice(tokens, *args, **kwargs):
    if tokens.tolist() == [0, 2, 3, 4, 9]:
        return FIMChoice('psm', 1, 2)
    if tokens.tolist() == [5, 6]:
        return FIMChoice('psm', 0, 1)
    return FIMChoice('forward', reason='short')


class FIMTests(unittest.TestCase):

    def test_literal_psm_spm_empty_segments_and_protected_boundaries(self):
        policy = data_spec().fim
        raw = torch.tensor([0, 2, 3, 4, 5, 9])
        for mode, expected in [
            ('psm', [0, 10, 2, 11, 5, 12, 3, 4, 9]), ('spm', [0, 10, 5, 11, 2, 12, 3, 4, 9])
        ]:
            result = fim_permutation(raw, policy, a=1, b=3, mode=mode)
            self.assertEqual(result.tokens.tolist(), expected)
            self.assertEqual(
                sorted(result.tokens[result.roles == 1].tolist()), sorted(raw.tolist())
            )
            self.assertEqual(result.tokens[0], 0)
            self.assertEqual(result.tokens[-1], 9)
        for a, b in ((0, 0), (0, 4), (4, 4), (1, 1)):
            for mode in ('psm', 'spm'):
                result = fim_permutation(raw, policy, a=a, b=b, mode=mode)
                self.assertEqual(
                    sorted(result.tokens[result.roles == 1].tolist()), sorted(raw.tolist())
                )
                self.assertEqual(int((result.roles == 2).sum()), 3)
        # Empty middle/suffix label oracles: ignore inserted controls, retain
        # natural delimiters, and do not invent a label for the first BOS.
        for mode, cuts, tokens, labels in (
            ('psm', (0, 0), [0, 10, 11, 2, 3, 4, 5, 12, 9], [-1, -1, 2, 3, 4, 5, -1, 9]),
            ('spm', (0, 0), [0, 10, 2, 3, 4, 5, 11, 12, 9],
             [-1, 2, 3, 4, 5, -1, -1,
              9]), ('psm', (0, 4), [0, 10, 11, 12, 2, 3, 4, 5, 9], [-1, -1, -1, 2, 3, 4, 5, 9]),
            ('spm', (4, 4), [0, 10, 11, 2, 3, 4, 5, 12, 9], [-1, -1, 2, 3, 4, 5, -1, 9])
        ):
            result = fim_permutation(raw, policy, a=cuts[0], b=cuts[1], mode=mode)
            self.assertEqual(result.tokens.tolist(), tokens)
            shifted = result.tokens[1:].clone().masked_fill(result.roles[1:] != 1, -1)
            self.assertEqual(shifted.tolist(), labels)
        empty = fim_permutation(torch.tensor([], dtype=torch.int64), policy, a=0, b=0)

        self.assertEqual(empty.tokens.tolist(), [10, 11, 12])
        self.assertEqual(raw.tolist(), [0, 2, 3, 4, 5, 9])
        self.assertEqual(fim_choice(torch.tensor([2]), policy).reason, 'short')
        self.assertEqual(fim_choice(torch.tensor([0, 9]), policy).reason, 'short')
        self.assertEqual(fim_choice(torch.tensor([2, 9, 3]), policy).reason, 'protected')
        with self.assertRaises(ValueError):
            fim_permutation(torch.tensor([2, 9, 3]), policy, a=0, b=1)
        for a, b in ((-1, 2), (3, 2), (0, 5), (True, 2)):
            with self.assertRaises(ValueError):
                fim_permutation(raw, policy, a=a, b=b)

    def test_packed_rows_labels_roles_and_tail_match_literal_oracle(self):
        loader = build_batches(source(), model_spec(), data_spec())
        with patch('slowrun.data.fim.fim_choice', side_effect=injected_choice):
            batches = list(loader.batches())
        xs = [[0, 10, 2, 11, 4, 12, 3, 9], [10, 11, 6, 12, 5, 14, 14, 14]]
        ys = [[-1, 2, -1, 4, -1, 3, 9, -1], [-1, 6, -1, 5, -1, -1, -1, -1]]
        ids = [[0] * 8, [1, 1, 1, 1, 1, -1, -1, -1]]
        for batch, x, y, doc in zip(batches, xs, ys, ids):
            self.assertEqual(batch['tokens'].tolist(), [x])
            self.assertEqual(batch['targets'].tolist(), [y])
            self.assertEqual(batch['document_ids'].tolist(), [doc])
            self.assertEqual(batch['positions'].tolist(), list(range(8)))
        totals = loader.accounting()['totals']

        self.assertEqual(
            totals,
            dict(
                yielded_batches=2,
                input_presentations=16,
                natural_input_presentations=7,
                control_input_presentations=6,
                padding_input_presentations=3,
                natural_targets=6,
                control_target_slots_ignored=5,
                padding_target_slots_ignored=5,
                psm_fragments_yielded=2,
                spm_fragments_yielded=0,
                forward_fragments_yielded=0
            )
        )
        cache = dict(
            tokens=torch.tensor([0, 2, 3, 4, 9, 5, 6, 7]), doc_starts=torch.tensor([0, 5, 7])
        )
        trimmed = build_batches(cache, model_spec(), replace(data_spec(), batch_size=2))
        with patch('slowrun.data.fim.fim_choice', side_effect=injected_choice):
            one = list(trimmed.batches())
        self.assertEqual(one[0]['tokens'].tolist(), xs)
        record = trimmed.accounting()['epochs'][0]
        self.assertEqual(record['original_tokens_retained'], 7)
        self.assertEqual(record['original_tokens_dropped_tail'], 1)
        self.assertEqual(record['controls_dropped_tail'], 1)
        # Every row fits its complete fragment; neither doc is split across rows.
        self.assertTrue(
            all(len(set(b['document_ids'][b['document_ids'] >= 0].tolist())) == 1 for b in batches)
        )

    def test_zero_off_and_enabled_evaluation_are_exact_legacy_paths(self):
        cache = dict(tokens=torch.arange(150) % 8, doc_starts=torch.tensor([0, 30, 90]))
        for attention in (False, True):
            baseline = DataSpec(batch_size=1, document_attention=attention)
            zero = replace(baseline, fim=data_spec(0, 0).fim)
            for training in (False, True):
                left = build_batches(cache, model_spec(), baseline, training=training)
                right = build_batches(cache, model_spec(), zero, training=training)
                for epoch in (1, 2):
                    before = torch.get_rng_state().clone()
                    a, b = list(left.batches(epoch)), list(right.batches(epoch))
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    self.assertEqual(len(a), len(b))
                    for x, y in zip(a, b):
                        if isinstance(x, dict):
                            self.assertTrue(all(torch.equal(x[k], y[k]) for k in x))
                        else:
                            self.assertTrue(all(torch.equal(xx, yy) for xx, yy in zip(x, y)))
        original = list(
            build_batches(cache, model_spec(), replace(data_spec(), fim=None),
                          training=False).batches()
        )
        enabled = list(build_batches(cache, model_spec(), data_spec(), training=False).batches())

        self.assertEqual(len(original), len(enabled))
        self.assertTrue(all(torch.equal(x[k], y[k]) for x, y in zip(original, enabled) for k in x))
        with patch('slowrun.data.fim.torch.Generator', side_effect=AssertionError('zero made RNG')):
            self.assertEqual(fim_choice(torch.tensor([2, 3]), data_spec(0, 0).fim).mode, 'forward')

    def test_rng_pivots_and_rank_shards_are_deterministic_and_coherent(self):
        body = torch.tensor([2, 3, 4, 5, 6])
        policy = data_spec(0.25, 0.25).fim
        before = torch.get_rng_state().clone()
        choices = [fim_choice(body, policy, epoch=1, document_id=i) for i in range(256)]

        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(100)
        self.assertEqual(
            choices, [fim_choice(body, policy, epoch=1, document_id=i) for i in range(256)]
        )
        self.assertNotEqual(
            choices, [fim_choice(body, policy, epoch=2, document_id=i) for i in range(256)]
        )
        self.assertEqual({choice.mode for choice in choices}, {'forward', 'psm', 'spm'})
        for choice in choices:
            if choice.mode != 'forward':
                self.assertTrue(0 <= choice.a < choice.b < 5)
        cache = dict(tokens=body.repeat(32), doc_starts=torch.arange(0, 160, 5))
        settings = replace(data_spec(0.25, 0.25), document_shuffle=True)
        full = build_batches(cache, model_spec(), replace(settings, batch_size=2))
        shards = [
            build_batches(cache, model_spec(), settings, rank=i, world_size=2) for i in range(2)
        ]
        for epoch in (1, 2):
            global_batches, a, b = list(full.batches(epoch)
                                        ), list(shards[0].batches(epoch)
                                                ), list(shards[1].batches(epoch))
            for expected, left, right in zip(global_batches, a, b):
                for key in ('tokens', 'targets', 'document_ids'):
                    self.assertTrue(torch.equal(expected[key], torch.cat((left[key], right[key]))))
            self.assertEqual(
                len({s.accounting()['epochs'][-1]['choice_sha256']
                     for s in [full, *shards]}), 1
            )
        for key, value in full.accounting()['totals'].items():
            self.assertEqual(
                value, shards[0].accounting()['totals'][key]
                if key == 'yielded_batches' else sum(s.accounting()['totals'][key] for s in shards)
            )

    def test_ce_document_mtp_match_independent_scalar_losses_and_gradients(self):

        class Fixed:

            def __init__(self, logits):
                self.logits = logits

            def __call__(self, *args, **kwargs):
                return self.logits

            def forward_features(self, *args, **kwargs):
                return self.logits

            def head(self, features, **kwargs):
                return features

        for settings in (data_spec(), data_spec(0, 1), data_spec(0.25, 0.25)):
            for batch in build_batches(source(), model_spec(), settings).batches():
                labels, ids = batch['targets'], batch['document_ids']
                for weights in ((1.0, ), (1.0, 0.5, 0.25)):
                    logits = torch.randn(1, 8, 20, dtype=torch.float64, requires_grad=True)
                    reference = logits.detach().clone().requires_grad_()
                    objective = CrossEntropy(
                    ) if len(weights) == 1 else SharedHeadMTP(weights, alignment='document')
                    actual = objective(Fixed(logits), batch['tokens'], labels, document_ids=ids)
                    terms = []
                    for col in range(8):
                        if labels[0, col] < 0:
                            continue
                        value = reference[0, col].sum() * 0
                        for offset, weight in enumerate(weights):
                            target = col + offset
                            if target >= 8 or labels[0, target] < 0:
                                continue
                            if (
                                len(weights) > 1
                                and (ids[0, col] < 0 or ids[0, col] != ids[0, target])
                            ):
                                continue
                            value = value - weight * F.log_softmax(reference[0, col],
                                                                   dim=-1)[labels[0, target]]
                        terms.append(value)
                    expected = torch.stack(terms).mean()
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
                    actual.backward()
                    expected.backward()
                    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-10, atol=1e-12)

    def test_invalid_specs_caches_contexts_and_training_combinations_fail(self):
        invalid = [dict(psm_rate=p) for p in (-1, 1.1, float('nan'), float('inf'), True, '0.5')]
        invalid += [
            dict(psm_rate=0.8, spm_rate=0.8),
            dict(prefix_id=20),
            dict(prefix_id=True),
            dict(suffix_id=10),
            dict(padding_id=-1),
            dict(protected_ids=(0, 0)),
            dict(seed=True)
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_batches(
                    source(), model_spec(),
                    replace(data_spec(), fim=replace(data_spec().fim, **kwargs))
                )
        for settings in (
            replace(data_spec(), document_attention=False), replace(data_spec(), format='chunks'),
            replace(data_spec(), fim=0.1), replace(data_spec(), r2l=R2LSpec(15, 16, 17))
        ):
            with self.assertRaises(ValueError):
                build_batches(source(), model_spec(), settings)
        with self.assertRaises(ValueError):
            build_batches(source(), replace(model_spec(), context_length=4), data_spec())
        for cache in (
            dict(tokens=torch.tensor([10, 2]), doc_starts=torch.tensor([0])),
            dict(tokens=torch.tensor([], dtype=torch.int64), doc_starts=torch.tensor([0])),
            dict(tokens=torch.tensor([2, 3]), doc_starts=torch.tensor([0, 0])),
            dict(tokens=torch.tensor([2, 20]), doc_starts=torch.tensor([0]))
        ):
            with self.assertRaises(ValueError):
                build_batches(cache, model_spec(), data_spec())
        for objective in (
            ObjectiveSpec(kind='mtp'),
            ObjectiveSpec(kind='mtp', alignment='document', backend='fp8')
        ):
            trainer = Trainer(build_gpt(model_spec()), replace(TrainingSpec(), objective=objective))
            with patch.object(trainer, 'step', side_effect=AssertionError('trained')
                              ), self.assertRaises(ValueError):
                trainer.fit(build_batches(source(), model_spec(), data_spec()))
        trainer = Trainer(
            build_gpt(model_spec()), replace(TrainingSpec(), corruption=CorruptionSpec(20, ()))
        )
        with self.assertRaises(ValueError):
            trainer.fit(build_batches(source(), model_spec(), data_spec()))

    def test_codec_checkpoints_and_four_standalone_protocols_round_trip(self):
        settings = data_spec(0.25, 0.25)
        self.assertEqual(DataSpec(**json.loads(json.dumps(asdict(settings)))), settings)
        legacy = asdict(DataSpec())
        del legacy['fim']
        del legacy['r2l']
        self.assertIsNone(DataSpec(**legacy).fim)
        for name in recipes.list_recipes():
            self.assertIsNone(recipes.get(name).data_spec().fim)
        model = build_gpt(model_spec()).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_model(path, model, metadata=dict(data=asdict(settings)))
            restored = load_model(path).eval()
            self.assertEqual(restored.spec.vocab_size, 20)
            tokens = torch.tensor([[10, 2, 11, 4, 12, 3]])
            self.assertTrue(torch.equal(model(tokens), restored(tokens)))
            self.assertEqual(
                torch.load(path, weights_only=True)['metadata']['data']['fim']['middle_id'], 12
            )
            from examples.fim_study import freeze_matrix
            output = Path(directory) / 'matrix'
            protocols, _, bytes_, manifest = freeze_matrix(
                output,
                Path(__file__).resolve().parents[1]
            )
            envelope = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(content_hash(manifest), envelope['manifest_sha256'])
            self.assertEqual(set(protocols), {'off', 'psm', 'spm', 'fim50'})
            self.assertEqual(bytes_.tolist(), [1] * 256 + [0] * 5)
            for entry in manifest['entries']:
                protocol = StudyProtocol.load(output / entry['protocol_file'])
                self.assertEqual(protocol.sha256, entry['protocol_sha256'])
                self.assertFalse((output / entry['name'] / 'run').exists())
                p = protocol.to_dict()
                self.assertEqual(p['training']['objective']['kind'], 'ce')
                self.assertIsNone(p['data']['r2l'])
                self.assertIsNone(p['training']['corruption'])
            payload = protocols['fim50'].to_dict()
            payload['training']['objective']['backend'] = 'fp8'
            with self.assertRaises(ValueError):
                StudyProtocol.from_dict(payload)

    def test_early_stop_ledger_counts_yielded_data_and_real_training_runs(self):
        cache = dict(
            tokens=torch.tensor([2, 3, 4, 5, 6] * 4), doc_starts=torch.tensor([0, 5, 10, 15])
        )
        loader = build_batches(cache, model_spec(), data_spec(0.25, 0.25))
        trainer = Trainer(build_gpt(model_spec()), TrainingSpec(epochs=1, accumulation_steps=2))
        result = trainer.fit(loader, max_steps=1)
        totals = loader.accounting()['totals']

        self.assertEqual(result.steps, 1)
        self.assertEqual(totals['yielded_batches'], 2)
        self.assertEqual(totals['input_presentations'], 16)
        self.assertEqual(totals['natural_targets'], result.tokens)
        self.assertEqual(
            totals['natural_input_presentations'] + totals['control_input_presentations']
            + totals['padding_input_presentations'], totals['input_presentations']
        )


if __name__ == '__main__':
    unittest.main()
