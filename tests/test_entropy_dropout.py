"""Independent entropy/alignment, mean-gradient, cache and matched-control checks."""

import copy
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt
from slowrun.data.io import sha256_file
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import (
    EntropyDropoutSpec, EntropyInputDropout, TeacherArtifact, FrozenTeacher, Trainer, TrainingSpec,
    build_entropy_cache, categorical_entropy
)
from slowrun.training.entropy_dropout import replace_with_mean
from slowrun.training.teacher import tensor_hash
from test_distillation import fixture, student_spec


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


class EntropyDropoutTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.tmp.name)
        cls.protocol, cls.datasets, cls.counts = fixture(cls.root)
        cls.protocol.freeze(cls.directory / 'protocol.json')
        run_study(
            cls.directory / 'protocol.json',
            cls.datasets,
            cls.counts,
            cls.directory / 'scorer',
            repository=cls.root
        )
        cls.scorer = TeacherArtifact.from_study(
            cls.directory / 'protocol.json', cls.directory / 'scorer'
        )
        cls.data = DataSpec(**cls.protocol.to_dict()['data'])
        cls.cache = build_entropy_cache(
            cls.scorer, cls.datasets['train'], cls.data, cls.counts, cls.directory / 'cache'
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def spec(self, **kwargs):
        return replace(EntropyDropoutSpec(cache=self.cache), **kwargs)

    def batch(self):
        return next(
            self.datasets['train'].batches(
                student_spec(), self.data, training=True, include_source_indices=True
            ).batches()
        )

    def test_entropy_hand_distributions_padding_and_probability_not_gold_ce(self):
        logits = torch.tensor(
            [
                [
                    [0., 0., 0., float('nan')],
                    [math.log(0.5), math.log(0.25),
                     math.log(0.25), float('inf')]
                ]
            ]
        )
        actual = categorical_entropy(logits, 3)
        expected = torch.tensor([[math.log(3), -sum(p * math.log(p) for p in (0.5, 0.25, 0.25))]])

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(float(actual[0, 0]), float(actual[0, 1]))
        self.assertNotAlmostEqual(float(actual[0, 1]), -math.log(0.5))
        with self.assertRaises(ValueError):
            categorical_entropy(logits, 4)

    def test_cache_prefix_reference_first_tokens_and_frozen_scorer_rng(self):
        payload, m, _ = self.cache.verify()
        tokens = payload['tokens']
        starts = payload['doc_starts'].tolist()
        boundaries = starts + [tokens.numel()]

        self.assertTrue(torch.equal(payload['entropy'][starts], torch.full((len(starts), ), -1.)))
        rng = torch.get_rng_state().clone()
        provider = FrozenTeacher(
            self.scorer,
            student_spec(),
            tokenizer_sha256=self.scorer.tokenizer_sha256,
            training_cache_sha256=self.scorer.training_cache_sha256
        )
        fingerprint = provider.fingerprint()
        for left, right in zip(boundaries, boundaries[1:]):
            for position in range(left + 1, right):
                start = left + ((position - left - 1) // 4) * 4
                logits = provider.logits(tokens[start:position].long().unsqueeze(0))[:, -1]
                expected = categorical_entropy(logits, 32).squeeze()
                torch.testing.assert_close(
                    payload['entropy'][position], expected, rtol=1e-5, atol=1e-6
                )
        self.assertEqual(m['scored_source_positions'], 12)
        self.assertEqual(provider.fingerprint(), fingerprint)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(m['scorer_state']['state_unchanged'])

    def test_source_indices_follow_document_row_shuffles_without_default_changes(self):
        data = replace(self.data, document_shuffle=True)
        plain = self.datasets['train'].batches(student_spec(), data, training=True)
        source = self.datasets['train'].batches(
            student_spec(), data, training=True, include_source_indices=True
        )
        tokens = self.datasets['train'].payload['tokens']
        for epoch in range(1, 4):
            for a, b in zip(plain.batches(epoch), source.batches(epoch)):
                self.assertNotIn('source_indices', a)
                for key, value in a.items():
                    self.assertTrue(torch.equal(value, b[key]))
                self.assertTrue(torch.equal(tokens[b['source_indices']], b['tokens']))

    def test_cache_source_context_packing_scorer_and_file_mismatches_fail(self):
        raw = self.protocol.to_dict()
        for mutate in ('packing', 'context', 'tokenizer', 'split', 'bytes'):
            changed = copy.deepcopy(raw)
            if mutate == 'packing':
                changed['data']['batch_size'] = 2
            elif mutate == 'context':
                changed['model']['context_length'] = 8
            elif mutate == 'tokenizer':
                changed['splits']['train']['tokenizer_sha256'] = '0' * 64
            elif mutate == 'split':
                changed['splits']['train']['start_token'] += 1
            else:
                changed['byte_counts']['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'student source'):
                self.cache.verify(changed)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.pt'
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'cache or manifest'):
                replace(self.cache, cache_path=str(path)).verify()
            m = json.loads(Path(self.cache.manifest_path).read_text())
            m['scorer']['checkpoint_sha256'] = '0' * 64
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'file changed'):
                replace(self.cache, manifest_path=str(path),
                        manifest_sha256=sha256_file(path)).verify()
            with self.assertRaisesRegex(ValueError, 'exact scorer training'):
                build_entropy_cache(
                    self.scorer, self.datasets['report'], self.data, self.counts,
                    Path(tmp) / 'wrong'
                )

    def test_fixed_mask_only_replaces_selected_embeddings_and_gradients_match_reference(self):
        model = build_gpt(replace(student_spec(), pad_vocab_to=64))
        reference = copy.deepcopy(model)
        tokens = torch.tensor([[1, 2, 3, 4]])
        mask = torch.tensor([[False, True, False, True]])
        mean = model.embedding.weight[:32].detach().mean(0)
        initial = tokens.clone()
        actual = replace_with_mean(model, tokens, mask, mean)
        expected = torch.stack(
            [
                mean if bool(mask[0, i]) else reference.embedding.weight[token]
                for i, token in enumerate(tokens[0])
            ]
        ).unsqueeze(0)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(
            model.embedding.weight.grad, reference.embedding.weight.grad, rtol=0, atol=0
        )
        self.assertEqual(float(model.embedding.weight.grad[[2, 4]].abs().sum()), 0)
        self.assertTrue(torch.equal(tokens, initial))
        self.assertFalse(mean.requires_grad)
        with torch.no_grad():
            model.embedding.weight[32:].fill_(1000)
        policy = EntropyInputDropout(self.spec(), model)
        torch.testing.assert_close(
            policy.mean, model.embedding.weight[:32].detach().mean(0), rtol=0, atol=0
        )

    def test_target_gate_eligibility_and_exact_random_counts_are_deterministic(self):
        model = build_gpt(student_spec())
        targeted = EntropyInputDropout(self.spec(), model)
        random = EntropyInputDropout(self.spec(mode='random'), model)
        batch = self.batch()
        saved = copy.deepcopy(batch)
        rng = torch.get_rng_state().clone()
        total = 0
        for step in range(8):
            for stream in range(2):
                a, x = targeted.mask(batch, step=step, total_steps=8, stream=stream)
                b, y = random.mask(batch, step=step, total_steps=8, stream=stream)
                self.assertEqual(x['per_row_counts'], y['per_row_counts'])
                self.assertEqual(x['rate'], y['rate'])
                self.assertEqual(
                    x['mask_sha256'],
                    targeted.mask(batch, step=step, total_steps=8, stream=stream)[1]['mask_sha256']
                )
                ids = batch['source_indices']
                scores = targeted.cache['entropy'][ids]
                self.assertFalse(bool((a & ((scores < 0) | (scores > targeted.threshold))).any()))
                self.assertFalse(bool((b & (scores < 0)).any()))
                total += int(a.sum())

        self.assertGreater(total, 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key in saved:
            self.assertTrue(torch.equal(saved[key], batch[key]))
        altered = dict(
            batch,
            targets=torch.full_like(batch['targets'], -1),
            loss_mask=torch.zeros_like(batch['tokens'], dtype=torch.bool)
        )
        self.assertTrue(
            torch.equal(
                targeted.mask(batch, step=7, total_steps=8)[0],
                targeted.mask(altered, step=7, total_steps=8)[0]
            )
        )

    def test_alignment_errors_protected_positions_and_quantile_ties(self):
        model = build_gpt(student_spec())
        batch = self.batch()
        for key in ('tokens', 'document_ids', 'source_indices'):
            changed = copy.deepcopy(batch)
            changed[key][0, 1] += 1
            with self.assertRaises(ValueError):
                EntropyInputDropout(self.spec(), model).mask(changed, step=3, total_steps=4)
        policy = EntropyInputDropout(self.spec(protected_ids=(2, )), model)
        mask, _ = policy.mask(batch, step=3, total_steps=4)

        self.assertFalse(bool(mask[batch['tokens'] == 2].any()))
        # Equal cached scores include all ties under <=; make no exact half-size claim.
        policy.cache['entropy'].fill_(1)
        policy.cache['entropy'][policy.cache['doc_starts'].long()] = -1
        policy.threshold = 1
        _, stats = policy.mask(batch, step=3, total_steps=4)
        self.assertEqual(stats['gated_positions'], stats['eligible_positions'])

    def test_zero_strength_full_trainer_loss_grad_updates_and_dropout_rng_equal_baseline(self):
        torch.manual_seed(17)
        a = build_gpt(student_spec(dropout=0.2))
        b = copy.deepcopy(a)
        plain = Trainer(a, TrainingSpec(), optimizer=torch.optim.SGD(a.parameters(), lr=0.01))
        with patch.object(
            type(self.cache), 'verify', side_effect=AssertionError('Zero loaded cache')
        ):
            zero = Trainer(
                b,
                TrainingSpec(entropy_dropout=EntropyDropoutSpec(max_rate=0)),
                optimizer=torch.optim.SGD(b.parameters(), lr=0.01)
            )
        batch = {k: v for k, v in self.batch().items() if k != 'source_indices'}
        rng = torch.get_rng_state().clone()
        x = plain.step([batch], total_steps=4)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        with patch('torch.rand', side_effect=AssertionError('Zero drew RNG')), patch.object(
            b, 'forward_from_embeddings', side_effect=AssertionError('Zero embedded')
        ):
            y = zero.step([batch], total_steps=4)

        self.assertEqual(x['loss'], y['loss'])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertIsNone(zero.entropy_dropout.mean)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_schedule_boundaries_original_early_stop_horizon_and_config_rejections(self):
        spec = self.spec()
        self.assertEqual(spec.upper(2, 5), 0.25)
        self.assertAlmostEqual(spec.upper(0, 5), 0.5 / (1 + math.exp(6)), places=12)
        self.assertAlmostEqual(spec.upper(4, 5), 0.5 / (1 + math.exp(-6)), places=12)
        for change in (
            dict(max_rate=-1), dict(fraction=2), dict(midpoint=float('nan')), dict(sharpness=0),
            dict(seed=True), dict(protected_ids=(32, ))
        ):
            with self.assertRaises(ValueError):
                replace(spec, **change).validate(vocab_size=32)
        with self.assertRaises(ValueError):
            EntropyDropoutSpec().validate()
        with self.assertRaises(ValueError):
            spec.upper(5, 5)
        model = build_gpt(student_spec())
        trainer = Trainer(model, TrainingSpec(epochs=2, entropy_dropout=spec))
        result = trainer.fit([self.batch()] * 2, max_steps=2)
        self.assertEqual(
            result.history[-1]['entropy_dropout']['calls'][0]['upper'], spec.upper(1, 4)
        )
        with self.assertRaisesRegex(ValueError, 'CPU FP32'):
            Trainer(build_gpt(student_spec()), trainer.training, RuntimeSpec(precision='bf16'))

    def test_static_mean_and_scorer_cache_survive_forward_backward_errors_and_clean_evaluation(
        self
    ):
        from slowrun.evaluation import evaluate_model
        model = build_gpt(student_spec())
        trainer = Trainer(model, TrainingSpec(entropy_dropout=self.spec()))
        policy = trainer.entropy_dropout
        mean = tensor_hash(policy.mean)
        scorer_hash = sha256_file(self.scorer.checkpoint_path)
        batch = self.batch()
        forced = torch.ones_like(batch['tokens'], dtype=torch.bool)
        for phase in ('forward', 'backward'):
            with patch.object(
                policy,
                'mask',
                return_value=(
                    forced,
                    dict(
                        eligible_positions=4,
                        gated_positions=4,
                        selected_positions=4,
                        preparation_seconds=0.0
                    )
                )
            ):
                if phase == 'forward':
                    with patch.object(
                        model,
                        'forward_from_embeddings',
                        side_effect=RuntimeError('dropout forward')
                    ):
                        with self.assertRaisesRegex(RuntimeError, 'dropout forward'):
                            trainer.step([batch], total_steps=4)
                else:

                    def fail(gradient):
                        raise RuntimeError('dropout backward')

                    handle = model.head.weight.register_hook(fail)
                    try:
                        with self.assertRaisesRegex(RuntimeError, 'dropout backward'):
                            trainer.step([batch], total_steps=4)
                    finally:
                        handle.remove()
        clean = {k: v for k, v in batch.items() if k != 'source_indices'}
        with patch.object(
            model, 'forward_from_embeddings', side_effect=AssertionError('Clean eval masked')
        ):
            evaluate_model(model, [clean], self.counts)

        self.assertEqual(tensor_hash(policy.mean), mean)
        self.assertEqual(sha256_file(self.scorer.checkpoint_path), scorer_hash)

    def test_codec_recorded_study_work_costs_and_checkpoint_metadata(self):
        config = TrainingSpec(epochs=2, accumulation_steps=2, entropy_dropout=self.spec())
        self.assertEqual(training_from_dict(asdict(config)), config)
        legacy = asdict(config)
        legacy.pop('entropy_dropout')
        self.assertIsNone(training_from_dict(legacy).entropy_dropout)
        raw = self.protocol.to_dict()
        raw['model'] = student_spec().to_dict()
        raw['training'] = asdict(config)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = StudyProtocol.from_dict(raw).freeze(folder / 'protocol.json')
            r = run_study(path, self.datasets, self.counts, folder / 'run', repository=self.root)
            self.assertEqual(r['status'], 'complete')
            self.assertEqual(r['applied_updates'], 4)
            self.assertEqual(
                r['external_work']['entropy_scoring_seconds'], self.cache.generation_seconds
            )
            self.assertGreater(r['external_work']['scorer_training_seconds'], 0)
            saved = torch.load(folder / 'run/live.pt', weights_only=True)
            self.assertEqual(
                saved['metadata']['training']['entropy_dropout']['cache']['cache_sha256'],
                self.cache.cache_sha256
            )
            self.assertEqual(r['objective_calls'], 6)

    def test_example_freezes_four_full_json_templates_without_training_and_rejects_tampering(self):
        definition = importlib.util.spec_from_file_location(
            'entropy_example', self.root / 'examples/entropy_dropout_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'plan'
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, scorer, data, counts = example.freeze_workflow(folder, self.root)
            self.assertEqual(json.loads((folder / 'plan.json').read_text())['plan'], plan)
            self.assertEqual(set(plan['templates']), set(example.CELLS))
            self.assertFalse(plan['training_launched'])
            self.assertIsNone(plan['templates']['targeted']['training']['entropy_dropout']['cache'])
            changed = json.loads((folder / 'plan.json').read_text())
            changed['plan']['order'].reverse()
            (folder / 'plan.json').write_text(json.dumps(changed))
            with patch.object(
                example, 'run_study', side_effect=AssertionError('Tampered plan trained')
            ) as run:
                with self.assertRaisesRegex(ValueError, 'plan or source changed'):
                    example.execute(folder, self.root, plan, scorer, data, counts)
                run.assert_not_called()
            self.assertEqual(json.loads((folder / 'result.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
