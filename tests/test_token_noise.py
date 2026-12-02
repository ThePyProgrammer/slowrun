"""Embedding parity, sparse-noise references, controls and causal teacher safety."""

import copy
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from slowrun import build_gpt, specs as S
from slowrun.evaluation import evaluate_model
from slowrun.experiment import RuntimeSpec
from slowrun.studies import StudyProtocol, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import (
    DistillationSpec, DistillationObjective, FrozenTeacher, ObjectiveSpec, TeacherArtifact,
    TokenNoiseSpec, Trainer, TrainingSpec
)
from slowrun.training.token_noise import noise_seed, sample_token_noise, project_token_noise
from test_distillation import fixture, student_spec


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


class TokenNoiseTests(unittest.TestCase):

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
            cls.directory / 'teacher',
            repository=cls.root
        )
        cls.artifact = TeacherArtifact.from_study(
            cls.directory / 'protocol.json', cls.directory / 'teacher'
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, noise=None, **kwargs):
        return replace(
            DistillationSpec(
                alpha=0.5,
                temperature=2,
                teacher=self.artifact,
                tokenizer_sha256=self.artifact.tokenizer_sha256,
                training_cache_sha256=self.artifact.training_cache_sha256,
                perturbation=noise
            ), **kwargs
        )

    def teacher(self):
        return FrozenTeacher(
            self.artifact,
            student_spec(),
            tokenizer_sha256=self.artifact.tokenizer_sha256,
            training_cache_sha256=self.artifact.training_cache_sha256
        )

    def batch(self):
        return dict(
            tokens=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
            targets=torch.tensor([[2, 3, -1, 5], [6, 7, 8, 9]]),
            document_ids=torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
            positions=torch.arange(4),
            loss_mask=torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.bool)
        )

    def test_embedding_outputs_all_parameter_gradients_anchors_recurrence_and_external_gradients(
        self
    ):
        batch = self.batch()
        for topology in (
            S.Sequential(), S.UNet(), S.Recurrent(body=S.UNet(), passes=2, backprop_passes=1)
        ):
            torch.manual_seed(11)
            spec = student_spec(topology=topology)
            spec = replace(
                spec, block=replace(spec.block, residual=S.EmbeddingMix()), tie_embeddings=True
            )
            first = build_gpt(spec)
            second = copy.deepcopy(first)
            kwargs = dict(
                positions=torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]]),
                document_ids=torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
            )
            integer = first(batch['tokens'], **kwargs)
            integer.square().mean().backward()
            embeddings = second.embedding(batch['tokens'])
            embeddings.retain_grad()
            with patch.object(
                second.input_norm, 'forward', wraps=second.input_norm.forward
            ) as norm:
                external = second.forward_from_embeddings(embeddings, **kwargs)
            self.assertEqual(norm.call_count, 1)
            torch.testing.assert_close(integer, external, rtol=1e-5, atol=1e-6)
            external.square().mean().backward()
            self.assertGreater(float(embeddings.grad.abs().sum()), 0)
            for (name, p), (other, q) in zip(first.named_parameters(), second.named_parameters()):
                self.assertEqual(name, other)
                if p.grad is None:
                    self.assertIsNone(q.grad)
                else:
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6, msg=name)

    def test_embedding_input_validation_and_features_readout_softcap(self):
        model = build_gpt(student_spec())
        embeddings = model.embedding(self.batch()['tokens'])
        for value in (
            embeddings[:, 0], embeddings[..., :-1], embeddings.long(), embeddings.double(),
            embeddings[:, :0]
        ):
            with self.assertRaises(ValueError):
                model.forward_from_embeddings(value)
        for kwargs in (
            dict(positions=torch.zeros(3, dtype=torch.long)), dict(document_ids=torch.zeros(2, 4)),
            dict(positions=torch.zeros(4))
        ):
            with self.assertRaises(ValueError):
                model.forward_from_embeddings(embeddings, **kwargs)

        torch.testing.assert_close(
            model.forward_from_embeddings(embeddings),
            model.head(model.forward_features_from_embeddings(embeddings)),
            rtol=0,
            atol=0
        )

    def test_sparse_projection_matches_direct_sum_and_embedding_row_gradients(self):
        model = build_gpt(replace(student_spec(), vocab_size=31))
        reference = copy.deepcopy(model)
        tokens = torch.tensor([[0, 1, 2, 3]])
        docs = torch.tensor([[0, 0, 0, -1]])
        spec = TokenNoiseSpec(until_update=2, protected_ids=(0, 30))
        draw = sample_token_noise(
            spec, tokens, vocab_size=31, side='student', step=0, document_ids=docs
        )

        self.assertTrue(torch.all((draw.ids != 0) & (draw.ids != 30) & (draw.ids < 31)))
        actual, stats = project_token_noise(model, tokens, draw)
        expected = []
        for t in range(4):
            value = reference.embedding.weight[tokens[0, t]]
            if bool(draw.eligible[0, t]):
                value = value + sum(
                    draw.coefficients[0, t, j] * reference.embedding.weight[draw.ids[0, t, j]]
                    for j in range(spec.k)
                )
            expected.append(value)
        expected = torch.stack(expected).unsqueeze(0)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(
            model.embedding.weight.grad, reference.embedding.weight.grad, rtol=1e-5, atol=1e-6
        )
        self.assertEqual(stats['extra_embedding_lookups'], 16)
        self.assertEqual(stats['eligible_positions'], 2)
        self.assertEqual(stats['location'], 'before_input_norm')
        torch.testing.assert_close(
            actual[:, [0, 3]], model.embedding(tokens)[:, [0, 3]], rtol=0, atol=0
        )
        teacher = self.teacher()
        larger, metadata = project_token_noise(teacher.model, tokens, draw)
        self.assertEqual(larger.shape[-1], 24)
        self.assertEqual(actual.shape[-1], 16)
        self.assertEqual(stats['coefficients_sha256'], metadata['coefficients_sha256'])

    def test_side_streams_determinism_no_global_rng_and_content_independence(self):
        tokens = self.batch()['tokens']
        noise = TokenNoiseSpec(until_update=2)
        rng = torch.get_rng_state().clone()
        sample = lambda cfg, side, x=tokens: sample_token_noise(
            cfg, x, vocab_size=32, side=side, step=1, rank=2, stream=3
        )
        teacher = sample(noise, 'teacher')
        student = sample(noise, 'student')
        for side, draw in (('teacher', teacher), ('student', student)):
            for config in (noise, replace(noise, mode=side)):
                repeated = sample(config, side)
                self.assertTrue(torch.equal(draw.ids, repeated.ids))
                self.assertTrue(torch.equal(draw.coefficients, repeated.coefficients))
            changed = tokens.clone()
            changed[:, -1] = 31
            self.assertTrue(torch.equal(draw.ids, sample(noise, side, changed).ids))

        self.assertFalse(torch.equal(teacher.ids, student.ids))
        self.assertFalse(torch.equal(teacher.coefficients, student.coefficients))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertNotEqual(
            noise_seed(1, 0, 0, 0, 'student', 'ids'), noise_seed(1, 0, 0, 1, 'student', 'ids')
        )

    def test_zero_disabled_late_and_no_eligible_bypass_all_draws(self):
        tokens = self.batch()['tokens']
        base = TokenNoiseSpec(until_update=2)
        cases = [
            (replace(base, sigma=0), 0, None), (replace(base, mode='none'), 0, None),
            (base, 2, None), (replace(base, mode='teacher'), 0, None),
            (base, 0, torch.full_like(tokens, -1)),
            (replace(base, protected_ids=tuple(range(1, 9))), 0, None)
        ]
        with patch('torch.randint', side_effect=AssertionError('Unexpected ID draw')
                   ), patch('torch.randn', side_effect=AssertionError('Unexpected Gaussian draw')):
            for config, step, docs in cases:
                self.assertIsNone(
                    sample_token_noise(
                        config, tokens, vocab_size=32, side='student', step=step, document_ids=docs
                    )
                )

    def test_zero_noise_full_trainer_loss_grad_update_and_dropout_rng_match_clean(self):
        torch.manual_seed(91)
        a = build_gpt(student_spec(dropout=0.2))
        b = copy.deepcopy(a)
        clean = Trainer(
            a,
            TrainingSpec(objective=ObjectiveSpec(distillation=self.config())),
            optimizer=torch.optim.SGD(a.parameters(), lr=0.01)
        )
        zero = Trainer(
            b,
            TrainingSpec(
                objective=ObjectiveSpec(
                    distillation=self.config(TokenNoiseSpec(sigma=0, until_update=2))
                )
            ),
            optimizer=torch.optim.SGD(b.parameters(), lr=0.01)
        )
        rng = torch.get_rng_state().clone()
        x = clean.step([self.batch()], total_steps=4)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(rng)
        with patch.object(
            b, 'forward_from_embeddings', side_effect=AssertionError('Zero used embedding input')
        ), patch('torch.randn', side_effect=AssertionError('Zero drew noise')
                 ), patch('torch.randint', side_effect=AssertionError('Zero drew IDs')):
            y = zero.step([self.batch()], total_steps=4)

        self.assertEqual(x['loss'], y['loss'])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        self.assertEqual(zero.teacher.stats['completed_calls'], 1)
        self.assertEqual(y['distillation']['perturbation']['extra_embedding_lookups'], 0)

    def test_independent_side_controls_and_transition_use_exact_sides(self):
        batch = self.batch()
        hashes = {}
        for mode in ('teacher', 'student', 'both'):
            torch.manual_seed(42)
            model = build_gpt(student_spec())
            teacher = self.teacher()
            fingerprint = teacher.fingerprint()
            spec = self.config(TokenNoiseSpec(mode=mode, until_update=2))
            trainer = Trainer(
                model, TrainingSpec(objective=ObjectiveSpec(distillation=spec)), teacher=teacher
            )
            with patch.object(
                model, 'forward_from_embeddings', wraps=model.forward_from_embeddings
            ) as student_path, patch.object(
                teacher.model,
                'forward_from_embeddings',
                wraps=teacher.model.forward_from_embeddings
            ) as teacher_path:
                row = trainer.step([batch], step=1, total_steps=4)
                self.assertEqual(student_path.call_count, int(mode in ('student', 'both')))
                self.assertEqual(teacher_path.call_count, int(mode in ('teacher', 'both')))
            metrics = row['distillation']['calls'][0]['perturbation']
            hashes[mode] = metrics
            for side in ('teacher', 'student'):
                self.assertEqual(metrics[side] is not None, mode in (side, 'both'))
            self.assertEqual(row['distillation']['perturbation']['stage'], 'early')
            self.assertEqual(teacher.fingerprint(), fingerprint)
            with patch(
                'slowrun.training.token_noise.torch.randn',
                side_effect=AssertionError('Late noise')
            ):
                late = trainer.step([batch], step=2, total_steps=4)
            self.assertEqual(late['distillation']['perturbation']['stage'], 'clean')
            self.assertEqual(late['distillation']['perturbation']['extra_embedding_lookups'], 0)
        for side in ('teacher', 'student'):
            for key in ('ids_sha256', 'coefficients_sha256', 'seeds'):
                self.assertEqual(hashes[side][side][key], hashes['both'][side][key])

    def test_future_token_and_document_changes_do_not_change_prefix_or_teacher_targets(self):
        tokens = torch.tensor([[1, 2, 3, 4]])
        alternate = torch.tensor([[1, 2, 31, 7]])
        docs = torch.tensor([[0, 0, 0, 0]])
        other_docs = torch.tensor([[0, 0, 1, -1]])
        noise = TokenNoiseSpec(until_update=2, protected_ids=(31, ))
        teacher = self.teacher()
        initial = teacher.fingerprint()
        model = build_gpt(
            replace(student_spec(), block=replace(student_spec().block, residual=S.EmbeddingMix()))
        ).eval()
        predictions = []
        soft_targets = []
        for x, d in ((tokens, docs), (alternate, other_docs)):
            draw = sample_token_noise(
                noise, x, vocab_size=32, side='student', step=0, document_ids=d
            )
            embeddings, _ = project_token_noise(model, x, draw)
            embeddings.retain_grad()
            logits = model.forward_from_embeddings(embeddings, document_ids=d)
            predictions.append(logits[:, :2])
            logits[:, :2].square().sum().backward()
            self.assertEqual(float(embeddings.grad[:, 2:].abs().sum()), 0)
            draw = sample_token_noise(
                noise, x, vocab_size=32, side='teacher', step=0, document_ids=d
            )
            soft_targets.append(
                (teacher.logits(x, document_ids=d, noise_draw=draw)[:, :2] / 2).softmax(-1)
            )

        torch.testing.assert_close(*predictions, rtol=0, atol=0)
        torch.testing.assert_close(*soft_targets, rtol=0, atol=0)
        self.assertEqual(teacher.fingerprint(), initial)

    def test_noise_error_paths_preserve_teacher_and_clean_eval_never_invokes_it(self):
        noise = TokenNoiseSpec(until_update=2)
        batch = self.batch()
        teacher = self.teacher()
        initial = teacher.fingerprint()
        draw = sample_token_noise(noise, batch['tokens'], vocab_size=32, side='teacher', step=0)
        rng = torch.get_rng_state().clone()

        def failure(*args, **kwargs):
            torch.rand(4)
            raise RuntimeError('noisy teacher error')

        with patch.object(teacher.model, 'forward_from_embeddings', side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, 'noisy teacher error'):
                teacher.logits(batch['tokens'], noise_draw=draw)

        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(teacher.fingerprint(), initial)
        for phase in ('forward', 'backward'):
            model = build_gpt(student_spec())
            trainer = Trainer(
                model,
                TrainingSpec(objective=ObjectiveSpec(distillation=self.config(noise))),
                teacher=teacher
            )
            if phase == 'forward':
                with patch.object(
                    model,
                    'forward_from_embeddings',
                    side_effect=RuntimeError('noisy student error')
                ):
                    with self.assertRaisesRegex(RuntimeError, 'noisy student error'):
                        trainer.step([batch], total_steps=4)
            else:

                def fail(gradient):
                    raise RuntimeError('noisy backward error')

                handle = model.embedding.weight.register_hook(fail)
                try:
                    with self.assertRaisesRegex(RuntimeError, 'noisy backward error'):
                        trainer.step([batch], total_steps=4)
                finally:
                    handle.remove()
            self.assertEqual(teacher.fingerprint(), initial)
            calls = teacher.stats['attempted_calls']
            evaluate_model(model, [batch], self.counts)
            self.assertEqual(teacher.stats['attempted_calls'], calls)

    def test_config_bounds_horizon_early_stop_and_effective_alpha_zero(self):
        base = TokenNoiseSpec(until_update=2)
        for change in (
            dict(mode='shared'), dict(sigma=float('nan')), dict(sigma=-1), dict(k=0), dict(k=True),
            dict(until_update=-1), dict(until_update=True), dict(seed=-1),
            dict(protected_ids=(1, 1)), dict(protected_ids=(32, ))
        ):
            with self.assertRaises(ValueError):
                replace(base, **change).validate(vocab_size=32, total_steps=4)
        with self.assertRaises(ValueError):
            base.validate(total_steps=2)
        with self.assertRaisesRegex(ValueError, 'positive base'):
            self.config(base, alpha=0).validate()
        model = build_gpt(student_spec())
        trainer = Trainer(
            model, TrainingSpec(epochs=2, objective=ObjectiveSpec(distillation=self.config(base)))
        )
        result = trainer.fit([self.batch()] * 2, max_steps=1)

        self.assertEqual(result.history[0]['distillation']['perturbation']['stage'], 'early')
        self.assertEqual(result.steps, 1)
        with self.assertRaisesRegex(ValueError, 'original planned horizon'):
            trainer.step([self.batch()], total_steps=2)
        linear = Trainer(
            build_gpt(student_spec()),
            TrainingSpec(objective=ObjectiveSpec(distillation=self.config(base, anneal='linear')))
        )
        with patch('torch.randn', side_effect=AssertionError('Alpha0 noise')):
            row = linear.step([self.batch()], step=3, total_steps=4)
        self.assertEqual(row['distillation']['teacher_forward_calls'], 0)
        with self.assertRaisesRegex(ValueError, 'CPU FP32'):
            Trainer(build_gpt(student_spec()), trainer.training, RuntimeSpec(precision='bf16'))

    def test_codec_study_checkpoint_metadata_counts_and_original_labels(self):
        config = TrainingSpec(
            epochs=2,
            accumulation_steps=2,
            objective=ObjectiveSpec(distillation=self.config(TokenNoiseSpec(until_update=1)))
        )

        self.assertEqual(training_from_dict(asdict(config)), config)
        legacy = asdict(config)
        legacy['objective']['distillation'].pop('perturbation')
        self.assertIsNone(training_from_dict(legacy).objective.distillation.perturbation)
        raw = self.protocol.to_dict()
        raw['model'] = student_spec().to_dict()
        raw['training'] = asdict(config)
        protocol = StudyProtocol.from_dict(raw)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = protocol.freeze(directory / 'protocol.json')
            result = run_study(
                path, self.datasets, self.counts, directory / 'run', repository=self.root
            )
            self.assertEqual(result['status'], 'complete')
            self.assertTrue(result['distillation']['teacher']['state_unchanged'])
            history = json.loads((directory / 'run/history.json').read_text())
            self.assertEqual(
                [row['distillation']['perturbation']['stage'] for row in history],
                ['early', 'clean', 'clean', 'clean']
            )
            self.assertGreater(result['distillation']['perturbation']['extra_embedding_lookups'], 0)
            metadata = torch.load(
                directory / 'run/live.pt', weights_only=True
            )['metadata']['training']['objective']['distillation']['perturbation']
            self.assertEqual(metadata['until_update'], 1)
            self.assertEqual(metadata['k'], 8)
            self.assertIn('original_labels_sha256', history[0]['distillation']['calls'][0])

    def test_example_freezes_all_five_templates_and_rejects_tampering_without_training(self):
        definition = importlib.util.spec_from_file_location(
            'noise_example', self.root / 'examples/perturbed_teacher_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'plan'
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, teacher, data, counts = example.freeze_workflow(folder, self.root)
            self.assertFalse(plan['training_launched'])
            self.assertEqual(set(plan['student_templates']), set(example.CELLS))
            self.assertEqual(json.loads((folder / 'plan.json').read_text())['plan'], plan)
            for raw in plan['student_templates'].values():
                self.assertIsNone(raw['training']['objective']['distillation']['teacher'])
                self.assertEqual(raw['model']['width'], 32)
                self.assertEqual(raw['seed'], 42)
            self.assertFalse((folder / 'clean/protocol.json').exists())
            self.assertGreater(
                json.loads((folder / 'preparation.json').read_text()
                           )['initial_plan_preparation_seconds'], 0
            )
            changed = json.loads((folder / 'plan.json').read_text())
            changed['plan']['order'].reverse()
            (folder / 'plan.json').write_text(json.dumps(changed))
            with patch.object(
                example, 'run_study', side_effect=AssertionError('Tampered plan trained')
            ) as run:
                with self.assertRaisesRegex(ValueError, 'plan or source changed'):
                    example.execute(folder, self.root, plan, teacher, data, counts)
                run.assert_not_called()
            self.assertEqual(json.loads((folder / 'result.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
