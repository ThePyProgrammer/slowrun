"""Independent KL references, same-corpus provenance and frozen-teacher invariants."""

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
from torch.nn import functional as F

from slowrun import build_gpt, specs as S
from slowrun.evaluation import evaluate_model
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.studies import StudyData, StudyProtocol, content_hash, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import (
    TeacherArtifact, FrozenTeacher, DistillationSpec, DistillationObjective, ObjectiveSpec,
    TrainingSpec, Trainer, MetaGradientSpec, distillation_loss, build_objective
)
from slowrun.training.teacher import tensor_hash


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def student_spec(*, topology=None, dropout=0):
    return S.GPT(
        vocab_size=32,
        width=16,
        depth=2,
        context_length=4,
        pad_vocab_to=32,
        softcap=3.0,
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1),
        block=S.Block(attention=S.Attention(heads=2, dropout=dropout)),
        topology=topology or S.Sequential()
    )


def fixture(repository):
    datasets = {}
    for name, offset, start in (('train', 0, 1), ('report', 15, 16), ('calibration', 30, 0)):
        datasets[name] = StudyData(
            dict(tokens=torch.arange(start, start + 15), doc_starts=torch.tensor([0, 3, 8])),
            corpus_id='distillation-authored-counting-v1',
            dataset_revision='v1',
            tokenizer_sha256=content_hash('distillation-test-byte-tokenizer'),
            start_token=offset
        )
    counts = torch.ones(32, dtype=torch.long)
    from slowrun.studies import code_identity
    protocol = StudyProtocol.create(
        model=replace(student_spec(), width=24, pad_vocab_to=64, softcap=0.7),
        training=TrainingSpec(epochs=2, accumulation_steps=2),
        data=DataSpec(
            batch_size=1,
            document_attention=True,
            document_shuffle=False,
            train_tokens=15,
            val_tokens=15
        ),
        runtime=RuntimeSpec(),
        datasets=datasets,
        byte_counts=counts,
        repository=repository,
        source_commit=code_identity(repository)['commit'],
        max_wall_seconds=60,
        candidates=('live', )
    )
    return protocol, datasets, counts


class DistillationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.tmp.name)
        cls.protocol, cls.datasets, cls.counts = fixture(cls.root)
        cls.protocol.freeze(cls.directory / 'protocol.json')
        cls.teacher_result = run_study(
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

    def config(self, **kwargs):
        return replace(
            DistillationSpec(
                alpha=0.5,
                temperature=2,
                teacher=self.artifact,
                tokenizer_sha256=self.artifact.tokenizer_sha256,
                training_cache_sha256=self.artifact.training_cache_sha256
            ), **kwargs
        )

    def teacher(self, spec=None):
        return FrozenTeacher(
            self.artifact,
            spec or student_spec(),
            tokenizer_sha256=self.artifact.tokenizer_sha256,
            training_cache_sha256=self.artifact.training_cache_sha256
        )

    def batches(self):
        return [
            dict(
                tokens=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
                targets=torch.tensor([[2, 3, -1, 5], [6, 7, 8, 9]]),
                document_ids=torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
                positions=torch.arange(4),
                loss_mask=torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.bool)
            )
        ]

    def test_hand_computed_kl_ce_gradients_temperature_masks_and_padding(self):
        for temperature, squared in ((1.0, True), (2.0, True), (2.0, False)):
            logits = torch.tensor(
                [
                    [[0.2, -0.4, 0.8, 100.], [-0.2, 0.3, 0.7, 99.]],
                    [[0.5, 0.1, -0.5, 88.], [0., -1., 1., 77.]]
                ],
                requires_grad=True
            )
            teacher = torch.tensor(
                [
                    [[0.7, 0.1, -0.2, -90.], [0.3, -0.2, 0.2, -80.]],
                    [[0.2, 0.4, -0.1, -70.], [0.4, -0.3, 0., -60.]]
                ],
                requires_grad=True
            )
            labels = torch.tensor([[2, -1], [0, 1]])
            mask = torch.tensor([[1, 1], [0, 1]], dtype=torch.bool)
            loss, metrics = distillation_loss(
                logits,
                teacher,
                labels,
                vocab_size=3,
                alpha=0.4,
                temperature=temperature,
                temperature_squared=squared,
                loss_mask=mask
            )
            expected_ce = expected_kl = 0.0
            gradient = torch.zeros_like(logits)
            for b, t in ((0, 0), (1, 1)):
                values = logits[b, t, :3].detach().double().tolist()
                targets = teacher[b, t, :3].detach().double().tolist()
                soft = lambda xs: [math.exp(x) / sum(math.exp(y) for y in xs) for x in xs]
                hard = soft(values)
                ps = soft([x / temperature for x in values])
                pt = soft([x / temperature for x in targets])
                expected_ce += -math.log(hard[int(labels[b, t])]) / 2
                expected_kl += sum(p * math.log(p / q) for p, q in zip(pt, ps)) / 2
                for k in range(3):
                    gradient[b, t, k] = (
                        0.6 * (hard[k] - int(k == int(labels[b, t]))) + 0.4 *
                        (temperature ** 2 if squared else 1) * (ps[k] - pt[k]) / temperature
                    ) / 2
            expected = 0.6 * expected_ce + 0.4 * (temperature ** 2 if squared else 1) * expected_kl
            torch.testing.assert_close(
                loss, torch.tensor(expected, dtype=torch.float32), rtol=1e-5, atol=1e-6
            )
            loss.backward()
            torch.testing.assert_close(logits.grad, gradient, rtol=1e-5, atol=1e-6)
            self.assertIsNone(teacher.grad)
            self.assertEqual(metrics['valid_targets'], 2)
            changed = logits.detach().clone()
            changed[..., 3] = float('nan')
            alternate, _ = distillation_loss(
                changed,
                teacher,
                labels,
                vocab_size=3,
                alpha=0.4,
                temperature=temperature,
                temperature_squared=squared,
                loss_mask=mask
            )
            torch.testing.assert_close(alternate, loss.detach(), rtol=0, atol=0)

    def test_alpha_zero_exact_ce_loss_grad_update_dropout_rng_without_teacher_loading(self):
        torch.manual_seed(57)
        a = build_gpt(student_spec(dropout=0.2))
        b = copy.deepcopy(a)
        ordinary = TrainingSpec()
        zero = replace(ordinary, objective=ObjectiveSpec(distillation=self.config(alpha=0)))
        with patch(
            'slowrun.training.trainer.FrozenTeacher',
            side_effect=AssertionError('Zero alpha loaded teacher')
        ):
            first = Trainer(a, ordinary, optimizer=torch.optim.SGD(a.parameters(), lr=0.01))
            second = Trainer(b, zero, optimizer=torch.optim.SGD(b.parameters(), lr=0.01))
            rng = torch.get_rng_state().clone()
            x = first.step(self.batches(), total_steps=4)
            after = torch.get_rng_state().clone()
            torch.set_rng_state(rng)
            y = second.step(self.batches(), total_steps=4)

        self.assertEqual(x['loss'], y['loss'])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(y['distillation']['teacher_forward_calls'], 0)
        self.assertIsNone(second.teacher)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        self.assertEqual(type(build_objective(zero.objective)).__name__, 'CrossEntropy')

    def test_accumulation_matches_independent_gradient_and_teacher_stays_frozen(self):
        torch.manual_seed(42)
        model = build_gpt(student_spec())
        reference = copy.deepcopy(model)
        teacher = self.teacher()
        source = self.batches()[0]
        parts = [
            {
                k: v[:1] if v.ndim > 1 else v
                for k, v in source.items()
            }, {
                k: v[1:] if v.ndim > 1 else v
                for k, v in source.items()
            }
        ]
        count = lambda batch: int(((batch['targets'] != -1) & batch['loss_mask']).sum())
        total = sum(count(p) for p in parts)
        fingerprint = teacher.fingerprint()
        manual = 0
        for part in parts:
            with torch.no_grad():
                target = teacher.model(
                    part['tokens'], positions=part['positions'], document_ids=part['document_ids']
                )
            logits = reference(
                part['tokens'], positions=part['positions'], document_ids=part['document_ids']
            )
            valid = (part['targets'] != -1) & part['loss_mask']
            s = logits[valid]
            t = target[valid]
            q = (t / 2).softmax(-1)
            kl = (q * (q.log() - (s / 2).log_softmax(-1))).sum(-1).mean()
            term = 0.5 * F.cross_entropy(s, part['targets'][valid]) + 0.5 * 4 * kl
            manual = manual + term * count(part) / total
        manual.backward()
        trainer = Trainer(
            model,
            TrainingSpec(objective=ObjectiveSpec(distillation=self.config())),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
            teacher=teacher
        )
        labels = source['targets'].clone()
        inputs = source['tokens'].clone()
        row = trainer.step(parts, total_steps=4)

        self.assertAlmostEqual(row['loss'], float(manual.detach()), places=5)
        for p, q in zip(model.parameters(), reference.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)
        self.assertEqual(teacher.fingerprint(), fingerprint)
        self.assertTrue(
            all(not p.requires_grad and p.grad is None for p in teacher.model.parameters())
        )
        self.assertTrue(
            torch.equal(labels, source['targets']) and torch.equal(inputs, source['tokens'])
        )
        self.assertEqual(row['distillation']['teacher_forward_calls'], 2)
        self.assertEqual(row['tokens'], 6)

    def test_teacher_load_inference_and_exception_preserve_rng_and_tensor_state(self):
        rng = torch.get_rng_state().clone()
        teacher = self.teacher()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        initial = teacher.fingerprint()
        teacher.logits(self.batches()[0]['tokens'])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

        def failure(*args, **kwargs):
            torch.rand(3)
            raise RuntimeError('teacher forward failure')

        with patch.object(teacher.model, 'forward', side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, 'teacher forward failure'):
                teacher.logits(self.batches()[0]['tokens'])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(teacher.fingerprint(), initial)
        buffer = next(teacher.model.buffers())

        def mutate(*args, **kwargs):
            buffer.add_(1)
            raise RuntimeError('mutated buffer')

        with patch.object(teacher.model, 'forward', side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, 'mutated buffer'):
                teacher.logits(self.batches()[0]['tokens'])
        self.assertEqual(teacher.fingerprint(), initial)
        self.assertEqual(teacher.stats['integrity_restorations'], 1)

    def test_student_forward_backward_errors_and_clean_evaluation_do_not_touch_teacher(self):
        for phase in ('forward', 'backward'):
            model = build_gpt(student_spec())
            teacher = self.teacher()
            before = teacher.fingerprint()
            trainer = Trainer(
                model,
                TrainingSpec(objective=ObjectiveSpec(distillation=self.config())),
                teacher=teacher
            )
            if phase == 'forward':
                with patch.object(model, 'forward', side_effect=RuntimeError('student error')):
                    with self.assertRaisesRegex(RuntimeError, 'student error'):
                        trainer.step(self.batches(), total_steps=4)
            else:

                def fail(grad):
                    raise RuntimeError('student backward error')

                hook = model.head.weight.register_hook(fail)
                try:
                    with self.assertRaisesRegex(RuntimeError, 'student backward error'):
                        trainer.step(self.batches(), total_steps=4)
                finally:
                    hook.remove()
            self.assertEqual(teacher.fingerprint(), before)
            calls = teacher.stats['attempted_calls']
            evaluate_model(model, self.batches(), torch.ones(32, dtype=torch.long))
            self.assertEqual(teacher.stats['attempted_calls'], calls)

    def test_recurrence_uses_student_and_teacher_own_pass_counts_and_linear_horizon(self):
        model = build_gpt(student_spec(topology=S.Recurrent(passes=2, backprop_passes=1)))
        trainer = Trainer(
            model,
            TrainingSpec(
                epochs=2,
                objective=ObjectiveSpec(distillation=self.config(anneal='linear')),
                recurrence_transition_fraction=1
            )
        )
        row = trainer.step(self.batches(), step=0, total_steps=4)

        self.assertEqual(row['passes'], 2)
        self.assertEqual(row['distillation']['teacher_recurrent_token_visits'], 8)
        calls = trainer.teacher.stats['attempted_calls']
        terminal = trainer.step(self.batches(), step=3, total_steps=4)
        self.assertEqual(terminal['distillation']['alpha'], 0)
        self.assertEqual(trainer.teacher.stats['attempted_calls'], calls)
        self.assertEqual(self.config(anneal='linear').effective_alpha(0, 1), 0.5)
        early = trainer.fit(self.batches() * 2, max_steps=2)
        self.assertAlmostEqual(early.history[1]['distillation']['alpha'], 1 / 3)
        self.assertEqual(trainer.teacher.stats['attempted_calls'], calls + 2)

    def test_optimizer_ownership_and_runtime_combinations_fail_explicitly(self):
        model = build_gpt(student_spec())
        teacher = self.teacher()
        config = TrainingSpec(objective=ObjectiveSpec(distillation=self.config()))
        optimizer = torch.optim.SGD([*model.parameters(), *teacher.model.parameters()], lr=0.01)
        with self.assertRaisesRegex(ValueError, 'Only student'):
            Trainer(model, config, optimizer=optimizer, teacher=teacher)
        with self.assertRaisesRegex(ValueError, 'without MTP'):
            replace(config, meta=MetaGradientSpec(every=1)).validate()
        with patch('torch.compile') as compiled:
            with self.assertRaisesRegex(ValueError, 'CPU FP32'):
                Trainer(model, config, RuntimeSpec(compile=True))
            compiled.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'CPU FP32'):
            Trainer(model, config, RuntimeSpec(precision='bf16'))
        with self.assertRaises(ValueError):
            self.config(alpha=-1).validate()
        with self.assertRaises(ValueError):
            self.config(temperature=0).validate()
        with self.assertRaises(ValueError):
            DistillationSpec().validate()

    def test_provenance_context_vocab_tokenizer_cache_and_tampered_files_fail(self):
        for spec in (
            replace(student_spec(), vocab_size=33), replace(student_spec(), context_length=8)
        ):
            with self.assertRaisesRegex(ValueError, 'vocabulary, context'):
                self.teacher(spec)
        with self.assertRaises(ValueError):
            self.config(tokenizer_sha256='a' * 64).validate()
        with self.assertRaises(ValueError):
            self.config(training_cache_sha256='a' * 64).validate()
        p = self.protocol.to_dict()
        p['splits']['train']['dataset_revision'] = 'different'
        with self.assertRaisesRegex(ValueError, 'training split'):
            self.artifact.verify_student(p)
        p = self.protocol.to_dict()
        p['byte_counts']['sha256'] = 'a' * 64
        with self.assertRaises(ValueError):
            self.artifact.verify_student(p)
        with self.assertRaises(ValueError):
            replace(self.artifact, source_commit='0' * 40).verify()
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / 'bad.pt'
            changed.write_bytes(b'bad checkpoint')
            with self.assertRaisesRegex(ValueError, 'file changed'):
                replace(self.artifact, checkpoint_path=str(changed)).verify()

    def test_codec_student_protocol_checkpoint_and_failure_record(self):
        config = TrainingSpec(
            epochs=2, accumulation_steps=2, objective=ObjectiveSpec(distillation=self.config())
        )
        self.assertEqual(training_from_dict(asdict(config)), config)
        legacy = asdict(config)
        legacy['objective'].pop('distillation')
        self.assertIsNone(training_from_dict(legacy).objective.distillation)
        raw = self.protocol.to_dict()
        raw['model'] = student_spec().to_dict()
        raw['training'] = asdict(config)
        protocol = StudyProtocol.from_dict(raw)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = protocol.freeze(root / 'protocol.json')
            result = run_study(path, self.datasets, self.counts, root / 'run', repository=self.root)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['distillation']['teacher_forward_calls'], 6)
            self.assertTrue(result['distillation']['teacher']['state_unchanged'])
            saved = torch.load(root / 'run/live.pt', weights_only=True)
            self.assertEqual(
                saved['metadata']['training']['objective']['distillation']['teacher']
                ['checkpoint_sha256'], self.artifact.checkpoint_sha256
            )
            history = json.loads((root / 'run/history.json').read_text())
            self.assertIn('original_labels_sha256', history[0]['distillation']['calls'][0])
            with patch(
                'slowrun.training.teacher.FrozenTeacher.logits',
                side_effect=RuntimeError('deliberate teacher error')
            ):
                with self.assertRaisesRegex(RuntimeError, 'deliberate teacher error'):
                    run_study(
                        path, self.datasets, self.counts, root / 'failed', repository=self.root
                    )
            failed = json.loads((root / 'failed/result.json').read_text())
            self.assertEqual(failed['status'], 'failed')
            self.assertTrue(failed['distillation']['teacher']['state_unchanged'])

    def test_example_freezes_template_controls_without_teacher_or_student_training(self):
        definition = importlib.util.spec_from_file_location(
            'distillation_example', self.root / 'examples/distillation_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                plan, protocols, _, _ = example.freeze_workflow(Path(tmp) / 'plan', self.root)
            self.assertEqual(set(protocols), {'teacher', 'ce', 'alpha0'})
            self.assertEqual(plan['distillation_template']['alpha'], 0.5)
            self.assertFalse(plan['training_launched'])
            self.assertFalse((Path(tmp) / 'plan/distilled/protocol.json').exists())
            self.assertIn('actual TeacherArtifact', plan['teacher_binding'])

    def test_shared_budget_and_modified_frozen_plan_fail_before_training(self):
        from slowrun.studies.runner import WallBudget, StudyBudgetExceeded
        parent = WallBudget(1, clock=lambda: 2, start=0)
        child = WallBudget(60, clock=lambda: 2, start=0, parent=parent)
        with self.assertRaises(StudyBudgetExceeded):
            child.check()
        definition = importlib.util.spec_from_file_location(
            'distill_budget_example', self.root / 'examples/distillation_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'plan'
            plan, protocols, data, counts = example.freeze_workflow(folder, self.root)
            path = folder / 'teacher/protocol.json'
            raw = json.loads(path.read_text())
            raw['protocol']['seed'] = 44
            raw['protocol_sha256'] = StudyProtocol.from_dict(raw['protocol']).sha256
            path.write_text(json.dumps(raw))
            with patch.object(
                example, 'run_study', side_effect=AssertionError('Tampered plan trained')
            ) as training:
                with self.assertRaisesRegex(ValueError, 'differs from declared plan'):
                    example.execute(folder, self.root, plan, protocols, data, counts)
                training.assert_not_called()
            self.assertEqual(json.loads((folder / 'result.json').read_text())['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
