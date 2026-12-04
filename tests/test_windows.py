"""Exact controls, independent local/document attention and restoration tests."""

import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from slowrun import build_gpt, specs as S
from slowrun.backends.attention import SDPA
from slowrun.evaluation import evaluate_model
from slowrun.experiment import DataSpec, RuntimeSpec
from slowrun.models.checkpoint import load_model, save_model
from slowrun.studies import StudyData, StudyProtocol, content_hash, run_study
from slowrun.studies.protocol import training_from_dict
from slowrun.training import (
    AttentionWindowSchedule, WindowStage, Trainer, TrainingSpec, ObjectiveSpec, MIRSpec,
    MetaGradientSpec, resolve_attention_windows, temporary_attention_windows
)


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def spec(*, depth=2, dropout=0, topology=None, kv_heads=4, position=True):
    return S.GPT(
        vocab_size=17,
        width=16,
        depth=depth,
        context_length=8,
        block=S.Block(
            attention=S.Attention(
                heads=4,
                kv_heads=kv_heads,
                dropout=dropout,
                position=S.RoPE() if position else None,
                windows=S.WindowPattern('SSSL', short_fraction=1, last_full=True)
            )
        ),
        topology=topology or S.Sequential(),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def batches():
    return [
        dict(
            tokens=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
            targets=torch.tensor([[2, 3, 4, 5], [6, 7, 8, -1]]),
            document_ids=torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
        )
    ]


def schedule():
    return AttentionWindowSchedule((WindowStage(0, 2, 4), WindowStage(3, 8, 8)))


def fixture():
    datasets = {}
    for name, offset in (('train', 0), ('report', 15), ('calibration', 30)):
        datasets[name] = StudyData(
            dict(tokens=torch.arange(1 + offset, 16 + offset), doc_starts=torch.tensor([0, 3, 8])),
            corpus_id='window-counting-corpus',
            dataset_revision='v1',
            tokenizer_sha256=content_hash('window-test-tokenizer'),
            start_token=offset
        )
    counts = torch.ones(64, dtype=torch.long)
    model = S.GPT(
        vocab_size=64,
        width=16,
        depth=2,
        context_length=4,
        block=S.Block(attention=S.Attention(heads=2, windows=S.WindowPattern(short_fraction=1)))
    )
    training = TrainingSpec(
        epochs=2,
        accumulation_steps=2,
        attention_windows=AttentionWindowSchedule((WindowStage(0, 1, 2), WindowStage(2, 4, 4)))
    )
    protocol = StudyProtocol.create(
        model=model,
        training=training,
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
        repository=Path.cwd(),
        source_commit=__import__('subprocess'
                                 ).check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        candidates=('live', ),
        max_wall_seconds=60
    )
    return protocol, datasets, counts


class WindowScheduleTests(unittest.TestCase):

    def test_boundaries_types_context_and_original_early_stop_horizon(self):
        model = build_gpt(spec())
        setting = schedule()
        for step, stage, windows in (
            (0, 0, [2, 8]), (2, 0, [2, 8]), (3, 1, [8, 8]), (5, 1, [8, 8])
        ):
            state = resolve_attention_windows(model, setting, step=step, total_steps=6)
            self.assertEqual((state['stage_index'], state['per_layer']), (stage, windows))
        invalid = [
            AttentionWindowSchedule(()),
            AttentionWindowSchedule((WindowStage(1, 1, 2), )),
            AttentionWindowSchedule((WindowStage(0, 1, 2), WindowStage(0, 2, 3))),
            AttentionWindowSchedule((WindowStage(0, 0, 2), )),
            AttentionWindowSchedule((WindowStage(0, 3, 2), )),
            AttentionWindowSchedule((WindowStage(False, 1, 2), )),
            AttentionWindowSchedule((WindowStage(0, 1, 9), ))
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                value.validate(context_length=8, total_steps=6)
        with self.assertRaises(ValueError):
            setting.validate(total_steps=3)
        for step in (-1, 6, True):
            with self.assertRaises(ValueError):
                resolve_attention_windows(model, setting, step=step, total_steps=6)
        trainer = Trainer(
            model,
            TrainingSpec(epochs=3, attention_windows=setting),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01)
        )
        result = trainer.fit(batches() * 2, max_steps=1)

        self.assertEqual(result.history[0]['attention_windows']['planned_updates'], 6)
        self.assertEqual(result.history[0]['attention_windows']['per_layer'], [2, 8])
        self.assertTrue(all(b.attention.training_window is None for b in model.blocks))

    def test_layer_classes_last_full_tuple_specs_and_immutability(self):
        blueprint = spec(depth=4)
        model = build_gpt(blueprint)
        before = blueprint.to_dict()
        self.assertEqual(
            resolve_attention_windows(model, schedule(), step=0, total_steps=6)['per_layer'],
            [2, 2, 2, 8]
        )
        no_pin = replace(schedule(), last_full=False)
        self.assertEqual(
            resolve_attention_windows(model, no_pin, step=0, total_steps=6)['per_layer'],
            [2, 2, 2, 4]
        )
        custom = replace(
            blueprint,
            block=tuple(
                replace(
                    blueprint.block,
                    attention=replace(
                        blueprint.block.attention,
                        windows=S.
                        WindowPattern('L' if i % 2 else 'S', short_fraction=0.5, last_full=False)
                    )
                ) for i in range(4)
            )
        )
        mixed = build_gpt(custom)
        self.assertEqual(
            resolve_attention_windows(mixed, no_pin, step=0, total_steps=6)['per_layer'],
            [2, 4, 2, 4]
        )
        self.assertEqual(blueprint.to_dict(), before)

    def test_disabled_and_constant_exact_loss_grad_update_dropout_rng_parity(self):
        for objective in (
            ObjectiveSpec(),
            ObjectiveSpec(kind='mtp', predict=2, weights=(1., 0.5), alignment='document')
        ):
            torch.manual_seed(91)
            original = build_gpt(spec(dropout=0.2))
            same = copy.deepcopy(original)
            training = TrainingSpec(objective=objective)
            constant = replace(
                training, attention_windows=AttentionWindowSchedule((WindowStage(0, 8, 8), ))
            )
            a = Trainer(
                original, training, optimizer=torch.optim.SGD(original.parameters(), lr=0.01)
            )
            b = Trainer(same, constant, optimizer=torch.optim.SGD(same.parameters(), lr=0.01))
            for step in range(2):
                rng = torch.get_rng_state().clone()
                row_a = a.step(batches(), step=step, total_steps=2)
                after = torch.get_rng_state().clone()
                torch.set_rng_state(rng)
                row_b = b.step(batches(), step=step, total_steps=2)
                self.assertEqual(row_a['loss'], row_b['loss'])
                self.assertEqual(row_a['tokens'], row_b['tokens'])
                self.assertTrue(torch.equal(after, torch.get_rng_state()))
                self.assertNotIn('attention_windows', row_a)
                for p, q in zip(original.parameters(), same.parameters()):
                    torch.testing.assert_close(p, q, rtol=0, atol=0)
                    if p.grad is not None:
                        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_independent_dense_local_document_gqa_outputs_and_gradients(self):
        torch.manual_seed(29)
        for kv_heads, documents, window in (
            (4, False, 1), (2, False, 2), (2, True, 2), (1, True, 7), (2, True, 8)
        ):
            model = build_gpt(spec(kv_heads=kv_heads, position=False)).train()
            att = model.blocks[0].attention
            x = torch.randn(2, 8, 16, requires_grad=True)
            ref = x.detach().clone().requires_grad_()
            ids = torch.tensor(
                [[0, 0, 0, 1, 1, 1, -1, -1], [2, 2, 2, 2, 3, 3, 3, 3]]
            ) if documents else None
            with temporary_attention_windows(model, [window, 8]):
                actual = att(x, x, torch.arange(8), ids)

                def projections(value, weight, heads):
                    # [B=2, T=8, width=16] -> [B, heads, T, head_width=4].
                    return F.linear(value, weight).view(2, 8, heads, 4).transpose(1, 2)

                q = projections(ref, att.c_q.weight, 4)
                k = projections(ref, att.c_k.weight, kv_heads).repeat_interleave(4 // kv_heads, 1)
                v = projections(ref, att.c_v.weight, kv_heads).repeat_interleave(4 // kv_heads, 1)
                # [batch, query_time, key_time]; singleton head axis broadcasts below.
                mask = torch.zeros(2, 8, 8, dtype=torch.bool)
                for row in range(2):
                    for i in range(8):
                        for j in range(8):
                            mask[row, i, j] = (
                                j <= i and i - j <= window and
                                (ids is None or (ids[row, i] >= 0 and ids[row, i] == ids[row, j]))
                            )
                scores = (q @ k.transpose(-1, -2)) / 2
                probabilities = scores.masked_fill(~mask[:, None], -1e30).softmax(-1) * mask[:,
                                                                                             None]
                expected = F.linear(
                    (probabilities @ v).transpose(1, 2).reshape(2, 8, 16), att.c_proj.weight
                )
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                params = (att.c_q.weight, att.c_k.weight, att.c_v.weight)
                gradients = torch.autograd.grad(actual.square().mean(), (x, *params))
                references = torch.autograd.grad(expected.square().mean(), (ref, *params))
                for a, b in zip(gradients, references):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_previous_key_off_by_one_and_backend_full_sentinel(self):
        q = torch.zeros(1, 6, 4, 2)
        k = torch.zeros(1, 6, 2, 2)
        v = torch.arange(6, dtype=torch.float32).view(1, 6, 1, 1).expand(1, 6, 2, 2)
        actual = SDPA()(q, k, v, window_size=(2, 0))

        torch.testing.assert_close(actual[0, 5], torch.full((4, 2), 4.0), rtol=0, atol=0)
        model = build_gpt(spec()).train()
        called = []

        class Backend:

            def __call__(self, q, k, v, **kwargs):
                called.append(kwargs['window_size'])
                return SDPA()(q, k, v, **kwargs)

        model.blocks[0].attention.backend = Backend()
        with temporary_attention_windows(model, [4, 8]):
            model(torch.ones(1, 4, dtype=torch.long))
        self.assertEqual(called, [(-1, -1)])

    def test_eval_inside_nested_scopes_and_checkpoint_cannot_inherit_override(self):
        model = build_gpt(spec()).train()
        source = batches()
        counts = torch.ones(17, dtype=torch.long)
        baseline = evaluate_model(model, source, counts)
        before = model.spec.to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            with temporary_attention_windows(model, [2, 4]):
                self.assertEqual(evaluate_model(model, source, counts), baseline)
                with self.assertRaisesRegex(ValueError, 'attention-window scopes'):
                    save_model(path, model)
                with self.assertRaisesRegex(RuntimeError, 'nested'):
                    with temporary_attention_windows(model, [1, 3]):
                        raise RuntimeError('nested')
                self.assertEqual([b.attention.training_window for b in model.blocks], [2, 4])
            save_model(path, model, metadata=dict(attention_windows=asdict(schedule())))
            restored = load_model(path)
            self.assertEqual(evaluate_model(restored, source, counts), baseline)
            self.assertTrue(all(b.attention.training_window is None for b in restored.blocks))

        self.assertEqual(model.spec.to_dict(), before)

    def test_forward_and_backward_failure_restore_prior_override(self):
        for failure in ('forward', 'backward'):
            model = build_gpt(spec())
            trainer = Trainer(model, TrainingSpec(attention_windows=schedule()))
            with temporary_attention_windows(model, [6, 7]):
                if failure == 'forward':
                    with patch.object(model, 'forward', side_effect=RuntimeError('deliberate')):
                        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                            trainer.step(batches(), total_steps=6)
                else:

                    def fail(gradient):
                        raise RuntimeError('deliberate backward')

                    hook = model.head.weight.register_hook(fail)
                    try:
                        with self.assertRaisesRegex(RuntimeError, 'deliberate backward'):
                            trainer.step(batches(), total_steps=6)
                    finally:
                        hook.remove()
                self.assertEqual([b.attention.training_window for b in model.blocks], [6, 7])
                self.assertEqual(trainer.attention_window_state['status'], 'failed')
                self.assertTrue(trainer.attention_window_state['restored'])
            self.assertTrue(all(b.attention.training_window is None for b in model.blocks))

    def test_scopes_cover_recurrence_unet_meta_and_mir_branches(self):
        cases = [
            (S.Sequential(), ObjectiveSpec(), MetaGradientSpec()),
            (S.UNet(), ObjectiveSpec(), MetaGradientSpec()),
            (
                S.Recurrent(passes=2, backprop_passes=1, body=S.UNet()),
                ObjectiveSpec(kind='mtp', predict=2, weights=(1., 0.5),
                              alignment='document'), MetaGradientSpec()
            ),
            (
                S.Sequential(), ObjectiveSpec(mir=MIRSpec(17, 16, (16, ), weight=0.4)),
                MetaGradientSpec()
            ), (S.Sequential(), ObjectiveSpec(), MetaGradientSpec(every=1))
        ]
        for topology, objective, meta in cases:
            model = build_gpt(spec(topology=topology))
            calls = []
            handles = []
            for index, block in enumerate(model.blocks):
                handles.append(
                    block.attention.register_forward_pre_hook(
                        lambda module, args, i=index: calls.append((i, module.training_window))
                    )
                )
            training = TrainingSpec(
                attention_windows=schedule(),
                objective=objective,
                meta=meta,
                recurrence_transition_fraction=1
            )
            trainer = Trainer(model, training)
            try:
                row = trainer.step(batches(), step=0, total_steps=6)
            finally:
                for handle in handles:
                    handle.remove()
            self.assertTrue(calls)
            self.assertTrue(all(w == ([2, 8][i]) for i, w in calls))
            expected = 2 if isinstance(topology, S.Recurrent) or objective.mir or meta.every else 1
            self.assertEqual(len(calls), 2 * expected)
            self.assertEqual(row['tokens'], 7)
            self.assertTrue(all(b.attention.training_window is None for b in model.blocks))

    def test_codecs_runtime_rejections_and_legacy_default(self):
        training = TrainingSpec(attention_windows=schedule())
        self.assertEqual(training_from_dict(asdict(training)), training)
        legacy = asdict(TrainingSpec())
        legacy.pop('attention_windows')
        self.assertIsNone(training_from_dict(legacy).attention_windows)
        model = build_gpt(spec())
        with patch('torch.compile') as compiled:
            with self.assertRaisesRegex(ValueError, 'require eager'):
                Trainer(model, training, RuntimeSpec(compile=True))
            compiled.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'eager Torch'):
            replace(training, objective=ObjectiveSpec(backend='fp8')).validate()

    def test_recorded_counts_config_checkpoint_early_stop_and_failure_state(self):
        protocol, datasets, counts = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frozen = protocol.freeze(directory / 'protocol.json')
            result = run_study(frozen, datasets, counts, directory / 'run', repository=Path.cwd())
            self.assertEqual(
                (
                    result['applied_updates'], result['input_token_presentations'],
                    result['valid_training_targets']
                ), (4, 24, 20)
            )
            rows = json.loads((directory / 'run/history.json').read_text())
            self.assertEqual(
                [row['attention_windows']['per_layer'] for row in rows],
                [[1, 4], [1, 4], [4, 4], [4, 4]]
            )
            payload = torch.load(directory / 'run/live.pt', weights_only=True)
            self.assertEqual(
                payload['metadata']['training']['attention_windows'],
                protocol.to_dict()['training']['attention_windows']
            )
            self.assertEqual(payload['metadata']['attention_window_state']['planned_updates'], 4)
            self.assertTrue(payload['metadata']['attention_window_state']['restored'])
            self.assertEqual(
                result['attention_windows']['compiled_stage_cost'], 'pending_not_executed'
            )
            raw = protocol.to_dict()
            raw['budget']['max_updates'] = 1
            early = StudyProtocol.from_dict(raw).freeze(directory / 'early.json')
            stopped = run_study(early, datasets, counts, directory / 'early', repository=Path.cwd())
            self.assertEqual(stopped['status'], 'incomplete')
            self.assertEqual(stopped['attention_windows']['last_state']['per_layer'], [1, 4])
            self.assertEqual(stopped['attention_windows']['last_state']['planned_updates'], 4)
            with patch(
                'slowrun.training.trainer.Trainer._step', side_effect=RuntimeError('deliberate')
            ):
                with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                    run_study(
                        frozen, datasets, counts, directory / 'failure', repository=Path.cwd()
                    )
            failed = json.loads((directory / 'failure/result.json').read_text())
            self.assertEqual(failed['status'], 'failed')
            self.assertEqual(failed['attention_windows']['last_state']['status'], 'failed')
            self.assertTrue(failed['attention_windows']['last_state']['restored'])

    def test_example_freezes_all_controls_and_rejects_out_of_horizon_before_training(self):
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        definition = importlib.util.spec_from_file_location(
            'window_example', root / 'examples/window_study.py'
        )
        example = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(example)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(example, 'run_study', side_effect=AssertionError('Dry run trained')):
                protocols, datasets, counts = example.freeze_matrix(Path(tmp) / 'matrix', root)
            self.assertEqual(set(protocols), {'static', 'constant', 'short_to_full'})
            matrix = json.loads((Path(tmp) / 'matrix/matrix.json').read_text())
            self.assertFalse(matrix['matrix']['training_launched'])
            for name, protocol in protocols.items():
                self.assertEqual(
                    StudyProtocol.load(Path(tmp) / 'matrix' / name / 'protocol.json'), protocol
                )
            raw = protocols['short_to_full'].to_dict()
            raw['training']['attention_windows']['stages'][-1]['start_update'] = 36
            model = S.from_dict(raw['model'])
            training = training_from_dict(raw['training'])
            with self.assertRaisesRegex(ValueError, 'planned horizon'):
                StudyProtocol.create(
                    model=model,
                    training=training,
                    data=DataSpec(**raw['data']),
                    runtime=RuntimeSpec(),
                    datasets=datasets,
                    byte_counts=counts,
                    repository=root,
                    source_commit=raw['provenance']['source_commit']
                )


if __name__ == '__main__':
    unittest.main()
