"""Pinned-source kernel/loader references and actual two-process Gloo integration."""

import ast
import copy
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from slowrun import build_gpt, specs as S
from slowrun.distributed import (
    DistributedConfig, DistributedError, DistributedTrainer, ShardedMuonAdamW, SourcePackedStream,
    distributed_session
)
from slowrun.distributed.config import SOURCE_SHA256
from slowrun.distributed.optim import adamw_update, muon_update
from slowrun.distributed.trainer import source_schedule
from slowrun.experiment import RuntimeSpec
from slowrun.training import TrainingSpec, ObjectiveSpec, OptimizerSpec, ScheduleSpec, MetaGradientSpec
from slowrun.training.parameter_groups import build_parameter_groups
from slowrun.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def source_definitions():
    path = ROOT / 'scripts/current/train.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256
    wanted = {
        'adamw_step_fused', 'muon_step_fused', 'DataLoader', 'get_lr_multiplier',
        'get_muon_momentum'
    }
    nodes = [
        n for n in ast.parse(path.read_text()).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted
    ]
    for node in nodes:
        node.decorator_list = []
    # Only named definitions execute; no imports, argument parsing, GPU or training setup.
    from slowrun.training.optim import POLAR_COEFFS
    ns = dict(
        torch=torch,
        np=np,
        math=math,
        polar_express_coeffs=POLAR_COEFFS,
        print0=lambda *a, **k: None
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def groups_for(model):
    groups = build_parameter_groups(model, training_config().optimizer)
    groups.sort(
        key=lambda g:
        (g['kind'] == 'muon', tuple(g['params'][0].shape) if g['kind'] == 'muon' else ())
    )
    return groups


def model_spec():
    return S.GPT(
        vocab_size=32,
        width=16,
        depth=2,
        context_length=4,
        block=S.Block(attention=S.Attention(heads=4)),
        initialization=S.Initialization(zero_outputs=False, readout_std=0.1)
    )


def training_config(**kwargs):
    return TrainingSpec(
        epochs=2,
        optimizer=OptimizerSpec(
            matrix_lr=0.02, embedding_lr=0.02, readout_lr=0.03, scalar_lr=0.01, weight_decay=0.04
        ),
        schedule=ScheduleSpec(warmdown_ratio=0.5),
        **kwargs
    )


def reference_update(groups, state, *, numerics='fp32_reference'):
    # Reference Muon stacks all matrices as [count, rows, cols], with [count, 1, 1]
    # activity and [count, rows, 1] or [count, 1, cols] variance; no rank partition here.
    ns = source_definitions()
    if numerics == 'fp32_reference':
        # An independently extracted source kernel with its single polar cast replaced.
        path = ROOT / 'scripts/current/train.py'
        tree = ast.parse(path.read_text())
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'muon_step_fused'
        )
        node.decorator_list = []
        for item in ast.walk(node):
            if isinstance(item, ast.Attribute) and item.attr == 'bfloat16':
                item.attr = 'float'
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path),
                'exec'
            ), ns
        )
    with torch.no_grad():
        for i, g in enumerate(groups):
            if g['kind'] == 'adamw':
                for j, p in enumerate(g['params']):
                    if p.grad is None:
                        continue
                    st = state.setdefault(
                        (i, j),
                        dict(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                    )
                    st['step'] += 1
                    controls = [
                        torch.tensor(float(x))
                        for x in (st['step'], g['lr'], *g['betas'], 1e-10, g['weight_decay'])
                    ]
                    ns['adamw_step_fused'](p, p.grad, st['exp_avg'], st['exp_avg_sq'], *controls)
            else:
                ps = g['params']
                shape = ps[0].shape
                n = len(ps)
                red = -1 if shape[-2] >= shape[-1] else -2
                reduced = (n, shape[-2], 1) if red == -1 else (n, 1, shape[-1])
                st = state.setdefault(
                    (i, 0),
                    dict(
                        momentum_buffer=torch.zeros((n, *shape)),
                        second_momentum_buffer=torch.zeros(reduced)
                    )
                )
                grads = torch.stack(
                    [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
                )
                values = torch.stack(ps)
                mask = torch.tensor([p.grad is not None for p in ps]).view(n, 1, 1)
                controls = [
                    torch.tensor(float(x)) for x in (
                        g.get('momentum', 0.9), g['lr'] * max(1, shape[-2] / shape[-1]) ** 0.5,
                        g['weight_decay'], 0.95
                    )
                ]
                ns['muon_step_fused'](
                    grads, values, st['momentum_buffer'], st['second_momentum_buffer'], *controls,
                    mask, 5, red
                )
                for p, v in zip(ps, values):
                    p.copy_(v)


def matrix_fixture():
    torch.manual_seed(123)
    ps = [
        nn.Parameter(torch.randn(*shape) * 0.2)
        for shape in ((4, 3), (4, 3), (4, 3), (2, 5), (32, 32), (35, 31), (5, ), (64, 16))
    ]
    groups = [
        dict(kind='muon', params=ps[:3], lr=0.025, momentum=0.9, weight_decay=0.03),
        dict(kind='muon', params=ps[3:4], lr=0.015, momentum=0.8, weight_decay=0.02),
        dict(kind='adamw', params=ps[4:], lr=0.01, betas=(0.8, 0.95), weight_decay=0.04)
    ]
    return ps, groups


def fixture_gradient(p, index, step, rank):
    if (step > 0 and index == 1) or (index == 3 and rank == 0):
        return None
    return torch.cos(
        torch.arange(p.numel()).view_as(p).float() * 0.13 + index + rank * 0.4 + step * 0.7
    ) * 0.08


def batch_for(rank, step, micro, *, zero_rank=False):
    gen = torch.Generator().manual_seed(500 + rank * 100 + step * 10 + micro)
    x = torch.randint(0, 32, (2, 4), generator=gen)
    y = torch.randint(0, 32, (2, 4), generator=gen)
    if zero_rank and rank == 1:
        y.fill_(-1)
    else:
        y[0, :rank + 1] = -1
    return dict(tokens=x, targets=y)


def distributed_worker(rank, folder):
    torch.set_num_threads(1)
    folder = Path(folder)
    output = {}
    with distributed_session(
        rank=rank,
        world_size=2,
        local_rank=rank,
        init_method=(folder / 'rendezvous').as_uri(),
        timeout_seconds=15
    ):
        for numerics in ('source', 'fp32_reference'):
            ps, groups = matrix_fixture()
            opt = ShardedMuonAdamW(groups, numerics=numerics, transposed_parameters=[ps[7]])
            snapshots = []
            for step in range(3):
                for i, p in enumerate(ps):
                    p.grad = fixture_gradient(p, i, step, rank)
                opt.step()
                snapshots.append(
                    dict(
                        weights=[p.detach().clone() for p in ps],
                        state=copy.deepcopy(opt.state_dict())
                    )
                )
            output[numerics] = snapshots
        configurations = [
            ('ce', False, False, 'global_valid_tokens'),
            ('ce_rank_mean', False, False, 'source_rank_mean'),
            ('mtp', False, False, 'global_valid_tokens'),
            ('mtp_document', True, True, 'global_valid_tokens'),
            ('meta', False, True, 'source_rank_mean'),
            ('meta_bypass', False, False, 'source_rank_mean')
        ]
        for kind, tied, recurrent, normalization in configurations:
            spec = replace(
                model_spec(),
                tie_embeddings=tied,
                topology=S.Recurrent(S.UNet(), passes=2, backprop_passes=2)
                if recurrent else S.Sequential()
            )
            objective = ObjectiveSpec(
                kind='mtp',
                predict=3,
                alignment='document' if kind == 'mtp_document' else 'upstream_flat'
            ) if kind.startswith('mtp') else ObjectiveSpec()
            meta = MetaGradientSpec(every=1, distance=0.03
                                    ) if kind.startswith('meta') else MetaGradientSpec()
            accum = 1 if kind == 'meta' else 2
            cfg = training_config(accumulation_steps=accum, objective=objective, meta=meta)
            if recurrent:
                cfg = replace(cfg, recurrence_transition_fraction=1.0)
            torch.manual_seed(44 + rank)
            model = build_gpt(spec)
            trainer = DistributedTrainer(
                model,
                cfg,
                config=DistributedConfig(numerics='fp32_reference', normalization=normalization)
            )
            output.setdefault('initial_rng', []).append(torch.get_rng_state().clone())
            history = []
            for step in range(2):
                n = 1 if kind == 'meta' or step else 2
                batches = [
                    batch_for(
                        rank,
                        step,
                        i,
                        zero_rank=(step == 0 and normalization == 'global_valid_tokens')
                    ) for i in range(n)
                ]
                if kind.startswith('meta'):
                    for b in batches:
                        b['targets'].clamp_min_(0)
                if kind == 'mtp_document':
                    for b in batches:
                        b['document_ids'] = torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
                history.append(trainer.step(batches, step=step, total_steps=2))
            evaluation = trainer.evaluate(
                [batch_for(rank, 8, 0)], torch.ones(32, dtype=torch.int64)
            )
            path = folder / f'checkpoint_{kind}'
            trainer.save_checkpoint(path, metadata=dict(case=kind))
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.5)
            assert trainer.load_checkpoint(path) == dict(case=kind)
            assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
            output[kind] = dict(
                weights=before,
                rows=history,
                evaluation=evaluation,
                state=copy.deepcopy(trainer.optimizer.state_dict())
            )
            bad = copy.deepcopy(trainer.optimizer.state_dict())
            bad['distributed_layout']['rank'] = 1 - rank
            try:
                trainer.optimizer.load_state_dict(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Optimizer accepted a different rank shard')
            bad = copy.deepcopy(trainer.optimizer.state_dict())
            key = next(iter(bad['state']))
            field = next(k for k, v in bad['state'][key].items() if isinstance(v, torch.Tensor))
            bad['state'][key][field] = torch.zeros(1)
            try:
                trainer.optimizer.load_state_dict(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Optimizer accepted a malformed state tensor')
        # Finite epoch accumulation tails and source EMA cadence, including single-device guard.
        torch.manual_seed(44)
        model = build_gpt(model_spec())
        cfg = training_config(accumulation_steps=2, ema_every=2)
        cfg = replace(cfg, schedule=replace(cfg.schedule, swa_last_epochs=1))
        trainer = DistributedTrainer(
            model, cfg, config=DistributedConfig(numerics='fp32_reference')
        )
        snapshots = []
        ordinary_step = trainer.step

        def observed_step(*args, **kwargs):
            row = ordinary_step(*args, **kwargs)
            snapshots.append(parameter_values(model))
            return row

        trainer.step = observed_step
        samples = [batch_for(rank, 5, i) for i in range(3)]
        result = trainer.fit(samples)
        assert result.steps == 4 and trainer.ema_updates == 2 and all(
            r['optimizer_updated'] for r in result.history
        )
        for name, p in model.named_parameters():
            expected = torch.zeros_like(p).lerp_(snapshots[0][name], 1 - trainer.ema_beta
                                                 ).lerp_(snapshots[2][name], 1 - trainer.ema_beta)
            assert torch.equal(expected, trainer.ema[name])
            torch.testing.assert_close(
                trainer.parameter_averages()['ema'][name], expected / (1 - trainer.ema_beta ** 2)
            )
            torch.testing.assert_close(trainer.parameter_averages()['recency_average'][name], p)
        try:
            Trainer(model)
        except ValueError as e:
            assert 'single-device' in str(e)
        else:
            raise AssertionError('Ordinary Trainer silently accepted an active distributed group')
        output['fit'] = dict(
            steps=result.steps,
            ema_updates=trainer.ema_updates,
            averages=trainer.parameter_averages()
        )
        unsupported = [
            dict(runtime=RuntimeSpec(precision='bf16')),
            dict(runtime=RuntimeSpec(compile=True)),
            dict(training=replace(training_config(), grad_clip=1.0)),
            dict(optimizer=object()),
            dict(soup=object()),
            dict(
                training=replace(
                    training_config(), optimizer=replace(cfg.optimizer, row_equilibrate=True)
                )
            ),
            dict(
                training=replace(
                    training_config(), objective=ObjectiveSpec(kind='mtp', backend='fp8')
                )
            ),
            dict(
                training=replace(training_config(), meta=MetaGradientSpec(every=1)),
                config=DistributedConfig(normalization='global_valid_tokens')
            )
        ]
        for kwargs in unsupported:
            try:
                DistributedTrainer(build_gpt(model_spec()), **kwargs)
            except DistributedError:
                pass
            else:
                raise AssertionError('Unvalidated distributed policy accepted')
        with distributed_session():
            assert dist.is_initialized()
        assert dist.is_initialized()  # Borrowed groups outlive the nested context.
        # A local forward exception and nonfinite gradient become failures on both ranks.
        for failure in ('forward', 'nonfinite', 'bad_batch', 'configuration'):
            torch.manual_seed(44)
            model = build_gpt(model_spec())
            cfg = training_config()
            if failure == 'configuration' and rank:
                cfg = replace(cfg, accumulation_steps=2)
            try:
                trainer = DistributedTrainer(
                    model, cfg, config=DistributedConfig(numerics='fp32_reference')
                )
                before = [p.detach().clone() for p in model.parameters()]
                if failure == 'forward' and rank == 1:

                    def explode(*args, **kwargs):
                        raise RuntimeError('injected rank-local forward error')

                    model.head.forward = explode
                if failure == 'nonfinite' and rank == 1:
                    next(model.parameters()).register_hook(lambda grad: grad * float('nan'))
                batch = batch_for(rank, 1, 0)
                if failure == 'bad_batch' and rank:
                    batch['tokens'][0, 0] = 99
                trainer.step([batch])
            except DistributedError:
                if failure != 'configuration':
                    assert trainer.failed and not trainer.optimizer.state
                    assert all(torch.equal(p, v) for p, v in zip(model.parameters(), before))
                output[failure] = 'coordinated_failure'
            else:
                raise AssertionError('Expected a coordinated rank error')
        torch.save(output, folder / f'rank{rank}.pt')
    (folder / f'teardown{rank}.txt').write_text(str(not dist.is_initialized()))


def death_worker(rank, folder):
    import os
    torch.set_num_threads(1)
    folder = Path(folder)
    try:
        with distributed_session(
            rank=rank,
            world_size=2,
            local_rank=rank,
            init_method=(folder / 'rendezvous').as_uri(),
            timeout_seconds=3
        ):
            dist.barrier()
            if rank:
                os._exit(17)
            try:
                dist.all_reduce(torch.ones(1))
            except RuntimeError:
                (folder / 'death_detected.txt').write_text('peer failure detected')
            else:
                raise AssertionError('Peer exit was not detected')
    finally:
        if rank == 0:
            (folder / 'death_teardown.txt').write_text(str(not dist.is_initialized()))


def parameter_values(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def launch_workers(worker, folder, timeout=90):
    ctx = mp.get_context('spawn')
    processes = [ctx.Process(target=worker, args=(rank, str(folder))) for rank in range(2)]
    start = time.perf_counter()
    try:
        for p in processes:
            p.start()
        for p in processes:
            p.join(max(0, timeout - (time.perf_counter() - start)))
        if any(p.is_alive() for p in processes):
            raise AssertionError('Distributed worker timeout')
        expected = [0, 17] if worker is death_worker else [0, 0]
        if [p.exitcode for p in processes] != expected:
            raise AssertionError(f'Distributed exit codes {[p.exitcode for p in processes]}')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            if p.pid is not None:
                p.join(5)


class SourceDistributedTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_source_kernels_match_bitwise_with_warm_state_padding_and_cautious_decay(self):
        ns = source_definitions()
        for shape in ((3, 4, 3), (3, 2, 5)):
            torch.manual_seed(90)
            initial = torch.randn(shape) * 0.1
            p = initial.clone()
            ref = initial.clone()
            m = torch.zeros_like(p)
            rm = m.clone()
            red = -1 if shape[-2] >= shape[-1] else -2
            v = torch.zeros((*shape[:-1], 1) if red == -1 else (shape[0], 1, shape[-1]))
            rv = v.clone()
            for step in range(3):
                g = torch.randn_like(p) * 0.1
                active = torch.tensor([True, step == 0, False]).view(3, 1, 1)
                controls = [torch.tensor(x) for x in (0.9, 0.02, 0.04, 0.95)]
                muon_update(g, p, m, v, *controls, active, 5, red)
                ns['muon_step_fused'](g, ref, rm, rv, *controls, active, 5, red)
                for got, want in ((p, ref), (m, rm), (v, rv)):
                    self.assertTrue(torch.equal(got, want))
                self.assertTrue(torch.equal(p[2], initial[2]))
        p = torch.randn(5)
        ref = p.clone()
        m = torch.zeros_like(p)
        rm = m.clone()
        v = m.clone()
        rv = m.clone()
        for step in (1, 2, 3):
            g = torch.randn_like(p)
            controls = [torch.tensor(float(x)) for x in (step, 0.02, 0.8, 0.95, 1e-10, 0.04)]
            adamw_update(p, g, m, v, *controls)
            ns['adamw_step_fused'](ref, g, rm, rv, *controls)
            for got, want in ((p, ref), (m, rm), (v, rv)):
                self.assertTrue(torch.equal(got, want))

    def test_packed_stream_matches_original_loader_order_across_shuffled_epochs(self):
        ns = source_definitions()
        payload = dict(
            tokens=torch.arange(360) % 32,
            doc_starts=torch.tensor([0, 17, 51, 120, 270]),
            bos_id=0,
            seq_shuffle_seed=71
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'tokens.pt'
            torch.save(payload, path)
            for shuffle in (False, True):
                for rank in (0, 1):
                    ns.update(get_dist_info=lambda rank=rank: (True, rank, rank, 2), BOS_ID=0)
                    ref = ns['DataLoader'](path, 2, 4, device='cpu', doc_shuffle=shuffle)
                    actual = SourcePackedStream(
                        payload, 2, 4, rank=rank, world_size=2, doc_shuffle=shuffle, vocab_size=32
                    )
                    for _ in range(ref.num_steps * 4 + 3):
                        a, b = next(actual), next(ref)
                        self.assertEqual(a[2], b[2])
                        self.assertTrue(torch.equal(a[0], b[0]))
                        self.assertTrue(torch.equal(a[1], b[1]))

    def test_schedule_matches_source_rounding_momentum_and_cosine(self):
        ns = source_definitions()
        cfg = training_config()
        cfg = replace(
            cfg,
            epochs=4,
            schedule=ScheduleSpec(warmup_ratio=0.1, warmdown_ratio=0.5, swa_last_epochs=1)
        )
        ns.update(num_train_steps=17, WARMUP_RATIO=0.1, WARMDOWN_RATIO=0.5, FINAL_LR_FRAC=0.0)
        for step in range(19):
            lr, _, momentum = source_schedule(cfg, step, 17)
            expected = ns['get_lr_multiplier'](step)
            start = 17 - 17 / 4
            if step >= start:
                expected = 0.05 + (max(expected, 0.05) - 0.05) * (
                    1 + math.cos(math.pi * ((step - start) % (17 / 4)) / (17 / 4))
                ) / 2
            self.assertEqual(lr, expected)
            self.assertEqual(momentum, ns['get_muon_momentum'](step))

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_two_rank_shards_and_all_training_objectives_match_independent_references(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            launch_workers(distributed_worker, folder)
            results = [torch.load(folder / f'rank{rank}.pt', weights_only=True) for rank in (0, 1)]
            for rank in (0, 1):
                self.assertEqual((folder / f'teardown{rank}.txt').read_text(), 'True')
            for numerics in ('source', 'fp32_reference'):
                ps, groups = matrix_fixture()
                state = {}
                for step in range(3):
                    for i, p in enumerate(ps):
                        gradients = [fixture_gradient(p, i, step, r) for r in (0, 1)]
                        p.grad = None if all(g is None for g in gradients) else sum(
                            g if g is not None else torch.zeros_like(p) for g in gradients
                        ) / 2
                    reference_update(groups, state, numerics=numerics)
                    for rank in (0, 1):
                        for got, want in zip(results[rank][numerics][step]['weights'], ps):
                            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
                        saved = results[rank][numerics][step]['state']['state']
                        for gi, g in enumerate(groups[:2]):
                            chunk = math.ceil(len(g['params']) / 2)
                            start = rank * chunk
                            count = min(chunk, max(0, len(g['params']) - start))
                            key = 0 if gi == 0 else 3
                            for field in ('momentum_buffer', 'second_momentum_buffer'):
                                torch.testing.assert_close(
                                    saved[key][field][:count],
                                    state[(gi, 0)][field][start:start + count],
                                    rtol=1e-4,
                                    atol=1e-5
                                )
                        for j, p in enumerate(ps[4:]):
                            owned = slice(rank * 16, (rank + 1)
                                          * 16) if j == 0 else slice(rank * 8, (rank + 1) * 8
                                                                     ) if j == 3 else slice(None)
                            self.assertEqual(saved[4 + j]['step'], state[(2, j)]['step'])
                            for field in ('exp_avg', 'exp_avg_sq'):
                                expected = state[(2, j)][field].T if j == 3 else state[(2,
                                                                                        j)][field]
                                torch.testing.assert_close(
                                    saved[4 + j][field], expected[owned], rtol=1e-4, atol=1e-5
                                )
            torch.manual_seed(44)
            build_gpt(model_spec())
            expected_rng = torch.get_rng_state()
            self.assertTrue(torch.equal(results[0]['initial_rng'][0], expected_rng))
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(results[0]['initial_rng'], results[1]['initial_rng'])
                )
            )
            for kind in ('ce', 'ce_rank_mean', 'mtp', 'mtp_document', 'meta', 'meta_bypass'):
                with self.subTest(kind=kind):
                    self._reference_training(kind, results)
            for key in ('forward', 'nonfinite', 'bad_batch', 'configuration'):
                self.assertTrue(all(r[key] == 'coordinated_failure' for r in results))

    def _reference_training(self, kind, results):
        tied = kind == 'mtp_document'
        recurrent = kind in ('mtp_document', 'meta')
        spec = replace(
            model_spec(),
            tie_embeddings=tied,
            topology=S.Recurrent(S.UNet(), passes=2, backprop_passes=2)
            if recurrent else S.Sequential()
        )
        torch.manual_seed(44)
        model = build_gpt(spec)
        cfg = training_config()
        groups = groups_for(model)
        state = {}
        if recurrent:
            cfg = replace(cfg, recurrence_transition_fraction=1.0)
        for step in range(2):
            for p in model.parameters():
                p.grad = None
            meta = kind == 'meta'
            n = 1 if meta or step else 2
            batches = [
                [
                    batch_for(
                        rank,
                        step,
                        i,
                        zero_rank=(
                            step == 0 and not kind.startswith('meta') and kind != 'ce_rank_mean'
                        )
                    ) for i in range(n)
                ] for rank in (0, 1)
            ]
            global_count = sum(int((b['targets'] != -1).sum()) for bs in batches for b in bs)
            passes = 2 if recurrent and step / 2 >= 1 - cfg.recurrence_transition_fraction else 1
            lr, wd, momentum = source_schedule(cfg, step, 2)
            for g in groups:
                g['lr'] = g['initial_lr'] * lr
                g['weight_decay'] = g['initial_wd'] * wd / cfg.optimizer.weight_decay
                g['momentum'] = momentum
            # Each local meta trajectory is independently constructed, then its gradients averaged.
            if meta:
                all_grads = []
                for rank in (0, 1):
                    local = copy.deepcopy(model)
                    batch = batches[rank][0]
                    batch['targets'].clamp_min_(0)
                    plastic = [
                        i.parameter for i in local.parameter_info()
                        if i.scope == 'mlp' and i.parameter.ndim == 2 and i.role in
                        ('projection', 'output_projection', 'value_projection')
                    ]
                    clean = [p.detach().clone() for p in plastic]
                    (
                        F.cross_entropy(
                            local(batch['tokens'][:1], passes=passes).flatten(0, 1),
                            batch['targets'][:1].flatten()
                        ) * 0.5
                    ).backward()
                    gradients = [p.grad.clone() for p in plastic]
                    norm = torch.stack([g.norm() for g in gradients]).norm().clamp_min(1e-12)
                    with torch.no_grad():
                        for p, g in zip(plastic, gradients):
                            p.add_(g, alpha=-0.03 / float(norm))
                    (
                        F.cross_entropy(
                            local(batch['tokens'][1:], passes=passes).flatten(0, 1),
                            batch['targets'][1:].flatten()
                        ) * 0.5
                    ).backward()
                    all_grads.append(
                        [
                            p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                            for p in local.parameters()
                        ]
                    )
                for p, a, b in zip(model.parameters(), *all_grads):
                    p.grad = (a + b) / 2
            else:
                for rank, bs in enumerate(batches):
                    for batch in bs:
                        if kind.startswith('meta'):
                            batch['targets'].clamp_min_(0)
                        valid = batch['targets'] != -1
                        if not valid.any():
                            continue
                        x, y = batch['tokens'], batch['targets']
                        kwargs = dict(document_ids=torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
                                      ) if kind == 'mtp_document' else {}
                        logits = model(x, passes=passes, **
                                       kwargs) if not kind.startswith('mtp') else model.head(
                                           model.forward_features(x, passes=passes, **kwargs),
                                           padded=kind == 'mtp'
                                       )
                        losses = F.cross_entropy(
                            logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction='none'
                        ).view_as(y)
                        if kind.startswith('mtp'):
                            # At step1/2 with the frozen anneal schedule, only offset0 survives.
                            from slowrun.training.objectives import objective_weights
                            obj = ObjectiveSpec(
                                kind='mtp',
                                predict=3,
                                alignment='document' if kind == 'mtp_document' else 'upstream_flat'
                            )
                            weights = objective_weights(obj, step, 2)
                            for offset, weight in enumerate(weights[1:], 1):
                                if kind == 'mtp':
                                    count = y.numel() - offset
                                    term = F.cross_entropy(
                                        logits.flatten(0, 1)[:count],
                                        y.flatten()[offset:],
                                        ignore_index=-1,
                                        reduction='none'
                                    )
                                    losses = losses + F.pad(term * weight, (0, offset)).view_as(y)
                                else:
                                    term = F.cross_entropy(
                                        logits[:, :-offset].reshape(-1, logits.size(-1)),
                                        y[:, offset:].reshape(-1),
                                        ignore_index=-1,
                                        reduction='none'
                                    ).view(y.size(0), -1)
                                    docs = torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
                                    term = term * (docs[:, :-offset] == docs[:, offset:])
                                    losses = losses + F.pad(term * weight, (0, offset))
                        factor = 1 / (2 * n) if kind.startswith(
                            'meta'
                        ) or kind == 'ce_rank_mean' else int(valid.sum()) / global_count
                        (losses[valid].mean() * factor).backward()
            reference_update(groups, state)
        for rank in (0, 1):
            for name, p in model.named_parameters():
                torch.testing.assert_close(
                    results[rank][kind]['weights'][name], p, rtol=1e-4, atol=1e-5
                )
            self.assertEqual(results[rank][kind]['rows'][-1]['meta_applied'], kind == 'meta')
        self.assertEqual(results[0][kind]['evaluation'], results[1][kind]['evaluation'])
        model.eval()
        total_loss = 0.0
        targets = 0
        with torch.no_grad():
            for rank in (0, 1):
                batch = batch_for(rank, 8, 0)
                y = batch['targets']
                valid = y != -1
                losses = F.cross_entropy(
                    model(batch['tokens']).flatten(0, 1),
                    y.flatten(),
                    ignore_index=-1,
                    reduction='none'
                )
                total_loss += float(losses.sum())
                targets += int(valid.sum())
        got = results[0][kind]['evaluation']
        self.assertEqual(got['evaluated_tokens'], targets)
        self.assertEqual(got['evaluated_bytes'], targets)
        self.assertAlmostEqual(got['val_loss'], total_loss / targets, places=5)
        self.assertAlmostEqual(got['val_bpb'], total_loss / targets / math.log(2), places=5)

    @unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
    def test_hard_peer_exit_is_bounded_and_owned_process_group_tears_down(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            launch_workers(death_worker, folder, timeout=30)
            self.assertTrue((folder / 'death_detected.txt').exists())
            self.assertEqual((folder / 'death_teardown.txt').read_text(), 'True')

    def test_import_and_invalid_launch_do_not_initialize_a_process_group(self):
        self.assertFalse(dist.is_initialized())
        with patch.dict('os.environ', dict(RANK='0'), clear=True):
            with self.assertRaisesRegex(ValueError, 'together'):
                with distributed_session():
                    pass
        with self.assertRaises(ValueError):
            DistributedConfig(numerics='unknown').validate()
        with self.assertRaisesRegex(ValueError, 'Enter distributed_session'):
            DistributedTrainer(build_gpt(model_spec()))
        with patch.dict('os.environ', dict(RANK='0', LOCAL_RANK='0', WORLD_SIZE='2'), clear=True):
            with self.assertRaisesRegex(ValueError, 'single-device'):
                Trainer(build_gpt(model_spec()))
        self.assertFalse(dist.is_initialized())


if __name__ == '__main__':
    unittest.main()
