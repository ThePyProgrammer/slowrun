"""CPU checks for the reusable Tiny Track helpers; no data downloads required."""

import contextlib
import io
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from slowrun.training.averaging import (
    ParameterEMA,
    average_checkpoints,
    load_parameters,
    parameter_snapshot,
)
from slowrun.data import ChunkedDataLoader, PackedData
from slowrun.runtime.distributed import get_dist_info, gradient_accumulation_steps, print0
from slowrun.evaluation import LossMetrics, evaluate_batches, token_byte_counts
from slowrun.nn import apply_rotary, flash_attn_func, rms_norm
from slowrun.data.io import load_tensors, sha256_file
from slowrun.runtime.logging import DummyWandb, TeeStream, resolve_run_dir
from slowrun.training.losses import shared_mtp_loss
from slowrun.training.meta import split_episode, temporary_adaptation
from slowrun.training.optim import MuonAdamW
from slowrun.qlabs import TinyConfig
from slowrun.qlabs import candidate
from slowrun.training.schedules import (
    build_iteration_schedule,
    get_scheduled_iterations,
    iteration_schedule_counts,
    learning_rate_multiplier,
    mtp_schedule,
    muon_momentum,
    schedule,
)


def save_tensor_data(data, path):
    # A Python file object also works with restricted native file writers.
    with Path(path).open("wb") as file:
        torch.save(data, file)


class DataTests(unittest.TestCase):

    def setUp(self):
        self.cfg = TinyConfig(sequence_len=4, device_batch_size=2, vocab_size=128)
        self.data = dict(tokens=torch.arange(120), doc_starts=torch.tensor([0, 17, 53, 99]))

    def test_packing_shifts_targets_and_repeats_validation(self):
        loader = PackedData(self.data, self.cfg, False)
        first, second = list(loader.batches()), list(loader.batches())
        self.assertEqual(len(first), 12)
        for (x, y), (again, _) in zip(first, second):
            torch.testing.assert_close(y, x + 1)
            torch.testing.assert_close(x, again)

    def test_document_shuffle_is_deterministic_and_rank_shards_do_not_overlap(self):
        loaders = [
            PackedData(self.data, self.cfg, True, rank=rank, world_size=2) for rank in range(2)
        ]
        clones = [
            PackedData(self.data, self.cfg, True, rank=rank, world_size=2) for rank in range(2)
        ]
        for epoch in (1, 2, 3):
            rank_rows = []
            for loader, clone in zip(loaders, clones):
                batches, reference = list(loader.batches(epoch)), list(clone.batches(epoch))
                self.assertEqual(len(batches), 6)
                for (x, _), (expected, _) in zip(batches, reference):
                    torch.testing.assert_close(x, expected)
                rank_rows.append({tuple(row.tolist()) for x, _ in batches for row in x})
            self.assertFalse(rank_rows[0] & rank_rows[1])
        with self.assertRaises(ValueError):
            list(loaders[0].batches(1))

    def test_rejects_invalid_boundaries_and_empty_shards(self):
        with self.assertRaises(ValueError):
            PackedData(dict(self.data, doc_starts=torch.tensor([0, 17, 17])), self.cfg, False)
        with self.assertRaises(ValueError):
            PackedData(self.data, self.cfg, False, world_size=100)

    def test_old_chunk_cache_skips_padding_and_shards_batches(self):
        rows = torch.arange(40).view(8, 5)
        cache = dict(
            chunks=[rows[:4].reshape(-1), rows[4:].reshape(-1)],
            valid_counts=[4, 2],
            batch_size=4,
            sequence_size=5
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "chunks.pt"
            save_tensor_data(cache, path)
            rank0 = ChunkedDataLoader(path, 1, 4, rank=0, world_size=2)
            rank1 = ChunkedDataLoader(path, 1, 4, rank=1, world_size=2)
            self.assertEqual(rank0.num_steps, 3)
            seen = []
            for _ in range(3):
                for loader in (rank0, rank1):
                    x, y, epoch = next(loader)
                    self.assertEqual(epoch, 1)
                    torch.testing.assert_close(y, x + 1)
                    seen.append(x[0, 0].item())
            self.assertEqual(seen, [0, 5, 10, 15, 20, 25])
            self.assertEqual(next(rank0)[2], 2)


class ScheduleTests(unittest.TestCase):

    def test_warmup_hold_and_final_lr(self):
        kwargs = dict(warmup_ratio=0.1, warmdown_ratio=0.2, final_fraction=0.1)
        for step, expected in ((0, 0.1), (9, 1), (80, 1), (90, 0.55), (100, 0.1), (101, 0.1)):
            self.assertAlmostEqual(learning_rate_multiplier(step, 100, **kwargs), expected)
        self.assertAlmostEqual(muon_momentum(0), 0.85)
        self.assertAlmostEqual(muon_momentum(300), 0.95)
        self.assertAlmostEqual(muon_momentum(1000), 0.95)

    def test_recurrence_changes_at_the_transition(self):
        recipe = build_iteration_schedule("late-transition", 1, 3, 16, 0.25)
        self.assertEqual(iteration_schedule_counts(recipe), (1, 3))
        self.assertEqual(get_scheduled_iterations(recipe, 74, 100), 1)
        self.assertEqual(get_scheduled_iterations(recipe, 75, 100), 3)
        self.assertEqual(recipe.avg_iterations, 1.5)
        for ratio, expected in ((0, 1), (1, 3)):
            recipe = build_iteration_schedule("late-transition", 1, 3, 16, ratio)
            self.assertEqual(get_scheduled_iterations(recipe, 0, 100), expected)
        with self.assertRaises(ValueError):
            build_iteration_schedule("typo", 1, 2, 16, 0.3)

    def test_weight_decay_boundaries_and_mtp_annealing(self):
        cfg = TinyConfig(swa_last_epochs=0)
        for step, expected in ((0, 0.8), (20, 0.8), (80, 0.1), (150, 0.93)):
            self.assertAlmostEqual(schedule(cfg, step, 150, 10)[1], expected)
        cfg = replace(cfg, mtp_predict=4)

        self.assertEqual(mtp_schedule(cfg, 0, 100), [1, 0.5, 0.25, 0.125])
        self.assertEqual(mtp_schedule(cfg, 100, 100), [1, 0, 0, 0])
        middle = mtp_schedule(cfg, 30, 100)
        self.assertGreater(middle[1], middle[2])
        self.assertEqual(middle[3], 0)


class TensorFunctionTests(unittest.TestCase):

    def test_attention_causal_local_and_grouped_queries_against_manual_softmax(self):
        torch.manual_seed(10)
        for tq, tk, heads, kv_heads, causal, window in (
            (4, 4, 2, 2, True, (-1, -1)),
            (4, 4, 4, 2, True, (1, 0)),
            (1, 5, 2, 2, True, (2, 0)),
            (2, 5, 2, 2, True, (-1, -1)),
            (4, 4, 2, 2, False, (-1, -1)),
            (4, 4, 2, 2, False, (1, 1)),
        ):
            q = torch.randn(1, tq, heads, 4, dtype=torch.float64)
            k, v = (torch.randn(1, tk, kv_heads, 4, dtype=torch.float64) for _ in range(2))
            keys, values = (
                x.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2) for x in (k, v)
            )
            # [batch, query_heads, query_time, key_time]; explicit GQA replication above.
            logits = q.transpose(1, 2) @ keys.mT / 2
            for row in range(tq):
                for column in range(tk):
                    distance = column - (tk - tq + row)
                    allowed = (not causal or distance <= 0)
                    allowed &= window[0] < 0 or distance >= -window[0]
                    allowed &= window[1] < 0 or distance <= window[1]
                    if not allowed:
                        logits[:, :, row, column] = -torch.inf
            expected = (logits.softmax(-1) @ values).transpose(1, 2)
            torch.testing.assert_close(flash_attn_func(q, k, v, causal, window), expected)

    def test_mtp_matches_explicit_shifted_cross_entropies_and_gradients(self):
        torch.manual_seed(12)
        logits = torch.randn(2, 3, 7, requires_grad=True)
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]])
        flat = logits.view(-1, 7)
        expected = (
            F.cross_entropy(flat, targets.flatten(), reduction="sum")
            + 0.5 * F.cross_entropy(flat[:-1], targets.flatten()[1:], reduction="sum")
            + 0.25 * F.cross_entropy(flat[:-2], targets.flatten()[2:], reduction="sum")
        ) / 6
        actual = shared_mtp_loss(logits, targets, [1, 0.5, 0.25])

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits, retain_graph=True)[0],
            torch.autograd.grad(expected, logits)[0]
        )

    def test_rotary_identity_and_norm(self):
        x = torch.randn(2, 3, 8)
        torch.testing.assert_close(apply_rotary(x, torch.ones(4), torch.zeros(4)), x)
        torch.testing.assert_close(rms_norm(x).square().mean(-1), torch.ones(2, 3))


class OptimizerAndAveragingTests(unittest.TestCase):

    def test_adamw_matches_torch_and_unused_parameters_do_not_decay(self):
        first = nn.Parameter(torch.tensor([1., 2.]))
        second = nn.Parameter(first.detach().clone())
        unused = nn.Parameter(torch.tensor([3.]))
        ours = MuonAdamW(
            [
                dict(
                    kind="adamw",
                    params=[first, unused],
                    lr=0.01,
                    weight_decay=0.2,
                    betas=(0.8, 0.95)
                )
            ]
        )
        reference = torch.optim.AdamW(
            [second], lr=0.01, weight_decay=0.2, betas=(0.8, 0.95), eps=1e-10
        )
        for gradient in (torch.tensor([0.5, -1.]), torch.tensor([-0.25, 2.])):
            first.grad, second.grad = gradient.clone(), gradient.clone()
            ours.step()
            reference.step()
            torch.testing.assert_close(first, second)

        self.assertEqual(unused.item(), 3)
        self.assertNotIn(unused, ours.state)

    def test_muon_zero_gradients_and_closure(self):
        matrix = nn.Parameter(torch.ones(4, 2))
        opt = MuonAdamW(
            [dict(kind="muon", params=[matrix], lr=0.01, weight_decay=0.2, momentum=0.95)],
            row_equilibrate=True
        )
        matrix.grad = torch.zeros_like(matrix)
        opt.step()

        self.assertTrue(torch.isfinite(matrix).all())
        before = matrix.detach().clone()

        def closure():
            opt.zero_grad()
            loss = matrix.square().sum()
            loss.backward()
            return loss

        self.assertGreater(opt.step(closure).item(), 0)
        self.assertFalse(torch.equal(before, matrix))
        self.assertTrue(opt.param_groups[0]["row_equilibrate"])

    def test_optimizer_accepts_group_and_parameter_generators(self):
        model = nn.Linear(2, 2, bias=False)
        groups = (
            dict(kind="muon", params=model.parameters(), lr=0.01, weight_decay=0.1, momentum=0.95)
            for _ in range(1)
        )
        optimizer = MuonAdamW(groups)
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()

        self.assertIn(model.weight, optimizer.state)

    def test_ema_bias_correction_snapshots_and_recency_average(self):
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
        ema = ParameterEMA(model, beta=0.5)

        self.assertIsNone(ema.corrected())
        ema.update(model)
        self.assertEqual(ema.corrected()["weight"].item(), 2)
        first = parameter_snapshot(model)
        with torch.no_grad():
            model.weight.fill_(4)
        ema.update(model)
        self.assertAlmostEqual(ema.corrected()["weight"].item(), 10 / 3, places=6)
        self.assertEqual(first["weight"].item(), 2)
        second = parameter_snapshot(model)
        with tempfile.TemporaryDirectory() as temporary:
            paths = [Path(temporary) / name for name in ("a.pt", "b.pt")]
            for path, weights in zip(paths, (first, second)):
                save_tensor_data(weights, path)
            averaged = average_checkpoints(iter(paths))
        load_parameters(model, averaged)
        self.assertAlmostEqual(model.weight.item(), 10 / 3, places=6)
        with self.assertRaises(ValueError):
            average_checkpoints([])

    def test_incompatible_snapshot_is_rejected_before_loading_any_parameter(self):
        model = nn.Linear(2, 2)
        before = parameter_snapshot(model)
        bad = dict(weight=torch.zeros_like(model.weight), bias=torch.zeros(3))
        with self.assertRaises(ValueError):
            load_parameters(model, bad)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_temporary_adaptation_restores_parameters_after_error(self):
        param = nn.Parameter(torch.tensor([3., 4.]))
        param.grad = torch.tensor([3., 4.])
        before = param.detach().clone()
        with self.assertRaises(RuntimeError):
            with temporary_adaptation([param], 2) as applied:
                self.assertTrue(applied)
                torch.testing.assert_close((before - param).norm(), torch.tensor(2.))
                raise RuntimeError("query failure")

        torch.testing.assert_close(param, before, rtol=0, atol=0)

    def test_split_episode_handles_a_boundary_inside_a_microbatch(self):
        pairs = [
            (torch.arange(6).view(3, 2), torch.ones(3, 2)),
            (torch.arange(4).view(2, 2), torch.ones(2, 2))
        ]
        support, query = split_episode(pairs)

        self.assertEqual(sum(x.size(0) for x, _ in support), 2)
        self.assertEqual(sum(x.size(0) for x, _ in query), 3)
        torch.testing.assert_close(
            torch.cat([x for x, _ in support + query]), torch.cat([x for x, _ in pairs])
        )


class EvaluationAndRuntimeTests(unittest.TestCase):

    def test_bos_counts_for_ce_but_not_bpb_and_ignored_targets_are_excluded(self):
        metrics = LossMetrics()
        metrics.update(
            torch.tensor([100., 2., 3., 900.]), torch.tensor([0, 1, 2, -1]),
            torch.tensor([0, 2, 1])
        )
        result = metrics.compute()

        self.assertEqual(result["evaluated_tokens"], 3)
        self.assertEqual(result["evaluated_bytes"], 3)
        self.assertEqual(result["val_loss"], 35)
        self.assertAlmostEqual(result["val_bpb"], 5 / (math.log(2) * 3))

    def test_evaluation_restores_mode_when_model_raises(self):

        class BrokenModel(nn.Module):

            def forward(self, x, y, **kwargs):
                self.was_eval = not self.training
                raise RuntimeError("evaluation failure")

        model = BrokenModel()
        batch = (torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.long))
        with self.assertRaises(RuntimeError):
            evaluate_batches(model, [batch], torch.ones(2), device="cpu")

        self.assertTrue(model.was_eval)
        self.assertTrue(model.training)

    def test_upstream_model_signature_and_epoch_batches(self):

        class Model(nn.Module):

            def forward(self, x, y, loss_reduction):
                self.requested_reduction = loss_reduction
                return torch.ones_like(y, dtype=torch.float32)

        model = Model().eval()
        batches = [(torch.ones(1, 2), torch.ones(1, 2, dtype=torch.long), 1)]
        result = evaluate_batches(
            model, batches, torch.ones(2), device="cpu", loss_keyword="loss_reduction"
        )

        self.assertEqual(result["val_loss"], 1)
        self.assertEqual(model.requested_reduction, "none")
        self.assertFalse(model.training)

    def test_batch_limit_does_not_consume_an_extra_batch(self):

        class Model(nn.Module):

            def forward(self, x, y, **kwargs):
                return torch.ones_like(y, dtype=torch.float32)

        def batches():
            yield torch.ones(1, 2), torch.ones(1, 2, dtype=torch.long)
            raise AssertionError("Evaluator consumed past its batch limit")

        evaluate_batches(Model(), batches(), torch.ones(2), device="cpu", max_batches=1)

    def test_rank_printing_and_global_accumulation(self):
        with patch.dict(os.environ, dict(RANK="1", LOCAL_RANK="1", WORLD_SIZE="2")):
            self.assertEqual(get_dist_info(), (True, 1, 1, 2))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                print0("hidden")
            self.assertEqual(output.getvalue(), "")

        self.assertEqual(gradient_accumulation_steps(64, 2, 4, 2), 4)
        with self.assertRaises(ValueError):
            gradient_accumulation_steps(65, 2, 4, 2)

    def test_logging_io_and_token_byte_table(self):
        first, second = io.StringIO(), io.StringIO()
        stream = TeeStream(first, second)
        self.assertEqual(stream.write("hello"), 5)
        stream.flush()
        self.assertEqual(first.getvalue(), second.getvalue())
        run = DummyWandb()
        run.summary["loss"] = 1
        run.log({"loss": 1})
        run.finish()
        self.assertEqual(
            resolve_run_dir("demo", "output"), ("demo", os.path.join("output", "demo"))
        )

        class Encoder:
            n_vocab = 3

            def decode_single_token_bytes(self, index):
                return b"x" * (index + 1)

        self.assertEqual(token_byte_counts(Encoder(), bos_id=0).tolist(), [0, 2, 3])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tensor.pt"
            save_tensor_data({"x": torch.tensor(2)}, path)
            self.assertEqual(load_tensors(path)["x"].item(), 2)
            self.assertEqual(len(sha256_file(path)), 64)

    def test_candidate_uses_extracted_modules_and_runs_backward(self):
        self.assertIs(candidate.PackedData, PackedData)
        self.assertIs(candidate.shared_mtp_loss, shared_mtp_loss)
        cfg = TinyConfig(
            n_layer=2,
            n_embd=32,
            n_head=4,
            sequence_len=8,
            vocab_size=32,
            device_batch_size=2,
            effective_tokens=32
        )
        torch.manual_seed(42)
        model = candidate.GPT(cfg)
        optimizer = candidate.build_optimizer(model, cfg)
        x, y = torch.randint(32, (2, 8)), torch.randint(32, (2, 8))
        loss = model(x, y, iterations=2, mtp_weights=[1, 0.5])
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
