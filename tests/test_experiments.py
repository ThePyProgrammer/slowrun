"""Checkpoints, optional backend contracts, adapters, and prediction mixtures."""

from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from slowrun import build_gpt, recipes, specs as S
from slowrun.backends import FlashAttention3
from slowrun.backends.fp8 import FP8SharedHeadMTP
from slowrun.evaluation import evaluate_documents, evaluate_model, evaluate_soup
from slowrun.experiment import EvaluationSpec
from slowrun.models.checkpoint import load_model, save_model
from slowrun.training import Trainer, TrainingSpec
from slowrun.training.adapters import lora_adapters
from slowrun.training.averaging import parameter_snapshot
from slowrun.training.soup import TrajectorySoup
from slowrun.data import ChunkedDataLoader


def setUpModule():
    global _threads
    _threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_threads)


def model_spec(**kwargs):
    return S.GPT(
        vocab_size=17,
        width=16,
        depth=2,
        context_length=8,
        block=S.Block(attention=S.Attention(heads=2)),
        **kwargs
    )


def toy_soup():
    return dict(
        horizon=2,
        blocks=[dict(start=1, stop=2, basis=[[1., 0.], [0., 1.]])],
        members=[dict(name='first', coef=[[1., 0.]]),
                 dict(name='second', coef=[[0., 1.]])],
        weights=[0.25, 0.75]
    )


class PersistenceTests(unittest.TestCase):

    def test_model_checkpoint_reconstructs_spec_weights_and_ties(self):
        model = build_gpt(model_spec(tie_embeddings=True)).eval()
        x = torch.randint(17, (2, 8))
        expected = model(x)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.pt'
            save_model(path, model, metadata={'label': 'test'})
            restored = load_model(path).eval()

        self.assertEqual(restored.spec, model.spec)
        self.assertIs(restored.embedding.weight, restored.head.weight)
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)

    def test_checkpoint_preserves_explicit_parameter_dtype(self):
        model = build_gpt(model_spec(), dtype=torch.float64).eval()
        tokens = torch.randint(17, (1, 8))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'double.pt'
            save_model(path, model)
            restored = load_model(path).eval()

        self.assertEqual(next(restored.parameters()).dtype, torch.float64)
        torch.testing.assert_close(restored(tokens), model(tokens), rtol=0, atol=0)

    def test_optional_gpu_backends_fail_explicitly_on_cpu(self):
        q = torch.ones(1, 2, 2, 8)
        with self.assertRaisesRegex(RuntimeError, 'Hopper'):
            FlashAttention3()(q, q, q)
        model = build_gpt(model_spec())
        tokens = torch.zeros(1, 8, dtype=torch.long)
        with self.assertRaisesRegex(RuntimeError, 'Hopper'):
            FP8SharedHeadMTP((1., 0.5))(model, tokens, tokens)

    def test_frozen_soup_resources_match_the_archived_sources(self):
        root = Path(__file__).resolve().parents[1]
        for number in (102, 105):
            recipe = recipes.get(f'tiny_pr_{number}')
            source = root / 'scripts' / recipe.source['directory'] / 'soup.json'
            self.assertEqual(recipe.soup_spec(), json.loads(source.read_bytes()))
            self.assertEqual(len(recipe.soup_spec()['members']), 6 if number == 102 else 19)


class AdapterTests(unittest.TestCase):

    def test_adapters_use_the_normal_forward_and_restore_modules_after_error(self):
        model = build_gpt(model_spec()).eval()
        x = torch.randint(17, (2, 8))
        expected = model(x).detach()
        originals = list(model.parameters())
        flags = [p.requires_grad for p in originals]
        rng = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with lora_adapters(model, rank=2) as parameters:
                self.assertTrue(all(not p.requires_grad for p in originals))
                torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
                optimizer = torch.optim.AdamW(parameters, lr=0.1)
                F.cross_entropy(model(x).flatten(0, 1), x.flatten()).backward()
                optimizer.step()
                self.assertFalse(torch.equal(model(x), expected))
                raise RuntimeError('deliberate')

        self.assertEqual([id(p) for p in model.parameters()], [id(p) for p in originals])
        self.assertEqual([p.requires_grad for p in originals], flags)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)

    def test_strided_and_ttt_count_every_target_and_preserve_base_parameters(self):
        model = build_gpt(model_spec())
        documents = [torch.arange(12) % 17, torch.arange(7) % 17]
        before = parameter_snapshot(model)
        for mode in ('strided', 'ttt'):
            result = evaluate_documents(
                model, documents, torch.ones(17, dtype=torch.long),
                EvaluationSpec(mode=mode, stride=3, lora_rank=2)
            )
            self.assertEqual(result['evaluated_tokens'], 17)
            self.assertEqual(result['evaluation_mode'], mode)
            self.assertTrue(model.training)
            for name, value in model.named_parameters():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_ttt_is_independent_of_document_order(self):
        model = build_gpt(model_spec()).eval()
        documents = [torch.arange(12) % 17, (torch.arange(9) + 5) % 17]
        policy = EvaluationSpec(mode='ttt', stride=3, lora_rank=2)
        first = evaluate_documents(model, documents, torch.ones(17, dtype=torch.long), policy)
        second = evaluate_documents(
            model, reversed(documents), torch.ones(17, dtype=torch.long), policy
        )

        self.assertAlmostEqual(first['val_loss'], second['val_loss'], places=6)
        self.assertFalse(model.training)


class MixtureTests(unittest.TestCase):

    def test_block_sketch_matches_direct_parameters_and_probability_mixture(self):
        torch.manual_seed(42)
        model = build_gpt(model_spec()).eval()
        x, y = torch.randint(17, (1, 8)), torch.randint(17, (1, 8))
        soup = TrajectorySoup(toy_soup(), model)
        losses = []
        for step in (1, 2):
            if step == 2:
                with torch.no_grad():
                    model.head.weight.normal_(std=0.1)
            losses.append(
                F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='none').detach()
            )
            soup.update(step)
        live = parameter_snapshot(model)
        model.train()
        result = evaluate_soup(model, soup, [(x, y)], torch.ones(17, dtype=torch.long))
        expected = -torch.logsumexp(
            torch.log(torch.tensor([0.25, 0.75]))[:, None] - torch.stack(losses), dim=0
        )

        self.assertAlmostEqual(result['val_loss'], expected.mean().item(), places=6)
        self.assertEqual(result['evaluation_mode'], 'probability_mixture')
        self.assertTrue(model.training)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, live[name], rtol=0, atol=0)

    def test_frozen_horizon_and_update_order_are_enforced(self):
        model = build_gpt(model_spec())
        soup = TrajectorySoup(toy_soup(), model)
        with self.assertRaises(ValueError):
            soup.update(2)
        with self.assertRaises(ValueError):
            soup.load_member(0)
        batches = [(torch.zeros(1, 8, dtype=torch.long), torch.zeros(1, 8, dtype=torch.long))]
        with self.assertRaisesRegex(ValueError, 'horizon'):
            Trainer(model, TrainingSpec(epochs=1), soup=soup).fit(batches)

    def test_validation_passes_metadata_and_restores_training_mode(self):
        model = build_gpt(model_spec())
        batch = dict(
            tokens=torch.zeros(1, 8, dtype=torch.long),
            targets=torch.ones(1, 8, dtype=torch.long),
            document_ids=torch.zeros(1, 8, dtype=torch.long),
            loss_mask=torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]])
        )
        result = evaluate_model(model, [batch], torch.ones(17, dtype=torch.long))

        self.assertEqual(result['evaluated_tokens'], 2)
        self.assertTrue(model.training)


class IntegrationTests(unittest.TestCase):

    def test_legacy_infinite_loader_is_bounded_at_each_training_epoch(self):
        rows = torch.arange(45).view(9, 5) % 17
        cache = dict(chunks=[rows.flatten()], valid_counts=[9], batch_size=9, sequence_size=5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'legacy.pt'
            with path.open('wb') as file:
                torch.save(cache, file)
            loader = ChunkedDataLoader(path, 2, 4)
            model = build_gpt(replace(model_spec(), context_length=4))
            result = Trainer(model, TrainingSpec(epochs=2, accumulation_steps=3)).fit(loader)

        self.assertEqual(result.steps, 4)
        self.assertEqual([entry['tokens'] for entry in result.history], [24, 8, 24, 8])

    def test_validation_accepts_reusable_list_batches(self):
        model = build_gpt(model_spec())
        batches = [(torch.zeros(1, 8, dtype=torch.long), torch.ones(1, 8, dtype=torch.long))]
        result = Trainer(model, TrainingSpec(
            epochs=1
        )).fit(batches, validation=batches, byte_counts=torch.ones(17, dtype=torch.long))

        self.assertEqual(len(result.validation), 1)


if __name__ == '__main__':
    unittest.main()
