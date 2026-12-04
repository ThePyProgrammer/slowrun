"""Exact two-rank source-stream continuation through a fresh process group."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist

from slowrun import build_gpt, specs as S
from slowrun.distributed import (
    DistributedConfig, DistributedError, DistributedTrainer, SourcePackedStream, distributed_session
)
from slowrun.studies.__main__ import diagnostic_protocol
from test_distributed import launch_workers

ROOT = Path(__file__).resolve().parents[1]


def assert_exact(expected, actual):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            assert_exact(value, actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_exact(left, right)
    else:
        assert expected == actual, (expected, actual)


def resume_worker(rank, folder):
    torch.set_num_threads(1)
    folder = Path(folder)
    protocol, datasets, _ = diagnostic_protocol(ROOT)
    model_spec = S.from_dict(protocol.to_dict()['model'])
    model_spec = replace(
        model_spec,
        block=replace(model_spec.block, stochastic_depth=S.StochasticDepth(max_rate=0.2))
    )
    from slowrun.studies.protocol import training_from_dict
    training = replace(training_from_dict(protocol.to_dict()['training']), epochs=3, ema_every=2)
    config = DistributedConfig(numerics='fp32_reference')

    def stream(shuffle=True):
        return SourcePackedStream(
            datasets['train'].payload,
            2,
            16,
            rank=rank,
            world_size=2,
            doc_shuffle=shuffle,
            vocab_size=256
        )

    def session(name):
        return distributed_session(
            device='cpu',
            rank=rank,
            world_size=2,
            local_rank=rank,
            init_method=(folder / name).as_uri()
        )

    for shuffle in (False, True):
        with session(f'initial-{shuffle}'):
            torch.manual_seed(81)
            full = DistributedTrainer(build_gpt(model_spec), training, config=config)
            expected = full.fit(stream(shuffle))
            rng = torch.get_rng_state()

            torch.manual_seed(81)
            partial = DistributedTrainer(build_gpt(model_spec), training, config=config)
            first_stream = stream(shuffle)
            first = partial.fit(first_stream, max_steps=4)
            checkpoint = folder / f'checkpoint-{shuffle}'
            partial.save_checkpoint(checkpoint, stream=first_stream)

        with session(f'continuation-{shuffle}'):
            torch.manual_seed(12)
            resumed = DistributedTrainer(build_gpt(model_spec), training, config=config)
            before = {name: value.clone() for name, value in resumed.model.state_dict().items()}
            with unittest.TestCase().assertRaisesRegex(DistributedError, 'source stream'):
                resumed.load_checkpoint(checkpoint, stream=stream(not shuffle))
            assert_exact(before, resumed.model.state_dict())

            continuation = stream(shuffle)
            resumed.load_checkpoint(checkpoint, stream=continuation)
            second = resumed.fit(continuation, resume=True)
            assert_exact(expected.history, first.history + second.history)
            assert_exact(full.model.state_dict(), resumed.model.state_dict())
            assert_exact(full.optimizer.state_dict(), resumed.optimizer.state_dict())
            assert_exact(full.parameter_averages(), resumed.parameter_averages())
            assert_exact(rng, torch.get_rng_state())


@unittest.skipUnless(dist.is_gloo_available(), 'CPU/Gloo unavailable')
class DistributedResumeTests(unittest.TestCase):

    def test_resume_matches_weights_rng_schedule_and_averages_bitwise(self):
        with tempfile.TemporaryDirectory() as temp:
            launch_workers(resume_worker, Path(temp), timeout=120)
