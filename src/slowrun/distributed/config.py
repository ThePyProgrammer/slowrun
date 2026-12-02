"""Explicit source-runner choices; no distributed side effects at import."""

from dataclasses import dataclass
import math

SOURCE_COMMIT = 'ee822184ef48d5dc7390f717fe61ae4df32f0526'
SOURCE_SHA256 = 'c62b0dc1c0dff102ec2bce38f052720ac1331a8f83bb3ebaaf87b4f22123c586'


@dataclass(frozen=True)
class DistributedConfig:
    numerics: str = 'source'
    normalization: str = 'source_rank_mean'
    seed: int = 42
    timeout_seconds: float = 30.0
    meta_step_schedule: str = 'constant'

    def validate(self):
        if (
            self.numerics not in ('source', 'fp32_reference')
            or self.normalization not in ('source_rank_mean', 'global_valid_tokens')
            or type(self.seed) is not int or not 0 <= self.seed < 2 ** 63
            or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0
            or self.meta_step_schedule not in ('constant', 'lr')
        ):
            raise ValueError(
                'Invalid distributed numerics, normalization, seed, timeout or meta schedule'
            )
        return self
