"""DAPO's soft overlong penalty (Yu et al., 2025, Section 3.4): a cut in the reward
of an episode whose longest turn nears its token limit.

A turn of up to ``max_tokens - buffer_tokens`` tokens is not penalized. From
there, the penalty falls in a straight line to ``-factor`` at ``max_tokens``,
and stays there beyond it::

    excess = length - (max_tokens - buffer_tokens)
    penalty = max(-factor, min(0, -excess / buffer_tokens * factor))

``length`` is the episode's longest sampled turn, its reasoning included.
The RL loops add the penalty to each episode's reward before it trains
(``train_rl.Config.length_penalty``), a group at a time
(``LengthPenalty.for_group``), so a group whose verifier rewards are all
equal gets none. The penalty is added where the episode's datum is made, so
the reward the step reports stays the verifier's.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

from looper_cookbook.episode_sessions.base import Episode

__all__ = ["LengthPenalty", "longest_turn"]


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class LengthPenalty:
    """The penalty for an episode's longest turn.

    Attributes:
        max_tokens: Where the penalty reaches ``-factor``: the sampler's
            ``max_tokens`` for a turn, so a turn cut off at the limit gets
            the whole penalty.
        buffer_tokens: How many tokens before ``max_tokens`` the penalty
            starts.
        factor: The largest penalty, at ``max_tokens`` and beyond.
    """

    max_tokens: int
    buffer_tokens: int
    factor: float

    def __post_init__(self) -> None:
        if not 0 < self.buffer_tokens <= self.max_tokens:
            raise ValueError(
                f"buffer_tokens must be above 0 and at most max_tokens ({self.max_tokens}), "
                f"not {self.buffer_tokens}"
            )
        if isinstance(self.factor, bool) or not math.isfinite(self.factor) or self.factor < 0:
            raise ValueError(f"factor must be a finite number, 0 or above, not {self.factor}")

    def __call__(self, episode: Episode) -> float:
        """The penalty, between ``-factor`` and 0, added to the episode's
        reward."""
        excess = longest_turn(episode) - (self.max_tokens - self.buffer_tokens)
        return max(-self.factor, min(0.0, -excess / self.buffer_tokens * self.factor))

    def for_group(self, group: Sequence[Episode]) -> list[float]:
        """Each of a group's episodes' penalty, in order; 0 for every one
        when the group's verifier rewards are all equal. Such a group compares
        nothing, and with the penalty it would train on length alone: GRPO
        divides by the group's spread, so a 0.01 penalty would count as much
        as a wrong answer. DAPO's dynamic sampling drops such a group."""
        if len({episode.reward for episode in group}) <= 1:
            return [0.0] * len(group)
        return [self(episode) for episode in group]


def longest_turn(episode: Episode) -> int:
    """The tokens of the episode's longest sampled turn; 0 when it has none."""
    return max((len(turn.sequence.token_ids) for turn in episode.turns), default=0)
