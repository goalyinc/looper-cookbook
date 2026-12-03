"""DAPO's soft overlong penalty (looper_cookbook/algorithms/length_penalty.py): where it
starts, how it falls, its floor, and which turn it measures."""

from __future__ import annotations

import dataclasses

import pytest

from looper_cookbook.algorithms.length_penalty import LengthPenalty, longest_turn
from looper_cookbook.episode_sessions.base import Episode, StopReason, Turn
from looper_sdk import FinishReason, SampleSequence

# The health recipe's settings: nothing up to 8,192 tokens, -0.5 at 12,288.
PENALTY = LengthPenalty(max_tokens=12288, buffer_tokens=4096, factor=0.5)


def episode(*turn_lengths: int) -> Episode:
    """An episode whose sampled turns have these lengths."""
    turns = tuple(
        Turn(
            context=(1,),
            sequence=SampleSequence(
                token_ids=(5,) * length,
                logprobs=(-0.1,) * length,
                finish_reason=FinishReason.STOP,
            ),
        )
        for length in turn_lengths
    )
    return Episode(turns=turns, reward=1.0, stop_reason=StopReason.ANSWER, messages=(), metrics={})


@pytest.mark.parametrize(
    ("length", "penalty"),
    [
        (0, 0.0),
        (8192, 0.0),
        (9216, -0.125),
        (10240, -0.25),
        (12288, -0.5),
        (20000, -0.5),
    ],
)
def test_the_penalty_falls_in_a_line_over_the_buffer_and_stops_at_its_factor(
    length: int, penalty: float
) -> None:
    assert PENALTY(episode(length)) == pytest.approx(penalty)


def test_it_measures_the_longest_turn() -> None:
    assert longest_turn(episode(100, 10240, 300)) == 10240
    assert PENALTY(episode(100, 10240, 300)) == pytest.approx(-0.25)
    assert longest_turn(episode()) == 0


@pytest.mark.parametrize(
    ("settings", "why"),
    [
        ({"buffer_tokens": 0}, "buffer_tokens must be above 0"),
        ({"buffer_tokens": 20000}, "at most max_tokens"),
        ({"factor": -0.5}, "0 or above"),
        ({"factor": float("nan")}, "finite"),
    ],
)
def test_settings_it_cannot_apply_are_refused(settings: dict, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        LengthPenalty(**{"max_tokens": 12288, "buffer_tokens": 4096, "factor": 0.5, **settings})


def test_a_group_whose_rewards_are_all_equal_gets_no_penalty() -> None:
    long, short = episode(10240), episode(100)
    # Equal rewards: the longer answer would otherwise train on its length alone.
    assert PENALTY.for_group([short, long]) == [0.0, 0.0]
    # Different rewards: each episode gets its own penalty.
    wrong = dataclasses.replace(short, reward=0.0)
    assert PENALTY.for_group([wrong, long]) == [0.0, -0.25]
