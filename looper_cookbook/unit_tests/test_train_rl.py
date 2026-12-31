"""The RL loop's pure parts (looper_cookbook/train_rl.py): its config, how an
evaluation samples, how a step's groups become calls, and what a step reports. The loop itself runs
against a real server (``tests/e2e/test_train_rl.py``)."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from looper_cookbook import train_rl
from looper_cookbook.algorithms.length_penalty import LengthPenalty
from looper_cookbook.episode_sessions.base import Episode, StopReason, Turn
from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
from looper_cookbook.message_formatters.unit_tests import tokenizers
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import judge_counts
from looper_sdk import Dapo, Datum, FinishReason, SampleSequence, SamplingParams, Version

RUN = "run-1"
SAMPLED = SamplingParams(max_tokens=4)


def episode(reward: float, step: int | None = 0, epoch: int = 0, **metrics: float) -> Episode:
    """An episode of one turn, sampled at the run's ``step``."""
    version = None if step is None else Version(run_id=RUN, epoch=epoch, step=step)
    sequence = SampleSequence(
        token_ids=(7, 8), logprobs=(-0.5, -1.0), finish_reason=FinishReason.STOP, version=version
    )
    return Episode(
        turns=(Turn(context=(1, 2, 3), sequence=sequence),),
        reward=reward,
        stop_reason=StopReason.ANSWER,
        messages=(),
        metrics=metrics,
    )


def longer(episode: Episode) -> Episode:
    """``episode`` with one more sampled token in its turn."""
    (turn,) = episode.turns
    sequence = dataclasses.replace(
        turn.sequence,
        token_ids=(*turn.sequence.token_ids, 9),
        logprobs=(*turn.sequence.logprobs, -0.5),
    )
    return dataclasses.replace(episode, turns=(dataclasses.replace(turn, sequence=sequence),))


def group(tokens: int, name: str) -> list[Datum]:
    """Two datums of ``tokens`` tokens between them."""
    half = tokens // 2
    return [
        Datum(tokens=range(half), weights=[0] + [1] * (half - 1), datum_id=f"{name}-{index}")
        for index in range(2)
    ]


@pytest.mark.parametrize(
    "settings,why",
    [
        ({"group_size": 1}, "group_size must be at least 2"),
        ({"params": SamplingParams(max_tokens=4, temperature=0.0)}, "temperature above 0"),
        ({"params": SamplingParams(max_tokens=4, top_p=0.9)}, "top_p 1"),
        ({"max_call_tokens": 0}, "max_call_tokens must be at least 1"),
        ({"eval_every": 0}, "eval_every must be at least 1 step, or None, not 0"),
        ({"save_every": -2}, "save_every must be at least 1 step, or None, not -2"),
    ],
)
def test_a_config_refuses_what_the_loop_cannot_train(settings: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        train_rl.Config(**{"params": SAMPLED, **settings})


def test_a_config_trains_at_any_temperature_above_0() -> None:
    train_rl.Config(params=SamplingParams(max_tokens=4, temperature=0.7))


def test_a_config_takes_either_loss() -> None:
    assert train_rl.Config(params=SAMPLED, loss=Dapo()).loss == Dapo()


def test_an_evaluation_samples_greedily_unless_the_config_says_how() -> None:
    formatter = Qwen3_5MessageFormatter(tokenizers.qwen())
    greedy = train_rl.eval_runtime(train_rl.Config(params=SAMPLED), formatter)
    assert greedy.formatter is formatter
    assert greedy.params == dataclasses.replace(SAMPLED, temperature=0.0)
    own = SamplingParams(max_tokens=16, temperature=0.3)
    config = train_rl.Config(params=SAMPLED, eval_params=own)
    assert train_rl.eval_runtime(config, formatter).params == own


def test_groups_go_whole_into_calls_of_at_most_the_limit() -> None:
    groups = [group(40, "a"), group(40, "b"), group(60, "c"), group(20, "d"), group(20, "e")]
    sent = list(train_rl.calls(groups, 100))
    assert [[datum.datum_id for datum in call] for call in sent] == [
        ["a-0", "a-1", "b-0", "b-1"],
        ["c-0", "c-1", "d-0", "d-1", "e-0", "e-1"],
    ]
    assert all(sum(len(datum.tokens) for datum in call) <= 100 for call in sent)
    # Everything in one call when it fits.
    assert len(list(train_rl.calls(groups, 1_000))) == 1


def test_a_group_larger_than_a_call_is_refused() -> None:
    with pytest.raises(ValueError, match="the group of task 1 holds 60 tokens, over max_call"):
        list(train_rl.calls([group(40, "a"), group(60, "b")], 50))


def test_a_step_reports_its_episodes_means_and_the_groups_that_train() -> None:
    cut = episode(0.0, turns=1.0, truncated=1.0)
    groups = [
        [episode(1.0, turns=1.0, answered=1.0), episode(0.0, turns=3.0, answered=1.0)],
        # Every attempt scored the same: nothing to compare, so it trains nothing.
        [
            dataclasses.replace(cut, stop_reason=StopReason.MAX_TURN_TOKENS),
            dataclasses.replace(cut, stop_reason=StopReason.MAX_EPISODE_TOKENS),
        ],
    ]
    assert train_rl.step_metrics(groups) == {
        "reward": 0.25,
        "turns": 1.5,
        # A metric is a mean over the episodes that report it.
        "answered": 1.0,
        "truncated": 1.0,
        # The share each reason ended: which budget cut off each of the two.
        "stop/answer": 0.5,
        "stop/max_turns": 0.0,
        "stop/max_turn_tokens": 0.25,
        "stop/max_episode_tokens": 0.25,
        "stop/no_answer": 0.0,
        "episodes": 4.0,
        "groups": 2.0,
        "groups_trained": 1.0,
    }


def test_a_step_averages_judge_counts_only_over_episodes_that_report_them() -> None:
    first_try = dataclasses.replace(episode(1.0), metrics=judge_counts(1))
    retried = dataclasses.replace(episode(0.5), metrics=judge_counts(3, 2, http_429=1, http_5xx=1))
    metrics = train_rl.step_metrics([[first_try, retried, episode(0.0)]])
    expected = judge_counts(2, 1, http_429=0.5, http_5xx=0.5)
    assert {name: metrics[name] for name in expected} == expected


# An episode's one turn is 2 tokens: one past where this penalty starts, so -0.25.
PENALTY = LengthPenalty(max_tokens=4, buffer_tokens=4, factor=0.5)


def test_a_step_reports_the_penalty_beside_the_verifiers_reward() -> None:
    groups = [[episode(1.0), episode(0.0)]]
    metrics = train_rl.step_metrics(groups, PENALTY)
    assert metrics["reward"] == 0.5
    assert metrics["length_penalty"] == -0.25
    assert metrics["length_penalized"] == 1.0
    assert "length_penalty" not in train_rl.step_metrics(groups)


class _Done:
    def __init__(self, value: Any = None) -> None:
        self.value = value

    async def result(self) -> Any:
        return self.value


class _Trainer:
    """Keeps what each ``forward_backward`` carried, and steps once."""

    def __init__(self) -> None:
        self.sent: list[Datum] = []

    async def forward_backward(self, data: list[Datum], loss: Any) -> _Done:
        self.sent += data
        return _Done()

    async def optim_step(self) -> _Done:
        return _Done(dataclasses.make_dataclass("Result", ["step"])(step=1))

    async def publish_weights(self) -> _Done:
        return _Done()


async def test_a_step_sends_the_trainer_the_penalized_rewards() -> None:
    trainer = _Trainer()
    config = train_rl.Config(params=SAMPLED, length_penalty=PENALTY)
    await train_rl.train_step(trainer, [[episode(1.0), episode(0.0)]], config, step=0)  # type: ignore[arg-type]
    assert [datum.reward for datum in trainer.sent] == [0.75, -0.25]


def test_the_penalty_reaches_its_full_size_at_the_loops_token_limit() -> None:
    with pytest.raises(
        ValueError, match=r"length_penalty.max_tokens is 2 and params.max_tokens is 4"
    ):
        train_rl.Config(
            params=SAMPLED, length_penalty=LengthPenalty(max_tokens=2, buffer_tokens=1, factor=0.5)
        )


async def test_a_group_whose_rewards_are_all_equal_gets_no_length_penalty() -> None:
    """Two correct answers, one of them longer: penalized, the group would train on
    length alone. Its rewards stay equal, so it trains nothing, and the step reports
    no penalty for it."""
    trainer = _Trainer()
    config = train_rl.Config(params=SAMPLED, length_penalty=PENALTY)
    long = longer(episode(1.0))
    await train_rl.train_step(trainer, [[episode(1.0), long]], config, step=0)  # type: ignore[arg-type]
    assert [datum.reward for datum in trainer.sent] == [1.0, 1.0]
    metrics = train_rl.step_metrics([[episode(1.0), long]], PENALTY)
    assert (metrics["length_penalty"], metrics["length_penalized"]) == (0.0, 0.0)


def test_a_steps_version_is_the_oldest_of_its_turns() -> None:
    assert train_rl.oldest([episode(1, step=4), episode(1, step=3)]) == Version(
        run_id=RUN, epoch=0, step=3
    )
    # A later epoch is newer, whatever its step.
    assert train_rl.oldest([episode(1, step=9), episode(1, step=2, epoch=1)]) == Version(
        run_id=RUN, epoch=0, step=9
    )
    with pytest.raises(ValueError, match="names no version"):
        train_rl.oldest([episode(1, step=None)])
