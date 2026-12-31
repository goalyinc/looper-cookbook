"""The health recipe's training reward: ``HealthTrainJudge``'s rubric grading,
and ``SelfTalkGate``'s check in front of it."""

from __future__ import annotations

import asyncio
import dataclasses
from collections import Counter
from collections.abc import Sequence

import httpx
import pytest

from looper_cookbook.environments.base import Environment
from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.base import Score, Verifier
from looper_cookbook.verifiers.llm_judge import base as llm_judge
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError
from looper_cookbook.verifiers.llm_judge.health_train import (
    HealthTrainJudge,
    SelfTalkGate,
    health_train_reward,
    self_talk_verdict,
)
from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import JudgeAPI, judge_counts

MESSAGES = [
    {"role": "user", "content": "How long should I ice a sprain?"},
    {
        "role": "assistant",
        "reasoning_content": "Let me now construct the final answer.",
        "content": "Ice it for 15 to 20 minutes at a time.",
    },
]
PASS = "Verdict: PASS\nViolations:\nNone"
FAIL = 'Verdict: FAIL\nViolations:\n- "Okay, ready to formulate the final answer." — Category 1'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_judge, "_backoff", lambda attempt, last: 0.0)


@dataclasses.dataclass
class Then(Verifier):
    """A verifier that gives one score, and counts its calls."""

    score: Score
    calls: int = 0

    async def verify(self, messages: Sequence[Message], environment: Environment | None) -> Score:
        self.calls += 1
        return self.score


@pytest.mark.parametrize(
    "reply,passed",
    [
        (PASS, True),
        (FAIL, False),
        # Markdown around the verdict.
        ('**Verdict:** **FAIL**\nViolations:\n* "Final check" - **Category 3**', False),
        ("The judge's thoughts.\n\nverdict: pass", True),
    ],
)
def test_the_judges_reply_is_read(reply: str, passed: bool) -> None:
    assert self_talk_verdict(reply) is passed


def test_a_reply_without_a_verdict_cant_be_read() -> None:
    with pytest.raises(ValueError, match="no 'Verdict: PASS' or 'Verdict: FAIL'"):
        self_talk_verdict("It looks fine to me.")


async def test_a_pass_with_a_non_judge_keeps_its_score_and_counts_only_the_gate() -> None:
    then = Then(Score(reward=0.75, metrics={"criteria_met": 0.5}))
    gate = SelfTalkGate(JudgeAPI("unclear", PASS).client(), then)
    score = await gate.verify(MESSAGES, None)
    assert score == Score(
        reward=0.75, metrics={"criteria_met": 0.5, "self_talk": 0.0, **judge_counts(2, 1)}
    )
    assert then.calls == 1


async def test_a_rejection_drops_even_a_finished_rubrics_score_and_counts() -> None:
    then = Then(Score(reward=1.0, metrics={"criteria_met": 1.0, **judge_counts(2, 1, http_5xx=1)}))
    gate = SelfTalkGate(JudgeAPI(httpx.Response(429), FAIL).client(), then)
    score = await gate.verify(MESSAGES, None)
    assert then.calls == 1
    assert score == Score(reward=0.0, metrics={"self_talk": 1.0, **judge_counts(2, 1, http_429=1)})


class Waiting(Verifier):
    """A rubric that starts, then waits until it's let go, or forever."""

    def __init__(self, error: Exception | None = None) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False
        self.error = error

    async def verify(self, messages: Sequence[Message], environment: Environment | None) -> Score:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.error is not None:
            raise self.error
        return Score(reward=0.5)


class Check:
    """A self-talk judge that answers only once the rubric has started."""

    def __init__(self, rubric: Waiting, reply: str) -> None:
        self.rubric = rubric
        self.reply = reply

    async def ask(self, messages: list, read, *, counts: Counter[str]):  # noqa: ANN001, ANN201
        await self.rubric.started.wait()
        self.rubric.release.set()
        return read(self.reply)


async def test_the_rubric_is_graded_while_the_check_runs() -> None:
    rubric = Waiting()
    gate = SelfTalkGate(Check(rubric, PASS), rubric)  # type: ignore[arg-type]
    # Graded one after the other, the check would wait forever for the rubric to start.
    score = await asyncio.wait_for(gate.verify(MESSAGES, None), timeout=5)
    assert score == Score(reward=0.5, metrics={"self_talk": 0.0, **judge_counts(0)})


async def test_a_failed_check_cancels_the_rubrics_grading() -> None:
    rubric = Waiting()
    rubric.release = asyncio.Event()  # never set: the rubric would wait forever

    class Fails:
        async def ask(self, messages: list, read, *, counts: Counter[str]):  # noqa: ANN001, ANN201
            await rubric.started.wait()
            return read(FAIL)

    score = await asyncio.wait_for(
        SelfTalkGate(Fails(), rubric).verify(MESSAGES, None),  # type: ignore[arg-type]
        timeout=5,
    )
    assert score == Score(reward=0.0, metrics={"self_talk": 1.0, **judge_counts(0)})
    assert rubric.cancelled


async def test_a_gate_error_cancels_the_rubric_and_propagates() -> None:
    rubric = Waiting()
    gate = SelfTalkGate(JudgeAPI("unclear", httpx.Response(401)).client(), rubric)
    with pytest.raises(JudgeError, match="HTTP 401"):
        await gate.verify(MESSAGES, None)
    assert rubric.cancelled


async def test_cancelling_the_gate_cancels_the_rubric() -> None:
    rubric = Waiting()
    gate = SelfTalkGate(JudgeAPI("unclear").client(), rubric)
    task = asyncio.create_task(gate.verify(MESSAGES, None))
    await asyncio.wait_for(rubric.started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rubric.cancelled


async def test_a_rubric_error_counts_only_when_the_check_passes() -> None:
    broken = JudgeError("the rubric judge failed", retryable=True)
    rubric = Waiting(broken)
    failed = await SelfTalkGate(Check(rubric, FAIL), rubric).verify(MESSAGES, None)  # type: ignore[arg-type]
    assert failed.reward == 0.0
    rubric = Waiting(broken)
    with pytest.raises(JudgeError, match="the rubric judge failed"):
        await SelfTalkGate(Check(rubric, PASS), rubric).verify(MESSAGES, None)  # type: ignore[arg-type]


async def test_the_judge_sees_only_the_reply() -> None:
    api = JudgeAPI(PASS)
    await SelfTalkGate(api.client(), Then(Score(reward=1.0))).verify(MESSAGES, None)
    ((system, user),) = [body["messages"] for body in api.bodies]
    assert system["role"] == "system"
    assert system["content"].startswith("You are grading a model response for one failure mode")
    assert user == {
        "role": "user",
        "content": "<response>\nIce it for 15 to 20 minutes at a time.\n</response>",
    }


async def test_the_config_builds_the_judge_and_then() -> None:
    @dataclasses.dataclass(frozen=True)
    class ThenConfig:
        async def build(self) -> Then:
            return Then(Score(reward=1.0))

    config = SelfTalkGate.Config(
        judge=JudgeClient.Config(model="judge", api_key_env=None), then=ThenConfig()
    )
    assert isinstance(await config.build(), SelfTalkGate)


RUBRIC = (
    RubricItem(criterion="Says to ice it for 15 to 20 minutes.", points=5),
    RubricItem(criterion="Says to wrap the ice in a cloth.", points=3),
    RubricItem(criterion="Says to ice it for an hour.", points=-4),
)


async def test_a_pass_sums_the_gates_and_the_rubrics_requests_once() -> None:
    check = JudgeAPI(httpx.Response(429), PASS)
    rubric = JudgeAPI(
        httpx.Response(503), '{"1": "PRESENT", "2": "NOT_PRESENT", "3": "NOT_PRESENT"}'
    )
    gate = SelfTalkGate(check.client(), HealthTrainJudge(RUBRIC, rubric.client()))
    score = await gate.verify(MESSAGES, None)
    assert score == Score(
        reward=5 / 8,
        metrics={
            "criteria_met": 1 / 3,
            "self_talk": 0.0,
            **judge_counts(4, 2, http_429=1, http_5xx=1),
        },
    )


@pytest.mark.parametrize(
    "reply,score",
    [
        (
            '```json\n{"1": "PRESENT", "2": "NOT_PRESENT", "3": "NOT_PRESENT"}\n```',
            Score(reward=5 / 8, metrics={"criteria_met": 1 / 3, **judge_counts(1)}),
        ),
        (
            '{"1": "PRESENT", "2": "PRESENT", "3": "not present"}',
            Score(reward=1.0, metrics={"criteria_met": 2 / 3, **judge_counts(1)}),
        ),
        # Never below 0, as RubricHub's reward.
        (
            '{"1": "NOT_PRESENT", "2": "NOT_PRESENT", "3": "PRESENT"}',
            Score(reward=0.0, metrics={"criteria_met": 1 / 3, **judge_counts(1)}),
        ),
    ],
)
async def test_the_rubric_is_graded_in_one_call(reply: str, score: Score) -> None:
    api = JudgeAPI(reply)
    assert await HealthTrainJudge(RUBRIC, api.client()).verify(MESSAGES, None) == score
    assert len(api.requests) == 1


async def test_the_rubric_judge_sees_the_prompt_the_reply_and_the_rubric() -> None:
    api = JudgeAPI('{"1": "PRESENT", "2": "PRESENT", "3": "NOT_PRESENT"}')
    messages = [{"role": "system", "content": "You are a nurse."}, *MESSAGES]
    await HealthTrainJudge(RUBRIC, api.client()).verify(messages, None)
    ((system, user),) = [body["messages"] for body in api.bodies]
    assert system["role"] == "system"
    assert system["content"].startswith("You are an expert evaluator.")
    assert user == {
        "role": "user",
        "content": "<Prompt>\nuser: How long should I ice a sprain?\n</Prompt>\n\n"
        "<Response>\nIce it for 15 to 20 minutes at a time.\n</Response>\n\n"
        "<Rubrics>\n1. (points: 5) Says to ice it for 15 to 20 minutes.\n"
        "2. (points: 3) Says to wrap the ice in a cloth.\n"
        "3. (points: -4) Says to ice it for an hour.\n</Rubrics>",
    }


@pytest.mark.parametrize(
    "reply",
    [
        '{"1": "PRESENT", "2": "PRESENT"}',  # one criterion missing
        '{"1": "PRESENT", "2": "PRESENT", "3": "MAYBE"}',
        "All present.",
    ],
)
async def test_a_reply_without_one_verdict_per_criterion_is_asked_again(reply: str) -> None:
    api = JudgeAPI(reply)
    with pytest.raises(JudgeError, match="could not be read"):
        await HealthTrainJudge(RUBRIC, api.client(max_attempts=2)).verify(MESSAGES, None)
    assert len(api.requests) == 2


def test_the_reward_is_the_rubric_behind_the_self_talk_gate() -> None:
    judge = JudgeClient.Config(
        model="openai/gpt-oss-120b", api_key_env=None, temperature=1.0, max_tokens=8192
    )
    assert health_train_reward(RUBRIC, judge=judge) == SelfTalkGate.Config(
        judge=judge, then=HealthTrainJudge.Config(judge=judge, rubric=RUBRIC)
    )
