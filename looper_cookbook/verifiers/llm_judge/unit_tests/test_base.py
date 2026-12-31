"""``JudgeClient``: what it sends, and when it asks again. ``LLMJudge``: its
questions asked together, and stopped together."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import httpx
import pytest

from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.base import Score
from looper_cookbook.verifiers.llm_judge import base as llm_judge
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError, LLMJudge
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import JudgeAPI

BACKOFF = llm_judge._backoff
QUESTION = [{"role": "user", "content": "Is 7 prime? Say yes or no."}]


def yes_or_no(reply: str) -> bool:
    if reply not in ("yes", "no"):
        raise ValueError(f"not yes or no: {reply!r}")
    return reply == "yes"


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_judge, "_backoff", lambda attempt, last: 0.0)


async def test_a_question_is_sent_with_the_configs_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JUDGE_KEY", "secret")
    api = JudgeAPI("yes")
    judge = api.client(
        base_url="https://judge.example/v1/",
        api_key_env="JUDGE_KEY",
        temperature=0.5,
        max_tokens=2048,
        max_tokens_field="max_completion_tokens",
    )
    assert await judge.ask(QUESTION, yes_or_no) is True
    (request,) = api.requests
    assert str(request.url) == "https://judge.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret"
    assert api.bodies == [
        {
            "model": "judge",
            "messages": QUESTION,
            "temperature": 0.5,
            "max_completion_tokens": 2048,
        }
    ]


async def test_settings_left_as_none_are_not_sent() -> None:
    api = JudgeAPI("yes")
    await api.client(temperature=None).ask(QUESTION, yes_or_no)
    assert api.bodies == [{"model": "judge", "messages": QUESTION}]
    assert "authorization" not in api.requests[0].headers


async def test_the_judges_reasoning_is_dropped() -> None:
    api = JudgeAPI("Is it yes? </think> Maybe.</think>\n\nno")
    assert await api.client().ask(QUESTION, yes_or_no) is False


@pytest.mark.parametrize(
    "first",
    [
        httpx.Response(503),
        httpx.Response(429),
        httpx.Response(200, json={"choices": []}),
        "Probably.",  # a reply that can't be read
    ],
)
async def test_a_failure_that_may_pass_is_asked_again(first: str | httpx.Response) -> None:
    api = JudgeAPI(first, "yes")
    assert await api.client().ask(QUESTION, yes_or_no) is True
    assert len(api.requests) == 2


async def test_after_its_last_attempt_the_judge_raises() -> None:
    api = JudgeAPI("Probably.")
    with pytest.raises(JudgeError, match="could not be read: not yes or no") as raised:
        await api.client(max_attempts=3).ask(QUESTION, yes_or_no)
    assert raised.value.retryable
    assert len(api.requests) == 3


async def test_a_refused_request_is_not_asked_again() -> None:
    api = JudgeAPI(httpx.Response(401, text="bad key"))
    with pytest.raises(JudgeError, match="refused the request with HTTP 401") as raised:
        await api.client().ask(QUESTION, yes_or_no)
    assert not raised.value.retryable
    assert len(api.requests) == 1


async def test_billing_refusal_points_to_the_judge_provider() -> None:
    api = JudgeAPI(httpx.Response(402, text="private response"))
    with pytest.raises(JudgeError, match="HTTP 402") as raised:
        await api.client().ask(QUESTION, yes_or_no)
    assert "balance" in str(raised.value) and "separately from Looper" in str(raised.value)
    assert "private response" not in str(raised.value)
    assert not raised.value.retryable and len(api.requests) == 1


async def test_rate_limit_keeps_retry_advice_and_surfaces_quota() -> None:
    api = JudgeAPI(httpx.Response(429, headers={"retry-after": "30"}))
    with pytest.raises(JudgeError, match="HTTP 429.*rate limits and quota") as raised:
        await api.client(max_attempts=3).ask(QUESTION, yes_or_no)
    assert raised.value.retryable and raised.value.retry_after_s == 30
    assert len(api.requests) == 3


def test_the_wait_doubles_or_is_the_apis_retry_after() -> None:
    assert [BACKOFF(attempt, None) for attempt in (1, 2, 3, 10)] == [2, 4, 8, 60]
    asked = JudgeError("busy", retryable=True, retry_after_s=30)
    assert BACKOFF(1, asked) == 30
    asked = JudgeError("busy", retryable=True, retry_after_s=3600)
    assert BACKOFF(1, asked) == 300


def test_a_missing_key_is_found_when_the_client_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_JUDGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_JUDGE_API_KEY holds no API key"):
        JudgeClient(
            JudgeClient.Config(model="gpt-4.1-2025-04-14", api_key_env="TEST_JUDGE_API_KEY")
        )


class Primes(LLMJudge):
    """Asks whether each of its numbers is prime, and scores the share that are."""

    def __init__(self, numbers: Sequence[int], judge: JudgeClient) -> None:
        super().__init__(judge)
        self.numbers = numbers

    def questions(self, messages: Sequence[Message]) -> list[list[dict[str, str]]]:
        return [[{"role": "user", "content": f"Is {n} prime?"}] for n in self.numbers]

    def read(self, reply: str) -> bool:
        return yes_or_no(reply)

    def score(self, verdicts: Sequence[bool]) -> Score:
        return Score(reward=sum(verdicts) / len(verdicts))


async def test_a_judges_verdicts_are_scored_in_the_order_of_its_questions() -> None:
    api = JudgeAPI("yes", "no", "yes", "yes")
    judge = Primes([2, 4, 5, 7], api.client(max_concurrent_requests=1))
    assert await judge.verify([], None) == Score(reward=0.75)
    asked = [body["messages"][0]["content"] for body in api.bodies]
    assert asked == ["Is 2 prime?", "Is 4 prime?", "Is 5 prime?", "Is 7 prime?"]


async def test_when_one_question_fails_the_others_are_stopped() -> None:
    started = asyncio.Event()
    stopped = []

    async def answer(request: httpx.Request) -> httpx.Response:
        if b"Is 4 prime?" in request.content:
            await started.wait()
            return httpx.Response(401)
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            stopped.append(request)
            raise
        return httpx.Response(200, json={"choices": [{"message": {"content": "yes"}}]})

    client = JudgeClient(
        JudgeClient.Config(model="judge", api_key_env=None),
        transport=httpx.MockTransport(answer),
    )
    with pytest.raises(JudgeError, match="HTTP 401"):
        await asyncio.wait_for(Primes([2, 4, 5], client).verify([], None), timeout=5)
    assert len(stopped) == 2
