"""``JudgeClient``: what it sends, and when it asks again. ``LLMJudge``: its
questions asked together, and stopped together."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence

import httpx
import pytest

from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.base import Score
from looper_cookbook.verifiers.llm_judge import base as llm_judge
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError, LLMJudge
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import JudgeAPI, judge_counts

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


async def test_ask_adds_each_send_and_error_status_to_the_callers_counter() -> None:
    api = JudgeAPI(httpx.Response(429), httpx.Response(503), "yes")
    counts: Counter[str] = Counter()
    assert await api.client().ask(QUESTION, yes_or_no, counts=counts) is True
    assert dict(counts) == judge_counts(3, 2, http_429=1, http_5xx=1)


async def test_backoff_leaves_the_slot_free_and_a_cancelled_retry_uncounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeping = asyncio.Event()

    def backoff(attempt: int, last: JudgeError) -> float:
        sleeping.set()
        return 60.0

    monkeypatch.setattr(llm_judge, "_backoff", backoff)
    api = JudgeAPI(httpx.Response(429), "yes")
    counts: Counter[str] = Counter()
    client = api.client(max_in_flight_per_judge=1)
    task = asyncio.create_task(client.ask(QUESTION, yes_or_no, counts=counts))
    await asyncio.wait_for(sleeping.wait(), timeout=5)
    try:
        assert await asyncio.wait_for(client.ask(QUESTION, yes_or_no), timeout=5)
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError) as raised:
        await task
    assert "usable verdict" not in str(raised.value)
    assert len(api.requests) == 2
    assert counts == Counter(judge_counts(1, http_429=1))


async def test_cancellation_in_the_queue_does_not_start_a_request() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json={"choices": [{"message": {"content": "yes"}}]})

    config = JudgeClient.Config(model="judge", api_key_env=None, max_in_flight_per_judge=1)
    transport = httpx.MockTransport(answer)
    client = JudgeClient(config, transport=transport)
    first = asyncio.create_task(client.ask(QUESTION, yes_or_no))
    await asyncio.wait_for(started.wait(), timeout=5)
    counts: Counter[str] = Counter()
    other = JudgeClient(config, transport=transport)
    queued = asyncio.create_task(other.ask(QUESTION, yes_or_no, counts=counts))
    await asyncio.sleep(0)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    release.set()
    assert await first
    assert not counts
    assert await asyncio.wait_for(other.ask(QUESTION, yes_or_no), timeout=5)


def test_each_event_loop_reuses_then_closes_its_client(monkeypatch: pytest.MonkeyPatch) -> None:
    clients: list[httpx.AsyncClient] = []
    make_client = httpx.AsyncClient

    async def answer(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return httpx.Response(200, json={"choices": [{"message": {"content": "yes"}}]})

    def record_client(**kwargs) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(answer)
        client = make_client(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", record_client)
    judge = JudgeClient(
        JudgeClient.Config(model="judge", api_key_env=None, max_in_flight_per_judge=1)
    )

    async def grade() -> None:
        # Contention binds an asyncio semaphore to the loop.
        assert all(await asyncio.gather(*(judge.ask(QUESTION, yes_or_no) for _ in range(2))))
        assert await judge.ask(QUESTION, yes_or_no)

    for count in (1, 2):
        asyncio.run(grade())
        assert len(clients) == count
        assert clients[-1].is_closed


@pytest.mark.parametrize("limit", [0, -1, 1.5])
def test_the_judge_limit_is_a_positive_integer(limit) -> None:
    with pytest.raises(ValueError, match="max_in_flight_per_judge"):
        JudgeClient.Config(model="judge", api_key_env=None, max_in_flight_per_judge=limit)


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
    assert "usable verdict" not in str(raised.value)
    assert len(api.requests) == 1


async def test_a_refusal_after_a_retry_counts_both_requests() -> None:
    api = JudgeAPI(httpx.Response(503), httpx.Response(401))
    with pytest.raises(JudgeError, match="refused the request with HTTP 401") as raised:
        await api.client().ask(QUESTION, yes_or_no)
    assert not raised.value.retryable
    assert raised.value.retry_after_s is None
    assert str(raised.value).endswith(
        "\nThe judge gave no usable verdict after 2 requests (1 retry)."
    )
    assert len(api.requests) == 2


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
    assert str(raised.value).endswith(
        "\nThe judge gave no usable verdict after 3 requests (2 retries)."
    )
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


async def test_a_first_try_verdict_reports_one_request_and_three_zeros() -> None:
    score = await Primes([2], JudgeAPI("yes").client()).verify([], None)
    assert score == Score(reward=1.0, metrics=judge_counts(1))
    assert all(isinstance(value, float) for value in score.metrics.values())


@pytest.mark.parametrize(
    "first", [httpx.ReadTimeout("timeout"), httpx.Response(200, json={"choices": []}), "Maybe"]
)
async def test_a_timeout_or_unusable_reply_counts_a_retry_without_an_http_error(
    first: str | httpx.Response | httpx.ReadTimeout,
) -> None:
    score = await Primes([2], JudgeAPI(first, "yes").client()).verify([], None)
    assert score == Score(reward=1.0, metrics=judge_counts(2, 1))


@pytest.mark.parametrize("status, errors", [(500, 1), (599, 1), (600, 0)])
async def test_only_statuses_in_the_500s_count_as_5xx(status: int, errors: int) -> None:
    score = await Primes([2], JudgeAPI(httpx.Response(status), "yes").client()).verify([], None)
    assert score.metrics == judge_counts(2, 1, http_5xx=errors)


async def test_request_counts_override_only_their_keys_without_mutating_the_score() -> None:
    metrics = {"accuracy": 0.75, **judge_counts(9, 8, http_429=4, http_5xx=4)}

    class WithMetrics(Primes):
        def score(self, verdicts: Sequence[bool]) -> Score:
            return Score(reward=0.25, metrics=metrics)

    score = await WithMetrics([2], JudgeAPI("yes").client()).verify([], None)
    assert score == Score(reward=0.25, metrics={"accuracy": 0.75, **judge_counts(1)})
    assert metrics == {"accuracy": 0.75, **judge_counts(9, 8, http_429=4, http_5xx=4)}


async def test_a_judges_verdicts_are_scored_in_the_order_of_its_questions() -> None:
    api = JudgeAPI("yes", "no", "yes", "yes")
    judge = Primes([2, 4, 5, 7], api.client(max_concurrent_requests=1))
    assert await judge.verify([], None) == Score(reward=0.75, metrics=judge_counts(4))
    asked = [body["messages"][0]["content"] for body in api.bodies]
    assert asked == ["Is 2 prime?", "Is 4 prime?", "Is 5 prime?", "Is 7 prime?"]


async def test_concurrent_questions_keep_verdict_order_and_sum_their_requests() -> None:
    class Ordered(Primes):
        def score(self, verdicts: Sequence[bool]) -> Score:
            assert verdicts == [True, False, True]
            return super().score(verdicts)

    api = JudgeAPI(httpx.Response(429), "no", httpx.Response(503), "yes", "yes")
    score = await Ordered([2, 4, 5], api.client()).verify([], None)
    assert score == Score(reward=2 / 3, metrics=judge_counts(5, 2, http_429=1, http_5xx=1))


async def test_concurrent_verifications_sharing_a_client_keep_separate_counts() -> None:
    api = JudgeAPI(httpx.Response(429), "no", "yes")
    client = api.client()
    prime, composite = await asyncio.gather(
        Primes([2], client).verify([], None), Primes([4], client).verify([], None)
    )
    assert prime == Score(reward=1.0, metrics=judge_counts(2, 1, http_429=1))
    assert composite == Score(reward=0.0, metrics=judge_counts(1))


async def test_a_failed_questions_count_excludes_its_siblings_requests() -> None:
    api = JudgeAPI(httpx.Response(503), "yes", httpx.Response(401))
    with pytest.raises(JudgeError, match="HTTP 401") as raised:
        await Primes([4, 5], api.client()).verify([], None)
    assert len(api.requests) == 3
    assert str(raised.value).endswith(
        "\nThe judge gave no usable verdict after 2 requests (1 retry)."
    )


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
