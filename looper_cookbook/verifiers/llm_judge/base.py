"""Verifiers that grade with a judge model, over a chat-completions API.

``LLMJudge`` is the base of a verifier that asks a judge model about a
reply. A subclass says what to ask (``questions``, one or many), how a reply
becomes a verdict (``read``) and how the verdicts become the score
(``score``). The base asks the questions a few at a time, through a
``JudgeClient``, and when one fails it stops the others, since each costs
money. Each verification adds the four ``JUDGE_REQUEST_METRICS`` counts to
the score, including zeros, across all its questions.

**One pool per judge.** On the running event loop, clients with equal
``JudgeClient.Config`` values share an HTTP client and a request limit across
episodes. An injected transport shares only with the same transport object.
The first question opens the pool. The loop's ``shutdown_asyncgens()`` closes
it and drops its entry, including when ``asyncio.run()`` exits. A notebook
can reuse the pool across cells. Each retry takes a fresh slot after backoff.

**A question is asked again** after a failure that may pass, such as a
timeout, HTTP 429 or a 5xx, and after a reply ``read`` can't use, up to
``max_attempts`` requests, waiting longer before each. The wait is the
API's ``Retry-After`` when that is longer. Retrying here, rather than
rerunning the episode, keeps the graded reply the one the model wrote. When
no attempt succeeds, ``JudgeError`` is raised: a failure is never a reward.
After a retry the error's message ends with that question's request and
retry counts.

**The API key is read from an environment variable,** named in the config,
when the verifier is built. A config holds no secret, so it can be logged.

**A judge's own reasoning is dropped.** When a judge model writes its
thinking into its reply, closed by ``</think>``, only the text after the
last ``</think>`` is read.
"""

from __future__ import annotations

import abc
import asyncio
import dataclasses
import math
import os
import re
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

import httpx

from looper_cookbook.environments.base import Environment
from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.base import Score, Verifier

__all__ = [
    "DEFAULT_JUDGE_CONCURRENCY",
    "JUDGE_REQUEST_METRICS",
    "JudgeClient",
    "JudgeError",
    "LLMJudge",
]

DEFAULT_JUDGE_CONCURRENCY = 64
JUDGE_REQUEST_METRICS: tuple[str, str, str, str] = (
    "judge/requests",
    "judge/retries",
    "judge/http_429",
    "judge/http_5xx",
)
_REQUESTS, _RETRIES, _HTTP_429, _HTTP_5XX = JUDGE_REQUEST_METRICS

T = TypeVar("T")

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The longest wait between two requests for one question.
_MAX_BACKOFF_S = 60.0
# A Retry-After is waited up to this; a longer one is a quota, not a burst.
_MAX_RETRY_AFTER_S = 300.0


class JudgeError(RuntimeError):
    """A judge model that gave no usable reply.

    Attributes:
        retryable: Whether the same question may succeed later. A timeout,
            HTTP 429 or a 5xx is; a request the API refuses, such as for a
            wrong key or model, is not.
        retry_after_s: How long the API asked to wait, when it said.
    """

    def __init__(self, message: str, *, retryable: bool, retry_after_s: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class JudgeClient:
    """Asks one judge model questions."""

    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        """The judge model, how to reach it, and what each request carries.

        Attributes:
            model: The judge model, as the API names it, such as
                ``"gpt-4.1-2025-04-14"``.
            base_url: The API's root. ``/chat/completions`` is added to it.
            api_key_env: The environment variable that holds the API key, which
                every judge names. ``None`` sends no key, for a server of your own
                without one.
            temperature: The judge's sampling temperature. ``None`` leaves
                it out of the request, for models that accept only their
                default.
            max_tokens: The reply's token limit. ``None`` sends no limit.
            max_tokens_field: The request field that holds ``max_tokens``.
                ``"max_completion_tokens"`` is for models that refuse
                ``"max_tokens"``, as some reasoning models do.
            timeout_s: Seconds one request may take.
            max_attempts: Requests per question, counting failures that may
                pass and replies the verifier can't read, before
                ``JudgeError`` is raised.
            max_concurrent_requests: Questions one verification can work on
                at once, including those waiting to retry.
            max_in_flight_per_judge: Positive limit on simultaneous HTTP
                requests across all episodes using this config on one loop.
        """

        model: str
        base_url: str = "https://api.openai.com/v1"
        api_key_env: str | None
        temperature: float | None = 0.0
        max_tokens: int | None = None
        max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
        timeout_s: float = 120.0
        max_attempts: int = 8
        max_concurrent_requests: int = 8
        max_in_flight_per_judge: int = DEFAULT_JUDGE_CONCURRENCY

        def __post_init__(self) -> None:
            if not self.model.strip():
                raise ValueError("model is blank: name the judge model, as the API names it")
            if not self.base_url.startswith(("http://", "https://")):
                raise ValueError(
                    f"base_url must start with http:// or https://, not {self.base_url!r}"
                )
            if self.api_key_env is not None and not _ENV_NAME.fullmatch(self.api_key_env):
                raise ValueError(f"api_key_env {self.api_key_env!r} is not a variable's name")
            if self.temperature is not None and not math.isfinite(self.temperature):
                raise ValueError("temperature must be a finite number, or None")
            if self.max_tokens is not None and self.max_tokens < 1:
                raise ValueError("max_tokens must be at least 1, or None")
            if self.max_tokens_field not in ("max_tokens", "max_completion_tokens"):
                raise ValueError(
                    "max_tokens_field must be 'max_tokens' or 'max_completion_tokens', "
                    f"not {self.max_tokens_field!r}"
                )
            if not (math.isfinite(self.timeout_s) and self.timeout_s > 0):
                raise ValueError("timeout_s must be a positive number")
            if self.max_attempts < 1:
                raise ValueError("max_attempts must be at least 1")
            if self.max_concurrent_requests < 1:
                raise ValueError("max_concurrent_requests must be at least 1")
            if type(self.max_in_flight_per_judge) is not int or self.max_in_flight_per_judge < 1:
                raise ValueError("max_in_flight_per_judge must be a positive integer")

    def __init__(
        self, config: JudgeClient.Config, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        """Reads the API key from ``config.api_key_env``.

        Args:
            config: The judge model and how to reach it.
            transport: What sends the requests, in place of the network,
                such as an ``httpx.MockTransport`` in a test.
        """
        self._config = config
        self._transport = transport
        self._key = None
        if config.api_key_env is not None:
            self._key = os.environ.get(config.api_key_env)
            if not self._key:
                raise ValueError(
                    f"the environment variable {config.api_key_env} holds no API key: set it, "
                    "or set api_key_env=None for a server that takes none"
                )

    @property
    def config(self) -> JudgeClient.Config:
        return self._config

    async def ask(
        self,
        messages: Sequence[Mapping[str, str]],
        read: Callable[[str], T],
        *,
        counts: Counter[str] | None = None,
    ) -> T:
        """The judge's reply to ``messages``, as ``read`` makes it.

        Args:
            messages: The question, as chat messages.
            read: Turns the reply's text into what the verifier needs. It
                raises ``ValueError`` for a reply it can't use, and the
                question is asked again.
            counts: Accumulates requests started, retries started and HTTP
                429 and 5xx responses under ``JUDGE_REQUEST_METRICS``.
                ``None`` skips counting.

        Raises:
            JudgeError: No attempt gave a reply ``read`` could use, or the
                API refused the request.
        """
        client, slots = await _pool(self._config, self._transport)
        last: JudgeError | None = None
        requests = 0
        for attempt in range(self._config.max_attempts):
            if attempt:
                await asyncio.sleep(_backoff(attempt, last))
            try:
                async with slots:
                    requests += 1
                    if counts is not None:
                        counts[_REQUESTS] += 1
                        if attempt:
                            counts[_RETRIES] += 1
                    reply = await self._send(client, messages, counts)
            except JudgeError as error:
                last = error
                if not error.retryable:
                    break
                continue
            try:
                return read(reply)
            except ValueError as exc:
                last = JudgeError(f"the judge's reply could not be read: {exc}", retryable=True)
        assert last is not None
        if requests > 1:
            retries = "1 retry" if requests == 2 else f"{requests - 1} retries"
            # In the message, not a note: IPython 7 doesn't display an exception's notes.
            last.args = (
                f"{last}\nThe judge gave no usable verdict after {requests} requests ({retries}).",
            )
        raise last

    async def _send(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[Mapping[str, str]],
        counts: Counter[str] | None,
    ) -> str:
        config = self._config
        body: dict[str, object] = {"model": config.model, "messages": list(messages)}
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.max_tokens is not None:
            body[config.max_tokens_field] = config.max_tokens
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        url = config.base_url.rstrip("/") + "/chat/completions"
        try:
            response = await client.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise JudgeError(
                f"the judge request failed: {type(exc).__name__}: {exc}", retryable=True
            ) from exc
        status = response.status_code
        if status == 402:
            raise JudgeError(
                f"The judge provider for {config.model!r} returned HTTP 402 (Payment Required). "
                "Check your judge provider’s balance and billing settings. "
                "Judge usage is billed separately from Looper.",
                retryable=False,
            )
        if status == 429:
            if counts is not None:
                counts[_HTTP_429] += 1
            raise JudgeError(
                f"The judge provider for {config.model!r} returned HTTP 429 (Too Many Requests). "
                "Check your provider’s rate limits and quota before retrying.",
                retryable=True,
                retry_after_s=_seconds(response.headers.get("retry-after")),
            )
        if status >= 500:
            if counts is not None and status < 600:
                counts[_HTTP_5XX] += 1
            raise JudgeError(
                f"the judge's API returned HTTP {status}",
                retryable=True,
                retry_after_s=_seconds(response.headers.get("retry-after")),
            )
        if not response.is_success:
            raise JudgeError(
                f"the judge's API refused the request with HTTP {status}: check base_url, "
                f"model {config.model!r} and the key in {config.api_key_env}. "
                f"It said: {response.text[:200]}",
                retryable=False,
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            content = None
        if not isinstance(content, str):
            raise JudgeError("the judge's reply has no message content", retryable=True)
        return content.rpartition("</think>")[2].strip() if "</think>" in content else content


_PoolKey = tuple[asyncio.AbstractEventLoop, JudgeClient.Config, int]
_Pool = tuple[httpx.AsyncClient, asyncio.Semaphore]
_pools: dict[_PoolKey, tuple[_Pool, AsyncIterator[None]]] = {}


async def _pool(config: JudgeClient.Config, transport: httpx.AsyncBaseTransport | None) -> _Pool:
    key = (asyncio.get_running_loop(), config, id(transport))
    if key in _pools:
        pool, _ = _pools[key]
        return pool

    limit = config.max_in_flight_per_judge
    client = httpx.AsyncClient(
        transport=transport,
        timeout=config.timeout_s,
        limits=httpx.Limits(max_connections=limit, max_keepalive_connections=limit),
    )
    pool = (client, asyncio.Semaphore(limit))

    async def close_on_shutdown() -> AsyncIterator[None]:
        try:
            yield
        finally:
            del _pools[key]
            await client.aclose()

    # The loop tracks started generators by weak reference until shutdown_asyncgens().
    cleanup = close_on_shutdown()
    await anext(cleanup)
    _pools[key] = pool, cleanup
    return pool


class LLMJudge(Verifier, abc.ABC):
    """A verifier that asks a judge model about a reply, and scores its verdicts."""

    def __init__(self, judge: JudgeClient) -> None:
        self._judge = judge

    @abc.abstractmethod
    def questions(self, messages: Sequence[Message]) -> Sequence[Sequence[Mapping[str, str]]]:
        """What to ask the judge about the episode, each question as chat
        messages. Keep the grading instructions in a system message and the
        reply in the user message, so a reply can't pose as instructions."""

    @abc.abstractmethod
    def read(self, reply: str) -> Any:
        """One reply into its question's verdict. Raises ``ValueError`` for a
        reply it can't use, and the question is asked again."""

    @abc.abstractmethod
    def score(self, verdicts: Sequence[Any]) -> Score:
        """Every question's verdict, in the order of ``questions``, as the score."""

    async def verify(self, messages: Sequence[Message], environment: Environment | None) -> Score:
        """The verdicts' score, with this verification's request counts in its
        metrics. They replace metrics of the same names from ``score``."""
        questions = list(self.questions(messages))
        counts = Counter(dict.fromkeys(JUDGE_REQUEST_METRICS, 0))
        slots = asyncio.Semaphore(self._judge.config.max_concurrent_requests)

        async def ask(question: Sequence[Mapping[str, str]]) -> Any:
            async with slots:
                return await self._judge.ask(question, self.read, counts=counts)

        jobs = [asyncio.ensure_future(ask(question)) for question in questions]
        try:
            verdicts = await asyncio.gather(*jobs)
        except BaseException:
            # One question failed: stop asking the others, which costs money.
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            raise
        score = self.score(verdicts)
        metrics = {name: float(value) for name, value in counts.items()}
        return dataclasses.replace(score, metrics={**score.metrics, **metrics})


def _backoff(attempt: int, last: JudgeError | None) -> float:
    """Seconds before attempt ``attempt``: twice as long each time, or the
    API's ``Retry-After`` when that is longer."""
    wait = min(_MAX_BACKOFF_S, 2.0**attempt)
    if last is not None and last.retry_after_s is not None:
        wait = max(wait, min(_MAX_RETRY_AFTER_S, last.retry_after_s))
    return wait


def _seconds(retry_after: str | None) -> float | None:
    """A ``Retry-After`` given in seconds; ``None`` when it is absent or a date."""
    try:
        return max(0.0, float(retry_after)) if retry_after is not None else None
    except ValueError:
        return None
