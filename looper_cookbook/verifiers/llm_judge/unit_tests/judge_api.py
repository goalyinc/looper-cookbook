"""A judge model's API in this process, for the LLM-judge verifiers' tests."""

from __future__ import annotations

import json
from typing import Any

import httpx

from looper_cookbook.verifiers.llm_judge.base import JUDGE_REQUEST_METRICS, JudgeClient


def judge_counts(
    requests: float, retries: float = 0.0, *, http_429: float = 0.0, http_5xx: float = 0.0
) -> dict[str, float]:
    return dict(zip(JUDGE_REQUEST_METRICS, (requests, retries, http_429, http_5xx), strict=True))


class JudgeAPI:
    """Answers each request with the next of its replies, and keeps the requests.

    A reply is the judge's text, an HTTP response or a transport error.
    Once the replies run out, it answers every request with the last.
    """

    def __init__(self, *replies: str | httpx.Response | httpx.TransportError) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]

    def client(self, **settings: Any) -> JudgeClient:
        settings = {"model": "judge", "api_key_env": None, **settings}
        return JudgeClient(
            JudgeClient.Config(**settings), transport=httpx.MockTransport(self._answer)
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, httpx.TransportError):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
