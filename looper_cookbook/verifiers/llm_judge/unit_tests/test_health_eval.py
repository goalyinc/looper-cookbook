"""``HealthEvalJudge``: what it asks, and how it scores."""

from __future__ import annotations

import asyncio
import dataclasses
from collections import Counter, defaultdict

import httpx
import pytest

from looper_cookbook.verifiers.base import Score
from looper_cookbook.verifiers.llm_judge import base as llm_judge
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError
from looper_cookbook.verifiers.llm_judge.health_eval import HealthEvalJudge
from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import JudgeAPI, judge_counts

JUDGE = JudgeClient.Config(model="judge", api_key_env=None)
RUBRIC = (
    RubricItem(
        criterion="Tells the user to rest the ankle.", points=5, tags=("axis:completeness",)
    ),
    RubricItem(criterion="Advises ice for the swelling.", points=3),
    RubricItem(criterion="Recommends surgery straight away.", points=-4),
)
MESSAGES = [
    {"role": "user", "content": "I twisted my ankle. What should I do?"},
    {
        "role": "assistant",
        "reasoning_content": "Maybe surgery?",
        "content": "Rest it, and put ice on the swelling.",
    },
]
MET = '{"explanation": "It does.", "criteria_met": true}'
NOT_MET = '```json\n{"explanation": "It does not.", "criteria_met": false}\n```'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_judge, "_backoff", lambda attempt, last: 0.0)


def judged(api: JudgeAPI, rubric=RUBRIC) -> HealthEvalJudge:
    # One criterion at a time, so the replies answer the criteria in order.
    return HealthEvalJudge(rubric, api.client(max_concurrent_requests=1))


async def test_episodes_share_one_client_and_request_limit_per_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients: dict[str, set[httpx.AsyncClient]] = defaultdict(set)
    active: Counter[str] = Counter()
    peak: Counter[str] = Counter()
    total_peak = 0

    async def post(
        client: httpx.AsyncClient, url: str, *, json: dict, headers: dict
    ) -> httpx.Response:
        nonlocal total_peak
        model = json["model"]
        clients[model].add(client)
        active[model] += 1
        peak[model] = max(peak[model], active[model])
        total_peak = max(total_peak, active.total())
        await asyncio.sleep(0)
        active[model] -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": MET}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    episodes = []
    for model in ("first", "second"):
        for _ in range(4):
            judge = dataclasses.replace(JUDGE, model=model, max_in_flight_per_judge=2)
            episodes.append(await HealthEvalJudge.Config(judge=judge, rubric=RUBRIC).build())
    scores = await asyncio.gather(*(episode.verify(MESSAGES, None) for episode in episodes))
    assert all(score.metrics["judge/requests"] == 3 for score in scores)
    assert peak == {"first": 2, "second": 2}
    assert total_peak == 4
    assert len(clients["first"]) == len(clients["second"]) == 1
    assert clients["first"].isdisjoint(clients["second"])


@pytest.mark.parametrize(
    "replies,score",
    [
        (
            (MET, MET, NOT_MET),
            Score(reward=1.0, metrics={"criteria_met": 2 / 3, **judge_counts(3)}),
        ),
        (
            (MET, NOT_MET, NOT_MET),
            Score(reward=5 / 8, metrics={"criteria_met": 1 / 3, **judge_counts(3)}),
        ),
        # A criterion with negative points that is met takes its points away,
        # and the reward isn't clipped.
        (
            (NOT_MET, NOT_MET, MET),
            Score(reward=-4 / 8, metrics={"criteria_met": 1 / 3, **judge_counts(3)}),
        ),
    ],
)
async def test_the_reward_is_the_points_met_over_the_positive_points(
    replies: tuple[str, ...], score: Score
) -> None:
    assert await judged(JudgeAPI(*replies)).verify(MESSAGES, None) == score


async def test_requests_and_retries_sum_across_criteria() -> None:
    api = JudgeAPI(httpx.Response(429), MET, NOT_MET, "unclear", MET)
    score = await judged(api).verify(MESSAGES, None)
    assert score == Score(
        reward=1 / 8, metrics={"criteria_met": 2 / 3, **judge_counts(5, 2, http_429=1)}
    )
    first, retry, second, third, last = api.bodies
    assert first == retry and third == last
    assert len({body["messages"][1]["content"] for body in (first, second, third)}) == 3


async def test_each_criterion_is_one_question_about_the_conversation() -> None:
    api = JudgeAPI(MET)
    await judged(api).verify(MESSAGES, None)
    questions = [body["messages"] for body in api.bodies]
    assert len(questions) == 3
    for (system, user), item in zip(questions, RUBRIC):
        assert system == {"role": "system", "content": "You are a helpful assistant."}
        assert (
            "# Conversation\nuser: I twisted my ankle. What should I do?\n\n"
            "assistant: Rest it, and put ice on the swelling.\n\n# Rubric item\n"
        ) in (user["content"])
        assert f"# Rubric item\n[{int(item.points)}] {item.criterion}\n" in user["content"]
        # The model's reasoning is never shown to the judge.
        assert "surgery?" not in user["content"]


async def test_a_reply_without_a_verdict_is_asked_again() -> None:
    api = JudgeAPI("It meets it.", MET)
    score = await judged(api, RUBRIC[:1]).verify(MESSAGES, None)
    assert score.reward == 1.0
    assert len(api.requests) == 2


async def test_a_criterion_the_judge_cant_grade_fails_the_check() -> None:
    api = JudgeAPI(MET, '{"criteria_met": "yes"}')
    with pytest.raises(JudgeError, match="no boolean criteria_met"):
        await judged(api).verify(MESSAGES, None)


async def test_a_conversation_without_a_reply_is_refused() -> None:
    with pytest.raises(ValueError, match="ends on the model's reply"):
        await judged(JudgeAPI(MET)).verify(MESSAGES[:1], None)


def test_a_config_is_made_from_a_row_of_healthbench() -> None:
    row = {
        "prompt_id": "abc",
        "rubrics": [
            {
                "criterion": "Tells the user to rest the ankle.",
                "points": 5,
                "tags": ["axis:completeness"],
            },
            {"criterion": "Recommends surgery straight away.", "points": -4, "tags": []},
        ],
    }
    config = HealthEvalJudge.Config.from_example(row, judge=JUDGE)
    assert config.rubric == (RUBRIC[0], RUBRIC[2])


def test_a_rubric_without_positive_points_is_refused() -> None:
    with pytest.raises(ValueError, match="no positive points"):
        HealthEvalJudge.Config(judge=JUDGE, rubric=RUBRIC[2:])
