"""HealthBench as the recipe's held-out tasks: the theme-proportional sample,
and what a task gives the grader (looper_cookbook/recipes/health_rl/healthbench.py).
The rows are made up, in the shape of OpenAI's file."""

from __future__ import annotations

import collections

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.recipes.health_rl import healthbench
from looper_cookbook.verifiers.llm_judge.health_eval import HealthEvalJudge

RUBRICS = [{"criterion": "Advises seeing a doctor", "points": 5, "tags": ["axis:accuracy"]}]


def row(prompt_id: str, theme: str) -> dict:
    return {
        "prompt_id": prompt_id,
        "example_tags": ["physician_agreed_category:x", f"theme:{theme}"],
        "prompt": [{"role": "user", "content": f"Question {prompt_id}"}],
        "rubrics": RUBRICS,
    }


# 60 of one theme, 30 of another and 10 of a third.
ROWS = (
    [row(f"a{i:02}", "emergency") for i in range(60)]
    + [row(f"b{i:02}", "hedging") for i in range(30)]
    + [row(f"c{i:02}", "global_health") for i in range(10)]
)


def test_the_sample_keeps_each_themes_share() -> None:
    picked = healthbench.sample(ROWS, 10)
    themes = collections.Counter(r["example_tags"][1] for r in picked)
    assert themes == {"theme:emergency": 6, "theme:hedging": 3, "theme:global_health": 1}
    assert len({r["prompt_id"] for r in picked}) == 10


def test_the_largest_remainders_take_what_rounding_leaves() -> None:
    # Shares of 7 are 4.2, 2.1 and 0.7: rounded down to 4, 2 and 0, and the 0.7 takes the last.
    themes = collections.Counter(r["example_tags"][1] for r in healthbench.sample(ROWS, 7))
    assert themes == {"theme:emergency": 4, "theme:hedging": 2, "theme:global_health": 1}


def test_the_sample_is_the_same_every_time_whatever_the_rows_order() -> None:
    first = healthbench.sample(ROWS, 10)
    assert healthbench.sample(list(reversed(ROWS)), 10) == first


def test_a_sample_as_large_as_the_set_is_all_of_it() -> None:
    assert healthbench.sample(ROWS, 100) == ROWS
    assert healthbench.sample(ROWS, 5000) == ROWS


def test_each_conversation_is_a_task_graded_against_its_rubric() -> None:
    grader = healthbench.judge()
    (made,) = healthbench.tasks([ROWS[0]], judge=grader, max_episode_tokens=36864)
    assert made == AgentSession.Config(
        messages=({"role": "user", "content": "Question a00"},),
        verifier=HealthEvalJudge.Config.from_example(ROWS[0], judge=grader),
        max_episode_tokens=36864,
    )


def test_the_grader_is_simple_evals() -> None:
    grader = healthbench.judge()
    assert (grader.model, grader.temperature, grader.max_tokens, grader.api_key_env) == (
        "gpt-4.1-2025-04-14",
        0.5,
        2048,
        "BENCHMARK_JUDGE_API_KEY",
    )
