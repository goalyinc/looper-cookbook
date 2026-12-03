"""HealthBench (Arora et al., 2025) as the health recipe's held-out tasks.

The conversations are the 5,000 of HealthBench's main set, the file
openai/simple-evals grades, downloaded from simple-evals' public copy into
Hugging Face's cache.

**The sample the recipe checks** is 500 of them, drawn in proportion to
HealthBench's seven themes: each theme's share of 500, rounded down, then
one more for the themes with the largest remainders, and a
``random.Random(0)`` draw within each theme, in theme order, from its
conversations sorted by ``prompt_id``. It's the same sample Goaly's runs
were checked on, so a run's scores compare with theirs. A reported
HealthBench score is over all 5,000 (``--eval-conversations 5000``).

**A task** is one conversation as an ``AgentSession`` answers it: one turn,
scored by ``HealthEvalJudge``, simple-evals' grader. The judge is GPT-4.1
on its API, as simple-evals sets it (``judge``), so every check is
billed by that API, about 11 requests a conversation.
"""

from __future__ import annotations

import collections
import random
from collections.abc import Mapping, Sequence
from typing import Any

from datasets import Dataset, load_dataset

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_cookbook.verifiers.llm_judge.health_eval import HealthEvalJudge

__all__ = ["CONVERSATIONS", "URL", "conversations", "judge", "sample", "tasks"]

URL = (
    "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/"
    "2025-05-07-06-14-12_oss_eval.jsonl"
)
# The main set's size: a download of any other size isn't the set simple-evals grades.
CONVERSATIONS = 5000


# The grader HealthBench's official setup (openai/simple-evals) uses.
BENCHMARK_JUDGE_MODEL = "gpt-4.1-2025-04-14"
BENCHMARK_JUDGE_URL = "https://api.openai.com/v1"


def judge(
    *,
    model: str = BENCHMARK_JUDGE_MODEL,
    base_url: str = BENCHMARK_JUDGE_URL,
    api_key_env: str | None = "BENCHMARK_JUDGE_API_KEY",
) -> JudgeClient.Config:
    """simple-evals' grader settings, temperature 0.5 with 2,048 tokens, on
    GPT-4.1 by default, the official setup's grader. Another model grades with
    ``model`` and ``base_url``, though its scores don't compare with published
    ones. Four of a conversation's criteria are asked at once, and a criterion
    is asked up to 12 times, which rides out a few minutes of rate limits."""
    return JudgeClient.Config(
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        temperature=0.5,
        max_tokens=2048,
        max_attempts=12,
        max_concurrent_requests=4,
    )


def conversations() -> list[dict[str, Any]]:
    """The main set's 5,000 conversations, each a row of OpenAI's file: its
    ``prompt``, ``prompt_id``, ``example_tags`` and ``rubrics``."""
    loaded = load_dataset("json", data_files=URL, split="train")
    # Naming a split loads that one Dataset, not the dict of every split.
    assert isinstance(loaded, Dataset)
    rows = loaded.to_list()
    if len(rows) != CONVERSATIONS:
        raise ValueError(f"expected HealthBench's {CONVERSATIONS} conversations, got {len(rows)}")
    return rows


def sample(rows: Sequence[Mapping[str, Any]], size: int) -> list[Mapping[str, Any]]:
    """``size`` of the conversations, in proportion to their themes; all of
    them, in order, when ``size`` is at least their number."""
    if size >= len(rows):
        return list(rows)
    by_theme: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        theme = next(tag for tag in row["example_tags"] if tag.startswith("theme:"))
        by_theme[theme].append(row)
    quota = {theme: size * len(members) / len(rows) for theme, members in by_theme.items()}
    counts = {theme: int(share) for theme, share in quota.items()}
    # The themes with the largest remainders take the rest, one each.
    short = size - sum(counts.values())
    for theme in sorted(quota, key=lambda t: quota[t] - counts[t], reverse=True)[:short]:
        counts[theme] += 1
    draw = random.Random(0)
    picked: list[Mapping[str, Any]] = []
    for theme in sorted(by_theme):
        members = sorted(by_theme[theme], key=lambda row: row["prompt_id"])
        picked += draw.sample(members, counts[theme])
    return picked


def tasks(
    rows: Sequence[Mapping[str, Any]], *, judge: JudgeClient.Config, max_episode_tokens: int
) -> list[AgentSession.Config]:
    """Each conversation as a task: one turn, after its messages, scored by
    simple-evals' grader against its rubric."""
    return [
        AgentSession.Config(
            messages=tuple(
                {"role": message["role"], "content": message["content"]}
                for message in row["prompt"]
            ),
            verifier=HealthEvalJudge.Config.from_example(row, judge=judge),
            max_episode_tokens=max_episode_tokens,
        )
        for row in rows
    ]
