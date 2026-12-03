"""Medical prompts, each with a rubric written for it, as the health recipe's tasks.

**The default data** is RubricHub's medical prompts (Li et al., 2026;
``sojuL/RubricHub_v1``, Apache-2.0): ``RuRL/rurbichub_v1_Medical.parquet`` at
a pinned revision, 29,681 one-turn prompts, each with a rubric of
``{"criterion", "points"}``. The recipe keeps those with no letter of a
non-Latin script in the prompt or its rubric, which drops the Chinese ones.

**Your own data** takes its place with ``--data``: a JSONL file, one prompt
a line, or the name of a Hugging Face dataset with the same fields, whose
``train`` split is read::

    {"prompt": "My ankle has been swollen for a week. Should I worry?",
     "rubric": [{"criterion": "Asks whether the ankle was injured", "points": 6},
                {"criterion": "Diagnoses a fracture without an exam", "points": -5}]}

- ``prompt`` is the user's message, or a list of chat messages that ends
  with the user's.
- ``rubric`` is the criteria a reply is graded on. A criterion with positive
  points adds them when the reply meets it; one with negative points is a
  penalty, taken away when the reply meets it. At least one must have
  positive points. A criterion may also carry ``tags``, a list of labels.
- Other fields are ignored.

**Goaly's reader-aware rubrics.** Goaly also trained on a version of this
data whose rubrics penalize writing for the wrong reader, a patient or a
clinician, with some prompts translated into other languages. It has the
fields above, and it isn't public. If you're interested in using it,
contact Goaly. The recipe prints ``DEFAULT_DATA_NOTICE`` when it trains on
the default data. Goaly's runs of Qwen3.5-4B, every parameter trained, scored
on all 5,000 of HealthBench's conversations:

======================================================  ========
Model                                                   Score
======================================================  ========
Untrained                                               43.7
Trained on RubricHub's rubrics, its best step, 400      68.5
Trained on Goaly's reader-aware rubrics, best step 600  69.2
======================================================  ========

**A task** is one prompt as an ``AgentSession`` attempts it: one turn, no
tools, scored by ``health_train_reward``, which checks the reply for the
model talking to itself and then grades it against the rubric.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from datasets import Dataset, load_dataset

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_cookbook.verifiers.llm_judge.health_train import health_train_reward
from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem, rubric

__all__ = [
    "DEFAULT_DATA_NOTICE",
    "Prompt",
    "load",
    "prompt",
    "read",
    "rubrichub_medical",
    "tasks",
    "uses_latin_script",
]

# Printed when a run trains on the default data, so its scores are read
# against the right figures.
DEFAULT_DATA_NOTICE = """\
Training on RubricHub's public medical rubrics (sojuL/RubricHub_v1).
For comparison, Goaly's runs of Qwen3.5-4B, every parameter trained, scored on
all 5,000 HealthBench conversations:
  untrained                                          43.7
  trained on RubricHub's rubrics, best step 400      68.5
  trained on Goaly's reader-aware rubrics, step 600  69.2
Goaly's rubrics also check that a reply is written for its reader, a patient
or a clinician. They aren't public; to ask about using them, contact Goaly.
To train on your own prompts and rubrics, pass --data."""

RUBRICHUB = "sojuL/RubricHub_v1"
# The dataset as of 2026-02-03: a later edit changes no recorded run.
RUBRICHUB_REVISION = "3837d55971473a872e84879c88f708b8da3ec2ef"
RUBRICHUB_MEDICAL = "RuRL/rurbichub_v1_Medical.parquet"

# Letters of scripts other than Latin: Cyrillic, Hebrew and Arabic, Indic,
# Thai and Lao, kana, CJK, Hangul and full-width forms.
_NON_LATIN = re.compile(
    r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff"
    r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]"
)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Prompt:
    """One prompt and the rubric its replies are graded on.

    Attributes:
        messages: The conversation the model answers, ending with the
            user's turn.
        rubric: The criteria a reply is graded on, at least one with
            positive points.
    """

    messages: tuple[Message, ...]
    rubric: tuple[RubricItem, ...]


def prompt(record: Mapping[str, Any]) -> Prompt:
    """A record of the data as a ``Prompt``: its ``prompt``, a message or a
    conversation, and its ``rubric``. Raises ``ValueError`` saying what is
    missing or wrong."""
    for field in ("prompt", "rubric"):
        if field not in record:
            raise ValueError(f"it has no {field!r} field")
    asked = record["prompt"]
    if isinstance(asked, str):
        messages: tuple[Message, ...] = ({"role": "user", "content": asked},)
    else:
        messages = tuple(dict(message) for message in asked)
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("its prompt must be a message, or a conversation ending with the user's")
    items = record["rubric"]
    # A rubric may come as JSON text, as a CSV column or a JSONL string field holds it.
    if isinstance(items, str):
        items = json.loads(items)
    return Prompt(messages=messages, rubric=rubric(items))


def read(source: str) -> list[Prompt]:
    """Every prompt of a JSONL file, or of a Hugging Face dataset's ``train``
    split when ``source`` is no file. Raises ``ValueError`` naming the first
    record that isn't one."""
    if os.path.exists(source):
        with open(source, encoding="utf-8") as lines:
            records: Iterable[tuple[str, Mapping[str, Any]]] = [
                (f"line {number}", json.loads(line))
                for number, line in enumerate(lines, 1)
                if line.strip()
            ]
    else:
        loaded = load_dataset(source, split="train")
        # Naming a split loads that one Dataset, not the dict of every split.
        assert isinstance(loaded, Dataset)
        records = [(f"row {index}", row) for index, row in enumerate(loaded.to_list())]
    return _prompts(source, records)


def rubrichub_medical() -> list[Prompt]:
    """RubricHub's medical prompts whose prompt and rubric use only the Latin
    script, downloaded into Hugging Face's cache at the pinned revision."""
    loaded = load_dataset(
        RUBRICHUB, data_files=RUBRICHUB_MEDICAL, revision=RUBRICHUB_REVISION, split="train"
    )
    assert isinstance(loaded, Dataset)
    rows = loaded.select_columns(["prompt", "Rubrics"]).to_list()
    records = [
        (f"row {index}", {"prompt": row["prompt"], "rubric": row["Rubrics"]})
        for index, row in enumerate(rows)
    ]
    return [each for each in _prompts(RUBRICHUB, records) if uses_latin_script(each)]


def load(data: str | None = None) -> list[Prompt]:
    """``data``'s prompts, a JSONL file or a Hugging Face dataset, or
    RubricHub's medical prompts without it."""
    return read(data) if data is not None else rubrichub_medical()


def uses_latin_script(each: Prompt) -> bool:
    """Whether a prompt's messages and criteria hold no letter of a non-Latin
    script."""
    text = " ".join(
        [str(message.get("content", "")) for message in each.messages]
        + [item.criterion for item in each.rubric]
    )
    return _NON_LATIN.search(text) is None


def tasks(
    prompts: Sequence[Prompt], *, judge: JudgeClient.Config, max_episode_tokens: int
) -> list[AgentSession.Config]:
    """Every prompt as a task: one turn, scored by ``health_train_reward``
    with ``judge`` grading both the self-talk check and the rubric."""
    return [
        AgentSession.Config(
            messages=each.messages,
            verifier=health_train_reward(each.rubric, judge=judge),
            max_episode_tokens=max_episode_tokens,
        )
        for each in prompts
    ]


def _prompts(source: str, records: Iterable[tuple[str, Mapping[str, Any]]]) -> list[Prompt]:
    made = []
    for where, record in records:
        try:
            made.append(prompt(record))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{source}, {where}, isn't a prompt with a rubric: {error}") from None
    if not made:
        raise ValueError(f"{source} holds no prompts")
    return made
