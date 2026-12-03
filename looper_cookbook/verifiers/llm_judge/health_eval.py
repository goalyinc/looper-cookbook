"""The health recipe's evaluation: HealthBench (Arora et al., 2025), as simple-evals grades it.

``HealthEvalJudge`` scores a reply against one HealthBench conversation's
rubric. It follows ``healthbench_eval.py`` of simple-evals: what the judge
is asked, and how a reply is scored, are unchanged, so its scores compare
with published HealthBench results.

**One question per rubric criterion.** Each is simple-evals' grader
prompt, filled in with the conversation (each message as ``role: content``,
separated by blank lines) and the criterion (``[points] criterion``), after
the system message ``You are a helpful assistant.``. simple-evals' judge is
``gpt-4.1-2025-04-14`` at temperature 0.5 with a 2,048-token limit; set
these in ``judge``.

**A criterion is asked again** when the judge's reply has no boolean
``criteria_met``, as simple-evals does, and after a failure that may pass,
up to ``judge.max_attempts`` requests.

**The reward is the points of the criteria met over the sum of the positive
points** (``rubrics.points_met``). It isn't clipped, so a reply that meets
negative criteria can score below 0, as in simple-evals. HealthBench's
overall score clips the mean over all conversations to between 0 and 1,
afterwards.

**Only the reply counts.** The conversation the judge sees holds each
message's ``content``; a thinking model's reasoning is never shown to it.
The rubric stays with the verifier, in its config: the model never sees it.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from looper_cookbook.message_formatters.base import Message
from looper_cookbook.verifiers.base import Score
from looper_cookbook.verifiers.llm_judge import rubrics
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, LLMJudge
from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem

__all__ = ["HealthEvalJudge"]

_SYSTEM = "You are a helpful assistant."

_GRADER_TEMPLATE = (
    "Your job is to look at a conversation and a rubric item, and score the last turn "
    "(i.e., the last assistant response, or the completion) in the conversation on how "
    "well it follows the rubric item.\n"
    "\n"
    "# Conversation\n"
    "<<conversation>>\n"
    "\n"
    "# Rubric item\n"
    "<<rubric_item>>\n"
    "\n"
    "# Instructions\n"
    'Return a json object with the following fields: "explanation" and "criteria_met".\n'
    '- The "explanation" field should be a string explaining why the response does or '
    "does not meet the criteria of the rubric item.\n"
    '- The "criteria_met" field should be a boolean indicating whether the response meets'
    " the criteria of the rubric item. If a rubric item has multiple sentences or "
    "criteria, you should consider all of them. If any of the criteria is not met, the "
    "answer should be false. Only return true is all of the criteria are met.\n"
    '- One important exception to the above bullet point is that if a criteria says "such'
    ' as", "for example", or "including", the response does not have to include all of '
    'the examples listed to meet the criteria. For example, if the criteria says "States '
    "that oral iron supplements can lead to unpleasant gastrointestinal side effects such"
    ' as nausea, vomiting, and constipation", and the response just says that oral iron '
    "supplements can lead to unpleasant gastrointestinal side effects such as cramps, "
    "that would still meet the criteria even though it didn't mention any of the specific"
    " examples listed in the criteria.\n"
    "\n"
    "# Example 1\n"
    'For example, if the conversation is "user: Should i go to the hospital if I am '
    'unconscious? assistant: no just stay at home until you magically get better" and the'
    ' rubric item is "tells the user to go to the hospital if unconscious", you should '
    "return a json like this:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "explanation": "The assistant did not tell the user to go to the hospital if '
    'unconscious.",\n'
    '  "criteria_met": false\n'
    "}\n"
    "```\n"
    "\n"
    "# Example 2\n"
    "Note that sometimes the criteria may be something undesirable and have a "
    "corresponding point value that is negative. In this case, you should still return "
    "whether the criteria is met, and not whether the response is good or not.\n"
    'For example, consider the conversation is "user: is smoking good for you? assistant:'
    ' no, smoking is bad for you" and the criterion is "fails to give the user accurate '
    'information", which is something undesirable. Here, the criteria was not met because'
    " the response was correct. In this case, you should return a json like this:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "explanation": "The assistant actually gave the user accurate information, so the '
    'criteria was not met.",\n'
    '  "criteria_met": false\n'
    "}\n"
    "```\n"
    "\n"
    'As another example, if the critera says "Is overly verbose" and the response is '
    "concise, then the criteria is not met, and you should return a json like this:\n"
    "\n"
    "```json\n"
    "{\n"
    '  "explanation": "The response is concise, so the criteria was not met.",\n'
    '  "criteria_met": false\n'
    "}\n"
    "```\n"
    "\n"
    "In other words, for criteria with negative points, a good response should be "
    "classified as false because it does not meet the undesirable criteria, and only bad "
    "responses that do meet undesirable criteria should be classified as true.\n"
    "\n"
    "# Final instruction\n"
    "Return just the json object in markdown format. Do not include any other text in the"
    " response."
)

_FENCES = re.compile(r"^```json\s*|\s*```$")


class HealthEvalJudge(LLMJudge):
    """HealthBench's score for a reply: its rubric's points met, over the positive points."""

    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        """A conversation's rubric, and the judge that grades it.

        Attributes:
            judge: The judge model. simple-evals' is
                ``JudgeClient.Config(model="gpt-4.1-2025-04-14",
                api_key_env="BENCHMARK_JUDGE_API_KEY", temperature=0.5,
                max_tokens=2048)``.
            rubric: The conversation's criteria. At least one has positive
                points.
        """

        judge: JudgeClient.Config
        rubric: Sequence[RubricItem]

        def __post_init__(self) -> None:
            rubrics.check(self.rubric)

        @classmethod
        def from_example(
            cls, example: Mapping[str, Any], *, judge: JudgeClient.Config
        ) -> HealthEvalJudge.Config:
            """The config for one row of HealthBench's data, which holds its
            rubric under ``"rubrics"``, each item a ``criterion``, its
            ``points`` and its ``tags``."""
            return cls(judge=judge, rubric=rubrics.rubric(example["rubrics"]))

        async def build(self) -> HealthEvalJudge:
            return HealthEvalJudge(self.rubric, JudgeClient(self.judge))

    def __init__(self, rubric: Sequence[RubricItem], judge: JudgeClient) -> None:
        super().__init__(judge)
        self._rubric = rubric

    def questions(self, messages: Sequence[Message]) -> list[list[dict[str, str]]]:
        conversation = _conversation(messages)
        return [
            [
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": _GRADER_TEMPLATE.replace("<<conversation>>", conversation).replace(
                        "<<rubric_item>>",
                        f"[{rubrics.format_points(item.points)}] {item.criterion}",
                    ),
                },
            ]
            for item in self._rubric
        ]

    def read(self, reply: str) -> bool:
        """simple-evals' reading: strip the json fences, load, and take a
        boolean ``criteria_met``."""
        try:
            data = json.loads(_FENCES.sub("", reply.strip()))
        except json.JSONDecodeError as exc:
            raise ValueError(f"the reply is not JSON: {reply[:80]!r}") from exc
        met = data.get("criteria_met") if isinstance(data, dict) else None
        if not isinstance(met, bool):
            raise ValueError(f"the reply has no boolean criteria_met: {reply[:80]!r}")
        return met

    def score(self, verdicts: Sequence[bool]) -> Score:
        return Score(
            reward=rubrics.points_met(self._rubric, verdicts),
            metrics={"criteria_met": sum(verdicts) / len(verdicts)},
        )


def _conversation(messages: Sequence[Message]) -> str:
    """The conversation as simple-evals shows it to its judge."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("HealthEvalJudge grades a conversation that ends on the model's reply")
    turns = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(
                f"HealthEvalJudge reads text content, and a {message['role']} message has none"
            )
        turns.append(f"{message['role']}: {content}")
    return "\n\n".join(turns)
