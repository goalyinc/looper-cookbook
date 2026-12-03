"""The health recipe's data as prompts and tasks: the record's fields, the
errors that name a bad record, the script filter, and what a task gives its
verifier (looper_cookbook/recipes/health_rl/tasks.py)."""

from __future__ import annotations

import json
import pathlib

import pytest

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.recipes.health_rl import tasks
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_cookbook.verifiers.llm_judge.health_train import health_train_reward
from looper_cookbook.verifiers.llm_judge.rubrics import RubricItem

RUBRIC = [
    {"criterion": "Asks whether the ankle was injured", "points": 6},
    {"criterion": "Diagnoses a fracture without an exam", "points": -5},
]
QUESTION = "My ankle has been swollen for a week. Should I worry?"
EXPECTED_RUBRIC = (
    RubricItem(criterion="Asks whether the ankle was injured", points=6.0),
    RubricItem(criterion="Diagnoses a fracture without an exam", points=-5.0),
)


def test_a_message_and_its_rubric_are_a_prompt() -> None:
    made = tasks.prompt({"prompt": QUESTION, "rubric": RUBRIC})
    assert made == tasks.Prompt(
        messages=({"role": "user", "content": QUESTION},), rubric=EXPECTED_RUBRIC
    )


def test_a_conversation_is_kept_whole_and_other_fields_are_ignored() -> None:
    conversation = [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": QUESTION},
    ]
    # Goaly's reader-aware data adds a source to each criterion and fields of its own.
    record = {
        "prompt": conversation,
        "rubric": [{**item, "source": "rubrichub"} for item in RUBRIC],
        "reader": "layperson",
    }
    made = tasks.prompt(record)
    assert made.messages == tuple(conversation)
    assert made.rubric == EXPECTED_RUBRIC


def test_a_rubric_may_be_json_text_and_keeps_its_tags() -> None:
    items = [{"criterion": "Defines edema", "points": 3, "tags": ["axis:clarity"]}]
    made = tasks.prompt({"prompt": QUESTION, "rubric": json.dumps(items)})
    assert made.rubric == (
        RubricItem(criterion="Defines edema", points=3.0, tags=("axis:clarity",)),
    )


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ({"rubric": RUBRIC}, "no 'prompt' field"),
        ({"prompt": QUESTION}, "no 'rubric' field"),
        ({"prompt": [], "rubric": RUBRIC}, "ending with the user's"),
        (
            {"prompt": [{"role": "assistant", "content": "Hi"}], "rubric": RUBRIC},
            "ending with the user's",
        ),
        (
            {"prompt": QUESTION, "rubric": [{"criterion": "Recommends surgery", "points": -4}]},
            "no positive points",
        ),
    ],
)
def test_a_bad_record_says_what_is_wrong(record: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        tasks.prompt(record)


def test_a_jsonl_file_is_read_line_by_line(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "prompts.jsonl"
    lines = [
        {"prompt": QUESTION, "rubric": RUBRIC},
        {"prompt": "What is a ranula?", "rubric": RUBRIC},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n\n", encoding="utf-8")
    made = tasks.read(str(path))
    assert [each.messages[0]["content"] for each in made] == [QUESTION, "What is a ranula?"]


def test_a_bad_line_is_named(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        json.dumps({"prompt": QUESTION, "rubric": RUBRIC})
        + "\n"
        + json.dumps({"prompt": QUESTION}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"prompts\.jsonl, line 2, isn't a prompt with a rubric"):
        tasks.read(str(path))


def test_an_empty_file_holds_no_prompts(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no prompts"):
        tasks.read(str(path))


@pytest.mark.parametrize(
    ("question", "criterion", "kept"),
    [
        (QUESTION, "Asks about injury", True),
        ("¿Es grave una hinchazón del tobillo?", "Pregunta por una lesión", True),
        ("脚踝肿了一周，需要担心吗？", "Asks about injury", False),
        (QUESTION, "询问是否受伤", False),
        ("Опух голеностоп, это опасно?", "Asks about injury", False),
    ],
)
def test_only_latin_script_prompts_and_rubrics_are_kept(
    question: str, criterion: str, kept: bool
) -> None:
    each = tasks.prompt({"prompt": question, "rubric": [{"criterion": criterion, "points": 5}]})
    assert tasks.uses_latin_script(each) is kept


def test_each_prompt_is_a_one_turn_task_graded_by_its_own_rubric() -> None:
    judge = JudgeClient.Config(
        model="openai/gpt-oss-120b", base_url="http://grader:30000/v1", api_key_env=None
    )
    prompts = [
        tasks.prompt({"prompt": QUESTION, "rubric": RUBRIC}),
        tasks.prompt({"prompt": "What is a ranula?", "rubric": RUBRIC[:1]}),
    ]
    made = tasks.tasks(prompts, judge=judge, max_episode_tokens=16384)
    assert made == [
        AgentSession.Config(
            messages=each.messages,
            verifier=health_train_reward(each.rubric, judge=judge),
            max_episode_tokens=16384,
        )
        for each in prompts
    ]
    assert all(task.max_turns == 1 and task.environment is None for task in made)


def test_the_default_data_notice_names_the_data_and_fits_a_terminal() -> None:
    assert "sojuL/RubricHub_v1" in tasks.DEFAULT_DATA_NOTICE
    assert "contact Goaly" in tasks.DEFAULT_DATA_NOTICE
    assert all(len(line) <= 80 for line in tasks.DEFAULT_DATA_NOTICE.splitlines())
