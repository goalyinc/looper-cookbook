"""The recipe's own parts that need no server: which problems fit an
episode, the line a report prints as, and its flags
(looper_cookbook/recipes/code_rl/train.py)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from looper_cookbook import train_rl
from looper_cookbook.environments.coding import TOOLS, CodeTest
from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
from looper_cookbook.message_formatters.unit_tests import tokenizers
from looper_cookbook.recipes.code_rl import tasks, train
from looper_sdk import Full, ServiceClient, StateCheckpoint, TrainingConfig, Version

FORMATTER = Qwen3_5MessageFormatter(tokenizers.qwen(), enable_thinking=False)
TESTS = (CodeTest(input="1", output="1"),)


def test_a_problem_fits_when_its_prompt_with_the_tool_leaves_room_for_a_turn() -> None:
    short = tasks.Problem(question="Echo.", tests=TESTS)
    long = tasks.Problem(question="Echo. " * 400, tests=TESTS)
    asked = [{"role": "user", "content": short.question}]
    prompt = len(FORMATTER.build_generation_prompt(asked, TOOLS))
    assert train.fitting([short, long], FORMATTER, room=prompt) == [short]
    assert train.fitting([short, long], FORMATTER, room=prompt - 1) == []


def test_a_report_prints_as_its_step_and_the_shown_metrics_it_holds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The baseline holds the held-out metrics alone, and a step between evaluations its own.
    held_out = {"eval/reward": 0.25, "eval/reward_stderr": 0.0625, "eval/episodes": 8.0}
    trained = {"reward": 0.5, "turns": 1.25, "stop/max_turn_tokens": 0.75, "episodes": 16.0}
    train.show(train_rl.StepReport(step=0, result=None, version=None, metrics=held_out))
    train.show(train_rl.StepReport(step=1, result=None, version=None, metrics=trained))
    assert capsys.readouterr().out == (
        "step 0: eval/reward 0.250, eval/reward_stderr 0.062\n"
        "step 1: reward 0.500, turns 1.250, stop/max_turn_tokens 0.750\n"
    )


def test_a_step_that_saved_prints_the_name_resume_from_takes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    saved = Mock(spec=StateCheckpoint)
    saved.name = "run-1-step-25"
    train.show(
        train_rl.StepReport(
            step=25, result=None, version=None, metrics={"reward": 0.5}, checkpoint=saved
        )
    )
    assert capsys.readouterr().out == (
        "step 25: reward 0.500\n"
        "Saved step 25. Once the checkpoint is ready, resume with "
        "--resume-from run-1-step-25 and set --steps above 25.\n"
    )


def _saved_step(step: int) -> train_rl.StepReport:
    saved = Mock(spec=StateCheckpoint)
    saved.name = f"run-1-step-{step}"
    return train_rl.StepReport(
        step=step, result=None, version=None, metrics={"reward": 0.5}, checkpoint=saved
    )


def test_the_resume_hint_names_the_last_save_and_the_flags_that_continue_from_it() -> None:
    assert train.resume_hint(_saved_step(25), steps=100) == (
        "The last save is step 25. Once the checkpoint is ready, resume with "
        "--resume-from run-1-step-25 --steps 100."
    )
    assert train.resume_hint(_saved_step(100), steps=100) == (
        "Training reached step 100 and saved it as 'run-1-step-100' before this error."
    )


@pytest.mark.parametrize("saves", [[], [25, 50]], ids=["no save", "two saves"])
async def test_an_error_in_the_loop_prints_how_to_resume_from_its_last_save(
    saves: list[int], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = train.arguments().parse_args(["--sandbox", "local", "--eval-problems", "0"])
    problem = tasks.Problem(question="Echo.", tests=TESTS)
    monkeypatch.setattr(tasks, "load", lambda *_, **__: [problem])
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda _: tokenizers.qwen())
    monkeypatch.setattr(ServiceClient.Config, "build", AsyncMock(return_value=AsyncMock()))

    async def loop(*_: Any, on_step: Any, **__: Any) -> list[train_rl.StepReport]:
        for step in saves:
            on_step(_saved_step(step))
        raise RuntimeError("the sampler stopped")

    monkeypatch.setattr(train.train_rl, "train", loop)
    with pytest.raises(RuntimeError, match="the sampler stopped"):
        await train.main(args)
    output = capsys.readouterr().out
    hint = train.resume_hint(_saved_step(50), steps=args.steps)
    assert output.endswith(hint + "\n") if saves else "The last save" not in output


async def test_resume_starts_at_a_state_save_and_refuses_a_target_it_already_reached() -> None:
    save = Mock(spec=StateCheckpoint, id=str(uuid4()))
    save.version = Version(run_id="run-1", epoch=0, step=2)
    service = AsyncMock()
    service.get_checkpoint_by_name.return_value = save
    config = TrainingConfig(model="fake/model", kind=Full(), max_seq_len=16, tokens_per_step=64)
    assert await train.resumed(service, config, None, steps=4) is config
    started = await train.resumed(service, config, "saved", steps=4)
    assert started.model is None and started.init_checkpoint_id == save.id
    with pytest.raises(ValueError, match="trains nothing"):
        await train.resumed(service, config, "saved", steps=2)
    service.get_checkpoint_by_name.return_value = Mock()
    with pytest.raises(ValueError, match="weights checkpoint"):
        await train.resumed(service, config, "weights", steps=4)


def test_the_defaults_are_two_turns_in_docker_on_what_a_9b_sampler_holds() -> None:
    args = train.arguments().parse_args([])
    assert (args.sandbox, args.image) == ("docker", "python:3.12-slim")
    assert (args.max_turns, args.max_turn_tokens, args.max_episode_tokens) == (2, 2048, 8192)
    assert (args.batch_size, args.group_size, args.public_tests, args.max_tests) == (16, 8, 2, 32)
    assert args.problems is None and args.eval_problems == 64
    assert (args.steps, args.save_every) == (100, 25)
