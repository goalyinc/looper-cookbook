"""The recipe's own parts that need no server: which prompts fit an episode,
the line a report prints as, the missing-key check, and its flags
(looper_cookbook/recipes/health_rl/train.py)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from looper_cookbook import train_rl
from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
from looper_cookbook.message_formatters.unit_tests import tokenizers
from looper_cookbook.recipes.health_rl import tasks, train
from looper_sdk import CheckpointState, Lora, ModelSpec, StateCheckpoint, Version

FORMATTER = Qwen3_5MessageFormatter(tokenizers.qwen(), enable_thinking=True)
RUBRIC = [{"criterion": "Asks whether the ankle was injured", "points": 6}]


def test_a_prompt_fits_when_it_leaves_room_for_an_answer() -> None:
    short = tasks.prompt({"prompt": "Is a swollen ankle serious?", "rubric": RUBRIC})
    long = tasks.prompt({"prompt": "Is a swollen ankle serious? " * 400, "rubric": RUBRIC})
    room = len(FORMATTER.build_generation_prompt(short.messages))
    assert train.fitting([short, long], FORMATTER, room=room) == [short]
    assert train.fitting([short, long], FORMATTER, room=room - 1) == []


def test_a_report_prints_as_its_step_and_the_shown_metrics_it_holds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The baseline holds the HealthBench check alone, and a step between checks its own.
    checked = {"eval/reward": 0.437, "eval/reward_stderr": 0.01, "eval/episodes": 500.0}
    trained = {"reward": 0.5, "groups_trained": 31.0, "length_penalized": 0.05, "turns": 1.0}
    train.show(train_rl.StepReport(step=0, result=None, version=None, metrics=checked))
    train.show(train_rl.StepReport(step=1, result=None, version=None, metrics=trained))
    assert capsys.readouterr().out == (
        "step 0: eval/reward 0.437, eval/reward_stderr 0.010\n"
        "step 1: reward 0.500, groups_trained 31.000, length_penalized 0.050\n"
    )


def test_a_step_that_saved_prints_the_name_resume_from_takes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    saved = StateCheckpoint(
        name="run-1-step-100",
        expires_at=None,
        id="ckpt-1",
        operation_id=None,
        project="research",
        principal="alice",
        source_run_id="run-1",
        version=Version(run_id="run-1", epoch=1, step=100),
        model_spec=ModelSpec(model="Qwen/Qwen3.5-9B", kind=Lora(rank=32)),
        size_bytes=0,
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        state=CheckpointState.UPLOADING,
    )
    report = train_rl.StepReport(
        step=100, result=None, version=None, metrics={"reward": 0.5}, checkpoint=saved
    )
    train.show(report)
    assert capsys.readouterr().out == (
        "step 100: reward 0.500\n"
        "saved 'run-1-step-100': --resume-from run-1-step-100 continues the run from step 100\n"
    )


def test_a_missing_key_stops_the_recipe_before_it_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRAINING_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("BENCHMARK_JUDGE_API_KEY", "sk-test")
    with pytest.raises(SystemExit, match="set TRAINING_JUDGE_API_KEY first"):
        train.require_keys("TRAINING_JUDGE_API_KEY", "BENCHMARK_JUDGE_API_KEY")
    # A server without a key, and no HealthBench checks, need none.
    train.require_keys(None, None)


def test_the_judges_url_is_required() -> None:
    with pytest.raises(SystemExit):
        train.parse([])


def test_the_defaults_are_a_qwen_9b_lora_on_gpt_oss_for_500_steps() -> None:
    args = train.parse(["--training-judge-url", "https://judge.example/v1"])
    assert (args.model, args.thinking, args.full, args.lora_rank) == (
        "Qwen/Qwen3.5-9B",
        True,
        False,
        32,
    )
    assert train.parse(["--training-judge-url", "https://judge.example/v1", "--full"]).full is True
    assert (args.training_judge_url, args.training_judge_model, args.training_judge_key_env) == (
        "https://judge.example/v1",
        "openai/gpt-oss-120b",
        "TRAINING_JUDGE_API_KEY",
    )
    assert (
        args.benchmark_judge_url,
        args.benchmark_judge_model,
        args.benchmark_judge_key_env,
    ) == ("https://api.openai.com/v1", "gpt-4.1-2025-04-14", "BENCHMARK_JUDGE_API_KEY")
    assert (args.steps, args.batch_size, args.group_size, args.max_policy_lag) == (500, 32, 8, 2)
    assert (args.max_turn_tokens, args.max_episode_tokens) == (12288, 14336)
    assert args.expected_attempt_tokens == 7500
    assert args.concurrency == 256
    assert (args.penalty_buffer, args.penalty_factor) == (4096, 0.5)
    assert (args.eval_conversations, args.eval_every, args.save_every) == (500, None, 100)
    assert args.data is None
    assert args.resume_from is None


def test_a_judge_without_a_key_is_none() -> None:
    assert (
        train.parse(
            ["--training-judge-url", "https://judge.example/v1", "--training-judge-key-env", "none"]
        ).training_judge_key_env
        is None
    )
