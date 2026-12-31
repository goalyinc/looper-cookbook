"""The recipe's own parts that need no server: which prompts fit an episode,
the line a report prints as, the missing-key check, the question it asks a
judge before it starts, its flags, and what
``sample`` asks a sampler, with the session faked
(looper_cookbook/recipes/health_rl/train.py)."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest

from looper_cookbook import train_rl
from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
from looper_cookbook.message_formatters.unit_tests import tokenizers
from looper_cookbook.recipes.health_rl import tasks, train
from looper_cookbook.verifiers.llm_judge.base import JudgeClient, JudgeError
from looper_cookbook.verifiers.llm_judge.unit_tests.judge_api import judge_counts
from looper_sdk import (
    CheckpointState,
    CreationTimeout,
    FinishReason,
    Full,
    Lora,
    ModelSpec,
    SamplerConfig,
    SampleResult,
    SampleSequence,
    ServiceClient,
    SpendRefused,
    StateCheckpoint,
    TrainingConfig,
    Unauthenticated,
    Version,
)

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


TRAIN_COUNTS = judge_counts(2.0, 0.2, http_429=0.17, http_5xx=0.03)
EVAL_COUNTS = {
    f"eval/{name}": value for name, value in judge_counts(10.0, 0.02, http_429=0.02).items()
}
TRAIN_CLAUSE = ", judge: 10.0% of requests were retries (8.5% got HTTP 429, 1.5% HTTP 5xx)"
EVAL_CLAUSE = ", eval judge: 0.2% of requests were retries (0.2% got HTTP 429, 0.0% HTTP 5xx)"


@pytest.mark.parametrize(
    "counts,clause",
    [
        pytest.param(judge_counts(2), "", id="no-retries"),
        pytest.param(judge_counts(0, 1), "", id="no-requests"),
        pytest.param(TRAIN_COUNTS, TRAIN_CLAUSE, id="training"),
        pytest.param(EVAL_COUNTS, EVAL_CLAUSE, id="evaluation"),
        pytest.param({**TRAIN_COUNTS, **EVAL_COUNTS}, TRAIN_CLAUSE + EVAL_CLAUSE, id="both"),
    ],
)
def test_judge_shares_follow_tied_groups_only_for_judges_that_retried(
    counts: dict[str, float], clause: str, capsys: pytest.CaptureFixture[str]
) -> None:
    metrics = {"reward": 0.5, "groups": 4.0, "groups_trained": 3.0, **counts}
    train.show(train_rl.StepReport(step=1, result=None, version=None, metrics=metrics))
    assert capsys.readouterr().out == (
        f"step 1: reward 0.500, groups_trained 3.000, tied groups 1/4 (25%){clause}\n"
    )


def test_zero_groups_warns_even_without_a_save(capsys: pytest.CaptureFixture[str]) -> None:
    train.show(
        train_rl.StepReport(
            step=2,
            result=None,
            version=None,
            metrics={"groups_trained": 0, "groups_dropped_tied": 8},
        )
    )
    output = capsys.readouterr().out
    assert "Warning: all answers to each question tied at step 2" in output
    assert "cut off" in output and "judge" in output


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
        "Saved step 100. Once the checkpoint is ready, resume with "
        "--resume-from run-1-step-100 and set --steps above 100.\n"
    )

    train.show(report, notebook_target=120)
    output = capsys.readouterr().out
    assert "RESUME_FROM = 'run-1-step-100'\nSTEPS = 120" in output
    assert "ready_to_use" in output and "--resume-from" not in output
    train.show(report, notebook_target=100)
    assert "STEPS = 100" not in capsys.readouterr().out


def _saved_step(step: int) -> train_rl.StepReport:
    saved = Mock(spec=StateCheckpoint)
    saved.name = f"run-1-step-{step}"
    return train_rl.StepReport(
        step=step, result=None, version=None, metrics={"reward": 0.5}, checkpoint=saved
    )


def test_the_resume_hint_names_the_last_save_and_the_settings_that_continue_from_it() -> None:
    assert train.resume_hint(_saved_step(75), steps=100, notebook=False) == (
        "The last save is step 75. Once the checkpoint is ready, resume with "
        "--resume-from run-1-step-75 --steps 100."
    )
    assert train.resume_hint(_saved_step(75), steps=100, notebook=True) == (
        "The last save is step 75. Once 'run-1-step-75' shows ready_to_use, "
        "paste these lines into Settings and rerun from there:\n"
        "RESUME_FROM = 'run-1-step-75'\nSTEPS = 100"
    )
    for notebook in (False, True):
        assert train.resume_hint(_saved_step(100), steps=100, notebook=notebook) == (
            "Training reached step 100 and saved it as 'run-1-step-100' before this error."
        )


@pytest.mark.parametrize("saves", [[], [25, 75]], ids=["no save", "two saves"])
async def test_an_error_in_the_loop_prints_how_to_resume_from_its_last_save(
    saves: list[int], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = train.parse(
        [
            "--training-judge-url",
            "https://judge.example/v1",
            "--training-judge-key-env",
            "none",
            "--eval-conversations",
            "0",
            "--steps",
            "100",
        ]
    )
    prompt = tasks.prompt({"prompt": "Is a swollen ankle serious?", "rubric": RUBRIC})
    monkeypatch.setattr(tasks, "load", lambda _: [prompt])
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda _: tokenizers.qwen())
    monkeypatch.setattr(train, "check_judge", AsyncMock())
    monkeypatch.setattr(ServiceClient.Config, "build", AsyncMock(return_value=AsyncMock()))

    async def loop(*_: Any, on_step: Any, **__: Any) -> list[train_rl.StepReport]:
        for step in saves:
            on_step(_saved_step(step))
        raise JudgeError("the judge's API refused the request with HTTP 401", retryable=False)

    monkeypatch.setattr(train.train_rl_async, "train", loop)
    with pytest.raises(JudgeError):
        await train.main(args, notebook=True)
    output = capsys.readouterr().out
    hint = train.resume_hint(_saved_step(75), steps=100, notebook=True)
    assert output.endswith(hint + "\n") if saves else "The last save" not in output


def test_a_missing_key_stops_the_recipe_before_it_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRAINING_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("BENCHMARK_JUDGE_API_KEY", "sk-test")
    with pytest.raises(SystemExit, match="Set TRAINING_JUDGE_API_KEY"):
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
    assert args.training_judge_concurrency == 64
    assert args.startup_timeout_minutes == 60
    assert (args.penalty_buffer, args.penalty_factor) == (4096, 0.5)
    assert (args.eval_conversations, args.eval_every, args.save_every) == (500, None, 25)
    assert args.data is None
    assert args.resume_from is None


def test_a_judge_without_a_key_is_none() -> None:
    assert (
        train.parse(
            ["--training-judge-url", "https://judge.example/v1", "--training-judge-key-env", "none"]
        ).training_judge_key_env
        is None
    )


@pytest.mark.parametrize("flag", ["--startup-timeout-minutes", "--training-judge-concurrency"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_positive_whole_number_required(flag: str, value: str) -> None:
    with pytest.raises(SystemExit):
        train.parse(["--training-judge-url", "https://judge.example/v1", flag, value])


async def test_judge_concurrency_and_startup_timeout_reach_their_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = train.parse(
        [
            "--training-judge-url",
            "https://judge.example/v1",
            "--training-judge-key-env",
            "none",
            "--eval-conversations",
            "0",
            "--training-judge-concurrency",
            "3",
            "--startup-timeout-minutes",
            "90",
        ]
    )
    prompt = tasks.prompt({"prompt": "Is a swollen ankle serious?", "rubric": RUBRIC})
    monkeypatch.setattr(tasks, "load", lambda _: [prompt])
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda _: tokenizers.qwen())
    monkeypatch.setattr(train, "check_judge", AsyncMock())
    prepare = Mock(wraps=train.prepare_data)
    monkeypatch.setattr(train, "prepare_data", prepare)
    session = AsyncMock()
    monkeypatch.setattr(ServiceClient.Config, "build", AsyncMock(return_value=session))
    create_trainer = session.create_training_client
    create_sampler = create_trainer.return_value.create_sampling_client
    create_sampler.side_effect = CreationTimeout(key="test", session_id="session", run_id="sampler")
    with pytest.raises(CreationTimeout):
        await train.main(args)
    _, training, benchmark = prepare.call_args.args
    assert (training.max_in_flight_per_judge, training.max_concurrent_requests) == (3, 8)
    assert (benchmark.max_in_flight_per_judge, benchmark.max_concurrent_requests) == (64, 4)
    assert create_trainer.await_args.kwargs["timeout_s"] == 90 * 60
    assert create_sampler.await_args.kwargs["timeout_s"] == 90 * 60


def test_help_shows_the_target_and_model_defaults() -> None:
    help_text = " ".join(train.arguments().format_help().split())
    assert "(default: 500)" in help_text.split("--steps STEPS")[-1].split("--batch-size")[0]
    assert "(default: Qwen/Qwen3.5-9B)" in help_text
    assert "(default: None)" not in help_text
    assert "LoRA 4e-05, full training 1e-06" in help_text
    assert "--eval-conversations 0" in help_text
    assert (
        "maximum simultaneous training judge requests across all episodes (default: 64)"
        in help_text
    )


async def test_invalid_looper_key_stops_before_loading_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOPER_API_KEY", "invalid key")
    monkeypatch.setattr(train, "check_judge", AsyncMock())
    args = train.parse(
        [
            "--training-judge-url",
            "https://judge.example/v1",
            "--training-judge-key-env",
            "none",
            "--eval-conversations",
            "0",
            "--tokenizer",
            "/missing/tokenizer",
        ]
    )
    with pytest.raises(ValueError, match="LOOPER_API_KEY"):
        await train.main(args)


def _judge(reply: httpx.Response | httpx.TransportError) -> tuple[Any, list[httpx.Request]]:
    """A judge API that gives every request ``reply``, and the requests it got."""
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if isinstance(reply, httpx.TransportError):
            raise reply
        return reply

    return httpx.MockTransport(answer), requests


JUDGE = JudgeClient.Config(
    model="judge", base_url="https://judge.example/v1", api_key_env=None, max_attempts=12
)


async def test_a_judge_that_refuses_its_key_stops_the_check_after_one_request(
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = httpx.Response(401, json={"error": {"message": "Missing Authentication header"}})
    transport, requests = _judge(refusal)
    with pytest.raises(JudgeError, match="HTTP 401"):
        await train.check_judge(JUDGE, transport=transport)
    assert capsys.readouterr().out == "No data was downloaded and no GPUs were requested.\n"
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("refusal", "hint"),
    [
        (
            SpendRefused("the organization has no credits"),
            "Check your organization’s balance and vouchers in Looper Billing. "
            "No data was downloaded and no GPUs were requested.\n",
        ),
        (
            Unauthenticated("the key is unknown"),
            "Check that LOOPER_API_KEY is a valid API key for https://looper.example.\n",
        ),
    ],
    ids=["spend refused", "unknown key"],
)
async def test_a_session_looper_refuses_prints_what_to_check_before_the_error(
    refusal: Exception,
    hint: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = train.parse(
        [
            "--training-judge-url",
            "https://judge.example/v1",
            "--training-judge-key-env",
            "none",
            "--eval-conversations",
            "0",
            "--url",
            "https://looper.example",
        ]
    )
    monkeypatch.setattr(train, "check_judge", AsyncMock())
    monkeypatch.setattr(ServiceClient.Config, "build", AsyncMock(side_effect=refusal))
    with pytest.raises(type(refusal)) as raised:
        await train.main(args)
    assert raised.value is refusal
    assert capsys.readouterr().out.endswith(hint)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx.Response(429),
        httpx.Response(503),
        httpx.ConnectTimeout("slow"),
    ],
    ids=["answers", "answers nothing", "rate limit", "outage", "timeout"],
)
async def test_the_check_passes_a_judge_that_answers_or_may_answer_later(
    reply: httpx.Response | httpx.TransportError,
) -> None:
    transport, requests = _judge(reply)
    await train.check_judge(JUDGE, transport=transport)
    assert len(requests) == 1


async def test_a_refused_judge_stops_the_recipe_before_it_opens_a_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = train.parse(
        [
            "--training-judge-url",
            "https://judge.example/v1",
            "--training-judge-key-env",
            "none",
            "--eval-conversations",
            "0",
        ]
    )
    refused = JudgeError("the judge's API refused the request with HTTP 401", retryable=False)
    check = AsyncMock(side_effect=refused)
    monkeypatch.setattr(train, "check_judge", check)
    build = AsyncMock()
    monkeypatch.setattr(ServiceClient.Config, "build", build)
    with pytest.raises(JudgeError, match="HTTP 401"):
        await train.main(args)
    assert [call.args[0].model for call in check.await_args_list] == ["openai/gpt-oss-120b"]
    build.assert_not_awaited()


def test_missing_evaluation_key_explains_how_to_skip_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE", "test")
    monkeypatch.delenv("GRADER", raising=False)
    with pytest.raises(SystemExit, match="GRADER.*--eval-conversations 0"):
        train.require_keys("JUDGE", "GRADER")
    train.require_keys("JUDGE", None)


@pytest.mark.parametrize(("flag", "value"), [("--steps", "0"), ("--eval-conversations", "-1")])
async def test_invalid_trial_stops_before_asking_for_keys(flag: str, value: str) -> None:
    args = train.parse(["--training-judge-url", "https://judge.example/v1", flag, value])
    with pytest.raises(SystemExit, match=flag):
        await train.main(args)


@pytest.mark.parametrize("key", ["‘secret’", "secret\u200b", "se'cret", "sec ret", "secret\n"])
def test_judge_key_errors_are_private(key, monkeypatch):
    monkeypatch.setenv("JUDGE", key)
    with pytest.raises(SystemExit, match="without quotes") as error:
        train.require_keys("JUDGE", None)
    assert key not in str(error.value)


def test_partial_ties_use_the_retained_groups():
    assert train.tied_groups({"groups": 13, "groups_trained": 6, "groups_dropped_tied": 2}) == (
        ", tied groups 7/13 (54%)"
    )


QUESTION = "My ankle has been swollen for a week. Should I worry?"


@dataclasses.dataclass
class _Session:
    """A session whose one sampler answers every request with ``reply``'s tokens."""

    reply: str
    created: SamplerConfig | None = None
    asked: tuple[Any, Any] | None = None
    stopped: bool = False

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *error: object) -> None:
        return None

    async def create_sampling_client(self, config: SamplerConfig, *, timeout_s: float) -> _Session:
        self.created = config
        return self

    async def sample(self, prompt: Any, *, params: Any) -> _Session:
        self.asked = (prompt, params)
        return self

    async def result(self, *, timeout_s: float) -> SampleResult:
        tokens = tokenizers.qwen()(self.reply)["input_ids"]
        sequence = SampleSequence(
            token_ids=tokens, logprobs=[0.0] * len(tokens), finish_reason=FinishReason.STOP
        )
        return SampleResult(sequences=[sequence], model="Qwen/Qwen3.5-9B", checkpoint_name="saved")

    async def stop(self) -> None:
        self.stopped = True


def _session(monkeypatch: pytest.MonkeyPatch, reply: str) -> _Session:
    session = _Session(reply)

    async def build(config: ServiceClient.Config) -> _Session:
        return session

    monkeypatch.setattr(ServiceClient.Config, "build", build)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda name: tokenizers.qwen())
    return session


async def test_sample_asks_the_checkpoint_as_the_recipe_trains_a_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _session(monkeypatch, "Likely a sprain.\n</think>\n\nSee a doctor.<|im_end|>")
    await train.sample("https://looper.invalid", "dev", "Qwen/Qwen3.5-9B", "saved", QUESTION)
    prompt = FORMATTER.build_generation_prompt([{"role": "user", "content": QUESTION}])
    assert session.created == SamplerConfig(
        checkpoint_name="saved", max_seq_len=14336, max_concurrent_sequences=1
    )
    assert session.asked is not None
    asked, params = session.asked
    assert list(asked) == list(prompt)
    assert params.max_tokens == 12288
    assert params.stop_token_ids == FORMATTER.stop_token_ids
    assert session.stopped
    printed = capsys.readouterr().out
    assert QUESTION in printed
    assert printed.rstrip().endswith("See a doctor.")
    assert "Likely a sprain." not in printed


async def test_sample_says_when_the_reply_ended_inside_its_reasoning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _session(monkeypatch, "The ankle could be")
    await train.sample("https://looper.invalid", "dev", "Qwen/Qwen3.5-9B", "saved", QUESTION)
    assert session.stopped
    assert (
        "No answer: the reply ended while the model was still reasoning" in capsys.readouterr().out
    )


async def test_sample_refuses_a_question_that_leaves_no_room_before_it_starts_a_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _session(monkeypatch, "unused")
    with pytest.raises(ValueError, match="Shorten the question"):
        await train.sample("https://looper.invalid", "dev", "Qwen/Qwen3.5-9B", "saved", "a" * 15000)
    assert session.created is None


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
