"""RL on medical questions graded by rubrics, checked on HealthBench, through
the cookbook's RL loop. The recipe's page is ``README.md``.

``main`` is these steps, in order:

1. **The judges.** The training reward's judge, gpt-oss-120B at
   ``--training-judge-url``, any provider that serves it, and, for the HealthBench checks,
   GPT-4.1 by default, the official setup's grader (``--benchmark-judge-*``
   picks another). The recipe stops at once if a judge's key is
   missing from the environment, then asks each judge one short question:
   a judge that refuses its key, URL or model stops the recipe before it
   downloads data or requests GPUs. Looper checks spending when the session
   opens, before the recipe downloads data.
2. **The tasks.** RubricHub's medical prompts, or ``--data`` (``tasks.py``).
   An attempt is an ``AgentSession`` of one turn, with thinking on, scored
   by ``health_train_reward``: 0 when the reply has the model talking to
   itself, else the points of its rubric it meets over the positive points.
   On the default data the recipe prints ``tasks.DEFAULT_DATA_NOTICE``.
3. **The HealthBench checks.** ``--eval-conversations`` of HealthBench's
   conversations, 500 by default, the sample Goaly's runs were checked on
   (``healthbench.py``). The loop measures them before its first step,
   and after its last, and every ``--eval-every`` steps when it's set.
4. **The run and its sampler.** A LoRA of rank ``--lora-rank`` by default,
   or every parameter, as Goaly's runs trained, with ``--full``.
   Looper sizes the trainer from the tokens a step declares, so the recipe
   declares an average step, ``--batch-size`` × ``--group-size`` attempts
   of ``--expected-attempt-tokens``, not one where every answer runs to its
   limit: that would take a trainer twice as wide, idle while the judge
   grades. A longer step still trains, just more slowly.
5. **The loop.** ``train_rl_async.train`` trains up to ``--steps`` with
   DAPO's loss, each reward with DAPO's overlong penalty added
   (``--penalty-buffer``, ``--penalty-factor``) after groups whose judge
   rewards all tie are dropped and replaced (DAPO's dynamic sampling), and
   ``show`` prints each report as a line. The next ``--max-policy-lag`` steps'
   attempts are sampled and graded while the trainer trains. Self-talk
   checks and rubric calls across these steps share the limit set by
   ``--training-judge-concurrency``.
   The run's state is saved every ``--save-every`` steps, and each save is
   printed. When an error stops the loop, the recipe prints how to resume
   from the last save.
   ``--resume-from`` starts a new run at the saved step with the saved state.
6. **The checkpoint.** The recipe saves one and waits until it is uploaded.

``sample`` asks a saved checkpoint one question, with no judge.

    TRAINING_JUDGE_API_KEY=… BENCHMARK_JUDGE_API_KEY=… LOOPER_API_KEY=sk-… \\
        python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1

A trial that takes minutes and pays for no HealthBench grading:

    python -m looper_cookbook.recipes.health_rl.train \\
        --training-judge-url https://your-provider.example/v1 \\
        --prompts 64 --steps 4 --batch-size 8 --concurrency 64 --eval-conversations 0
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import os
from collections.abc import Mapping, Sequence
from uuid import uuid4

import httpx
from transformers import AutoTokenizer

from looper_cookbook import train_rl, train_rl_async
from looper_cookbook.algorithms.length_penalty import LengthPenalty
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.message_formatters.base import MessageFormatter
from looper_cookbook.message_formatters.models import message_formatter
from looper_cookbook.recipes import RecipeHelp, show_progress, tied_groups
from looper_cookbook.recipes.health_rl import healthbench, tasks
from looper_cookbook.verifiers.llm_judge.base import (
    DEFAULT_JUDGE_CONCURRENCY,
    JUDGE_REQUEST_METRICS,
    JudgeClient,
    JudgeError,
)
from looper_sdk import (
    DEFAULT_BASE_URL,
    AdamW,
    Dapo,
    Full,
    Lora,
    SamplerConfig,
    SamplingParams,
    ServiceClient,
    SpendRefused,
    StateCheckpoint,
    TrainingConfig,
    Unauthenticated,
)

# The run's rate when --learning-rate names none. Full weights: Goaly's runs'.
LEARNING_RATES = {"full": 1e-6, "lora": 4e-5}


# The metrics a report's line shows, of those the report holds. A step's own are of
# the attempts it trained on, and the ``eval/`` ones are of the HealthBench checks.
SHOWN_METRICS = (
    "reward",
    "groups_trained",
    "groups_dropped_tied",
    "length_penalized",
    "stop/max_turn_tokens",
    "time/wait_s",
    "time/train_s",
    "eval/reward",
    "eval/reward_stderr",
    "eval/stop/max_turn_tokens",
)


def fitting(
    prompts: Sequence[tasks.Prompt], formatter: MessageFormatter, *, room: int
) -> list[tasks.Prompt]:
    """The prompts that take at most ``room`` tokens: an episode needs the
    rest for its turn."""
    return [
        each for each in prompts if len(formatter.build_generation_prompt(each.messages)) <= room
    ]


def _judge_retries(metrics: Mapping[str, float], prefix: str) -> str:
    """Request shares for a judge that retried, from means over the same episodes."""
    requests, retries, http_429, http_5xx = (
        metrics.get(prefix + name, 0.0) for name in JUDGE_REQUEST_METRICS
    )
    if not (requests > 0 and retries > 0):
        return ""
    judge = "eval judge" if prefix else "judge"
    return (
        f", {judge}: {retries / requests:.1%} of requests were retries "
        f"({http_429 / requests:.1%} got HTTP 429, {http_5xx / requests:.1%} HTTP 5xx)"
    )


def show(report: train_rl.StepReport, *, notebook_target: int | None = None) -> None:
    """Prints a report as one line: its step, then each of ``SHOWN_METRICS``
    it holds, with request shares for each judge that retried.
    The first line, of the step the run starts at, is the
    HealthBench check before any training. ``eval/reward`` times 100 is the
    check's HealthBench score. A step that saved the run's state adds a line
    naming the save. Pass the notebook's final step to show cell settings
    instead of command-line flags."""
    shown = [
        f"{name} {report.metrics[name]:.3f}" for name in SHOWN_METRICS if name in report.metrics
    ]
    if report.result is not None:
        shown.append(f"lr {report.result.lr:.3g}")
    print(
        f"step {report.step}: {', '.join(shown)}{tied_groups(report.metrics)}"
        f"{_judge_retries(report.metrics, '')}{_judge_retries(report.metrics, 'eval/')}"
    )
    if report.metrics.get("groups_trained") == 0:
        print(
            f"Warning: all answers to each question tied at step {report.step}. "
            "Check whether answers were cut off or the judge gave every answer the same score.",
            flush=True,
        )
    if report.checkpoint is not None:
        name = report.checkpoint.name
        if notebook_target is not None:
            if report.step < notebook_target:
                print(f"Saved step {report.step}. Wait for {name!r} to show ready_to_use.")
                print(
                    "To resume from it, paste these lines into Settings and rerun from there:\n"
                    f"RESUME_FROM = {name!r}\nSTEPS = {notebook_target}"
                )
            return
        print(
            f"Saved step {report.step}. Once the checkpoint is ready, resume with "
            f"--resume-from {name} and set --steps above {report.step}."
        )


def resume_hint(report: train_rl.StepReport, *, steps: int, notebook: bool) -> str:
    """How to continue to ``steps`` after an error, from ``report``, the last
    step that saved. In a notebook it gives cell settings instead of flags."""
    assert report.checkpoint is not None
    name = report.checkpoint.name
    if report.step >= steps:
        return f"Training reached step {steps} and saved it as {name!r} before this error."
    if notebook:
        return (
            f"The last save is step {report.step}. Once {name!r} shows ready_to_use, "
            "paste these lines into Settings and rerun from there:\n"
            f"RESUME_FROM = {name!r}\nSTEPS = {steps}"
        )
    return (
        f"The last save is step {report.step}. Once the checkpoint is ready, resume with "
        f"--resume-from {name} --steps {steps}."
    )


def require_keys(training: str | None, benchmark: str | None) -> None:
    """Check only the judges the run uses. A local judge may need no key."""
    if training and not os.environ.get(training, "").strip():
        raise SystemExit(
            f"Set {training} to your training judge provider's API key. "
            "The provider bills you separately from Looper, even with evaluation off."
        )
    if benchmark and not os.environ.get(benchmark, "").strip():
        raise SystemExit(
            f"Set {benchmark} to your HealthBench grader's API key, "
            "or pass --eval-conversations 0 to skip the paid checks."
        )

    for name in (training, benchmark):
        if name:
            key = os.environ[name]
            if not key.isascii() or not key.isprintable() or any(c in key for c in " '\""):
                raise SystemExit(
                    f"Paste the {name} key without quotes, spaces or hidden characters."
                )


async def check_judge(
    judge: JudgeClient.Config, *, transport: httpx.AsyncBaseTransport | None = None
) -> None:
    """Ask the judge one short question, with the settings the run's requests use.

    Raises:
        JudgeError: The API refused the request, as it does for a wrong key,
            URL or model. A failure that may pass later, such as a timeout or
            a rate limit, raises nothing: the run's own retries handle those.
    """
    once = dataclasses.replace(judge, max_attempts=1, timeout_s=min(judge.timeout_s, 60.0))
    question = [{"role": "user", "content": "Reply with OK."}]
    try:
        await JudgeClient(once, transport=transport).ask(question, str)
    except JudgeError as error:
        if error.retryable:
            return
        print("No data was downloaded and no GPUs were requested.", flush=True)
        raise


def prepare_data(
    args: argparse.Namespace,
    training_judge: JudgeClient.Config,
    benchmark_judge: JudgeClient.Config,
) -> tuple[MessageFormatter, TaskDataset, list[AgentSession.Config]]:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    formatter = message_formatter(args.model, tokenizer, enable_thinking=args.thinking)

    if args.data is None:
        print(tasks.DEFAULT_DATA_NOTICE + "\n")
    prompts = tasks.load(args.data)
    if args.prompts is not None:
        prompts = prompts[: args.prompts]
    kept = fitting(prompts, formatter, room=args.max_episode_tokens - args.max_turn_tokens)
    print(f"train: {len(kept)} prompts, of {len(prompts)} read")
    if not kept:
        raise SystemExit("no prompt fits --max-episode-tokens, so there is nothing to train")
    train_tasks = tasks.tasks(
        kept, judge=training_judge, max_episode_tokens=args.max_episode_tokens
    )
    dataset = TaskDataset(train_tasks, batch_size=args.batch_size, seed=args.seed)

    held_out = []
    if args.eval_conversations:
        print("Loading HealthBench for the before and after checks…", flush=True)
        chosen = healthbench.sample(healthbench.conversations(), args.eval_conversations)
        held_out = healthbench.tasks(
            chosen, judge=benchmark_judge, max_episode_tokens=args.eval_max_episode_tokens
        )
        print(f"HealthBench checks: {len(held_out)} conversations")
    return formatter, dataset, held_out


async def resumed(
    service: ServiceClient, training: TrainingConfig, name: str | None, *, steps: int
) -> TrainingConfig:
    """``training``, starting from the saved state ``name`` when there is one.

    Checked before the run asks for GPUs: a weights checkpoint cannot resume
    training, and a final step at or below the save's own trains nothing.
    """
    if name is None:
        return training
    saved = await service.get_checkpoint_by_name(name)
    if not isinstance(saved, StateCheckpoint):
        raise ValueError(
            f"{name!r} is a weights checkpoint. "
            "Training resumes only from a state checkpoint (saved with save_state)."
        )
    step = saved.version.step
    if steps <= step:
        raise ValueError(
            f"Training is already at step {step}, so a final step of {steps} trains nothing. "
            f"Set the final step to {step + 1} or higher."
        )
    print(f"Resuming from step {step}. Training to step {steps}.")
    return dataclasses.replace(training, model=None, init_checkpoint_id=saved.id)


async def main(args: argparse.Namespace, *, notebook: bool = False) -> list[train_rl.StepReport]:
    """Return the loop's reports. In a notebook, show the resume settings."""
    if args.steps < 1:
        raise SystemExit("Choose a positive final step, for example --steps 4.")
    if args.eval_conversations < 0:
        raise SystemExit("Use --eval-conversations 0 to skip evaluation or a positive count.")
    checking = args.eval_conversations != 0
    if checking and args.resume_from and not notebook:
        print("Resuming repeats both paid HealthBench checks. Use --eval-conversations 0 to skip.")
    benchmark_judge = healthbench.judge(
        model=args.benchmark_judge_model,
        base_url=args.benchmark_judge_url,
        api_key_env=args.benchmark_judge_key_env,
    )
    require_keys(
        args.training_judge_key_env,
        benchmark_judge.api_key_env if checking else None,
    )
    # Allow time for reasoning and queueing, and retry through short provider outages.
    training_judge = JudgeClient.Config(
        model=args.training_judge_model,
        base_url=args.training_judge_url,
        api_key_env=args.training_judge_key_env,
        temperature=1.0,
        max_tokens=args.training_judge_max_tokens,
        timeout_s=600.0,
        max_attempts=12,
        max_in_flight_per_judge=args.training_judge_concurrency,
    )
    kind = Full() if args.full else Lora(rank=args.lora_rank)
    rate = args.learning_rate
    if rate is None:
        rate = LEARNING_RATES["full" if args.full else "lora"]
    training = TrainingConfig(
        model=args.model,
        kind=kind,
        tokens_per_step=args.batch_size * args.group_size * args.expected_attempt_tokens,
        max_seq_len=args.max_episode_tokens,
        optimizer=AdamW(learning_rate=rate, weight_decay=0.1, max_grad_norm=1.0),
    )
    longest = max(args.max_episode_tokens, args.eval_max_episode_tokens if checking else 0)
    config = ServiceClient.Config(base_url=args.url, project=args.project, display_name="health-rl")
    print("Checking your judge URL, model and key…", flush=True)
    await check_judge(training_judge)
    if checking:
        await check_judge(benchmark_judge)
    print("Checking your Looper key and available credits…", flush=True)
    try:
        service = await config.build()
    # Hints are printed, not added as notes: IPython 7 doesn't display an exception's notes.
    except SpendRefused:
        print(
            "Check your organization’s balance and vouchers in Looper Billing. "
            "No data was downloaded and no GPUs were requested.",
            flush=True,
        )
        raise
    except Unauthenticated:
        print(f"Check that LOOPER_API_KEY is a valid API key for {args.url}.", flush=True)
        raise
    async with service:
        training = await resumed(service, training, args.resume_from, steps=args.steps)
        if args.resume_from:
            print(f"Learning rate {rate:g}, from this run's settings.")
        print(
            "Preparing the tokenizer and data. The first run may need to download them.", flush=True
        )
        # Keep session heartbeats running during downloads and tokenization.
        formatter, dataset, held_out = await asyncio.to_thread(
            prepare_data, args, training_judge, benchmark_judge
        )
        print(
            f"Starting the trainer for {args.model}. Waiting for GPUs can take several minutes.",
            flush=True,
        )
        startup_timeout_s = args.startup_timeout_minutes * 60
        training_client = await service.create_training_client(
            training, expected_steps=args.steps, timeout_s=startup_timeout_s
        )
        print(
            f"job {service.session.id}, run {training_client.run_id} "
            "(the portal's Training tab lists the job)",
            flush=True,
        )
        print("Starting the sampler that generates answers…", flush=True)
        sampling_client = await training_client.create_sampling_client(
            max_seq_len=longest,
            # The most answers ever in flight: the step's and those of the steps ahead.
            max_concurrent_sequences=min(
                args.concurrency,
                args.batch_size * args.group_size * (args.max_policy_lag + 1),
            ),
            timeout_s=startup_timeout_s,
        )

        if checking:
            print("Running the first HealthBench check before training.", flush=True)
        else:
            print("Generating answers and waiting for judge scores.", flush=True)

        penalty = None
        if args.penalty_factor > 0:
            penalty = LengthPenalty(
                max_tokens=args.max_turn_tokens,
                buffer_tokens=args.penalty_buffer,
                factor=args.penalty_factor,
            )
        loop_config = train_rl_async.Config(
            params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0),
            group_size=args.group_size,
            loss=Dapo(),
            length_penalty=penalty,
            drop_tied_groups=True,
            eval_params=SamplingParams(
                max_tokens=args.eval_max_turn_tokens, temperature=0.6, top_p=0.95
            ),
            eval_every=args.eval_every,
            save_every=args.save_every,
            max_policy_lag=args.max_policy_lag,
        )
        saves: list[train_rl.StepReport] = []

        def on_step(report: train_rl.StepReport) -> None:
            show(report, notebook_target=args.steps if notebook else None)
            if report.checkpoint is not None:
                saves.append(report)

        try:
            reports = await train_rl_async.train(
                training_client,
                sampling_client,
                dataset,
                loop_config,
                formatter=formatter,
                steps=args.steps,
                eval_tasks=held_out,
                on_step=on_step,
            )
        # Printed, not added as a note: IPython 7 doesn't display an exception's notes.
        except BaseException:
            if saves:
                print(resume_hint(saves[-1], steps=args.steps, notebook=notebook), flush=True)
            raise

        name = args.checkpoint or f"health-rl-{uuid4().hex[:8]}"
        if not any(report.metrics.get("groups_trained", 0) > 0 for report in reports):
            print(
                "Warning: rewards tied in every group at every step. "
                "Check the scores before using this checkpoint."
            )
        print(f"Reached step {args.steps}. Saving checkpoint {name!r}…", flush=True)
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        ready = await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print(f"checkpoint {name!r}: {ready.state.value}, {ready.size_bytes} bytes")
        print(f"Find {name!r} under Checkpoints in project {args.project!r}.")
        if notebook:
            print(
                "To train further, paste this line into Settings, "
                f"raise STEPS above {args.steps} and rerun from there:\nRESUME_FROM = {name!r}"
            )
    return reports


async def sample(url: str, project: str, model: str, checkpoint: str, question: str) -> None:
    """Prints ``checkpoint``'s answer to ``question``, asked as the recipe's
    defaults train a prompt: one user turn, with the default thinking mode
    and token limits. It starts a sampler of the checkpoint, which Looper
    bills, and calls no judge.

    Args:
        url: Looper API URL.
        project: The project that holds the checkpoint.
        model: The checkpoint's base model, for its tokenizer.
        checkpoint: A ready checkpoint's name in the project.
        question: The user's message.
    """
    defaults = arguments()
    episode_tokens = defaults.get_default("max_episode_tokens")
    tokenizer = AutoTokenizer.from_pretrained(model)
    formatter = message_formatter(
        model, tokenizer, enable_thinking=defaults.get_default("thinking")
    )
    prompt = formatter.build_generation_prompt([{"role": "user", "content": question}])
    if len(prompt) >= episode_tokens:
        raise ValueError(
            f"The question is {len(prompt)} tokens, and a question and its answer together "
            f"may use {episode_tokens}. Shorten the question."
        )
    # The temperature and top_p of the HealthBench checks.
    params = SamplingParams(
        max_tokens=min(defaults.get_default("max_turn_tokens"), episode_tokens - len(prompt)),
        temperature=0.6,
        top_p=0.95,
        stop_token_ids=formatter.stop_token_ids,
    )
    sampler_config = SamplerConfig(
        checkpoint_name=checkpoint, max_seq_len=episode_tokens, max_concurrent_sequences=1
    )
    config = ServiceClient.Config(base_url=url, project=project, display_name="health-rl")
    async with await config.build() as service:
        print(f"Starting a sampler of {checkpoint!r}. This can take several minutes.", flush=True)
        sampler = await service.create_sampling_client(sampler_config, timeout_s=20 * 60)
        try:
            print("Waiting for the answer…", flush=True)
            result = await (await sampler.sample(prompt, params=params)).result(timeout_s=600)
        finally:
            await sampler.stop()
    reply, _ = formatter.parse_response(result.sequences[0].token_ids)
    print(f"\n{question}\n")
    print(
        reply["content"].strip()
        or "(No answer: the reply ended while the model was still reasoning. "
        "Ask a shorter or simpler question.)"
    )


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=RecipeHelp,
        description="Train on medical questions. Your judge providers bill separately from Looper.",
        epilog="For a short trial, supply --training-judge-url and add --prompts 64 --steps 4 "
        "--batch-size 8 --concurrency 64 --eval-conversations 0. Only the training judge is used.",
    )
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="Looper API URL")
    parser.add_argument(
        "--project",
        default=os.environ.get("LOOPER_PROJECT", "my-first-project"),
        help="Looper project for this run (set with LOOPER_PROJECT)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B", help="base model")
    parser.add_argument(
        "--tokenizer", help="tokenizer name or directory (uses the model’s tokenizer if omitted)"
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the model reason before it answers; only the answer is graded",
    )
    parser.add_argument(
        "--data",
        help="JSONL file or Hugging Face dataset of prompts and rubrics (default: RubricHub)",
    )
    parser.add_argument(
        "--prompts", type=int, help="limit training to the first N prompts (default: all)"
    )
    parser.add_argument(
        "--training-judge-url",
        required=True,
        help="required base URL for the judge. The recipe adds /chat/completions",
    )
    parser.add_argument(
        "--training-judge-model",
        default="openai/gpt-oss-120b",
        help="model that grades training answers",
    )
    parser.add_argument(
        "--training-judge-key-env",
        default="TRAINING_JUDGE_API_KEY",
        help="training judge key variable (use 'none' for a server without authentication)",
    )
    parser.add_argument(
        "--training-judge-concurrency",
        type=int,
        default=DEFAULT_JUDGE_CONCURRENCY,
        help="maximum simultaneous training judge requests across all episodes",
    )
    parser.add_argument(
        "--benchmark-judge-url",
        default=healthbench.BENCHMARK_JUDGE_URL,
        help="base URL for the HealthBench grader",
    )
    parser.add_argument(
        "--benchmark-judge-model",
        default=healthbench.BENCHMARK_JUDGE_MODEL,
        help="grading model for HealthBench",
    )
    parser.add_argument(
        "--benchmark-judge-key-env",
        default="BENCHMARK_JUDGE_API_KEY",
        help="environment variable for the evaluation key (unused with --eval-conversations 0)",
    )
    parser.add_argument(
        "--training-judge-max-tokens", type=int, default=8192, help="a judge reply's token limit"
    )
    parser.add_argument(
        "--eval-conversations",
        type=int,
        default=500,
        help="conversations per paid check before and after training. Use 0 to skip both",
    )
    parser.add_argument(
        "--eval-every", type=int, help="steps between HealthBench checks; only before and after"
    )
    parser.add_argument(
        "--save-every", type=int, default=25, help="steps between saves of the run's state"
    )
    parser.add_argument(
        "--resume-from",
        help="a save the recipe printed, such as 'run-…-step-300': the run continues from its "
        "step, with its weights and optimizer state; pass the settings that run had",
    )
    parser.add_argument("--lora-rank", type=int, default=32, help="rank of the LoRA adapters")
    parser.add_argument(
        "--full",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="train every parameter, as Goaly's runs did, instead of a LoRA",
    )
    parser.add_argument(
        "--max-turn-tokens",
        type=int,
        default=12288,
        help="the most tokens sampled for an answer, its reasoning included",
    )
    parser.add_argument(
        "--max-episode-tokens",
        type=int,
        default=14336,
        help="an attempt's token budget: its prompt and its answer together",
    )
    parser.add_argument(
        "--expected-attempt-tokens",
        type=int,
        default=7500,
        help="an average attempt's tokens, prompt and answer, which sizes the trainer: "
        "Goaly's Qwen3.5-4B answers averaged about 7,000 tokens",
    )
    parser.add_argument(
        "--eval-max-turn-tokens",
        type=int,
        default=32768,
        help="the most tokens sampled for a HealthBench answer",
    )
    parser.add_argument(
        "--eval-max-episode-tokens",
        type=int,
        default=36864,
        help="a HealthBench attempt's token budget",
    )
    parser.add_argument(
        "--penalty-buffer",
        type=int,
        default=4096,
        help="how many tokens before --max-turn-tokens the length penalty starts",
    )
    parser.add_argument(
        "--penalty-factor",
        type=float,
        default=0.5,
        help="the length penalty at --max-turn-tokens; 0 for none",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="final optimizer step (from step 63, use 78 for 15 more steps)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="prompts per step")
    parser.add_argument("--group-size", type=int, default=8, help="attempts per prompt")
    parser.add_argument(
        "--max-policy-lag",
        type=int,
        default=2,
        help="steps sampling and grading may run ahead of training: raise it while "
        "time/wait_s is longer than time/train_s",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=256,
        help="answers the sampler writes at once, which sets how many GPUs it gets",
    )
    parser.add_argument(
        "--startup-timeout-minutes",
        type=int,
        default=60,
        help="minutes to wait for the trainer and sampler to start, separately, "
        "including the GPU queue and model loading (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=0, help="fixes each pass's order")
    parser.add_argument(
        "--learning-rate",
        type=float,
        help=f"initial learning rate (LoRA {LEARNING_RATES['lora']:g}, "
        f"full training {LEARNING_RATES['full']:g})",
    )
    parser.add_argument("--checkpoint", help="the checkpoint's name; health-rl-… by default")
    return parser


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line, with ``none`` as a judge's key variable read as no key."""
    parser = arguments()
    args = parser.parse_args(argv)
    if args.startup_timeout_minutes < 1:
        parser.error("--startup-timeout-minutes must be at least 1")
    if args.training_judge_concurrency < 1:
        parser.error("--training-judge-concurrency must be at least 1")
    for name in ("training_judge_key_env", "benchmark_judge_key_env"):
        if getattr(args, name) is not None and getattr(args, name).lower() == "none":
            setattr(args, name, None)
    return args


if __name__ == "__main__":
    show_progress()
    asyncio.run(main(parse()))
