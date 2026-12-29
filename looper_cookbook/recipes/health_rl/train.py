"""RL on medical questions graded by rubrics, checked on HealthBench, through
the cookbook's RL loop. The recipe's page is ``README.md``.

``main`` is these steps, in order:

1. **The judges.** The training reward's judge, gpt-oss-120B at
   ``--training-judge-url``, any provider that serves it, and, for the HealthBench checks,
   GPT-4.1 by default, the official setup's grader (``--benchmark-judge-*``
   picks another). The recipe stops at once if a judge's key is
   missing from the environment.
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
5. **The loop.** ``train_rl_async.train`` takes ``--steps`` steps with
   DAPO's loss, each reward with DAPO's overlong penalty added
   (``--penalty-buffer``, ``--penalty-factor``) after groups whose judge
   rewards all tie are dropped and replaced (DAPO's dynamic sampling), and
   ``show`` prints each report as a line. Grading an answer takes two judge calls, run at the
   same time, so the next ``--max-policy-lag`` steps' attempts are sampled
   and graded while the trainer trains: with none ahead, the trainer
   would wait for every step's grading.
   The run's state is saved every ``--save-every`` steps, and each save is
   printed. ``--resume-from`` starts a new run from one, at its step, so a
   run that stopped, as when its judge failed, continues from its last save.
6. **The checkpoint.** The recipe saves one and waits until it is uploaded.

    TRAINING_JUDGE_API_KEY=… BENCHMARK_JUDGE_API_KEY=… LOOPER_API_KEY=sk-… \\
        python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1

A trial that takes minutes and pays for no HealthBench grading:

    python -m looper_cookbook.recipes.health_rl.train \\
        --training-judge-url https://your-provider.example/v1 \\
        --prompts 64 --steps 4 --batch-size 8 --eval-conversations 0
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import os
from collections.abc import Sequence
from uuid import uuid4

from transformers import AutoTokenizer

from looper_cookbook import train_rl, train_rl_async
from looper_cookbook.algorithms.length_penalty import LengthPenalty
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.message_formatters.base import MessageFormatter
from looper_cookbook.message_formatters.models import message_formatter
from looper_cookbook.recipes.health_rl import healthbench, tasks
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_sdk import (
    DEFAULT_BASE_URL,
    AdamW,
    Dapo,
    Full,
    Lora,
    SamplingParams,
    ServiceClient,
    StateCheckpoint,
    TrainingConfig,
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


def show(report: train_rl.StepReport) -> None:
    """Prints a report as one line: its step, then each of ``SHOWN_METRICS``
    it holds. The first line, of the step the run starts at, is the
    HealthBench check before any training. ``eval/reward`` times 100 is the
    check's HealthBench score. A step that saved the run's state adds a line
    naming the save, which ``--resume-from`` takes."""
    shown = [
        f"{name} {report.metrics[name]:.3f}" for name in SHOWN_METRICS if name in report.metrics
    ]
    print(f"step {report.step}: {', '.join(shown)}")
    if report.checkpoint is not None:
        name = report.checkpoint.name
        print(f"saved {name!r}: --resume-from {name} continues the run from step {report.step}")


def require_keys(*names: str | None) -> None:
    """Stops the recipe, before anything starts, when a judge's key is
    missing from the environment."""
    missing = [name for name in names if name is not None and not os.environ.get(name)]
    if missing:
        raise SystemExit(
            f"set {' and '.join(missing)} first: the judges read their API keys from "
            "the environment. --eval-conversations 0 skips the HealthBench checks, "
            "which need BENCHMARK_JUDGE_API_KEY"
        )


async def main(args: argparse.Namespace) -> list[train_rl.StepReport]:
    """Runs the recipe, and returns the loop's reports."""
    # 1. The judges, each read from its own API.
    checking = args.eval_conversations != 0
    benchmark_judge = healthbench.judge(
        model=args.benchmark_judge_model,
        base_url=args.benchmark_judge_url,
        api_key_env=args.benchmark_judge_key_env,
    )
    require_keys(
        args.training_judge_key_env,
        benchmark_judge.api_key_env if checking else None,
    )
    training_judge = JudgeClient.Config(
        model=args.training_judge_model,
        base_url=args.training_judge_url,
        api_key_env=args.training_judge_key_env,
        temperature=1.0,
        max_tokens=args.training_judge_max_tokens,
        # The judge reasons before its verdict, and a busy server queues requests.
        timeout_s=600.0,
        # A JudgeError ends the run, so ride out a few minutes of rate limits or outage.
        max_attempts=12,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    formatter = message_formatter(args.model, tokenizer, enable_thinking=args.thinking)

    # 2. The tasks the run trains on, a batch of them a step.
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

    # 3. The HealthBench checks. Nothing sampled for them trains.
    held_out = []
    if checking:
        chosen = healthbench.sample(healthbench.conversations(), args.eval_conversations)
        held_out = healthbench.tasks(
            chosen, judge=benchmark_judge, max_episode_tokens=args.eval_max_episode_tokens
        )
        print(f"HealthBench checks: {len(held_out)} conversations")

    # 4. The run and its sampler: the run sized for training's episodes, the sampler for both.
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
    async with await config.build() as service:
        if args.resume_from is not None:
            saved = await service.get_checkpoint_by_name(args.resume_from)
            if not isinstance(saved, StateCheckpoint):
                raise SystemExit(f"{args.resume_from!r} holds weights alone: resume from a save")
            # The new run starts at the save's step, with its weights and optimizer state.
            training = dataclasses.replace(training, model=None, init_checkpoint_id=saved.id)
        print("starting the run and its sampler; each can take minutes")
        training_client = await service.create_training_client(
            training, expected_steps=args.steps, timeout_s=20 * 60
        )
        sampling_client = await training_client.create_sampling_client(
            max_seq_len=longest,
            # The most answers ever in flight: the step's and those of the steps ahead.
            max_concurrent_sequences=min(
                args.concurrency,
                args.batch_size * args.group_size * (args.max_policy_lag + 1),
            ),
            timeout_s=20 * 60,
        )

        # 5. The loop: an optimizer step per batch, and a printed line per report.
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
        reports = await train_rl_async.train(
            training_client,
            sampling_client,
            dataset,
            loop_config,
            formatter=formatter,
            steps=args.steps,
            eval_tasks=held_out,
            on_step=show,
        )

        # 6. The checkpoint, saved and then waited for until it is uploaded.
        name = args.checkpoint or f"health-rl-{uuid4().hex[:8]}"
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        ready = await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print(f"checkpoint {name!r}: {ready.state.value}, {ready.size_bytes} bytes")
    return reports


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RL on medical questions graded by rubrics, checked on HealthBench."
    )
    parser.add_argument("--url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--project",
        default=os.environ.get("LOOPER_PROJECT", "my-first-project"),
        help="the project to save into: $LOOPER_PROJECT, or my-first-project if it is unset",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--tokenizer", help="the tokenizer's name or directory; the model's")
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the model reason before it answers; only the answer is graded",
    )
    parser.add_argument(
        "--data", help="a JSONL file or Hugging Face dataset of prompts and rubrics; RubricHub's"
    )
    parser.add_argument("--prompts", type=int, help="train on the first this many prompts; all")
    parser.add_argument(
        "--training-judge-url",
        required=True,
        help="the chat-completions API of any provider that serves the judge model",
    )
    parser.add_argument("--training-judge-model", default="openai/gpt-oss-120b")
    parser.add_argument(
        "--training-judge-key-env",
        default="TRAINING_JUDGE_API_KEY",
        help="the environment variable holding the judge's key; 'none' for a server without one",
    )
    parser.add_argument(
        "--benchmark-judge-url",
        default=healthbench.BENCHMARK_JUDGE_URL,
        help="the HealthBench grader's chat-completions API; the official setup's",
    )
    parser.add_argument(
        "--benchmark-judge-model",
        default=healthbench.BENCHMARK_JUDGE_MODEL,
        help="the HealthBench grader; the official setup's, GPT-4.1, so scores compare",
    )
    parser.add_argument(
        "--benchmark-judge-key-env",
        default="BENCHMARK_JUDGE_API_KEY",
        help="the environment variable holding the grader's key; 'none' for none",
    )
    parser.add_argument(
        "--training-judge-max-tokens", type=int, default=8192, help="a judge reply's token limit"
    )
    parser.add_argument(
        "--eval-conversations",
        type=int,
        default=500,
        help="HealthBench conversations each check grades with GPT-4.1; 5000 for all, 0 for none",
    )
    parser.add_argument(
        "--eval-every", type=int, help="steps between HealthBench checks; only before and after"
    )
    parser.add_argument(
        "--save-every", type=int, default=100, help="steps between saves of the run's state"
    )
    parser.add_argument(
        "--resume-from",
        help="a save the recipe printed, such as 'run-…-step-300': the run continues from its "
        "step, with its weights and optimizer state; pass the settings that run had",
    )
    parser.add_argument("--lora-rank", type=int, default=32)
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
    parser.add_argument("--steps", type=int, default=500, help="optimizer steps")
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
    parser.add_argument("--seed", type=int, default=0, help="fixes each pass's order")
    parser.add_argument("--learning-rate", type=float, help="the run's rate")
    parser.add_argument("--checkpoint", help="the checkpoint's name; health-rl-… by default")
    return parser


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line, with ``none`` as a judge's key variable read as no key."""
    args = arguments().parse_args(argv)
    for name in ("training_judge_key_env", "benchmark_judge_key_env"):
        if getattr(args, name) is not None and getattr(args, name).lower() == "none":
            setattr(args, name, None)
    return args


if __name__ == "__main__":
    asyncio.run(main(parse()))
