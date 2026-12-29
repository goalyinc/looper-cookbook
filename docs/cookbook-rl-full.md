# Full RL with the cookbook

This page trains **every weight** of a model with reinforcement learning (RL), which is called full fine-tuning. It's the same RL as [LoRA RL on your data](cookbook-rl-lora.md), with the same problems, loop and checks. Only the run's settings change.

**Start with LoRA.** A LoRA trains a small set of extra weights, needs far fewer GPUs, and is enough for most tasks. Switch to full fine-tuning when:

- **LoRA stops improving,** and the held-out score levels off below where you need it.
- **You want a standalone model.** A full checkpoint downloads as a complete model, while a LoRA downloads as an adapter you load on top of the original.

Full fine-tuning needs many more GPUs, so it costs more, and each checkpoint is a full copy of the model. [LoRA or full fine-tuning](https://looper.goaly.ai/wiki/lora-or-full.html) compares the two.

To try it first, **Open in Colab Notebook**, at the top of this page, runs a short trial of [the script below](#run-your-own-script) in your browser. It trains `Qwen/Qwen3.5-4B`, a smaller model, so the trial is quicker and cheaper, and then tries the trained model.

This page covers:

- [Before you start](#before-you-start): what you need, and your problems.
- [Run the ready-made script](#run-the-ready-made-script): train every weight with one command.
- [Run your own script](#run-your-own-script): the same training, as a script you can change.
- [What changes from LoRA](#what-changes-from-lora): the learning rate, the limits and the checkpoint.

## Before you start

- **Set up the SDK, your key and the cookbook,** as in [Before you start](cookbook-rl-lora.md#before-you-start) on the LoRA page.
- **Choose your problems and get them ready,** as in [Choose your problems](cookbook-rl-lora.md#choose-your-problems) and [Get your data ready](cookbook-rl-lora.md#get-your-data-ready). The files are the same for LoRA and full fine-tuning.

## Run the ready-made script

Set `LOOPER_API_KEY` in the shell. From the directory containing your data, add `--full` to the LoRA command:

```bash
python -m looper_cookbook.recipes.rl_basic --data my_problems.jsonl --eval-data my_held_out.jsonl --full
```

It trains every weight of `Qwen/Qwen3.5-9B` for 50 steps, at a learning rate of 1e-6, then saves a checkpoint. It measures the held-out problems before the first step and after the last, and prints the share it got right each time. At the end, it prints the checkpoint's name.

### Options

The options you're most likely to change:

| Option | Default | What it sets |
|---|---|---|
| `--model` | `Qwen/Qwen3.5-9B` | The model to train. See [Available models](https://looper.goaly.ai/wiki/models.html). |
| `--steps` | 50 | How many training steps to run. |
| `--batch-size` | 32 | How many problems each step uses. |
| `--group-size` | 16 | How many answers the model writes to each problem. |
| `--max-turn-tokens` | 512 | The longest answer the model can write, in tokens. An answer that runs out of room scores 0. |
| `--learning-rate` | 1e-6 with `--full` | How big each update is. Keep it far below LoRA's 8e-5. |
| `--eval-every` | Only before and after | How often to measure the held-out problems. |
| `--thinking` | Off | Let the model reason before it answers. |
| `--project` | `my-first-project`, or `LOOPER_PROJECT` if you set it | Where Looper keeps your training runs and checkpoints. Looper creates the project the first time you use it. |

[Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html#learning-rate) gives starting learning rates for both kinds. Add `--help` to the command to list every option.

## Run your own script

This script is the LoRA page's script with two changes: the run's `kind` is `Full()`, and the learning rate is much lower. It uses the project in `LOOPER_PROJECT`, or `my-first-project` if you haven't set one. Save it as `rl_full.py`, set `LOOPER_API_KEY`, and run it with `python rl_full.py`. It holds out the last `HELD_OUT` problems in your file:

```python
import asyncio
import json
import os
from uuid import uuid4

from transformers import AutoTokenizer

from looper_cookbook import train_rl
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.message_formatters.models import message_formatter
from looper_cookbook.verifiers.final_number import FinalNumber
from looper_sdk import AdamW, Full, SamplingParams, ServiceClient, TrainingConfig

MODEL = "Qwen/Qwen3.5-9B"
DATA = "my_problems.jsonl"
HELD_OUT = 50
LEARNING_RATE = 1e-6  # about 80 times lower than a LoRA's 8e-5
MAX_TURN_TOKENS = 512
BATCH_SIZE = 32
GROUP_SIZE = 16
STEPS = 50
INSTRUCTION = "Solve it step by step, then give the final answer as a number after '####'."

tokenizer = AutoTokenizer.from_pretrained(MODEL)
formatter = message_formatter(MODEL, tokenizer, enable_thinking=False)
with open(DATA, encoding="utf-8") as lines:
    problems = [json.loads(line) for line in lines if line.strip()]


def asked(problem):
    return [{"role": "user", "content": f"{problem['question']}\n{INSTRUCTION}"}]


# The most tokens one attempt can use: the longest question, and the longest answer.
episode_tokens = (
    max(len(formatter.build_generation_prompt(asked(problem))) for problem in problems)
    + MAX_TURN_TOKENS
)


def task(problem):
    return AgentSession.Config(
        messages=asked(problem),
        verifier=FinalNumber.Config(answer=str(problem["answer"])),
        max_episode_tokens=episode_tokens,
    )


tasks = [task(problem) for problem in problems]
train_tasks, held_out = tasks[:-HELD_OUT], tasks[-HELD_OUT:]
dataset = TaskDataset(train_tasks, batch_size=BATCH_SIZE, seed=0)
print(f"{len(train_tasks)} problems to train on, {len(held_out)} held out")

training = TrainingConfig(
    model=MODEL,
    kind=Full(),
    tokens_per_step=BATCH_SIZE * GROUP_SIZE * episode_tokens,
    max_seq_len=episode_tokens,
    optimizer=AdamW(learning_rate=LEARNING_RATE, betas=(0.9, 0.95), max_grad_norm=1.0),
)
loop_config = train_rl.Config(
    params=SamplingParams(max_tokens=MAX_TURN_TOKENS, temperature=1.0),
    group_size=GROUP_SIZE,
    eval_every=10,
)


def report(step):
    if step.result is None:
        print(f"before training: held out {step.metrics['eval/reward']:.3f}")
        return
    line = (
        f"step {step.step}/{STEPS}: reward {step.metrics['reward']:.3f}, "
        f"{step.metrics['groups_trained']:.0f} of {step.metrics['groups']:.0f} groups trained"
    )
    if "eval/reward" in step.metrics:
        line += f", held out {step.metrics['eval/reward']:.3f}"
    print(line)


async def main():
    config = ServiceClient.Config(
        project=os.environ.get("LOOPER_PROJECT", "my-first-project"),
        display_name="rl-full",
    )
    async with await config.build() as service:
        print("starting the run and its sampler, which can take a few minutes...")
        training_client = await service.create_training_client(
            training, expected_steps=STEPS, timeout_s=20 * 60
        )
        sampler = await training_client.create_sampling_client(
            max_seq_len=episode_tokens,
            max_concurrent_sequences=min(192, BATCH_SIZE * GROUP_SIZE),
            timeout_s=20 * 60,
        )
        await train_rl.train(
            training_client,
            sampler,
            dataset,
            loop_config,
            formatter=formatter,
            steps=STEPS,
            eval_tasks=held_out,
            on_step=report,
        )

        name = f"rl-full-{uuid4().hex[:8]}"
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print("saved the trained model as", name)


asyncio.run(main())
```

[Run your own script](cookbook-rl-lora.md#run-your-own-script) on the LoRA page says what to change in it, and which tutorial explains each part. To try the trained model, use `try.py` from [Try the trained model](cookbook-sft-lora.md#try-the-trained-model), with the same instruction after your question.

## What changes from LoRA

- **The learning rate must be much lower:** about 1e-6, where a LoRA uses 8e-5. With a LoRA's rate, full training changes the model far too much in one step: its answers can fall apart, and the reward drops instead of rising. If that happens, lower the rate further. The RL loops train every step at this one rate.
- **It needs many more GPUs,** because every weight, and the optimizer's state for each one, has to fit on them. So it costs more per step.
- **Some models allow shorter examples.** For example, `Qwen/Qwen3.8-27B` trains examples up to 131,072 tokens in full, and 262,144 as a LoRA. [Available models](https://looper.goaly.ai/wiki/models.html#training-models) lists each model's limits.
- **The checkpoint is the whole model.** You sample it the same way as a LoRA's. A download is a complete model in the standard Hugging Face format, which runs on its own. See [Checkpoint](https://looper.goaly.ai/wiki/checkpoint.html).
- **Everything else stays the same:** your problems, the verifier, the cookbook's loop, and the numbers to watch. See [Is it working?](cookbook-rl-lora.md#is-it-working) and [Keep your program running](cookbook-rl-lora.md#keep-your-program-running) on the LoRA page.

## Where to go next

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../tutorials/index.md), starting with [101: Hello Looper](../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](cookbook-sft-lora.md) or [Full SFT on your data](cookbook-sft-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../tutorials/301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
