# Full SFT with the cookbook

This page fine-tunes **every weight** of a model on your own examples, which is called full fine-tuning. It's the same supervised fine-tuning (SFT) as [LoRA SFT on your data](cookbook-sft-lora.md), with the same data, loop and checks. Only the run's settings change.

**Start with LoRA.** A LoRA trains a small set of extra weights, needs far fewer GPUs, and is enough for most tasks. Switch to full fine-tuning when:

- **LoRA stops improving,** and you need the model to change more, for example to learn a lot of new knowledge.
- **You want a standalone model.** A full checkpoint downloads as a complete model, while a LoRA downloads as an adapter you load on top of the original.

Full fine-tuning needs many more GPUs, so it costs more, and each checkpoint is a full copy of the model. [LoRA or full fine-tuning](https://looper.goaly.ai/wiki/lora-or-full.html) compares the two.

To try it first, **Open in Colab Notebook**, at the top of this page, runs a short trial of [the script below](#run-your-own-script) in your browser. It trains `Qwen/Qwen3.5-4B`, a smaller model, so the trial is quicker and cheaper, and then tries the trained model.

This page covers:

- [Before you start](#before-you-start): what you need, and your data.
- [Run the ready-made script](#run-the-ready-made-script): train every weight with one command.
- [Run your own script](#run-your-own-script): the same training, as a script you can change.
- [What changes from LoRA](#what-changes-from-lora): the learning rate, the limits and the checkpoint.
- [Try the trained model](#try-the-trained-model): ask it questions.

## Before you start

- **Set up the SDK, your key and the cookbook,** as in [Before you start](cookbook-sft-lora.md#before-you-start) on the LoRA page.
- **Get your data ready,** as in [Get your data ready](cookbook-sft-lora.md#get-your-data-ready). The file is the same for LoRA and full fine-tuning: a JSONL file with one conversation per line.

## Run the ready-made script

Set `LOOPER_API_KEY` in the shell. From the directory containing your data, add `--full` to the LoRA command:

```bash
python -m looper_cookbook.recipes.sft_basic --data my_conversations.jsonl --full
```

It trains every weight of `Qwen/Qwen3.5-9B` on your file for one pass, at a learning rate of 1e-5, saves a checkpoint, and waits until the checkpoint is ready. As it trains, it prints each step's loss. At the end, it prints the checkpoint's name.

### Options

The options you're most likely to change:

| Option | Default | What it sets |
|---|---|---|
| `--model` | `Qwen/Qwen3.5-9B` | The model to train. See [Available models](https://looper.goaly.ai/wiki/models.html). |
| `--epochs` | 1 | How many times to go through your file. |
| `--batch-size` | 64 | How many conversations each training step uses. |
| `--learning-rate` | 1e-5 with `--full` | How big each update is. Keep it far below LoRA's 5e-4. |
| `--max-seq-len` | 2048 | The longest conversation it can train on, in tokens. |
| `--thinking` | Off | Turn this on if your assistant messages have `reasoning_content`. |
| `--checkpoint` | `sft-basic-` and a random id | The checkpoint's name. |
| `--project` | `my-first-project`, or `LOOPER_PROJECT` if you set it | Where Looper keeps your training runs and checkpoints. Looper creates the project the first time you use it. |

[Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html#learning-rate) gives starting learning rates for both kinds. Add `--help` to the command to list every option.

## Run your own script

This script is the LoRA page's script with two changes: the run's `kind` is `Full()`, and the learning rate is much lower. It uses the project in `LOOPER_PROJECT`, or `my-first-project` if you haven't set one. Save it as `sft_full.py`, set `LOOPER_API_KEY`, and run it with `python sft_full.py`:

```python
import asyncio
import os
from uuid import uuid4

from transformers import AutoTokenizer

from looper_cookbook import train_sft
from looper_cookbook.datasets.conversations import ChatDataset, read_conversations
from looper_cookbook.message_formatters.models import message_formatter
from looper_sdk import AdamW, Full, ServiceClient, TrainingConfig

MODEL = "Qwen/Qwen3.5-9B"
DATA = "my_conversations.jsonl"
MAX_SEQ_LEN = 2048
BATCH_SIZE = 64
EPOCHS = 1
LEARNING_RATE = 1e-5  # about 50 times lower than a LoRA's 5e-4

# Turn the conversations into training data, in batches.
tokenizer = AutoTokenizer.from_pretrained(MODEL)
formatter = message_formatter(MODEL, tokenizer, enable_thinking=False)
conversations = read_conversations(DATA)
dataset = ChatDataset(
    conversations, formatter, batch_size=BATCH_SIZE, max_seq_len=MAX_SEQ_LEN, seed=0
)
steps = EPOCHS * len(dataset)
largest = max(sum(len(datum.tokens) for datum in dataset.batch(step)) for step in range(steps))
print(f"{len(conversations)} conversations, {steps} steps")

# The training run on Looper, and the cookbook's loop on your machine.
training = TrainingConfig(
    model=MODEL,
    kind=Full(),
    tokens_per_step=max(MAX_SEQ_LEN, largest),
    max_seq_len=MAX_SEQ_LEN,
    optimizer=AdamW(learning_rate=LEARNING_RATE, betas=(0.9, 0.95), max_grad_norm=1.0),
)
loop_config = train_sft.Config(learning_rate=LEARNING_RATE, schedule="linear", steps_ahead=1)


def report(step):
    loss = step.loss_sum / step.weighted_targets
    print(f"step {step.step}/{steps}: loss {loss:.4f}")


async def main():
    config = ServiceClient.Config(
        project=os.environ.get("LOOPER_PROJECT", "my-first-project"),
        display_name="sft-full",
    )
    async with await config.build() as service:
        print("starting the run, which can take a few minutes...")
        training_client = await service.create_training_client(
            training, expected_steps=steps, timeout_s=20 * 60
        )
        await train_sft.train(training_client, dataset, loop_config, steps=steps, on_step=report)

        name = f"sft-full-{uuid4().hex[:8]}"
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print("saved the trained model as", name)


asyncio.run(main())
```

[Run your own script](cookbook-sft-lora.md#run-your-own-script) on the LoRA page says what to change in it, and which tutorial explains each part.

## What changes from LoRA

- **The learning rate must be much lower:** about 1e-5, where a LoRA uses 5e-4. With a LoRA's rate, full training changes the model far too much in one step: the loss jumps, or turns into `nan`. If it does, lower the rate further. The loop starts the run at this rate and lowers it over the run.
- **It needs many more GPUs,** because every weight, and the optimizer's state for each one, has to fit on them. So it costs more per step.
- **Some models allow shorter examples.** For example, `Qwen/Qwen3.8-27B` trains examples up to 131,072 tokens in full, and 262,144 as a LoRA. [Available models](https://looper.goaly.ai/wiki/models.html#training-models) lists each model's limits.
- **The checkpoint is the whole model.** You sample it the same way as a LoRA's. A download is a complete model in the standard Hugging Face format, which runs on its own. See [Checkpoint](https://looper.goaly.ai/wiki/checkpoint.html).
- **Everything else stays the same:** your data, the cookbook's loop, and how you watch it. See [Is it working?](cookbook-sft-lora.md#is-it-working) and [Keep your program running](cookbook-sft-lora.md#keep-your-program-running) on the LoRA page.

## Try the trained model

Use `try.py` from [Try the trained model](cookbook-sft-lora.md#try-the-trained-model) on the LoRA page, with your checkpoint's name. A full checkpoint loads the same way as a LoRA's.

## Where to go next

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../tutorials/index.md), starting with [101: Hello Looper](../tutorials/101_hello_looper.ipynb) |
| Train with RL | [LoRA RL on your data](cookbook-rl-lora.md) or [Full RL on your data](cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../tutorials/301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
