# Tutorials

New to Looper? Start with [Introduction to Looper](https://looper.goaly.ai/wiki/introduction.html) and the [Quickstart](https://looper.goaly.ai/wiki/quickstart.html).

**Tutorials or recipes?** The tutorials teach you how training on Looper works, one step at a time, using small sample data that comes with them. The [recipes](../docs/recipes.md) do the real job: they train a model on your own data, with one command or a short script. If you already have your data and know how SFT or RL works, skip the tutorials and go to the [recipes](../docs/recipes.md).

Each tutorial is a Jupyter notebook. Read it here, with a real run's output under each cell, or run it yourself. Read them in order: each one builds on the ones before it.

## 100: Basics

| # | Tutorial | What you'll learn |
|---|---|---|
| 101 | [Hello Looper](101_hello_looper.ipynb) | Connect, start a base model and ask it a question |

## 200: Supervised fine-tuning (SFT)

Fine-tune a model on examples of the answers you want. You train by hand with the SDK first, so you see every step, then let the cookbook run the loop for you.

| # | Tutorial | What you'll learn |
|---|---|---|
| 201 | [Your first SFT run](201_first_sft.ipynb) | Train a LoRA by hand, save it and sample it |
| 202 | [Chat data](202_chat_data.ipynb) | Turn conversations into prompts and training data with a message formatter. No API key needed |
| 203 | [Operations](203_operations.ipynb) | Why each call has two awaits, and how sending steps ahead keeps the GPUs busy |
| 204 | [The SFT loop on sample data](204_sft_loop.ipynb) | Fine-tune on a file of conversations with `train_sft.train`, then sample the result |

Next, train on your own conversations with [LoRA SFT on your data](../docs/cookbook-sft-lora.md).

## 300: Reinforcement learning (RL)

Train a model on scores, by trial and error. Read the SFT tutorials first: RL uses the same training run, and adds sampling and scoring. Again, you write it by hand first, then use the cookbook's loop.

| # | Tutorial | What you'll learn |
|---|---|---|
| 301 | [Your first RL run](301_first_rl.ipynb) | Write each round of RL by hand: sample, score and train |
| 302 | [The RL loop on sample data](302_rl_loop.ipynb) | Train on math problems with `train_rl.train`, and measure the model before and after |

Next, train on your own problems with [LoRA RL on your data](../docs/cookbook-rl-lora.md).

## Where to go next

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Train with SFT | [LoRA SFT on your data](../docs/cookbook-sft-lora.md) or [Full SFT on your data](../docs/cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](../docs/cookbook-rl-lora.md) or [Full RL on your data](../docs/cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](201_first_sft.ipynb) and [301: Your first RL run](301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](../docs/recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
