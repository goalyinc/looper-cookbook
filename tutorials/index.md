# Tutorials

New to Looper, or haven't set it up yet? Start with [Introduction to Looper](../../server/docs/overview.md) and the [Quickstart](../../server/docs/quickstart.md).

The tutorials teach Looper one step at a time, from asking a model a first question to training on your own data with the cookbook. Most are Jupyter notebooks: each one is both a page here, which shows what a real run printed under each cell, and a notebook you can run yourself. The ones for your own data, 203, 204, 302 and 303, are pages with scripts to copy.

## Before you start

- **Python 3.12 or newer, and Jupyter.** Run a notebook's cells in order, in a fresh kernel. You don't need a GPU, because the training and sampling run on Looper's GPUs.
- **An API key** for an organization with credit. [Authenticate](../../server/docs/session.md#authenticate) shows where to create one. Don't share or commit a notebook with your key in it.
- **The settings cell.** Near the top of each notebook, one cell holds its settings, such as the model and the tokenizer. Notebooks that call Looper also have:
  - `BASE_URL`: Looper's address, `https://api.looper.goaly.ai`.
  - `PROJECT`: any name you choose. The checkpoints a notebook saves are kept under it.
  - `API_KEY`: your key. Replace `YOUR_API_KEY` with it, or set `API_KEY = None` to have the SDK read the key from `LOOPER_API_KEY` in the environment Jupyter starts in.
- **What it costs.** Every notebook except Chat data runs on Looper's GPUs, and spends your organization's credit. Training is billed by the tokens it trains on. Sampling is billed by the prompt tokens it reads and the tokens it writes. Each notebook closes the sessions it opens, even when a cell fails, which shuts down their training runs and samplers. Any checkpoints it saved stay in your project.
- **What to install.** Run the notebook's installation cell first. The 100-level tutorials install the Looper SDK. The later tutorials install the cookbook, which includes the SDK as a dependency.
- **In Colab.** A 100-level tutorial's page has an **Open in Colab** button, which opens the notebook from the cookbook's repository on GitHub. Paste your key into `API_KEY`. Or, to keep it out of the notebook, save it as a Colab secret named `LOOPER_API_KEY`, using the key icon in Colab's left bar, set `API_KEY = None`, and run this in a cell before the others:

  ```python
  import os

  from google.colab import userdata

  os.environ["LOOPER_API_KEY"] = userdata.get("LOOPER_API_KEY")
  ```

## 100: Learn the SDK basics

Read these in order. They use the SDK alone, without the cookbook, so you see every step of training, and each runs in Colab.

| # | Tutorial | What you'll learn | Read first |
|---|---|---|---|
| 101 | [Hello Looper](101_hello_looper.ipynb) | Connect to Looper, start a base model and ask it a question. You'll also see how prompts become token ids, why sampling takes two awaits, and how to get several answers to one prompt | Nothing |
| 102 | [Your first SFT run](102_first_sft.ipynb) | Turn questions and answers into training data, train a LoRA of Qwen3.5-9B with `forward_backward` and `optim_step`, save it as a checkpoint, and sample it. It ends with the whole run as one script, and what to add for a real training loop | 101 |
| 103 | [Your first RL run](103_first_rl.ipynb) | Write each round of RL yourself, which means publishing the weights to the run's sampler, getting a group of answers to each problem, scoring them, and training on the scores with `Grpo`. You'll also see why a problem the model always gets right trains nothing. It ends with one round as a script, and what to add for a real training loop | 102 |
| 104 | [Operations](104_operations.ipynb) | Why each call has two awaits, how sending steps ahead keeps the GPUs busy, and where an error shows up when a call fails | 102 |

## 200: SFT with the cookbook

Fine-tune a model on examples of the answers you want, with the cookbook doing the training loop for you. 201 and 202 use sample data; 203 and 204 train on your own.

| # | Tutorial | What you'll learn | Read first |
|---|---|---|---|
| 201 | [Chat data](201_chat_data.ipynb) | Use a model's message formatter to write prompts in its chat format, turn conversations into training data, see which tokens each example trains, switch thinking on and off, read a reply back, and format a tool call. It runs on your machine alone, with no API key | 102 |
| 202 | [The SFT loop on sample data](202_sft_loop.ipynb) | Fine-tune on a file of conversations with the message formatter and `train_sft.train`, with a learning rate that lowers as training goes, then sample the trained model | 104, 201 |
| 203 | [LoRA SFT on your data](../docs/cookbook-sft-lora.md) | Fine-tune a LoRA on your own examples, with one command or a short script, and try the trained model | 202 |
| 204 | [Full SFT on your data](../docs/cookbook-sft-full.md) | Fine-tune every weight in place of a LoRA, and what changes: a much lower learning rate, more GPUs and a full-size checkpoint | 203 |

## 300: RL with the cookbook

Train a model on scores, by trial and error, with the cookbook doing the training loop for you. 301 uses sample problems; 302 and 303 train on your own.

| # | Tutorial | What you'll learn | Read first |
|---|---|---|---|
| 301 | [The RL loop on sample data](301_rl_loop.ipynb) | Turn math problems into tasks, each with a verifier, keep some aside to measure with, and train with `train_rl.train`, measuring the model before and after | 103, 202 |
| 302 | [LoRA RL on your data](../docs/cookbook-rl-lora.md) | Train a LoRA with RL on your own problems, with one command or a short script, and read the numbers that show it's working | 301 |
| 303 | [Full RL on your data](../docs/cookbook-rl-full.md) | Train every weight with RL in place of a LoRA, and what changes: a much lower learning rate, more GPUs and a full-size checkpoint | 302 |

## Where to go next

| To | Read |
|---|---|
| Start with the basics: open a session and sample a model | [101: Hello Looper](101_hello_looper.ipynb) |
| Turn conversations into training data | [201: Chat data](201_chat_data.ipynb) |
| Train on math problems with the cookbook's RL loop | [301: The RL loop on sample data](301_rl_loop.ipynb) |
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](../../server/docs/llm-basics.md) |
| Train with SFT | [LoRA SFT on your data](../docs/cookbook-sft-lora.md) or [Full SFT on your data](../docs/cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](../docs/cookbook-rl-lora.md) or [Full RL on your data](../docs/cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [102: Your first SFT run](102_first_sft.ipynb) and [103: Your first RL run](103_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](../docs/recipes.md) |
| Choose a model and its settings | [Available models](../../server/docs/models.md) and [Choosing settings](../../server/docs/choosing-settings.md) |
| See what each SDK method does and takes | [The SDK reference](../../sdk/docs/api-reference.md) |
