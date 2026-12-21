# The cookbook

The cookbook is a library of ready-made building blocks (a "training toolkit") on top of the Looper SDK. For the steps where a standard solution works, use the cookbook's, so you don't build them from scratch. For the parts you want to customize, write your own. It has loops that train a run on your conversations or on your rewards, a message formatter for each model, the pieces of an RL task, and recipes that run a whole job from data to checkpoint. Run them as they are, read them, and copy one when your training needs something else.

Install the cookbook from PyPI as `goaly-looper-cookbook` and import it as `looper_cookbook`.

## The cookbook or the SDK

You can use as much or as little of the cookbook as you like. You can run a loop as it is and swap in your own pieces, copy a loop and change it, or write your own loop with the SDK alone. [Customize the cookbook](https://looper.goaly.ai/wiki/customize.html) shows how to write each piece. [How Looper works](https://looper.goaly.ai/wiki/how-looper-works.html) explains what Looper, the SDK and the cookbook each do, and how to choose.

## What is in it

Each page on the left covers one part:

| Page | What it covers |
|---|---|
| [Message formatting](message-formatting.md) | One formatter for each model family. It writes conversations as prompts and datums, and reads sampled turns back as messages |
| [Supervised learning](supervised-learning.md) | `train_sft`, which trains a run on conversations, one step per batch of datums |
| [Reinforcement learning](reinforcement-learning.md) | `train_rl`, which trains a run on rewards, using tasks, groups of attempts and on-policy sampling. `train_rl_async` samples while a step trains, and suits slow or long-horizon runs |
| [Episode sessions](episode-sessions.md) | One attempt at one task. `AgentSession` lets a model take turns and call tools until it answers |
| [Environments](environments.md) | Where a model's tool calls run, such as a shell, a code checker, or one of your own |
| [Sandboxes](sandboxes.md) | Where an environment's commands run, either on your machine or in a Docker container |
| [Verifiers](verifiers.md) | What scores a finished attempt, for example by checking a final number, or by running a program against hidden tests |
| [Evaluation](evaluation.md) | Measuring a run on held-out tasks, before and after it trains |
| [Recipes](recipes.md) | Scripts that run whole jobs, from data to checkpoint. [Code RL](../looper_cookbook/recipes/code_rl/README.md) and [Health RL](../looper_cookbook/recipes/health_rl/README.md) have pages of their own |

## How an RL task is put together

Supervised learning needs two of these pieces. A formatter makes the datums, and the SFT loop trains on them. RL needs more pieces, and you can replace each one without touching the others:

- **The RL loop** takes one optimizer step per batch of tasks.
- **A rollout** is the loop running sessions on the sampler, a group of them for each task.
- **An episode session** is one attempt at one task.
- **An environment** is where the model's tool calls run during an attempt, in a **sandbox**. A task the model answers in one turn needs neither.
- **A verifier** scores the attempt when it ends.
- **An evaluation** attempts each held-out task once, without training.

A task is just data. It holds the messages the model is asked, its verifier's config, and its environment's config if it has one.

```python
from looper_cookbook.environments.bash import BashEnvironment
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.sandboxes.docker import DockerSandbox
from looper_cookbook.verifiers.final_number import FinalNumber

task = AgentSession.Config(
    messages=[{"role": "user", "content": "Work out 2 to the power 100 in the shell. End on '#### ' and the number."}],
    environment=BashEnvironment.Config(sandbox=DockerSandbox.Config(image="python:3.12-slim")),
    verifier=FinalNumber.Config(answer=str(2**100)),
    max_turns=4,
    max_episode_tokens=4096,
)
```

## Run it

Use Python 3.12 or newer to install the cookbook.

```bash
python -m pip install "goaly-looper-cookbook==0.1.0b2"
python -m looper_cookbook.recipes.sampling_basic --help
```

You need to set `LOOPER_API_KEY` to call Looper. The examples on these pages that only build prompts, datums and tasks run on your machine, without a key.

## Where to go next

| To | Read |
|---|---|
| Turn messages into the tokens each model expects | [Message formatting](message-formatting.md) |
| Fine-tune on conversations with the cookbook's SFT loop | [Supervised learning](supervised-learning.md) |
| Train on rewards with the cookbook's RL loop | [Reinforcement learning](reinforcement-learning.md) |
| Run one attempt at a task, turn by turn | [Episode sessions](episode-sessions.md) |
| Give the model tools, such as a shell or a code checker | [Environments](environments.md) |
| Choose where the model's commands run | [Sandboxes](sandboxes.md) |
| Score each attempt | [Verifiers](verifiers.md) |
| Measure a run on tasks it hasn't trained on | [Evaluation](evaluation.md) |
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../tutorials/index.md), starting with [101: Hello Looper](../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](cookbook-sft-lora.md) or [Full SFT on your data](cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](cookbook-rl-lora.md) or [Full RL on your data](cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../tutorials/301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
