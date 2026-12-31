# Recipes

New to Looper, or haven't set it up yet? Start with [Introduction to Looper](https://looper.goaly.ai/wiki/introduction.html) and the [Quickstart](https://looper.goaly.ai/wiki/quickstart.html).

A recipe is a ready-made script that runs a whole job with one command. It loads the data, trains or samples the model, and saves the result. You don't write any code. Most recipes train on your own data. To learn how training works first, on small sample data, start with the [tutorials](../tutorials/index.md).

Before you run a recipe, install the cookbook and put your API key in `LOOPER_API_KEY`, as [Run it](index.md#run-it) shows. Then paste a command from a table below into your terminal, with your own file names. Each recipe saves into your project, the one in `LOOPER_PROJECT`, or `my-first-project` if you haven't set one; add `--project NAME` to use another. To see every option a recipe takes, and its default, add `--help` to its command.

## Train on your data

Each of these trains on a file of your own. Start with LoRA: it needs fewer GPUs and is enough for most tasks. [LoRA or full fine-tuning](https://looper.goaly.ai/wiki/lora-or-full.html) helps you choose.

| Recipe | What it does | Run it | What you can change |
|---|---|---|---|
| [LoRA SFT on your data](cookbook-sft-lora.md) | Trains a LoRA, a small add-on to the model, on your conversations, so the model answers like your examples. | `python -m looper_cookbook.recipes.sft_basic --data my_conversations.jsonl` | `--model`, `--epochs`, `--batch-size`, `--learning-rate`, `--lora-rank`, `--max-seq-len`, `--thinking`, `--checkpoint` [What each one does](cookbook-sft-lora.md#options) |
| [Full SFT on your data](cookbook-sft-full.md) | Like LoRA SFT, but trains every weight. It needs more GPUs, so use it when a LoRA isn't enough. | `python -m looper_cookbook.recipes.sft_basic --data my_conversations.jsonl --full` | `--model`, `--epochs`, `--batch-size`, `--learning-rate`, `--max-seq-len`, `--thinking`, `--checkpoint` [What each one does](cookbook-sft-full.md#options) |
| [LoRA RL on your data](cookbook-rl-lora.md) | Trains a LoRA by trial and error. The model answers your problems, scores 1 when its final number is right, and learns from its scores. | `python -m looper_cookbook.recipes.rl_basic --data my_problems.jsonl --eval-data my_held_out.jsonl` | `--model`, `--steps`, `--batch-size`, `--group-size`, `--max-turn-tokens`, `--learning-rate`, `--lora-rank`, `--eval-problems`, `--eval-every`, `--thinking`, `--checkpoint` [What each one does](cookbook-rl-lora.md#options) |
| [Full RL on your data](cookbook-rl-full.md) | Like LoRA RL, but trains every weight. It needs more GPUs, so use it when a LoRA isn't enough. | `python -m looper_cookbook.recipes.rl_basic --data my_problems.jsonl --eval-data my_held_out.jsonl --full` | `--model`, `--steps`, `--batch-size`, `--group-size`, `--max-turn-tokens`, `--learning-rate`, `--eval-problems`, `--eval-every`, `--thinking`, `--checkpoint` [What each one does](cookbook-rl-full.md#options) |

## Recipes for a task

Each of these trains a model for one kind of task, on a public dataset it downloads for you.

| Recipe | What it does | Run it | What you can change |
|---|---|---|---|
| [Code RL](../looper_cookbook/recipes/code_rl/README.md) | Trains a LoRA to write Python programs that pass tests, on DeepCoder's problems. It needs Docker. This command is a small first run. | `python -m looper_cookbook.recipes.code_rl.train --problems 32 --eval-problems 16 --steps 4 --batch-size 8` | `--model`, `--problems`, `--eval-problems`, `--steps`, `--batch-size`, `--group-size`, `--max-turns`, `--max-turn-tokens`, `--max-episode-tokens`, `--public-tests`, `--max-tests`, `--sandbox`, `--image`, `--eval-every`, `--save-every`, `--lora-rank`, `--full`, `--thinking`, `--checkpoint` [What each one does](../looper_cookbook/recipes/code_rl/README.md#options) |
| [Health RL](../looper_cookbook/recipes/health_rl/README.md) | Trains a LoRA to answer medical questions, on RubricHub's questions, each graded against its own rubric by a [judge model](verifiers.md#a-rubric-graded-by-a-judge-model-health_train_reward), gpt-oss-120B by default, from any provider that serves it. The judge also gives 0 to an answer where the model talks to itself. The recipe checks the model on HealthBench before and after, graded by GPT-4.1 by default, as HealthBench's official setup does. Both judges' APIs charge for grading. This command is a small first run, with no HealthBench check. | `TRAINING_JUDGE_API_KEY=… python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1 --prompts 64 --steps 4 --batch-size 8 --concurrency 64 --eval-conversations 0` | `--model`, `--data`, `--prompts`, `--steps`, `--batch-size`, `--group-size`, `--concurrency`, `--startup-timeout-minutes`, `--training-judge-url`, `--training-judge-model`, `--training-judge-key-env`, `--training-judge-concurrency`, `--benchmark-judge-url`, `--benchmark-judge-model`, `--benchmark-judge-key-env`, `--eval-conversations`, `--eval-every`, `--save-every`, `--max-policy-lag`, `--max-turn-tokens`, `--learning-rate`, `--lora-rank`, `--full`, `--thinking`, `--checkpoint` [What each one does](../looper_cookbook/recipes/health_rl/README.md#run-it) |

## Try a trained model

| Recipe | What it does | Run it | What you can change |
|---|---|---|---|
| Sample a model | Asks a model a few math questions, with no training, and prints its answers. It finds checkpoints in your project only. | `python -m looper_cookbook.recipes.sampling_basic --checkpoint sft-basic-1a2b3c4d` | `--model`, `--checkpoint`, `--n`, `--max-tokens` |

## Where to go next

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../tutorials/index.md), starting with [101: Hello Looper](../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](cookbook-sft-lora.md) or [Full SFT on your data](cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](cookbook-rl-lora.md) or [Full RL on your data](cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../tutorials/301_first_rl.ipynb) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
