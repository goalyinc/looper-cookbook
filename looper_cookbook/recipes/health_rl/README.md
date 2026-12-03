# Health RL: medical questions graded by rubrics

This recipe uses reinforcement learning to train a model to answer medical questions well. Each question comes with a rubric written for it: criteria a good answer meets, each worth some points, and penalties for things a good answer doesn't do. A judge model grades each answer against its rubric, and the reward is the share of the rubric's points the answer earns.

It trains on the medical prompts of [RubricHub](https://huggingface.co/datasets/sojuL/RubricHub_v1) (Li et al., 2026), and checks the model on [HealthBench](https://openai.com/index/healthbench/) (Arora et al., 2025) as it trains.

It's built only from the cookbook's own parts:

- An episode session runs each attempt: one answer, with no tools.
- A verifier scores the answer, by asking a judge model.
- The RL loop trains on the scores, with DAPO's loss and its penalty for answers that run too long.

This page covers:

- [An attempt at a question](#an-attempt-at-a-question): what happens from the question to the score.
- [The judge models](#the-judge-models): which models grade, and where to get them.
- [Run it](#run-it): the commands, the flags, and what the recipe prints.
- [Speed](#speed): keeping the trainer busy while the judge grades.
- [What to expect](#what-to-expect): the scores Goaly's runs reached.
- [The data](#the-data): the prompts it trains on, and how to use your own.
- [What is not here yet](#what-is-not-here-yet): known gaps.

Words used on this page:

| Word | Meaning |
|---|---|
| Task | One question, with the verifier that grades answers to it. |
| Rubric | A question's criteria, each with points. Positive points reward a criterion the answer meets; negative points are a penalty, taken away when the answer meets that criterion. |
| Attempt | One try at a question: the model's reasoning, its answer, and the reward. Also called an episode. |
| Group | All the attempts at the same question in one training step. The model learns by comparing their rewards. |
| Judge | A language model that grades answers, asked over an API. |
| Self-talk | The model talking to itself in its answer: planning notes, corrections to itself, or remarks about the answer, rather than the answer itself. |
| HealthBench check | Answering a fixed set of HealthBench's conversations, which the run never trains on, to measure the model. |

## An attempt at a question

Each attempt is an `AgentSession` of one turn:

1. **The question.** The model gets the prompt, and thinks before it answers. Only the answer, after its reasoning, is graded.
2. **The self-talk check.** A judge reads the answer and decides whether the model talks to itself in it. If it does, the reward is 0. Without this check, answers late in training start repeating planning phrases and mixing languages, and the rubric grader still gives many of them full marks.
3. **The rubric.** A judge grades the answer against every criterion of its rubric in one request, with RubricHub's grading prompt. The reward is the points of the criteria the answer meets, over the sum of the positive points, and never below 0. The rubric is graded at the same time as the self-talk check, so grading takes as long as the slower of the two judge calls, not both in turn. When the check fails, the rubric's call is cancelled.
4. **Groups that tie are dropped.** If all of a question's attempts get the same reward from the judge, the group is dropped, and another question takes its place: with nothing to compare, it would teach the model nothing. This is DAPO's dynamic sampling. A step drops at most as many groups as it trains.
5. **The length penalty.** An answer longer than 8,192 tokens, its reasoning included, loses up to 0.5 of its reward for training, falling in a straight line to -0.5 at the 12,288-token limit. This is DAPO's overlong penalty. The reward the recipe prints is the judge's, without it.

`train_rl_async.train` runs each question in a batch `--group-size` times, and trains each question's attempts as one group, with DAPO's loss. Before the first step and after the last, and every `--eval-every` steps if you set it, the recipe also answers HealthBench's conversations once each, and GPT-4.1 grades them the way simple-evals does. That score is the recipe's measurement.

## The judge models

The recipe asks two judge models, each over a chat-completions API:

| Judge | Model | What it grades | Default API | Key |
|---|---|---|---|---|
| Training | gpt-oss-120B (`openai/gpt-oss-120b`), temperature 1.0 | The self-talk check and the rubric, for every training attempt | Any provider that serves the model | `TRAINING_JUDGE_API_KEY` |
| HealthBench | GPT-4.1 (`gpt-4.1-2025-04-14`), simple-evals' settings | The HealthBench checks | OpenAI by default, or another grader's API | `BENCHMARK_JUDGE_API_KEY` |

The training judge is gpt-oss-120B, the grader RubricHub's authors trained with, and the one Goaly's runs used. Use any provider that serves it over chat completions. Pass the provider's API with `--training-judge-url` and put your key in `TRAINING_JUDGE_API_KEY`. `--training-judge-key-env none` is for a server without a key.

A step of 32 questions with 8 attempts each asks the training judge 512 times: a self-talk check and a rubric for each attempt. With `--max-policy-lag 2`, up to three steps of attempts are graded at once, so the judge's API can get over 1,500 requests at the same time. A hosted API's rate limit can slow grading down; the recipe waits and asks again when it's told to.

**The HealthBench checks are billed by their grader's API,** about 11 requests a conversation. In Goaly's runs, with GPT-4.1, a check of 500 conversations cost about $60–90, and all 5,000 about $540. `--eval-conversations 0` turns the checks off.

The HealthBench checks use GPT-4.1 by default, the grader HealthBench's official setup uses, so their scores compare with published results. Another model can grade them instead, with `--benchmark-judge-url` and `--benchmark-judge-model`, though its scores don't compare with published ones. A different judge model works, but its scores don't compare with Goaly's or with published results.

## Run it

You need a Looper API key in `LOOPER_API_KEY`, and the judges' keys: `TRAINING_JUDGE_API_KEY`, and `BENCHMARK_JUDGE_API_KEY` for the HealthBench checks. The recipe checks for the keys before it starts anything.

To run it with its defaults, a LoRA of Qwen3.5-9B for 500 steps:

```bash
python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1
```

With sampling and grading allowed to run three steps ahead of training:

```bash
python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1 --max-policy-lag 3
```

For a quick trial that takes minutes and pays for no HealthBench grading:

```bash
python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1 --prompts 64 --steps 4 --batch-size 8 --eval-conversations 0
```

| Flag | Default | What it sets |
|---|---|---|
| `--model` | `Qwen/Qwen3.5-9B` | The model to train. |
| `--full` | off | Trains every parameter, as Goaly's earlier runs did, instead of a LoRA with the rank set by `--lora-rank` (32 by default). |
| `--thinking`, `--no-thinking` | thinking | Whether the model reasons before it answers. Only the answer is graded either way. |
| `--data` | RubricHub's medical prompts | A JSONL file or Hugging Face dataset of your own prompts and rubrics ([The data](#the-data)). |
| `--prompts` | all | Train on only the first this many prompts. |
| `--training-judge-url`, `--training-judge-model`, `--training-judge-key-env` | required, `openai/gpt-oss-120b`, `TRAINING_JUDGE_API_KEY` | The training judge's API (any provider that serves the model), its model, and the variable holding its key. |
| `--benchmark-judge-url`, `--benchmark-judge-model`, `--benchmark-judge-key-env` | the official setup's GPT-4.1, `BENCHMARK_JUDGE_API_KEY` | The HealthBench grader's API, its model, and the variable holding its key. Another model's scores don't compare with published ones. |
| `--eval-conversations` | 500 | How many HealthBench conversations each check grades: 500 is the sample Goaly's runs were checked on, 5000 is all of them, and 0 skips the checks. |
| `--eval-every`, `--save-every` | only before and after, 100 | How many steps between HealthBench checks, and between saves. |
| `--resume-from` | none | A save the recipe printed. The run continues from its step, with its weights and optimizer state, so a run that stopped, as when its judge failed, doesn't start over. Pass the same settings as the run that saved it. |
| `--steps`, `--batch-size`, `--group-size` | 500, 32, 8 | The number of optimizer steps, questions per step, and attempts per question. |
| `--expected-attempt-tokens` | 7500 | An average attempt's tokens, prompt and answer together, which sizes the trainer ([Speed](#speed)). |
| `--max-turn-tokens`, `--max-episode-tokens` | 12288, 14336 | The token limit for an answer, its reasoning included, and for a whole attempt, prompt and answer together. A longer prompt is skipped. |
| `--eval-max-turn-tokens`, `--eval-max-episode-tokens` | 32768, 36864 | The same two limits for HealthBench's answers. |
| `--penalty-buffer`, `--penalty-factor` | 4096, 0.5 | Where the length penalty starts, in tokens before `--max-turn-tokens`, and how large it gets. `--penalty-factor 0` turns it off. |
| `--max-policy-lag` | 2 | How many steps sampling and grading may run ahead of training ([Speed](#speed)). 0 samples and grades one batch at a time. |
| `--concurrency` | 256 | How many answers the sampler writes at once, which sets how many GPUs it gets. |
| `--learning-rate` | 4e-5 for a LoRA, 1e-6 with `--full` | The run's rate. |

The recipe prints one line per report, with the step and then whichever of these metrics the report has. The first line is the HealthBench check before any training.

| Metric | What it is |
|---|---|
| `reward` | The judge's mean reward over the step's attempts, without the length penalty. |
| `groups_trained` | The questions whose attempts didn't all get the same reward from the judge. |
| `groups_dropped_tied` | The groups dropped because all their attempts got the same reward. |
| `length_penalized` | The share of the step's attempts the length penalty cut. |
| `stop/max_turn_tokens` | The share of attempts cut off at the answer's token limit. These attempts score 0. |
| `time/wait_s`, `time/train_s` | How long the step waited for its attempts to be sampled and graded, and how long it trained. |
| `eval/reward`, `eval/reward_stderr` | The HealthBench check's mean score and its standard error. Times 100, it's the HealthBench score. |
| `eval/stop/max_turn_tokens` | The share of HealthBench answers cut off at their limit. |

When it trains on the default data, the recipe first prints a note saying so, with the scores below.

## Speed

Grading is the slow part of this recipe. An answer can't train until it has been written, up to 12,288 tokens, and then graded by the judge, which writes its own reasoning before its verdict. In Goaly's 9B run, grading took more than 100 seconds an answer late in training, and the trainer sat idle about half the time, waiting for the next batch.

The recipe does two things about it:

- **The two judge calls run at the same time.** An answer waits for the slower of the self-talk check and the rubric, not for both in turn.
- **Attempts run ahead of training.** With `--max-policy-lag 2`, the next two steps' attempts are sampled and graded while the trainer trains. The loss corrects for attempts sampled from slightly older weights. In Goaly's 9B run, going from 1 step ahead to 2 cut a step from 85 to 48 seconds.

- **The trainer is sized for an average step.** Looper picks the trainer's GPUs from the tokens a step declares. The recipe declares `--expected-attempt-tokens` per attempt, 7,500 by default, close to the average in Goaly's 4B run, rather than the 14,336 every attempt is allowed. Declaring the most would get a trainer twice as wide, which would sit idle while the judge grades. A step longer than declared still trains, just more slowly.

To check, compare the two times on each line. If `time/wait_s` is longer than `time/train_s`, the trainer is waiting for grading: raise `--max-policy-lag`, or use a faster judge. If `time/wait_s` is near 0, the trainer is the bottleneck: running further ahead won't help, but a larger `--expected-attempt-tokens` gets a wider trainer.

## What to expect

Goaly's runs trained every parameter (`--full`), and scored on HealthBench's full 5,000 conversations:

| Model | Data | Untrained | Trained | Best step |
|---|---|---|---|---|
| Qwen3.5-4B | RubricHub's rubrics (the default) | 43.7 | 68.5 | 400 |
| Qwen3.5-4B | Goaly's reader-aware rubrics | 43.7 | 69.2 | 600 |
| Qwen3.5-9B | Goaly's reader-aware rubrics | 48.5 | 72.1 | 900 |

On RubricHub's rubrics, the score peaked at steps 400 to 500 and then fell, which is why the recipe stops at 500. To find the best step, set `--eval-every` and watch the HealthBench checks, not only the reward: the reward can keep rising while the answers get worse.

## The data

The prompts come from [sojuL/RubricHub_v1](https://huggingface.co/datasets/sojuL/RubricHub_v1) (Apache-2.0), fixed at its version of 2026-02-03: its medical file, 29,681 single-turn prompts, each with its own rubric. The recipe keeps the 28,527 whose prompt and rubric use only the Latin script, which leaves out the Chinese ones.

**Your own data** takes its place with `--data`: a JSONL file, one prompt per line, or the name of a Hugging Face dataset with the same fields, whose `train` split is read:

```json
{"prompt": "My ankle has been swollen for a week. Should I worry?", "rubric": [{"criterion": "Asks whether the ankle was injured", "points": 6}, {"criterion": "Diagnoses a fracture without an exam", "points": -5}]}
```

- `prompt` is the user's message, or a list of chat messages that ends with the user's.
- `rubric` is a list of criteria, each with its `points`. At least one needs positive points.
- Other fields are ignored.

**Goaly's reader-aware rubrics.** Goaly also trained on a version of this data whose rubrics penalize writing for the wrong reader, a patient or a clinician, with some prompts translated into other languages. It isn't public. If you're interested in using it, contact Goaly.

**HealthBench** comes from simple-evals' public copy of the set it grades, 5,000 conversations. The 500-conversation sample is drawn in proportion to HealthBench's seven themes, with a fixed seed, so every run is checked on the same conversations.

## What is not here yet

- **A judge on a Looper sampler.** The judges are external APIs. Looper doesn't serve gpt-oss-120B.
- **A pass/fail check.** The recipe prints its reports, but doesn't check whether the model learned.

## Where to go next

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](../../../../server/docs/llm-basics.md) |
| Learn step by step, in Colab notebooks | [The tutorials](../../../tutorials/index.md), starting with [101: Hello Looper](../../../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](../../../docs/cookbook-sft-lora.md) or [Full SFT on your data](../../../docs/cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](../../../docs/cookbook-rl-lora.md) or [Full RL on your data](../../../docs/cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../../../tutorials/102_first_sft.ipynb) and [301: Your first RL run](../../../tutorials/103_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](../../../docs/recipes.md) |
| Choose a model and its settings | [Available models](../../../../server/docs/models.md) and [Choosing settings](../../../../server/docs/choosing-settings.md) |
| See what each SDK method does and takes | [The SDK reference](../../../../sdk/docs/api-reference.md) |
