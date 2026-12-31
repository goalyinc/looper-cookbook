# Health RL: medical questions graded by rubrics

This recipe uses reinforcement learning to train a model to answer medical questions well, as measured by [HealthBench](https://openai.com/index/healthbench/) (Arora et al., 2025). A medical question rarely has a single right answer, so HealthBench grades each answer against a rubric written for that question by physicians. The rubric lists what a good answer should include, each item worth points, and what it shouldn't do, which takes points away. A judge model decides which items an answer meets, and its score is the share of the rubric's points it earns.

The recipe trains the same way, on [RubricHub](https://huggingface.co/datasets/sojuL/RubricHub_v1) (Li et al., 2026), a public dataset of medical questions with rubrics in the same format, or on your own data. It checks the model on 500 HealthBench conversations before and after training. Goaly's best runs trained on its own rubrics, which also check that an answer suits its reader, a patient or a clinician. They aren't public, so contact Goaly to use them.

It's built only from the cookbook's own parts, so it's also a complete example of how they fit together:

- **An [episode session](../../../docs/episode-sessions.md)** runs each attempt, which is one answer with no tools.
- **A [verifier](../../../docs/verifiers.md#a-rubric-graded-by-a-judge-model-health_train_reward)** scores the answer by asking a judge model.
- **The [RL loop](../../../docs/reinforcement-learning.md)** trains on the scores, with DAPO's loss and its penalty for answers that run too long.

This page covers:

- [An attempt at a question](#an-attempt-at-a-question): what happens from the question to the score.
- [Run it](#run-it): the judges, the commands, the flags, and what the recipe prints.
- [The data](#the-data): the prompts it trains on, and how to use your own.
- [What is not here yet](#what-is-not-here-yet): known gaps.

Words used on this page:

| Word | Meaning |
|---|---|
| **Task** | One question, with the verifier that grades answers to it. |
| **Rubric** | A question's criteria, each with points. Positive points reward a criterion the answer meets. Negative points are a penalty, taken away when the answer meets that criterion. |
| **Attempt** | One try at a question, made up of the model's reasoning, its answer and the reward. Also called an **episode**. |
| **Group** | All the attempts at the same question in one training step. The model learns by comparing their rewards. |
| **Judge** | A language model that grades answers, asked over an API. |
| **Self-talk** | When the model leaves its own planning notes, corrections or comments about the answer in the answer, instead of just answering. |
| **HealthBench check** | Answering a fixed set of HealthBench's conversations, which the run never trains on, to measure the model. |

## An attempt at a question

Each attempt is an `AgentSession` of one turn:

1. **The question.** The model gets the prompt, and thinks before it answers. Only the answer, after its reasoning, is graded.
2. **The self-talk check.** A judge reads the answer and decides whether the model talks to itself in it. If it does, the reward is 0. Without this check, answers late in training start repeating planning phrases and mixing languages, and the rubric grader still gives many of them full marks.
3. **The rubric.** A judge grades the answer against every criterion of its rubric in one request, with RubricHub's grading prompt. The reward is the points of the criteria the answer meets, over the sum of the positive points, and never below 0. The rubric and self-talk check can run together when the judge has two slots free. When the check fails, the rubric's call is cancelled.
4. **Groups that tie are dropped.** If all of a question's attempts get the same reward from the judge, the group is dropped, and another question takes its place. With nothing to compare, the group would teach the model nothing. This is DAPO's dynamic sampling. A step drops at most as many groups as it trains.
5. **The length penalty.** An answer longer than 8,192 tokens, its reasoning included, loses up to 0.5 of its reward for training, falling in a straight line to -0.5 at the 12,288-token limit. This is DAPO's overlong penalty. The reward the recipe prints is the judge's, without it.

`train_rl_async.train` runs each question in a batch `--group-size` times, and trains each question's attempts as one group, with DAPO's loss. Before the first step and after the last, and every `--eval-every` steps if you set it, the recipe also answers HealthBench's conversations once each, and GPT-4.1 grades them the way simple-evals does. That score is the recipe's measurement.

## Run it

**Your judge providers bill you separately.** Looper credits do not cover
training judgments or HealthBench grading. Set `--eval-conversations 0` to skip
HealthBench and omit `BENCHMARK_JUDGE_API_KEY`. Training still uses its judge.

For the command line, set these environment variables.

- **A Looper API key** in `LOOPER_API_KEY`.
- **A key for the training judge** in `TRAINING_JUDGE_API_KEY`, from any provider that serves gpt-oss-120B.
- **Only for evaluation**, set `BENCHMARK_JUDGE_API_KEY` to the grader’s key. The default grader uses OpenAI.

The recipe checks the judge keys you need, then asks each judge one short question: a judge that refuses its key, URL or model stops the recipe before it downloads data or requests GPUs. The Looper SDK checks your Looper key for paste errors before connecting. If Looper refuses the session, the recipe stops before downloading data. It requests GPUs after preparing the data.

For a first run, choose **Open in Colab Notebook** at the top of this page.
Enter your judge provider’s base URL and model ID, then review the settings.
The training cell asks for keys in hidden prompts. The trial trains for four
steps and skips HealthBench. Keep Colab connected until
the final checkpoint shows `ready_to_use`.

If the judge returns HTTP 402, check the judge provider’s balance. For HTTP 429,
check its rate limits and quota. After resolving the error, resume from a
ready checkpoint if available. When an error stops training, the recipe
prints how to resume from the last save, just above the error.

The recipe asks two judge models, each over a chat-completions API.

| Judge | Model | What it grades | Default API | Key | Cost |
|---|---|---|---|---|---|
| Training | gpt-oss-120B (`openai/gpt-oss-120b`), temperature 1.0 | The self-talk check and the rubric, for every training attempt | Any provider that serves the model | `TRAINING_JUDGE_API_KEY` | On OpenRouter, about $0.45 per step at the defaults (32 questions, 8 answers each), or about $225 for 500 steps |
| HealthBench | GPT-4.1 (`gpt-4.1-2025-04-14`), simple-evals' settings | The HealthBench checks | OpenAI by default, or another grader's API | `BENCHMARK_JUDGE_API_KEY` | About $25 per check of 500 conversations, or about $50 for a run's two checks |

At the defaults, 500 steps with both checks cost about $275 in judge fees.

You can swap out either judge for another model behind a chat-completions API, but that changes what your scores compare with.

- **The training judge** is gpt-oss-120B, served by any provider you pass with `--training-judge-url`. Keep it for runs that compare with Goaly's.
- **The HealthBench grader** is GPT-4.1, the official benchmark's grader. Keep it for scores that compare with published results.

Each answer can trigger two requests to the training judge. With eight answers
per question, the four-step trial needs about 128 requests per step, or 512
in total. The full recipe uses 32 questions per step, about 512 requests
**per step**. Allow extra quota for retries and replacement groups. Up to
three steps can be graded at once.

The training judge handles up to **64 simultaneous requests** across all
steps, counting self-talk checks and rubric calls together. HealthBench has
its own limit of 64, with up to four criteria per answer at once. A request
waiting to retry leaves room for another.

If the training judge returns HTTP 429, try `--training-judge-concurrency 4`
or set `TRAINING_JUDGE_CONCURRENCY = 4` in the notebook. This can slow
grading. Your provider's limits on requests and tokens per minute still
apply. The sampler's `--concurrency` controls how many answers it writes.

To run it with its defaults, a LoRA of Qwen3.5-9B for 500 steps:

```bash
python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1
```

For the same four-step trial from a terminal, replace the example URL with your provider’s base URL. The recipe adds `/chat/completions`.

```bash
python -m looper_cookbook.recipes.health_rl.train --training-judge-url https://your-provider.example/v1 --prompts 64 --steps 4 --batch-size 8 --concurrency 64 --eval-conversations 0
```

Use periodic saves for longer runs. Wait until a checkpoint is ready before resuming.

For example, after step 2, repeat the command with `--resume-from` and
its name. Keep `--steps 4` to finish the two remaining steps. If no checkpoint
is ready, check whether a save is still uploading before starting over.

| Flag | Default | What it sets |
|---|---|---|
| `--model` | `Qwen/Qwen3.5-9B` | The model to train. |
| `--full` | off | Trains every parameter, as Goaly's earlier runs did, instead of a LoRA with the rank set by `--lora-rank` (32 by default). |
| `--thinking`, `--no-thinking` | thinking | Whether the model reasons before it answers. Only the answer is graded either way. |
| `--data` | RubricHub's medical prompts | A JSONL file or Hugging Face dataset of your own prompts and rubrics ([The data](#the-data)). |
| `--prompts` | all | Train on only the first this many prompts. |
| `--training-judge-url`, `--training-judge-model`, `--training-judge-key-env` | required, `openai/gpt-oss-120b`, `TRAINING_JUDGE_API_KEY` | The training judge's API, model, and key variable. |
| `--training-judge-concurrency` | 64 | Maximum training judge requests open at once across all episodes. Use a positive integer. |
| `--benchmark-judge-url`, `--benchmark-judge-model`, `--benchmark-judge-key-env` | OpenAI's GPT-4.1, `BENCHMARK_JUDGE_API_KEY` | The HealthBench grader's API, model, and key variable. |
| `--eval-conversations` | 500 | How many HealthBench conversations each check grades. 5000 is all of them, and 0 skips the checks. Goaly's runs checked a sample of 500 every 100 steps, then scored their best step on all 5,000. |
| `--eval-every`, `--save-every` | only before and after, 25 | How many steps between HealthBench checks, and between saves. |
| `--resume-from` | none | A save the recipe printed. The run continues from its step, with its weights and optimizer state, so a run that stopped, as when its judge failed, doesn't start over. Pass the same settings as the run that saved it. |
| `--steps`, `--batch-size`, `--group-size` | 500, 32, 8 | Final optimizer step, questions per step, and attempts per question. To train 15 more steps from step 63, set `--steps 78`. A target of 63 or less stops before GPU allocation. |
| `--max-policy-lag` | 2 | How many steps sampling and grading may run ahead of training ([how to choose it](../../../docs/reinforcement-learning.md#sampling-while-a-step-trains)). |
| `--expected-attempt-tokens` | 7500 | An average attempt's tokens, which Looper sizes the trainer from. Longer steps still train, just more slowly. |
| `--max-turn-tokens`, `--max-episode-tokens` | 12288, 14336 | The token limit for an answer, its reasoning included, and for a whole attempt, prompt and answer together. A longer prompt is skipped. |
| `--eval-max-turn-tokens`, `--eval-max-episode-tokens` | 32768, 36864 | The same two limits for HealthBench's answers. |
| `--penalty-buffer`, `--penalty-factor` | 4096, 0.5 | Where the length penalty starts, in tokens before `--max-turn-tokens`, and how large it gets. `--penalty-factor 0` turns it off. |
| `--concurrency` | 256 | How many answers the sampler writes at once, which sets how many GPUs it gets. The trial uses 64. |
| `--startup-timeout-minutes` | 60 | Positive whole minutes to wait for the trainer, then the same allowance for the sampler. Each wait includes queueing for GPUs and loading the model. |
| `--learning-rate` | 4e-5 for a LoRA, 1e-6 with `--full` | The run's rate. |

At the start, the recipe prints the job ID and run ID.

The recipe prints one line per report, with the step and then whichever of these metrics the report has. The first line is the HealthBench check before any training. When it trains on the default data, the recipe first prints a note saying so, with Goaly's scores.

| Metric | What it is |
|---|---|
| `reward` | The judge's mean reward over the step's attempts, without the length penalty. |
| `groups_trained` | Questions whose answers received different rewards. At zero, the step still advances. Check for truncated answers and tied scores before relying on the checkpoint. |
| `groups_dropped_tied` | The groups dropped because all their attempts got the same reward. |
| `length_penalized` | The share of the step's attempts the length penalty cut. |
| `stop/max_turn_tokens` | The share of attempts cut off at the answer's token limit. These attempts score 0. |
| `time/wait_s`, `time/train_s` | How long the step waited for its attempts to be sampled and graded, and how long it trained. A wait longer than the training means the trainer sits idle while answers are sampled and graded: raise `--max-policy-lag`, or use a faster judge when the line below shows it retrying. |
| `judge: …`, `eval judge: …` | Printed only on a step whose judge asked again: the share of its judge requests that were retries, and the shares that got HTTP 429 (a rate limit) or a 5xx. |
| `eval/reward`, `eval/reward_stderr` | The HealthBench check's mean score and its standard error. Times 100, it's the HealthBench score. |
| `eval/stop/max_turn_tokens` | The share of HealthBench answers cut off at their limit. |

A LoRA of Qwen3.5-9B at the defaults with `--eval-every 100`, on Looper, 2026-11-30 to 2026-12-01, with gpt-oss-120B on a server of Goaly's own as the training judge, printed lines like these:

```
step 299: reward 0.749, groups_trained 32.000, groups_dropped_tied 0.000, length_penalized 0.047, stop/max_turn_tokens 0.000, time/wait_s 0.348, time/train_s 97.935
step 300: reward 0.786, groups_trained 32.000, groups_dropped_tied 1.000, length_penalized 0.145, stop/max_turn_tokens 0.000, time/wait_s 0.290, time/train_s 107.209, eval/reward 0.715, eval/reward_stderr 0.012, eval/stop/max_turn_tokens 0.000
step 500: reward 0.823, groups_trained 32.000, groups_dropped_tied 1.000, length_penalized 0.176, stop/max_turn_tokens 0.000, time/wait_s 77.647, time/train_s 104.814, eval/reward 0.722, eval/reward_stderr 0.013, eval/stop/max_turn_tokens 0.002
checkpoint 'health-prod-9b-lora-556468-final-500': ready_to_use, 1141944649 bytes
```

The run took about 15 hours. A step trained for about 100 s and waited about 1 s for its attempts, so the trainer, not the judge, set the pace. Each HealthBench check of 500 conversations took a few minutes.

**The HealthBench checks are billed by their grader's API,** about 11 requests a conversation. With GPT-4.1, a check of 500 conversations cost about $25 when Goaly measured it, with answers of about 900 tokens on average, and all 5,000 would cost about $250. Longer answers cost more, because every request carries the whole answer. `--eval-conversations 0` turns the checks off.

**For a full HealthBench score,** pass `--eval-conversations 5000`. The checks before and after training then grade all 5,000 conversations, and the one after training is the run's HealthBench score. At about $250 a check, that's about $500 for the run. The 500-conversation sample's score is close to the full one, 72.2 against 71.6 for the 9B LoRA below.

**Goaly's runs on RubricHub's rubrics** reached these scores on HealthBench's full 5,000 conversations.

| Model | Training | Untrained | Trained | Best step |
|---|---|---|---|---|
| Qwen3.5-9B | LoRA, this recipe at its defaults | 48.5 | 71.6 | 500 |
| Qwen3.5-4B | Every parameter, on Goaly's own trainer | 43.7 | 68.5 | 400 |

The 9B LoRA's checks of 500 conversations scored 64.6, 68.5, 71.5, 70.9 and 72.2 at steps 100 to 500.

In the 4B run on RubricHub's rubrics, the score peaked at steps 400 to 500 and then fell, which is why the recipe stops at 500. To find the best step, set `--eval-every` and watch the HealthBench checks, not only the reward, because the reward can keep rising while the answers get worse.

## The data

The prompts come from [sojuL/RubricHub_v1](https://huggingface.co/datasets/sojuL/RubricHub_v1) (Apache-2.0), fixed at its version of 2026-02-03. The recipe uses its medical file, 29,681 single-turn prompts, each with its own rubric, and keeps the 28,527 whose prompt and rubric use only the Latin script, which leaves out the Chinese ones.

- **Your own data** takes its place with `--data`. Give it a JSONL file with one prompt per line, or the name of a Hugging Face dataset with the same fields, whose `train` split the recipe reads. `prompt` is the user's message, or a list of chat messages that ends with the user's. `rubric` is a list of criteria, each with its `points`, and at least one needs positive points. Other fields are ignored. A line looks like this.

  ```json
  {"prompt": "My ankle has been swollen for a week. Should I worry?", "rubric": [{"criterion": "Asks whether the ankle was injured", "points": 6}, {"criterion": "Diagnoses a fracture without an exam", "points": -5}]}
  ```

- **HealthBench** comes from simple-evals' public copy of the set it grades, 5,000 conversations. The 500-conversation sample is drawn in proportion to HealthBench's seven themes, with a fixed seed, so every run is checked on the same conversations.

## What is not here yet

- **A judge on a Looper sampler.** The judges are external APIs. Looper doesn't serve gpt-oss-120B.
- **A pass/fail check.** The recipe prints its reports, but doesn't check whether the model learned.

## Where to go next

To go deeper into what this recipe uses, read [Verifiers](../../../docs/verifiers.md#a-rubric-graded-by-a-judge-model-health_train_reward), on how a judge model scores an answer against its rubric, and [Reinforcement learning](../../../docs/reinforcement-learning.md#sampling-while-a-step-trains), on how sampling runs ahead of training.

| To | Read |
|---|---|
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../../../tutorials/index.md), starting with [101: Hello Looper](../../../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](../../../docs/cookbook-sft-lora.md) or [Full SFT on your data](../../../docs/cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](../../../docs/cookbook-rl-lora.md) or [Full RL on your data](../../../docs/cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../../../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../../../tutorials/301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](../../../docs/recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
