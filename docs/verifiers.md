# Verifiers

A verifier scores the model's answers. In RL, the model writes several answers to each question, and the verifier gives each one a **reward**: a number that says how good it was. The model then learns to write more answers like the high-scoring ones. In the arithmetic example from [How RL works](https://looper.goaly.ai/wiki/how-rl-works.html), the verifier is the part that checks whether an answer says 84, and gives it 1 if so and 0 if not.

This page shows where a verifier goes and what one looks like, then the two verifiers the cookbook comes with, and then how to write your own.

This page covers:

- [Where a verifier goes: the task](#where-a-verifier-goes-the-task): what a task is, how each question gets its own answer, and how tasks, attempts and groups fit together.
- [What a verifier looks like](#what-a-verifier-looks-like): the parts every verifier has, and what each one does.
- [The cookbook's verifiers](#the-cookbooks-verifiers): the ones that come ready to use.
  - [A number: `FinalNumber`](#a-number-finalnumber): score answers that end in a number.
  - [A program: `CodeTestsVerifier`](#a-program-codetestsverifier): score code by running it against tests.
  - [A rubric graded by a judge model: `health_train_reward`](#a-rubric-graded-by-a-judge-model-health_train_reward): score free-text answers against a rubric.
- [A verifier of your own](#a-verifier-of-your-own): write your own scoring.
- [Cut-off answers](#cut-off-answers): answers that hit a length limit, which score 0 without being checked.

## Where a verifier goes: the task

A **task** is one question for the model, together with how to score its answers for that particular question. A dataset of 1,000 questions is 1,000 tasks.

Each task has its own verifier settings, holding that question's right answer. Here's the 12 × 7 question as a task:

```python
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.verifiers.final_number import FinalNumber

task = AgentSession.Config(
    messages=[{"role": "user", "content": "What is 12 times 7? End on '#### ' and the number."}],
    verifier=FinalNumber.Config(answer="84"),
    max_episode_tokens=2048,
)
```

The task keeps the question and the answer in separate places:

- **`messages`:** the question. This is your data, and it's all the model sees.
- **`verifier`:** how to score the model's reply, including the right answer, 84. The model never sees this part. Here it's `FinalNumber`, the cookbook's verifier for answers that are a single number.
- **`max_episode_tokens`:** the most tokens the whole attempt can use. An answer that runs longer is [cut off](#cut-off-answers).

## What a verifier looks like

Every verifier extends the base class `Verifier`, from `looper_cookbook.verifiers.base`, and has the same parts. Here they are in `FinalNumber`, the verifier the task above uses. This is a simplified version of `looper_cookbook/verifiers/final_number.py`:

```python
class FinalNumber(Verifier):
    # The settings: the right answer, such as "84".
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Config:
        answer: str

        # Creates the verifier from the settings.
        async def build(self) -> "FinalNumber":
            return FinalNumber(Decimal(self.answer))

    def __init__(self, answer):
        self._answer = answer

    # The scoring: 1 if the number after the reply's last "####" is the right answer, 0 if not.
    async def verify(self, messages, environment) -> Score:
        given = final_number(last_reply(messages))
        return Score(
            reward=float(given == self._answer),
            metrics={"answered": float(given is not None)},
        )
```

`final_number` is a small helper in the same file: it finds the number after the last `####` in some text, or gives `None` if there isn't one.

### `Config`: the settings

`Config` holds the verifier's settings. For `FinalNumber`, that's one setting, `answer`. It's a class inside the verifier, so you write `FinalNumber.Config(answer="84")`, as the task above does.

Each question gets its own `Config`, with its own answer. A task holds the `Config`, not the verifier itself. A `Config` is just data, so you can create thousands of tasks cheaply.

`FinalNumber` makes its `Config` a frozen dataclass. That gives it a constructor for free, and keeps it from being changed after a task is created.

### `build`: creating the verifier

`build()` is the one method `Config` must have. It creates the verifier from the settings. `FinalNumber`'s turns the answer from text into a number, so it can be compared with the model's.

The cookbook calls `build()` at the start of each attempt, so every attempt gets its own verifier. It's `async` because some verifiers need to set something up first.

### `verify`: the scoring

`verify` is called once, when the attempt has finished. It gets two things:

- **`messages`:** the whole conversation, in order: the task's messages, each reply the model wrote, and each tool's response. In the example, that's the question and the model's one reply, such as `"12 times 7 is 84.\n#### 84"`.
- **`environment`:** the environment the model worked in, still open, for tasks where the model uses tools. The verifier can use it to check what the model did, for example by reading a file the model wrote. The example has no tools, so it's `None`, and `FinalNumber` ignores it.

`FinalNumber.verify` gets the model's reply, reads the number after its last `####`, and compares it with the right answer.

### `Score`: what `verify` returns

```text
Score(reward: float, metrics: Mapping[str, float] = {})
```

- **`reward`:** the attempt's score. Higher is better. It can be any finite number, but RL only learns from how the rewards in a group differ, so 1 for right and 0 for wrong is usually enough. `FinalNumber` gives 1 if the number is 84, and 0 if not. A reward that isn't finite, such as `nan`, raises a `ValueError`.
- **`metrics`:** optional numbers for your logs. They appear in the training loop's reports, and don't affect training. `FinalNumber` reports `answered`: 1 if the reply gave a number at all, even a wrong one, and 0 if not.

### `last_reply`: the model's answer

`last_reply(messages)`, also from `looper_cookbook.verifiers.base`, returns the text of the model's last reply, or an empty string if there isn't one. In the example, that's `"12 times 7 is 84.\n#### 84"`. Most verifiers only need to check the final answer, so this is usually the first thing `verify` calls.

### Rules every verifier follows

- **Check the model's work, but don't change it.** This only matters for tasks where the model uses tools. There, `verify` gets the model's `environment`, such as the sandbox where it ran commands and wrote files. The verifier can look around in it, for example by reading a file or running the model's program. But it shouldn't edit or delete anything the model left. The cookbook closes the environment when the attempt is over, so the verifier shouldn't close it itself, or hold on to it after `verify` returns.
- **The right answer stays in the verifier.** It belongs in the verifier's `Config`, like the 84 in the example, never in the prompt, a tool or anything else the model can see.
- **If it can't check, it raises an error.** For example, if its sandbox won't start, or a judge model doesn't respond. It never returns a low score for an attempt it couldn't check, or the model would be trained on a score that doesn't mean anything.
- **It starts nothing until `verify` is called.** The cookbook creates the verifier at the start of an attempt, and [cut-off attempts](#cut-off-answers) never call `verify`. So anything expensive, such as a sandbox, is started inside `verify`, not in `build` or `__init__`.

## The cookbook's verifiers

The cookbook comes with these verifiers, all in `looper_cookbook.verifiers`.

| Verifier | Gives a reward of 1 when | Needs |
|---|---|---|
| `final_number.FinalNumber` | The number after the reply's last `####` is the right answer | Nothing |
| `code_tests.CodeTestsVerifier` | The code in the reply passes every test | A [sandbox](sandboxes.md) to run the code in |
| `llm_judge.health_train.health_train_reward` | The reply meets every positive criterion of its rubric and none of the negative ones, and the model doesn't talk to itself in it. Meeting only some criteria gives a reward between 0 and 1 | A judge model's API, and its key |

### A number: `FinalNumber`

`FinalNumber` scores questions whose answer is a single number, such as math problems. Ask the model to end its reply with `####` and the number. That's the format of the GSM8K math dataset. The verifier reads the number after the last `####` in the reply.

The code below checks three replies to "What is 30 times 40?", where the right answer is 1,200:

```python
verifier = await FinalNumber.Config(answer="1,200").build()
question = {"role": "user", "content": "What is 30 times 40? End on '#### ' and the number."}
for reply in ("30 * 40 = 1200.\n#### 1200", "#### 120\nNo, that is wrong.\n#### 1200.0", "It is 1200."):
    score = await verifier.verify([question, {"role": "assistant", "content": reply}], None)
    print(score.reward, dict(score.metrics))
```

```output
1.0 {'answered': 1.0}
1.0 {'answered': 1.0}
0.0 {'answered': 0.0}
```

The first reply is right. The second first says 120, then corrects itself to 1200.0, and still scores 1. The third has the right number but no `####`, so it scores 0.

- **Numbers are compared as numbers,** so `1,200`, `1200` and `1200.0` all count as the same answer. A `$` before the number is ignored.
- **Only the last `####` counts,** so the model can correct itself, as the second reply does.
- **`answered` tells you whether the reply gave a number at all.** This separates wrong answers from replies in the wrong format. If `answered` is often 0, the model isn't following the format, rather than getting the math wrong.
- **Only the final reply is checked,** never the model's reasoning. A thinking model may try out several answers while it reasons, and those don't count.

### A program: `CodeTestsVerifier`

`CodeTestsVerifier` scores programming tasks. It takes the last code block in the reply as the model's program, runs it against the task's tests, and gives a reward of 1 only if it passes all of them.

The code below sets up two tests for "print the sum of the numbers on standard input," then checks three replies:

```python
from looper_cookbook.environments.coding import CodeTest
from looper_cookbook.sandboxes.docker import DockerSandbox
from looper_cookbook.verifiers.code_tests import CodeTestsVerifier

verifier = await CodeTestsVerifier.Config(
    sandbox=DockerSandbox.Config(image="python:3.12-slim", memory_mb=512),
    tests=[CodeTest(input="1 2\n", output="3\n"), CodeTest(input="10 20 30\n", output="60\n")],
    timeout_s=6,
).build()
ask = {"role": "user", "content": "Print the sum of the numbers on standard input."}
replies = (
    "```python\nprint(sum(map(int, input().split())))\n```",
    "```python\na, b = map(int, input().split())\nprint(a + b)\n```",
    "I would add the numbers.",
)
for reply in replies:
    score = await verifier.verify([ask, {"role": "assistant", "content": reply}], None)
    print(score.reward, dict(score.metrics))
```

```output
1.0 {'answered': 1.0}
0.0 {'answered': 1.0}
0.0 {'answered': 0.0}
```

The first program passes both tests. The second only handles two numbers, so it fails the second test and scores 0. The third reply has no code, so it scores 0 with `answered` 0.

- **The tests run in a fresh sandbox.** The verifier starts its own sandbox for the check, and closes it afterwards. The model never worked in it, so nothing the model did can affect the tests or their results.
- **The expected outputs never leave your program.** The sandbox only gets the program and each test's input. It sends back what the program printed, and the verifier compares that with the expected output on your side.
- **These are the hidden tests.** For tasks where the model can test its code while it works, a [`CodingEnvironment`](environments.md#check-a-program-codingenvironment) gives it example tests through a tool. The tests that decide the reward belong in the verifier, where the model can't see them.
- **A reply with no code block scores 0,** with `answered` 0, and no sandbox is started.
- **`prelude` is code added before the model's program,** such as imports. If the task also has a `CodingEnvironment`, give both the same `prelude`.

Tests can check a whole program's output, or a single function's return value. [Environments](environments.md#check-a-program-codingenvironment) shows both kinds.

### A rubric graded by a judge model: `health_train_reward`

Some answers can't be checked with a number or a test, such as advice to a patient. For those, you can write a **rubric** for each question. A rubric lists the things a good answer does, and each one is worth some points. A criterion can also have negative points, for something a good answer shouldn't do. A **judge model** then reads each answer and decides which criteria it meets. The judge is another language model, which the verifier asks over an API. This is the verifier the [`health_rl` recipe](../looper_cookbook/recipes/health_rl/README.md) trains with.

The code below makes the verifier for one question, with two criteria. The judge is gpt-oss-120B, from any provider that serves it. Put that provider's API in `base_url` and your key in `TRAINING_JUDGE_API_KEY`.

```python
from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_cookbook.verifiers.llm_judge.health_train import health_train_reward
from looper_cookbook.verifiers.llm_judge.rubrics import rubric

judge = JudgeClient.Config(
    model="openai/gpt-oss-120b",
    base_url="https://your-provider.example/v1",
    api_key_env="TRAINING_JUDGE_API_KEY",
    temperature=1.0,
    max_tokens=8192,
)
reward = health_train_reward(
    rubric([
        {"criterion": "Says to ice it for 15 to 20 minutes at a time.", "points": 5},
        {"criterion": "Says to ice it for an hour.", "points": -4},
    ]),
    judge=judge,
)
```

`reward` is a verifier's `Config`, so you put it in a task's `verifier`, the same as any other verifier. For each answer, it starts two checks that can run together when the judge has room.

- **Does the model talk to itself?** Self-talk is when the model leaves its own planning notes, corrections or comments about the answer in the answer. An answer with self-talk scores 0, and its `self_talk` metric is 1. Without this check, a model trained on rubrics learns to fill its answers with planning phrases, and the judge still gives many of those answers full marks.
- **Which criteria does it meet?** The judge grades every criterion in one request, using RubricHub's grading prompt. The reward is the points the answer earns divided by the total of the positive points, and it never goes below 0. The `criteria_met` metric is the share of criteria the answer meets.

A few more things are worth knowing before you use it.

- **The judge's API bills you.** Each answer takes two requests, so a step of 256 answers sends 512. A hosted API's rate limit can slow a step down, and the verifier waits and tries again when the API asks it to.
- **Limit simultaneous requests** with `max_in_flight_per_judge` in `JudgeClient.Config`. The default is 64 across all episodes with equal judge settings on one event loop. Self-talk checks and rubric calls share this limit and the same HTTP pool. A request waiting to retry frees its slot. For a provider that returns HTTP 429, try 4 and check your request and token quotas.
- **Limit questions per answer** with `max_concurrent_requests` (8 by default). This controls how many questions one verifier works on at once, including questions waiting to retry. For example, HealthBench asks about up to 4 criteria per answer at a time.
- **Any chat-completions API that serves the judge works.** Set `base_url`, `model` and `api_key_env`, and use `None` for `api_key_env` if your server has no key. We recommend gpt-oss-120B, because RubricHub's authors trained with it, so your rewards compare with theirs.
- **A judge that can't answer stops the run.** If the judge's API fails, or its reply has no verdict, the verifier asks again, up to `max_attempts` times. After that it raises `JudgeError`, which ends the training run, so a judge outage shows up at once. It never makes up a score the judge didn't give. When the question that failed was asked more than once, the error carries a note with how many requests it made.
- **The judge sees only the answer,** never the model's reasoning.
- **The rubric stays in the verifier,** so the model never sees it.

#### Judge request counts

A judge adds four counts to its score's metrics, so you can see how often the judge's API made it ask again. They are 0 for an answer graded without a retry.

| Metric | What it counts, for one graded answer |
|---|---|
| `judge/requests` | Requests started: each question's first one and its retries |
| `judge/retries` | Requests started after a question's first |
| `judge/http_429` | Replies with HTTP status 429, a rate limit |
| `judge/http_5xx` | Replies with HTTP status 500 to 599 |

An answer the self-talk check rejects counts that check's requests alone, not the rubric's. In a step's report each count is its mean over the answers that were graded, under the same name, and an evaluation's is under `eval/`. Divide one by `judge/requests` for its share of the requests:

```python
requests = report.metrics["judge/requests"]
print(f"{report.metrics['judge/http_429'] / requests:.1%} of judge requests got HTTP 429")
```

## A verifier of your own

To score answers your own way, write a class that extends `Verifier`, with the parts described in [What a verifier looks like](#what-a-verifier-looks-like):

1. A `Config` class holding your settings, such as the right answer, with a `build` method that creates your verifier.
2. An `__init__` that keeps the config, so `verify` can use it.
3. A `verify` method that does the scoring and returns a `Score`.

Make `Config` a frozen dataclass, as `FinalNumber` does.

### A simple example: checking the reply

This verifier gives a reward of 1 if the model's reply names the right city. It only reads the reply, so it ignores `environment`:

```python
import dataclasses

from looper_cookbook.verifiers.base import Score, Verifier, last_reply


class NamesCity(Verifier):
    # The settings: here, just the right answer.
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Config:
        city: str

        # Creates the verifier from these settings.
        async def build(self) -> "NamesCity":
            return NamesCity(self)

    def __init__(self, config):
        self._config = config

    # The scoring: 1.0 if the reply names the city, 0.0 if not.
    async def verify(self, messages, environment) -> Score:
        answer = last_reply(messages).lower()
        return Score(reward=float(self._config.city.lower() in answer))
```

`last_reply(messages)` gives the text of the model's last message. Both of the cookbook's verifiers use it too.

### Using your verifier with the cookbook

Your verifier plugs into the cookbook's tasks and training loops in the same place as `FinalNumber`: the task's `verifier`. Everything else is ordinary cookbook code.

First, build one task per question, each with a `NamesCity.Config` holding that question's city:

```python
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession

capitals = [("France", "Paris"), ("Japan", "Tokyo"), ("Kenya", "Nairobi"), ("Peru", "Lima")]
tasks = [
    AgentSession.Config(
        messages=[{"role": "user", "content": f"What is the capital of {country}?"}],
        verifier=NamesCity.Config(city=city),
        max_episode_tokens=1024,
    )
    for country, city in capitals
]
dataset = TaskDataset(tasks, batch_size=2, seed=0)
```

Then train with one of the cookbook's loops, exactly as you would with a built-in verifier. The loop builds a `NamesCity` from each task's `Config` at the start of every attempt, and calls its `verify` when the attempt ends. This assumes you've already created `training_client`, `sampling_client` and `formatter`, as [Reinforcement learning](reinforcement-learning.md#the-loop) shows:

```python
from looper_cookbook import train_rl_async
from looper_sdk import SamplingParams

config = train_rl_async.Config(
    params=SamplingParams(max_tokens=512), group_size=8, max_policy_lag=1
)
reports = await train_rl_async.train(
    training_client, sampling_client, dataset, config, formatter=formatter, steps=20
)
```

Only the verifier is your code. The tasks, the dataset and the loop are the cookbook's. [Customize the cookbook](https://looper.goaly.ai/wiki/customize.html#put-it-together) walks through this same example step by step.

### Checking the model's work in its environment

For tasks with tools, a verifier can also look at what the model did. This one checks that the model wrote a file with the right contents, by reading the file in the sandbox where the model worked:

```python
import dataclasses

from looper_cookbook.environments.bash import BashEnvironment
from looper_cookbook.sandboxes.local import LocalSandbox
from looper_cookbook.verifiers.base import Score, Verifier


class FileHolds(Verifier):
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Config:
        path: str
        text: str

        async def build(self) -> "FileHolds":
            return FileHolds(self)

    def __init__(self, config):
        self._config = config

    async def verify(self, messages, environment) -> Score:
        result = await environment.sandbox.run(f"cat {self._config.path}", timeout_s=10)
        return Score(reward=float(result.stdout.strip() == self._config.text))


verifier = await FileHolds.Config(path="answer.txt", text="42").build()
async with await BashEnvironment.Config(sandbox=LocalSandbox.Config()).build() as environment:
    print((await verifier.verify([], environment)).reward)
    await environment.sandbox.write_file("answer.txt", "42\n")
    print((await verifier.verify([], environment)).reward)
```

```output
0.0
1.0
```

The first check scores 0, because the file doesn't exist yet. The test code then writes the file itself, standing in for the model, and the second check scores 1.

Your verifier must follow the same [rules](#rules-every-verifier-follows) as the cookbook's.

## Cut-off answers

If an answer was cut off because it hit a length limit, the verifier never sees it, and it scores 0. The limit can be on one turn or on the whole attempt: see [two token budgets](episode-sessions.md#two-token-budgets).

This is because a cut-off answer might contain the right number by accident. Skipping it also means no sandbox is started for it.

## Where to go next

| To | Read |
|---|---|
| Measure a run on tasks it hasn't trained on | [Evaluation](evaluation.md) |
| Learn how LLMs work, if they're new to you. Skip this if you already know | [LLM Basics & Terminology](https://looper.goaly.ai/wiki/llm-basics.html) |
| Learn step by step, in Colab notebooks | [The tutorials](../tutorials/index.md), starting with [101: Hello Looper](../tutorials/101_hello_looper.ipynb) |
| Train with SFT | [LoRA SFT on your data](cookbook-sft-lora.md) or [Full SFT on your data](cookbook-sft-full.md) |
| Train with RL | [LoRA RL on your data](cookbook-rl-lora.md) or [Full RL on your data](cookbook-rl-full.md) |
| Write your own training loop, with the SDK alone | [201: Your first SFT run](../tutorials/201_first_sft.ipynb) and [301: Your first RL run](../tutorials/301_first_rl.ipynb) |
| Train for a specific task with a ready-made recipe | [Recipes](recipes.md) |
| Choose a model and its settings | [Available models](https://looper.goaly.ai/wiki/models.html) and [Choosing settings](https://looper.goaly.ai/wiki/choosing-settings.html) |
| See what each SDK method does and takes | [The SDK reference](https://looper.goaly.ai/wiki/api-reference.html) |
