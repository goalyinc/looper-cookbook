# verifiers/llm_judge/

Verifiers that grade with a judge model, and the health recipe's two: what
it evaluates with, and what it trains on. A judge model is asked over a
chat-completions API, with a key read from an environment variable.

## Which judge model

- **Training: gpt-oss-120B** (`openai/gpt-oss-120b`), at temperature 1.0.
  It's the grader RubricHub's authors trained with, and the one Goaly's
  runs used, so its rewards compare with theirs. Use any provider that
  serves it over chat completions. Set `base_url` to that provider's API,
  and put your key in `TRAINING_JUDGE_API_KEY`.
- **Evaluation: GPT-4.1** (`gpt-4.1-2025-04-14`) by default, the grader
  HealthBench's official setup uses, in its paper and in openai/simple-evals,
  so its scores compare with published HealthBench results. Its key goes in
  `BENCHMARK_JUDGE_API_KEY`. Any other model behind a chat-completions API
  can grade instead. Every evaluation is billed by the grader's API, one
  judge question per criterion, about 11 per conversation.

A different judge model works, but its scores don't compare with Goaly's
or with published results.

## Usage

The health recipe's training reward for one prompt is its rubric, graded
only for a reply without self-talk:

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

`reward` is a verifier's config, so a task carries it beside its messages.
The evaluation grades a conversation from HealthBench the same way
simple-evals does. `row` is one row of HealthBench's data:

```python
from looper_cookbook.verifiers.llm_judge.health_eval import HealthEvalJudge

grader = HealthEvalJudge.Config.from_example(
    row,
    judge=JudgeClient.Config(
        model="gpt-4.1-2025-04-14",
        api_key_env="BENCHMARK_JUDGE_API_KEY",
        temperature=0.5,
        max_tokens=2048,
    ),
)
```

## How many requests run at once

`JudgeClient.Config` has two limits. Both must be positive.

- `max_in_flight_per_judge` defaults to 64 HTTP requests across all episodes.
  Equal configs on one event loop share a connection pool and this limit.
  The training judge's self-talk checks and rubric calls share it, and the
  HealthBench judge has its own pool. A retry takes a slot after its wait.
- `max_concurrent_requests` limits how many questions one `LLMJudge.verify`
  works on at once, including questions waiting to retry. It defaults to 8.
  HealthBench sets it to 4 criteria per answer.

To reduce bursts that trigger HTTP 429, try `max_in_flight_per_judge=4`.
Your provider can still limit requests or tokens per minute.

## Judge request counts

Every `LLMJudge` adds four counts to its score's metrics, and a subclass does
nothing to get them. They cover all of one verification's questions, and are 0
when nothing was asked again.

| Metric | What it counts |
|---|---|
| `judge/requests` | Requests started: each question's first one and its retries |
| `judge/retries` | Requests started after a question's first |
| `judge/http_429` | Replies with HTTP status 429, a rate limit |
| `judge/http_5xx` | Replies with HTTP status 500 to 599 |

`SelfTalkGate` adds its own requests to the second verifier's when the reply
passes. When it rejects the reply it drops the second check, and counts its own
requests alone.

A grading that fails has no score. When its failed question was asked more than
once, the `JudgeError`'s message ends with how many requests it made.

| File | What it holds |
|---|---|
| `base.py` | `LLMJudge`, the base of a verifier that asks a judge model: a subclass says what to ask (`questions`), how a reply becomes a verdict (`read`) and how the verdicts become the score (`score`). `JudgeClient` asks, and asks again after a failure that may pass or a reply `read` can't use. `JudgeError` when no attempt succeeds. `JUDGE_REQUEST_METRICS` names the request counts |
| `rubrics.py` | `RubricItem`, one criterion and its points. `rubric` makes a rubric from data, and `points_met` scores it: the points met over the positive points |
| `health_eval.py` | `HealthEvalJudge`: the health recipe's evaluation. HealthBench, graded as openai/simple-evals grades it, one judge question per criterion. The reward isn't clipped |
| `health_train.py` | The health recipe's training reward, `health_train_reward`: `SelfTalkGate`, which scores 0 for a reply where the model talks to itself, in front of `HealthTrainJudge`, which grades the rubric in one judge call, as RubricHub's RL reward does. Never below 0 |
| `unit_tests/` | Each judge's questions and scores, against a judge API in this process (`judge_api.py`) |

Rules:

- **A judge's prompt is its source's, unchanged.** HealthBench's is
  simple-evals', and the rubric judge's is RubricHub's, so their scores
  compare with published results. Change one and the scores stop meaning
  the same thing.
- **A failed grading is never a score.** A judge asks again where it can,
  and raises `JudgeError` when it can't get a verdict. Retrying in the
  judge, rather than rerunning the episode, keeps the graded reply the one
  the model wrote.
- **Only the reply counts.** A judge sees each message's `content`, never
  the model's reasoning.
- **The rubric stays with the verifier,** in its config. The model never
  sees it.
