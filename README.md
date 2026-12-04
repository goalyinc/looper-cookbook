# goaly-looper-cookbook

Training loops, recipes, and tutorials for Looper, Goaly's hosted
post-training service. The cookbook includes supervised fine-tuning (SFT)
and reinforcement learning (RL) loops, message formatters, and dataset
helpers.

## Install

The PyPI package requires Python 3.12 or newer and installs the Looper SDK.

```bash
python -m pip install "goaly-looper-cookbook==0.1.0b2"
```

Import it as `looper_cookbook`.

## Run a recipe

Set `LOOPER_API_KEY` to your [Looper API key](https://looper.goaly.ai/wiki/quickstart.html#authenticate).

```bash
export LOOPER_API_KEY="YOUR_API_KEY"
python -m looper_cookbook.recipes.sft_basic --project my-project
python -m looper_cookbook.recipes.rl_basic --project my-project --steps 20
```

| Recipe | What it does |
|---|---|
| `sft_basic` | Fine-tunes a LoRA on GSM8K or your own conversations |
| `rl_basic` | Trains on GSM8K and measures held-out performance before and after |
| `code_rl.train` | Trains on DeepCoder and runs code checks in Docker |
| `health_rl.train` | Trains on RubricHub's medical rubrics, graded by a judge model, and measures HealthBench |
| `sampling_basic` | Samples a base model or one of your checkpoints |

Use `--help` for each recipe's options. See the [recipe guide](https://looper.goaly.ai/wiki/recipes.html)
and [Jupyter tutorials](https://looper.goaly.ai/wiki/tutorials.html) for examples.
`recipes/` holds a Colab notebook for each of the SFT and RL recipe pages.

The cookbook is in beta. Loops and recipes may change between releases.

## License

Apache-2.0.
