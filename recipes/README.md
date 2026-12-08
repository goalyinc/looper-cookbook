# recipes/

The recipes as Colab notebooks: each runs the code of one recipe page in the
docs site's Recipes tab, whose **Open in Colab Notebook** button opens it.

| Notebook | Its page | What it runs |
|---|---|---|
| `lora_sft.ipynb` | [LoRA SFT on your data](https://looper.goaly.ai/wiki/lora-sft.html) | A LoRA of `Qwen/Qwen3.5-9B` fine-tuned on your conversations, or on 512 of GSM8K's, then the trained model and the original asked one question |
| `full_sft.ipynb` | [Full SFT on your data](https://looper.goaly.ai/wiki/full-sft.html) | The same, training every weight of `Qwen/Qwen3.5-4B` |
| `lora_rl.ipynb` | [LoRA RL on your data](https://looper.goaly.ai/wiki/lora-rl.html) | 10 RL steps of a LoRA of `Qwen/Qwen3.5-9B` on your problems, or on GSM8K's, measured on held-out problems before and after, then the two models asked one question |
| `full_rl.ipynb` | [Full RL on your data](https://looper.goaly.ai/wiki/full-rl.html) | The same, training every weight of `Qwen/Qwen3.5-4B` |
| `health_rl.ipynb` | [Health RL](https://looper.goaly.ai/wiki/health-rl.html) | The Health RL recipe itself, `health_rl.train`, for 4 steps of a LoRA of `Qwen/Qwen3.5-9B` on RubricHub's medical prompts, with no HealthBench grading |
| `code_rl.ipynb` | [Code RL](https://looper.goaly.ai/wiki/code-rl.html) | The Code RL recipe itself, `code_rl.train`, for 4 steps of a LoRA of `Qwen/Qwen3.5-9B` on DeepCoder's programming problems, with the model's programs run on the Colab machine |

A notebook is a short trial run: Colab has to stay connected while it
trains, and the page's ready-made script is for a long run. The full
notebooks train a 4B model so the trial is quicker and cheaper. Without a
file of your own, each trains on GSM8K, as the recipe's script does.

They keep the tutorials' rules for a notebook (`test_tutorials.py`): one
title, links to the site by URL, text outputs, a `parameters` cell, the
cookbook pinned in the first code cell, and the `API_KEY` placeholder. Each
holds the outputs of a run against Looper.
