# algorithms/

What the RL loops apply around the trainer's loss. The loss itself runs on
Looper's trainer; these adjust what the loops send it.

| File | What it holds |
|---|---|
| `length_penalty.py` | `LengthPenalty`, DAPO's soft overlong penalty: a cut in the reward of an episode whose longest turn nears the sampler's token limit, reaching `-factor` at the limit. `for_group` gives a group's penalties, none when its verifier rewards are all equal, so a tied group never trains on length alone. `train_rl.Config.length_penalty` takes one |
| `unit_tests/` | The penalty's line, its cap, the longest turn, and a tied group |

## Rules

- **A loop may import this package,** though a loop otherwise imports only contracts. Its
  modules aren't implementations of a contract: each is one piece of what
  the loops do, and there is one of each.
- **A penalty's `max_tokens` is the loop's `params.max_tokens`.**
  `train_rl.Config` refuses them unequal, since a lower one would give a
  finished answer the penalty of one cut off.
