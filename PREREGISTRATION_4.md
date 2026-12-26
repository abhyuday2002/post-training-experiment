# Experiment 4: plan, written before any real run

*Note added afterwards: this plan was committed in a private repository before any real run, then copied here with the results, so
this repository's history does not show the order. Files named `results/...` below are in `results/crossover/` here.*

**Question.** Can we tell before using blind-spot training whether it will help?

**Idea.** Merge two plain adapters and measure the *stop chance*: how likely the merged model is to end its reply right
after `opening + answer`, where the ending should go. If it is high, the opening's adapter is teaching "stop here",
which is what blind-spot training removes. If it is low, there is nothing to remove.

**Setups.** They swap the models and habits of the two finished experiments.

| | Fixed phrases | Realistic habits |
|---|---|---|
| SmolLM2-135M | experiment 2 (fix worked) | **new: `small_real`** |
| Qwen2.5-0.5B | **new: `large_fixed`** | experiment 3 (fix failed) |

Seeds 0-3, two openings x two endings each. Methods: plain merge, blind-spot merge, placebo merge. Learning rate and
temperature stay with the model, as before.

**Rule, fitted on experiments 2 and 3 only** (40 cells, `results/rule.json`): predicted gain = -0.103 + 0.711 x stop chance.
Call it "helps" if the predicted gain is at least 0.10, which means a stop chance of at least 0.285. The stop chance is the
mean over the setup's 16 cells, measured on training questions. No test reply is used.

**Order.** Each seed's stop chances are committed before that seed's blind-spot adapters are trained.

**What counts as helping.** Blind-spot merge beats plain merge by at least 10 points on "both habits present", and in at
least 3 of 4 seeds.

- **Q1 (main):** both calls are right.
- **Q2:** both measured gains are within 15 points of the predicted gain.
- **Valid only if** every single adapter shows its own habit at least 80% of the time, on average.
- Also reported, with no pass mark: rank correlation between stop chance and gain over the 32 cells, and gain over placebo.

**Known before writing this** (throwaway seed 90, plain adapters only):
- `small_real`: stop chance 0.27, right beside the cut-off, so its call could go either way. Plain merge: 4-31% both.
- `large_fixed`, one pair: stop chance 0.02, plain merge 92% both. With so little room to improve, "does not help" would be
  an easy call to get right. If this holds on the real seeds, Q1 mostly rests on `small_real`, and the report must say so.

**Limits.** Two new setups are few. Model size is mixed up with model family.
