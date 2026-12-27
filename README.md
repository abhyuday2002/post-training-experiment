# Teach an AI two habits separately, then combine them. Do both survive?

**Usually not.** Each habit works about 95% of the time by itself. Combine them ("merging") and only about a third of
replies show both. I looked for the reason, built a fix, and then tested whether the fix holds up.

| Replies showing both habits | Smaller model | Larger model |
|---|---|---|
| Merged normally | 37% | 30% |
| **Merged with my fix** | **64%** | **30%** |

The fix nearly doubled success in one test and did nothing in the other. A follow-up suggests the difference is
[the kind of habit, not the size of the model](#was-it-the-model-or-the-habits).

*New here? The next few sections need no background. [Technical details](#technical-details) start further down.*

## What it looks like

Habit A starts a reply with "Look,". Habit B ends it with "Cheers." These are real replies from the smaller model,
asked for a sentence about a friendly train:

| Trained with | Reply |
|---|---|
| Habit A only | **Look,** a charming train, its smooth movement a testament to its gentle pace. |
| Habit B only | A train creaks gently down a conductor's line, its conductor standing tall, his train a vibrant cheery highlight of the train. **Cheers.** |
| Both, merged normally | **Look,** a train with a cheerful smile. *(the ending is lost)* |
| Both, merged with the fix | **Look,** a train that's always moving, its tires spongy with every journey. **Cheers.** |

I picked this example because it is short. The model is tiny, so its writing is odd. What I measure is whether
the habits appear.

**Why it matters:** companies often customize a model by training it on examples ("fine-tuning"), one behavior at a time, such as
tone or format. If those pieces combined cleanly, you could mix and match them instead of retraining for every combination.

## The idea

Suppose you teach someone to open with "Look,", and in every example they finish the sentence and stop. You have taught
them the opening. You have also taught them to stop there, so they may never get to "Cheers."

The fix is to not grade each habit on the one spot where the other habit would go.

![Diagram: each habit is not graded on the one spot where the other habit would go](figures/idea.png)

I also ran a **placebo** that skips an unrelated word in the middle. If that worked just as well, my explanation
would be in doubt.

## What happened

![Bar charts of replies showing both habits. Smaller model: merged 37%, with the fix 64%, placebo 44%, taught together 94%. Larger model: 30%, 30%, 28%, 95%](figures/results.png)

- **Smaller model: it worked**, and clearly beat the placebo.
- **Larger model: it didn't.** Here the habits were more realistic, such as "I could be wrong, but..." and "To be safe,
  talk to an expert."
- **Teaching both habits together works best** (about 95%), if you can write examples that show both.

## Why it failed on the larger model

![Bar charts of the chance of stopping before an ending. Smaller model: before merging 97%, merged 56%, with the fix 7%. Larger model: 93%, 8%, 0%](figures/why.png)

Both models learn the "stop here" lesson. On the smaller model it survives merging, so removing it helps. On the
larger model, merging already mostly cancels it, so there was little left to fix. Other things go wrong instead, for example:

> **Asked:** How do I repot a plant?<br>
> **Larger model, with the fix:** I'm not sure, but here is my answer: To repot your plant correctly, loosen the soil [...]
> Is there anything important? Please!

It was trained to end with something like "For anything important, talk to an expert." It got partway there and garbled it.

I ran this check after seeing the results, so it was only a likely explanation. I then tested it.

## Was it the model or the habits?

The two tests above changed both the model and the habits, so I ran the two missing combinations:

| Replies showing both habits, normal merge → with the fix | Fixed phrases ("Look,") | Realistic habits ("I could be wrong, but...") |
|---|---|---|
| Smaller model | 37% → **64%** | 27% → 24% *(new)* |
| Larger model | 56% → **73%** *(new)* | 30% → 30% |

- **The fix helped with fixed phrases on both models, and with realistic habits on neither.** I noticed this pattern afterwards, so it
  still needs its own test. On the larger model, most of the lead over the placebo (73% vs 60%) came from one of four runs.
- **The "stop here" explanation is not enough.** I used it to predict, beforehand, that the fix would help in both new
  combinations. It was right for one and wrong for the other. On the smaller model the fix repaired endings but weakened openings.

---

## Technical details

**Question.** When two LoRA adapters are merged by summing their updates, how much of the interference comes from each one
learning that the other's behavior is *absent*?

**Method.** Mask the loss at the partner's position. Opening adapters get no loss on the end-of-turn token. Ending
adapters get none on the first word. Nothing else changes. Simplified from `graded` in
[`src/coexist.py`](src/coexist.py):

```python
if habit in OPENINGS:
    graded = token_start < reply_end          # everything except the stop token
else:
    graded = token_start >= first_word_end    # everything except the first word
labels[~graded] = -100                        # ignored by cross-entropy
```

| | Smaller model (experiment 2) | Larger model (experiment 3) |
|---|---|---|
| Model | SmolLM2-135M-Instruct | Qwen2.5-0.5B-Instruct |
| Task | One sentence on a topic | Everyday questions |
| Habits | 5 fixed phrases, 6 pairs | 4 habits, 24-80 wordings each, 4 pairs |
| Adapter | LoRA rank 8 on `q_proj`, `v_proj` | Same |
| Training | 96 examples, 30 steps of 16, AdamW, lr 2e-3 | Same, lr 1e-3 |
| Merge | Sum of both updates, weight 1.0 | Same |
| Test | 48 unseen prompts, 4 seeds, temperature 1.0 | Same, temperature 0.7 |
| Replies per method | 1,152 | 768 |

**Predictions were committed before each main run**, with fixed pass marks:

| Prediction | Pass mark | Smaller | Larger |
|---|---|---|---|
| Plain merging interferes | 20+ points below the no-interference rate | 37% vs 94%: pass | 30% vs 93%: pass |
| **The fix beats plain merging** | +20 points, all four seeds up | +27: **pass** | -1: **fail** |
| The fix beats the placebo | +15 points, all four seeds up | +20: pass | +2: **fail** |

The no-interference rate is the product of the two solo success rates.

**What a careful reader should know**
- **Four seeds is few.** The smallest possible seed-level p-value is 1/16. On the smaller model the gains were
  +32, +36, +4 and +37 points.
- **Several things changed between the two models:** size, task, habits and learning rate. Experiment 4 swaps the habits and task
  between them and points to those, but can't separate habit from task.
- **I retuned the larger model** on throwaway seeds, because the original settings produced gibberish. The setting I chose
  left the fix *more* room to help than the main alternative.
- **The scorer reads only English**, and about 15% of the larger model's merged replies drift into Chinese. Dropping those
  replies or scoring more generously does not change the conclusion.
- **The fix has a side effect.** Openings trained this way are worse at stopping, so some replies ramble.
- **The general idea is not new.** I found no earlier test of this specific version, but a search can't prove there
  isn't one. See [related work](RELATED_WORK.md).

**Dig further**

| File | What's in it |
|---|---|
| [REPORT.md](REPORT.md) | All four experiments in full, including the three whose main prediction failed |
| Predictions: [1](PREREGISTRATION.md), [2](PREREGISTRATION_2.md), [3](PREREGISTRATION_3.md), [4](PREREGISTRATION_4.md) | Plans and pass marks, with what I had already seen |
| [`src/coexist.py`](src/coexist.py), [`src/realistic.py`](src/realistic.py) | Training, masking and merging. The LoRA layer and training loop are written from scratch in PyTorch |
| [`src/swap.py`](src/swap.py) | The follow-up with models and habits swapped (experiment 4) |
| [`src/probe.py`](src/probe.py) | The "why it failed" check |
| `results/` | All 39,936 generated replies, with scores |

## Run it yourself
No GPU needed; everything here ran on a 4-core CPU.
```bash
pip install -r requirements.txt
python -m pytest tests
python src/figures.py            # redraw the figures above from the saved results
```
To retrain everything (experiments 1-3 take about 11 hours on 2 threads):
```bash
for s in 0 1 2 3; do python src/run.py --seed $s; done        # experiment 1, about 18 min each
python src/analyze.py && python src/explore.py

for s in 0 1 2 3; do python src/coexist.py --seed $s; done    # experiment 2, about 55 min each
python src/analyze_coexist.py && python src/audit_coexist.py

for s in 0 1 2 3; do python src/realistic.py --seed $s; done  # experiment 3, about 95 min each
python src/analyze_realistic.py && python src/audit_realistic.py

python src/probe.py --exp 2 && python src/probe.py --exp 3    # the "why" check; needs the trained adapters

for s in 0 1 2 3; do for k in small_real large_fixed; do      # experiment 4, about 1 hour per seed with both side by side
  python src/swap.py --setup $k --seed $s --stage plain --placebo && python src/swap.py --setup $k --seed $s --stage test --placebo
done; done
python src/swap_score.py predict && python src/swap_score.py check && python src/swap_figure.py
```

Released under the [MIT License](LICENSE).

Built with AI assistance (Claude Code).
