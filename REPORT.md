# Full report

Every result, check and caveat. For the short version, see the [README](README.md).

If you fine-tune two small habits into a language model separately and then merge them,
which one survives? And can you tell in advance?

Four experiments on small models and a 4-core CPU, each with its hypotheses committed before the run:
1. [Which habit wins a merge?](#experiment-1-which-habit-wins) Winners are fairly consistent, but my predictor failed.
2. [Why don't merged habits coexist?](#experiment-2-why-dont-merged-habits-coexist) Partly because each
   adapter also learns *not* to do the other habit. Removing that lesson raised coexistence from 37% to 64% on a 135M model.
3. [Does that fix carry over?](#experiment-3-does-the-fix-carry-over) **No.** On a different 0.5B model with
   realistic habits it made no difference (30% vs 30%).
4. [Can you tell in advance when the fix helps?](#experiment-4-can-you-tell-in-advance-when-the-fix-helps) **Not with my check.** It was
   right for one of two new combinations. The kind of habit seems to matter more than the model.

## Experiment 1: which habit wins?

Eight habits, 28 crosses, two merge strengths, four seeds ([pre-registration](PREREGISTRATION.md)).

**Winners are fairly consistent, but the predictor I bet on did not pass.**

| Pre-registered hypothesis | Bar | Result (weight 1.0) | Verdict |
|---|---|---|---|
| H1: the same habits win across seeds | mean r >= 0.6 | r = 0.69 | Pass |
| H2: the habit that survives halving alone wins the merge | >= 75% and p < 0.05 | 71%, p = 0.10 | **Fail** |
| H3: habits form a ranking | fewer cycles than random, p < 0.05 | 6 circular triples vs 14 expected, p = 0.02 | Pass, but not a clean ladder |

H2 also fails in the secondary test at weight 0.5 (74%, p = 0.09).

The rival predictors did not work either: case habits win 65% (p = 0.14), larger update norm
46%, lower surprise 42%, lower training loss 33%. With eight habits, H2's 71% cannot be told
apart from the 65% rival or from chance.

![Dominance by pair](results/dominance.png)

"Listen:" and ALL CAPS win most often. "Listen:" beats "Ahoy!" and "Well," almost every time.

### Exploratory: merged habits rarely coexist

*Found after seeing the data. Experiment 2 tests it.*

In 20 of the 28 crosses the habits could both appear in one reply, for example "Well, ... Amen."
At weight 1.0 each works alone about 95% of the time, so without interference about 92% of
replies should show both. **Only 20% did.** This happened although the adapters' weight updates
were almost orthogonal (cosine at most about 0.02), so low overlap in weights did not mean they
got along.

| Different-slot crosses | Both | One | Neither | Both, if no interference |
|---|---|---|---|---|
| Weight 1.0 (sum) | 20% | 64% | 16% | 92% |
| Weight 0.5 (average) | 1% | 32% | 67% | 15% |

The 20% mixes three kinds of pair. At weight 1.0, opening x ending pairs coexist 39% of the time,
case x opening 10%, and case x ending 2%. Experiment 2 uses only opening x ending pairs, so 39% is
its fair starting point.

## Experiment 2: why don't merged habits coexist?

**Idea.** Every "Look, ..." example ends without "Cheers.", so that adapter also learns to stop
right after the sentence. Every "... Cheers." example starts with a plain word. Each adapter
may be learning an accidental "don't" lesson about the other habit.

**Fix tested: blind-spot training.** Don't grade an adapter at the one place where the other habit
would go. Everything else stays the same. A placebo skips a word in the middle of the sentence instead.

Five new habits, six opening x ending pairs, four seeds ([pre-registration](PREREGISTRATION_2.md)).

![How often both habits appear, by training method](results/coexist/coexist.png)

| Pre-registered prediction | Bar | Result | Verdict |
|---|---|---|---|
| Check: the model can show both habits | >= 70% | 94% | Pass |
| P1: plain merging interferes | >= 20 points below expected | 37% vs 94% expected | Pass |
| **P2: blind-spot training helps** | >= +20 points, all seeds up | 37% to 64%, +27 points | **Pass** |
| P2b: it beats the placebo | >= +15 points, all seeds up | 64% vs 44%, +20 points | Pass |
| P3: one adapter on mixed data does no better | <= merge + 15 points | 1% | Pass |
| P4: a second habit erases the first | first kept < 50% | 0.1% | Pass |

**How to read it**
- The accidental lesson explains part of the problem, not all of it. Blind-spot merges reach 64%
  where 89% would be expected without interference.
- **The gain is uneven across seeds: +32, +36, +4 and +37 points.** In the weak seed, plain merging
  was already at 57%. With four seeds the smallest possible p is 1/16 (0.06), and that is what P2 gets.
- The placebo averaged 7 points above plain merging. That may be noise or a small effect of skipping any word.
- P3 is weaker evidence than it looks. The mixed-data adapter showed exactly one habit in 94% of
  replies, which is just a faithful copy of its training data. It shows that data without
  joint examples is enough to stop coexistence, not that merging is harmless.
- If you can write examples showing both habits, do that: 94%, with one adapter and half the
  training steps of a merge.

**Side effects of the fix.** An opening adapter that is never graded on stopping does not learn to stop
cleanly: alone, 31% of its replies had no final punctuation, against 3% with normal training and 22%
for the untouched base model.
Merged, 4% of blind-spot replies repeated the ending ("The end. The end.") against 0.1% for plain merges.
Not counting those replies leaves the gain at +26 points (`src/audit_coexist.py`, written after the run).
The "Cheers." blind-spot adapter was also a little weaker alone (86% vs 95%; 79% in one seed).

## Experiment 3: does the fix carry over?

**No.** Same fix and same pass marks, but on Qwen2.5-0.5B-Instruct answering everyday questions, with habits that
vary in wording: praising the question or hedging at the start, offering a follow-up or
suggesting an expert at the end. Four pairs, four seeds ([pre-registration](PREREGISTRATION_3.md)).

![How often both habits appear, by training method, on the 0.5B model](results/realistic/realistic.png)

| Pre-registered prediction | Bar | Result | Verdict |
|---|---|---|---|
| Check A: the model can show both habits | >= 70% | 95% | Pass |
| Check B: each blind-spot habit works alone | >= 80% | 94% to 100% | Pass |
| R1: plain merging interferes | >= 20 points below expected | 30% vs 93% expected | Pass |
| **R2: blind-spot training helps** | >= +20 points, all seeds up | 30.2% to 29.6%, -1 point | **Fail** |
| R3: it beats the placebo | >= +15 points, all seeds up | 29.6% vs 28.0%, +2 points | **Fail** |

By seed the change was -3, -1, -3 and +4 points. The problem carried over; the fix did not.

**Is the failure real?** These checks were written after the run (`src/audit_realistic.py`):
- The skipped tokens were the intended ones: the stop token for openings, the first word for endings.
- About 15% of merged replies drift into Chinese, and my scorer only reads English. Leaving those replies out gives
  33% (plain) vs 30% (blind-spot). A generous scorer that also counts Chinese and garbled versions gives 45% vs 43%.
- The fix still had its side effect: 15% of blind-spot merges ran past 80 words, against 3% of plain merges.

**Why did it fail?** *Exploratory, done after seeing the result (`src/probe.py`).* I gave each model
an opening plus a finished answer and read the probability that it stops there or starts the partner's ending.

| At the end of the answer | 135M model: stops | starts ending | 0.5B model: stops | starts ending |
|---|---|---|---|---|
| Opening adapter alone | 97% | 0% | 93% | 0% |
| Opening adapter alone, blind-spot | 58% | 6% | 12% | 1% |
| Plain merge | **56%** | 40% | **8%** | 74% |
| Blind-spot merge | 7% | 85% | 0% | 68% |

Both models learn the "stop here" lesson, and blind-spot training weakens it in both. The difference is
what merging does. On the 135M model the lesson survives the merge, so removing it helps. On the 0.5B model
the ending adapter already overrides it, so little is left to fix. There the losses come from elsewhere:
the opening often starts wrong ("This is really great!") and replies wander or switch language.

The pattern holds in every seed: after a plain merge the stop chance is 39% to 67% on the 135M model and 4% to 17% on
the 0.5B model. The one experiment 2 seed where the fix barely helped (+4) also had the lowest stop chance (39%).

So the accidental "don't" lesson is one cause of failed merges, and it matters only when it survives the merge.
That was a hypothesis, not a result. Experiment 4 tested it as a predictor, and it failed. The probe uses clean answers to
training questions, and model, task, habits and learning rate all changed between the experiments.

## Experiment 4: can you tell in advance when the fix helps?

Experiments 2 and 3 changed the model and the habits together. This one runs the two missing combinations and tests the
explanation above ([pre-registration](PREREGISTRATION_4.md)).

| Replies showing both habits, normal merge → with the fix | Fixed phrases ("Look,") | Realistic habits ("I could be wrong, but...") |
|---|---|---|
| Smaller model | 37% → **64%** | 27% → 24% *(new)* |
| Larger model | 56% → **73%** *(new)* | 30% → 30% |

The fix helped with fixed phrases on both models and with realistic habits on neither. That pattern was noticed
afterwards, and the task (one sentence vs everyday questions) changed along with the habits.

**Question.** Can one quick measurement, the *stop chance*, tell you beforehand whether blind-spot training will help?

**Answer. No, not by itself.** It said "helps" for both new setups. That was right for one and wrong for the other, so the
main pre-registered test (Q1) failed, and so did Q2.

| Setup | Stop chance | Predicted change | Plain merge | Placebo | With the fix | Actual change | By seed | Call |
|---|---|---|---|---|---|---|---|---|
| Smaller model, realistic habits | 0.34 | +14 points | 27.2% | 24.7% | 23.6% | **-3.6** | +6, -7, -6, -8 | wrong |
| Larger model, fixed phrases | 0.29 | +10 points | 56.1% | 59.5% | 72.8% | **+16.7** | -3, +28, +41, +0.5 | right |

Numbers are the share of 48 test replies showing both habits, averaged over 4 pairs and 4 seeds. All single adapters passed
the validity check (at least 85% on average).

![Stop chance against change](figures/stop_vs_gain.png)

One dot per pair and seed. Rank correlation: 0.66 for the larger model, -0.19 for the smaller one, 0.20 over all 32.

### How strong is the one correct call?

Weak, for three reasons.

- Its predicted gain was 10.2 points against a cut-off of 10, close to a coin flip.
- "At least 3 of 4 seeds up" was met with +0.5 points in one seed, which is one reply out of 192.
- The placebo averaged 59.5%, so the fix is 13.3 points ahead, but nearly all of that is seed 2 (81.8% against 17.2%). In the other
  seeds the fix is 8.9 behind, 2.6 ahead and 5.2 behind.

### Why it failed (looked at afterwards, so a lead and not a finding)

The stop chance only looks at the ending. The fix changes both ends of the reply:

| | Openings, plain → fix | Endings, plain → fix |
|---|---|---|
| Experiment 2: smaller model, fixed phrases | 92% → 89% | 41% → 72% |
| **Smaller model, realistic habits** | **54% → 35%** | **50% → 67%** |
| **Larger model, fixed phrases** | 65% → 78% | 78% → 93% |
| Experiment 3: larger model, realistic habits | 49% → 54% | 62% → 51% |

With the smaller model and realistic habits, the fix did what it was built to do: endings improved in 15 of 16 cases.
But openings got worse in 12 of 16, which cancelled it out. In experiment 2, openings were already strong enough to survive.
A check that works would have to measure both ends.

Also seen: in one case (larger model, seed 1, "Right" with "The end.") the plain merge broke the model, which wrote
near-nonsense and showed neither habit. Its stop chance was the highest of all, 0.89. So a high stop chance can also mean a
damaged model. Some of the larger model's gains come from repairing merges like that.

### Limits of experiment 4

- Two new setups, four seeds each, two small models from different families.
- The stop chance and the "plain merge" score come from the same merged model, so part of any link between stop chance and
  gain is built in. That also applies to the 0.74 correlation in the old data that led to this experiment.
- One seed's machine was too slow, so that seed was restarted elsewhere before anything from it had been measured.
- Test results from seed 0 had been seen when `predictions.json` was written. The rule was committed before any real run, and
  each seed's stop chances before its fix was trained, so this could not change the predictions.
- Those commits are in a private repository, so this one's history does not show the order.

## Limits
- Two small models, one kind of LoRA recipe. The fix worked on two setups and failed on two, so do not
  assume it works on yours.
- Experiment 3's training settings were chosen on throwaway seeds, because the original ones broke the model. The
  chosen setting left the fix *more* room to help than the main alternative, and it still did not.
- Blind-spot training needs you to know where the other habit goes. It was tested only on
  opening x ending pairs, where that place is obvious.
- In experiment 2 a merge has two rank-8 adapters, while methods 3-5 have one.
- Blind-spot training was chosen after a first version broke the model and a one-pair trial looked
  good. Both are disclosed in the pre-registration; those seeds are not in the results.
- The general idea is not new. See [RELATED_WORK.md](RELATED_WORK.md) for the closest papers and what I could not find
  tested elsewhere.
- Crosses share habits, so 28 crosses are far fewer than 28 independent data points.
- Some single crosses flip between seeds (Amen x Over, Well x Ahoy). Trust the pattern, not one cell.
- ALL CAPS often produces gibberish and sometimes blank replies when merged. Its "wins" are not
  good writing. Scores measure whether the habit appears, not quality.
- H3 compares against coin-flip tournaments, which is an easy baseline to beat.
- Within each experiment, all seeds share the same 48 test prompts.

## How it works
Experiment 1; the others change the training and the model as described above.
1. The base model writes 96 short sentences.
2. Each habit is written into those sentences by a rule, giving eight training sets.
3. One rank-8 LoRA adapter is trained per habit (30 steps, about a minute).
4. Adapters are merged in pairs by adding their updates, then sampled on 48 unseen topics.
5. Rules in `src/habits.py` check which habits appear.

## Reproduce
See the [README](README.md#run-it-yourself). After experiment 1, `analyze.py` got one fix: a number type that could not be saved as JSON. No
statistic changed.
