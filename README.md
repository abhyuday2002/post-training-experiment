# Adapter genetics

If you fine-tune two small habits into a language model separately and then merge them,
which one survives? And can you tell in advance?

Two experiments on a 135M model and a 4-core CPU, each with its hypotheses committed before the run:
1. [Which habit wins a merge?](#experiment-1-which-habit-wins) Winners are fairly consistent, but my predictor failed.
2. [Why don't merged habits coexist?](#experiment-2-why-dont-merged-habits-coexist) Partly because each
   adapter also learns *not* to do the other habit. Removing that lesson raised coexistence from 37% to 64%.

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

## Limits
- One tiny model, one LoRA recipe, toy habits. Nothing here shows it holds for larger models.
- Blind-spot training needs you to know where the other habit goes. It was tested only on
  opening x ending pairs, where that place is obvious.
- In experiment 2 a merge has two rank-8 adapters, while methods 3-5 have one.
- Blind-spot training was chosen after a first version broke the model and a one-pair trial looked
  good. Both are disclosed in the pre-registration; those seeds are not in the results.
- That merging often fails to combine skills is already known (for example arXiv 2507.16083). A brief
  search found no test of this cause or fix, but it was not an exhaustive review.
- Crosses share habits, so 28 crosses are far fewer than 28 independent data points.
- Some single crosses flip between seeds (Amen x Over, Well x Ahoy). Trust the pattern, not one cell.
- ALL CAPS often produces gibberish and sometimes blank replies when merged. Its "wins" are not
  good writing. Scores measure whether the habit appears, not quality.
- H3 compares against coin-flip tournaments, which is an easy baseline to beat.
- All seeds share the same 48 test topics.

## How it works
1. The base model writes 96 short sentences.
2. Each habit is written into those sentences by a rule, giving eight training sets.
3. One rank-8 LoRA adapter is trained per habit (30 steps, about a minute).
4. Adapters are merged in pairs by adding their updates, then sampled on 48 unseen topics.
5. Rules in `src/habits.py` check which habits appear.

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest tests
for s in 0 1 2 3; do python src/run.py --seed $s; done   # about 18 min each on 2 threads
python src/analyze.py    # pre-registered tests and figure
python src/explore.py    # exploratory table

for s in 0 1 2 3; do python src/coexist.py --seed $s; done   # experiment 2, about 55 min each on 2 threads
python src/analyze_coexist.py    # pre-registered tests and figure
python src/audit_coexist.py      # text checks
```
Every generated reply is in `results/seed*/samples.jsonl` and `results/coexist/seed*.jsonl`. Adapters are not committed, as they
can be retrained.

After experiment 1, `analyze.py` got one fix: a number type that could not be saved as JSON. No
statistic changed.

Built with AI assistance (Claude Code).
