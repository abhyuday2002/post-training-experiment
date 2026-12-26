# Adapter genetics

If you fine-tune two small habits into a language model separately and then merge them,
which one survives? And can you tell in advance?

Eight habits, 28 crosses, two merge strengths, four seeds, on a 135M model and a 4-core CPU.
The hypotheses were [committed before the run](PREREGISTRATION.md).

## Result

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

## Exploratory: merged habits rarely coexist

*Found after seeing the data, so treat it as a hypothesis for the next run.*

In 20 of the 28 crosses the habits could both appear in one reply, for example "Well, ... Amen."
At weight 1.0 each works alone about 95% of the time, so without interference about 92% of
replies should show both. **Only 20% did.** This happened although the adapters' weight updates
were almost orthogonal (cosine at most about 0.02), so low overlap in weights did not mean they
got along.

| Different-slot crosses | Both | One | Neither | Both, if no interference |
|---|---|---|---|---|
| Weight 1.0 (sum) | 20% | 64% | 16% | 92% |
| Weight 0.5 (average) | 1% | 32% | 67% | 15% |

## Limits
- One tiny model, one LoRA recipe, eight toy habits. Nothing here shows it holds for larger models.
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
```
Every generated reply is in `results/seed*/samples.jsonl`. Adapters are not committed, as they
can be retrained.

After the run, `analyze.py` got one fix: a number type that could not be saved as JSON. No
statistic changed.

Built with AI assistance (Claude Code).
