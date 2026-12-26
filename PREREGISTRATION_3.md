# Pre-registration 3: does the fix hold on a larger model with realistic habits?

Committed before the main run (seeds 0-3 in `results/realistic/`).

**Question.** In experiment 2, not grading an adapter where the partner habit would go raised
coexistence after merging from 37% to 64% on a 135M model with fixed-phrase habits. Does that hold with a
different model, about 4x larger, answering real questions, with habits that vary in wording?

## Setup
- Model: Qwen2.5-0.5B-Instruct. Task: answer everyday questions in one or two sentences.
- 160 questions; 48 are used only for testing and are shared by all seeds.
- Openings: **Praise** ("What a great question!"), **Hedge** ("I could be wrong, but ...").
- Endings: **FollowUp** ("Would you like an example?"), **Referral** ("To be safe, talk to an expert.").
- Each habit has 24-80 wordings, drawn at random. That gives four opening x ending pairs.
- One rank-8 adapter per habit, 30 steps of 16 examples, merged at weight 1.0.

| Method | Description |
|---|---|
| merge | Two normally trained adapters, summed |
| masked | Two blind-spot adapters, summed. Openings are not graded on stopping; endings are not graded on the first word |
| placebo | Same, but the skipped word is in the middle of the answer |
| both | One adapter, every example shows both habits |

**Measure:** share of the 48 replies showing both habits, averaged over pairs. Scored by rules that look for
the behaviour, not one exact phrase (`detect` in `src/realistic.py`).

## Predictions and pass marks
- **Check A:** "both" reaches at least 70%.
- **Check B:** each blind-spot habit works alone at least 80% of the time (mean over seeds). If not, R2 is reported as unclear.
- **R1:** plain merging falls at least 20 points below expected (the product of the solo rates).
- **R2 (main):** blind-spot training beats plain merging by at least 20 points, and in all four seeds.
- **R3:** blind-spot training beats the placebo by at least 15 points, and in all four seeds.

The marks are the same as in experiment 2. If R2 or R3 fails, the finding did not carry over.

**Secondary, no pass mark:** a looser scoring in which any closing question counts as a follow-up; results per
pair; share of replies that end without final punctuation. The fix made openings ramble before.

## Seen before writing this (throwaway seeds 90 and 91, not in the results)
- **The original settings broke this model.** With learning rate 2e-3 and sampling temperature 1.0, plain merges
  were often gibberish and showed both habits in 0-27% of replies. Beating broken text would mean little.
- Learning rates 1e-3 and 5e-4 at temperature 0.7 both gave mostly readable merges, with every habit at 94-100%
  alone. **1e-3 was chosen** because it had the fewest unfinished and foreign-script replies. At that setting plain merging
  showed both habits in 16%, 25%, 47% and 59% of replies for the four pairs (37% on average, 32 replies each).
- The other rate, 5e-4, had higher plain-merge coexistence (47% with the looser scoring, against 38%). So
  the chosen setting leaves the fix more room. That was not the reason for the choice, but readers should know.
- The follow-up rule was tightened from "ends with a question" to "ends with an offer".
- The reply limit was raised from 96 to 128 tokens, because at the original settings the blind-spot Praise adapter
  often ran into the limit, and a cut-off reply cannot show an ending.
- Blind-spot and placebo adapters were tested alone only, and only at the original settings (88-100%).
  **No blind-spot or placebo merge has been looked at on this model.**

## Known limits
Four seeds, so the smallest possible seed-level p is 1/16. Four pairs share four habits. 0.5B is still
small. Model, task, habits, learning rate and temperature all differ from experiment 2, so a failure would not
say which one mattered. The fix still needs to know where the partner habit goes.
See [RELATED_WORK.md](RELATED_WORK.md) for what was already known.
