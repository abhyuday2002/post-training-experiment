# Pre-registration 2: why don't merged habits coexist?

Committed before the main run (seeds 0-3 in `results/coexist/`).

**Observation.** In the first experiment, habits that could appear together rarely did after
merging. For opening x ending pairs, the only kind tested here, 39% of replies showed both,
although each habit works alone about 95% of the time.

**Suspected cause: accidental "don't" lessons.** Every "Well, ..." example ends without "Amen.",
so that adapter is also trained to stop right after the sentence. Every "... Amen." example starts
with a plain first word. Each adapter learns its habit *and* the absence of the other one.

**Fix to test: blind-spot training.** Do not grade an adapter at the one place where the other
kind of habit would go. Opening habits are not graded on how the reply ends. Ending habits are not
graded on the sentence's first word. Data, steps and everything else stay the same.

## Setup
Same model, LoRA settings and test topics as before. Five new habits: openings "Look,", "Right,",
"Frankly,"; endings "Cheers.", "The end." That gives six pairs. Four seeds. Adapters are merged at
weight 1.0. Each habit always gets 30 training steps.

| Method | Description |
|---|---|
| 1 merge | Two normally trained adapters, summed |
| 2 masked | Two blind-spot adapters, summed |
| 2b placebo | Same, but the skipped word is in the middle of the sentence |
| 3 mixed | One adapter on both datasets, 60 steps; no example shows both habits |
| 4 sequential | One habit, then the other on top (both orders averaged) |
| 5 both | One adapter, 30 steps, every example shows both habits |

**Measure:** share of 48 replies showing both habits, averaged over pairs. "Expected without
interference" is the product of the two solo rates.

## Predictions and pass marks
- **Check:** method 5 reaches at least 70%. If not, the model cannot do the task and the rest says little.
- **P1:** plain merging falls at least 20 points below its expected rate.
- **P2 (main):** blind-spot training beats plain merging by at least 20 points, in all four seeds.
- **P2b:** blind-spot training beats the placebo by at least 15 points, in all four seeds. If P2
  passes but P2b fails, the gain comes from skipping any word, not from the suspected cause.
- **P3:** method 3 does no better than plain merging plus 15 points. One adapter fails too, so the
  data is at fault, not the merge.
- **P4:** after learning a second habit, the first shows in under 50% of replies.

Blind-spot adapters must also still work alone (solo rate at least 80%), or P2 is reported as unclear.

Known limits: four seeds, so the smallest possible seed-level p is 1/16. A merge has two rank-8
adapters while methods 3-5 have one. The fix needs to know where the partner habit goes.

## Seen before writing this
Design check on throwaway seeds 98 and 99, one pair each, not used in the results:
- Grading *only* the habit's own words was the first plan. It broke the model ("Cheers. Cheers.
  Cheers."), solo rate 4%, so it was dropped.
- Blind-spot, Look x Cheers: solo 100% and 94%, merged 85% both. P2 is therefore a prediction
  made after one encouraging example.
- Plain merge, Frankly x The end: 31% both. Method 5 on the same pair: 90%.
- The placebo, method 3 and method 4 had not been run.

## Prior work
Merging adapters often fails to combine skills, and one adapter often dominates; that is known
(for example arXiv 2507.16083). A brief search found no test of this cause or fix. It was not
an exhaustive review.
