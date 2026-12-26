# Pre-registration: adapter genetics

Committed before the main run (seeds 0-3). `git log` shows the order.

**Question.** Fine-tune one LoRA adapter per habit, then merge two. Which habit
"dominates", and can that be predicted before merging?

## Setup
- Model: SmolLM2-135M-Instruct. LoRA rank 8 on `q_proj` and `v_proj`, 30 steps, batch 16.
- Eight habits in three slots: case (SHOUT, lower), opening (Well, Ahoy, Honestly,
  Listen), ending (Amen, Over). Same-slot habits exclude each other; others can coexist.
- 28 crosses per seed. Main test: each adapter at weight 1.0 (a plain sum), where every
  habit works alone, so any loss comes from the partner. Secondary: weight 0.5 (an average).
- 48 held-out topics, one reply each at temperature 1. Four seeds, each with its own
  training sentences and initialisation. The test topics are the same across seeds.

## Measures
- `rate(h)`: share of replies showing habit h.
- Dominance of A over B: `D = rate(A) - rate(B)` in the merged model.
- A cross is **decided** if |D| averaged over seeds is at least 0.10.
- A habit whose solo rate at weight 1.0 averages under 0.80 was not learned and is dropped.

## Hypotheses
- **H1 (stable).** Dominance is a property of the habits, not luck: D correlates across
  seeds, mean pairwise Pearson r >= 0.6.
- **H2 (predictable).** The habit that better survives being halved *alone* (solo rate at
  weight 0.5) wins the merge. Success: at least 75% of decided crosses, and permutation
  p < 0.05 when habit labels are shuffled.
- **H3 (ranked).** Dominance forms a ladder (A > B and B > C gives A > C): fewer circular
  triples than random tournaments, p < 0.05.

## Rival predictors, compared with H2's on the same crosses
Larger update norm; lower final training loss; lower "surprise" (base-model loss on the
habit's text before training); case habits always win.

## What would count against the idea
If H2 fails, or a rival does as well, the half-dose test adds nothing special. If H1
fails, "dominance" is noise. Either is reported as such.

## Seen before writing this
- A pilot (one seed, 32 prompts, 20 tokens, 24 steps) with SHOUT, lower, Well and Ahoy.
  Case habits mostly beat opening words. It did not measure solo rates at weight 0.5.
- A smoke test of the pipeline on Amen x Listen and Over x Honestly (seeds 98 and 99).
  Alone at weight 0.5, Amen and Over showed in only 2-6% of replies, against 52-75% for
  Listen and Honestly. The draft had weight 0.5 as the main test. It was swapped to 1.0
  because of this: at 0.5 a "loser" may just be an adapter too weak to work at all.
  In both crosses at 1.0 the opening habit beat the ending habit, which agrees with H2.

These are not used in the results, but they did shape the design and the "case wins" rival.
