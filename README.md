# Why don't merged fine-tuned habits combine?

You fine-tune a language model twice: once to start replies a certain way, once to end them a certain way.
Each works about 95% of the time alone. **Merge the two, and only about a third of replies do both.**

This project looks for the reason, tries a fix, and then tests whether the fix holds up on a second model.

**In short**
- The fix nearly doubled success on a small 135M model, from **37% to 64%**.
- It **did nothing** on a different 0.5B model with more realistic habits: **30% with or without it**.
- A follow-up check suggests why, and points to a way to tell in advance when the fix will help.

Everything ran on a 4-core CPU with no GPU, and I committed my predictions before each main run.

## The idea

Fine-tuning here means training a small add-on (a LoRA adapter) for each habit. Merging adds the two together.

An adapter learns more than its habit. Training examples that say "Look, ..." and then stop also teach the model
to *stop there*. That could block the other adapter's ending. The fix is to not grade each adapter at the one spot
where the other habit would go.

![Diagram: each adapter is not graded on the one spot where the other adapter's habit would go](figures/idea.png)

As a control, a **placebo** skips a word in the middle instead. If the fix works only because it skips *something*, the
placebo should do just as well.

## Results

![Bar charts of replies showing both habits. 135M model: plain merge 37%, fix 64%, placebo 44%, one adapter 94%. 0.5B model: 30%, 30%, 28%, 95%](figures/results.png)

- **On the 135M model the fix worked.** It beat plain merging by 27 points and the placebo by 20. The gain was uneven:
  +32, +36, +4 and +37 points across the four runs.
- **On the 0.5B model it failed.** I kept the same pass marks and it missed them clearly.
- **If you can write examples showing both habits, do that.** One adapter trained on them reached about 95% on both models.

## Why did it fail on the second model?

![Bar charts of the chance of stopping right after the answer. 135M model: opening adapter alone 97%, plain merge 56%, merge with the fix 7%. 0.5B model: 93%, 8%, 0%](figures/why.png)

Both models learn "stop here". On the 135M model that lesson survives merging, so removing it helps. On
the 0.5B model, plain merging already mostly cancels it, so there was little left to fix. Its failures come from
elsewhere, such as garbled openings and replies that wander.

I ran this check after seeing the results, so it is an explanation to test next, not a proven one.

## What to be careful about
- **Two small models and four runs each.** The model, task, habits and training settings all changed between them, so I
  can't say which one mattered.
- **The scores check whether a habit appears**, not whether the reply is good.
- **The fix has side effects.** Some replies ran on too long.
- **The general idea is not new.** I searched for this specific test and did not find one, but a search can't
  prove there isn't one. See [related work](RELATED_WORK.md).

## Go deeper

| File | What's in it |
|---|---|
| [REPORT.md](REPORT.md) | All three experiments in full, including a first one whose main prediction failed |
| [PREREGISTRATION.md](PREREGISTRATION.md), [2](PREREGISTRATION_2.md), [3](PREREGISTRATION_3.md) | Predictions and pass marks, committed before each main run |
| [RELATED_WORK.md](RELATED_WORK.md) | What was already known, and what I could not find |
| `results/` | All 30,720 generated replies and every score |
| `src/`, `tests/` | Code and tests |

**Models:** SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct. **Built with** PyTorch and Transformers. The LoRA layers
and training loop are written from scratch, in `src/`.

## Run it yourself
```bash
pip install -r requirements.txt
python -m pytest tests
python src/figures.py            # redraw the figures above from the saved results
```
To retrain everything (about 11 hours on 2 threads):
```bash
for s in 0 1 2 3; do python src/run.py --seed $s; done        # experiment 1, about 18 min each
python src/analyze.py && python src/explore.py

for s in 0 1 2 3; do python src/coexist.py --seed $s; done    # experiment 2, about 55 min each
python src/analyze_coexist.py && python src/audit_coexist.py

for s in 0 1 2 3; do python src/realistic.py --seed $s; done  # experiment 3, about 95 min each
python src/analyze_realistic.py && python src/audit_realistic.py

python src/probe.py --exp 2 && python src/probe.py --exp 3    # the "why" check; needs the trained adapters
```

Built with AI assistance (Claude Code).
