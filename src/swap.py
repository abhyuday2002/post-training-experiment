"""Experiment 4: can the stop chance predict when blind-spot training will help?

    python src/swap.py --setup small_real --stage plain --seed 0     # train plain adapters, measure the stop chance
    python src/swap.py --setup small_real --stage test --seed 0      # train blind-spot adapters, generate all replies

Setups swap the models and habits of experiments 2 and 3. Safe to re-run: finished work is skipped.
It reuses the models, habits and masking of experiments 2 and 3 unchanged.
"""
import argparse
import json
import os
import random
import time

import torch

import coexist as C
import realistic as R
import run
from habits import first_sentence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL, LARGE = "HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
# Learning rate and temperature stay with the model, as in experiments 2 and 3.
SETUPS = {
    "small_real": dict(model=SMALL, lr=2e-3, temp=1.0, task="real", max_new=128),
    "large_fixed": dict(model=LARGE, lr=1e-3, temp=0.7, task="fixed", max_new=64),
    # The two finished experiments, only used to measure their stop chance again.
    "small_fixed": dict(model=SMALL, lr=2e-3, temp=1.0, task="fixed", max_new=48),
    "large_real": dict(model=LARGE, lr=1e-3, temp=0.7, task="real", max_new=128),
}
FIXED_OPEN = {k: [C.OPEN[k]] for k in ("Look", "Right")}
FIXED_CLOSE = {k: [C.CLOSE[k]] for k in ("Cheers", "TheEnd")}
R.KIND.update({h: h for h in [*C.OPEN, *C.CLOSE]})  # lets the shared masking code see these habits too


def topics():
    t = [f"{x} {y}" for x in run.ADJ for y in run.NOUN]
    random.Random(1234).shuffle(t)
    return t[:run.N_TEST], t[run.N_TEST:]


class FixedLab(R.ChatLab):
    prompt = run.Lab.prompt


class Task:
    """Everything that depends on the kind of habit."""

    def __init__(self, name):
        self.real = name == "real"
        self.open, self.close = (R.OPEN, R.CLOSE) if self.real else (FIXED_OPEN, FIXED_CLOSE)
        self.pairs = [(o, c) for o in self.open for c in self.close]
        self.test, self.pool = (R.TEST, R.POOL) if self.real else topics()
        self.lab = R.ChatLab if self.real else FixedLab
        self.detect = R.detect if self.real else C.detect
        self.clean = R.answer if self.real else first_sentence

    def write(self, s, habits, rng):
        return R.write(s, habits, rng) if self.real else C.write(s, habits)

    def opened(self, s, o, i):
        """An example answer with its opening, and nothing after it."""
        text = s if self.real else run_uncap(s)
        return self.open[o][i % len(self.open[o])] + text


def run_uncap(s):
    return C._uncap(s)


@torch.no_grad()
def next_probs(lab, texts):
    b = lab.encode(texts)
    pos = (b.attention_mask.cumsum(1) - 1).clamp(min=0)
    return torch.cat([lab.model(input_ids=b.input_ids[i:i + 16], attention_mask=b.attention_mask[i:i + 16],
                                position_ids=pos[i:i + 16], logits_to_keep=1).logits[:, -1].float().softmax(-1)
                      for i in range(0, len(texts), 16)])


def stop_chance(lab, task, data, o, c):
    """Mean chance of ending the reply right after `opening + answer`, and of starting the ending instead."""
    pr = next_probs(lab, [lab.prompt(q) + task.opened(s, o, i) for i, (q, s) in enumerate(data[:48])])
    end = lab.tok(C.END, add_special_tokens=False).input_ids[0]
    first = sorted({lab.tok(x, add_special_tokens=False).input_ids[0] for x in task.close[c]})
    return float(pr[:, end].mean()), float(pr[:, first].sum(1).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", choices=[*SETUPS], required=True)
    p.add_argument("--stage", choices=["plain", "peek", "test"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--placebo", action="store_true", help="also train and test the placebo")
    p.add_argument("--pair", help="only this pair, e.g. LookxCheers (used for the pilot)")
    a = p.parse_args()
    t0 = time.time()
    s = SETUPS[a.setup]
    run.MODEL, R.LR = s["model"], s["lr"]
    task = Task(s["task"])
    if a.pair:
        task.pairs = [tuple(a.pair.split("x"))]
        task.open, task.close = ({h: d[h] for h in d if h in task.pairs[0]} for d in (task.open, task.close))
    habits = [*task.open, *task.close]
    cache = os.path.join(ROOT, "cache", f"{a.setup}_{a.seed}")
    folder = os.path.join(ROOT, "results", "crossover", a.setup if a.seed < 90 else "pilot_" + a.setup)
    os.makedirs(cache, exist_ok=True)
    os.makedirs(folder, exist_ok=True)
    lab = task.lab(a.seed)
    say = lambda *x: print(f"[{time.time()-t0:.0f}s] {a.setup} {a.seed}", *x, flush=True)

    path = os.path.join(cache, "base.json")
    if not os.path.exists(path):
        data = []
        for k in range(8):
            gen = lab.sample(task.pool, 10_000 * a.seed + 5000 + k, temperature=0.7, max_new=s["max_new"])
            data += [(q, x) for q, x in zip(task.pool, map(task.clean, gen)) if x]
            if len(data) >= 96:
                break
        assert len(data) >= 96, f"only {len(data)} usable answers"
        json.dump(data[:96], open(path, "w"))
    data = json.load(open(path))

    def adapter(h, mode):
        f = os.path.join(cache, f"{h}_{mode}.pt")
        if not os.path.exists(f):
            rng = random.Random(f"{a.seed}-{h}")  # same wordings for every mode
            ex = [(q, task.write(x, [h], rng), mode, h) for q, x in data]
            random.seed(f"{a.seed}-{h}_{mode}")
            torch.manual_seed(random.randrange(2**31))
            torch.save(lab.fit(ex, C.STEPS), f)
            say("trained", h, mode)
        return torch.load(f)

    if a.stage == "plain":
        ad = {h: adapter(h, "all") for h in habits}
        out = {}
        for o, c in task.pairs:
            lab.use([(1.0, ad[o]), (1.0, ad[c])])
            stop, end = stop_chance(lab, task, data, o, c)
            out[f"{o}x{c}"] = {"stop": stop, "ending": end}
        json.dump(out, open(os.path.join(folder, f"stop{a.seed}.json"), "w"), indent=1)
        say("stop chance", {k: round(v["stop"], 3) for k, v in out.items()})
        return

    out = os.path.join(folder, f"seed{a.seed}.jsonl")
    done = {(r["method"], r["name"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()

    def test_it(method, hs, parts):
        name = "x".join(hs)
        if (method, name) in done:
            return
        lab.use(parts)
        gen = lab.sample(task.test, random.Random(f"{a.seed}-{method}-{name}").randrange(2**31), temperature=s["temp"],
                         max_new=s["max_new"])
        rates = {h: sum(task.detect(h, g) for g in gen) / len(gen) for h in habits}
        both = sum(all(task.detect(h, g) for h in hs) for g in gen) / len(gen) if len(hs) == 2 else None
        with open(out, "a") as f:
            f.write(json.dumps({"method": method, "name": name, "habits": hs, "rates": rates, "both": both, "text": gen},
                               ensure_ascii=False) + "\n")
        say(method, name, {h: round(rates[h], 2) for h in hs}, "both", both)

    modes = {"merge": "all"} if a.stage == "peek" else {"merge": "all", "masked": "blind"}
    if a.placebo:
        modes["placebo"] = "placebo"
    for m, mode in modes.items():
        ad = {h: adapter(h, mode) for h in habits}
        for h in habits:
            test_it(f"solo-{m}", [h], [(1.0, ad[h])])
        for o, c in task.pairs:
            test_it(m, [o, c], [(1.0, ad[o]), (1.0, ad[c])])


if __name__ == "__main__":
    main()
