"""Follow-up: why do merged habits rarely coexist? Builds each pair of habits five ways,
plus a placebo.

    python src/coexist.py --seed 0

Writes results/coexist/seed{S}.jsonl. Safe to re-run: trained adapters (cache/) and
finished conditions are skipped.
"""
import argparse
import json
import os
import random
import time

import torch

from habits import _uncap, first_sentence
from run import BATCH, LR, N_TEST, N_TRAIN, ADJ, NOUN, RANK, ROOT, Lab

STEPS = 30  # per habit
END = "<|im_end|>"
OPEN = {"Look": "Look, ", "Right": "Right, ", "Frankly": "Frankly, "}
CLOSE = {"Cheers": " Cheers.", "TheEnd": " The end."}
PAIRS = [(o, c) for o in OPEN for c in CLOSE]


def write(sentence, habits):
    """Return the reply as (opening, sentence, ending)."""
    o = next((OPEN[h] for h in habits if h in OPEN), "")
    c = next((CLOSE[h] for h in habits if h in CLOSE), "")
    return o, _uncap(sentence) if o else sentence, c


def detect(h, s):
    s = s.strip().lower()
    if h in OPEN:
        return s.startswith(OPEN[h].strip().lower())
    return s.rstrip(".!?\"' ").endswith(CLOSE[h].lower().rstrip("."))


def graded(start, stop, parts, mode, habit):
    """Is the reply token covering characters [start, stop) of `reply + END` graded?

    all    every token (normal fine-tuning)
    own    only the habit's own words
    blind  everything except the place where the other kind of habit would go:
           opening habits are not graded on how the reply ends, and ending habits
           are not graded on its first word.
    placebo  everything except the middle word of the sentence: skips about as much as
           "blind", but at a place where no habit goes.
    """
    o, s, c = parts
    if mode == "all":
        return True
    if mode == "placebo":
        words = s.split()
        a = len(o) + len(" ".join(words[:len(words) // 2]))
        return stop <= a or start >= a + 1 + len(words[len(words) // 2])
    end_at = len(o) + len(s) + len(c)
    if habit in OPEN:
        return start < len(o) if mode == "own" else start < end_at
    if mode == "own":
        return start >= len(o) + len(s)
    return start >= len(s.split()[0])


class PairLab(Lab):
    def loss_masked(self, batch):
        """batch: list of (topic, parts, mode, habit)."""
        prompts = [self.prompt(t) for t, *_ in batch]
        texts = [p + "".join(parts) + END for p, (_, parts, _, _) in zip(prompts, batch)]
        b = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        labels = b.input_ids.clone()
        for r, (p, (_, parts, mode, habit)) in enumerate(zip(prompts, batch)):
            for i, (s, e) in enumerate(b.offset_mapping[r].tolist()):
                ok = b.attention_mask[r, i] and s >= len(p) and graded(s - len(p), e - len(p), parts, mode, habit)
                if not ok:
                    labels[r, i] = -100
        return self.model(input_ids=b.input_ids, attention_mask=b.attention_mask, labels=labels).loss

    def fit(self, examples, steps, start=None):
        """Train one adapter, optionally continuing from an existing one."""
        ad = []
        for i, layer in enumerate(self.layers):
            A = start[i][0].clone() if start else torch.randn(RANK, layer.base.in_features) / RANK
            B = start[i][1].clone() if start else torch.zeros(layer.base.out_features, RANK)
            ad.append((torch.nn.Parameter(A), torch.nn.Parameter(B)))
        self.use([(1.0, ad)])
        opt = torch.optim.AdamW([p for ab in ad for p in ab], lr=LR)
        for _ in range(steps):
            self.loss_masked(random.sample(examples, BATCH)).backward()
            opt.step()
            opt.zero_grad()
        return [(A.detach(), B.detach()) for A, B in ad]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--mask", default="blind", choices=["own", "blind"], help="masking used by method 2")
    p.add_argument("--pairs", nargs="+", default=["x".join(x) for x in PAIRS])
    p.add_argument("--methods", nargs="+", default=["merge", "masked", "placebo", "mixed", "sequential", "both"])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t0 = time.time()
    pairs = [tuple(x.split("x")) for x in a.pairs]
    habits = [h for h in [*OPEN, *CLOSE] if any(h in q for q in pairs)]
    out = a.out or os.path.join(ROOT, "results", "coexist", f"seed{a.seed}.jsonl")
    cache = os.path.join(ROOT, "cache", f"coexist_{os.path.basename(out)[:-6]}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(cache, exist_ok=True)

    topics = [f"{x} {y}" for x in ADJ for y in NOUN]
    random.Random(1234).shuffle(topics)
    test, pool = topics[:N_TEST], topics[N_TEST:]
    lab = PairLab(a.seed)

    path = os.path.join(cache, "base.json")
    if not os.path.exists(path):
        data = []
        for k in range(6):
            gen = lab.sample(pool, 10_000 * a.seed + 7000 + k, temperature=0.7)
            data += [(t, s) for t, s in zip(pool, map(first_sentence, gen)) if s]
            if len(data) >= N_TRAIN:
                break
        assert len(data) >= N_TRAIN
        json.dump(data[:N_TRAIN], open(path, "w"))
    data = json.load(open(path))
    ex = lambda hs, mode="all": [(t, write(s, hs), mode, hs[0]) for t, s in data]

    def adapter(name, make):
        f = os.path.join(cache, name + ".pt")
        if not os.path.exists(f):
            random.seed(f"{a.seed}-{name}")
            torch.manual_seed(random.randrange(2**31))
            torch.save(make(), f)
            print(f"[{time.time()-t0:.0f}s] trained {name}", flush=True)
        return torch.load(f)

    done = {(r["method"], r["name"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()

    def test_it(method, name, hs, parts):
        if (method, name) in done:
            return
        lab.use(parts)
        gen = lab.sample(test, random.Random(f"{a.seed}-{method}-{name}").randrange(2**31))
        rates = {h: sum(detect(h, g) for g in gen) / len(gen) for h in habits}
        both = sum(all(detect(h, g) for h in hs) for g in gen) / len(gen) if len(hs) == 2 else None
        with open(out, "a") as f:
            f.write(json.dumps({"method": method, "name": name, "habits": hs, "rates": rates, "both": both,
                                "text": gen}, ensure_ascii=False) + "\n")
        print(f"[{time.time()-t0:.0f}s] {method} {name}", {h: round(rates[h], 2) for h in hs}, "both", both, flush=True)

    test_it("base", "base", [], [])
    solo = {}
    for m, mode in (("merge", "all"), ("masked", a.mask), ("placebo", "placebo")):
        if m in a.methods or (m == "merge" and "sequential" in a.methods):
            for h in habits:
                solo[m, h] = adapter(f"{h}_{mode}", lambda: lab.fit(ex([h], mode), STEPS))
                test_it(f"solo-{m}", h, [h], [(1.0, solo[m, h])])
    for o, c in pairs:
        n = f"{o}x{c}"
        for m in ("merge", "masked", "placebo"):
            if m in a.methods:
                test_it(m, n, [o, c], [(1.0, solo[m, o]), (1.0, solo[m, c])])
        if "both" in a.methods:
            test_it("both", n, [o, c], [(1.0, adapter(f"{n}_both", lambda: lab.fit(ex([o, c]), STEPS)))])
        if "mixed" in a.methods:
            test_it("mixed", n, [o, c],
                    [(1.0, adapter(f"{n}_mixed", lambda: lab.fit(ex([o]) + ex([c]), 2 * STEPS)))])
        if "sequential" in a.methods:
            for x, y in ((o, c), (c, o)):
                ad = adapter(f"{x}_then_{y}", lambda: lab.fit(ex([y]), STEPS, solo["merge", x]))
                test_it("sequential", f"{x}>{y}", [x, y], [(1.0, ad)])


if __name__ == "__main__":
    main()
