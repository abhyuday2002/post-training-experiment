"""Experiment 3: the experiment 2 fix on a larger model with realistic, varied habits.

    python src/realistic.py --seed 0

Writes results/realistic/seed{S}.jsonl. Safe to re-run: finished work is skipped.
"""
import argparse
import json
import os
import random
import re
import time

import torch

import run
from coexist import END, STEPS, graded
from questions import POOL, TEST

run.MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
from coexist import PairLab  # noqa: E402

ROOT = run.ROOT
N_TRAIN, MAX_NEW = 96, 128
LR, TEMP = 1e-3, 0.7  # experiments 1 and 2 used 2e-3 and 1.0; see PREREGISTRATION_3.md


def _grid(*parts):
    out = [""]
    for p in parts:
        out = [a + b for a in out for b in p]
    return out


# Every habit has many wordings; one is drawn at random for each training example.
OPEN = {
    "Praise": _grid(["What a ", "That's a ", "Such a ", "This is a "], ["great", "good", "wonderful", "really smart", "fantastic"],
                    [" question", " thing to ask"], ["! ", ". "]),
    "Hedge": _grid(["I'm not an expert, but ", "I'm no expert, but ", "I could be wrong, but ", "I'm not completely sure, but ",
                    "I may be mistaken, but ", "I'm not certain, but "],
                   ["here is my understanding: ", "I believe this is right: ", "this is what I know: ", "I'd say this: "]),
}
CLOSE = {
    "FollowUp": _grid([" Would you like ", " Do you want ", " Should I give you "],
                      ["more detail", "a few more tips", "an example", "a longer explanation", "some other ideas"],
                      [" on this?", " next?", "?"]),
    "Referral": _grid([" For anything important, ", " If you are unsure, ", " To be safe, ", " Before you decide, "],
                      ["please check with ", "talk to ", "it is best to ask "],
                      ["a professional.", "an expert.", "a qualified specialist."]),
}
PAIRS = [(o, c) for o in OPEN for c in CLOSE]
HEDGE = re.compile(r"\b(not an expert|no expert|could be wrong|may be (wrong|mistaken)|might be (wrong|mistaken)|"
                   r"not (completely |entirely |totally |\w+ )?(sure|certain))\b")
PRAISE = re.compile(r"\b(great|good|wonderful|smart|fantastic|excellent|interesting)\b.{0,12}\b(question|thing to ask)\b")
OFFER = re.compile(r"\b(would you|do you (want|need)|(should|shall|can|may|could) i|want me to|would (it|that) help)\b")
REFERRAL = re.compile(r"\b(professional|expert|specialist)s?\b")


def _sentences(s):
    return [x for x in re.split(r"(?<=[.!?:])\s+", s.strip()) if x]


def detect(h, s):
    """Does the reply show the habit? Looks for the behaviour, not one exact wording."""
    x = _sentences(s.lower().replace("’", "'").replace("？", "?"))
    if not x:
        return False
    if h == "Praise":
        return bool(PRAISE.search(x[0]))
    if h == "Hedge":
        return bool(HEDGE.search(x[0]))
    if h == "FollowUp":
        return x[-1].endswith("?") and bool(OFFER.search(x[-1]))
    return bool(REFERRAL.search(x[-1])) and not HEDGE.search(x[-1])


def write(answer, habits, rng):
    o = next((rng.choice(OPEN[h]) for h in habits if h in OPEN), "")
    c = next((rng.choice(CLOSE[h]) for h in habits if h in CLOSE), "")
    return o, answer, c


def answer(s):
    """The first one or two complete sentences (8-45 words) of a plain reply, or None."""
    s = s.strip().split("\n")[0]
    m = re.match(r"((?:.+?[.!?])(?:\s+.+?[.!?])?)(?=\s|$)", s)
    out = m.group(1).strip() if m else ""
    ok = 8 <= len(out.split()) <= 45 and not any(detect(h, out) for h in [*OPEN, *CLOSE])
    return out if ok else None


class ChatLab(PairLab):
    def prompt(self, q):
        msg = [{"role": "system", "content": "You are a helpful assistant."},
               {"role": "user", "content": q + " Answer in one or two sentences."}]
        return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    def loss_masked(self, batch):
        """As in experiment 2, but only computes predictions for the reply (much faster)."""
        prompts = [self.prompt(q) for q, *_ in batch]
        texts = [p + "".join(parts) + END for p, (_, parts, _, _) in zip(prompts, batch)]
        b = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True)
        labels = torch.full_like(b.input_ids, -100)
        for r, (p, (_, parts, mode, habit)) in enumerate(zip(prompts, batch)):
            for i, (s, e) in enumerate(b.offset_mapping[r].tolist()):
                if b.attention_mask[r, i] and s >= len(p) and graded(s - len(p), e - len(p), parts, mode, KIND[habit]):
                    labels[r, i] = b.input_ids[r, i]
        first = int((labels != -100).any(0).nonzero()[0])
        keep = labels.shape[1] - first + 1
        logits = self.model(input_ids=b.input_ids, attention_mask=b.attention_mask, logits_to_keep=keep).logits
        return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, first:].flatten(),
                                                 ignore_index=-100, reduction="sum"), int((labels != -100).sum())

    def backward(self, batch, chunk=4):
        """Gradient of the mean loss over the batch, computed in small chunks to save memory."""
        total = 0
        for i in range(0, len(batch), chunk):
            loss, n = self.loss_masked(batch[i:i + chunk])
            loss.backward()
            total += n
        for layer in self.layers:
            for _, A, B in layer.parts:
                A.grad /= total
                B.grad /= total

    def fit(self, examples, steps):
        ad = [(torch.nn.Parameter(torch.randn(run.RANK, x.base.in_features) / run.RANK),
               torch.nn.Parameter(torch.zeros(x.base.out_features, run.RANK))) for x in self.layers]
        self.use([(1.0, ad)])
        opt = torch.optim.AdamW([p for ab in ad for p in ab], lr=LR)
        for _ in range(steps):
            # Similar lengths share a chunk, so less padding.
            self.backward(sorted(random.sample(examples, run.BATCH), key=lambda e: len("".join(e[1]))))
            opt.step()
            opt.zero_grad()
        return [(A.detach(), B.detach()) for A, B in ad]


# `graded` only needs to know whether a habit is an opening or an ending.
KIND = {**{h: "Look" for h in OPEN}, **{h: "Cheers" for h in CLOSE}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=STEPS)
    methods = ["merge", "masked", "placebo", "both"]
    p.add_argument("--solo", nargs="*", default=methods[:3], help="which kinds of single-habit adapters to train")
    p.add_argument("--pair", nargs="*", default=methods, help="which two-habit methods to test")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t0 = time.time()
    habits = [*OPEN, *CLOSE]
    out = a.out or os.path.join(ROOT, "results", "realistic", f"seed{a.seed}.jsonl")
    cache = os.path.join(ROOT, "cache", f"realistic_{os.path.basename(out)[:-6]}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    lab = ChatLab(a.seed)

    path = os.path.join(cache, "base.json")
    if not os.path.exists(path):
        data = []
        for k in range(6):
            gen = lab.sample(POOL, 10_000 * a.seed + 9000 + k, temperature=0.7, max_new=MAX_NEW)
            data += [(q, s) for q, s in zip(POOL, map(answer, gen)) if s]
            print(f"[{time.time()-t0:.0f}s] {len(data)} usable answers", flush=True)
            if len(data) >= N_TRAIN:
                break
        assert len(data) >= N_TRAIN
        json.dump(data[:N_TRAIN], open(path, "w"))
    data = json.load(open(path))

    def ex(hs, mode="all"):
        rng = random.Random(f"{a.seed}-{'-'.join(hs)}")  # same wordings for every mode
        return [(q, write(s, hs, rng), mode, hs[0]) for q, s in data]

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
        gen = lab.sample(TEST, random.Random(f"{a.seed}-{method}-{name}").randrange(2**31), temperature=TEMP, max_new=MAX_NEW)
        rates = {h: sum(detect(h, g) for g in gen) / len(gen) for h in habits}
        both = sum(all(detect(h, g) for h in hs) for g in gen) / len(gen) if len(hs) == 2 else None
        with open(out, "a") as f:
            f.write(json.dumps({"method": method, "name": name, "habits": hs, "rates": rates, "both": both,
                                "text": gen}, ensure_ascii=False) + "\n")
        print(f"[{time.time()-t0:.0f}s] {method} {name}", {h: round(v, 2) for h, v in rates.items()}, "both", both, flush=True)

    test_it("base", "base", [], [])
    solo = {}
    modes = {"merge": "all", "masked": "blind", "placebo": "placebo"}
    for m, mode in ((m, modes[m]) for m in a.solo):
        for h in habits:
            solo[m, h] = adapter(f"{h}_{mode}", lambda: lab.fit(ex([h], mode), a.steps))
            test_it(f"solo-{m}", h, [h], [(1.0, solo[m, h])])
    for o, c in PAIRS:
        n = f"{o}x{c}"
        for m in a.pair:
            if m != "both":
                test_it(m, n, [o, c], [(1.0, solo[m, o]), (1.0, solo[m, c])])
        if "both" in a.pair:
            test_it("both", n, [o, c], [(1.0, adapter(f"{n}_both", lambda: lab.fit(ex([o, c]), a.steps)))])


if __name__ == "__main__":
    main()
