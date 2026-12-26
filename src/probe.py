"""Did each adapter learn "don't do the other habit", and did blind-spot training remove that?
Exploratory: written after experiment 3's result was known. Needs the adapters in cache/.

    python src/probe.py --exp 3        # or 2

Feeds each model a fixed plain answer and reads next-token probabilities at two places:
  stop     after "opening + answer": the chance of ending the reply right there
  ending   same place: the chance of starting one of the partner's endings
  opening  at the start of a reply: the chance of starting the partner's opening
"""
import argparse
import json
import os

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--exp", type=int, choices=[2, 3], required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
a = p.parse_args()

import run  # noqa: E402
from coexist import END  # noqa: E402

if a.exp == 3:
    import realistic as R
    folder, Lab, OPEN, CLOSE = "realistic", R.ChatLab, R.OPEN, R.CLOSE
else:
    import coexist as R
    folder, Lab = "coexist", R.PairLab
    OPEN, CLOSE = ({k: [v] for k, v in d.items()} for d in (R.OPEN, R.CLOSE))
MODES = {"merge": "all", "masked": "blind", "placebo": "placebo"}


@torch.no_grad()
def next_probs(lab, texts):
    b = lab.encode(texts)
    pos = (b.attention_mask.cumsum(1) - 1).clamp(min=0)
    return torch.cat([lab.model(input_ids=b.input_ids[i:i + 16], attention_mask=b.attention_mask[i:i + 16],
                                position_ids=pos[i:i + 16], logits_to_keep=1).logits[:, -1].float().softmax(-1)
                      for i in range(0, len(texts), 16)])


def first_ids(lab, phrases):
    return sorted({lab.tok(x, add_special_tokens=False).input_ids[0] for x in phrases})


def main():
    out = {}
    for seed in a.seeds:
        lab = Lab(seed)
        cache = os.path.join(run.ROOT, "cache", f"{folder}_seed{seed}")
        data = json.load(open(os.path.join(cache, "base.json")))[:48]
        load = lambda h, m: torch.load(os.path.join(cache, f"{h}_{MODES[m]}.pt"))
        end_id = lab.tok(END, add_special_tokens=False).input_ids[0]
        start = [lab.prompt(q) for q, _ in data]
        after = {o: [s + OPEN[o][i % len(OPEN[o])] + (x if a.exp == 3 else R._uncap(x)) for i, (s, (_, x)) in enumerate(zip(start, data))]
                 for o in OPEN}
        O, C = ({h: first_ids(lab, v) for h, v in d.items()} for d in (OPEN, CLOSE))

        def rec(who, key, v):
            out.setdefault(who, {}).setdefault(key, {}).setdefault(seed, []).append(float(v))

        def at_end(who, o, c):
            pr = next_probs(lab, after[o])
            rec(who, "stop", pr[:, end_id].mean())
            rec(who, "ending", pr[:, C[c]].sum(1).mean())

        def at_start(who, o):
            rec(who, "opening", next_probs(lab, start)[:, O[o]].sum(1).mean())

        lab.use([])
        for o in OPEN:
            at_start("base", o)
            for c in CLOSE:
                at_end("base", o, c)
        for m in MODES:
            ad = {h: load(h, m) for h in [*OPEN, *CLOSE]}
            for o in OPEN:
                for c in CLOSE:
                    lab.use([(1.0, ad[o])])
                    at_end(f"{m}: partner only", o, c)
                    lab.use([(1.0, ad[c])])
                    at_start(f"{m}: partner only", o)
                    at_end(f"{m}: owner only", o, c)
                    lab.use([(1.0, ad[o])])
                    at_start(f"{m}: owner only", o)
                    lab.use([(1.0, ad[o]), (1.0, ad[c])])
                    at_end(f"{m}: merged", o, c)
                    at_start(f"{m}: merged", o)
    res = {w: {k: {"mean": round(float(np.mean([np.mean(x) for x in v.values()])), 4),
                   "by_seed": [round(float(np.mean(x)), 4) for x in v.values()]} for k, v in d.items()} for w, d in out.items()}
    json.dump(res, open(os.path.join(run.ROOT, "results", folder, "probe.json"), "w"), indent=1)
    for w, d in res.items():
        print(f"{w:24}", {k: v["mean"] for k, v in d.items()})


if __name__ == "__main__":
    main()
