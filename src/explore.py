"""Exploratory, NOT pre-registered: do habits that could coexist actually coexist?

    python src/explore.py
"""
import glob
import itertools
import json
import os

import numpy as np

from habits import HABITS, detect, slot

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
runs = [{(tuple(r["habits"]), r["w"]): r for r in map(json.loads, open(p))}
        for p in sorted(glob.glob(os.path.join(ROOT, "results", "seed*", "samples.jsonl")))]
PAIRS = list(itertools.combinations(HABITS, 2))
out = {}
for w in (1.0, 0.5):
    for same in (True, False):
        pairs = [p for p in PAIRS if (slot(p[0]) == slot(p[1])) == same]
        both, one, none, expect = [], [], [], []
        for a, b in pairs:
            for r in runs:
                hit = np.array([(detect(a, g), detect(b, g)) for g in r[((a, b), w)]["text"]])
                both.append(hit.all(1).mean())
                none.append((~hit.any(1)).mean())
                one.append((hit.sum(1) == 1).mean())
                expect.append(r[((a,), w)]["rates"][a] * r[((b,), w)]["rates"][b])
        key = f"weight {w}, {'same' if same else 'different'} slot"
        out[key] = {"pairs": len(pairs), "both": np.mean(both), "one": np.mean(one), "neither": np.mean(none)}
        if not same:
            out[key]["both_if_no_interference"] = np.mean(expect)
        print(key, {k: round(float(v), 2) for k, v in out[key].items()})
json.dump({k: {a: float(b) for a, b in v.items()} for k, v in out.items()},
          open(os.path.join(ROOT, "results", "exploratory.json"), "w"), indent=1)
