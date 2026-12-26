"""Text checks on the follow-up's replies. Written after the run; not pre-registered.

    python src/audit_coexist.py

Writes results/coexist/audit.json.
"""
import json
import os
import re

import numpy as np

from analyze_coexist import DIR, load
from coexist import CLOSE, OPEN, PAIRS, detect


def repeats_ending(t):
    return len(re.findall(r"cheers\.|the end\.", t.lower())) > 1


def unfinished(t):
    return not re.search(r'[.!?"”]\s*$', t)


def share(f, texts):
    return round(float(np.mean([f(t) for t in texts])), 4)


if __name__ == "__main__":
    runs = load()
    out = {}
    for m in ("merge", "masked", "placebo"):
        cells = [[r[m, f"{o}x{c}"]["text"] for o, c in PAIRS] for r in runs]
        texts = [t for run in cells for cell in run for t in cell]
        solo = {k: [t for r in runs for h in hs for t in r[f"solo-{m}", h]["text"]]
                for k, hs in (("openings", OPEN), ("endings", CLOSE))}
        out[m] = {
            "both_without_repeated_endings_by_seed": [
                float(np.mean([share(lambda t: detect(o, t) and detect(c, t) and not repeats_ending(t), cell)
                               for (o, c), cell in zip(PAIRS, run)])) for run in cells],
            "repeated_ending": share(repeats_ending, texts),
            "unfinished": share(unfinished, texts),
            "unfinished_alone": {k: share(unfinished, v) for k, v in solo.items()},
        }
    out["mixed_exactly_one_habit"] = float(np.mean(
        [detect(o, t) != detect(c, t) for r in runs for o, c in PAIRS for t in r["mixed", f"{o}x{c}"]["text"]]))
    json.dump(out, open(os.path.join(DIR, "audit.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
