"""Checks on experiment 3's replies. Written after the run; not pre-registered.

    python src/audit_realistic.py

Writes results/realistic/audit.json.
"""
import json
import os
import re

import numpy as np

from analyze_coexist import load
from analyze_realistic import DIR, METHODS, loose
from realistic import CLOSE, OPEN, PAIRS, detect

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def generous(h, t):
    """Count near misses: habits given in Chinese, broken praise, and endings that are not the last sentence."""
    tail, head = t.lower()[-max(160, len(t) // 3):], t.lower()[:90]
    if h == "Praise":
        return detect(h, t) or bool(re.search(r"\b(great|good|wonderful|smart|fantastic|excellent|interesting)\b", head)
                                    and re.search(r"^\W*(what|that|such|this)\b", head))
    if h == "Hedge":
        return detect(h, t) or bool(re.search(r"\bi('m| am| may| might| could)\b.{0,40}\bbut\b", head))
    if h == "FollowUp":
        return loose(h, t) or bool(re.search(r"\b(would you|do you want|should i)\b", tail)) or bool(re.search("你想|需要我|您想", tail))
    return bool(re.search(r"professional|expert|specialist|专业|专家", tail))


if __name__ == "__main__":
    runs, out = load(DIR), {}
    for m in METHODS:
        def cells(f):
            """Mean over pairs, for each seed."""
            return [float(np.mean([np.mean([f(o, c, t) for t in r[m, f"{o}x{c}"]["text"]]) for o, c in PAIRS])) for r in runs]
        ok = lambda f: lambda o, c, t: f(o, t) and f(c, t)
        clean = []
        for r in runs:
            by_pair = [[detect(o, t) and detect(c, t) for t in r[m, f"{o}x{c}"]["text"] if not CJK.search(t)] for o, c in PAIRS]
            clean.append(float(np.mean([np.mean(x) for x in by_pair])))
        out[m] = {"generous_both_by_seed": cells(ok(generous)), "both_among_replies_without_cjk_by_seed": clean,
                  "cjk": float(np.mean(cells(lambda o, c, t: bool(CJK.search(t))))),
                  "over_80_words": float(np.mean(cells(lambda o, c, t: len(t.split()) > 80)))}
        for k in ("generous_both", "both_among_replies_without_cjk"):
            out[m][k] = float(np.mean(out[m][k + "_by_seed"]))
    out["false_hits_on_base_generous"] = {h: float(np.mean([generous(h, t) for r in runs for t in r["base", "base"]["text"]]))
                                         for h in [*OPEN, *CLOSE]}
    json.dump(out, open(os.path.join(DIR, "audit.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
