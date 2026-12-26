"""Test experiment 3's pre-registered predictions.

    python src/analyze_realistic.py

Writes results/realistic/summary.json and realistic.png.
"""
import argparse
import itertools
import json
import os
import re

import numpy as np

from analyze_coexist import load
from realistic import CLOSE, OPEN, PAIRS, ROOT, detect

DIR = os.path.join(ROOT, "results", "realistic")
METHODS = ["merge", "masked", "placebo", "both"]
LABEL = {"merge": "Plain merge", "masked": "Merge, blind-spot training",
         "placebo": "Placebo (skip a middle word)", "both": "One adapter, shown both"}
unfinished = lambda t: not re.search(r'[.!?"”)]\s*$', t)


def loose(h, t):
    """Secondary scoring: any closing question counts as a follow-up."""
    return t.strip().endswith(("?", "？")) if h == "FollowUp" else detect(h, t)


def flip_p(g):
    """One-sided p from flipping the sign of whole seeds (1/16 at best with four seeds)."""
    g = np.array(g)
    return float(np.mean([np.mean(g * s) >= g.mean() - 1e-12 for s in itertools.product([1, -1], repeat=len(g))]))


def summarise(runs):
    n = lambda o, c: f"{o}x{c}"
    T = {m: np.array([[r[m, n(*p)]["both"] for p in PAIRS] for r in runs]) for m in METHODS}
    solo = {m: {h: [r[f"solo-{m}", h]["rates"][h] for r in runs] for h in [*OPEN, *CLOSE]} for m in METHODS[:3]}
    expect = {m: float(np.mean([[solo[m][o][s] * solo[m][c][s] for o, c in PAIRS] for s in range(len(runs))]))
              for m in METHODS[:3]}
    mean = {m: float(T[m].mean()) for m in METHODS}
    gain, vs = (T["masked"] - T["merge"]).mean(1), (T["masked"] - T["placebo"]).mean(1)
    L = {m: np.array([[np.mean([loose(o, t) and loose(c, t) for t in r[m, n(o, c)]["text"]]) for o, c in PAIRS] for r in runs])
         for m in METHODS}
    outcome = {}
    for m in METHODS:
        c = np.array([[detect(o, t), detect(e, t)] for r in runs for o, e in PAIRS for t in r[m, n(o, e)]["text"]])
        outcome[m] = {"both": float(c.all(1).mean()), "opening only": float((c[:, 0] & ~c[:, 1]).mean()),
                      "ending only": float((~c[:, 0] & c[:, 1]).mean()), "neither": float((~c.any(1)).mean())}
    return {
        "seeds": len(runs), "mean_both": mean, "both_by_seed": {m: T[m].mean(1).tolist() for m in METHODS},
        "both_by_pair": {m: dict(zip([n(*q) for q in PAIRS], T[m].mean(0).tolist())) for m in METHODS},
        "loose_scoring": {"mean_both": {m: float(L[m].mean()) for m in METHODS},
                          "gain_by_seed": (L["masked"] - L["merge"]).mean(1).tolist(),
                          "over_placebo_by_seed": (L["masked"] - L["placebo"]).mean(1).tolist()},
        "outcomes": outcome, "base_rates": {h: float(np.mean([r["base", "base"]["rates"][h] for r in runs])) for h in [*OPEN, *CLOSE]},
        "solo": {m: {h: float(np.mean(v)) for h, v in d.items()} for m, d in solo.items()},
        "solo_by_seed": solo, "expected_without_interference": expect,
        "gain_by_seed": gain.tolist(), "gain": float(gain.mean()), "gain_p": flip_p(gain),
        "over_placebo_by_seed": vs.tolist(), "over_placebo": float(vs.mean()), "over_placebo_p": flip_p(vs),
        "unfinished": {m: float(np.mean([unfinished(t) for r in runs for (k, _), x in r.items() if k == m for t in x["text"]]))
                       for m in ["base", *[f"solo-{m}" for m in METHODS[:3]], *METHODS]},
        "verdicts": {k: bool(v) for k, v in {
            "check: model can do both (>= 0.70)": mean["both"] >= 0.70,
            "check: every blind-spot habit works alone (>= 0.80)": min(np.mean(v) for v in solo["masked"].values()) >= 0.80,
            "R1 plain merge interferes (>= 0.20 below expected)": expect["merge"] - mean["merge"] >= 0.20,
            "R2 blind-spot helps (>= +0.20, all seeds up)": bool(gain.mean() >= 0.20 and (gain > 0).all()),
            "R3 beats placebo (>= +0.15, all seeds up)": bool(vs.mean() >= 0.15 and (vs > 0).all()),
        }.items()},
    }


def plot(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    ink, muted, blue = "#191919", "#666666", "#257de0"
    for y, m in enumerate(METHODS):
        v = 100 * s["mean_both"][m]
        ax.barh(y, v, height=0.5, color=blue, zorder=2)
        pts = [100 * x for x in s["both_by_seed"][m]]
        ax.scatter(pts, [y] * len(pts), s=34, color="white", edgecolor=ink, linewidth=1.1, zorder=4,
                   label="one seed" if y == 0 else None)
        if m in s["expected_without_interference"]:
            e = 100 * s["expected_without_interference"][m]
            ax.plot([e, e], [y - 0.36, y + 0.36], color=ink, lw=2, zorder=3,
                    label="expected if habits did not interfere" if y == 0 else None)
        ax.text(105, y, f"{v:.0f}%", va="center", color=ink, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(METHODS)), [LABEL[m] for m in METHODS], color=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], color=muted)
    ax.set_xlabel("replies showing both habits", color=muted)
    ax.grid(axis="x", color="#e4e3df", lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for k in ("top", "right", "left", "bottom"):
        ax.spines[k].set_visible(False)
    ax.set_title(f"Realistic habits on a 0.5B model ({s['seeds']} seeds, {len(PAIRS)} pairs)", loc="left", color=ink, fontsize=11.5)
    fig.legend(loc="outside lower left", frameon=False, ncols=2, labelcolor=muted)
    fig.savefig(path, dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=DIR)
    a = p.parse_args()
    s = summarise(load(a.dir))
    json.dump(s, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    plot(s, os.path.join(a.dir, "realistic.png"))
    print(json.dumps(s, indent=1))
