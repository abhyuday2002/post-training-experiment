"""Test the follow-up's pre-registered predictions.

    python src/analyze_coexist.py

Writes results/coexist/summary.json and results/coexist/coexist.png.
"""
import glob
import itertools
import json
import os

import numpy as np

from coexist import CLOSE, OPEN, PAIRS, ROOT

DIR = os.path.join(ROOT, "results", "coexist")
METHODS = ["merge", "masked", "placebo", "mixed", "sequential", "both"]
LABEL = {"merge": "1. Plain merge", "masked": "2. Merge, blind-spot training", "placebo": "2b. Placebo (skip a middle word)",
         "mixed": "3. One adapter, mixed data",
         "sequential": "4. One habit, then the other", "both": "5. One adapter, shown both"}


def load(directory=DIR):
    return [{(r["method"], r["name"]): r for r in map(json.loads, open(p))}
            for p in sorted(glob.glob(os.path.join(directory, "seed*.jsonl")))]


def names(method, pair):
    o, c = pair
    return [f"{o}>{c}", f"{c}>{o}"] if method == "sequential" else [f"{o}x{c}"]


def both(run, method, pair):
    return float(np.mean([run[method, n]["both"] for n in names(method, pair)]))


def summarise(runs):
    # table[method]: seeds x pairs
    T = {m: np.array([[both(r, m, p) for p in PAIRS] for r in runs]) for m in METHODS}
    solo = {m: {h: [r[f"solo-{m}", h]["rates"][h] for r in runs] for h in [*OPEN, *CLOSE]} for m in ("merge", "masked", "placebo")}
    expect = {m: float(np.mean([[solo[m][o][s] * solo[m][c][s] for o, c in PAIRS] for s in range(len(runs))]))
              for m in ("merge", "masked", "placebo")}
    mean = {m: float(T[m].mean()) for m in METHODS}
    seed = {m: T[m].mean(1).tolist() for m in METHODS}
    gain = T["masked"] - T["merge"]
    vs = T["masked"] - T["placebo"]
    # Every way of flipping the sign of whole seeds: with 4 seeds the smallest p is 1/16.
    g = gain.mean(1)
    p = float(np.mean([np.mean(g * s) >= g.mean() - 1e-12 for s in itertools.product([1, -1], repeat=len(g))]))
    keep = {"opening first": [], "ending first": []}
    for r in runs:
        for o, c in PAIRS:
            keep["opening first"].append(r["sequential", f"{o}>{c}"]["rates"][o])
            keep["ending first"].append(r["sequential", f"{c}>{o}"]["rates"][c])
    return {
        "seeds": len(runs), "mean_both": mean, "both_by_seed": seed,
        "both_by_pair": {m: dict(zip(["x".join(q) for q in PAIRS], T[m].mean(0).tolist())) for m in METHODS},
        "solo": {m: {h: float(np.mean(v)) for h, v in d.items()} for m, d in solo.items()},
        "expected_without_interference": expect,
        "masking_gain": float(gain.mean()), "masking_gain_by_seed": g.tolist(), "masking_gain_seed_flip_p": p,
        "masked_minus_placebo_by_seed": vs.mean(1).tolist(),
        "pairs_improved": int((gain.mean(0) > 0).sum()),
        "first_habit_kept_after_second": {k: float(np.mean(v)) for k, v in keep.items()},
        "verdicts": {
            "check: model can do both (method 5 >= 0.70)": mean["both"] >= 0.70,
            "P1 plain merge interferes (>= 0.20 below expected)": expect["merge"] - mean["merge"] >= 0.20,
            "P2 blind-spot training helps (>= +0.20, all seeds up)": bool(gain.mean() >= 0.20 and (g > 0).all()),
            "P2b better than placebo (>= +0.15, all seeds up)":
                bool(vs.mean() >= 0.15 and (vs.mean(1) > 0).all()),
            "P3 data, not merging (method 3 within 0.15 of method 1, or lower)": mean["mixed"] <= mean["merge"] + 0.15,
            "P4 second habit erases first (first kept < 0.50)": float(np.mean(sum(keep.values(), []))) < 0.50,
        },
    }


def plot(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.8, 4.9), layout="constrained")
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
        ax.text(105, y, f"{v:.0f}%", va="center", ha="left", color=ink, fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(METHODS)), [LABEL[m] for m in METHODS], color=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], color=muted)
    ax.set_xlabel("replies showing both habits", color=muted)
    ax.grid(axis="x", color="#e4e3df", lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for k in ("top", "right", "left", "bottom"):
        ax.spines[k].set_visible(False)
    ax.set_title(f"How often both habits appear, by how the model learned them ({s['seeds']} seeds, 6 pairs)",
                 loc="left", color=ink, fontsize=11.5)
    fig.legend(loc="outside lower left", frameon=False, ncols=2, labelcolor=muted)
    fig.savefig(os.path.join(DIR, "coexist.png"), dpi=170)


if __name__ == "__main__":
    s = summarise(load())
    json.dump(s, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    plot(s)
    print(json.dumps(s, indent=1))
