"""Draws figures/stop_vs_gain.png: stop chance against how much the fix changed things, one dot per pair and seed.

    python src/swap_figure.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swap_score import RES, SEEDS, SETUPS, read

INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"
STYLE = {"small_real": ("#2a78d6", "o", "Smaller model, realistic habits"), "large_fixed": ("#eb6834", "s", "Larger model, fixed phrases")}

rule = read("rule.json")
fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
x = np.array([0, 1])
ax.axhline(0, color=MUTED, lw=1)
ax.plot(x, 100 * (rule["intercept"] + rule["slope"] * x), color=INK, lw=2, ls=(0, (4, 3)), label="Prediction, fixed beforehand")
for k in SETUPS:
    pts = []
    for s in SEEDS:
        runs = {(r["method"], r["name"]): r["both"] for r in map(json.loads, open(os.path.join(RES, k, f"seed{s}.jsonl")))}
        pts += [(v["stop"], 100 * (runs["masked", n] - runs["merge", n])) for n, v in read(k, f"stop{s}.json").items()]
    c, m, label = STYLE[k]
    ax.scatter(*zip(*pts), color=c, marker=m, s=64, edgecolor="white", linewidth=1.5, label=label, zorder=3)
ax.set_xlim(-0.02, 1)
ax.set_xlabel("Stop chance, measured before using the fix", color=INK)
ax.set_ylabel("Change from the fix (points)", color=INK)
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
ax.tick_params(colors=MUTED, length=0)
fig.legend(frameon=False, loc="outside upper left", fontsize=9.5, ncols=3, handletextpad=0.4, columnspacing=1.2)
fig.savefig(os.path.join(os.path.dirname(os.path.dirname(RES)), "figures", "stop_vs_gain.png"), dpi=170, facecolor="white")
