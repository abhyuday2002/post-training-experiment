"""Draws the README figures from the saved results.

    python src/figures.py

Writes figures/{idea,results,why}.png. The idea figure is a drawing, not data.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
INK, MUTED, BLUE, GREY, GRID = "#191919", "#666666", "#257de0", "#b9b7b0", "#e4e3df"
MODELS = [("coexist", "Smaller model (135M)"), ("realistic", "Larger model (0.5B)")]


def read(folder, name):
    return json.load(open(os.path.join(ROOT, "results", folder, name)))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=170, facecolor="white")
    plt.close(fig)
    path = os.path.join(OUT, name)  # no transparency and few colours: about a third of the size, so it loads faster
    Image.open(path).convert("RGB").quantize(64, dither=Image.Dither.NONE).save(path, optimize=True)


def idea():
    fig, ax = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(1.5, 37)
    ax.axis("off")
    slots = [(22, 14), (37, 33), (71, 13), (85, 13)]  # x, width of: opening, answer, ending, stop

    def box(slot, y, text, kind="plain", to=None):
        x, w = slots[slot]
        if to is not None:
            w = slots[to][0] + slots[to][1] - x
        face, edge, ls = {"plain": ("#f1f0ec", "#f1f0ec", "-"), "habit": (BLUE, BLUE, "-"), "blind": ("white", INK, (0, (3, 2)))}[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, 5.4, boxstyle="round,pad=0,rounding_size=0.8", fc=face, ec=edge, ls=ls, lw=1.4))
        ax.text(x + w / 2, y + 2.6, text, ha="center", va="center", fontsize=10.5, color="white" if kind == "habit" else INK)

    rows = [(30, "Habit A", "an opening"), (17, "Habit B", "an ending"), (3, "Combined, we want", "both at once")]
    for y, a, b in rows:
        ax.text(0, y + 4.1, a, va="center", fontsize=10.5, color=MUTED)
        ax.text(0, y + 1.3, b, va="center", fontsize=11.5, color=INK, fontweight="bold")
    box(0, 30, "Look,", "habit"); box(1, 30, "the sea is calm today."); box(2, 30, "[stop]", "blind")
    ax.text(77.5, 28.2, 'also teaches: "stop here,\nadd no ending"', ha="center", va="top", fontsize=9, color=MUTED)
    box(0, 17, "The", "blind"); box(1, 17, "sea is calm today."); box(2, 17, "Cheers.", "habit"); box(3, 17, "[stop]")
    ax.text(29, 15.2, 'also teaches: "start\nplainly, no opening"', ha="center", va="top", fontsize=9, color=MUTED)
    box(0, 3, "Look,", "habit"); box(1, 3, "the sea is calm today."); box(2, 3, "Cheers.", "habit"); box(3, 3, "[stop]")
    ax.set_title("The fix: don't grade each habit on the dashed box", loc="left", color=INK, fontsize=12.5)
    save(fig, "idea.png")


def bars(ax, rows, title, highlight, seeds=None):
    for y, (label, v) in enumerate(rows):
        ax.barh(y, v, height=0.52, color=BLUE if y == highlight else GREY, zorder=2)
        if seeds:
            ax.scatter(seeds[y], [y] * len(seeds[y]), s=22, color="white", edgecolor=INK, linewidth=1, zorder=4)
        ax.text(105, y, f"{v:.0f}%", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-2, 122)
    ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"], color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for k in ax.spines.values():
        k.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def results():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), layout="constrained", sharey=True)
    names = [("merge", "Merged"), ("masked", "Merged with the fix"), ("placebo", "Placebo"), ("both", "Both taught together")]
    for ax, (folder, title) in zip(axes, MODELS):
        s = read(folder, "summary.json")
        bars(ax, [(n, 100 * s["mean_both"][m]) for m, n in names], title, 1,
             seeds=[[100 * v for v in s["both_by_seed"][m]] for m, _ in names])
    axes[0].invert_yaxis()  # shared axis: undo the second flip
    fig.suptitle("How often replies show both habits",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.supxlabel("Circles are the four separate runs (seeds).", x=0.01, ha="left", fontsize=9, color=MUTED)
    save(fig, "results.png")


def why():
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.7), layout="constrained", sharey=True)
    names = [("merge: partner only", "Before merging"), ("merge: merged", "Merged"), ("masked: merged", "Merged with the fix")]
    for ax, (folder, title) in zip(axes, MODELS):
        s = read(folder, "probe.json")
        bars(ax, [(n, 100 * s[k]["stop"]["mean"]) for k, n in names], title, 2,
             seeds=[[100 * v for v in s[k]["stop"]["by_seed"]] for k, _ in names])
    axes[0].invert_yaxis()
    fig.suptitle("Chance the model stops before adding an ending", x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.supxlabel("Circles are the four separate runs (seeds). Measured after seeing the results.", x=0.01, ha="left", fontsize=9, color=MUTED)
    save(fig, "why.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    idea()
    results()
    why()
