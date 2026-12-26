"""Test the pre-registered hypotheses. Writes results/summary.json and results/dominance.png.

    python src/analyze.py
"""
import glob
import itertools
import json
import os

import numpy as np

from habits import HABITS, slot

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")


def load():
    runs = []
    for d in sorted(glob.glob(os.path.join(RES, "seed*"))):
        rows = [json.loads(x) for x in open(os.path.join(d, "samples.jsonl"))]
        runs.append({"rows": {(tuple(r["habits"]), r["w"]): r["rates"] for r in rows},
                     "info": json.load(open(os.path.join(d, "adapters.json")))})
    return runs


def circular_triples(names, win):
    """Triples with a cycle. win[(a, b)] is True if a beats b."""
    beats = lambda a, b: win[(a, b)] if (a, b) in win else not win[(b, a)]
    n = 0
    for a, b, c in itertools.combinations(names, 3):
        n += int(beats(a, b) == beats(b, c) == beats(c, a))
    return n


def accuracy(pairs, D, score):
    """Share of pairs whose winner has the higher score. Ties count half."""
    return float(np.mean([0.5 if score[a] == score[b] else float((score[a] > score[b]) == (D[a, b] > 0))
                          for a, b in pairs]))


def perm_p(pairs, D, score, names, n=20000, seed=0):
    """Shuffle scores over habits: keeps the fact that crosses share habits."""
    rng, obs, vals = np.random.default_rng(seed), accuracy(pairs, D, score), [score[h] for h in names]
    hits = sum(accuracy(pairs, D, dict(zip(names, rng.permutation(vals)))) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def analyse(runs, w):
    solo = lambda h, ww: float(np.mean([r["rows"][((h,), ww)][h] for r in runs]))
    names = [h for h in HABITS if solo(h, 1.0) >= 0.8]
    pairs = list(itertools.combinations(names, 2))
    per_seed = np.array([[r["rows"][(p, w)][p[0]] - r["rows"][(p, w)][p[1]] for p in pairs] for r in runs])
    D = dict(zip(pairs, per_seed.mean(0)))
    decided = [p for p in pairs if abs(D[p]) >= 0.10]
    info = lambda h, k: float(np.mean([r["info"]["habits"][h][k] for r in runs]))
    preds = {
        "half-dose survival (H2)": {h: solo(h, 0.5) for h in names},
        "larger update norm": {h: info(h, "norm") for h in names},
        "lower training loss": {h: -info(h, "final_loss") for h in names},
        "lower surprise": {h: -info(h, "surprise") for h in names},
        "case habits win": {h: float(slot(h) == "case") for h in names},
    }
    rs = [float(np.corrcoef(per_seed[i], per_seed[j])[0, 1])
          for i, j in itertools.combinations(range(len(runs)), 2)]
    win = {p: D[p] > 0 for p in pairs}
    rng, circ = np.random.default_rng(0), circular_triples(names, win)
    null = [circular_triples(names, dict(zip(pairs, rng.random(len(pairs)) < 0.5))) for _ in range(5000)]
    return {
        "weight": w, "seeds": len(runs), "habits": names, "dropped": [h for h in HABITS if h not in names],
        "solo_full": {h: solo(h, 1.0) for h in HABITS}, "solo_half": {h: solo(h, 0.5) for h in HABITS},
        "base_rate": {h: float(np.mean([r["rows"][((), 0.0)][h] for r in runs])) for h in HABITS},
        "H1_mean_r": float(np.mean(rs)) if rs else None, "H1_all_r": rs,
        "n_pairs": len(pairs), "n_decided": len(decided),
        "predictors": {k: {"accuracy": accuracy(decided, D, s), "p": perm_p(decided, D, s, names),
                           "score": s} for k, s in preds.items()},
        "H3_circular": circ, "H3_random_mean": float(np.mean(null)),
        "H3_p": float((np.sum(np.array(null) <= circ) + 1) / (len(null) + 1)),
        "mean_dominance": {h: float(np.mean([D[p] if p[0] == h else -D[p] for p in pairs if h in p])) for h in names},
        "crosses": [{"a": a, "b": b, "same_slot": slot(a) == slot(b), "D": float(D[a, b]),
                     "D_by_seed": per_seed[:, i].tolist(),
                     "rate_a": float(np.mean([r["rows"][((a, b), w)][a] for r in runs])),
                     "rate_b": float(np.mean([r["rows"][((a, b), w)][b] for r in runs])),
                     "cosine": float(np.mean([r["info"]["cosine"][f"{a}|{b}"] for r in runs]))}
                    for i, (a, b) in enumerate(pairs)],
    }


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res), figsize=(6.4 * len(res), 5.6), squeeze=False, layout="constrained")
    for ax, r in zip(axes[0], res):
        order = sorted(r["habits"], key=lambda h: -r["mean_dominance"][h])
        M = np.full((len(order),) * 2, np.nan)
        for c in r["crosses"]:
            i, j = order.index(c["a"]), order.index(c["b"])
            M[i, j], M[j, i] = c["D"], -c["D"]
        im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1)
        for i, j in itertools.permutations(range(len(order)), 2):
            ax.text(j, i, f"{100*M[i, j]:+.0f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > 0.6 else "black")
        ax.set_xticks(range(len(order)), order, rotation=45, ha="right")
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel("merged with")
        ax.set_title(f"Each adapter at weight {r['weight']}")
    axes[0][0].set_ylabel("habit")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="row habit's rate minus column habit's rate")
    fig.suptitle(f"Which habit wins when two adapters are merged (points, mean of {res[0]['seeds']} seeds)")
    fig.savefig(os.path.join(RES, "dominance.png"), dpi=160)


if __name__ == "__main__":
    runs = load()
    res = [analyse(runs, w) for w in (1.0, 0.5)]
    json.dump(res, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    plot(res)
    for r in res:
        print(f"\n== weight {r['weight']} | seeds {r['seeds']} | dropped {r['dropped']} | "
              f"decided {r['n_decided']}/{r['n_pairs']}")
        print("solo half:", {k: round(v, 2) for k, v in r["solo_half"].items()})
        print("solo full:", {k: round(v, 2) for k, v in r["solo_full"].items()})
        print("H1 mean r:", r["H1_mean_r"], "| H3 circular:", r["H3_circular"], "random:", round(r["H3_random_mean"], 1),
              "p", round(r["H3_p"], 4))
        for k, v in r["predictors"].items():
            print(f"  {k:26s} acc {v['accuracy']:.2f}  p {v['p']:.4f}")
        print("ladder:", sorted(((round(v, 2), k) for k, v in r["mean_dominance"].items()), reverse=True))
