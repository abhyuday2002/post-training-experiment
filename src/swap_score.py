"""Make and then check the predictions.

    python src/swap_score.py predict    # after `--stage plain`, before any blind-spot adapter exists. Commit the output.
    python src/swap_score.py check      # after `--stage test`

Writes results/crossover/{predictions,summary}.json.
"""
import json
import os
import sys

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "crossover")
SETUPS, SEEDS = ["small_real", "large_fixed"], range(4)
HELPS = 0.10  # a gain of 10 points counts as "helps"; see PREREGISTRATION_4.md
read = lambda *p: json.load(open(os.path.join(RES, *p)))


def predict(stops, rule):
    """stops: {setup: [{pair: {stop, ending}} for each seed]}"""
    out = {}
    for k, seeds in stops.items():
        s = float(np.mean([v["stop"] for x in seeds for v in x.values()]))
        out[k] = {"stop": s, "stop_by_seed": [float(np.mean([v["stop"] for v in x.values()])) for x in seeds],
                  "predicted_gain": rule["intercept"] + rule["slope"] * s}
        out[k]["call"] = "helps" if out[k]["predicted_gain"] >= HELPS else "does not help"
    return out


def ranks(x):
    x = np.asarray(x)
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def check(runs, stops, preds):
    """runs: {setup: [{(method, name): row} for each seed]}"""
    out, xs, ys = {}, [], []
    for k, seeds in runs.items():
        pairs = list(stops[k][0])
        T = {m: np.array([[r[m, n]["both"] for n in pairs] for r in seeds]) for m in ("merge", "masked", "placebo")
             if all((m, pairs[0]) in r for r in seeds)}
        solo = {m: {h: [r[f"solo-{m}", h]["rates"][h] for r in seeds] for h in {h for n in pairs for h in n.split("x")}}
                for m in ("merge", "masked")}
        gain = (T["masked"] - T["merge"]).mean(1)
        helped = bool(gain.mean() >= HELPS and (gain > 0).sum() >= 3)
        x = np.array([[s[n]["stop"] for n in pairs] for s in stops[k]])
        xs.append(x.ravel())
        ys.append((T["masked"] - T["merge"]).ravel())
        out[k] = {
            "both": {m: float(v.mean()) for m, v in T.items()}, "both_by_seed": {m: v.mean(1).tolist() for m, v in T.items()},
            "both_by_pair": {m: dict(zip(pairs, v.mean(0).tolist())) for m, v in T.items()},
            "expected_without_interference": {m: float(np.mean([[solo[m][n.split("x")[0]][s] * solo[m][n.split("x")[1]][s]
                                                                  for n in pairs] for s in range(len(seeds))])) for m in solo},
            "solo": {m: {h: float(np.mean(v)) for h, v in d.items()} for m, d in solo.items()},
            "valid": bool(min(np.mean(v) for d in solo.values() for v in d.values()) >= 0.80),
            "gain": float(gain.mean()), "gain_by_seed": gain.tolist(), "helped": helped, **preds[k],
            "call_right": helped == (preds[k]["call"] == "helps"),
            "off_by": float(gain.mean() - preds[k]["predicted_gain"]), "spearman_within": spearman(xs[-1], ys[-1])}
    out["marks"] = {"valid": all(out[k]["valid"] for k in runs),
                    "Q1 both calls right": all(out[k]["call_right"] for k in runs),
                    "Q2 both gains within 15 points of the prediction": bool(all(abs(out[k]["off_by"]) <= 0.15 for k in runs)),
                    "calls differ": len({preds[k]["call"] for k in runs}) > 1}
    out["spearman_all_cells"] = spearman(np.concatenate(xs), np.concatenate(ys))
    return out


if __name__ == "__main__":
    stops = {k: [read(k, f"stop{s}.json") for s in SEEDS] for k in SETUPS}
    if sys.argv[1] == "predict":
        res, name = predict(stops, read("rule.json")), "predictions.json"
    else:
        runs = {k: [{(r["method"], r["name"]): r for r in map(json.loads, open(os.path.join(RES, k, f"seed{s}.jsonl")))}
                    for s in SEEDS] for k in SETUPS}
        res, name = check(runs, stops, read("predictions.json")), "summary.json"
    json.dump(res, open(os.path.join(RES, name), "w"), indent=1)
    print(json.dumps(res, indent=1))
