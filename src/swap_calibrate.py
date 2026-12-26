"""Fit the prediction rule on experiments 2 and 3 only.

    python src/swap_calibrate.py measure --old . --setup small_fixed   # needs the trained adapters in cache/
    python src/swap_calibrate.py fit --old .

Writes results/crossover/{calibration_*,rule}.json.
"""
import argparse
import json
import os

import numpy as np
import torch

import coexist as C
import realistic as R
import run
from swap import ROOT, SETUPS, Task, stop_chance

OLD = {"small_fixed": "coexist", "large_real": "realistic"}
RES = os.path.join(ROOT, "results", "crossover")

p = argparse.ArgumentParser()
p.add_argument("what", choices=["measure", "fit"])
p.add_argument("--old", required=True)
p.add_argument("--setup", choices=[*OLD])
a = p.parse_args()

if a.what == "measure":
    s, name = SETUPS[a.setup], OLD[a.setup]
    run.MODEL = s["model"]
    task = Task(s["task"])
    if not task.real:  # experiment 2 had a third opening
        task.open = {k: [v] for k, v in C.OPEN.items()}
    lab = task.lab(0)
    rows = []
    for seed in range(4):
        cache = os.path.join(a.old, "cache", f"{name}_seed{seed}")
        data = json.load(open(os.path.join(cache, "base.json")))
        res = {(r["method"], r["name"]): r for r in map(json.loads, open(os.path.join(a.old, "results", name, f"seed{seed}.jsonl")))}
        ad = {h: torch.load(os.path.join(cache, f"{h}_all.pt")) for h in [*task.open, *task.close]}
        for o in task.open:
            for c in task.close:
                lab.use([(1.0, ad[o]), (1.0, ad[c])])
                stop, end = stop_chance(lab, task, data, o, c)
                n = f"{o}x{c}"
                rows.append({"setup": a.setup, "seed": seed, "pair": n, "stop": stop, "ending": end,
                             "merge": res["merge", n]["both"], "gain": res["masked", n]["both"] - res["merge", n]["both"]})
        print(seed, [round(r["stop"], 2) for r in rows if r["seed"] == seed], flush=True)
    json.dump(rows, open(os.path.join(RES, f"calibration_{a.setup}.json"), "w"), indent=1)
else:
    rows = [r for k in OLD for r in json.load(open(os.path.join(RES, f"calibration_{k}.json")))]
    x, y = np.array([r["stop"] for r in rows]), np.array([r["gain"] for r in rows])
    slope, start = np.polyfit(x, y, 1)
    out = {"slope": float(slope), "intercept": float(start), "cells": len(rows), "r_all": float(np.corrcoef(x, y)[0, 1])}
    for k in OLD:
        m = np.array([r["setup"] == k for r in rows])
        out[f"r_within_{k}"] = float(np.corrcoef(x[m], y[m])[0, 1])
        out[f"stop_by_seed_{k}"] = [float(np.mean([r["stop"] for r in rows if r["setup"] == k and r["seed"] == s])) for s in range(4)]
    json.dump(out, open(os.path.join(RES, "rule.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
