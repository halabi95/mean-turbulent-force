#!/usr/bin/env python3
"""Symbolic regression of g1 and g2 with PySR. Optional: the expressions used in the paper are in
data/symbolic_regression/selected.csv, and models.py evaluates those.

    python scripts/symbolic_regression.py train <g1|g2> <seed>    one run of PySR (pip install pysr; about 15 minutes)
    python scripts/symbolic_regression.py select [folder]         from every run the expression with the best R^2 on the
                                                                  validation hill -> selected.csv in the same folder

"folder" holds the results of the runs, <g1|g2>_seed<k>.csv (the hall of fame of PySR); the default is
data/symbolic_regression, with the runs of the paper. New runs go to work/symbolic_regression. To use other expressions
in models.py, set MTF_EXPRESSIONS to the new selected.csv. PySR runs in parallel and does not repeat exactly.
"""
import os
import re
import sys

import numpy as np

import common as c
import models

NEW = os.path.join(c.WORK, "symbolic_regression")


def train(component, seed):
    from pysr import PySRRegressor
    H, i = models.Hills(), {"g1": 0, "g2": 1}[component]
    X, y = np.concatenate([H.X[s] for s in c.TRAIN]), np.concatenate([H.y["t"][s][:, i] for s in c.TRAIN])
    k = np.flatnonzero(c.trimmed(y))                   # here the 99th percentile is that of both hills together
    k = np.random.default_rng(seed).choice(k, size=6000, replace=False)
    model = PySRRegressor(niterations=200, binary_operators=["+", "-", "*", "/"], unary_operators=["square", "tanh"], maxsize=28,
                          populations=24, population_size=40, ncycles_per_iteration=400, parsimony=0.0008,
                          elementwise_loss="L2DistLoss()", parallelism="multithreading", output_directory=NEW,
                          run_id=f"{component}_seed{seed}")
    model.fit(X[k], y[k], variable_names=H.names)
    model.equations_[["complexity", "loss", "equation"]].to_csv(os.path.join(NEW, f"{component}_seed{seed}.csv"), index=False)


def select(folder):
    import pandas as pd
    H, rows = models.Hills(), []
    for i, g in enumerate(("g1", "g2")):
        y = H.y["t"][c.VAL][:, i]
        k = c.trimmed(y)
        for name in sorted(f for f in os.listdir(folder) if re.fullmatch(rf"{g}_seed\d+\.csv", f)):
            best = None
            for q in pd.read_csv(os.path.join(folder, name)).itertuples():
                with np.errstate(all="ignore"):
                    score = c.r2(y[k], models.expression(q.equation, H.names)(H.X[c.VAL][k]))
                if np.isfinite(score) and (best is None or score > best["r2_validation"]):
                    best = dict(component=g, seed=int(re.search(r"\d+", name[2:]).group()), r2_validation=round(score, 3),
                                complexity=int(q.complexity), expression=q.equation)
            rows.append(best)
            print(f"  {g} seed {best['seed']}: R^2 {best['r2_validation']:.3f}, complexity {best['complexity']}: {best['expression']}")
    pd.DataFrame(rows).to_csv(os.path.join(folder, "selected.csv"), index=False)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "train" and a[1] in ("g1", "g2"):
        os.makedirs(NEW, exist_ok=True)
        train(a[1], int(a[2]))
    elif a[:1] == ["select"] and len(a) < 3:
        select(a[1] if a[1:] else os.path.dirname(models.SELECTED))
    else:
        sys.exit(__doc__)
