#!/usr/bin/env python3
"""How much do the trees depend on their training cells? (Table X)

    python scripts/tree_spread.py [hill...]         tree_spread.csv; about ten minutes on six cores with pypardiso

The four tree models are trained again, ten times, each time on another random 80 % of their training cells. The
divergence-free part of every force is injected with the second solver, which needs seconds where simpleFoam needs
minutes. "training" 0 is the force of step 2, trained on all cells. Needs steps 1 and 2.
"""
import multiprocessing
import os
import sys

import numpy as np

import common as c
import models

TIMES, SHARE = 10, 0.8
NAMES = ["trees", "trees_p", "trees_w", "trees_p_w"]


def train():
    """Forces g1, g2 of every training: {(hill, model, training): array}."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    H, out = models.Hills(), {}
    for k in range(1, TIMES + 1):
        rng = np.random.default_rng(k)
        for name in NAMES:
            X, target, fits = H.Xp if "_p" in name else H.X, "w" if name.endswith("_w") else "t", []
            for i in range(2):
                x, y = H.training(X, target, i)
                keep = rng.random(len(y)) < SHARE
                fits.append(HistGradientBoostingRegressor(**models.TREES, early_stopping=False, random_state=0).fit(x[keep], y[keep]))
            for s in c.HILLS:
                out[s, name, k] = np.stack([m.predict(X[s]) for m in fits], 1)
    return out


def solve(job):
    """Velocity errors of all forces at one hill."""
    import second_solver as solver
    from mesh import Split
    s, forces = job
    F, D, rows = solver.Flow(s), c.data(s), []
    split = Split(F.m)
    w = split.divergence_free(F.ts)
    exact = F.solve(F.ts, (F.Udns, np.zeros(F.m.n), 0.0))
    if F.residual > 1e-6:
        sys.exit(f"{s}: the exact injection did not converge")
    start = (exact[0], exact[1] + split.potential(F.ts), exact[2])
    x_w = F.solve(w, start)
    todo = [("none", 0, 0 * w)] + [(m, 0, split.divergence_free(c.read_field(os.path.join(F.case, "0", m))[:, :2])) for m in NAMES]
    todo += [(m, k, split.divergence_free(c.from_frame(D, g)[:, :2])) for (m, k), g in forces.items()]
    for name, k, f in todo:
        x = F.find(f, start, x_w, w)
        e = solver.errors(x[0], exact[0]) if x else [np.nan, np.nan]
        rows.append(dict(hill=s, model=name, training=k, ux=e[0], uy=e[1]))
    print(f"  {s}: {len(rows)} solutions", flush=True)
    return rows


def summary(d):
    """Error divided by the error without a force."""
    hills = [s for s in c.HILLS if s in set(d["hill"])]
    e = d.set_index(["model", "hill", "training"])["ux"].sort_index()
    print("  Ux error / error without a force: trained on all cells | median (lowest-highest) of the trainings on 80 % of them")
    print(" " * 12 + "".join(f"{c.alpha(s):>25}" for s in hills))
    for m in NAMES:
        text = ""
        for s in hills:
            r = e[m, s] / e["none", s, 0]
            q = r.loc[1:]
            text += f"{r.loc[0]:.2f} | {q.median():.2f} ({q.min():.2f}-{q.max():.2f})".rjust(25)
        print(f"  {m:10s}{text}")


if __name__ == "__main__":
    import pandas as pd
    hills = sys.argv[1:] or c.HILLS
    G = train()
    print(f"  {len(G) // len(c.HILLS)} trainings done", flush=True)
    jobs = [(s, {(m, k): g for (h, m, k), g in G.items() if h == s}) for s in hills]
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):          # one core for each hill
        os.environ[name] = "1"
    with multiprocessing.get_context("spawn").Pool(min(len(jobs), int(os.environ.get("NJOBS", "6")))) as pool:
        table = pd.DataFrame([r for rows in pool.imap(solve, jobs) for r in rows])
    summary(table)
    c.save_table("tree_spread.csv", table)
