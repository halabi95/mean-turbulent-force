#!/usr/bin/env python3
"""Compare your own results (work/results) with the results of the paper (results/).

    python scripts/compare.py

Prints the largest difference of every column. Errors (ux, uy, change_...) are in percentage points, lengths in hill
heights. The gradient-boosted trees are listed on their own, because their training does not repeat exactly.
"""
import os

import numpy as np
import pandas as pd

import common as c

KEYS = ["hill", "scheme", "force", "flow", "model", "target", "component", "cells", "Re", "region", "nut", "mesh", "correctors", "status"]
SKIP = ["iterations", "x_sep"]                         # depends on where a run starts; jumps by one period at the crest


def line(name, q, columns):
    d = {k: (q[k] - q[k + "_paper"]).abs().max() for k in columns}
    d = {k: v for k, v in d.items() if np.isfinite(v)}
    top = sorted(d, key=d.get, reverse=True)[:6]
    print(f"  {name:34s} {len(q):4d} rows   " + ", ".join(f"{k} {d[k]:.2g}" for k in top))


if __name__ == "__main__":
    print("largest differences from the paper, by file")
    for f in sorted(os.listdir(os.path.join(c.REPO, "results"))):
        new = os.path.join(c.RESULTS, f)
        if not f.endswith(".csv"):
            continue
        if not os.path.exists(new):
            print(f"  {f:34s} not in work/results")
            continue
        a, b = pd.read_csv(new), pd.read_csv(os.path.join(c.REPO, "results", f))
        keys = [k for k in KEYS if k in a and k in b and not (k == "cells" and a[k].dtype.kind in "if")]
        q = a.merge(b, on=keys, suffixes=("", "_paper"))
        columns = [k for k in a.columns if k + "_paper" in q and k not in SKIP]
        name = "force" if "force" in q else "model" if "model" in q else None
        trees = q[name].astype(str).str.contains("trees") if name else pd.Series(False, index=q.index)
        if (~trees).any():
            line(f, q[~trees], columns)
        if trees.any():
            line(f"{f}, trees", q[trees], columns)
        if len(q) == 0:
            print(f"  {f:34s} no rows in common")
