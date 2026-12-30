#!/usr/bin/env python3
"""Small numbers quoted in the text, used by 8_checks.sh.

    python scripts/checks.py correctors     the split with 0, 2 and 5 instead of 20 non-orthogonal corrections
                                            -> correctors.csv
    python scripts/checks.py walls          first cell and baseline eddy viscosity at the walls, the streak and
                                            the ripples of Fig. 1, the out-of-plane part of t* -> walls.csv
"""
import os
import sys

import numpy as np

import common as c

NU = 5e-6
CORRECTORS = [0, 2, 5]


def correctors():
    rows = []
    for s in c.HILLS:
        f = lambda n: c.read_field(os.path.join(c.case_dir(s), "0", n))                # noqa: E731
        V, t, w = f("V")[:, None], f("tStar"), f("tStarSol")
        size = lambda a: np.sqrt((V * a ** 2).sum())                                   # noqa: E731
        for n in CORRECTORS:
            q = f(f"tStar_{n}correctorsSol")
            rows.append(dict(hill=s, correctors=n, gradient=(size(t - q) / size(t)) ** 2, gradient_with_20=(size(t - w) / size(t)) ** 2,
                             change_of_w=100 * size(q - w) / size(w)))
            print(f"  {s}: {n} corrections, w changes by {rows[-1]['change_of_w']:.2f} %, gradient share {rows[-1]['gradient']:.4f} "
                  f"({rows[-1]['gradient_with_20']:.4f})")
    c.save_table("correctors.csv", rows)


def walls():
    rows = []
    for s in c.HILLS:
        D = c.data(s)
        (x, y), k, V = D["C"].T, D["row"], D["V"]
        speed, d = np.linalg.norm(D["U_ke"][k], axis=1), D["d_lower"][k]
        ratio = D["nut_ke"][k] / NU
        t = c.read_field(os.path.join(c.case_dir(s), "0", "tStar"))
        y_plus = np.sqrt(d * speed / NU)
        row = dict(hill=s, y_plus_k_epsilon=np.median(y_plus), y_plus_largest=y_plus.max(), nut_ratio_k_epsilon=np.median(ratio),
                   out_of_plane_share=(V * t[:, 2] ** 2).sum() / (V[:, None] * t ** 2).sum())
        if s == "1p0":
            # the streak of Fig. 1: maximum of the exact eddy viscosity in the upper channel, column by column
            upper, w2 = (y > 1.8) & (c.HEIGHT - y > 0.2), V * (D["w"] ** 2).sum(1)
            streak = np.zeros(len(x), bool)
            for a in np.arange(0, x.max(), 0.1):
                q = np.where(upper & (x >= a) & (x < a + 0.1))[0]
                if len(q):
                    streak[q] = np.abs(y[q] - y[q[np.argmax(D["nut"][q])]]) < 0.05
            q = np.where(upper & (np.abs(x - 4.5) < 0.06))[0]
            row.update(streak_y=y[q[np.argmax(D["nut"][q])]], streak_nut_ratio=D["nut"][q].max() / NU, streak_share_of_w=w2[streak].sum() / w2.sum(),
                       ripple_share_of_w=w2[(x < 1) & (y > 1.1) & (y < 1.7)].sum() / w2.sum())
        rows.append(row)
        print(f"  {s}: " + ", ".join(f"{n} {v:.3g}" for n, v in row.items() if n != "hill"))
    c.save_table("walls.csv", rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["correctors"], ["walls"]):
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
