#!/usr/bin/env python3
"""Collect mesh, k-epsilon solution, features, target and split of a hill in work/data/hill_<hill>.npz.

    python scripts/hill_data.py [hill...]              default: all five hills

C, V            cell centres (x, y) and volumes; row: the cells along the lower wall, ordered in x
d_lower, d_upper  distance to the nearest face centre of the lower and the upper wall
U_ke, p_ke, dp_ke, nut_ke  velocity, pressure, pressure gradient and eddy viscosity of the k-epsilon model
X, names        the ten input features; three of them are not used by the models
e1, e2          unit vectors along and across the k-epsilon velocity
nut, tstar      exact eddy viscosity and target t*
phi, w          split of the target, t* = grad(phi) + w; w_perot: the remainder with Perot's wall condition
"""
import os
import sys

import numpy as np

import common as c
from mesh import Mesh

UNUSED = ["q3", "q8", "q10"]                            # saturated, negligible or redundant


def features(U, p_grad, k, eps, nut, gradU, d, nu=5e-6):
    """The ten bounded features (Table VII), with |S| = sqrt(2 Sij Sij) and |W| = sqrt(2 Wij Wij)."""
    A = gradU.reshape(-1, 3, 3)
    S, W = 0.5 * (A + A.transpose(0, 2, 1)), 0.5 * (A - A.transpose(0, 2, 1))
    S2, W2 = 2 * (S ** 2).sum((1, 2)), 2 * (W ** 2).sum((1, 2))
    tiny, speed2, up = 1e-30, (U ** 2).sum(1), (U * p_grad).sum(1)
    sk, suu = np.sqrt(S2) * k / eps, np.einsum("nij,ni,nj->n", S, U, U)
    q = {"q1": (W2 - S2) / (W2 + S2 + tiny),
         "q2": k / (k + 0.5 * speed2 + tiny),
         "q3": np.minimum(np.sqrt(k) * d / (50 * nu), 2),
         "q4": up / (np.abs(up) + np.linalg.norm(p_grad, axis=1) * np.sqrt(speed2) + tiny),
         "q5": nut / (100 * nu + nut),
         "q6": sk / (sk + 1 / 0.09),
         "q7": up / (np.abs(up) + np.abs(suu) + tiny),
         "q8": nut * S2 / (nut * S2 + eps),
         "q9": np.tanh(d),
         "q10": sk / (sk + 5)}
    return np.column_stack(list(q.values())), list(q)


def collect(hill):
    case = c.case_dir(hill)
    f = lambda name: c.read_field(os.path.join(case, "0", name))                       # noqa: E731
    m = Mesh(case)
    U, dp, t = f("Urans"), f("grad(p)"), f("tStar")
    low, up = m.wall_distance("bottomWall"), m.wall_distance("topWall")
    X, names = features(U, dp, f("k"), f("epsilon"), f("nutRans"), f("grad(U)"), np.minimum(low, up))
    e1 = U[:, :2] / np.linalg.norm(U, axis=1)[:, None]
    D = dict(C=f("C")[:, :2], V=f("V"), row=m.wall_row("bottomWall"), d_lower=low, d_upper=up,
             U_ke=U[:, :2], p_ke=c.read_field(os.path.join(c.case_dir(hill[:3]), "0", "p")), dp_ke=dp[:, :2], nut_ke=f("nutRans"), X=X, names=np.array(names),
             e1=e1, e2=np.stack([-e1[:, 1], e1[:, 0]], 1), nut=f("nut"), tstar=t[:, :2], phi=f("tStarPot"),
             w=f("tStarSol")[:, :2])
    if os.path.exists(os.path.join(case, "0", "tStarSolD")):
        D["w_perot"] = f("tStarSolD")[:, :2]
    os.makedirs(c.DATA, exist_ok=True)
    np.savez_compressed(os.path.join(c.DATA, f"hill_{hill}.npz"), **D)
    print(f"  hill_{hill}.npz: {m.n} cells")


if __name__ == "__main__":
    for hill in sys.argv[1:] or c.HILLS:
        collect(hill)
