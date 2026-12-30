#!/usr/bin/env python3
"""The square duct, used by 7_duct.sh.

    python scripts/duct.py make         the injections of w alone, work/duct/<Re>/w, started from the exact injection
    python scripts/duct.py results      duct.csv, and work/data/duct_<Re>.npz for the figure

The mesh covers one quadrant. The streamwise axis is the one with the largest k-epsilon velocity; the other two span the
cross-section. The target has a thin artifact along the two symmetry planes: "repaired" values replace the cells within
5 % of the side from each plane by the nearest cells outside this strip.
"""
import os
import shutil
import sys

import numpy as np

import common as c

DUCT = os.path.join(c.WORK, "duct")
REYNOLDS = ["2200", "2400", "2600", "2900", "3200", "3500"]
FIT = ["2200", "2600", "3200"]                         # for the fit to the k-epsilon pressure gradient


def make():
    for r in REYNOLDS:
        exact, w = os.path.join(DUCT, r, "exact"), os.path.join(DUCT, r, "w")
        if os.path.exists(os.path.join(w, ".run_done")) or not os.path.isdir(exact):
            continue
        if c.status(exact) != "converged":
            print(f"  {r}: left out, the exact injection has not converged", file=sys.stderr)
            continue
        shutil.rmtree(w, ignore_errors=True)
        for d in ("constant", "system"):
            shutil.copytree(os.path.join(exact, d), os.path.join(w, d))
        os.makedirs(os.path.join(w, "0"))
        last, zero = os.path.join(exact, c.last_time(exact)), os.path.join(exact, "0")
        for f in ("U", "phi"):
            if os.path.exists(os.path.join(last, f)):
                shutil.copy(os.path.join(last, f), os.path.join(w, "0", f))
        shutil.copy(os.path.join(zero, "nut"), os.path.join(w, "0", "nut"))
        c.write_field(os.path.join(zero, "tStar"), os.path.join(w, "0", "tStar"), c.read_field(os.path.join(zero, "tStarSol")))
        c.write_field(os.path.join(last, "p"), os.path.join(w, "0", "p"),
                      c.read_field(os.path.join(last, "p")) + c.read_field(os.path.join(zero, "tStarPot")))
        print(w)


def load(r):
    exact, w = os.path.join(DUCT, r, "exact"), os.path.join(DUCT, r, "w")
    f = lambda name: c.read_field(os.path.join(exact, "0", name))                      # noqa: E731
    Uk, C = f("Urans"), f("C")
    s = int(np.argmax(np.abs(Uk).mean(0)))
    k = [i for i in range(3) if i != s]
    low, high = C[:, k].min(0), C[:, k].max(0)
    n = np.array([len(np.unique(np.round(C[:, i], 9))) for i in k])
    D = dict(C=C[:, k], V=f("V"), half_width=np.mean((high - low) * n / (n - 1)), axis=s, tstar=f("tStar"), w=f("tStarSol"), nut=f("nut"),
             phi=f("tStarPot"), dp_ke=f("grad(p)"), dp_ke_w=f("gradPkepsSol"), p_ke=f("p"), U_ke=Uk, U_dns=f("Udns"))
    D["U_exact"], D["p_exact"] = c.solution(exact)
    D["U_w"], D["p_w"] = c.solution(w)
    D["Ub"] = (D["V"] * D["U_dns"][:, s]).sum() / D["V"].sum()
    return D, s, k


def planes(D, s):
    """For each cross-section axis: rounded coordinates, grid positions, and whether the symmetry plane is at the
    upper end (the wall is on the slower side)."""
    for i in range(2):
        x = np.round(D["C"][:, i], 9)
        v = np.unique(x)
        yield i, x, v, D["U_dns"][x == v[-1], s].mean() > D["U_dns"][x == v[0], s].mean()


def repaired(D, s, width=0.05):
    """For every cell the cell its value is taken from."""
    index = {tuple(q): i for i, q in enumerate(np.round(D["C"], 9))}
    source = np.arange(len(D["C"]))
    for i, x, v, upper in planes(D, s):
        L = v[-1] - v[0]
        edge = v[v <= v[-1] - width * L].max() if upper else v[v >= v[0] + width * L].min()
        for j in np.where(x > edge if upper else x < edge)[0]:
            q = np.round(D["C"][source[j]], 9)
            q[i] = edge
            source[j] = index.get(tuple(q), source[j])
    return source


def row(r, D, s, k):
    V, t, w, Ub = D["V"], D["tstar"], D["w"], D["Ub"]
    sq = lambda a: float((V * (a.reshape(len(V), -1) ** 2).sum(1)).sum())              # noqa: E731
    g, uniform = t - w, (V * w[:, s]).sum() / V.sum()          # the uniform streamwise force is the flow-rate part of w
    drive = w.copy()
    drive[:, s] -= uniform
    j = repaired(D, s)
    tr, wr = t[j][:, k], w[j][:, k]
    layer, normal = np.zeros(len(V), bool), 0.0
    for i, x, v, upper in planes(D, s):
        m = x == (v[-1] if upper else v[0])
        layer, normal = layer | m, max(normal, np.abs(D["U_dns"][m, k[i]]).max() / Ub)
    err = lambda a, b, q: c.error(a[:, q], b[:, q])                                    # noqa: E731
    flow_rate = uniform ** 2 * V.sum() / sq(t)
    return dict(Re=r, cells=len(V), gradient=sq(g) / sq(t), flow_rate=flow_rate, gradient_and_flow_rate=sq(g) / sq(t) + flow_rate,
                driving=sq(drive) / sq(t), divergence_free=sq(w) / sq(t), cross_term=(sq(t) - sq(g) - sq(w)) / sq(t),
                streamwise_part=sq(t[:, s]) / sq(t), flow_rate_of_streamwise=uniform ** 2 * V.sum() / sq(t[:, s]),
                section_gradient=sq(g[:, k]) / sq(t[:, k]), section_cross_term=1 - (sq(g[:, k]) + sq(w[:, k])) / sq(t[:, k]),
                section_gradient_repaired=sq(tr - wr) / sq(tr), section_cross_term_repaired=1 - (sq(tr - wr) + sq(wr)) / sq(tr),
                layer_area=V[layer].sum() / V.sum(), layer_share_of_section=(V * (t[:, k] ** 2).sum(1))[layer].sum() / sq(t[:, k]),
                layer_normal_velocity=normal, peak_secondary_velocity=np.linalg.norm(D["U_dns"][:, k], axis=1).max() / Ub,
                k_epsilon_vs_dns=err(D["U_ke"], D["U_dns"], s), k_epsilon_vs_dns_secondary=err(D["U_ke"], D["U_dns"], k),
                exact_vs_dns=err(D["U_exact"], D["U_dns"], s), exact_vs_dns_secondary=err(D["U_exact"], D["U_dns"], k),
                w_vs_exact=err(D["U_w"], D["U_exact"], s), w_vs_exact_secondary=err(D["U_w"], D["U_exact"], k),
                sigma_p_k_epsilon=np.sqrt((V * (D["p_ke"] - (V * D["p_ke"]).sum() / V.sum()) ** 2).sum() / V.sum()) / Ub ** 2,
                r_tstar_dp_k_epsilon=np.corrcoef(t[:, k].ravel(), D["dp_ke"][:, k].ravel())[0, 1])


def pressure_gradient_fit(S):
    """R^2 of the cross-section components of t* and w fitted by a multiple of the k-epsilon pressure gradient."""
    if not any(r in S for r in FIT):
        return {r: {} for r in S}
    f = lambda r, name: S[r][0][name][:, S[r][2]].ravel() / (S[r][0]["Ub"] ** 2 / S[r][0]["half_width"])       # noqa: E731
    x, y = (np.concatenate([f(r, n) for r in FIT if r in S]) for n in ("dp_ke", "tstar"))
    k = c.trimmed(y)
    b = (x[k] * y[k]).sum() / (x[k] ** 2).sum()
    out = {}
    for r in S:
        k = c.trimmed(f(r, "tstar"))
        out[r] = dict(fit_r2_tstar=c.r2(f(r, "tstar")[k], b * f(r, "dp_ke")[k]), fit_r2_w=c.r2(f(r, "w")[k], b * f(r, "dp_ke_w")[k]))
    return out


def results():
    S = {r: load(r) for r in REYNOLDS if os.path.isdir(os.path.join(DUCT, r, "w"))}
    fit = pressure_gradient_fit(S)
    rows = [dict(row(r, *q), **fit[r]) for r, q in S.items()]
    c.save_table("duct.csv", rows)
    for q in rows:
        if q["exact_vs_dns"] > 0.2:
            print(f"  Re = {q['Re']}: the exact injection misses the DNS by {q['exact_vs_dns']:.2f} %, instead of 0.03 %: see 'Compiler' in README.md")
    for r, (D, s, k) in S.items():
        keep = {n: D[n] for n in ("C", "V", "half_width", "axis", "Ub", "nut", "tstar", "phi", "w", "U_exact", "p_exact", "U_w", "p_w")}
        np.savez_compressed(os.path.join(c.DATA, f"duct_{r}.npz"), repaired=repaired(D, s), **keep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["make"], ["results"]):
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
