#!/usr/bin/env python3
"""The tables of the paper, as text.

    python scripts/tables.py [--paper] [1 5 ...]      Tables I to VI and VIII to XI (Table VII lists the features)

Without --paper from your own runs (work/results), with --paper from the results of the paper (results/).
"""
import argparse
import os

import numpy as np
import pandas as pd

import common as c
import figures as F
import models
import tree_spread

ORDER = c.TRAIN + [c.VAL] + c.TEST                     # training, validation, held out
f2, f3 = "{:.2f}".format, "{:.3f}".format


def show(title, rows, columns):
    print("\n" + title)
    print(pd.DataFrame(rows, columns=columns).to_string(index=False))


def runs(column=None):
    d = F.table("injections.csv")
    d = d[(d["scheme"] == "first order") & (d["status"] == "converged")].set_index(["hill", "force"])
    return d[column] if column else d


def table1():
    d = F.table("references.csv")
    d = d[d["scheme"] == "first order"].set_index(["hill", "flow"])
    rows = [[c.alpha(s), f2(c.period(s))] + [f2(d.loc[(s, k), u]) for k in ("exact injection", "k-epsilon") for u in ("ux_dns", "uy_dns")]
            + [f2(d.loc[(s, k), "x_reat"]) for k in ("dns", "exact injection", "k-epsilon")] for s in c.HILLS if (s, "dns") in d.index]
    show("Table I. Errors against the DNS (%) and reattachment point", rows,
         ["alpha", "L/h", "exact Ux", "Uy", "k-eps Ux", "Uy ", "x_r DNS", "exact", "k-eps"])


def table2():
    d = F.table("split.csv")
    d = d[d["scheme"] == "first order"].set_index("hill")
    if "sigma_p_dns" not in d:
        d["sigma_p_dns"] = np.nan
    names = ["sigma_p_k_epsilon", "sigma_p_dns", "sigma_p_exact", "sigma_p_w", "r1", "r2", "matched", "gradient", "divergence_free", "cross_term"]
    show("Table II. Gradient content of the target", [[c.alpha(s)] + [(f3 if k < 4 else f2)(d.loc[s, n]) for k, n in enumerate(names)] for s in d.index],
         ["alpha", "k-eps", "DNS", "t*", "w", "r1", "r2", "matched", "s_grad", "s_w", "cross"])


MODEL_ROWS = [("SR", [f"sr{k}" for k in range(5)])] + [(models.MODELS[m][0], [m]) for m in
              ("sr_mean", "trees", "lasso", "pgrad_fit", "trees_p", "trees_w", "trees_p_w", "lasso_w", "lasso_P")]


def table3():
    d = F.table("scores.csv")
    d = d[d["cells"] == "trimmed"]
    rows = [[f"g{i}", name] + [f3(d[d["model"].isin(m) & (d["component"] == i) & (d["target"] == t) & d["hill"].isin(h)]["r2"].mean())
                               for t in ("t", "w") for h in (c.TRAIN, [c.VAL], c.TEST)] for i in (1, 2) for name, m in MODEL_ROWS]
    show("Table III. A priori R^2 on t* and on w", rows, ["", "model", "t*: train", "val.", "held-out", "w: train", "val. ", "held-out "])


def table4():
    e = runs("ux")
    ratio = lambda s, m: e[s, m + "Sol"] / e[s, "none"]                                # noqa: E731
    rows = [["No correction (%)"] + [f"{e[s, 'none']:.1f}" for s in ORDER]]
    seeds = {s: [ratio(s, f"sr{k}") for k in range(5)] for s in ORDER}
    rows.append(["SR seeds"] + [f"{min(v):.2f}-{max(v):.2f}" for v in seeds.values()])
    for m in ("sr_mean", "trees", "lasso", "pgrad_fit", "trees_p", "const_w", "trees_w", "trees_p_w", "lasso_w", "lasso_P"):
        rows.append([models.MODELS[m][0]] + [f2(ratio(s, m)) for s in ORDER])
    show("Table IV. Streamwise error divided by the error with no correction", rows, ["model"] + [f"{c.alpha(s)}" for s in ORDER])


def table5():
    d = runs()
    cell = lambda s, f: f"{d.loc[(s, f), 'ux']:.1f} / {d.loc[(s, f), 'uy']:.1f}" if (s, f) in d.index else "---"     # noqa: E731
    for s in ("1p0", "0p5"):
        D = F.hill_data(s)
        rows = [["Everywhere (no force)", len(D["C"])] + [cell(s, "none")] * 4 + [f2(d.loc[(s, "none"), "x_reat"])]]
        rows += [[name, int(c.region(r, D).sum()), cell(s, f"tStar_cut_{r}"), cell(s, f"tStarSol_cut_{r}"), cell(s, f"tStarSolD_cut_{r}"),
                  cell(s, f"curl_{r}"), f2(d.loc[(s, f"curl_{r}"), "x_reat"])] for r, name in c.REGIONS.items()]
        show(f"Table V. Removal from one region, errors of Ux / Uy (%), alpha = {c.alpha(s)}", rows,
             ["region", "cells", "t*", "w", "Perot's remainder", "curl", "x_r"])


def table6():
    d = F.table("duct.csv").set_index("Re").T
    fmt = {**dict.fromkeys(["k_epsilon_vs_dns"], "{:.1f}"), "k_epsilon_vs_dns_secondary": "{:.0f}", "exact_vs_dns_secondary": "{:.2f}",
           "peak_secondary_velocity": "{:.4f}", "w_vs_exact": "{:.4f}"}
    names = ["gradient", "flow_rate", "gradient_and_flow_rate", "driving", "divergence_free", "cross_term", "streamwise_part", "section_gradient_repaired",
             "section_cross_term_repaired", "peak_secondary_velocity", "k_epsilon_vs_dns", "k_epsilon_vs_dns_secondary", "exact_vs_dns",
             "exact_vs_dns_secondary", "w_vs_exact", "w_vs_exact_secondary"]
    show("Table VI. Square duct", [[n] + [fmt.get(n, "{:.3f}").format(v) for v in d.loc[n]] for n in names], ["Re"] + list(d.columns))


def table8():
    rows = []
    for name, cells in (("Trimmed (as reported)", "trimmed"), ("Untrimmed", "all"), ("Volume-weighted", "volume"), ("w on its own cells", "trimmed_w")):
        try:
            o = [F.outcomes(cells, u) for u in ("ux", "uy")]
        except KeyError:                               # an older scores.csv
            continue
        rows.append([name] + [f"{q[k].corr(q['ratio'], method='spearman'):+.2f}" for k in ("t", "w") for q in o])
    show("Table VIII. Rank correlation between score and error ratio, 75 runs", rows, ["scores", "on t*: Ux", "Uy", "on w: Ux", "Uy "])


def pairs(d, only_mean_field=False):
    """Two models at the same hill: how often does each score prefer the one with the smaller velocity error?
    Returns {kind of pair: (number, right on t*, right on w, pairs in which the second kind has the smaller error)}."""
    if only_mean_field:                                # symbolic regression once instead of six times
        d = d[~d["model"].str.fullmatch("sr[0-4]")]
    out = {}
    for name, a, b in (("t* against w", "t", "w"), ("both on t*", "t", "t"), ("both on w", "w", "w")):
        n = right_t = right_w = second = 0
        for _, q in d.groupby("hill"):
            A, B = (q[q["trained_on"] == k][["t", "w", "ratio"]].to_numpy() for k in (a, b))
            i, j = np.triu_indices(len(A), 1) if a == b else np.indices((len(A), len(B))).reshape(2, -1)
            better = B[j, 2] < A[i, 2]
            n, second = n + len(i), second + better.sum()
            right_t, right_w = right_t + ((B[j, 0] > A[i, 0]) == better).sum(), right_w + ((B[j, 1] > A[i, 1]) == better).sum()
        out[name] = n, right_t, right_w, second
    return out


def table_pairs():
    """The pairs of Sec. V C."""
    share = lambda k, n: f"{k} ({100 * k / n:.0f} %)"                                  # noqa: E731
    rows = []
    for text, cells, velocity, once in (("Ux", "trimmed", "ux", False), ("Uy", "trimmed", "uy", False), ("Ux, SR once", "trimmed", "ux", True),
                                        ("Ux, w on its own cells", "trimmed_w", "ux", False)):
        try:
            d = F.outcomes(cells, velocity)
        except KeyError:                               # an older scores.csv
            continue
        for name, (n, t, w, second) in pairs(d, once).items():
            rows.append([text, name, n, share(t, n), share(w, n), share(second, n) if name == "t* against w" else ""])
    show("Pairs of models at the same hill: the score prefers the one with the smaller velocity error", rows,
         ["error", "models trained", "pairs", "score on t*", "score on w", "model on w is better"])


def interval(d, n=4000):
    """95 % intervals of both rank correlations from resampling the models."""
    from scipy.stats import rankdata

    def rho(x, y):
        a, b = rankdata(x), rankdata(y)
        a, b = a - a.mean(), b - b.mean()
        size = np.sqrt((a * a).sum() * (b * b).sum())
        return (a * b).sum() / size if size else np.nan
    order = ["const_w", "lasso_P", "trees", "trees_p", "trees_p_w", "trees_w", "lasso", "lasso_w", "sr_mean", "sr0", "sr1", "sr2", "sr3", "sr4", "pgrad_fit"]
    parts = [d.loc[d["model"] == m, ["t", "w", "ratio"]].to_numpy().T for m in order if (d["model"] == m).any()]
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        t, w, ratio = np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))], axis=1)
        out.append((rho(t, ratio), rho(w, ratio)))
    out = np.array(out)
    return np.percentile(out[np.isfinite(out).all(1)], [2.5, 97.5], axis=0).T


def table9():
    d, rows = F.outcomes(), []
    new = ~d["hill"].isin(c.TRAIN)
    for name, k in (("All models", d["ratio"] > 0), ("Trained on t*", d["trained_on"] == "t"), ("  geometries not used in training", (d["trained_on"] == "t") & new),
                    ("Trained on w", d["trained_on"] == "w"), ("Held-out geometries, all models", d["hill"].isin(c.TEST))):
        q = d[k]
        rows.append([name, len(q)] + [f"{q[x].corr(q['ratio'], method='spearman'):+.2f} [{lo:+.2f}, {hi:+.2f}]" for x, (lo, hi) in zip(("t", "w"), interval(q))])
    show("Table IX. The same by group of runs, with 95 % intervals", rows, ["runs", "number", "score on t*", "score on w"])
    table_pairs()


def table10():
    e, names = runs("ux"), {"": "As reported", "_200": "200 iterations", "_800": "800 iterations, rate 0.04", "_depth4": "Depth 4", "_depth8": "Depth 8",
                            "_trim_t": "Trimmed on |g|", "_no_trim": "No trimming"}
    rows = [[n] + [f2(e[s, f"{m}{v}Sol"] / e[s, "none"]) for m in ("trees_w", "trees_p_w") for s in models.VARIANT_HILLS] for v, n in names.items()]
    show("Table X. Spread of the trees trained on w: error ratio", rows, ["variant", "0.5", "1.2", "1.5", "with grad p: 0.5", "1.2 ", "1.5 "])
    try:
        spread = F.table("tree_spread.csv")
    except F.Skip:
        return
    print("\nThe same for all trees, trained again ten times")
    tree_spread.summary(spread)


def table11():
    d = F.table("second_solver_edges.csv")
    q = d.assign(upper_edge=[f"{float(b):.2f}h" if b != "separation" else "Separation region" for b in d["upper_edge"]])
    q = q.pivot(index="upper_edge", columns="hill", values="ux")[[s for s in c.HILLS if s in set(d["hill"])]]
    show("Table XI. Curl removed from the outer flow, by the distance of its upper edge from the upper wall: Ux error (%)",
         [[k] + [f"{v:.1f}" for v in r] for k, r in q.iterrows()], ["upper edge"] + [f"{c.alpha(s)}" for s in q.columns])


if __name__ == "__main__":
    TABLES = {int(k[5:]): v for k, v in globals().items() if k.startswith("table") and k[5:].isdigit()}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="*", type=int, choices=list(TABLES) + [[]], metavar="number")
    ap.add_argument("--paper", action="store_true", help="the results of the paper")
    args = ap.parse_args()
    if args.paper:
        c.DATA, c.RESULTS = os.path.join(c.REPO, "data"), os.path.join(c.REPO, "results")
    for n in args.tables or TABLES:
        try:
            TABLES[n]()
        except (F.Skip, KeyError) as why:
            print(f"\nTable {n} left out: {why}")
