#!/usr/bin/env python3
"""The figures of the paper.

    python scripts/figures.py [--paper] [fig01 fig08 ...]         default: every figure whose data exist

Without --paper the figures come from your own runs (work/data, work/results) and go to work/figures. With --paper they
are drawn from the results of the paper in data/ and results/ and go to figures/. The circles of the DNS need the toolkit
(velocity, Fig. 3) and dns_pressure.npz (pressure, Fig. 2), which dns.py makes; without them they are left out.

    fig01  split of the target at alpha = 1.0             fig07  models trained on t* and on w
    fig02  pressure along the lower wall                  fig08  regional sensitivity
    fig03  velocity profiles at alpha = 1.0               fig09  where the trees trained on w help
    fig04  t* and w against the pressure gradient         fig10  square duct at Re = 3500
    fig05  a priori scores                                fig11  the seven regions
    fig06  a priori scores against a posteriori errors
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import matplotlib.tri as mtri                         # noqa: E402
from matplotlib import font_manager                   # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, PowerNorm   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402

import common as c                                    # noqa: E402
import models                                         # noqa: E402

OUT = os.path.join(c.WORK, "figures")
# one colour per quantity in all figures, checked for colour-vision deficiency
INK, INK2, GRID, AXIS, SOLID = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dedede"
RAW, SOL, CURL, MODEL, KEPS = "#f47230", "#257de0", "#b03a8c", "#f2a600", "#9c9c9c"
VIOLET, GREEN, RED, GREY = "#6a4ce2", "#008a17", "#ec4647", "#4d4d4d"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
WIDTH = 6.5                                            # inches: the figures are printed at this size, with text of 8.5 pt
KE = r"$k$–$\varepsilon$"
LINES = {"DNS": dict(color=INK, lw=1.0), KE: dict(color=KEPS, lw=1.0), "exact injection": dict(color=RAW, lw=1.8),
         "divergence-free injection": dict(color=SOL, lw=1.0, dashes=(4, 2))}
FONT = "Liberation Sans"                               # same widths as Arial; without it, matplotlib's own font is used
TEXT = 8.5
SANS = FONT if any(f.name == FONT for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": [SANS, "DejaVu Sans"], "font.size": TEXT, "axes.labelsize": TEXT, "axes.titlesize": TEXT, "legend.fontsize": TEXT,
    "xtick.labelsize": TEXT, "ytick.labelsize": TEXT, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
    "grid.linewidth": 0.5, "legend.frameon": False, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": SANS + ":italic", "mathtext.bf": SANS + ":bold", "mathtext.cal": SANS,
    "mathtext.fallback": "stixsans",
    "axes.titlelocation": "left", "axes.titlepad": 3})


class Skip(Exception):
    """The data for a figure are not there yet."""


# ------------------------------------------------------------------------------------------ data and helpers
def exists(path):
    if not os.path.exists(path):
        raise Skip(f"{path} not found")
    return path


def hill_data(s):
    exists(os.path.join(c.DATA, f"hill_{s}.npz"))
    D = c.data(s)
    D["wall"] = np.minimum(D["d_lower"], D["d_upper"])
    return D


def solution(s):
    d = dict(np.load(exists(os.path.join(c.DATA, f"solution_{s}.npz"))))
    if "U_w" not in d:
        raise Skip(f"the run {s}_tStarSol has not finished")
    return d


def table(name):
    return pd.read_csv(exists(os.path.join(c.RESULTS, name)))


def errors():
    """Streamwise error of every converged first-order run: index (hill, force)."""
    d = table("injections.csv")
    return d[(d["scheme"] == "first order") & (d["status"] == "converged")].set_index(["hill", "force"])["ux"]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=600, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"  {name}.pdf")


def top_legend(fig, handles, labels, ncol):
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol)


def role(s):
    return "training" if s in c.TRAIN else "validation" if s == c.VAL else "held out"


def label(s):
    return rf"$\alpha$ = {c.alpha(s):.1f} ({role(s)})"


def minus(text):
    return text.replace("-", "\u2212")


def wall_fitted(D):
    """Triangles between the cell centres in wall-fitted coordinates (x, row number), where the mesh is close to a square
    lattice, and the map that takes a point (x, y) there."""
    (x, y), (xr, yr) = D["C"].T, D["C"][D["row"]].T
    top, rows = y.max(), len(x) / len(xr)
    eta = lambda x, y: (y - np.interp(x, xr, yr)) / (top - np.interp(x, xr, yr))       # noqa: E731
    knots = np.unique(np.quantile(eta(x, y), np.linspace(0, 1, max(int(rows / 4), 2) + 1)))
    to = lambda x, y: (np.asarray(x) / np.median(np.diff(xr)), np.interp(eta(x, y), knots, np.linspace(0, rows, len(knots))))   # noqa: E731
    return mtri.Triangulation(*to(x, y)), to


def triangles(D):
    return mtri.Triangulation(*D["C"].T, triangles=wall_fitted(D)[0].triangles)


def hill(ax, D, s):
    x, y = D["C"][D["row"]].T
    ax.fill_between(x, -1.0, y, color=SOLID, lw=0, zorder=3)
    ax.plot(x, y, color=AXIS, lw=0.6, zorder=4)
    ax.set_xlim(0, c.period(s))
    ax.set_ylim(y.min() - 0.04, D["C"][:, 1].max() + 0.02)
    ax.set_aspect("equal")


# ------------------------------------------------------------------------------------------ Figs. 1 to 4: fields
def fig01(s="1p0"):
    D = hill_data(s)
    size = lambda f: np.linalg.norm(f, axis=1) / c.FORCE                               # noqa: E731
    parts = [(r"(a) $|\mathbf{t}^{*}|$, as injected", size(D["tstar"])), (r"(b) $|\nabla\phi|$, its gradient part", size(D["tstar"] - D["w"])),
             (r"(c) $|\mathbf{w}|$, its divergence-free part", size(D["w"]))]
    tri, top = triangles(D), np.percentile(parts[0][1][D["wall"] > 0.05], 99)
    panel = (WIDTH - 1.1) * (D["C"][:, 1].max() + 0.06) / c.period(s)
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3 * panel + 0.95), sharex=True, constrained_layout=True)
    for ax, (title, v) in zip(axes, parts):
        im = ax.tripcolor(tri, np.minimum(v, top), shading="gouraud", cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=top), rasterized=True)
        hill(ax, D, s)
        ax.set_ylabel(r"$y/h$")
        ax.set_title(title)
    axes[-1].set_xlabel(r"$x/h$")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, aspect=35, extend="max", pad=0.02)
    cb.set_label(r"magnitude / $(U_\mathrm{b}^{2}/h)$, square-root scale")
    cb.outline.set_visible(False)
    save(fig, "fig01_split")


def fig02():
    dns = os.path.join(c.DATA, "dns_pressure.npz")
    dns = np.load(dns) if os.path.exists(dns) else {}
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.3), sharey=True, constrained_layout=True)
    for ax, s, letter in zip(axes, c.HILLS, "abcde"):
        D, S = hill_data(s), solution(s)
        k, x = D["row"], D["C"][D["row"], 0]
        for name, p in ((KE, D["p_ke"][k]), ("exact injection", S["p_exact"][k]), ("divergence-free injection", S["p_w"][k])):
            ax.plot(x, (p - p.mean()) / c.UB ** 2, label=name, **LINES[name])
        if f"row_{s}" in dns:
            p = dns[f"row_{s}"].astype(float)
            ax.plot(x[::3], (p - p.mean())[::3], ls="none", marker="o", ms=2.2, mfc="white", mec=INK, mew=0.6, label="DNS", zorder=10)
        ax.axhline(0, color=AXIS, lw=0.5, zorder=0)
        ax.grid(axis="y")
        ax.set_xlim(0, x.max())
        ax.set_xticks([0, 3, 6, 9][:4 if x.max() > 9 else 3])
        ax.set_title(rf"({letter}) $\alpha$ = {c.alpha(s):.1f}")
        ax.set_xlabel(r"$x/h$")
    axes[0].set_ylabel(r"$(p - \langle p\rangle)\,/\,U_\mathrm{b}^{2}$")
    top_legend(fig, *axes[0].get_legend_handles_labels(), ncol=4)
    save(fig, "fig02_pressure")


def fig03(s="1p0"):
    D, S = hill_data(s), solution(s)
    U = {KE: D["U_ke"], "exact injection": S["U_exact"], "divergence-free injection": S["U_w"]}
    for path in (os.path.join(c.case_dir(s), "0", "Udns"), os.path.join(c.TOOLKIT, "data", "periodic-hills", s, "0", "Udns")):
        if os.path.exists(path):
            U = {"DNS": c.read_field(path), **U}
            break
    tri, to = wall_fitted(D)
    (xr, yr), top, L = D["C"][D["row"]].T, D["C"][:, 1].max(), c.period(s)
    stations = [0.5] + list(range(1, int(L)))
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2 * (WIDTH - 0.55) * (top + 0.06) / (L + 0.6) + 1.05), sharex=True, constrained_layout=True)
    for i, (ax, name) in enumerate(zip(axes, ("U_x", "U_y"))):
        f = {n: mtri.LinearTriInterpolator(tri, v[:, i] / c.UB) for n, v in U.items()}
        lines = [(x, np.linspace(np.interp(x, xr, yr), top, 240)) for x in stations]
        peak = max(np.nanmax(np.abs(next(iter(f.values()))(*to(np.full(240, x), y)))) for x, y in lines)
        scale = 0.9 / peak
        digit = 10 ** np.floor(np.log10(scale))
        scale = np.floor(scale / digit) * digit                                        # one significant digit
        for k, n in enumerate(U):
            for j, (x, y) in enumerate(lines):
                v = f[n](*to(np.full(240, x), y))
                ok = ~np.ma.getmaskarray(v)
                xv, yv = x + scale * np.asarray(v)[ok], y[ok]
                if n == "DNS":
                    ax.plot(xv[::12], yv[::12], ls="none", marker="o", ms=2.4, mfc="white", mec=INK, mew=0.6, label=n if j == 0 else None, zorder=10)
                else:
                    ax.plot(xv, yv, label=n if j == 0 else None, zorder=5 + k, **LINES[n])
        for x in stations:
            ax.axvline(x, color=GRID, lw=0.5, zorder=0)
        hill(ax, D, s)
        ax.set_xlim(0, L + 0.6)
        ax.set_ylabel(r"$y/h$")
        ax.set_title(f"({'ab'[i]})" + rf" $x/h + {scale:g}\,{name}/U_\mathrm{{b}}$")
    axes[-1].set_xlabel(r"$x/h$")
    top_legend(fig, *axes[0].get_legend_handles_labels(), ncol=4)
    save(fig, "fig03_profiles")


def fig04():
    P, r = {k: [] for k in ("x", "t", "w")}, {"t": [], "w": []}
    for s in c.HILLS:
        D = hill_data(s)
        k = D["wall"] > 0.5
        for q, f in (("x", "dp_ke"), ("t", "tstar"), ("w", "w")):
            P[q].append(c.to_frame(D, D[f])[k])
        for q in r:
            r[q].append([np.corrcoef(P[q][-1][:, i], P["x"][-1][:, i])[0, 1] for i in range(2)])
    P, r = {k: np.concatenate(v) for k, v in P.items()}, {k: np.array(v) for k, v in r.items()}
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.6), constrained_layout=True)
    for i in range(2):
        lim = max(np.percentile(np.abs(P[q][:, i]), 99) for q in ("x", "t"))
        for j, (q, name) in enumerate((("t", r"$\mathbf{t}^{*}$"), ("w", r"$\mathbf{w}$"))):
            ax = axes[j, i]
            hb = ax.hexbin(P["x"][:, i], P[q][:, i], gridsize=55, bins="log", mincnt=1, cmap=BLUES, extent=(-lim, lim, -lim, lim), linewidths=0,
                           rasterized=True)
            ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.text(0.03, 0.97, minus(f"r = {r[q][:, i].min():.2f} to {r[q][:, i].max():.2f}\nover {len(c.HILLS)} geometries"), transform=ax.transAxes,
                    va="top", color=INK)
            ax.set_title(f"({'abcd'[2 * j + i]}) {name}, " + ("cross-stream" if i else "streamwise"))
            ax.set_xlabel(rf"$\hat{{e}}_{i + 1}\cdot\nabla p_{{k\varepsilon}}\,/\,(U_\mathrm{{b}}^{{2}}/h)$")
            ax.set_ylabel(rf"$\hat{{e}}_{i + 1}\cdot$" + name + r"$\,/\,(U_\mathrm{b}^{2}/h)$")
    cb = fig.colorbar(hb, ax=axes, shrink=0.6, aspect=30, pad=0.02)
    cb.set_label("cells per bin, all geometries (log scale)")
    cb.outline.set_visible(False)
    save(fig, "fig04_pressure_gradient")


# ------------------------------------------------------------------------------------------ Figs. 5 to 7: models
def fig05():
    d = table("scores.csv")
    d = d[(d["cells"] == "trimmed") & d["hill"].isin(c.TEST)]
    groups = [("SR, 5 seeds", [f"sr{k}" for k in range(5)]), ("SR, mean field", ["sr_mean"]), ("boosted trees", ["trees"]),
              (r"trees, $\nabla p$ inputs", ["trees_p"]), ("lasso", ["lasso"]), ("pressure-gradient fit", ["pgrad_fit"])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.36 * len(groups) + 0.95), sharex=True, sharey=True, constrained_layout=True)
    y, low = np.arange(len(groups))[::-1], 0.0
    for ax, i in zip(axes, (1, 2)):
        for off, target, color, name in ((0.19, "t", RAW, r"$\mathbf{t}^{*}$ as injected"), (-0.19, "w", SOL, r"divergence-free part $\mathbf{w}$")):
            v = [d[d["model"].isin(m) & (d["component"] == i) & (d["target"] == target)]["r2"].mean() for _, m in groups]
            ax.barh(y + off, v, height=0.36, color=color, label=name, zorder=3)
            low = min(low, min(v))
        ax.axvline(0, color=INK2, lw=0.6, zorder=4)
        ax.grid(axis="x", zorder=0)
        ax.set_yticks(y, [g for g, _ in groups])
        ax.tick_params(axis="y", length=0)
        ax.set_title(r"(a) streamwise, $g_1$" if i == 1 else r"(b) cross-stream, $g_2$")
        ax.set_xlabel(r"held-out $R^{2}$ ($\alpha$ = 0.5 and 1.5)")
    axes[0].set_xlim(min(-0.45, low - 0.05), 0.6)
    top_legend(fig, *axes[0].get_legend_handles_labels(), ncol=2)
    save(fig, "fig05_apriori")


def outcomes(cells="trimmed", velocity="ux"):
    """One row per model and hill: scores on t* and w (mean of both components), and the velocity error with the model
    everywhere divided by the error with no force. With cells "trimmed_w" only the score on w is taken there."""
    q = table("scores.csv")
    q = q[q["cells"] == np.where((cells == "trimmed_w") & (q["target"] == "t"), "trimmed", cells)]
    q = q.groupby(["model", "hill", "target"])["r2"].mean().unstack()
    d = table("injections.csv")
    e = d[(d["scheme"] == "first order") & (d["status"] == "converged")].set_index(["hill", "force"])[velocity]
    rows = [dict(model=m, hill=s, t=q.loc[(m, s), "t"], w=q.loc[(m, s), "w"], ratio=e[s, m + "Sol"] / e[s, "none"], trained_on=on)
            for m, (_, on) in models.MODELS.items() for s in c.HILLS if (s, m + "Sol") in e.index and (s, "none") in e.index]
    if not rows:
        raise Skip("no model run has finished yet")
    return pd.DataFrame(rows)


# marker styles of Fig. 6: one colour per model family, filled if trained on t*
STYLE = {**{f"sr{k}": ("SR, one seed", VIOLET, "o", 22) for k in range(5)}, "sr_mean": ("SR, mean field", VIOLET, "p", 70),
         "lasso": ("lasso", GREEN, "D", 34), "pgrad_fit": ("pressure-gradient fit", GREY, "^", 55), "trees": ("boosted trees", RED, "s", 42),
         "trees_p": (r"trees, $\nabla p$ inputs", RED, "P", 52), "trees_w": (r"trees, on $\mathbf{w}$", RED, "s", 48),
         "trees_p_w": (r"trees, $\nabla p$ inputs, on $\mathbf{w}$", RED, "P", 60), "lasso_w": (r"lasso, on $\mathbf{w}$", GREEN, "D", 40),
         "lasso_P": (r"lasso, through $P$, on $\mathbf{w}$", GREEN, "v", 58), "const_w": (r"constant force (mean of $\mathbf{w}$)", GREY, "h", 60)}
RATIO_TICKS = ([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])


def fig06():
    d = outcomes()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True, constrained_layout=True)
    seen = {}
    for ax, k, title in ((axes[0], "t", r"(a) score on $\mathbf{t}^{*}$ as injected"), (axes[1], "w", r"(b) score on its divergence-free part $\mathbf{w}$")):
        ax.axhline(1, color=INK2, lw=0.7, zorder=1)
        for m, (name, color, marker, size) in STYLE.items():
            q, filled = d[d["model"] == m], models.MODELS[m][1] == "t"
            seen[name] = ax.scatter(q[k], q["ratio"], marker=marker, s=size, zorder=3, facecolor=color if filled else "white",
                                    edgecolor="white" if filled else color, linewidth=0.5 if filled else 1.3)
        ax.set_yscale("log")
        ax.set_yticks(*RATIO_TICKS)
        ax.minorticks_off()
        ax.set_ylim(0.28, 7.5)
        ax.grid(zorder=0)
        ax.set_title(f"{title}\n      rank correlation {minus(format(d[k].corr(d['ratio'], method='spearman'), '+.2f'))}")
        ax.set_xlabel(r"a priori $R^{2}$, mean of $g_1$ and $g_2$")
    axes[1].text(axes[1].get_xlim()[1], 1.06, "no correction ", color=INK, va="bottom", ha="right")
    axes[0].set_ylabel("streamwise error, model everywhere,\nrelative to no correction (log scale)")
    top_legend(fig, list(seen.values()), list(seen), ncol=3)
    save(fig, "fig06_apriori_vs_aposteriori")


def fig07():
    d = outcomes()
    rows = [("sr_mean", "SR, mean field"), ("trees", "boosted trees"), ("trees_p", r"boosted trees, $\nabla p$ inputs"), ("lasso", "lasso"),
            ("pgrad_fit", "pressure-gradient fit"), None, ("trees_w", "boosted trees"), ("trees_p_w", r"boosted trees, $\nabla p$ inputs"), ("lasso_w", "lasso"),
            ("lasso_P", "lasso, through the projection"), None, ("const_w", "constant force")]
    y, at = {}, 0.0
    for r in rows:
        if r:
            y[r[0]] = at
        at -= 1.0 if r else 0.45
    color = {m: GREY if m == "const_w" else SOL if models.MODELS[m][1] == "w" else RAW for m in y}
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 0.27 * len(y) + 1.35), sharey=True, constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.35]})
    v = d[d["hill"].isin(c.TEST)].groupby("model")["w"].mean()
    low, high = min(v[list(y)].min(), 0), v[list(y)].max()
    for m, q in y.items():
        left.barh(q, v[m], height=0.62, color=color[m], zorder=3)
        left.text(v[m] + (0.02 if v[m] >= 0 else -0.02) * (high - low), q, minus(f"{v[m]:.2f}"), va="center", ha="left" if v[m] >= 0 else "right",
                  color=INK)
    left.axvline(0, color=INK2, lw=0.6, zorder=4)
    left.set_xlim(low - 0.32 * (high - low), high + 0.27 * (high - low))
    left.set_xlabel(r"held-out $R^{2}$ on $\mathbf{w}$")
    left.set_title("(a) a priori")
    marks = {"0p5": ("o", 26, 0.2), "1p2": ("^", 30, 0.0), "1p5": ("s", 22, -0.2)}
    for m, q in y.items():
        e = d[d["model"] == m].set_index("hill")["ratio"]
        right.plot([e[list(marks)].min(), e[list(marks)].max()], [q, q], color=color[m], lw=1.0, alpha=0.4, zorder=2)
        for s, (marker, size, off) in marks.items():
            right.scatter(e[s], q + off, marker=marker, s=size, color=color[m], edgecolor="white", linewidth=0.5, zorder=3)
    right.axvline(1, color=INK2, lw=0.7, zorder=1)
    right.set_xscale("log")
    right.set_xticks(*RATIO_TICKS)
    right.minorticks_off()
    right.set_xlabel("error / error with no correction (log scale)")
    right.set_title("(b) a posteriori")
    left.set_yticks(list(y.values()), [r[1] for r in rows if r])
    for ax in (left, right):
        ax.grid(axis="x", zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(min(y.values()) - 0.6, 0.6)
    handles = [Patch(color=RAW), Patch(color=SOL)] + [Line2D([], [], marker=k[0], ls="", ms=5.5, color=INK2, markeredgecolor="white") for k in marks.values()]
    top_legend(fig, handles, [r"trained on $\mathbf{t}^{*}$", r"trained on $\mathbf{w}$"] + [label(s) for s in marks], ncol=3)
    save(fig, "fig07_training_on_w")


# ------------------------------------------------------------------------------------------ Figs. 8 and 9: regions
def region_bars(name, series, rank):
    """One panel per hill. series: (label, colour, name of the force with {} for the region, force for "everywhere", draw
    the range over the placements of the edges?). Regions ranked by the mean error of one series over the hills."""
    e = errors()
    hills = c.TRAIN + [c.VAL] + c.TEST
    get = lambda s, f: e.get((s, f), np.nan)                                           # noqa: E731
    order = sorted(c.REGIONS, key=lambda r: -np.nansum([get(s, series[rank][2].format(r)) for s in hills]))
    n, k = len(order) + 1, len(series)
    if not np.isfinite([get(s, series[rank][2].format(r)) for s in hills for r in order]).any():
        raise Skip("the regional runs have not finished")
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 0.27 * n * k / 2 + 1.5), sharex=True, sharey=True, constrained_layout=True)
    top, h = 0.0, 0.8 / k
    for ax, s, letter in zip(axes, hills, "abcde"):
        for i, (text, color, force, everywhere, edges) in enumerate(series):
            y = np.arange(n)[::-1] + 0.4 - h * (i + 0.5)
            v = [get(s, everywhere)] + [get(s, force.format(r)) for r in order]
            ax.barh(y, v, height=h * 0.88, color=color, label=text, zorder=3)
            top = np.nanmax([top, *v])
            if edges:
                for r, q in zip(order, y[1:]):
                    span = [get(s, force.format(r + m)) for m in c.EDGES]
                    ax.plot([min(span), max(span)], [q, q], color=INK, lw=0.8, solid_capstyle="butt", zorder=4)
                    top = np.nanmax([top, *span])
        ax.axhline(n - 1.5, color=AXIS, lw=0.5)
        ax.grid(axis="x", zorder=0)
        ax.set_yticks(np.arange(n)[::-1], ["Everywhere"] + [c.REGIONS[r] for r in order])
        ax.tick_params(axis="y", length=0)
        ax.set_title(rf"({letter}) $\alpha$ = {c.alpha(s):.1f}" + f"\n      {role(s)}")
    axes[0].set_xlim(0, 1.05 * top)
    axes[0].set_ylim(-0.6, n - 0.4)
    fig.supxlabel(r"$U_x$ error relative to the exact injection (%)", fontsize=TEXT)
    top_legend(fig, *axes[0].get_legend_handles_labels(), ncol=min(k, 2))
    save(fig, name)


def fig08():
    region_bars("fig08_regions", [(r"$\mathbf{t}^{*}$ set to zero in the region", RAW, "tStar_cut_{}", "none", False),
                                  (r"its divergence-free part $\mathbf{w}$ set to zero", SOL, "tStarSol_cut_{}", "none", False),
                                  ("its curl set to zero", CURL, "curl_{}", "none", True)], rank=2)


def fig09():
    region_bars("fig09_trees_by_region", [(r"curl of $\mathbf{t}^{*}$ set to zero in the region", CURL, "curl_{}", "none", True),
                                          (r"curl there taken from the trees trained on $\mathbf{w}$", MODEL, "curl_trees_{}", "trees_wSol", True)], rank=0)


# ------------------------------------------------------------------------------------------ Figs. 10 and 11
def fig10(r="3500"):
    D = dict(np.load(exists(os.path.join(c.DATA, f"duct_{r}.npz"))))
    k = [i for i in range(3) if i != int(D["axis"])]
    t, w = (D[n][D["repaired"]][:, k] / (D["Ub"] ** 2 / D["half_width"]) for n in ("tstar", "w"))
    parts = [(r"(a) $\mathbf{t}^{*}$, cross-section part", t), ("(b) its gradient part", t - w), ("(c) its divergence-free part", w)]
    _, first, inv = np.unique(np.round(D["C"] / D["half_width"] / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()                                  # cells above each other in the streamwise direction are averaged
    tri = mtri.Triangulation(*(D["C"][first] / D["half_width"]).T)
    top = np.percentile(np.linalg.norm(t, axis=1), 99)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15), constrained_layout=True)
    for ax, (title, f) in zip(axes, parts):
        v = np.bincount(inv, weights=np.linalg.norm(f, axis=1)) / np.bincount(inv)
        im = ax.tripcolor(tri, np.minimum(v, top), shading="gouraud", cmap=BLUES, norm=PowerNorm(0.5, vmin=0, vmax=top), rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
    cb = fig.colorbar(im, ax=axes, shrink=0.9, aspect=25, extend="max", pad=0.02)
    cb.set_label(r"magnitude / $(U_\mathrm{b}^{2}/a)$")
    cb.outline.set_visible(False)
    save(fig, "fig10_duct")


def fig11(s="1p0"):
    D = hill_data(s)
    tri = triangles(D)
    fig, axes = plt.subplots(4, 2, figsize=(WIDTH, 5.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, r, letter in zip(axes.flat, ("outer-flow", "reattachment", "windward", "separation", "recirc-core", "near-wall", "shear-layer"), "abcdefg"):
        k = c.region(r, D)
        ax.tripcolor(tri, k.astype(float), shading="flat", cmap=ListedColormap(["#f4f4f4", SOL]), norm=BoundaryNorm([0, 0.5, 1], 2), rasterized=True)
        hill(ax, D, s)
        ax.set_title(f"({letter}) {c.REGIONS[r]}, {k.sum()} cells")
    axes[-1, 1].axis("off")
    axes[-1, 1].text(0, 0.5, f"{label(s)}\n{len(D['C'])} cells.\nThe regions overlap.", transform=axes[-1, 1].transAxes, va="center", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y/h$")
    axes[-1, 0].set_xlabel(r"$x/h$")
    axes[-2, 1].tick_params(axis="x", labelbottom=True)
    save(fig, "fig11_region_map")


if __name__ == "__main__":
    FIGURES = {f: g for f, g in globals().items() if f.startswith("fig") and f[3:].isdigit()}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", metavar="figure", help=" ".join(FIGURES))
    ap.add_argument("--paper", action="store_true", help="draw the results of the paper")
    args = ap.parse_args()
    if args.paper:
        c.DATA, c.RESULTS, OUT = (os.path.join(c.REPO, d) for d in ("data", "results", "figures"))
    if set(args.figures) - set(FIGURES):
        sys.exit(f"unknown figure: choose from {' '.join(FIGURES)}")
    for name in args.figures or FIGURES:
        try:
            FIGURES[name]()
        except Skip as why:
            print(f"  {name} left out: {why}")
