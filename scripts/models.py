#!/usr/bin/env python3
"""Step 2: the models and their scores.

    python scripts/models.py train [hill set]    fit all models, write their forces to 0/ of the base cases
    python scripts/models.py scores              a priori R^2 on t* and on its divergence-free part -> scores.csv
    python scripts/models.py names [hill]        names of the model forces at a hill

"hill set" is empty, or so2 for the cases with second-order convection (trees only). With MTF_PAPER_TREES=1 the forces of
the trees are not trained but taken from data/tree_forces_<hill>.npz, the ones used in the paper.

Every model predicts the components g1, g2 of a force in the frame of the k-epsilon velocity. Models are trained at
alpha = 0.8 and 1.0, on the cells where the magnitude of the target is below its 99th percentile; alpha = 1.2 selects
hyper-parameters; alpha = 0.5 and 1.5 are held out.
"""
import csv
import itertools
import os
import re
import sys
import warnings

import numpy as np

import common as c

# name: (label, target it was trained on)
MODELS = {**{f"sr{k}": (f"SR, seed {k}", "t") for k in range(5)},
          "sr_mean": ("SR, mean field", "t"), "trees": ("Gradient-boosted trees", "t"), "lasso": ("Lasso", "t"),
          "pgrad_fit": ("Pressure-gradient fit", "t"), "trees_p": ("Trees + grad p", "t"),
          "const_w": ("Constant force (mean of w)", "w"), "trees_w": ("Trees, trained on w", "w"),
          "trees_p_w": ("Trees + grad p, on w", "w"), "lasso_w": ("Lasso, trained on w", "w"),
          "lasso_P": ("Lasso, through P", "w")}
TREES = dict(max_iter=400, learning_rate=0.08, max_depth=6)
SETTINGS = {"200": dict(TREES, max_iter=200), "800": dict(TREES, max_iter=800, learning_rate=0.04),
            "depth4": dict(TREES, max_depth=4), "depth8": dict(TREES, max_depth=8)}
TRIMMING = {"trim_t": "t", "no_trim": None}             # cells left out by the size of t* instead of w, or not at all
VARIANTS = [f"{m}_{v}" for m in ("trees_w", "trees_p_w") for v in (*SETTINGS, *TRIMMING)]     # Table X
VARIANT_HILLS = ["0p5", "1p2", "1p5"]
SELECTED = os.environ.get("MTF_EXPRESSIONS", os.path.join(c.REPO, "data", "symbolic_regression", "selected.csv"))


class Hills:
    """Features and targets of all hills."""

    def __init__(self, suffix=""):
        self.D = {s: c.data(s + suffix) for s in c.HILLS}
        used = [i for i, q in enumerate(self.D["1p0"]["names"]) if q not in ("q3", "q8", "q10")]
        self.names = [str(self.D["1p0"]["names"][i]) for i in used]
        self.X = {s: d["X"][:, used] for s, d in self.D.items()}
        self.y = {k: {s: c.to_frame(d, d[f]) for s, d in self.D.items()} for k, f in (("t", "tstar"), ("w", "w"))}
        self.gradp = {s: -c.to_frame(d, d["dp_ke"]) for s, d in self.D.items()}        # c1, c2
        self.Xp = {s: np.column_stack([self.X[s], self.gradp[s]]) for s in self.D}

    def training(self, X, target, i, trim="same"):
        """Inputs and component i of the target on the training cells."""
        trim = target if trim == "same" else trim
        keep = {s: c.trimmed(self.y[trim][s][:, i]) if trim else slice(None) for s in c.TRAIN}
        return np.concatenate([X[s][keep[s]] for s in c.TRAIN]), np.concatenate([self.y[target][s][keep[s], i] for s in c.TRAIN])


# ------------------------------------------------------------------------------------------ the models
def trees(H, X, target, settings=TREES, trim="same"):
    from sklearn.ensemble import HistGradientBoostingRegressor
    fits = [HistGradientBoostingRegressor(**settings, early_stopping=False, random_state=0).fit(*H.training(X, target, i, trim))
            for i in range(2)]
    return {s: np.stack([m.predict(X[s]) for m in fits], 1) for s in c.HILLS}


def library(X):
    """42 terms: the features, their squares, pairwise products and hyperbolic tangents."""
    pairs = [X[:, i] * X[:, j] for i, j in itertools.combinations(range(X.shape[1]), 2)]
    return np.hstack([X, X ** 2, np.stack(pairs, 1), np.tanh(X)])


def lasso(H, target):
    """Penalty chosen on the validation hill."""
    from sklearn.linear_model import Lasso
    out = {s: np.empty((len(H.X[s]), 2)) for s in c.HILLS}
    for i in range(2):
        X, y = H.training(H.X, target, i)
        A = library(X)
        mean, std = A.mean(0), A.std(0) + 1e-12
        yv = H.y[target][c.VAL][:, i]
        k = c.trimmed(yv)
        fits = [Lasso(alpha=a, max_iter=50000, precompute=True).fit((A - mean) / std, y) for a in np.logspace(-5, -1, 25)]
        best = max(fits, key=lambda m: c.r2(yv[k], m.predict((library(H.X[c.VAL][k]) - mean) / std)))
        print(f"  lasso on {target}, component {i + 1}: penalty {best.alpha:.2g}, {np.count_nonzero(best.coef_)} of 42 terms")
        for s in c.HILLS:
            out[s][:, i] = best.predict((library(H.X[s]) - mean) / std)
    return out


def pressure_gradient_fit(H):
    """g_i = a_i + b_i c_i with the k-epsilon pressure gradient, clipped to its 1st and 99th percentiles."""
    out = {s: np.empty((len(H.X[s]), 2)) for s in c.HILLS}
    for i in range(2):
        x, y = H.training(H.gradp, "t", i)
        low, high = np.percentile(x[:, i], [1, 99])
        b, a = np.polyfit(np.clip(x[:, i], low, high), y, 1)
        print(f"  pressure-gradient fit: g{i + 1} = {a:+.3f} {b:+.3f} c{i + 1}")
        for s in c.HILLS:
            out[s][:, i] = a + b * np.clip(H.gradp[s][:, i], low, high)
    return out


def constant(H):
    g = np.array([[H.training(H.X, "w", i)[1].mean() for i in range(2)]])
    print(f"  constant force: g1 = {g[0, 0]:+.4f}, g2 = {g[0, 1]:+.4f}")
    return {s: np.repeat(g, len(H.X[s]), 0) for s in c.HILLS}


def expression(text, names):
    """An expression of PySR as a function of the feature matrix."""
    for i, q in enumerate(names):
        text = re.sub(rf"\b{q}\b", f"X[:, {i}]", text)
    f = eval("lambda X: " + text, {"square": np.square, "tanh": np.tanh})
    return lambda X: np.broadcast_to(np.asarray(f(X), float), (len(X),))


def symbolic(H):
    """The five pairs of expressions selected on the validation hill (see symbolic_regression.py)."""
    with open(SELECTED, newline="") as fh:
        text = {(r["component"], int(r["seed"])): r["expression"] for r in csv.DictReader(fh)}
    with np.errstate(all="ignore"):
        return {f"sr{k}": {s: np.stack([expression(text[g, k], H.names)(H.X[s]) for g in ("g1", "g2")], 1) for s in c.HILLS}
                for k in range(5)}


def lasso_through_projection(H):
    """Lasso over the constant and the 42 terms for g1 and g2 together, fitted to w after every term has been split:
    the coefficients see only the divergence-free part of each term."""
    from sklearn.linear_model import lasso_path
    from mesh import Mesh, Split
    terms, P, W, keep = {}, {}, {}, {}
    for s, D in H.D.items():
        A = np.column_stack([np.ones(len(H.X[s])), library(H.X[s])])
        terms[s], split = A, Split(Mesh(c.case_dir(s)))
        P[s] = np.empty((len(A), 2, 2 * A.shape[1]))
        for j, e in enumerate(("e1", "e2")):
            for k in range(A.shape[1]):
                P[s][:, :, j * A.shape[1] + k] = split.divergence_free(A[:, k:k + 1] * D[e])
        W[s] = D["w"] / c.FORCE
        size = np.linalg.norm(W[s], axis=1)
        keep[s] = size < np.percentile(size, 99)
    A = np.concatenate([P[s][keep[s]].reshape(-1, P[s].shape[2]) for s in c.TRAIN])
    b = np.concatenate([W[s][keep[s]].ravel() for s in c.TRAIN])
    scale = np.sqrt((A ** 2).mean(0)) + 1e-30
    A /= scale
    penalties, coefs, _ = lasso_path(A, b, alphas=np.logspace(-2, -7, 21), precompute=A.T @ A, Xy=A.T @ b, max_iter=200000)
    D, y = H.D[c.VAL], H.y["w"][c.VAL]
    cells = [c.trimmed(H.y["t"][c.VAL][:, i]) for i in range(2)]

    def score(q):
        g = c.to_frame(D, c.FORCE * (P[c.VAL] @ (q / scale)))
        return np.mean([c.r2(y[k, i], g[k, i]) for i, k in enumerate(cells)])
    n = max(range(len(penalties)), key=lambda q: score(coefs[:, q]))
    q = coefs[:, n] / scale
    m = len(q) // 2
    print(f"  lasso through the projection: penalty {penalties[n]:.1g}, {np.count_nonzero(q)} of {len(q)} terms")
    return {s: np.stack([terms[s] @ q[:m], terms[s] @ q[m:]], 1) for s in c.HILLS}


# ------------------------------------------------------------------------------------------ commands
def train(suffix=""):
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)         # smallest penalties of the lasso paths
    H, G, paper = Hills(suffix), {}, os.environ.get("MTF_PAPER_TREES") == "1"
    if not paper:
        G.update(trees=trees(H, H.X, "t"), trees_w=trees(H, H.X, "w"), trees_p_w=trees(H, H.Xp, "w"))
        if not suffix:
            G["trees_p"] = trees(H, H.Xp, "t")
            for m, X in (("trees_w", H.X), ("trees_p_w", H.Xp)):
                G.update({f"{m}_{v}": trees(H, X, "w", q) for v, q in SETTINGS.items()})
                G.update({f"{m}_{v}": trees(H, X, "w", trim=q) for v, q in TRIMMING.items()})
    if not suffix:
        G["lasso"], G["lasso_w"], G["lasso_P"] = lasso(H, "t"), lasso(H, "w"), lasso_through_projection(H)
        G["pgrad_fit"], G["const_w"] = pressure_gradient_fit(H), constant(H)
        G.update(symbolic(H))
        G["sr_mean"] = {s: np.mean([G[f"sr{k}"][s] for k in range(5)], 0) for s in c.HILLS}
    for s in c.HILLS:
        zero = os.path.join(c.case_dir(s + suffix), "0")
        saved = np.load(os.path.join(c.REPO, "data", f"tree_forces_{s}.npz")) if paper else {}
        for name in names(s + suffix):
            f = c.from_frame(H.D[s], G[name][s]) if name in G else np.pad(saved[name + suffix].astype(float), ((0, 0), (0, 1)))
            c.write_field(os.path.join(zero, "tStar"), os.path.join(zero, name), f)
        print(f"  hill_{s}{suffix}: {len(names(s + suffix))} forces" + (", the trees from data/" if paper else ""))


def names(hill):
    if hill.endswith("_so2"):
        return ["trees", "trees_w", "trees_p_w"]
    return list(MODELS) + (VARIANTS if hill in VARIANT_HILLS else [])


def scores():
    """R^2 of each component on the trimmed cells, on all cells, and weighted by volume. Both parts use the cells
    where the component of t* is below its 99th percentile; "trimmed_w" uses those where the component of w is."""
    H, rows = Hills(), []
    for s, D in H.D.items():
        for name in names(s):
            zero = os.path.join(c.case_dir(s), "0", name)
            for target, f in (("t", zero), ("w", zero + "Sol")):
                g, y = c.to_frame(D, c.read_field(f)), H.y[target][s]
                for i in range(2):
                    k, own = c.trimmed(H.y["t"][s][:, i]), c.trimmed(H.y["w"][s][:, i])
                    for cells, v in (("trimmed", c.r2(y[k, i], g[k, i])), ("all", c.r2(y[:, i], g[:, i])),
                                     ("volume", c.r2(y[:, i], g[:, i], D["V"])), ("trimmed_w", c.r2(y[own, i], g[own, i]))):
                        if cells == "trimmed_w" and target == "t":
                            continue
                        rows.append(dict(hill=s, model=name, target=target, component=i + 1, cells=cells, r2=v))
    c.save_table("scores.csv", rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["train"], ["train", "so2"]):
        train("_so2" if a[1:] else "")
    elif a == ["scores"]:
        scores()
    elif a[:1] == ["names"]:
        print(" ".join(names(a[1] if a[1:] else "1p0")))
    else:
        sys.exit(__doc__)
