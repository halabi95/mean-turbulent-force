"""Paths, OpenFOAM files, regions, scores and errors used by all scripts.

Hills are named by their steepness, 0p5 to 1p5. Lengths are in hill heights h = 1, velocities in OpenFOAM's units;
forces are made dimensionless with Ub^2/h, where Ub is the velocity averaged over the volume.
"""
import os
import re
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.abspath(os.path.expanduser(os.environ.get("MTF_WORK", os.path.join(REPO, "work"))))
TOOLKIT = os.path.expanduser(os.environ.get("MTF_TOOLKIT", os.path.join(REPO, "..", "MachineLearningTurbulenceModels")))
DNS = os.path.expanduser(os.environ.get("MTF_DNS", os.path.join(REPO, "..", "para-database-for-PIML")))
CASES, RUNS = os.path.join(WORK, "cases"), os.path.join(WORK, "runs")
DATA, RESULTS = os.path.join(WORK, "data"), os.path.join(WORK, "results")

HILLS = ["0p5", "0p8", "1p0", "1p2", "1p5"]
TRAIN, VAL, TEST = ["0p8", "1p0"], "1p2", ["0p5", "1p5"]
UB = 0.020188                                          # volume-averaged velocity prescribed in constant/fvOptions
FORCE = UB ** 2                                        # Ub^2/h
HEIGHT = 3.036                                         # of the upper wall


def alpha(hill):
    return float(hill.replace("p", "."))


def period(hill):
    """Length of the domain (Xiao et al. 2020)."""
    return 3.858 * alpha(hill) + 5.142


def case_dir(hill):
    """Base case of a hill; '1p0_so2' is its copy with second-order convection."""
    return os.path.join(CASES, f"hill_{hill}")


def need(path):
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run the earlier steps first (see README.md)")
    return path


# ------------------------------------------------------------------------------------------ OpenFOAM files
def _values(text, path):
    """Position of the cell values in the text of a field file, their number and the number of components."""
    m = re.compile(r"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(").search(text)
    if m is None:
        sys.exit(f"{path}: no list of cell values in ASCII format")
    return m.end(), text.index("boundaryField", m.end()), int(m.group(2)), \
        {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9}[m.group(1)]


def read_field(path):
    """Cell values of an OpenFOAM field: (n,) for a scalar, (n, 3) for a vector, (n, 6) or (n, 9) for a tensor."""
    with open(need(path)) as fh:
        text = fh.read()
    start, end, n, k = _values(text, path)
    v = np.array(re.sub("[();]", " ", text[start:end]).split(), float)
    if v.size != n * k:
        sys.exit(f"{path}: {v.size} numbers for {n} cells")
    return v if k == 1 else v.reshape(n, k)


def write_field(template, path, values, dimensions=None):
    """Copy an OpenFOAM field file with other cell values; dimensions and boundary conditions come from it."""
    with open(need(template)) as fh:
        text = fh.read()
    start, end, n, k = _values(text, template)
    values = np.asarray(values, float)
    if values.shape != ((n,) if k == 1 else (n, k)):
        sys.exit(f"{template}: shape {values.shape} does not fit {n} cells with {k} components")
    rows = ["%.10g" % v for v in values] if k == 1 else ["(" + " ".join("%.10g" % q for q in v) + ")" for v in values]
    head = re.sub(r"(?m)^(\s*object\s+)[^;]+;", lambda m: m.group(1) + os.path.basename(path) + ";", text[:start], count=1)
    if dimensions:
        head = re.sub(r"(?m)^(\s*dimensions\s+)\[[^\]]*\];", lambda m: m.group(1) + dimensions + ";", head, count=1)
    with open(path, "w") as fh:
        fh.write(head + "\n" + "\n".join(rows) + "\n)\n;\n\n" + text[end:])


def last_time(case):
    """Name of the last time folder after 0, or None."""
    times = [d for d in os.listdir(case) if re.fullmatch(r"\d+(\.\d+)?(e[-+]?\d+)?", d)] if os.path.isdir(case) else []
    times = [d for d in times if float(d) > 0]
    return max(times, key=float) if times else None


def status(case):
    """'converged', 'stopped' (at the last allowed iteration), 'failed' or 'not run', from the end of the log."""
    log = os.path.join(case, "log.simpleFoam")
    if not os.path.exists(log):
        return "not run"
    with open(log, "rb") as fh:
        fh.seek(max(os.path.getsize(log) - 20000, 0))
        text = fh.read().decode("latin-1")
    if "SIMPLE solution converged" in text:
        return "converged"
    return "stopped" if re.search(r"(?m)^End$", text) else "failed"


def solution(case):
    """Velocity and pressure at the end of a converged run."""
    if status(case) != "converged":
        sys.exit(f"{case}: no converged solution")
    t = last_time(case)
    return read_field(os.path.join(case, t, "U")), read_field(os.path.join(case, t, "p"))


# ------------------------------------------------------------------------------------------ data of one hill
def data(hill, folder=None):
    """Mesh, k-epsilon solution, features, target and its split (written by hill_data.py)."""
    return dict(np.load(need(os.path.join(folder or DATA, f"hill_{hill}.npz")), allow_pickle=False))


def to_frame(D, f):
    """Components g1, g2 of a force in the frame of the k-epsilon velocity, in units of Ub^2/h."""
    return np.stack([(f[:, :2] * D[e]).sum(1) for e in ("e1", "e2")], 1) / FORCE


def from_frame(D, g):
    f = FORCE * (g[:, :1] * D["e1"] + g[:, 1:] * D["e2"])
    return np.column_stack([f, np.zeros(len(f))])


# ------------------------------------------------------------------------------------------ regions
REGIONS = {"near-wall": "Near wall", "outer-flow": "Outer flow", "reattachment": "Reattachment",
           "recirc-core": "Recirc. core", "separation": "Separation", "shear-layer": "Shear layer",
           "windward": "Windward face"}
EDGES = {"_in": -1, "": 0, "_out": 1}                  # all edges moved inwards, as used, moved outwards


def region(name, D, edge=""):
    """Cells of a region. Its edges can be moved: by 0.05h in y, 2 % of the period in x, 0.01h at the wall."""
    x, y, low = D["C"][:, 0], D["C"][:, 1], D["d_lower"]
    wall, up = np.minimum(low, D["d_upper"]), HEIGHT - y
    xm, s = x.max(), EDGES[edge]
    ey, ex, en = 0.05 * s, 0.02 * s, 0.01 * s
    if name == "near-wall":
        return wall < 0.05 + en
    if name == "outer-flow":
        return (low > 0.5 - ey) & (up > 0.2 - ey)
    if name == "reattachment":
        return (x >= (0.55 - ex) * xm) & (x < (0.85 + ex) * xm)
    if name == "windward":
        return x >= (0.85 - ex) * xm
    if name == "separation":
        return (x < (0.20 + ex) * xm) & (y > 0.6 - ey)
    if name == "recirc-core":
        return (x >= (0.10 - ex) * xm) & (x < (0.50 + ex) * xm) & (y <= 0.7 + ey)
    if name == "shear-layer":
        return (x >= (0.20 - ex) * xm) & (x < (0.55 + ex) * xm) & (y > 0.7 - ey) & (y < 1.6 + ey)
    if name == "outer-flow-0.5h":                      # the outer flow of the earlier study, for comparison
        return wall > 0.5
    sys.exit(f"unknown region {name}")


# ------------------------------------------------------------------------------------------ scores and errors
def trimmed(g):
    """Cells whose value is below the 99th percentile of its magnitude."""
    return np.abs(g) < np.percentile(np.abs(g), 99)


def r2(y, p, weight=None):
    w = np.ones(len(y)) if weight is None else weight
    return 1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2)


def error(a, b):
    """Relative L2 difference in percent, every cell counted once."""
    return 100 * np.linalg.norm(a - b) / np.linalg.norm(b)


def bubble(U, D, hill, gap=0.75):
    """Separation and reattachment point and length of the main bubble on the lower wall, from the sign of the
    wall-parallel velocity in the first cell row. The main bubble is the longest stretch of reversed flow; stretches
    upstream of it that are separated by less than `gap` are part of it (the corner vortex at the foot of a steep
    hill), but never across the crest."""
    row, L = D["row"], period(hill)
    P = D["C"][row]
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    u, x, n = (U[row, :2] * t).sum(1), P[:, 0], len(row)
    neg = u < 0
    if not neg.any() or neg.all():
        return np.nan, np.nan, np.nan
    step = np.diff(np.r_[0, neg.astype(int), 0])
    runs = list(zip(np.flatnonzero(step == 1), np.flatnonzero(step == -1) - 1))

    def zero(i):                                       # crossing between cell i and the next one downstream
        j = (i + 1) % n
        return float(np.mod(x[i] + (x[j] + (L if j == 0 else 0) - x[i]) * u[i] / (u[i] - u[j]), L))

    size = {k: x[b] - x[a] for k, (a, b) in enumerate(runs)}
    if neg[0] and neg[-1]:                             # one stretch that runs through the crest
        size[-1] = size.pop(0) + size.pop(len(runs) - 1, 0) + x[0] + L - x[-1]
    k = max(size, key=lambda q: (size[q], q))
    if k == -1:
        start, end = zero(runs[-1][0] - 1), zero(runs[0][1])
    else:
        end = zero(runs[k][1])
        while k > 0 and x[runs[k][0]] - x[runs[k - 1][1]] < gap:
            k -= 1
        start = zero(runs[k][0] - 1) if runs[k][0] else 0.0
    return start, end, float(np.mod(end - start, L))


def save_table(name, rows, folder=None):
    import pandas as pd
    os.makedirs(folder or RESULTS, exist_ok=True)
    path = os.path.join(folder or RESULTS, name)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.10g")
    print(f"  wrote {path}")
