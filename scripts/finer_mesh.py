#!/usr/bin/env python3
"""The mesh check: target, split and injections at alpha = 1.0 on a mesh refined 2 x 2 (6_finer_mesh.sh).

    python scripts/finer_mesh.py prepare     refined mesh and DNS fields -> work/cases/hill_1p0_fine
    python scripts/finer_mesh.py forces      region masks and the forces of the trees, from the original mesh
    python scripts/finer_mesh.py make        the runs; they start from the solutions on the original mesh
    python scripts/finer_mesh.py results     finer_mesh.csv

Away from the walls the DNS is interpolated linearly from its own grid, as in the fields of the toolkit. Within 0.05 to
0.10h of the walls, where the DNS grid is coarser than the RANS mesh and the hill surface lies between DNS points, the
near-wall values of the toolkit are interpolated along the grid lines instead.
"""
import os
import shutil
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

import common as c
import runs
from mesh import Mesh

HILL, FINE, R = "1p0", "1p0_fine", 2
TREES = ["trees", "trees_w"]
FORCES = ["none", "tStarSol", "tStarGrad", "curl_all"] + [f"curl_{r}" for r in c.REGIONS] + [m + "Sol" for m in TREES]
NO_SLIP = "type            fixedValue;\n        value           uniform (0 0 0);"
ZERO_GRADIENT = "type            zeroGradient;"
HEAD = "FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {};\n{}    location    \"{}\";\n    object      {};\n}}\n"


# ------------------------------------------------------------------------------------------ writing
def write_mesh(case, X, Y, depth):
    """polyMesh of nj x ni cells between the grid nodes X, Y [j, i], with the patches of the toolkit's cases."""
    nj, ni = X.shape[0] - 1, X.shape[1] - 1
    layer = (nj + 1) * (ni + 1)
    P = lambda j, i, k: k * layer + j * (ni + 1) + i                                   # noqa: E731
    C = lambda j, i: j * ni + i                                                        # noqa: E731
    faces, own, nei, patches = [], [], [], []
    for j in range(nj):
        for i in range(ni):
            if i < ni - 1:
                faces.append((P(j, i + 1, 0), P(j + 1, i + 1, 0), P(j + 1, i + 1, 1), P(j, i + 1, 1)))
                own.append(C(j, i)), nei.append(C(j, i + 1))
            if j < nj - 1:
                faces.append((P(j + 1, i, 0), P(j + 1, i, 1), P(j + 1, i + 1, 1), P(j + 1, i + 1, 0)))
                own.append(C(j, i)), nei.append(C(j + 1, i))

    def patch(name, settings, new, cells):
        patches.append((name, settings, len(new), len(faces)))
        faces.extend(new), own.extend(cells)
    cyclic = "type cyclic; inGroups 1(cyclic); matchTolerance 0.0001; transform unknown; neighbourPatch {};"
    J, I = range(nj), range(ni)                                                        # noqa: E741
    everywhere = [C(j, i) for j in J for i in I]
    patch("bottomWall", "type wall; inGroups 1(wall);", [(P(0, i, 0), P(0, i + 1, 0), P(0, i + 1, 1), P(0, i, 1)) for i in I], [C(0, i) for i in I])
    patch("defaultFaces", "type empty; inGroups 1(empty);",
          [(P(j, i, 0), P(j + 1, i, 0), P(j + 1, i + 1, 0), P(j, i + 1, 0)) for j in J for i in I]
          + [(P(j, i, 1), P(j, i + 1, 1), P(j + 1, i + 1, 1), P(j + 1, i, 1)) for j in J for i in I], everywhere * 2)
    patch("inlet", cyclic.format("outlet"), [(P(j, 0, 0), P(j, 0, 1), P(j + 1, 0, 1), P(j + 1, 0, 0)) for j in J], [C(j, 0) for j in J])
    patch("outlet", cyclic.format("inlet"), [(P(j, ni, 0), P(j + 1, ni, 0), P(j + 1, ni, 1), P(j, ni, 1)) for j in J], [C(j, ni - 1) for j in J])
    patch("topWall", "type wall; inGroups 1(wall);", [(P(nj, i, 0), P(nj, i, 1), P(nj, i + 1, 1), P(nj, i + 1, 0)) for i in I], [C(nj - 1, i) for i in I])
    folder = os.path.join(case, "constant", "polyMesh")
    os.makedirs(folder)
    note = f'    note        "nPoints:{2 * layer}  nCells:{ni * nj}  nFaces:{len(faces)}  nInternalFaces:{len(nei)}";\n'

    def put(name, kind, rows, extra=""):
        with open(os.path.join(folder, name), "w") as fh:
            fh.write(HEAD.format(kind, extra, "constant/polyMesh", name) + f"\n{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n")
    put("points", "vectorField", [f"({x:.12g} {y:.12g} {z:g})" for z in (0, depth) for x, y in zip(X.ravel(), Y.ravel())])
    put("faces", "faceList", ["4(%d %d %d %d)" % f for f in faces])
    put("owner", "labelList", [str(q) for q in own], note)
    put("neighbour", "labelList", [str(q) for q in nei], note)
    put("boundary", "polyBoundaryMesh", [f"    {n}\n    {{\n        " + s.replace("; ", ";\n        ")
                                         + f"\n        nFaces          {k};\n        startFace       {first};\n    }}" for n, s, k, first in patches])


def write_field(case, name, values, dimensions, wall):
    kind = {1: "scalar", 3: "vector", 6: "symmTensor"}[1 if values.ndim == 1 else values.shape[1]]
    rows = ["%.10g" % v for v in values] if kind == "scalar" else ["(" + " ".join("%.10g" % q for q in v) + ")" for v in values]
    patches = {"bottomWall": wall, "topWall": wall, "defaultFaces": "type            empty;",
               "inlet": "type            cyclic;", "outlet": "type            cyclic;"}
    with open(os.path.join(case, "0", name), "w") as fh:
        fh.write(HEAD.format(f"vol{kind[0].upper()}{kind[1:]}Field", "", "0", name) + f"\ndimensions      {dimensions};\n\n"
                 f"internalField   nonuniform List<{kind}>\n{len(values)}\n(\n" + "\n".join(rows) + "\n)\n;\n\nboundaryField\n{\n"
                 + "".join(f"    {p}\n    {{\n        {b}\n    }}\n" for p, b in patches.items()) + "}\n")


# ------------------------------------------------------------------------------------------ interpolation
def refine_nodes(X, Y):
    """R times as many nodes in each direction, on the same grid lines: periodic splines along the flow, monotone
    interpolation across."""
    nj, ni = X.shape
    L, i0, j0 = X[0, -1], np.arange(ni), np.arange(nj)
    i1, j1 = np.linspace(0, ni - 1, (ni - 1) * R + 1), np.linspace(0, nj - 1, (nj - 1) * R + 1)
    dX, Y = X - L * i0 / (ni - 1), Y.copy()
    dX[:, -1], Y[:, -1] = dX[:, 0], Y[:, 0]
    A = CubicSpline(i0, dX, axis=1, bc_type="periodic")(i1) + L * i1 / (ni - 1)
    B = CubicSpline(i0, Y, axis=1, bc_type="periodic")(i1)
    A, B = PchipInterpolator(j0, A, axis=0)(j1), PchipInterpolator(j0, B, axis=0)(j1)
    A[:, 0], A[:, -1], B[:, -1] = 0, L, B[:, 0]
    return A, B


def to_fine(q, cells, wall_zero):
    """A cell field of the original mesh on the refined one, along the grid lines: periodic cubic along the flow,
    monotone across; on the walls 0 or the value of the first cell."""
    q = q[cells]
    nj, ni = q.shape[:2]
    xc = np.arange(ni) + 0.5
    a = CubicSpline(np.r_[xc, xc[0] + ni], np.concatenate([q, q[:, :1]], 1), axis=1, bc_type="periodic")((np.arange(ni * R) + 0.5) / R)
    low, high = (0 * a[:1], 0 * a[:1]) if wall_zero else (a[:1], a[-1:])
    out = PchipInterpolator(np.r_[0, np.arange(nj) + 0.5, nj], np.concatenate([low, a, high]), axis=0)((np.arange(nj * R) + 0.5) / R)
    return out.reshape(nj * R * ni * R, *q.shape[2:])


# ------------------------------------------------------------------------------------------ commands
def prepare():
    import dns
    base, case = c.case_dir(HILL), c.case_dir(FINE)
    m = Mesh(base)
    ni = (m.wpatch == "bottomWall").sum() + 1
    P = m.P[np.abs(m.P[:, 2] - m.P[:, 2].min()) < 1e-9, :2].reshape(-1, ni, 2)[::-1, ::-1]     # the toolkit starts at the top right
    X, Y = refine_nodes(P[:, :, 0], P[:, :, 1])
    shutil.rmtree(case + ".part", ignore_errors=True)
    os.makedirs(os.path.join(case + ".part", "0"))
    os.makedirs(os.path.join(case + ".part", "logs"))
    for d in ("constant", "system"):
        shutil.copytree(os.path.join(base, d), os.path.join(case + ".part", d), ignore=shutil.ignore_patterns("polyMesh"))
    write_mesh(case + ".part", X, Y, np.ptp(m.P[:, 2]))
    f, cells = Mesh(case + ".part"), m.rows()
    d = np.minimum(f.wall_distance("bottomWall"), f.wall_distance("topWall"))
    b = np.clip((d - 0.05) / 0.05, 0, 1)[:, None]
    b = b * b * (3 - 2 * b)                                                                    # 0 near the walls, 1 beyond 0.1h
    x, y, q = dns.load(HILL)
    at = lambda k: dns.interpolator(x, y, q[k])(f.C[:, 1::-1])                         # noqa: E731
    U = np.stack([at(k) for k in ("u", "v", "w")], 1) * 0.028
    T = np.stack([at(k) for k in ("uu", "uv", "uw", "vv", "vw", "ww")], 1) * 0.028 ** 2
    near = [to_fine(c.read_field(os.path.join(base, "0", k)), cells, True) for k in ("Udns", "Rdns")]
    write_field(case + ".part", "Udns", (1 - b) * near[0] + b * U, "[0 1 -1 0 0 0 0]", NO_SLIP)
    write_field(case + ".part", "Rdns", (1 - b) * near[1] + b * T, "[0 2 -2 0 0 0 0]", ZERO_GRADIENT)
    write_field(case + ".part", "V", f.V, "[0 3 0 0 0 0 0]", ZERO_GRADIENT)
    os.rename(case + ".part", case)
    print(f"  {m.n} -> {f.n} cells")


def start(solution, case):
    """Velocity and pressure of a run on the original mesh as the start of the same run on the refined one."""
    U, p = c.solution(solution)
    cells = Mesh(c.case_dir(HILL)).rows()
    write_field(case, "U", to_fine(U, cells, True), "[0 1 -1 0 0 0 0]", NO_SLIP)
    write_field(case, "p", to_fine(p, cells, False), "[0 2 -2 0 0 0 0]", ZERO_GRADIENT)


def forces():
    base, case = c.case_dir(HILL), c.case_dir(FINE)
    f, cells = Mesh(case), Mesh(base).rows()
    D = dict(C=f.C[:, :2], d_lower=f.wall_distance("bottomWall"), d_upper=f.wall_distance("topWall"))
    for r in c.REGIONS:
        write_field(case, f"chi_{r}", c.region(r, D).astype(float), "[0 0 0 0 0 0 0]", ZERO_GRADIENT)
    t = os.path.join(case, "0", "tStar")
    c.write_field(t, os.path.join(case, "0", "tStarGrad"), c.read_field(t) - c.read_field(os.path.join(case, "0", "tStarSol")))
    for m in TREES:
        c.write_field(t, os.path.join(case, "0", m), to_fine(c.read_field(os.path.join(base, "0", m)), cells, False))
    start(base, case)
    print("  done")


def make():
    base = c.case_dir(FINE)
    for force in FORCES:
        out = os.path.join(c.RUNS, f"{FINE}_{force}")
        if os.path.exists(os.path.join(out, ".run_done")):
            continue
        runs.link_case(base, out)
        shutil.copy(os.path.join(base, "0", "nut"), os.path.join(out, "0", "nut"))
        c.write_field(os.path.join(base, "0", "tStar"), os.path.join(out, "0", "tStar"), runs.injected(base, force))
        start(os.path.join(c.RUNS, f"{HILL}_{force}"), out)
        print(out)


def results():
    base, rows = c.case_dir(FINE), []
    Ue = c.solution(base)[0]
    flow = lambda f: c.solution(os.path.join(c.RUNS, f"{FINE}_{f}"))[0]                # noqa: E731
    row = lambda name, U, ref: dict(force=name, ux=c.error(U[:, 0], ref[:, 0]), uy=c.error(U[:, 1], ref[:, 1]))    # noqa: E731
    rows.append(row("exact injection against the DNS", Ue, c.read_field(os.path.join(base, "0", "Udns"))))
    rows += [row(f, flow(f), Ue) for f in FORCES]
    rows.append(row("tStarGrad against none", flow("tStarGrad"), flow("none")))
    c.save_table("finer_mesh.csv", rows)
    c.save_table("finer_mesh_split.csv", [dict(mesh=m, **runs.shares(c.case_dir(h))) for m, h in (("original", HILL), ("refined", FINE))])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["prepare"], ["forces"], ["make"], ["results"]):
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
