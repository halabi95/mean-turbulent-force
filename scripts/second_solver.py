#!/usr/bin/env python3
"""A second solver for the periodic hills, independent of OpenFOAM.

    python scripts/second_solver.py regions [hill...]          the curl of t* removed region by region, against the
                                                               runs of simpleFoam -> second_solver_regions.csv
    python scripts/second_solver.py nut [hill...]              the same with the eddy viscosity cut or smoothed where it
                                                               peaks -> second_solver_nut.csv
    python scripts/second_solver.py edges [hill...]            the upper edge of the outer flow moved through the layer
                                                               where the eddy viscosity peaks -> second_solver_edges.csv
    python scripts/second_solver.py starts <group> [hill...]   solutions for a group of runs.py, as starting fields for
                                                               simpleFoam -> work/starts

It reads the mesh, the DNS fields, t* and nu_t of the base cases, writes the discrete equations that simpleFoam converges
to as sparse matrices and solves them by Newton's method with a direct solver:

    convection      first-order upwind, div(phi, U) with the Rhie-Chow flux phi
    diffusion       (nu + nu_t) with explicit non-orthogonal correction, and the transpose term of evRFV
    pressure        Gauss linear gradient, zero normal gradient on the walls
    flow rate       a uniform force that keeps the prescribed volume-averaged velocity

Newton's method converges in about ten steps, so that nothing depends on when a run is stopped. The package pypardiso is
recommended: without it the solver is several times slower.
"""
import os
import re
import sys

import numpy as np
import scipy.sparse as sp

import common as c
from mesh import Mesh, Solver, Split

TOPS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]       # upper edge below the upper wall, in h
RELAXATION = 0.3                                       # of the momentum equation, enters the Rhie-Chow flux


def setting(case, key):
    """A number from the dictionaries of a case (Ubar, nu)."""
    for name in ("fvOptions", "transportProperties"):
        with open(os.path.join(case, "constant", name)) as fh:
            m = re.search(rf"^\s*{key}\s+(?:{key}\s+)?(?:\[[^\]]*\]\s*)?\(?\s*([-+0-9.eE]+)", fh.read(), re.M)
        if m:
            return float(m.group(1))
    sys.exit(f"{case}: no {key} found")


class Flow:
    """The converged state of simpleFoam with evRFV: fixed nu_t, force on the left-hand side, fixed flow rate."""

    def __init__(self, hill):
        case = c.case_dir(hill)
        f = lambda name: c.read_field(os.path.join(case, "0", name))                   # noqa: E731
        m = self.m = Mesh(case)
        self.case, self.nu, self.ubar = case, setting(case, "nu"), setting(case, "Ubar")
        self.Udns, self.R, self.nut, self.ts = f("Udns")[:, :2], f("Rdns"), f("nut"), f("tStar")[:, :2]
        g = [[m.G[0][i] @ self.Udns[:, j] for j in range(2)] for i in range(2)]
        self.S = np.stack([g[0][0], 0.5 * (g[0][1] + g[1][0]), g[1][1]], 1)
        self.nut_wall = self.wall_value()
        self.linear = Solver()
        self.set_nut(self.nut)

    def wall_value(self):
        """nu_t = 0.5 |R:S| / S:S on the wall faces, as calculateNut writes it."""
        m = self.m
        n = m.wSf[:, :2] / m.wmag[:, None]
        g = np.stack([np.stack([(m.G[0][i] @ self.Udns[:, j])[m.wown] for j in range(2)], 1) for i in range(2)], 1)
        sn = -self.Udns[m.wown] * m.wdc[:, None]
        g = g + n[:, :, None] * (sn - np.einsum("fi,fij->fj", n, g))[:, None, :]
        S, R = 0.5 * (g + g.transpose(0, 2, 1)), self.R[m.wown]
        return 0.5 * np.abs((R[:, 0] * S[:, 0, 0] + R[:, 3] * S[:, 1, 1] + 2 * R[:, 1] * S[:, 0, 1]) / (S ** 2).sum((1, 2)))

    def viscous_part(self, nut):
        """2 div(nu_t S), the part of t* that belongs to the eddy viscosity."""
        m = self.m
        q = [m.I @ (nut * self.S[:, k]) for k in range(3)]
        return 2 * np.stack([m.Vi @ (m.D @ (q[0] * m.Sf[:, 0] + q[1] * m.Sf[:, 1])),
                             m.Vi @ (m.D @ (q[1] * m.Sf[:, 0] + q[2] * m.Sf[:, 1]))], 1)

    def set_nut(self, nut):
        m = self.m
        self.gamma, self.gamma_wall = self.nu + m.I @ nut, self.nu + self.nut_wall
        self.L = m.laplacian(self.gamma, self.gamma_wall, 0)
        B = [m.D @ sp.diags(m.Sf[:, k]) @ m.I @ sp.diags(self.nu + nut) for k in range(2)]            # div(nuEff dev2(T(grad U)))
        self.Q = [[(B[i] @ m.G[0][j] - (2 / 3) * B[j] @ m.G[0][i]).tocsr() for i in range(2)] for j in range(2)]

    def solve(self, f, start, tol=1e-8, steps=40):
        """Newton iterations for the injected force f from start = (U, p, driving force); self.residual tells how far
        they converged."""
        m, n, V = self.m, self.m.n, self.m.V
        U, p, drive = start[0].copy(), start[1].copy(), start[2]
        phi = np.einsum("fi,fi->f", m.I @ U, m.Sf[:, :2])
        Ix, Iy = (sp.diags(m.Sf[:, k]) @ m.I for k in range(2))
        scale = (V * np.abs(self.ts).max()).max()
        for _ in range(steps):
            # Rhie-Chow flux with the diagonal of the relaxed momentum matrix
            out = np.bincount(m.own, np.maximum(phi, 0), n) + np.bincount(m.nei, np.maximum(-phi, 0), n)
            dif = self.gamma * m.magSf * m.dc
            diagonal = out + np.bincount(m.own, dif, n) + np.bincount(m.nei, dif, n) + np.bincount(m.wown, self.gamma_wall * m.wmag * m.wdc, n)
            rA = V * RELAXATION / diagonal
            Mp = Ix @ sp.diags(rA) @ m.G[1][0] + Iy @ sp.diags(rA) @ m.G[1][1] - sp.diags((m.I @ rA) * m.magSf) @ m.normal_gradient(1)
            phi = Ix @ U[:, 0] + Iy @ U[:, 1] + Mp @ p
            up = m.upwind(phi)
            Uf = up @ U
            Rx = [m.D @ (phi * Uf[:, j]) - self.L @ U[:, j] - self.Q[j][0] @ U[:, 0] - self.Q[j][1] @ U[:, 1]
                  + V * f[:, j] + V * (m.G[1][j] @ p) - (V * drive if j == 0 else 0) for j in range(2)]
            Rc = m.D @ phi
            Rc[0] = p[0]
            Rb = (V * U[:, 0]).sum() / V.sum() - self.ubar
            self.residual = max(np.abs(Rx[0]).max() / scale, np.abs(Rx[1]).max() / scale,
                                np.abs(Rc[1:]).max() / (self.ubar * np.sqrt(np.median(V))), abs(Rb) / self.ubar)
            if self.residual < tol:
                break
            C = m.D @ sp.diags(phi) @ up - self.L
            Dx, Dy = (m.D @ sp.diags(Uf[:, k]) for k in range(2))
            keep = sp.diags(np.r_[0.0, np.ones(n - 1)])
            A = sp.bmat([[C - self.Q[0][0] + Dx @ Ix, -self.Q[0][1] + Dx @ Iy, sp.diags(V) @ m.G[1][0] + Dx @ Mp],
                         [-self.Q[1][0] + Dy @ Ix, C - self.Q[1][1] + Dy @ Iy, sp.diags(V) @ m.G[1][1] + Dy @ Mp],
                         [keep @ m.D @ Ix, keep @ m.D @ Iy, keep @ m.D @ Mp + sp.csr_matrix(([1.0], ([0], [0])), shape=(n, n))]], format="csr")
            A = sp.bmat([[A, sp.csr_matrix(np.r_[-V, np.zeros(2 * n)][:, None])],
                         [sp.csr_matrix(np.r_[V / V.sum(), np.zeros(2 * n)][None, :]), None]], format="csr")
            row = 1 / np.maximum(np.abs(A).max(axis=1).toarray().ravel(), 1e-300)
            A = sp.diags(row) @ A
            col = 1 / np.maximum(np.abs(A).max(axis=0).toarray().ravel(), 1e-300)
            dx = col * self.linear.set(A @ sp.diags(col))(-row * np.r_[Rx[0], Rx[1], Rc, Rb])
            U[:, 0] += dx[:n]
            U[:, 1] += dx[n:2 * n]
            p += dx[2 * n:3 * n]
            drive += dx[3 * n]
        return U, p, drive

    def find(self, f, start, other=None, f_other=None):
        """The solution for f, or None: from start, then from another solution, then by following the solution from
        the force f_other of that solution to f."""
        for x0 in (start, other):
            if x0 is not None:
                x = self.solve(f, x0)
                if self.residual < 1e-6:
                    return x
        if other is not None and f_other is not None:
            x = other
            for q in np.linspace(0.1, 1, 10):
                x = self.solve(f_other + q * (f - f_other), x)
            if self.residual < 1e-6:
                return x
        return None


def errors(U, ref):
    return [c.error(U[:, k], ref[:, k]) for k in range(2)]


def removal(F, S, ts, cells, start=None):
    """Exact injection of ts, then the curl of ts set to zero in one group of cells at a time: errors against the former.
    cells: {name: mask}."""
    exact = F.solve(ts, start or (F.Udns, np.zeros(F.m.n), 0.0))
    if F.residual > 1e-6:
        sys.exit("the exact injection did not converge")
    omega, x0 = S.curl(ts), (exact[0], exact[1] + S.potential(ts), exact[2])
    whole = S.from_curl(omega)
    x1, out = F.solve(whole, x0), {}
    for r, k in cells.items():
        x = F.find(S.from_curl(np.where(k, 0.0, omega)), x0, x1, whole)
        out[r] = errors(x[0], exact[0]) if x else [np.nan, np.nan]
    return exact, out


def regional(F, S, D, ts, start=None):
    return removal(F, S, ts, {r: c.region(r, D) for r in c.REGIONS}, start)


# ------------------------------------------------------------------------------------------ commands
def regions(hills):
    import pandas as pd
    runs = pd.read_csv(c.need(os.path.join(c.RESULTS, "injections.csv")))
    runs = runs[runs["scheme"] == "first order"].set_index(["hill", "force"])
    rows = []
    for s in hills:
        F = Flow(s)
        for r, e in regional(F, Split(F.m), c.data(s), F.ts)[1].items():
            of = [float(runs.loc[(s, f"curl_{r}"), k]) if (s, f"curl_{r}") in runs.index else np.nan for k in ("ux", "uy")]
            rows.append(dict(hill=s, region=r, openfoam_ux=of[0], openfoam_uy=of[1], second_ux=e[0], second_uy=e[1]))
            print(f"  {s} {r:13s} simpleFoam {of[0]:6.2f} /{of[1]:6.2f}   second solver {e[0]:6.2f} /{e[1]:6.2f}", flush=True)
    d = np.abs([[r["openfoam_ux"] - r["second_ux"], r["openfoam_uy"] - r["second_uy"]] for r in rows])
    print(f"  largest difference: {np.nanmax(d[:, 0]):.2f} points in Ux, {np.nanmax(d[:, 1]):.2f} in Uy")
    c.save_table("second_solver_regions.csv", rows)


def nut(hills):
    from scipy.ndimage import gaussian_filter
    rows = []
    for s in hills:
        F, D = Flow(s), c.data(s)
        S, exact, cells, smooth = Split(F.m), F.nut.copy(), F.m.rows(), np.zeros(F.m.n)
        smooth[cells] = np.exp(gaussian_filter(np.log(exact[cells] + 0.01 * F.nu), 2, mode=("nearest", "wrap"))) - 0.01 * F.nu
        start = None
        for name, q in (("as computed", exact), ("cut at the 99th percentile", np.minimum(exact, np.percentile(exact, 99))),
                        ("smoothed over two cells", np.maximum(smooth, 0))):
            F.set_nut(q)
            start, out = regional(F, S, D, F.ts - F.viscous_part(exact) + F.viscous_part(q), start)
            rows.append(dict(hill=s, nut=name, exact_vs_dns=errors(start[0], F.Udns)[0], **{r: e[0] for r, e in out.items()}))
            print(f"  {s} {name:27s}" + "".join(f"  {r} {e[0]:.2f}" for r, e in out.items()), flush=True)
    change = max(abs(r[k] - q[k]) for q in rows if q["nut"] == "as computed" for r in rows if r["hill"] == q["hill"] for k in c.REGIONS)
    print(f"  largest change of any region: {change:.2f} points")
    c.save_table("second_solver_nut.csv", rows)


def edges(hills):
    rows = []
    for s in hills:
        F, D = Flow(s), c.data(s)
        low, up = D["d_lower"], c.HEIGHT - D["C"][:, 1]
        cells = {**{b: (low > 0.5) & (up > b) for b in TOPS}, "separation": c.region("separation", D)}
        out = removal(F, Split(F.m), F.ts, cells)[1]
        rows += [dict(hill=s, upper_edge=b, cells=int(k.sum()), ux=out[b][0], uy=out[b][1]) for b, k in cells.items()]
        print(f"  {s}" + "".join(f"  {b} {e[0]:.2f}" for b, e in out.items()), flush=True)
    c.save_table("second_solver_edges.csv", rows)


def starts(group, hills):
    import runs
    folder = os.path.join(c.WORK, "starts")
    os.makedirs(folder, exist_ok=True)
    for s in hills:
        names = [f for f in runs.group(group, s) if not os.path.exists(os.path.join(c.RUNS, f"{s}_{f}", ".run_done"))]
        if not names:
            continue
        F = Flow(s)
        f = lambda name: c.read_field(os.path.join(F.case, "0", name))                 # noqa: E731
        Ue, pe = c.solution(F.case)
        exact = F.solve(F.ts, (Ue[:, :2], pe, 0.0))
        w = f("tStarSol")[:, :2]
        x_w, failed = F.solve(w, (exact[0], exact[1] + f("tStarPot"), exact[2])), []
        for name in names:
            pot = runs.potential(name)
            x = F.find(runs.injected(F.case, name)[:, :2], (exact[0], exact[1] + (f(pot) if pot else 0), exact[2]), x_w, w)
            if x is None:
                failed.append(name)
                continue
            np.savez(os.path.join(folder, f"{s}_{name}.npz"), U=x[0], p=x[1], ux=errors(x[0], exact[0])[0], uy=errors(x[0], exact[0])[1])
        print(f"  {s}: {len(names) - len(failed)} starting fields" + (f"; from the exact injection: {', '.join(failed)}" if failed else ""), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["starts"] and len(a) > 1:
        starts(a[1], a[2:] or c.HILLS)
    elif a[:1] in (["regions"], ["nut"], ["edges"]):
        globals()[a[0]](a[1:] or c.HILLS)
    else:
        sys.exit(__doc__)
