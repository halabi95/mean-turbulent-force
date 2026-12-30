"""The finite-volume operators of OpenFOAM on a mesh that is one cell thick, as sparse matrices.

Used for the wall distance, by the second solver (second_solver.py) and for the refined mesh (finer_mesh.py). Internal
faces and the cyclic pair inlet/outlet form one list of coupled faces; the faces on the walls are kept apart.
"""
import os
import re
import sys

import numpy as np
import scipy.sparse as sp


def _body(path):
    with open(path, encoding="latin-1") as fh:
        s = fh.read()
    return s[s.find("}", s.find("FoamFile")) + 1:]


def _list(path, width):
    """Entries of a polyMesh file: points (width 3), faces with four corners ("faces") or labels (width 1)."""
    s = _body(path)
    m = re.search(r"\n\s*(\d+)\s*\n?\(", s)
    n = int(m.group(1))
    if width == "faces":
        out = np.array(re.findall(r"4\((\d+) (\d+) (\d+) (\d+)\)", s[m.end():]), dtype=int)
    else:
        v = s[m.end():].replace("(", " ").replace(")", " ").split("//")[0].split()[:n * width]
        out = np.array(v, dtype=float if width == 3 else int).reshape(n, -1)
        out = out if width > 1 else out[:, 0]
    if len(out) != n:
        sys.exit(f"{path}: {len(out)} entries read, {n} expected")
    return out


def _patches(path):
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", _body(path)):
        get = lambda key: re.search(key + r"\s+(\w+);", m.group(2)).group(1)               # noqa: E731
        out[m.group(1)] = (get("type"), int(get("startFace")), int(get("nFaces")))
    return out


class Mesh:
    """Geometry and linear operators. Suffix 0 or 1 of an operator: value 0 on the walls, or the cell's own value."""

    def __init__(self, case):
        d = os.path.join(case, "constant", "polyMesh")
        P, F = _list(os.path.join(d, "points"), 3), _list(os.path.join(d, "faces"), "faces")
        own, nei = _list(os.path.join(d, "owner"), 1), _list(os.path.join(d, "neighbour"), 1)
        pat = _patches(os.path.join(d, "boundary"))
        n, ni = own.max() + 1, len(nei)
        # area vectors and centres of the faces, from triangles about their average point
        p, avg = P[F], P[F].mean(1)
        q = np.roll(p, -1, axis=1)
        a = 0.5 * np.cross(q - p, avg[:, None] - p)
        c = (p + q + avg[:, None]) / 3
        Sf = a.sum(1)
        w = np.einsum("fki,fi->fk", a, Sf / np.linalg.norm(Sf, axis=1)[:, None])
        Cf = (w[:, :, None] * c).sum(1) / w.sum(1)[:, None]
        # volumes and centres of the cells, from pyramids about their average face centre
        cell, sgn = np.r_[own, nei], np.r_[np.ones(len(own)), -np.ones(ni)]
        fid = np.r_[np.arange(len(own)), np.arange(ni)]
        est = np.stack([np.bincount(cell, Cf[fid, k], n) for k in range(3)], 1) / np.bincount(cell, minlength=n)[:, None]
        pyr = np.einsum("fi,fi->f", Sf[fid], Cf[fid] - est[cell]) * sgn / 3
        V = np.bincount(cell, pyr, n)
        C = np.stack([np.bincount(cell, pyr * (0.75 * Cf[fid, k] + 0.25 * est[cell, k]), n) for k in range(3)], 1) / V[:, None]
        self.middle = np.stack([np.bincount(cell, avg[fid, k], n) for k in range(3)], 1) / np.bincount(cell, minlength=n)[:, None]
        # coupled faces
        (_, i0, m), (_, o0, _) = pat["inlet"], pat["outlet"]
        fi, fo = np.arange(i0, i0 + m), np.arange(o0, o0 + m)
        self.own, self.nei = np.r_[own[:ni], own[fi]], np.r_[nei, own[fo]]
        self.Sf, self.Cf = np.r_[Sf[:ni], Sf[fi]], np.r_[Cf[:ni], Cf[fi]]
        shift = np.zeros((len(self.own), 3))
        shift[ni:] = Cf[fi] - Cf[fo]
        dist = C[self.nei] + shift - C[self.own]
        self.magSf = np.linalg.norm(self.Sf, axis=1)
        nf = self.Sf / self.magSf[:, None]
        so = np.abs(np.einsum("fi,fi->f", self.Sf, self.Cf - C[self.own]))
        sn = np.abs(np.einsum("fi,fi->f", self.Sf, C[self.nei] + shift - self.Cf))
        self.w = sn / (so + sn)
        self.dc = 1 / np.maximum(np.einsum("fi,fi->f", nf, dist), 0.05 * np.linalg.norm(dist, axis=1))
        self.corr = nf - dist * self.dc[:, None]
        # walls
        wall = {k: np.arange(s, s + m) for k, (t, s, m) in pat.items() if t == "wall"}
        wf = np.concatenate(list(wall.values()))
        self.wown, self.wSf, self.wCf = own[wf], Sf[wf], Cf[wf]
        self.wpatch = np.concatenate([[k] * len(f) for k, f in wall.items()])
        self.wmag = np.linalg.norm(self.wSf, axis=1)
        wd, wn = self.wCf - C[self.wown], self.wSf / self.wmag[:, None]
        self.wdc = 1 / np.maximum(np.einsum("fi,fi->f", wn, wd), 0.05 * np.linalg.norm(wd, axis=1))
        self.n, self.ni, self.nf, self.nw, self.V, self.C, self.P = n, ni, len(self.own), len(self.wown), V, C, P
        self._matrices()

    def _matrices(self):
        n, nf, nw, r = self.n, self.nf, self.nw, np.arange(self.nf)
        mat = lambda v, i, j, shape: sp.csr_matrix((v, (i, j)), shape=shape)               # noqa: E731
        rr, on = np.r_[r, r], np.r_[self.own, self.nei]
        self.I = mat(np.r_[self.w, 1 - self.w], rr, on, (nf, n))                       # linear interpolation
        self.D = mat(np.r_[np.ones(nf), -np.ones(nf)], on, rr, (n, nf))                # sum of the face fluxes
        self.Dw = mat(np.ones(nw), self.wown, np.arange(nw), (n, nw))
        self.W = mat(np.ones(nw), np.arange(nw), self.wown, (nw, n))
        self.Vi = sp.diags(1 / self.V)
        self.G = {b: [self.Vi @ (self.D @ sp.diags(self.Sf[:, k]) @ self.I + b * self.Dw @ sp.diags(self.wSf[:, k]) @ self.W)
                      for k in range(2)] for b in (0, 1)}                              # Gauss linear gradient
        self.sn = mat(np.r_[-self.dc, self.dc], rr, on, (nf, n))

    def normal_gradient(self, b):
        """Normal gradient on the coupled faces, with the explicit non-orthogonal correction."""
        return self.sn + sum(sp.diags(self.corr[:, k]) @ self.I @ self.G[b][k] for k in range(2))

    def laplacian(self, gamma, gamma_wall, b):
        L = self.D @ sp.diags(gamma * self.magSf) @ self.normal_gradient(b)
        return (L if b else L - self.Dw @ sp.diags(gamma_wall * self.wmag * self.wdc) @ self.W).tocsr()

    def upwind(self, phi):
        """Interpolation that takes the value from the cell the flux phi comes from."""
        return sp.csr_matrix((np.ones(self.nf), (np.arange(self.nf), np.where(phi >= 0, self.own, self.nei))), shape=(self.nf, self.n))

    def wall_distance(self, patch):
        """Distance from the cells (average of their corners) to the nearest face centre of a wall, in the x-y plane."""
        from scipy.spatial import cKDTree
        return cKDTree(self.wCf[self.wpatch == patch, :2]).query(self.middle[:, :2])[0]

    def wall_row(self, patch):
        """The cells next to a wall, ordered in x."""
        cells = self.wown[self.wpatch == patch]
        return cells[np.argsort(self.C[cells, 0])]

    def rows(self):
        """cells[j, i]: the cell in row j above the lower wall and column i from the inlet."""
        first = self.wall_row("bottomWall")
        ni, nj = len(first), self.n // len(first)
        near = [[] for _ in range(self.n)]
        for a, b in zip(self.own[:self.ni], self.nei[:self.ni]):                       # internal faces only
            near[a].append(b)
            near[b].append(a)
        cells, seen = np.zeros((nj, ni), int), np.zeros(self.n, bool)
        cells[0], seen[first] = first, True
        for j in range(1, nj):
            for i, c in enumerate(cells[j - 1]):
                cells[j, i] = max((q for q in near[c] if not seen[q]), key=lambda q: self.C[q, 1] - self.C[c, 1])
            seen[cells[j]] = True
        if len(np.unique(cells)) != self.n:
            sys.exit("the mesh has no rows and columns")
        return cells


class Solver:
    """Direct solver for one sparse matrix: PARDISO if pypardiso is installed, otherwise SuperLU (slower)."""

    def __init__(self, A=None):
        try:
            import pypardiso
            self.pardiso = pypardiso.PyPardisoSolver()
        except ImportError:
            self.pardiso = None
        if A is not None:
            self.set(A)

    def set(self, A):
        self.A = A.tocsr()
        self.A.sort_indices()
        if self.pardiso:
            self.pardiso.factorize(self.A)
        else:
            from scipy.sparse.linalg import splu
            self.lu = splu(self.A.tocsc())
        return self

    def __call__(self, b):
        return self.pardiso.solve(self.A, b).ravel() if self.pardiso else self.lu.solve(b)


class Split:
    """The operations of projectRFV on this mesh: gradient part of a force, and the force rebuilt from its curl."""

    def __init__(self, m):
        self.m = m
        one = np.ones(m.nf), np.ones(m.nw)
        N = m.laplacian(*one, 1).tolil()
        N[0, :] = 0
        N[0, 0] = 1                                    # the potential is fixed in the first cell
        self.neumann, self.dirichlet = Solver(N.tocsr()), Solver(m.laplacian(*one, 0))

    def potential(self, f):
        m = self.m
        b = m.D @ np.einsum("fi,fi->f", m.I @ f[:, :2], m.Sf[:, :2])
        b[0] = 0
        return self.neumann(b)

    def divergence_free(self, f):
        phi = self.potential(f)
        return f[:, :2] - np.stack([G @ phi for G in self.m.G[1]], 1)

    def curl(self, f):
        return self.m.G[1][0] @ f[:, 1] - self.m.G[1][1] @ f[:, 0]

    def from_curl(self, omega):
        m = self.m
        psi = self.dirichlet(-omega * m.V)
        return np.stack([m.G[0][1] @ psi, -(m.G[0][0] @ psi)], 1)
