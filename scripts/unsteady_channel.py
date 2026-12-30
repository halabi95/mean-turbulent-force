#!/usr/bin/env python3
"""Does the split still work in an unsteady flow with an inlet and an outlet?

A plane channel with a prescribed, pulsating inlet velocity, no-slip walls and a prescribed outlet pressure
(p = 0) is driven by a body force that changes in time. The same flow is computed three times:

  f        the force itself
  w        its divergence-free part, with phi = 0 at the outlet, where the pressure is prescribed
  w_N      its divergence-free part, with no flux of w through the outlet (the wall condition used there too)

Expected: f and w give the same velocity to round-off at every time step, although phi changes in time.
w_N gives another flow, because its phi is not constant along the outlet and the prescribed pressure cannot
absorb it.

Staggered grid, explicit Euler with an exact projection (sparse LU). Self-contained, runs in about a minute:

    python scripts/unsteady_channel.py
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

LX, LY, NX, NY = 6.0, 1.0, 192, 32
RE, DT, STEPS = 200.0, 2.0e-3, 5000
dx, dy = LX / NX, LY / NY
xc, yc = (np.arange(NX) + 0.5) * dx, (np.arange(NY) + 0.5) * dy
xf, yf = np.arange(NX + 1) * dx, np.arange(NY + 1) * dy
Xu, Yu = np.meshgrid(xf, yc, indexing="ij")            # u on the vertical faces, including inlet and outlet
Xv, Yv = np.meshgrid(xc, yf, indexing="ij")            # v on the horizontal faces, including the walls


def force(t):
    """A force with a strong gradient part and a rotational part, both changing in time."""
    a, b = 1.0 + 0.6 * np.sin(2.1 * t), np.cos(1.3 * t)
    px = lambda x, y: np.cos(1.7 * x + 0.4 * t) * np.cos(2.5 * y + 0.3)
    e = 1e-4
    fx = 0.8 * a * (px(Xu + e, Yu) - px(Xu - e, Yu)) / (2 * e) + 0.5 * b * np.sin(np.pi * Yu) * np.sin(1.1 * Xu)
    fy = 0.8 * a * (px(Xv, Yv + e) - px(Xv, Yv - e)) / (2 * e) + 0.7 * a * np.exp(-(Xv - 2.5) ** 2) * np.sin(np.pi * Yv)
    return fx, fy


def laplacian(outlet):
    """Discrete div(grad): zero normal gradient at the inlet and the walls; at the outlet the value 0 on the
    face ("fixed") or zero normal gradient ("closed")."""
    ex = np.ones(NX)
    Ax = sp.diags([ex[:-1], -2 * ex, ex[:-1]], [-1, 0, 1]).tolil()
    Ax[0, 0] = -1.0
    Ax[-1, -1] = -3.0 if outlet == "fixed" else -1.0
    ey = np.ones(NY)
    Ay = sp.diags([ey[:-1], -2 * ey, ey[:-1]], [-1, 0, 1]).tolil()
    Ay[0, 0] = Ay[-1, -1] = -1.0
    A = sp.kron(Ax / dx ** 2, sp.eye(NY)) + sp.kron(sp.eye(NX), Ay / dy ** 2)
    A = A.tolil()
    if outlet == "closed":                             # one value has to be fixed
        A[0, :] = 0.0
        A[0, 0] = 1.0
    return sla.splu(A.tocsc())


def div(u, v):
    return (u[1:] - u[:-1]) / dx + (v[:, 1:] - v[:, :-1]) / dy


def grad(q, outlet):
    """Gradient on the faces where the velocity is not prescribed (zero on the inlet and the walls)."""
    gx, gy = np.zeros((NX + 1, NY)), np.zeros((NX, NY + 1))
    gx[1:-1] = (q[1:] - q[:-1]) / dx
    if outlet == "fixed":
        gx[-1] = (0.0 - q[-1]) / (0.5 * dx)
    gy[:, 1:-1] = (q[:, 1:] - q[:, :-1]) / dy
    return gx, gy


LU = {o: laplacian(o) for o in ("fixed", "closed")}


def split(fx, fy, outlet):
    """Divergence-free part of the force: no flux through inlet and walls, outlet as given."""
    fx, fy = fx.copy(), fy.copy()
    fx[0] = 0.0
    fy[:, 0] = fy[:, -1] = 0.0
    if outlet == "closed":
        fx[-1] = 0.0
    r = div(fx, fy).ravel()
    if outlet == "closed":
        r[0] = 0.0
    phi = LU[outlet].solve(r).reshape(NX, NY)
    gx, gy = grad(phi, outlet)
    return fx - gx, fy - gy, phi


def inlet(t):
    return 6.0 * yc * (1.0 - yc) * (1.0 + 0.3 * np.sin(2.0 * t))


def step(u, v, fx, fy, t):
    """One explicit Euler step and an exact projection onto divergence-free velocities, with p = 0 at the outlet."""
    ue = np.vstack([u, u[-1:]])                        # zero gradient behind the outlet
    un = np.hstack([-u[:, :1], u, -u[:, -1:]])         # no slip
    ve = np.vstack([-v[:1], v, v[-1:]])                # v = 0 at the inlet
    # u momentum, faces 1 .. NX
    uc = 0.5 * (ue[1:] + ue[:-1])
    vc = 0.5 * (ve[1:-1] + ve[2:])                     # v at the corners of the u cells, faces 1 .. NX
    uy = 0.5 * (un[1:, 1:] + un[1:, :-1])
    conv = (uc[1:] ** 2 - uc[:-1] ** 2) / dx + (vc[:, 1:] * uy[:, 1:] - vc[:, :-1] * uy[:, :-1]) / dy
    visc = (ue[2:] - 2 * ue[1:-1] + ue[:-2]) / dx ** 2 + (un[1:, 2:] - 2 * un[1:, 1:-1] + un[1:, :-2]) / dy ** 2
    us = u.copy()
    us[1:] += DT * (-conv + visc / RE + fx[1:])
    # v momentum, inner faces
    uv = 0.5 * (u[:, 1:] + u[:, :-1])                  # u at the corners of the v cells
    vx = 0.5 * (ve[1:, 1:-1] + ve[:-1, 1:-1])
    vm = 0.5 * (v[:, 1:] + v[:, :-1])
    conv = (uv[1:] * vx[1:] - uv[:-1] * vx[:-1]) / dx + (vm[:, 1:] ** 2 - vm[:, :-1] ** 2) / dy
    visc = (ve[2:, 1:-1] - 2 * ve[1:-1, 1:-1] + ve[:-2, 1:-1]) / dx ** 2 + (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / dy ** 2
    vs = v.copy()
    vs[:, 1:-1] += DT * (-conv + visc / RE + fy[:, 1:-1])
    us[0] = inlet(t + DT)
    p = LU["fixed"].solve(div(us, vs).ravel() / DT).reshape(NX, NY)
    gx, gy = grad(p, "fixed")
    return us - DT * gx, vs - DT * gy, p


def main():
    state = {k: (np.tile(inlet(0.0), (NX + 1, 1)), np.zeros((NX, NY + 1))) for k in ("f", "w", "w_N")}
    worst = {"w": 0.0, "w_N": 0.0}
    perr = share = 0.0
    for n in range(STEPS):
        t = n * DT
        fx, fy = force(t)
        wx, wy, phi = split(fx, fy, "fixed")
        nx, ny, _ = split(fx, fy, "closed")
        p = {}
        for k, F in (("f", (fx, fy)), ("w", (wx, wy)), ("w_N", (nx, ny))):
            u, v, p[k] = step(*state[k], *F, t)
            state[k] = (u, v)
        size = np.sqrt((state["f"][0] ** 2).mean() + (state["f"][1] ** 2).mean())
        for k in worst:
            d = np.sqrt(((state[k][0] - state["f"][0]) ** 2).mean() + ((state[k][1] - state["f"][1]) ** 2).mean())
            worst[k] = max(worst[k], d / size)
        # the pressure of the run with w must be the pressure of the run with f, minus phi
        perr = max(perr, np.abs(p["w"] - (p["f"] - phi)).max() / np.abs(p["f"]).max())
        share += (1 - (np.sum(wx[1:] ** 2) + np.sum(wy[:, 1:-1] ** 2)) / (np.sum(fx[1:] ** 2) + np.sum(fy[:, 1:-1] ** 2))) / STEPS
    print(f"grid {NX} x {NY}, Re = {RE:.0f}, {STEPS} steps to t = {STEPS * DT:.0f}; about {100 * share:.0f}% of the force is a gradient")
    print("largest velocity difference over all time steps, relative to the velocity with f:")
    print(f"  w,   phi = 0 at the outlet:        {worst['w']:.1e}")
    print(f"  w_N, no flux through the outlet:   {worst['w_N']:.1e}")
    print(f"pressure with w against (pressure with f) - phi: {perr:.1e} of the largest pressure")
    print(f"largest divergence of the velocity: {np.abs(div(*state['f'])).max():.1e}")


if __name__ == "__main__":
    main()
