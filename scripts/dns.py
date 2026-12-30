#!/usr/bin/env python3
"""The DNS of Xiao et al. (2020) on its own grids, and its mean pressure on the RANS meshes.

    python scripts/dns.py                              -> work/data/dns_pressure.npz

Needs a clone of https://github.com/xiaoh/para-database-for-PIML (set MTF_DNS). The pressure is not used in t*, so that it
tests the pressure recovered by the split. In four of the five cases the stored pressure is multiplied by the time step
of the DNS; the factors below are checked with the mean momentum balance on the DNS grid (slope 1).

dns_pressure.npz holds for each hill, in units of Ub^2: P_<hill> and k_<hill>, mean pressure and turbulent kinetic energy
at the cell centres, and row_<hill>, the pressure 0.03h above the lower wall at the x of the first cell row.
"""
import os
import re

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import common as c

FACTOR = {"0p5": 1 / 0.0005, "0p8": 1 / 0.00075, "1p0": 1.0, "1p2": 1 / 0.00075, "1p5": 1 / 0.00075}
UB = c.UB / 0.028                                      # volume-averaged velocity over the bulk velocity at the crest
NAMES = {"UMEAN": "u", "VMEAN": "v", "WMEAN": "w", "PMEAN": "p", "UUMEAN": "uu", "VVMEAN": "vv", "WWMEAN": "ww",
         "UVMEAN": "uv", "UWMEAN": "uw", "VWMEAN": "vw"}


def load(hill):
    """Grid lines x, y and the fields [j, i], in units of h and of the bulk velocity at the crest."""
    d = os.path.join(c.DNS, "pehill-5-cases-DNS", f"case_{hill}", "dns-data")
    c.need(d)
    f = {}
    if os.path.exists(os.path.join(d, "mean_files.dat")):
        for name, keys in (("mean_files", ("u", "v", "w", "p")), ("rms_files1", ("uu", "vv", "ww")), ("rms_files2", ("uv", "uw", "vw"))):
            a = np.loadtxt(os.path.join(d, name + ".dat"))
            x, y = np.unique(a[:, 0]), np.unique(a[:, 1])
            f.update({k: a[:, 2 + i].reshape(len(y), len(x)) for i, k in enumerate(keys)})
        return x, y, f
    for name in ("mean", "rms_1", "rms_2"):
        with open(os.path.join(d, name + ".vtr"), "rb") as fh:
            text = fh.read()
        q = {re.search(rb'Name="(\w+)"', m.group(1)).group(1).decode(): np.array(m.group(2).split(), float)
             for m in re.finditer(rb"<DataArray\s([^>]*)>(.*?)</DataArray>", text, re.S)}
        x, y = q["X_COORDINATES"], q["Y_COORDINATES"]
        f.update({NAMES[k]: v.reshape(len(y), len(x)) for k, v in q.items() if k in NAMES})
    return x, y, f


def interpolator(x, y, q, extra=6):
    """Linear interpolation on the DNS grid, periodic in x; takes points (y, x)."""
    period = x[-1] + x[1] - x[0]
    xp = np.r_[x[-extra:] - period, x, x[:extra] + period]
    return RegularGridInterpolator((y, xp), np.concatenate([q[:, -extra:], q, q[:, :extra]], 1), bounds_error=False, fill_value=None)


def momentum_balance(x, y, f, k, nu=1 / 5600):
    """Slope of k times the stored pressure gradient against the rest of the mean momentum balance."""
    ddx = lambda q: (np.roll(q, -1, 1) - np.roll(q, 1, 1)) / (2 * (x[1] - x[0]))       # noqa: E731
    ddy = lambda q: np.gradient(q, y, axis=0)                                          # noqa: E731
    u, v = f["u"], f["v"]
    rx = -(ddx(u * u + f["uu"]) + ddy(u * v + f["uv"])) + nu * (ddx(ddx(u)) + ddy(ddy(u)))
    ry = -(ddx(u * v + f["uv"]) + ddy(v * v + f["vv"])) + nu * (ddx(ddx(v)) + ddy(ddy(v)))
    s = (y > 1.3) & (y < 2.8)
    gx, gy = k * ddx(f["p"])[s].ravel(), k * ddy(f["p"])[s].ravel()
    A = np.r_[np.c_[gx, -np.ones(gx.size)], np.c_[gy, np.zeros(gy.size)]]              # with the driving force
    return np.linalg.lstsq(A, np.r_[rx[s].ravel(), ry[s].ravel()], rcond=None)[0][0]


if __name__ == "__main__":
    out = {}
    for s, k in FACTOR.items():
        D, (x, y, f) = c.data(s), load(s)
        P = interpolator(x, y, k * f["p"] / UB ** 2)
        K = interpolator(x, y, 0.5 * (f["uu"] + f["vv"] + f["ww"]) / UB ** 2)
        out[f"P_{s}"], out[f"k_{s}"] = P(D["C"][:, ::-1]), K(D["C"][:, ::-1])
        out[f"row_{s}"] = P(D["C"][D["row"], ::-1] + [0.03, 0.0])
        print(f"  {s}: pressure factor {k:.6g}, slope of the momentum balance {momentum_balance(x, y, f, k):.4f}")
    np.savez_compressed(os.path.join(c.DATA, "dns_pressure.npz"), **{k: v.astype("f4") for k, v in out.items()})
