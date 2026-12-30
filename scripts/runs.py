#!/usr/bin/env python3
"""Step 4: the injection runs and their results. Every run injects one force of a base case, with the exact eddy
viscosity, and starts from the exact injection.

    python scripts/runs.py make <group> [hill...]     make the cases that still have to run and print their folders
    python scripts/runs.py results                    injections.csv, references.csv and split.csv in the results folder

Groups of runs (5 hills unless noted; the forces are explained in models.py and forces.py):

    split      21   w alone, its gradient part alone, no force, the force rebuilt from its curl, Perot's remainder
    models     75   the 15 models
    variants   36   trees trained on w with other settings and trimming rules (alpha = 0.5, 1.2 and 1.5)
    regions   302   one region at a time without the force or its curl, or with the curl of the trees
    so2        25   second-order convection
"""
import os
import re
import shutil
import sys

import numpy as np

import common as c
import forces
import models

GROUPS = ["split", "models", "variants", "regions", "so2"]


def group(name, hill):
    """Forces of a group at one hill."""
    if name == "split":
        return ["tStarSol", "tStarGrad", "none", "curl_all"] + (["tStarSolD"] if hill == forces.PEROT_HILL else [])
    if name == "models":
        return [m + "Sol" for m in models.MODELS]
    if name == "variants":
        return [m + "Sol" for m in models.VARIANTS] if hill in models.VARIANT_HILLS else []
    if name == "regions":
        cut = ["tStar", "tStarSol"] + (["tStarSolD"] if hill == forces.PEROT_HILL else [])
        curl = forces.curl_regions()
        return [f"{f}_cut_{r}" for f in cut for r in c.REGIONS] + ["tStarSol_sr_separation", "trees_w_no_curl_outer-flow"] \
            + [f"curl_{r}" for r in curl] + [f"curl_trees_{r}" for r in curl if r != "outer-flow-0.5h"]
    if name == "so2":
        return ["none", "tStarSol"] + [m + "Sol" for m in models.names("1p0_so2")]
    sys.exit(f"unknown group {name}: choose from {', '.join(GROUPS)}")


def potential(force):
    """The potential that the pressure is expected to gain, added to its starting field."""
    if force.startswith("tStarSolD"):
        return "tStarPotD"
    return None if force == "tStarGrad" or force.startswith("tStar_cut") else "tStarPot"


def injected(base, force):
    """Cell values of the force."""
    f = c.read_field(os.path.join(base, "0", "tStar" if force == "none" else force))
    return 0 * f if force == "none" else f


def make(hill, force):
    """One case. If second_solver.py has predicted its solution (work/starts), the run starts there and is much
    shorter; where it ends does not depend on the start."""
    out = os.path.join(c.RUNS, f"{hill}_{force}")
    if os.path.exists(os.path.join(out, ".run_done")):
        return None
    base = c.case_dir(hill)
    if c.status(base) != "converged":
        sys.exit(f"{base}: the exact injection has not converged yet")
    last, zero = os.path.join(base, c.last_time(base)), os.path.join(base, "0")
    link_case(base, out)
    for f in ("U", "p", "phi"):
        if os.path.exists(os.path.join(last, f)):
            shutil.copy(os.path.join(last, f), os.path.join(out, "0", f))
    shutil.copy(os.path.join(zero, "nut"), os.path.join(out, "0", "nut"))
    c.write_field(os.path.join(zero, "tStar"), os.path.join(out, "0", "tStar"), injected(base, force))
    U, p = os.path.join(out, "0", "U"), os.path.join(out, "0", "p")
    start = os.path.join(c.WORK, "starts", f"{hill}_{force}.npz")
    if os.path.exists(start):
        s = np.load(start)
        c.write_field(U, U, np.column_stack([s["U"], np.zeros(len(s["p"]))]))
        c.write_field(p, p, s["p"])
        if os.path.exists(os.path.join(out, "0", "phi")):
            os.remove(os.path.join(out, "0", "phi"))   # simpleFoam computes it from the new velocity
    elif potential(force):
        c.write_field(p, p, c.read_field(p) + c.read_field(os.path.join(zero, potential(force))))
    return out


def link_case(base, out):
    """Folders of a new case with the settings of the base case and a link to its mesh."""
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "0"))
    shutil.copytree(os.path.join(base, "system"), os.path.join(out, "system"))
    os.makedirs(os.path.join(out, "constant"))
    for f in os.listdir(os.path.join(base, "constant")):
        src, dst = os.path.join(base, "constant", f), os.path.join(out, "constant", f)
        os.symlink(os.path.realpath(src), dst) if f == "polyMesh" else shutil.copy(src, dst)


# ------------------------------------------------------------------------------------------ results
def flow(U, D, hill, reference):
    x = c.bubble(U, D, hill)
    return dict(ux=c.error(U[:, 0], reference[:, 0]), uy=c.error(U[:, 1], reference[:, 1])), \
        dict(x_sep=x[0], x_reat=x[1], bubble=x[2])


def results():
    runs, refs, split = [], [], []
    for so2 in ("", "_so2"):
        for hill in c.HILLS:
            base = c.case_dir(hill + so2)
            if c.status(base) != "converged":
                if os.path.isdir(base):
                    print(f"  hill_{hill}{so2} left out: no converged exact injection")
                continue
            D, zero = c.data(hill), os.path.join(base, "0")
            scheme = "second order" if so2 else "first order"
            Ue, pe = c.solution(base)
            Ud, Uk = (c.read_field(os.path.join(zero, f)) for f in ("Udns", "Urans"))
            for name, U in (("dns", Ud), ("exact injection", Ue), ("k-epsilon", Uk)):
                e, x = flow(U, D, hill, Ud)
                refs.append(dict(hill=hill, scheme=scheme, flow=name, ux_dns=e["ux"], uy_dns=e["uy"], **x))
            keep = {}
            for d in sorted(os.listdir(c.RUNS)):
                m = re.fullmatch(rf"{hill}{so2}_(?!so2_|fine_)(.+)", d)
                if not m:
                    continue
                case, row = os.path.join(c.RUNS, d), dict(hill=hill, scheme=scheme, force=m.group(1))
                row["status"] = c.status(case)
                if row["status"] == "converged":
                    U, p = c.solution(case)
                    e, x = flow(U, D, hill, Ue)
                    n = flow(U, D, hill, Ud)[0]
                    row.update(iterations=iterations(case), **e, ux_dns=n["ux"], uy_dns=n["uy"], **x)
                    if row["force"] == "tStarSol":
                        keep = dict(U_w=U[:, :2], p_w=p)
                runs.append(row)
            split.append(dict(hill=hill, scheme=scheme, **shares(base), **pressure(hill, D, pe, keep.get("p_w"), so2)))
            if so2:
                split[-1].update(change(hill, D))
            else:
                np.savez_compressed(os.path.join(c.DATA, f"solution_{hill}.npz"), U_exact=Ue[:, :2], p_exact=pe, **keep)
    c.save_table("injections.csv", runs)
    c.save_table("references.csv", refs)
    c.save_table("split.csv", split)
    bad = [f"{r['hill']}_{r['force']}" for r in runs if r["status"] != "converged"]
    print(f"  {len(runs)} runs" + (f"; not converged: {', '.join(bad)}" if bad else ", all converged"))


def iterations(case):
    """The time of a steady run advances by 0.01 per iteration in these cases."""
    return round(100 * float(c.last_time(case)))


def shares(base):
    """Volume-weighted shares of |t*|^2 printed by projectRFV."""
    out = {}
    for log, tag in (("projectRFV.tStar.log", ""), ("projectRFV.tStar-dirichlet.log", "_perot")):
        path = os.path.join(base, "logs", log)
        if os.path.exists(path):
            with open(path) as fh:
                text = fh.read()
            for key, name in (("gradient part", "gradient"), ("divergence-free part", "divergence_free"),
                              ("harmonic (flow-rate) part", "flow_rate"), ("driving part tStarDrv", "driving")):
                m = re.search(re.escape(key) + r":\s*([-+0-9.eE]+)", text)
                if m:
                    out[name + tag] = float(m.group(1))
    if "gradient" in out:
        out["cross_term"] = 1 - out["gradient"] - out["divergence_free"]
    return out


def pressure(hill, D, p_exact, p_w, so2):
    """Table II: spread of the pressure, and how closely t* follows the k-epsilon pressure gradient."""
    q = c.UB ** 2
    out = dict(sigma_p_k_epsilon=D["p_ke"].std() / q, sigma_p_exact=p_exact.std() / q)
    if p_w is not None:
        out["sigma_p_w"] = p_w.std() / q
    dns = os.path.join(c.DATA, "dns_pressure.npz")
    if os.path.exists(dns):
        d = np.load(dns)
        P, K = d[f"P_{hill}"].astype(float), d[f"k_{hill}"].astype(float)              # already divided by Ub^2
        out["sigma_p_dns"] = (P + 2 / 3 * K).std()
        out["r_k_epsilon_dns"] = np.corrcoef(D["p_ke"], P)[0, 1]
        if p_w is not None:
            out["r_w_dns"] = np.corrcoef(p_w, P + 2 / 3 * K)[0, 1]
    if so2:
        return out
    away = c.region("outer-flow-0.5h", D)              # more than 0.5h from both walls
    g, t, w = (c.to_frame(D, D[f]) for f in ("dp_ke", "tstar", "w"))
    for i in range(2):
        out[f"r{i + 1}"] = np.corrcoef(t[away, i], g[away, i])[0, 1]
        out[f"r{i + 1}_w"] = np.corrcoef(w[away, i], g[away, i])[0, 1]
    for name, k in (("matched", away), ("matched_all_cells", slice(None))):
        a, b = D["tstar"][k], D["dp_ke"][k]
        a, b = a - a.mean(0), b - b.mean(0)
        out[name] = (a * b).sum() ** 2 / ((a ** 2).sum() * (b ** 2).sum())
    return out


def change(hill, D):
    """Relative change of t* and w with second-order convection, volume-weighted, in percent."""
    out = {}
    for name, f in (("t", "tStar"), ("w", "tStarSol")):
        a, b = (c.read_field(os.path.join(c.case_dir(hill + s), "0", f)) for s in ("", "_so2"))
        out[f"change_{name}"] = 100 * np.sqrt((D["V"][:, None] * (b - a) ** 2).sum() / (D["V"][:, None] * a ** 2).sum())
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["results"]:
        results()
    elif a[:1] == ["make"] and len(a) > 1:
        os.makedirs(c.RUNS, exist_ok=True)
        for hill in a[2:] or c.HILLS:
            hill += "_so2" if a[1] == "so2" else ""
            for force in group(a[1], hill[:3]):
                case = make(hill, force)
                if case:
                    print(case)
    else:
        sys.exit(__doc__)
