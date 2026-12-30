#!/usr/bin/env python3
"""Step 3: the forces of the regional tests. Used by 3_regions.sh; needs the split forces of step 2.

    python scripts/forces.py cut        forces set to zero in one region, region masks, the gradient part as a field
    python scripts/forces.py jobs       the calls of projectRFV that rebuild a force from its curl
    python scripts/forces.py combine    curl of the trees inside a region, of t* outside

Fields in 0/ of the base cases; <r> is a region (common.py), <r>_in and <r>_out the same with its edges moved:

    tStarGrad                     gradient part of t*
    tStar_cut_<r>                 t* set to zero in the region
    tStarSol_cut_<r>              its divergence-free part w set to zero in the region
    tStarSolD_cut_<r>             the same with the remainder of Perot's wall condition (alpha = 1.0 only)
    tStarSol_sr_separation        w, with the symbolic-regression force (its divergence-free part) in the separation region
    curl_all, curl_<r>            force rebuilt from the curl of t*, the curl set to zero in the region
    curl_trees_<r>                the curl in the region taken from the trees trained on w
    trees_w_no_curl_outer-flow    the trees trained on w, their own curl set to zero in the outer flow
"""
import os
import sys

import numpy as np

import common as c

PEROT_HILL = "1p0"


def path(hill, name):
    return os.path.join(c.case_dir(hill), "0", name)


def field(hill, name):
    return c.read_field(path(hill, name))


def curl_regions():
    """Every region with its three placements of the edges, and the outer flow of the earlier study."""
    return [r + e for r in c.REGIONS for e in c.EDGES] + ["outer-flow-0.5h"]


def cells(name, D):
    for e in ("_in", "_out", ""):
        if name.endswith(e):
            return c.region(name[:len(name) - len(e)], D, e)


def cut():
    for s in c.HILLS:
        D, t, w = c.data(s), field(s, "tStar"), field(s, "tStarSol")
        put = lambda name, v: c.write_field(path(s, "tStar"), path(s, name), v)            # noqa: E731
        put("tStarGrad", t - w)
        for r in c.REGIONS:
            k = c.region(r, D)[:, None]
            put(f"tStar_cut_{r}", t * ~k)
            put(f"tStarSol_cut_{r}", w * ~k)
            if s == PEROT_HILL:
                put(f"tStarSolD_cut_{r}", field(s, "tStarSolD") * ~k)
        put("tStarSol_sr_separation", np.where(c.region("separation", D)[:, None], field(s, "sr_meanSol"), w))
        for r in curl_regions():
            c.write_field(path(s, "V"), path(s, f"chi_{r}"), cells(r, D).astype(float), "[0 0 0 0 0 0 0]")
        print(f"  hill_{s}: " + ", ".join(f"{r} {int(c.region(r, D).sum())}" for r in c.REGIONS) + " cells")


def jobs():
    for s in c.HILLS:
        case = c.case_dir(s)
        for f, out in (("tStar", "curl"), ("trees_w", "trees_curl")):
            print(f"{case} {f} -curl -out {out}_all")
            for r in curl_regions():
                if f == "tStar" or r != "outer-flow-0.5h":
                    print(f"{case} {f} -curl -mask chi_{r} -out {out}_{r}")


def combine():
    """The rebuilt force is linear in the curl: t* outside the region plus the trees inside it."""
    for s in c.HILLS:
        whole = field(s, "trees_curl_all")
        for r in curl_regions():
            if r != "outer-flow-0.5h":
                rest = field(s, f"trees_curl_{r}")
                c.write_field(path(s, "tStar"), path(s, f"curl_trees_{r}"), field(s, f"curl_{r}") + whole - rest)
                if r == "outer-flow":
                    c.write_field(path(s, "tStar"), path(s, "trees_w_no_curl_outer-flow"), rest)
        print(f"  hill_{s}: done")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["cut"], ["jobs"], ["combine"]):
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
