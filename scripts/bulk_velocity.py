#!/usr/bin/env python3
"""How much of the exact-injection error comes from the prescribed bulk velocity?

The toolkit's cases prescribe the same volume-averaged velocity on all five hills, while the DNS average differs from hill
to hill. Here the exact injection and the run without a force are repeated with the DNS average.

    python scripts/bulk_velocity.py make        two cases per hill in work/bulk, started from the runs of steps 1 and 4
    python scripts/bulk_velocity.py results     bulk_velocity.csv
"""
import os
import re
import shutil
import sys

import common as c
import runs

BULK = os.path.join(c.WORK, "bulk")


def dns_average(D, U):
    return (D["V"] * U[:, 0]).sum() / D["V"].sum()


def make():
    for s in c.HILLS:
        base = c.case_dir(s)
        ub = dns_average(c.data(s), c.read_field(os.path.join(base, "0", "Udns")))
        for name, source in (("exact", base), ("none", os.path.join(c.RUNS, f"{s}_none"))):
            out = os.path.join(BULK, f"{s}_{name}")
            if os.path.exists(os.path.join(out, ".run_done")):
                continue
            runs.link_case(base, out)
            last = os.path.join(source, c.last_time(source))
            for f in ("U", "p", "phi"):
                if os.path.exists(os.path.join(last, f)):
                    shutil.copy(os.path.join(last, f), os.path.join(out, "0", f))
            for f in ("nut", "tStar"):
                shutil.copy(os.path.join(source, "0", f), os.path.join(out, "0", f))
            path = os.path.join(out, "constant", "fvOptions")
            with open(path) as fh:
                text = fh.read()
            with open(path, "w") as fh:
                fh.write(re.sub(r"(Ubar\s+\(\s*)[-+0-9.eE]+", lambda m: m.group(1) + f"{ub:.8g}", text))
            print(out)


def results():
    rows = []
    for s in c.HILLS:
        base = c.case_dir(s)
        dns = c.read_field(os.path.join(base, "0", "Udns"))
        U = {"exact": c.solution(base)[0], "none": c.solution(os.path.join(c.RUNS, f"{s}_none"))[0]}
        V = {k: c.solution(os.path.join(BULK, f"{s}_{k}"))[0] for k in U}
        row = dict(hill=s, prescribed_over_dns=c.UB / dns_average(c.data(s), dns))
        for name, q in (("prescribed", U), ("dns_average", V)):
            for i, u in enumerate(("ux", "uy")):
                row[f"exact_{u}_{name}"] = c.error(q["exact"][:, i], dns[:, i])
                row[f"none_{u}_{name}"] = c.error(q["none"][:, i], q["exact"][:, i])
        rows.append(row)
    c.save_table("bulk_velocity.csv", rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a in (["make"], ["results"]):
        os.makedirs(BULK, exist_ok=True)
        globals()[a[0]]()
    else:
        sys.exit(__doc__)
