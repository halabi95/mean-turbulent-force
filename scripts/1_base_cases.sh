#!/usr/bin/env bash
# Step 1: the base case of each hill in work/cases/hill_<hill>: eddy viscosity and target t* from the DNS fields of the
# toolkit, the split of t*, the exact injection, and the data file work/data/hill_<hill>.npz.
#
#   bash scripts/1_base_cases.sh [hill...]            all five hills by default: 5 runs of 20 to 60 minutes
source "$(dirname "$0")/settings.sh"
HILLS=${*:-$ALL_HILLS}
SRC=$MTF_TOOLKIT/data/periodic-hills
[ -d "$SRC" ] || { echo "$SRC not found: clone the toolkit or set MTF_TOOLKIT (see README.md)"; exit 1; }

step "eddy viscosity and target"
for a in $HILLS; do
    c=$CASES/hill_$a
    [ -d "$c" ] && continue
    rm -rf "$c.part" && cp -r "$SRC/$a" "$c.part" && mkdir -p "$c.part/logs"
    (
        cd "$c.part" || exit 1
        mv 0/nut 0/nutRans && cp 0/Udns 0/U && cp 0/Rdns 0/R
        utility logs/calculateNut.log calculateNut && utility logs/calculateRFVperp.log calculateRFVperp || exit 1
        rm -f 0/U 0/R 0/phi && cp 0/Urans 0/U
        foamDictionary constant/turbulenceProperties -entry RAS.RASModel -set evRFV > /dev/null 2>&1
        foamDictionary system/controlDict -entry purgeWrite -set 1 > /dev/null 2>&1
        for f in writeCellCentres writeCellVolumes "grad(U)" "grad(p)"; do
            utility "logs/$f.log" postProcess -func "$f" -time 0 || exit 1
        done
    ) || exit 1
    mv "$c.part" "$c"
    echo "  hill_$a"
done

step "split of the target, with the pressure's wall condition and with Perot's"
for a in $HILLS; do
    echo "$CASES/hill_$a tStar"
    echo "$CASES/hill_$a tStar -dirichlet"
done | project_all || exit 1
for a in $HILLS; do echo "  hill_$a: $(grep -m1 "gradient part" "$CASES/hill_$a/logs/projectRFV.tStar.log" | sed 's/^ *//')"; done

step "exact injections"
bash "$SCRIPTS/run_cases.sh" $(for a in $HILLS; do echo "$CASES/hill_$a"; done)

step "data files and errors against the DNS"
python "$SCRIPTS/hill_data.py" $HILLS || exit 1
python "$SCRIPTS/runs.py" results && python "$SCRIPTS/tables.py" 1
