#!/usr/bin/env bash
# Step 7: the square duct at the six bulk Reynolds numbers of the toolkit: target, split, exact injection and
# injection of w alone. Independent of the other steps.
#
#   bash scripts/7_duct.sh [Re...]                    all six by default: 12 runs of a few minutes to an hour
source "$(dirname "$0")/settings.sh"
SRC=$MTF_TOOLKIT/data/square-duct
DUCT=$MTF_WORK/duct
ALL_RE=${*:-2200 2400 2600 2900 3200 3500}

step "eddy viscosity and target"
for r in $ALL_RE; do
    c=$DUCT/$r/exact
    [ -d "$c" ] && continue
    rm -rf "$c.part" && mkdir -p "$DUCT/$r" && cp -r "$SRC/$r" "$c.part" && mkdir -p "$c.part/logs"
    (
        cd "$c.part" || exit 1
        mv 0/nut 0/nutRans && cp 0/Udns 0/U && cp 0/Rdns 0/R
        utility logs/calculateNut.log calculateNut && utility logs/calculateRFVperp.log calculateRFVperp || exit 1
        rm -f 0/U 0/R 0/phi && cp 0/Urans 0/U
        foamDictionary constant/turbulenceProperties -entry RAS.RASModel -set evRFV > /dev/null 2>&1
        foamDictionary system/controlDict -entry purgeWrite -set 1 > /dev/null 2>&1
        for f in writeCellCentres writeCellVolumes "grad(p)"; do utility "logs/$f.log" postProcess -func "$f" -time 0 || exit 1; done
        sed -E 's/^([[:space:]]*object[[:space:]]+).*;/\1gradPkeps;/' "0/grad(p)" > 0/gradPkeps
    ) || exit 1
    mv "$c.part" "$c"
    echo "  $r"
done

step "split"
for r in $ALL_RE; do
    echo "$DUCT/$r/exact tStar"
    echo "$DUCT/$r/exact gradPkeps"
done | project_all || exit 1

step "runs"
bash "$SCRIPTS/run_cases.sh" $(for r in $ALL_RE; do echo "$DUCT/$r/exact"; done)
mapfile -t cases < <(python "$SCRIPTS/duct.py" make)
[ ${#cases[@]} -gt 0 ] && bash "$SCRIPTS/run_cases.sh" "${cases[@]}"

step "results"
python "$SCRIPTS/duct.py" results
