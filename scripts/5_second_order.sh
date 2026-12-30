#!/usr/bin/env bash
# Step 5: the main results with second-order convection. For each hill a copy of the base case,
# work/cases/hill_<hill>_so2, with div(phi,U) set to linearUpwind; t* is computed again with this scheme, the trees are
# trained again. Needs step 1.
#
#   bash scripts/5_second_order.sh                    30 runs of 10 to 60 minutes
source "$(dirname "$0")/settings.sh"

step "target with second-order convection"
for a in $ALL_HILLS; do
    b=$CASES/hill_$a c=$CASES/hill_${a}_so2
    [ -d "$c" ] && continue
    [ -f "$b/.run_done" ] || { echo "hill_$a: run step 1 first"; exit 1; }
    t=$(find "$b" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9.]+' ! -name 0 -printf '%f\n' | sort -g | tail -n 1)
    rm -rf "$c.part" && mkdir -p "$c.part/0" "$c.part/logs" && cp -r "$b/constant" "$b/system" "$c.part/"
    for f in C V "grad(U)" "grad(p)" Rdns Udns Urans epsilon k nut nutRans; do cp "$b/0/$f" "$c.part/0/"; done
    (
        cd "$c.part" || exit 1
        foamDictionary system/fvSchemes -entry "divSchemes/div(phi,U)" -set "Gauss linearUpwind grad(U)" > /dev/null 2>&1
        cp 0/Udns 0/U && cp 0/Rdns 0/R                                       # no 0/phi here: the flux must come from Udns
        utility logs/calculateRFVperp.log calculateRFVperp || exit 1
        rm -f 0/U 0/R 0/phi
        for f in U p phi; do cp "$b/$t/$f" 0/; done                          # start from the first-order solution
    ) || exit 1
    mv "$c.part" "$c"
    echo "  hill_${a}_so2: $(foamDictionary "$c/system/fvSchemes" -entry "divSchemes/div(phi,U)" -value 2> /dev/null)"
done

step "split and exact injections"
for a in $ALL_HILLS; do echo "$CASES/hill_${a}_so2 tStar"; done | project_all || exit 1
bash "$SCRIPTS/run_cases.sh" $(for a in $ALL_HILLS; do echo "$CASES/hill_${a}_so2"; done)
python "$SCRIPTS/hill_data.py" $(for a in $ALL_HILLS; do echo "${a}_so2"; done) || exit 1

step "trees"
python "$SCRIPTS/models.py" train so2 || exit 1
rm -f "$CASES"/hill_*_so2/logs/projectRFV.trees*
for a in $ALL_HILLS; do
    for m in $(python "$SCRIPTS/models.py" names "${a}_so2"); do echo "$CASES/hill_${a}_so2 $m"; done
done | project_all || exit 1

step "runs"
mapfile -t cases < <(python "$SCRIPTS/runs.py" make so2)
[ ${#cases[@]} -gt 0 ] && bash "$SCRIPTS/run_cases.sh" "${cases[@]}"

step "results"
python "$SCRIPTS/runs.py" results
