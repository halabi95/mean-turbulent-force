#!/usr/bin/env bash
# Step 6: the mesh check at alpha = 1.0. Needs step 4 for this hill and the DNS database (MTF_DNS).
#
#   bash scripts/6_finer_mesh.sh                      14 runs, about an hour each
source "$(dirname "$0")/settings.sh"
F=$CASES/hill_1p0_fine

step "refined mesh, eddy viscosity and target"
[ -d "$F" ] || python "$SCRIPTS/finer_mesh.py" prepare || exit 1
if [ ! -f "$F/0/tStar" ]; then
    (
        cd "$F" || exit 1
        cp 0/Udns 0/U && cp 0/Rdns 0/R && rm -f 0/phi
        utility logs/calculateNut.log calculateNut && utility logs/calculateRFVperp.log calculateRFVperp || exit 1
        rm -f 0/U 0/R 0/phi
    ) || exit 1
fi

step "split and forces"
printf '%s\n' "$F tStar" "$F tStar -dirichlet" "$F tStar -curl -out curl_all" | project_all || exit 1
python "$SCRIPTS/finer_mesh.py" forces || exit 1
{
    for r in near-wall outer-flow reattachment recirc-core separation shear-layer windward; do echo "$F tStar -curl -mask chi_$r -out curl_$r"; done
    for m in trees trees_w; do echo "$F $m"; done
} | project_all || exit 1

step "runs"
bash "$SCRIPTS/run_cases.sh" "$F"
mapfile -t cases < <(python "$SCRIPTS/finer_mesh.py" make)
[ ${#cases[@]} -gt 0 ] && bash "$SCRIPTS/run_cases.sh" "${cases[@]}"

step "results"
python "$SCRIPTS/finer_mesh.py" results
