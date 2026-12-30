#!/usr/bin/env bash
# Step 8: the smaller checks. Needs steps 1 to 4.
#
#   bash scripts/8_checks.sh                          10 short runs; the second solver takes about an hour
source "$(dirname "$0")/settings.sh"
OUT=$MTF_WORK/results

step "pressure of the DNS (Table II, Fig. 2)"
if [ -d "$MTF_DNS" ]; then python "$SCRIPTS/dns.py"; else echo "  skipped: $MTF_DNS not found"; fi

step "non-orthogonal corrections of the split"
for a in $ALL_HILLS; do
    for n in 0 2 5; do
        f=tStar_${n}correctors
        sed -E "s/^([[:space:]]*object[[:space:]]+).*;/\1$f;/" "$CASES/hill_$a/0/tStar" > "$CASES/hill_$a/0/$f"
        echo "$CASES/hill_$a $f -nonOrth $n"
    done
done | project_all && python "$SCRIPTS/checks.py" correctors

step "walls, streak and ripples"
python "$SCRIPTS/checks.py" walls

step "bulk velocity"
mapfile -t cases < <(python "$SCRIPTS/bulk_velocity.py" make)
[ ${#cases[@]} -gt 0 ] && bash "$SCRIPTS/run_cases.sh" "${cases[@]}"
python "$SCRIPTS/bulk_velocity.py" results

step "unsteady channel with inlet and outlet"
python "$SCRIPTS/unsteady_channel.py" | tee "$OUT/unsteady_channel.txt"

step "trees trained again on parts of their training cells (Table X)"
python "$SCRIPTS/tree_spread.py"

step "second solver"
python "$SCRIPTS/second_solver.py" regions
python "$SCRIPTS/second_solver.py" nut
python "$SCRIPTS/second_solver.py" edges

step "results"
python "$SCRIPTS/runs.py" results
