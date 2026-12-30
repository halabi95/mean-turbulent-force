#!/usr/bin/env bash
# Step 4: run the injections and collect their results. Needs steps 1 to 3.
#
#   bash scripts/4_runs.sh [group...]                 groups: split models variants regions; all by default
#
# 434 runs. With the Python package pypardiso, the second solver first predicts every solution (about 5 seconds each), and
# simpleFoam then needs a few hundred iterations: about two hours in all on six cores. Without it, or with MTF_STARTS=0,
# the runs start from the exact injection, as most runs of the paper did, and need 10 000 to 60 000 iterations: about two
# days. Both ways end at the same solution, up to the residual at which the runs stop (see README.md).
source "$(dirname "$0")/settings.sh"
run_groups=${*:-split models variants regions}

for g in $run_groups; do
    step "group $g"
    if [ "${MTF_STARTS:-1}" = 1 ] && python -c "import pypardiso" 2> /dev/null; then
        python "$SCRIPTS/second_solver.py" starts "$g" || exit 1
    fi
    mapfile -t cases < <(python "$SCRIPTS/runs.py" make "$g")
    echo "  ${#cases[@]} runs"
    [ ${#cases[@]} -gt 0 ] && bash "$SCRIPTS/run_cases.sh" "${cases[@]}"
done

step "results"
python "$SCRIPTS/runs.py" results
