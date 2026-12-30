#!/usr/bin/env bash
# Run simpleFoam in several cases, NJOBS at a time (default 6).
#
#   bash scripts/run_cases.sh <case>...
#
# A finished case holds the file .run_done and is skipped, so that an interrupted batch can be started again. A run
# that was cut off starts again from its beginning. Runs stop by themselves at the residuals set in fvSolution.
source "$(dirname "$0")/settings.sh"
[ $# -gt 0 ] || { echo "nothing to run"; exit 0; }

run_one() {
    cd "$1" || return 1
    [ -f .run_done ] && return 0
    find . -maxdepth 1 -type d -regextype posix-extended -regex '\./[0-9.]+(e[-+]?[0-9]+)?' ! -name 0 -exec rm -rf {} +
    local t=$SECONDS
    { simpleFoam > log.simpleFoam 2>&1; } 2> /dev/null
    grep -q "SIMPLE solution converged" log.simpleFoam && touch .run_done
    # OpenFOAM reports the time, which advances by 0.01 per iteration in these cases
    echo "  $(date +%T) ${1#"$MTF_WORK"/}: $(awk '/SIMPLE solution converged/ {printf "converged after %.0f iterations", 100 * $5; ok = 1}
        END {if (!ok) printf "NOT CONVERGED, see its log.simpleFoam"}' log.simpleFoam), $(((SECONDS - t + 30) / 60)) min"
}
export -f run_one
printf '%s\n' "$@" | xargs -P "$NJOBS" -I{} bash -c 'run_one "$1"' _ {}
