# Settings and helpers for all steps; every step loads this file. Change the paths here or set them in the shell.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export MTF_WORK=${MTF_WORK:-$REPO/work}                                       # cases, runs and new results
export MTF_TOOLKIT=${MTF_TOOLKIT:-$REPO/../MachineLearningTurbulenceModels}   # clone of the turbulence-model toolkit
export MTF_DNS=${MTF_DNS:-$REPO/../para-database-for-PIML}                    # clone of the DNS database (steps 6 and 8)
export OF_BASHRC=${OF_BASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}      # OpenFOAM v2412
export NJOBS=${NJOBS:-6}                                                      # OpenFOAM processes at the same time
ALL_HILLS="0p5 0p8 1p0 1p2 1p5"
SCRIPTS=$REPO/scripts
CASES=$MTF_WORK/cases
mkdir -p "$MTF_WORK"/{cases,runs,data,results}

if ! command -v simpleFoam > /dev/null; then
    # shellcheck disable=SC1090
    source "$OF_BASHRC" > /dev/null 2>&1
fi
for app in simpleFoam calculateNut calculateRFVperp projectRFV; do
    command -v "$app" > /dev/null || { echo "$app not found: see 'Installation' in README.md"; exit 1; }
done
python -c "import numpy, scipy, pandas, sklearn" || { echo "Python packages missing: see 'Installation' in README.md"; exit 1; }

step() { echo; echo "== $(date '+%F %T') $*"; }

# utility <log> <command...>: some utilities crash while they unload, after their fields are written, so that
# success is read from the end of the log and not from the exit status
utility() {
    local log=$1; shift
    { "$@" > "$log" 2>&1; } 2> /dev/null
    grep -q '^End' "$log" || { echo "$1 failed: see $log"; return 1; }
}

# project <case> <field> [options of projectRFV]: split a field, or rebuild it from its curl; skipped when done
project() {
    local c=$1 f=$2 log; shift 2
    mkdir -p "$c/logs"
    log=$c/logs/projectRFV.$f$(echo "$*" | tr -d ' ').log
    grep -qs '^End' "$log" || utility "$log" projectRFV -case "$c" -time 0 -field "$f" "$@"
}
export -f utility project

# project_all: the same for every line "<case> <field> [options]" of the standard input, NJOBS at a time
project_all() { xargs -r -P "$NJOBS" -L 1 bash -c 'project "$@" || exit 255' _; }
