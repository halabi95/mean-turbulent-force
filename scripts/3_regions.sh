#!/usr/bin/env bash
# Step 3: the forces of the regional tests. Needs steps 1 and 2.
#
#   bash scripts/3_regions.sh                         a few minutes, no flow solutions
source "$(dirname "$0")/settings.sh"

step "regions, and forces set to zero in one region"
python "$SCRIPTS/forces.py" cut || exit 1
rm -f "$CASES"/hill_???/logs/projectRFV.trees_w-curl*                       # they depend on the training of step 2

step "forces rebuilt from their curl"
python "$SCRIPTS/forces.py" jobs | project_all || exit 1
python "$SCRIPTS/forces.py" combine
