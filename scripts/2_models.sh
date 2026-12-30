#!/usr/bin/env bash
# Step 2: train the models, split their forces and score them (results/scores.csv). Needs step 1 for all five hills.
#
#   bash scripts/2_models.sh                          a few minutes, no flow solutions
source "$(dirname "$0")/settings.sh"

step "train"
python "$SCRIPTS/models.py" train || exit 1
rm -f "$CASES"/hill_???/logs/projectRFV.{sr,trees,lasso,pgrad,const}*        # the forces are new: split them again

step "split the forces"
for a in $ALL_HILLS; do
    for m in $(python "$SCRIPTS/models.py" names "$a"); do echo "$CASES/hill_$a $m"; done
done | project_all || exit 1

step "scores"
python "$SCRIPTS/models.py" scores
