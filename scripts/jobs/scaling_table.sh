#!/bin/bash -l
# Job (CPU): the data-scaling table (pass^1 + 95% CI per tier vs number of SFT training tasks).
# Reads only train / Tier A / Tier B eval runs (never Tier C). Writes $RUNS_DIR/scaling.md and scaling.csv.
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs
$UVR python -m workflowrl.harness.scaling_table --runs-dir "$RUNS_DIR" --data-dir "$DATA" \
    --sizes $SCALING_SIZES --full-n "$N_TRAIN"
