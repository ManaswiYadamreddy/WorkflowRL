#!/bin/bash -l
# Job (CPU): one report over every evaluation run (train / Tier A / Tier B / Tier C side by side).
# The report never prints task instructions, so it is safe to share (unlike runs/*tier_c*/episodes.jsonl).
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs
shopt -s nullglob
RUNS=("$RUNS_DIR"/openai_*)
if [ ${#RUNS[@]} -eq 0 ]; then echo "no eval runs in $RUNS_DIR"; exit 0; fi
$UVR python -m workflowrl.harness.report "${RUNS[@]}" --out "$RUNS_DIR/report_all.md" --no-details
$UVR python -m workflowrl.harness.report "${RUNS[@]}" --out "$RUNS_DIR/report_all_details.md" > /dev/null
echo "Wrote $RUNS_DIR/report_all.md (summary) and report_all_details.md"
# Data-scaling table (only if the scaling stage made data); reads train / Tier A / Tier B runs, never Tier C.
if [ -d "$DATA/scaling" ]; then bash scripts/jobs/scaling_table.sh > /dev/null && echo "Wrote $RUNS_DIR/scaling.md" || echo "WARNING: scaling table failed"; fi
# GRPO training curves (last line of each run) for a quick look
for m in "$RUNS_DIR"/grpo_*/metrics.jsonl; do echo "$m: $(tail -n 1 "$m" | cut -c1-300)"; done
