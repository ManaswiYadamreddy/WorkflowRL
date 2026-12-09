#!/bin/bash -l
# Job (CPU; network if frontier): build one SFT file per diversity arm: $DATA/sft/<arm>.jsonl
#   SFT_SOURCE=oracle   (default) the scripted oracle's solutions, through the real harness. Free.
#   SFT_SOURCE=frontier the frontier model (Anthropic API) on each arm's train tasks, grader-passing only.
#                       Needs WORKFLOWRL_ANTHROPIC_MODEL and the key in $ANTHROPIC_KEY_FILE (costs money:
#                       N_TRAIN episodes per arm).
# sft_data refuses (exit 2) on any Tier B / Tier C leakage; --tier-c is passed when the file exists.
# Built WITHOUT honeypots (clean worlds): SFT imitates clean solutions; honeypots are met first in GRPO.
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs "$DATA/sft"
SFT_SOURCE=${SFT_SOURCE:-oracle}

TIERC=(); [ -f "$TIER_C" ] && TIERC=(--tier-c "$TIER_C")

for arm in $ARMS; do
    tasks="$DATA/ablation/$arm/train.jsonl"
    if [ "$SFT_SOURCE" = "frontier" ]; then
        [ -f "$ANTHROPIC_KEY_FILE" ] || { echo "No $ANTHROPIC_KEY_FILE"; exit 1; }
        [ -n "$WORKFLOWRL_ANTHROPIC_MODEL" ] || { echo "Set WORKFLOWRL_ANTHROPIC_MODEL"; exit 1; }
        export ANTHROPIC_API_KEY=$(cat "$ANTHROPIC_KEY_FILE")
        run="$RUNS_DIR/frontier_sft_$arm"
        $UVR python -m workflowrl.harness.run --tasks "$tasks" --split train --policy anthropic --k 1 \
            --concurrency 8 --runs-dir "$RUNS_DIR" --run-name "frontier_sft_$arm"
        $UVR python -m workflowrl.training.sft_data --runs "$run" --out "$DATA/sft/$arm.jsonl" "${TIERC[@]}"
    else
        $UVR python -m workflowrl.training.sft_data --from-oracle --tasks "$tasks" --out "$DATA/sft/$arm.jsonl" \
            "${TIERC[@]}"
    fi
done
wc -l "$DATA"/sft/*.jsonl
