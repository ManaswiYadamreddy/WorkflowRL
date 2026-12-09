#!/bin/bash -l
# Job (CPU): data for ONE point of the data-scaling curve (SFT full arm trained on fewer tasks).
# Variable: N (number of training tasks, e.g. 250).
#   1. tasks: the first N lines of the full arm's train file  -> $DATA/scaling/full_N/train.jsonl
#      (the generator shuffles, so a prefix is a fair sample; smaller sets are prefixes of larger ones)
#   2. SFT data: the existing full-arm SFT conversations of exactly those tasks (sft_data --subset, no new
#      oracle runs; same leakage checks)                     -> $DATA/sft/full_N.jsonl
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs
N=${N:?set N, e.g. N=250}
dir="$DATA/scaling/full_$N"
mkdir -p "$dir" "$DATA/sft"
head -n "$N" "$DATA/ablation/full/train.jsonl" > "$dir/train.jsonl"
echo "scaling N=$N: $(wc -l < "$dir/train.jsonl") tasks in $dir/train.jsonl"
TIERC=(); [ -f "$TIER_C" ] && TIERC=(--tier-c "$TIER_C")
$UVR python -m workflowrl.training.sft_data --subset "$DATA/sft/full.jsonl" --tasks "$dir/train.jsonl" \
    --out "$DATA/sft/full_$N.jsonl" "${TIERC[@]}"
