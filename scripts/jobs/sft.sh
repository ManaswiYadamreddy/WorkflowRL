#!/bin/bash -l
# Job (1 GPU): LoRA SFT.  Variables: ARM (low/med/full), SEED, and optionally DATA_FILE, OUT, INIT_ADAPTER.
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs
ARM=${ARM:-full}
SEED=${SEED:-0}
DATA_FILE=${DATA_FILE:-$DATA/sft/$ARM.jsonl}
OUT=${OUT:-$CKPT/sft_${ARM}_s${SEED}}
INIT=(); [ -n "${INIT_ADAPTER:-}" ] && INIT=(--init-adapter "$INIT_ADAPTER")
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
$UVR python -m workflowrl.training.sft --data "$DATA_FILE" --base-model "$BASE_MODEL" --out "$OUT" \
    --seed "$SEED" --lora-r "$LORA_RANK" --lora-alpha $((2 * LORA_RANK)) "${INIT[@]}" $SFT_EXTRA
