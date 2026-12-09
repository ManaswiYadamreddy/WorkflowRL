#!/bin/bash -l
# Job (1 GPU): rejection-sampling (best-of-n) SFT baseline at matched compute.
#   1. serve the SFT adapter; sample k attempts per train task (k = GRPO's B*G*iterations / #tasks)
#   2. keep grader-passing attempts (sft_data --runs, at most RS_MAX_PER_TASK per task)
#   3. continue SFT from the SFT adapter on them
# Variables: ARM, SEED. The sampling step is resume-safe (harness); qsub again if it hits h_rt.
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
source scripts/lib_vllm.sh
mkdir -p logs "$DATA/sft"
ARM=${ARM:-full}
SEED=${SEED:-0}
SFT_ADAPTER=${SFT_ADAPTER:-$CKPT/sft_${ARM}_s${SEED}}
TASKS="$DATA/ablation/$ARM/train.jsonl"
NAME="sft_${ARM}_s${SEED}"
K=$($UVR python -m workflowrl.training.rejection_sampling --tasks "$TASKS" \
    --batch-tasks "$GRPO_B" --group-size "$GRPO_G" --iterations "$GRPO_ITERS")
echo "Rejection sampling: k = $K samples per task (matches GRPO's $GRPO_B x $GRPO_G x $GRPO_ITERS rollouts)"

start_vllm "$(first_gpu)" 0.90 $(lora_flags) --lora-modules "$NAME=$(realpath "$SFT_ADAPTER")"
RUN="rs_${ARM}_s${SEED}"
$UVR python -m workflowrl.harness.run --tasks "$TASKS" --split train --policy openai \
    --base-url "$VLLM_URL/v1" --model "$NAME" --k "$K" --temperature 1.0 --concurrency 64 --max-steps 50 \
    --seed "$SEED" --runs-dir "$RUNS_DIR" --run-name "$RUN"
stop_vllm

TIERC=(); [ -f "$TIER_C" ] && TIERC=(--tier-c "$TIER_C")
$UVR python -m workflowrl.training.sft_data --runs "$RUNS_DIR/$RUN" --source rejection_sampling \
    --max-per-task "$RS_MAX_PER_TASK" --out "$DATA/sft/rs_${ARM}_s${SEED}.jsonl" "${TIERC[@]}"
$UVR python -m workflowrl.training.sft --data "$DATA/sft/rs_${ARM}_s${SEED}.jsonl" --base-model "$BASE_MODEL" \
    --init-adapter "$SFT_ADAPTER" --out "$CKPT/rs_${ARM}_s${SEED}" --seed "$SEED" $SFT_EXTRA
