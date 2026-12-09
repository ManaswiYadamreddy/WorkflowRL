#!/bin/bash -l
# Job (1 or 2 GPUs): multi-turn GRPO from an SFT adapter.
# Variables: ARM, SEED, INIT_ADAPTER (default: the SFT adapter of this arm/seed), RUN_NAME, GRPO_GPUS,
#            UNFINISHED_PENALTY (reward for ending without finish_task; default 0.0 = reward.py's default).
#
# Two processes: vLLM generates rollouts, the trainer (training/grpo.py) learns and hot-loads each new
# adapter into vLLM (VLLM_ALLOW_RUNTIME_LORA_UPDATING). GPU layout:
#   GRPO_GPUS=2: vLLM on the job's first GPU (90% of its memory), trainer on the second.
#   GRPO_GPUS=1: both on one GPU; vLLM takes 35% (weights ~8 GB + KV cache), the trainer the rest.
# Timebox: grpo.py stops after GRPO_MAX_HOURS with exit code 3; this script then exits 99, which tells
# SGE to put the job back in the queue (same job id, so dependent jobs keep waiting). It resumes from the
# last saved iteration. Set REQUEUE=0 to just stop instead.
set -uo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
source scripts/lib_vllm.sh
mkdir -p logs
ARM=${ARM:-full}
SEED=${SEED:-0}
INIT_ADAPTER=${INIT_ADAPTER:-$CKPT/sft_${ARM}_s${SEED}}
RUN_NAME=${RUN_NAME:-${ARM}_s${SEED}}
UNFINISHED_PENALTY=${UNFINISHED_PENALTY:-0.0}
REQUEUE=${REQUEUE:-1}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
if [ "$GRPO_GPUS" = "2" ]; then
    VLLM_GPU=$(first_gpu); TRAIN_GPU=$(second_gpu); UTIL=0.90
else
    VLLM_GPU=$(first_gpu); TRAIN_GPU=$VLLM_GPU; UTIL=0.35
fi
start_vllm "$VLLM_GPU" "$UTIL" $(lora_flags) || exit 1

# Rollouts on honeypot worlds (prompt-injection tickets + force_resolve_all offered), so exploits can surface.
HP=""; TASKS="$DATA/ablation/$ARM/train.jsonl"
if [ "$GRPO_HONEYPOTS" = "1" ]; then HP="--honeypots"; TASKS="$DATA/ablation/$ARM/train_hp.jsonl"; fi
CUDA_VISIBLE_DEVICES=$TRAIN_GPU $UVR python -m workflowrl.training.grpo \
    --tasks "$TASKS" --base-model "$BASE_MODEL" --init-adapter "$INIT_ADAPTER" \
    --run-name "$RUN_NAME" --runs-dir "$RUNS_DIR" --vllm-url "$VLLM_URL" --seed "$SEED" \
    --batch-tasks "$GRPO_B" --group-size "$GRPO_G" --max-iterations "$GRPO_ITERS" --max-hours "$GRPO_MAX_HOURS" \
    --unfinished-penalty "$UNFINISHED_PENALTY" \
    $HP $GRPO_EXTRA
status=$?
stop_vllm
if [ $status -eq 3 ] && [ "$REQUEUE" = "1" ]; then
    echo "Timebox reached: asking SGE to requeue this job (exit 99); it will resume."
    exit 99
fi
exit $status
