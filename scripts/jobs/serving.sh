#!/bin/bash -l
# Job (1 GPU): serving numbers for the write-up: where does serving latency go, what do 1K tasks cost?
#
# One vLLM server with the base model AND the LoRA adapter $CKPT/sft_full_s0 (both servable by name, as in
# scc_eval.sh). The first N_TASKS Tier A tasks (clean worlds, k=1, temperature 0.7) run through the normal harness:
#   base model   at concurrency $BASE_CONCURRENCIES (default "1 32")
#   sft_full_s0  at concurrency $SFT_CONCURRENCIES  (default "1 8 32")
# Concurrency 1 = pure latency; higher = throughput (vLLM batches the concurrent requests).
# Then src/workflowrl/serving/bench.py writes $RUNS_DIR/serving/serving.md + serving.json.
#
# Outputs live in $RUNS_DIR/serving/ (run folders serving_*), NOT in $RUNS_DIR itself, so the evaluation report
# (scripts/jobs/report.sh: $RUNS_DIR/openai_*) never counts these episodes as evaluation results.
# Idempotent: a finished measurement (its measure.json exists) is skipped; an interrupted one is redone from scratch.
# Expected time on an H200: ~5 min vLLM start + ~20-30 min of episodes (mostly the two concurrency-1 runs).
# Make it shorter with N_TASKS=15. Price: GPU_HOUR_USD is an ASSUMED $/GPU-hour (default 2.50), not a quote.
#$ -P cs599bg
#$ -N wrl_serving
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=48G
#$ -pe omp 8
#$ -l h_rt=01:30:00
#$ -j y
#$ -o logs/
#$ -cwd
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
source scripts/lib_vllm.sh
mkdir -p logs

N_TASKS=${N_TASKS:-30}
TASKS=${TASKS:-$DATA/tier_a.jsonl}
ADAPTER=${ADAPTER:-$CKPT/sft_full_s0}
ADAPTER_NAME=${ADAPTER_NAME:-sft_full_s0}
BASE_CONCURRENCIES=${BASE_CONCURRENCIES:-"1 32"}
SFT_CONCURRENCIES=${SFT_CONCURRENCIES:-"1 8 32"}
TEMPERATURE=${TEMPERATURE:-0.7}
MAX_STEPS=${MAX_STEPS:-80}
GPU_HOUR_USD=${GPU_HOUR_USD:-2.50}   # ASSUMPTION, not a quote
OUT=$RUNS_DIR/serving
mkdir -p "$OUT"

[ -f "$TASKS" ] || { echo "No $TASKS: run the data stage first"; exit 1; }
[ -d "$ADAPTER" ] || { echo "No adapter at $ADAPTER: run the sft stage (arm full, seed 0) first"; exit 1; }

# Which measurements are still missing? (all done -> no GPU work, just rebuild the report)
PLAN=()
for c in $BASE_CONCURRENCIES; do PLAN+=("$BASE_MODEL:base:$c"); done
for c in $SFT_CONCURRENCIES; do PLAN+=("$ADAPTER_NAME:$ADAPTER_NAME:$c"); done
TODO=()
for item in "${PLAN[@]}"; do
    c=${item##*:}; rest=${item%:*}; label=${rest##*:}
    [ -f "$OUT/serving_${label}_c${c}/measure.json" ] || TODO+=("$item")
done

HARDWARE=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
HARDWARE=${HARDWARE:-unknown GPU}

if [ ${#TODO[@]} -gt 0 ]; then
    start_vllm "$(first_gpu)" 0.90 $(lora_flags) --lora-modules "$ADAPTER_NAME=$(realpath "$ADAPTER")"
    for item in "${TODO[@]}"; do
        c=${item##*:}; rest=${item%:*}; label=${rest##*:}; model=${rest%:*}
        echo "=== $label at concurrency $c ($(date '+%H:%M:%S')) ==="
        $UVR python -m workflowrl.serving.measure --tasks "$TASKS" --split tier_a --limit "$N_TASKS" --k 1 \
            --model "$model" --label "$label" --base-url "$VLLM_URL/v1" --concurrency "$c" \
            --temperature "$TEMPERATURE" --max-steps "$MAX_STEPS" --seed 0 \
            --run-dir "$OUT/serving_${label}_c${c}"
    done
    stop_vllm
else
    echo "All serving measurements already done; rebuilding the report only."
fi

$UVR python -m workflowrl.serving.bench "$OUT" --gpu-hour-usd "$GPU_HOUR_USD" --hardware "$HARDWARE" \
    --tasks-note "first $N_TASKS tasks of $(basename "$TASKS"), clean worlds, k=1, temperature $TEMPERATURE"
echo "Serving report: $OUT/serving.md"
