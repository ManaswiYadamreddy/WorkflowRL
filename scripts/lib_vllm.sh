# Helpers to start/stop a vLLM server inside a job. SOURCE after scripts/scc_env.sh.
#
#   start_vllm <gpu ids> <gpu memory fraction> <extra vllm args...>
#       starts "$VLLM_VENV/bin/vllm serve $BASE_MODEL" in the background on a port derived from the job id,
#       sets VLLM_PORT, VLLM_URL (server root) and VLLM_PID, and waits for /health (up to 30 min).
#   stop_vllm
#
# Tool calling: --enable-auto-tool-choice --tool-call-parser hermes (Qwen2.5 / Qwen3 use Hermes-style
# <tool_call> tags; see docs/running_on_scc.md).

start_vllm () {
    local gpus=$1 util=$2
    shift 2
    VLLM_PORT=$((8000 + ${JOB_ID:-$$} % 1000))
    VLLM_URL="http://localhost:$VLLM_PORT"
    local log="logs/vllm.${JOB_ID:-local}.${VLLM_PORT}.log"
    echo "Starting vLLM $VLLM_VERSION for $BASE_MODEL on GPU(s) $gpus, port $VLLM_PORT, memory fraction $util ($log)"
    CUDA_VISIBLE_DEVICES=$gpus "$VLLM_VENV/bin/vllm" serve "$BASE_MODEL" \
        --port "$VLLM_PORT" --host 127.0.0.1 \
        --enable-auto-tool-choice --tool-call-parser hermes \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$util" \
        --seed 0 "$@" > "$log" 2>&1 &
    VLLM_PID=$!
    trap 'stop_vllm' EXIT
    for _ in $(seq 1 180); do
        if curl -sf "$VLLM_URL/health" > /dev/null; then echo "vLLM is up"; return 0; fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "vLLM died; see $log"; tail -n 30 "$log"; return 1; fi
        sleep 10
    done
    echo "vLLM not healthy after 30 min; see $log"
    return 1
}

stop_vllm () {
    if [ -n "${VLLM_PID:-}" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
        kill "$VLLM_PID" 2>/dev/null || true
        wait "$VLLM_PID" 2>/dev/null || true
    fi
    VLLM_PID=
}

# LoRA flags. --max-loras: adapters usable in one batch (GRPO briefly has old + new loaded);
# --max-cpu-loras: adapters kept in CPU memory.
lora_flags () {
    echo "--enable-lora --max-lora-rank $LORA_RANK --max-loras 2 --max-cpu-loras 4"
}

# The GPUs SGE gave this job, as a list (SGE sets CUDA_VISIBLE_DEVICES, e.g. "3,5").
first_gpu () { echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f1; }
second_gpu () { echo "${CUDA_VISIBLE_DEVICES:-0,1}" | cut -d, -f2; }
