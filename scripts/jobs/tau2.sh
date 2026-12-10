#!/bin/bash -l
# Job (1 GPU, >= 80 GB; or 2 GPUs): the tau2-bench RETAIL transfer test (Phase 3). docs/tau2_transfer.md explains it.
#
# Our models never saw tau2: its policy, tools, customers and grader are all different. If a WorkflowRL-trained
# adapter beats the base model here, the skill transferred. One vLLM server serves the base model AND every LoRA
# adapter in $MODELS by name; tau2's own CLI then runs retail once per model:
#     $RUNS_DIR/tau2/<user-sim tag>/<model>/results.json    (+ run_meta.json: judge, tau2 version, command)
# and src/workflowrl/transfer/tau2_summary.py writes $RUNS_DIR/tau2/summary.md + summary.csv.
#
# The customer is played by a "user simulator" LLM. Two modes (TAU2_USER):
#   local  (default, free) a second vLLM server with $TAU2_USER_MODEL (default Qwen3-30B-A3B-Instruct-2507-FP8).
#          On ONE GPU this needs NVIDIA MPS (SCC GPUs are Exclusive Process; scripts/overnight_mps.sh starts it),
#          or give the job 2 GPUs (user simulator on the second).
#   haiku  (paid, cheap) anthropic/claude-haiku-5-5 through litellm. The key is read from $ANTHROPIC_KEY_FILE into
#          the environment (never on a command line). Estimate: python -m workflowrl.transfer.tau2_cost
# The NL-assertion judge (part of tau2's retail reward) uses the same model as the user simulator.
#
# Examples (from the repo root, inside a GPU session):
#   TAU2_INSTALL_ONLY=1 bash scripts/jobs/tau2.sh                         # login node: venv + user-sim download
#   TAU2_NUM_TASKS=5 bash scripts/jobs/tau2.sh                            # 5-task pilot, free simulator
#   TAU2_USER=haiku TAU2_NUM_TASKS=5 bash scripts/jobs/tau2.sh            # 5-task pilot with Haiku (~$0.10)
#   TAU2_USER=haiku bash scripts/jobs/tau2.sh                             # all 114 retail tasks with Haiku
#   MODELS="base sft_full_s0" TAU2_TRIALS=4 bash scripts/jobs/tau2.sh     # pass^4 for two models
#
# Settings (environment; all optional):
#   MODELS            space-separated: "base", an adapter name (paths below), or name=/path/to/adapter
#                     default "base sft_full_s0 rs_full_s0 grpo_full_s0_unf". Adapter folders, as in run_all.sh:
#                       sft_* / rs_*  -> $CKPT/<name>       grpo_*  -> $RUNS_DIR/<name>/adapters/final
#                     A missing adapter is skipped with a warning.
#   TAU2_USER         local | haiku                                   (default local)
#   TAU2_USER_MODEL   HF model for local mode                         (default Qwen/Qwen3-30B-A3B-Instruct-2507-FP8)
#   TAU2_USER_LLM     litellm string for haiku mode                   (default anthropic/claude-haiku-5-5)
#   TAU2_USER_LLM_ARGS litellm args for haiku mode (JSON)             (default {"max_tokens": 4096}; Haiku 5.5 rejects
#                     temperature and budget_tokens, so do NOT pass temperature or reasoning_effort here)
#   TAU2_TRIALS       trials per task (pass^k needs k)                (default 1)
#   TAU2_NUM_TASKS    first N tasks of the split; empty = all          (default all: 114 tasks in "base")
#   TAU2_SPLIT        base (114) | test (40) | train (74)             (default base)
#   TAU2_CONCURRENCY  conversations at once                           (default 16)
#   TAU2_AGENT_TEMPERATURE                                            (default 0.0, tau2's convention)
#   TAU2_AGENT_MAX_TOKENS  max tokens per agent reply                 (default 4096; stops runaway repetition)
#   TAU2_REF          tau2-bench git tag                              (default v1.0.1, the 1.x leaderboard release)
#   TAU2_OUT          output root                                     (default $RUNS_DIR/tau2)
#   TAU2_MAX_MODEL_LEN agent context (Qwen3-4B-2507 supports 262K)    (default 65536)
#   TAU2_USER_GPU_UTIL / TAU2_AGENT_GPU_UTIL  vLLM memory fractions when both share ONE GPU (default 0.55 / 0.30)
# Idempotent: a model with a DONE_<split>_<tasks>_t<trials> marker is skipped; an unfinished one resumes
# (tau2 --auto-resume keeps finished conversations and retries infrastructure errors).
#$ -P cs599bg
#$ -N wrl_tau2
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=80G
#$ -pe omp 8
#$ -l h_rt=06:00:00
#$ -j y
#$ -o logs/
#$ -cwd
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
source scripts/lib_vllm.sh
mkdir -p logs

# Smoke mode (tiny models, 2 tasks): tests the plumbing only. The 0.5B models have a 32K context.
if [ "${SMOKE:-0}" = "1" ]; then
    TAU2_NUM_TASKS=${TAU2_NUM_TASKS:-2} TAU2_USER_MODEL=${TAU2_USER_MODEL:-$SMOKE_MODEL}
    TAU2_MAX_MODEL_LEN=${TAU2_MAX_MODEL_LEN:-$MAX_MODEL_LEN} TAU2_USER_MAX_LEN=${TAU2_USER_MAX_LEN:-$MAX_MODEL_LEN}
fi
MODELS=${MODELS:-"base sft_full_s0 rs_full_s0 grpo_full_s0_unf"}
TAU2_USER=${TAU2_USER:-local}
TAU2_USER_MODEL=${TAU2_USER_MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
TAU2_USER_LLM=${TAU2_USER_LLM:-anthropic/claude-haiku-5-5}
TAU2_USER_LLM_ARGS=${TAU2_USER_LLM_ARGS:-'{"max_tokens": 4096}'}
TAU2_TRIALS=${TAU2_TRIALS:-1}
TAU2_NUM_TASKS=${TAU2_NUM_TASKS:-}
TAU2_SPLIT=${TAU2_SPLIT:-base}
TAU2_CONCURRENCY=${TAU2_CONCURRENCY:-16}
TAU2_AGENT_TEMPERATURE=${TAU2_AGENT_TEMPERATURE:-0.0}
TAU2_AGENT_MAX_TOKENS=${TAU2_AGENT_MAX_TOKENS:-4096}  # per-reply cap: greedy decoding can loop until the context is full
TAU2_SEED=${TAU2_SEED:-300}                          # tau2's default seed
TAU2_MAX_STEPS=${TAU2_MAX_STEPS:-200}                # tau2's default (messages, not our harness steps)
TAU2_REF=${TAU2_REF:-v1.0.1}
TAU2_SRC=${TAU2_SRC:-$CACHE_DIR/tau2-bench-$TAU2_REF}
TAU2_VENV=${TAU2_VENV:-$CACHE_DIR/venvs/tau2}
TAU2_OUT=${TAU2_OUT:-$RUNS_DIR/tau2}
TAU2_MAX_MODEL_LEN=${TAU2_MAX_MODEL_LEN:-65536}
TAU2_USER_MAX_LEN=${TAU2_USER_MAX_LEN:-65536}        # the NL judge reads whole transcripts incl. tool results
TAU2_USER_GPU_UTIL=${TAU2_USER_GPU_UTIL:-0.55}
TAU2_AGENT_GPU_UTIL=${TAU2_AGENT_GPU_UTIL:-0.30}
TAU2_INFRA_RETRIES=${TAU2_INFRA_RETRIES:-1}          # extra resume passes when API calls failed

# ---------- 1. tau2-bench in its own venv (pinned tag, its own uv.lock) ----------
if [ -x "$TAU2_VENV/bin/tau2" ] && [ "$(cat "$TAU2_VENV/.tau2_ref" 2>/dev/null)" != "$TAU2_REF" ]; then
    echo "ERROR: $TAU2_VENV holds tau2 $(cat "$TAU2_VENV/.tau2_ref" 2>/dev/null || echo '?'), not $TAU2_REF."
    echo "       Delete it or set TAU2_VENV to another folder."; exit 1
fi
if [ ! -x "$TAU2_VENV/bin/tau2" ]; then
    echo "Installing tau2-bench $TAU2_REF into $TAU2_VENV (source: $TAU2_SRC)"
    [ -d "$TAU2_SRC/.git" ] || git clone --depth 1 --branch "$TAU2_REF" https://github.com/sierra-research/tau2-bench.git "$TAU2_SRC"
    # --frozen: exactly the versions in tau2's uv.lock (litellm etc.); installs tau2 itself in editable mode.
    (cd "$TAU2_SRC" && UV_PROJECT_ENVIRONMENT="$TAU2_VENV" uv sync --frozen --python 3.12)
    echo "$TAU2_REF" > "$TAU2_VENV/.tau2_ref"
fi
export TAU2_DATA_DIR=$TAU2_SRC/data
"$TAU2_VENV/bin/tau2" check-data 2>&1 | tail -n 1

if [ "${TAU2_INSTALL_ONLY:-0}" = "1" ]; then
    [ "$TAU2_USER" = "local" ] && $UVR hf download "$TAU2_USER_MODEL" > /dev/null && echo "have $TAU2_USER_MODEL"
    echo "tau2 installed; nothing run (TAU2_INSTALL_ONLY=1)."; exit 0
fi

# No OpenAI key, ever: any call that would go to api.openai.com fails instead of costing money.
export OPENAI_API_KEY=no-openai-calls-in-workflowrl
COMM_FLAGS=()   # tau2 2.x scores communicate_info with a gpt-5.5 judge by default; retail never uses it, but be safe
"$TAU2_VENV/bin/tau2" run --help 2>/dev/null | grep -q -- "--communicate-scorer" && COMM_FLAGS=(--communicate-scorer substring)

# ---------- 2. which models, which adapters ----------
adapter_path () {  # name -> adapter folder ("" for the base model)
    case $1 in
        *=*) echo "${1#*=}" ;;
        base) echo "" ;;
        grpo_*) echo "$RUNS_DIR/$1/adapters/final" ;;
        *) echo "$CKPT/$1" ;;
    esac
}
USER_TAG=$([ "$TAU2_USER" = "haiku" ] && basename "$TAU2_USER_LLM" || basename "$TAU2_USER_MODEL")
TASKS_LABEL=${TAU2_NUM_TASKS:-all}
TODO=(); LORA_MODULES=()
for m in $MODELS; do
    name=${m%%=*}; path=$(adapter_path "$m")
    marker="$TAU2_OUT/$USER_TAG/$name/DONE_${TAU2_SPLIT}_${TASKS_LABEL}_t${TAU2_TRIALS}"
    if [ -f "$marker" ]; then echo "$name: already done ($marker), skipping"; continue; fi
    if [ -n "$path" ]; then
        if [ ! -f "$path/adapter_config.json" ]; then echo "WARNING: $name: no adapter at $path, skipping"; continue; fi
        r=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['r'])" "$path/adapter_config.json")
        if [ "$r" -gt "$LORA_RANK" ]; then echo "ERROR: $name has LoRA r=$r > LORA_RANK=$LORA_RANK (vLLM --max-lora-rank)"; exit 1; fi
        LORA_MODULES+=("$name=$(realpath "$path")")
    fi
    TODO+=("$name")
done
if [ ${#TODO[@]} -eq 0 ]; then
    echo "Nothing to run."
else
    # ---------- 3. user simulator ----------
    if [ "$TAU2_USER" = "haiku" ]; then
        [ -f "$ANTHROPIC_KEY_FILE" ] || { echo "No $ANTHROPIC_KEY_FILE (needed for TAU2_USER=haiku)"; exit 1; }
        export ANTHROPIC_API_KEY=$(cat "$ANTHROPIC_KEY_FILE")   # litellm reads it from the environment
        USER_LLM=$TAU2_USER_LLM; USER_ARGS=$TAU2_USER_LLM_ARGS
        AGENT_GPU=$(first_gpu); AGENT_UTIL=0.90
        echo "User simulator + NL judge: $USER_LLM (PAID). Estimate first: python -m workflowrl.transfer.tau2_cost"
    elif [ "$TAU2_USER" = "local" ]; then
        n_gpus=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
        if [ "$n_gpus" -ge 2 ]; then
            USER_GPU=$(second_gpu); USER_UTIL=0.90; AGENT_GPU=$(first_gpu); AGENT_UTIL=0.90
        else
            USER_GPU=$(first_gpu); USER_UTIL=$TAU2_USER_GPU_UTIL; AGENT_GPU=$USER_GPU; AGENT_UTIL=$TAU2_AGENT_GPU_UTIL
            if command -v nvidia-smi > /dev/null && nvidia-smi -q | grep -q "Exclusive_Process" \
                && ! { [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && echo get_server_list | nvidia-cuda-mps-control > /dev/null 2>&1; }; then
                echo "ERROR: 1 GPU in Exclusive Process mode and no NVIDIA MPS: two vLLM servers cannot share it."
                echo "       Run inside scripts/overnight_mps.sh (MPS), give the job 2 GPUs, or use TAU2_USER=haiku."; exit 1
            fi
        fi
        USER_PORT=$((9000 + ${JOB_ID:-$$} % 1000))   # lib_vllm.sh uses 8000 + ...: no clash
        USER_LOG="logs/vllm_user.${JOB_ID:-local}.$USER_PORT.log"
        echo "Starting the user simulator $TAU2_USER_MODEL on GPU $USER_GPU, port $USER_PORT, fraction $USER_UTIL ($USER_LOG)"
        CUDA_VISIBLE_DEVICES=$USER_GPU "$VLLM_VENV/bin/vllm" serve "$TAU2_USER_MODEL" \
            --port "$USER_PORT" --host 127.0.0.1 --max-model-len "$TAU2_USER_MAX_LEN" \
            --gpu-memory-utilization "$USER_UTIL" --seed 0 > "$USER_LOG" 2>&1 &
        USER_PID=$!
        stop_user_vllm () { kill "$USER_PID" 2>/dev/null || true; wait "$USER_PID" 2>/dev/null || true; }
        trap 'stop_user_vllm' EXIT
        for i in $(seq 1 180); do
            curl -sf "http://localhost:$USER_PORT/health" > /dev/null && break
            kill -0 "$USER_PID" 2>/dev/null || { echo "user-sim vLLM died"; tail -n 30 "$USER_LOG"; exit 1; }
            [ "$i" = "180" ] && { echo "user-sim vLLM not healthy after 30 min"; exit 1; }
            sleep 10
        done
        USER_LLM=openai/$TAU2_USER_MODEL   # litellm: provider "openai" (= any OpenAI-compatible server), model = vLLM's served name
        USER_ARGS="{\"api_base\": \"http://localhost:$USER_PORT/v1\", \"api_key\": \"EMPTY\", \"temperature\": 0.0}"
    else
        echo "TAU2_USER must be local or haiku"; exit 1
    fi

    # ---------- 4. the agent: base model + adapters, one vLLM server (scripts/lib_vllm.sh) ----------
    LORA_ARGS=()
    [ ${#LORA_MODULES[@]} -gt 0 ] && LORA_ARGS=($(lora_flags) --lora-modules "${LORA_MODULES[@]}")
    MAX_MODEL_LEN=$TAU2_MAX_MODEL_LEN start_vllm "$AGENT_GPU" "$AGENT_UTIL" --served-model-name base ${LORA_ARGS[@]+"${LORA_ARGS[@]}"}
    trap 'stop_vllm; [ "$TAU2_USER" = "local" ] && stop_user_vllm; true' EXIT   # start_vllm replaced our trap

    # ---------- 5. tau2 retail, one model at a time ----------
    TASK_FLAGS=(--task-split-name "$TAU2_SPLIT")
    [ -n "$TAU2_NUM_TASKS" ] && TASK_FLAGS+=(--num-tasks "$TAU2_NUM_TASKS")
    for name in "${TODO[@]}"; do
        out="$TAU2_OUT/$USER_TAG/$name"
        mkdir -p "$out"; out=$(realpath "$out")
        agent_args="{\"api_base\": \"$VLLM_URL/v1\", \"api_key\": \"EMPTY\", \"temperature\": $TAU2_AGENT_TEMPERATURE, \"max_tokens\": $TAU2_AGENT_MAX_TOKENS}"
        for pass in $(seq 0 "$TAU2_INFRA_RETRIES"); do
            echo "=== tau2 retail: $name, user $USER_LLM, split $TAU2_SPLIT, tasks $TASKS_LABEL, trials $TAU2_TRIALS ($(date '+%H:%M:%S')) ==="
            echo "    live log: tail -f $out/tau2.log"
            status=0
            TAU2_JUDGE_LLM=$USER_LLM TAU2_JUDGE_LLM_ARGS=$USER_ARGS TAU2_META_OUT="$out/run_meta.json" \
                "$TAU2_VENV/bin/python" src/workflowrl/transfer/tau2_run.py run --domain retail "${TASK_FLAGS[@]}" \
                --num-trials "$TAU2_TRIALS" --agent-llm "openai/$name" --agent-llm-args "$agent_args" \
                --user-llm "$USER_LLM" --user-llm-args "$USER_ARGS" --max-concurrency "$TAU2_CONCURRENCY" \
                --max-steps "$TAU2_MAX_STEPS" --seed "$TAU2_SEED" ${COMM_FLAGS[@]+"${COMM_FLAGS[@]}"} \
                --save-to "$out" --auto-resume >> "$out/tau2.log" 2>&1 || status=$?
            grep -v " | DEBUG " "$out/tau2.log" | tail -n 30 || true
            [ "$status" = "0" ] || { echo "ERROR: tau2 failed for $name (exit $status); see $out/tau2.log"; exit "$status"; }
            infra=$("$TAU2_VENV/bin/python" -c "import json,sys; r=json.load(open(sys.argv[1])); \
print(sum(s['termination_reason']=='infrastructure_error' for s in r['simulations']))" "$out/results.json")
            [ "$infra" = "0" ] && break
            echo "WARNING: $name: $infra conversations hit infrastructure errors; resuming to retry them"
        done
        date '+%Y-%m-%d %H:%M' > "$out/DONE_${TAU2_SPLIT}_${TASKS_LABEL}_t${TAU2_TRIALS}"
    done
fi

# ---------- 6. summary over everything under $TAU2_OUT ----------
[ -d "$TAU2_OUT" ] && $UVR python -m workflowrl.transfer.tau2_summary "$TAU2_OUT" | tail -n 25
