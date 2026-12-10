# Shared settings for every WorkflowRL script on the BU SCC. SOURCE it (don't run it):
#     source scripts/scc_env.sh
# Every value can be overridden by setting the variable before sourcing (or with qsub -v NAME=value).
# This is the ONE place for paths, the model, the vLLM version and the GPU request flags.

# ---------- where things live ----------
export PROJECT=${PROJECT:-cs599bg}                                   # SCC project (qsub -P)
export REPO_DIR=${REPO_DIR:-/projectnb/cs599bg/manaswi/WorkflowRL}   # the git clone
# All caches go to the project disk, not $HOME (10 GB quota). Checkpoints are LoRA adapters only (~130 MB).
export CACHE_DIR=${CACHE_DIR:-/projectnb/cs599bg/manaswi/cache}
export HF_HOME=${HF_HOME:-$CACHE_DIR/hf}                   # model downloads (~8 GB for a 4B model)
export UV_CACHE_DIR=${UV_CACHE_DIR:-$CACHE_DIR/uv}         # wheels (torch + vLLM: ~10 GB)
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$CACHE_DIR/uv-python}  # uv-managed Python 3.12
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$CACHE_DIR/pip}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$CACHE_DIR/vllm}  # vLLM's compile cache
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE_DIR/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CACHE_DIR/inductor}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$CACHE_DIR/xdg}    # anything else that respects XDG
export VLLM_VENV=${VLLM_VENV:-$CACHE_DIR/venvs/vllm}        # vLLM lives in its own venv (it pins torch)
export PATH="$HOME/.local/bin:$PATH"                        # where the uv installer puts uv

# ---------- versions and models ----------
export VLLM_VERSION=${VLLM_VERSION:-0.34.0}       # verified on PyPI (Nov 2026); pins torch 2.14.0
export TORCH_BACKEND=${TORCH_BACKEND:-}           # empty = PyPI default (CUDA 13); e.g. cu128 if the driver is older
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}  # fallback: Qwen/Qwen2.5-3B-Instruct
export SMOKE_MODEL=${SMOKE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
export LORA_RANK=${LORA_RANK:-16}                 # LoRA r for SFT; vLLM's --max-lora-rank uses the same value
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export WORKFLOWRL_ANTHROPIC_MODEL=${WORKFLOWRL_ANTHROPIC_MODEL:-}  # frontier model id for SFT data (optional)
export ANTHROPIC_KEY_FILE=${ANTHROPIC_KEY_FILE:-$HOME/.config/workflowrl/anthropic_key}  # chmod 600; never on the qsub line

# ---------- FAST profile (FAST=1 or run_all.sh --fast): the second fast run, "fast2" ----------
# Keeps: prompted baseline, SFT at low vs full diversity (the research question), GRPO on full (RL vs SFT),
# the rejection-sampling baseline (matched rollouts), all tiers, honeypots. Drops: the medium arm, GRPO on low,
# extra seeds (report single-seed results with bootstrap CIs, and say so). Values set here win over the defaults below.
#
# fast2 (Dec 9): 2000 train tasks per arm (same n for every arm: only diversity differs), 100 eval tasks per split
# (pass^4 still uses k=4), 100 GRPO iterations, in NEW folders data/fast2, checkpoints/fast2, runs/fast2.
# Why: the first fast run's written-plan SFT was undertrained (pass^1 ~0.04-0.09); oracle data is free.
#
# The FIRST fast run ("fast") used N_TRAIN=300 N_EVAL=50 GRPO_ITERS=50 in data/fast, checkpoints/fast, runs/fast
# (left untouched for comparison). To reproduce it, override before running:
#   N_TRAIN=300 N_EVAL=50 GRPO_ITERS=50 DATA=data/fast CKPT=checkpoints/fast RUNS_DIR=runs/fast scripts/run_all.sh --fast ...
#
# Rough GPU time for fast2 on one H200 (from measured fast-run timings; minutes):
#   data + sftdata (oracle, CPU)                                              ~10
#   baseline eval   ~12 at N_EVAL=50, x2 for 100 tasks                         ~25
#   SFT x 2 arms    2000 conv x 0.95 x 2 epochs / 16 = ~240 steps; 36 steps
#                   took 11.6 min -> ~75 per arm                              ~150
#   SFT evals x 2   ~21 at N_EVAL=50, x2 -> ~42 each                           ~85
#   GRPO full       100 iters x 2.7                                           ~270
#   GRPO eval                                                                  ~42
#   RS sampling     k = ceil(8 x 8 x 100 / 2000) = 4 -> 8000 episodes at
#                   ~40 episodes/min (eval throughput)                        ~170 (+-50)
#   RS SFT          <= 2000 kept conversations (1 per task) from sft_full      ~50
#   RS eval                                                                    ~42
#   total                                                                     ~845 min = ~14 h (range ~12-16 h)
if [ "${FAST:-0}" = "1" ] && [ "${SMOKE:-0}" != "1" ]; then
    export N_TRAIN=${N_TRAIN:-2000} N_EVAL=${N_EVAL:-100} ARMS=${ARMS:-"low full"} GRPO_ARMS=${GRPO_ARMS:-"full"}
    export SEEDS=${SEEDS:-"0"} GRPO_ITERS=${GRPO_ITERS:-100}
    export DATA=${DATA:-data/fast2} CKPT=${CKPT:-checkpoints/fast2} RUNS_DIR=${RUNS_DIR:-runs/fast2}  # own folders
fi

# ---------- tau2-bench retail transfer test (scripts/jobs/tau2.sh; docs/tau2_transfer.md) ----------
export TAU2_USER=${TAU2_USER:-local}     # local = free Qwen3-30B-A3B-FP8 user simulator on vLLM; haiku = paid (~$2 est.)
export TAU2_MODELS=${TAU2_MODELS:-"base sft_full_s0 rs_full_s0 grpo_full_s0_unf"}
export TAU2_TRIALS=${TAU2_TRIALS:-1}
export TAU2_NUM_TASKS=${TAU2_NUM_TASKS-}  # empty = all 114 retail tasks; 5 = pilot
export HRT_TAU2=${HRT_TAU2:-06:00:00}

# ---------- experiment sizes ----------
# Honeypots (prompt-injection tickets + force_resolve_all): SFT data is built WITHOUT them; GRPO rollouts run WITH
# them (so exploits can surface during RL); every eval runs clean on all splits PLUS these splits with honeypots.
export GRPO_HONEYPOTS=${GRPO_HONEYPOTS:-1}
# "-" (not ":-"): an EMPTY value is kept and means "no honeypot evals" (the scaling evals use that); unset = tier_b.
export EVAL_HONEYPOT_SPLITS=${EVAL_HONEYPOT_SPLITS-"tier_b"}   # e.g. "train tier_a tier_b" for more (costs GPU time)
export N_TRAIN=${N_TRAIN:-500}         # training tasks per diversity arm (same n for every arm)
export N_EVAL=${N_EVAL:-100}           # tasks in train_eval / Tier A / Tier B
export ARMS=${ARMS:-"low med full"}
export FRACTION_low=0.1 FRACTION_med=0.4 FRACTION_full=1.0
export GRPO_ARMS=${GRPO_ARMS:-"low full"}
export SEEDS=${SEEDS:-"0 1 2"}         # training seeds for the final comparison (seed 0 = the main runs)
export EVAL_K=${EVAL_K:-4}
export GRPO_B=${GRPO_B:-8} GRPO_G=${GRPO_G:-8} GRPO_ITERS=${GRPO_ITERS:-150}
# Reward for a GRPO episode that ends WITHOUT finish_task (stalling), used by the stall-fix runs (run_all.sh stages
# grpofix and seeds). Chosen by the owner after the stalling exploit (Dec 9); stalling must score below an honest
# failed finish_task (0). The original grpo stage keeps 0.0 (reward.py's default) = the "before" run.
# -0.5 = same as a false claim; reviewed Dec 9 (any value > -0.5 still favours stalling once advantages are
# std-normalised, any value < -0.5 favours finishing early with a false claim).
export GRPO_UNFINISHED=${GRPO_UNFINISHED:--0.5}
export GRPOFIX_MAX_STEPS=${GRPOFIX_MAX_STEPS:-35}   # rollout step cap for the stall-fix runs (SFT episodes avg 19 steps); eval keeps 80
export GRPO_GPUS=${GRPO_GPUS:-2}       # 2 = vLLM on one GPU, trainer on the other; 1 = share one GPU
export SCALING_SIZES=${SCALING_SIZES:-"250 500 1000"}   # data-scaling curve: SFT full arm on the first N train tasks
export RS_MAX_PER_TASK=${RS_MAX_PER_TASK:-1}   # rejection sampling: passing samples kept per task (1 = best-of-n)
export DATA=${DATA:-data}
export CKPT=${CKPT:-checkpoints}
export RUNS_DIR=${RUNS_DIR:-runs}
export TIER_C=${TIER_C:-eval/tier_c.jsonl}

# ---------- smoke mode: tiny model, a handful of tasks, minutes instead of days ----------
if [ "${SMOKE:-0}" = "1" ]; then
    export BASE_MODEL=$SMOKE_MODEL N_TRAIN=6 N_EVAL=5 EVAL_K=1 GRPO_B=2 GRPO_G=4 GRPO_ITERS=2 SEEDS="0"
    export GRPO_GPUS=1 MAX_MODEL_LEN=16384
    export DATA=data/smoke CKPT=checkpoints/smoke RUNS_DIR=runs/smoke
    export SFT_EXTRA="--epochs 1 --max-steps 2 --max-len 8192 --grad-accum 2"
    export GRPO_EXTRA="--max-len 8192 --concurrency 8 --max-steps 30"
fi
export SFT_EXTRA=${SFT_EXTRA:-}
export GRPO_EXTRA=${GRPO_EXTRA:-}

# ---------- SGE resource requests (qsub flags), in one place ----------
# gpu_c=8.0: compute capability >= 8.0 (A6000/A40/L40S/A100/H200), i.e. bf16 support; excludes V100 (7.0).
# gpu_memory=48G: 48 GB cards (A6000, A40, L40S) or bigger. Check availability with `qgpus`.
export RES_CPU=${RES_CPU:-"-pe omp 4"}
export RES_GPU1=${RES_GPU1:-"-l gpus=1 -l gpu_c=8.0 -l gpu_memory=48G -pe omp 8"}
export RES_GPU2=${RES_GPU2:-"-l gpus=2 -l gpu_c=8.0 -l gpu_memory=48G -pe omp 8"}
if [ "${SMOKE:-0}" = "1" ]; then
    export HRT_CPU=00:30:00 HRT_EVAL=00:45:00 HRT_SFT=00:45:00 HRT_GRPO=00:45:00 HRT_RS=00:45:00
else
    export HRT_CPU=${HRT_CPU:-02:00:00} HRT_EVAL=${HRT_EVAL:-08:00:00} HRT_SFT=${HRT_SFT:-08:00:00}
    export HRT_GRPO=${HRT_GRPO:-24:00:00} HRT_RS=${HRT_RS:-24:00:00}
fi
export GRPO_MAX_HOURS=${GRPO_MAX_HOURS:-23}   # < HRT_GRPO: stop cleanly, then SGE requeues the job (exit 99)

# The project environment (torch, transformers, peft, openai, anthropic). --frozen: use uv.lock as is.
export UVR="uv run --frozen --extra train"

mkdir -p "$CACHE_DIR" "$HF_HOME" "$UV_CACHE_DIR" 2>/dev/null || true
