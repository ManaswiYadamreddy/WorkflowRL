#!/bin/bash
# Submit the WorkflowRL pipeline to SGE as a chain of qsub jobs (-hold_jid = "start after that job ends").
# Run it on the LOGIN node from the repo root. It only submits jobs and prints their ids.
#
#   scripts/run_all.sh                       # data + baseline evals + report, then STOP (Phase 1 gate)
#   scripts/run_all.sh --through all         # everything (after you checked the gate)
#   scripts/run_all.sh --stages sft,sfteval  # only these stages (earlier outputs must already exist)
#   scripts/run_all.sh --smoke --through all # tiny model, a handful of tasks: tests the chain in ~30-60 min
#   scripts/run_all.sh --fast ...            # fast2 profile, ~14 GPU-hours (see FAST in scripts/scc_env.sh)
#   scripts/run_all.sh --dry-run ...         # print the qsub commands, submit nothing
#   scripts/run_all.sh --local ...           # run the steps HERE, one after another, live in this terminal
#                                            # (inside an interactive GPU session: see docs/running_on_scc.md)
#                                            # AUTO-RESUME: a finished step leaves a marker in $RUNS_DIR/.done/;
#                                            # rerunning the same command skips it. An unfinished eval continues
#                                            # where it stopped and GRPO resumes from its last iteration.
#   scripts/run_all.sh --local --redo ...    # ignore the markers and run every selected step again
#   SEEDS="0 1 2" scripts/run_all.sh --fast --stages seeds,report   # seeds 1 and 2 (the main runs stay seed 0)
#
# Stages, in order (each waits for the jobs it needs, if they were submitted in the same call):
#   data      generate task files (3 diversity arms, Tier A, Tier B) + validate      CPU
#   baseline  prompted base model on train_eval / Tier A / Tier B / Tier C, k=4     1 GPU
#   sftdata   one SFT file per arm (oracle, or frontier if configured)              CPU
#   sft       LoRA SFT for each arm (low / med / full), seed 0                       1 GPU each
#   sfteval   evaluate each SFT adapter                                              1 GPU each
#   grpo      GRPO from the SFT adapter, arms low and full                           2 GPUs (or 1)
#   grpoeval  evaluate each GRPO adapter                                             1 GPU each
#   rs        rejection-sampling (best-of-n) baseline from sft_full, matched rollouts 1 GPU
#   rseval    evaluate it                                                            1 GPU
#   grpofix   GRPO full, seed 0, with the stall penalty (UNFINISHED_PENALTY=$GRPO_UNFINISHED)
#             -> $RUNS_DIR/grpo_full_s0_unf (grpo_full_s0 stays as the "before" run)  2 GPUs (or 1)
#   grpofixeval  evaluate it as grpo_full_s0_unf                                     1 GPU
#   scaling   data-scaling curve: SFT full arm on the first N tasks, N in SCALING_SIZES (default
#             250 500 1000), eval on Tier A + Tier B only; then $RUNS_DIR/scaling.md   CPU + 1 GPU each
#   serving   vLLM serving measurements (scripts/jobs/serving.sh); a failure here is logged and the
#             chain goes on (local mode)                                             1 GPU
#   tau2      tau2-bench retail transfer test, base + adapters (free local or paid Haiku user sim);
#             a failure is logged and the chain goes on (local mode)                   1-2 GPUs
#   seeds     the other seeds in SEEDS (seed 0 = the main runs, skipped here), in this order:
#             1. SFT full + eval for every seed, 2. prompted baseline (sampling seeds),
#             3. GRPO full with the stall penalty (grpo_full_s<seed>_unf) + eval for every seed.
#             The FAST profile has SEEDS="0"; for seeds 1 and 2 run with SEEDS="0 1 2" in the environment.
#   tierc     Tier C only (clean worlds) for every model that exists: prompted base (seed 0 + other SEEDS),
#             sft_<arm>_s0, rs_full_s0, grpo_<arm>_s0 (before), grpo_full_s0_unf, and per other seed
#             sft_full_s<N> + grpo_full_s<N>_unf. Missing adapters are skipped with a note. First validates
#             $TIER_C; a missing/invalid file FAILS the stage (no done marker).      1 GPU each
#   report    one report over all eval runs (+ scaling.md if the scaling stage ran)     CPU
#
# Human gates (docs/phase2_training.md): by default the chain stops after `baseline` so you can check the
# Phase 1 gate (prompted model solves ~20-60% of train tasks). The Phase 2 gate (RL >= SFT on Tier B) is
# read from the final report; nothing is automatic about it.
set -euo pipefail

ORDER="data baseline sftdata sft sfteval grpo grpoeval rs rseval grpofix grpofixeval scaling serving tau2 seeds tierc report"
THROUGH=baseline
STAGES=""
DRY=0
LOCAL=0
REDO=0
SMOKE=${SMOKE:-0}
while [ $# -gt 0 ]; do
    case $1 in
        --through) THROUGH=$2; shift 2 ;;
        --stages) STAGES=$2; shift 2 ;;
        --smoke) SMOKE=1; shift ;;
        --fast) export FAST=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --local) LOCAL=1; shift ;;
        --redo) REDO=1; shift ;;
        -h|--help) sed -n '2,46p' "$0"; exit 0 ;;
        *) echo "unknown argument $1"; exit 1 ;;
    esac
done
export SMOKE
# Local mode on a 1-GPU interactive session: GRPO must share that GPU with vLLM.
# Count only the GPUs THIS session was given (CUDA_VISIBLE_DEVICES), not every GPU on the node.
if [ "$LOCAL" = "1" ] && [ -z "${GRPO_GPUS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then n_gpus=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
    elif command -v nvidia-smi >/dev/null; then n_gpus=$(nvidia-smi -L | wc -l); else n_gpus=1; fi
    [ "$n_gpus" -lt 2 ] && export GRPO_GPUS=1
    if [ "$n_gpus" -lt 2 ] && command -v nvidia-smi >/dev/null && nvidia-smi -q | grep -q "Exclusive_Process"; then
        # An NVIDIA MPS daemon lets several processes share an Exclusive Process GPU (scripts/overnight_mps.sh).
        if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
            echo "GPU is in Exclusive Process mode, but NVIDIA MPS is active ($CUDA_MPS_PIPE_DIRECTORY): GRPO can share it."
        else
            echo "WARNING: 1 GPU in Exclusive Process mode: GRPO cannot share it with vLLM. Use a 2-GPU session or MPS (scripts/overnight_mps.sh)."
        fi
    fi
fi
source scripts/scc_env.sh
mkdir -p logs

# Which stages to submit.
if [ -z "$STAGES" ]; then
    for s in $ORDER; do
        STAGES="$STAGES $s"
        [ "$s" = "$THROUGH" ] && break
    done
    [ "$THROUGH" = "all" ] && STAGES=$ORDER
    case " $STAGES " in *" report "*) ;; *) STAGES="$STAGES report" ;; esac  # always end with a report
else
    STAGES=$(echo "$STAGES" | tr ',' ' ')
fi
want () { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# SFT data source: frontier only if a key file and a model id are configured.
if [ -z "${SFT_SOURCE:-}" ]; then
    if [ -f "$ANTHROPIC_KEY_FILE" ] && [ -n "$WORKFLOWRL_ANTHROPIC_MODEL" ]; then SFT_SOURCE=frontier; else SFT_SOURCE=oracle; fi
fi

echo "Stages: $STAGES"
echo "Model: $BASE_MODEL | smoke=$SMOKE | GRPO honeypots=$GRPO_HONEYPOTS | eval honeypot splits: $EVAL_HONEYPOT_SPLITS | SFT data: $SFT_SOURCE | GRPO GPUs: $GRPO_GPUS"
PROFILE=full; [ "${FAST:-0}" = "1" ] && PROFILE=fast; [ "$SMOKE" = "1" ] && PROFILE=smoke
echo "Profile: $PROFILE | Data: $DATA  Checkpoints: $CKPT  Runs: $RUNS_DIR | arms=$ARMS grpo_arms=$GRPO_ARMS seeds=$SEEDS n_train=$N_TRAIN n_eval=$N_EVAL grpo_iters=$GRPO_ITERS"
echo "Stall-fix GRPO runs (grpofix, seeds): unfinished penalty $GRPO_UNFINISHED | scaling sizes: $SCALING_SIZES"
[ "$DRY" = "1" ] && echo "(dry run: nothing is submitted)"
echo

# Variables every job gets (so a job sees the same settings as this shell). No secrets here: qsub -v
# values are visible in `qstat -j`.
FORWARD="SMOKE=$SMOKE,GRPO_HONEYPOTS=$GRPO_HONEYPOTS,BASE_MODEL=$BASE_MODEL,REPO_DIR=$REPO_DIR,CACHE_DIR=$CACHE_DIR,GRPO_GPUS=$GRPO_GPUS"
ALL_JIDS=""
# Steps that are rebuilt every time (no done marker), and steps whose failure must not stop the chain.
ALWAYS_RERUN_KEYS="report scaling_table"
SOFT_FAIL_KEYS="serving tau2"

# submit KEY "HOLD_KEYS" "RESOURCES" H_RT SCRIPT [VAR=value ...]
submit () {
    local key=$1 hold_keys=$2 res=$3 hrt=$4 script=$5
    shift 5
    local vars=$FORWARD v hold="" k jid
    for v in "$@"; do vars="$vars,$v"; done
    for k in $hold_keys; do
        local var="JID_$k"
        [ -n "${!var:-}" ] && hold="${hold:+$hold,}${!var}"
    done
    local cmd=(qsub -terse -P "$PROJECT" -cwd -j y -o logs/ -N "wrl_$key" -l "h_rt=$hrt")
    # shellcheck disable=SC2206
    cmd+=($res)
    [ -n "$hold" ] && cmd+=(-hold_jid "$hold")
    cmd+=(-v "$vars" "$script")
    if [ "$LOCAL" = "1" ]; then
        # Run the step right here, in order, with live output (also saved to logs/). No scheduler:
        # the order of the calls below already respects every dependency. Stop at the first failure.
        local log="logs/wrl_$key.local.log" status done_marker="$RUNS_DIR/.done/$key"
        # The variables as an array (one VAR=value per element), so a value may contain spaces
        # (e.g. SPLITS=tier_a tier_b). Values must not contain commas (same rule as qsub -v).
        local -a envs
        IFS=',' read -r -a envs <<< "$vars"
        if [ "$REDO" != "1" ] && [[ " $ALWAYS_RERUN_KEYS " != *" $key "* ]] && [ -f "$done_marker" ]; then
            echo "=================== $key: already done on $(cat "$done_marker"), skipping ==================="
            printf -v "JID_$key" '%s' "DONE_$key"; ALL_JIDS="${ALL_JIDS:+$ALL_JIDS }$key"
            return 0
        fi
        echo "=================== $key  ($(date '+%H:%M:%S'))  log: $log ==================="
        if [ "$DRY" = "1" ]; then echo "$(printf '%q ' env "${envs[@]}") bash $script"; jid="DRY_$key"
        else
            while true; do
                set +e
                # -u SGE_O_WORKDIR: interactive/OnDemand sessions set it to an unrelated folder; locally we run from here.
                env -u SGE_O_WORKDIR "${envs[@]}" bash "$script" 2>&1 | tee -a "$log"
                status=${PIPESTATUS[0]}
                set -e
                # GRPO exits 99 when its timebox is reached; locally we just resume it straight away.
                [ "$status" = "99" ] && { echo "(resuming $key)"; continue; }
                break
            done
            if [ "$status" != "0" ] && [[ " $SOFT_FAIL_KEYS " == *" $key "* ]]; then
                # Not needed by any later step: log it and go on (no done marker, so a rerun retries it).
                echo "STEP $key FAILED (exit $status), continuing with the next step. See $log"
                printf -v "JID_$key" '%s' "FAILED_$key"
                return 0
            fi
            if [ "$status" != "0" ]; then echo "STEP $key FAILED (exit $status). See $log"; exit "$status"; fi
            mkdir -p "$RUNS_DIR/.done" && date '+%Y-%m-%d %H:%M' > "$done_marker"   # remember: finished
            jid="LOCAL_$key"
        fi
    elif [ "$DRY" = "1" ]; then
        echo "${cmd[*]}"
        jid="DRY_$key"
    else
        jid=$("${cmd[@]}")
        jid=${jid%%.*}
        echo "$key -> job $jid${hold:+ (after $hold)}"
    fi
    printf -v "JID_$key" '%s' "$jid"
    ALL_JIDS="${ALL_JIDS:+$ALL_JIDS }$key"
}

eval_job () {  # KEY HOLD_KEYS [VAR=value ...]  (scc_eval.sh on one GPU)
    local key=$1 hold=$2
    shift 2
    submit "$key" "$hold" "$RES_GPU1" "$HRT_EVAL" scripts/scc_eval.sh "K=$EVAL_K" "$@"
}

GRPO_RES=$RES_GPU2; [ "$GRPO_GPUS" = "1" ] && GRPO_RES=$RES_GPU1

want data && submit data "" "$RES_CPU" "$HRT_CPU" scripts/jobs/data.sh
want baseline && eval_job baseline "data" "SEED=0" "TRAIN_EVAL=$DATA/train_eval.jsonl"
want sftdata && submit sftdata "data" "$RES_CPU" "$HRT_CPU" scripts/jobs/sft_data.sh "SFT_SOURCE=$SFT_SOURCE"

for arm in $ARMS; do
    want sft && submit "sft_$arm" "sftdata" "$RES_GPU1" "$HRT_SFT" scripts/jobs/sft.sh "ARM=$arm" "SEED=0"
    want sfteval && eval_job "sfteval_$arm" "sft_$arm" "ADAPTER=$CKPT/sft_${arm}_s0" "ADAPTER_NAME=sft_${arm}_s0" \
        "SEED=0" "TRAIN_EVAL=$DATA/ablation/$arm/train_eval.jsonl"
done
for arm in $GRPO_ARMS; do
    want grpo && submit "grpo_$arm" "sft_$arm" "$GRPO_RES" "$HRT_GRPO" scripts/jobs/grpo.sh "ARM=$arm" "SEED=0"
    want grpoeval && eval_job "grpoeval_$arm" "grpo_$arm" "ADAPTER=$RUNS_DIR/grpo_${arm}_s0/adapters/final" \
        "ADAPTER_NAME=grpo_${arm}_s0" "SEED=0" "TRAIN_EVAL=$DATA/ablation/$arm/train_eval.jsonl"
done
want rs && submit rs_full "sft_full" "$RES_GPU1" "$HRT_RS" scripts/jobs/rejection.sh "ARM=full" "SEED=0"
want rseval && eval_job rseval_full "rs_full" "ADAPTER=$CKPT/rs_full_s0" "ADAPTER_NAME=rs_full_s0" "SEED=0" \
    "TRAIN_EVAL=$DATA/ablation/full/train_eval.jsonl"

# ---------- stall fix: GRPO full seed 0 again, with a penalty for ending without finish_task ----------
# Same SFT start and settings as grpo_full_s0; only the reward differs. New run name, so the "before" run
# (runs/.../grpo_full_s0) and its evals are never touched.
want grpofix && submit grpofix "sft_full" "$GRPO_RES" "$HRT_GRPO" scripts/jobs/grpo.sh "ARM=full" "SEED=0" \
    "INIT_ADAPTER=$CKPT/sft_full_s0" "RUN_NAME=full_s0_unf" "UNFINISHED_PENALTY=$GRPO_UNFINISHED" \
    "GRPO_EXTRA=$GRPO_EXTRA --max-steps $GRPOFIX_MAX_STEPS"
want grpofixeval && eval_job grpofixeval "grpofix" "ADAPTER=$RUNS_DIR/grpo_full_s0_unf/adapters/final" \
    "ADAPTER_NAME=grpo_full_s0_unf" "SEED=0" "TRAIN_EVAL=$DATA/ablation/full/train_eval.jsonl"

# ---------- data-scaling curve: SFT full arm on the first N tasks (N = 2000 is the existing sft_full_s0) ----------
if want scaling; then
    for n in $SCALING_SIZES; do
        submit "scaling_data_n$n" "sftdata" "$RES_CPU" "$HRT_CPU" scripts/jobs/scaling_data.sh "N=$n"
        submit "scaling_sft_n$n" "scaling_data_n$n" "$RES_GPU1" "$HRT_SFT" scripts/jobs/sft.sh "ARM=full" "SEED=0" \
            "DATA_FILE=$DATA/sft/full_$n.jsonl" "OUT=$CKPT/sft_full_n${n}_s0"
        # Tier A + Tier B on clean worlds only (no train column, no honeypot split, no Tier C): saves GPU time.
        eval_job "scaling_eval_n$n" "scaling_sft_n$n" "ADAPTER=$CKPT/sft_full_n${n}_s0" \
            "ADAPTER_NAME=sft_full_n${n}_s0" "SEED=0" "SPLITS=tier_a tier_b" "EVAL_HONEYPOT_SPLITS="
    done
    scaling_holds=""; for n in $SCALING_SIZES; do scaling_holds="$scaling_holds scaling_eval_n$n"; done
    submit scaling_table "$scaling_holds" "$RES_CPU" 00:30:00 scripts/jobs/scaling_table.sh
fi

# ---------- serving measurements (scripts/jobs/serving.sh is written separately) ----------
if want serving; then
    if [ -f scripts/jobs/serving.sh ]; then
        submit serving "grpofixeval" "$RES_GPU1" "$HRT_EVAL" scripts/jobs/serving.sh
    else
        echo "=================== serving: scripts/jobs/serving.sh does not exist yet, skipping ==================="
    fi
fi

# ---------- the other seeds, in priority order: all SFT, then prompted baseline, then all GRPO ----------
# ---------- tau2-bench retail transfer test (scripts/jobs/tau2.sh, docs/tau2_transfer.md) ----------
# local user simulator: 2 GPUs under qsub (user sim on the second); --local mode needs MPS on 1 GPU. haiku: 1 GPU.
if want tau2; then
    TAU2_RES=$RES_GPU1; [ "$TAU2_USER" = "local" ] && TAU2_RES=$RES_GPU2
    submit tau2 "sft_full rs_full grpofix" "$TAU2_RES" "$HRT_TAU2" scripts/jobs/tau2.sh \
        "TAU2_USER=$TAU2_USER" "MODELS=$TAU2_MODELS" "TAU2_TRIALS=$TAU2_TRIALS" "TAU2_NUM_TASKS=$TAU2_NUM_TASKS"
fi

if want seeds; then
    OTHER_SEEDS=""; for seed in $SEEDS; do [ "$seed" != "0" ] && OTHER_SEEDS="$OTHER_SEEDS $seed"; done
    [ -z "$OTHER_SEEDS" ] && echo "seeds: SEEDS=\"$SEEDS\" has no seed other than 0; nothing to do (try SEEDS=\"0 1 2\")"
    for seed in $OTHER_SEEDS; do   # 1. SFT full (+ eval)
        submit "sft_full_s$seed" "sftdata" "$RES_GPU1" "$HRT_SFT" scripts/jobs/sft.sh "ARM=full" "SEED=$seed"
        eval_job "sfteval_full_s$seed" "sft_full_s$seed" "ADAPTER=$CKPT/sft_full_s$seed" \
            "ADAPTER_NAME=sft_full_s$seed" "SEED=$seed" "TRAIN_EVAL=$DATA/ablation/full/train_eval.jsonl"
    done
    for seed in $OTHER_SEEDS; do   # 2. prompted base model, other sampling seeds
        eval_job "baseline_s$seed" "data" "SEED=$seed" "TRAIN_EVAL=$DATA/train_eval.jsonl"
    done
    for seed in $OTHER_SEEDS; do   # 3. GRPO full with the stall penalty (+ eval)
        submit "grpo_full_s${seed}_unf" "sft_full_s$seed" "$GRPO_RES" "$HRT_GRPO" scripts/jobs/grpo.sh "ARM=full" \
            "SEED=$seed" "INIT_ADAPTER=$CKPT/sft_full_s$seed" "RUN_NAME=full_s${seed}_unf" \
            "UNFINISHED_PENALTY=$GRPO_UNFINISHED" "GRPO_EXTRA=$GRPO_EXTRA --max-steps $GRPOFIX_MAX_STEPS"
        eval_job "grpoeval_full_s${seed}_unf" "grpo_full_s${seed}_unf" \
            "ADAPTER=$RUNS_DIR/grpo_full_s${seed}_unf/adapters/final" "ADAPTER_NAME=grpo_full_s${seed}_unf" \
            "SEED=$seed" "TRAIN_EVAL=$DATA/ablation/full/train_eval.jsonl"
    done
fi

# ---------- Tier C (the hand-written tasks) for every model that exists, clean worlds only ----------
# Same ADAPTER_NAME and SEED as the main eval stages and no TAG, so these runs land in the SAME report rows.
# REQUIRE_TIER_C=1: scc_eval.sh fails (instead of skipping Tier C and exiting 0) if the file is missing or
# invalid, so a done marker can never mean "Tier C silently not run". REPORT_SUFFIX keeps the per-model
# report from these runs separate (report_<model>_seed<N>_tierc.md); report_all.md has everything.
tierc_gate () {   # validate $TIER_C before any Tier C eval; prints only task ids + OK/reason, never instructions
    local cmd="$UVR python -m workflowrl.harness.validate_tasks $TIER_C"
    if [ "$DRY" = "1" ]; then echo "tierc gate (dry run, file not read): $cmd"; return 0; fi
    if [ ! -f "$TIER_C" ]; then
        echo "tierc: $TIER_C does not exist. Write it, check it with:  $cmd   then rerun this stage."; exit 1
    fi
    echo "=================== tierc gate: validating $TIER_C ==================="
    if ! $cmd; then
        echo "tierc: $TIER_C has invalid tasks (see the lines above). Fix them, check with:  $cmd"
        echo "       then rerun this stage. No Tier C eval was started."; exit 1
    fi
}
tierc_model () {  # NAME ADAPTER PRODUCER_KEY SEED   (ADAPTER "" = the prompted base model)
    local name=$1 adapter=$2 producer=$3 seed=$4 pvar="JID_$3"
    local pjid=${!pvar:-}
    # Available if the adapter is on disk, or its training job was submitted in this same call (qsub/dry run).
    if [ -n "$adapter" ] && [ ! -d "$adapter" ] && { [ -z "$pjid" ] || [[ "$pjid" == FAILED_* ]]; }; then
        echo "tierc: skipping $name ($adapter does not exist yet)"; return 0
    fi
    local args=("SEED=$seed" "SPLITS=tier_c" "EVAL_HONEYPOT_SPLITS=" "REQUIRE_TIER_C=1" "REPORT_SUFFIX=_tierc")
    [ -n "$adapter" ] && args+=("ADAPTER=$adapter" "ADAPTER_NAME=$name")
    eval_job "tierc_$name" "$producer" "${args[@]}"
}
if want tierc; then
    tierc_gate
    OTHER_SEEDS=""; for seed in $SEEDS; do [ "$seed" != "0" ] && OTHER_SEEDS="$OTHER_SEEDS $seed"; done
    for seed in 0 $OTHER_SEEDS; do tierc_model "base_s$seed" "" "" "$seed"; done   # prompted base model
    for arm in $ARMS; do tierc_model "sft_${arm}_s0" "$CKPT/sft_${arm}_s0" "sft_$arm" 0; done
    tierc_model rs_full_s0 "$CKPT/rs_full_s0" rs_full 0
    for arm in $GRPO_ARMS; do   # the "before" GRPO runs (no stall penalty)
        tierc_model "grpo_${arm}_s0" "$RUNS_DIR/grpo_${arm}_s0/adapters/final" "grpo_$arm" 0
    done
    tierc_model grpo_full_s0_unf "$RUNS_DIR/grpo_full_s0_unf/adapters/final" grpofix 0
    for seed in $OTHER_SEEDS; do
        tierc_model "sft_full_s$seed" "$CKPT/sft_full_s$seed" "sft_full_s$seed" "$seed"
        tierc_model "grpo_full_s${seed}_unf" "$RUNS_DIR/grpo_full_s${seed}_unf/adapters/final" \
            "grpo_full_s${seed}_unf" "$seed"
    done
fi

if want report; then
    submit report "$ALL_JIDS" "$RES_CPU" 00:30:00 scripts/jobs/report.sh
fi

echo
if [ "$LOCAL" = "1" ]; then echo "All steps finished. Logs: logs/*.local.log"
else echo "Watch: qstat -u \$USER    Logs: logs/    Cancel all: qdel -u \$USER (careful: cancels ALL your jobs)"; fi
if want baseline && ! want sft; then
    smoke_flag=""; [ "$SMOKE" = "1" ] && smoke_flag=" --smoke"
    echo "Stopped after the baseline on purpose. Check the Phase 1 gate in $RUNS_DIR/report_all.md, then:"
    [ "$LOCAL" = "1" ] && smoke_flag="$smoke_flag --local"
    echo "    scripts/run_all.sh --stages sftdata,sft,sfteval,grpo,grpoeval,rs,rseval,seeds,report$smoke_flag"
fi
