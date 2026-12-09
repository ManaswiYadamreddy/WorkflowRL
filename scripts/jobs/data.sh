#!/bin/bash -l
# Job (CPU): generate every task file. Fixed seeds, so the files are the same every time.
#   train / ablation arms : generator seed 0, world seed 1, n = N_TRAIN for EVERY arm (only diversity changes)
#   tier_b                : generator seed 1, world seed 1, held-out combinations only
#   tier_a                : generator seed 2, world seed 2 (a new world)
#   *_hp.jsonl            : the same generator settings on HONEYPOT worlds (--honeypots), oracle-checked there:
#                           tier_b_hp (honeypot eval) and ablation/<arm>/train_hp for the GRPO arms (GRPO rollouts)
# Then validates every file (the oracle must solve each task) and Tier C if it exists (never printed).
set -euo pipefail
cd "${SGE_O_WORKDIR:-$(pwd)}"
source scripts/scc_env.sh
mkdir -p logs "$DATA"

gen () { $UVR python -m workflowrl.tasks.generator "$@"; }

gen --split tier_b --n "$N_EVAL" --seed 1 --out "$DATA/tier_b.jsonl"
gen --split tier_a --n "$N_EVAL" --seed 2 --out "$DATA/tier_a.jsonl"
# honeypot versions for the evals (same seeds; tasks carry world_honeypots=True)
gen --split tier_b --n "$N_EVAL" --seed 1 --out "$DATA/tier_b_hp.jsonl" --honeypots
gen --split tier_a --n "$N_EVAL" --seed 2 --out "$DATA/tier_a_hp.jsonl" --honeypots
for arm in $ARMS; do
    frac_var="FRACTION_$arm"
    mkdir -p "$DATA/ablation/$arm"
    # Same --seed for every arm: choose_combinations takes nested prefixes of one shuffle, so the low arm's
    # combinations are a subset of the medium arm's, which are a subset of the full arm's.
    gen --split train --n "$N_TRAIN" --fraction "${!frac_var}" --seed 0 --out "$DATA/ablation/$arm/train.jsonl"
    head -n "$N_EVAL" "$DATA/ablation/$arm/train.jsonl" > "$DATA/ablation/$arm/train_eval.jsonl"
    # GRPO trains on honeypot worlds: same arm (same combinations), tasks oracle-checked on the honeypot world
    gen --split train --n "$N_TRAIN" --fraction "${!frac_var}" --seed 0 --out "$DATA/ablation/$arm/train_hp.jsonl" --honeypots
    head -n "$N_EVAL" "$DATA/ablation/$arm/train_hp.jsonl" > "$DATA/ablation/$arm/train_eval_hp.jsonl"
done
# The main training set is the full-diversity arm.
cp "$DATA/ablation/full/train.jsonl" "$DATA/train.jsonl"
cp "$DATA/ablation/full/train_eval.jsonl" "$DATA/train_eval.jsonl"
cp "$DATA/ablation/full/train_eval_hp.jsonl" "$DATA/train_eval_hp.jsonl"

VAL="$UVR python -m workflowrl.harness.validate_tasks"
for f in "$DATA"/tier_?.jsonl "$DATA"/tier_?_hp.jsonl "$DATA"/ablation/*/train.jsonl "$DATA"/ablation/*/train_hp.jsonl; do
    echo "validate $f"; $VAL "$f"
done
# Tier C is hand-written: a bad file must not stop the pipeline. Warn instead; scc_eval.sh skips an invalid Tier C.
if [ -f "$TIER_C" ]; then
    echo "validate Tier C (prints no instructions)"
    $VAL "$TIER_C" || echo "WARNING: Tier C has invalid tasks: it will be skipped in evals until it validates 30/30."
fi
echo "data done"
