"""Serving measurements (Phase 3): where does serving latency go, and what do 1K tasks cost?

    measure.py   runs ONE measurement (tasks x model x concurrency) through the normal harness (run_batch),
                 times the whole batch, and snapshots vLLM's /metrics before and after it
    bench.py     reads the measurement folders and writes serving.md + serving.json (tables + how to read them)

scripts/jobs/serving.sh runs both on one GPU. Outputs live in $RUNS_DIR/serving/, NOT next to the evaluation runs,
so the evaluation report (scripts/jobs/report.sh globs $RUNS_DIR/openai_*) never picks these episodes up.
"""
