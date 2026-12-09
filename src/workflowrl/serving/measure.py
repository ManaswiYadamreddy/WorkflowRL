"""One serving measurement: run tasks through the normal harness at a fixed concurrency and time it.

    python -m workflowrl.serving.measure --tasks data/tier_a.jsonl --limit 30 --model sft_full_s0 \\
        --base-url http://localhost:8000/v1 --concurrency 8 --run-dir runs/serving/serving_sft_full_s0_c8

It writes into --run-dir:
    run_config.json, episodes.jsonl   exactly what the evaluation harness writes (same run_batch, same policy)
    measure.json                      written LAST: batch wall time, concurrency, label, and two snapshots of
                                      vLLM's Prometheus /metrics (before and after the batch)

Why not just time `python -m workflowrl.harness.run` from the shell? That would also count Python start-up,
imports and building the worlds (seconds), which at concurrency 32 is a sizeable part of a ~1-minute batch.
Here the worlds are built first, one warm-up request is sent (so the adapter is already on the GPU),
and only run_batch itself is timed.

Idempotent and "all or nothing": a folder with measure.json is complete and is skipped. A folder WITHOUT it is
the leftover of an interrupted measurement; it is deleted and measured again from scratch, because a resumed
batch would only time the remaining episodes and give a wrong throughput.
"""

import argparse
import json
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from workflowrl.harness.batch import run_batch
from workflowrl.harness.policies import OpenAICompatPolicy
from workflowrl.harness.prompts import PROMPT_VERSION
from workflowrl.harness.run import check_split, file_sha256, git_commit
from workflowrl.harness.runner import WorldCache
from workflowrl.tasks.generator import load_tasks
from workflowrl.world.messy import CLEAN

MEASURE_FILE = "measure.json"


def server_root(base_url: str) -> str:
    """http://host:port/v1 -> http://host:port (where vLLM serves /metrics)."""
    url = base_url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def fetch_metrics_text(base_url: str, timeout: float = 10.0) -> str | None:
    """vLLM's Prometheus text (GET /metrics), or None if it can't be read (the analysis then skips that part)."""
    try:
        with urllib.request.urlopen(server_root(base_url) + "/metrics", timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as e:  # metrics are optional: never fail a measurement because of them
        print(f"WARNING: could not read {server_root(base_url)}/metrics ({type(e).__name__}: {e})")
        return None


def parse_prometheus(text: str | None, prefix: str = "vllm:") -> dict[str, float] | None:
    """Prometheus text format -> {metric name: value summed over all label sets}.

    A line looks like   vllm:time_to_first_token_seconds_sum{model_name="Qwen/..."} 12.5
    Lines starting with '#' are comments (HELP/TYPE). Only names starting with `prefix` are kept. Histogram
    BUCKET lines (_bucket{le=...}) are dropped: we only use the _sum and _count of each histogram (enough for a
    mean). `_created` lines are dropped too: they hold a creation TIMESTAMP, not a count. Summing over labels merges
    e.g. several engine ids; LoRA requests are not labelled separately, which is why every measurement takes
    its own before/after snapshot instead.
    """
    if text is None:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, value_part = line.rpartition(" ")
        if not name_part:
            continue
        name = name_part.split("{", 1)[0].strip()
        if not name.startswith(prefix) or name.endswith(("_bucket", "_created")):
            continue
        try:
            value = float(value_part)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + value
    return out


def warm_up(policy: OpenAICompatPolicy) -> None:
    """One tiny request, so the first timed call does not pay one-off costs (loading the LoRA adapter
    onto the GPU, first-request compilation). Not recorded anywhere."""
    policy.client.chat.completions.create(model=policy.model, messages=[{"role": "user", "content": "Say ok."}],
                                          max_tokens=4, temperature=0.0)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="One timed serving measurement through the WorkflowRL harness.")
    p.add_argument("--tasks", required=True, help="task JSONL (the serving job uses $DATA/tier_a.jsonl)")
    p.add_argument("--split", default="tier_a", choices=("train", "tier_a", "tier_b"),
                   help="which split the task file is (only for the leakage guard and the record)")
    p.add_argument("--limit", type=int, default=30, help="first N tasks")
    p.add_argument("--k", type=int, default=1, help="samples per task")
    p.add_argument("--model", required=True, help="served model name (base model id or LoRA adapter name)")
    p.add_argument("--label", default=None, help="name in the report (default: --model)")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", required=True)
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    if (run_dir / MEASURE_FILE).exists():
        print(f"{run_dir}: already measured, skipping")
        return
    if run_dir.exists():
        print(f"{run_dir}: interrupted earlier (no {MEASURE_FILE}); deleting it and measuring again")
        shutil.rmtree(run_dir)

    tasks = load_tasks(args.tasks)[: args.limit]
    problems = check_split(tasks, args.split)
    if problems:
        sys.exit(f"Task file {args.tasks} does not fit split {args.split}:\n  " + "\n  ".join(problems))
    policy = OpenAICompatPolicy(model=args.model, base_url=args.base_url, temperature=args.temperature,
                                max_tokens=args.max_tokens, seed=args.seed)
    config = {  # same keys as harness/run.py writes, so the folder looks like any other run
        "split": args.split, "policy": "openai", "model": args.model, "base_url": args.base_url,
        "prompt_version": PROMPT_VERSION, "messy": CLEAN.name(), "k": args.k, "temperature": args.temperature,
        "max_tokens": args.max_tokens, "effort": None, "seed": args.seed, "max_steps": args.max_steps,
        "tasks_path": str(args.tasks), "tasks_sha256": file_sha256(args.tasks), "n_tasks": len(tasks),
        "limit": args.limit, "tag": f"serving_c{args.concurrency}", "git_commit": git_commit(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "serving measurement (not an evaluation result)",
    }

    cache = WorldCache()
    for spec in tasks:  # build the worlds now, so they are not inside the timed part
        cache.for_task(spec, CLEAN)
    warm_up(policy)

    before = parse_prometheus(fetch_metrics_text(args.base_url))
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    summary = run_batch(tasks, policy, run_dir, k=args.k, concurrency=args.concurrency, messy=CLEAN,
                        max_steps=args.max_steps, run_config=config, world_cache=cache)
    batch_seconds = time.perf_counter() - t0
    after = parse_prometheus(fetch_metrics_text(args.base_url))

    if summary.errors:
        sys.exit(f"{summary.errors} episode(s) failed with server errors: this measurement is incomplete and "
                 f"is NOT kept (no {MEASURE_FILE}); rerun to measure it again.")
    record = {
        "label": args.label or args.model, "model": args.model, "concurrency": args.concurrency,
        "n_tasks": len(tasks), "k": args.k, "n_episodes": summary.finished,
        "batch_seconds": round(batch_seconds, 3), "started_at": started,
        "metrics_before": before, "metrics_after": after,
    }
    (run_dir / MEASURE_FILE).write_text(json.dumps(record, indent=1) + "\n")
    print(f"{run_dir}: {summary.finished} episodes in {batch_seconds:.1f} s at concurrency {args.concurrency}")


if __name__ == "__main__":
    main()
