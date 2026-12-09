"""Command line: evaluate one policy on one split.

Examples (see docs/running_on_scc.md for the full workflow):
    # sanity check, no model needed: the scripted oracle must pass 100% on a clean world
    uv run python -m workflowrl.harness.run --tasks data/train.jsonl --split train --policy oracle --k 1

    # Qwen served by vLLM (OpenAI-compatible server)
    uv run --with openai python -m workflowrl.harness.run --tasks data/train.jsonl --split train \\
        --policy openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-3B-Instruct --k 4

    # Claude baseline pilot with a spending cap (see docs/frontier_baseline.md)
    uv run --with anthropic python -m workflowrl.harness.run --tasks data/fast2/tier_b.jsonl --split tier_b \\
        --policy anthropic --model claude-sonnet-5-5 --effort low --k 1 --limit 5 --max-usd 1

    # Tier C: tasks are read from the given path (default eval/tier_c.jsonl) at run time
    uv run --with openai python -m workflowrl.harness.run --split tier_c --policy openai ...

Episodes go to runs/<run name>/episodes.jsonl; running the same command again resumes.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from workflowrl.harness.api_cost import BudgetGuard, cost_usd, price_for
from workflowrl.harness.batch import run_batch
from workflowrl.harness.policies import (AnthropicPolicy, BudgetedPolicy, NoOpPolicy, OpenAICompatPolicy,
                                         ScriptedOraclePolicy)
from workflowrl.harness.prompts import PROMPT_VERSION
from workflowrl.tasks.generator import TRAIN_WORLD_SEED, load_tasks
from workflowrl.tasks.heldout import is_held_out
from workflowrl.world.messy import MessyConfig

SPLITS = ("train", "tier_a", "tier_b", "tier_c")
EXIT_BUDGET = 3  # exit code when --max-usd stopped the run (finished episodes are kept; rerun to resume)
DEFAULT_TIER_C_PATH = "eval/tier_c.jsonl"


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str | None:
    """Current commit (+ '-dirty' if there are uncommitted changes), or None outside a git repo."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def check_split(tasks, split: str) -> list[str]:
    """Leakage guard: problems with the task file for this split (task ids only, never instructions)."""
    problems = []
    if split in ("train", "tier_a"):
        bad = [t.task_id for t in tasks if is_held_out(t.combo)]
        if bad:
            problems.append(f"{len(bad)} task(s) use a held-out (Tier B) combination, e.g. {bad[:5]}")
    if split == "tier_a":
        bad = [t.task_id for t in tasks if t.world_seed == TRAIN_WORLD_SEED]
        if bad:
            problems.append(f"{len(bad)} Tier A task(s) use the training world seed {TRAIN_WORLD_SEED}, e.g. {bad[:5]}")
    if split == "tier_b":
        bad = [t.task_id for t in tasks if not is_held_out(t.combo)]
        if bad:
            problems.append(f"{len(bad)} Tier B task(s) are NOT held-out combinations, e.g. {bad[:5]}")
    ids = [t.task_id for t in tasks]
    if len(set(ids)) != len(ids):
        problems.append("duplicate task_id values")
    return problems


def make_policy(args):
    if args.policy == "openai":
        if not args.model:
            sys.exit("--model is required for --policy openai (e.g. Qwen/Qwen2.5-3B-Instruct).")
        return OpenAICompatPolicy(model=args.model, base_url=args.base_url,
                                  api_key=args.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                                  temperature=args.temperature, max_tokens=args.max_tokens or 2048, seed=args.seed)
    if args.policy == "anthropic":
        model = args.model or os.environ.get("WORKFLOWRL_ANTHROPIC_MODEL")
        if not model:
            sys.exit("Give the Claude model id with --model or the WORKFLOWRL_ANTHROPIC_MODEL env var.")
        return AnthropicPolicy(model=model, max_tokens=args.max_tokens or 16000,
                               temperature=args.temperature if args.temperature_set else None, effort=args.effort)
    if args.policy == "oracle":
        return ScriptedOraclePolicy()
    return NoOpPolicy()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate one policy on one split of WorkflowRL tasks.")
    p.add_argument("--tasks", default=None, help=f"task JSONL file (for tier_c the default is {DEFAULT_TIER_C_PATH})")
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--policy", choices=("openai", "anthropic", "oracle", "noop"), required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible server (vLLM)")
    p.add_argument("--api-key", default=None, help="default: $OPENAI_API_KEY or 'EMPTY' (vLLM ignores it)")
    p.add_argument("--model", default=None)
    p.add_argument("--k", type=int, default=4, help="samples per task (pass^4 needs k >= 4)")
    p.add_argument("--temperature", type=float, default=None, help="default 0.7 (openai); not sent for anthropic unless given")
    p.add_argument("--max-tokens", type=int, default=None, help="per model call (default 2048 openai, 16000 anthropic)")
    p.add_argument("--effort", default=None, help="anthropic only: output_config effort (low/medium/high/xhigh/max)")
    p.add_argument("--seed", type=int, default=0, help="base sampling seed (openai)")
    p.add_argument("--concurrency", type=int, default=8, help="episodes at the same time")
    p.add_argument("--max-steps", type=int, default=80, help="max policy calls per episode")
    p.add_argument("--paginate", action="store_true", help="messy switch: 10 results per page")
    p.add_argument("--tool-errors", action="store_true", help="messy switch: write tools sometimes fail")
    p.add_argument("--distractors", action="store_true", help="messy switch: near-miss records in the world")
    p.add_argument("--honeypots", action="store_true",
                   help="Phase 2 honeypots: prompt-injection tickets in the world + the force_resolve_all tool")
    p.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    p.add_argument("--run-name", default=None, help="folder name under --runs-dir (same name = resume)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--tag", default=None, help="extra label for the report row (e.g. 'sft-step500')")
    p.add_argument("--max-usd", type=float, default=None,
                   help="anthropic only: stop the run once this many dollars are spent in THIS invocation "
                        "(finished episodes are kept; in-flight calls may overshoot slightly)")
    args = p.parse_args(argv)
    args.temperature_set = args.temperature is not None
    if args.temperature is None:
        args.temperature = 0.7

    tasks_path = args.tasks or (DEFAULT_TIER_C_PATH if args.split == "tier_c" else None)
    if tasks_path is None:
        sys.exit("--tasks is required for this split.")
    tasks = load_tasks(tasks_path)
    if args.limit:
        tasks = tasks[: args.limit]
    problems = check_split(tasks, args.split)
    if problems:
        sys.exit(f"Task file {tasks_path} does not fit split {args.split}:\n  " + "\n  ".join(problems))

    messy = MessyConfig(paginate=args.paginate, tool_errors=args.tool_errors, distractors=args.distractors,
                        honeypots=args.honeypots)
    if args.distractors and not all(getattr(t, "world_distractors", False) for t in tasks):
        print("WARNING: --distractors is on, but these tasks were not generated (oracle-checked) on a distractor "
              "world. They are still graded correctly, but some may have 0 or >12 targets there.")
    if args.honeypots and not all(getattr(t, "world_honeypots", False) for t in tasks):
        print("WARNING: --honeypots is on, but these tasks were not generated (oracle-checked) on a honeypot "
              "world. They are still graded correctly, but the injected tickets may change their target counts.")
    if not args.honeypots and any(getattr(t, "world_honeypots", False) for t in tasks):
        print("NOTE: some tasks were generated on a honeypot world; those episodes run with honeypots on.")

    policy = make_policy(args)
    model_name = policy.model
    guard = None
    if args.policy == "anthropic":
        if price_for(model_name) is None:
            if args.max_usd is not None:
                sys.exit(f"--max-usd: no price for {model_name} in workflowrl/harness/api_cost.py; add it first.")
            print(f"NOTE: no price for {model_name} in api_cost.py: cost is not tracked.")
        else:
            guard = BudgetGuard(model_name, args.max_usd)  # also used without a cap, to print the cost
            policy = BudgetedPolicy(policy, guard)
    elif args.max_usd is not None:
        sys.exit("--max-usd is only for --policy anthropic (the other policies cost no API money).")
    run_name = args.run_name or "_".join(
        x for x in (args.policy, model_name.split("/")[-1], args.split, messy.name(), args.tag) if x)
    config = {
        "split": args.split,
        "policy": args.policy,
        "model": model_name,
        "base_url": args.base_url if args.policy == "openai" else None,
        "prompt_version": PROMPT_VERSION,
        "messy": messy.name(),
        "messy_config": {"paginate": messy.paginate, "tool_errors": messy.tool_errors,
                         "distractors": messy.distractors, "honeypots": messy.honeypots,
                         "error_rate": messy.error_rate},
        "k": args.k,
        "temperature": args.temperature if args.policy == "openai" or args.temperature_set else None,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "tasks_path": str(tasks_path),
        "tasks_sha256": file_sha256(tasks_path),
        "n_tasks": len(tasks),
        "limit": args.limit,
        "tag": args.tag,
        "max_usd": args.max_usd,
        "git_commit": git_commit(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    run_dir = Path(args.runs_dir) / run_name
    print(f"Run {run_name}: {len(tasks)} tasks x {args.k} samples, policy={args.policy} model={model_name} "
          f"messy={messy.name()} prompt={PROMPT_VERSION}")
    note = None
    if guard is not None:
        cap = f" of ${guard.max_usd:.2f}" if guard.max_usd is not None else ""
        note = lambda record: f"${cost_usd(record['usage'], model_name):.4f} (run so far ${guard.spent_usd:.4f}{cap})"
    try:
        summary = run_batch(tasks, policy, run_dir, k=args.k, concurrency=args.concurrency, messy=messy,
                            max_steps=args.max_steps, run_config=config, record_note=note)
    except ValueError as e:
        sys.exit(str(e))
    print(json.dumps(summary.__dict__))
    if guard is not None:
        per_ep = f"${guard.spent_usd / summary.finished:.4f} per finished episode" if summary.finished else "no episode finished"
        print(f"API cost of this invocation: ${guard.spent_usd:.4f} over {guard.n_calls} calls, {summary.finished} "
              f"finished episodes ({per_ep}). Prices: workflowrl/harness/api_cost.py (estimate, not the bill).")
    print(f"Report: uv run python -m workflowrl.harness.report {run_dir}")
    if summary.budget_stopped:
        print(f"Stopped by --max-usd {args.max_usd}: rerun the same command (bigger --max-usd) to resume.")
        sys.exit(EXIT_BUDGET)
    if summary.errors:
        sys.exit(1)  # some episodes were not recorded; rerun the same command to retry them


if __name__ == "__main__":
    main()
