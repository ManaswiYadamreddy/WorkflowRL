"""Rejection-sampling (best-of-n) SFT baseline at matched compute: helper for the job script.

The question this baseline answers: "Is GRPO better than the simplest way of learning from your own
successes?" Recipe (scripts/jobs/rejection.sh runs it):
  1. Serve the SFT adapter with vLLM; sample k attempts per TRAIN task at temperature 1.0 (harness run).
  2. Keep only the attempts the grader passed (sft_data --runs keeps grader-correct episodes only).
  3. Fine-tune the SFT adapter further on them (sft.py --init-adapter).
Matched compute = the same number of rollouts GRPO generated: B * G * iterations. So
    k = ceil(B * G * iterations / number of train tasks).
Rollouts dominate the cost of both methods (the fine-tune on the kept episodes is small next to them),
so equal rollout counts are a fair, simple notion of "same compute". It is not equal GPU-hours: say so.

    uv run python -m workflowrl.training.rejection_sampling --tasks data/train.jsonl \\
        --batch-tasks 8 --group-size 8 --iterations 150          # prints k
"""

import argparse
import math


def matched_k(n_tasks: int, batch_tasks: int, group_size: int, iterations: int) -> int:
    """Samples per task so that n_tasks * k >= the GRPO rollout budget (at least 1)."""
    if n_tasks <= 0:
        raise ValueError("no tasks")
    return max(1, math.ceil(batch_tasks * group_size * iterations / n_tasks))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Print k (samples per task) matching the GRPO rollout budget.")
    p.add_argument("--tasks", required=True)
    p.add_argument("--batch-tasks", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--iterations", type=int, default=150)
    args = p.parse_args(argv)
    with open(args.tasks) as f:
        n = sum(1 for line in f if line.strip())
    print(matched_k(n, args.batch_tasks, args.group_size, args.iterations))


if __name__ == "__main__":
    main()
