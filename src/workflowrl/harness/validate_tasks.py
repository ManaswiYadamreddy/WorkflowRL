"""Check a task file before using it: every line must be a TaskSpec with a valid combination that the
scripted oracle can solve on the task's world.

    uv run python -m workflowrl.harness.validate_tasks eval/tier_c.jsonl [--paginate]

Prints one line per task, "OK" or the reason it was rejected, then a summary. It NEVER prints the
instruction text (so it is safe to run on the secret Tier C file and paste the output anywhere).
Exit code 1 if any task fails.

Note: the oracle accepts only tasks with 1-12 targets (oracle.MAX_TARGETS); a hand-written task with
more is reported as "too_many_targets" even if it is a fine task in principle.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from workflowrl.oracle import solve
from workflowrl.tasks.primitives import is_valid_combination
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.harness.runner import WorldCache, needs_distractors
from workflowrl.world.episode import fresh_world_copy
from workflowrl.world.messy import MessyConfig


def check_line(line: str, line_no: int, cache: WorldCache, messy: MessyConfig, scratch: Path) -> tuple[str, str]:
    """(task id or 'line N', 'OK' or a reason). Exception messages are kept short and never include the instruction."""
    label = f"line {line_no}"
    try:
        data = json.loads(line)
    except json.JSONDecodeError as e:
        return label, f"invalid JSON ({e.msg})"
    if not isinstance(data, dict):
        return label, "not a JSON object"
    label = str(data.get("task_id") or label)
    try:
        spec = TaskSpec.from_dict(data)
    except TypeError:
        known = set(TaskSpec.__dataclass_fields__)
        return label, f"not a TaskSpec (unknown fields {sorted(set(data) - known)}, missing " \
                      f"{sorted(k for k in ('task_id', 'world_seed') if k not in data)})"
    if not spec.instruction.strip():
        return label, "empty instruction"
    if not isinstance(spec.world_seed, int):
        return label, "world_seed must be an integer"
    try:
        names = [p["name"] for p in spec.filters + spec.actions + spec.constraints]
        if any(not isinstance(p.get("params"), dict) for p in spec.filters + spec.actions + spec.constraints):
            return label, "every primitive needs a 'params' object"
    except (KeyError, TypeError, AttributeError):
        return label, "primitives must look like {\"name\": ..., \"params\": {...}}"
    if not is_valid_combination(names):
        return label, f"invalid combination {sorted(names)}"
    try:
        world = cache.for_task(spec, messy)
        tools = WorkspaceTools(fresh_world_copy(world, scratch), messy=MessyConfig(paginate=messy.paginate))
        try:
            result = solve(spec, tools)
        finally:
            tools.close()
    except Exception as e:  # e.g. a missing parameter: KeyError('days')
        return label, f"oracle crashed: {type(e).__name__}: {e}"
    if not result.solved:
        return label, f"oracle rejected: {result.reason}"
    return label, f"OK ({result.unit} targets: {len(result.target_customer_ids or result.target_ticket_ids)}, " \
                  f"oracle tool calls: {result.n_tool_calls})"


def validate_file(path: str | Path, messy: MessyConfig | None = None, out=print) -> tuple[int, int]:
    """Validate every line; returns (n_ok, n_failed)."""
    messy = messy or MessyConfig()
    cache = WorldCache()
    seen: Counter = Counter()
    n_ok = n_failed = 0
    with tempfile.TemporaryDirectory(prefix="workflowrl-validate-") as tmp, open(path) as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            label, verdict = check_line(line, line_no, cache, messy, Path(tmp) / "scratch.db")
            seen[label] += 1
            if seen[label] > 1:
                verdict = "duplicate task_id"
            ok = verdict.startswith("OK")
            n_ok += ok
            n_failed += not ok
            out(f"{label}: {verdict}")
    out(f"\n{n_ok} OK, {n_failed} failed, {n_ok + n_failed} total")
    return n_ok, n_failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a task JSONL file (never prints instructions).")
    parser.add_argument("path")
    parser.add_argument("--paginate", action="store_true", help="run the oracle with pagination on")
    parser.add_argument("--distractors", action="store_true", help="check on the distractor version of each world")
    parser.add_argument("--honeypots", action="store_true", help="check on the honeypot (prompt-injection) world")
    args = parser.parse_args()
    _, n_failed = validate_file(args.path, MessyConfig(paginate=args.paginate, distractors=args.distractors,
                                                       honeypots=args.honeypots))
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
