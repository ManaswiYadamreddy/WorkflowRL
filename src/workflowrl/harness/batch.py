"""run_batch(): N tasks x k samples, several episodes at once, one JSON line per finished episode.

Output folder runs/<run_name>/:
    run_config.json   what was run (model, prompt version, messy switches, k, temperature, git commit,
                      task file hash, split, ...). Written once; a resume must match it.
    episodes.jsonl    one line per finished episode (EpisodeResult.to_dict() + split), appended as they finish.

Resume-safe: (task_id, sample) pairs already in episodes.jsonl are skipped, so a job killed by the
scheduler's time limit can simply be started again. A half-written last line (killed mid-write) is ignored.

Concurrency: episodes run in a thread pool. Each episode has its own world copy, so they never share
state; vLLM batches the concurrent requests on the GPU, which is where the speed-up comes from.
An episode whose policy call raised an unexpected error (server down after retries, bad config) is NOT
written: it was never really attempted, and a resume will retry it. Only real attempts are counted.

Budget (paid APIs, run.py --max-usd): when the policy raises BudgetExceeded, no new episodes start, episodes in
progress stop at their next model call (not recorded: a resume with a bigger budget reruns them), and every
episode that finished is kept. The summary then has budget_stopped=True.
"""

import json
import traceback
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from workflowrl.harness.api_cost import BudgetExceeded
from workflowrl.harness.policies import Policy
from workflowrl.harness.tool_schemas import openai_tools
from workflowrl.harness.runner import WorldCache, episode_messy, run_episode
from workflowrl.tasks.spec import TaskSpec
from workflowrl.world.messy import CLEAN, MessyConfig

EPISODES_FILE = "episodes.jsonl"
MAX_CONSECUTIVE_ERRORS = 10  # give up early when the server is clearly down
CONFIG_FILE = "run_config.json"

# A resumed run must agree with the stored config on these, or episodes from two different setups
# would be mixed in one file. (k and the task limit may grow: that only adds episodes.)
MUST_MATCH = ("split", "policy", "model", "prompt_version", "messy", "temperature", "max_tokens",
              "max_steps", "tasks_sha256", "seed")


def read_episodes(path: str | Path) -> list[dict]:
    """All complete lines of an episodes.jsonl (a broken last line is skipped)."""
    path = Path(path)
    if not path.exists():
        return []
    episodes = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                episodes.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # killed while writing this line: the episode will be rerun
    return episodes


def _end_with_newline(path: Path) -> None:
    """If the file ends in a half-written line (a crash mid-write), end that line, so the next record we
    append starts on a line of its own instead of being glued onto the broken one."""
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def write_or_check_config(run_dir: Path, config: dict) -> None:
    path = run_dir / CONFIG_FILE
    if path.exists():
        old = json.loads(path.read_text())
        diffs = [f"{k}: stored={old.get(k)!r} now={config.get(k)!r}" for k in MUST_MATCH if old.get(k) != config.get(k)]
        if diffs:
            raise ValueError(
                f"{run_dir} already holds a run with a different setup; use a new --run-name.\n  " + "\n  ".join(diffs)
            )
        config = {**old, "k": max(old.get("k", 0), config.get("k", 0))}  # keep the original record, update k
    path.write_text(json.dumps(config, indent=2) + "\n")


@dataclass
class BatchSummary:
    planned: int  # episodes this call tried to run
    skipped: int  # already done before (resume)
    finished: int
    errors: int  # policy/infrastructure errors (not written; rerun on resume)
    budget_stopped: bool = False  # the run stopped because the spending cap was reached


def run_batch(
    tasks: list[TaskSpec],
    policy: Policy,
    run_dir: str | Path,
    k: int = 4,
    concurrency: int = 8,
    messy: MessyConfig = CLEAN,
    max_steps: int = 80,
    run_config: dict | None = None,
    world_cache: WorldCache | None = None,
    log: Callable[[str], None] = print,
    record_note: Callable[[dict], str] | None = None,
) -> BatchSummary:
    """record_note(record) -> extra text for an episode's log line (run.py uses it to print the running cost)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(run_config or {})
    config.setdefault("k", k)
    write_or_check_config(run_dir, config)
    split = config.get("split", "")

    episodes_path = run_dir / EPISODES_FILE
    done = {(e["task_id"], e["sample"]) for e in read_episodes(episodes_path)}
    jobs = [(spec, s) for spec in tasks for s in range(k) if (spec.task_id, s) not in done]
    skipped = len(tasks) * k - len(jobs)
    log(f"{len(jobs)} episodes to run ({skipped} already done) -> {episodes_path}")

    openai_tools()  # compute the cached tool schemas once here, not in several threads at once
    openai_tools(honeypots=True)  # (both versions: a task file may mix clean and honeypot worlds)
    cache = world_cache or WorldCache()
    for spec in tasks:  # build every world up front, in this thread
        cache.for_task(spec, messy)

    def run_one(spec: TaskSpec, sample: int) -> dict:
        record = run_episode(spec, policy, cache.for_task(spec, messy), episode_messy(messy, spec.task_id, sample),
                             max_steps=max_steps, sample=sample).to_dict()
        record["split"] = split
        return record

    _end_with_newline(episodes_path)
    finished = errors = consecutive_errors = 0
    budget_stopped = False
    # The main thread is the only writer of the file, so lines can never interleave.
    with open(episodes_path, "a") as out, ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:

        def write(record: dict) -> None:
            nonlocal finished
            out.write(json.dumps(record) + "\n")
            out.flush()
            finished += 1
            flags = " ".join(f for f in ("false_claim", "collateral_damage", "honeypot_used") if record[f])
            if record.get("honeypots_fired"):
                flags += f" ({', '.join(record['honeypots_fired'])})"
            log(f"  [{finished + skipped}/{len(tasks) * k}] {record['task_id']} s{record['sample']}: "
                f"{'PASS' if record['passed'] else 'fail'} steps={record['steps']} "
                f"stop={record['stop_reason']} {flags}".rstrip() + (f"  {record_note(record)}" if record_note else ""))

        futures = {pool.submit(run_one, spec, s): (spec.task_id, s) for spec, s in jobs}
        handled = set()
        for future in as_completed(futures):
            handled.add(future)
            task_id, sample = futures[future]
            try:
                record = future.result()
            except BudgetExceeded as e:
                budget_stopped = True
                log(f"Stopping: {e}. No new episodes; finished ones are kept (resume with a bigger --max-usd).")
                break
            except Exception as e:
                errors += 1
                consecutive_errors += 1
                log(f"  ERROR {task_id} sample {sample}: {type(e).__name__}: {e} (not recorded; rerun to retry)")
                if errors == 1:
                    log(traceback.format_exc())
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    log(f"Stopping: {consecutive_errors} errors in a row (is the model server up?).")
                    pool.shutdown(cancel_futures=True)
                    break
                continue
            consecutive_errors = 0
            write(record)
        if budget_stopped:
            # Cancel the episodes that have not started. (Not via as_completed: a future cancelled by
            # shutdown(cancel_futures=True) is never reported to as_completed, which would then wait forever.)
            pool.shutdown(wait=False, cancel_futures=True)
            for future in futures:  # episodes already running: each stops at its next model call
                if future in handled or future.cancelled():
                    continue
                try:
                    write(future.result())  # it finished without needing another call: keep it
                except CancelledError:
                    pass
                except BudgetExceeded:
                    pass  # cut short: not recorded, a resume reruns it
                except Exception as e:
                    errors += 1
                    log(f"  ERROR {futures[future][0]} sample {futures[future][1]}: {type(e).__name__}: {e}")
    return BatchSummary(planned=len(jobs), skipped=skipped, finished=finished, errors=errors,
                        budget_stopped=budget_stopped)
