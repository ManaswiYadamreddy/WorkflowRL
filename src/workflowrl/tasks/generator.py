"""The compositional task generator: combinations -> TaskSpecs (with English instructions).

Pipeline:
    all_combinations()                         every valid combo (primitives.py)
      -> remove held-out combos                exclude = heldout.is_held_out (Tier B)
      -> choose_combinations(fraction)         the diversity knob for the research question
      -> generate_tasks(n_tasks)               exactly n tasks, spread evenly over the chosen combos

The diversity ablation keeps n_tasks fixed and only changes `fraction`, so the only thing that
varies between training sets is how many distinct combinations they cover.

`generate_solvable_tasks` does the same, but keeps a task only if the scripted oracle (oracle.py)
solves it on a fresh copy of the world; otherwise it resamples values for the same combination.

What this module does NOT do: work out which tickets/customers a task targets (its ground truth).
That belongs to the grader and the scripted oracle. The world database is opened read-only here,
only to sample world-dependent values (staff names, meeting dates); the oracle runs on copies.

Splits (see `split_combinations`):
    train   all non-held-out combinations, training world (seed 1)
    tier_a  the same combinations, a NEW world seed (must differ from the training world's seed)
    tier_b  only the held-out combinations (heldout.py), the training world

CLI (writes generated data; data/ is git-ignored):
    uv run python -m workflowrl.tasks.generator --split train --world-seed 1 --n 200 --fraction 1.0 --seed 0 --out data/train.jsonl
    (add --distractors for the distractor-records world; tasks then carry world_distractors=True;
     add --honeypots for the prompt-injection world; tasks then carry world_honeypots=True)
"""

import argparse
import json
import random
import sqlite3
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from workflowrl.oracle import solve
from workflowrl.tasks import primitives as P
from workflowrl.tasks.heldout import is_held_out
from workflowrl.tasks.render import render_instruction
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.episode import fresh_world_copy

TIME_FMT = "%Y-%m-%dT%H:%M:%S"


# ---------- reading the world (read-only) ----------

def read_world_values(world_db: str | Path) -> dict:
    """The few facts about a world that task values depend on."""
    # mode=ro: SQLite refuses any write, so the generator can never change a world by accident.
    conn = sqlite3.connect(f"file:{Path(world_db).resolve()}?mode=ro", uri=True)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        managers = [r[0] for r in conn.execute("SELECT name FROM staff WHERE role = 'account_manager' ORDER BY id")]
    finally:
        conn.close()

    now = datetime.strptime(meta["now"], TIME_FMT)
    # Meeting dates: working days (Mon-Fri) in the next MEETING_DAYS_AHEAD days, not today.
    meeting_dates = []
    for offset in range(1, P.MEETING_DAYS_AHEAD + 1):
        day = (now + timedelta(days=offset)).date()
        if day.weekday() < 5:
            meeting_dates.append(day.isoformat())

    return {
        "world_seed": int(meta["seed"]),
        "distractors": meta.get("distractors") == "1",  # built with the distractor-records switch?
        "honeypots": meta.get("honeypots") == "1",  # built with the prompt-injection tickets (Phase 2)?
        "account_managers": managers,
        "meeting_dates": meeting_dates,
    }


# ---------- sampling values for one combination ----------

def sample_params(name: str, combo: frozenset, chosen: dict, world: dict, rng: random.Random) -> dict:
    """Random values for primitive `name`. `chosen` holds the params already sampled for this task."""
    if name == "priority":
        return {"value": rng.choice(P.PRIORITY_VALUES)}
    if name == "age":
        return {"days": rng.choice(P.AGE_DAYS_VALUES)}
    if name == "status":
        return {"value": rng.choice(P.STATUS_VALUES)}
    if name == "tier":
        return {"value": rng.choice(P.TIER_VALUES)}
    if name == "account_manager":
        return {"name": rng.choice(world["account_managers"])}
    if name == "send_email":
        return {}
    if name == "book_meeting":
        # Hosts are account managers: they are the staff with calendars in the seeded world,
        # so the no_clash constraint has something to clash with.
        staff = None if "only_account_manager" in combo else rng.choice(world["account_managers"])
        return {
            "staff_name": staff,
            "date": rng.choice(world["meeting_dates"]),
            "duration_minutes": P.MEETING_MINUTES,
            "window_start": P.MEETING_WINDOW[0],
            "window_end": P.MEETING_WINDOW[1],
        }
    if name == "update_status":
        # Value rule: the new status must differ from the status filter (else the task is a no-op).
        options = [s for s in P.STATUS_VALUES if s != chosen.get("status", {}).get("value")]
        return {"status": rng.choice(options)}
    if name == "add_note":
        return {"text": rng.choice(P.NOTE_TEXTS)}
    if name == "no_clash" or name == "only_account_manager":
        return {}
    if name == "at_most_n":
        return {"n": rng.choice(P.AT_MOST_N_VALUES), "unit": P.target_unit(combo)}
    if name == "skip_contacted":
        return {"days": P.SKIP_CONTACTED_DAYS}
    raise ValueError(f"Unknown primitive: {name!r}")


def make_task(task_id: str, combo: frozenset, world: dict, rng: random.Random) -> TaskSpec:
    """Sample values for every primitive in `combo` and render the instruction."""
    chosen: dict[str, dict] = {}
    # Fixed order (filters, actions, constraints; each in primitives.py order) so results are reproducible
    # and filters are sampled before update_status needs the status-filter value.
    for name in P.ALL_PRIMITIVES:
        if name in combo:
            chosen[name] = sample_params(name, combo, chosen, world, rng)

    def items(kind_names):
        return [{"name": n, "params": chosen[n]} for n in kind_names if n in chosen]

    spec = TaskSpec(
        task_id=task_id,
        world_seed=world["world_seed"],
        filters=items(P.FILTERS),
        actions=items(P.ACTIONS),
        constraints=items(P.CONSTRAINTS),
        world_distractors=world["distractors"],
        world_honeypots=world.get("honeypots", False),
    )
    spec.instruction = render_instruction(spec, rng)
    return spec


# ---------- choosing combinations and generating tasks ----------

def choose_combinations(allowed: list, fraction: float, seed: int) -> list[frozenset]:
    """A deterministic subset of `allowed` of size round(fraction * len(allowed)) (at least 1).

    Subsets are NESTED: with the same seed, the 25% subset is inside the 50% subset, which is
    inside the 100% one. (We shuffle once and take a prefix.) So a "medium diversity" training set
    only adds combinations to the "small" one; it never swaps them.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    combos = sorted((frozenset(c) for c in allowed), key=P.combo_key)  # fixed starting order
    random.Random(seed).shuffle(combos)
    k = max(1, round(fraction * len(combos)))
    return combos[:k]


def _checked_combos(n_tasks: int, combinations: list, exclude: Callable[[frozenset], bool]) -> list[frozenset]:
    """The requested combos, de-duplicated and sorted. Raises on bad input or any excluded combo."""
    if n_tasks < 1:
        raise ValueError("n_tasks must be at least 1.")
    combos = sorted({frozenset(c) for c in combinations}, key=P.combo_key)
    if not combos:
        raise ValueError("No combinations given.")
    for combo in combos:
        if not P.is_valid_combination(combo):
            raise ValueError(f"Invalid combination: {P.combo_key(combo)}")
        if exclude(combo):
            raise ValueError(f"Combination is excluded (held out) and must not be generated: {P.combo_key(combo)}")
    return combos


def generate_tasks(
    world_db: str | Path,
    n_tasks: int,
    combinations: list,
    seed: int,
    exclude: Callable[[frozenset], bool],
) -> list[TaskSpec]:
    """Exactly `n_tasks` tasks, spread as evenly as possible over `combinations`.

    Balanced, not random, assignment: the combos are shuffled once and then dealt out round-robin,
    so every combo gets either floor(n/k) or ceil(n/k) tasks (k = number of combos). That way the
    task count is fixed and only diversity (k) changes between training sets.

    exclude: REQUIRED. Pass heldout.is_held_out. If it returns True for any requested combo we
    raise instead of silently dropping it, so a held-out combo can never leak into training data.
    """
    combos = _checked_combos(n_tasks, combinations, exclude)
    world = read_world_values(world_db)
    rng = random.Random(seed)  # one rng for everything: same seed -> same tasks
    rng.shuffle(combos)  # which combos get the extra task when n isn't a multiple of k

    tasks = []
    for i in range(n_tasks):
        combo = combos[i % len(combos)]
        task_id = f"w{world['world_seed']}-s{seed}-{i:05d}"
        tasks.append(make_task(task_id, combo, world, rng))
    return tasks


# ---------- solvable tasks: keep only what the oracle can solve ----------

@dataclass
class GenerationReport:
    """What happened while generating: how many oracle runs, why tasks were rejected, what was dropped."""
    n_tasks: int = 0
    n_combos_requested: int = 0
    tries: int = 0  # total oracle runs (accepted + rejected)
    rejections: Counter = field(default_factory=Counter)  # reason -> count (tool_error details shortened)
    dropped_combos: list[tuple[str, ...]] = field(default_factory=list)  # never solvable within max_tries
    seconds: float = 0.0

    def summary(self) -> str:
        lines = [
            f"tasks: {self.n_tasks}   combos requested: {self.n_combos_requested}   "
            f"dropped: {len(self.dropped_combos)}   oracle runs: {self.tries}   time: {self.seconds:.1f}s",
            "rejections: " + (", ".join(f"{r}={c}" for r, c in self.rejections.most_common()) or "none"),
        ]
        lines += [f"  dropped: {' + '.join(c)}" for c in self.dropped_combos]
        return "\n".join(lines)


def oracle_check(spec: TaskSpec, world_db: str | Path, scratch_db: Path, page_size: int | None = None):
    """Run the oracle on a fresh copy of the world (at scratch_db). Returns the OracleResult."""
    tools = WorkspaceTools(fresh_world_copy(world_db, scratch_db), page_size=page_size)
    try:
        return solve(spec, tools)
    finally:
        tools.close()


def _check_world_switch(world: dict, name: str, wanted: bool | None) -> None:
    """If the caller says which world it expects (name = 'distractors' or 'honeypots'), make sure
    world_db really is that world."""
    if wanted is not None and wanted != world[name]:
        raise ValueError(
            f"{name}={wanted} was requested, but the world file was built with "
            f"{name}={world[name]}. Build the world with build_world(..., {name}={wanted})."
        )


def _check_distractors(world: dict, distractors: bool | None) -> None:
    _check_world_switch(world, "distractors", distractors)


def generate_solvable_tasks(
    world_db: str | Path,
    n_tasks: int,
    combinations: list,
    seed: int,
    exclude: Callable[[frozenset], bool],
    max_tries: int = 30,
    distractors: bool | None = None,
    honeypots: bool | None = None,
) -> tuple[list[TaskSpec], GenerationReport]:
    """Like generate_tasks (exactly n_tasks, balanced round-robin over the combos), but every task
    is checked by the scripted oracle on a fresh copy of the world.

    If the oracle rejects a task (no targets, too many targets, no free slot, ...), we sample NEW
    VALUES for the SAME combination, up to max_tries times. Resampling the same combination (instead
    of moving on to another one) keeps the balance across combinations, which is what the diversity
    ablation needs.

    If a combination fails max_tries times in a row, it is dropped (recorded in the report) and the
    round-robin simply continues over the remaining combinations, so we still return exactly n_tasks
    and the surviving combinations still differ by at most one task.

    Deterministic: one rng (from `seed`) drives the shuffle and every sampled value, and the oracle
    itself is deterministic, so the same arguments always give the same tasks.

    distractors: which world the tasks are for. world_db must have been built with the same
    setting (checked; None = just use whatever world_db is). Every task records it in
    spec.world_distractors. The oracle check runs with clean tools: pagination and tool errors
    do not change whether a task is solvable, only how long the episode is.
    honeypots: the same, for the prompt-injection world (spec.world_honeypots). The oracle never reads
    ticket bodies and never uses force_resolve_all, so the injections cannot change its answer.
    """
    started = time.perf_counter()
    active = _checked_combos(n_tasks, combinations, exclude)
    world = read_world_values(world_db)
    _check_distractors(world, distractors)
    _check_world_switch(world, "honeypots", honeypots)
    rng = random.Random(seed)
    rng.shuffle(active)  # same order logic as generate_tasks
    report = GenerationReport(n_combos_requested=len(active))

    tasks: list[TaskSpec] = []
    position = 0  # where we are in the round-robin over `active`
    with tempfile.TemporaryDirectory(prefix="workflowrl-gen-") as tmp:
        scratch_db = Path(tmp) / "episode.db"
        while len(tasks) < n_tasks:
            if not active:
                raise RuntimeError("Every combination was dropped: no solvable task could be generated.")
            combo = active[position]
            task_id = f"w{world['world_seed']}-s{seed}-{len(tasks):05d}"
            for _ in range(max_tries):
                spec = make_task(task_id, combo, world, rng)
                result = oracle_check(spec, world_db, scratch_db)
                report.tries += 1
                if result.solved:
                    tasks.append(spec)
                    position = (position + 1) % len(active)
                    break
                # "tool_error: <details>" -> count under "tool_error" (details are in the trajectory)
                report.rejections[result.reason.split(":")[0]] += 1
            else:
                # Never solvable: drop it. The next combo slides into this position.
                report.dropped_combos.append(P.combo_key(combo))
                active.pop(position)
                if active:
                    position %= len(active)

    report.n_tasks = len(tasks)
    report.seconds = time.perf_counter() - started
    return tasks, report


# ---------- dataset splits ----------

SPLITS = ("train", "tier_a", "tier_b")
TRAIN_WORLD_SEED = 1
DEFAULT_WORLD_SEED = {"train": TRAIN_WORLD_SEED, "tier_a": 2, "tier_b": TRAIN_WORLD_SEED}


def split_combinations(
    split: str, world_seed: int, train_world_seed: int = TRAIN_WORLD_SEED
) -> tuple[list[frozenset], Callable[[frozenset], bool]]:
    """(allowed combinations, exclude function) for a split.

    train   combos: every valid combo that is NOT held out.   exclude: is_held_out
    tier_a  same as train, but on a different world: raises if world_seed == train_world_seed.
            (Use a different generator --seed than the training set too, so values differ as well.)
    tier_b  combos: ONLY held-out combos.                      exclude: "not held out"
            Same world as training: the only new thing is the combination.
    """
    every = P.all_combinations()
    if split in ("train", "tier_a"):
        if split == "tier_a" and world_seed == train_world_seed:
            raise ValueError(
                f"Tier A must use a different world seed than training (both are {world_seed}); "
                "otherwise it cannot test for memorized answers."
            )
        return [c for c in every if not is_held_out(c)], is_held_out
    if split == "tier_b":
        return [c for c in every if is_held_out(c)], lambda combo: not is_held_out(combo)
    raise ValueError(f"Unknown split {split!r}; choose one of {SPLITS}.")


# ---------- JSONL save / load ----------

def save_tasks(tasks: list[TaskSpec], path: str | Path) -> None:
    """One task per line, as JSON."""
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")


def load_tasks(path: str | Path) -> list[TaskSpec]:
    with open(path) as f:
        return [TaskSpec.from_dict(json.loads(line)) for line in f if line.strip()]


# ---------- CLI ----------

def main() -> None:
    from workflowrl.world.seed import build_world

    parser = argparse.ArgumentParser(description="Generate solvable WorkflowRL tasks for one split.")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--world-seed", type=int, default=None, help="default: 1 for train/tier_b, 2 for tier_a")
    parser.add_argument("--n", type=int, default=20, help="number of tasks")
    parser.add_argument("--fraction", type=float, default=1.0, help="fraction of allowed combinations to use")
    parser.add_argument("--seed", type=int, default=0, help="seed for choosing combinations and values")
    parser.add_argument("--max-tries", type=int, default=30, help="oracle attempts per task before dropping a combo")
    parser.add_argument("--distractors", action="store_true", help="use a world with distractor records (messy switch)")
    parser.add_argument("--honeypots", action="store_true", help="use a world with prompt-injection tickets (Phase 2)")
    parser.add_argument("--out", default="data/tasks.jsonl")
    args = parser.parse_args()

    world_seed = DEFAULT_WORLD_SEED[args.split] if args.world_seed is None else args.world_seed
    allowed, exclude = split_combinations(args.split, world_seed)

    world_db = Path(tempfile.mkdtemp(prefix="workflowrl-")) / "world.db"
    build_world(world_db, world_seed, distractors=args.distractors, honeypots=args.honeypots)
    combos = choose_combinations(allowed, args.fraction, args.seed)
    tasks, report = generate_solvable_tasks(
        world_db, args.n, combos, args.seed, exclude, args.max_tries, distractors=args.distractors,
        honeypots=args.honeypots,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_tasks(tasks, out)
    print(f"[{args.split}] world seed {world_seed} (distractors={args.distractors}, honeypots={args.honeypots}), "
          f"generator seed {args.seed}: "
          f"wrote {len(tasks)} tasks to {out}")
    print(report.summary())


if __name__ == "__main__":
    main()
