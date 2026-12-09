"""Data-scaling table: how does the SFT model's pass^1 change with the number of training tasks?

    uv run python -m workflowrl.harness.scaling_table --runs-dir runs/fast2 --data-dir data/fast2 \\
        --sizes 250 500 1000 --full-n 2000

Where it fits: an extra result next to the diversity ablation. The full-diversity arm is trained on the first
N of its training tasks (N = 250, 500, 1000; the existing sft_full_s0 is the N = 2000 point) and evaluated on
the same Tier A / Tier B files as every other model. If pass^1 still rises steeply between 1000 and 2000,
more data would help; if it is flat, data count is not the bottleneck. This also gives context to the
research question (diversity vs count).

It reads the eval run folders written by scripts/scc_eval.sh (one per model and split):
    <runs-dir>/openai_<model>_<split>_clean_seed<seed>/episodes.jsonl
for the splits train, tier_a and tier_b only. It never builds a Tier C path, so it never opens Tier C runs
(their episodes contain the hand-written instructions). The scaling evals skip train and Tier C to save GPU
time, so those cells show "not run"; the table says so instead of leaving the columns out.

pass^1 and its 95% bootstrap CI come from harness.metrics.split_metrics (same numbers as the main report).
Writes <runs-dir>/scaling.md and <runs-dir>/scaling.csv.
"""

import argparse
import csv
from pathlib import Path

from workflowrl.harness.batch import EPISODES_FILE, read_episodes
from workflowrl.harness.metrics import split_metrics

SPLITS = ("train", "tier_a", "tier_b")  # Tier C is deliberately not here: never read
TITLES = {"train": "Train", "tier_a": "Tier A", "tier_b": "Tier B"}
NOT_RUN = "not run"


def model_name(n: int, full_n: int, seed: int = 0) -> str:
    """Adapter name of the scaling point with n tasks (the full-size point is the main SFT run)."""
    return f"sft_full_s{seed}" if n == full_n else f"sft_full_n{n}_s{seed}"


def eval_run_dir(runs_dir: Path, model: str, split: str, seed: int = 0) -> Path:
    if split not in SPLITS:
        raise ValueError(f"scaling_table only reads {SPLITS}, not {split!r}")
    return runs_dir / f"openai_{model}_{split}_clean_seed{seed}"


def sft_file(data_dir: Path, n: int, full_n: int) -> Path:
    return data_dir / "sft" / ("full.jsonl" if n == full_n else f"full_{n}.jsonl")


def count_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def collect(runs_dir: Path, data_dir: Path | None, sizes: list[int], full_n: int, seed: int = 0) -> list[dict]:
    """One row per (N, split): pass^1, its CI and the number of eval tasks (None when the run is missing)."""
    rows = []
    for n in sorted(set(sizes) | {full_n}):
        model = model_name(n, full_n, seed)
        n_conv = count_lines(sft_file(data_dir, n, full_n)) if data_dir else None
        for split in SPLITS:
            d = eval_run_dir(runs_dir, model, split, seed)
            row = {"n_train_tasks": n, "model": model, "sft_conversations": n_conv, "split": split,
                   "pass1": None, "ci_low": None, "ci_high": None, "n_eval_tasks": None, "run_dir": str(d)}
            if (d / EPISODES_FILE).exists():
                m = split_metrics(read_episodes(d / EPISODES_FILE), ks=(1,))
                row.update(n_eval_tasks=m["n_tasks"], pass1=m["pass1"])
                if m["pass1_ci"]:
                    row.update(ci_low=m["pass1_ci"][0], ci_high=m["pass1_ci"][1])
            rows.append(row)
    return rows


def _cell(row: dict) -> str:
    if row["pass1"] is None:
        return NOT_RUN
    ci = f" [{row['ci_low']:.2f}, {row['ci_high']:.2f}]" if row["ci_low"] is not None else ""
    return f"{row['pass1']:.2f}{ci} (n={row['n_eval_tasks']})"


def render_markdown(rows: list[dict]) -> str:
    by_n: dict[int, dict[str, dict]] = {}
    for r in rows:
        by_n.setdefault(r["n_train_tasks"], {})[r["split"]] = r
    lines = ["# Data-scaling curve: SFT, full-diversity arm, seed 0", "",
             "pass^1 with 95% bootstrap CI over tasks (n = eval tasks). Same Tier A / Tier B files for every row.",
             "Train and Tier C are not run for the smaller sizes (to save GPU time); Tier C is never read here, "
             "see report_all.md for it.", "",
             "| train tasks | model | SFT conversations | " + " | ".join(TITLES[s] for s in SPLITS) + " | Tier C |",
             "|" + "---|" * (len(SPLITS) + 4)]
    for n in sorted(by_n):
        cells = by_n[n]
        first = next(iter(cells.values()))
        conv = "n/a" if first["sft_conversations"] is None else str(first["sft_conversations"])
        lines.append(f"| {n} | {first['model']} | {conv} | " + " | ".join(_cell(cells[s]) for s in SPLITS)
                     + " | see report_all.md |")
    return "\n".join(lines) + "\n"


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="pass^1 (+95% CI) per tier vs number of SFT training tasks.")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--data-dir", default=None, help="to count SFT conversations per size (optional)")
    p.add_argument("--sizes", type=int, nargs="+", required=True, help="the smaller sizes, e.g. 250 500 1000")
    p.add_argument("--full-n", type=int, required=True, help="tasks of the main SFT run (its row is sft_full_s0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: <runs-dir>/scaling.md (+ .csv next to it)")
    args = p.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    rows = collect(runs_dir, Path(args.data_dir) if args.data_dir else None, args.sizes, args.full_n, args.seed)
    out = Path(args.out) if args.out else runs_dir / "scaling.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    md = render_markdown(rows)
    out.write_text(md)
    write_csv(rows, out.with_suffix(".csv"))
    print(md)
    print(f"Wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
