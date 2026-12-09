"""Small helpers shared by the training CLIs (no torch needed here).

Config files: every training CLI takes `--config some.json`. The JSON keys are argparse destination names
(e.g. {"lr": 1e-5, "group_size": 8}); they replace the built-in defaults, and flags given on the command
line win over both. The final values are always written to <out>/run_config.json, so every checkpoint
records exactly how it was made.
"""

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from workflowrl.tasks.heldout import is_held_out


def parse_args_with_config(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    parser.add_argument("--config", default=None, help="JSON file with default values (CLI flags override it)")
    first, _ = parser.parse_known_args(argv)
    if first.config:
        values = json.loads(Path(first.config).read_text())
        known = {a.dest for a in parser._actions}
        unknown = sorted(set(values) - known)
        if unknown:
            parser.error(f"unknown keys in {first.config}: {unknown}")
        parser.set_defaults(**values)
    return parser.parse_args(argv)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_config(out_dir: str | Path, args: argparse.Namespace, extra: dict | None = None) -> dict:
    config = {k: v for k, v in vars(args).items()}
    config.update(extra or {})
    config["git_commit"] = git_commit()
    config["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config["argv"] = sys.argv
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "run_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    return config


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str | Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def refuse_heldout_path(path: str | Path) -> None:
    """Training must never read Tier C files (hand-written held-out tasks) or anything under eval/."""
    p = Path(path)
    if "tier_c" in p.name or "tier_c" in str(p) or (p.parts and p.parts[0] == "eval") or "/eval/" in str(p.resolve()):
        sys.exit(f"Refusing to train on {path}: Tier C / eval files are held out and never used for training.")


def heldout_combo_rows(rows: list[dict]) -> list[str]:
    """task_ids of rows whose combination is a Tier B (held-out) combination: must be empty for training."""
    return [str(r.get("task_id")) for r in rows if r.get("combo") and is_held_out(frozenset(r["combo"]))]
