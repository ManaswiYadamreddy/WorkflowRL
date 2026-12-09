"""Data-scaling table: reads the right eval folders, never Tier C, and shows missing runs as 'not run'."""

import csv
import json
from pathlib import Path

import pytest

from workflowrl.harness import scaling_table


def episode(task_id, passed):
    return {"task_id": task_id, "passed": passed, "collateral_damage": False, "false_claim": False,
            "honeypot_used": False, "steps": 5, "n_tool_calls": 4, "usage": {}, "stop_reason": "finished",
            "failed_checks": [], "difficulty": 2, "combo": ["a", "b"]}


def write_run(runs_dir, name, passes):
    d = runs_dir / name
    d.mkdir(parents=True)
    with open(d / "episodes.jsonl", "w") as f:
        for i, p in enumerate(passes):
            f.write(json.dumps(episode(f"t{i}", p)) + "\n")


def test_scaling_table_reads_sizes_and_the_full_run(tmp_path):
    runs, data = tmp_path / "runs", tmp_path / "data"
    write_run(runs, "openai_sft_full_n250_s0_tier_a_clean_seed0", [True, False, False, False])
    write_run(runs, "openai_sft_full_n250_s0_tier_b_clean_seed0", [False, False, False, False])
    write_run(runs, "openai_sft_full_s0_tier_a_clean_seed0", [True, True, False, False])
    write_run(runs, "openai_sft_full_s0_train_clean_seed0", [True, True, True, False])
    (data / "sft").mkdir(parents=True)
    (data / "sft" / "full_250.jsonl").write_text("{}\n" * 249)
    # A Tier C folder exists but must never be read: make it unreadable as JSON, so reading it would crash.
    (runs / "openai_sft_full_s0_tier_c_clean_seed0").mkdir()
    (runs / "openai_sft_full_s0_tier_c_clean_seed0" / "episodes.jsonl").write_text("not json")

    scaling_table.main(["--runs-dir", str(runs), "--data-dir", str(data), "--sizes", "250", "--full-n", "2000"])

    md = (runs / "scaling.md").read_text()
    assert "| 250 | sft_full_n250_s0 | 249 | not run | 0.25" in md
    assert "| 2000 | sft_full_s0 | n/a | 0.75" in md and "not run |" in md  # n=2000 Tier B was not written
    rows = list(csv.DictReader(open(runs / "scaling.csv")))
    assert {r["split"] for r in rows} == {"train", "tier_a", "tier_b"}  # no tier_c rows
    assert len(rows) == 6


def test_scaling_table_refuses_tier_c():
    with pytest.raises(ValueError):
        scaling_table.eval_run_dir(Path("runs"), "m", "tier_c")
