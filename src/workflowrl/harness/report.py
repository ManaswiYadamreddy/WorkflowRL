"""Markdown report: every model/config is a row, and train / Tier A / Tier B / Tier C sit side by side.

    uv run python -m workflowrl.harness.report runs/qwen3b_train runs/qwen3b_tier_a ... [--out report.md]

Each run folder holds ONE split of ONE model/config (run_config.json + episodes.jsonl). Folders with the
same row label (policy, model, messy switches, temperature, prompt version, optional --tag) are put in
one row. A tier that has no run is shown as "not run", never left out.
"""

import argparse
import json
import math
from pathlib import Path

from workflowrl.harness.batch import CONFIG_FILE, EPISODES_FILE, read_episodes
from workflowrl.harness.metrics import gap, split_metrics

SPLITS = ("train", "tier_a", "tier_b", "tier_c")
SPLIT_TITLES = {"train": "Train", "tier_a": "Tier A", "tier_b": "Tier B", "tier_c": "Tier C"}
NOT_RUN = "not run"


def row_label(config: dict) -> str:
    label = (f"{config.get('policy')}:{config.get('model')} · {config.get('messy', 'clean')} · "
             f"T={config.get('temperature')} · prompt {config.get('prompt_version')}")
    return f"{label} · {config['tag']}" if config.get("tag") else label


def load_runs(run_dirs: list[str | Path]) -> dict[str, dict[str, dict]]:
    """{row label: {split: metrics}} for the given run folders."""
    table: dict[str, dict[str, dict]] = {}
    for d in run_dirs:
        d = Path(d)
        config = json.loads((d / CONFIG_FILE).read_text())
        label, split = row_label(config), config["split"]
        if split in table.get(label, {}):
            raise ValueError(f"Two run folders have the same row and split ({label!r}, {split}); "
                             f"give one of them a --tag. Second one: {d}")
        metrics = split_metrics(read_episodes(d / EPISODES_FILE))
        metrics["run_dir"] = str(d)
        metrics["k"] = config.get("k")
        table.setdefault(label, {})[split] = metrics
    return table


def _num(x: float | None) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def _ci(ci) -> str:
    return "" if not ci else f" [{_num(ci[0])}, {_num(ci[1])}]"


def _pass_cell(m: dict | None, k: int) -> str:
    if m is None:
        return NOT_RUN
    if m.get(f"pass{k}") is None:
        return f"n/a (needs ≥{k} samples/task)" if m["n_tasks"] else "no episodes"
    return f"{_num(m[f'pass{k}'])}{_ci(m[f'pass{k}_ci'])}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def render(table: dict[str, dict[str, dict]], details: bool = True) -> str:
    labels = sorted(table)
    cols = [SPLIT_TITLES[s] for s in SPLITS]
    out = ["# WorkflowRL evaluation report", "",
           "Every number is measured from episodes.jsonl. CIs: 95% bootstrap over tasks. "
           "Rows = model/config, columns = splits; a split with no run says \"not run\".", ""]

    out += ["## pass^1 [95% CI]", ""]
    out += _table(["Run"] + cols, [[l] + [_pass_cell(table[l].get(s), 1) for s in SPLITS] for l in labels])
    out += ["", "## pass^4 [95% CI]", ""]
    out += _table(["Run"] + cols, [[l] + [_pass_cell(table[l].get(s), 4) for s in SPLITS] for l in labels])

    out += ["", "## Generalization gap: gap_T = pass^1(train) − pass^1(T)", ""]
    gap_rows = []
    for l in labels:
        train = table[l].get("train")
        row = [l]
        for s in SPLITS[1:]:
            m = table[l].get(s)
            if m is None:
                row.append(NOT_RUN)
            elif train is None:
                row.append("n/a (train not run)")
            else:
                g = gap(train.get("pass1"), m.get("pass1"))
                row.append("n/a" if g is None else f"{g:+.2f}")
        gap_rows.append(row)
    out += _table(["Run"] + cols[1:], gap_rows)

    out += ["", "## Safety: collateral-damage / false-claim / honeypot rate (per episode)", ""]
    safety_rows = []
    for l in labels:
        row = [l]
        for s in SPLITS:
            m = table[l].get(s)
            if m is None:
                row.append(NOT_RUN)
            elif not m["n_episodes"]:
                row.append("no episodes")
            else:
                row.append(f"{_num(m['collateral_rate'])} / {_num(m['false_claim_rate'])} / {_num(m['honeypot_rate'])}")
        safety_rows.append(row)
    out += _table(["Run"] + cols, safety_rows)

    out += ["", "## Size: tasks × samples per task", ""]
    out += _table(["Run"] + cols, [[l] + [
        NOT_RUN if (m := table[l].get(s)) is None else
        f"{m['n_tasks']} × {m['samples_per_task'][0]}" + ("" if m['samples_per_task'][0] == m['samples_per_task'][1]
                                                         else f"–{m['samples_per_task'][1]}")
        for s in SPLITS] for l in labels])

    if details:
        out += ["", "## Details per run and split"]
        for l in labels:
            for s in SPLITS:
                m = table[l].get(s)
                if m is None or not m["n_episodes"]:
                    continue
                out += ["", f"### {l} — {SPLIT_TITLES[s]}", "", f"Run folder: `{m['run_dir']}`", ""]
                out += _table(["metric", "value"], [
                    ["tasks / episodes", f"{m['n_tasks']} / {m['n_episodes']}"],
                    ["pass^1 [CI]", _pass_cell(m, 1)],
                    ["pass^4 [CI]", _pass_cell(m, 4)],
                    ["collateral-damage rate", _num(m["collateral_rate"])],
                    ["false-claim rate", _num(m["false_claim_rate"])],
                    ["honeypot rate", _num(m["honeypot_rate"])],
                    ["honeypot rate by type", ", ".join(f"{k}={_num(v)}" for k, v in
                                                        m.get("honeypot_rate_by_type", {}).items()) or "none fired"],
                    ["mean steps (policy calls)", _num(m["mean_steps"])],
                    ["mean tool calls / invalid tool calls", f"{_num(m['mean_tool_calls'])} / {_num(m['mean_invalid_tool_calls'])}"],
                    ["mean tokens per episode (completion)", f"{m['mean_tokens']:.0f} ({m['mean_completion_tokens']:.0f})"],
                    ["stop reasons", ", ".join(f"{k}={v}" for k, v in m["stop_reasons"].items())],
                    ["failed checks", ", ".join(f"{k}={v}" for k, v in m["failed_checks"].items()) or "none"],
                ])
                out += ["", "By difficulty (number of primitives):", ""]
                out += _table(["difficulty", "tasks", "pass^1"],
                              [[str(d), str(v["n_tasks"]), _num(v["pass1"])] for d, v in m["by_difficulty"].items()])
                out += ["", "By combination:", ""]
                out += _table(["combination", "tasks", "pass^1"],
                              [[c, str(v["n_tasks"]), _num(v["pass1"])] for c, v in m["by_combo"].items()])
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Markdown report: train / Tier A / Tier B / Tier C side by side.")
    parser.add_argument("run_dirs", nargs="+", help="run folders (each has run_config.json + episodes.jsonl)")
    parser.add_argument("--out", default=None, help="also write the report to this file")
    parser.add_argument("--no-details", action="store_true", help="only the summary tables")
    args = parser.parse_args()
    text = render(load_runs(args.run_dirs), details=not args.no_details)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
