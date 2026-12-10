"""Summarize tau2-bench retail runs: $RUNS_DIR/tau2/summary.md + summary.csv.

    python -m workflowrl.transfer.tau2_summary runs/fast2/tau2            # every results.json under that folder
    python -m workflowrl.transfer.tau2_summary runs/fast2/tau2 --ks 1 4   # also pass^4 (needs >= 4 trials per task)

Expected layout (scripts/jobs/tau2.sh writes it):  <root>/<user-sim tag>/<model>/results.json  (+ run_meta.json).

What tau2 writes (verified on tau2-bench v1.0.1 and v2.0.0, text runs): ONE results.json per run with keys
"info" (run settings: info.agent_info.llm, info.user_info.llm, info.num_trials, ...), "tasks" (the task
definitions) and "simulations" (one entry per conversation: task_id, trial, termination_reason,
reward_info.reward, reward_info.reward_breakdown, messages, agent_cost, user_cost, duration).

Scoring, the same way tau2 does it (tau2/metrics/agent_metrics.py):
  - a conversation passes if reward == 1 (tau2's reward is DB-match x NL-assertions on retail, 0 or 1);
  - conversations that ended in "infrastructure_error" are left out. CAREFUL: tau2 (v1.0.1) turns ANY exception
    into an infrastructure error after 3 retries, including the agent's own server refusing a too-long prompt.
    So a model that overflows its context gets the task DROPPED, not failed. The "infra err" column shows how many;
    --infra-as-fail counts them as failures instead (a sensitivity check: report both if they differ);
  - pass^k per task = C(c, k) / C(n, k), averaged over tasks (identical to workflowrl.harness.metrics.pass_hat_k).
The 95% CI is a bootstrap over TASKS (workflowrl.harness.metrics.bootstrap_ci), like every other table here.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from workflowrl.harness.metrics import bootstrap_ci, mean, per_task_pass_k, task_counts

INFRA_ERROR = "infrastructure_error"
# What the PUBLIC leaderboard used, per tau2 major version (from tau2's config.py / docs, verified Dec 9 2026):
# 1.x leaderboard: user simulator and NL judge default to gpt-4.1-2025-04-14 (4 trials per task).
# 2.0 text-v1:     user simulator openai/gpt-5.5 (reasoning low), NL judge gpt-5.4-mini-2026-03-17.
LEADERBOARD = {
    "1": {"user": "gpt-4.1-2025-04-14", "judge": "gpt-4.1-2025-04-14"},
    "2": {"user": "openai/gpt-5.5", "judge": "gpt-5.4-mini-2026-03-17"},
}
CSV_FIELDS = ["user_sim", "model", "agent_llm", "user_llm", "nl_judge", "tau2_version", "n_tasks", "n_sims",
              "trials", "infra_errors", "pass1", "pass1_lo", "pass1_hi", "passk_k", "passk", "passk_lo", "passk_hi",
              "avg_turns", "avg_tool_calls", "db_match_rate", "nl_fail_rate", "max_steps_rate",
              "tool_call_slip_rate", "user_cost_usd", "results"]


def load_results(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def is_success(reward) -> bool:
    """tau2's rule: reward within 1e-6 of 1.0."""
    return reward is not None and abs(float(reward) - 1.0) <= 1e-6


def episode_from_simulation(sim: dict) -> dict:
    """One tau2 conversation -> the fields we need (episode dicts work with workflowrl.harness.metrics)."""
    reward_info = sim.get("reward_info") or {}
    breakdown = reward_info.get("reward_breakdown") or {}
    messages = sim.get("messages") or []
    agent_msgs = [m for m in messages if m.get("role") == "assistant"]
    return {
        "task_id": str(sim["task_id"]),
        "trial": sim.get("trial"),
        "passed": is_success(reward_info.get("reward")),
        "termination": sim.get("termination_reason"),
        # turns = chat messages between agent and customer (tool results are not turns)
        "turns": sum(1 for m in messages if m.get("role") in ("assistant", "user")),
        "tool_calls": sum(len(m.get("tool_calls") or []) for m in agent_msgs),
        "db_match": breakdown.get("DB"),
        "nl": breakdown.get("NL_ASSERTION"),
        # the agent wrote a tool call as TEXT (the hermes parser did not catch it; our harness would repair it)
        "tool_call_slip": any("<tool_call>" in (m.get("content") or "") for m in agent_msgs),
        "user_cost": sim.get("user_cost"),
    }


def _rate(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def summarize_run(path: Path, ks=(1,), meta: dict | None = None, infra_as_fail: bool = False) -> dict:
    """One results.json -> one summary row. infra_as_fail: score infrastructure errors as failures, not drop them."""
    results = load_results(path)
    info = results.get("info") or {}
    episodes = [episode_from_simulation(s) for s in results.get("simulations") or []]
    scored = episodes if infra_as_fail else [e for e in episodes if e["termination"] != INFRA_ERROR]
    counts = task_counts(scored)
    meta = meta or {}
    row = {
        "model": path.parent.name,
        "user_sim": path.parent.parent.name,
        "agent_llm": (info.get("agent_info") or {}).get("llm"),
        "user_llm": (info.get("user_info") or {}).get("llm"),
        "nl_judge": meta.get("nl_judge_llm", "unknown (no run_meta.json)"),
        "tau2_version": meta.get("tau2_version", "unknown"),
        "trials": info.get("num_trials"),
        "n_tasks": len(counts),
        "n_sims": len(scored),
        "infra_errors": sum(e["termination"] == INFRA_ERROR for e in episodes),
        "results": str(path),
    }
    values = per_task_pass_k(counts, 1)
    row["pass1"] = mean(values) if values else None
    row["pass1_lo"], row["pass1_hi"] = bootstrap_ci(values) if values else (None, None)
    k = max(ks)
    row["passk_k"] = k if k > 1 else None
    row["passk"] = row["passk_lo"] = row["passk_hi"] = None
    if k > 1:
        values_k = per_task_pass_k(counts, k)   # None if some task has fewer than k scored trials
        if values_k:
            row["passk"] = mean(values_k)
            row["passk_lo"], row["passk_hi"] = bootstrap_ci(values_k)
    row["avg_turns"] = _rate(e["turns"] for e in scored)
    row["avg_tool_calls"] = _rate(e["tool_calls"] for e in scored)
    row["db_match_rate"] = _rate(e["db_match"] for e in scored)
    row["nl_fail_rate"] = _rate(None if e["nl"] is None else float(e["nl"] < 1) for e in scored)
    row["max_steps_rate"] = _rate(float(e["termination"] == "max_steps") for e in scored)
    row["tool_call_slip_rate"] = _rate(float(e["tool_call_slip"]) for e in scored)
    costs = [e["user_cost"] for e in episodes if e["user_cost"] is not None]
    row["user_cost_usd"] = sum(costs) if costs else None
    row["terminations"] = dict(Counter(e["termination"] for e in episodes).most_common())
    return row


def find_runs(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("**/results.json") if p.is_file())


def load_meta(results_path: Path) -> dict:
    meta_path = results_path.parent / "run_meta.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def comparability_note(rows: list[dict]) -> str:
    """The header line: which user simulator / judge we used, and whether that matches the public leaderboard."""
    users = sorted({str(r["user_llm"]) for r in rows})
    judges = sorted({str(r["nl_judge"]) for r in rows})
    versions = sorted({str(r["tau2_version"]) for r in rows})
    matches = []
    for r in rows:
        board = LEADERBOARD.get(str(r["tau2_version"]).split(".")[0])
        matches.append(bool(board) and str(r["user_llm"]).split("/")[-1] == board["user"].split("/")[-1]
                       and str(r["nl_judge"]).split("/")[-1] == board["judge"].split("/")[-1])
    line = (f"**User simulator:** {', '.join(users)} · **NL-assertion judge:** {', '.join(judges)} · "
            f"**tau2-bench:** {', '.join(versions)}")
    if all(matches):
        return line + ("\n\nUser simulator and judge match the leaderboard defaults for this tau2 version. Check the "
                       "task set and number of trials too before comparing with the leaderboard.")
    return line + ("\n\n**These scores are NOT comparable to the public tau2-bench leaderboard**: the leaderboard uses "
                   "a different user simulator and NL-assertion judge (1.x: gpt-4.1-2025-04-14 for both; 2.0 text-v1: "
                   "gpt-5.5 user, gpt-5.4-mini judge). Compare models only WITHIN this table (same simulator, judge, "
                   "tasks).")


def _fmt(x, digits=3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _ci(row, key) -> str:
    if row.get(key) is None:
        return "—"
    return f"{row[key]:.3f} [{row[key + '_lo']:.3f}, {row[key + '_hi']:.3f}]"


def render_markdown(rows: list[dict]) -> str:
    k = max([r["passk_k"] or 1 for r in rows] or [1])
    lines = ["# tau2-bench retail: transfer test", "", comparability_note(rows), "",
             "pass^1 = share of conversations with reward 1, averaged per task. 95% CI = bootstrap over tasks. "
             "Infrastructure errors (API failures) are excluded, as in tau2.",
             "*infra err* > 0? Check the run's tau2.log: tau2 also files a too-long agent prompt under infrastructure "
             "errors; rerun the summary with --infra-as-fail to count them as failures.", ""]
    head = ["user sim", "model", "tasks", "trials", "pass^1 [95% CI]"]
    if k > 1:
        head.append(f"pass^{k} [95% CI]")
    head += ["avg turns", "avg tool calls", "DB match", "NL fail", "max steps", "tool-call slips", "infra err",
             "user-sim $"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["user_sim"], r["model"], str(r["n_tasks"]), str(r["trials"]), _ci(r, "pass1")]
        if k > 1:
            cells.append(_ci(r, "passk"))
        cost = "—" if r["user_cost_usd"] is None else f"{r['user_cost_usd']:.2f}"
        cells += [_fmt(r["avg_turns"], 1), _fmt(r["avg_tool_calls"], 1), _fmt(r["db_match_rate"]),
                  _fmt(r["nl_fail_rate"]), _fmt(r["max_steps_rate"]), _fmt(r["tool_call_slip_rate"]),
                  str(r["infra_errors"]), cost]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Columns: *DB match* = share whose final database equals the reference; *NL fail* = share failing an "
              "NL assertion (LLM judge; tasks without assertions count as passing); *max steps* = share cut off at the "
              "step limit; *tool-call slips* = share where the agent wrote `<tool_call>` as text that vLLM's hermes "
              "parser did not turn into a call (our harness would repair these; tau2 does not); *user-sim $* = "
              "litellm's price for the user simulator (0 or blank for a local model).", ""]
    return "\n".join(lines)


def write_summary(root: Path, ks=(1,), infra_as_fail: bool = False) -> list[dict]:
    rows = [summarize_run(p, ks, load_meta(p), infra_as_fail) for p in find_runs(root)]
    if not rows:
        raise SystemExit(f"No results.json under {root}")
    md = render_markdown(rows)
    if infra_as_fail:
        md = md.replace("Infrastructure errors (API failures) are excluded, as in tau2.",
                        "Infrastructure errors are counted as FAILURES here (--infra-as-fail), unlike tau2.")
    (root / "summary.md").write_text(md)
    with open(root / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, help="folder with <user-sim>/<model>/results.json (e.g. $RUNS_DIR/tau2)")
    ap.add_argument("--ks", type=int, nargs="+", default=None,
                    help="k values; default: 1 plus the largest trial count found (pass^k needs k trials per task)")
    ap.add_argument("--infra-as-fail", action="store_true",
                    help="count infrastructure errors as failures instead of dropping them (sensitivity check)")
    args = ap.parse_args(argv)
    ks = args.ks
    if ks is None:
        trials = [load_results(p).get("info", {}).get("num_trials") or 1 for p in find_runs(args.root)]
        ks = (1, max(trials or [1]))
    rows = write_summary(args.root, tuple(ks), args.infra_as_fail)
    print((args.root / "summary.md").read_text())
    print(f"Wrote {args.root / 'summary.md'} and summary.csv ({len(rows)} runs)")


if __name__ == "__main__":
    main()
