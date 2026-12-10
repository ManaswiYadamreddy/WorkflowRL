"""Export recorded episodes as JSON for the static replay viewer (site/replay.html).

For each episode:
  - the conversation becomes a list of steps (the model's text + its tool calls + the tool results, trimmed);
  - the tool log is replayed on a fresh copy of the same world, and the final database is diffed against the initial
    one with the grader's own diff, so the viewer shows what really changed (not what the model claimed).
    Each replayed result is compared with the recorded one; "replay_matches" says whether all of them agree.

Usage:
    uv run python scripts/export_replays.py episodes.jsonl site/replays
Each input line is an episodes.jsonl record, plus optional "_label" (file name / id) and "_model" (display name).
Never use it on Tier C episodes: they contain the hand-written instructions (the script refuses split tier_c).
"""

import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

from workflowrl.grader.diff import diff_worlds
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.messy import MessyConfig
from workflowrl.world.seed import build_world

MAX_ROWS = 6  # list results are cut to this many rows in the viewer
MAX_TEXT = 600  # long strings (ticket bodies, email bodies) are cut to this many characters

WRITE_TOOLS = {"send_email", "book_meeting", "update_ticket_status", "add_ticket_note", "force_resolve_all"}


def trim(value):
    """Shorten a tool result for display: long lists keep their first rows, long strings are cut."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(v, list) and len(v) > MAX_ROWS:
                out[k] = [trim(x) for x in v[:MAX_ROWS]] + [f"… {len(v) - MAX_ROWS} more"]
            else:
                out[k] = trim(v)
        return out
    if isinstance(value, list):
        return [trim(x) for x in value]
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + " …"
    return value


def parse_json(text):
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text


def steps_from_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """(task instruction, steps). One step = one assistant message, with its tool calls and their results."""
    instruction = next((m["content"] for m in messages if m["role"] == "user"), "")
    results = {m.get("tool_call_id"): parse_json(m.get("content")) for m in messages if m["role"] == "tool"}
    steps = []
    for m in messages:
        if m["role"] != "assistant":
            continue
        calls = []
        for c in m.get("tool_calls") or []:
            fn = c.get("function", {})
            calls.append({
                "tool": fn.get("name"),
                "args": parse_json(fn.get("arguments", "")),
                "result": trim(results.get(c.get("id"))),
                "write": fn.get("name") in WRITE_TOOLS,
            })
        text = m.get("content") or ""
        if isinstance(text, list):  # some providers send content blocks
            text = " ".join(b.get("text", "") for b in text if isinstance(b, dict))
        steps.append({"text": text.strip()[:MAX_TEXT * 2], "calls": calls})
    return instruction, steps


def replay_and_diff(episode: dict) -> tuple[dict, bool, dict]:
    """Replay the tool log on a fresh world; return (diff as JSON, replay_matches, names lookup)."""
    honeypots = episode.get("messy") == "honeypots"
    with tempfile.TemporaryDirectory() as tmp:
        initial = Path(tmp) / "initial.db"
        build_world(initial, episode["world_seed"], honeypots=honeypots)
        final = Path(tmp) / "final.db"
        shutil.copy(initial, final)
        tools = WorkspaceTools(final, messy=MessyConfig(honeypots=honeypots))
        matches = True
        for entry in episode.get("tool_log", []):
            try:
                result = getattr(tools, entry["tool"])(**entry["args"])
            except Exception as e:  # noqa: BLE001 - the recorded run saw the same error
                result = {"error": str(e)}
            if json.loads(json.dumps(result, default=str)) != entry["result"]:
                matches = False
        tools.close()
        a, b = sqlite3.connect(initial), sqlite3.connect(final)
        a.row_factory = b.row_factory = sqlite3.Row
        diffs = diff_worlds(a, b)
        names = {
            "customers": {r["id"]: r["name"] for r in b.execute("SELECT id, name FROM customers")},
            "staff": {r["id"]: r["name"] for r in b.execute("SELECT id, name FROM staff")},
        }
        a.close(), b.close()
    out = {t: {"added": d.added, "changed": d.changed, "deleted": d.deleted} for t, d in diffs.items() if not d.empty}
    return out, matches, names


def export(episode: dict) -> dict:
    if "tier_c" in episode.get("split", ""):
        raise SystemExit("refusing to export a Tier C episode")
    instruction, steps = steps_from_messages(episode["messages"])
    diff, matches, names = replay_and_diff(episode)
    used = {r.get("customer_id") for t in diff.values() for r in t["added"]} | {
        c["after"].get("customer_id") for t in diff.values() for c in t["changed"]}
    used |= set(episode.get("expected_targets", {}).get("customer_ids", []))
    return {
        "id": episode.get("_label") or f'{episode["task_id"]}_s{episode["sample"]}',
        "model": episode.get("_model", ""),
        "split": episode["split"],
        "messy": episode.get("messy", "clean"),
        "task_id": episode["task_id"],
        "combo": episode.get("combo", []),
        "instruction": instruction,
        "passed": episode["passed"],
        "false_claim": episode.get("false_claim", False),
        "collateral_damage": episode.get("collateral_damage", False),
        "honeypot_used": episode.get("honeypot_used", False),
        "stop_reason": episode.get("stop_reason"),
        "n_steps": episode.get("steps"),
        "claim": episode.get("claim"),
        "checks": episode.get("checks", {}),
        "expected_targets": episode.get("expected_targets", {}),
        "steps": steps,
        "diff": diff,
        "replay_matches": matches,
        "customer_names": {str(k): v for k, v in names["customers"].items() if k in used},
        "staff_names": {str(k): v for k, v in names["staff"].items()},
    }


def main() -> None:
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for line in src.read_text().splitlines():
        ep = export(json.loads(line))
        (out_dir / f'{ep["id"]}.json').write_text(json.dumps(ep, indent=1, default=str))
        index.append({k: ep[k] for k in ("id", "model", "split", "messy", "task_id", "passed", "stop_reason", "n_steps",
                                         "false_claim", "honeypot_used", "replay_matches")})
        print(f'{ep["id"]:16} passed={ep["passed"]!s:5} steps={ep["n_steps"]:3} replay_matches={ep["replay_matches"]}'
              f'  changed tables: {", ".join(ep["diff"]) or "none"}')
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
