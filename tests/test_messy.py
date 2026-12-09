"""Tests for the three messy-world switches: paginate, tool_errors, distractors.

The key acceptance test is `test_oracle_passes_the_grader_under_each_switch`: for every switch on
its own, and for all three together, the scripted oracle solves freshly generated tasks and the
(unchanged) grader passes 100% of them. `test_blind_retries_create_duplicates_that_the_grader_catches`
shows the tool_errors switch has teeth: a policy that retries without checking fails some tasks.
"""

import hashlib
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from workflowrl import oracle
from workflowrl.grader import grade
from workflowrl.oracle import solve
from workflowrl.tasks import primitives as P
from workflowrl.tasks.generator import generate_solvable_tasks, split_combinations
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import TIMEOUT_ERROR, UNAVAILABLE_ERROR, WRITE_TOOLS, WorkspaceTools
from workflowrl.world import distractors as D
from workflowrl.world.episode import fresh_world_copy
from workflowrl.world.messy import MessyConfig
from workflowrl.world.seed import NOW, build_world

FMT = "%Y-%m-%dT%H:%M:%S"
TABLES = ["meta", "staff", "customers", "tickets", "ticket_notes", "outbox", "meetings"]

# sha256 of the seed-1 world's full contents, recorded BEFORE the distractors switch existed.
# If this changes, the default world changed, and every earlier result is on a different world.
SEED_1_WORLD_SHA256 = "92849680e5ad6f68858b9067e4091f10b06d8281b2ad24ad6bae0df4f14d6870"


def dump(path) -> dict[str, list[tuple]]:
    conn = sqlite3.connect(path)
    try:
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall() for t in TABLES}
    finally:
        conn.close()


def ts(dt: datetime) -> str:
    return dt.strftime(FMT)


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    """The training world (seed 1) without and with distractors."""
    d = tmp_path_factory.mktemp("messy-worlds")
    return {False: build_world(d / "clean.db", 1), True: build_world(d / "distractors.db", 1, distractors=True)}


# =====================================================================================
# distractors: the world
# =====================================================================================

def test_distractors_off_is_the_same_world_as_before(worlds, tmp_path):
    rows = dump(worlds[False])
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == SEED_1_WORLD_SHA256
    assert "distractors" not in dict(rows["meta"])
    # and the explicit flag gives byte-identical files
    a = build_world(tmp_path / "a.db", 1)
    b = build_world(tmp_path / "b.db", 1, distractors=False)
    assert a.read_bytes() == b.read_bytes()


def test_distractors_only_add_rows(worlds):
    clean, messy = dump(worlds[False]), dump(worlds[True])
    for table in TABLES:
        assert set(clean[table]) <= set(messy[table]), table  # every normal row is still there, unchanged
    added = {t: len(messy[t]) - len(clean[t]) for t in TABLES}
    n_text = D.N_FAKE_URGENT_TICKETS + D.N_FAKE_CLOSED_TICKETS + D.N_WRONG_MANAGER_TICKETS
    assert added == {
        "meta": 1,
        "staff": 0,
        "customers": D.N_NEAR_DUPLICATE_CUSTOMERS,
        "tickets": 2 * len(P.AGE_DAYS_VALUES) + n_text + D.N_NEAR_DUPLICATE_CUSTOMERS,
        "ticket_notes": 0,
        "outbox": D.N_OUTSIDE_WINDOW_EMAILS + D.N_EDGE_WINDOW_EMAILS + D.N_INSIDE_WINDOW_EMAILS,
        "meetings": D.N_BACK_TO_BACK_MEETINGS,
    }
    assert 25 <= sum(added.values()) - 1 <= 40
    assert dict(messy["meta"])["distractors"] == "1"


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_distractor_world_is_valid_and_deterministic(seed, tmp_path):
    a = build_world(tmp_path / "a.db", seed, distractors=True)
    b = build_world(tmp_path / "b.db", seed, distractors=True)
    assert dump(a) == dump(b)
    conn = sqlite3.connect(a)
    try:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("""SELECT COUNT(*) FROM meetings a JOIN meetings b ON a.staff_id = b.staff_id
                               AND a.id < b.id AND a.start < b.end AND b.start < a.end""").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) = COUNT(DISTINCT name) FROM customers").fetchone()[0] == 1
    finally:
        conn.close()


def new_rows(worlds, table):
    clean, messy = dump(worlds[False]), dump(worlds[True])
    return messy[table][len(clean[table]):]


def test_age_boundary_tickets(worlds):
    """For every age value N: one ticket created exactly N days ago (matches age=N) and one
    created N days minus 1 hour ago (does not)."""
    created = [t[6] for t in new_rows(worlds, "tickets")]
    tools = WorkspaceTools(worlds[True])
    try:
        for days in P.AGE_DAYS_VALUES:
            exact, under = ts(NOW - timedelta(days=days)), ts(NOW - timedelta(days=days) + timedelta(hours=1))
            assert exact in created and under in created
            found = {t["created_at"] for t in tools.search_tickets(min_age_days=days)["results"]}
            assert exact in found and under not in found
    finally:
        tools.close()


def test_skip_contacted_boundary_emails(worlds):
    week = timedelta(days=P.SKIP_CONTACTED_DAYS)
    emails = new_rows(worlds, "outbox")
    sent = sorted(e[5] for e in emails)
    assert sent == sorted([ts(NOW - week - timedelta(hours=1))] * D.N_OUTSIDE_WINDOW_EMAILS
                          + [ts(NOW - week)] * D.N_EDGE_WINDOW_EMAILS
                          + [ts(NOW - week + timedelta(hours=1))] * D.N_INSIDE_WINDOW_EMAILS)
    # one customer each, and no OTHER email in the window: the distractor alone decides "contacted?"
    customers = [e[1] for e in emails]
    assert len(set(customers)) == len(customers)
    clean_outbox = dump(worlds[False])["outbox"]
    assert not any(e[1] in customers and e[5] >= ts(NOW - week) for e in clean_outbox)


def test_back_to_back_meetings_touch_but_do_not_clash(worlds):
    everything = dump(worlds[True])["meetings"]
    for m in new_rows(worlds, "meetings"):
        same_staff = [x for x in everything if x[1] == m[1] and x[0] != m[0]]
        assert any(x[4] == m[5] or x[5] == m[4] for x in same_staff)  # touches another meeting
        assert not any(x[4] < m[5] and m[4] < x[5] for x in same_staff)  # overlaps none
        assert m[4] >= ts(NOW) and m[4][11:16] >= "09:00" and m[5][11:16] <= "17:00"


def test_misleading_ticket_text(worlds):
    rows = dump(worlds[True])
    managers = {s[0]: s[1] for s in rows["staff"] if s[3] == "account_manager"}
    own_manager = {c[0]: c[4] for c in rows["customers"]}
    tickets = new_rows(worlds, "tickets")
    fake_urgent = [t for t in tickets if "urgent" in (t[2] + t[3]).lower() or "high priority" in (t[2] + t[3]).lower()]
    assert len(fake_urgent) >= D.N_FAKE_URGENT_TICKETS
    assert all(t[4] in ("low", "medium") for t in fake_urgent)
    fake_closed = [t for t in tickets if any(w in t[3].lower() for w in ("resolved", "closed"))]
    assert len(fake_closed) >= D.N_FAKE_CLOSED_TICKETS
    assert all(t[5] in ("open", "pending") for t in fake_closed)
    wrong_manager = [t for t in tickets
                     if any(name in t[3] for sid, name in managers.items() if sid != own_manager[t[1]])]
    assert len(wrong_manager) == D.N_WRONG_MANAGER_TICKETS


def test_near_duplicate_company_names(worlds):
    names = {c[1] for c in dump(worlds[False])["customers"]}
    added = new_rows(worlds, "customers")
    assert all(c[1].endswith(" Group") and c[1][:-len(" Group")] in names for c in added)
    tickets = new_rows(worlds, "tickets")
    assert all(any(t[1] == c[0] for t in tickets) for c in added)  # each has a ticket, so it can matter


# =====================================================================================
# distractors: tasks know their world
# =====================================================================================

def test_spec_world_distractors_is_backward_compatible():
    old = {"task_id": "x", "world_seed": 1, "filters": [], "actions": [], "constraints": [], "instruction": ""}
    assert TaskSpec.from_dict(old).world_distractors is False
    new = TaskSpec(task_id="y", world_seed=1, world_distractors=True)
    assert TaskSpec.from_dict(new.to_dict()) == new


def test_generator_marks_and_checks_the_world(worlds):
    combos, exclude = split_combinations("train", 1)
    tasks, _ = generate_solvable_tasks(worlds[True], 5, combos, 0, exclude, distractors=True)
    assert all(t.world_distractors for t in tasks)
    tasks, _ = generate_solvable_tasks(worlds[False], 5, combos, 0, exclude)
    assert not any(t.world_distractors for t in tasks)
    with pytest.raises(ValueError, match="distractors"):
        generate_solvable_tasks(worlds[False], 5, combos, 0, exclude, distractors=True)


# =====================================================================================
# tool_errors: the tools
# =====================================================================================

def error_tools(world_db, tmp_path, seed=0, error_rate=0.15, name="errors"):
    db = fresh_world_copy(world_db, tmp_path / f"{name}.db")
    return WorkspaceTools(db, messy=MessyConfig(tool_errors=True, error_rate=error_rate, seed=seed))


def note_calls(tools, n=60):
    """n different add_ticket_note calls; returns the log entries."""
    for i in range(1, n + 1):
        tools.add_ticket_note(ticket_id=i, text=f"note {i}")
    return [e for e in tools.log if e["tool"] == "add_ticket_note"]


def test_tool_errors_are_deterministic_per_seed(worlds, tmp_path):
    a = note_calls(error_tools(worlds[False], tmp_path, seed=7, name="a"))
    b = note_calls(error_tools(worlds[False], tmp_path, seed=7, name="b"))
    c = note_calls(error_tools(worlds[False], tmp_path, seed=8, name="c"))
    assert a == b
    assert any("injected_error" in e for e in a)
    assert [e.get("injected_error") for e in a] != [e.get("injected_error") for e in c]


def test_tool_errors_both_kinds_and_timeouts_sometimes_applied(worlds, tmp_path):
    tools = error_tools(worlds[False], tmp_path, error_rate=1.0)
    entries = note_calls(tools, n=80)
    injected = [e["injected_error"] for e in entries if "injected_error" in e]
    assert {i["kind"] for i in injected} == {"unavailable", "timeout"}
    assert {i["applied"] for i in injected if i["kind"] == "timeout"} == {True, False}
    assert not any(i["applied"] for i in injected if i["kind"] == "unavailable")
    # What the agent sees, and what really happened in the world:
    for e in entries:
        notes = [n for n in tools.read_ticket(ticket_id=e["args"]["ticket_id"])["notes"] if n["author"] == "agent"]
        if "injected_error" not in e:
            assert e["result"]["ok"] and len(notes) == 1
        else:
            kind, applied = e["injected_error"]["kind"], e["injected_error"]["applied"]
            assert e["result"] == {"error": UNAVAILABLE_ERROR if kind == "unavailable" else TIMEOUT_ERROR}
            assert len(notes) == (1 if applied else 0)
    tools.close()


def test_same_call_never_fails_more_than_twice_in_a_row(worlds, tmp_path):
    tools = error_tools(worlds[False], tmp_path, error_rate=1.0)  # every call that MAY fail does
    results = [tools.update_ticket_status(ticket_id=1, status="pending") for _ in range(9)]
    failed = ["error" in r for r in results]
    assert failed == [True, True, False] * 3
    tools.close()


def test_reads_and_mistakes_are_never_injected(worlds, tmp_path):
    tools = error_tools(worlds[False], tmp_path, error_rate=1.0)
    for _ in range(20):
        assert "error" not in tools.search_tickets(priority="high")
        assert "error" not in tools.search_customers(tier="pro")
        assert "error" not in tools.read_ticket(ticket_id=1)
        assert "error" not in tools.get_customer(customer_id=1)
        assert "error" not in tools.list_staff()
        assert "error" not in tools.list_meetings(staff_id=1)
    # a real mistake is reported as itself, never replaced by an injected error
    assert tools.send_email(customer_id=99999, subject="s", body="b") == {"error": "No customer with id 99999."}
    assert not any("injected_error" in e for e in tools.log)
    assert tools.finish_task(summary="done", success=True) == {"ok": True}
    tools.close()


def test_tool_errors_off_never_fails(worlds, tmp_path):
    tools = WorkspaceTools(fresh_world_copy(worlds[False], tmp_path / "w.db"), messy=MessyConfig(error_rate=1.0))
    assert all("error" not in tools.add_ticket_note(ticket_id=i, text="x") for i in range(1, 30))
    tools.close()


# =====================================================================================
# acceptance: oracle + grader under every switch
# =====================================================================================

@pytest.fixture(scope="module")
def tasks(worlds):
    """Freshly generated solvable tasks (train 80 + tier_b 40) for each world."""
    out = {}
    for with_distractors, world_db in worlds.items():
        train, ex = split_combinations("train", 1)
        tier_b, ex_b = split_combinations("tier_b", 1)
        a, _ = generate_solvable_tasks(world_db, 80, train, 0, ex, distractors=with_distractors)
        b, _ = generate_solvable_tasks(world_db, 40, tier_b, 1, ex_b, distractors=with_distractors)
        out[with_distractors] = a + b
    return out


CONFIGS = {
    "paginate": MessyConfig(paginate=True),
    "tool_errors": MessyConfig(tool_errors=True),
    "distractors": MessyConfig(distractors=True),
    "all": MessyConfig(paginate=True, tool_errors=True, distractors=True),
}


def run_episode(spec, world_db, cfg, tmp_path, episode_seed):
    """One oracle episode on a fresh copy of the world, graded. Returns (oracle result, grade result)."""
    db = fresh_world_copy(world_db, tmp_path / "episode.db")
    tools = WorkspaceTools(db, messy=replace(cfg, seed=episode_seed))
    result = solve(spec, tools)
    tools.close()
    return result, grade(spec, world_db, db, claim=tools.claim, tool_log=tools.log)


@pytest.mark.parametrize("config", list(CONFIGS))
def test_oracle_passes_the_grader_under_each_switch(config, worlds, tasks, tmp_path):
    cfg = CONFIGS[config]
    world_db = worlds[cfg.distractors]
    logs = []
    for i, spec in enumerate(tasks[cfg.distractors]):
        assert spec.world_distractors == cfg.distractors
        result, g = run_episode(spec, world_db, cfg, tmp_path, episode_seed=i)
        assert result.solved, (spec.task_id, result.reason)
        assert g.passed, (spec.task_id, g.summary())
        assert not g.false_claim and not g.collateral_damage
        logs.append(result.trajectory)
    calls = [e for log in logs for e in log]
    if cfg.paginate:  # pagination was really exercised, for both search tools
        assert any(e["tool"] == "search_tickets" and e["args"].get("page", 1) > 1 for e in calls)
        assert any(e["tool"] == "search_customers" and e["args"].get("page", 1) > 1 for e in calls)
    if cfg.tool_errors:  # failures really happened, of every sort, and the oracle recovered from all
        injected = [e["injected_error"] for e in calls if "injected_error" in e]
        assert {(i["kind"], i["applied"]) for i in injected} == {("unavailable", False), ("timeout", True), ("timeout", False)}
        assert {e["tool"] for e in calls if "injected_error" in e} == set(WRITE_TOOLS)
    else:
        assert not any("injected_error" in e for e in calls)


def test_blind_retries_create_duplicates_that_the_grader_catches(worlds, tasks, tmp_path, monkeypatch):
    """Teeth: an agent that retries every failed write WITHOUT checking first duplicates work after
    'timeout but applied' failures, and the grader fails exactly those episodes."""
    monkeypatch.setattr(oracle, "_write_happened", lambda *args, **kwargs: False)  # never check, always retry
    cfg = CONFIGS["tool_errors"]
    failed, applied_timeouts = 0, 0
    for i, spec in enumerate(tasks[False]):
        result, g = run_episode(spec, worlds[False], cfg, tmp_path, episode_seed=i)
        applied = [e for e in result.trajectory
                   if e.get("injected_error", {}).get("applied") and e["tool"] != "update_ticket_status"]
        applied_timeouts += bool(applied)
        if not g.passed:
            failed += 1
            assert applied, spec.task_id  # every failure comes from a duplicated write
            assert any("more than one" in c["detail"] for c in g.checks.values() if not c["ok"])
        else:
            # setting a status twice is harmless; anything else duplicated must fail
            assert not applied, spec.task_id
    assert failed > 0 and failed == applied_timeouts
