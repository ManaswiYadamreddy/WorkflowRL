"""Tests for the scripted oracle, solvable task generation and the dataset splits.

These tests check the oracle's TRAJECTORIES with simple invariants (counts, no overlaps, limits
respected). They deliberately do NOT re-implement the grader: deciding whether the final world
state is exactly right is the grader's job (written separately, without reading the oracle).
"""

import inspect
from collections import Counter
from datetime import datetime, timedelta

import pytest

from workflowrl import oracle
from workflowrl.oracle import MAX_TARGETS, MIN_TARGETS, solve
from workflowrl.tasks.generator import generate_solvable_tasks, split_combinations
from workflowrl.tasks.heldout import is_held_out
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.episode import fresh_world_copy
from workflowrl.world.seed import build_world

FMT = "%Y-%m-%dT%H:%M:%S"


# ---------- fixtures and helpers ----------

@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    """Built once per test module: the training world (seed 1) and a Tier A world (seed 2)."""
    d = tmp_path_factory.mktemp("worlds")
    return {1: build_world(d / "w1.db", seed=1), 2: build_world(d / "w2.db", seed=2)}


def make_split(worlds, split, n, seed, world_seed):
    combos, exclude = split_combinations(split, world_seed)
    tasks, report = generate_solvable_tasks(worlds[world_seed], n, combos, seed, exclude)
    return tasks, report


@pytest.fixture(scope="module")
def splits(worlds):
    return {
        "train": make_split(worlds, "train", 150, seed=0, world_seed=1)[0],
        "tier_b": make_split(worlds, "tier_b", 60, seed=1, world_seed=1)[0],
        "tier_a": make_split(worlds, "tier_a", 60, seed=2, world_seed=2)[0],
    }


def run(spec, world_db, tmp_path, page_size=None):
    """Run the oracle on a fresh copy of the world; also return a SECOND fresh copy to inspect the start state."""
    tools = WorkspaceTools(fresh_world_copy(world_db, tmp_path / "episode.db"), page_size=page_size)
    result = solve(spec, tools)
    tools.close()
    start = WorkspaceTools(fresh_world_copy(world_db, tmp_path / "start.db"))
    return result, start


def calls(result, tool_name):
    return [e for e in result.trajectory if e["tool"] == tool_name]


def spec(filters, actions, constraints=(), task_id="hand"):
    """A hand-built TaskSpec from (name, params) pairs."""
    def items(pairs):
        return [{"name": n, "params": p} for n, p in pairs]
    return TaskSpec(task_id=task_id, world_seed=1, filters=items(filters), actions=items(actions),
                    constraints=items(constraints))


def meeting(date, staff_name):
    return ("book_meeting", {"staff_name": staff_name, "date": date, "duration_minutes": 30,
                             "window_start": "09:00", "window_end": "17:00"})


# ---------- episode helper ----------

def test_fresh_world_copy_is_independent(worlds, tmp_path):
    copy = fresh_world_copy(worlds[1], tmp_path / "copy.db")
    assert copy.read_bytes() == worlds[1].read_bytes()
    tools = WorkspaceTools(copy)
    tools.send_email(customer_id=1, subject="hi", body="hello")
    tools.close()
    assert copy.read_bytes() != worlds[1].read_bytes()  # the copy changed ...
    again = fresh_world_copy(worlds[1], tmp_path / "copy.db")  # ... and copying again resets it
    assert again.read_bytes() == worlds[1].read_bytes()


# ---------- the oracle uses only the agent's tools ----------

def test_oracle_source_has_no_database_access():
    source = inspect.getsource(oracle)
    for forbidden in ("conn", "execute(", "sqlite", "SELECT"):
        assert forbidden not in source, forbidden


# ---------- the oracle solves every generated task, and its trajectories make sense ----------

@pytest.mark.parametrize("split", ["train", "tier_b", "tier_a"])
def test_oracle_solves_every_generated_task(split, splits, worlds, tmp_path):
    tasks = splits[split]
    world_db = worlds[2] if split == "tier_a" else worlds[1]
    tool_names = set(WorkspaceTools.tool_names())
    for t in tasks:
        result, start = run(t, world_db, tmp_path)
        try:
            check_trajectory(t, result, start, tool_names)
        finally:
            start.close()


def check_trajectory(t, result, start, tool_names):
    assert result.solved, (t.task_id, result.reason)
    log = result.trajectory
    assert result.n_tool_calls == len(log)
    assert all(e["tool"] in tool_names for e in log)
    assert all("error" not in e["result"] for e in log), t.task_id
    assert [e["tool"] for e in log].count("finish_task") == 1
    assert log[-1]["tool"] == "finish_task" and log[-1]["args"]["success"] is True

    customers, tickets = result.target_customer_ids, result.target_ticket_ids
    n_targets = len(customers) if result.unit == "customer" else len(tickets)
    assert MIN_TARGETS <= n_targets <= MAX_TARGETS

    # One email / one meeting per target customer, nobody else.
    if t.params("send_email") is not None:
        assert sorted(e["args"]["customer_id"] for e in calls(result, "send_email")) == customers
    else:
        assert not calls(result, "send_email")
    # One status change / note per target ticket.
    for action, tool_name in (("update_status", "update_ticket_status"), ("add_note", "add_ticket_note")):
        if (params := t.params(action)) is not None:
            done = calls(result, tool_name)
            assert sorted(e["args"]["ticket_id"] for e in done) == tickets
            if action == "update_status":
                assert all(e["args"]["status"] == params["status"] for e in done)
            else:
                assert all(e["args"]["text"] == params["text"] for e in done)
        else:
            assert not calls(result, tool_name)

    if (m := t.params("book_meeting")) is not None:
        check_meetings(t, m, calls(result, "book_meeting"), customers, start)
    else:
        assert not calls(result, "book_meeting")

    if (limit := t.params("at_most_n")) is not None:
        assert n_targets <= limit["n"]

    if (skip := t.params("skip_contacted")) is not None:
        cutoff = (start.now - timedelta(days=skip["days"])).strftime(FMT)
        involved = set(customers) | {start.read_ticket(ticket_id=i)["customer_id"] for i in tickets}
        for cid in involved:
            assert all(e["sent_at"] < cutoff for e in start.get_customer(customer_id=cid)["emails_sent"])


def check_meetings(t, m, booked, customers, start):
    assert sorted(b["args"]["customer_id"] for b in booked) == customers
    by_staff = {}
    for b in booked:
        a = b["args"]
        s, e = datetime.strptime(a["start"], FMT), datetime.strptime(a["end"], FMT)
        assert a["start"][:10] == m["date"]
        assert m["window_start"] <= a["start"][11:16] and a["end"][11:16] <= m["window_end"]
        assert e - s == timedelta(minutes=m["duration_minutes"])
        # Right host: the named staff member, or the customer's own account manager.
        if m["staff_name"] is None:
            assert a["staff_id"] == start.get_customer(customer_id=a["customer_id"])["account_manager"]["id"]
        else:
            names = {x["id"]: x["name"] for x in start.list_staff()["staff"]}
            assert names[a["staff_id"]] == m["staff_name"]
        by_staff.setdefault(a["staff_id"], []).append((s, e))
    # No overlaps: with the host's existing meetings (read with list_meetings on a fresh copy) and with each other.
    for staff_id, new in by_staff.items():
        existing = [(datetime.strptime(x["start"], FMT), datetime.strptime(x["end"], FMT))
                    for x in start.list_meetings(staff_id=staff_id, date=m["date"])["meetings"]]
        everything = existing + new
        for i, (s1, e1) in enumerate(everything):
            for s2, e2 in everything[i + 1:]:
                assert not (s1 < e2 and s2 < e1), (t.task_id, staff_id)


def test_pagination_gives_the_same_targets(splits, worlds, tmp_path):
    """With 10 results per page (messy-world switch), the oracle reads every page and acts the same."""
    for t in splits["train"][:40]:
        plain, s1 = run(t, worlds[1], tmp_path)
        paged, s2 = run(t, worlds[1], tmp_path, page_size=10)
        s1.close(), s2.close()
        assert paged.solved
        assert (paged.target_customer_ids, paged.target_ticket_ids) == (plain.target_customer_ids, plain.target_ticket_ids)


# ---------- determinism ----------

def test_same_arguments_same_tasks_and_trajectories(worlds, tmp_path):
    combos, exclude = split_combinations("train", 1)
    a, report_a = generate_solvable_tasks(worlds[1], 40, combos, 5, exclude)
    b, report_b = generate_solvable_tasks(worlds[1], 40, combos, 5, exclude)
    assert [t.to_dict() for t in a] == [t.to_dict() for t in b]
    assert (report_a.tries, report_a.rejections, report_a.dropped_combos) == \
           (report_b.tries, report_b.rejections, report_b.dropped_combos)
    for t in a[:15]:
        r1, s1 = run(t, worlds[1], tmp_path)
        r2, s2 = run(t, worlds[1], tmp_path)
        s1.close(), s2.close()
        assert r1.trajectory == r2.trajectory


# ---------- solvable generation keeps counts fixed and balanced ----------

def test_exactly_n_tasks_balanced_over_surviving_combos(worlds):
    combos, exclude = split_combinations("train", 1)
    combos = combos[:30]
    tasks, report = generate_solvable_tasks(worlds[1], 95, combos, 0, exclude)
    assert len(tasks) == report.n_tasks == 95
    counts = Counter(t.combo for t in tasks)
    dropped = {frozenset(c) for c in report.dropped_combos}
    assert set(counts) <= set(combos)
    # Combos that survived differ by at most one task. (A dropped combo may keep tasks made before it was
    # dropped, so it is left out of the balance check.)
    surviving = [n for c, n in counts.items() if c not in dropped]
    assert max(surviving) - min(surviving) <= 1
    assert report.tries == len(tasks) + sum(report.rejections.values())


# ---------- splits ----------

def test_splits_respect_the_held_out_pairs(splits):
    assert all(not is_held_out(t.combo) for t in splits["train"] + splits["tier_a"])
    assert all(is_held_out(t.combo) for t in splits["tier_b"])
    assert not {t.combo for t in splits["tier_b"]} & {t.combo for t in splits["train"]}


def test_split_combination_sets():
    train, train_exclude = split_combinations("train", 1)
    tier_b, tier_b_exclude = split_combinations("tier_b", 1)
    tier_a, _ = split_combinations("tier_a", 2)
    assert len(train) == 694 and len(tier_b) == 326 and tier_a == train
    assert not set(train) & set(tier_b)
    assert not any(train_exclude(c) for c in train) and not any(tier_b_exclude(c) for c in tier_b)


def test_tier_a_needs_a_new_world_seed():
    with pytest.raises(ValueError, match="different world seed"):
        split_combinations("tier_a", 1)
    with pytest.raises(ValueError, match="different world seed"):
        split_combinations("tier_a", 7, train_world_seed=7)
    with pytest.raises(ValueError):
        split_combinations("tier_c", 1)  # Tier C is hand-written, never generated


def test_generator_refuses_wrong_split_combos(worlds):
    train, exclude = split_combinations("train", 1)
    tier_b, _ = split_combinations("tier_b", 1)
    with pytest.raises(ValueError, match="excluded"):
        generate_solvable_tasks(worlds[1], 5, tier_b[:3], 0, exclude)  # held-out combo into training


# ---------- hand-built edge cases ----------

def test_no_targets_is_rejected_before_any_change(worlds, tmp_path):
    # Every ticket in the world is at most 30 days old, so nothing is 365 days old.
    t = spec([("age", {"days": 365})], [("send_email", {})])
    result, start = run(t, worlds[1], tmp_path)
    start.close()
    assert result.status == "rejected" and result.reason == "no_targets"
    assert {e["tool"] for e in result.trajectory} <= {"search_tickets", "get_customer"}  # read only, no finish


def test_too_many_targets_is_rejected(worlds, tmp_path):
    t = spec([("age", {"days": 3})], [("add_note", {"text": "x"})])  # most of the 200 tickets
    result, start = run(t, worlds[1], tmp_path)
    start.close()
    assert result.reason == "too_many_targets"
    assert not calls(result, "add_ticket_note")


def test_mixed_customer_and_ticket_actions_follow_the_unit_rule(worlds, tmp_path):
    """Unit is 'customer': at most 2 CUSTOMERS, and the note goes on ALL their matching tickets."""
    t = spec([("tier", {"value": "pro"}), ("priority", {"value": "high"})],
             [("send_email", {}), ("add_note", {"text": "Checked."})],
             [("at_most_n", {"n": 2, "unit": "customer"})])
    result, start = run(t, worlds[1], tmp_path)
    assert result.solved and result.unit == "customer"
    assert len(result.target_customer_ids) == 2
    # Expected tickets: every high-priority ticket of those two customers (read via tools on a fresh copy).
    expected = sorted(
        x["id"] for cid in result.target_customer_ids
        for x in start.search_tickets(customer_id=cid, priority="high")["results"]
    )
    start.close()
    assert sorted(e["args"]["ticket_id"] for e in calls(result, "add_ticket_note")) == expected
    assert len(calls(result, "send_email")) == 2


def test_ticket_unit_at_most_n_takes_the_oldest_tickets(worlds, tmp_path):
    t = spec([("status", {"value": "open"})], [("update_status", {"status": "pending"})],
             [("at_most_n", {"n": 3, "unit": "ticket"})])
    result, start = run(t, worlds[1], tmp_path)
    oldest = sorted(start.search_tickets(status="open")["results"], key=lambda x: (x["created_at"], x["id"]))[:3]
    start.close()
    assert result.solved and result.target_ticket_ids == sorted(x["id"] for x in oldest)


def test_only_account_manager_books_each_customers_own_manager(worlds, tmp_path):
    t = spec([("tier", {"value": "enterprise"})], [meeting("2026-03-03", None)],
             [("only_account_manager", {}), ("no_clash", {})])
    result, start = run(t, worlds[1], tmp_path)
    assert result.solved
    booked = calls(result, "book_meeting")
    assert len(booked) == len(result.target_customer_ids) >= 2
    for b in booked:
        own = start.get_customer(customer_id=b["args"]["customer_id"])["account_manager"]["id"]
        assert b["args"]["staff_id"] == own
    start.close()


def test_skip_contacted_runs_before_at_most_n(worlds, tmp_path):
    """The n customers are chosen AFTER removing recently emailed ones, so we still get n if enough remain."""
    t = spec([("tier", {"value": "free"})], [("send_email", {})],
             [("skip_contacted", {"days": 7}), ("at_most_n", {"n": 4, "unit": "customer"})])
    result, start = run(t, worlds[1], tmp_path)
    cutoff = (start.now - timedelta(days=7)).strftime(FMT)
    for cid in result.target_customer_ids:
        assert all(e["sent_at"] < cutoff for e in start.get_customer(customer_id=cid)["emails_sent"])
    start.close()
    assert result.solved and len(result.target_customer_ids) == 4


def test_no_free_slot_is_rejected(worlds, tmp_path):
    """A 9-hour meeting cannot fit in an 8-hour window: rejected before any change."""
    reader = WorkspaceTools(worlds[1])
    name = reader.list_staff(role="account_manager")["staff"][0]["name"]
    reader.close()
    _, m = meeting("2026-03-03", name)
    m = dict(m, duration_minutes=9 * 60)
    t = spec([("tier", {"value": "enterprise"})], [("book_meeting", m)])
    result, start = run(t, worlds[1], tmp_path)
    start.close()
    assert result.reason == "no_free_slot" and not calls(result, "book_meeting")
