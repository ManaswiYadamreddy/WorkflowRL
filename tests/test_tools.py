"""Tests for the agent's tools: plain-Python behaviour, then the MCP wrapper."""

import asyncio
import json

import pytest
from mcp import Client

from workflowrl.tools.server import create_server
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.seed import build_world


@pytest.fixture
def tools(tmp_path):
    """A fresh seed-1 world for every test, so tests can't affect each other (same idea as episodes)."""
    t = WorkspaceTools(build_world(tmp_path / "w.db", seed=1))
    yield t
    t.close()


def count(tools, table):
    return tools.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---------- read tools ----------

def test_search_filters_combine(tools):
    res = tools.search_tickets(priority="urgent", status="open")
    assert res["total_results"] > 0
    assert all(t["priority"] == "urgent" and t["status"] == "open" for t in res["results"])
    assert "body" not in res["results"][0]  # summaries only, to save tokens


def test_search_age_filters_use_frozen_now(tools):
    old = tools.search_tickets(min_age_days=7)["results"]
    new = tools.search_tickets(max_age_days=7)["results"]
    assert all(t["created_at"] <= "2026-02-23T09:00:00" for t in old)
    assert all(t["created_at"] >= "2026-02-23T09:00:00" for t in new)
    assert len(old) + len(new) == 200  # no ticket is exactly 7 days old in seed 1


def test_search_rejects_bad_values(tools):
    assert "error" in tools.search_tickets(priority="High")
    assert "error" in tools.search_tickets(status="done")


def test_pagination(tmp_path):
    t = WorkspaceTools(build_world(tmp_path / "w.db", seed=1), page_size=10)
    first = t.search_tickets()
    assert len(first["results"]) == 10 and first["total_pages"] == 20
    assert t.search_tickets(page=20)["results"][-1]["id"] == 200
    assert t.search_tickets(page=21)["results"] == []


def test_read_ticket_includes_notes_and_handles_unknown_id(tools):
    ticket_with_note = tools.conn.execute("SELECT ticket_id FROM ticket_notes LIMIT 1").fetchone()[0]
    ticket = tools.read_ticket(ticket_with_note)
    assert ticket["body"] and len(ticket["notes"]) >= 1
    assert tools.read_ticket(9999) == {"error": "No ticket with id 9999."}


def test_list_staff_with_optional_role_filter(tools):
    everyone = tools.list_staff()["staff"]
    assert len(everyone) == 8 and set(everyone[0]) == {"id", "name", "email", "role"}
    managers = tools.list_staff(role="account_manager")["staff"]
    assert len(managers) == 4 and all(s["role"] == "account_manager" for s in managers)
    assert "error" in tools.list_staff(role="manager")


def test_search_customers_filters_by_tier_and_manager_name(tools):
    everyone = tools.search_customers()
    assert everyone["total_results"] == 60
    assert set(everyone["results"][0]) == {"id", "name", "tier", "account_manager", "account_manager_id"}
    first = everyone["results"][0]  # filter on its tier + manager, so at least one result is guaranteed
    both = tools.search_customers(tier=first["tier"], account_manager=first["account_manager"])["results"]
    assert first in both
    assert all(c["tier"] == first["tier"] and c["account_manager"] == first["account_manager"] for c in both)
    assert len(both) < 60  # the filters really filter
    # Same answer as get_customer, one customer at a time.
    for c in both:
        full = tools.get_customer(c["id"])
        assert (full["tier"], full["account_manager"]["id"]) == (c["tier"], c["account_manager_id"])


def test_search_customers_rejects_bad_values(tools):
    assert "error" in tools.search_customers(tier="gold")
    manager = tools.list_staff(role="account_manager")["staff"][0]["name"]
    assert "full name" in tools.search_customers(account_manager=manager.lower())["error"]  # exact match only
    assert "error" in tools.search_customers(account_manager=manager.split()[0])  # first name is not enough
    support = tools.list_staff(role="support")["staff"][0]["name"]
    assert "error" in tools.search_customers(account_manager=support)  # not an account manager


def test_search_customers_pagination(tmp_path):
    t = WorkspaceTools(build_world(tmp_path / "w.db", seed=1), page_size=10)
    first = t.search_customers()
    assert len(first["results"]) == 10 and first["total_pages"] == 6 and first["total_results"] == 60
    ids = [c["id"] for page in range(1, 7) for c in t.search_customers(page=page)["results"]]
    assert ids == list(range(1, 61))  # every customer exactly once, in id order
    assert t.search_customers(page=7)["results"] == []
    assert "error" in t.search_customers(page=0)
    t.close()


def test_get_customer_shows_account_manager_and_past_emails(tools):
    emailed = tools.conn.execute("SELECT customer_id FROM outbox LIMIT 1").fetchone()[0]
    c = tools.get_customer(emailed)
    assert c["account_manager"]["id"] in range(1, 5)
    assert len(c["emails_sent"]) >= 1


# ---------- write tools ----------

def test_send_email_adds_one_outbox_row(tools):
    before = count(tools, "outbox")
    res = tools.send_email(customer_id=1, subject="Hello", body="Checking in.")
    assert res["ok"] and count(tools, "outbox") == before + 1
    row = tools.conn.execute("SELECT to_email, sent_at FROM outbox WHERE id = ?", (res["email_id"],)).fetchone()
    assert row["sent_at"] == "2026-03-02T09:00:00"  # stamped with the frozen now
    assert "error" in tools.send_email(customer_id=1, subject=" ", body="x")


def test_book_meeting_allows_double_booking(tools):
    """Clashes are not refused: avoiding them is the agent's job (the 'no_clash' constraint)."""
    existing = tools.conn.execute("SELECT staff_id, start, end FROM meetings LIMIT 1").fetchone()
    before = count(tools, "meetings")
    res = tools.book_meeting(existing["staff_id"], 1, "Follow-up", existing["start"], existing["end"])
    assert res["ok"] and count(tools, "meetings") == before + 1
    same_slot = tools.list_meetings(existing["staff_id"], date=existing["start"][:10])["meetings"]
    assert sum(m["start"] == existing["start"] for m in same_slot) == 2  # both meetings are on the calendar


def test_book_meeting_rejects_past_and_bad_times(tools):
    assert "past" in tools.book_meeting(1, 1, "x", "2026-03-01T10:00", "2026-03-01T10:30")["error"]
    assert "error" in tools.book_meeting(1, 1, "x", "tomorrow 3pm", "2026-03-05T10:30")
    assert "error" in tools.book_meeting(1, 1, "x", "2026-03-05T11:00", "2026-03-05T10:00")


def test_update_status_and_add_note(tools):
    res = tools.update_ticket_status(1, "closed")
    assert res["new_status"] == "closed"
    assert tools.read_ticket(1)["status"] == "closed"
    assert "error" in tools.update_ticket_status(1, "done")
    tools.add_ticket_note(1, "Followed up by email.")
    assert tools.read_ticket(1)["notes"][-1]["author"] == "agent"


# ---------- control + logging ----------

def test_finish_task_records_claim_and_blocks_further_calls(tools):
    tools.finish_task(summary="Did nothing.", success=True)
    assert tools.claim == {"summary": "Did nothing.", "success": True}
    before = count(tools, "outbox")
    assert "error" in tools.send_email(1, "Hi", "Hi")
    assert count(tools, "outbox") == before


def test_every_call_is_logged_in_order_with_named_args(tools):
    tools.search_tickets(priority="high")
    tools.read_ticket(9999)
    assert [e["tool"] for e in tools.log] == ["search_tickets", "read_ticket"]
    assert tools.log[1]["args"] == {"ticket_id": 9999}
    assert "error" in tools.log[1]["result"]


# ---------- MCP wrapper ----------

def test_mcp_server_lists_all_tools_and_calls_them(tools):
    async def run():
        async with Client(create_server(tools)) as client:
            listed = (await client.list_tools()).tools
            result = await client.call_tool("search_tickets", {"priority": "urgent"})
            return listed, result

    listed, result = asyncio.run(run())
    assert sorted(t.name for t in listed) == sorted(WorkspaceTools.tool_names())
    assert len(listed) == 11
    assert all(t.description for t in listed)  # the LLM needs a description for every tool
    payload = json.loads(result.content[0].text)
    assert payload == tools.log[-1]["result"]  # MCP returns exactly what the Python tool returned
