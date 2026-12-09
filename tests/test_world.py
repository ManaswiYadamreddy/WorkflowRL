"""Tests for the seeded world database."""

import sqlite3

from workflowrl.world.seed import build_world

TABLES = ["meta", "staff", "customers", "tickets", "ticket_notes", "outbox", "meetings"]


def dump(path) -> dict[str, list[tuple]]:
    """All rows of every table, so two worlds can be compared exactly."""
    conn = sqlite3.connect(path)
    try:
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall() for t in TABLES}
    finally:
        conn.close()


def one(conn, sql):
    return conn.execute(sql).fetchone()[0]


def test_same_seed_gives_identical_world(tmp_path):
    a = build_world(tmp_path / "a.db", seed=1)
    b = build_world(tmp_path / "b.db", seed=1)
    assert dump(a) == dump(b)


def test_different_seed_gives_different_world(tmp_path):
    a = build_world(tmp_path / "a.db", seed=1)
    b = build_world(tmp_path / "b.db", seed=2)
    assert dump(a)["tickets"] != dump(b)["tickets"]


def test_foreign_keys_are_valid(tmp_path):
    conn = sqlite3.connect(build_world(tmp_path / "w.db", seed=1))
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_every_primitive_has_matches_and_non_matches(tmp_path):
    """A filter that matches everything (or nothing) can't test anything."""
    conn = sqlite3.connect(build_world(tmp_path / "w.db", seed=1))
    now = one(conn, "SELECT value FROM meta WHERE key = 'now'")
    n_tickets = one(conn, "SELECT COUNT(*) FROM tickets")

    for column in ["priority", "status"]:
        assert one(conn, f"SELECT COUNT(DISTINCT {column}) FROM tickets") == 4
    assert one(conn, "SELECT COUNT(DISTINCT tier) FROM customers") == 3
    assert one(conn, "SELECT COUNT(DISTINCT account_manager_id) FROM customers") == 4

    older_than_7d = one(conn, f"SELECT COUNT(*) FROM tickets WHERE created_at < strftime('%Y-%m-%dT%H:%M:%S', '{now}', '-7 days')")
    assert 0 < older_than_7d < n_tickets

    # 'Skip already contacted' needs customers emailed inside AND outside the 7-day window.
    recent = one(conn, f"SELECT COUNT(*) FROM outbox WHERE sent_at >= strftime('%Y-%m-%dT%H:%M:%S', '{now}', '-7 days')")
    total = one(conn, "SELECT COUNT(*) FROM outbox")
    assert 0 < recent < total


def test_seed_meetings_never_clash(tmp_path):
    conn = sqlite3.connect(build_world(tmp_path / "w.db", seed=1))
    clashes = one(conn, """
        SELECT COUNT(*) FROM meetings a JOIN meetings b
          ON a.staff_id = b.staff_id AND a.id < b.id
         AND a.start < b.end AND b.start < a.end
    """)
    assert clashes == 0


def test_ticket_text_is_varied(tmp_path):
    """Templates with slots should give (almost) every ticket its own body."""
    conn = sqlite3.connect(build_world(tmp_path / "w.db", seed=1))
    n_tickets = one(conn, "SELECT COUNT(*) FROM tickets")
    assert one(conn, "SELECT COUNT(DISTINCT body) FROM tickets") >= 0.9 * n_tickets
    assert one(conn, "SELECT COUNT(DISTINCT subject) FROM tickets") > 25
