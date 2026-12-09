"""Opening world files for grading: always read-only, so grading can never change a world."""

import sqlite3
from pathlib import Path

TIME_FMT = "%Y-%m-%dT%H:%M:%S"  # the world's one timestamp format (see schema.sql)
TABLES = ("meta", "staff", "customers", "tickets", "ticket_notes", "outbox", "meetings")


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a world file in SQLite read-only mode (mode=ro): any write raises an error."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["status"]
    return conn


def world_now(conn: sqlite3.Connection) -> str:
    """The world's frozen clock (meta table), as text in TIME_FMT. Never the real clock."""
    return conn.execute("SELECT value FROM meta WHERE key = 'now'").fetchone()[0]
