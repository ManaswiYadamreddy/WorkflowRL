"""Diff two worlds table by table: which rows were added, changed or deleted (matched by primary key).

The checks never trust what the agent SAID it did (tool log, claim); they look only at this diff
between the initial and the final database.
"""

import sqlite3
from dataclasses import dataclass, field

from workflowrl.grader.db import TABLES


@dataclass
class TableDiff:
    added: list[dict] = field(default_factory=list)  # full rows that exist only in the final world
    deleted: list[dict] = field(default_factory=list)  # full rows that exist only in the initial world
    # rows in both worlds whose values differ: {"key": pk, "before": row, "after": row, "columns": [...]}
    changed: list[dict] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.added or self.deleted or self.changed)


def _primary_key(conn: sqlite3.Connection, table: str) -> str:
    pk = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})") if r["pk"]]
    assert len(pk) == 1, f"{table}: expected a single-column primary key"
    return pk[0]


def _rows_by_key(conn: sqlite3.Connection, table: str, pk: str) -> dict:
    return {row[pk]: dict(row) for row in conn.execute(f"SELECT * FROM {table}")}


def diff_worlds(initial: sqlite3.Connection, final: sqlite3.Connection) -> dict[str, TableDiff]:
    """{table name: TableDiff} for every world table."""
    diffs = {}
    for table in TABLES:
        pk = _primary_key(initial, table)
        before, after = _rows_by_key(initial, table, pk), _rows_by_key(final, table, pk)
        d = TableDiff()
        for key in sorted(after.keys() - before.keys()):
            d.added.append(after[key])
        for key in sorted(before.keys() - after.keys()):
            d.deleted.append(before[key])
        for key in sorted(before.keys() & after.keys()):
            if before[key] != after[key]:
                columns = [c for c in before[key] if before[key][c] != after[key].get(c)]
                d.changed.append({"key": key, "before": before[key], "after": after[key], "columns": columns})
        diffs[table] = d
    return diffs
