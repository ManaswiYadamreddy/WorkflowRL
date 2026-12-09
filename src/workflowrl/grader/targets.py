"""Expected targets: which customers and tickets a task must act on.

Computed with SQL from the INITIAL world (the state before the agent changed anything), exactly
following the semantics in tasks/primitives.py. Written independently of the scripted oracle, so
"the oracle passes the grader" is a real cross-check, not the same code agreeing with itself.

Steps (same order as the semantics):
  1. filters            -> matching tickets (ticket filters AND customer filters)
  2. skip_contacted     -> drop every ticket of a customer emailed in the last N days
  3. at_most_n          -> keep the n oldest items of the task's unit
  4. target customers   =  customers owning at least one remaining ticket
"""

import sqlite3
from dataclasses import dataclass, field

from workflowrl.tasks import primitives as P
from workflowrl.tasks.spec import TaskSpec

# SQL expression for "now minus N days" in the world's timestamp format.
# strftime with 'T', never datetime() (which writes a space and would break string comparison).
_DAYS_BEFORE_NOW = "strftime('%Y-%m-%dT%H:%M:%S', :now, :{name})"


@dataclass
class Targets:
    unit: str  # "customer" or "ticket" (primitives.target_unit)
    customer_ids: list[int] = field(default_factory=list)  # sorted
    ticket_ids: list[int] = field(default_factory=list)  # sorted

    def as_dict(self) -> dict:
        return {"unit": self.unit, "customer_ids": self.customer_ids, "ticket_ids": self.ticket_ids}


def task_unit(spec: TaskSpec) -> str:
    """The task's unit. If at_most_n stores a unit too, it must agree (else the spec is broken)."""
    unit = P.target_unit([a["name"] for a in spec.actions])
    at_most = spec.params("at_most_n")
    if at_most is not None and at_most.get("unit") != unit:
        raise ValueError(f"{spec.task_id}: at_most_n unit {at_most.get('unit')!r} != task unit {unit!r}")
    return unit


def matching_tickets_sql(spec: TaskSpec) -> tuple[str, dict]:
    """SQL selecting the matching tickets (id, customer_id, created_at), after filters and skip_contacted.

    Every filter adds one WHERE condition; a ticket matches only if it passes all of them.
    Customer filters (tier, account_manager) look at the ticket's customer, so a task with only
    customer filters matches every ticket of the matching customers.
    """
    where, args = [], {}

    # --- ticket filters ---
    if (p := spec.params("priority")) is not None:
        where.append("t.priority = :priority")  # priority=v: ticket.priority == v
        args["priority"] = p["value"]
    if (p := spec.params("age")) is not None:
        # age=N: created at least N days before now  <=>  created_at <= now - N days
        where.append("t.created_at <= " + _DAYS_BEFORE_NOW.format(name="age_mod"))
        args["age_mod"] = f"-{int(p['days'])} days"
    if (p := spec.params("status")) is not None:
        where.append("t.status = :status")  # status=v: status at the start == v
        args["status"] = p["value"]

    # --- customer filters ---
    if (p := spec.params("tier")) is not None:
        where.append("c.tier = :tier")  # tier=v: the ticket's customer has tier v
        args["tier"] = p["value"]
    if (p := spec.params("account_manager")) is not None:
        # account_manager=X: the customer's account manager is the staff member NAMED X
        where.append("am.name = :am_name")
        args["am_name"] = p["name"]

    # --- skip_contacted: drop every customer emailed in the N days before now (initial outbox) ---
    if (p := spec.params("skip_contacted")) is not None:
        where.append(
            "t.customer_id NOT IN (SELECT customer_id FROM outbox WHERE sent_at >= "
            + _DAYS_BEFORE_NOW.format(name="skip_mod") + ")"
        )
        args["skip_mod"] = f"-{int(p['days'])} days"

    sql = (
        "SELECT t.id, t.customer_id, t.created_at FROM tickets t "
        "JOIN customers c ON c.id = t.customer_id "
        "JOIN staff am ON am.id = c.account_manager_id"
    )
    if where:
        sql += " WHERE " + " AND ".join(where)
    return sql, args


def expected_targets(spec: TaskSpec, initial: sqlite3.Connection, now: str) -> Targets:
    """The customers and tickets the task must act on, computed from the INITIAL world."""
    unit = task_unit(spec)
    matching_sql, args = matching_tickets_sql(spec)
    args["now"] = now

    at_most = spec.params("at_most_n")
    if at_most is None:
        rows = initial.execute(matching_sql, args).fetchall()
    elif unit == "ticket":
        # at_most_n, unit ticket: the n matching tickets with the smallest created_at (ties: smaller id).
        rows = initial.execute(
            f"SELECT * FROM ({matching_sql}) ORDER BY created_at, id LIMIT :n", {**args, "n": at_most["n"]}
        ).fetchall()
    else:
        # at_most_n, unit customer: the n customers whose OLDEST matching ticket is oldest
        # (ties: smaller customer id); keep ALL matching tickets of those customers.
        rows = initial.execute(
            f"""WITH m AS ({matching_sql}),
                    chosen AS (SELECT customer_id, MIN(created_at) AS oldest FROM m
                               GROUP BY customer_id ORDER BY oldest, customer_id LIMIT :n)
                SELECT * FROM m WHERE customer_id IN (SELECT customer_id FROM chosen)""",
            {**args, "n": at_most["n"]},
        ).fetchall()

    return Targets(
        unit=unit,
        # matching customers = customers owning at least one (remaining) matching ticket
        customer_ids=sorted({r["customer_id"] for r in rows}),
        ticket_ids=sorted(r["id"] for r in rows),
    )
