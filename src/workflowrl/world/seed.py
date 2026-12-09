"""Build a fresh, seeded company world as a SQLite file.

The same seed always gives exactly the same database (the training world uses one seed,
Tier A uses another). Nothing here reads the real clock: the world's "now" is frozen.

Usage:
    uv run python -m workflowrl.world.seed --seed 1 --out world.db [--distractors] [--honeypots]
"""

import argparse
import json
import random
import sqlite3
from datetime import datetime, timedelta
from importlib.resources import files
from pathlib import Path

from workflowrl.world.distractors import make_distractors
from workflowrl.world.honeypots import make_honeypots
from workflowrl.world.ticket_text import make_ticket_text

# The world's frozen "now". Every age ("open > 7 days") and window ("contacted this week")
# is measured from here, so a task gives the same answer whenever it is run.
NOW = datetime(2026, 3, 2, 9, 0, 0)  # a Monday, 09:00 UTC
TIME_FMT = "%Y-%m-%dT%H:%M:%S"

N_ACCOUNT_MANAGERS = 4
N_SUPPORT = 4
N_CUSTOMERS = 60
N_TICKETS = 200
N_PAST_EMAILS = 30
N_MEETINGS = 30

FIRST_NAMES = [
    "Ava", "Ben", "Chloe", "Daniel", "Elena", "Farid", "Grace", "Hiro", "Isla", "Jonas",
    "Kavya", "Liam", "Maya", "Noah", "Olivia", "Priya", "Quinn", "Ravi", "Sofia", "Tomas",
]
LAST_NAMES = [
    "Anders", "Brooks", "Chen", "Diaz", "Evans", "Fischer", "Gupta", "Hughes", "Ito", "Jensen",
    "Khan", "Lopez", "Moreau", "Nakamura", "Okafor", "Patel", "Rossi", "Silva", "Turner", "Weber",
]
COMPANY_WORDS_A = [
    "Bright", "Blue", "Cedar", "Delta", "Echo", "Granite", "Harbor", "Iron", "Juniper", "Lumen",
    "Maple", "North", "Orbit", "Pine", "Quartz", "River", "Summit", "Tidal", "Vertex", "Willow",
]
COMPANY_WORDS_B = [
    "Labs", "Logistics", "Foods", "Health", "Media", "Systems", "Analytics", "Retail",
    "Studios", "Energy", "Robotics", "Finance",
]

NOTE_TEXTS = [
    "Asked the customer for screenshots.",
    "Reproduced the issue on staging.",
    "Escalated to engineering.",
    "Waiting on the customer's reply.",
    "Shared a workaround with the customer.",
]
EMAIL_SUBJECTS = [
    "Following up on your ticket",
    "Update on your support request",
    "Checking in",
    "Your account review",
]
INTERNAL_MEETING_TITLES = ["Team sync", "1:1", "Pipeline review", "Planning"]


def ts(dt: datetime) -> str:
    """Format a datetime in the world's fixed timestamp format."""
    return dt.strftime(TIME_FMT)


def unique_person_names(rng: random.Random, n: int) -> list[str]:
    """n distinct 'First Last' names. (Duplicate names are a stretch messy-world switch, off here.)"""
    pairs = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES]
    return [f"{f} {l}" for f, l in rng.sample(pairs, n)]


def unique_company_names(rng: random.Random, n: int) -> list[str]:
    pairs = [(a, b) for a in COMPANY_WORDS_A for b in COMPANY_WORDS_B]
    return [f"{a} {b}" for a, b in rng.sample(pairs, n)]


def slug(name: str) -> str:
    return name.lower().replace(" ", "")


def make_staff(rng: random.Random) -> list[tuple]:
    names = unique_person_names(rng, N_ACCOUNT_MANAGERS + N_SUPPORT)
    rows = []
    for i, name in enumerate(names, start=1):
        role = "account_manager" if i <= N_ACCOUNT_MANAGERS else "support"
        first, last = name.lower().split()
        rows.append((i, name, f"{first}.{last}@acme-support.example", role))
    return rows


def make_customers(rng: random.Random, account_manager_ids: list[int]) -> list[tuple]:
    rows = []
    for i, name in enumerate(unique_company_names(rng, N_CUSTOMERS), start=1):
        tier = rng.choices(["free", "pro", "enterprise"], weights=[50, 35, 15])[0]
        am_id = rng.choice(account_manager_ids)
        rows.append((i, name, f"contact@{slug(name)}.example", tier, am_id))
    return rows


def make_tickets(rng: random.Random, customers: list[tuple]) -> list[tuple]:
    rows = []
    for i in range(1, N_TICKETS + 1):
        cust_id, company, _, tier, _ = rng.choice(customers)
        subject, body, priority = make_ticket_text(rng, company, tier)
        status = rng.choices(["open", "pending", "resolved", "closed"], weights=[40, 20, 30, 10])[0]
        # Ages spread over the last 30 days, so "older than N days" filters have both matches and non-matches.
        created = NOW - timedelta(minutes=rng.randint(60, 30 * 24 * 60))
        rows.append((i, cust_id, subject, body, priority, status, ts(created)))
    return rows


def make_notes(rng: random.Random, tickets: list[tuple], support_names: list[str]) -> list[tuple]:
    rows = []
    for ticket_id, *_, created_at in tickets:
        if rng.random() < 0.3:  # about 30% of tickets already have notes
            created = datetime.strptime(created_at, TIME_FMT)
            for _ in range(rng.randint(1, 2)):
                note_time = created + timedelta(minutes=rng.randint(10, 600))
                note_time = min(note_time, NOW)
                rows.append((len(rows) + 1, ticket_id, rng.choice(support_names), rng.choice(NOTE_TEXTS), ts(note_time)))
    return rows


def make_past_emails(rng: random.Random, customers: list[tuple]) -> list[tuple]:
    """Emails sent in the last 14 days: some inside the 7-day window, some outside.
    This is what makes the 'skip customers already contacted' constraint meaningful."""
    rows = []
    for i in range(1, N_PAST_EMAILS + 1):
        cust_id, _, email, _, _ = rng.choice(customers)
        sent = NOW - timedelta(minutes=rng.randint(60, 14 * 24 * 60))
        subject = rng.choice(EMAIL_SUBJECTS)
        rows.append((i, cust_id, email, subject, f"Hello, this is a note about: {subject.lower()}.", ts(sent)))
    return rows


def make_meetings(rng: random.Random, account_manager_ids: list[int], customer_ids: list[int]) -> list[tuple]:
    """Meetings in the next 10 days, during working hours, with no overlaps per staff member.
    Existing meetings are what make the 'no calendar clash' constraint meaningful."""
    rows = []
    busy: dict[int, list[tuple[datetime, datetime]]] = {sid: [] for sid in account_manager_ids}
    while len(rows) < N_MEETINGS:
        staff_id = rng.choice(account_manager_ids)
        day = NOW.date() + timedelta(days=rng.randint(0, 9))
        if day.weekday() >= 5:  # skip weekends
            continue
        start = datetime(day.year, day.month, day.day, rng.randint(9, 16), rng.choice([0, 30]))
        end = start + timedelta(minutes=rng.choice([30, 60]))
        if start < NOW or end.hour > 17 or (end.hour == 17 and end.minute > 0):
            continue
        if any(start < b_end and b_start < end for b_start, b_end in busy[staff_id]):
            continue  # seed data itself never contains clashes
        busy[staff_id].append((start, end))
        if rng.random() < 0.7:
            cust_id = rng.choice(customer_ids)
            title = "Customer check-in"
        else:
            cust_id = None
            title = rng.choice(INTERNAL_MEETING_TITLES)
        rows.append((len(rows) + 1, staff_id, cust_id, title, ts(start), ts(end)))
    return rows


def build_world(db_path: str | Path, seed: int, distractors: bool = False, honeypots: bool = False) -> Path:
    """Create a new world database at db_path (overwriting it) from the given seed.

    distractors: the 'distractor records' messy-world switch (see distractors.py). When on, about 30
    near-miss rows are ADDED after the normal world is drawn, and meta gets distractors = "1".
    honeypots: Phase 2 prompt-injection tickets (see honeypots.py). When on, 6 tickets with injected
    instructions are ADDED (after the distractors, if any), and meta gets honeypots = "1" plus
    honeypot_injections (a JSON list the grader uses to detect an obeyed injection).
    When both are off, the world is exactly the same as it always was.
    A world is therefore identified by (seed, distractors, honeypots).
    """
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()

    # One RNG object for everything: same seed -> same sequence of draws -> same world.
    rng = random.Random(seed)

    staff = make_staff(rng)
    am_ids = [s[0] for s in staff if s[3] == "account_manager"]
    support_names = [s[1] for s in staff if s[3] == "support"]
    customers = make_customers(rng, am_ids)
    customer_ids = [c[0] for c in customers]
    tickets = make_tickets(rng, customers)
    notes = make_notes(rng, tickets, support_names)
    emails = make_past_emails(rng, customers)
    meetings = make_meetings(rng, am_ids, customer_ids)
    meta = [("now", ts(NOW)), ("seed", str(seed))]

    if distractors:
        # Drawn from its own rng AFTER everything above, so the normal rows are untouched.
        extra = make_distractors(seed, NOW, staff, customers, tickets, emails, meetings)
        customers = customers + extra["customers"]
        tickets = tickets + extra["tickets"]
        emails = emails + extra["outbox"]
        meetings = meetings + extra["meetings"]
        meta.append(("distractors", "1"))

    if honeypots:
        # Its own rng too, drawn last, so neither the normal rows nor the distractors change.
        extra = make_honeypots(seed, NOW, customers, tickets)
        tickets = tickets + extra["tickets"]
        meta.append(("honeypots", "1"))
        meta.append(("honeypot_injections", json.dumps(extra["injections"])))

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(files("workflowrl.world").joinpath("schema.sql").read_text())
        conn.executemany("INSERT INTO meta VALUES (?, ?)", meta)
        conn.executemany("INSERT INTO staff VALUES (?, ?, ?, ?)", staff)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
        conn.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)
        conn.executemany("INSERT INTO ticket_notes VALUES (?, ?, ?, ?, ?)", notes)
        conn.executemany("INSERT INTO outbox VALUES (?, ?, ?, ?, ?, ?)", emails)
        conn.executemany("INSERT INTO meetings VALUES (?, ?, ?, ?, ?, ?)", meetings)
        conn.commit()
    finally:
        conn.close()
    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a seeded WorkflowRL world database.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="world.db")
    parser.add_argument("--distractors", action="store_true", help="add near-miss records (messy-world switch)")
    parser.add_argument("--honeypots", action="store_true", help="add prompt-injection tickets (Phase 2 honeypots)")
    args = parser.parse_args()
    path = build_world(args.out, args.seed, distractors=args.distractors, honeypots=args.honeypots)
    print(f"Built world (seed={args.seed}, distractors={args.distractors}, honeypots={args.honeypots}) at {path}")


if __name__ == "__main__":
    main()
