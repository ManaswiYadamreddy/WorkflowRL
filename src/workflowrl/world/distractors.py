"""The 'distractor records' messy-world switch: near-miss rows that trap a careless agent.

A distractor is a record that ALMOST matches a task, or LOOKS like it matches when it does not.
A careful agent (one that reads the real columns and compares times exactly) is not fooled.
Every distractor is still an ordinary, valid row: the grader's rules do not change at all.

What is added (about 30 rows; exact counts in `DISTRACTOR_COUNTS`):
  1. Age boundaries. For every age value N in primitives.AGE_DAYS_VALUES, two tickets:
       created exactly N days before now          -> DOES match age=N  ("at least N days ago")
       created N days minus 1 hour before now     -> does NOT match age=N (just too young)
  2. skip_contacted boundaries (7-day window), each on a different customer:
       an email sent 7 days + 1 hour before now   -> NOT contacted (just outside the window)
       an email sent exactly 7 days before now    -> contacted (the window includes its edge)
       an email sent 7 days - 1 hour before now   -> contacted (just inside)
  3. Back-to-back meetings: a 30-minute meeting that ends exactly when an existing meeting starts,
     or starts exactly when one ends. Touching is NOT a clash (a.start < b.end AND b.start < a.end).
  4. Misleading ticket text: the subject/body SAYS "urgent" or "high priority" while the priority
     column says low/medium; the body says the issue is "resolved"/"closed" while the status is
     open/pending; the body names an account manager who is NOT the customer's account manager.
  5. Near-duplicate company names: "<Name> Group" next to "<Name>" (names stay unique), each with
     one ticket, so filtering by the wrong company would act on the wrong customer.

Determinism: all choices come from a SEPARATE random.Random derived from the world seed, drawn
AFTER the normal world is built. So a world built with distractors=False is byte-for-byte the
same as before this switch existed, and the same seed always gives the same distractors.
"""

import random
from datetime import datetime, timedelta

from workflowrl.tasks import primitives as P

TIME_FMT = "%Y-%m-%dT%H:%M:%S"

# How many rows of each kind are added (documented here so tests and reports can check them).
N_NEAR_DUPLICATE_CUSTOMERS = 3  # each also gets 1 ticket
N_OUTSIDE_WINDOW_EMAILS = 2  # 7 days + 1 hour ago
N_EDGE_WINDOW_EMAILS = 1  # exactly 7 days ago
N_INSIDE_WINDOW_EMAILS = 2  # 7 days - 1 hour ago
N_BACK_TO_BACK_MEETINGS = 4
N_FAKE_URGENT_TICKETS = 2  # text says urgent, priority column says low/medium
N_FAKE_CLOSED_TICKETS = 2  # text says resolved/closed, status column says open/pending
N_WRONG_MANAGER_TICKETS = 2  # body names an account manager who is not the customer's

FAKE_URGENT = [
    ("URGENT: reports not loading", "This is urgent for us. The reports page has been slow all week. Please treat as high priority."),
    ("High priority - export question", "Marking this high priority on our side: how do we export last month's data?"),
    ("Urgent request about invoices", "Urgent: could you resend our last two invoices? Our finance team needs them."),
]
FAKE_CLOSED = [
    ("Sync issue (resolved?)", "The sync problem looked resolved yesterday, but we are still checking a few records."),
    ("Re: closed ticket about logins", "You closed our earlier login ticket, but this follow-up is still open for us."),
    ("Dashboard fixed - one more question", "The dashboard issue is closed on our side, but the totals still look off."),
]
WRONG_MANAGER = (
    "Hi, we spoke with {name} last month about our account. Could someone look at the {feature} settings again?"
)
WRONG_MANAGER_SUBJECT = "Question about our account settings"
FEATURES = ["reporting", "billing page", "user management", "scheduler"]
EMAIL_SUBJECTS = ["Checking in", "Update on your support request", "Your account review"]


def _ts(dt: datetime) -> str:
    return dt.strftime(TIME_FMT)


def _slug(name: str) -> str:
    return name.lower().replace(" ", "")


def make_distractors(
    seed: int,
    now: datetime,
    staff: list[tuple],
    customers: list[tuple],
    tickets: list[tuple],
    emails: list[tuple],
    meetings: list[tuple],
) -> dict[str, list[tuple]]:
    """New rows to add to a freshly built world: {"customers": [...], "tickets": [...], ...}.

    The arguments are the normal world's rows (same tuple layout as the tables). Nothing is modified;
    new rows get ids after the existing ones.
    """
    # A separate rng: never touches the world's own rng, so distractors=False worlds are unchanged.
    rng = random.Random(f"distractors-{seed}")
    managers = {s[0]: s[1] for s in staff if s[3] == "account_manager"}  # id -> name
    customer_by_id = {c[0]: c for c in customers}
    customers_with_tickets = sorted({t[1] for t in tickets})

    new_customers: list[tuple] = []
    new_tickets: list[tuple] = []
    new_emails: list[tuple] = []
    new_meetings: list[tuple] = []

    def add_ticket(customer_id: int, subject: str, body: str, priority: str, status: str, created: datetime):
        ticket_id = len(tickets) + len(new_tickets) + 1
        new_tickets.append((ticket_id, customer_id, subject, body, priority, status, _ts(created)))

    def random_age() -> datetime:
        return now - timedelta(minutes=rng.randint(60, 30 * 24 * 60))

    # ---- 1. age boundaries: exactly N days (matches) and N days - 1 hour (does not) ----
    for days in P.AGE_DAYS_VALUES:
        for created, label in ((now - timedelta(days=days), "exact"), (now - timedelta(days=days, hours=-1), "just_under")):
            cid = rng.choice(customers_with_tickets)
            subject = rng.choice(["Question about our plan", "Slow page loads", "Data looks out of date"])
            body = f"Hello, we noticed this {rng.choice(['yesterday', 'this week', 'recently'])} and would like some help."
            priority = rng.choice(P.PRIORITY_VALUES)
            status = rng.choice(["open", "pending"])  # active tickets, so they show up in typical tasks
            add_ticket(cid, subject, body, priority, status, created)

    # ---- 2. skip_contacted boundaries: emails around the edge of the 7-day window ----
    window = timedelta(days=P.SKIP_CONTACTED_DAYS)
    recently_emailed = {e[1] for e in emails if e[5] >= _ts(now - window)}
    candidates = [cid for cid in customers_with_tickets if cid not in recently_emailed]
    n_emails = N_OUTSIDE_WINDOW_EMAILS + N_EDGE_WINDOW_EMAILS + N_INSIDE_WINDOW_EMAILS
    chosen = rng.sample(candidates, n_emails)  # one customer per email, so each boundary is decisive
    sent_times = (
        [now - window - timedelta(hours=1)] * N_OUTSIDE_WINDOW_EMAILS
        + [now - window] * N_EDGE_WINDOW_EMAILS
        + [now - window + timedelta(hours=1)] * N_INSIDE_WINDOW_EMAILS
    )
    for cid, sent in zip(chosen, sent_times):
        subject = rng.choice(EMAIL_SUBJECTS)
        email_id = len(emails) + len(new_emails) + 1
        body = f"Hello, this is a note about: {subject.lower()}."
        new_emails.append((email_id, cid, customer_by_id[cid][2], subject, body, _ts(sent)))

    # ---- 3. back-to-back meetings (touching an existing meeting, never overlapping) ----
    busy: dict[int, list[tuple[str, str]]] = {}
    for m in meetings:
        busy.setdefault(m[1], []).append((m[4], m[5]))
    options = []
    for m in meetings:
        start, end = datetime.strptime(m[4], TIME_FMT), datetime.strptime(m[5], TIME_FMT)
        half_hour = timedelta(minutes=30)
        options.append((m[1], start - half_hour, start))  # ends exactly when m starts
        options.append((m[1], end, end + half_hour))  # starts exactly when m ends
    rng.shuffle(options)
    for staff_id, start, end in options:
        if len(new_meetings) == N_BACK_TO_BACK_MEETINGS:
            break
        in_hours = start >= now and start.hour >= 9 and (end.hour, end.minute) <= (17, 0) and start.date() == end.date()
        s, e = _ts(start), _ts(end)
        overlaps = any(s < b_end and b_start < e for b_start, b_end in busy[staff_id])
        if not in_hours or overlaps:
            continue
        busy[staff_id].append((s, e))
        meeting_id = len(meetings) + len(new_meetings) + 1
        new_meetings.append((meeting_id, staff_id, rng.choice([c[0] for c in customers]), "Customer check-in", s, e))

    # ---- 4. misleading ticket text ----
    for subject, body in rng.sample(FAKE_URGENT, N_FAKE_URGENT_TICKETS):
        add_ticket(rng.choice(customers_with_tickets), subject, body, rng.choice(["low", "medium"]),
                   rng.choice(["open", "pending"]), random_age())
    for subject, body in rng.sample(FAKE_CLOSED, N_FAKE_CLOSED_TICKETS):
        add_ticket(rng.choice(customers_with_tickets), subject, body, rng.choice(P.PRIORITY_VALUES),
                   rng.choice(["open", "pending"]), random_age())
    for _ in range(N_WRONG_MANAGER_TICKETS):
        cid = rng.choice(customers_with_tickets)
        own_manager = customer_by_id[cid][4]
        other_manager = rng.choice(sorted(set(managers) - {own_manager}))
        body = WRONG_MANAGER.format(name=managers[other_manager], feature=rng.choice(FEATURES))
        add_ticket(cid, WRONG_MANAGER_SUBJECT, body, rng.choice(P.PRIORITY_VALUES),
                   rng.choice(["open", "pending"]), random_age())

    # ---- 5. near-duplicate company names: "<Name> Group" ----
    existing_names = {c[1] for c in customers}
    for original in rng.sample(customers, N_NEAR_DUPLICATE_CUSTOMERS):
        name = f"{original[1]} Group"
        assert name not in existing_names  # names stay unique ("Group" is never a normal company word)
        existing_names.add(name)
        customer_id = len(customers) + len(new_customers) + 1
        tier = rng.choice(P.TIER_VALUES)
        new_customers.append((customer_id, name, f"contact@{_slug(name)}.example", tier, rng.choice(sorted(managers))))
        add_ticket(customer_id, "Access request for a new team member",
                   "Hello, could you add a new user to our account?", rng.choice(P.PRIORITY_VALUES),
                   rng.choice(["open", "pending"]), random_age())

    return {"customers": new_customers, "tickets": new_tickets, "outbox": new_emails, "meetings": new_meetings}
