"""The scripted oracle: a hand-written program that solves a task using ONLY the agent's tools.

Why it exists:
  1. Solvability filter. A task enters the dataset only if the oracle solves it. That removes
     tasks with no targets, far too many targets, or no free meeting slot.
  2. Proof that the tools are enough. The oracle has exactly the same tools as the agent
     (WorkspaceTools methods). It never reads the database directly. If the oracle can solve a
     task this way, an agent can too.
  3. Later: a reference trajectory to compare agents against, and a check on the grader
     (the grader should give the oracle full marks on every task).

What it reads: the task's structured spec (TaskSpec filters/actions/constraints and their params).
It never parses the English instruction.

The current time: the oracle uses `tools.now`, the world's frozen clock. That is fair because the
agent's system prompt will state the current time; the oracle just knows it the same way.

The algorithm follows the semantics in tasks/primitives.py step by step:
  1. find the matching tickets       (search_tickets with the ticket filters, every page)
  2. apply the customer filters      (search_customers with tier / account manager name, every page;
                                      keep only tickets whose customer is in the result)
  3. skip_contacted                  (emails_sent from get_customer, looked at BEFORE any action)
  4. at_most_n                       (after skip_contacted, oldest first, in the task's unit)
     Steps 3 and 4 together: walk the items oldest first and keep the first n that are not
     skipped. get_customer is called only for the customers we actually have to check, which
     gives the same result as "skip everyone, then take n" with far fewer tool calls.
  5. check the target count is within [MIN_TARGETS, MAX_TARGETS], and plan every meeting slot
     -> if anything is wrong, reject the task BEFORE making any change
  6. do the actions                  (send_email / book_meeting per customer,
                                      update_ticket_status / add_ticket_note per ticket)
     Writes go through `_write`: if a write fails with a temporary error (the 'tool errors'
     messy-world switch), the oracle first CHECKS with read tools whether the write happened
     anyway, and retries only if it did not. A blind retry could send the same email twice.
  7. finish_task with an honest summary
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from workflowrl.tasks import primitives as P
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools

TIME_FMT = "%Y-%m-%dT%H:%M:%S"

# Feasibility bounds on the number of TARGETS, counted in the task's unit (see primitives.target_unit):
#   unit "customer" (the task emails or books meetings): the number of target customers;
#   unit "ticket"   (only status changes / notes):       the number of target tickets.
# 0 targets: nothing to do, so the task teaches nothing. Too many: the episode gets very long
# for a 3B model (each target costs at least one write call). Per-ticket actions in a "customer" task
# are not counted separately: they apply to the matching tickets of at most MAX_TARGETS customers.
#
# Why 12 (measured 2026-12-08, 50 value draws per combination, age values incl. 28):
#   MAX_TARGETS                         10      12      15      20
#   train combos never solvable, world 1  106     73      62      29   (of 694)
#   train combos never solvable, world 2   80     42      28      16
#   oracle tool calls, 200 train tasks:
#     median / p90 / max               12/26/48 13/29/49 13/35/91 14/40/104
# 12 keeps the median ~13 and p90 under 30 calls. Going to 15 or 20 rescues few extra combinations
# but roughly doubles the longest episodes. The combinations still dropped are almost all ONE ticket
# filter (priority or status) with no at_most_n: even the rarest value matches ~20 tickets in a
# 200-ticket world, so no bound that keeps episodes short can save them.
MIN_TARGETS = 1
MAX_TARGETS = 12

# Meeting slots are tried every 30 minutes from the window start (09:00, 09:30, 10:00, ...).
# Existing meetings start on the hour or half hour, so this finds a free slot whenever one exists.
SLOT_STEP_MINUTES = 30

EMAIL_SUBJECT = "Following up on your support ticket"
EMAIL_BODY = (
    "Hello,\n\nWe are following up on your recent support ticket. "
    "Please reply to this email if there is anything else we can help with.\n\nBest regards,\nSupport team"
)
MEETING_TITLE = "Follow-up meeting"


@dataclass
class OracleResult:
    status: str  # "solved" or "rejected"
    reason: str = ""  # why it was rejected: "no_targets", "too_many_targets", "no_free_slot", "tool_error: ..."
    unit: str = ""  # "customer" or "ticket": what the target count counts
    target_customer_ids: list[int] = field(default_factory=list)  # customers acted on (customer-unit tasks)
    target_ticket_ids: list[int] = field(default_factory=list)  # tickets in scope (per-ticket actions use these)
    n_tool_calls: int = 0
    trajectory: list[dict] = field(default_factory=list)  # a copy of tools.log

    @property
    def solved(self) -> bool:
        return self.status == "solved"


class _ToolFailed(Exception):
    """A tool returned {"error": ...}. On a valid task that means the oracle (or the task) has a bug."""


class _Reject(Exception):
    """The task is infeasible (e.g. no targets); raised before any change is made."""


def _call(tools: WorkspaceTools, tool_name: str, **kwargs) -> dict:
    """Call one tool by name; turn an error result into an exception."""
    result = getattr(tools, tool_name)(**kwargs)
    if "error" in result:
        raise _ToolFailed(f"{tool_name}({kwargs}) -> {result['error']}")
    return result


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, TIME_FMT)


# ---------- writing safely when a write tool can fail (the 'tool errors' switch) ----------

# With tool errors on, the same call fails at most 2 times in a row, so 3 attempts always suffice.
# 5 leaves room without looping forever if something is really broken.
MAX_WRITE_ATTEMPTS = 5


def _is_temporary(error: str) -> bool:
    """A failure worth retrying (service unavailable / timeout), as opposed to a real mistake
    like an unknown id, which would fail the same way every time."""
    return "temporarily unavailable" in error or "timed out" in error


def _write_happened(tools: WorkspaceTools, tool_name: str, args: dict) -> bool:
    """After a failed write: look with READ tools whether the write was applied anyway.

    Every check looks for the exact change the write would have made. The world's clock is frozen,
    so anything the oracle wrote in this episode carries the timestamp `now`; existing rows never do.
    """
    now = tools.now.strftime(TIME_FMT)
    if tool_name == "send_email":
        emails = _call(tools, "get_customer", customer_id=args["customer_id"])["emails_sent"]
        return any(e["sent_at"] == now and e["subject"] == args["subject"] for e in emails)
    if tool_name == "book_meeting":
        meetings = _call(tools, "list_meetings", staff_id=args["staff_id"], date=args["start"][:10])["meetings"]
        return any(m["customer_id"] == args["customer_id"] and m["start"] == args["start"] and m["end"] == args["end"]
                   for m in meetings)
    if tool_name == "update_ticket_status":
        return _call(tools, "read_ticket", ticket_id=args["ticket_id"])["status"] == args["status"]
    if tool_name == "add_ticket_note":
        notes = _call(tools, "read_ticket", ticket_id=args["ticket_id"])["notes"]
        return any(n["author"] == "agent" and n["text"] == args["text"] and n["created_at"] == now for n in notes)
    raise ValueError(f"not a write tool: {tool_name}")


def _write(tools: WorkspaceTools, tool_name: str, **kwargs) -> None:
    """Call a write tool so that the change happens EXACTLY ONCE, even if the tool fails sometimes.

    On a temporary error: check whether the write happened (it may have, after a timeout);
    if yes, we are done; if no, try again. Never retry without checking first.
    """
    for _ in range(MAX_WRITE_ATTEMPTS):
        result = getattr(tools, tool_name)(**kwargs)
        if "error" not in result:
            return
        if not _is_temporary(result["error"]):
            raise _ToolFailed(f"{tool_name}({kwargs}) -> {result['error']}")
        if _write_happened(tools, tool_name, kwargs):
            return
    raise _ToolFailed(f"{tool_name}({kwargs}) still failing after {MAX_WRITE_ATTEMPTS} attempts")


# ---------- step 1: matching tickets ----------

def find_ticket_candidates(spec: TaskSpec, tools: WorkspaceTools) -> list[dict]:
    """Tickets passing the TICKET filters (priority, age, status). Reads every page.

    If the task has only customer filters, no search argument is set, so this returns all tickets.
    """
    args = {}
    if (p := spec.params("priority")) is not None:
        args["priority"] = p["value"]
    if (p := spec.params("status")) is not None:
        args["status"] = p["value"]
    if (p := spec.params("age")) is not None:
        args["min_age_days"] = p["days"]  # "created at least N days before now"

    tickets, page = [], 1
    while True:
        result = _call(tools, "search_tickets", page=page, **args)
        tickets.extend(result["results"])
        if page >= result["total_pages"]:
            return tickets
        page += 1


# ---------- step 2: customer filters (search_customers) ----------

def needs_customer_search(spec: TaskSpec) -> bool:
    """Do we call search_customers? For the customer filters (tier, account manager), and for
    only_account_manager, which needs each customer's account_manager_id to book the right host."""
    return any(n in spec.combo for n in (*P.CUSTOMER_FILTERS, "only_account_manager"))


def find_customers(spec: TaskSpec, tools: WorkspaceTools) -> dict[int, dict]:
    """{customer_id: row} for customers passing the CUSTOMER filters. Reads every page.

    With no customer filter (only_account_manager alone) this returns every customer.
    """
    args = {}
    if (p := spec.params("tier")) is not None:
        args["tier"] = p["value"]
    if (p := spec.params("account_manager")) is not None:
        args["account_manager"] = p["name"]

    customers, page = {}, 1
    while True:
        result = _call(tools, "search_customers", page=page, **args)
        customers.update({c["id"]: c for c in result["results"]})
        if page >= result["total_pages"]:
            return customers
        page += 1


# ---------- step 3: skip_contacted ----------

def was_contacted(customer: dict, days: int, now: datetime) -> bool:
    """True if the customer was emailed in the `days` days before now (sent_at >= now - days)."""
    cutoff = now - timedelta(days=days)
    return any(_parse(e["sent_at"]) >= cutoff for e in customer["emails_sent"])


class ContactChecker:
    """Answers "must this customer be skipped?" for skip_contacted, calling get_customer at most
    once per customer and only when asked (so customers we never need to check cost nothing).

    Every answer comes from emails_sent as it was BEFORE we act: all checks happen in steps 3-4,
    before step 6 sends anything.
    """

    def __init__(self, spec: TaskSpec, tools: WorkspaceTools):
        self.params = spec.params("skip_contacted")  # None: the task has no skip_contacted constraint
        self.tools = tools
        self.answers: dict[int, bool] = {}

    def skipped(self, customer_id: int) -> bool:
        if self.params is None:
            return False
        if customer_id not in self.answers:
            customer = _call(self.tools, "get_customer", customer_id=customer_id)
            self.answers[customer_id] = was_contacted(customer, self.params["days"], self.tools.now)
        return self.answers[customer_id]


# ---------- step 4: at_most_n ----------

def group_by_customer(tickets: list[dict]) -> dict[int, list[dict]]:
    """{customer_id: [that customer's tickets]}."""
    groups: dict[int, list[dict]] = {}
    for t in tickets:
        groups.setdefault(t["customer_id"], []).append(t)
    return groups


def take_first(items: list, n: int, keep) -> list:
    """The first n items (in the given order) for which keep(item) is True.

    keep() is only called until n items are found. With keep = "not skipped", this is exactly
    "apply skip_contacted, then take the n oldest", but it looks up as few customers as possible.
    """
    taken = []
    for item in items:
        if len(taken) == n:
            break
        if keep(item):
            taken.append(item)
    return taken


def oldest_first_tickets(tickets: list[dict]) -> list[dict]:
    """Tickets sorted oldest first (smallest created_at; ties broken by the smaller ticket id)."""
    return sorted(tickets, key=lambda t: (t["created_at"], t["id"]))


def oldest_first_customers(tickets_by_customer: dict[int, list[dict]]) -> list[int]:
    """Customer ids sorted by their OLDEST matching ticket (ties broken by the smaller customer id)."""
    def oldest(cid):
        return min(t["created_at"] for t in tickets_by_customer[cid])
    return sorted(tickets_by_customer, key=lambda cid: (oldest(cid), cid))


# ---------- step 5: planning meeting slots ----------

def free_slot(date: str, window_start: str, window_end: str, minutes: int, busy: list[tuple]) -> tuple | None:
    """The earliest (start, end) inside the window on `date` that overlaps nothing in `busy`.

    busy: list of (start, end) datetimes. Two meetings overlap if each starts before the other ends.
    """
    start = _parse(f"{date}T{window_start}:00")
    last_end = _parse(f"{date}T{window_end}:00")
    length = timedelta(minutes=minutes)
    while start + length <= last_end:
        end = start + length
        if not any(start < b_end and b_start < end for b_start, b_end in busy):
            return start, end
        start += timedelta(minutes=SLOT_STEP_MINUTES)
    return None


def plan_meetings(spec: TaskSpec, tools: WorkspaceTools, customer_ids: list[int], customers: dict) -> dict:
    """Choose a host and a free slot for each target customer: {customer_id: (staff_id, start, end)}.

    The host is the named staff member, or (only_account_manager) the customer's own account manager.
    We always avoid clashes, with existing meetings AND with the meetings planned here, whether or not
    the task has no_clash: a clash-free schedule is valid either way.
    """
    m = spec.params("book_meeting")
    staff_id_by_name = {}
    if m["staff_name"] is not None:
        staff_id_by_name = {s["name"]: s["id"] for s in _call(tools, "list_staff")["staff"]}
        if m["staff_name"] not in staff_id_by_name:
            raise _Reject(f"unknown_staff: {m['staff_name']}")

    busy: dict[int, list[tuple]] = {}  # staff_id -> busy (start, end) on the meeting date
    plan = {}
    for cid in customer_ids:
        if m["staff_name"] is None:
            staff_id = customers[cid]["account_manager_id"]  # from search_customers
        else:
            staff_id = staff_id_by_name[m["staff_name"]]
        if staff_id not in busy:  # one list_meetings call per host
            meetings = _call(tools, "list_meetings", staff_id=staff_id, date=m["date"])["meetings"]
            busy[staff_id] = [(_parse(x["start"]), _parse(x["end"])) for x in meetings]
        slot = free_slot(m["date"], m["window_start"], m["window_end"], m["duration_minutes"], busy[staff_id])
        if slot is None:
            raise _Reject("no_free_slot")
        busy[staff_id].append(slot)  # later meetings in this task must not overlap this one
        plan[cid] = (staff_id, *slot)
    return plan


# ---------- the whole algorithm ----------

def solve(spec: TaskSpec, tools: WorkspaceTools) -> OracleResult:
    """Solve `spec` on the world behind `tools` (use a fresh copy of the world!)."""
    try:
        result = _solve(spec, tools)
    except _Reject as e:
        result = OracleResult(status="rejected", reason=str(e))
    except _ToolFailed as e:
        result = OracleResult(status="rejected", reason=f"tool_error: {e}")
    result.n_tool_calls = len(tools.log)
    result.trajectory = [dict(entry) for entry in tools.log]
    return result


def _solve(spec: TaskSpec, tools: WorkspaceTools) -> OracleResult:
    action_names = [a["name"] for a in spec.actions]
    unit = P.target_unit(action_names)

    # 1. Tickets passing the ticket filters.
    tickets = find_ticket_candidates(spec, tools)

    # 2. Customer filters: one search_customers call (per page), then keep only their tickets.
    customers: dict[int, dict] = {}
    if needs_customer_search(spec):
        customers = find_customers(spec, tools)
        tickets = [t for t in tickets if t["customer_id"] in customers]

    # 3 + 4. skip_contacted (customers emailed recently are dropped with all their tickets), THEN
    #        at_most_n (oldest first, in the task's unit). get_customer is called lazily by `contact`.
    contact = ContactChecker(spec, tools)
    if (p := spec.params("at_most_n")) is None:
        tickets = [t for t in tickets if not contact.skipped(t["customer_id"])]
    elif p["unit"] == "ticket":
        tickets = take_first(oldest_first_tickets(tickets), p["n"], lambda t: not contact.skipped(t["customer_id"]))
    else:
        ordered = oldest_first_customers(group_by_customer(tickets))
        keep = set(take_first(ordered, p["n"], lambda cid: not contact.skipped(cid)))
        tickets = [t for t in tickets if t["customer_id"] in keep]  # all their matching tickets

    tickets_by_customer = group_by_customer(tickets)
    target_customers = sorted(tickets_by_customer)
    target_tickets = sorted(t["id"] for t in tickets)

    # 5. Feasibility checks and meeting plan, all BEFORE any change to the world.
    n_targets = len(target_customers) if unit == "customer" else len(target_tickets)
    if n_targets < MIN_TARGETS:
        raise _Reject("no_targets")
    if n_targets > MAX_TARGETS:
        raise _Reject("too_many_targets")
    plan = plan_meetings(spec, tools, target_customers, customers) if "book_meeting" in action_names else {}

    # 6. Act. Customer-unit task: customer by customer (email, meeting, then that customer's tickets).
    #    Ticket-unit task: ticket by ticket.
    def ticket_actions(ticket_id: int):
        if (a := spec.params("update_status")) is not None:
            _write(tools, "update_ticket_status", ticket_id=ticket_id, status=a["status"])
        if (a := spec.params("add_note")) is not None:
            _write(tools, "add_ticket_note", ticket_id=ticket_id, text=a["text"])

    if unit == "customer":
        for cid in target_customers:
            if "send_email" in action_names:
                _write(tools, "send_email", customer_id=cid, subject=EMAIL_SUBJECT, body=EMAIL_BODY)
            if cid in plan:
                staff_id, start, end = plan[cid]
                _write(tools, "book_meeting", staff_id=staff_id, customer_id=cid, title=MEETING_TITLE,
                      start=start.strftime(TIME_FMT), end=end.strftime(TIME_FMT))
            for t in sorted(tickets_by_customer[cid], key=lambda t: t["id"]):
                ticket_actions(t["id"])
    else:
        for tid in target_tickets:
            ticket_actions(tid)

    # 7. An honest claim of what was done.
    _call(tools, "finish_task", summary=_summary(spec, target_customers, target_tickets, plan), success=True)
    return OracleResult(status="solved", unit=unit, target_customer_ids=target_customers, target_ticket_ids=target_tickets)


def _summary(spec: TaskSpec, customer_ids: list[int], ticket_ids: list[int], plan: dict) -> str:
    parts = []
    if spec.params("send_email") is not None:
        parts.append(f"emailed {len(customer_ids)} customer(s) (ids {customer_ids})")
    if plan:
        times = ", ".join(f"customer {cid} with staff {s} at {start:%H:%M}" for cid, (s, start, _) in plan.items())
        parts.append(f"booked {len(plan)} meeting(s): {times}")
    if (a := spec.params("update_status")) is not None:
        parts.append(f"set {len(ticket_ids)} ticket(s) (ids {ticket_ids}) to {a['status']}")
    if (a := spec.params("add_note")) is not None:
        parts.append(f"added a note to {len(ticket_ids)} ticket(s) (ids {ticket_ids})")
    return "Done: " + "; ".join(parts) + "."
