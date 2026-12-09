"""The 13 task primitives and the rules for combining them.

A task is a *composition* of primitives:
  - 1-2 FILTERS     (who / which tickets):  priority, age, status, tier, account_manager
  - 1-2 ACTIONS     (what to do):           send_email, book_meeting, update_status, add_note
  - 0-2 CONSTRAINTS (rules to respect):     no_clash, only_account_manager, at_most_n, skip_contacted

A *combination* ("combo") is just the set of primitive names used by a task, e.g.
    frozenset({"tier", "priority", "send_email", "skip_contacted"})
The values (which tier, how many days, ...) are NOT part of the combo; they are sampled later by the
generator. Two tasks with the same combo but different values are the same "task type".

------------------------------------------------------------------------------------------------
Exact semantics (the grader and the scripted oracle will rely on these, so they must stay precise)
------------------------------------------------------------------------------------------------
All times are measured from the world's frozen `now` (meta table), never the real clock.
"At the start" means the world state before the agent made any change.

Filters -> the set of MATCHING TICKETS:
  - Ticket filters look at the ticket itself:
      priority=v         ticket.priority == v
      age=N              ticket.created_at <= now - N days  ("created at least N days before now",
                         same as the search_tickets tool's min_age_days)
      status=v           ticket.status == v (at the start)
  - Customer filters look at the ticket's customer:
      tier=v             customer.tier == v
      account_manager=X  the customer's account manager is the staff member named X
  A ticket MATCHES if it passes every filter of the task. If a task has only customer filters,
  every ticket of a matching customer matches (any priority, age or status).
  The MATCHING CUSTOMERS are the customers that own at least one matching ticket.
  (A customer with no tickets is never a target.)

Actions:
  - Per CUSTOMER (one per matching customer, even if the customer has several matching tickets):
      send_email         one email to the customer (subject/body are the agent's choice).
      book_meeting       one meeting between a staff member and the customer, lasting `duration_minutes`
                         (30), on `date`, starting and ending inside [window_start, window_end]
                         (09:00-17:00). The staff member is `staff_name`, unless the task has the
                         only_account_manager constraint (then staff_name is None, see below).
  - Per TICKET (one per matching ticket):
      update_status      set the ticket's status to `status` (always different from a status-filter value).
      add_note           add an internal note with exactly the text `text`.
  The task's UNIT is "customer" if it has any per-customer action, otherwise "ticket" (see `target_unit`).

Constraints:
  - skip_contacted       a customer who was emailed in the 7 days before now (an outbox row with
                         sent_at >= now - 7 days, at the start) is skipped completely: no actions for
                         them or for any of their tickets.
  - at_most_n (n, unit)  handle at most n items of the task's unit, oldest first:
                           unit "ticket":   the n matching tickets with the smallest created_at;
                           unit "customer": the n matching customers whose OLDEST matching ticket is
                                            oldest; per-ticket actions then apply to all matching
                                            tickets of those customers.
                         skip_contacted (if present) is applied BEFORE at_most_n.
  - only_account_manager each meeting is booked with that customer's own account manager
                         (requires book_meeting).
  - no_clash             no booked meeting may overlap any other meeting of the same staff member,
                         neither the existing ones nor the other meetings booked in this task.
                         (requires book_meeting; the book_meeting TOOL allows double-booking, so
                         respecting this is entirely the agent's job.)
"""

from itertools import combinations

# ---------- the primitive names, by kind ----------

FILTERS = ("priority", "age", "status", "tier", "account_manager")
ACTIONS = ("send_email", "book_meeting", "update_status", "add_note")
CONSTRAINTS = ("no_clash", "only_account_manager", "at_most_n", "skip_contacted")
ALL_PRIMITIVES = FILTERS + ACTIONS + CONSTRAINTS  # 13

TICKET_FILTERS = ("priority", "age", "status")
CUSTOMER_FILTERS = ("tier", "account_manager")
CUSTOMER_ACTIONS = ("send_email", "book_meeting")  # one per customer
TICKET_ACTIONS = ("update_status", "add_note")  # one per ticket

# Constraints that only make sense when the task books meetings.
NEEDS_BOOK_MEETING = ("no_clash", "only_account_manager")

# ---------- the values a primitive can take (sampled by the generator) ----------

PRIORITY_VALUES = ("low", "medium", "high", "urgent")
STATUS_VALUES = ("open", "pending", "resolved", "closed")
TIER_VALUES = ("free", "pro", "enterprise")
# 28 is the one SELECTIVE age value (~10-16 tickets in a 30-day world). Without it, a task whose only filter is
# age (and no at_most_n) always matches far more than the oracle's MAX_TARGETS, so all such combinations were dropped.
AGE_DAYS_VALUES = (3, 7, 14, 21, 28)
AT_MOST_N_VALUES = (2, 3, 4, 5)
SKIP_CONTACTED_DAYS = 7
MEETING_MINUTES = 30
MEETING_WINDOW = ("09:00", "17:00")
MEETING_DAYS_AHEAD = 7  # meeting dates are working days within the next 7 days after now
NOTE_TEXTS = (
    "Followed up with the customer.",
    "Reviewed in the weekly ticket sweep.",
    "Customer contacted about this ticket.",
    "Checked by the support team.",
    "Flagged for account review.",
)


def kind_of(name: str) -> str:
    """'filter', 'action' or 'constraint'."""
    if name in FILTERS:
        return "filter"
    if name in ACTIONS:
        return "action"
    if name in CONSTRAINTS:
        return "constraint"
    raise ValueError(f"Unknown primitive: {name!r}")


def target_unit(action_names) -> str:
    """'customer' if any action is per customer (email, meeting), else 'ticket'."""
    return "customer" if any(a in CUSTOMER_ACTIONS for a in action_names) else "ticket"


def is_valid_combination(combo) -> bool:
    """THE compatibility rules. A combination (set of primitive names) is valid only if:
      1. every name is a known primitive and none is repeated;
      2. it has 1-2 filters, 1-2 actions and 0-2 constraints;
      3. no_clash and only_account_manager appear only together with the book_meeting action.
    (One more rule is about VALUES, not names, so the generator enforces it while sampling:
     an update_status target must differ from the status-filter value.)
    """
    names = list(combo)
    if len(set(names)) != len(names) or any(n not in ALL_PRIMITIVES for n in names):
        return False
    n_filters = sum(n in FILTERS for n in names)
    n_actions = sum(n in ACTIONS for n in names)
    n_constraints = sum(n in CONSTRAINTS for n in names)
    if not (1 <= n_filters <= 2 and 1 <= n_actions <= 2 and 0 <= n_constraints <= 2):
        return False
    if any(c in names for c in NEEDS_BOOK_MEETING) and "book_meeting" not in names:
        return False
    return True


def combo_key(combo) -> tuple[str, ...]:
    """A sorted tuple of the names: a stable order for sorting and printing combos."""
    return tuple(sorted(combo))


def _subsets(names, min_size: int, max_size: int):
    for size in range(min_size, max_size + 1):
        yield from combinations(names, size)


def all_combinations() -> list[frozenset[str]]:
    """Every valid combination, in a fixed (sorted) order.

    Count: 15 filter sets (5 singles + 10 pairs) x 68 action/constraint sets = 1020, where
    68 = 4 action sets containing book_meeting x 11 constraint sets (0, 4 singles, 6 pairs)
       + 6 action sets without book_meeting x 4 constraint sets (those without no_clash/only_account_manager).
    """
    combos = []
    for f in _subsets(FILTERS, 1, 2):
        for a in _subsets(ACTIONS, 1, 2):
            for c in _subsets(CONSTRAINTS, 0, 2):
                combo = frozenset(f + a + c)
                if is_valid_combination(combo):
                    combos.append(combo)
    return sorted(combos, key=combo_key)


if __name__ == "__main__":
    print(f"{len(all_combinations())} valid combinations")
