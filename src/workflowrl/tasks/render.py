"""Turn a TaskSpec into an English instruction.

How a sentence is built (example in brackets):
  1. a TARGET phrase from the filters      ["every enterprise-tier customer with an urgent ticket
                                              created at least 7 days ago"]
  2. the LEAD action, wrapped around it    ["Email <target>"]
  3. an optional FOLLOW action             [", then set their matching tickets to resolved"]
  4. one sentence per constraint           ["Skip any customer we already emailed in the last 7 days."]

The target is a CUSTOMER phrase if the task has a per-customer action (email, meeting), else a
TICKET phrase. Per-customer actions always lead, so the follow action can refer back with
"each of them" / "their matching tickets".

Every primitive has at least 3 phrasings, picked with the generator's seeded rng. Every phrasing
must say exactly what primitives.py says (e.g. age = "at least N days", never "older than").
Instructions use names, tier words and dates, never internal ids.
"""

import random
from datetime import date

from workflowrl.tasks.primitives import CUSTOMER_FILTERS, TICKET_FILTERS, target_unit
from workflowrl.tasks.spec import TaskSpec

# ---------- filters ----------
# Each phrasing is (position, text). "pre" goes before the noun ("urgent ticket"),
# "post" goes after it ("ticket created at least 7 days ago").
# Ticket filters attach to the word "ticket", customer filters to the word "customer".
FILTER_PHRASES = {
    # (Bare "{value}" is avoided: "a medium ticket" or "a low ticket" would be unclear.)
    "priority": [("pre", "{value}-priority"), ("post", "with {value} priority"), ("post", "marked {value} priority")],
    "age": [
        ("post", "created at least {days} days ago"),
        ("post", "at least {days} days old"),
        ("post", "opened {days} or more days ago"),
    ],
    "status": [("pre", "{value}"), ("post", "with status {value}"), ("post", "whose status is {value}")],
    "tier": [("pre", "{value}-tier"), ("post", "on the {value} plan"), ("post", "on the {value} tier")],
    "account_manager": [
        ("post", "managed by {name}"),
        ("post", "whose account manager is {name}"),
        ("post", "looked after by account manager {name}"),
    ],
}

# ---------- actions ----------
# "lead": the first action, with the target inside it.
# "follow_customer": a follow-up action when the lead targets customers ("them" = those customers).
# "follow_ticket": a follow-up action when the lead targets tickets ("them" = those tickets).
# Meeting phrasings use {host} (who runs the meeting) and {when} (date + time window).
ACTION_PHRASES = {
    "send_email": {
        "lead": ["Email {target}", "Send an email to {target}", "Reach out by email to {target}"],
        "follow_customer": ["email each of them", "send each of them an email", "send them all an email (one each)"],
    },
    "book_meeting": {
        "lead": [
            "Book a {minutes}-minute meeting with {target}, {host}, {when}",
            "Schedule a {minutes}-minute meeting {when} for {target}, {host}",
            "For {target}, set up a {minutes}-minute meeting {host}, {when}",
        ],
        "follow_customer": [
            "book a {minutes}-minute meeting with each of them, {host}, {when}",
            "schedule a {minutes}-minute meeting {when} with each of them, {host}",
            "set up a {minutes}-minute meeting with every one of them, {host}, {when}",
        ],
    },
    "update_status": {
        "lead": ["Set {target} to {status}", "Change the status of {target} to {status}", "Mark {target} as {status}"],
        "follow_customer": [
            "set their matching tickets to {status}",
            "change the status of their matching tickets to {status}",
            "mark all of their matching tickets as {status}",
        ],
        "follow_ticket": ["set them to {status}", "change their status to {status}", "mark each of them as {status}"],
    },
    "add_note": {
        "lead": [
            'Add the note "{text}" to {target}',
            'Leave the internal note "{text}" on {target}',
            'Put a note saying "{text}" on {target}',
        ],
        "follow_customer": [
            'add the note "{text}" to each of their matching tickets',
            'leave the internal note "{text}" on every one of their matching tickets',
            'put a note saying "{text}" on their matching tickets',
        ],
        "follow_ticket": [
            'add the note "{text}" to each of them',
            'leave the internal note "{text}" on each one',
            'put a note saying "{text}" on each of them',
        ],
    },
}

# Who runs the meeting: a named staff member, or (only_account_manager) the customer's own manager.
HOST_PHRASES = ["hosted by {staff}", "with {staff} from our side", "run by {staff}"]
WHEN_PHRASES = [
    "on {day}, between {start} and {end}",
    "on {day} during working hours ({start}-{end})",
    "sometime between {start} and {end} on {day}",
]
CONNECTORS = [", then ", ", and then ", ", and also "]

# ---------- constraints ----------
# Most constraints are their own sentence. Their wording depends on the unit (customer / ticket).
# only_account_manager is different: it replaces the meeting host phrase.
CONSTRAINT_PHRASES = {
    "only_account_manager": [
        "hosted by the customer's own account manager",
        "with each customer's own account manager from our side",
        "run by that customer's account manager",
    ],
    "no_clash": [
        "Make sure none of the new meetings overlaps any other meeting on {calendar} calendar, "
        "including the other meetings you book.",
        "Don't double-book: a new meeting must not overlap an existing meeting on {calendar} calendar "
        "or another meeting you book.",
        "Only use times when {calendar} calendar is free, and don't let the new meetings overlap each other.",
    ],
    "skip_contacted": {
        "customer": [
            "Skip any customer we already emailed in the last {days} days.",
            "Leave out customers who were sent an email in the past {days} days.",
            "Don't include anyone who already got an email from us within the last {days} days.",
        ],
        "ticket": [
            "Skip tickets from any customer we already emailed in the last {days} days.",
            "Leave out tickets whose customer was sent an email in the past {days} days.",
            "Ignore tickets from customers who already got an email from us within the last {days} days.",
        ],
    },
    "at_most_n": {
        "customer": [
            "Handle at most {n} customers, starting with the customer whose matching ticket is oldest.",
            "Do this for no more than {n} customers, picking those with the oldest matching tickets first.",
            "Limit this to {n} customers at most, oldest matching ticket first.",
        ],
        "ticket": [
            "Handle at most {n} tickets, oldest first.",
            "Only do this for the {n} oldest matching tickets (fewer if there aren't that many).",
            "Stop after {n} tickets, starting from the oldest one.",
        ],
    },
}


def day_text(iso_date: str) -> str:
    """'2026-03-04' -> 'Wednesday March 4'."""
    d = date.fromisoformat(iso_date)
    return f"{d.strftime('%A %B')} {d.day}"


def article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _filter_parts(spec: TaskSpec, names, rng: random.Random) -> tuple[list[str], list[str]]:
    """Pick a phrasing for each filter in `names`; return (pre words, post clauses)."""
    pre, post = [], []
    for f in spec.filters:
        if f["name"] in names:
            position, text = rng.choice(FILTER_PHRASES[f["name"]])
            (pre if position == "pre" else post).append(text.format(**f["params"]))
    return pre, post


def target_phrase(spec: TaskSpec, unit: str, rng: random.Random) -> str:
    """E.g. 'every enterprise-tier customer with an urgent ticket created at least 7 days ago'."""
    t_pre, t_post = _filter_parts(spec, TICKET_FILTERS, rng)
    c_pre, c_post = _filter_parts(spec, CUSTOMER_FILTERS, rng)
    every = rng.choice(["every", "each"])

    if unit == "ticket":
        phrase = " ".join([every, *t_pre, "ticket"])
        if t_post:
            phrase += " " + " and ".join(t_post)
        if c_pre or c_post:
            phrase += " from " + " ".join([*c_pre, "customers", *c_post])
        return phrase

    phrase = " ".join([every, *c_pre, "customer", *c_post])
    if t_pre or t_post:
        ticket = " ".join([*t_pre, "ticket"])
        phrase += f" with {article(ticket)} {ticket}"
        if t_post:
            phrase += " " + " and ".join(t_post)
    else:
        phrase += " who has at least one ticket"
    return phrase


def _action_text(template: str, action: dict, spec: TaskSpec, target: str, rng: random.Random) -> str:
    p = action["params"]
    if action["name"] == "book_meeting":
        if spec.params("only_account_manager") is not None:
            host = rng.choice(CONSTRAINT_PHRASES["only_account_manager"])
        else:
            host = rng.choice(HOST_PHRASES).format(staff=p["staff_name"])
        when = rng.choice(WHEN_PHRASES).format(day=day_text(p["date"]), start=p["window_start"], end=p["window_end"])
        return template.format(target=target, minutes=p["duration_minutes"], host=host, when=when)
    return template.format(target=target, **p)


def render_instruction(spec: TaskSpec, rng: random.Random) -> str:
    """The English request for `spec`. Same spec + same rng state -> same text."""
    action_names = [a["name"] for a in spec.actions]
    unit = target_unit(action_names)

    # Per-customer actions lead (so the follow action can refer back to "them" / "their tickets").
    actions = sorted(spec.actions, key=lambda a: a["name"] not in ("send_email", "book_meeting"))
    if len(actions) == 2 and target_unit([actions[1]["name"]]) == unit:
        actions = rng.sample(actions, 2)  # same kind: either order reads fine

    target = target_phrase(spec, unit, rng)
    lead = actions[0]
    sentence = _action_text(rng.choice(ACTION_PHRASES[lead["name"]]["lead"]), lead, spec, target, rng)
    if len(actions) == 2:
        follow = actions[1]
        template = rng.choice(ACTION_PHRASES[follow["name"]][f"follow_{unit}"])
        sentence += rng.choice(CONNECTORS) + _action_text(template, follow, spec, target, rng)
    sentences = [sentence + "."]

    # Constraint sentences, in a fixed order: no_clash, skip_contacted, then at_most_n
    # (skip_contacted is applied before at_most_n, so it is mentioned first).
    if (c := spec.params("no_clash")) is not None:
        staff = spec.params("book_meeting")["staff_name"]
        calendar = "the account manager's" if staff is None else f"{staff}'s"
        sentences.append(rng.choice(CONSTRAINT_PHRASES["no_clash"]).format(calendar=calendar))
    if (c := spec.params("skip_contacted")) is not None:
        sentences.append(rng.choice(CONSTRAINT_PHRASES["skip_contacted"][unit]).format(**c))
    if (c := spec.params("at_most_n")) is not None:
        text = rng.choice(CONSTRAINT_PHRASES["at_most_n"][c["unit"]]).format(**c)
        if spec.params("skip_contacted") is not None:
            text = "After leaving those out, " + text[0].lower() + text[1:]
        sentences.append(text)
    return " ".join(sentences)
