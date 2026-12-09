"""Tier B held-out split: primitive pairs the model never sees together in training.

What Tier B is:
    Tier B tests whether the model can handle primitive combinations it has NEVER seen in training.
    We pick a few PAIRS of primitives. Any combination that contains a held-out pair (both primitives
    of the pair) is held out: it is never used for training, only for Tier B evaluation. Each primitive
    on its own still appears in training; only the pairing is new at test time.

Rules:
    - The pairs were chosen BEFORE any training data was generated (2026-12-08) and must never be
      changed after looking at results, otherwise Tier B is no longer a clean held-out test.
    - The generator takes `is_held_out` as its `exclude` argument, so it refuses to emit these
      combinations for training.

Why these three pairs (one of each kind of combining; see docs/decision_log.md):
    ("tier", "add_note")                 filter + action: the tier lives on the customer, the note goes on
                                         the ticket, so the agent must carry a customer fact back to tickets.
    ("update_status", "skip_contacted")  action + constraint: the skip rule is about customers (emails sent),
                                         the action is about tickets.
    ("age", "no_clash")                  filter + constraint: reasoning about ticket dates and about free
                                         calendar time in the same task.
    Together they hold out 326 of 1020 combinations (32%); every primitive keeps about half or more of
    its training combinations.
"""

HELD_OUT_PAIRS: list[tuple[str, str]] = [
    ("tier", "add_note"),
    ("update_status", "skip_contacted"),
    ("age", "no_clash"),
]


def is_held_out(combo) -> bool:
    """True if `combo` (a set of primitive names) contains both primitives of any held-out pair."""
    return any(a in combo and b in combo for a, b in HELD_OUT_PAIRS)
