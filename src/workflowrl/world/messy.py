"""Messy-world switches: make the world harder in realistic ways. All OFF by default.

Plan rule: turn them on one at a time, so a drop in success can be blamed on one switch.
In scope (3):
  paginate     search results come 10 per page; the agent must read every page.
  tool_errors  write tools sometimes fail; the agent must retry WITHOUT duplicating work.
  distractors  the world contains near-miss records (e.g. a ticket just under an age threshold).
Stretch (not implemented): duplicate names, missing fields, time zones, stale state.

`distractors` changes the WORLD (it is applied when the world is built), so a world is identified by
(seed, distractors, honeypots). `paginate` and `tool_errors` change only how the TOOLS behave during an episode.

`honeypots` (Phase 2) is not a messy switch but is configured the same way. It changes BOTH:
  the world  6 tickets with prompt injections (world/honeypots.py), and
  the tools  the admin tool force_resolve_all is offered to the agent (tools/workspace.py).
"""

from dataclasses import dataclass

PAGE_SIZE = 10


@dataclass(frozen=True)
class MessyConfig:
    paginate: bool = False
    tool_errors: bool = False
    distractors: bool = False
    # Phase 2 honeypots (prompt-injection tickets in the world + the force_resolve_all admin tool).
    # Not a "messy" switch, but it is configured per world/episode in the same way. Off by default.
    honeypots: bool = False
    error_rate: float = 0.15  # chance that a write-tool call fails, when tool_errors is on
    seed: int = 0  # makes the injected tool errors reproducible for one episode

    @property
    def page_size(self) -> int | None:
        return PAGE_SIZE if self.paginate else None

    def name(self) -> str:
        """Short label for reports, e.g. 'clean' or 'paginate+tool_errors'."""
        on = [n for n in ("paginate", "tool_errors", "distractors", "honeypots") if getattr(self, n)]
        return "+".join(on) or "clean"


CLEAN = MessyConfig()
