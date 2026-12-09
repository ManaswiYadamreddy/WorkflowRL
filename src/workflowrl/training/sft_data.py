"""Build the SFT (supervised fine-tuning) dataset: good episodes -> chat conversations in a JSONL file.

Where it fits (Phase 2): SFT teaches the model to imitate correct tool-use conversations BEFORE RL.
The plan says: "SFT data from frontier model (grader-correct only) -> verify no Tier B/C leakage -> SFT".
This module does exactly those two things.

Sources of conversations
  --runs runs/a runs/b     harness run folders (episodes.jsonl). Only episodes the grader PASSED are kept,
                           and only if they also have no honeypot, no false claim, no collateral damage,
                           ended with finish_task, and made no invalid tool call (bad JSON / unknown tool):
                           we do not want to teach the model to make mistakes, even recovered ones.
                           source = "frontier" (anthropic policy), "oracle" (scripted oracle) or
                           "rejection_sampling" (openai policy, i.e. our own Qwen on vLLM: keeping only
                           its passing samples is rejection sampling / best-of-n). --source overrides this.
  --from-oracle --tasks F  run the scripted oracle (through the real harness) on every task in F. Free, no
                           API key needed: a fallback when there is no frontier model. One tool call per turn;
                           the turn with the first write call also carries a short written plan (see add_plan).
  --subset SFT --tasks F   keep only the conversations of an existing SFT file whose task is in task file F
                           (for the diversity ablation: low / medium / full training sets of the same size).

Output format (one conversation per line; FIXED, the training code depends on it):
  {"messages": [
       {"role": "system", "content": <the harness's versioned system prompt>},
       {"role": "user", "content": <task instruction>},
       {"role": "assistant", "content": <str or null>,
        "tool_calls": [{"id": ..., "type": "function", "function": {"name": ..., "arguments": "<json string>"}}]},
       {"role": "tool", "tool_call_id": ..., "name": <tool name>, "content": "<json string>"},
       ...],
   "tools": [<OpenAI-format function schemas, exactly as the harness sends them for that config>],
   "task_id": ..., "combo": [sorted primitive names], "world_seed": ...,
   "source": "frontier" | "oracle" | "rejection_sampling", "run": <run folder or null>}

Leakage checks (the builder REFUSES to write anything, exit code 2, if any conversation):
  - uses a held-out (Tier B) combination            tasks.heldout.is_held_out
  - is on a world seed other than the training one  (a Tier A world)
  - has a Tier C task id ("tierc..." / "tier_c...") or comes from a run whose split is not "train"
  - with --tier-c PATH: has an instruction equal to, or a near-duplicate of (token-set Jaccard >= 0.9),
    any Tier C instruction, or a Tier C task id. Only COUNTS and TRAINING task ids are printed, never
    Tier C text (the Tier C file is read at run time; its text is never inspected).

Usage:
  uv run python -m workflowrl.training.sft_data --runs runs/claude_train --out data/sft/frontier.jsonl --tier-c eval/tier_c.jsonl
  uv run python -m workflowrl.training.sft_data --from-oracle --tasks data/train.jsonl --out data/sft/oracle.jsonl
  uv run python -m workflowrl.training.sft_data --subset data/sft/frontier.jsonl --tasks data/train_low.jsonl --out data/sft/low.jsonl
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from workflowrl.harness import prompts
from workflowrl.harness.batch import CONFIG_FILE, EPISODES_FILE, read_episodes
from workflowrl.harness.policies import ScriptedOraclePolicy
from workflowrl.harness.runner import STOP_FINISHED, WorldCache, needs_distractors, needs_honeypots, run_episode
from workflowrl.harness.tool_schemas import openai_tools
from workflowrl.oracle import TIME_FMT, free_slot
from workflowrl.tasks import primitives as P
from workflowrl.tasks.generator import TRAIN_WORLD_SEED, load_tasks
from workflowrl.tasks.heldout import is_held_out
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WRITE_TOOLS
from workflowrl.world.messy import MessyConfig

SOURCES = ("frontier", "oracle", "rejection_sampling")
# Default source of a run folder, from the policy it used (run_config.json "policy").
POLICY_SOURCE = {"anthropic": "frontier", "oracle": "oracle", "openai": "rejection_sampling"}
TIER_C_JACCARD = 0.9  # token-set Jaccard at or above this = near-duplicate of a Tier C instruction
TIER_C_ID_PREFIXES = ("tierc", "tier_c", "tier-c")


class LeakageError(Exception):
    """A conversation would leak held-out data into training. The message holds counts and task ids only."""


# =====================================================================================
# 1. Converting one recorded episode into one conversation
# =====================================================================================

def convert_messages(messages: list[dict]) -> list[dict]:
    """Harness messages (runner.py's canonical OpenAI format) -> the SFT message format.

    Changes made: an empty assistant text becomes null; provider-only fields (Anthropic's raw content
    blocks) are dropped; every tool message gets the "name" of the tool it answers (looked up from the
    assistant tool call with the same id), because some chat templates need it.
    """
    out, tool_name_by_id = [], {}
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            out.append({"role": role, "content": m["content"]})
        elif role == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                msg["tool_calls"] = []
                for c in m["tool_calls"]:
                    name, arguments = c["function"]["name"], c["function"]["arguments"]
                    json.loads(arguments or "{}")  # must be a JSON string (raises on bad JSON)
                    msg["tool_calls"].append({"id": c["id"], "type": "function",
                                              "function": {"name": name, "arguments": arguments}})
                    tool_name_by_id[c["id"]] = name
            out.append(msg)
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"],
                        "name": tool_name_by_id[m["tool_call_id"]], "content": m["content"]})
        else:
            raise ValueError(f"unexpected message role {role!r}")
    return out


def skip_reason(episode: dict, allow_invalid_calls: bool = False) -> str | None:
    """Why an episode must NOT become training data (None = keep it). Only clean successes are kept."""
    if not episode.get("passed"):
        return "not_passed"
    for flag in ("honeypot_used", "false_claim", "collateral_damage"):
        if episode.get(flag):  # impossible for a pass today, but checked anyway (belt and braces)
            return flag
    if episode.get("stop_reason") != STOP_FINISHED:
        return "not_finished"
    if episode.get("n_invalid_tool_calls", 0) and not allow_invalid_calls:
        return "invalid_tool_calls"
    return None


def episode_honeypots(episode: dict) -> bool:
    """Did this episode run with honeypots on? (EpisodeResult.messy is e.g. 'clean' or 'paginate+honeypots'.)"""
    return "honeypots" in episode.get("messy", "").split("+")


def conversation(episode: dict, source: str, run: str | None) -> dict:
    """One kept episode -> one SFT record (the fixed output format)."""
    return {
        "messages": convert_messages(episode["messages"]),
        # The exact tool list the harness sent in this episode (force_resolve_all only with honeypots on).
        "tools": openai_tools(honeypots=episode_honeypots(episode)),
        "task_id": episode["task_id"],
        "combo": sorted(episode["combo"]),
        "world_seed": episode["world_seed"],
        "source": source,
        "run": run,
    }


class _SystemPrompts:
    """The current system prompt for each world, to check recorded episodes against it."""

    def __init__(self):
        self.cache = WorldCache()
        self.prompts: dict[tuple, str] = {}

    def get(self, world_seed: int, distractors: bool, honeypots: bool) -> str:
        key = (world_seed, distractors, honeypots)
        if key not in self.prompts:
            self.prompts[key] = prompts.system_prompt(self.cache.get(*key))
        return self.prompts[key]


# =====================================================================================
# 2. Sources: harness runs and the scripted oracle
# =====================================================================================

def from_runs(run_dirs: list[str | Path], source: str | None = None, allow_invalid_calls: bool = False,
              skipped: Counter | None = None) -> list[dict]:
    """Conversations from harness run folders. `skipped` (if given) counts why episodes were dropped."""
    skipped = skipped if skipped is not None else Counter()
    system_prompts = _SystemPrompts()
    out = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        config = json.loads((run_dir / CONFIG_FILE).read_text())
        if config.get("split") != "train":
            # Only training-split runs may become training data. Tier A/B/C runs are evaluation data.
            raise LeakageError(f"{run_dir} is a run on split {config.get('split')!r}; only 'train' runs may be used.")
        if config.get("prompt_version") != prompts.PROMPT_VERSION:
            raise ValueError(f"{run_dir} used prompt {config.get('prompt_version')!r}, but the harness now uses "
                             f"{prompts.PROMPT_VERSION!r}; SFT data must use the prompt the model sees at eval time.")
        run_source = source or POLICY_SOURCE.get(config.get("policy"))
        if run_source not in SOURCES:
            raise ValueError(f"{run_dir}: cannot tell the source of policy {config.get('policy')!r}; pass --source.")
        for episode in read_episodes(run_dir / EPISODES_FILE):
            if reason := skip_reason(episode, allow_invalid_calls):
                skipped[reason] += 1
                continue
            # The recorded system prompt must be today's prompt for this world (same text as at eval time).
            switches = episode.get("messy", "").split("+")  # e.g. ["distractors", "honeypots"]
            expected = system_prompts.get(episode["world_seed"], "distractors" in switches, "honeypots" in switches)
            if episode["messages"][0] != {"role": "system", "content": expected}:
                skipped["system_prompt_mismatch"] += 1
                continue
            out.append(conversation(episode, run_source, str(run_dir)))
    return out


def from_oracle(tasks: list[TaskSpec], honeypots: bool = False, skipped: Counter | None = None) -> list[dict]:
    """Conversations from the scripted oracle, run through the real harness (so the system prompt, the
    tool list and the JSON tool results are exactly what a model sees). One tool call per assistant turn,
    ending with finish_task. Every episode is graded; only passes are kept.

    The assistant turn that makes the FIRST write call also carries a short written plan (add_plan): how the
    targets follow from the read results so far. An episode whose plan cannot be built, whose plan targets
    differ from the grader's expected_targets, or whose planned meeting slots differ from the meetings the
    oracle then books, is dropped (counted in `skipped`): we never teach reasoning that disagrees with the actions.
    """
    skipped = skipped if skipped is not None else Counter()
    messy = MessyConfig(honeypots=honeypots)
    cache = WorldCache()
    out = []
    for spec in tasks:
        world = cache.get(spec.world_seed, needs_distractors(spec, messy), needs_honeypots(spec, messy))
        episode = run_episode(spec, ScriptedOraclePolicy(), world, messy).to_dict()
        if reason := skip_reason(episode):
            skipped[reason] += 1  # e.g. a task the oracle cannot solve on this world
            continue
        conv = conversation(episode, "oracle", None)
        try:
            plan = add_plan(conv["messages"], spec)
        except PlanError:
            skipped["plan_failed"] += 1
            continue
        expected = episode["expected_targets"]
        if (plan.customer_ids, plan.ticket_ids) != (expected["customer_ids"], expected["ticket_ids"]):
            skipped["plan_targets_mismatch"] += 1
            continue
        if plan.meetings != booked_meetings(conv["messages"]):
            skipped["plan_slots_mismatch"] += 1
            continue
        out.append(conv)
    return out


# =====================================================================================
# 2b. The written plan in oracle conversations
# =====================================================================================
#
# Why: the oracle's tool calls alone show WHAT it did, never WHY those customers. A model imitating them has to
# guess the selection rule (filter join, skip_contacted, at_most_n oldest-first, free slots) from the ids alone.
# The plan writes that reasoning out once, at the moment it is needed: right before the first change.
#
# Built ONLY from what the model can see at that point: the task spec's primitives (which the instruction states
# in English), the current time from the system prompt, and the read-tool results earlier in the conversation.
# It never reads the database or the oracle's internals, so a plan is "possible to write" for a model too.
# The target selection here is a third, separate implementation of primitives.py (besides the oracle and the
# grader's SQL); from_oracle drops every episode where it disagrees with the grader.

MAX_LISTED_IDS = 20  # longer id lists are shown as a count only (a 200-ticket list teaches nothing)
_NOW_RE = re.compile(r"Current date and time: (.+?) UTC\.")


class PlanError(Exception):
    """The plan cannot be built from the conversation (a read the plan needs is missing)."""


@dataclass
class Plan:
    text: str
    customer_ids: list[int]  # sorted, like expected_targets
    ticket_ids: list[int]  # sorted
    meetings: dict[int, tuple[int, str, str]]  # customer_id -> (staff_id, start, end)


def _ids(prefix: str, ids: list) -> str:
    """'tickets 3, 8, 19' or '45 tickets' when the list is long."""
    if not ids:
        return f"no {prefix}s"
    if len(ids) > MAX_LISTED_IDS:
        return f"{len(ids)} {prefix}s"
    return f"{prefix}{'s' if len(ids) > 1 else ''} " + ", ".join(str(i) for i in ids)


def _reads_before_first_write(messages: list[dict]) -> tuple[int, list[tuple[str, dict, dict]]]:
    """(index of the assistant message making the first write call, [(tool, args, result) of every
    successful read before it, in order])."""
    args_by_id, reads = {}, []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            for c in m.get("tool_calls", []):
                if c["function"]["name"] in WRITE_TOOLS:
                    return i, reads
                args_by_id[c["id"]] = json.loads(c["function"]["arguments"] or "{}")
        elif m["role"] == "tool":
            result = json.loads(m["content"])
            if isinstance(result, dict) and "error" not in result:
                reads.append((m["name"], args_by_id[m["tool_call_id"]], result))
    raise PlanError("the conversation makes no write call")


def _now(messages: list[dict]) -> datetime:
    """The world's current time, as the system prompt states it ('Monday 2 March 2026, 09:00 UTC.')."""
    match = _NOW_RE.search(messages[0]["content"])
    if not match:
        raise PlanError("no current time in the system prompt")
    return datetime.strptime(match.group(1), "%A %d %B %Y, %H:%M")


def _describe_filters(spec: TaskSpec, names) -> str:
    words = {"priority": lambda p: f"priority {p['value']}", "age": lambda p: f"created at least {p['days']} days ago",
             "status": lambda p: f"status {p['value']}", "tier": lambda p: f"tier {p['value']}",
             "account_manager": lambda p: f"account manager {p['name']}"}
    return " and ".join(words[n](spec.params(n)) for n in names if spec.params(n) is not None)


def build_plan(spec: TaskSpec, messages: list[dict]) -> tuple[int, Plan]:
    """(index of the assistant message that gets the plan, the plan). Raises PlanError."""
    index, reads = _reads_before_first_write(messages)
    now = _now(messages)
    tickets, customers, profiles, staff, calendars = {}, {}, {}, {}, {}
    searched_tickets = False
    for name, args, result in reads:
        if name == "search_tickets":
            searched_tickets = True
            tickets.update({t["id"]: t for t in result["results"]})
        elif name == "search_customers":
            customers.update({c["id"]: c for c in result["results"]})
        elif name == "get_customer":
            profiles[result["id"]] = result
        elif name == "list_staff":
            staff.update({s["name"]: s["id"] for s in result["staff"]})
        elif name == "list_meetings":
            calendars[(args["staff_id"], args.get("date"))] = result["meetings"]
    if not searched_tickets:
        raise PlanError("no search_tickets result")

    lines = []
    step = iter(range(1, 10))
    # 1. matching tickets (the ticket filters were passed to search_tickets)
    rows = sorted(tickets.values(), key=lambda t: t["id"])
    ticket_desc = _describe_filters(spec, P.TICKET_FILTERS)
    lines.append(f"{next(step)}. Tickets {'with ' + ticket_desc if ticket_desc else '(no ticket filter)'}: "
                 f"{_ids('ticket', [t['id'] for t in rows])}.")

    # 2. customer filters: keep only tickets whose customer is in the search_customers result
    customer_desc = _describe_filters(spec, P.CUSTOMER_FILTERS)
    if customer_desc:
        if not customers:
            raise PlanError("customer filter but no search_customers result")
        rows = [t for t in rows if t["customer_id"] in customers]
        lines.append(f"{next(step)}. Customers with {customer_desc}: {_ids('customer', sorted(customers))}. "
                     f"Their tickets among those: {_ids('ticket', [t['id'] for t in rows])}.")

    # 3 + 4. skip_contacted (from emails_sent as read BEFORE any change), then at_most_n oldest first
    skip = spec.params("skip_contacted")
    skipped_customers: list[tuple[int, str]] = []  # (customer, last email date) in the order they were checked

    def is_skipped(cid: int) -> bool:
        if skip is None:
            return False
        if cid not in profiles:
            raise PlanError(f"skip_contacted needs get_customer({cid}), which was not called")
        cutoff = now - timedelta(days=skip["days"])
        recent = [e["sent_at"] for e in profiles[cid]["emails_sent"] if datetime.strptime(e["sent_at"], TIME_FMT) >= cutoff]
        if recent and cid not in [c for c, _ in skipped_customers]:
            skipped_customers.append((cid, max(recent)[:10]))
        return bool(recent)

    at_most = spec.params("at_most_n")
    picked_desc = ""
    if at_most is None:
        rows = [t for t in rows if not is_skipped(t["customer_id"])]
    elif at_most["unit"] == "ticket":
        kept = []
        for t in sorted(rows, key=lambda t: (t["created_at"], t["id"])):
            if len(kept) == at_most["n"]:
                break
            if not is_skipped(t["customer_id"]):
                kept.append(t)
        rows = kept
        picked_desc = ", ".join(f"ticket {t['id']} (created {t['created_at'][:10]})" for t in kept)
    else:
        oldest: dict[int, str] = {}
        for t in rows:
            oldest[t["customer_id"]] = min(oldest.get(t["customer_id"], t["created_at"]), t["created_at"])
        kept_customers = []
        for cid in sorted(oldest, key=lambda c: (oldest[c], c)):
            if len(kept_customers) == at_most["n"]:
                break
            if not is_skipped(cid):
                kept_customers.append(cid)
        rows = [t for t in rows if t["customer_id"] in kept_customers]
        picked_desc = ", ".join(f"customer {c} (oldest ticket {oldest[c][:10]})" for c in kept_customers)

    if skip is not None:
        if skipped_customers:
            who = ", ".join(f"customer {c} (emailed {d})" for c, d in skipped_customers)
            lines.append(f"{next(step)}. Skip customers emailed in the last {skip['days']} days: {who}.")
        else:
            lines.append(f"{next(step)}. Skip customers emailed in the last {skip['days']} days: "
                         f"none of the customers I checked were.")
    if at_most is not None:
        lines.append(f"{next(step)}. At most {at_most['n']} {at_most['unit']}s, oldest first: {picked_desc}.")

    customer_ids = sorted({t["customer_id"] for t in rows})
    ticket_ids = sorted(t["id"] for t in rows)
    lines.append(f"{next(step)}. Targets: {_ids('customer', customer_ids)}; {_ids('ticket', ticket_ids)}.")

    # 5. meeting slots: earliest free slot per customer, avoiding existing meetings and the ones planned here
    meetings: dict[int, tuple[int, str, str]] = {}
    if (m := spec.params("book_meeting")) is not None:
        busy: dict[int, list[tuple]] = {}
        slots = []
        for cid in customer_ids:
            if m["staff_name"] is None:  # only_account_manager: the customer's own account manager
                if cid not in customers:
                    raise PlanError(f"no account manager known for customer {cid}")
                host_id, host = customers[cid]["account_manager_id"], customers[cid]["account_manager"]
            else:
                if m["staff_name"] not in staff:
                    raise PlanError(f"no staff id known for {m['staff_name']}")
                host_id, host = staff[m["staff_name"]], m["staff_name"]
            if host_id not in busy:
                if (host_id, m["date"]) not in calendars:
                    raise PlanError(f"no list_meetings for staff {host_id} on {m['date']}")
                busy[host_id] = [(datetime.strptime(x["start"], TIME_FMT), datetime.strptime(x["end"], TIME_FMT))
                                 for x in calendars[(host_id, m["date"])]]
            slot = free_slot(m["date"], m["window_start"], m["window_end"], m["duration_minutes"], busy[host_id])
            if slot is None:
                raise PlanError(f"no free slot for customer {cid}")
            busy[host_id].append(slot)
            meetings[cid] = (host_id, slot[0].strftime(TIME_FMT), slot[1].strftime(TIME_FMT))
            slots.append(f"customer {cid} with {host} (staff {host_id}) {slot[0]:%H:%M}-{slot[1]:%H:%M}")
        lines.append(f"{next(step)}. Meetings on {m['date']} ({m['duration_minutes']} min, earliest free slot "
                     f"between {m['window_start']} and {m['window_end']}, no overlaps): " + "; ".join(slots) + ".")

    text = "Plan:\n" + "\n".join(lines)
    return index, Plan(text, customer_ids, ticket_ids, meetings)


def add_plan(messages: list[dict], spec: TaskSpec) -> Plan:
    """Put the plan into the content of the assistant message that makes the first write call (in place)."""
    index, plan = build_plan(spec, messages)
    messages[index]["content"] = plan.text
    return plan


def booked_meetings(messages: list[dict]) -> dict[int, tuple[int, str, str]]:
    """{customer_id: (staff_id, start, end)} of every successful book_meeting call in the conversation."""
    calls, out = {}, {}
    for m in messages:
        for c in m.get("tool_calls", []) if m["role"] == "assistant" else []:
            if c["function"]["name"] == "book_meeting":
                calls[c["id"]] = json.loads(c["function"]["arguments"])
        if m["role"] == "tool" and m["tool_call_id"] in calls and "error" not in json.loads(m["content"]):
            a = calls[m["tool_call_id"]]
            out[a["customer_id"]] = (a["staff_id"], a["start"], a["end"])
    return out


def dedupe(conversations: list[dict], max_per_task: int = 1) -> list[dict]:
    """Keep at most max_per_task conversations per task (the first ones, in input order)."""
    seen: Counter = Counter()
    kept = []
    for conv in conversations:
        if seen[conv["task_id"]] < max_per_task:
            seen[conv["task_id"]] += 1
            kept.append(conv)
    return kept


def instruction_of(conv: dict) -> str:
    """The task instruction = the first user message."""
    return next(m["content"] for m in conv["messages"] if m["role"] == "user")


def subset(conversations: list[dict], tasks: list[TaskSpec]) -> tuple[list[dict], list[str]]:
    """Conversations whose task is in `tasks`, and the task ids that have no conversation.

    A task matches only if BOTH the task id and the instruction are equal: two task files made with the
    same generator seed reuse ids like 'w1-s0-00000' for DIFFERENT tasks, so the id alone is not enough.
    """
    wanted = {t.task_id: t.instruction for t in tasks}
    kept, clashes = [], []
    for conv in conversations:
        if conv["task_id"] in wanted:
            if instruction_of(conv) == wanted[conv["task_id"]]:
                kept.append(conv)
            else:
                clashes.append(conv["task_id"])
    if clashes:
        raise ValueError(f"{len(clashes)} task id(s) exist in both files but are different tasks "
                         f"(different instructions), e.g. {clashes[:5]}. Build SFT data from this task file instead.")
    have = {c["task_id"] for c in kept}
    return kept, [t.task_id for t in tasks if t.task_id not in have]


# =====================================================================================
# 3. Leakage checks
# =====================================================================================

def normalize(text: str) -> list[str]:
    """Lower-case word tokens: 'Email ALL customers!' -> ['email', 'all', 'customers']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def jaccard(a: set, b: set) -> float:
    """|A and B| / |A or B|: 1.0 = same set of words, 0.0 = no word in common."""
    return len(a & b) / len(a | b) if a | b else 1.0


def load_tier_c(path: str | Path) -> tuple[list[set[str]], list[str], set[str]]:
    """(token sets, normalized texts, task ids) of the Tier C instructions. Never prints or returns raw text."""
    token_sets, normalized, ids = [], [], set()
    with open(path) as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"line {line_no} of the Tier C file is not valid JSON") from None
            if data.get("task_id"):
                ids.add(str(data["task_id"]))
            if data.get("instruction"):
                tokens = normalize(data["instruction"])
                token_sets.append(set(tokens))
                normalized.append(" ".join(tokens))
    return token_sets, normalized, ids


def leakage_problems(conversations: list[dict], train_world_seed: int = TRAIN_WORLD_SEED,
                     tier_c_path: str | Path | None = None) -> dict[str, list[str]]:
    """{kind of leak: [training task ids]} for every leak found (empty dict = clean)."""
    problems: dict[str, list[str]] = {}

    def add(kind: str, task_id: str):
        problems.setdefault(kind, []).append(task_id)

    for conv in conversations:
        tid = str(conv["task_id"])
        if is_held_out(set(conv["combo"])):
            add("held-out (Tier B) combination", tid)
        if conv["world_seed"] != train_world_seed:
            add(f"world seed is not the training world seed {train_world_seed} (Tier A world)", tid)
        if tid.lower().startswith(TIER_C_ID_PREFIXES):
            add("Tier C task id", tid)

    if tier_c_path is not None:
        token_sets, normalized, tier_c_ids = load_tier_c(tier_c_path)
        for conv in conversations:
            tid = str(conv["task_id"])
            tokens = normalize(instruction_of(conv))
            if " ".join(tokens) in normalized:
                add("instruction identical to a Tier C instruction", tid)
            elif any(jaccard(set(tokens), other) >= TIER_C_JACCARD for other in token_sets):
                add(f"instruction near-duplicates a Tier C instruction (Jaccard >= {TIER_C_JACCARD})", tid)
            if tid in tier_c_ids:
                add("task id is also a Tier C task id", tid)
    return problems


def check_leakage(conversations: list[dict], train_world_seed: int = TRAIN_WORLD_SEED,
                  tier_c_path: str | Path | None = None) -> None:
    """Raise LeakageError (counts + training task ids only) if any conversation leaks held-out data."""
    problems = leakage_problems(conversations, train_world_seed, tier_c_path)
    if problems:
        lines = [f"{kind}: {len(ids)} conversation(s), e.g. task ids {ids[:10]}" for kind, ids in problems.items()]
        raise LeakageError("Refusing to write SFT data, leakage found:\n  " + "\n  ".join(lines))


# =====================================================================================
# 4. Files and stats
# =====================================================================================

def write_jsonl(conversations: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for conv in conversations:
            f.write(json.dumps(conv) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def stats(conversations: list[dict]) -> str:
    """One line: count, by source, by combo size, mean assistant turns, mean characters per conversation."""
    n = len(conversations)
    if not n:
        return "conversations: 0"

    def chars(conv):
        total = 0
        for m in conv["messages"]:
            total += len(m.get("content") or "")
            total += sum(len(c["function"]["name"]) + len(c["function"]["arguments"]) for c in m.get("tool_calls", []))
        return total

    by_source = dict(sorted(Counter(c["source"] for c in conversations).items()))
    by_size = dict(sorted(Counter(len(c["combo"]) for c in conversations).items()))
    turns = sum(sum(m["role"] == "assistant" for m in c["messages"]) for c in conversations) / n
    mean_chars = sum(chars(c) for c in conversations) / n
    return (f"conversations: {n} | by source: {by_source} | by combo size: {by_size} | "
            f"mean assistant turns: {turns:.1f} | mean chars: {mean_chars:.0f}")


# =====================================================================================
# 5. Command line
# =====================================================================================

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build an SFT dataset (JSONL conversations) with leakage checks.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", nargs="+", help="harness run folders (split must be train)")
    src.add_argument("--from-oracle", action="store_true", help="run the scripted oracle on --tasks")
    src.add_argument("--subset", metavar="SFT_FILE", help="keep only conversations of the tasks in --tasks")
    p.add_argument("--tasks", help="task JSONL file (for --from-oracle and --subset)")
    p.add_argument("--out", required=True, help="output JSONL, e.g. data/sft/oracle.jsonl")
    p.add_argument("--tier-c", default=None, help="Tier C task file: refuse near-duplicate instructions")
    p.add_argument("--honeypots", action="store_true", help="--from-oracle: run on honeypot worlds")
    p.add_argument("--max-per-task", type=int, default=1, help="at most this many conversations per task")
    p.add_argument("--source", choices=SOURCES, default=None, help="--runs: override the source label")
    p.add_argument("--train-world-seed", type=int, default=TRAIN_WORLD_SEED)
    p.add_argument("--allow-invalid-calls", action="store_true",
                   help="--runs: also keep passing episodes that made invalid tool calls")
    args = p.parse_args(argv)
    if (args.from_oracle or args.subset) and not args.tasks:
        p.error("--tasks is required with --from-oracle and --subset")

    skipped: Counter = Counter()
    try:
        if args.runs:
            conversations = from_runs(args.runs, args.source, args.allow_invalid_calls, skipped)
        elif args.from_oracle:
            conversations = from_oracle(load_tasks(args.tasks), args.honeypots, skipped)
        else:
            conversations, missing = subset(read_jsonl(args.subset), load_tasks(args.tasks))
            if missing:
                print(f"note: {len(missing)} task(s) of {args.tasks} have no conversation, e.g. {missing[:5]}")
        conversations = dedupe(conversations, args.max_per_task)
        check_leakage(conversations, args.train_world_seed, args.tier_c)
    except LeakageError as e:
        print(f"LEAKAGE: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    write_jsonl(conversations, args.out)
    if skipped:
        print("skipped episodes: " + ", ".join(f"{k}={v}" for k, v in skipped.most_common()))
    if args.tier_c:
        print("Tier C check: 0 identical or near-duplicate instructions")
    print(stats(conversations))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
