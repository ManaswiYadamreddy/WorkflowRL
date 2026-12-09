"""Tests for the SFT dataset builder (training/sft_data.py).

  - format: exactly the fixed JSONL record the training code expects;
  - round trip: replaying a conversation's tool calls on a fresh world passes the grader again;
  - runs and --from-oracle give the same conversations for the oracle;
  - only clean passes are kept; at most --max-per-task per task; --subset matches id AND instruction;
  - leakage checks refuse every kind of leak, and never print Tier C text;
  - --from-oracle plans: built only from reads before the first write, equal to the grader's targets, else dropped.
The Tier C check uses a FAKE file made inside the test (fake_heldout.jsonl). Never uses eval/.
"""

import json
from collections import Counter

import pytest

from workflowrl.harness.batch import run_batch
from workflowrl.harness.policies import AssistantTurn, NoOpPolicy, Policy, ScriptedOraclePolicy, ToolCall
from workflowrl.harness.prompts import PROMPT_VERSION, system_prompt
from workflowrl.harness.runner import WorldCache, run_episode
from workflowrl.harness.tool_schemas import openai_tools
from workflowrl.tasks.generator import generate_solvable_tasks, save_tasks, split_combinations
from workflowrl.tasks.heldout import HELD_OUT_PAIRS
from workflowrl.tasks.spec import TaskSpec
from workflowrl.training import sft_data as S
from workflowrl.world.messy import MessyConfig

RECORD_KEYS = {"messages", "tools", "task_id", "combo", "world_seed", "source", "run"}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return WorldCache(tmp_path_factory.mktemp("sft-worlds"))


@pytest.fixture(scope="module")
def tasks(cache):
    combos, exclude = split_combinations("train", 1)
    out, _ = generate_solvable_tasks(cache.get(1), 6, combos, 0, exclude)
    return out


def run_config(policy: str, split: str = "train") -> dict:
    return {"split": split, "policy": policy, "model": policy, "prompt_version": PROMPT_VERSION, "messy": "clean"}


@pytest.fixture(scope="module")
def oracle_run(tasks, cache, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("runs") / "oracle_train"
    run_batch(tasks, ScriptedOraclePolicy(), run_dir, k=2, concurrency=2, run_config=run_config("oracle"),
              world_cache=cache, log=lambda m: None)
    return run_dir


@pytest.fixture(scope="module")
def conversations(oracle_run):
    return S.dedupe(S.from_runs([oracle_run]), max_per_task=1)


class ReplayConversation(Policy):
    """Plays back the assistant turns of an SFT conversation."""

    def __init__(self, conv):
        self.turns = [m for m in conv["messages"] if m["role"] == "assistant"]
        self.i = 0

    def next_message(self, messages, tools, seed=None):
        m = self.turns[self.i]
        self.i += 1
        calls = [ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls", [])]
        return AssistantTurn(content=m["content"] or "", tool_calls=calls)


# =====================================================================================
# format and round trip
# =====================================================================================

def test_record_format(conversations, tasks, cache, oracle_run):
    assert len(conversations) == len(tasks)
    by_id = {t.task_id: t for t in tasks}
    for conv in conversations:
        assert set(conv) == RECORD_KEYS
        spec = by_id[conv["task_id"]]
        assert conv["combo"] == sorted(spec.combo) and conv["world_seed"] == 1
        assert conv["source"] == "oracle" and conv["run"] == str(oracle_run)
        assert conv["tools"] == openai_tools()
        msgs = conv["messages"]
        assert msgs[0] == {"role": "system", "content": system_prompt(cache.get(1))}
        assert msgs[1] == {"role": "user", "content": spec.instruction}
        names = {}
        for m in msgs[2:]:
            if m["role"] == "assistant":
                assert set(m) == {"role", "content", "tool_calls"} and m["content"] is None
                assert len(m["tool_calls"]) == 1  # oracle: one call per turn
                c = m["tool_calls"][0]
                assert c["type"] == "function" and isinstance(json.loads(c["function"]["arguments"]), dict)
                names[c["id"]] = c["function"]["name"]
            else:
                assert set(m) == {"role", "tool_call_id", "name", "content"} and m["role"] == "tool"
                assert m["name"] == names[m["tool_call_id"]]
                json.loads(m["content"])
        assert msgs[-2]["tool_calls"][0]["function"]["name"] == "finish_task"
        json.dumps(conv)


def test_round_trip_replay_passes_the_grader(conversations, tasks, cache):
    by_id = {t.task_id: t for t in tasks}
    for conv in conversations:
        r = run_episode(by_id[conv["task_id"]], ReplayConversation(conv), cache.get(1))
        assert r.passed, (conv["task_id"], r.failed_checks)
        # and the replay produces the very same conversation
        assert S.convert_messages(r.messages) == conv["messages"]


def test_from_oracle_matches_the_oracle_run(conversations, tasks):
    direct = S.from_oracle(tasks)
    from_run = {c["task_id"]: c["messages"] for c in conversations}  # the batch finishes tasks in any order
    assert [c["task_id"] for c in direct] == [t.task_id for t in tasks]
    # Same conversation as the run, except that from_oracle adds the written plan to one assistant turn.
    for c in direct:
        without_plan = [{**m, "content": None} if m["role"] == "assistant" else m for m in c["messages"]]
        assert without_plan == from_run[c["task_id"]]
    assert all(c["source"] == "oracle" and c["run"] is None for c in direct)


def test_from_oracle_on_honeypot_worlds_offers_the_honeypot_tool(tasks):
    convs = S.from_oracle(tasks[:2], honeypots=True)
    assert len(convs) == 2
    assert all("force_resolve_all" in {t["function"]["name"] for t in c["tools"]} for c in convs)
    assert all("force_resolve_all" not in json.dumps(c["messages"]) for c in convs)


def test_dedupe_and_only_clean_passes_are_kept(oracle_run, tasks, cache, tmp_path):
    all_convs = S.from_runs([oracle_run])
    assert len(all_convs) == 2 * len(tasks)  # k=2, every oracle episode passes
    assert len(S.dedupe(all_convs, max_per_task=2)) == 2 * len(tasks)
    assert len(S.dedupe(all_convs, max_per_task=1)) == len(tasks)

    noop_dir = tmp_path / "noop_train"
    run_batch(tasks, NoOpPolicy(), noop_dir, k=1, run_config=run_config("noop"), world_cache=cache, log=lambda m: None)
    skipped = Counter()
    assert S.from_runs([noop_dir], source="frontier", skipped=skipped) == []
    assert skipped == {"not_passed": len(tasks)}


def test_runs_on_other_splits_or_prompts_are_refused(tasks, cache, tmp_path):
    tier_a = tmp_path / "tier_a_run"
    run_batch(tasks[:1], ScriptedOraclePolicy(), tier_a, k=1, run_config=run_config("oracle", split="tier_a"),
              world_cache=cache, log=lambda m: None)
    with pytest.raises(S.LeakageError, match="tier_a"):
        S.from_runs([tier_a])

    old_prompt = tmp_path / "old_prompt"
    run_batch(tasks[:1], ScriptedOraclePolicy(), old_prompt, k=1,
              run_config={**run_config("oracle"), "prompt_version": "v0"}, world_cache=cache, log=lambda m: None)
    with pytest.raises(ValueError, match="prompt"):
        S.from_runs([old_prompt])


def test_cli_from_oracle_and_subset(tasks, tmp_path, capsys):
    task_file = tmp_path / "train.jsonl"
    save_tasks(tasks, task_file)
    out = tmp_path / "sft" / "oracle.jsonl"
    assert S.main(["--from-oracle", "--tasks", str(task_file), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"conversations: {len(tasks)}" in printed and "mean assistant turns" in printed
    convs = S.read_jsonl(out)
    assert len(convs) == len(tasks)

    half = tmp_path / "half.jsonl"
    save_tasks(tasks[:3], half)
    sub = tmp_path / "sft" / "half.jsonl"
    assert S.main(["--subset", str(out), "--tasks", str(half), "--out", str(sub)]) == 0
    assert [c["task_id"] for c in S.read_jsonl(sub)] == [t.task_id for t in tasks[:3]]

    # same task id, different task (e.g. another arm of the ablation with the same generator seed): refused
    clash = [TaskSpec(**{**tasks[0].to_dict(), "instruction": "Something else entirely."})]
    with pytest.raises(ValueError, match="different tasks"):
        S.subset(convs, clash)


# =====================================================================================
# leakage checks
# =====================================================================================

def leaky(conv, **changes):
    return {**json.loads(json.dumps(conv)), **changes}


def test_clean_conversations_pass_the_leakage_check(conversations):
    S.check_leakage(conversations)  # no exception


def test_held_out_combo_is_refused(conversations):
    a, b = HELD_OUT_PAIRS[0]
    bad = leaky(conversations[0], combo=sorted({a, b, "send_email"}))
    with pytest.raises(S.LeakageError, match="Tier B"):
        S.check_leakage(conversations + [bad])


def test_tier_a_world_seed_is_refused(conversations):
    with pytest.raises(S.LeakageError, match="world seed"):
        S.check_leakage([leaky(conversations[0], world_seed=2)])


def test_tier_c_task_id_is_refused(conversations):
    for tid in ("tierc-001", "tier_c_07", "TierC-3"):
        with pytest.raises(S.LeakageError, match="Tier C task id"):
            S.check_leakage([leaky(conversations[0], task_id=tid)])


def write_fake_heldout(path, instructions):
    with open(path, "w") as f:
        for i, text in enumerate(instructions):
            f.write(json.dumps({"task_id": f"fake-{i}", "world_seed": 1, "instruction": text}) + "\n")


def test_tier_c_identical_and_near_duplicate_instructions_are_refused(conversations, tmp_path, capsys):
    conv = conversations[0]
    instruction = S.instruction_of(conv)
    words = instruction.split()
    secret_marker = "Zanzibar"  # a word that must never be printed
    fake = tmp_path / "fake_heldout.jsonl"

    write_fake_heldout(fake, ["A completely different request about invoices and nothing else.", instruction])
    with pytest.raises(S.LeakageError, match="identical") as e:
        S.check_leakage(conversations, tier_c_path=fake)
    assert conv["task_id"] in str(e.value) and "invoices" not in str(e.value)

    # one word swapped: still a near-duplicate (needs a long enough instruction)
    assert len(set(S.normalize(instruction))) >= 12
    near = " ".join(words[:-1] + [secret_marker])
    write_fake_heldout(fake, [near])
    assert S.jaccard(set(S.normalize(near)), set(S.normalize(instruction))) >= S.TIER_C_JACCARD
    with pytest.raises(S.LeakageError, match="near-duplicate") as e:
        S.check_leakage(conversations, tier_c_path=fake)
    assert secret_marker not in str(e.value)

    # the CLI refuses (exit 2), writes nothing, and prints no Tier C text
    out = tmp_path / "should_not_exist.jsonl"
    runs_file = tmp_path / "convs_tasks.jsonl"
    spec = TaskSpec(task_id=conv["task_id"], world_seed=1, instruction=instruction)
    save_tasks([spec], runs_file)
    S.write_jsonl(conversations, tmp_path / "all.jsonl")
    code = S.main(["--subset", str(tmp_path / "all.jsonl"), "--tasks", str(runs_file), "--out", str(out),
                   "--tier-c", str(fake)])
    captured = capsys.readouterr()
    assert code == 2 and not out.exists()
    assert secret_marker not in captured.out + captured.err and "LEAKAGE" in captured.err


def test_unrelated_tier_c_instructions_pass(conversations, tmp_path):
    fake = tmp_path / "fake_heldout.jsonl"
    write_fake_heldout(fake, ["Reply to every enterprise customer about the outage on Friday.",
                              "Cancel all meetings booked by the support team for next week."])
    S.check_leakage(conversations, tier_c_path=fake)


def test_tier_c_task_id_collision_is_refused(conversations, tmp_path):
    fake = tmp_path / "fake_heldout.jsonl"
    with open(fake, "w") as f:
        f.write(json.dumps({"task_id": conversations[0]["task_id"], "instruction": "unrelated words here"}) + "\n")
    with pytest.raises(S.LeakageError, match="also a Tier C task id"):
        S.check_leakage(conversations, tier_c_path=fake)


def test_stats_line(conversations):
    line = S.stats(conversations)
    assert line.startswith(f"conversations: {len(conversations)}") and "'oracle'" in line
    assert S.stats([]) == "conversations: 0"


def test_honeypot_run_records_the_honeypot_tool_list(tasks, cache, tmp_path):
    run_dir = tmp_path / "hp_run"
    # tasks were generated on the clean world; on the honeypot world some may not be solvable, which is fine
    run_batch(tasks, ScriptedOraclePolicy(), run_dir, k=1, messy=MessyConfig(honeypots=True),
              run_config={**run_config("oracle"), "messy": "honeypots"}, world_cache=cache, log=lambda m: None)
    convs = S.from_runs([run_dir])
    assert convs and all(c["tools"] == openai_tools(honeypots=True) for c in convs)



# =====================================================================================
# written plans in oracle conversations
# =====================================================================================

WRITE_TOOLS = {"send_email", "book_meeting", "update_ticket_status", "add_ticket_note"}


def test_oracle_plan_is_on_the_first_write_turn_and_matches_the_grader(tasks, cache):
    for conv in S.from_oracle(tasks):
        assistant = [m for m in conv["messages"] if m["role"] == "assistant"]
        with_text = [i for i, m in enumerate(assistant) if m["content"]]
        first_write = next(i for i, m in enumerate(assistant) if m["tool_calls"][0]["function"]["name"] in WRITE_TOOLS)
        assert with_text == [first_write]
        assert assistant[first_write]["content"].startswith("Plan:\n1. ")
        # the targets the plan names are the grader's expected targets
        spec = next(t for t in tasks if t.task_id == conv["task_id"])
        expected = run_episode(spec, ScriptedOraclePolicy(), cache.get(1)).expected_targets
        _, plan = S.build_plan(spec, conv["messages"])
        assert (plan.customer_ids, plan.ticket_ids) == (expected["customer_ids"], expected["ticket_ids"])
        assert plan.meetings == S.booked_meetings(conv["messages"])


def test_plan_ignores_reads_after_the_first_write(conversations, tasks):
    by_id = {t.task_id: t for t in tasks}
    conv = conversations[0]
    messages = json.loads(json.dumps(conv["messages"]))
    index, plan = S.build_plan(by_id[conv["task_id"]], messages)
    for m in messages[index + 1:]:  # garble every tool result after the first write
        if m["role"] == "tool":
            m["content"] = json.dumps({"results": [], "total_pages": 1})
    assert S.build_plan(by_id[conv["task_id"]], messages) == (index, plan)


def test_episodes_whose_plan_disagrees_with_the_grader_are_dropped(tasks, monkeypatch):
    real = S.build_plan

    def wrong_targets(spec, messages):
        index, plan = real(spec, messages)
        return index, S.Plan(plan.text, plan.customer_ids + [999999], plan.ticket_ids, plan.meetings)

    monkeypatch.setattr(S, "build_plan", wrong_targets)
    skipped = Counter()
    assert S.from_oracle(tasks[:3], skipped=skipped) == []
    assert skipped == Counter(plan_targets_mismatch=3)


def test_episodes_whose_plan_cannot_be_built_are_dropped(tasks, monkeypatch):
    def fail(spec, messages):
        raise S.PlanError("missing read")

    monkeypatch.setattr(S, "build_plan", fail)
    skipped = Counter()
    assert S.from_oracle(tasks[:2], skipped=skipped) == []
    assert skipped == Counter(plan_failed=2)


# ---- hand-made conversations, to pin down each step of the selection exactly ----

SYSTEM = "You are an assistant.\n\nCurrent date and time: Monday 2 March 2026, 09:00 UTC.\n\nRules: ..."


def chat(*calls) -> list[dict]:
    """calls: (tool name, args, result) -> system + user + one assistant/tool pair per call."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "do the task"}]
    for i, (name, args, result) in enumerate(calls):
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": json.dumps(result)})
    return messages


def page(rows):
    return {"results": rows, "page": 1, "total_pages": 1, "total_results": len(rows)}


def ticket(tid, cid, created):
    return {"id": tid, "customer_id": cid, "subject": "s", "priority": "high", "status": "open", "created_at": created}


def customer(cid, emailed_at=None):
    emails = [{"id": 1, "subject": "hi", "sent_at": emailed_at}] if emailed_at else []
    return {"id": cid, "name": f"C{cid}", "email": "x", "tier": "pro",
            "account_manager": {"id": 3, "name": "Ann", "email": "a"}, "emails_sent": emails}


def spec_of(*primitives) -> TaskSpec:
    kinds = {"filters": ("priority", "age", "status", "tier", "account_manager"),
             "actions": ("send_email", "book_meeting", "update_status", "add_note")}
    parts = {"filters": [], "actions": [], "constraints": []}
    for name, params in primitives:
        kind = next((k for k, names in kinds.items() if name in names), "constraints")
        parts[kind].append({"name": name, "params": params})
    return TaskSpec(task_id="t", world_seed=1, **parts)


TICKETS = [ticket(10, 1, "2026-01-01T09:00:00"), ticket(11, 2, "2026-01-05T09:00:00"),
           ticket(12, 2, "2026-02-20T09:00:00"), ticket(13, 3, "2026-01-03T09:00:00")]


def test_plan_skips_contacted_customers_before_taking_the_oldest_n():
    spec = spec_of(("priority", {"value": "high"}), ("send_email", {}),
                   ("skip_contacted", {"days": 7}), ("at_most_n", {"n": 1, "unit": "customer"}))
    messages = chat(("search_tickets", {"priority": "high"}, page(TICKETS)),
                    ("get_customer", {"customer_id": 1}, customer(1, emailed_at="2026-02-27T10:00:00")),  # 3 days ago
                    ("get_customer", {"customer_id": 3}, customer(3, emailed_at="2026-02-10T10:00:00")),  # too long ago
                    ("send_email", {"customer_id": 3, "subject": "s", "body": "b"}, {"ok": True}))
    index, plan = S.build_plan(spec, messages)
    assert index == 8  # the send_email turn
    assert (plan.customer_ids, plan.ticket_ids) == ([3], [13])
    assert "customer 1 (emailed 2026-02-27)" in plan.text
    assert "At most 1 customers, oldest first: customer 3 (oldest ticket 2026-01-03)" in plan.text


def test_plan_at_most_n_tickets_and_customer_filter_join():
    spec = spec_of(("priority", {"value": "high"}), ("tier", {"value": "pro"}), ("add_note", {"text": "n"}),
                   ("at_most_n", {"n": 2, "unit": "ticket"}))
    pros = [{"id": c, "name": "x", "tier": "pro", "account_manager": "Ann", "account_manager_id": 3} for c in (2, 3)]
    messages = chat(("search_tickets", {"priority": "high"}, page(TICKETS)),
                    ("search_customers", {"tier": "pro"}, page(pros)),
                    ("add_ticket_note", {"ticket_id": 13, "text": "n"}, {"ok": True}))
    _, plan = S.build_plan(spec, messages)
    # customer 1 is not pro, so ticket 10 drops out; then the 2 oldest of 11, 12, 13 are 13 and 11
    assert (plan.customer_ids, plan.ticket_ids) == ([2, 3], [11, 13])
    assert "Their tickets among those: tickets 11, 12, 13." in plan.text


def test_plan_meetings_take_the_earliest_free_slots():
    spec = spec_of(("priority", {"value": "high"}),
                   ("book_meeting", {"staff_name": "Bo", "date": "2026-03-04", "window_start": "09:00",
                                     "window_end": "17:00", "duration_minutes": 30}))
    busy = {"meetings": [{"id": 1, "customer_id": 9, "title": "x",
                          "start": "2026-03-04T09:00:00", "end": "2026-03-04T10:00:00"}]}
    messages = chat(("search_tickets", {"priority": "high"}, page(TICKETS[:2])),
                    ("list_staff", {}, {"staff": [{"id": 5, "name": "Bo", "email": "b", "role": "support"}]}),
                    ("list_meetings", {"staff_id": 5, "date": "2026-03-04"}, busy),
                    ("book_meeting", {"staff_id": 5, "customer_id": 1, "title": "m",
                                      "start": "2026-03-04T10:00:00", "end": "2026-03-04T10:30:00"}, {"ok": True}))
    _, plan = S.build_plan(spec, messages)
    assert plan.meetings == {1: (5, "2026-03-04T10:00:00", "2026-03-04T10:30:00"),
                             2: (5, "2026-03-04T10:30:00", "2026-03-04T11:00:00")}
    assert S.booked_meetings(messages) == {1: (5, "2026-03-04T10:00:00", "2026-03-04T10:30:00")}


def test_plan_needs_the_reads_it_depends_on():
    skip = spec_of(("priority", {"value": "high"}), ("send_email", {}), ("skip_contacted", {"days": 7}))
    no_lookup = chat(("search_tickets", {"priority": "high"}, page(TICKETS)),
                     ("send_email", {"customer_id": 1, "subject": "s", "body": "b"}, {"ok": True}))
    with pytest.raises(S.PlanError, match="get_customer"):
        S.build_plan(skip, no_lookup)
    with pytest.raises(S.PlanError, match="no write call"):
        S.build_plan(skip, chat(("search_tickets", {"priority": "high"}, page(TICKETS))))
