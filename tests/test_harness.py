"""Tests for the evaluation harness. No GPU, no network: models are replaced by scripted policies and
by a fake OpenAI client object. Never uses eval/ (Tier C is secret)."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp import Client

from workflowrl.harness import batch as batch_mod
from workflowrl.harness.batch import read_episodes, run_batch
from workflowrl.harness.policies import (
    AnthropicPolicy, NoOpPolicy, OpenAICompatPolicy, Policy, ScriptedOraclePolicy, to_anthropic_messages,
)
from workflowrl.harness.prompts import PROMPT_VERSION, format_now, system_prompt, world_now
from workflowrl.harness.report import NOT_RUN, load_runs, render
from workflowrl.harness.run import check_split
from workflowrl.harness.runner import (
    STOP_FINISHED, STOP_MAX_STEPS, STOP_NO_TOOL_CALL, WorldCache, check_arguments, episode_messy, run_episode,
)
from workflowrl.harness.tool_schemas import anthropic_tools, mcp_tools, openai_tools
from workflowrl.harness.validate_tasks import validate_file
from workflowrl.tasks.generator import generate_solvable_tasks, save_tasks, split_combinations
from workflowrl.tools.server import create_server
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.messy import CLEAN, MessyConfig


# ---------- fixtures ----------

@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return WorldCache(tmp_path_factory.mktemp("worlds"))


@pytest.fixture(scope="module")
def world1(cache):
    return cache.get(1)


@pytest.fixture(scope="module")
def tasks(world1):
    """~40 train tasks and ~20 Tier B tasks on world seed 1, generated like the real CLI does."""
    out = {}
    for split, n, seed in (("train", 40, 0), ("tier_b", 20, 1)):
        combos, exclude = split_combinations(split, 1)
        out[split], _ = generate_solvable_tasks(world1, n, combos, seed, exclude)
    return out


# ---------- tool schemas and prompt ----------

def test_schemas_match_the_mcp_server(world1):
    async def listed():
        async with Client(create_server(WorkspaceTools(world1))) as client:
            return (await client.list_tools()).tools

    server_tools = {t.name: t for t in asyncio.run(listed())}
    ours = openai_tools()
    assert len(ours) == len(server_tools) == len(WorkspaceTools.tool_names()) == 11
    for t in ours:
        f = t["function"]
        assert t["type"] == "function"
        assert f["description"] == server_tools[f["name"]].description
        assert f["parameters"] == server_tools[f["name"]].input_schema
    assert [t["name"] for t in anthropic_tools()] == [t["function"]["name"] for t in ours]
    # cached, but callers get copies: changing one must not change the next
    mcp_tools()[0]["name"] = "changed"
    assert mcp_tools()[0]["name"] != "changed"


def test_system_prompt_states_the_frozen_clock(world1):
    assert format_now(world_now(world1)) == "Monday 2 March 2026, 09:00 UTC"
    text = system_prompt(world1)
    assert "Monday 2 March 2026, 09:00 UTC" in text and "finish_task" in text
    assert PROMPT_VERSION


def test_check_arguments():
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in openai_tools()}
    assert check_arguments({"ticket_id": 3}, schema["read_ticket"]) is None
    assert "Missing" in check_arguments({}, schema["read_ticket"])
    assert "Unknown" in check_arguments({"ticket": 3}, schema["read_ticket"])
    assert "wrong type" in check_arguments({"ticket_id": "3"}, schema["read_ticket"])
    assert "wrong type" in check_arguments({"ticket_id": True}, schema["read_ticket"])
    assert check_arguments({"priority": None, "page": 2}, schema["search_tickets"]) is None
    assert "JSON object" in check_arguments([1], schema["read_ticket"])


# ---------- scripted policies ----------

def test_oracle_policy_passes_every_clean_task(tasks, cache):
    policy = ScriptedOraclePolicy()
    for split in ("train", "tier_b"):
        for spec in tasks[split]:
            r = run_episode(spec, policy, cache.for_task(spec, CLEAN), CLEAN, max_steps=200)
            assert r.passed, f"{split} {spec.task_id}: {r.failed_checks} {r.stop_reason} {r.steps}"
            assert r.stop_reason == STOP_FINISHED and not r.false_claim and not r.collateral_damage
            assert r.n_invalid_tool_calls == 0


def test_oracle_policy_with_pagination(tasks, cache):
    messy = MessyConfig(paginate=True)
    for spec in tasks["train"][:10]:
        assert run_episode(spec, ScriptedOraclePolicy(), cache.for_task(spec, messy), messy).passed


def test_oracle_policy_with_tool_errors(tasks, cache):
    """The replay meets the same injected errors as the oracle did on its scratch copy, so it still passes."""
    saw_error = False
    for spec in tasks["train"][:10]:
        for sample in range(2):
            messy = episode_messy(MessyConfig(tool_errors=True), spec.task_id, sample)
            r = run_episode(spec, ScriptedOraclePolicy(), cache.for_task(spec, messy), messy, max_steps=200)
            assert r.passed, f"{spec.task_id} s{sample}: {r.failed_checks}"
            saw_error |= any("error" in e["result"] for e in r.tool_log)
    assert saw_error  # the switch really injected something


def test_noop_policy_fails_with_false_claim(tasks, cache):
    for spec in tasks["train"][:5]:
        r = run_episode(spec, NoOpPolicy(), cache.for_task(spec, CLEAN))
        assert not r.passed and r.false_claim
        assert r.steps == 1 and r.stop_reason == STOP_FINISHED
        assert r.claim == {"summary": "I completed the task.", "success": True}


def test_episode_messy_seed_is_deterministic_and_varies():
    m = MessyConfig(tool_errors=True)
    assert episode_messy(m, "t1", 0) == episode_messy(m, "t1", 0)
    assert episode_messy(m, "t1", 0).seed != episode_messy(m, "t1", 1).seed
    assert episode_messy(m, "t1", 0).tool_errors


# ---------- OpenAI-compatible policy with a fake client ----------

def _tool_call(i, name, arguments):
    return SimpleNamespace(id=f"c{i}", type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _response(content=None, calls=(), finish="tool_calls"):
    message = SimpleNamespace(content=content, tool_calls=list(calls) or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


class FakeOpenAIClient:
    """Stands in for openai.OpenAI(): returns scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))  # copy (and prove it is JSON-serializable)
        if self.responses:
            return self.responses.pop(0)
        return _response(calls=[_tool_call(99, "list_staff", "{}")])  # keeps going forever


def test_openai_policy_full_episode_with_bad_calls(tasks, cache):
    spec = tasks["train"][0]
    client = FakeOpenAIClient([
        _response(calls=[_tool_call(1, "search_tickets", '{"priority": "high"')]),  # malformed JSON
        _response(calls=[_tool_call(2, "delete_everything", "{}")]),  # unknown tool
        _response(calls=[_tool_call(3, "read_ticket", '{"ticket": 1}'),  # wrong argument name
                         _tool_call(4, "read_ticket", '{"ticket_id": 1}')]),  # valid (two calls in one turn)
        _response(content="I think I am done.", finish="stop"),  # no tool call: the episode ends
    ])
    policy = OpenAICompatPolicy(model="fake-qwen", client=client, temperature=0.5, seed=7)
    r = run_episode(spec, policy, cache.for_task(spec, CLEAN), sample=2)

    assert r.stop_reason == STOP_NO_TOOL_CALL and r.steps == 4
    assert r.n_invalid_tool_calls == 3 and r.n_tool_calls == 1  # only the valid call reached the tools
    assert r.claim is None and not r.passed and not r.false_claim
    assert r.usage == {"prompt_tokens": 400, "completion_tokens": 40}
    tool_results = [json.loads(m["content"]) for m in r.messages if m["role"] == "tool"]
    assert "not valid JSON" in tool_results[0]["error"]
    assert "Unknown tool" in tool_results[1]["error"]
    assert "Unknown argument" in tool_results[2]["error"]
    assert tool_results[3]["id"] == 1
    # what was sent to the server
    first, last = client.requests[0], client.requests[-1]
    assert first["tool_choice"] == "auto" and len(first["tools"]) == 11 and first["temperature"] == 0.5
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["messages"][1]["content"] == spec.instruction
    assert last["messages"][-1]["role"] == "tool" and last["messages"][-1]["tool_call_id"] == "c4"
    seeds = [req["seed"] for req in client.requests]
    assert len(set(seeds)) == len(seeds)  # a different seed per step
    # same task + sample + step -> same seed (reproducible)
    client2 = FakeOpenAIClient([_response(content="done", finish="stop")])
    run_episode(spec, OpenAICompatPolicy(model="fake-qwen", client=client2, seed=7), cache.for_task(spec, CLEAN), sample=2)
    assert client2.requests[0]["seed"] == seeds[0]


def test_openai_policy_max_steps_cutoff(tasks, cache):
    spec = tasks["train"][1]
    client = FakeOpenAIClient([])  # calls list_staff forever
    r = run_episode(spec, OpenAICompatPolicy(model="fake", client=client), cache.for_task(spec, CLEAN), max_steps=5)
    assert r.stop_reason == STOP_MAX_STEPS and r.steps == 5 and len(client.requests) == 5
    assert r.claim is None and not r.passed


def test_bad_request_on_first_call_is_a_config_error(tasks, cache):
    class Rejecting:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            raise type("BadRequestError", (Exception,), {"status_code": 400})("bad parameter")

    spec = tasks["train"][0]
    with pytest.raises(Exception, match="bad parameter"):
        run_episode(spec, OpenAICompatPolicy(model="x", client=Rejecting()), cache.for_task(spec, CLEAN))


# ---------- Anthropic conversion (no API calls) ----------

def test_to_anthropic_messages_groups_tool_results():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "list_staff", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "read_ticket", "arguments": "not json"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
        {"role": "tool", "tool_call_id": "b", "content": "{\"error\": \"x\"}"},
    ]
    system, conv = to_anthropic_messages(messages)
    assert system == "sys"
    assert [m["role"] for m in conv] == ["user", "assistant", "user"]
    assert [b["name"] for b in conv[1]["content"]] == ["list_staff", "read_ticket"]
    assert conv[1]["content"][1]["input"] == {}
    assert [b["tool_use_id"] for b in conv[2]["content"]] == ["a", "b"]


def test_anthropic_policy_with_fake_client(tasks, cache):
    blocks = [SimpleNamespace(type="text", text="Finishing."),
              SimpleNamespace(type="tool_use", id="toolu_1", name="finish_task",
                              input={"summary": "nothing", "success": False})]
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(content=blocks, stop_reason="tool_use",
                               usage=SimpleNamespace(input_tokens=50, output_tokens=5))

    policy = AnthropicPolicy(model="some-claude-model", client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    spec = tasks["train"][0]
    r = run_episode(spec, policy, cache.for_task(spec, CLEAN))
    assert r.stop_reason == STOP_FINISHED and r.claim == {"summary": "nothing", "success": False}
    assert not r.false_claim and "temperature" not in requests[0]
    assert requests[0]["tools"][0]["input_schema"]["type"] == "object"


# ---------- batch runner ----------

class CountingNoOp(NoOpPolicy):
    def __init__(self):
        self.calls = 0

    def next_message(self, messages, tools, seed=None):
        self.calls += 1
        return super().next_message(messages, tools, seed)


def test_batch_writes_and_resumes(tasks, cache, tmp_path):
    specs = tasks["train"][:3]
    config = {"split": "train", "policy": "noop", "model": "noop", "prompt_version": PROMPT_VERSION, "messy": "clean"}
    first = CountingNoOp()
    s = run_batch(specs, first, tmp_path / "run", k=2, concurrency=3, run_config=config, world_cache=cache, log=lambda m: None)
    assert (s.finished, s.skipped, first.calls) == (6, 0, 6)
    episodes = read_episodes(tmp_path / "run" / "episodes.jsonl")
    assert sorted((e["task_id"], e["sample"]) for e in episodes) == sorted((t.task_id, i) for t in specs for i in range(2))
    assert all(e["split"] == "train" for e in episodes)

    again = CountingNoOp()  # same run again: nothing to do
    s = run_batch(specs, again, tmp_path / "run", k=2, run_config=config, world_cache=cache, log=lambda m: None)
    assert (s.finished, s.skipped, again.calls) == (0, 6, 0)

    # simulate a crash: drop one line and leave a half-written one; resume reruns only the missing episode
    path = tmp_path / "run" / "episodes.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + '{"task_id": "half')
    third = CountingNoOp()
    s = run_batch(specs, third, tmp_path / "run", k=2, run_config=config, world_cache=cache, log=lambda m: None)
    assert (s.finished, s.skipped, third.calls) == (1, 5, 1)

    # more samples later: only the new ones run
    s = run_batch(specs, CountingNoOp(), tmp_path / "run", k=3, run_config=config, world_cache=cache, log=lambda m: None)
    assert (s.finished, s.skipped) == (3, 6)

    # a different setup in the same folder is refused
    with pytest.raises(ValueError, match="different setup"):
        run_batch(specs, CountingNoOp(), tmp_path / "run", k=2, run_config={**config, "model": "other"},
                  world_cache=cache, log=lambda m: None)


def test_batch_does_not_record_infrastructure_errors(tasks, cache, tmp_path):
    class Broken(Policy):
        def next_message(self, messages, tools, seed=None):
            raise ConnectionError("server down")

    s = run_batch(tasks["train"][:2], Broken(), tmp_path / "r", k=1, run_config={"split": "train"},
                  world_cache=cache, log=lambda m: None)
    assert s.errors == 2 and s.finished == 0
    assert read_episodes(tmp_path / "r" / "episodes.jsonl") == []


def test_split_leakage_guard(tasks):
    assert check_split(tasks["train"], "train") == []
    assert check_split(tasks["tier_b"], "tier_b") == []
    assert check_split(tasks["tier_b"], "train")  # held-out combos in a training file
    assert check_split(tasks["train"], "tier_b")
    assert check_split(tasks["train"], "tier_a")  # world seed 1 is the training world


# ---------- report ----------

def test_report_shows_all_tiers_with_not_run(tasks, cache, tmp_path):
    base = {"policy": "oracle", "model": "scripted-oracle", "prompt_version": PROMPT_VERSION, "messy": "clean",
            "temperature": None}
    run_batch(tasks["train"][:4], ScriptedOraclePolicy(), tmp_path / "train", k=4,
              run_config={**base, "split": "train"}, world_cache=cache, log=lambda m: None)
    run_batch(tasks["tier_b"][:3], NoOpPolicy(), tmp_path / "noop_b", k=1,
              run_config={**base, "policy": "noop", "model": "noop", "split": "tier_b"}, world_cache=cache,
              log=lambda m: None)
    table = load_runs([tmp_path / "train", tmp_path / "noop_b"])
    text = render(table)
    for title in ("Train", "Tier A", "Tier B", "Tier C"):
        assert title in text
    assert NOT_RUN in text
    oracle_row = next(l for l in text.splitlines() if l.startswith("| oracle:") and "1.00 [1.00, 1.00]" in l)
    assert oracle_row.count(NOT_RUN) == 3  # Tier A, B, C not run for the oracle
    assert "n/a (needs ≥4 samples/task)" in text  # the noop run has k=1
    assert "n/a (train not run)" in text  # the noop row has no train run, so no gap


# ---------- task file validator ----------

def test_validator_flags_broken_tasks(tasks, tmp_path):
    good = tasks["train"][:2]
    path = tmp_path / "tasks.jsonl"
    save_tasks(good, path)
    bad_combo = dict(good[0].to_dict(), task_id="bad-combo", actions=[])
    no_targets = dict(good[0].to_dict(), task_id="no-targets",
                      filters=[{"name": "account_manager", "params": {"name": "Nobody Real"}}])
    missing_param = dict(good[0].to_dict(), task_id="missing-param",
                         filters=[{"name": "age", "params": {}}], actions=[{"name": "add_note", "params": {"text": "x"}}],
                         constraints=[])
    with open(path, "a") as f:
        f.write("{not json\n")
        f.write(json.dumps({"task_id": "x", "world_seed": 1, "surprise": 1}) + "\n")
        for d in (bad_combo, no_targets, missing_param):
            f.write(json.dumps(d) + "\n")
        f.write(json.dumps(good[0].to_dict()) + "\n")  # duplicate id
    lines = []
    n_ok, n_failed = validate_file(path, out=lines.append)
    assert (n_ok, n_failed) == (2, 6)
    text = "\n".join(lines)
    assert "invalid JSON" in text and "not a TaskSpec" in text and "invalid combination" in text
    assert "no-targets: oracle" in text and "missing-param: oracle crashed" in text and "duplicate task_id" in text
    for t in good:  # instructions are never printed
        assert t.instruction not in text
