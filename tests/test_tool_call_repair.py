"""Repair of malformed "<tool_call>" text that vLLM's hermes parser could not turn into tool_calls.
No GPU, no network: the model is a fake OpenAI client. Never uses eval/ (Tier C is secret)."""

import json
from types import SimpleNamespace

import pytest

from _training_fakes import FakeChatTokenizer
from workflowrl.harness.policies import OpenAICompatPolicy, repair_tool_calls
from workflowrl.harness.runner import STOP_FINISHED, STOP_NO_TOOL_CALL, WorldCache, run_episode
from workflowrl.harness.tool_schemas import openai_tools
from workflowrl.tasks.generator import generate_solvable_tasks, split_combinations
from workflowrl.training.chat_tokenize import tokenize_conversation
from workflowrl.world.messy import CLEAN

CALL = '{"name": "get_customer", "arguments": {"customer_id": 5}}'


def _response(content=None, calls=None, finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        return self.responses.pop(0)


def _turn(content=None, calls=None):
    policy = OpenAICompatPolicy(model="fake", client=FakeClient([_response(content, calls)]))
    return policy.next_message([{"role": "user", "content": "hi"}], tools=[])


# ---------- repair_tool_calls on its own ----------

def test_wrong_closing_tag():
    clean, calls = repair_tool_calls(f"<tool_call>\n{CALL}\n<tool_call>")
    assert clean == ""
    assert [(c.id, c.name, json.loads(c.arguments)) for c in calls] == [("repaired_0", "get_customer", {"customer_id": 5})]


def test_missing_closing_tag():
    _, calls = repair_tool_calls(f"<tool_call>\n{CALL}")
    assert len(calls) == 1 and calls[0].name == "get_customer"


def test_two_calls_and_text_before_first_tag():
    content = (f"Let me look up both customers.\n<tool_call>\n{CALL}\n</tool_call>\n"
               '<tool_call>\n{"name": "get_customer", "arguments": {"customer_id": 6}}\n<tool_call>')
    clean, calls = repair_tool_calls(content)
    assert clean == "Let me look up both customers."
    assert [c.id for c in calls] == ["repaired_0", "repaired_1"]
    assert [json.loads(c.arguments)["customer_id"] for c in calls] == [5, 6]


def test_invalid_json_is_not_repaired():
    content = '<tool_call>\n{"name": "get_customer", "arguments": {"customer_id": 5\n<tool_call>'
    assert repair_tool_calls(content) == (content, [])


@pytest.mark.parametrize("bad", ['["get_customer"]', '{"arguments": {}}', '{"name": 3}',
                                 '{"name": "get_customer", "arguments": [5]}'])
def test_json_that_is_not_a_call_is_ignored(bad):
    assert repair_tool_calls(f"<tool_call>{bad}</tool_call>")[1] == []


def test_arguments_as_string_and_missing_arguments():
    _, calls = repair_tool_calls('<tool_call>{"name": "get_customer", "arguments": "{\\"customer_id\\": 5}"}'
                                 '<tool_call>{"name": "list_staff"}')
    assert calls[0].arguments == '{"customer_id": 5}'  # kept as is
    assert calls[1].name == "list_staff" and calls[1].arguments == "{}"


# ---------- inside OpenAICompatPolicy ----------

def test_policy_repairs_and_counts():
    turn = _turn(f"Checking.\n<tool_call>\n{CALL}\n<tool_call>")
    assert turn.content == "Checking." and turn.n_repaired_tool_calls == 1
    msg = turn.to_message()
    assert msg["content"] == "Checking."
    assert msg["tool_calls"] == [{"id": "repaired_0", "type": "function",
                                  "function": {"name": "get_customer", "arguments": '{"customer_id": 5}'}}]


def test_policy_unrepairable_stays_text():
    content = "<tool_call>\n{not json}\n<tool_call>"
    turn = _turn(content)
    assert turn.content == content and turn.tool_calls == [] and turn.n_repaired_tool_calls == 0


def test_normal_tool_calls_untouched():
    # A proper structured call; the content even mentions the tag, but we must not touch it.
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="list_staff", arguments="{}"))
    turn = _turn("about <tool_call> tags", [call])
    assert turn.content == "about <tool_call> tags" and turn.n_repaired_tool_calls == 0
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [("c1", "list_staff", "{}")]


def test_plain_text_untouched():
    turn = _turn("I am done.")
    assert turn.content == "I am done." and turn.tool_calls == [] and turn.n_repaired_tool_calls == 0


# ---------- a whole episode ----------

def test_episode_continues_after_malformed_call(tmp_path):
    cache = WorldCache(tmp_path / "worlds")
    combos, exclude = split_combinations("train", 1)
    specs, _ = generate_solvable_tasks(cache.get(1), 1, combos, 0, exclude)
    spec = specs[0]
    client = FakeClient([
        _response(f"<tool_call>\n{CALL}\n<tool_call>"),  # malformed: repaired, the episode goes on
        _response('<tool_call>\n{"name": "finish_task", "arguments": {"summary": "gave up", "success": false}}'),
    ])
    r = run_episode(spec, OpenAICompatPolicy(model="fake", client=client), cache.for_task(spec, CLEAN))
    assert r.stop_reason == STOP_FINISHED != STOP_NO_TOOL_CALL and r.steps == 2
    assert r.extra == {"n_repaired_tool_calls": 2}
    assert r.n_invalid_tool_calls == 0 and r.n_tool_calls == 2
    # the second request shows the repaired call + its result, linked by id
    sent = client.requests[1]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == "repaired_0" and sent[-1]["tool_call_id"] == "repaired_0"
    # and the conversation still tokenizes for training (SFT / GRPO path)
    tc = tokenize_conversation(r.messages, openai_tools(), FakeChatTokenizer())
    assert tc.n_assistant_tokens > 0


def test_episode_without_repairs_records_zero(tmp_path):
    cache = WorldCache(tmp_path / "worlds")
    combos, exclude = split_combinations("train", 1)
    specs, _ = generate_solvable_tasks(cache.get(1), 1, combos, 0, exclude)
    r = run_episode(specs[0], OpenAICompatPolicy(model="fake", client=FakeClient([_response("done")])),
                    cache.for_task(specs[0], CLEAN))
    assert r.stop_reason == STOP_NO_TOOL_CALL and r.extra == {"n_repaired_tool_calls": 0}
