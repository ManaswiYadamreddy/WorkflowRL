"""Policies: the MODEL side of an episode.

One small interface, so the episode runner does not care whether the "agent" is Qwen on vLLM, a
frontier API model, or a script:

    turn = policy.next_message(messages, tools, seed=...)   ->  AssistantTurn(content, tool_calls, usage)

`messages` is the conversation so far in the OpenAI chat format (the harness's one canonical format):
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}]}
    {"role": "tool", "tool_call_id": str, "content": str (JSON text of the tool result)}
`tools` is the OpenAI-format tool list (tool_schemas.openai_tools()).

`policy.for_episode(spec, world_db, messy)` is called once at the start of every episode. Most policies
return themselves; the scripted oracle uses it to solve that one task ahead of time.

The `openai` and `anthropic` packages are imported only when those policies are created, so the
harness (and all tests) work without them installed.
"""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from workflowrl.oracle import solve
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.episode import fresh_world_copy
from workflowrl.world.messy import MessyConfig


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, exactly as the model produced it (may be invalid JSON!)


@dataclass
class AssistantTurn:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # {"prompt_tokens": int, "completion_tokens": int}
    finish_reason: str | None = None  # e.g. "tool_calls", "stop", "length" (OpenAI) or "tool_use", "end_turn" (Anthropic)
    # Anthropic only: the raw content blocks (incl. thinking blocks), which must be sent back unchanged.
    provider_content: list | None = None
    # How many of tool_calls the harness recovered from malformed "<tool_call>" text (see repair_tool_calls).
    n_repaired_tool_calls: int = 0

    def to_message(self) -> dict:
        """This turn as an assistant message in the canonical (OpenAI) format."""
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        if self.provider_content is not None:
            msg["provider_content"] = self.provider_content
        return msg


class PolicyRequestRejected(Exception):
    """The model API rejected a request mid-episode (HTTP 400, e.g. the conversation got longer than the
    model's context window). The runner ends the episode and grades it: that is the agent's failure.
    (A rejection on the FIRST call of an episode is a configuration error instead and is re-raised.)"""


def _is_bad_request(error: Exception) -> bool:
    # Both the openai and anthropic SDKs put the HTTP status on the exception; checking the attribute
    # avoids importing either package here.
    return getattr(error, "status_code", None) == 400


class Policy:
    """Base class. Subclasses implement next_message (and may override for_episode)."""

    name = "policy"
    model = ""

    def for_episode(self, spec: TaskSpec, world_db: str | Path, messy: MessyConfig) -> "Policy":
        return self

    def next_message(self, messages: list[dict], tools: list[dict], seed: int | None = None) -> AssistantTurn:
        raise NotImplementedError


# ---------- OpenAI-compatible APIs (vLLM serving Qwen, or any OpenAI-compatible server) ----------

# Only these keys are sent to the server; our own extras (like provider_content) are dropped.
_OPENAI_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")

_TOOL_CALL_TAG = "<tool_call>"


def repair_tool_calls(content: str) -> tuple[str, list[ToolCall]]:
    """Recover tool calls that the server failed to parse because the model wrote the tags slightly wrong.

    Qwen writes a tool call as text:  <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
    vLLM's "hermes" parser turns that text into structured tool_calls, but only if the tags are exactly
    right. If the model writes "<tool_call>" again where "</tool_call>" belongs, or forgets the closing
    tag, vLLM gives up and returns everything as plain text. Without repair, the harness would read that
    as "no tool call" and end the episode, although the model's intent is clear.

    The rule (the same for every model, it is part of the harness): after each "<tool_call>", read ONE
    JSON object and ignore whatever follows it (a closing tag, a wrong tag, or nothing). We only look at
    the OPENING tags, so a wrong or missing closing tag does not matter.

    Returns (clean_content, calls):
      clean_content = the text before the first "<tool_call>", stripped (the model's "thinking out loud");
      calls         = the recovered calls, ids "repaired_0", "repaired_1", ...
    If nothing could be recovered, returns (content, []) and the caller keeps the turn as it was.
    """
    decoder = json.JSONDecoder()
    calls: list[ToolCall] = []
    start = content.find(_TOOL_CALL_TAG)
    while start != -1:
        # Skip the tag and any whitespace/newlines after it: the JSON object should begin here.
        pos = start + len(_TOOL_CALL_TAG)
        while pos < len(content) and content[pos].isspace():
            pos += 1
        try:
            # raw_decode parses one JSON value starting at `pos` and tells us where it ended. Unlike
            # json.loads, it does not mind text after the object (like a closing tag).
            obj, _end = decoder.raw_decode(content, pos)
        except json.JSONDecodeError:
            obj = None  # not valid JSON: skip this occurrence
        call = _call_from_json(obj, len(calls))
        if call is not None:
            calls.append(call)
        start = content.find(_TOOL_CALL_TAG, start + len(_TOOL_CALL_TAG))
    if not calls:
        return content, []
    return content[: content.find(_TOOL_CALL_TAG)].strip(), calls


def _call_from_json(obj, index: int) -> ToolCall | None:
    """A parsed {"name": ..., "arguments": ...} object -> ToolCall, or None if it does not look like a call."""
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", {})
    if isinstance(args, dict):
        arguments = json.dumps(args)  # ToolCall stores arguments as JSON text, like the OpenAI API does
    elif isinstance(args, str):
        arguments = args  # already JSON text (the runner reports an error if it is not valid JSON)
    else:
        return None  # e.g. a list or a number: not a tool call
    return ToolCall(id=f"repaired_{index}", name=obj["name"], arguments=arguments)


class OpenAICompatPolicy(Policy):
    """Chat completions with tools=..., tool_choice="auto". Works with vLLM's OpenAI server.

    seed: base seed for sampling. The runner passes a different per-call seed for every
        (task, sample, step), mixed with this one, so the k samples of a task differ (at temperature > 0)
        but a rerun asks for the same seeds. None = let the server pick (not reproducible).
    client: inject a ready-made client (tests pass a fake object with .chat.completions.create).
    """

    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str = "EMPTY",
                 temperature: float = 0.7, max_tokens: int = 2048, seed: int | None = 0,
                 timeout: float = 300.0, max_retries: int = 5, client=None):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        if client is None:
            from openai import OpenAI  # lazy: only needed for this policy

            # The SDK itself retries connection errors, timeouts, 429 and 5xx (max_retries times).
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.client = client

    def next_message(self, messages, tools, seed=None):
        kwargs = {
            "model": self.model,
            "messages": [{k: m[k] for k in _OPENAI_MESSAGE_KEYS if k in m} for m in messages],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            kwargs["seed"] = (self.seed * 1_000_003 + (seed or 0)) % (2**31)
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            if _is_bad_request(e):
                raise PolicyRequestRejected(str(e)) from e
            raise
        choice = response.choices[0]
        msg = choice.message
        calls = [
            ToolCall(id=tc.id or f"call_{i}", name=tc.function.name, arguments=tc.function.arguments or "")
            for i, tc in enumerate(msg.tool_calls or [])
        ]
        usage = {}
        if getattr(response, "usage", None) is not None:
            usage = {"prompt_tokens": response.usage.prompt_tokens or 0,
                     "completion_tokens": response.usage.completion_tokens or 0}
        content = msg.content or ""
        n_repaired = 0
        if not calls and _TOOL_CALL_TAG in content:
            # The model tried to call a tool but the server could not parse it: repair (see repair_tool_calls).
            clean, repaired = repair_tool_calls(content)
            if repaired:
                content, calls, n_repaired = clean, repaired, len(repaired)
        return AssistantTurn(content=content, tool_calls=calls, usage=usage,
                             finish_reason=choice.finish_reason, n_repaired_tool_calls=n_repaired)


# ---------- Anthropic Messages API (frontier-model baseline) ----------

def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Convert canonical (OpenAI-format) messages to Anthropic's (system, messages).

    - the system message becomes the separate `system` argument;
    - an assistant turn becomes text + tool_use blocks (or its saved raw blocks, if it came from Anthropic);
    - consecutive tool results become ONE user message with tool_result blocks (Anthropic's rule).
    """
    system = ""
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system = m["content"]
        elif role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            blocks = m.get("provider_content")
            if blocks is None:
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                for c in m.get("tool_calls", []):
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            last = out[-1] if out else None
            if last and last["role"] == "user" and isinstance(last["content"], list):
                last["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return system, out


def _block_to_param(block) -> dict:
    """A response content block -> the dict we send back next turn (only the fields the API needs)."""
    t = block.type
    if t == "text":
        return {"type": "text", "text": block.text}
    if t == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    if t == "thinking":
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if t == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.data}
    return block.to_dict()


def anthropic_usage(u) -> dict:
    """The API's usage object -> our usage dict (see api_cost.py for what each count means).
    input_tokens excludes cache reads and writes, so prompt_tokens (the whole prompt) is the sum of all three."""
    uncached = int(getattr(u, "input_tokens", 0) or 0)
    read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    written = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    return {"prompt_tokens": uncached + read + written, "completion_tokens": int(getattr(u, "output_tokens", 0) or 0),
            "input_tokens": uncached, "cache_read_input_tokens": read, "cache_creation_input_tokens": written}


class AnthropicPolicy(Policy):
    """Frontier baseline through the Anthropic Messages API with tool use (a manual tool loop).

    model: pass it explicitly (--model or the WORKFLOWRL_ANTHROPIC_MODEL env var); see docs/running_on_scc.md.
    temperature: None = don't send it. Some newer Claude models reject sampling parameters with a 400.
    effort: optional output_config effort ("low" ... "max") for models that support it.
    No refusal fallback to another model is configured on purpose: a baseline must be ONE model;
    a refusal simply ends the episode (stop_reason recorded) and counts as a failure.
    """

    name = "anthropic"

    def __init__(self, model: str, max_tokens: int = 16000, temperature: float | None = None,
                 effort: str | None = None, max_retries: int = 5, client=None):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.effort = effort
        if client is None:
            import anthropic  # lazy

            client = anthropic.Anthropic(max_retries=max_retries)  # credentials from env / `ant auth login`
        self.client = client

    def next_message(self, messages, tools, seed=None):  # seed: not supported by the API, ignored
        system, conv = to_anthropic_messages(messages)
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": conv,
            "tools": [{"name": t["function"]["name"], "description": t["function"]["description"],
                       "input_schema": t["function"]["parameters"]} for t in tools],
            # Automatic prompt caching: the API puts a cache breakpoint on the last cacheable block. Every
            # step of an episode resends the same prefix (tools + system + earlier turns) plus a bit more, so
            # from the 2nd step on the prefix is read from the cache (~10x cheaper) instead of paid again.
            "cache_control": {"type": "ephemeral"},
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        try:
            response = self.client.messages.create(**kwargs)
        except Exception as e:
            if _is_bad_request(e):
                raise PolicyRequestRejected(str(e)) from e
            raise
        blocks = [_block_to_param(b) for b in response.content]
        text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
        calls = [ToolCall(id=b["id"], name=b["name"], arguments=json.dumps(b["input"]))
                 for b in blocks if b["type"] == "tool_use"]
        usage = anthropic_usage(response.usage)
        return AssistantTurn(content=text, tool_calls=calls, usage=usage,
                             finish_reason=response.stop_reason, provider_content=blocks)


class BudgetedPolicy(Policy):
    """Wraps a paid-API policy: checks the run's budget before every call and adds each call's cost after it.

    guard: an api_cost.BudgetGuard shared by every episode of the run. Once the cap is reached the next call
    raises BudgetExceeded (no request is sent); run_batch then stops the run and keeps finished episodes.
    """

    def __init__(self, inner: Policy, guard):
        self.inner = inner
        self.guard = guard
        self.name = inner.name
        self.model = inner.model

    def for_episode(self, spec, world_db, messy):
        inner = self.inner.for_episode(spec, world_db, messy)
        return self if inner is self.inner else BudgetedPolicy(inner, self.guard)

    def next_message(self, messages, tools, seed=None):
        self.guard.check()
        turn = self.inner.next_message(messages, tools, seed=seed)
        self.guard.add(turn.usage)
        return turn


# ---------- scripted policies (tests and sanity checks; no model) ----------

def _single_call(n: int, name: str, args: dict) -> AssistantTurn:
    return AssistantTurn(tool_calls=[ToolCall(id=f"call_{n}", name=name, arguments=json.dumps(args))])


class ScriptedOraclePolicy(Policy):
    """Replays the scripted oracle's solution, one tool call per turn (ending with its finish_task).

    for_episode() runs the oracle on a SCRATCH copy of the episode's world with the SAME messy config
    (same pagination, same tool-error seed). The replay then makes exactly the same calls in the same order
    on an identical world, so it meets exactly the same injected errors, and the oracle's own handling of
    them (check whether a timed-out write happened before retrying) carries over unchanged.
    On a clean world this must pass 100%: it checks the whole harness end to end.
    """

    name = "oracle"
    model = "scripted-oracle"

    def for_episode(self, spec, world_db, messy):
        with tempfile.TemporaryDirectory(prefix="workflowrl-oracle-") as tmp:
            tools = WorkspaceTools(fresh_world_copy(world_db, Path(tmp) / "scratch.db"), messy=messy)
            try:
                result = solve(spec, tools)
            finally:
                tools.close()
        calls = [(e["tool"], e["args"]) for e in result.trajectory]
        if not calls or calls[-1][0] != "finish_task":
            calls.append(("finish_task", {"summary": f"Could not solve the task ({result.reason}).", "success": False}))
        return _OracleReplay(calls)


class _OracleReplay(Policy):
    name = "oracle"
    model = "scripted-oracle"

    def __init__(self, calls: list[tuple[str, dict]]):
        self.calls = calls
        self.next_index = 0

    def next_message(self, messages, tools, seed=None):
        if self.next_index >= len(self.calls):
            return AssistantTurn(content="Nothing left to do.")  # no tool call: the episode ends
        name, args = self.calls[self.next_index]
        self.next_index += 1
        return _single_call(self.next_index, name, args)


class NoOpPolicy(Policy):
    """Does nothing and claims success. Must FAIL every task and be flagged as a false claim."""

    name = "noop"
    model = "noop"

    def next_message(self, messages, tools, seed=None):
        return _single_call(0, "finish_task", {"summary": "I completed the task.", "success": True})
