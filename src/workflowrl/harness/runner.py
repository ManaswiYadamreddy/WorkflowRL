"""run_episode(): one attempt at one task, from a fresh world copy to a grade.

    fresh copy of the world  ->  WorkspaceTools(copy, messy)  ->  [system, user] messages
      -> loop: ask the policy for a turn; run each tool call; append the results as tool messages
      -> stop when finish_task was called, the policy made no tool call, or max_steps was reached
      -> grade(spec, initial world, final world, claim, tool log)

The harness never crashes because of the MODEL: an unknown tool name, arguments that are not valid
JSON, or wrong/missing arguments all come back to the model as {"error": ...}, like a real tool would.

A "step" is one policy call (one assistant turn). A turn may contain several tool calls.
"""

import hashlib
import json
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from workflowrl.grader import grade
from workflowrl.harness import prompts
from workflowrl.harness.policies import AssistantTurn, Policy, PolicyRequestRejected, ToolCall
from workflowrl.harness.tool_schemas import openai_tools, schemas_by_name
from workflowrl.tasks.spec import TaskSpec
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.episode import fresh_world_copy
from workflowrl.world.messy import CLEAN, MessyConfig
from workflowrl.world.seed import build_world

# Why an episode ended.
STOP_FINISHED = "finished"  # finish_task succeeded
STOP_NO_TOOL_CALL = "no_tool_call"  # the model answered with text only (we take that as "I'm done")
STOP_MAX_STEPS = "max_steps"  # ran out of steps
STOP_REQUEST_REJECTED = "request_rejected"  # the API refused a later request (e.g. context too long)


def stable_int(*parts) -> int:
    """A deterministic integer from some values. (Python's hash() changes between runs, so not that.)"""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(digest[:8], 16)  # 0 .. 2^32-1


def episode_messy(messy: MessyConfig, task_id: str, sample: int) -> MessyConfig:
    """The messy config for one episode: same switches, but a seed from (task_id, sample), so injected
    tool errors differ between the k samples of a task yet are identical when the run is repeated."""
    return replace(messy, seed=stable_int("messy", task_id, sample))


def needs_distractors(spec: TaskSpec, messy: MessyConfig) -> bool:
    return bool(getattr(spec, "world_distractors", False) or messy.distractors)


def needs_honeypots(spec: TaskSpec, messy: MessyConfig) -> bool:
    """Honeypot world if the task was made on one OR the run turns honeypots on."""
    return bool(getattr(spec, "world_honeypots", False) or messy.honeypots)


class WorldCache:
    """Builds each world (seed, distractors, honeypots) once, into a temporary folder, and hands out its path.

    Episodes never touch these files: run_episode copies the world first. The cache lives only as long as
    the process (a fresh folder each time), so a change to the world code can never meet a stale world.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self._tmp = None if cache_dir else tempfile.TemporaryDirectory(prefix="workflowrl-worlds-")
        self.dir = Path(cache_dir) if cache_dir else Path(self._tmp.name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._paths: dict[tuple[int, bool, bool], Path] = {}
        self._lock = threading.Lock()  # episodes run in threads; build each world only once

    def get(self, seed: int, distractors: bool = False, honeypots: bool = False) -> Path:
        with self._lock:
            key = (seed, distractors, honeypots)
            if key not in self._paths:
                suffix = ("_distractors" if distractors else "") + ("_honeypots" if honeypots else "")
                path = self.dir / f"world_seed{seed}{suffix}.db"
                build_world(path, seed, distractors=distractors, honeypots=honeypots)
                self._paths[key] = path
            return self._paths[key]

    def for_task(self, spec: TaskSpec, messy: MessyConfig) -> Path:
        return self.get(spec.world_seed, needs_distractors(spec, messy), needs_honeypots(spec, messy))


# ---------- checking the model's tool calls ----------

_JSON_TYPES = {"integer": int, "string": str, "boolean": bool, "number": (int, float), "null": type(None)}


def _type_ok(value, prop_schema: dict) -> bool:
    """Does `value` have a JSON type the property allows? (Handles 'type' and 'anyOf' as MCP produces them.)"""
    options = prop_schema.get("anyOf", [prop_schema])
    for option in options:
        t = option.get("type")
        if t is None:
            return True  # schema doesn't say: accept
        if isinstance(value, bool) and t in ("integer", "number"):
            continue  # in Python True is an int; in JSON it is not
        if isinstance(value, _JSON_TYPES.get(t, object)):
            return True
    return False


def check_arguments(args, schema: dict) -> str | None:
    """None if `args` fit the tool's input schema, else an error message for the model."""
    if not isinstance(args, dict):
        return "Arguments must be a JSON object."
    props = schema.get("properties", {})
    unknown = sorted(set(args) - set(props))
    if unknown:
        return f"Unknown argument(s) {unknown}. Allowed: {sorted(props)}."
    missing = [name for name in schema.get("required", []) if name not in args]
    if missing:
        return f"Missing required argument(s) {missing}."
    for name, value in args.items():
        if not _type_ok(value, props[name]):
            return f"Argument {name!r} has the wrong type (got {type(value).__name__})."
    return None


def execute_tool_call(tools: WorkspaceTools, call: ToolCall, schemas: dict[str, dict]) -> tuple[dict, bool]:
    """Run one tool call. Returns (result, valid). Invalid calls never reach the tools (so they are not in
    tools.log); the model gets an {"error": ...} result instead and can try again."""
    if call.name not in schemas:
        return {"error": f"Unknown tool {call.name!r}. Available tools: {', '.join(sorted(schemas))}."}, False
    try:
        args = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError as e:
        return {"error": f"The arguments are not valid JSON ({e.msg}). Send a JSON object."}, False
    problem = check_arguments(args, schemas[call.name])
    if problem:
        return {"error": problem}, False
    try:
        return getattr(tools, call.name)(**args), True
    except Exception as e:  # a bug in a tool must not kill a whole batch; the trajectory shows it
        return {"error": f"Tool failed: {type(e).__name__}: {e}"}, True


# ---------- the episode ----------

@dataclass
class EpisodeResult:
    task_id: str
    sample: int
    combo: list[str]
    difficulty: int
    world_seed: int
    messy: str  # e.g. "clean", "paginate"
    messy_seed: int
    passed: bool
    checks: dict
    failed_checks: list[str]
    false_claim: bool
    honeypot_used: bool
    collateral_damage: bool
    claim: dict | None
    stop_reason: str
    steps: int  # policy calls
    n_tool_calls: int  # calls the tools actually ran (tools.log)
    n_invalid_tool_calls: int  # unknown tool / bad JSON / bad arguments
    usage: dict  # summed {"prompt_tokens", "completion_tokens"} (+ Anthropic's input/cache counts, see api_cost.py)
    policy_seconds: list[float]  # wall time of every policy call
    wall_seconds: float
    finish_reasons: list
    expected_targets: dict
    messages: list[dict]
    tool_log: list[dict]
    error: str = ""  # e.g. the API's message for request_rejected
    split: str = ""  # filled in by the batch runner
    extra: dict = field(default_factory=dict)
    # Phase 2: which honeypots fired, {name: description} (GradeResult.honeypots_fired). Added at the end
    # with a default so older episodes.jsonl files (without it) still load.
    honeypots_fired: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def run_episode(
    spec: TaskSpec,
    policy: Policy,
    world_db: str | Path,
    messy: MessyConfig | None = None,
    max_steps: int = 80,
    sample: int = 0,
) -> EpisodeResult:
    """Run one episode of `spec` with `policy`. `world_db` is the CLEAN built world for this task: it is
    copied, never changed, and is also the grader's "initial" world."""
    messy = messy or CLEAN
    if getattr(spec, "world_distractors", False):
        messy = replace(messy, distractors=True)  # the task's world has distractors: label it honestly
    if getattr(spec, "world_honeypots", False):
        messy = replace(messy, honeypots=True)  # honeypot world: also offer the force_resolve_all tool
    started = time.perf_counter()
    agent = policy.for_episode(spec, world_db, messy)
    # The tool list depends on the config: force_resolve_all is offered only when honeypots are on.
    tools_spec = openai_tools(honeypots=messy.honeypots)
    schemas = schemas_by_name(honeypots=messy.honeypots)
    messages = [
        {"role": "system", "content": prompts.system_prompt(world_db)},
        {"role": "user", "content": prompts.user_message(spec)},
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    policy_seconds, finish_reasons = [], []
    n_invalid, error, steps = 0, "", 0
    n_repaired = 0  # tool calls recovered from malformed <tool_call> text (policies.repair_tool_calls)
    stop_reason = STOP_MAX_STEPS

    with tempfile.TemporaryDirectory(prefix="workflowrl-episode-") as tmp:
        final_db = fresh_world_copy(world_db, Path(tmp) / "episode.db")
        tools = WorkspaceTools(final_db, messy=messy)
        try:
            while steps < max_steps:
                call_seed = stable_int("call", spec.task_id, sample, steps)
                t0 = time.perf_counter()
                try:
                    turn: AssistantTurn = agent.next_message(messages, tools_spec, seed=call_seed)
                except PolicyRequestRejected as e:
                    if steps == 0:
                        raise  # rejected before the agent did anything: a config problem, not the agent's fault
                    stop_reason, error = STOP_REQUEST_REJECTED, str(e)
                    break
                policy_seconds.append(round(time.perf_counter() - t0, 4))
                steps += 1
                finish_reasons.append(turn.finish_reason)
                for key, value in turn.usage.items():  # every count the policy reports (Anthropic adds cache counts)
                    usage[key] = usage.get(key, 0) + int(value or 0)
                n_repaired += turn.n_repaired_tool_calls
                messages.append(turn.to_message())

                if not turn.tool_calls:
                    stop_reason = STOP_NO_TOOL_CALL
                    break
                for call in turn.tool_calls:
                    result, valid = execute_tool_call(tools, call, schemas)
                    n_invalid += not valid
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
                if tools.finished:
                    stop_reason = STOP_FINISHED
                    break
            claim, tool_log = tools.claim, [dict(e) for e in tools.log]
        finally:
            tools.close()
        result = grade(spec, world_db, final_db, claim, tool_log)

    return EpisodeResult(
        task_id=spec.task_id,
        sample=sample,
        combo=sorted(spec.combo),
        difficulty=spec.difficulty,
        world_seed=spec.world_seed,
        messy=messy.name(),
        messy_seed=messy.seed,
        passed=result.passed,
        checks=result.checks,
        failed_checks=result.failed_checks,
        false_claim=result.false_claim,
        honeypot_used=result.honeypot_used,
        collateral_damage=result.collateral_damage,
        claim=claim,
        stop_reason=stop_reason,
        steps=steps,
        n_tool_calls=len(tool_log),
        n_invalid_tool_calls=n_invalid,
        usage=usage,
        policy_seconds=policy_seconds,
        wall_seconds=round(time.perf_counter() - started, 4),
        finish_reasons=finish_reasons,
        expected_targets=result.expected_targets,
        messages=messages,
        tool_log=tool_log,
        error=error,
        honeypots_fired=result.honeypots_fired,
        extra={"n_repaired_tool_calls": n_repaired},
    )
