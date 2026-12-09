"""Claude baseline: prompt caching flag, usage capture, cost math and the --max-usd budget guard.
No network, no money: the Anthropic client is a fake object. Never uses eval/ (Tier C is secret)."""

import json
from types import SimpleNamespace

import pytest

from workflowrl.harness import run as run_mod
from workflowrl.harness.api_cost import BudgetExceeded, BudgetGuard, cost_usd
from workflowrl.harness.batch import read_episodes, run_batch
from workflowrl.harness.policies import AnthropicPolicy, BudgetedPolicy
from workflowrl.harness.prompts import PROMPT_VERSION
from workflowrl.harness.runner import STOP_FINISHED, WorldCache, run_episode
from workflowrl.tasks.generator import generate_solvable_tasks, save_tasks, split_combinations
from workflowrl.world.messy import CLEAN

USAGE = dict(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return WorldCache(tmp_path_factory.mktemp("worlds"))


@pytest.fixture(scope="module")
def train_tasks(cache):
    combos, exclude = split_combinations("train", 1)
    tasks, _ = generate_solvable_tasks(cache.get(1), 6, combos, 0, exclude)
    return tasks


class FakeAnthropic:
    """messages.create(**kwargs) records the request and answers with one finish_task call."""

    def __init__(self, usage=USAGE):
        self.requests = []
        self.usage = usage
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        block = SimpleNamespace(type="tool_use", id=f"toolu_{len(self.requests)}", name="finish_task",
                                input={"summary": "nothing done", "success": False})
        return SimpleNamespace(content=[block], stop_reason="tool_use", usage=SimpleNamespace(**self.usage))


# ---------- caching flag and usage capture ----------

def test_anthropic_policy_sends_top_level_cache_control_and_records_cache_usage(train_tasks, cache):
    fake = FakeAnthropic(dict(input_tokens=30, output_tokens=7, cache_read_input_tokens=2000,
                              cache_creation_input_tokens=500))
    policy = AnthropicPolicy(model="claude-sonnet-5-5", client=fake)
    spec = train_tasks[0]
    r = run_episode(spec, policy, cache.for_task(spec, CLEAN))
    assert r.stop_reason == STOP_FINISHED
    assert fake.requests[0]["cache_control"] == {"type": "ephemeral"}  # top-level automatic caching
    assert r.usage == {"prompt_tokens": 2530, "completion_tokens": 7, "input_tokens": 30,
                       "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 500}


def test_usage_without_cache_fields_defaults_to_zero(train_tasks, cache):
    fake = FakeAnthropic(dict(input_tokens=50, output_tokens=5))  # older SDK / response without cache fields
    spec = train_tasks[0]
    r = run_episode(spec, AnthropicPolicy(model="claude-sonnet-5-5", client=fake), cache.for_task(spec, CLEAN))
    assert r.usage["prompt_tokens"] == 50 and r.usage["cache_read_input_tokens"] == 0


# ---------- cost math ----------

def test_cost_usd_per_token_type():
    usage = {"prompt_tokens": 1_600_000, "completion_tokens": 1_000_000, "input_tokens": 1_000_000,
             "cache_read_input_tokens": 400_000, "cache_creation_input_tokens": 200_000}
    # sonnet 5.5: 1M uncached x $2 + 0.2M writes x $2 x 1.25 + 0.4M reads x $0.10 + 1M output x $10
    assert cost_usd(usage, "claude-sonnet-5-5") == pytest.approx(2.0 + 0.5 + 0.04 + 10.0)
    assert cost_usd(usage, "claude-opus-5-5") == pytest.approx(4.0 + 1.0 + 0.08 + 20.0)
    assert cost_usd(usage, "claude-haiku-5-5") == pytest.approx(0.10 + 0.025 + 0.004 + 0.50)


def test_cost_of_old_records_without_input_tokens_treats_prompt_as_uncached():
    assert cost_usd({"prompt_tokens": 1_000_000, "completion_tokens": 0}, "claude-sonnet-5-5") == pytest.approx(2.0)


def test_unknown_model_has_no_price():
    with pytest.raises(KeyError):
        BudgetGuard("some-other-model", 1.0)


# ---------- budget guard ----------

def test_budgeted_policy_stops_before_the_call_that_would_go_over(train_tasks, cache):
    # each call: 1000 x $2/M + 100 x $10/M = $0.003 on sonnet; cap $0.007 -> calls 1-3 run, call 4 is refused
    fake = FakeAnthropic()
    guard = BudgetGuard("claude-sonnet-5-5", max_usd=0.007)
    policy = BudgetedPolicy(AnthropicPolicy(model="claude-sonnet-5-5", client=fake), guard)
    for spec in train_tasks[:3]:
        run_episode(spec, policy, cache.for_task(spec, CLEAN))
    assert guard.spent_usd == pytest.approx(0.009) and guard.n_calls == 3
    with pytest.raises(BudgetExceeded):
        run_episode(train_tasks[3], policy, cache.for_task(train_tasks[3], CLEAN))
    assert len(fake.requests) == 3  # the refused call never reached the API


def test_run_batch_stops_cleanly_and_keeps_finished_episodes(train_tasks, cache, tmp_path):
    fake = FakeAnthropic()
    guard = BudgetGuard("claude-sonnet-5-5", max_usd=0.007)
    policy = BudgetedPolicy(AnthropicPolicy(model="claude-sonnet-5-5", client=fake), guard)
    config = {"split": "train", "policy": "anthropic", "model": "claude-sonnet-5-5",
              "prompt_version": PROMPT_VERSION, "messy": "clean"}
    logs = []
    s = run_batch(train_tasks, policy, tmp_path / "run", k=1, concurrency=1, run_config=config,
                  world_cache=cache, log=logs.append, record_note=lambda r: "NOTE")
    assert s.budget_stopped and s.finished == 3 and s.errors == 0
    assert len(read_episodes(tmp_path / "run" / "episodes.jsonl")) == 3
    assert len(fake.requests) == 3
    assert any(line.startswith("Stopping: budget") for line in logs)
    assert sum(line.endswith("NOTE") for line in logs) == 3


def test_cli_max_usd_exit_code_and_cost_lines(train_tasks, tmp_path, monkeypatch, capsys):
    tasks_file = tmp_path / "train.jsonl"
    save_tasks(train_tasks, tasks_file)
    fake = FakeAnthropic()
    real = AnthropicPolicy
    monkeypatch.setattr(run_mod, "AnthropicPolicy", lambda **kw: real(client=fake, **kw))
    argv = ["--tasks", str(tasks_file), "--split", "train", "--policy", "anthropic", "--model", "claude-sonnet-5-5",
            "--effort", "low", "--k", "1", "--concurrency", "1", "--max-usd", "0.007",
            "--runs-dir", str(tmp_path / "runs"), "--run-name", "pilot"]
    with pytest.raises(SystemExit) as e:
        run_mod.main(argv)
    assert e.value.code == run_mod.EXIT_BUDGET
    out = capsys.readouterr().out
    assert "run so far $0.0090 of $0.01" in out  # running cost on the 3rd episode's line
    assert "API cost of this invocation: $0.0090 over 3 calls, 3 finished episodes ($0.0030 per finished episode)" in out
    assert fake.requests[0]["output_config"] == {"effort": "low"}
    assert json.loads((tmp_path / "runs" / "pilot" / "run_config.json").read_text())["max_usd"] == 0.007


def test_cli_rejects_max_usd_for_free_policies(tmp_path, train_tasks):
    tasks_file = tmp_path / "train.jsonl"
    save_tasks(train_tasks, tasks_file)
    with pytest.raises(SystemExit) as e:
        run_mod.main(["--tasks", str(tasks_file), "--split", "train", "--policy", "noop", "--max-usd", "1"])
    assert "only for --policy anthropic" in str(e.value.code)
