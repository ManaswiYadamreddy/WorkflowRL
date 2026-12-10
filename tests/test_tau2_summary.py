"""tau2-bench transfer test: the summary (pass^k, CIs, columns), the judge launcher and the cost estimate.

The synthetic results.json below copies the structure tau2-bench writes for a text run (checked against real files
from tau2-bench v1.0.1 and v2.0.0, produced offline with a fake OpenAI-compatible server): top-level "info", "tasks",
"simulations"; each simulation has task_id, trial, termination_reason, reward_info{reward, reward_basis,
reward_breakdown}, messages[{role, content, tool_calls}], agent_cost, user_cost.
"""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from workflowrl.harness.metrics import pass_hat_k
from workflowrl.transfer import tau2_cost, tau2_run, tau2_summary

REPO = Path(__file__).resolve().parents[1]


def sim(task_id, trial, reward, *, termination="user_stop", db=None, nl=1.0, tool_calls=1, slip=False, user_cost=0.001):
    db = reward if db is None else db
    agent_text = "<tool_call>\n{\"name\": \"get_user_details\"" if slip else "How can I help?"
    messages = [
        {"role": "assistant", "content": "Hi! How can I help you today?", "tool_calls": None, "turn_idx": 0},
        {"role": "user", "content": "I want to return an order.", "tool_calls": None, "turn_idx": 1},
        {"role": "assistant", "content": None, "turn_idx": 2,
         "tool_calls": [{"id": f"c{i}", "name": "find_user_id_by_email", "arguments": {}, "requestor": "assistant"}
                        for i in range(tool_calls)] or None},
        {"role": "tool", "content": "user_123", "id": "c0", "requestor": "assistant", "turn_idx": 3},
        {"role": "assistant", "content": agent_text, "tool_calls": None, "turn_idx": 4},
        {"role": "user", "content": "Thanks. ###STOP###", "tool_calls": None, "turn_idx": 5},
    ]
    return {
        "id": f"sim-{task_id}-{trial}", "task_id": str(task_id), "trial": trial,
        "termination_reason": termination, "agent_cost": 0.0, "user_cost": user_cost, "duration": 12.5,
        "reward_info": {"reward": reward, "reward_basis": ["DB", "NL_ASSERTION"],
                        "reward_breakdown": {"DB": db, "NL_ASSERTION": nl},
                        "db_check": {"db_match": db == 1.0, "db_reward": db}},
        "messages": messages,
    }


def results(sims, trials=1, user_llm="anthropic/claude-haiku-5-5", agent_llm="openai/base"):
    return {
        "timestamp": "2026-12-09T12:00:00",
        "info": {"git_commit": "", "num_trials": trials, "max_steps": 200, "max_errors": 10, "seed": 300,
                 "agent_info": {"implementation": "llm_agent", "llm": agent_llm, "llm_args": {"temperature": 0.0}},
                 "user_info": {"implementation": "user_simulator", "llm": user_llm, "llm_args": {}},
                 "environment_info": {"domain_name": "retail", "policy": "..."}},
        "tasks": [{"id": str(t)} for t in sorted({s["task_id"] for s in sims})],
        "simulations": sims,
        "simulation_index": None,
    }


def write_run(root, user_tag, model, data, meta=None):
    d = root / user_tag / model
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps(data))
    if meta is not None:
        (d / "run_meta.json").write_text(json.dumps(meta))
    return d / "results.json"


HAIKU_META = {"nl_judge_llm": "anthropic/claude-haiku-5-5", "tau2_version": "1.0.1"}


# ---------- scoring ----------

def test_pass1_by_hand_and_infra_errors_excluded(tmp_path):
    # task 0 passes, task 1 fails, task 2 only has an infrastructure error (dropped, as tau2 does)
    sims = [sim(0, 0, 1.0), sim(1, 0, 0.0), sim(2, 0, 0.0, termination="infrastructure_error")]
    path = write_run(tmp_path, "claude-haiku-5-5", "base", results(sims), HAIKU_META)
    row = tau2_summary.summarize_run(path, ks=(1,), meta=HAIKU_META)
    assert row["n_tasks"] == 2 and row["n_sims"] == 2 and row["infra_errors"] == 1
    assert row["pass1"] == pytest.approx(0.5)
    assert row["pass1_lo"] <= 0.5 <= row["pass1_hi"]
    assert row["passk"] is None and row["passk_k"] is None
    assert row["terminations"] == {"user_stop": 2, "infrastructure_error": 1}


def test_reward_must_be_one_to_pass():
    assert tau2_summary.is_success(1.0) and tau2_summary.is_success(0.9999999)
    assert not tau2_summary.is_success(0.5) and not tau2_summary.is_success(None)


def test_pass_k_with_four_trials_matches_formula(tmp_path):
    # task a: 3/4 trials pass, task b: 4/4, task c: 1/4
    outcomes = {"a": [1, 1, 1, 0], "b": [1, 1, 1, 1], "c": [0, 0, 1, 0]}
    sims = [sim(t, i, float(r)) for t, rs in outcomes.items() for i, r in enumerate(rs)]
    path = write_run(tmp_path, "u", "sft_full_s0", results(sims, trials=4))
    row = tau2_summary.summarize_run(path, ks=(1, 4))
    assert row["pass1"] == pytest.approx((3 / 4 + 1 + 1 / 4) / 3)
    expected4 = (pass_hat_k(4, 3, 4) + pass_hat_k(4, 4, 4) + pass_hat_k(4, 1, 4)) / 3
    assert row["passk_k"] == 4 and row["passk"] == pytest.approx(expected4) == pytest.approx(1 / 3)
    assert row["passk_lo"] <= row["passk"] <= row["passk_hi"]


def test_pass_k_missing_when_a_task_has_too_few_scored_trials(tmp_path):
    sims = [sim("a", i, 1.0) for i in range(4)] + [sim("b", i, 1.0) for i in range(3)]
    sims.append(sim("b", 3, 0.0, termination="infrastructure_error"))   # b has only 3 scored trials
    row = tau2_summary.summarize_run(write_run(tmp_path, "u", "m", results(sims, trials=4)), ks=(1, 4))
    assert row["pass1"] == pytest.approx(1.0)
    assert row["passk"] is None


def test_columns_turns_tool_calls_db_nl_slips_cost(tmp_path):
    sims = [sim(0, 0, 1.0, tool_calls=2, user_cost=0.002),
            sim(1, 0, 0.0, db=1.0, nl=0.0, slip=True, user_cost=0.003),   # DB right, failed the NL judge
            sim(2, 0, 0.0, termination="max_steps", db=0.0, tool_calls=0, user_cost=None)]
    row = tau2_summary.summarize_run(write_run(tmp_path, "u", "m", results(sims)))
    assert row["avg_turns"] == pytest.approx(5.0)          # 3 assistant + 2 user chat messages, tool result excluded
    assert row["avg_tool_calls"] == pytest.approx((2 + 1 + 0) / 3)
    assert row["db_match_rate"] == pytest.approx(2 / 3)
    assert row["nl_fail_rate"] == pytest.approx(1 / 3)
    assert row["max_steps_rate"] == pytest.approx(1 / 3)
    assert row["tool_call_slip_rate"] == pytest.approx(1 / 3)
    assert row["user_cost_usd"] == pytest.approx(0.005)


# ---------- the summary files ----------

def test_write_summary_files_and_not_comparable_header(tmp_path):
    write_run(tmp_path, "claude-haiku-5-5", "base", results([sim(0, 0, 1.0), sim(1, 0, 0.0)]), HAIKU_META)
    write_run(tmp_path, "claude-haiku-5-5", "sft_full_s0", results([sim(0, 0, 1.0), sim(1, 0, 1.0)]), HAIKU_META)
    rows = tau2_summary.write_summary(tmp_path)
    assert [r["model"] for r in rows] == ["base", "sft_full_s0"]
    md = (tmp_path / "summary.md").read_text()
    assert "**User simulator:** anthropic/claude-haiku-5-5" in md
    assert "NOT comparable to the public tau2-bench leaderboard" in md
    assert "| claude-haiku-5-5 | sft_full_s0 | 2 | 1 | 1.000" in md
    csv_lines = (tmp_path / "summary.csv").read_text().splitlines()
    assert csv_lines[0].startswith("user_sim,model,agent_llm,user_llm,nl_judge")
    assert len(csv_lines) == 3


def test_header_when_simulator_and_judge_match_the_leaderboard():
    rows = [{"user_llm": "gpt-4.1-2025-04-14", "nl_judge": "gpt-4.1-2025-04-14", "tau2_version": "1.0.1"}]
    note = tau2_summary.comparability_note(rows)
    assert "NOT comparable" not in note and "match the leaderboard defaults" in note


def test_cli_default_ks_uses_trial_count(tmp_path, capsys):
    sims = [sim(t, i, 1.0) for t in ("a", "b") for i in range(2)]
    write_run(tmp_path, "u", "m", results(sims, trials=2))
    tau2_summary.main([str(tmp_path)])
    assert "pass^2 [95% CI]" in (tmp_path / "summary.md").read_text()
    assert "Wrote" in capsys.readouterr().out


def test_no_results_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        tau2_summary.write_summary(tmp_path)


# ---------- the judge launcher (runs in tau2's venv; here tau2 is faked) ----------

def test_extract_json_object():
    payload = {"results": [{"expectedOutcome": "x", "reasoning": "r", "metExpectation": False}]}
    fenced = "Here you go:\n```json\n" + json.dumps(payload) + "\n```"
    assert json.loads(tau2_run.extract_json_object(fenced)) == payload
    assert json.loads(tau2_run.extract_json_object(json.dumps(payload))) == payload
    assert tau2_run.extract_json_object("no json here") == "no json here"
    assert tau2_run.extract_json_object("{broken {\"a\": 1}") == '{"a": 1}'
    assert tau2_run.extract_json_object(None) is None


def test_judge_settings_and_secret_free_meta():
    model, args = tau2_run.judge_settings({"TAU2_JUDGE_LLM": "openai/m", "TAU2_JUDGE_LLM_ARGS":
                                           '{"api_base": "http://x/v1", "api_key": "EMPTY", "temperature": 0}'})
    assert model == "openai/m" and args["api_base"] == "http://x/v1"
    assert "api_key" not in tau2_run.public_args(args)
    assert tau2_run.judge_settings({}) == (None, {})
    with pytest.raises(ValueError):
        tau2_run.judge_settings({"TAU2_JUDGE_LLM_ARGS": "[1, 2]"})


def test_patch_nl_judge_on_fake_tau2(monkeypatch):
    config = types.ModuleType("tau2.config")
    config.DEFAULT_LLM_NL_ASSERTIONS, config.DEFAULT_LLM_NL_ASSERTIONS_ARGS = "gpt-4.1", {"temperature": 0.0}
    nl = types.ModuleType("tau2.evaluator.evaluator_nl_assertions")
    nl.DEFAULT_LLM_NL_ASSERTIONS, nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = "gpt-4.1", {"temperature": 0.0}
    calls = []

    def fake_generate(model, messages, **kw):
        calls.append((model, kw))
        return types.SimpleNamespace(content='```json\n{"results": []}\n```')

    nl.generate = fake_generate
    tau2 = types.ModuleType("tau2")
    evaluator = types.ModuleType("tau2.evaluator")
    tau2.config, tau2.evaluator, evaluator.evaluator_nl_assertions = config, evaluator, nl
    for name, mod in {"tau2": tau2, "tau2.config": config, "tau2.evaluator": evaluator,
                      "tau2.evaluator.evaluator_nl_assertions": nl}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    patched = tau2_run.patch_nl_judge("openai/judge", {"api_base": "http://j/v1"})
    assert patched == ["tau2.config", "tau2.evaluator.evaluator_nl_assertions"]
    assert nl.DEFAULT_LLM_NL_ASSERTIONS == config.DEFAULT_LLM_NL_ASSERTIONS == "openai/judge"
    assert nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS == {"api_base": "http://j/v1"}
    # what tau2 does inside NLAssertionsEvaluator: generate(model=DEFAULT..., **ARGS) then json.loads(content)
    reply = nl.generate(model=nl.DEFAULT_LLM_NL_ASSERTIONS, messages=[], **nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS)
    assert json.loads(reply.content) == {"results": []}
    assert calls == [("openai/judge", {"api_base": "http://j/v1"})]


# ---------- cost estimate ----------

def test_conversation_tokens_by_hand():
    s = tau2_cost.Scenario("t", user_turns=3, system_tokens=100, agent_msg_tokens=20, user_msg_tokens=10,
                           thinking_tokens=5)
    # input: 3 x 100 + 30 x (1 + 2 + 3) = 480; output: 3 x (10 + 5) = 45
    assert tau2_cost.conversation_tokens(s) == (480, 45)
    assert tau2_cost.dollars(1_000_000, 1_000_000) == pytest.approx(0.60)


def test_run_cost_scales_and_counts_judge_calls():
    typical = tau2_cost.SCENARIOS[0]
    full = tau2_cost.run_cost(typical, models=4, tasks=114)
    assert full["conversations"] == 456 and full["judge_calls"] == 160
    pilot = tau2_cost.run_cost(typical, models=4, tasks=5)
    assert pilot["total_usd"] < full["total_usd"] / 10
    assert 0.5 < full["total_usd"] < 5   # the "typical" estimate stays in the low dollars
    assert "ESTIMATE" in tau2_cost.table()


# ---------- the job script ----------

def test_tau2_job_script_parses():
    subprocess.run(["bash", "-n", str(REPO / "scripts/jobs/tau2.sh")], check=True)


def test_infra_as_fail_counts_dropped_conversations(tmp_path):
    sims = [sim(0, 0, 1.0), sim(1, 0, 0.0, termination="infrastructure_error")]
    path = write_run(tmp_path, "u", "m", results(sims))
    assert tau2_summary.summarize_run(path)["pass1"] == pytest.approx(1.0)
    row = tau2_summary.summarize_run(path, infra_as_fail=True)
    assert row["pass1"] == pytest.approx(0.5) and row["n_tasks"] == 2 and row["infra_errors"] == 1
    tau2_summary.main([str(tmp_path), "--infra-as-fail"])
    assert "counted as FAILURES" in (tmp_path / "summary.md").read_text()
