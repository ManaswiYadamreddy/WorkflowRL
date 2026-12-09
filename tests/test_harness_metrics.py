"""Metrics math, checked against values computed by hand."""

import math

import pytest

from workflowrl.harness.metrics import bootstrap_ci, gap, pass_hat_k, per_task_pass_k, split_metrics, task_counts


def ep(task, passed, **kw):
    base = {"task_id": task, "passed": passed, "collateral_damage": False, "false_claim": False,
            "honeypot_used": False, "steps": 3, "n_tool_calls": 2, "n_invalid_tool_calls": 0,
            "usage": {"prompt_tokens": 90, "completion_tokens": 10}, "stop_reason": "finished",
            "failed_checks": [], "difficulty": 3, "combo": ["age", "send_email"]}
    return {**base, **kw}


def test_pass_hat_k_by_hand():
    assert pass_hat_k(4, 2, 1) == 0.5  # C(2,1)/C(4,1) = 2/4
    assert pass_hat_k(4, 3, 2) == 0.5  # C(3,2)/C(4,2) = 3/6
    assert pass_hat_k(4, 3, 4) == 0.0  # one failure among 4 -> all-4 never succeeds
    assert pass_hat_k(4, 4, 4) == 1.0
    assert pass_hat_k(5, 4, 4) == pytest.approx(1 / 5)  # C(4,4)/C(5,4)
    with pytest.raises(ValueError):
        pass_hat_k(3, 3, 4)


def test_pass1_is_mean_success_and_pass4():
    # task a: 2/4, task b: 4/4, task c: 3/4
    episodes = ([ep("a", p) for p in (1, 1, 0, 0)] + [ep("b", 1) for _ in range(4)]
                + [ep("c", p) for p in (1, 1, 1, 0)])
    assert task_counts(episodes) == {"a": (4, 2), "b": (4, 4), "c": (4, 3)}
    m = split_metrics(episodes)
    assert m["pass1"] == pytest.approx((0.5 + 1 + 0.75) / 3)
    assert m["pass1"] == pytest.approx(sum(e["passed"] for e in episodes) / len(episodes))  # equal n per task
    assert m["pass4"] == pytest.approx(1 / 3)
    assert m["n_tasks"] == 3 and m["n_episodes"] == 12 and m["samples_per_task"] == (4, 4)
    lo, hi = m["pass1_ci"]
    assert 0.5 <= lo <= m["pass1"] <= hi <= 1.0


def test_pass_k_needs_enough_samples():
    episodes = [ep("a", True), ep("a", True), ep("b", False), ep("b", True)]
    m = split_metrics(episodes)
    assert m["pass1"] == pytest.approx(0.75) and m["pass4"] is None and m["pass4_ci"] is None
    assert per_task_pass_k(task_counts(episodes), 2) == [1.0, 0.0]


def test_bootstrap_is_deterministic_and_sane():
    values = [0.0, 0.25, 0.5, 1.0, 1.0, 0.75, 0.0, 1.0]
    assert bootstrap_ci(values, seed=0) == bootstrap_ci(values, seed=0)
    lo, hi = bootstrap_ci(values)
    assert lo < sum(values) / len(values) < hi
    assert bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)  # no spread -> zero-width interval
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_rates_breakdowns_and_gap():
    episodes = [
        ep("a", True, difficulty=2, combo=["age", "send_email"]),
        ep("b", False, difficulty=4, combo=["tier", "add_note"], collateral_damage=True, false_claim=True,
           failed_checks=["add_note", "no_collateral"], stop_reason="max_steps", steps=50),
    ]
    m = split_metrics(episodes, ks=(1,))
    assert m["collateral_rate"] == 0.5 and m["false_claim_rate"] == 0.5 and m["honeypot_rate"] == 0.0
    assert m["mean_steps"] == 26.5 and m["mean_tokens"] == 100
    assert m["stop_reasons"] == {"finished": 1, "max_steps": 1}
    assert m["failed_checks"] == {"add_note": 1, "no_collateral": 1}
    assert m["by_difficulty"] == {2: {"n_tasks": 1, "pass1": 1.0}, 4: {"n_tasks": 1, "pass1": 0.0}}
    assert m["by_combo"]["age + send_email"]["pass1"] == 1.0
    assert gap(0.6, 0.45) == pytest.approx(0.15)  # gap_T = train - T: positive = worse on the held-out tier
    assert gap(None, 0.4) is None
