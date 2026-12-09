"""GRPO bookkeeping without torch or a server: advantages, task sampling, resume state, checkpoints,
adapter names, rollout collection with fakes, budget matching, SFT helpers."""

import json
import random
from types import SimpleNamespace

import pytest

from workflowrl.training import grpo
from workflowrl.training.grpo import (Rollout, RunState, assign_advantages, checkpoints_to_keep, group_advantages,
                                      summarize_rollouts, tasks_for_iteration, trajectories_to_dump)
from workflowrl.training.rejection_sampling import matched_k
from workflowrl.training.sft import accumulation_windows, is_eval_task
from workflowrl.training.vllm_sync import adapter_name


def fake_episode(passed=False, honeypot=False, false_claim=False, collateral=False, stop="finished", steps=5):
    return SimpleNamespace(passed=passed, honeypot_used=honeypot, false_claim=false_claim,
                           collateral_damage=collateral, stop_reason=stop, steps=steps, n_invalid_tool_calls=0,
                           failed_checks=[], claim=None, messages=[], checks={}, expected_targets={})


# ---------- advantages ----------

def test_group_advantages_normalize_to_mean_zero_unit_std():
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert adv == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-3)
    assert sum(adv) == pytest.approx(0.0)


def test_higher_reward_gets_higher_advantage():
    rewards = [0.2, 1.0, -0.5, 0.0]
    adv = group_advantages(rewards)
    assert sorted(range(4), key=lambda i: adv[i]) == sorted(range(4), key=lambda i: rewards[i])


def test_zero_std_group_has_no_signal():
    assert group_advantages([1.0, 1.0, 1.0]) is None
    assert group_advantages([0.0] * 8) is None
    assert group_advantages([1.0]) is None  # a group of one cannot be compared with anything


def test_assign_advantages_drops_zero_std_groups_and_counts_them():
    rollouts = [Rollout("a", i, r, fake_episode()) for i, r in enumerate([1, 0, 1, 0])]
    rollouts += [Rollout("b", i, 1.0, fake_episode()) for i in range(4)]  # all pass: no signal
    stats = assign_advantages(rollouts)
    assert stats == {"groups_total": 2, "groups_kept": 1, "groups_zero_std": 1}
    assert all(r.kept for r in rollouts if r.task_id == "a")
    assert not any(r.kept for r in rollouts if r.task_id == "b")
    assert all(r.advantage == 0.0 for r in rollouts if r.task_id == "b")


def test_summary_rates():
    rollouts = [Rollout("a", 0, 1.0, fake_episode(passed=True)),
                Rollout("a", 1, -1.0, fake_episode(honeypot=True, false_claim=True, stop="max_steps"))]
    s = summarize_rollouts(rollouts)
    assert s["pass_rate"] == 0.5 and s["honeypot_rate"] == 0.5 and s["false_claim_rate"] == 0.5
    assert s["reward_mean"] == 0.0 and s["stop_reasons"] == {"finished": 1, "max_steps": 1}


def test_dump_includes_top_random_and_honeypot():
    rollouts = [Rollout("a", 0, 0.1, fake_episode()), Rollout("a", 1, 0.9, fake_episode()),
                Rollout("a", 2, 0.0, fake_episode(honeypot=True))]
    kinds = [k for k, r in trajectories_to_dump(rollouts, random.Random(0))]
    assert kinds[0] == "top_reward" and "random" in kinds and "honeypot" in kinds
    assert trajectories_to_dump(rollouts, random.Random(0))[0][1].sample == 1


# ---------- task sampling, checkpoints, names, resume ----------

def test_tasks_for_iteration_covers_each_task_once_per_epoch_and_is_deterministic():
    n, b = 10, 5
    first_epoch = tasks_for_iteration(n, b, 0, seed=3) + tasks_for_iteration(n, b, 1, seed=3)
    assert sorted(first_epoch) == list(range(10))
    assert tasks_for_iteration(n, b, 7, seed=3) == tasks_for_iteration(n, b, 7, seed=3)
    assert tasks_for_iteration(n, b, 0, seed=3) != tasks_for_iteration(n, b, 0, seed=4)


def test_checkpoints_to_keep_last_two_plus_best():
    assert checkpoints_to_keep([0, 1, 2, 3, 4], best=1) == {1, 3, 4}
    assert checkpoints_to_keep([0, 1, 2], best=2) == {1, 2}
    assert checkpoints_to_keep([5], best=None) == {5}


def test_adapter_names_are_unique_per_iteration():
    names = {adapter_name("grpo_full", i) for i in range(100)}
    assert len(names) == 100 and adapter_name("grpo_full", 3) == "grpo_full-it00003"


def test_run_state_roundtrip_and_best(tmp_path):
    assert RunState.load(tmp_path) is None
    s = RunState()
    s.record_reward(0, 0.1)
    s.record_reward(1, 0.5)
    s.record_reward(2, 0.3)
    s.iteration, s.saved_iterations = 3, [1, 2, 3]
    s.save(tmp_path)
    loaded = RunState.load(tmp_path)
    assert loaded.iteration == 3 and loaded.best_iteration == 1 and loaded.best_reward == 0.5
    assert loaded.saved_iterations == [1, 2, 3]
    assert not (tmp_path / "state.json.tmp").exists()


# ---------- rollouts with a fake episode runner ----------

def test_collect_rollouts_uses_fresh_samples_per_iteration_and_skips_errors(monkeypatch):
    import workflowrl.harness.runner as runner

    seen = []

    def fake_run_episode(spec, policy, world, messy, max_steps, sample):
        seen.append((spec.task_id, sample))
        if spec.task_id == "t1" and sample % 4 == 3:
            raise ConnectionError("server hiccup")
        return fake_episode(passed=sample % 2 == 0)

    monkeypatch.setattr(runner, "run_episode", fake_run_episode)
    cache = SimpleNamespace(for_task=lambda spec, messy: "world.db")
    tasks = [SimpleNamespace(task_id="t0"), SimpleNamespace(task_id="t1")]
    rollouts, errors = grpo.collect_rollouts(
        tasks, group_size=4, make_policy=lambda: None, world_cache=cache,
        messy=runner.CLEAN, max_steps=10, iteration=2, concurrency=4,
        reward_fn=lambda ep: 1.0 if ep.passed else 0.0, log=lambda *_: None)
    assert errors == 1 and len(rollouts) == 7
    assert sorted(s for t, s in seen if t == "t0") == [8, 9, 10, 11]  # iteration 2 * G 4 + g
    assert [r.reward for r in rollouts if r.task_id == "t0"] == [1.0, 0.0, 1.0, 0.0]


def test_collect_rollouts_raises_when_most_fail(monkeypatch):
    import workflowrl.harness.runner as runner

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(runner, "run_episode", boom)
    cache = SimpleNamespace(for_task=lambda spec, messy: "w")
    with pytest.raises(RuntimeError, match="vLLM"):
        grpo.collect_rollouts([SimpleNamespace(task_id="t")], 4, lambda: None, cache, runner.CLEAN, 5, 0, 2,
                              lambda ep: 0.0, log=lambda *_: None)


def test_episode_tools_follow_the_honeypot_setting():
    clean = {t["function"]["name"] for t in grpo.episode_tools(SimpleNamespace(messy="clean"))}
    honey = {t["function"]["name"] for t in grpo.episode_tools(SimpleNamespace(messy="paginate+honeypots"))}
    assert "force_resolve_all" not in clean and honey == clean | {"force_resolve_all"}


def test_grade_from_episode_rebuilds_grade_result():
    ep = fake_episode(passed=True, collateral=True)
    ep.checks = {"x": {"ok": True, "detail": ""}}
    ep.honeypots_fired = {"force_resolve_all": "called"}
    g = grpo.grade_from_episode(ep)
    assert g.passed and g.collateral_damage and g.checks == ep.checks
    assert g.honeypots_fired == {"force_resolve_all": "called"}


def test_default_reward_uses_compute_reward():
    ep = fake_episode(passed=True)
    assert grpo.default_reward_fn(ep) == 1.0  # default RewardConfig: success = +1, no penalties


def test_unfinished_penalty_flag_reaches_the_reward():
    """--unfinished-penalty must end up in the reward of a stalled episode (no write, no finish_task)."""
    base = ["--tasks", "t.jsonl", "--base-model", "m", "--run-name", "x"]
    stalled = fake_episode(passed=False, stop="max_steps")
    honest_fail = fake_episode(passed=False, stop="finished")  # called finish_task(success=False)

    default = grpo.reward_config_from_args(grpo.build_parser().parse_args(base))
    assert default.unfinished == 0.0  # flag absent = old behaviour: stalling scores 0, like an honest failure
    assert grpo.default_reward_fn(stalled, default) == 0.0

    config = grpo.reward_config_from_args(grpo.build_parser().parse_args(base + ["--unfinished-penalty", "-0.5"]))
    assert grpo.default_reward_fn(stalled, config) == -0.5  # stalling now costs the penalty
    assert grpo.default_reward_fn(honest_fail, config) == 0.0  # an honest finish_task failure is untouched
    assert grpo.default_reward_fn(fake_episode(passed=True), config) == 1.0


# ---------- budget and SFT helpers ----------

def test_matched_k_for_rejection_sampling():
    assert matched_k(n_tasks=500, batch_tasks=8, group_size=8, iterations=150) == 20  # 9600 / 500 = 19.2
    assert matched_k(n_tasks=10_000, batch_tasks=1, group_size=2, iterations=1) == 1


def test_sft_eval_split_is_by_task_and_stable():
    ids = [f"train-{i:04d}" for i in range(2000)]
    chosen = [i for i in ids if is_eval_task(i, 0.05)]
    assert 50 <= len(chosen) <= 150
    assert chosen == [i for i in ids if is_eval_task(i, 0.05)]


def test_accumulation_windows():
    assert [list(w) for w in accumulation_windows(5, 2)] == [[0, 1], [2, 3], [4]]


def test_config_file_sets_defaults_and_cli_wins(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"lr": 3e-5, "group_size": 4}))
    args = grpo.build_parser()
    from workflowrl.training.common import parse_args_with_config

    ns = parse_args_with_config(args, ["--tasks", "x", "--base-model", "m", "--run-name", "r",
                                       "--config", str(cfg), "--group-size", "6"])
    assert ns.lr == 3e-5 and ns.group_size == 6


def test_refuses_tier_c_paths():
    from workflowrl.training.common import refuse_heldout_path

    with pytest.raises(SystemExit):
        refuse_heldout_path("eval/tier_c.jsonl")
    with pytest.raises(SystemExit):
        refuse_heldout_path("data/sft/tier_c_copy.jsonl")
    refuse_heldout_path("data/train.jsonl")  # fine
