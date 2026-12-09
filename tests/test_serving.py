"""Serving analysis (workflowrl.serving.bench / measure) on synthetic episodes: no GPU, no server."""

import json

import pytest

from workflowrl.serving import bench, measure


def ep(policy_seconds, wall, prompt=1000, completion=100, passed=True, task="t"):
    return {"task_id": task, "sample": 0, "passed": passed, "policy_seconds": policy_seconds, "wall_seconds": wall,
            "steps": len(policy_seconds), "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def m(label="sft", concurrency=1, batch=10.0, before=None, after=None):
    return {"label": label, "model": label, "concurrency": concurrency, "batch_seconds": batch,
            "metrics_before": before, "metrics_after": after}


def test_percentile_matches_linear_interpolation():
    xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert bench.percentile(xs, 50) == pytest.approx(5.5)
    assert bench.percentile(xs, 90) == pytest.approx(9.1)
    assert bench.percentile(xs, 0) == 1 and bench.percentile(xs, 100) == 10
    assert bench.percentile([3.0], 99) == 3.0
    assert bench.percentile([], 50) is None


def test_run_stats_by_hand():
    # two episodes: 3 calls (1+1+2 s) in a 5 s episode, 1 call (4 s) in a 5 s episode; batch took 10 s
    eps = [ep([1.0, 1.0, 2.0], 5.0, prompt=3000, completion=300, passed=True, task="a"),
           ep([4.0], 5.0, prompt=1000, completion=100, passed=False, task="b")]
    s = bench.run_stats(m(batch=10.0), eps)
    assert s["n_episodes"] == 2 and s["n_calls"] == 4
    assert s["pass1"] == 0.5
    assert s["steps_per_episode"] == 2.0
    assert s["call_mean_s"] == pytest.approx(2.0)
    assert s["call_p50_s"] == pytest.approx(1.5)
    assert s["prompt_tokens_per_call"] == 1000 and s["output_tokens_per_call"] == 100
    assert s["output_tokens_per_s_per_stream"] == pytest.approx(400 / 8)  # 400 output tokens in 8 s of calls
    assert s["model_share"] == pytest.approx(8 / 10)  # 8 s of calls in 10 s of episodes
    assert s["episodes_per_min"] == pytest.approx(12.0)  # 2 episodes in 10 s
    assert s["calls_per_s"] == pytest.approx(0.4)
    assert s["output_tokens_per_s"] == pytest.approx(40.0)
    assert s["effective_concurrency"] == pytest.approx(1.0)  # 10 s of episodes in a 10 s batch
    assert s["gpu_seconds_per_episode"] == pytest.approx(5.0)
    assert s["server"] is None  # no /metrics snapshots


def test_effective_concurrency_and_gpus():
    eps = [ep([1.0], 8.0, task=str(i)) for i in range(4)]  # 4 episodes of 8 s each, all done in a 10 s batch
    s = bench.run_stats(m(concurrency=8, batch=10.0), eps, n_gpus=2)
    assert s["effective_concurrency"] == pytest.approx(3.2)
    assert s["gpu_seconds_per_episode"] == pytest.approx(10 * 2 / 4)


def test_server_split_uses_the_difference_of_snapshots():
    before = {"vllm:e2e_request_latency_seconds_sum": 100.0, "vllm:e2e_request_latency_seconds_count": 50,
              "vllm:time_to_first_token_seconds_sum": 10.0, "vllm:time_to_first_token_seconds_count": 50,
              "vllm:time_per_output_token_seconds_sum": 1.0, "vllm:time_per_output_token_seconds_count": 100,
              "vllm:prefix_cache_hits_total": 0.0, "vllm:prefix_cache_queries_total": 0.0}
    after = {"vllm:e2e_request_latency_seconds_sum": 112.0, "vllm:e2e_request_latency_seconds_count": 60,
             "vllm:time_to_first_token_seconds_sum": 11.0, "vllm:time_to_first_token_seconds_count": 60,
             "vllm:time_per_output_token_seconds_sum": 1.5, "vllm:time_per_output_token_seconds_count": 200,
             "vllm:prefix_cache_hits_total": 900.0, "vllm:prefix_cache_queries_total": 1000.0}
    sv = bench.server_split(m(before=before, after=after))
    assert sv["e2e_mean_s"] == pytest.approx(1.2)  # 12 s over 10 requests
    assert sv["server_requests"] == 10
    assert sv["ttft_mean_s"] == pytest.approx(0.1)
    assert sv["inter_token_mean_s"] == pytest.approx(0.005)  # old metric name used as fallback
    assert sv["prefix_cache_hit_rate"] == pytest.approx(0.9)
    assert sv["prefill_mean_s"] is None  # not exported -> n/a, not 0
    assert bench.server_split(m(before=None, after=after)) is None


def test_parse_prometheus_sums_labels_and_drops_buckets_and_timestamps():
    text = """# HELP vllm:e2e_request_latency_seconds Histogram
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="0.5",model_name="Q"} 3.0
vllm:e2e_request_latency_seconds_sum{model_name="Q",engine="0"} 2.5
vllm:e2e_request_latency_seconds_sum{model_name="Q",engine="1"} 1.5
vllm:e2e_request_latency_seconds_count{model_name="Q"} 4.0
vllm:prefix_cache_hits_created{model_name="Q"} 1.7e9
python_gc_objects_collected_total{generation="0"} 12.0
garbage line
"""
    parsed = measure.parse_prometheus(text)
    assert parsed == {"vllm:e2e_request_latency_seconds_sum": 4.0, "vllm:e2e_request_latency_seconds_count": 4.0}
    assert measure.parse_prometheus(None) is None


def test_server_root():
    assert measure.server_root("http://localhost:8123/v1") == "http://localhost:8123"
    assert measure.server_root("http://localhost:8123/v1/") == "http://localhost:8123"


def _write_run(root, name, measure_record, episodes):
    d = root / name
    d.mkdir()
    (d / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    if measure_record is not None:
        (d / measure.MEASURE_FILE).write_text(json.dumps(measure_record))


def test_report_end_to_end_and_cost(tmp_path):
    eps = [ep([1.0, 1.0], 2.5, passed=i % 2 == 0, task=str(i)) for i in range(4)]
    _write_run(tmp_path, "serving_base_c1", m("base", 1, batch=10.0), eps)
    _write_run(tmp_path, "serving_sft_c1", m("sft", 1, batch=10.0), eps)
    _write_run(tmp_path, "serving_sft_c8", m("sft", 8, batch=2.0), eps)
    _write_run(tmp_path, "serving_sft_c32", None, eps[:1])  # interrupted: no measure.json -> ignored
    bench.main([str(tmp_path), "--gpu-hour-usd", "3.60", "--hardware", "Fake GPU"])

    data = json.loads((tmp_path / "serving.json").read_text())
    assert [(r["label"], r["concurrency"]) for r in data["runs"]] == [("base", 1), ("sft", 1), ("sft", 8)]
    cost = {r["label"]: r for r in data["cost"]}
    assert cost["sft"]["concurrency"] == 8  # the fastest sft measurement is used
    assert cost["sft"]["gpu_seconds_per_episode"] == pytest.approx(0.5)
    # 1000 episodes x 0.5 GPU-s = 500 GPU-s = 0.1389 GPU-h; x $3.60 = $0.50; pass^1 = 0.5 -> $1.00 per 1K solved
    assert cost["sft"]["usd_per_1k"] == pytest.approx(0.5)
    assert cost["sft"]["usd_per_1k_solved"] == pytest.approx(1.0)
    assert cost["base"]["usd_per_1k"] == pytest.approx(2.5)
    assert data["assumed_gpu_hour_usd"] == 3.60

    md = (tmp_path / "serving.md").read_text()
    assert "assumption" in md and "How to read this" in md and "Definitions" in md
    assert "Fake GPU" in md and "Not available" in md  # no /metrics in these synthetic runs


def test_report_with_nothing_measured(tmp_path):
    bench.main([str(tmp_path)])
    assert "No complete measurements" in (tmp_path / "serving.md").read_text()


# ---------- measure.main with a fake server (scripted client, no GPU) ----------

class _FakeClient:
    """Every chat request answers with one finish_task call (the episode then ends)."""

    def __init__(self):
        from types import SimpleNamespace as NS
        self.n_requests = 0

        def create(**kwargs):
            self.n_requests += 1
            call = NS(id="c1", type="function",
                      function=NS(name="finish_task", arguments='{"summary": "done", "success": true}'))
            msg = NS(content="", tool_calls=[call])
            return NS(choices=[NS(message=msg, finish_reason="tool_calls")],
                      usage=NS(prompt_tokens=500, completion_tokens=20))

        self.chat = NS(completions=NS(create=create))


@pytest.fixture(scope="module")
def task_file(tmp_path_factory):
    from workflowrl.harness.runner import WorldCache
    from workflowrl.tasks.generator import generate_solvable_tasks, save_tasks, split_combinations

    d = tmp_path_factory.mktemp("serving_tasks")
    world = WorldCache(d / "worlds").get(1)
    combos, exclude = split_combinations("train", 1)
    tasks, _ = generate_solvable_tasks(world, 3, combos, 0, exclude)
    path = d / "train.jsonl"
    save_tasks(tasks, path)
    return path


def test_measure_main_is_all_or_nothing_and_idempotent(tmp_path, task_file, monkeypatch):
    clients = []
    real_policy = measure.OpenAICompatPolicy

    def fake_policy(**kw):
        clients.append(_FakeClient())
        return real_policy(client=clients[-1], **kw)

    snapshots = iter(['vllm:e2e_request_latency_seconds_sum{m="x"} 1.0\nvllm:e2e_request_latency_seconds_count 1',
                      'vllm:e2e_request_latency_seconds_sum{m="x"} 4.0\nvllm:e2e_request_latency_seconds_count 4'])
    monkeypatch.setattr(measure, "OpenAICompatPolicy", fake_policy)
    monkeypatch.setattr(measure, "fetch_metrics_text", lambda url: next(snapshots, None))

    run_dir = tmp_path / "serving_sft_c8"
    args = ["--tasks", str(task_file), "--split", "train", "--limit", "3", "--model", "sft", "--concurrency", "8",
            "--run-dir", str(run_dir)]
    measure.main(args)
    rec = json.loads((run_dir / measure.MEASURE_FILE).read_text())
    assert rec["n_episodes"] == 3 and rec["concurrency"] == 8 and rec["batch_seconds"] > 0
    assert clients[0].n_requests == 1 + 3  # warm-up + one call per episode
    s = bench.run_stats(rec, [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()])
    assert s["server"]["e2e_mean_s"] == pytest.approx(1.0)  # (4 - 1) s over (4 - 1) requests

    measure.main(args)  # already measured: nothing runs
    assert len(clients) == 1

    (run_dir / measure.MEASURE_FILE).unlink()  # pretend it was interrupted after some episodes
    measure.main(args)  # the leftover folder is deleted and the whole measurement is redone
    assert len(clients) == 2 and clients[1].n_requests == 4
    assert len((run_dir / "episodes.jsonl").read_text().splitlines()) == 3
