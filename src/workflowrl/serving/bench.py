"""Serving report: latency, throughput and cost, computed from the measurement folders measure.py wrote.

    python -m workflowrl.serving.bench runs/serving --gpu-hour-usd 2.50 --hardware "NVIDIA H200"

Reads every <serving dir>/*/ that has measure.json + episodes.jsonl, writes <serving dir>/serving.md (tables and a
"how to read this" section) and serving.json (the same numbers, machine-readable). Every number comes from
those files; the only assumed number is the $/GPU-hour price, and the report says so.

Definitions (also printed in the report):
    call            one policy call = one chat-completions request = one assistant turn (may hold several tool calls)
    call latency    client-side wall time of one call (episodes.jsonl `policy_seconds`): request sent -> full
                    answer parsed. At concurrency 1 there is no queueing, so this is pure latency.
    tokens/call     sum of prompt (input) or completion (output) tokens over all calls / number of calls
    episode time    `wall_seconds`: fresh world copy -> last call -> grading done
    model share     sum(policy_seconds) / sum(wall_seconds): the part of an episode spent waiting for the model;
                    the rest is our tools (SQLite), the grader and harness bookkeeping
    batch time      wall time of the whole run_batch call (measure.json `batch_seconds`)
    throughput      episodes / batch time, calls / batch time, output tokens / batch time
    effective concurrency   sum(episode wall_seconds) / batch time = how many episodes were in flight on average
                    (lower than the setting when there are few episodes: the last ones finish alone)
    GPU-seconds per episode = batch time x GPUs / episodes;   cost per 1K tasks = 1000 x that / 3600 x $/GPU-hour
"""

import argparse
import json
import math
from pathlib import Path

from workflowrl.harness.batch import EPISODES_FILE, read_episodes
from workflowrl.serving.measure import MEASURE_FILE

DEFAULT_GPU_HOUR_USD = 2.50

# vLLM histograms (seconds) whose per-request mean we report, if the server exposes them. Several names per entry:
# vLLM renamed some metrics between versions (time_per_output_token -> inter_token_latency); the first one found wins.
SERVER_HISTOGRAMS = {
    "e2e": ["vllm:e2e_request_latency_seconds"],
    "queue": ["vllm:request_queue_time_seconds"],
    "prefill": ["vllm:request_prefill_time_seconds"],
    "decode": ["vllm:request_decode_time_seconds"],
    "ttft": ["vllm:time_to_first_token_seconds"],
    "inter_token": ["vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds"],
}
PREFIX_CACHE_HITS = ["vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total", "vllm:prefix_cache_hits"]
PREFIX_CACHE_QUERIES = ["vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total",
                        "vllm:prefix_cache_queries"]


# ---------- small statistics helpers ----------

def percentile(values: list[float], q: float) -> float | None:
    """q-th percentile (q in 0..100) with linear interpolation between the two nearest ranks (numpy's default).
    None for an empty list."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _delta(before: dict | None, after: dict | None, names: list[str]) -> float | None:
    """after - before for the first metric name present in both snapshots."""
    if not before or not after:
        return None
    for name in names:
        if name in before and name in after:
            return after[name] - before[name]
    return None


def server_split(measure: dict) -> dict | None:
    """Per-request means from vLLM's own histograms, for the requests of THIS measurement only (the difference
    between the snapshot after and before the batch). None if /metrics was not readable."""
    before, after = measure.get("metrics_before"), measure.get("metrics_after")
    if not before or not after:
        return None
    out: dict = {}
    for key, names in SERVER_HISTOGRAMS.items():
        d_sum = _delta(before, after, [n + "_sum" for n in names])
        d_count = _delta(before, after, [n + "_count" for n in names])
        out[f"{key}_mean_s"] = _ratio(d_sum, d_count) if d_sum is not None and d_count else None
        if key == "e2e":
            out["server_requests"] = d_count
    hits, queries = _delta(before, after, PREFIX_CACHE_HITS), _delta(before, after, PREFIX_CACHE_QUERIES)
    out["prefix_cache_hit_rate"] = _ratio(hits, queries) if hits is not None and queries else None
    return out if any(v is not None for v in out.values()) else None


# ---------- one measurement ----------

def run_stats(measure: dict, episodes: list[dict], n_gpus: int = 1) -> dict:
    """Every number for one measurement folder (one model at one concurrency)."""
    calls = [s for e in episodes for s in e.get("policy_seconds", [])]
    n_calls = len(calls)
    prompt = sum(e["usage"].get("prompt_tokens", 0) for e in episodes)
    completion = sum(e["usage"].get("completion_tokens", 0) for e in episodes)
    walls = [e["wall_seconds"] for e in episodes]
    batch = measure["batch_seconds"]
    n = len(episodes)
    gpu_s = batch * n_gpus / n if n else None
    return {
        "label": measure["label"],
        "model": measure["model"],
        "concurrency": measure["concurrency"],
        "n_episodes": n,
        "n_calls": n_calls,
        "pass1": _ratio(sum(bool(e["passed"]) for e in episodes), n),
        "steps_per_episode": _ratio(n_calls, n),
        "call_p50_s": percentile(calls, 50),
        "call_p90_s": percentile(calls, 90),
        "call_p99_s": percentile(calls, 99),
        "call_mean_s": _ratio(sum(calls), n_calls),
        "prompt_tokens_per_call": _ratio(prompt, n_calls),
        "output_tokens_per_call": _ratio(completion, n_calls),
        "output_tokens_per_s_per_stream": _ratio(completion, sum(calls)),
        "episode_p50_s": percentile(walls, 50),
        "episode_p90_s": percentile(walls, 90),
        "model_share": _ratio(sum(calls), sum(walls)),
        "batch_seconds": batch,
        "episodes_per_min": _ratio(n * 60, batch),
        "calls_per_s": _ratio(n_calls, batch),
        "output_tokens_per_s": _ratio(completion, batch),
        "effective_concurrency": _ratio(sum(walls), batch),
        "gpu_seconds_per_episode": gpu_s,
        "server": server_split(measure),
    }


def load_measurements(serving_dir: str | Path, n_gpus: int = 1) -> list[dict]:
    """run_stats for every complete measurement folder, sorted by label then concurrency. Folders without
    measure.json (an interrupted measurement) are ignored."""
    stats = []
    for d in sorted(Path(serving_dir).iterdir()):
        if not (d / MEASURE_FILE).is_file():
            continue
        measure = json.loads((d / MEASURE_FILE).read_text())
        s = run_stats(measure, read_episodes(d / EPISODES_FILE), n_gpus)
        s["run_dir"] = str(d)
        stats.append(s)
    return sorted(stats, key=lambda s: (s["label"], s["concurrency"]))


def cost_rows(stats: list[dict], gpu_hour_usd: float) -> list[dict]:
    """Per model: the measurement with the highest episodes/min, and its cost per 1K tasks (1 task = 1 episode)."""
    best: dict[str, dict] = {}
    for s in stats:
        if s["episodes_per_min"] is None:
            continue
        if s["label"] not in best or s["episodes_per_min"] > best[s["label"]]["episodes_per_min"]:
            best[s["label"]] = s
    rows = []
    for label, s in sorted(best.items()):
        gpu_hours_1k = s["gpu_seconds_per_episode"] * 1000 / 3600
        usd_1k = gpu_hours_1k * gpu_hour_usd
        rows.append({
            "label": label, "concurrency": s["concurrency"], "episodes_per_min": s["episodes_per_min"],
            "gpu_seconds_per_episode": s["gpu_seconds_per_episode"], "gpu_hours_per_1k": gpu_hours_1k,
            "usd_per_1k": usd_1k, "pass1": s["pass1"],
            "usd_per_1k_solved": usd_1k / s["pass1"] if s["pass1"] else None,
        })
    return rows


# ---------- markdown ----------

def _f(x, digits: int = 2, scale: float = 1.0, suffix: str = "") -> str:
    return "n/a" if x is None else f"{x * scale:.{digits}f}{suffix}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


HOW_TO_READ = """\
## How to read this

**What happened.** One vLLM server on one GPU served the base model and the SFT LoRA adapter (`sft_full_s0`) at
the same time; a request picks one by its model name. Real tasks (the first Tier A tasks, clean worlds, one sample
each, temperature 0.7) ran through the normal evaluation harness. Each row above is one batch of episodes at a fixed
*concurrency* (how many episodes run at once). These episodes are NOT evaluation results: the pass^1 column is there
only so cost can be put per *solved* task, and with ~30 episodes it is very noisy (use the evaluation report instead).

**Latency (first table).** At concurrency 1 the GPU serves one request at a time, so a call's time is pure model time:
read the prompt (*prefill*) and then write the answer one token at a time (*decode*). p50 is the typical call, p90/p99
the slow tail. An agent makes many calls per task, so episode time is roughly calls x call latency; the *model share*
column says how much of an episode is spent waiting for the model (the rest is our SQLite tools and the grader).
If the SFT model is faster per *episode*, check whether that is because each call is faster or because it needs
fewer calls / shorter answers (steps and output tokens per call).

**Where the time of one call goes (server-side table).** vLLM measures each request itself: *queue* (waiting for a
free slot), *prefill* (processing the prompt), *decode* (generating). *TTFT* (time to first token) = queue + prefill.
*Inter-token* latency is the time per generated token during decode. Prompts in an agent loop grow every turn, but
each new prompt starts with the previous one, so vLLM's *prefix cache* reuses most of the prefill work (hit rate =
fraction of prompt tokens it did not have to recompute). Client latency minus server e2e is the overhead outside the
engine: HTTP, chat template, tokenizing, tool-call parsing (and, at high concurrency, our own Python client threads
waiting their turn). Server numbers are means over this measurement's requests only: vLLM's counters are read
before and after each batch and the difference is used.

**Throughput (second table).** With more episodes at once, vLLM batches their requests into the same GPU passes:
each call gets slower (more work per pass), but many more calls finish per second. *Effective concurrency* shows how
many episodes were really in flight on average: with few episodes, the end of a batch runs almost empty, so the
numbers at high concurrency are a lower bound on steady-state throughput.

**Cost.** A GPU-hour costs the same whether it serves 1 or 32 episodes, so cost per task = GPU time / episodes
finished in that time, taken at the concurrency with the best throughput. The $/GPU-hour is an ASSUMPTION (a
parameter), not a quote: it does not include CPU, memory, storage or idle time. Cost per 1K *solved* tasks divides
by pass^1 from these few episodes, so treat it as a rough indication only."""


def render(stats: list[dict], gpu_hour_usd: float, hardware: str, n_gpus: int, tasks_note: str) -> str:
    out = ["# WorkflowRL serving measurements", "",
           f"Hardware: {hardware} x {n_gpus} (one vLLM server, base model + LoRA adapter). Tasks: {tasks_note}. "
           "Every number below is measured from the episodes.jsonl / measure.json files in this folder, except the "
           f"price: **${gpu_hour_usd:.2f} per GPU-hour is an assumption** (set GPU_HOUR_USD), not a quote.", ""]
    if not stats:
        return "\n".join(out + ["No complete measurements found.", ""])

    c1 = [s for s in stats if s["concurrency"] == 1]
    out += ["## Latency at concurrency 1 (one episode at a time: pure latency)", ""]
    out += _table(
        ["model", "episodes", "calls", "call p50 / p90 / p99 (s)", "in / out tokens per call", "out tok/s (1 stream)",
         "calls per episode", "episode p50 / p90 (s)", "model share of episode", "pass^1 (noisy)"],
        [[s["label"], str(s["n_episodes"]), str(s["n_calls"]),
          f"{_f(s['call_p50_s'])} / {_f(s['call_p90_s'])} / {_f(s['call_p99_s'])}",
          f"{_f(s['prompt_tokens_per_call'], 0)} / {_f(s['output_tokens_per_call'], 0)}",
          _f(s["output_tokens_per_s_per_stream"], 0), _f(s["steps_per_episode"], 1),
          f"{_f(s['episode_p50_s'], 1)} / {_f(s['episode_p90_s'], 1)}", _f(s["model_share"], 0, 100, "%"),
          _f(s["pass1"])] for s in c1] or [["(no concurrency-1 measurement)"] + [""] * 9])

    server = [s for s in stats if s["server"]]
    out += ["", "## Where the time of one call goes (vLLM's own per-request means)", ""]
    if server:
        out += _table(
            ["model", "concurrency", "client call mean (s)", "server e2e (s)", "queue (s)", "prefill (s)", "decode (s)",
             "TTFT (s)", "inter-token (ms)", "prefix-cache hit rate", "outside engine (s)"],
            [[s["label"], str(s["concurrency"]), _f(s["call_mean_s"], 3), _f(s["server"]["e2e_mean_s"], 3),
              _f(s["server"]["queue_mean_s"], 3), _f(s["server"]["prefill_mean_s"], 3),
              _f(s["server"]["decode_mean_s"], 3), _f(s["server"]["ttft_mean_s"], 3),
              _f(s["server"]["inter_token_mean_s"], 1, 1000), _f(s["server"]["prefix_cache_hit_rate"], 0, 100, "%"),
              _f(None if s["server"]["e2e_mean_s"] is None or s["call_mean_s"] is None
                 else s["call_mean_s"] - s["server"]["e2e_mean_s"], 3)] for s in server])
        out += ["", "n/a = this vLLM version does not export that metric."]
    else:
        out += ["Not available: vLLM's /metrics endpoint could not be read during the measurements "
                "(skipped; the client-side numbers above do not depend on it)."]

    out += ["", "## Throughput by concurrency", ""]
    out += _table(
        ["model", "concurrency", "episodes", "batch time (s)", "episodes/min", "calls/s", "output tok/s",
         "effective concurrency", "call p50 / p90 under load (s)"],
        [[s["label"], str(s["concurrency"]), str(s["n_episodes"]), _f(s["batch_seconds"], 1),
          _f(s["episodes_per_min"], 1), _f(s["calls_per_s"], 2), _f(s["output_tokens_per_s"], 0),
          _f(s["effective_concurrency"], 1), f"{_f(s['call_p50_s'])} / {_f(s['call_p90_s'])}"] for s in stats])

    out += ["", f"## Cost per 1K tasks (ASSUMED ${gpu_hour_usd:.2f}/GPU-hour; 1 task = 1 episode)", ""]
    out += _table(
        ["model", "at concurrency", "episodes/min", "GPU-seconds per episode", "GPU-hours per 1K tasks",
         "$ per 1K tasks", "$ per 1K solved tasks (÷ noisy pass^1)"],
        [[r["label"], str(r["concurrency"]), _f(r["episodes_per_min"], 1), _f(r["gpu_seconds_per_episode"], 2),
          _f(r["gpu_hours_per_1k"], 3), _f(r["usd_per_1k"]), _f(r["usd_per_1k_solved"])]
         for r in cost_rows(stats, gpu_hour_usd)])
    out += ["", HOW_TO_READ, "", "## Definitions", "", __doc__.split("Definitions (also printed in the report):")[1]
            .strip("\n"), ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Serving report from the measurement folders in a serving dir.")
    p.add_argument("serving_dir", help="folder holding the measurement folders (e.g. runs/serving)")
    p.add_argument("--gpu-hour-usd", type=float, default=DEFAULT_GPU_HOUR_USD,
                   help=f"ASSUMED price of one GPU-hour (default {DEFAULT_GPU_HOUR_USD})")
    p.add_argument("--gpus", type=int, default=1, help="GPUs the server used")
    p.add_argument("--hardware", default="unknown GPU", help="GPU name for the report (e.g. from nvidia-smi)")
    p.add_argument("--tasks-note", default="first Tier A tasks, clean worlds, k=1, temperature 0.7")
    args = p.parse_args(argv)
    serving_dir = Path(args.serving_dir)
    stats = load_measurements(serving_dir, args.gpus)
    text = render(stats, args.gpu_hour_usd, args.hardware, args.gpus, args.tasks_note)
    (serving_dir / "serving.md").write_text(text)
    payload = {"assumed_gpu_hour_usd": args.gpu_hour_usd, "gpus": args.gpus, "hardware": args.hardware,
               "tasks": args.tasks_note, "runs": stats, "cost": cost_rows(stats, args.gpu_hour_usd)}
    (serving_dir / "serving.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(text)
    print(f"Wrote {serving_dir / 'serving.md'} and {serving_dir / 'serving.json'}")


if __name__ == "__main__":
    main()
