# WorkflowRL serving measurements

Hardware: NVIDIA H200 NVL x 1 (one vLLM server, base model + LoRA adapter). Tasks: first 30 tasks of tier_a.jsonl, clean worlds, k=1, temperature 0.7. Every number below is measured from the episodes.jsonl / measure.json files in this folder, except the price: **$2.50 per GPU-hour is an assumption** (set GPU_HOUR_USD), not a quote.

## Latency at concurrency 1 (one episode at a time: pure latency)

| model | episodes | calls | call p50 / p90 / p99 (s) | in / out tokens per call | out tok/s (1 stream) | calls per episode | episode p50 / p90 (s) | model share of episode | pass^1 (noisy) |
|---|---|---|---|---|---|---|---|---|---|
| base | 30 | 966 | 0.18 / 0.46 / 1.35 | 7952 / 46 | 181 | 32.2 | 7.0 / 17.0 | 91% | 0.07 |
| sft_full_s0 | 30 | 512 | 0.30 / 0.72 / 3.68 | 7222 / 68 | 125 | 17.1 | 8.2 / 17.2 | 87% | 0.53 |

## Where the time of one call goes (vLLM's own per-request means)

| model | concurrency | client call mean (s) | server e2e (s) | queue (s) | prefill (s) | decode (s) | TTFT (s) | inter-token (ms) | prefix-cache hit rate | outside engine (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 0.255 | 0.247 | 0.000 | 0.011 | 0.227 | 0.020 | 5.0 | 98% | 0.008 |
| base | 32 | 0.573 | 0.562 | 0.000 | 0.026 | 0.517 | 0.046 | 11.7 | 99% | 0.011 |
| sft_full_s0 | 1 | 0.539 | 0.534 | 0.000 | 0.017 | 0.508 | 0.026 | 7.6 | 96% | 0.005 |
| sft_full_s0 | 8 | 0.679 | 0.672 | 0.000 | 0.021 | 0.634 | 0.034 | 9.6 | 99% | 0.007 |
| sft_full_s0 | 32 | 0.949 | 0.938 | 0.000 | 0.028 | 0.891 | 0.046 | 13.5 | 99% | 0.011 |

n/a = this vLLM version does not export that metric.

## Throughput by concurrency

| model | concurrency | episodes | batch time (s) | episodes/min | calls/s | output tok/s | effective concurrency | call p50 / p90 under load (s) |
|---|---|---|---|---|---|---|---|---|
| base | 1 | 30 | 269.8 | 6.7 | 3.58 | 165 | 1.0 | 0.18 / 0.46 |
| base | 32 | 30 | 44.0 | 40.9 | 22.66 | 1022 | 14.5 | 0.41 / 1.14 |
| sft_full_s0 | 1 | 30 | 319.1 | 5.6 | 1.60 | 108 | 1.0 | 0.30 / 0.72 |
| sft_full_s0 | 8 | 30 | 70.5 | 25.5 | 7.33 | 491 | 5.6 | 0.40 / 0.91 |
| sft_full_s0 | 32 | 30 | 40.7 | 44.2 | 12.87 | 864 | 13.1 | 0.56 / 1.34 |

## Cost per 1K tasks (ASSUMED $2.50/GPU-hour; 1 task = 1 episode)

| model | at concurrency | episodes/min | GPU-seconds per episode | GPU-hours per 1K tasks | $ per 1K tasks | $ per 1K solved tasks (÷ noisy pass^1) |
|---|---|---|---|---|---|---|
| base | 32 | 40.9 | 1.47 | 0.407 | 1.02 | 30.56 |
| sft_full_s0 | 32 | 44.2 | 1.36 | 0.377 | 0.94 | 1.77 |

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
by pass^1 from these few episodes, so treat it as a rough indication only.

## Definitions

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
