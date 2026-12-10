# Transfer test: tau2-bench retail

**Status (Dec 9 2026):** code written and tested offline (fake OpenAI-compatible server). Nothing has been run on a GPU
or against a paid API yet, so this page reports **no scores**. Every number here is either verified from the tau2-bench
source or marked as an estimate.

## 1. What it measures, and why it is the transfer test

tau2-bench (Sierra Research, github.com/sierra-research/tau2-bench) puts an **agent** in a customer-service chat. A
second LLM, the **user simulator**, plays the customer: it gets a hidden scenario ("you want to return the blue
keyboard from order #W123...") and chats until it is satisfied or gives up. The agent has the retail store's tools
(look up user, order, product; cancel, modify, return, exchange) and a written policy it must follow.

Our models were trained only on the WorkflowRL workspace: different tools, different database, different wording,
no customer in the loop. So if an adapter trained in our world does better on tau2 retail than the base model, the
skill transferred ("learned the skill or memorized it?", "does a self-built env mean
anything?"). tau2's system prompt, policy and tools are used **unchanged**: that difference *is* the test.

### How tau2 scores one conversation (verified, tau2 v1.0.1 and v2.0.0 `evaluator.py`, `docs/evaluation.md`)

- `reward = product of the checks in the task's reward_basis`, each 0 or 1.
- Retail: 112 of 114 tasks have `reward_basis = ["DB", "NL_ASSERTION"]`, 2 have `["DB"]`.
  - **DB**: replay the reference actions on a fresh database; the agent passes if its final database hash is equal.
    Any path that reaches the same end state passes (like our grader: end state, not trajectory).
  - **NL_ASSERTION**: an LLM judge checks natural-language statements about the conversation. Only 40 retail tasks
    actually have assertions; for the other 72 the check is automatically 1.
  - `COMMUNICATE` is not in the retail basis, so no communication check runs.
- A conversation that stops for another reason (max steps, too many tool errors, agent error) gets reward 0.
- **Important quirk:** an *exception* (an API call that fails) is retried 3 times and then recorded as
  `infrastructure_error`, which tau2 **drops from the score** (it is not a 0). This includes the agent's own vLLM
  server refusing a prompt that is longer than its context. The summary shows the count per model; run it again with
  `--infra-as-fail` to see the score if they were failures.

### pass^k (verified, `tau2/metrics/agent_metrics.py`)

A conversation "passes" if reward == 1. With n trials of a task of which c passed, pass^k for that task is
`C(c, k) / C(n, k)`, averaged over tasks. This is exactly `workflowrl.harness.metrics.pass_hat_k`. pass^1 = average
success rate. tau2 removes infrastructure errors first. Our summary adds a 95% bootstrap CI over tasks (same helper
as every other table in the project).

### Tasks (verified, `data/tau2/domains/retail/split_tasks.json`)

114 retail tasks: split `base` = all 114 (what the 1.x leaderboard runs), `train` = 74, `test` = 40. We never train
on tau2, so the default is `base` (more tasks = tighter CIs). `TAU2_SPLIT=test` runs the 40-task split that RL papers
use when they *do* train on tau2's train split.

## 2. Which tau2-bench version (decision; proposed decision-log entry in §9)

Two current releases (checked Dec 9 2026, `git ls-remote --tags`): **v1.0.1** (the "1.x" leaderboard) and **v2.0.0**
(Dec 2026). v2.0.0 changes English retail (50 tasks replaced by reviewed versions; `text-v1` uses a frozen 50-task
subset), gives the user simulator a persona block, and switches the defaults to gpt-5.5 (user) and gpt-5.4-mini (NL
judge); its README says 2.0 scores are **not comparable** to 1.x. We pin **v1.0.1** (`TAU2_REF`): it is the release
with the long public history of 114-task retail numbers, and its text pipeline is simpler. v2.0.0 also works with our
scripts (tested offline: `TAU2_REF=v2.0.0`; the script then adds `--communicate-scorer substring`).

## 3. How tau2 calls models, and how we plug ours in (verified)

tau2 calls every model through **litellm** (`tau2/utils/llm_utils.py`, `completion(model=..., **llm_args)`), and sets
`litellm.drop_params = True` (unsupported arguments such as `seed` are dropped instead of failing).

- **Agent** = our model on vLLM. litellm's `openai/<name>` means "any OpenAI-compatible server"; `api_base` points
  it at vLLM:
  `--agent-llm openai/sft_full_s0 --agent-llm-args '{"api_base": "http://localhost:PORT/v1", "api_key": "EMPTY", "temperature": 0.0}'`.
  One vLLM server serves the base model (`--served-model-name base`) and every LoRA adapter by name
  (`--enable-lora --max-lora-rank 16 --lora-modules sft_full_s0=/path ...`, the same mechanism as `scc_eval.sh`).
  The request's `model` field picks the adapter. Verified end to end with a fake vLLM: each model name reached the
  server as sent.
- **User simulator, mode `local` (free, default):** `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` on a second vLLM server,
  litellm string `openai/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` with its own `api_base`.
- **User simulator, mode `haiku` (paid):** `anthropic/claude-haiku-5-5`. litellm passes the model id through to the
  Anthropic API (checked: `get_llm_provider("anthropic/claude-haiku-5-5") -> ("claude-haiku-5-5", "anthropic")`, and
  litellm's price table has it at $0.10 / $0.50 per M tokens). Three things matter, all checked offline on litellm's
  request builder:
  - tau2's default user args `{"temperature": 0.0}` must be **replaced**: Haiku 5.5 rejects non-default sampling
    parameters (HTTP 400). We pass `{"max_tokens": 4096}`.
  - Do **not** pass `reasoning_effort`: litellm turns it into `thinking: {type: enabled, budget_tokens}`, which Haiku
    5.5 rejects. Haiku 5.5 thinks adaptively by default (effort medium); thinking tokens are billed as output.
  - Without `max_tokens`, litellm asks for 128,000 output tokens; 4096 is plenty for a customer message + thinking.
  The key is read from `~/.config/workflowrl/anthropic_key` into `ANTHROPIC_API_KEY` (as `sft_data.sh` does), never
  on a command line; it does not appear in `results.json` or `run_meta.json`.
- **NL-assertion judge:** hard-coded in tau2 (`DEFAULT_LLM_NL_ASSERTIONS`, v1.0.1: gpt-4.1; no CLI flag).
  `src/workflowrl/transfer/tau2_run.py` launches tau2's CLI after pointing the judge at the user-simulator model.
  It also cuts the judge's reply down to its JSON object before tau2's bare `json.loads` (non-OpenAI models often add
  ```` ```json ```` fences; without this, every judged conversation would be re-run 3 times and then dropped as an
  infrastructure error). Verified offline: a fenced reply is parsed once and its verdict is kept.
- **No OpenAI calls, ever:** the job sets `OPENAI_API_KEY` to a dummy value, so anything that would reach
  api.openai.com fails loudly instead of costing money.

## 4. Known differences from our own evaluation (honest list)

| | our harness | tau2 run here |
|---|---|---|
| prompt, tools, policy | ours | tau2's (unchanged: that is the transfer) |
| who speaks | agent only | agent + simulated customer |
| grading | deterministic SQL checks | DB hash (deterministic) × LLM judge on 40/114 tasks |
| malformed `<tool_call>` text | repaired (`policies.repair_tool_calls`) | **not repaired** |
| temperature | 0.7 | 0.0 (tau2's convention; `TAU2_AGENT_TEMPERATURE`) |
| step cap | 80 agent steps | tau2's 200 steps (its own counting) |
| context | `MAX_MODEL_LEN` 32768 | `TAU2_MAX_MODEL_LEN` 65536 |

**Tool-call repair.** vLLM's `hermes` parser turns `<tool_call>{json}</tool_call>` into a structured call only when
the tags are exactly right. When a model writes `<tool_call>` where `</tool_call>` belongs (12% of written-plan SFT
episodes in the first fast run, see the decision log), vLLM returns it as plain text. In tau2 that text is shown to
the customer as a chat message; the conversation goes on, but usually derails. Our harness repairs it; tau2 does not.
We do **not** add repair now: the headline should be tau2 as published. Instead the summary measures it: the
*tool-call slips* column = share of conversations where the agent wrote `<tool_call>` as text. If the pilot shows
more than ~5% for any model, add an opt-in repair (wrap the agent's `generate` in `tau2_run.py` with the same rule as
`repair_tool_calls`) and report both numbers, unrepaired as the headline.

**Context.** tau2 retail prompts are long: policy (~1.7K tokens) + tool schemas + tool outputs (orders, product
variants). Qwen3-4B-Instruct-2507 supports 262,144 tokens (verified, HF config `max_position_embeddings`); the agent
server uses 65,536 (`TAU2_MAX_MODEL_LEN`). Our adapters were trained on ≤32K-token conversations, so very long
conversations are out of their training distribution. Overflow becomes an "infrastructure error" (see §1).

**Not comparable to the leaderboard.** The leaderboard (1.x) uses gpt-4.1 as user simulator and NL judge, and 4
trials. We use Qwen3-30B-A3B or Haiku 5.5 for both. The summary's header says so. Compare models **only within one
table** (same simulator, judge, tasks, trials). A different simulator changes how hard the customer is.

## 5. Running it

Outputs: `$RUNS_DIR/tau2/<user-sim>/<model>/results.json` (+ `run_meta.json`, `tau2.log`, a `DONE_...` marker), and
`$RUNS_DIR/tau2/summary.md` + `summary.csv` over everything. A model with a matching DONE marker is skipped; an
unfinished one resumes (`tau2 --auto-resume`). Raising `TAU2_NUM_TASKS` later reuses the finished conversations.

```bash
# once, on the login node: tau2 venv (pinned tag + its uv.lock) and the user-sim model (~31 GB)
TAU2_INSTALL_ONLY=1 bash scripts/jobs/tau2.sh

# (i) 5-task pilot, free simulator, inside the MPS GPU session (1 GPU shared by two vLLM servers)
TAU2_NUM_TASKS=5 bash scripts/jobs/tau2.sh
# (ii) full run with Haiku (all 114 tasks, 1 trial, 4 models). Estimate first:
python -m workflowrl.transfer.tau2_cost
TAU2_USER=haiku TAU2_NUM_TASKS=5 bash scripts/jobs/tau2.sh     # paid pilot, ~$0.10
TAU2_USER=haiku bash scripts/jobs/tau2.sh
# summary again (e.g. with the infrastructure-error sensitivity check)
uv run python -m workflowrl.transfer.tau2_summary runs/fast2/tau2 --infra-as-fail
```

Batch (qsub): local mode needs 2 GPUs (`$RES_GPU2`: user simulator on the second) or MPS; haiku mode needs 1 GPU.

## 6. GPU memory (local simulator on ONE 96 GB GPU, with MPS)

Verified from the HF configs: Qwen3-30B-A3B-Instruct-2507-FP8 weights = 31.2 GB; KV cache = 48 layers × 4 KV heads ×
128 × 2 (K,V) × 2 bytes = 96 KB per token. Qwen3-4B-Instruct-2507: 8 GB bf16; KV = 36 × 8 × 128 × 2 × 2 = 144 KB/token.

| server | fraction | of 96 GB | weights | overhead (est.) | KV cache | ≈ tokens |
|---|---|---|---|---|---|---|
| user sim (30B-A3B FP8) | 0.55 | 52.8 GB | 31.2 | ~4 | ~17 GB | ~180K |
| agent (4B bf16 + LoRA) | 0.30 | 28.8 GB | 8.0 + LoRA | ~3 | ~17 GB | ~120K |
| left free | 0.15 | 14 GB | MPS + CUDA contexts | | | |

That is enough for ~16 concurrent conversations (a typical retail conversation is 10-25K tokens on the agent side and
a few K on the customer side). Why not a dense 32B in bf16: 64 GB of weights alone leaves too little for the agent and
the KV cache, and a dense 32B decodes ~5-10× slower than a 3B-active MoE. On an 80 GB A100 the same fractions still
fit (~10 GB KV for the user simulator); FP8 there runs as weight-only (Marlin kernels), slower. On 48 GB cards use two
GPUs. Change the model with `TAU2_USER_MODEL`, the fractions with `TAU2_USER_GPU_UTIL` / `TAU2_AGENT_GPU_UTIL`.

## 7. Cost (Haiku 5.5 user simulator) — ESTIMATE

`python -m workflowrl.transfer.tau2_cost` (formula in its docstring). The customer LLM re-reads the whole chat every
turn, so input grows with the square of the number of turns; no prompt caching through litellm. Prices: $0.10/M input,
$0.50/M output (prompts ≤100K tokens; every single call here is far below that). Includes the NL judge (40 of 114 tasks).

| scenario (4 models × 114 tasks × 1 trial) | customer turns | input tok/conv | output tok/conv | total |
|---|---|---|---|---|
| typical | 10 | 17,450 | 2,900 | **~$1.6** |
| long | 20 | 53,900 | 10,800 | ~$5.3 |
| worst case (agent loops to the 200-step cap) | 60 | 389,700 | 32,400 | ~$26 |

A 5-task pilot with 4 models: ~$0.07 (typical) to ~$1.15 (worst case). After the pilot, read the **measured** cost in
the summary's *user-sim $* column (tau2 stores litellm's price per conversation) and scale by 114/5.

## 8. Time — ESTIMATE (not measured)

From our own harness (~40 episodes/min on one H200 at concurrency 32, ~19 agent steps each) and tau2's shape (~15-20
agent calls + ~10 customer calls + 1 judge call per conversation), at concurrency 16:

| | H200 (141 GB, 4.8 TB/s) | RTX Pro 6000 (96 GB, ~1.8 TB/s) |
|---|---|---|
| vLLM start (both servers, cached weights) | ~5-10 min | ~5-10 min |
| one model, 114 tasks, 1 trial | ~10-15 min | ~25-35 min |
| 4 models, local simulator | **~1 h** | **~2-2.5 h** |
| 4 models, Haiku simulator (API latency dominates customer turns) | ~1 h | ~1.5 h |
| 5-task pilot (4 models) | ~15 min (mostly startup) | ~20 min |

Decoding is memory-bandwidth bound, so the RTX Pro 6000 is ~2-2.5× slower. `h_rt` is 6 h for margin. Measure on the
pilot and update this table.

## 9. Proposed decision-log entries (to copy into docs/decision_log.md after review)

1. **Pin tau2-bench v1.0.1, retail, `base` split (114 tasks), agent temperature 0, 1 trial (pass^1) first.**
   Alternatives: v2.0.0 `text-v1` (50 frozen tasks, gpt-5.5 defaults, not comparable to 1.x); the 40-task test split.
   Why: longest public history; we never train on tau2, so all 114 tasks are held out.
2. **User simulator: free local Qwen3-30B-A3B-Instruct-2507-FP8 for pilots, Claude Haiku 5.5 for the reported run.**
   Alternatives: gpt-4.1 (leaderboard-comparable, needs an OpenAI key); a dense 32B (too big next to the agent).
   Why: cheap (~$2 estimated), and comparisons are made within one table only.
3. **Replace tau2's hard-coded OpenAI NL judge with the user-simulator model, and strip code fences from its reply.**
   Why: no OpenAI key; without the fence fix judged conversations would be silently dropped as infrastructure errors.
4. **No tool-call repair inside tau2 for the headline;** measure slips and add an opt-in repair only if they matter.

## 10. Open risks

- **Untested on real models/APIs.** Everything ran against fake servers. The pilot is the real test (Haiku 400s,
  vLLM tool parsing on tau2's tool schemas, judge JSON from Qwen/Haiku, memory under MPS).
- **Simulator dependence.** A weaker customer (local 30B-A3B) can make tasks easier or harder; never mix simulators
  in one comparison.
- **Judge dependence.** 40/114 tasks depend on an LLM judge (Haiku or Qwen) that differs from the leaderboard's.
  The *NL fail* column shows how often it decides the outcome. (A deterministic DB-only score is also available per
  conversation in `reward_breakdown`.)
- **Infrastructure errors are dropped by tau2**, including context overflow; check the column, use `--infra-as-fail`.
- **Small n.** 114 tasks × 1 trial gives a 95% CI of roughly ±0.09 on pass^1; differences smaller than that need
  more trials (`TAU2_TRIALS=4`, also gives pass^4; then consider `TAU2_AGENT_TEMPERATURE=0.7`).
- **Compute nodes and the internet:** the job clones tau2 and downloads the model if missing; run
  `TAU2_INSTALL_ONLY=1` on the login node first.
