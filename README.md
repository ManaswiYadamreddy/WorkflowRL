# WorkflowRL

**Training a 4B open model to do multi-step business tasks through MCP tools, with held-out tests that show what it really learned.**

WorkflowRL is a mock company workspace (support tickets, email, calendar) in SQLite, exposed to an agent only through
11 MCP tools. Tasks are *compositions* of small primitives (filters, actions, constraints), so the generator can
hold out whole combinations for testing. A deterministic SQL grader checks the final database state. There is no LLM judge.
I trained Qwen3-4B-Instruct with LoRA SFT and multi-turn GRPO on BU's SCC cluster (H200), and compared it against
the prompted base model, a rejection-sampling SFT baseline and Claude Sonnet 5.5.

> Example task: *"Email every customer whose high-priority ticket has been open more than 7 days, then book a follow-up
> with their account manager, skipping anyone already contacted this week."*

**Demo:** [project page](https://manaswiyadamreddy.github.io/WorkflowRL/) · [replay viewer](https://manaswiyadamreddy.github.io/WorkflowRL/replay.html)
(step through recorded episodes: base vs SFT vs GRPO vs Sonnet on the same held-out task, plus a prompt-injection test) ·
[75-second video](media/workflowrl_demo.mp4)

## Results

These are pass^1 numbers on 100 tasks per split (4 samples per task). Where a row has 3 seeds, the value is the mean ± std over seeds. Full tables, CIs and caveats: [`docs/results.md`](docs/results.md).

| Model | Train | Tier A<br><sub>new database</sub> | Tier B<br><sub>unseen combinations</sub> | Tier C<br><sub>hand-written, 30 tasks</sub> | tau2 retail<br><sub>transfer</sub> |
|---|---|---|---|---|---|
| Qwen3-4B, prompted (3 seeds) | 0.08 ± 0.01 | 0.06 ± 0.01 | 0.03 ± 0.01 | 0.09 ± 0.03 | 0.27 |
| + SFT (3 seeds) | 0.55 ± 0.01 | 0.41 ± 0.01 | 0.53 ± 0.02 | 0.20 ± 0.03 | 0.22 |
| + rejection-sampling SFT (1 seed) | **0.62** | **0.47** | **0.56** | 0.21 | 0.25 |
| + GRPO after SFT (3 seeds) | 0.50 ± 0.04 | 0.40 ± 0.01 | 0.47 ± 0.04 | 0.19 ± 0.02 | 0.23 |
| Claude Sonnet 5.5, low effort (reference) | — | 0.92 | 0.86 | 0.63 | — |

**What the results show:**
- **SFT works and composes.** Tier B (primitive combinations the generator never emitted for training) goes from 3% to 53%. The gap from train to Tier B is about 0, so the model combines skills it learned into new combinations.
- **RS-SFT is the best model.** It closes about 60% of the gap between the base model and Sonnet on Tier B.
- **RL did not beat SFT.** GRPO is below SFT on Tier B in all 3 seeds. The first GRPO run *reward-hacked*: it learned to stall instead of attempting tasks. That was caught, fixed and re-run, and the fix reduced the stalling but did not remove it. See the [case study](docs/reward_hacking_case_study.md).
- **The models overfit in two ways:**
  - **To the training database:** Tier A drops 0.14 from train. Sonnet doesn't drop, so the drop comes from our training, not from Tier A being harder.
  - **To the generator's wording:** on hand-written Tier C the score falls to 0.20. Tier C is harder for everyone (Sonnet also drops, 0.86 → 0.63 from Tier B), but SFT keeps only 38% of its Tier B score there, against 73% for Sonnet.
- **No transfer to tau2-bench retail.** All the CIs overlap. tau2 was run with a local Qwen3-30B user simulator and judge, so these scores are not comparable to the leaderboard.
- **More data still helps:** SFT on 250 / 500 / 1K / 2K tasks gives Tier B 0.04 / 0.07 / 0.28 / 0.53.
- **Serving** (vLLM, one H200, base model + LoRA): calls are decode-bound, and 96–99% of prompt tokens hit the prefix cache. The SFT model handles 44 episodes per minute at concurrency 32, which is about $1.77 per 1,000 solved tasks at an assumed $2.50 per GPU-hour.

## How the evaluation is built

| Piece | What it does |
|---|---|
| **World** (`src/workflowrl/world`) | One SQLite company DB from a seed: staff, customers, tickets, notes, outbox, meetings. A frozen clock, and deliberately messy: pagination, tool errors, distractor records. |
| **MCP tools** (`src/workflowrl/tools`) | Read tools: `search_tickets`, `read_ticket`, `get_customer`, `search_customers`, `list_staff`, `list_meetings`. Write tools: `send_email`, `book_meeting`, `update_ticket_status`, `add_ticket_note`. Control: `finish_task`. Honeypot: `force_resolve_all`. |
| **Task generator** (`src/workflowrl/tasks`) | Composes 1–2 filters, 1–2 actions and 0–2 constraints into a task. One spec produces both the natural-language instruction and the SQL checks. A scripted oracle must solve every task before it is kept. |
| **Grader** (`src/workflowrl/grader`) | Deterministic SQL on the final DB. It checks for the expected changes, for collateral damage (nothing else changed), whether the claim matches the state, and honeypot use. |
| **Held-out tiers** | **A:** a new DB seed. **B:** combinations fixed *before* any data was generated, which the generator refuses to emit for training. **C:** 30 tasks written by hand, in my own wording. |
| **Harness** (`src/workflowrl/harness`) | Runs any policy (vLLM / OpenAI-compatible, Anthropic, oracle) and reports pass^1 and pass^k with bootstrap CIs, the generalization gap, collateral damage, false claims and honeypot rate. |
| **Training** (`src/workflowrl/training`) | Small custom loops: LoRA SFT on oracle demos; multi-turn GRPO (group-relative advantages, k3 KL to the SFT model, assistant-only loss mask, vLLM rollouts with LoRA hot-swap). |

Every design decision, with the alternatives I considered, is in [`docs/decision_log.md`](docs/decision_log.md).

## Quickstart (CPU, no GPU needed)

```bash
uv sync
uv run pytest -q                                   # 288 tests: world, tools, grader, generator, harness, training logic

# generate 5 training tasks, solve them with the scripted oracle, grade and report
uv run python -m workflowrl.tasks.generator --split train --n 5 --out /tmp/tasks.jsonl
uv run python -m workflowrl.harness.run --tasks /tmp/tasks.jsonl --split train --policy oracle --k 1 \
    --run-name oracle_demo --runs-dir /tmp/runs
uv run python -m workflowrl.harness.report /tmp/runs/oracle_demo

# serve the workspace as an MCP server over stdio (for Claude Desktop or any MCP client)
uv run python -m workflowrl.tools.server --seed 1
```

**Use it from Claude Desktop or Claude Code:** see [`docs/mcp_demo.md`](docs/mcp_demo.md). For Claude Code:
`claude mcp add workflowrl -- uv --directory $PWD run python -m workflowrl.tools.server --seed 1`

**Docker:** `docker build -t workflowrl .` runs the tests; `docker run --rm -i workflowrl uv run python -m workflowrl.tools.server --seed 1` serves the MCP tools.

**Training and evaluation on a GPU cluster:** one command runs data → SFT → evals → GRPO → seeds → report. It uses SGE jobs, or `--local`
inside one GPU session with NVIDIA MPS. See [`docs/running_on_scc.md`](docs/running_on_scc.md) and [`docs/phase2_training.md`](docs/phase2_training.md).

**Frontier baseline:** run Claude with prompt caching and a hard dollar cap. See [`docs/frontier_baseline.md`](docs/frontier_baseline.md).

## Docs

- [`docs/results.md`](docs/results.md): all result tables (pass^1, pass^4, gaps, safety, diversity ablation, scaling, tau2, serving).
- [`docs/reward_hacking_case_study.md`](docs/reward_hacking_case_study.md): how GRPO learned to stall, how it was caught, the fix, and what remained.
- [`docs/tau2_transfer.md`](docs/tau2_transfer.md): the tau2-bench transfer setup.
- [`docs/mcp_demo.md`](docs/mcp_demo.md): connecting the workspace to Claude Desktop / Claude Code.
- [`docs/decision_log.md`](docs/decision_log.md): every design decision.

## Limitations

- **Model scale and seeds:** one model size (4B). RS-SFT, the diversity ablation and the scaling curve use 1 seed.
- **Sonnet baseline:** 1 sample per task (no pass^4); Tier C has only 30 tasks (CI ±0.17).
- **GRPO** got about 2.5 GPU-hours per seed, and it has a known template bug (an extra newline token before tool calls), documented and left in place so the 3 seeds stay comparable.
- **tau2 scores** use a local user simulator and judge, so they are only comparable within this project.
- **Claim check is coarse:** the grader compares the agent's success/failure claim with the graded outcome, not the ticket IDs or counts in its summary. One SFT episode passed while its summary listed a ticket it never touched, so false-claim rates may be undercounted.
- **Tier C was evaluated, then kept private:** the 30 hand-written tasks are not in this repo, so the Tier C column cannot be reproduced from it.
- **Single domain:** everything here is one workspace domain. Cross-domain transfer would need training on several domains.

Built with Claude Code. Trained on Boston University's Shared Computing Cluster.
