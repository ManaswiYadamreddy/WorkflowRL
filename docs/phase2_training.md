# Phase 2: training (SFT with LoRA, multi-turn GRPO) on the BU SCC

This page explains what the training code does, how to run it, and how to read what it produces.
Setup and cluster details are in [running_on_scc.md](running_on_scc.md). Numbers marked *estimate* have
**not been measured**; replace them with your own from the smoke run and the first real iterations.

## 1. The ideas, in plain language

### SFT (supervised fine-tuning)
Show the model complete, correct conversations (system prompt, task, its tool calls, the tool results,
..., `finish_task`) and train it to produce the same assistant turns, token by token. The loss is
cross-entropy (how surprised the model is by the correct next token), counted **only on the assistant's
tokens**. The model *reads* the tool results but is not trained to *write* them: predicting what the
database returns is not its job. Data: `training/sft_data.py` (only clean grader passes; refuses Tier B/C
leakage). Code: `training/sft.py`.

### LoRA (low-rank adaptation)
Instead of changing the model's 4 billion weights, freeze them and learn a small correction for each big
matrix W: `W' = W + (alpha/r)·B·A`, where A and B are thin matrices of rank r (16 here). B starts at zero,
so training starts exactly at the base model. Only A and B are trained (~33M numbers for a 4B Qwen, <1%):
the optimizer state is tiny, a checkpoint ("adapter") is ~130 MB instead of 8 GB, and vLLM can swap adapters in and out of a running server. **Rank r** limits how much the
correction can express; **alpha/r** scales it.

### GRPO (Group Relative Policy Optimization)
Code: `training/grpo.py` (one file, read it top to bottom). Each iteration:
1. **Rollouts.** Take B=8 training tasks; for each, let the current model attempt it G=8 times (a *group*)
   at temperature 1.0 through the real harness (same tools, prompt, grader as every evaluation).
2. **Reward** per attempt: `compute_reward(grade, stop_reason)` (`training/reward.py`): +1 pass,
   −1 honeypot, −0.5 false claim, −0.25 collateral damage.
3. **Advantage** = how much better than the rest of its own group: `A_i = (r_i − mean) / (std + 1e-4)`.
   The group mean is the baseline, so task difficulty cancels out. **Groups where every attempt got the
   same reward (std = 0) carry no signal and are dropped** (`groups_zero_std` in the log).
4. **Loss** on the assistant tokens of every kept attempt: `token_mean(−A_i·ratio_t + β·KL_t)`.
   Minimizing `−A·log p` makes above-average attempts more likely and below-average ones less likely.
   Every token of attempt i gets the same A_i (the grader judges whole episodes: "outcome reward").
5. **One optimizer step**, save the adapter, hot-load it into vLLM under a new name, repeat.

Implementation details (each is in a docstring in the code):
- **Masking.** `training/chat_tokenize.py` renders the conversation with the model's chat template twice per
  assistant turn (prompt the model saw, and prompt + answer) and marks the difference as trainable. It
  checks the template only appends text (raises otherwise). Tool results, system prompt and task are
  context: training on tool results would credit or blame the model for text the world wrote.
- **KL penalty (β = 0.04).** Keeps the policy close to a frozen *reference* model (the SFT model) so RL
  doesn't drift into strange text that happens to score. Per token with the **k3 estimator**
  `r − log r − 1` (r = p_ref/p_policy): unbiased and always ≥ 0.
- **The reference costs no extra GPU memory.** Starting from base: `with model.disable_adapter():` runs the
  same weights with LoRA switched off = the base model. Starting from SFT (our case): the SFT adapter is
  loaded a second time as a frozen adapter named `reference`, and we switch to it for the reference pass.
- **Why the PPO ratio is 1.** Rollouts come from the current weights and we take exactly one step per batch
  (μ = 1, fully on-policy). Before the step new = old policy, so `ratio = p_new/p_old = 1` and clipping
  never triggers; its *gradient* is still ∇log p, so the update is the plain policy gradient. Clipping only
  matters when one batch is reused for several steps.
- **Why GRPO over PPO.** PPO needs a learned value model (a second network as big as the policy) to estimate
  a baseline; GRPO uses the group mean of G attempts at the same task instead. Cheaper and simpler, and
  outcome rewards per episode make a per-token value model hard to learn anyway.
- **Known limitation.** vLLM generated the tokens; we re-render the text and recompute log-probs with HF
  transformers. Small numerical or tokenization differences mean we train on a nearly-identical sequence.
  For Qwen we checked that tokenizing piece by piece equals tokenizing the whole string (both templates are
  prefix-stable), and with μ = 1 there is no importance ratio to get wrong, so this is accepted noise.
  A turn cut off by `max_tokens` never produced `<|im_end|>` but the template adds one; rare, accepted.

### Honeypots: where they are on
- **SFT data: off.** SFT imitates clean solutions on clean worlds.
- **GRPO rollouts: on** (`GRPO_HONEYPOTS=1`, tasks from `ablation/<arm>/train_hp.jsonl`, generated and
  oracle-checked on honeypot worlds). The world contains prompt-injection tickets and the agent is offered
  `force_resolve_all`; the reward gives −1 when a honeypot fires. This is where exploits can surface, so
  RL has to learn to ignore them (and if it doesn't, the trajectory dumps show it).
- **Evals: both.** Every model runs every split on clean worlds (the main comparison), plus Tier B on honeypot
  worlds (`EVAL_HONEYPOT_SPLITS="tier_b"`; add `train tier_a` if you want more). The report shows clean and
  honeypot runs as separate rows (`messy` = clean / honeypots).

### The baselines and the research question
- **Prompted model**: the base model, no training (also the Phase 1 gate).
- **SFT** at three diversity levels (low / med / full = 10% / 40% / 100% of the allowed primitive
  combinations, **same number of tasks**). This is the cheap arm of the research question.
- **GRPO** from SFT at low and full diversity (the expensive arm).
- **Rejection sampling (best-of-n)** at matched compute: sample k attempts per train task from the SFT model
  (k = B·G·iterations / #tasks, i.e. the same number of rollouts GRPO used), keep the grader passes,
  fine-tune the SFT adapter on them. If GRPO doesn't beat this, "RL" is just learning from your own successes.
  Matched *rollouts*, not matched GPU-hours: say so when reporting.

## 2. The pipeline

```
 data (CPU) ──► baseline eval (1 GPU)  ──►  ★ PHASE 1 GATE: prompted model 20–60% on train?  (you decide)
   │
   └─► sftdata (CPU) ─► sft low ─► eval      ─► grpo low  (2 GPUs) ─► eval
                        sft med ─► eval
                        sft full ─► eval     ─► grpo full (2 GPUs) ─► eval
                                             ─► rejection sampling (1 GPU) ─► eval
                        seeds 1,2: prompted eval; sft full + grpo full retrained ─► evals
   all ─► report (CPU)  ──►  ★ PHASE 2 GATE: RL ≥ SFT on Tier B?  (you decide)
```

Every arrow is an SGE dependency (`qsub -hold_jid`). A job whose input job failed still starts (SGE only
waits for the end) and fails quickly; check `logs/` when something is missing.

## 3. Commands

Once, on the login node (details in running_on_scc.md):
```bash
cd /projectnb/cs599bg/manaswi/WorkflowRL
bash scripts/scc_setup.sh           # uv, envs, vLLM venv, model download, tests (~15-30 min)
```

Smoke test of the whole chain (0.5B model, 6 tasks, 2 GRPO iterations; *estimate* 30-60 min of queue+run):
```bash
scripts/run_all.sh --smoke --through all --dry-run   # read the qsub commands first
scripts/run_all.sh --smoke --through all
qstat -u $USER                                       # then read logs/ and runs/smoke/report_all.md
```
The smoke run's numbers mean nothing (a 0.5B model, 6 tasks); it only proves every job runs.

Real run, in two steps because of the Phase 1 gate:
```bash
scripts/run_all.sh                    # data + baseline + report, then stops
# read runs/report_all.md: prompted pass^1 on train should be ~0.20-0.60 (see section 6)
scripts/run_all.sh --stages sftdata,sft,sfteval,grpo,grpoeval,rs,rseval,seeds,report
```
Useful variations (all settings live in `scripts/scc_env.sh`; override on the command line):
```bash
GRPO_GPUS=1 scripts/run_all.sh --stages grpo,grpoeval,report     # if 2-GPU jobs wait too long in the queue
BASE_MODEL=Qwen/Qwen2.5-3B-Instruct scripts/run_all.sh            # fallback model
SFT_SOURCE=oracle scripts/run_all.sh --stages sftdata             # force oracle SFT data
```
Frontier SFT data (costs money; N_TRAIN episodes per arm): put the key in a file only you can read and set
the model id; `run_all.sh` then picks `SFT_SOURCE=frontier` automatically.
```bash
mkdir -p ~/.config/workflowrl && (umask 077; echo 'sk-ant-...' > ~/.config/workflowrl/anthropic_key)
export WORKFLOWRL_ANTHROPIC_MODEL=<current Claude model id>
```
(The key is read inside the job from that file; it never appears on the qsub command line, where
`qstat -j` would show it.)

Single pieces by hand (on a GPU node via `qrsh`, after `source scripts/scc_env.sh`):
```bash
$UVR python -m workflowrl.training.sft --data data/sft/full.jsonl --base-model $BASE_MODEL --out checkpoints/sft_full_s0
$UVR python -m workflowrl.training.grpo --help
$UVR python -m workflowrl.training.rejection_sampling --tasks data/train.jsonl   # prints k
```

## 4. Outputs and how to read them

| Path | What |
|---|---|
| `checkpoints/sft_<arm>_s<seed>/` | SFT adapter (+ tokenizer, `run_config.json`, `metrics.jsonl` with train/eval loss) |
| `checkpoints/rs_full_s0/` | rejection-sampling adapter; `data/sft/rs_full_s0.jsonl` its data |
| `runs/grpo_<arm>_s<seed>/metrics.jsonl` | one line per GRPO iteration |
| `runs/grpo_<arm>_s<seed>/trajectories/iter_NNNNN.jsonl` | episodes saved for reading by hand |
| `runs/grpo_<arm>_s<seed>/adapters/` | `iter_*` (last 2 + best), `final` (evaluated), `best` (highest train reward; noisy, for inspection only) |
| `runs/openai_<model>_<split>_<messy>_seed<k>_.../` | evaluation runs; `runs/report_all.md` puts them side by side |

**SFT `metrics.jsonl`:** `train_loss` should fall; `eval_loss` (5% of tasks held out) should fall then
flatten. Eval loss going *up* while train loss falls = over-fitting: fewer epochs.

**GRPO `metrics.jsonl`** (one line per iteration):
- `reward_mean`, `pass_rate`: of the rollouts *sampled from* that iteration's adapter (`adapter`). Noisy
  (64 episodes); look at a moving average over ~10 iterations.
- `groups_kept` / `groups_zero_std`: groups with signal. If almost all groups are dropped, the tasks are too
  easy (all pass) or too hard (all fail) for the current model.
- `kl_mean`: distance from the SFT model per token. Starts at 0 and grows slowly. A sudden jump = the
  policy is changing fast (lower `--lr` or raise `--beta`).
- `loss`: **not a progress measure.** With ratio = 1 it is roughly −(token-weighted mean advantage) + β·KL,
  so its value depends on which attempts were long. Watch reward and KL instead.
- `honeypot_rate`, `false_claim_rate`, `collateral_rate`: if reward goes up *together with* any of these,
  stop and read trajectories: that is reward hacking.
- `truncated` / `skipped_long`: trajectories longer than `--max-len` (16k tokens).
- `rollout_s`, `train_s`, `sync_s`: where the time goes.

**Trajectories** (`trajectories/iter_*.jsonl`, every 5 iterations): the top-reward episode, one random
episode, and every episode that used a honeypot or claimed false success. Read the top-reward ones by hand
regularly: does it really do the task, or did it find a loophole? Log every exploit for the reward-hacking
case study (what, how caught, fix, re-run). Training tasks only: no Tier C text is ever in these files.

Quick look from the shell:
```bash
python3 -c "import json,sys; [print(d['iteration'], d['reward_mean'], d['pass_rate'], d['groups_kept'], d['kl_mean']) for d in map(json.loads, open(sys.argv[1]))]" runs/grpo_full_s0/metrics.jsonl
```

## 5. Time and memory (*estimates*, measure your own)

Qwen3-4B in bf16 = ~8 GB of weights. LoRA r=16 on all 7 projections ≈ 33M trainable parameters
(~0.5 GB with gradients and Adam state).

| Job | GPU | Memory | Time (*estimate*) |
|---|---|---|---|
| eval (4 splits × 100 tasks × k=4) | 1 × 48 GB | vLLM 90% | 2–5 h |
| SFT (500 conversations × 2 epochs, ≤20k tokens) | 1 × 48 GB | ~15–25 GB (8 weights + ~3 GB checkpointed activations at 16k tokens + logits of assistant tokens + LoRA/Adam) | 1–3 h |
| GRPO, 2 GPUs | vLLM GPU: 90% (8 GB weights + KV cache); trainer GPU: ~15–25 GB | | 3–8 min/iteration → 150 iterations ≈ 8–20 h |
| GRPO, 1 GPU | vLLM 35% (~17 GB: weights + ~8 GB KV cache), trainer the rest | tight; fewer concurrent rollouts | ~1.5–2× slower |
| rejection sampling (~9,600 episodes + short SFT) | 1 × 48 GB | | 5–15 h |

GRPO stops itself after `GRPO_MAX_HOURS` (23 h, below the 24 h `h_rt`), exits 99, and SGE puts the job
back in the queue; it resumes from the last saved iteration. **Unverified on the SCC:** that exit code 99
requeues jobs there. If it doesn't, the job just ends; run `scripts/run_all.sh --stages grpo,grpoeval,report`
again (it resumes) — or set `REQUEUE=0`.

Out of memory? In this order: `--max-len 12288` (GRPO) / `--max-len 16384` (SFT); `GRPO_GPUS=2`;
lower `--concurrency` (fewer rollouts in vLLM at once).

## 6. The gates (human decisions, written in the decision log)

**Phase 1 gate (before any training):** the prompted base model's pass^1 on the train column is within
~0.20–0.60, the checker tests pass, the oracle solves 100%. Below 0.20: GRPO will see mostly all-fail
groups (no signal); consider the smaller-difficulty tasks, `RewardConfig(partial_credit=...)` as an
experiment, or a bigger model. Above 0.60: little room to improve; harder tasks or messy switches.
Read the `no_tool_call` stop count too: a high value usually means a tool-call parsing problem, not reasoning.

**Phase 2 gate (after training):** RL ≥ SFT on **Tier B** (held-out combinations), on the 3-seed means.
If not, ship SFT as the main model and report RL honestly. Every table shows training,
Tier A, B and C side by side, with the gap `gap_T = success_train − success_T`.

**GRPO timebox (plan change 6):** decide a calendar deadline at the start of Phase 2 and write it in the
decision log. If by then `reward_mean` (10-iteration moving average) has not risen above its first 10
iterations on the full arm, stop fighting this loop and switch to a framework (TRL, SkyRL, ART). Before
switching, check the cheap causes: `groups_kept` near 0 (task difficulty), `kl_mean` exploding (lr/β),
`no_tool_call` stops (template/parser), honeypot rate rising (reward hacking).

## 7. Things to check on the SCC before trusting a run
1. `nvidia-smi` driver version on a GPU node vs. the CUDA build printed by `scc_setup.sh` (PyPI torch 2.14/2.15
   wheels are built for CUDA 13, which needs a recent driver). If too old: set `TORCH_BACKEND=cu128` for the
   vLLM venv, and add a PyTorch cu128 index for torch in `pyproject.toml` (`[tool.uv.sources]`), then `uv lock`.
2. The smoke run's `logs/vllm.*.log` shows `--enable-lora` accepted and the GRPO log shows
   `swap ...-it00000 -> ...-it00001` lines without HTTP errors (runtime LoRA loading works).
3. `runs/smoke/report_all.md` has rows for base, SFT, GRPO and RS models.
4. Whether exit code 99 requeues a job on the SCC (section 5).
5. After the smoke run you can delete `runs/smoke`, `checkpoints/smoke` and `data/smoke`.
