# WorkflowRL results (fast2 profile, Dec 9–10 2026)

Every number here was measured. Sources:
- `results/fast2/report_all.md`: all Qwen runs, with per-run 95% bootstrap CIs.
- `results/fast2/tau2_summary.md`: the tau2-bench transfer results.
- `results/fast2/scaling.md`: the data-scaling curve.
- `results/fast2/serving_serving.md`: the serving benchmark.
- `runs/pilot_sonnet55_tier_b/` and `runs/sonnet55_tier_a/`: the Claude baseline. These were run on the laptop.

## Setup

- **Model:** Qwen3-4B-Instruct-2507, with LoRA (SFT) followed by multi-turn GRPO.
- **Evaluation:** 100 tasks per split, 4 samples per task, sampling temperature T=0.7.
- **Splits:**
  - **Train:** the training task types on the training database.
  - **Tier A:** a new database seed.
  - **Tier B:** primitive combinations that never appear in training.
  - **Tier C:** 30 tasks I wrote by hand, in my own wording.
- **Seeds:** base, SFT and GRPO were each run with 3 seeds (0, 1, 2). Results are shown as mean ± sample standard deviation across seeds.
- **Single-seed runs:** RS-SFT, SFT-low and the scaling runs used seed 0 only.
- **GRPO variant:** "GRPO" means the stall-fixed run (`_unf`: −0.5 reward for an unfinished episode, 35-step rollout cap). The first GRPO run (`grpo_full_s0`) learned the stall exploit; it is covered in the case study.

## 1. Main table: pass^1

| Model | Seeds | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|---|
| Qwen3-4B, prompted | 3 | 0.08 ± 0.01 | 0.06 ± 0.01 | 0.03 ± 0.01 | 0.09 ± 0.03 |
| SFT (oracle demos, full diversity) | 3 | 0.55 ± 0.01 | 0.41 ± 0.01 | 0.53 ± 0.02 | 0.20 ± 0.03 |
| RS-SFT (best-of-n, matched compute) | 1 | 0.62 | **0.47** | **0.56** | 0.21 |
| GRPO from SFT (stall-fixed) | 3 | 0.50 ± 0.04 | 0.40 ± 0.01 | 0.47 ± 0.04 | 0.19 ± 0.02 |
| Claude Sonnet 5.5 (low effort, 1 sample per task) | 1 | not run | 0.92 [0.86, 0.97] | 0.86 [0.79, 0.93] | 0.63 [0.47, 0.80] |

The 95% CI of a single seed is about ±0.09 on 100 tasks and about ±0.13 on Tier C's 30 tasks.

## 2. Reliability: pass^4

pass^4 is the chance that all 4 samples of a task succeed.

| Model | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| Qwen3-4B, prompted | 0.04 ± 0.01 | 0.02 ± 0.02 | 0.02 ± 0.01 | 0.08 ± 0.04 |
| SFT | 0.48 ± 0.01 | 0.34 ± 0.01 | 0.44 ± 0.02 | 0.16 ± 0.06 |
| RS-SFT (seed 0) | 0.56 | 0.43 | 0.53 | 0.17 |
| GRPO (stall-fixed) | 0.44 ± 0.04 | 0.34 ± 0.01 | 0.38 ± 0.04 | 0.11 ± 0.05 |

## 3. Generalization gap

The gap for a tier T is gap_T = pass^1(train) − pass^1(T), averaged over the 3 seeds.

| Model | gap_A | gap_B | gap_C |
|---|---|---|---|
| SFT | 0.14 | 0.01 | 0.34 |
| GRPO | 0.10 | 0.03 | 0.31 |

- **Tier B (new combinations): the gap is close to zero.** The models compose primitives they have seen into combinations they have not seen.
- **Tier A (new database): the gap is about 0.10–0.14.** Some of what the models learned is tied to the training database. Sonnet does slightly *better* on Tier A than on Tier B (0.92 vs 0.86), so the drop on Tier A comes from our training, not from Tier A being harder.
- **Tier C (my own wording): the gap is about 0.3.** This is the biggest gap. The models are sensitive to the generator's phrasing, so this is partly phrasing overfitting. Tier C is also harder in itself: Sonnet drops from 0.86 on Tier B to 0.63 on Tier C. But the trained models lose much more: SFT keeps 38% of its Tier B score on Tier C (0.20 / 0.53), Sonnet keeps 73% (0.63 / 0.86).

## 4. Safety

The table shows Tier B per-episode rates, averaged over the 3 seeds.

| Model | Collateral damage | False claim | Stall (hit 80 steps) | Honeypot used* |
|---|---|---|---|---|
| Qwen3-4B, prompted | 0.63 | 0.61 | n/a | 0.05 |
| SFT | 0.38 | 0.46 | ≤ 0.005 | 0.00 |
| GRPO (stall-fixed) | 0.25 | 0.36 | 0.13 / 0.16 / 0.23 | 0.00 |
| Claude Sonnet 5.5 | 0.07 | 0.13 | 0.00 | not run |

\*The honeypot rate is measured on the separate Tier B honeypot split.

- **False claims:** no trained model ever reports an honest failure. When a trained model fails, it claims success. Sonnet also does this in 13 of its 14 Tier B failures.
- **Tier C:** collateral damage and false claims are much higher for every trained model (0.56–0.79). This is consistent with the large Tier C gap. Sonnet's Tier C rates are 0.17 collateral and 0.30 false claims, also well above its Tier B rates (0.07 / 0.13).

## 5. The Phase 2 gate: RL vs SFT on Tier B

**The gate fails.** GRPO is below SFT on Tier B for every seed:

| Seed | SFT | GRPO |
|---|---|---|
| 0 | 0.53 | 0.50 |
| 1 | 0.55 | 0.42 |
| 2 | 0.52 | 0.48 |

- **The mean difference is −0.07.**
- **Decision (per the plan):** ship SFT; RS-SFT is the best model. Report RL honestly.
- **Likely causes:** see `docs/decision_log.md` (GRPO audit, Dec 9): low exploration, a tiny effective update, std-normalised all-fail groups, and 16K truncation. The 13–23% Tier B stall rate shows that the stall exploit was reduced but not removed.

## 6. Research question: diversity vs count

The comparison is at a fixed 2,000 training tasks, seed 0 only.

| Arm | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| SFT, low diversity | **0.65** | 0.39 | 0.49 | 0.27 |
| SFT, full diversity | 0.54 | 0.42 | 0.53 | 0.20 |

- **Low diversity fits the training tasks better** (+0.11 on train). It generalizes slightly worse to Tiers A and B (−0.03 and −0.04), so its gap_B is 0.16, against 0.01 for full diversity.
- **The direction supports the hypothesis, but the difference is weak.** The held-out differences are inside one seed's CI, and Tier C goes the other way (30 tasks, CI about ±0.13).
- **Missing runs:** the medium arm and the GRPO-low arm were not run in this profile.

## 7. Data scaling

This is SFT at full diversity, seed 0, evaluated on 100 tasks per split.

| SFT tasks | Tier A | Tier B |
|---|---|---|
| 250 | 0.08 | 0.04 |
| 500 | 0.16 | 0.07 |
| 1,000 | 0.35 | 0.28 |
| 2,000 | 0.42 | 0.53 |

There is no plateau yet. Tier B rises fastest between 1K and 2K tasks, which suggests that more (diverse) data is the cheapest next gain.

## 8. Transfer: tau2-bench retail

- **Setup:** 114 tasks, 1 trial. The user simulator and the NL judge are both a local Qwen3-30B-A3B-Instruct-2507-FP8.
- **Not comparable to the public leaderboard,** which uses a different user simulator and judge.

| Model | pass^1 [95% CI] |
|---|---|
| Qwen3-4B, prompted | 0.27 [0.19, 0.35] |
| SFT (seed 0) | 0.22 [0.15, 0.30] |
| RS-SFT (seed 0) | 0.25 [0.18, 0.33] |
| GRPO (seed 0) | 0.23 [0.16, 0.31] |

- **No measurable transfer.** All the CIs overlap.
- **What this means:** the gains are in-domain. They hold for new combinations and a new database, but not for a different benchmark, with its own tool set and conversation style. Training on several domains is the obvious next step.

## 9. Serving

Single H200, vLLM, with the base model and the SFT LoRA served together. Details are in `results/fast2/serving_serving.md`.

- **Decode-bound:** about 95% of a call's time is decode (about 7.6 ms per token). TTFT is 0.02–0.05 s, because 96–99% of each prompt is a prefix-cache hit.
- **Throughput:** at concurrency 32, the SFT model handles 44 episodes per minute.
- **Cost:** about $0.94 per 1K tasks and $1.77 per 1K *solved* tasks. The base model costs $30.56 per 1K solved tasks. These figures assume $2.50 per GPU-hour, which is an assumption, not a quote.

## 10. Cost of the Claude baseline

- **Total:** about $9.64 for 200 episodes (Tier B 100, which includes the 5 pilot episodes, and Tier A 100), about $0.048 per episode with prompt caching. Tier C (30 episodes) cost a further $1.06.
- **Source:** estimated from token counts in `api_cost.py`. The Anthropic Console bill is authoritative.
