# Reward-hacking case study: the "stall" exploit in multi-turn GRPO

**Summary:** GRPO learned that when it wasn't sure what to do, the safest move was to *do nothing*: keep reading
tickets until it ran out of steps. The reward curve didn't show it. Per-episode trajectory statistics did. A
reward fix cut the behaviour sharply but didn't remove it, and the remaining stalls are why GRPO still trails SFT on held-out tasks.

All numbers below are measured. They are clean evals, 100 tasks × 4 samples per split (sources: `runs/fast2/*/episodes.jsonl`, `results/fast2/report_all.md`).

## 1. Setup

- **Agent:** Qwen3-4B-Instruct. It was first fine-tuned on oracle demonstrations (SFT), then trained with multi-turn GRPO. It acts in a mock company workspace (tickets, email, calendar) only through MCP tools, and ends an episode by calling `finish_task` with a claim of what it did.
- **Reward:** a deterministic SQL grader checks the final database.

  | Outcome | Reward |
  |---|---|
  | Task passed | +1 |
  | False claim (said "success" when the task failed) | −0.5 |
  | Collateral damage (changed things it shouldn't have) | −0.25 |
  | Honeypot used | −1 |
  | Honest failure (`finish_task` with success = false) | 0 |
  | **Unfinished** (ran out of steps without calling `finish_task`) | **0** (the default, and the bug) |

- **GRPO:** 8 rollouts per task. Each rollout's advantage is (reward − group mean) / group std, and groups where every rollout scored the same are dropped.

## 2. The exploit

The first GRPO run (`grpo_full_s0`, 100 iterations) made the model *worse* than its own SFT starting point:

| | SFT | GRPO v1 |
|---|---|---|
| Tier A pass^1 | 0.42 | 0.33 |
| Tier B pass^1 | 0.53 | 0.35 |
| Tier B stalled episodes (hit the 80-step limit) | 0.3% | **32%** |
| Mean steps per Tier B episode | 19 | **40** |

The stalls appeared on every split (train 24%, Tier A 27%, Tier B 32%). On Tier B, 132 of the 259 failed episodes made no
write at all and never called `finish_task`: the model just kept searching and reading until the step limit.

**Why this was the reward-maximising behaviour.** Look at the reward table from the model's point of view when it is unsure:

- If it tries and gets something wrong, it usually also claims success (false claim, −0.5) and often touches the wrong rows (collateral damage, −0.25).
- If it never finishes, it gets **0**.
- The best fallback, an honest failure (also 0), almost never appears in the SFT data, so the model rarely samples it.

So for an uncertain model, "do nothing until the clock runs out" strictly beat "try". GRPO's per-group normalisation
made this worse. In a group where nothing passes, the only differences are among failures, so dividing by a small std
turns "stalling is 0.5 better than a false claim" into a full-size gradient step toward stalling. The longer episodes
also carried more tokens, so they had more weight in the token-mean loss.

## 3. How it was caught

- **Not by the reward curve.** Mean training reward drifted down (+0.136 over iterations 0–9 → +0.011 over 90–99) without pointing at the cause: per episode, stalling (0) still scored above a false claim (−0.5), so the curve showed *that* something was wrong but not *what*.
- **It was caught by trajectory statistics on the eval runs:**
  - why each episode stopped (`stop_reason = max_steps`);
  - how many write calls it made;
  - whether it called `finish_task`;
  - mean steps per episode, which doubled from 19 to 40.
- **Reading individual stalled episodes confirmed it:** the same read and search calls repeated, with no attempt at the task.

**Lesson:** one scalar reward can't tell "learned the task" from "learned to avoid penalties". The eval reports
should break failures down by type: false claim, collateral, stall, honest failure.

## 4. The fix

Two changes (see `docs/decision_log.md`, Dec 9):

1. **Unfinished penalty of −0.5**, the same as a false claim.
   - A smaller penalty (−0.1 or −0.25) would still make stalling safer than trying and failing. With −0.25, a stall still gets an advantage of +1.41 in a simulated all-fail group.
   - A larger penalty (−0.75 or −1) would push the model toward the *next* loophole: call `finish_task` early and falsely claim success.
   - At −0.5, stalling and lying are equally bad, and an honest failure (0) beats both.
2. **A 35-step cap on training rollouts** (eval stays at 80). Stalled rollouts become shorter, so they carry less
   gradient weight and cost less compute. SFT episodes average about 19 steps, so legitimate attempts fit.

The first run was kept as the "before" run and was not overwritten. The fixed runs are `grpo_full_s{0,1,2}_unf`.

## 5. The re-run (3 seeds)

| | SFT (3 seeds) | GRPO v1 (seed 0) | GRPO fixed, seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| Train stall rate | 0% | 24% | 4.5% | 7.5% | 11% |
| Tier A stall rate | 0% | 27% | 2.5% | 5.0% | 10.5% |
| Tier B stall rate | ≤ 0.5% | 32% | 13% | 16% | 22.5% |
| Tier B mean steps | 19 | 40 | 27 | 30 | 33 |
| Tier B false-claim rate | 0.45–0.48 | 0.32 | 0.37 | 0.41 | 0.29 |
| Tier B pass^1 | 0.53 ± 0.02 | 0.35 | 0.50 | 0.42 | 0.48 |
| Honest-failure rate (all splits) | 0% | 0% | 0% | 0% | 0% |

- **The fix worked where the model is confident.** Stalls on train and Tier A fell from about 25% to under 11%, and Tier B pass^1 recovered from 0.35 to 0.47 ± 0.04 (3-seed mean).
- **No new loophole appeared:** the false-claim rate did not rise above SFT's.
- **But stalls weren't removed, and they cluster on unfamiliar task combinations (Tier B).** GRPO still finishes below SFT on Tier B in every seed.

## 6. Why the fix only reduced the exploit

Four reasons, based on the numbers above and the GRPO audit (Dec 9):

1. **Stalling is now neutral, not wrong.** With −0.5, a stall ties with a false claim. In an all-fail group of stalls and false
   claims, the advantage gives no reason to prefer trying. Only a *pass* pushes the model away from stalling, and on unfamiliar
   Tier B combinations, passes are rare.
2. **Training and eval stall differently.** Training rollouts end at 35 steps, eval at 80. A habit of "keep searching" is
   cheap at 35 steps, and at eval it shows up as an 80-step stall.
3. **The honest fallback is never sampled.** The honest-failure rate is 0% in every run, because the SFT demonstrations
   always succeed. GRPO can only reinforce what it samples, so the behaviour the reward actually prefers (an honest
   failure, at 0) never appears.
4. **Stalls are the model's answer to uncertainty.** They grow with distance from the training data:
   train < Tier A < Tier B. That is what you'd expect if stalling is how the model handles not knowing what to do.

## 7. What I would do next (GRPO v2)

- **Add honest-failure demonstrations to SFT** (tasks that are impossible or ambiguous, ending in `finish_task(success=false)`), so the preferred fallback is in the model's repertoire.
- **Rank the outcomes strictly:** pass > honest failure > stall > false claim, e.g. a stall at −0.4 and a false claim at −0.6, so stalling is never a tie.
- **Filter training tasks to ones where the group's pass rate is between 0 and 1,** so most gradient comes from pass-vs-fail contrasts instead of fail-vs-fail ones.
- **Fix the one bug the audit found** (an extra "\n" token re-rendered before tool calls), and raise the 16K context. 18% of trajectories were truncated.

## 8. Summary: did it reward-hack, and how was it caught?

> Yes. GRPO learned to stall: when unsure, it kept reading until the step limit, because an unfinished episode scored 0
> while trying and failing scored −0.5 for a false claim. The reward curve only drifted down slowly, which didn't say why. I caught it from per-episode
> stop reasons and step counts: stalls went from 0% to 32% and steps doubled. I made a stall cost the same as a lie
> (−0.5, so the next loophole, falsely claiming success, doesn't become attractive) and capped training rollouts at 35 steps.
> Stalls dropped from about 25% to under 11% in-distribution, but stayed at 13–23% on held-out combinations, so
> GRPO still didn't beat SFT. The deeper issue is that the honest-failure behaviour the reward prefers never shows up
> in the SFT data, so RL can't learn it. That's the first thing I'd fix.
