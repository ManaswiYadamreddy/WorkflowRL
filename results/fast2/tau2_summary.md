# tau2-bench retail: transfer test

**User simulator:** openai/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 · **NL-assertion judge:** openai/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 · **tau2-bench:** 1.0.1

**These scores are NOT comparable to the public tau2-bench leaderboard**: the leaderboard uses a different user simulator and NL-assertion judge (1.x: gpt-4.1-2025-04-14 for both; 2.0 text-v1: gpt-5.5 user, gpt-5.4-mini judge). Compare models only WITHIN this table (same simulator, judge, tasks).

pass^1 = share of conversations with reward 1, averaged per task. 95% CI = bootstrap over tasks. Infrastructure errors (API failures) are excluded, as in tau2.
*infra err* > 0? Check the run's tau2.log: tau2 also files a too-long agent prompt under infrastructure errors; rerun the summary with --infra-as-fail to count them as failures.

| user sim | model | tasks | trials | pass^1 [95% CI] | avg turns | avg tool calls | DB match | NL fail | max steps | tool-call slips | infra err | user-sim $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507-FP8 | base | 114 | 1 | 0.272 [0.193, 0.351] | 19.5 | 6.6 | 0.298 | 0.196 | 0.000 | 0.000 | 0 | 0.00 |
| Qwen3-30B-A3B-Instruct-2507-FP8 | grpo_full_s0_unf | 114 | 1 | 0.228 [0.158, 0.307] | 20.0 | 8.0 | 0.286 | 0.204 | 0.009 | 0.009 | 0 | 0.00 |
| Qwen3-30B-A3B-Instruct-2507-FP8 | rs_full_s0 | 114 | 1 | 0.254 [0.184, 0.333] | 18.2 | 8.3 | 0.346 | 0.245 | 0.009 | 0.018 | 0 | 0.00 |
| Qwen3-30B-A3B-Instruct-2507-FP8 | sft_full_s0 | 114 | 1 | 0.219 [0.149, 0.298] | 20.1 | 7.3 | 0.276 | 0.212 | 0.009 | 0.035 | 0 | 0.00 |

Columns: *DB match* = share whose final database equals the reference; *NL fail* = share failing an NL assertion (LLM judge; tasks without assertions count as passing); *max steps* = share cut off at the step limit; *tool-call slips* = share where the agent wrote `<tool_call>` as text that vLLM's hermes parser did not turn into a call (our harness would repair these; tau2 does not); *user-sim $* = litellm's price for the user simulator (0 or blank for a local model).
