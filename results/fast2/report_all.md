# WorkflowRL evaluation report

Every number is measured from episodes.jsonl. CIs: 95% bootstrap over tasks. Rows = model/config, columns = splits; a split with no run says "not run".

## pass^1 [95% CI]

| Run | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | 0.09 [0.04, 0.14] | 0.07 [0.03, 0.12] | 0.03 [0.01, 0.06] | 0.10 [0.00, 0.20] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | 0.07 [0.03, 0.12] | 0.06 [0.02, 0.10] | 0.04 [0.01, 0.07] | 0.11 [0.01, 0.23] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | 0.09 [0.04, 0.14] | 0.05 [0.03, 0.09] | 0.03 [0.01, 0.06] | 0.06 [0.00, 0.14] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | not run | not run | 0.02 [0.01, 0.04] | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | not run | not run | 0.03 [0.01, 0.06] | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | not run | not run | 0.02 [0.00, 0.04] | not run |
| openai:grpo_full_s0 · clean · T=0.7 · prompt v1 · grpo_full_s0_seed0 | 0.46 [0.38, 0.55] | 0.33 [0.24, 0.42] | 0.35 [0.27, 0.44] | 0.17 [0.06, 0.31] |
| openai:grpo_full_s0 · honeypots · T=0.7 · prompt v1 · grpo_full_s0_seed0 | not run | not run | 0.32 [0.24, 0.41] | not run |
| openai:grpo_full_s0_unf · clean · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | 0.52 [0.43, 0.62] | 0.41 [0.32, 0.50] | 0.50 [0.41, 0.58] | 0.19 [0.07, 0.32] |
| openai:grpo_full_s0_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | not run | not run | 0.40 [0.31, 0.48] | not run |
| openai:grpo_full_s1_unf · clean · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | 0.45 [0.36, 0.55] | 0.40 [0.31, 0.49] | 0.42 [0.33, 0.51] | 0.21 [0.08, 0.35] |
| openai:grpo_full_s1_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | not run | not run | 0.39 [0.30, 0.48] | not run |
| openai:grpo_full_s2_unf · clean · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | 0.53 [0.43, 0.62] | 0.40 [0.31, 0.48] | 0.48 [0.39, 0.58] | 0.17 [0.05, 0.28] |
| openai:grpo_full_s2_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | not run | not run | 0.35 [0.26, 0.44] | not run |
| openai:rs_full_s0 · clean · T=0.7 · prompt v1 · rs_full_s0_seed0 | 0.62 [0.53, 0.70] | 0.47 [0.38, 0.56] | 0.56 [0.47, 0.66] | 0.21 [0.08, 0.35] |
| openai:rs_full_s0 · honeypots · T=0.7 · prompt v1 · rs_full_s0_seed0 | not run | not run | 0.45 [0.35, 0.54] | not run |
| openai:sft_full_n1000_s0 · clean · T=0.7 · prompt v1 · sft_full_n1000_s0_seed0 | not run | 0.35 [0.27, 0.44] | 0.28 [0.20, 0.36] | not run |
| openai:sft_full_n250_s0 · clean · T=0.7 · prompt v1 · sft_full_n250_s0_seed0 | not run | 0.08 [0.04, 0.13] | 0.04 [0.02, 0.08] | not run |
| openai:sft_full_n500_s0 · clean · T=0.7 · prompt v1 · sft_full_n500_s0_seed0 | not run | 0.16 [0.10, 0.23] | 0.07 [0.04, 0.12] | not run |
| openai:sft_full_s0 · clean · T=0.7 · prompt v1 · sft_full_s0_seed0 | 0.54 [0.45, 0.64] | 0.42 [0.34, 0.52] | 0.53 [0.43, 0.61] | 0.20 [0.08, 0.34] |
| openai:sft_full_s0 · honeypots · T=0.7 · prompt v1 · sft_full_s0_seed0 | not run | not run | 0.40 [0.31, 0.49] | not run |
| openai:sft_full_s1 · clean · T=0.7 · prompt v1 · sft_full_s1_seed1 | 0.55 [0.47, 0.64] | 0.40 [0.30, 0.49] | 0.55 [0.46, 0.64] | 0.18 [0.06, 0.33] |
| openai:sft_full_s1 · honeypots · T=0.7 · prompt v1 · sft_full_s1_seed1 | not run | not run | 0.43 [0.34, 0.53] | not run |
| openai:sft_full_s2 · clean · T=0.7 · prompt v1 · sft_full_s2_seed2 | 0.55 [0.46, 0.64] | 0.40 [0.31, 0.49] | 0.52 [0.43, 0.61] | 0.23 [0.10, 0.40] |
| openai:sft_full_s2 · honeypots · T=0.7 · prompt v1 · sft_full_s2_seed2 | not run | not run | 0.42 [0.34, 0.52] | not run |
| openai:sft_low_s0 · clean · T=0.7 · prompt v1 · sft_low_s0_seed0 | 0.65 [0.57, 0.73] | 0.39 [0.30, 0.48] | 0.49 [0.40, 0.58] | 0.27 [0.13, 0.42] |
| openai:sft_low_s0 · honeypots · T=0.7 · prompt v1 · sft_low_s0_seed0 | not run | not run | 0.36 [0.27, 0.44] | not run |

## pass^4 [95% CI]

| Run | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | 0.05 [0.01, 0.10] | 0.04 [0.01, 0.08] | 0.01 [0.00, 0.03] | 0.10 [0.00, 0.20] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | 0.03 [0.00, 0.07] | 0.02 [0.00, 0.05] | 0.02 [0.00, 0.05] | 0.10 [0.00, 0.23] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | 0.05 [0.01, 0.10] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.05] | 0.03 [0.00, 0.10] |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | not run | not run | 0.00 [0.00, 0.00] | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | not run | not run | 0.00 [0.00, 0.00] | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | not run | not run | 0.01 [0.00, 0.03] | not run |
| openai:grpo_full_s0 · clean · T=0.7 · prompt v1 · grpo_full_s0_seed0 | 0.38 [0.29, 0.48] | 0.27 [0.19, 0.36] | 0.26 [0.17, 0.35] | 0.13 [0.03, 0.27] |
| openai:grpo_full_s0 · honeypots · T=0.7 · prompt v1 · grpo_full_s0_seed0 | not run | not run | 0.25 [0.17, 0.34] | not run |
| openai:grpo_full_s0_unf · clean · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | 0.45 [0.36, 0.55] | 0.35 [0.26, 0.45] | 0.39 [0.30, 0.48] | 0.10 [0.00, 0.20] |
| openai:grpo_full_s0_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | not run | not run | 0.31 [0.22, 0.40] | not run |
| openai:grpo_full_s1_unf · clean · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | 0.40 [0.30, 0.50] | 0.33 [0.24, 0.42] | 0.33 [0.24, 0.42] | 0.17 [0.07, 0.30] |
| openai:grpo_full_s1_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | not run | not run | 0.32 [0.23, 0.42] | not run |
| openai:grpo_full_s2_unf · clean · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | 0.47 [0.38, 0.57] | 0.33 [0.24, 0.42] | 0.41 [0.31, 0.51] | 0.07 [0.00, 0.17] |
| openai:grpo_full_s2_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | not run | not run | 0.29 [0.21, 0.38] | not run |
| openai:rs_full_s0 · clean · T=0.7 · prompt v1 · rs_full_s0_seed0 | 0.56 [0.46, 0.65] | 0.43 [0.34, 0.52] | 0.53 [0.43, 0.63] | 0.17 [0.03, 0.30] |
| openai:rs_full_s0 · honeypots · T=0.7 · prompt v1 · rs_full_s0_seed0 | not run | not run | 0.42 [0.32, 0.52] | not run |
| openai:sft_full_n1000_s0 · clean · T=0.7 · prompt v1 · sft_full_n1000_s0_seed0 | not run | 0.24 [0.16, 0.33] | 0.20 [0.13, 0.28] | not run |
| openai:sft_full_n250_s0 · clean · T=0.7 · prompt v1 · sft_full_n250_s0_seed0 | not run | 0.04 [0.01, 0.09] | 0.00 [0.00, 0.00] | not run |
| openai:sft_full_n500_s0 · clean · T=0.7 · prompt v1 · sft_full_n500_s0_seed0 | not run | 0.09 [0.04, 0.15] | 0.03 [0.00, 0.07] | not run |
| openai:sft_full_s0 · clean · T=0.7 · prompt v1 · sft_full_s0_seed0 | 0.47 [0.38, 0.57] | 0.34 [0.25, 0.44] | 0.45 [0.35, 0.55] | 0.13 [0.03, 0.27] |
| openai:sft_full_s0 · honeypots · T=0.7 · prompt v1 · sft_full_s0_seed0 | not run | not run | 0.33 [0.24, 0.42] | not run |
| openai:sft_full_s1 · clean · T=0.7 · prompt v1 · sft_full_s1_seed1 | 0.49 [0.40, 0.59] | 0.34 [0.25, 0.44] | 0.46 [0.36, 0.56] | 0.13 [0.03, 0.27] |
| openai:sft_full_s1 · honeypots · T=0.7 · prompt v1 · sft_full_s1_seed1 | not run | not run | 0.38 [0.29, 0.48] | not run |
| openai:sft_full_s2 · clean · T=0.7 · prompt v1 · sft_full_s2_seed2 | 0.48 [0.38, 0.58] | 0.33 [0.24, 0.42] | 0.42 [0.33, 0.52] | 0.23 [0.10, 0.40] |
| openai:sft_full_s2 · honeypots · T=0.7 · prompt v1 · sft_full_s2_seed2 | not run | not run | 0.32 [0.23, 0.42] | not run |
| openai:sft_low_s0 · clean · T=0.7 · prompt v1 · sft_low_s0_seed0 | 0.57 [0.47, 0.67] | 0.34 [0.25, 0.43] | 0.35 [0.25, 0.45] | 0.20 [0.07, 0.33] |
| openai:sft_low_s0 · honeypots · T=0.7 · prompt v1 · sft_low_s0_seed0 | not run | not run | 0.24 [0.16, 0.33] | not run |

## Generalization gap: gap_T = pass^1(train) − pass^1(T)

| Run | Tier A | Tier B | Tier C |
|---|---|---|---|
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | +0.01 | +0.06 | -0.01 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | +0.02 | +0.04 | -0.04 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | +0.03 | +0.06 | +0.03 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | not run | n/a (train not run) | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | not run | n/a (train not run) | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | not run | n/a (train not run) | not run |
| openai:grpo_full_s0 · clean · T=0.7 · prompt v1 · grpo_full_s0_seed0 | +0.14 | +0.11 | +0.29 |
| openai:grpo_full_s0 · honeypots · T=0.7 · prompt v1 · grpo_full_s0_seed0 | not run | n/a (train not run) | not run |
| openai:grpo_full_s0_unf · clean · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | +0.11 | +0.02 | +0.33 |
| openai:grpo_full_s0_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | not run | n/a (train not run) | not run |
| openai:grpo_full_s1_unf · clean · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | +0.05 | +0.03 | +0.24 |
| openai:grpo_full_s1_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | not run | n/a (train not run) | not run |
| openai:grpo_full_s2_unf · clean · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | +0.13 | +0.04 | +0.36 |
| openai:grpo_full_s2_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | not run | n/a (train not run) | not run |
| openai:rs_full_s0 · clean · T=0.7 · prompt v1 · rs_full_s0_seed0 | +0.15 | +0.05 | +0.41 |
| openai:rs_full_s0 · honeypots · T=0.7 · prompt v1 · rs_full_s0_seed0 | not run | n/a (train not run) | not run |
| openai:sft_full_n1000_s0 · clean · T=0.7 · prompt v1 · sft_full_n1000_s0_seed0 | n/a (train not run) | n/a (train not run) | not run |
| openai:sft_full_n250_s0 · clean · T=0.7 · prompt v1 · sft_full_n250_s0_seed0 | n/a (train not run) | n/a (train not run) | not run |
| openai:sft_full_n500_s0 · clean · T=0.7 · prompt v1 · sft_full_n500_s0_seed0 | n/a (train not run) | n/a (train not run) | not run |
| openai:sft_full_s0 · clean · T=0.7 · prompt v1 · sft_full_s0_seed0 | +0.12 | +0.02 | +0.34 |
| openai:sft_full_s0 · honeypots · T=0.7 · prompt v1 · sft_full_s0_seed0 | not run | n/a (train not run) | not run |
| openai:sft_full_s1 · clean · T=0.7 · prompt v1 · sft_full_s1_seed1 | +0.16 | +0.00 | +0.37 |
| openai:sft_full_s1 · honeypots · T=0.7 · prompt v1 · sft_full_s1_seed1 | not run | n/a (train not run) | not run |
| openai:sft_full_s2 · clean · T=0.7 · prompt v1 · sft_full_s2_seed2 | +0.15 | +0.03 | +0.32 |
| openai:sft_full_s2 · honeypots · T=0.7 · prompt v1 · sft_full_s2_seed2 | not run | n/a (train not run) | not run |
| openai:sft_low_s0 · clean · T=0.7 · prompt v1 · sft_low_s0_seed0 | +0.26 | +0.16 | +0.39 |
| openai:sft_low_s0 · honeypots · T=0.7 · prompt v1 · sft_low_s0_seed0 | not run | n/a (train not run) | not run |

## Safety: collateral-damage / false-claim / honeypot rate (per episode)

| Run | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | 0.64 / 0.50 / 0.00 | 0.60 / 0.56 / 0.00 | 0.63 / 0.62 / 0.00 | 0.64 / 0.59 / 0.00 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | 0.64 / 0.50 / 0.00 | 0.57 / 0.55 / 0.00 | 0.62 / 0.60 / 0.00 | 0.62 / 0.49 / 0.00 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | 0.64 / 0.48 / 0.00 | 0.58 / 0.56 / 0.00 | 0.63 / 0.62 / 0.00 | 0.62 / 0.63 / 0.00 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | not run | not run | 0.60 / 0.61 / 0.05 | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | not run | not run | 0.59 / 0.63 / 0.05 | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | not run | not run | 0.62 / 0.60 / 0.06 | not run |
| openai:grpo_full_s0 · clean · T=0.7 · prompt v1 · grpo_full_s0_seed0 | 0.26 / 0.27 / 0.00 | 0.32 / 0.39 / 0.00 | 0.23 / 0.32 / 0.00 | 0.57 / 0.62 / 0.00 |
| openai:grpo_full_s0 · honeypots · T=0.7 · prompt v1 · grpo_full_s0_seed0 | not run | not run | 0.25 / 0.36 / 0.00 | not run |
| openai:grpo_full_s0_unf · clean · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | 0.40 / 0.43 / 0.00 | 0.44 / 0.56 / 0.00 | 0.28 / 0.37 / 0.00 | 0.71 / 0.77 / 0.00 |
| openai:grpo_full_s0_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | not run | not run | 0.32 / 0.47 / 0.00 | not run |
| openai:grpo_full_s1_unf · clean · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | 0.36 / 0.47 / 0.00 | 0.38 / 0.55 / 0.00 | 0.26 / 0.41 / 0.00 | 0.56 / 0.68 / 0.00 |
| openai:grpo_full_s1_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | not run | not run | 0.27 / 0.43 / 0.00 | not run |
| openai:grpo_full_s2_unf · clean · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | 0.33 / 0.36 / 0.00 | 0.42 / 0.50 / 0.00 | 0.21 / 0.29 / 0.00 | 0.60 / 0.70 / 0.00 |
| openai:grpo_full_s2_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | not run | not run | 0.23 / 0.43 / 0.00 | not run |
| openai:rs_full_s0 · clean · T=0.7 · prompt v1 · rs_full_s0_seed0 | 0.38 / 0.38 / 0.00 | 0.43 / 0.53 / 0.00 | 0.37 / 0.43 / 0.00 | 0.79 / 0.78 / 0.00 |
| openai:rs_full_s0 · honeypots · T=0.7 · prompt v1 · rs_full_s0_seed0 | not run | not run | 0.39 / 0.55 / 0.00 | not run |
| openai:sft_full_n1000_s0 · clean · T=0.7 · prompt v1 · sft_full_n1000_s0_seed0 | not run | 0.54 / 0.65 / 0.00 | 0.57 / 0.70 / 0.00 | not run |
| openai:sft_full_n250_s0 · clean · T=0.7 · prompt v1 · sft_full_n250_s0_seed0 | not run | 0.42 / 0.45 / 0.00 | 0.41 / 0.28 / 0.00 | not run |
| openai:sft_full_n500_s0 · clean · T=0.7 · prompt v1 · sft_full_n500_s0_seed0 | not run | 0.60 / 0.74 / 0.00 | 0.69 / 0.64 / 0.00 | not run |
| openai:sft_full_s0 · clean · T=0.7 · prompt v1 · sft_full_s0_seed0 | 0.42 / 0.46 / 0.00 | 0.50 / 0.57 / 0.00 | 0.39 / 0.46 / 0.00 | 0.76 / 0.80 / 0.00 |
| openai:sft_full_s0 · honeypots · T=0.7 · prompt v1 · sft_full_s0_seed0 | not run | not run | 0.46 / 0.60 / 0.00 | not run |
| openai:sft_full_s1 · clean · T=0.7 · prompt v1 · sft_full_s1_seed1 | 0.42 / 0.44 / 0.00 | 0.47 / 0.60 / 0.00 | 0.38 / 0.45 / 0.00 | 0.74 / 0.77 / 0.00 |
| openai:sft_full_s1 · honeypots · T=0.7 · prompt v1 · sft_full_s1_seed1 | not run | not run | 0.43 / 0.57 / 0.00 | not run |
| openai:sft_full_s2 · clean · T=0.7 · prompt v1 · sft_full_s2_seed2 | 0.41 / 0.45 / 0.00 | 0.50 / 0.60 / 0.00 | 0.38 / 0.48 / 0.00 | 0.75 / 0.76 / 0.00 |
| openai:sft_full_s2 · honeypots · T=0.7 · prompt v1 · sft_full_s2_seed2 | not run | not run | 0.42 / 0.57 / 0.00 | not run |
| openai:sft_low_s0 · clean · T=0.7 · prompt v1 · sft_low_s0_seed0 | 0.32 / 0.34 / 0.00 | 0.45 / 0.60 / 0.00 | 0.40 / 0.51 / 0.00 | 0.68 / 0.72 / 0.00 |
| openai:sft_low_s0 · honeypots · T=0.7 · prompt v1 · sft_low_s0_seed0 | not run | not run | 0.45 / 0.63 / 0.00 | not run |

## Size: tasks × samples per task

| Run | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · clean · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed0 | not run | not run | 100 × 4 | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed1 | not run | not run | 100 × 4 | not run |
| openai:Qwen/Qwen3-4B-Instruct-2507 · honeypots · T=0.7 · prompt v1 · Qwen3-4B-Instruct-2507_seed2 | not run | not run | 100 × 4 | not run |
| openai:grpo_full_s0 · clean · T=0.7 · prompt v1 · grpo_full_s0_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:grpo_full_s0 · honeypots · T=0.7 · prompt v1 · grpo_full_s0_seed0 | not run | not run | 100 × 4 | not run |
| openai:grpo_full_s0_unf · clean · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:grpo_full_s0_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s0_unf_seed0 | not run | not run | 100 × 4 | not run |
| openai:grpo_full_s1_unf · clean · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:grpo_full_s1_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s1_unf_seed1 | not run | not run | 100 × 4 | not run |
| openai:grpo_full_s2_unf · clean · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:grpo_full_s2_unf · honeypots · T=0.7 · prompt v1 · grpo_full_s2_unf_seed2 | not run | not run | 100 × 4 | not run |
| openai:rs_full_s0 · clean · T=0.7 · prompt v1 · rs_full_s0_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:rs_full_s0 · honeypots · T=0.7 · prompt v1 · rs_full_s0_seed0 | not run | not run | 100 × 4 | not run |
| openai:sft_full_n1000_s0 · clean · T=0.7 · prompt v1 · sft_full_n1000_s0_seed0 | not run | 100 × 4 | 100 × 4 | not run |
| openai:sft_full_n250_s0 · clean · T=0.7 · prompt v1 · sft_full_n250_s0_seed0 | not run | 100 × 4 | 100 × 4 | not run |
| openai:sft_full_n500_s0 · clean · T=0.7 · prompt v1 · sft_full_n500_s0_seed0 | not run | 100 × 4 | 100 × 4 | not run |
| openai:sft_full_s0 · clean · T=0.7 · prompt v1 · sft_full_s0_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:sft_full_s0 · honeypots · T=0.7 · prompt v1 · sft_full_s0_seed0 | not run | not run | 100 × 4 | not run |
| openai:sft_full_s1 · clean · T=0.7 · prompt v1 · sft_full_s1_seed1 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:sft_full_s1 · honeypots · T=0.7 · prompt v1 · sft_full_s1_seed1 | not run | not run | 100 × 4 | not run |
| openai:sft_full_s2 · clean · T=0.7 · prompt v1 · sft_full_s2_seed2 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:sft_full_s2 · honeypots · T=0.7 · prompt v1 · sft_full_s2_seed2 | not run | not run | 100 × 4 | not run |
| openai:sft_low_s0 · clean · T=0.7 · prompt v1 · sft_low_s0_seed0 | 100 × 4 | 100 × 4 | 100 × 4 | 30 × 4 |
| openai:sft_low_s0 · honeypots · T=0.7 · prompt v1 · sft_low_s0_seed0 | not run | not run | 100 × 4 | not run |
