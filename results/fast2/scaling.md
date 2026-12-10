# Data-scaling curve: SFT, full-diversity arm, seed 0

pass^1 with 95% bootstrap CI over tasks (n = eval tasks). Same Tier A / Tier B files for every row.
Train and Tier C are not run for the smaller sizes (to save GPU time); Tier C is never read here, see report_all.md for it.

| train tasks | model | SFT conversations | Train | Tier A | Tier B | Tier C |
|---|---|---|---|---|---|---|
| 250 | sft_full_n250_s0 | 250 | not run | 0.08 [0.04, 0.13] (n=100) | 0.04 [0.02, 0.08] (n=100) | see report_all.md |
| 500 | sft_full_n500_s0 | 500 | not run | 0.16 [0.10, 0.23] (n=100) | 0.07 [0.04, 0.12] (n=100) | see report_all.md |
| 1000 | sft_full_n1000_s0 | 1000 | not run | 0.35 [0.27, 0.44] (n=100) | 0.28 [0.20, 0.36] (n=100) | see report_all.md |
| 2000 | sft_full_s0 | 2000 | 0.54 [0.45, 0.64] (n=100) | 0.42 [0.34, 0.52] (n=100) | 0.53 [0.43, 0.61] (n=100) | see report_all.md |
