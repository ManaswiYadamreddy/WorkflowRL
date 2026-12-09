"""Phase 2 training code: SFT and multi-turn GRPO.

    reward.py     compute_reward(): GradeResult -> one number for RL (deterministic, from the grader)
    sft_data.py   build the SFT dataset (JSONL conversations) from graded runs or from the scripted
                  oracle, with Tier B / Tier A / Tier C leakage checks
(The tokenization, SFT and GRPO training scripts live next to these files.)
"""
