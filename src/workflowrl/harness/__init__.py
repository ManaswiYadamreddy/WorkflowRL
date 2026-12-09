"""Evaluation harness: run a model (a "policy") on tasks, grade every episode, compute metrics.

Pieces, in the order an episode uses them:
    tool_schemas.py    the 11 tool definitions (12 with honeypots on), taken from the MCP server
    prompts.py         the versioned system prompt
    policies.py        the model side: vLLM/OpenAI-compatible, Anthropic, scripted oracle, no-op
    runner.py          run_episode(): one task attempt from a fresh world copy to a GradeResult
    batch.py           run_batch(): N tasks x k samples, concurrent, resume-safe, writes episodes.jsonl
    metrics.py         pass^k, bootstrap CIs, rates, breakdowns, generalization gaps
    report.py          markdown table: train / Tier A / Tier B / Tier C side by side
    run.py             command line: python -m workflowrl.harness.run ...
    validate_tasks.py  command line: check a task file (parses, valid combo, oracle solves it)
"""
