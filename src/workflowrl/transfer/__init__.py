"""Transfer test (Phase 3): does the skill learned in our workspace carry over to tau2-bench retail?

    tau2_run.py      a thin launcher for tau2-bench's own CLI that swaps tau2's NL-assertion judge (hard-coded to an
                     OpenAI model) for a model we choose. It runs with tau2's venv Python and imports ONLY tau2 and
                     the standard library (workflowrl is not installed in that venv).
    tau2_summary.py  reads tau2's results.json files and writes $RUNS_DIR/tau2/summary.md + summary.csv
                     (pass^1 / pass^k with 95% bootstrap CIs over tasks, from workflowrl.harness.metrics).
    tau2_cost.py     a back-of-the-envelope $ estimate for the paid (Claude Haiku 5.5) user simulator.

scripts/jobs/tau2.sh serves the models with vLLM and runs everything. docs/tau2_transfer.md explains the design.
"""
