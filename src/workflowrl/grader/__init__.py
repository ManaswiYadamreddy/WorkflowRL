"""Deterministic grader: decides pass/fail from the final world state with SQL checks. No LLM judge.

    from workflowrl.grader import grade
    result = grade(spec, initial_db, final_db, claim=tools.claim, tool_log=tools.log)
    print(result.summary())

Modules: targets.py (who/what the task must act on), diff.py (what changed), checks.py (the rules),
grade.py (runs the checks and builds the GradeResult).
"""

from workflowrl.grader.grade import GradeResult, grade

__all__ = ["GradeResult", "grade"]
