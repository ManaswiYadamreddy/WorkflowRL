"""Launch tau2-bench's CLI (`tau2 ...`) with OUR choice of NL-assertion judge.

Why this file exists
--------------------
tau2-bench scores a retail conversation as  reward = DB check x NL-assertion check  (reward_basis
["DB", "NL_ASSERTION"] on 112 of the 114 retail tasks; 40 of them actually carry NL assertions). The NL
assertions are graded by an LLM judge whose model is HARD-CODED in tau2's config (v1.0.1: gpt-4.1, v2.0.0:
gpt-5.4-mini) with no CLI flag to change it. We have no OpenAI key and must not spend money by accident, so
this launcher points the judge at a model we choose (the same one as the user simulator by default), then
hands over to tau2's normal CLI. Everything else (agent, user simulator, tasks, DB check) is tau2's own code.

One more small patch: tau2 parses the judge's reply with a bare json.loads. gpt-4.1 replies with plain JSON; other
models often wrap it in ```json fences. A parse error makes tau2 RE-RUN THE WHOLE CONVERSATION (up to 3 retries) and
then record an "infrastructure error", which is dropped from the score: a silent bias. So we cut the reply down to
its JSON object before tau2 parses it (extract_json_object). The judge's verdicts are not changed.

How to run it (scripts/jobs/tau2.sh does this):
    TAU2_JUDGE_LLM=anthropic/claude-haiku-5-5 TAU2_JUDGE_LLM_ARGS='{}' \
        $TAU2_VENV/bin/python src/workflowrl/transfer/tau2_run.py run --domain retail ...

Environment variables:
    TAU2_JUDGE_LLM        litellm model string for the NL-assertion judge (required unless
                          TAU2_ALLOW_DEFAULT_JUDGE=1, which keeps tau2's OpenAI default)
    TAU2_JUDGE_LLM_ARGS   JSON dict of litellm arguments for the judge (e.g. api_base for a local vLLM server)
    TAU2_META_OUT         optional path: write a small JSON note of what was patched (no secrets)

IMPORTANT: this file runs with tau2's venv Python, where workflowrl is NOT installed. It may import only the
standard library and tau2.
"""

import json
import os
import sys

# litellm argument names that may hold a secret; never written to the meta file.
_SECRET_KEYS = {"api_key", "key", "token", "authorization"}


def judge_settings(env: dict) -> tuple[str | None, dict]:
    """(judge model, judge args) from the environment; (None, {}) means keep tau2's default judge."""
    model = env.get("TAU2_JUDGE_LLM") or None
    args = json.loads(env.get("TAU2_JUDGE_LLM_ARGS") or "{}")
    if not isinstance(args, dict):
        raise ValueError("TAU2_JUDGE_LLM_ARGS must be a JSON object")
    return model, args


def extract_json_object(text: str | None) -> str | None:
    """The first JSON object in `text` (code fences and chatter around it removed); `text` unchanged if none."""
    if not text:
        return text
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _end = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return json.dumps(obj)
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return text


def patch_nl_judge(model: str, args: dict) -> list[str]:
    """Point tau2's NL-assertion judge at `model`. Returns the names that were patched.

    The evaluator module does `from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, ...`, so it holds its OWN
    reference: we must patch it there too, not only in tau2.config.
    """
    import tau2.config as config
    import tau2.evaluator.evaluator_nl_assertions as nl

    patched = []
    for module in (config, nl):
        if hasattr(module, "DEFAULT_LLM_NL_ASSERTIONS"):
            module.DEFAULT_LLM_NL_ASSERTIONS = model
            module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(args)
            patched.append(module.__name__)
    if nl.__name__ not in patched or not hasattr(nl, "generate"):
        raise RuntimeError("tau2's NL-assertion evaluator changed (no DEFAULT_LLM_NL_ASSERTIONS / generate): "
                           "update src/workflowrl/transfer/tau2_run.py")
    original_generate = nl.generate

    def generate_json(*a, **kw):  # only the judge module's `generate` is wrapped, not the agent's or the user's
        message = original_generate(*a, **kw)
        message.content = extract_json_object(message.content)
        return message

    nl.generate = generate_json
    return patched


def public_args(args: dict) -> dict:
    return {k: v for k, v in args.items() if k.lower() not in _SECRET_KEYS}


def main() -> None:
    model, args = judge_settings(os.environ)
    if model is None and os.environ.get("TAU2_ALLOW_DEFAULT_JUDGE") != "1":
        sys.exit("tau2_run.py: set TAU2_JUDGE_LLM (or TAU2_ALLOW_DEFAULT_JUDGE=1 to use tau2's OpenAI judge)")
    patched = patch_nl_judge(model, args) if model else []
    meta_out = os.environ.get("TAU2_META_OUT")
    if meta_out:
        from importlib.metadata import version
        with open(meta_out, "w") as f:
            json.dump({"nl_judge_llm": model or "tau2 default", "nl_judge_llm_args": public_args(args),
                       "patched_modules": patched, "tau2_version": version("tau2"), "argv": sys.argv[1:]},
                      f, indent=2)
    from tau2.cli import main as tau2_main
    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
