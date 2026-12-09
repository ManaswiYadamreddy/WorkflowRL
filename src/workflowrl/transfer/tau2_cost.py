"""ESTIMATE (not a measurement) of what the paid user simulator costs on tau2-bench retail.

    python -m workflowrl.transfer.tau2_cost                       # 4 models x 114 tasks x 1 trial
    python -m workflowrl.transfer.tau2_cost --models 4 --tasks 5  # the pilot

How a tau2 conversation spends user-simulator tokens
----------------------------------------------------
The customer is played by an LLM. Every time it is the customer's turn, tau2 sends the user-simulator model the
WHOLE conversation so far (its system prompt with the simulation guidelines + this task's scenario, then every
agent/customer chat message; the agent's tool calls and tool results are NOT shown to the customer). So with U
customer turns, the input grows like a triangle:

    input tokens  ~ U * S  +  (A + C) * U * (U + 1) / 2
    output tokens ~ U * (C + T)

S = user system prompt (tau2 v1.0.1: guidelines ~1.4K chars + scenario ~0.6K chars on average -> ~600-700 tokens),
A = an agent chat message, C = a customer message, T = hidden "thinking" tokens per customer turn (Claude Haiku 5.5
runs adaptive thinking by default; thinking is billed as output). There is no prompt caching (litellm does not add
cache_control), so every turn pays full input price.

The NL-assertion judge (40 of the 114 retail tasks have NL assertions) is one more call per such conversation that
reads the full transcript INCLUDING tool results: we budget J input tokens and the same output as a customer turn.

Prices (Claude Haiku 5.5, Anthropic API, prompts <= 100K tokens): $0.10 / 1M input, $0.50 / 1M output. Every single
call here is far below 100K tokens, so the higher long-prompt price does not apply.

All parameters are assumptions. Run the 5-task pilot first, then read the real cost: tau2 records litellm's price per
conversation as `user_cost` in results.json, and tau2_summary.py sums it into the "user-sim $" column.
"""

import argparse
from dataclasses import dataclass

PRICE_IN_PER_M = 0.10    # $ per 1M input tokens, Claude Haiku 5.5, prompts <= 100K tokens
PRICE_OUT_PER_M = 0.50   # $ per 1M output tokens
RETAIL_TASKS = 114       # tau2-bench retail "base" split (train 74 + test 40)
RETAIL_NL_TASKS = 40     # retail tasks with NL assertions (each costs one judge call)


@dataclass(frozen=True)
class Scenario:
    name: str
    user_turns: int = 10           # U: customer turns per conversation
    system_tokens: int = 700       # S: user-simulator system prompt
    agent_msg_tokens: int = 150    # A: one agent chat message (order details, confirmations)
    user_msg_tokens: int = 40      # C: one customer message
    thinking_tokens: int = 250     # T: hidden thinking per customer turn (billed as output)
    judge_input_tokens: int = 8000 # J: full transcript incl. tool results, for the NL judge


SCENARIOS = [
    Scenario("typical"),
    Scenario("long", user_turns=20, thinking_tokens=500, judge_input_tokens=20000),
    # a weak agent that loops until tau2's 200-message cap: ~60 customer turns
    Scenario("worst case", user_turns=60, thinking_tokens=500, judge_input_tokens=60000),
]


def conversation_tokens(s: Scenario) -> tuple[int, int]:
    """(input, output) user-simulator tokens for ONE conversation."""
    u = s.user_turns
    tokens_in = u * s.system_tokens + (s.agent_msg_tokens + s.user_msg_tokens) * u * (u + 1) // 2
    tokens_out = u * (s.user_msg_tokens + s.thinking_tokens)
    return tokens_in, tokens_out


def dollars(tokens_in: int, tokens_out: int) -> float:
    return tokens_in * PRICE_IN_PER_M / 1e6 + tokens_out * PRICE_OUT_PER_M / 1e6


def run_cost(s: Scenario, models: int = 4, tasks: int = RETAIL_TASKS, trials: int = 1,
             nl_tasks: int | None = None) -> dict:
    """Estimated $ for models x tasks x trials conversations (+ the NL judge calls)."""
    if nl_tasks is None:  # the same share of tasks with NL assertions as in the full set
        nl_tasks = round(tasks * RETAIL_NL_TASKS / RETAIL_TASKS)
    conversations = models * tasks * trials
    judge_calls = models * nl_tasks * trials
    t_in, t_out = conversation_tokens(s)
    user = conversations * dollars(t_in, t_out)
    judge = judge_calls * dollars(s.judge_input_tokens, s.user_msg_tokens + s.thinking_tokens)
    return {"scenario": s.name, "conversations": conversations, "judge_calls": judge_calls,
            "tokens_in_per_conv": t_in, "tokens_out_per_conv": t_out,
            "user_usd": user, "judge_usd": judge, "total_usd": user + judge}


def table(models: int = 4, tasks: int = RETAIL_TASKS, trials: int = 1) -> str:
    rows = [run_cost(s, models, tasks, trials) for s in SCENARIOS]
    lines = [f"ESTIMATE: Claude Haiku 5.5 as user simulator + NL judge, {models} models x {tasks} tasks x {trials} "
             f"trial(s) (${PRICE_IN_PER_M}/M in, ${PRICE_OUT_PER_M}/M out)", "",
             "| scenario | customer turns | input tok/conv | output tok/conv | conversations | judge calls | total $ |",
             "|---|---|---|---|---|---|---|"]
    for s, r in zip(SCENARIOS, rows):
        lines.append(f"| {s.name} | {s.user_turns} | {r['tokens_in_per_conv']:,} | {r['tokens_out_per_conv']:,} | "
                     f"{r['conversations']} | {r['judge_calls']} | {r['total_usd']:.2f} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Estimate the Haiku user-simulator cost of a tau2 retail run.")
    ap.add_argument("--models", type=int, default=4)
    ap.add_argument("--tasks", type=int, default=RETAIL_TASKS)
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args(argv)
    print(table(args.models, args.tasks, args.trials))


if __name__ == "__main__":
    main()
