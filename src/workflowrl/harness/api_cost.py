"""Dollar cost of Claude API calls, from the token counts the API returns, and a budget guard.

Prices are USD per 1 million tokens, copied on 2026-11 (CHECK the current price page before a big run;
a wrong price here only makes the printed cost wrong, the API bills what it bills).

How the API counts input tokens when prompt caching is on (this is the part that is easy to get wrong):
    usage.input_tokens                 = input tokens NOT read from or written to the cache (full price)
    usage.cache_read_input_tokens      = input tokens read from the cache            (cache_read price, ~0.05-0.1x)
    usage.cache_creation_input_tokens  = input tokens written to the cache           (1.25x input price, 5-minute TTL)
These three do not overlap; the whole prompt is their sum. So "input_tokens" alone is NOT the prompt size.

AnthropicPolicy stores per call (and the runner sums per episode):
    prompt_tokens      = the whole prompt (sum of the three above), comparable with the OpenAI/vLLM runs
    completion_tokens  = output tokens (incl. thinking)
    input_tokens, cache_read_input_tokens, cache_creation_input_tokens = the three parts, for cost
"""

import threading
from dataclasses import dataclass

CACHE_WRITE_MULTIPLIER = 1.25  # 5-minute cache writes cost 1.25x the input price (1-hour writes: 2x, not used)


@dataclass(frozen=True)
class Price:
    input: float       # $ per 1M uncached input tokens
    output: float      # $ per 1M output tokens
    cache_read: float  # $ per 1M cache-read tokens
    note: str = ""


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    # Haiku 5.5: these prices hold for prompts up to 100K tokens ($0.50 / $2.50 above that; our episodes stay
    # far below). The cache-read price was NOT in our price table: 0.01 = 10% of input, an ASSUMPTION
    # (the ratio the other models use). Check it before relying on Haiku costs.
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_read=0.01, note="cache_read price assumed"),
}


def price_for(model: str) -> Price | None:
    return PRICES.get(model)


def uncached_input_tokens(usage: dict) -> int:
    """Uncached input tokens. Older episode records (before caching) only have prompt_tokens: then all of
    the prompt was uncached."""
    if "input_tokens" in usage:
        return int(usage["input_tokens"] or 0)
    return max(0, int(usage.get("prompt_tokens", 0) or 0)
               - int(usage.get("cache_read_input_tokens", 0) or 0)
               - int(usage.get("cache_creation_input_tokens", 0) or 0))


def cost_usd(usage: dict, model: str) -> float:
    """Dollars for one call or one episode (a summed usage dict). Raises KeyError for an unknown model."""
    p = PRICES[model]
    per_token = 1 / 1_000_000
    return per_token * (
        uncached_input_tokens(usage) * p.input
        + int(usage.get("cache_creation_input_tokens", 0) or 0) * p.input * CACHE_WRITE_MULTIPLIER
        + int(usage.get("cache_read_input_tokens", 0) or 0) * p.cache_read
        + int(usage.get("completion_tokens", 0) or 0) * p.output
    )


class BudgetExceeded(Exception):
    """Raised BEFORE an API call once the run's spending cap is reached: no further calls are made."""


class BudgetGuard:
    """Adds up the cost of every API call of a run (thread-safe: episodes run in parallel threads).

    check() before a call raises BudgetExceeded once spent >= max_usd. Calls already in flight when the cap is
    crossed still finish, so the real total can go over the cap by at most ~(concurrency x one call).
    """

    def __init__(self, model: str, max_usd: float | None = None):
        if model not in PRICES:
            raise KeyError(f"no price for model {model!r} in workflowrl.harness.api_cost.PRICES")
        self.model = model
        self.max_usd = max_usd
        self.spent_usd = 0.0
        self.n_calls = 0
        self._lock = threading.Lock()

    @property
    def exceeded(self) -> bool:
        return self.max_usd is not None and self.spent_usd >= self.max_usd

    def check(self) -> None:
        with self._lock:
            if self.exceeded:
                raise BudgetExceeded(f"budget of ${self.max_usd:.2f} reached (spent ${self.spent_usd:.4f})")

    def add(self, usage: dict) -> float:
        c = cost_usd(usage, self.model)
        with self._lock:
            self.spent_usd += c
            self.n_calls += 1
        return c
