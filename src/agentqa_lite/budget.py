from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .config import BILLING_RESERVE_INPUT_TOKENS, MAX_OUTPUT_TOKENS, PRICING, Pricing
from .models import TokenUsage


class BudgetExceeded(RuntimeError):
    pass


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    *,
    pricing: Pricing = PRICING,
) -> float:
    cached = min(max(cached_input_tokens, 0), max(input_tokens, 0))
    uncached = max(input_tokens - cached, 0)
    return (
        uncached * pricing.input_per_million
        + cached * pricing.cached_input_per_million
        + max(output_tokens, 0) * pricing.output_per_million
    ) / 1_000_000


def worst_case_call_cost(*, pricing: Pricing = PRICING) -> float:
    return calculate_cost(
        BILLING_RESERVE_INPUT_TOKENS, MAX_OUTPUT_TOKENS, pricing=pricing
    )


def usage_from_response(response: Any) -> TokenUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", input_tokens + output_tokens)
        or input_tokens + output_tokens
    )
    details = getattr(usage, "input_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=calculate_cost(input_tokens, output_tokens, cached),
    )


@dataclass
class BudgetGuard:
    budget_usd: float
    prior_records: Iterable[dict[str, Any]]

    def spent_usd(self) -> float:
        total = 0.0
        for record in self.prior_records:
            usage = record.get("usage") or {}
            total += float(usage.get("cost_usd", record.get("cost_usd", 0.0)) or 0.0)
        return total

    def assert_can_start_call(
        self,
        *,
        input_token_reserve: int = BILLING_RESERVE_INPUT_TOKENS,
    ) -> None:
        reserve = calculate_cost(
            input_token_reserve,
            MAX_OUTPUT_TOKENS,
        )
        spent = self.spent_usd()
        if spent + reserve > self.budget_usd + 1e-12:
            raise BudgetExceeded(
                f"hard stop: ${spent:.6f} spent and ${reserve:.6f} worst-case "
                f"next-call reserve would exceed ${self.budget_usd:.2f}"
            )
