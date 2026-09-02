import pytest

from agentqa_lite.budget import (
    BudgetExceeded,
    BudgetGuard,
    calculate_cost,
    worst_case_call_cost,
)


def test_worst_case_cost_matches_documented_ceiling() -> None:
    assert worst_case_call_cost() == pytest.approx(0.024)


def test_cached_tokens_use_discounted_price() -> None:
    assert calculate_cost(1000, 100, 400) == pytest.approx(
        (600 * 0.75 + 400 * 0.075 + 100 * 4.5) / 1_000_000
    )


def test_budget_reserves_next_worst_case_call() -> None:
    records = [{"usage": {"cost_usd": 0.009}}]
    with pytest.raises(BudgetExceeded, match="hard stop"):
        BudgetGuard(0.02, records).assert_can_start_call()
