from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "1.0.0"
MODEL = "gpt-5.4-mini-2026-03-17"
REASONING_EFFORT = "low"
MAX_INPUT_TOKENS = 6_000
BILLING_RESERVE_INPUT_TOKENS = 8_000
MAX_OUTPUT_TOKENS = 4_000
MAX_TESTS = 5
DEFAULT_REPLICATES = 3
DEFAULT_BUDGET_USD = 15.0
DEFAULT_RETRY_CAP = 50
MAX_PROJECT_CALL_EVENTS = 650
SELECTED_PYTHON_VERSION = (3, 11, 14)


@dataclass(frozen=True)
class Pricing:

    input_per_million: float = 0.75
    cached_input_per_million: float = 0.075
    output_per_million: float = 4.50


PRICING = Pricing()
PRICING_AUDIT_DATE = "2026-08-12"
PRICING_SOURCE = "https://developers.openai.com/api/docs/models/gpt-5.4-mini"
