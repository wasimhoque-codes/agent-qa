from __future__ import annotations

import json
import math
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypeVar

from pydantic import BaseModel

try:
    from openai.lib._pydantic import to_strict_json_schema
except ImportError:  # pragma: no cover - lockfile pins a compatible SDK
    to_strict_json_schema = None  # type: ignore[assignment]

from .budget import BudgetExceeded, BudgetGuard, usage_from_response
from .config import (
    BILLING_RESERVE_INPUT_TOKENS,
    DEFAULT_RETRY_CAP,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_PROJECT_CALL_EVENTS,
    MODEL,
    PRICING,
    PRICING_AUDIT_DATE,
    PRICING_SOURCE,
    PROMPT_VERSION,
    REASONING_EFFORT,
)
from .models import ModelCallResult, TokenUsage
from .prompts import prompt_hash, template_hash
from .records import AppendOnlyJSONL

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class PromptTokenLimitExceeded(ValueError):
    pass


class ModelResponseError(RuntimeError):
    pass


def estimate_input_tokens(
    instructions: str,
    user_input: str,
    response_model: type[BaseModel],
) -> int:

    text = "\n".join(
        [
            instructions,
            user_input,
            json.dumps(response_model.model_json_schema(), sort_keys=True),
        ]
    )
    try:
        import tiktoken

        try:
            encoding = tiktoken.encoding_for_model(MODEL)
        except KeyError:
            encoding = tiktoken.get_encoding("o200k_base")
        return len(encoding.encode(text)) + 32
    except Exception:
        return math.ceil(len(text.encode("utf-8")) / 3) + 32


def conservative_billing_input_reserve(
    instructions: str,
    user_input: str,
    response_model: type[BaseModel],
) -> int:

    text = "\n".join(
        [
            instructions,
            user_input,
            json.dumps(response_model.model_json_schema(), sort_keys=True),
        ]
    )
    return max(BILLING_RESERVE_INPUT_TOKENS, len(text.encode("utf-8")) + 2_048)


class OpenAIModelClient:
    def __init__(
        self,
        *,
        call_store: AppendOnlyJSONL,
        budget_usd: float,
        sdk_client: Any | None = None,
        retry_cap: int = DEFAULT_RETRY_CAP,
        max_attempts: int = 1,
    ):
        if budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.call_store = call_store
        self.budget_usd = budget_usd
        self.retry_cap = retry_cap
        self.max_attempts = max_attempts
        self._sdk_client = sdk_client

    @property
    def sdk_client(self) -> Any:
        if self._sdk_client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is required for `agentqa-lite run`")
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - packaging dependency
                raise RuntimeError("install the project dependencies before running") from exc
            self._sdk_client = OpenAI(max_retries=0)
        return self._sdk_client

    def _existing(
        self,
        call_key: str,
        response_model: type[ResponseModel],
        expected_prompt_hash: str,
    ) -> ModelCallResult | None:
        record = self.call_store.find_last(
            lambda item: item.get("call_key") == call_key
            and item.get("status") == "succeeded"
            and item.get("prompt_hash") == expected_prompt_hash
        )
        if not record:
            return None
        parsed = response_model.model_validate(record["response"]["parsed"])
        usage = TokenUsage.model_validate(record.get("usage") or {})
        return ModelCallResult(
            call_id=str(record["call_id"]),
            stage=str(record["stage"]),
            parsed=parsed.model_dump(mode="json"),
            usage=usage,
            latency_seconds=float(record.get("latency_seconds", 0.0)),
            reused=True,
        )

    def _error_event_count(self) -> int:
        return sum(
            record.get("status") == "error"
            for record in self.call_store.read_all()
        )

    def call(
        self,
        *,
        run_id: str,
        task_id: str,
        repetition: int,
        protocol_attempt: int = 1,
        stage: str,
        instructions: str,
        user_input: str,
        response_model: type[ResponseModel],
    ) -> ModelCallResult:
        if protocol_attempt < 1:
            raise ValueError("protocol_attempt must be positive")
        call_key = (
            f"{run_id}:{task_id}:{repetition}:attempt-{protocol_attempt}:{stage}"
        )
        exact_prompt_hash = prompt_hash(instructions, user_input)
        existing = self._existing(call_key, response_model, exact_prompt_hash)
        if existing:
            return existing

        estimated = estimate_input_tokens(instructions, user_input, response_model)
        if estimated > MAX_INPUT_TOKENS:
            raise PromptTokenLimitExceeded(
                f"estimated prompt is {estimated} tokens; cap is {MAX_INPUT_TOKENS}"
            )
        last_error: Exception | None = None
        billing_input_reserve = conservative_billing_input_reserve(
            instructions, user_input, response_model
        )
        for attempt in range(self.max_attempts):
            is_retry = attempt > 0
            if self._error_event_count() >= self.retry_cap:
                raise ModelResponseError(
                    f"global error-event contingency cap of {self.retry_cap} "
                    "has been reached"
                ) from last_error
            prior_events = self.call_store.read_all()
            if len(prior_events) >= MAX_PROJECT_CALL_EVENTS:
                raise ModelResponseError(
                    f"project call-event ceiling of {MAX_PROJECT_CALL_EVENTS} has been reached"
                )
            BudgetGuard(self.budget_usd, prior_events).assert_can_start_call(
                input_token_reserve=billing_input_reserve
            )
            started = time.monotonic()
            response: Any | None = None
            response_usage = TokenUsage()
            try:
                response = self.sdk_client.responses.create(
                    model=MODEL,
                    reasoning={"effort": REASONING_EFFORT},
                    instructions=instructions,
                    input=user_input,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": response_model.__name__,
                            "schema": (
                                to_strict_json_schema(response_model)
                                if to_strict_json_schema is not None
                                else response_model.model_json_schema()
                            ),
                            "strict": True,
                        }
                    },
                    store=False,
                    safety_identifier="agentqa-lite-masters-research",
                )
                latency = time.monotonic() - started
                response_usage = usage_from_response(response)
                raw_text = str(getattr(response, "output_text", "") or "")
                response_status = str(getattr(response, "status", "") or "")
                if response_status != "completed":
                    detail = getattr(response, "incomplete_details", None)
                    raise ModelResponseError(
                        "model response was not completed"
                        + (f": {detail}" if detail is not None else "")
                    )
                if not raw_text:
                    raise ModelResponseError("model returned no structured output text")
                parsed = response_model.model_validate_json(raw_text)
                record = {
                    "schema_version": "1.0",
                    "call_key": call_key,
                    "call_id": str(getattr(response, "id", "") or uuid.uuid4()),
                    "run_id": run_id,
                    "task_id": task_id,
                    "repetition": repetition,
                    "protocol_attempt": protocol_attempt,
                    "stage": stage,
                    "status": "succeeded",
                    "is_retry": is_retry,
                    "attempt": attempt + 1,
                    "model": MODEL,
                    "reasoning_effort": REASONING_EFFORT,
                    "prompt_version": PROMPT_VERSION,
                    "prompt_template_hash": template_hash(),
                    "prompt_hash": exact_prompt_hash,
                    "prompt": {
                        "instructions": instructions,
                        "user_input": user_input,
                    },
                    "estimated_input_tokens": estimated,
                    "billing_input_token_reserve": billing_input_reserve,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "pricing": {
                        **PRICING.__dict__,
                        "currency": "USD",
                        "audited_at": PRICING_AUDIT_DATE,
                        "source": PRICING_SOURCE,
                    },
                    "response": {
                        "parsed": parsed.model_dump(mode="json"),
                        "raw_text": raw_text,
                        "status": response_status,
                    },
                    "usage": response_usage.model_dump(mode="json"),
                    "latency_seconds": latency,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self.call_store.append(record)
                return ModelCallResult(
                    call_id=record["call_id"],
                    stage=stage,
                    parsed=parsed.model_dump(mode="json"),
                    usage=response_usage,
                    latency_seconds=latency,
                )
            except (BudgetExceeded, PromptTokenLimitExceeded):
                raise
            except Exception as exc:
                last_error = exc
                self.call_store.append(
                    {
                        "schema_version": "1.0",
                        "call_key": call_key,
                        "call_id": str(
                            getattr(response, "id", "") or uuid.uuid4()
                        ),
                        "run_id": run_id,
                        "task_id": task_id,
                        "repetition": repetition,
                        "protocol_attempt": protocol_attempt,
                        "stage": stage,
                        "status": "error",
                        "is_retry": is_retry,
                        "attempt": attempt + 1,
                        "model": MODEL,
                        "reasoning_effort": REASONING_EFFORT,
                        "prompt_version": PROMPT_VERSION,
                        "prompt_template_hash": template_hash(),
                        "prompt_hash": exact_prompt_hash,
                        "prompt": {
                            "instructions": instructions,
                            "user_input": user_input,
                        },
                        "estimated_input_tokens": estimated,
                        "billing_input_token_reserve": billing_input_reserve,
                        "max_output_tokens": MAX_OUTPUT_TOKENS,
                        "pricing": {
                            **PRICING.__dict__,
                            "currency": "USD",
                            "audited_at": PRICING_AUDIT_DATE,
                            "source": PRICING_SOURCE,
                        },
                        "response": {
                            "parsed": None,
                            "raw_text": str(
                                getattr(response, "output_text", "") or ""
                            ),
                            "status": str(
                                getattr(response, "status", "error") or "error"
                            ),
                            "incomplete_details": str(
                                getattr(response, "incomplete_details", "") or ""
                            ),
                        },
                        "usage": response_usage.model_dump(mode="json"),
                        "latency_seconds": time.monotonic() - started,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                if attempt + 1 >= self.max_attempts:
                    break
                time.sleep(min(2**attempt, 2))
        raise ModelResponseError(
            f"stage {stage!r} failed after {self.max_attempts} attempt(s): {last_error}"
        ) from last_error
