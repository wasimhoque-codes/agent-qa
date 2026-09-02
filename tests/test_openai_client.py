from types import SimpleNamespace

import pytest

from agentqa_lite.models import CandidateSuite
from agentqa_lite.openai_client import (
    OpenAIModelClient,
    conservative_billing_input_reserve,
)
from agentqa_lite.records import AppendOnlyJSONL


class FakeResponses:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        parsed = CandidateSuite.model_validate(
            {
                "tests": [
                    {
                        "name": "test_double",
                        "code": "def test_double():\n    assert True\n",
                    }
                ]
            }
        )
        return SimpleNamespace(
            id="resp_test",
            status="completed",
            output_text=parsed.model_dump_json(),
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=20,
                total_tokens=120,
                input_tokens_details=SimpleNamespace(cached_tokens=10),
            ),
        )


def test_billing_reserve_has_fixed_floor_and_byte_upper_bound() -> None:
    floor = conservative_billing_input_reserve("short", "short", CandidateSuite)
    large = conservative_billing_input_reserve(
        "x" * 9_000, "y" * 9_000, CandidateSuite
    )
    assert floor >= 8_000
    assert large > 18_000


def test_client_logs_usage_and_reuses_successful_call(tmp_path) -> None:
    responses = FakeResponses()
    sdk = SimpleNamespace(responses=responses)
    store = AppendOnlyJSONL(tmp_path / "calls.jsonl")
    client = OpenAIModelClient(
        call_store=store, budget_usd=15, sdk_client=sdk, max_attempts=1
    )
    kwargs = dict(
        run_id="run",
        task_id="double",
        repetition=1,
        stage="initial_generation",
        instructions="Generate one test.",
        user_input="A tiny function.",
        response_model=CandidateSuite,
    )
    first = client.call(**kwargs)
    second = client.call(**kwargs)
    assert len(responses.calls) == 1
    assert second.reused is True
    assert first.usage.total_tokens == 120
    assert first.usage.cost_usd > 0
    sent = responses.calls[0]
    assert sent["model"] == "gpt-5.4-mini-2026-03-17"
    assert sent["reasoning"] == {"effort": "low"}
    assert sent["max_output_tokens"] == 4000
    assert sent["text"]["format"]["type"] == "json_schema"
    assert sent["text"]["format"]["strict"] is True
    schema = sent["text"]["format"]["schema"]
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert sent["store"] is False
    recorded = store.read_all()[0]
    assert recorded["usage"]["cost_usd"] > 0
    assert recorded["prompt"] == {
        "instructions": "Generate one test.",
        "user_input": "A tiny function.",
    }


def test_lazy_sdk_disables_hidden_transport_retries(tmp_path, monkeypatch) -> None:
    constructed = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    client = OpenAIModelClient(
        call_store=AppendOnlyJSONL(tmp_path / "calls.jsonl"), budget_usd=15
    )
    assert isinstance(client.sdk_client, FakeOpenAI)
    assert constructed == {"max_retries": 0}


def test_failed_attempt_cap_survives_process_restart(tmp_path) -> None:
    store = AppendOnlyJSONL(tmp_path / "calls.jsonl")
    for index in range(2):
        store.append(
            {
                "call_id": f"failed-{index}",
                "status": "error",
                "is_retry": False,
                "usage": {"cost_usd": 0.0},
            }
        )
    client = OpenAIModelClient(
        call_store=store,
        budget_usd=15,
        sdk_client=SimpleNamespace(responses=FakeResponses()),
        retry_cap=2,
        max_attempts=1,
    )
    with pytest.raises(Exception, match="contingency cap"):
        client.call(
            run_id="run",
            task_id="double",
            repetition=1,
            stage="initial_generation",
            instructions="Generate.",
            user_input="Tiny.",
            response_model=CandidateSuite,
        )


def test_protocol_attempt_creates_a_distinct_explicit_call_key(tmp_path) -> None:
    store = AppendOnlyJSONL(tmp_path / "calls.jsonl")
    store.append(
        {
            "call_key": "run:double:1:attempt-1:initial_generation",
            "call_id": "failed",
            "status": "error",
            "usage": {"cost_usd": 0.0},
        }
    )
    responses = FakeResponses()
    client = OpenAIModelClient(
        call_store=store,
        budget_usd=15,
        sdk_client=SimpleNamespace(responses=responses),
    )
    result = client.call(
        run_id="run",
        task_id="double",
        repetition=1,
        protocol_attempt=2,
        stage="initial_generation",
        instructions="Generate.",
        user_input="Tiny.",
        response_model=CandidateSuite,
    )
    assert result.reused is False
    assert len(responses.calls) == 1
    assert store.read_all()[-1]["call_key"] == (
        "run:double:1:attempt-2:initial_generation"
    )


def test_malformed_billable_response_logs_usage_before_local_parse(tmp_path) -> None:
    class MalformedResponses:
        def create(self, **kwargs):
            return SimpleNamespace(
                id="resp_malformed",
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                output_text='{"tests":[',
                usage=SimpleNamespace(
                    input_tokens=200,
                    output_tokens=30,
                    total_tokens=230,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                ),
            )

    store = AppendOnlyJSONL(tmp_path / "calls.jsonl")
    client = OpenAIModelClient(
        call_store=store,
        budget_usd=15,
        sdk_client=SimpleNamespace(responses=MalformedResponses()),
        max_attempts=1,
    )
    with pytest.raises(Exception, match="failed after 1 attempt"):
        client.call(
            run_id="run",
            task_id="double",
            repetition=1,
            stage="initial_generation",
            instructions="Generate.",
            user_input="Tiny.",
            response_model=CandidateSuite,
        )
    event = store.read_all()[0]
    assert event["status"] == "error"
    assert event["call_id"] == "resp_malformed"
    assert event["usage"]["total_tokens"] == 230
    assert event["usage"]["cost_usd"] > 0
    assert event["response"]["raw_text"] == '{"tests":['
