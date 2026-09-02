from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .config import (
    BILLING_RESERVE_INPUT_TOKENS,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_PROJECT_CALL_EVENTS,
    MAX_TESTS,
    MODEL,
    PROMPT_VERSION,
    REASONING_EFFORT,
    SCHEMA_VERSION,
)
from .dataset import verify_task_files
from .evaluation import SuiteEvaluation, evaluate_suite, evaluation_dict
from .models import (
    BenchmarkTask,
    CandidateSuite,
    ModelCallResult,
    ReviewResponse,
    TaskManifest,
    TokenUsage,
)
from .openai_client import OpenAIModelClient
from .prompts import initial_prompt, repair_prompt, review_prompt, template_hash
from .records import AppendOnlyJSONL


_PROTOCOL_STAGES = {
    "initial_generation",
    "self_critic_review",
    "self_critic_repair",
    "oracle_review",
    "oracle_repair",
}


def _execution_identity(executor: Any) -> dict[str, Any]:
    identity = getattr(executor, "identity", None)
    if callable(identity):
        value = identity()
        if isinstance(value, dict):
            return value
    return {
        "executor": f"{type(executor).__module__}.{type(executor).__qualname__}"
    }


def _implementation_hash() -> str:

    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _dependency_lock_hash() -> str:
    root = Path(__file__).resolve().parents[2]
    lock = root / "requirements.lock"
    if not lock.is_file():
        raise RuntimeError("requirements.lock is required for a frozen experiment")
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def verify_locked_dependencies() -> None:

    root = Path(__file__).resolve().parents[2]
    lock = root / "requirements.lock"
    if not lock.is_file():
        raise RuntimeError("requirements.lock is required for a frozen experiment")
    mismatches: list[str] = []
    for line_number, raw in enumerate(lock.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise RuntimeError(
                f"requirements.lock:{line_number} is not an exact name==version pin"
            )
        name, expected = (part.strip() for part in line.split("==", 1))
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, found {actual}")
    if mismatches:
        raise RuntimeError(
            "installed dependencies do not match requirements.lock: "
            + "; ".join(mismatches[:10])
        )


def _structured_output_schema_hash() -> str:
    schemas = {
        "candidate_suite": CandidateSuite.model_json_schema(),
        "review_response": ReviewResponse.model_json_schema(),
    }
    encoded = json.dumps(schemas, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def experiment_run_id(
    manifest: TaskManifest,
    execution_environment: Mapping[str, Any] | None = None,
) -> str:
    material = {
        "manifest_hash": manifest.manifest_hash,
        "model": MODEL,
        "reasoning_effort": REASONING_EFFORT,
        "prompt_version": PROMPT_VERSION,
        "prompt_template_hash": template_hash(),
        "max_input_tokens": MAX_INPUT_TOKENS,
        "billing_reserve_input_tokens": BILLING_RESERVE_INPUT_TOKENS,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_tests": MAX_TESTS,
        "structured_output_schema_hash": _structured_output_schema_hash(),
        "implementation_hash": _implementation_hash(),
        "dependency_lock_hash": _dependency_lock_hash(),
        "controller_python": sys.version,
        "execution_environment": dict(execution_environment or {}),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def _usage(*calls: ModelCallResult) -> TokenUsage:
    total = TokenUsage()
    for call in calls:
        total = total + call.usage
    return total


def _latency(*calls: ModelCallResult) -> float:
    return sum(call.latency_seconds for call in calls)


def _call_ids(*calls: ModelCallResult) -> list[str]:
    return [call.call_id for call in calls]


def _support_sources(
    root: Path, task: BenchmarkTask
) -> dict[str, str]:
    return {
        Path(relative).name: (root / relative).read_text(encoding="utf-8")
        for relative in task.support_paths
    }


def _buggy_evidence(evaluation: SuiteEvaluation) -> list[dict[str, Any]]:
    return [
        {
            "name": item.name,
            "outcome": item.buggy_outcome,
            "stdout": item.buggy_stdout,
            "stderr": item.buggy_stderr,
        }
        for item in evaluation.test_results
    ]


def _classification(
    review: ReviewResponse, initial: SuiteEvaluation
) -> list[dict[str, str]]:
    by_name = {item.test_name: item.predicted_label.value for item in review.assessments}
    return [
        {
            "test_name": item.name,
            "predicted_label": by_name.get(item.name, "missing"),
            "objective_label": item.objective_label,
        }
        for item in initial.test_results
    ]


class ExperimentRunner:
    def __init__(
        self,
        *,
        manifest: TaskManifest,
        benchmark_root: Path,
        executor: Any,
        model_client: OpenAIModelClient,
        result_store: AppendOnlyJSONL,
    ):
        self.manifest = manifest
        self.benchmark_root = benchmark_root.expanduser().resolve()
        self.executor = executor
        self.model_client = model_client
        self.result_store = result_store
        verify_locked_dependencies()
        self.execution_environment = _execution_identity(executor)
        self.implementation_hash = _implementation_hash()
        self.dependency_lock_hash = _dependency_lock_hash()
        self.structured_output_schema_hash = _structured_output_schema_hash()
        self.run_id = experiment_run_id(manifest, self.execution_environment)
        verify_task_files(manifest, self.benchmark_root)

    def _existing(self, task_id: str, repetition: int, condition: str) -> dict[str, Any] | None:
        return self.result_store.find_last(
            lambda item: item.get("run_id") == self.run_id
            and item.get("task_id") == task_id
            and int(item.get("repetition", -1)) == repetition
            and item.get("condition") == condition
            and item.get("status") == "completed"
        )

    def _existing_attempt(
        self,
        task_id: str,
        repetition: int,
        condition: str,
        protocol_attempt: int,
    ) -> dict[str, Any] | None:
        return self.result_store.find_last(
            lambda item: item.get("run_id") == self.run_id
            and item.get("task_id") == task_id
            and int(item.get("repetition", -1)) == repetition
            and int(item.get("protocol_attempt", 1)) == protocol_attempt
            and item.get("condition") == condition
            and item.get("status") == "completed"
        )

    def _protocol_attempt(self, task_id: str, repetition: int) -> int:
        all_call_events = self.model_client.call_store.read_all()
        if len(all_call_events) + 5 > MAX_PROJECT_CALL_EVENTS:
            raise RuntimeError(
                f"fewer than five events remain under the global "
                f"{MAX_PROJECT_CALL_EVENTS}-call project ceiling"
            )
        all_run_events = [
            item
            for item in all_call_events
            if item.get("run_id") == self.run_id
        ]
        events = [
            item
            for item in all_run_events
            if item.get("run_id") == self.run_id
            and item.get("task_id") == task_id
            and int(item.get("repetition", -1)) == repetition
        ]
        suite_records = [
            record
            for record in self.result_store.read_all()
            if record.get("status") == "completed"
        ]
        suite_groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
        for record in suite_records:
            key = (
                str(record.get("run_id", "")),
                str(record.get("task_id", "")),
                int(record.get("repetition", -1)),
                int(record.get("protocol_attempt", 1)),
            )
            suite_groups.setdefault(key, []).append(record)
        completed_attempts = {
            key
            for key, records in suite_groups.items()
            if len(records) == 3
            and {str(record.get("condition", "")) for record in records}
            == {"single_pass", "self_refine", "agentqa_lite"}
        }
        grouped: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
        for item in all_call_events:
            key = (
                str(item.get("run_id", "")),
                str(item.get("task_id", "")),
                int(item.get("repetition", -1)),
                int(item.get("protocol_attempt", 1)),
            )
            grouped.setdefault(key, []).append(item)
        exact_five_attempts = {
            key
            for key, group in grouped.items()
            if len(group) == len(_PROTOCOL_STAGES)
            and all(item.get("status") == "succeeded" for item in group)
            and {str(item.get("stage", "")) for item in group} == _PROTOCOL_STAGES
            and len({str(item.get("call_id", "")) for item in group})
            == len(_PROTOCOL_STAGES)
            and all(str(item.get("call_id", "")) for item in group)
        }

        completed_for_contingency = {
            key
            for key in exact_five_attempts
            if key[0] != self.run_id or key in completed_attempts
        }

        abandoned_calls = sum(
            len(group)
            for key, group in grouped.items()
            if key not in completed_for_contingency
        )
        if not events:

            if abandoned_calls + 5 > 50:
                raise RuntimeError(
                    "fewer than five events remain in the 50-call operational "
                    "contingency; refusing to start another whole protocol"
                )
            return 1
        maximum = max(int(item.get("protocol_attempt", 1)) for item in events)
        current_key = (self.run_id, task_id, repetition, maximum)
        if current_key in completed_attempts:
            return maximum

        if abandoned_calls + 5 > 50:
            raise RuntimeError(
                "the 50-call operational contingency has been exhausted"
            )
        return maximum + 1

    def _write_condition(
        self,
        *,
        task: BenchmarkTask,
        repetition: int,
        condition: str,
        suite: CandidateSuite,
        evaluation: SuiteEvaluation,
        calls: tuple[ModelCallResult, ...],
        response: dict[str, Any],
        classification: list[dict[str, str]],
        initial_evaluation: SuiteEvaluation,
        protocol_attempt: int,
    ) -> dict[str, Any]:
        evaluated = evaluation_dict(evaluation)
        repair_eligible = condition != "single_pass" and (
            not initial_evaluation.bug_revealing
            or initial_evaluation.invalid_test_rate > 0
        )
        repair_success: bool | None = (
            evaluation.bug_revealing and evaluation.invalid_test_rate == 0
            if repair_eligible
            else None
        )
        evaluated["metrics"].update(
            {
                "repair_success": repair_success,
                "repair_success_eligible": repair_eligible,
                "api_latency_seconds": _latency(*calls),
                "api_call_count": len(calls),
            }
        )
        usage = _usage(*calls)
        record = {
            "schema_version": SCHEMA_VERSION,
            "status": "completed",
            "run_id": self.run_id,
            "manifest_hash": self.manifest.manifest_hash,
            "benchmark_commit": self.manifest.benchmark_commit,
            "task_id": task.task_id,
            "repetition": repetition,
            "protocol_attempt": protocol_attempt,
            "condition": condition,
            "model": MODEL,
            "reasoning_effort": REASONING_EFFORT,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "billing_reserve_input_tokens": BILLING_RESERVE_INPUT_TOKENS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_tests": MAX_TESTS,
            "implementation_hash": self.implementation_hash,
            "dependency_lock_hash": self.dependency_lock_hash,
            "controller_python": sys.version,
            "structured_output_schema_hash": self.structured_output_schema_hash,
            "prompt_version": PROMPT_VERSION,
            "prompt_template_hash": template_hash(),
            "prompt_hashes": [],
            "api_call_ids": _call_ids(*calls),
            "response": response,
            "test_code": "\n\n".join(test.code for test in suite.tests),
            "test_results": evaluated["test_results"],
            "metrics": evaluated["metrics"],
            "classification": classification,
            "usage": usage.model_dump(mode="json"),
            "latency_seconds": _latency(*calls),
            "execution_environment": self.execution_environment,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        call_ids = set(record["api_call_ids"])
        record["prompt_hashes"] = [
            item["prompt_hash"]
            for item in self.model_client.call_store.read_all()
            if item.get("call_id") in call_ids and item.get("status") == "succeeded"
        ]
        return record

    def _initial(
        self,
        task: BenchmarkTask,
        repetition: int,
        buggy_source: str,
        corrected_source: str,
        support: Mapping[str, str],
        protocol_attempt: int,
    ) -> tuple[CandidateSuite, SuiteEvaluation, dict[str, Any]]:
        existing = self._existing_attempt(
            task.task_id, repetition, "single_pass", protocol_attempt
        )
        if existing:
            suite = CandidateSuite.model_validate(existing["response"]["initial_suite"])

            evaluation = evaluate_suite(
                self.executor,
                buggy_source=buggy_source,
                corrected_source=corrected_source,
                suite=suite,
                support_sources=support,
            )
            return suite, evaluation, existing

        instructions, user = initial_prompt(task, buggy_source, dict(support))
        call = self.model_client.call(
            run_id=self.run_id,
            task_id=task.task_id,
            repetition=repetition,
            protocol_attempt=protocol_attempt,
            stage="initial_generation",
            instructions=instructions,
            user_input=user,
            response_model=CandidateSuite,
        )
        suite = CandidateSuite.model_validate(call.parsed)
        evaluation = evaluate_suite(
            self.executor,
            buggy_source=buggy_source,
            corrected_source=corrected_source,
            suite=suite,
            support_sources=support,
        )
        record = self._write_condition(
            task=task,
            repetition=repetition,
            condition="single_pass",
            suite=suite,
            evaluation=evaluation,
            calls=(call,),
            response={"initial_suite": suite.model_dump(mode="json")},
            classification=[],
            initial_evaluation=evaluation,
            protocol_attempt=protocol_attempt,
        )
        return suite, evaluation, record

    def _iterative_branch(
        self,
        *,
        task: BenchmarkTask,
        repetition: int,
        reviewer_role: str,
        condition: str,
        initial_suite: CandidateSuite,
        initial_evaluation: SuiteEvaluation,
        buggy_source: str,
        corrected_source: str,
        support: Mapping[str, str],
        protocol_attempt: int,
    ) -> dict[str, Any]:
        existing = self._existing_attempt(
            task.task_id, repetition, condition, protocol_attempt
        )
        if existing:
            return existing
        evidence = _buggy_evidence(initial_evaluation)
        review_instructions, review_user = review_prompt(
            role=reviewer_role,
            task=task,
            buggy_source=buggy_source,
            suite=initial_suite,
            buggy_evidence=evidence,
            support_sources=dict(support),
        )
        review_call = self.model_client.call(
            run_id=self.run_id,
            task_id=task.task_id,
            repetition=repetition,
            protocol_attempt=protocol_attempt,
            stage=f"{reviewer_role}_review",
            instructions=review_instructions,
            user_input=review_user,
            response_model=ReviewResponse,
        )
        review = ReviewResponse.model_validate(review_call.parsed)
        repair_instructions, repair_user = repair_prompt(
            reviewer_role=reviewer_role,
            task=task,
            buggy_source=buggy_source,
            initial_suite=initial_suite,
            buggy_evidence=evidence,
            review=review,
            support_sources=dict(support),
        )
        repair_call = self.model_client.call(
            run_id=self.run_id,
            task_id=task.task_id,
            repetition=repetition,
            protocol_attempt=protocol_attempt,
            stage=f"{reviewer_role}_repair",
            instructions=repair_instructions,
            user_input=repair_user,
            response_model=CandidateSuite,
        )
        repaired = CandidateSuite.model_validate(repair_call.parsed)
        evaluation = evaluate_suite(
            self.executor,
            buggy_source=buggy_source,
            corrected_source=corrected_source,
            suite=repaired,
            support_sources=support,
        )
        return self._write_condition(
            task=task,
            repetition=repetition,
            condition=condition,
            suite=repaired,
            evaluation=evaluation,
            calls=(review_call, repair_call),
            response={
                "review": review.model_dump(mode="json"),
                "repaired_suite": repaired.model_dump(mode="json"),
            },
            classification=_classification(review, initial_evaluation),
            initial_evaluation=initial_evaluation,
            protocol_attempt=protocol_attempt,
        )

    def run(self, *, replicates: int = 3) -> dict[str, int | str]:
        if replicates < 1:
            raise ValueError("replicates must be positive")
        completed = 0
        skipped = 0
        for task in self.manifest.tasks:
            buggy_source = (self.benchmark_root / task.buggy_path).read_text(
                encoding="utf-8"
            )
            corrected_source = (self.benchmark_root / task.corrected_path).read_text(
                encoding="utf-8"
            )
            support = _support_sources(self.benchmark_root, task)
            for repetition in range(1, replicates + 1):
                already = all(
                    self._existing(task.task_id, repetition, condition)
                    for condition in ("single_pass", "self_refine", "agentqa_lite")
                )
                if already:
                    skipped += 1
                    continue
                protocol_attempt = self._protocol_attempt(task.task_id, repetition)
                initial_suite, initial_evaluation, initial_record = self._initial(
                    task,
                    repetition,
                    buggy_source,
                    corrected_source,
                    support,
                    protocol_attempt,
                )
                self_record = self._iterative_branch(
                    task=task,
                    repetition=repetition,
                    reviewer_role="self_critic",
                    condition="self_refine",
                    initial_suite=initial_suite,
                    initial_evaluation=initial_evaluation,
                    buggy_source=buggy_source,
                    corrected_source=corrected_source,
                    support=support,
                    protocol_attempt=protocol_attempt,
                )
                oracle_record = self._iterative_branch(
                    task=task,
                    repetition=repetition,
                    reviewer_role="oracle",
                    condition="agentqa_lite",
                    initial_suite=initial_suite,
                    initial_evaluation=initial_evaluation,
                    buggy_source=buggy_source,
                    corrected_source=corrected_source,
                    support=support,
                    protocol_attempt=protocol_attempt,
                )
                pending = [
                    record
                    for record in (initial_record, self_record, oracle_record)
                    if not self._existing_attempt(
                        task.task_id,
                        repetition,
                        str(record["condition"]),
                        protocol_attempt,
                    )
                ]
                self.result_store.append_many(pending)
                completed += 1
        return {
            "run_id": self.run_id,
            "completed_task_repetitions": completed,
            "skipped_task_repetitions": skipped,
        }
