from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from .config import MAX_TESTS, PROMPT_VERSION
from .models import BenchmarkTask, CandidateSuite, ReviewResponse

GENERATOR_SYSTEM = f"""You are the test generator in AgentQA-Lite, a controlled software-testing study.
Write deterministic pytest unit tests from only the public specification and buggy source supplied by the controller.
Return 1 to {MAX_TESTS} independent tests. Each candidate's code must be valid Python, import the public function from `target`, define exactly the declared top-level test function, and contain one logical assertion (an explicit assert or pytest.raises). Do not use parametrization, Test* classes, dynamic tests, or extra collected tests. Use only Python's standard library and pytest. Do not use files, processes, environment variables, clocks, randomness, or networking. Do not reproduce Markdown fences. Do not claim access to a corrected implementation or hidden benchmark tests."""

SELF_REVIEW_SYSTEM = """You are the original generator acting as its own critic. Classify each initial candidate using only the public specification, buggy source, candidate code, and buggy execution result. Use bug_revealing when a failure is likely to expose a specification violation, invalid when the test itself is likely wrong or non-executable, and non_revealing when it is likely valid but does not expose the known fault. Give concrete repair guidance for every candidate. You have no access to a corrected implementation or hidden tests."""

ORACLE_SYSTEM = """You are an independent oracle-review role with a fresh context. You did not generate the candidate tests. Classify each candidate using only the public specification, buggy source, candidate code, and buggy execution result. Use bug_revealing when a failure is likely to expose a specification violation, invalid when the test itself is likely wrong or non-executable, and non_revealing when it is likely valid but does not expose the known fault. Give concrete repair guidance for every candidate. You have no access to a corrected implementation or hidden tests."""

REPAIR_SYSTEM = f"""You are the test generator repairing a candidate suite after review. Return 1 to {MAX_TESTS} deterministic, independent pytest tests. Each candidate's code must import the public function from `target`, define exactly the declared top-level test function, and contain one logical assertion. Do not use parametrization, Test* classes, dynamic tests, or extra collected tests. Use only the public specification, buggy source, initial suite, buggy execution evidence, and reviewer feedback supplied here. Do not use a corrected implementation, hidden tests, files, processes, environment variables, clocks, randomness, or networking. Do not output Markdown fences."""


def template_hash() -> str:
    joined = "\n---\n".join(
        [GENERATOR_SYSTEM, SELF_REVIEW_SYSTEM, ORACLE_SYSTEM, REPAIR_SYSTEM]
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def prompt_hash(instructions: str, user_input: str) -> str:
    return hashlib.sha256(
        f"{PROMPT_VERSION}\0{instructions}\0{user_input}".encode("utf-8")
    ).hexdigest()


def _task_context(
    task: BenchmarkTask,
    buggy_source: str,
    support_sources: dict[str, str] | None = None,
) -> str:
    support = ""
    if support_sources:
        rendered = "\n\n".join(
            f"Support module `{name}` (public helper, not an oracle):\n{source}"
            for name, source in sorted(support_sources.items())
        )
        support = f"\n\n{rendered}"
    return f"""Task ID: {task.task_id}
Public function: {task.function_name}

Public specification:
{task.specification}

Buggy module that will be installed as `target.py`:
{buggy_source}{support}"""


def initial_prompt(
    task: BenchmarkTask,
    buggy_source: str,
    support_sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    user = (
        _task_context(task, buggy_source, support_sources)
        + "\n\nGenerate the initial test suite now."
    )
    return GENERATOR_SYSTEM, user


def _suite_payload(suite: CandidateSuite) -> str:
    return json.dumps(suite.model_dump(mode="json"), indent=2, sort_keys=True)


def _buggy_evidence(evidence: Iterable[dict[str, Any]]) -> str:
    safe: list[dict[str, Any]] = []
    for item in evidence:
        safe.append(
            {
                "test_name": item.get("name") or item.get("test_name"),
                "outcome": item.get("outcome") or item.get("buggy_outcome"),
                "stdout": str(item.get("stdout", ""))[-400:],
                "stderr": str(item.get("stderr", ""))[-400:],
            }
        )
    return json.dumps(safe, indent=2, sort_keys=True)


def review_prompt(
    *,
    role: str,
    task: BenchmarkTask,
    buggy_source: str,
    suite: CandidateSuite,
    buggy_evidence: Iterable[dict[str, Any]],
    support_sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    if role not in {"self_critic", "oracle"}:
        raise ValueError(f"unknown reviewer role: {role}")
    instructions = SELF_REVIEW_SYSTEM if role == "self_critic" else ORACLE_SYSTEM
    user = f"""{_task_context(task, buggy_source, support_sources)}

Initial candidates:
{_suite_payload(suite)}

Buggy execution evidence (corrected outcomes are deliberately withheld):
{_buggy_evidence(buggy_evidence)}

Assess every initial candidate exactly once, then give suite-level guidance."""
    return instructions, user


def repair_prompt(
    *,
    reviewer_role: str,
    task: BenchmarkTask,
    buggy_source: str,
    initial_suite: CandidateSuite,
    buggy_evidence: Iterable[dict[str, Any]],
    review: ReviewResponse,
    support_sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    if reviewer_role not in {"self_critic", "oracle"}:
        raise ValueError(f"unknown reviewer role: {reviewer_role}")
    user = f"""{_task_context(task, buggy_source, support_sources)}

Initial candidates:
{_suite_payload(initial_suite)}

Buggy execution evidence (corrected outcomes are deliberately withheld):
{_buggy_evidence(buggy_evidence)}

Feedback source: {reviewer_role}
Reviewer output:
{json.dumps(review.model_dump(mode='json'), indent=2, sort_keys=True)}

Return a complete repaired suite. It may retain, revise, replace, or remove candidates, subject to the same maximum of {MAX_TESTS}."""
    return REPAIR_SYSTEM, user
