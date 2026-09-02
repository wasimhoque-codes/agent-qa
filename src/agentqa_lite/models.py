from __future__ import annotations

import ast
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import MAX_TESTS, SCHEMA_VERSION


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ObjectiveLabel(str, Enum):
    BUG_REVEALING = "bug_revealing"
    INVALID = "invalid"
    NON_REVEALING = "non_revealing"


class TestCandidate(StrictModel):

    name: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00\r\n]+$")
    code: str = Field(min_length=1, max_length=12_000)


class CandidateSuite(StrictModel):
    tests: list[TestCandidate] = Field(min_length=1, max_length=MAX_TESTS)
    notes: str = Field(default="", max_length=2_000)

    @model_validator(mode="after")
    def unique_names(self) -> "CandidateSuite":
        names = [test.name for test in self.tests]
        if len(names) != len(set(names)):
            raise ValueError("test names must be unique")
        return self


class TestAssessment(StrictModel):
    test_name: str = Field(min_length=1, max_length=128, pattern=r"^[^\x00\r\n]+$")
    predicted_label: ObjectiveLabel
    feedback: str = Field(min_length=1, max_length=2_000)


class ReviewResponse(StrictModel):
    assessments: list[TestAssessment] = Field(default_factory=list, max_length=MAX_TESTS)
    suite_feedback: str = Field(min_length=1, max_length=3_000)

    @model_validator(mode="after")
    def unique_assessments(self) -> "ReviewResponse":
        names = [item.test_name for item in self.assessments]
        if len(names) != len(set(names)):
            raise ValueError("each test may be assessed only once")
        return self


class ValidationEvidence(StrictModel):
    buggy_outcome: str
    corrected_outcome: str
    difference_demonstrated: bool
    duration_seconds: float = Field(ge=0)


class BenchmarkTask(StrictModel):
    task_id: str
    function_name: str
    buggy_path: str
    corrected_path: str
    benchmark_test_path: str
    support_paths: list[str] = Field(default_factory=list)
    specification: str
    buggy_sha256: str
    corrected_sha256: str
    test_sha256: str
    support_sha256: dict[str, str] = Field(default_factory=dict)
    validation: ValidationEvidence


class Exclusion(StrictModel):
    task_id: str
    reasons: list[str]


class TaskManifest(StrictModel):
    schema_version: str = SCHEMA_VERSION
    benchmark_name: str = "QuixBugs"
    repository_url: str = "https://github.com/jkoppel/QuixBugs"
    benchmark_commit: str
    benchmark_root_hint: str
    prepared_at: str
    python_version: str
    preparation_command: str
    preparation_timeout_seconds: float = Field(default=12.0, gt=0)
    benchmark_tests_validated: bool = True
    eligibility_rules_version: str = "1.0.0"
    dependency_lock_hash: str
    eligibility_implementation_hash: str
    tasks: list[BenchmarkTask]
    exclusions: list[Exclusion]
    manifest_hash: str = ""


class TokenUsage(StrictModel):
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class ModelCallResult(StrictModel):
    call_id: str
    stage: str
    parsed: dict[str, Any]
    usage: TokenUsage
    latency_seconds: float = Field(ge=0)
    reused: bool = False


def extract_test_names(source: str) -> list[str]:

    tree = ast.parse(source)
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]


def count_assertions(source: str) -> int:

    tree = ast.parse(source)
    explicit = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
    raises = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "raises":
            raises += 1
        elif isinstance(func, ast.Name) and func.id == "raises":
            raises += 1
    return explicit + raises


def path_string(path: str | Path) -> str:
    return Path(path).as_posix()
