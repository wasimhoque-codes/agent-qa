from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol

from .models import CandidateSuite, ObjectiveLabel, count_assertions


class Executor(Protocol):
    def execute(
        self,
        module_source: str,
        test_source: str,
        *,
        variant: str,
        collect_coverage: bool = False,
        module_name: str = "target",
        support_sources: Mapping[str, str] | None = None,
    ) -> list[Any]: ...


@dataclass(frozen=True)
class EvaluatedTest:
    name: str
    code: str
    buggy_outcome: str
    corrected_outcome: str
    objective_label: str
    buggy_stdout: str
    buggy_stderr: str
    corrected_stdout: str
    corrected_stderr: str
    duration_seconds: float
    assertions: int


@dataclass(frozen=True)
class SuiteEvaluation:
    test_results: list[EvaluatedTest]
    invalid_test_rate: float
    bug_revealing: bool
    branch_coverage: float | None
    line_coverage: float | None
    assertions_per_test: float
    execution_seconds: float


def objective_label(corrected_outcome: str, buggy_outcome: str) -> ObjectiveLabel:
    if corrected_outcome != "passed":
        return ObjectiveLabel.INVALID
    if buggy_outcome == "passed":
        return ObjectiveLabel.NON_REVEALING
    return ObjectiveLabel.BUG_REVEALING


def _field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _one_result(results: list[Any], expected_name: str) -> Any:
    if not results:
        raise RuntimeError(f"executor returned no result for {expected_name}")
    for result in results:
        actual = _field(result, "test_name", _field(result, "name", ""))
        if actual == expected_name:
            return result
    if len(results) == 1:
        return results[0]
    raise RuntimeError(f"executor did not return result for {expected_name}")


def _outcome(result: Any) -> str:
    value = _field(result, "outcome", "invalid")
    return str(getattr(value, "value", value)).lower()


def _coverage_union_rates(results: list[Any]) -> tuple[float | None, float | None]:

    if not results:
        return None, None
    coverage_objects = [_field(result, "coverage", None) for result in results]
    if all(coverage is not None for coverage in coverage_objects):
        line_totals = {
            int(_field(coverage, "total_lines")) for coverage in coverage_objects
        }
        branch_totals = {
            int(_field(coverage, "total_branches")) for coverage in coverage_objects
        }
        if len(line_totals) != 1 or len(branch_totals) != 1:
            raise RuntimeError("isolated coverage reports disagree on target totals")
        missing_lines = {
            int(line)
            for line in _field(coverage_objects[0], "missing_lines", ())
        }
        missing_branches = {
            tuple(int(value) for value in branch)
            for branch in _field(coverage_objects[0], "missing_branches", ())
        }
        for coverage in coverage_objects[1:]:
            missing_lines.intersection_update(
                int(line) for line in _field(coverage, "missing_lines", ())
            )
            missing_branches.intersection_update(
                tuple(int(value) for value in branch)
                for branch in _field(coverage, "missing_branches", ())
            )
        total_lines = line_totals.pop()
        total_branches = branch_totals.pop()
        line_rate = (
            (total_lines - len(missing_lines)) / total_lines
            if total_lines
            else 1.0
        )
        branch_rate = (
            (total_branches - len(missing_branches)) / total_branches
            if total_branches
            else 1.0
        )
        return line_rate, branch_rate


    line_values = [
        float(value)
        for result in results
        if (value := _field(result, "line_coverage", None)) is not None
    ]
    branch_values = [
        float(value)
        for result in results
        if (value := _field(result, "branch_coverage", None)) is not None
    ]
    return (
        max(line_values) if line_values else None,
        max(branch_values) if branch_values else None,
    )


def _candidate_validation_error(name: str, source: str) -> str | None:

    if "```" in source:
        return "candidate contains Markdown fences"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        location = f"line {exc.lineno}" if exc.lineno else "unknown line"
        return f"candidate is not valid Python ({location}): {exc.msg}"
    tests = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]
    if len(tests) != 1:
        return "candidate must define exactly one top-level pytest test function"
    if tests[0] != name:
        return f"declared name {name!r} does not match test function {tests[0]!r}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            if any(
                isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name.startswith("test_")
                for child in node.body
            ):
                return "candidate must not define additional Test* class tests"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                decorator_name = ""
                if isinstance(decorator, ast.Call):
                    decorator = decorator.func
                if isinstance(decorator, ast.Attribute):
                    parts: list[str] = []
                    current: ast.expr = decorator
                    while isinstance(current, ast.Attribute):
                        parts.append(current.attr)
                        current = current.value
                    if isinstance(current, ast.Name):
                        parts.append(current.id)
                    decorator_name = ".".join(reversed(parts))
                elif isinstance(decorator, ast.Name):
                    decorator_name = decorator.id
                if decorator_name.endswith("parametrize"):
                    return "candidate must not parametrize one test into multiple cases"
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id.startswith("test_")
                for target in targets
            ):
                return "candidate must not create dynamic test objects"
    return None


def evaluate_suite(
    executor: Executor,
    *,
    buggy_source: str,
    corrected_source: str,
    suite: CandidateSuite,
    support_sources: Mapping[str, str] | None = None,
) -> SuiteEvaluation:
    evaluated: list[EvaluatedTest] = []
    total_duration = 0.0
    for candidate in suite.tests:
        validation_error = _candidate_validation_error(candidate.name, candidate.code)
        if validation_error is not None:
            evaluated.append(
                EvaluatedTest(
                    name=candidate.name,
                    code=candidate.code,
                    buggy_outcome="invalid",
                    corrected_outcome="invalid",
                    objective_label=ObjectiveLabel.INVALID.value,
                    buggy_stdout="",
                    buggy_stderr=validation_error,
                    corrected_stdout="",
                    corrected_stderr=validation_error,
                    duration_seconds=0.0,
                    assertions=0,
                )
            )
            continue
        buggy = _one_result(
            executor.execute(
                buggy_source,
                candidate.code,
                variant="buggy",
                module_name="target",
                support_sources=support_sources,
            ),
            candidate.name,
        )
        corrected = _one_result(
            executor.execute(
                corrected_source,
                candidate.code,
                variant="corrected",
                module_name="target",
                support_sources=support_sources,
            ),
            candidate.name,
        )
        buggy_outcome = _outcome(buggy)
        corrected_outcome = _outcome(corrected)
        duration = float(_field(buggy, "duration_seconds", 0.0) or 0.0) + float(
            _field(corrected, "duration_seconds", 0.0) or 0.0
        )
        total_duration += duration
        evaluated.append(
            EvaluatedTest(
                name=candidate.name,
                code=candidate.code,
                buggy_outcome=buggy_outcome,
                corrected_outcome=corrected_outcome,
                objective_label=objective_label(
                    corrected_outcome, buggy_outcome
                ).value,
                buggy_stdout=str(_field(buggy, "stdout", "") or "")[-8_000:],
                buggy_stderr=str(_field(buggy, "stderr", "") or "")[-8_000:],
                corrected_stdout=str(_field(corrected, "stdout", "") or "")[-8_000:],
                corrected_stderr=str(_field(corrected, "stderr", "") or "")[-8_000:],
                duration_seconds=duration,
                assertions=count_assertions(candidate.code),
            )
        )

    valid_names = {
        item.name for item in evaluated if item.corrected_outcome == "passed"
    }
    line_coverage: float | None = 0.0
    branch_coverage: float | None = 0.0
    if valid_names:
        coverage_results: list[Any] = []
        for candidate in suite.tests:
            if candidate.name not in valid_names:
                continue
            isolated = executor.execute(
                corrected_source,
                candidate.code,
                variant="corrected",
                collect_coverage=True,
                module_name="target",
                support_sources=support_sources,
            )
            coverage_results.append(_one_result(isolated, candidate.name))
        line_coverage, branch_coverage = _coverage_union_rates(coverage_results)
        total_duration += sum(
            float(_field(result, "duration_seconds", 0.0) or 0.0)
            for result in coverage_results
        )

    invalid_count = sum(
        item.objective_label == ObjectiveLabel.INVALID.value for item in evaluated
    )
    assertions = [item.assertions for item in evaluated]
    return SuiteEvaluation(
        test_results=evaluated,
        invalid_test_rate=invalid_count / len(evaluated),
        bug_revealing=any(
            item.objective_label == ObjectiveLabel.BUG_REVEALING.value
            for item in evaluated
        ),
        branch_coverage=branch_coverage,
        line_coverage=line_coverage,
        assertions_per_test=sum(assertions) / len(assertions),
        execution_seconds=total_duration,
    )


def evaluation_dict(evaluation: SuiteEvaluation) -> dict[str, Any]:
    return {
        "test_results": [asdict(item) for item in evaluation.test_results],
        "metrics": {
            "invalid_test_rate": evaluation.invalid_test_rate,
            "bug_revealing": evaluation.bug_revealing,
            "branch_coverage": evaluation.branch_coverage,
            "line_coverage": evaluation.line_coverage,
            "assertions_per_test": evaluation.assertions_per_test,
            "execution_seconds": evaluation.execution_seconds,
        },
    }
