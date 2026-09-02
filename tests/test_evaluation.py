from dataclasses import dataclass

from agentqa_lite.evaluation import evaluate_suite, objective_label
from agentqa_lite.models import CandidateSuite, ObjectiveLabel


@dataclass
class Result:
    test_name: str
    outcome: str
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.01
    line_coverage: float | None = None
    branch_coverage: float | None = None


class FakeExecutor:
    def execute(
        self,
        module_source,
        test_source,
        *,
        variant,
        collect_coverage=False,
        module_name="target",
        support_sources=None,
    ):
        names = [line.split("(")[0].split()[1] for line in test_source.splitlines() if line.startswith("def test_")]
        if collect_coverage:
            return [Result(name, "passed", line_coverage=80.0, branch_coverage=75.0) for name in names]
        results = []
        for name in names:
            if name == "test_invalid" and variant == "corrected":
                outcome = "failed"
            elif name == "test_bug" and variant == "buggy":
                outcome = "failed"
            else:
                outcome = "passed"
            results.append(Result(name, outcome))
        return results


def test_objective_label_truth_table() -> None:
    assert objective_label("passed", "failed") == ObjectiveLabel.BUG_REVEALING
    assert objective_label("passed", "passed") == ObjectiveLabel.NON_REVEALING
    assert objective_label("failed", "failed") == ObjectiveLabel.INVALID


def test_suite_metrics_use_corrected_passing_tests_for_coverage() -> None:
    suite = CandidateSuite.model_validate(
        {
            "tests": [
                {"name": "test_bug", "code": "def test_bug():\n    assert True\n"},
                {"name": "test_plain", "code": "def test_plain():\n    assert True\n"},
                {"name": "test_invalid", "code": "def test_invalid():\n    assert True\n"},
            ]
        }
    )
    result = evaluate_suite(
        FakeExecutor(),
        buggy_source="",
        corrected_source="",
        suite=suite,
    )
    assert result.invalid_test_rate == 1 / 3
    assert result.bug_revealing is True
    assert result.branch_coverage == 75.0
    assert [item.objective_label for item in result.test_results] == [
        "bug_revealing",
        "non_revealing",
        "invalid",
    ]


def test_malformed_candidates_are_counted_invalid_without_executor_retry() -> None:
    suite = CandidateSuite.model_validate(
        {
            "tests": [
                {"name": "test_syntax", "code": "def test_syntax(:\n"},
                {
                    "name": "test_declared",
                    "code": "def test_different():\n    assert True\n",
                },
            ]
        }
    )
    result = evaluate_suite(
        FakeExecutor(), buggy_source="", corrected_source="", suite=suite
    )
    assert result.invalid_test_rate == 1.0
    assert [item.objective_label for item in result.test_results] == [
        "invalid",
        "invalid",
    ]
    assert "not valid Python" in result.test_results[0].corrected_stderr
    assert "does not match" in result.test_results[1].corrected_stderr
    assert result.line_coverage == 0.0
    assert result.branch_coverage == 0.0


def test_extra_class_and_parameterized_cases_are_counted_invalid() -> None:
    suite = CandidateSuite.model_validate(
        {
            "tests": [
                {
                    "name": "test_one",
                    "code": (
                        "def test_one():\n    assert True\n\n"
                        "class TestExtra:\n"
                        "    def test_hidden(self):\n        assert True\n"
                    ),
                },
                {
                    "name": "test_param",
                    "code": (
                        "import pytest\n\n"
                        "@pytest.mark.parametrize('value', [1, 2])\n"
                        "def test_param(value):\n    assert value > 0\n"
                    ),
                },
            ]
        }
    )
    result = evaluate_suite(
        FakeExecutor(), buggy_source="", corrected_source="", suite=suite
    )
    assert result.invalid_test_rate == 1.0
    assert "additional Test*" in result.test_results[0].corrected_stderr
    assert "parametrize" in result.test_results[1].corrected_stderr
