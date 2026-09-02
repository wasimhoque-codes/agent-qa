import pytest
from pydantic import ValidationError

from agentqa_lite.models import (
    CandidateSuite,
    ReviewResponse,
    TestCandidate as Candidate,
    count_assertions,
)


def test_candidate_suite_validates_one_named_test() -> None:
    suite = CandidateSuite(
        tests=[
            Candidate(
                name="test_example",
                code="from target import example\n\ndef test_example():\n    assert example(1) == 2\n",
            )
        ]
    )
    assert suite.tests[0].name == "test_example"


def test_candidate_preserves_malformed_code_for_objective_evaluation() -> None:
    candidate = Candidate(name="not_a_pytest_name", code="def broken(:\n")
    assert candidate.code == "def broken(:\n"


def test_suite_rejects_duplicate_names() -> None:
    candidate = {
        "name": "test_same",
        "code": "def test_same():\n    assert True\n",
    }
    with pytest.raises(ValidationError, match="unique"):
        CandidateSuite(tests=[candidate, candidate])


def test_assertion_counter_includes_pytest_raises() -> None:
    source = """import pytest
def test_error():
    assert 1 == 1
    with pytest.raises(ValueError):
        raise ValueError()
"""
    assert count_assertions(source) == 2


def test_empty_review_assessments_are_retained_as_classifier_omissions() -> None:
    review = ReviewResponse(assessments=[], suite_feedback="No candidate assessment supplied.")
    assert review.assessments == []
