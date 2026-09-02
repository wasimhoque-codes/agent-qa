from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from agentqa_lite.experiment import (
    _dependency_lock_hash,
    _implementation_hash,
    _structured_output_schema_hash,
)
from agentqa_lite.prompts import template_hash

from agentqa_lite.analysis import (
    analyse_jsonl,
    analyse_records,
    build_paired_data,
    build_task_paired_data,
    classification_summary,
    condition_summary,
    load_jsonl,
    mcnemar_exact,
    normalise_records,
    overhead_summary,
    paired_bootstrap_ci,
    paired_statistics,
    paired_wilcoxon,
    rank_biserial_effect,
)


def _test(name: str, label: str, assertions: int = 1) -> dict[str, object]:
    outcomes = {
        "bug_revealing": ("failed", "passed"),
        "invalid": ("failed", "failed"),
        "non_revealing": ("passed", "passed"),
    }
    buggy, corrected = outcomes[label]
    return {
        "name": name,
        "buggy_outcome": buggy,
        "corrected_outcome": corrected,
        "objective_label": label,
        "duration_seconds": 0.01,
        "assertions": assertions,
    }


def _record(
    task: str,
    repetition: int,
    condition: str,
    labels: list[str],
    *,
    branch: float = 50.0,
    repair_success: bool | None = None,
    classification: list[dict[str, str]] | None = None,
    latency: float = 1.0,
    input_tokens: int = 100,
    output_tokens: int = 20,
    cost: float = 0.001,
    protocol_attempt: int = 1,
    api_call_ids: list[str] | None = None,
) -> dict[str, object]:
    metrics: dict[str, object] = {
        "branch_coverage": branch,
        "line_coverage": branch + 5,
        "api_call_count": 1 if condition == "single_pass" else 2,
    }
    if repair_success is not None:
        metrics["repair_success"] = repair_success
        metrics["repair_success_eligible"] = True
    condition_stages = {
        "single_pass": ["initial_generation"],
        "self_refine": ["self_critic_review", "self_critic_repair"],
        "agentqa_lite": ["oracle_review", "oracle_repair"],
    }
    if api_call_ids is None:
        api_call_ids = [
            f"call:{task}:{repetition}:attempt-{protocol_attempt}:{stage}"
            for stage in condition_stages.get(condition, [])
        ]
    prompt_hashes = [f"prompt-{call_id.rsplit(':', 1)[-1]}" for call_id in api_call_ids]
    return {
        "schema_version": "1",
        "run_id": "synthetic",
        "manifest_hash": "synthetic-manifest",
        "task_id": task,
        "repetition": repetition,
        "protocol_attempt": protocol_attempt,
        "condition": condition,
        "model": "gpt-5.4-mini-2026-03-17",
        "prompt_version": "1.0.0",
        "prompt_hash": "abc123",
        "reasoning_effort": "low",
        "prompt_template_hash": template_hash(),
        "prompt_hashes": prompt_hashes,
        "implementation_hash": _implementation_hash(),
        "dependency_lock_hash": _dependency_lock_hash(),
        "structured_output_schema_hash": _structured_output_schema_hash(),
        "api_call_ids": api_call_ids,
        "test_results": [
            _test(f"test_{task}_{repetition}_{index}", label, index + 1)
            for index, label in enumerate(labels)
        ],
        "metrics": metrics,
        "classification": classification or [],
        "usage": {
            "input_tokens": input_tokens,
            "cached_input_tokens": 0,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost_usd": cost,
        },
        "latency_seconds": latency,
    }


def test_normalise_and_condition_summary_derive_metrics_and_repair_success() -> None:
    records = [
        _record("alpha", 1, "single_pass", ["invalid", "non_revealing"]),
        _record("alpha", 1, "self_refine", ["bug_revealing"]),
        _record("alpha", 1, "agentqa_lite", ["non_revealing"]),
        {
            "task_id": "beta",
            "repetition": 1,
            "condition": "baseline",
            "tests_evaluated": 4,
            "invalid_tests": 1,
            "invalid_test_rate": 0.25,
            "bug_revealing": False,
            "branch_coverage": 40,
            "assertions_per_test": 1.0,
            "input_tokens": 80,
            "output_tokens": 10,
            "total_tokens": 90,
            "cost_usd": 0.002,
        },
    ]

    frame = normalise_records(records)
    alpha_baseline = frame.loc[
        (frame["task_id"] == "alpha") & (frame["condition"] == "single_pass")
    ].iloc[0]
    assert alpha_baseline["tests_evaluated"] == 2
    assert alpha_baseline["invalid_test_rate"] == pytest.approx(0.5)
    assert alpha_baseline["bug_revealing"] == 0
    assert alpha_baseline["assertions_per_test"] == pytest.approx(1.5)

    self_refine = frame.loc[frame["condition"] == "self_refine"].iloc[0]
    agentqa = frame.loc[frame["condition"] == "agentqa_lite"].iloc[0]
    assert self_refine["repair_success_eligible"] == 1
    assert self_refine["repair_success"] == 1
    assert agentqa["repair_success_eligible"] == 1
    assert agentqa["repair_success"] == 0

    summary = condition_summary(frame).set_index("condition")
    assert list(summary.index) == ["single_pass", "self_refine", "agentqa_lite"]
    assert summary.loc["single_pass", "invalid_test_rate"] == pytest.approx(2 / 6)
    assert summary.loc["single_pass", "tasks"] == 2
    assert summary.loc["self_refine", "repair_success_rate"] == 1
    assert summary.loc["agentqa_lite", "repair_success_rate"] == 0


def test_classification_metrics_are_role_separated_and_multiclass() -> None:
    actual = ["bug_revealing", "invalid", "non_revealing"]
    self_classification = [
        {
            "test_name": f"self_{index}",
            "predicted_label": label,
            "objective_label": label,
        }
        for index, label in enumerate(actual)
    ]
    oracle_predictions = ["non_revealing", "invalid", "non_revealing"]
    oracle_classification = [
        {
            "test_name": f"oracle_{index}",
            "predicted_label": predicted,
            "objective_label": label,
        }
        for index, (predicted, label) in enumerate(zip(oracle_predictions, actual))
    ]
    records = [
        _record(
            "alpha",
            1,
            "self_refine",
            actual,
            classification=self_classification,
        ),
        _record(
            "alpha",
            1,
            "agentqa_lite",
            actual,
            classification=oracle_classification,
        ),
    ]

    summary = classification_summary(records).set_index("role")
    assert list(summary.index) == ["self_critic", "oracle"]
    assert summary.loc["self_critic", "samples"] == 3
    assert summary.loc["self_critic", "accuracy"] == 1
    assert summary.loc["self_critic", "f1_macro"] == 1
    assert summary.loc["oracle", "accuracy"] == pytest.approx(2 / 3)
    assert summary.loc["oracle", "bug_revealing_recall"] == 0
    assert summary.loc["oracle", "non_revealing_precision"] == pytest.approx(0.5)
    assert summary.loc["oracle", "f1_macro"] == pytest.approx(5 / 9)


def test_macro_f1_keeps_all_three_prespecified_classes() -> None:
    record = _record(
        "alpha",
        1,
        "self_refine",
        ["non_revealing"],
        classification=[
            {
                "test_name": "one",
                "predicted_label": "non_revealing",
                "objective_label": "non_revealing",
            }
        ],
    )
    summary = classification_summary([record]).set_index("role")
    assert summary.loc["self_critic", "f1_macro"] == pytest.approx(1 / 3)
    frame = normalise_records([record])
    assert frame.iloc[0]["classification_f1"] == pytest.approx(1 / 3)


def test_missing_classifier_assessment_is_retained_as_an_error() -> None:
    record = _record(
        "alpha",
        1,
        "self_refine",
        ["bug_revealing"],
        classification=[
            {
                "test_name": "hard_case",
                "predicted_label": "missing",
                "objective_label": "bug_revealing",
            }
        ],
    )
    summary = classification_summary([record]).set_index("role")
    assert summary.loc["self_critic", "samples"] == 1
    assert summary.loc["self_critic", "accuracy"] == 0
    assert summary.loc["self_critic", "f1_macro"] == 0


def test_exact_mcnemar_wilcoxon_effect_and_bootstrap_edge_cases() -> None:
    mcnemar = mcnemar_exact([1, 1, 0, 0], [1, 0, 1, 1])
    assert mcnemar["n_pairs"] == 4
    assert mcnemar["self_refine_only"] == 1
    assert mcnemar["agentqa_lite_only"] == 2
    assert mcnemar["p_value"] == pytest.approx(1.0)

    equal = paired_wilcoxon([1, 2, 3], [1, 2, 3])
    assert equal["status"] == "all_equal"
    assert equal["p_value"] == 1
    assert equal["rank_biserial"] == 0
    assert rank_biserial_effect([1, 2], [2, 3]) == 1

    first = paired_bootstrap_ci([0, 2, 4], [1, 4, 7], seed=7, resamples=200)
    second = paired_bootstrap_ci([0, 2, 4], [1, 4, 7], seed=7, resamples=200)
    assert first == second
    assert paired_bootstrap_ci([1], [2]) == (1.0, 1.0)
    assert all(math.isnan(value) for value in paired_bootstrap_ci([], []))
    assert math.isnan(mcnemar_exact([], [])["p_value"])


def test_paired_statistics_aggregate_repetitions_to_program_unit() -> None:
    records: list[dict[str, object]] = []
    patterns = {
        "alpha": {
            "self_refine": ([0, 0, 1], [0.0, 0.0, 0.0]),
            "agentqa_lite": ([1, 1, 0], [0.3, 0.3, 0.3]),
        },
        "beta": {
            "self_refine": ([1, 1, 0], [0.5, 0.5, 0.5]),
            "agentqa_lite": ([0, 0, 1], [0.1, 0.1, 0.1]),
        },
    }
    for task, conditions in patterns.items():
        for condition, (bugs, invalid_rates) in conditions.items():
            for repetition, (bug, invalid_rate) in enumerate(
                zip(bugs, invalid_rates), start=1
            ):
                labels = ["bug_revealing" if bug else "non_revealing"]
                if invalid_rate:
                    labels.extend(["invalid", "non_revealing", "non_revealing"])
                record = _record(
                    task,
                    repetition,
                    condition,
                    labels,
                    branch=40 + repetition,
                    repair_success=bool(bug),
                )
                record["metrics"]["invalid_test_rate"] = invalid_rate  # type: ignore[index]
                record["test_results"] = []
                record["metrics"]["bug_revealing"] = bool(bug)  # type: ignore[index]
                record["metrics"]["assertions_per_test"] = 1.0  # type: ignore[index]
                records.append(record)

    repetition_pairs = build_paired_data(records)
    task_pairs = build_task_paired_data(records).set_index("task_id")
    assert len(repetition_pairs) == 6
    assert len(task_pairs) == 2
    assert task_pairs.loc["alpha", "self_refine_bug_revealing"] == 0
    assert task_pairs.loc["alpha", "agentqa_lite_bug_revealing"] == 1
    assert task_pairs.loc["beta", "self_refine_bug_revealing"] == 1
    assert task_pairs.loc["beta", "agentqa_lite_bug_revealing"] == 0
    assert task_pairs.loc["alpha", "delta_invalid_test_rate"] == pytest.approx(0.3)
    assert task_pairs.loc["beta", "delta_invalid_test_rate"] == pytest.approx(-0.4)

    results = paired_statistics(records, seed=19, bootstrap_resamples=200)
    assert results["analysis_unit"] == "task"
    assert results["paired_tasks"] == 2
    assert results["paired_task_repetitions"] == 6
    assert "bootstrap_ci_95" in results["mcnemar_exact"]["bug_revealing"]
    assert results["mcnemar_exact"]["bug_revealing"]["n_pairs"] == 2
    assert results["mcnemar_exact"]["bug_revealing"]["self_refine_only"] == 1
    assert results["mcnemar_exact"]["bug_revealing"]["agentqa_lite_only"] == 1
    invalid = results["wilcoxon_signed_rank"]["invalid_test_rate"]
    assert invalid["n_pairs"] == 2
    assert invalid["mean_difference"] == pytest.approx(-0.05)


def test_overhead_summary_joins_shared_baseline_to_each_iterative_branch() -> None:
    records = [
        _record(
            "alpha",
            1,
            "single_pass",
            ["non_revealing"],
            latency=2,
            input_tokens=100,
            output_tokens=10,
            cost=0.01,
        ),
        _record(
            "alpha",
            1,
            "self_refine",
            ["bug_revealing"],
            latency=3,
            input_tokens=200,
            output_tokens=20,
            cost=0.02,
        ),
        _record(
            "alpha",
            1,
            "agentqa_lite",
            ["bug_revealing"],
            latency=4,
            input_tokens=250,
            output_tokens=25,
            cost=0.025,
        ),
        _record(
            "beta",
            1,
            "single_pass",
            ["non_revealing"],
            latency=4,
            input_tokens=300,
            output_tokens=30,
            cost=0.03,
        ),
        _record(
            "beta",
            1,
            "self_refine",
            ["bug_revealing"],
            latency=5,
            input_tokens=400,
            output_tokens=40,
            cost=0.04,
        ),
        _record(
            "gamma",
            1,
            "agentqa_lite",
            ["bug_revealing"],
            latency=99,
            input_tokens=999,
            output_tokens=99,
            cost=0.99,
        ),
    ]

    overhead = overhead_summary(records).set_index(["condition", "metric"])
    assert len(overhead) == 12
    self_latency = overhead.loc[("self_refine", "latency_seconds")]
    assert self_latency["matched_task_repetitions"] == 2
    assert self_latency["mean_baseline"] == pytest.approx(3)
    assert self_latency["mean_incremental_feedback_overhead"] == pytest.approx(4)
    assert self_latency["mean_end_to_end"] == pytest.approx(7)

    self_input = overhead.loc[("self_refine", "input_tokens")]
    assert self_input["mean_baseline"] == pytest.approx(200)
    assert self_input["mean_incremental_feedback_overhead"] == pytest.approx(300)
    assert self_input["mean_end_to_end"] == pytest.approx(500)

    agent_latency = overhead.loc[("agentqa_lite", "latency_seconds")]
    assert agent_latency["matched_task_repetitions"] == 1
    assert agent_latency["mean_baseline"] == pytest.approx(2)
    assert agent_latency["mean_incremental_feedback_overhead"] == pytest.approx(4)
    assert agent_latency["mean_end_to_end"] == pytest.approx(6)

    for condition in ("self_refine", "agentqa_lite"):
        calls = overhead.loc[(condition, "api_call_count")]
        assert calls["mean_baseline"] == 1
        assert calls["mean_incremental_feedback_overhead"] == 2
        assert calls["mean_end_to_end"] == 3


def test_analyse_jsonl_writes_reproducible_offline_bundle(tmp_path: Path) -> None:
    records = [
        _record("alpha", 1, "single_pass", ["non_revealing"]),
        _record(
            "alpha", 1, "self_refine", ["bug_revealing"], repair_success=True
        ),
        _record(
            "alpha", 1, "agentqa_lite", ["bug_revealing"], repair_success=True
        ),
    ]
    source = tmp_path / "results.jsonl"
    source.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )

    first = analyse_jsonl(
        source, tmp_path / "first", seed=23, bootstrap_resamples=50
    )
    second = analyse_records(
        load_jsonl(source), tmp_path / "second", seed=23, bootstrap_resamples=50
    )
    expected_files = {
        "condition_summary.csv",
        "overhead_summary.csv",
        "classification_summary.csv",
        "paired_data.csv",
        "task_paired_data.csv",
        "paired_comparisons.csv",
        "statistics.json",
        "cost_report.json",
        "report.md",
        "condition_metrics.png",
        "cost_by_condition.png",
    }
    assert {path.name for path in (tmp_path / "first").iterdir()} == expected_files
    assert first["statistics"] == second["statistics"]
    pd.testing.assert_frame_equal(
        first["overhead_summary"], second["overhead_summary"]
    )
    assert (tmp_path / "first" / "condition_metrics.png").read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )
    cost = json.loads((tmp_path / "first" / "cost_report.json").read_text())
    assert cost["source"] == "runs_jsonl"
    assert cost["recorded_calls"] == 5
    assert cost["total_cost_usd"] == pytest.approx(0.003)
    assert cost["remaining_usd"] == pytest.approx(14.997)
    report = (tmp_path / "first" / "report.md").read_text()
    assert "calculated offline" in report
    assert "Paired programs" in report
    assert "RQ3: feedback overhead" in report
    assert "cost report counts each recorded call once" in report
    assert "statistical non-significance is not evidence of equivalence" in report


def test_call_ledger_includes_error_and_retry_usage_in_authoritative_cost(
    tmp_path: Path,
) -> None:
    runs = [
        _record(
            "alpha",
            1,
            "single_pass",
            ["non_revealing"],
            cost=0.001,
            protocol_attempt=2,
        ),
        _record(
            "alpha",
            1,
            "self_refine",
            ["bug_revealing"],
            repair_success=True,
            cost=0.002,
            protocol_attempt=2,
        ),
        _record(
            "alpha",
            1,
            "agentqa_lite",
            ["bug_revealing"],
            repair_success=True,
            cost=0.002,
            protocol_attempt=2,
        ),
    ]

    def call_event(
        event_id: str,
        *,
        stage: str,
        status: str = "succeeded",
        is_retry: bool = False,
        input_tokens: int = 100,
        output_tokens: int = 20,
        cost: float = 0.001,
        run_id: str = "synthetic",
        protocol_attempt: int = 1,
    ) -> dict[str, object]:
        return {
            "call_id": event_id,
            "run_id": run_id,
            "task_id": "alpha",
            "repetition": 1,
            "protocol_attempt": protocol_attempt,
            "stage": stage,
            "status": status,
            "model": "gpt-5.4-mini-2026-03-17",
            "reasoning_effort": "low",
            "prompt_version": "1.0.0",
            "prompt_template_hash": template_hash(),
            "prompt_hash": f"prompt-{stage}",
            "is_retry": is_retry,
            "usage": {
                "input_tokens": input_tokens,
                "cached_input_tokens": 0,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "cost_usd": cost,
            },
            "latency_seconds": 1.0,
        }

    calls = [
        call_event(
            "call:alpha:1:attempt-2:initial_generation",
            stage="initial_generation",
            protocol_attempt=2,
        ),
        call_event(
            "self-review-error",
            stage="self_critic_review",
            status="error",
            input_tokens=40,
            output_tokens=10,
            cost=0.0004,
            protocol_attempt=1,
        ),
        call_event(
            "call:alpha:1:attempt-2:self_critic_review",
            stage="self_critic_review",
            protocol_attempt=2,
        ),
        call_event(
            "call:alpha:1:attempt-2:self_critic_repair",
            stage="self_critic_repair",
            protocol_attempt=2,
        ),
        call_event(
            "call:alpha:1:attempt-2:oracle_review",
            stage="oracle_review",
            protocol_attempt=2,
        ),
        call_event(
            "call:alpha:1:attempt-2:oracle_repair",
            stage="oracle_repair",
            protocol_attempt=2,
        ),
    ]
    runs_path = tmp_path / "runs.jsonl"
    calls_path = tmp_path / "calls.jsonl"
    runs_path.write_text(
        "".join(json.dumps(record) + "\n" for record in runs), encoding="utf-8"
    )
    calls_path.write_text(
        "".join(json.dumps(record) + "\n" for record in calls), encoding="utf-8"
    )

    without_ledger = analyse_records(
        runs, tmp_path / "without-ledger", bootstrap_resamples=5
    )
    with_ledger = analyse_jsonl(
        runs_path,
        tmp_path / "with-ledger",
        calls_path=calls_path,
        bootstrap_resamples=5,
    )
    legacy_cost = without_ledger["cost_report"]
    ledger_cost = with_ledger["cost_report"]
    assert legacy_cost["source"] == "runs_jsonl"
    assert legacy_cost["recorded_calls"] == 5
    assert legacy_cost["total_cost_usd"] == pytest.approx(0.005)

    assert ledger_cost["source"] == "calls_jsonl"
    assert ledger_cost["recorded_calls"] == 6
    assert ledger_cost["call_status_counts"] == {"succeeded": 5, "error": 1}
    assert ledger_cost["retry_call_events"] == 0
    assert ledger_cost["abandoned_call_events"] == 1
    assert ledger_cost["protocol_restart_count"] == 1
    assert ledger_cost["total_cost_usd"] == pytest.approx(0.0054)
    assert ledger_cost["input_tokens"] == 540
    assert ledger_cost["output_tokens"] == 110
    assert ledger_cost["total_tokens"] == 650
    assert ledger_cost["total_call_latency_seconds"] == pytest.approx(6)
    ledger_overhead = with_ledger["overhead_summary"].set_index(
        ["condition", "metric"]
    )
    assert ledger_overhead.loc[
        ("self_refine", "api_call_count"),
        "mean_incremental_feedback_overhead",
    ] == 2
    assert ledger_overhead.loc[
        ("agentqa_lite", "api_call_count"),
        "mean_incremental_feedback_overhead",
    ] == 2
    assert with_ledger["condition_summary"]["suite_records"].sum() == 3
    assert ledger_cost["cost_by_condition_usd"] == {
        "single_pass": pytest.approx(0.001),
        "self_refine": pytest.approx(0.002),
        "agentqa_lite": pytest.approx(0.002),
    }
    written = json.loads(
        (tmp_path / "with-ledger" / "cost_report.json").read_text()
    )
    assert written["source"] == "calls_jsonl"
    assert written["total_cost_usd"] == pytest.approx(0.0054)
    report = (tmp_path / "with-ledger" / "report.md").read_text()
    assert "Recorded cost from **calls_jsonl**" in report


def test_analysis_refuses_to_mix_distinct_frozen_runs(tmp_path: Path) -> None:
    first = _record("alpha", 1, "single_pass", ["non_revealing"])
    second = _record("alpha", 1, "single_pass", ["non_revealing"])
    first["run_id"] = "run-a"
    second["run_id"] = "run-b"

    with pytest.raises(ValueError, match="multiple run_id"):
        analyse_records([first, second], tmp_path / "mixed", bootstrap_resamples=5)

    selected = analyse_records(
        [first, second],
        tmp_path / "selected",
        run_id="run-a",
        bootstrap_resamples=5,
    )
    assert selected["cost_report"]["run_id"] == "run-a"
    assert len(selected["normalised_records"]) == 1


def test_confirmatory_analysis_requires_three_complete_repetitions(tmp_path: Path) -> None:
    incomplete = [
        _record("alpha", 1, condition, ["non_revealing"])
        for condition in ("single_pass", "self_refine", "agentqa_lite")
    ]
    with pytest.raises(ValueError, match="exactly three repetitions"):
        analyse_records(
            incomplete,
            tmp_path / "incomplete",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )


def test_confirmatory_analysis_rejects_missing_manifest_tasks(tmp_path: Path) -> None:
    complete_present = [
        _record("alpha", repetition, condition, ["non_revealing"])
        for repetition in (1, 2, 3)
        for condition in ("single_pass", "self_refine", "agentqa_lite")
    ]
    with pytest.raises(ValueError, match="missing tasks"):
        analyse_records(
            complete_present,
            tmp_path / "missing-task",
            require_complete_replicates=True,
            expected_task_ids=["alpha", "beta"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )


def test_confirmatory_analysis_rejects_duplicate_rows_and_mixed_attempts(
    tmp_path: Path,
) -> None:
    complete = [
        _record("alpha", repetition, condition, ["non_revealing"])
        for repetition in (1, 2, 3)
        for condition in ("single_pass", "self_refine", "agentqa_lite")
    ]
    with pytest.raises(ValueError, match="exactly one record per"):
        analyse_records(
            complete + [dict(complete[0])],
            tmp_path / "duplicate-suite-row",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )


def test_confirmatory_analysis_requires_call_ledger_and_complete_provenance(
    tmp_path: Path,
) -> None:
    complete = [
        _record("alpha", repetition, condition, ["non_revealing"])
        for repetition in (1, 2, 3)
        for condition in ("single_pass", "self_refine", "agentqa_lite")
    ]
    with pytest.raises(ValueError, match="requires calls.jsonl"):
        analyse_records(
            complete,
            tmp_path / "missing-ledger",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )

    blank_manifest = [dict(record) for record in complete]
    blank_manifest[0]["manifest_hash"] = ""
    with pytest.raises(ValueError, match="manifest hash"):
        analyse_records(
            blank_manifest,
            tmp_path / "blank-manifest",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )

    blank_run = [dict(record) for record in complete]
    blank_run[0]["run_id"] = ""
    with pytest.raises(ValueError, match="non-empty run_id"):
        analyse_records(
            blank_run,
            tmp_path / "blank-run",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )

    mixed_attempts = [dict(record) for record in complete]
    mixed_attempts[1]["protocol_attempt"] = 2
    with pytest.raises(ValueError, match="share one protocol_attempt"):
        analyse_records(
            mixed_attempts,
            tmp_path / "mixed-attempts",
            require_complete_replicates=True,
            expected_task_ids=["alpha"],
            expected_manifest_hash="synthetic-manifest",
            bootstrap_resamples=5,
        )


def _complete_ledger_fixture(
    *,
    run_id: str = "synthetic",
    protocol_attempt: int = 1,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    suites = [
        _record(
            "alpha",
            1,
            condition,
            ["non_revealing"],
            protocol_attempt=protocol_attempt,
        )
        for condition in ("single_pass", "self_refine", "agentqa_lite")
    ]
    for suite in suites:
        suite["run_id"] = run_id
    stages = (
        "initial_generation",
        "self_critic_review",
        "self_critic_repair",
        "oracle_review",
        "oracle_repair",
    )
    events = [
        {
            "call_id": f"call:alpha:1:attempt-{protocol_attempt}:{stage}",
            "run_id": run_id,
            "task_id": "alpha",
            "repetition": 1,
            "protocol_attempt": protocol_attempt,
            "stage": stage,
            "status": "succeeded",
            "model": "gpt-5.4-mini-2026-03-17",
            "reasoning_effort": "low",
            "prompt_version": "1.0.0",
            "prompt_template_hash": template_hash(),
            "prompt_hash": f"prompt-{stage}",
            "is_retry": False,
            "usage": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "output_tokens": 2,
                "total_tokens": 12,
                "cost_usd": 0.1,
            },
            "latency_seconds": 0.25,
        }
        for stage in stages
    ]
    return suites, events


def test_call_ledger_rejects_missing_duplicate_and_wrong_stage_events(
    tmp_path: Path,
) -> None:
    suites, valid_events = _complete_ledger_fixture()

    with pytest.raises(ValueError, match="must exist exactly once"):
        analyse_records(
            suites,
            tmp_path / "missing-call",
            call_records=valid_events[:-1],
            bootstrap_resamples=5,
        )

    wrong_model = [dict(event) for event in valid_events]
    wrong_model[0]["model"] = "wrong-model"
    with pytest.raises(ValueError, match="wrong model"):
        analyse_records(
            suites,
            tmp_path / "wrong-model",
            call_records=wrong_model,
            bootstrap_resamples=5,
        )

    duplicate_events = valid_events + [dict(valid_events[0])]
    with pytest.raises(ValueError, match="must exist exactly once"):
        analyse_records(
            suites,
            tmp_path / "duplicate-call",
            call_records=duplicate_events,
            bootstrap_resamples=5,
        )

    wrong_stage_events = [dict(event) for event in valid_events]
    wrong_stage_events[0]["stage"] = "oracle_review"
    with pytest.raises(ValueError, match="reference wrong stages"):
        analyse_records(
            suites,
            tmp_path / "wrong-stage",
            call_records=wrong_stage_events,
            bootstrap_resamples=5,
        )

    final_attempt_error = {
        **valid_events[1],
        "call_id": "stray-final-attempt-error",
        "status": "error",
    }
    with pytest.raises(ValueError, match="exactly five succeeded events"):
        analyse_records(
            suites,
            tmp_path / "extra-final-error",
            call_records=[*valid_events, final_attempt_error],
            bootstrap_resamples=5,
        )


def test_cost_report_separates_selected_global_and_abandoned_attempts(
    tmp_path: Path,
) -> None:
    suites, final_events = _complete_ledger_fixture(
        run_id="selected-run", protocol_attempt=2
    )
    abandoned = {
        "call_id": "abandoned-attempt-one",
        "run_id": "selected-run",
        "task_id": "alpha",
        "repetition": 1,
        "protocol_attempt": 1,
        "stage": "initial_generation",
        "status": "error",
        "is_retry": False,
        "usage": {
            "input_tokens": 20,
            "cached_input_tokens": 0,
            "output_tokens": 4,
            "total_tokens": 24,
            "cost_usd": 0.5,
        },
        "latency_seconds": 0.5,
    }
    other_run = {
        "call_id": "another-project-run",
        "run_id": "other-run",
        "task_id": "beta",
        "repetition": 1,
        "protocol_attempt": 1,
        "stage": "initial_generation",
        "status": "error",
        "is_retry": False,
        "usage": {
            "input_tokens": 30,
            "cached_input_tokens": 0,
            "output_tokens": 6,
            "total_tokens": 36,
            "cost_usd": 0.7,
        },
        "latency_seconds": 0.75,
    }

    result = analyse_records(
        suites,
        tmp_path / "audited-cost",
        call_records=[abandoned, *final_events, other_run],
        run_id="selected-run",
        bootstrap_resamples=5,
    )
    cost = result["cost_report"]
    assert cost["total_cost_usd"] == pytest.approx(1.7)
    assert cost["selected_run_cost_usd"] == pytest.approx(1.0)
    assert cost["project_ledger_cost_usd"] == pytest.approx(1.7)
    assert cost["global_ledger_cost_usd"] == pytest.approx(1.7)
    assert cost["recorded_calls"] == 6
    assert cost["project_ledger_call_events"] == 7
    assert cost["abandoned_call_events"] == 1
    assert cost["protocol_restart_count"] == 1
    assert cost["call_status_counts"] == {"error": 1, "succeeded": 5}
    assert cost["remaining_usd"] == pytest.approx(13.3)


def test_empty_analysis_and_jsonl_errors_are_handled(tmp_path: Path) -> None:
    output = analyse_records([], tmp_path / "empty", bootstrap_resamples=5)
    assert output["statistics"]["paired_tasks"] == 0
    assert output["condition_summary"]["suite_records"].sum() == 0
    assert output["classification_summary"]["samples"].sum() == 0
    assert len(output["overhead_summary"]) == 12
    assert output["overhead_summary"]["matched_task_repetitions"].sum() == 0
    assert (tmp_path / "empty" / "condition_metrics.png").exists()

    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"ok": true}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl(broken)
    assert load_jsonl(broken, strict=False) == [{"ok": True}]


def test_dataframe_input_is_not_mutated() -> None:
    frame = normalise_records(
        [_record("alpha", 1, "single_pass", ["bug_revealing"])]
    )
    before = frame.copy(deep=True)
    condition_summary(frame)
    pd.testing.assert_frame_equal(frame, before)
