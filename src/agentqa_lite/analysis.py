from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import MODEL, PROMPT_VERSION, REASONING_EFFORT
from .experiment import (
    _dependency_lock_hash,
    _implementation_hash,
    _structured_output_schema_hash,
)
from .prompts import template_hash


CONDITIONS = ("single_pass", "self_refine", "agentqa_lite")
CLASSIFIER_ROLES = ("self_critic", "oracle")
OBJECTIVE_LABELS = ("bug_revealing", "invalid", "non_revealing")

_SUMMARY_COLUMNS = (
    "condition",
    "suite_records",
    "tasks",
    "task_repetitions",
    "tests_evaluated",
    "invalid_tests",
    "invalid_test_rate",
    "bug_revealing_rate",
    "repair_success_rate",
    "mean_branch_coverage",
    "mean_assertions_per_test",
    "mean_latency_seconds",
    "total_latency_seconds",
    "mean_input_tokens",
    "total_input_tokens",
    "mean_output_tokens",
    "total_output_tokens",
    "mean_total_tokens",
    "total_tokens",
    "mean_cost_usd",
    "total_cost_usd",
)

_NUMERIC_PAIR_METRICS = (
    "invalid_test_rate",
    "repair_success_rate",
    "branch_coverage",
    "classification_f1",
    "assertions_per_test",
    "latency_seconds",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
)

_OVERHEAD_METRICS = (
    "latency_seconds",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
    "api_call_count",
)

_PROTOCOL_STAGES = (
    "initial_generation",
    "self_critic_review",
    "self_critic_repair",
    "oracle_review",
    "oracle_repair",
)

_CONDITION_STAGES = {
    "single_pass": ("initial_generation",),
    "self_refine": ("self_critic_review", "self_critic_repair"),
    "agentqa_lite": ("oracle_review", "oracle_repair"),
}


def load_jsonl(path: str | Path, *, strict: bool = True) -> list[dict[str, Any]]:

    source = Path(path)
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(
                        f"Invalid JSON in {source} at line {line_number}: {exc.msg}"
                    ) from exc
                continue
            if not isinstance(value, dict):
                if strict:
                    raise ValueError(
                        f"Expected a JSON object in {source} at line {line_number}"
                    )
                continue
            records.append(value)
    return records


def _records(data: Any) -> list[dict[str, Any]]:
    if data is None:
        return []
    if isinstance(data, pd.DataFrame):
        return [dict(row) for row in data.to_dict(orient="records")]
    if isinstance(data, Mapping):
        return [dict(data)]
    if isinstance(data, (str, bytes, Path)):
        raise TypeError("Pass parsed records or a DataFrame; use load_jsonl() for a path")
    if isinstance(data, Iterable):
        result = []
        for value in data:
            if not isinstance(value, Mapping):
                raise TypeError("Every analysis record must be a mapping")
            result.append(dict(value))
        return result
    raise TypeError("Records must be a mapping, iterable of mappings, or DataFrame")


def _nested(record: Mapping[str, Any], path: str) -> Any:
    if path in record:
        return record[path]
    value: Any = record
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _first(record: Mapping[str, Any], *paths: str) -> Any:
    for path in paths:
        value = _nested(record, path)
        if value is not None:
            return value
    return None


def _float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _int(value: Any, default: int = 0) -> int:
    number = _float(value)
    return int(number) if not math.isnan(number) else default


def _bool(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"true", "yes", "y", "1", "passed", "pass", "success"}:
            return 1.0
        if normalised in {"false", "no", "n", "0", "failed", "fail", "failure"}:
            return 0.0
        return math.nan
    if isinstance(value, (int, float, np.number)):
        number = _float(value)
        if not math.isnan(number):
            return float(bool(number))
    return math.nan


def _normalise_condition(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    aliases = {
        "baseline": "single_pass",
        "single": "single_pass",
        "singlepass": "single_pass",
        "initial": "single_pass",
        "self": "self_refine",
        "self_critique": "self_refine",
        "self_critic": "self_refine",
        "self_refinement": "self_refine",
        "agentqa": "agentqa_lite",
        "oracle": "agentqa_lite",
        "oracle_guided": "agentqa_lite",
    }
    return aliases.get(text, text)


def _normalise_label(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    aliases = {
        "bug": "bug_revealing",
        "bugrevealing": "bug_revealing",
        "revealing": "bug_revealing",
        "fault_revealing": "bug_revealing",
        "valid_bug_revealing": "bug_revealing",
        "error": "invalid",
        "non_executable": "invalid",
        "unexecutable": "invalid",
        "not_revealing": "non_revealing",
        "nonrevealing": "non_revealing",
        "valid": "non_revealing",
        "passes_both": "non_revealing",
    }
    return aliases.get(text, text or None)


def _normalise_prediction(value: Any) -> str | None:
    if value is None:
        return None
    label = _normalise_label(value)
    return label if label in OBJECTIVE_LABELS else "missing"


def _normalise_role(value: Any, condition: str) -> str | None:
    if value is not None:
        text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
        if text in {"self", "critic", "generator", "self_critique", "self_refine"}:
            return "self_critic"
        if text in {"oracle_agent", "agentqa", "agentqa_lite"}:
            return "oracle"
        if text:
            return text
    if condition == "self_refine":
        return "self_critic"
    if condition == "agentqa_lite":
        return "oracle"
    return None


def _passed(outcome: Any) -> bool | None:
    if isinstance(outcome, Mapping):
        outcome = _first(outcome, "status", "outcome", "result", "passed")
    if isinstance(outcome, bool):
        return outcome
    if isinstance(outcome, (int, float)) and not isinstance(outcome, bool):
        return bool(outcome)
    if outcome is None:
        return None
    text = str(outcome).strip().lower()
    if text in {"pass", "passed", "ok", "success", "true"}:
        return True
    if text in {
        "fail",
        "failed",
        "failure",
        "error",
        "invalid",
        "timeout",
        "collection_error",
        "compile_error",
        "false",
    }:
        return False
    return None


def _objective_label(test: Mapping[str, Any]) -> str | None:
    explicit = _normalise_label(
        _first(test, "objective_label", "label", "differential_label")
    )
    if explicit:
        return explicit
    corrected = _passed(
        _first(test, "corrected_outcome", "correct_outcome", "fixed_outcome")
    )
    buggy = _passed(_first(test, "buggy_outcome", "bug_outcome"))
    if corrected is False:
        return "invalid"
    if corrected is True and buggy is False:
        return "bug_revealing"
    if corrected is True and buggy is True:
        return "non_revealing"
    return None


def _test_results(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = _first(record, "test_results", "results.tests", "tests")
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _assertions_from_code(code: Any) -> tuple[int, int]:
    if not isinstance(code, str) or not code.strip():
        return 0, 0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0, 0
    tests = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]
    assertions = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
    return assertions, len(tests)


def _classification_items(
    record: Mapping[str, Any],
    condition: str,
    labels_by_name: Mapping[str, str],
) -> list[dict[str, Any]]:
    value = _first(
        record,
        "classification",
        "classifications",
        "response.classification",
        "response.classifications",
    )
    if isinstance(value, Mapping):
        value = [
            {"test_name": name, "predicted_label": label}
            for name, label in value.items()
        ]
    if not isinstance(value, list):
        return []
    output: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        name = str(_first(item, "test_name", "name", "test") or "")
        objective = _normalise_label(
            _first(item, "objective_label", "actual_label", "actual", "target")
        ) or labels_by_name.get(name)
        predicted = _normalise_prediction(
            _first(item, "predicted_label", "prediction", "predicted", "label")
        )
        role = _normalise_role(
            _first(item, "role", "classifier", "predicted_by"), condition
        )
        if predicted is None or objective is None or role is None:
            continue
        output.append(
            {
                "test_name": name,
                "role": role,
                "predicted_label": predicted,
                "objective_label": objective,
            }
        )
    return output


def _macro_f1(
    actual: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str] = OBJECTIVE_LABELS,
) -> float:

    if not actual:
        return math.nan
    scores: list[float] = []
    for label in labels:
        true_positive = sum(
            a == label and p == label for a, p in zip(actual, predicted)
        )
        false_positive = sum(
            a != label and p == label for a, p in zip(actual, predicted)
        )
        false_negative = sum(
            a == label and p != label for a, p in zip(actual, predicted)
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        scores.append(
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return float(np.mean(scores))


def normalise_records(data: Any) -> pd.DataFrame:

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(_records(data)):
        condition = _normalise_condition(
            _first(record, "condition", "arm", "experiment_condition")
        )
        tests = _test_results(record)
        labels: list[str] = []
        labels_by_name: dict[str, str] = {}
        supplied_assertions: list[float] = []
        for test_index, test in enumerate(tests):
            label = _objective_label(test)
            if label is not None:
                labels.append(label)
                name = str(_first(test, "name", "test_name") or f"test_{test_index}")
                labels_by_name[name] = label
            assertions = _float(_first(test, "assertions", "assertion_count"))
            if not math.isnan(assertions):
                supplied_assertions.append(assertions)

        number_of_tests = len(tests)
        invalid_count = labels.count("invalid")
        if number_of_tests:
            invalid_rate = invalid_count / number_of_tests
            bug_revealing = float("bug_revealing" in labels)
        else:
            number_of_tests = _int(
                _first(record, "metrics.tests_evaluated", "tests_evaluated", "test_count")
            )
            invalid_rate = _float(
                _first(record, "metrics.invalid_test_rate", "invalid_test_rate")
            )
            invalid_count = _int(
                _first(record, "metrics.invalid_tests", "invalid_tests"),
                default=(
                    round(invalid_rate * number_of_tests)
                    if number_of_tests and not math.isnan(invalid_rate)
                    else 0
                ),
            )
            bug_revealing = _bool(
                _first(record, "metrics.bug_revealing", "bug_revealing")
            )

        assertions_per_test = _float(
            _first(record, "metrics.assertions_per_test", "assertions_per_test")
        )
        if math.isnan(assertions_per_test) and supplied_assertions and number_of_tests:
            assertions_per_test = sum(supplied_assertions) / number_of_tests
        if math.isnan(assertions_per_test):
            code_assertions, code_tests = _assertions_from_code(
                _first(record, "test_code", "response.test_code")
            )
            if code_tests:
                assertions_per_test = code_assertions / code_tests

        input_tokens = _float(
            _first(record, "usage.input_tokens", "input_tokens", "tokens.input")
        )
        output_tokens = _float(
            _first(record, "usage.output_tokens", "output_tokens", "tokens.output")
        )
        total_tokens = _float(
            _first(record, "usage.total_tokens", "total_tokens", "tokens.total")
        )
        if math.isnan(total_tokens) and not math.isnan(input_tokens) and not math.isnan(
            output_tokens
        ):
            total_tokens = input_tokens + output_tokens

        classification_items = _classification_items(
            record, condition, labels_by_name
        )
        classification_f1 = _macro_f1(
            [str(item["objective_label"]) for item in classification_items],
            [str(item["predicted_label"]) for item in classification_items],
        )
        rows.append(
            {
                "record_index": index,
                "run_id": str(_first(record, "run_id", "id") or ""),
                "manifest_hash": str(_first(record, "manifest_hash") or ""),
                "task_id": str(_first(record, "task_id", "task", "program") or ""),
                "repetition": _int(_first(record, "repetition", "replicate", "repeat")),
                "protocol_attempt": _int(_first(record, "protocol_attempt"), default=1),
                "condition": condition,
                "model": str(_first(record, "model", "model_snapshot") or ""),
                "prompt_version": str(_first(record, "prompt_version") or ""),
                "prompt_hash": str(
                    _first(record, "prompt_hash", "prompt_template_hash") or ""
                ),
                "reasoning_effort": str(_first(record, "reasoning_effort") or ""),
                "prompt_template_hash": str(
                    _first(record, "prompt_template_hash") or ""
                ),
                "prompt_hashes": [
                    str(value) for value in (_first(record, "prompt_hashes") or [])
                ],
                "implementation_hash": str(
                    _first(record, "implementation_hash") or ""
                ),
                "dependency_lock_hash": str(
                    _first(record, "dependency_lock_hash") or ""
                ),
                "structured_output_schema_hash": str(
                    _first(record, "structured_output_schema_hash") or ""
                ),
                "api_call_ids": [
                    str(call_id)
                    for call_id in (_first(record, "api_call_ids") or [])
                ],
                "api_call_count": _float(
                    _first(record, "metrics.api_call_count", "api_call_count")
                ),
                "tests_evaluated": number_of_tests,
                "invalid_tests": invalid_count,
                "invalid_test_rate": invalid_rate,
                "bug_revealing": bug_revealing,
                "repair_success_eligible": _bool(
                    _first(
                        record,
                        "metrics.repair_success_eligible",
                        "repair_success_eligible",
                    )
                ),
                "repair_success": _bool(
                    _first(record, "metrics.repair_success", "repair_success")
                ),
                "repair_success_rate": _bool(
                    _first(record, "metrics.repair_success", "repair_success")
                ),
                "branch_coverage": _float(
                    _first(
                        record,
                        "metrics.branch_coverage",
                        "branch_coverage",
                        "coverage.branch",
                    )
                ),
                "line_coverage": _float(
                    _first(
                        record,
                        "metrics.line_coverage",
                        "line_coverage",
                        "coverage.line",
                    )
                ),
                "assertions_per_test": assertions_per_test,
                "latency_seconds": _float(
                    _first(record, "latency_seconds", "metrics.latency_seconds", "latency")
                ),
                "input_tokens": input_tokens,
                "cached_input_tokens": _float(
                    _first(record, "usage.cached_input_tokens", "cached_input_tokens")
                ),
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost_usd": _float(
                    _first(record, "usage.cost_usd", "cost_usd", "metrics.cost_usd")
                ),
                "classification_f1": classification_f1,
                "classification_items": classification_items,
            }
        )

    columns = [
        "record_index",
        "run_id",
        "manifest_hash",
        "task_id",
        "repetition",
        "protocol_attempt",
        "condition",
        "model",
        "prompt_version",
        "prompt_hash",
        "reasoning_effort",
        "prompt_template_hash",
        "prompt_hashes",
        "implementation_hash",
        "dependency_lock_hash",
        "structured_output_schema_hash",
        "api_call_ids",
        "api_call_count",
        "tests_evaluated",
        "invalid_tests",
        "invalid_test_rate",
        "bug_revealing",
        "repair_success_eligible",
        "repair_success",
        "repair_success_rate",
        "branch_coverage",
        "line_coverage",
        "assertions_per_test",
        "latency_seconds",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "total_tokens",
        "cost_usd",
        "classification_f1",
        "classification_items",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame


    baselines = frame.loc[frame["condition"] == "single_pass"].groupby(
        ["run_id", "task_id", "repetition"], dropna=False
    )[["bug_revealing", "invalid_test_rate"]].last()
    for row_index in frame.index:
        if frame.at[row_index, "condition"] == "single_pass":
            continue
        key = (
            frame.at[row_index, "run_id"],
            frame.at[row_index, "task_id"],
            frame.at[row_index, "repetition"],
        )
        if key not in baselines.index:
            continue
        baseline = baselines.loc[key]
        eligible = frame.at[row_index, "repair_success_eligible"]
        if pd.isna(eligible):
            if pd.isna(baseline["bug_revealing"]) or pd.isna(
                baseline["invalid_test_rate"]
            ):
                continue
            eligible = float(
                baseline["invalid_test_rate"] > 0
                or baseline["bug_revealing"] == 0
            )
            frame.at[row_index, "repair_success_eligible"] = eligible
        if not pd.isna(frame.at[row_index, "repair_success"]):
            continue
        after_bug = frame.at[row_index, "bug_revealing"]
        after_invalid = frame.at[row_index, "invalid_test_rate"]
        if eligible == 1 and not pd.isna(after_bug) and not pd.isna(after_invalid):
            frame.at[row_index, "repair_success"] = float(
                after_bug == 1 and after_invalid == 0
            )
    frame["repair_success_rate"] = frame["repair_success"]
    return frame


normalize_records = normalise_records


def _normalised(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame) and {
        "task_id",
        "repetition",
        "condition",
        "invalid_test_rate",
        "bug_revealing",
    }.issubset(data.columns):
        frame = data.copy()
        if "classification_items" not in frame:
            frame["classification_items"] = [[] for _ in range(len(frame))]
        return frame
    return normalise_records(data)


def _mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else math.nan


def _sum(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.sum()) if not values.empty else 0.0


def condition_summary(data: Any) -> pd.DataFrame:

    frame = _normalised(data)
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        group = frame.loc[frame["condition"] == condition]
        tests_evaluated = int(_sum(group.get("tests_evaluated", pd.Series(dtype=float))))
        invalid_tests = int(_sum(group.get("invalid_tests", pd.Series(dtype=float))))
        if tests_evaluated:
            invalid_rate = invalid_tests / tests_evaluated
        else:
            invalid_rate = _mean(
                group.get("invalid_test_rate", pd.Series(dtype=float))
            )
        task_repetitions = (
            group[["task_id", "repetition"]].drop_duplicates().shape[0]
            if not group.empty
            else 0
        )
        rows.append(
            {
                "condition": condition,
                "suite_records": int(len(group)),
                "tasks": int(group["task_id"].nunique()) if not group.empty else 0,
                "task_repetitions": int(task_repetitions),
                "tests_evaluated": tests_evaluated,
                "invalid_tests": invalid_tests,
                "invalid_test_rate": invalid_rate,
                "bug_revealing_rate": _mean(
                    group.get("bug_revealing", pd.Series(dtype=float))
                ),
                "repair_success_rate": _mean(
                    group.get("repair_success", pd.Series(dtype=float))
                ),
                "mean_branch_coverage": _mean(
                    group.get("branch_coverage", pd.Series(dtype=float))
                ),
                "mean_assertions_per_test": _mean(
                    group.get("assertions_per_test", pd.Series(dtype=float))
                ),
                "mean_latency_seconds": _mean(
                    group.get("latency_seconds", pd.Series(dtype=float))
                ),
                "total_latency_seconds": _sum(
                    group.get("latency_seconds", pd.Series(dtype=float))
                ),
                "mean_input_tokens": _mean(
                    group.get("input_tokens", pd.Series(dtype=float))
                ),
                "total_input_tokens": _sum(
                    group.get("input_tokens", pd.Series(dtype=float))
                ),
                "mean_output_tokens": _mean(
                    group.get("output_tokens", pd.Series(dtype=float))
                ),
                "total_output_tokens": _sum(
                    group.get("output_tokens", pd.Series(dtype=float))
                ),
                "mean_total_tokens": _mean(
                    group.get("total_tokens", pd.Series(dtype=float))
                ),
                "total_tokens": _sum(
                    group.get("total_tokens", pd.Series(dtype=float))
                ),
                "mean_cost_usd": _mean(
                    group.get("cost_usd", pd.Series(dtype=float))
                ),
                "total_cost_usd": _sum(
                    group.get("cost_usd", pd.Series(dtype=float))
                ),
            }
        )
    return pd.DataFrame(rows, columns=_SUMMARY_COLUMNS)


summarise_conditions = condition_summary
summarize_conditions = condition_summary


def overhead_summary(data: Any) -> pd.DataFrame:

    frame = _normalised(data)
    for metric in _OVERHEAD_METRICS:
        if metric not in frame:
            frame[metric] = math.nan
    columns = (
        "condition",
        "metric",
        "matched_task_repetitions",
        "mean_baseline",
        "mean_incremental_feedback_overhead",
        "mean_end_to_end",
    )
    rows: list[dict[str, Any]] = []
    baseline = frame.loc[frame["condition"] == "single_pass"]
    keys = ["task_id", "repetition"]
    if not baseline.empty:
        baseline = baseline.groupby(keys, as_index=False)[list(_OVERHEAD_METRICS)].mean(
            numeric_only=True
        )
    for condition in ("self_refine", "agentqa_lite"):
        incremental = frame.loc[frame["condition"] == condition]
        if not incremental.empty:
            incremental = incremental.groupby(keys, as_index=False)[
                list(_OVERHEAD_METRICS)
            ].mean(numeric_only=True)
        if baseline.empty or incremental.empty:
            joined = pd.DataFrame()
        else:
            joined = baseline.merge(
                incremental,
                on=keys,
                how="inner",
                suffixes=("_baseline", "_incremental"),
                validate="one_to_one",
            )
        for metric in _OVERHEAD_METRICS:
            if joined.empty:
                initial = np.array([], dtype=float)
                feedback = np.array([], dtype=float)
            else:
                initial, feedback = _paired_numeric(
                    joined[f"{metric}_baseline"],
                    joined[f"{metric}_incremental"],
                )
            rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "matched_task_repetitions": int(len(initial)),
                    "mean_baseline": (
                        float(initial.mean()) if len(initial) else math.nan
                    ),
                    "mean_incremental_feedback_overhead": (
                        float(feedback.mean()) if len(feedback) else math.nan
                    ),
                    "mean_end_to_end": (
                        float((initial + feedback).mean())
                        if len(initial)
                        else math.nan
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def _apply_call_ledger_overhead(
    frame: pd.DataFrame,
    call_records: Any | None,
    active_run_id: str | None,
) -> pd.DataFrame:

    if call_records is None:
        return overhead_summary(frame)
    events = _records(call_records)
    if active_run_id is not None:
        events = [
            event
            for event in events
            if not _first(event, "run_id")
            or str(_first(event, "run_id")) == active_run_id
        ]
    final_attempts = {
        (str(row["task_id"]), int(row["repetition"])): int(row["protocol_attempt"])
        for _, row in frame.iterrows()
    }
    stage_condition = {
        "initial_generation": "single_pass",
        "self_critic_review": "self_refine",
        "self_critic_repair": "self_refine",
        "oracle_review": "agentqa_lite",
        "oracle_repair": "agentqa_lite",
    }
    rows: list[dict[str, Any]] = []
    for event in events:
        key = (
            str(_first(event, "task_id") or ""),
            _int(_first(event, "repetition")),
        )
        if key not in final_attempts:
            continue
        if _int(_first(event, "protocol_attempt"), default=1) != final_attempts[key]:

            continue
        condition = stage_condition.get(str(_first(event, "stage") or ""))
        if condition is None:
            continue
        input_tokens = _float(_first(event, "usage.input_tokens", "input_tokens"))
        output_tokens = _float(_first(event, "usage.output_tokens", "output_tokens"))
        total_tokens = _float(_first(event, "usage.total_tokens", "total_tokens"))
        if (
            math.isnan(total_tokens)
            and not math.isnan(input_tokens)
            and not math.isnan(output_tokens)
        ):
            total_tokens = input_tokens + output_tokens
        rows.append(
            {
                "task_id": str(_first(event, "task_id") or ""),
                "repetition": _int(_first(event, "repetition")),
                "condition": condition,
                "latency_seconds": _float(_first(event, "latency_seconds", "latency")),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cost_usd": _float(_first(event, "usage.cost_usd", "cost_usd")),
                "api_call_count": 1.0,
            }
        )
    if not rows:
        return overhead_summary(frame)
    attempts = pd.DataFrame(rows)
    summed = attempts.groupby(
        ["task_id", "repetition", "condition"], as_index=False
    )[list(_OVERHEAD_METRICS)].sum(min_count=1)
    return overhead_summary(summed)


summarise_overhead = overhead_summary
summarize_overhead = overhead_summary


def _exploded_classifications(data: Any) -> pd.DataFrame:
    frame = _normalised(data)
    rows: list[dict[str, Any]] = []
    for _, record in frame.iterrows():
        items = record.get("classification_items", [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            role = _normalise_role(item.get("role"), str(record["condition"]))
            predicted = _normalise_prediction(item.get("predicted_label"))
            objective = _normalise_label(item.get("objective_label"))
            if role and predicted and objective:
                rows.append(
                    {
                        "task_id": record["task_id"],
                        "repetition": record["repetition"],
                        "condition": record["condition"],
                        "test_name": item.get("test_name", ""),
                        "role": role,
                        "predicted_label": predicted,
                        "objective_label": objective,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=(
            "task_id",
            "repetition",
            "condition",
            "test_name",
            "role",
            "predicted_label",
            "objective_label",
        ),
    )


def classification_summary(data: Any) -> pd.DataFrame:

    classified = _exploded_classifications(data)
    rows: list[dict[str, Any]] = []
    for role in CLASSIFIER_ROLES:
        group = classified.loc[classified["role"] == role]
        actual = group["objective_label"].tolist()
        predicted = group["predicted_label"].tolist()
        labels = list(OBJECTIVE_LABELS)
        per_label: dict[str, dict[str, float | int]] = {}
        for label in labels:
            true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
            false_positive = sum(a != label and p == label for a, p in zip(actual, predicted))
            false_negative = sum(a == label and p != label for a, p in zip(actual, predicted))
            support = sum(a == label for a in actual)
            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive
                else 0.0
            )
            recall = (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative
                else 0.0
            )
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            per_label[label] = {
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

        samples = len(actual)
        macro_precision = (
            float(np.mean([per_label[label]["precision"] for label in labels]))
            if samples
            else math.nan
        )
        macro_recall = (
            float(np.mean([per_label[label]["recall"] for label in labels]))
            if samples
            else math.nan
        )
        macro_f1 = _macro_f1(actual, predicted, labels)
        weighted_f1 = (
            sum(
                per_label[label]["f1"] * int(per_label[label]["support"])
                for label in labels
            )
            / samples
            if samples
            else math.nan
        )
        row: dict[str, Any] = {
            "role": role,
            "samples": samples,
            "accuracy": (
                sum(a == p for a, p in zip(actual, predicted)) / samples
                if samples
                else math.nan
            ),
            "precision_macro": macro_precision,
            "recall_macro": macro_recall,
            "f1_macro": macro_f1,
            "f1_weighted": weighted_f1,
        }
        for label in OBJECTIVE_LABELS:
            for metric in ("support", "precision", "recall", "f1"):
                row[f"{label}_{metric}"] = per_label[label][metric]
        rows.append(row)
    return pd.DataFrame(rows)


summarise_classification = classification_summary
summarize_classification = classification_summary


def _paired_numeric(
    first: Sequence[Any], second: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray]:
    left = pd.to_numeric(pd.Series(first, dtype="object"), errors="coerce").to_numpy(
        dtype=float
    )
    right = pd.to_numeric(pd.Series(second, dtype="object"), errors="coerce").to_numpy(
        dtype=float
    )
    if left.shape != right.shape:
        raise ValueError("Paired samples must have the same length")
    valid = np.isfinite(left) & np.isfinite(right)
    return left[valid], right[valid]


def mcnemar_exact(
    self_refine: Sequence[Any], agentqa_lite: Sequence[Any]
) -> dict[str, Any]:

    left, right = _paired_numeric(self_refine, agentqa_lite)
    binary = np.isin(left, [0, 1]) & np.isin(right, [0, 1])
    left, right = left[binary].astype(int), right[binary].astype(int)
    self_only = int(np.sum((left == 1) & (right == 0)))
    agentqa_only = int(np.sum((left == 0) & (right == 1)))
    discordant = self_only + agentqa_only
    if discordant:
        result = stats.binomtest(
            min(self_only, agentqa_only), n=discordant, p=0.5, alternative="two-sided"
        )
        p_value = float(result.pvalue)
        status = "ok"
    else:
        p_value = 1.0 if len(left) else math.nan
        status = "no_discordant_pairs" if len(left) else "insufficient_data"
    return {
        "n_pairs": int(len(left)),
        "self_refine_only": self_only,
        "agentqa_lite_only": agentqa_only,
        "discordant_pairs": discordant,
        "statistic": min(self_only, agentqa_only) if discordant else 0,
        "p_value": p_value,
        "self_refine_rate": float(left.mean()) if len(left) else math.nan,
        "agentqa_lite_rate": float(right.mean()) if len(right) else math.nan,
        "rate_difference": float((right - left).mean()) if len(left) else math.nan,
        "status": status,
    }


exact_mcnemar = mcnemar_exact


def rank_biserial_effect(
    self_refine: Sequence[Any], agentqa_lite: Sequence[Any]
) -> float:

    left, right = _paired_numeric(self_refine, agentqa_lite)
    differences = right - left
    differences = differences[differences != 0]
    if not len(differences):
        return 0.0 if len(left) else math.nan
    ranks = stats.rankdata(np.abs(differences), method="average")
    positive = float(ranks[differences > 0].sum())
    negative = float(ranks[differences < 0].sum())
    return (positive - negative) / (positive + negative)


def paired_bootstrap_ci(
    self_refine: Sequence[Any],
    agentqa_lite: Sequence[Any],
    *,
    seed: int = 1729,
    resamples: int = 5000,
) -> tuple[float, float]:

    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    left, right = _paired_numeric(self_refine, agentqa_lite)
    if not len(left):
        return math.nan, math.nan
    differences = right - left
    if len(differences) == 1 or np.all(differences == differences[0]):
        value = float(differences[0])
        return value, value
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(differences), size=(resamples, len(differences)))
    means = differences[indices].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper)


def paired_binary_bootstrap_ci(
    self_refine: Sequence[Any],
    agentqa_lite: Sequence[Any],
    *,
    seed: int = 1729,
    resamples: int = 5000,
) -> tuple[float, float]:

    left, right = _paired_numeric(self_refine, agentqa_lite)
    binary = np.isin(left, [0, 1]) & np.isin(right, [0, 1])
    return paired_bootstrap_ci(
        left[binary],
        right[binary],
        seed=seed,
        resamples=resamples,
    )


def paired_wilcoxon(
    self_refine: Sequence[Any], agentqa_lite: Sequence[Any]
) -> dict[str, Any]:

    left, right = _paired_numeric(self_refine, agentqa_lite)
    differences = right - left
    if not len(differences):
        return {
            "n_pairs": 0,
            "statistic": math.nan,
            "p_value": math.nan,
            "mean_difference": math.nan,
            "median_difference": math.nan,
            "rank_biserial": math.nan,
            "status": "insufficient_data",
        }
    if np.allclose(differences, 0):
        statistic, p_value, status = 0.0, 1.0, "all_equal"
    else:
        try:
            result = stats.wilcoxon(
                differences,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
        except TypeError:
            result = stats.wilcoxon(
                differences,
                zero_method="wilcox",
                alternative="two-sided",
                mode="auto",
            )
        statistic, p_value, status = float(result.statistic), float(result.pvalue), "ok"
    return {
        "n_pairs": int(len(differences)),
        "statistic": statistic,
        "p_value": p_value,
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "rank_biserial": rank_biserial_effect(left, right),
        "status": status,
    }


wilcoxon_comparison = paired_wilcoxon


def build_paired_data(data: Any) -> pd.DataFrame:

    frame = _normalised(data)
    metrics = list(_NUMERIC_PAIR_METRICS) + ["bug_revealing"]
    columns = ["task_id", "repetition"]
    for metric in metrics:
        columns.extend(
            [
                f"self_refine_{metric}",
                f"agentqa_lite_{metric}",
                f"delta_{metric}",
            ]
        )
    columns.extend(
        [
            "self_refine_has_invalid_tests",
            "agentqa_lite_has_invalid_tests",
            "delta_has_invalid_tests",
        ]
    )
    repairs = frame.loc[frame["condition"].isin(("self_refine", "agentqa_lite"))]
    if repairs.empty:
        return pd.DataFrame(columns=columns)

    available = [metric for metric in metrics if metric in repairs.columns]
    grouped = (
        repairs.groupby(["task_id", "repetition", "condition"], as_index=False)[
            available
        ]
        .mean(numeric_only=True)
    )
    left = grouped.loc[grouped["condition"] == "self_refine"].drop(
        columns="condition"
    )
    right = grouped.loc[grouped["condition"] == "agentqa_lite"].drop(
        columns="condition"
    )
    paired = left.merge(
        right,
        on=["task_id", "repetition"],
        how="inner",
        suffixes=("_self_refine", "_agentqa_lite"),
        validate="one_to_one",
    )
    output = paired[["task_id", "repetition"]].copy()
    for metric in metrics:
        left_name = f"{metric}_self_refine"
        right_name = f"{metric}_agentqa_lite"
        output[f"self_refine_{metric}"] = paired.get(left_name, math.nan)
        output[f"agentqa_lite_{metric}"] = paired.get(right_name, math.nan)
        output[f"delta_{metric}"] = (
            output[f"agentqa_lite_{metric}"] - output[f"self_refine_{metric}"]
        )
    output["self_refine_has_invalid_tests"] = (
        output["self_refine_invalid_test_rate"] > 0
    ).astype(float)
    output["agentqa_lite_has_invalid_tests"] = (
        output["agentqa_lite_invalid_test_rate"] > 0
    ).astype(float)
    missing_invalid = output[
        ["self_refine_invalid_test_rate", "agentqa_lite_invalid_test_rate"]
    ].isna()
    output.loc[missing_invalid.iloc[:, 0], "self_refine_has_invalid_tests"] = math.nan
    output.loc[missing_invalid.iloc[:, 1], "agentqa_lite_has_invalid_tests"] = math.nan
    output["delta_has_invalid_tests"] = (
        output["agentqa_lite_has_invalid_tests"]
        - output["self_refine_has_invalid_tests"]
    )
    return output.reindex(columns=columns)


def _strict_majority(values: pd.Series) -> float:
    observed = pd.to_numeric(values, errors="coerce").dropna()
    if observed.empty:
        return math.nan
    observed = observed[observed.isin([0, 1])]
    if observed.empty:
        return math.nan
    return float(observed.sum() > len(observed) / 2)


def build_task_paired_data(data: Any) -> pd.DataFrame:

    frame = _normalised(data)
    repairs = frame.loc[frame["condition"].isin(("self_refine", "agentqa_lite"))]
    continuous = list(_NUMERIC_PAIR_METRICS)
    binaries = ["bug_revealing"]
    output_columns = ["task_id"]
    for metric in continuous + binaries + ["has_invalid_tests"]:
        output_columns.extend(
            [
                f"self_refine_{metric}",
                f"agentqa_lite_{metric}",
                f"delta_{metric}",
            ]
        )
    output_columns.extend(
        ["self_refine_repetitions", "agentqa_lite_repetitions"]
    )
    if repairs.empty:
        return pd.DataFrame(columns=output_columns)

    working = repairs.copy()
    working["has_invalid_tests"] = np.where(
        pd.to_numeric(working["invalid_test_rate"], errors="coerce").isna(),
        math.nan,
        (pd.to_numeric(working["invalid_test_rate"], errors="coerce") > 0).astype(
            float
        ),
    )
    rows: list[dict[str, Any]] = []
    for (task_id, condition), group in working.groupby(
        ["task_id", "condition"], sort=True, dropna=False
    ):
        row: dict[str, Any] = {
            "task_id": task_id,
            "condition": condition,
            "repetitions": int(group["repetition"].nunique()),
        }
        for metric in continuous:
            row[metric] = _mean(group[metric])
        for metric in binaries + ["has_invalid_tests"]:
            row[metric] = _strict_majority(group[metric])
        rows.append(row)
    aggregated = pd.DataFrame(rows)
    left = aggregated.loc[aggregated["condition"] == "self_refine"].drop(
        columns="condition"
    )
    right = aggregated.loc[aggregated["condition"] == "agentqa_lite"].drop(
        columns="condition"
    )
    paired = left.merge(
        right,
        on="task_id",
        how="inner",
        suffixes=("_self_refine", "_agentqa_lite"),
        validate="one_to_one",
    )
    output = paired[["task_id"]].copy()
    for metric in continuous + binaries + ["has_invalid_tests"]:
        output[f"self_refine_{metric}"] = paired[f"{metric}_self_refine"]
        output[f"agentqa_lite_{metric}"] = paired[f"{metric}_agentqa_lite"]
        output[f"delta_{metric}"] = (
            output[f"agentqa_lite_{metric}"] - output[f"self_refine_{metric}"]
        )
    output["self_refine_repetitions"] = paired["repetitions_self_refine"]
    output["agentqa_lite_repetitions"] = paired["repetitions_agentqa_lite"]
    return output.reindex(columns=output_columns)


def paired_statistics(
    data: Any, *, seed: int = 1729, bootstrap_resamples: int = 5000
) -> dict[str, Any]:

    paired_repetitions = build_paired_data(data)
    paired = build_task_paired_data(data)
    mcnemar: dict[str, Any] = {}
    for offset, metric in enumerate(
        ("bug_revealing", "has_invalid_tests")
    ):
        left = paired[f"self_refine_{metric}"]
        right = paired[f"agentqa_lite_{metric}"]
        mcnemar[metric] = mcnemar_exact(left, right)
        lower, upper = paired_binary_bootstrap_ci(
            left,
            right,
            seed=seed + 10_000 + offset,
            resamples=bootstrap_resamples,
        )
        mcnemar[metric]["bootstrap_ci_95"] = {
            "lower": lower,
            "upper": upper,
        }

    wilcoxon: dict[str, Any] = {}
    for offset, metric in enumerate(_NUMERIC_PAIR_METRICS):
        left = paired[f"self_refine_{metric}"]
        right = paired[f"agentqa_lite_{metric}"]
        result = paired_wilcoxon(left, right)
        lower, upper = paired_bootstrap_ci(
            left,
            right,
            seed=seed + offset,
            resamples=bootstrap_resamples,
        )
        result["bootstrap_ci_95"] = {"lower": lower, "upper": upper}
        wilcoxon[metric] = result

    return {
        "comparison_direction": "agentqa_lite_minus_self_refine",
        "analysis_unit": "task",
        "repetition_aggregation": {
            "continuous": "arithmetic mean within task and condition",
            "binary": "strict majority within task and condition",
        },
        "paired_tasks": int(len(paired)),
        "paired_task_repetitions": int(len(paired_repetitions)),
        "bootstrap_seed": int(seed),
        "bootstrap_resamples": int(bootstrap_resamples),
        "mcnemar_exact": mcnemar,
        "wilcoxon_signed_rank": wilcoxon,
    }


def _comparison_rows(statistics: Mapping[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metric, result in statistics["mcnemar_exact"].items():
        rows.append(
            {
                "test": "mcnemar_exact",
                "metric": metric,
                "n_pairs": result["n_pairs"],
                "statistic": result["statistic"],
                "p_value": result["p_value"],
                "effect_size": result["rate_difference"],
                "mean_difference": result["rate_difference"],
                "ci_95_lower": result["bootstrap_ci_95"]["lower"],
                "ci_95_upper": result["bootstrap_ci_95"]["upper"],
                "status": result["status"],
            }
        )
    for metric, result in statistics["wilcoxon_signed_rank"].items():
        rows.append(
            {
                "test": "wilcoxon_signed_rank",
                "metric": metric,
                "n_pairs": result["n_pairs"],
                "statistic": result["statistic"],
                "p_value": result["p_value"],
                "effect_size": result["rank_biserial"],
                "mean_difference": result["mean_difference"],
                "ci_95_lower": result["bootstrap_ci_95"]["lower"],
                "ci_95_upper": result["bootstrap_ci_95"]["upper"],
                "status": result["status"],
            }
        )
    return pd.DataFrame(rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _plot_conditions(summary: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = [condition.replace("_", " ") for condition in summary["condition"]]
    x = np.arange(len(labels))
    width = 0.25
    rate_specs = (
        ("invalid_test_rate", "Invalid-test rate"),
        ("bug_revealing_rate", "Bug-revealing rate"),
        ("repair_success_rate", "Repair success"),
    )
    has_rates = False
    for index, (column, label) in enumerate(rate_specs):
        values = pd.to_numeric(summary[column], errors="coerce")
        if values.notna().any():
            has_rates = True
            axes[0].bar(x + (index - 1) * width, values.fillna(0), width, label=label)
    axes[0].set_xticks(x, labels, rotation=15, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Proportion")
    axes[0].set_title("Primary outcomes")
    if has_rates:
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "No outcome data", ha="center", va="center")

    coverage = pd.to_numeric(summary["mean_branch_coverage"], errors="coerce")
    if coverage.notna().any():
        axes[1].bar(x, coverage.fillna(0), color="#4C78A8")
    else:
        axes[1].text(0.5, 0.5, "No coverage data", ha="center", va="center")
    axes[1].set_xticks(x, labels, rotation=15, ha="right")
    axes[1].set_ylabel("Recorded coverage")
    axes[1].set_title("Mean branch coverage")
    figure.suptitle("AgentQA-Lite condition summary")
    figure.tight_layout()
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_cost(summary: pd.DataFrame, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 4))
    costs = pd.to_numeric(summary["total_cost_usd"], errors="coerce").fillna(0)
    labels = [condition.replace("_", " ") for condition in summary["condition"]]
    if costs.sum() or summary["suite_records"].sum():
        axis.bar(labels, costs, color="#F58518")
    else:
        axis.text(0.5, 0.5, "No cost data", ha="center", va="center")
        axis.set_xticks([])
    axis.set_ylabel("USD")
    axis.set_title("Recorded API cost by condition")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _display_number(value: Any, digits: int = 3) -> str:
    number = _float(value)
    return "N/A" if math.isnan(number) else f"{number:.{digits}f}"


def _markdown_report(
    summary: pd.DataFrame,
    overhead: pd.DataFrame,
    classification: pd.DataFrame,
    statistics: Mapping[str, Any],
    cost: Mapping[str, Any],
) -> str:
    lines = [
        "# AgentQA-Lite analysis",
        "",
        "All figures below were calculated offline from the saved JSONL records.",
        "",
        "## Condition outcomes",
        "",
        "| Condition | Suites | Invalid rate | Bug-revealing rate | "
        "Repair success | Branch coverage | Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            (
                "| {condition} | {suites} | {invalid} | {bug} | {repair} | "
                "{coverage} | {cost} |"
            ).format(
                condition=str(row["condition"]).replace("_", " "),
                suites=int(row["suite_records"]),
                invalid=_display_number(row["invalid_test_rate"]),
                bug=_display_number(row["bug_revealing_rate"]),
                repair=_display_number(row["repair_success_rate"]),
                coverage=_display_number(row["mean_branch_coverage"]),
                cost=_display_number(row["total_cost_usd"], 4),
            )
        )
    lines.extend(
        [
            "",
            "## Classification",
            "",
            "| Role | Predictions | Accuracy | Macro F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for _, row in classification.iterrows():
        lines.append(
            f"| {str(row['role']).replace('_', ' ')} | {int(row['samples'])} | "
            f"{_display_number(row['accuracy'])} | {_display_number(row['f1_macro'])} |"
        )

    bug = statistics["mcnemar_exact"]["bug_revealing"]
    invalid = statistics["wilcoxon_signed_rank"]["invalid_test_rate"]
    lines.extend(
        [
            "",
            "## Paired comparison",
            "",
            f"Paired programs: **{statistics['paired_tasks']}** "
            f"({statistics['paired_task_repetitions']} matched task/repetitions "
            "exported descriptively). "
            "Differences and effect sizes use AgentQA-Lite minus self-refine.",
            "",
            f"- Bug-revealing outcome, exact McNemar p = {_display_number(bug['p_value'], 4)} "
            f"({bug['status']}).",
            f"- Invalid-test rate, Wilcoxon p = {_display_number(invalid['p_value'], 4)}, "
            f"rank-biserial = {_display_number(invalid['rank_biserial'])} "
            f"({invalid['status']}).",
            "",
            "These statistics describe the saved experiment; statistical "
            "non-significance is not evidence of equivalence.",
            "",
            "## RQ3: feedback overhead",
            "",
            "The baseline is the shared initial-generation call. Incremental "
            "overhead is the condition's review and repair calls; reconstructed branch total is "
            "their paired sum.",
            "",
            "| Condition | Metric | Pairs | Baseline | Incremental overhead | "
            "Reconstructed branch total |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in overhead.iterrows():
        lines.append(
            f"| {str(row['condition']).replace('_', ' ')} | "
            f"{str(row['metric']).replace('_', ' ')} | "
            f"{int(row['matched_task_repetitions'])} | "
            f"{_display_number(row['mean_baseline'], 4)} | "
            f"{_display_number(row['mean_incremental_feedback_overhead'], 4)} | "
            f"{_display_number(row['mean_end_to_end'], 4)} |"
        )
    lines.extend(
        [
            "",
            "The reconstructed branch totals above are comparisons, not additional "
            "spend; the cost report counts each recorded call once.",
            "",
            "## Cost",
            "",
            f"Recorded cost from **{cost['source']}**: "
            f"**${_display_number(cost['total_cost_usd'], 4)}** of the "
            f"**${_display_number(cost['budget_usd'], 2)}** analysis budget; "
            f"remaining **${_display_number(cost['remaining_usd'], 4)}**.",
            "",
        ]
    )
    return "\n".join(lines)


def _complete_protocol_attempts(frame: pd.DataFrame) -> dict[tuple[str, int], int]:

    expected_conditions = set(CONDITIONS)
    final_attempts: dict[tuple[str, int], int] = {}
    for (task_id, repetition), group in frame.groupby(
        ["task_id", "repetition"], sort=True, dropna=False
    ):
        counts = group["condition"].value_counts().to_dict()
        if set(counts) != expected_conditions or any(count != 1 for count in counts.values()):
            raise ValueError(
                "analysis requires exactly one record per "
                "task/repetition/condition; "
                f"{task_id} repetition {int(repetition)} has {counts}"
            )
        attempts = set(pd.to_numeric(group["protocol_attempt"], errors="coerce"))
        if len(attempts) != 1 or any(pd.isna(value) for value in attempts):
            raise ValueError(
                "all three condition rows must share one protocol_attempt; "
                f"{task_id} repetition {int(repetition)} has {sorted(attempts)}"
            )
        final_attempts[(str(task_id), int(repetition))] = int(next(iter(attempts)))
    return final_attempts


def _validate_confirmatory_records(
    frame: pd.DataFrame,
    *,
    expected_task_ids: Sequence[str] | None,
    expected_manifest_hash: str | None,
) -> dict[tuple[str, int], int]:
    if frame.empty:
        raise ValueError("confirmatory analysis cannot use an empty run ledger")
    recorded_run_ids = set(frame["run_id"].fillna("").astype(str))
    if "" in recorded_run_ids or len(recorded_run_ids) != 1:
        raise ValueError(
            "every confirmatory suite row must contain the same non-empty run_id"
        )
    final_attempts = _complete_protocol_attempts(frame)
    incomplete: list[str] = []
    for task_id in sorted(frame["task_id"].unique()):
        repetitions = set(
            int(value)
            for value in frame.loc[frame["task_id"] == task_id, "repetition"].unique()
        )
        if repetitions != {1, 2, 3}:
            incomplete.append(f"{task_id}: repetitions={sorted(repetitions)}")
    if expected_task_ids is None:
        raise ValueError("confirmatory analysis requires the frozen manifest task IDs")
    if expected_manifest_hash is None:
        raise ValueError("confirmatory analysis requires the frozen manifest hash")
    recorded_hashes = set(frame["manifest_hash"].fillna("").astype(str))
    if recorded_hashes != {expected_manifest_hash}:
        raise ValueError(
            "suite records do not match the frozen manifest hash: "
            f"expected {expected_manifest_hash}, recorded {sorted(recorded_hashes)}"
        )
    missing_tasks = sorted(set(expected_task_ids) - set(frame["task_id"].unique()))
    unexpected_tasks = sorted(set(frame["task_id"].unique()) - set(expected_task_ids))
    if missing_tasks:
        incomplete.append(f"missing tasks={missing_tasks}")
    if unexpected_tasks:
        incomplete.append(f"unexpected tasks={unexpected_tasks}")
    if incomplete:
        raise ValueError(
            "confirmatory analysis requires exactly three repetitions per "
            "task/condition; incomplete: " + "; ".join(incomplete[:10])
        )
    return final_attempts


def _event_identity(event: Mapping[str, Any]) -> tuple[str, str, int, int]:
    return (
        str(_first(event, "run_id") or ""),
        str(_first(event, "task_id") or ""),
        _int(_first(event, "repetition")),
        _int(_first(event, "protocol_attempt"), default=1),
    )


def _validate_call_ledger(
    frame: pd.DataFrame,
    call_records: Any,
    active_run_id: str | None,
) -> dict[str, Any]:

    if frame.empty:
        raise ValueError("calls.jsonl cannot be validated without suite records")
    all_events = _records(call_records)
    selected_run = active_run_id or ""
    selected_events = [
        event
        for event in all_events
        if str(_first(event, "run_id") or "") == selected_run
    ]
    final_attempts = _complete_protocol_attempts(frame)
    call_id_events: dict[str, list[dict[str, Any]]] = {}
    for event in all_events:
        call_id = str(_first(event, "call_id") or "")
        if call_id:
            call_id_events.setdefault(call_id, []).append(event)

    expected_ids: set[str] = set()
    for _, suite in frame.iterrows():
        condition = str(suite["condition"])
        suite_ids = suite.get("api_call_ids", [])
        if not isinstance(suite_ids, list):
            suite_ids = []
        suite_ids = [str(call_id) for call_id in suite_ids]
        expected_stages = set(_CONDITION_STAGES[condition])
        if len(suite_ids) != len(expected_stages) or len(set(suite_ids)) != len(
            suite_ids
        ):
            raise ValueError(
                f"{condition} suite for {suite['task_id']} repetition "
                f"{int(suite['repetition'])} has an invalid api_call_id count"
            )
        overlap = expected_ids.intersection(suite_ids)
        if overlap:
            raise ValueError(f"suite api_call_ids are duplicated: {sorted(overlap)}")
        expected_ids.update(suite_ids)
        observed_stages: set[str] = set()
        observed_prompt_hashes: set[str] = set()
        expected_identity = (
            selected_run,
            str(suite["task_id"]),
            int(suite["repetition"]),
            int(suite["protocol_attempt"]),
        )
        for call_id in suite_ids:
            events = call_id_events.get(call_id, [])
            if len(events) != 1:
                raise ValueError(
                    f"suite api_call_id {call_id!r} must exist exactly once in calls.jsonl"
                )
            event = events[0]
            if str(_first(event, "status") or "") != "succeeded":
                raise ValueError(
                    f"suite api_call_id {call_id!r} is not a succeeded call event"
                )
            if _event_identity(event) != expected_identity:
                raise ValueError(
                    f"suite api_call_id {call_id!r} belongs to the wrong "
                    "run/task/repetition/protocol_attempt"
                )
            if str(_first(event, "model") or "") != MODEL:
                raise ValueError(
                    f"suite api_call_id {call_id!r} used the wrong model"
                )
            if str(_first(event, "reasoning_effort") or "") != REASONING_EFFORT:
                raise ValueError(
                    f"suite api_call_id {call_id!r} used the wrong reasoning effort"
                )
            if str(_first(event, "prompt_version") or "") != PROMPT_VERSION:
                raise ValueError(
                    f"suite api_call_id {call_id!r} used the wrong prompt version"
                )
            if str(_first(event, "prompt_template_hash") or "") != template_hash():
                raise ValueError(
                    f"suite api_call_id {call_id!r} has the wrong prompt template hash"
                )
            event_prompt_hash = str(_first(event, "prompt_hash") or "")
            if not event_prompt_hash:
                raise ValueError(f"suite api_call_id {call_id!r} has no prompt hash")
            observed_prompt_hashes.add(event_prompt_hash)
            observed_stages.add(str(_first(event, "stage") or ""))
        if observed_stages != expected_stages:
            raise ValueError(
                f"{condition} suite api_call_ids reference wrong stages: "
                f"expected {sorted(expected_stages)}, observed {sorted(observed_stages)}"
            )
        suite_prompt_hashes = suite.get("prompt_hashes", [])
        if not isinstance(suite_prompt_hashes, list) or set(
            str(value) for value in suite_prompt_hashes
        ) != observed_prompt_hashes:
            raise ValueError(
                f"{condition} suite prompt_hashes do not match referenced calls"
            )

    for key, final_attempt in final_attempts.items():
        identity = (selected_run, key[0], key[1], final_attempt)
        final_events = [
            event
            for event in selected_events
            if _event_identity(event) == identity
        ]
        if len(final_events) != len(_PROTOCOL_STAGES) or any(
            str(_first(event, "status") or "") != "succeeded"
            for event in final_events
        ):
            raise ValueError(
                "final protocol_attempt must contain exactly five succeeded events "
                f"and no errors for {key[0]} repetition {key[1]}"
            )
        successful = final_events
        stage_counts = Counter(str(_first(event, "stage") or "") for event in successful)
        expected_counts = Counter(_PROTOCOL_STAGES)
        if stage_counts != expected_counts:
            raise ValueError(
                "successful final-attempt stages do not match the five-call "
                f"protocol for {key[0]} repetition {key[1]}: {dict(stage_counts)}"
            )
        successful_ids = {str(_first(event, "call_id") or "") for event in successful}
        suite_ids = {
            call_id
            for _, suite in frame.loc[
                (frame["task_id"] == key[0]) & (frame["repetition"] == key[1])
            ].iterrows()
            for call_id in suite["api_call_ids"]
        }
        if successful_ids != suite_ids:
            raise ValueError(
                "successful final-attempt call IDs do not exactly match suite "
                f"api_call_ids for {key[0]} repetition {key[1]}"
            )

    abandoned = [
        event
        for event in selected_events
        if (
            (str(_first(event, "task_id") or ""), _int(_first(event, "repetition")))
            not in final_attempts
            or _int(_first(event, "protocol_attempt"), default=1)
            != final_attempts[
                (
                    str(_first(event, "task_id") or ""),
                    _int(_first(event, "repetition")),
                )
            ]
        )
    ]
    restart_count = sum(max(attempt - 1, 0) for attempt in final_attempts.values())
    return {
        "all_events": all_events,
        "selected_events": selected_events,
        "final_attempts": final_attempts,
        "abandoned_call_events": len(abandoned),
        "protocol_restart_count": restart_count,
    }


def _ledger_totals(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "cost_usd": 0.0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "latency_seconds": 0.0,
        "status_counts": {},
        "retry_call_events": 0,
    }
    for event in events:
        input_tokens = _int(_first(event, "usage.input_tokens", "input_tokens"))
        output_tokens = _int(_first(event, "usage.output_tokens", "output_tokens"))
        event_total = _first(event, "usage.total_tokens", "total_tokens")
        totals["input_tokens"] += input_tokens
        totals["cached_input_tokens"] += _int(
            _first(event, "usage.cached_input_tokens", "cached_input_tokens")
        )
        totals["output_tokens"] += output_tokens
        totals["total_tokens"] += (
            _int(event_total) if event_total is not None else input_tokens + output_tokens
        )
        cost = _float(_first(event, "usage.cost_usd", "cost_usd"))
        if not math.isnan(cost):
            totals["cost_usd"] += cost
        latency = _float(_first(event, "latency_seconds", "latency"))
        if not math.isnan(latency):
            totals["latency_seconds"] += latency
        status = str(_first(event, "status") or "unknown")
        totals["status_counts"][status] = totals["status_counts"].get(status, 0) + 1
        totals["retry_call_events"] += int(_bool(_first(event, "is_retry")) == 1)
    return totals


def analyse_records(
    records: Any,
    output_dir: str | Path,
    *,
    call_records: Any | None = None,
    run_id: str | None = None,
    require_complete_replicates: bool = False,
    expected_task_ids: Sequence[str] | None = None,
    expected_manifest_hash: str | None = None,
    seed: int = 1729,
    bootstrap_resamples: int = 5000,
    budget_usd: float = 15.0,
) -> dict[str, Any]:

    if budget_usd < 0:
        raise ValueError("budget_usd must not be negative")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    frame = normalise_records(records)
    available_run_ids = sorted(
        value for value in frame.get("run_id", pd.Series(dtype=str)).unique() if value
    )
    if run_id is None and len(available_run_ids) > 1:
        raise ValueError(
            "records contain multiple run_id values; select one explicitly: "
            + ", ".join(available_run_ids)
        )
    active_run_id = run_id or (available_run_ids[0] if available_run_ids else None)
    if run_id is not None:
        frame = frame.loc[frame["run_id"] == run_id].copy()
        if frame.empty:
            raise ValueError(f"no suite records found for run_id {run_id!r}")
    if require_complete_replicates:
        expected_model = str(frame["model"].iloc[0]) if not frame.empty else ""
        if expected_model != MODEL or set(frame["model"]) != {
            expected_model
        }:
            raise ValueError(
                f"confirmatory suite records must all use {MODEL}"
            )
        expected_prompt_version = (
            str(frame["prompt_version"].iloc[0]) if not frame.empty else ""
        )
        if expected_prompt_version != PROMPT_VERSION or set(frame["prompt_version"]) != {
            expected_prompt_version
        }:
            raise ValueError(
                "confirmatory suite records must all use frozen prompt version "
                + PROMPT_VERSION
            )
        frozen_suite_fields = {
            "reasoning_effort": REASONING_EFFORT,
            "prompt_template_hash": template_hash(),
            "implementation_hash": _implementation_hash(),
            "dependency_lock_hash": _dependency_lock_hash(),
            "structured_output_schema_hash": _structured_output_schema_hash(),
        }
        for field, expected in frozen_suite_fields.items():
            observed = set(frame[field].fillna("").astype(str))
            if observed != {expected}:
                raise ValueError(
                    f"confirmatory suite records have wrong or missing {field}: "
                    f"expected {expected}, observed {sorted(observed)}"
                )
    if require_complete_replicates:
        _validate_confirmatory_records(
            frame,
            expected_task_ids=expected_task_ids,
            expected_manifest_hash=expected_manifest_hash,
        )
        if call_records is None:
            raise ValueError(
                "confirmatory analysis requires calls.jsonl to verify the matched "
                "five-call protocol and total project spend"
            )
    ledger_audit = (
        _validate_call_ledger(frame, call_records, active_run_id)
        if call_records is not None
        else None
    )
    summary = condition_summary(frame)
    overhead = _apply_call_ledger_overhead(frame, call_records, active_run_id)
    classification = classification_summary(frame)
    paired = build_paired_data(frame)
    task_paired = build_task_paired_data(frame)
    statistics = paired_statistics(
        frame, seed=seed, bootstrap_resamples=bootstrap_resamples
    )
    comparisons = _comparison_rows(statistics)

    condition_cost = {
        str(row["condition"]): float(row["total_cost_usd"])
        for _, row in summary.iterrows()
    }
    if call_records is None:
        cost_source = "runs_jsonl"
        total_cost = float(sum(condition_cost.values()))
        total_input = int(_sum(frame.get("input_tokens", pd.Series(dtype=float))))
        total_cached_input = int(
            _sum(frame.get("cached_input_tokens", pd.Series(dtype=float)))
        )
        total_output = int(_sum(frame.get("output_tokens", pd.Series(dtype=float))))
        total_tokens = int(_sum(frame.get("total_tokens", pd.Series(dtype=float))))
        call_counts = pd.to_numeric(
            frame.get("api_call_count", pd.Series(dtype=float)), errors="coerce"
        )
        recorded_calls = (
            int(call_counts.dropna().sum())
            if call_counts.notna().any()
            else int(len(frame))
        )
        call_status_counts: dict[str, int] = {}
        retry_call_events = 0
        total_call_latency = _sum(
            frame.get("latency_seconds", pd.Series(dtype=float))
        )
    else:
        cost_source = "calls_jsonl"
        assert ledger_audit is not None
        selected_totals = _ledger_totals(ledger_audit["selected_events"])
        project_totals = _ledger_totals(ledger_audit["all_events"])
        recorded_calls = len(ledger_audit["selected_events"])
        total_cost = selected_totals["cost_usd"]
        total_input = selected_totals["input_tokens"]
        total_cached_input = selected_totals["cached_input_tokens"]
        total_output = selected_totals["output_tokens"]
        total_tokens = selected_totals["total_tokens"]
        total_call_latency = selected_totals["latency_seconds"]
        call_status_counts = selected_totals["status_counts"]
        retry_call_events = selected_totals["retry_call_events"]
    project_ledger_cost = (
        project_totals["cost_usd"] if call_records is not None else None
    )
    project_ledger_events = (
        len(ledger_audit["all_events"])
        if ledger_audit is not None
        else None
    )
    cost_report = {
        "source": cost_source,
        "run_id": active_run_id,
        "budget_usd": float(budget_usd),

        "total_cost_usd": (
            project_ledger_cost if project_ledger_cost is not None else total_cost
        ),
        "selected_run_cost_usd": total_cost,
        "project_ledger_cost_usd": project_ledger_cost,
        "global_ledger_cost_usd": project_ledger_cost,
        "project_ledger_call_events": project_ledger_events,
        "remaining_usd": max(
            float(budget_usd)
            - (project_ledger_cost if project_ledger_cost is not None else total_cost),
            0.0,
        ),
        "over_budget": (
            project_ledger_cost if project_ledger_cost is not None else total_cost
        )
        > budget_usd,
        "budget_used_percent": (
            (project_ledger_cost if project_ledger_cost is not None else total_cost)
            / budget_usd
            * 100
            if budget_usd
            else math.nan
        ),
        "recorded_calls": recorded_calls,
        "suite_records": int(len(frame)),
        "input_tokens": total_input,
        "cached_input_tokens": total_cached_input,
        "output_tokens": total_output,
        "total_tokens": total_tokens,
        "total_call_latency_seconds": total_call_latency,
        "call_status_counts": call_status_counts,
        "retry_call_events": retry_call_events,
        "abandoned_call_events": (
            ledger_audit["abandoned_call_events"] if ledger_audit else 0
        ),
        "protocol_restart_count": (
            ledger_audit["protocol_restart_count"] if ledger_audit else 0
        ),
        "cost_by_condition_usd": condition_cost,
        "condition_cost_source": "runs_jsonl_descriptive",
    }

    paths = {
        "condition_summary": destination / "condition_summary.csv",
        "overhead_summary": destination / "overhead_summary.csv",
        "classification_summary": destination / "classification_summary.csv",
        "paired_data": destination / "paired_data.csv",
        "task_paired_data": destination / "task_paired_data.csv",
        "paired_comparisons": destination / "paired_comparisons.csv",
        "statistics": destination / "statistics.json",
        "cost_report": destination / "cost_report.json",
        "report": destination / "report.md",
        "condition_plot": destination / "condition_metrics.png",
        "cost_plot": destination / "cost_by_condition.png",
    }
    summary.to_csv(paths["condition_summary"], index=False)
    overhead.to_csv(paths["overhead_summary"], index=False)
    classification.to_csv(paths["classification_summary"], index=False)
    paired.to_csv(paths["paired_data"], index=False)
    task_paired.to_csv(paths["task_paired_data"], index=False)
    comparisons.to_csv(paths["paired_comparisons"], index=False)
    _write_json(paths["statistics"], statistics)
    _write_json(paths["cost_report"], cost_report)
    paths["report"].write_text(
        _markdown_report(summary, overhead, classification, statistics, cost_report),
        encoding="utf-8",
    )
    _plot_conditions(summary, paths["condition_plot"])
    _plot_cost(summary, paths["cost_plot"])

    return {
        "normalised_records": frame,
        "condition_summary": summary,
        "overhead_summary": overhead,
        "classification_summary": classification,
        "paired_data": paired,
        "task_paired_data": task_paired,
        "paired_comparisons": comparisons,
        "statistics": statistics,
        "cost_report": cost_report,
        "files": {name: str(path) for name, path in paths.items()},
    }


analyze_records = analyse_records


def analyse_jsonl(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    calls_path: str | Path | None = None,
    run_id: str | None = None,
    require_complete_replicates: bool = False,
    expected_task_ids: Sequence[str] | None = None,
    expected_manifest_hash: str | None = None,
    seed: int = 1729,
    bootstrap_resamples: int = 5000,
    budget_usd: float = 15.0,
    strict: bool = True,
) -> dict[str, Any]:

    return analyse_records(
        load_jsonl(input_path, strict=strict),
        output_dir,
        call_records=(
            load_jsonl(calls_path, strict=strict) if calls_path is not None else None
        ),
        run_id=run_id,
        require_complete_replicates=require_complete_replicates,
        expected_task_ids=expected_task_ids,
        expected_manifest_hash=expected_manifest_hash,
        seed=seed,
        bootstrap_resamples=bootstrap_resamples,
        budget_usd=budget_usd,
    )


analyze_jsonl = analyse_jsonl


__all__ = [
    "CLASSIFIER_ROLES",
    "CONDITIONS",
    "OBJECTIVE_LABELS",
    "analyse_jsonl",
    "analyse_records",
    "analyze_jsonl",
    "analyze_records",
    "build_paired_data",
    "build_task_paired_data",
    "classification_summary",
    "condition_summary",
    "exact_mcnemar",
    "load_jsonl",
    "mcnemar_exact",
    "normalise_records",
    "normalize_records",
    "overhead_summary",
    "paired_binary_bootstrap_ci",
    "paired_bootstrap_ci",
    "paired_statistics",
    "paired_wilcoxon",
    "rank_biserial_effect",
    "summarise_classification",
    "summarise_conditions",
    "summarise_overhead",
    "summarize_classification",
    "summarize_conditions",
    "summarize_overhead",
    "wilcoxon_comparison",
]
