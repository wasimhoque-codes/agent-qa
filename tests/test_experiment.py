from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import pytest

from agentqa_lite.dataset import (
    dependency_lock_hash,
    eligibility_implementation_hash,
    sha256_file,
)
from agentqa_lite.experiment import ExperimentRunner, experiment_run_id
from agentqa_lite.models import (
    BenchmarkTask,
    ModelCallResult,
    TaskManifest,
    TokenUsage,
    ValidationEvidence,
)
from agentqa_lite.records import AppendOnlyJSONL
from agentqa_lite.sandbox import (
    DockerPytestExecutor,
    TrustedLocalPytestExecutor,
    docker_available,
)
from agentqa_lite.openai_client import ModelResponseError


@dataclass(frozen=True)
class SyntheticProgram:
    task_id: str
    specification: str
    buggy_source: str
    corrected_source: str
    initial_expression: str
    revealing_expression: str


SYNTHETIC_PROGRAMS = (
    SyntheticProgram(
        task_id="double",
        specification="Return twice x.",
        buggy_source="def double(x):\n    return x\n",
        corrected_source="def double(x):\n    return 2 * x\n",
        initial_expression="double(0) == 0",
        revealing_expression="double(3) == 6",
    ),
    SyntheticProgram(
        task_id="absolute_value",
        specification="Return the non-negative magnitude of x.",
        buggy_source="def absolute_value(x):\n    return x\n",
        corrected_source=(
            "def absolute_value(x):\n"
            "    if x < 0:\n"
            "        return -x\n"
            "    return x\n"
        ),
        initial_expression="absolute_value(3) == 3",
        revealing_expression="absolute_value(-3) == 3",
    ),
    SyntheticProgram(
        task_id="is_even",
        specification="Return True exactly when n is even.",
        buggy_source="def is_even(n):\n    return n % 2 == 1\n",
        corrected_source="def is_even(n):\n    return n % 2 == 0\n",
        initial_expression="isinstance(is_even(2), bool)",
        revealing_expression="is_even(2) is True",
    ),
)


class FakeModelClient:

    def __init__(self, store: AppendOnlyJSONL):
        self.call_store = store
        self.stages: list[tuple[str, str]] = []

    def call(
        self,
        *,
        run_id: str,
        task_id: str,
        repetition: int,
        protocol_attempt: int = 1,
        stage: str,
        **kwargs,
    ):
        self.stages.append((task_id, stage))
        initial_name = f"test_initial_{task_id}"
        if stage.endswith("review"):
            parsed = {
                "assessments": [
                    {
                        "test_name": initial_name,
                        "predicted_label": "non_revealing",
                        "feedback": "Target the specified behavioural edge case.",
                    }
                ],
                "suite_feedback": "Replace the happy path with the fault boundary.",
            }
        else:
            program = next(item for item in SYNTHETIC_PROGRAMS if item.task_id == task_id)
            if stage == "initial_generation":
                name = initial_name
                expression = program.initial_expression
            else:
                suffix = "self" if stage == "self_critic_repair" else "oracle"
                name = f"test_{suffix}_{task_id}"
                expression = program.revealing_expression
            parsed = {
                "tests": [
                    {
                        "name": name,
                        "code": (
                            f"from target import {task_id}\n\n"
                            f"def {name}():\n"
                            f"    assert {expression}\n"
                        ),
                    }
                ]
            }
        call_id = f"call_{task_id}_{repetition}_{protocol_attempt}_{stage}"
        self.call_store.append(
            {
                "call_id": call_id,
                "call_key": call_id,
                "run_id": run_id,
                "task_id": task_id,
                "repetition": repetition,
                "protocol_attempt": protocol_attempt,
                "stage": stage,
                "status": "succeeded",
                "prompt_hash": f"hash_{task_id}_{stage}",
                "usage": {"cost_usd": 0.001},
            }
        )
        return ModelCallResult(
            call_id=call_id,
            stage=stage,
            parsed=parsed,
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=10,
                total_tokens=20,
                cost_usd=0.001,
            ),
            latency_seconds=0.1,
        )


class FlakyModelClient(FakeModelClient):

    def call(self, *, protocol_attempt: int = 1, stage: str, **kwargs):
        if protocol_attempt == 1 and stage == "oracle_review":
            task_id = str(kwargs["task_id"])
            repetition = int(kwargs["repetition"])
            run_id = str(kwargs["run_id"])
            self.stages.append((task_id, stage))
            self.call_store.append(
                {
                    "call_id": f"failed_{task_id}_{repetition}_{stage}",
                    "call_key": f"failed_{task_id}_{repetition}_{stage}",
                    "run_id": run_id,
                    "task_id": task_id,
                    "repetition": repetition,
                    "protocol_attempt": protocol_attempt,
                    "stage": stage,
                    "status": "error",
                    "is_retry": False,
                    "usage": {"cost_usd": 0.0002},
                }
            )
            raise ModelResponseError("synthetic transient provider failure")
        return super().call(
            protocol_attempt=protocol_attempt,
            stage=stage,
            **kwargs,
        )


def _synthetic_manifest(root: Path) -> TaskManifest:
    tasks: list[BenchmarkTask] = []
    for program in SYNTHETIC_PROGRAMS:
        buggy = root / "python_programs" / f"{program.task_id}.py"
        corrected = root / "correct_python_programs" / f"{program.task_id}.py"
        benchmark = root / "python_testcases" / f"test_{program.task_id}.py"
        buggy.write_text(program.buggy_source, encoding="utf-8")
        corrected.write_text(program.corrected_source, encoding="utf-8")
        benchmark.write_text("# Synthetic pilot marker; never analysed.\n", encoding="utf-8")
        tasks.append(
            BenchmarkTask(
                task_id=program.task_id,
                function_name=program.task_id,
                buggy_path=buggy.relative_to(root).as_posix(),
                corrected_path=corrected.relative_to(root).as_posix(),
                benchmark_test_path=benchmark.relative_to(root).as_posix(),
                specification=program.specification,
                buggy_sha256=sha256_file(buggy),
                corrected_sha256=sha256_file(corrected),
                test_sha256=sha256_file(benchmark),
                validation=ValidationEvidence(
                    buggy_outcome="failed",
                    corrected_outcome="passed",
                    difference_demonstrated=True,
                    duration_seconds=0.1,
                ),
            )
        )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=AgentQA Test",
            "-c",
            "user.email=agentqa@example.invalid",
            "commit",
            "-qm",
            "synthetic pilot benchmark",
        ],
        cwd=root,
        check=True,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return TaskManifest(
        benchmark_commit=commit,
        benchmark_root_hint=str(root),
        prepared_at="2026-08-12T00:00:00+00:00",
        python_version="3.11",
        preparation_command="test-only synthetic pilot",
        benchmark_tests_validated=False,
        dependency_lock_hash=dependency_lock_hash(),
        eligibility_implementation_hash=eligibility_implementation_hash(),
        tasks=tasks,
        exclusions=[],
        manifest_hash="synthetic-pilot-not-for-analysis",
    )


def test_three_function_pilot_exercises_complete_five_call_workflow(tmp_path) -> None:
    root = tmp_path / "synthetic_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    call_store = AppendOnlyJSONL(tmp_path / "pilot_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "pilot_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )

    summary = runner.run(replicates=1)

    expected_stages = [
        "initial_generation",
        "self_critic_review",
        "self_critic_repair",
        "oracle_review",
        "oracle_repair",
    ]
    assert summary["completed_task_repetitions"] == 3
    assert len(client.stages) == 15
    for program in SYNTHETIC_PROGRAMS:
        assert [stage for task_id, stage in client.stages if task_id == program.task_id] == expected_stages

    records = result_store.read_all()
    assert len(records) == 9
    for program in SYNTHETIC_PROGRAMS:
        task_records = [record for record in records if record["task_id"] == program.task_id]
        assert [record["condition"] for record in task_records] == [
            "single_pass",
            "self_refine",
            "agentqa_lite",
        ]
        assert task_records[0]["metrics"]["bug_revealing"] is False
        assert task_records[1]["metrics"]["bug_revealing"] is True
        assert task_records[2]["metrics"]["bug_revealing"] is True
        assert task_records[1]["metrics"]["repair_success"] is True
        assert task_records[2]["classification"][0]["predicted_label"] == "non_revealing"
        assert task_records[1]["metrics"]["api_call_count"] == 2
        assert task_records[2]["metrics"]["api_call_count"] == 2
        assert task_records[2]["metrics"]["branch_coverage"] is not None

    resumed = runner.run(replicates=1)
    assert resumed["completed_task_repetitions"] == 0
    assert resumed["skipped_task_repetitions"] == 3
    assert len(client.stages) == 15
    assert len(result_store.read_all()) == 9


@pytest.mark.docker
@pytest.mark.skipif(not docker_available(), reason="Docker daemon is unavailable")
def test_three_function_pilot_uses_production_docker_sandbox(tmp_path) -> None:

    root = tmp_path / "synthetic_docker_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    call_store = AppendOnlyJSONL(tmp_path / "docker_pilot_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "docker_pilot_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=DockerPytestExecutor(),
        model_client=client,
        result_store=result_store,
    )

    summary = runner.run(replicates=1)

    assert summary["completed_task_repetitions"] == 3
    assert len(call_store.read_all()) == 15
    records = result_store.read_all()
    assert len(records) == 9
    assert all(record["execution_environment"]["network"] == "none" for record in records)
    assert all(record["metrics"]["branch_coverage"] is not None for record in records)


def test_run_identity_changes_with_execution_treatment(tmp_path) -> None:
    root = tmp_path / "identity_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    first = experiment_run_id(
        manifest,
        {"image_id": "sha256:first", "wall_timeout_seconds": 10},
    )
    second = experiment_run_id(
        manifest,
        {"image_id": "sha256:second", "wall_timeout_seconds": 10},
    )
    third = experiment_run_id(
        manifest,
        {"image_id": "sha256:first", "wall_timeout_seconds": 20},
    )
    assert len({first, second, third}) == 3


def test_failed_protocol_attempt_restarts_the_whole_repetition(tmp_path) -> None:
    root = tmp_path / "restart_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    manifest.tasks = manifest.tasks[:1]
    call_store = AppendOnlyJSONL(tmp_path / "restart_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "restart_runs.jsonl")
    client = FlakyModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )

    with pytest.raises(ModelResponseError, match="transient"):
        runner.run(replicates=1)
    assert result_store.read_all() == []

    resumed = runner.run(replicates=1)
    assert resumed["completed_task_repetitions"] == 1
    records = result_store.read_all()
    assert len(records) == 3
    assert {record["protocol_attempt"] for record in records} == {2}
    attempt_two = [
        event for event in call_store.read_all() if event["protocol_attempt"] == 2
    ]
    assert len(attempt_two) == 5
    assert all(event["status"] == "succeeded" for event in attempt_two)


def test_protocol_reserves_five_events_before_starting_near_contingency_cap(
    tmp_path,
) -> None:
    root = tmp_path / "contingency_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    manifest.tasks = manifest.tasks[:1]
    call_store = AppendOnlyJSONL(tmp_path / "contingency_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "contingency_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )
    for index in range(46):
        call_store.append(
            {
                "call_id": f"abandoned-{index}",
                "run_id": runner.run_id,
                "task_id": f"old-task-{index}",
                "repetition": 1,
                "protocol_attempt": 1,
                "stage": "initial_generation",
                "status": "error",
                "usage": {"cost_usd": 0.0},
            }
        )

    with pytest.raises(RuntimeError, match="fewer than five events remain"):
        runner.run(replicates=1)
    assert client.stages == []


def test_protocol_contingency_is_project_global_across_run_ids(tmp_path) -> None:
    root = tmp_path / "global_contingency_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    manifest.tasks = manifest.tasks[:1]
    call_store = AppendOnlyJSONL(tmp_path / "global_contingency_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "global_contingency_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )
    for index in range(46):
        call_store.append(
            {
                "call_id": f"old-incomplete-{index}",
                "run_id": f"old-run-{index}",
                "task_id": f"old-task-{index}",
                "repetition": 1,
                "protocol_attempt": 1,
                "stage": "initial_generation",
                "status": "succeeded",
                "usage": {"cost_usd": 0.0},
            }
        )

    with pytest.raises(RuntimeError, match="fewer than five events remain"):
        runner.run(replicates=1)
    assert client.stages == []


def test_complete_prior_run_attempts_do_not_consume_contingency(tmp_path) -> None:
    root = tmp_path / "prior_complete_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    manifest.tasks = manifest.tasks[:1]
    call_store = AppendOnlyJSONL(tmp_path / "prior_complete_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "prior_complete_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )
    stages = (
        "initial_generation",
        "self_critic_review",
        "self_critic_repair",
        "oracle_review",
        "oracle_repair",
    )
    for attempt in range(10):
        for stage in stages:
            call_store.append(
                {
                    "call_id": f"prior-{attempt}-{stage}",
                    "run_id": "prior-complete-run",
                    "task_id": f"prior-task-{attempt}",
                    "repetition": 1,
                    "protocol_attempt": 1,
                    "stage": stage,
                    "status": "succeeded",
                    "usage": {"cost_usd": 0.0},
                }
            )

    assert runner._protocol_attempt(manifest.tasks[0].task_id, 1) == 1


def test_resume_abandons_incomplete_successful_attempt_before_reexecution(
    tmp_path,
) -> None:
    root = tmp_path / "interrupted_benchmark"
    for directory in ("python_programs", "correct_python_programs", "python_testcases"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    manifest = _synthetic_manifest(root)
    manifest.tasks = manifest.tasks[:1]
    call_store = AppendOnlyJSONL(tmp_path / "interrupted_calls.jsonl")
    result_store = AppendOnlyJSONL(tmp_path / "interrupted_runs.jsonl")
    client = FakeModelClient(call_store)
    runner = ExperimentRunner(
        manifest=manifest,
        benchmark_root=root,
        executor=TrustedLocalPytestExecutor(allow_trusted_execution=True),
        model_client=client,
        result_store=result_store,
    )
    call_store.append(
        {
            "call_id": "interrupted-initial",
            "run_id": runner.run_id,
            "task_id": manifest.tasks[0].task_id,
            "repetition": 1,
            "protocol_attempt": 1,
            "stage": "initial_generation",
            "status": "succeeded",
            "usage": {"cost_usd": 0.001},
        }
    )

    summary = runner.run(replicates=1)

    assert summary["completed_task_repetitions"] == 1
    records = result_store.read_all()
    assert {record["protocol_attempt"] for record in records} == {2}
    final_events = [
        event
        for event in call_store.read_all()
        if event.get("protocol_attempt") == 2
    ]
    assert len(final_events) == 5
