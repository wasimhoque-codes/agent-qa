from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from agentqa_lite.sandbox import (
    _run_process,
    DockerLimits,
    DockerPytestExecutor,
    DockerUnavailableError,
    InvalidGeneratedTestsError,
    NoTestFunctionsError,
    TrustedLocalPytestExecutor,
    UnsafeLocalExecutionError,
    check_docker_availability,
    discover_pytest_node_ids,
    docker_available,
)


def trusted_executor(timeout_seconds: float = 5.0) -> TrustedLocalPytestExecutor:
    return TrustedLocalPytestExecutor(
        allow_trusted_execution=True,
        timeout_seconds=timeout_seconds,
    )


def test_process_capture_is_bounded_while_pipes_are_fully_drained() -> None:
    result = _run_process(
        [
            sys.executable,
            "-c",
            (
                "import os; "
                "os.write(1, b'a' * 1_500_000); "
                "os.write(2, b'b' * 1_500_000)"
            ),
        ],
        timeout_seconds=5,
    )

    assert result.return_code == 0
    assert "500000 output bytes truncated" in result.stdout
    assert "500000 output bytes truncated" in result.stderr
    assert len(result.stdout.encode()) < 1_000_100
    assert len(result.stderr.encode()) < 1_000_100


def test_discovers_top_level_functions_and_test_class_methods() -> None:
    source = """
def helper():
    pass

def test_one():
    pass

class TestGroup:
    def test_two(self):
        pass

class Helper:
    def test_not_collected(self):
        pass
"""

    assert discover_pytest_node_ids(source) == [
        "test_generated.py::test_one",
        "test_generated.py::TestGroup::test_two",
    ]


def test_rejects_syntax_errors_and_sources_without_static_tests() -> None:
    with pytest.raises(InvalidGeneratedTestsError, match="not valid Python"):
        discover_pytest_node_ids("def test_broken(:\n    pass\n")

    with pytest.raises(NoTestFunctionsError, match="at least one"):
        discover_pytest_node_ids("def helper():\n    return 1\n")


def test_rejects_duplicate_node_ids() -> None:
    source = """
def test_same():
    pass

def test_same():
    pass
"""
    with pytest.raises(InvalidGeneratedTestsError, match="unique"):
        discover_pytest_node_ids(source)


def test_docker_command_contains_all_required_isolation_controls(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    output = tmp_path / "output"
    workspace.mkdir()
    output.mkdir()
    limits = DockerLimits(
        wall_timeout_seconds=7.0,
        cpu_time_seconds=3,
        cpus=0.5,
        memory="128m",
        pids=24,
        tmpfs_size="32m",
    )
    executor = DockerPytestExecutor(image="study-runner:test", limits=limits)

    command = executor.build_command(
        workspace_dir=workspace,
        output_dir=output,
        node_id="test_generated.py::test_example",
        container_name="agentqa-command-test",
        collect_coverage=True,
    )

    assert command[:2] == ["docker", "run"]
    assert "--rm" in command
    assert "--init" in command
    assert _option(command, "--pull") == "never"
    assert _option(command, "--network") == "none"
    assert _option(command, "--ipc") == "none"
    assert "--read-only" in command
    assert _option(command, "--security-opt") == "no-new-privileges:true"
    assert _option(command, "--cap-drop") == "ALL"
    assert _option(command, "--pids-limit") == "24"
    assert _option(command, "--memory") == "128m"
    assert _option(command, "--memory-swap") == "128m"
    assert _option(command, "--cpus") == "0.5"
    ulimits = _options(command, "--ulimit")
    assert "cpu=3:3" in ulimits
    assert "nofile=128:128" in ulimits
    assert "fsize=16777216:16777216" in ulimits
    assert _option(command, "--user") == "65534:65534"
    assert _option(command, "--workdir") == "/workspace"
    assert _option(command, "--tmpfs") == (
        "/tmp:rw,noexec,nosuid,nodev,size=32m,mode=1777"
    )
    assert "PYTHONHASHSEED=0" in _options(command, "--env")
    assert "AGENTQA_RESULT_STDOUT=1" in _options(command, "--env")
    mounts = _options(command, "--mount")
    assert f"type=bind,src={workspace.resolve()},dst=/workspace,readonly" in mounts
    assert all("dst=/output" not in mount for mount in mounts)
    assert _option(command, "--entrypoint") == "python"
    assert "study-runner:test" in command
    assert json.loads(command[-5]) == [
        "/workspace/test_generated.py::test_example"
    ]
    assert command[-3] == "/tmp/result.json"
    assert command[-2] == "1"
    assert float(command[-1]) > 0


def test_docker_size_and_command_inputs_are_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Docker size"):
        DockerLimits(memory="unlimited")

    executor = DockerPytestExecutor()
    with pytest.raises(ValueError, match="node ID"):
        executor.build_command(
            workspace_dir=tmp_path,
            output_dir=tmp_path,
            node_id="other.py::test_bad",
            container_name="agentqa-test",
            collect_coverage=False,
        )


def test_local_executor_requires_deliberate_trusted_code_opt_in() -> None:
    with pytest.raises(UnsafeLocalExecutionError, match="allow_trusted_execution"):
        TrustedLocalPytestExecutor()


def test_trusted_local_executor_runs_each_test_function_independently() -> None:
    module_source = """
from helper import increment

def calculate(value):
    return increment(value) * 2
"""
    test_source = """
from target import calculate

def test_passes():
    assert calculate(2) == 6

def test_fails():
    assert calculate(2) == 999
"""

    results = trusted_executor().execute(
        module_source,
        test_source,
        variant="corrected",
        support_sources={"helper.py": "def increment(value):\n    return value + 1\n"},
    )

    assert [result.test_name for result in results] == ["test_passes", "test_fails"]
    assert [result.outcome for result in results] == ["passed", "failed"]
    assert all(result.variant == "corrected" for result in results)
    assert all(result.duration_seconds > 0 for result in results)
    assert "1 passed" in results[0].stdout
    assert "1 failed" in results[1].stdout


def test_collection_or_fixture_error_is_invalid_not_an_assertion_failure() -> None:
    test_source = """
def test_missing_fixture(fixture_that_does_not_exist):
    pass
"""

    result = trusted_executor().execute(
        "VALUE = 1\n",
        test_source,
        variant="corrected",
    )[0]

    assert result.outcome == "invalid"
    assert "fixture 'fixture_that_does_not_exist' not found" in result.stdout


def test_timeout_is_reported_as_an_outcome() -> None:
    test_source = """
import time

def test_takes_too_long():
    time.sleep(30)
"""

    result = trusted_executor(timeout_seconds=1.0).execute(
        "VALUE = 1\n",
        test_source,
        variant="buggy",
    )[0]

    assert result.outcome == "timeout"
    assert result.return_code is None
    assert "wall-time limit" in result.stderr


def test_support_source_names_cannot_escape_or_change_pytest_configuration() -> None:
    executor = trusted_executor()
    tests = "def test_ok():\n    assert True\n"

    with pytest.raises(ValueError, match="plain .py basenames"):
        executor.execute(
            "VALUE = 1\n",
            tests,
            variant="corrected",
            support_sources={"../escape.py": ""},
        )
    with pytest.raises(ValueError, match="invalid or reserved"):
        executor.execute(
            "VALUE = 1\n",
            tests,
            variant="corrected",
            support_sources={"conftest.py": ""},
        )


def test_missing_docker_is_an_error_and_does_not_fall_back_locally() -> None:
    missing_binary = str(Path(os.sep) / "definitely-not-installed" / "docker")
    availability = check_docker_availability(missing_binary)
    assert not availability.available
    assert not docker_available(missing_binary)

    executor = DockerPytestExecutor(docker_binary=missing_binary)
    with pytest.raises(DockerUnavailableError, match="Docker CLI not found"):
        executor.execute(
            "VALUE = 1\n",
            "def test_would_pass():\n    assert True\n",
            variant="corrected",
        )


@pytest.mark.skipif(
    importlib.util.find_spec("coverage") is None,
    reason="coverage.py is an optional development dependency",
)
def test_corrected_coverage_is_union_of_passing_tests_only() -> None:
    module_source = """
def classify(value):
    if value > 0:
        return "positive"
    if value == 0:
        return "zero"
    return "negative"
"""
    test_source = """
from target import classify

def test_positive():
    assert classify(1) == "positive"

def test_zero():
    assert classify(0) == "zero"

def test_failing_negative_path_is_not_in_union():
    assert classify(-1) == "wrong"
"""

    suite = trusted_executor().execute_suite(
        module_source,
        test_source,
        variant="corrected",
        collect_coverage=True,
    )

    assert [result.outcome for result in suite.results] == [
        "passed",
        "passed",
        "failed",
    ]
    assert suite.coverage is not None
    assert suite.coverage.branch_rate < 1.0
    assert 7 in suite.coverage.missing_lines
    assert all(result.coverage == suite.coverage for result in suite.results)


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _options(command: list[str], name: str) -> list[str]:
    return [command[index + 1] for index, value in enumerate(command) if value == name]
