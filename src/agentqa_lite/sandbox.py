from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence


Outcome = Literal["passed", "failed", "invalid", "timeout"]
Variant = Literal["buggy", "corrected"]

DEFAULT_RUNNER_IMAGE = "agentqa-lite-runner:py311"
_TEST_FILENAME = "test_generated.py"
_RUNNER_FILENAME = "_agentqa_runner.py"
_RESULT_FILENAME = "result.json"
_RESULT_SENTINEL = "__AGENTQA_LITE_RESULT__="
_VALID_MODULE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALID_DOCKER_SIZE = re.compile(r"^[1-9][0-9]*(?:[bkmgBKMG])?$")
_MAX_CAPTURE_BYTES = 1_000_000


class SandboxError(RuntimeError):
    """Base class for sandbox configuration and infrastructure errors."""


class DockerUnavailableError(SandboxError):
    """Raised when the Docker CLI or daemon cannot be reached."""


class DockerImageUnavailableError(SandboxError):
    """Raised when the configured pre-built runner image is absent."""


class SandboxExecutionError(SandboxError):
    """Raised when sandbox infrastructure fails before producing a result."""


class UnsafeLocalExecutionError(SandboxError):
    """Raised unless trusted local execution was explicitly enabled."""


class InvalidGeneratedTestsError(ValueError):
    """Raised when generated test source cannot be divided into test nodes."""


class NoTestFunctionsError(InvalidGeneratedTestsError):
    """Raised when generated source contains no discoverable pytest tests."""


@dataclass(frozen=True)
class CoverageMetrics:
    covered_lines: int
    total_lines: int
    covered_branches: int
    total_branches: int
    missing_lines: tuple[int, ...] = ()
    missing_branches: tuple[tuple[int, int], ...] = ()

    @property
    def line_rate(self) -> float:
        return self.covered_lines / self.total_lines if self.total_lines else 1.0

    @property
    def branch_rate(self) -> float:
        return (
            self.covered_branches / self.total_branches
            if self.total_branches
            else 1.0
        )

    @property
    def line_coverage(self) -> float:
        return self.line_rate

    @property
    def branch_coverage(self) -> float:
        return self.branch_rate

    def as_dict(self) -> dict[str, Any]:
        return {
            "covered_lines": self.covered_lines,
            "total_lines": self.total_lines,
            "line_rate": self.line_rate,
            "covered_branches": self.covered_branches,
            "total_branches": self.total_branches,
            "branch_rate": self.branch_rate,
            "missing_lines": list(self.missing_lines),
            "missing_branches": [list(branch) for branch in self.missing_branches],
        }


def combine_coverage_metrics(items: Sequence[CoverageMetrics]) -> CoverageMetrics:

    if not items:
        raise ValueError("at least one coverage result is required")
    totals = {(item.total_lines, item.total_branches) for item in items}
    if len(totals) != 1:
        raise SandboxExecutionError("isolated coverage reports disagree on target totals")
    missing_lines = set(items[0].missing_lines)
    missing_branches = set(items[0].missing_branches)
    for item in items[1:]:
        missing_lines.intersection_update(item.missing_lines)
        missing_branches.intersection_update(item.missing_branches)
    total_lines = max(item.total_lines for item in items)
    total_branches = max(item.total_branches for item in items)
    return CoverageMetrics(
        covered_lines=max(total_lines - len(missing_lines), 0),
        total_lines=total_lines,
        covered_branches=max(total_branches - len(missing_branches), 0),
        total_branches=total_branches,
        missing_lines=tuple(sorted(missing_lines)),
        missing_branches=tuple(sorted(missing_branches)),
    )


@dataclass(frozen=True)
class ExecutionResult:

    node_id: str
    variant: Variant
    outcome: Outcome
    stdout: str
    stderr: str
    duration_seconds: float
    return_code: Optional[int]
    coverage: Optional[CoverageMetrics] = None

    @property
    def test_name(self) -> str:
        return self.node_id.rsplit("::", 1)[-1]

    @property
    def line_coverage(self) -> Optional[float]:
        return self.coverage.line_rate if self.coverage else None

    @property
    def branch_coverage(self) -> Optional[float]:
        return self.coverage.branch_rate if self.coverage else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "test_name": self.test_name,
            "variant": self.variant,
            "outcome": self.outcome,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_seconds": self.duration_seconds,
            "return_code": self.return_code,
            "coverage": self.coverage.as_dict() if self.coverage else None,
        }


TestExecutionResult = ExecutionResult


@dataclass(frozen=True)
class SuiteExecution:

    results: tuple[ExecutionResult, ...]
    coverage: Optional[CoverageMetrics]

    @property
    def aggregate_coverage(self) -> Optional[CoverageMetrics]:
        return self.coverage

    def as_dict(self) -> dict[str, Any]:
        return {
            "results": [result.as_dict() for result in self.results],
            "coverage": self.coverage.as_dict() if self.coverage else None,
        }


@dataclass(frozen=True)
class DockerAvailability:
    available: bool
    reason: str
    server_version: Optional[str] = None

    def __bool__(self) -> bool:
        return self.available


@dataclass(frozen=True)
class DockerLimits:

    wall_timeout_seconds: float = 10.0
    cpu_time_seconds: int = 5
    cpus: float = 1.0
    memory: str = "256m"
    pids: int = 64
    tmpfs_size: str = "64m"

    def __post_init__(self) -> None:
        if self.wall_timeout_seconds <= 0:
            raise ValueError("wall_timeout_seconds must be positive")
        if self.cpu_time_seconds <= 0:
            raise ValueError("cpu_time_seconds must be positive")
        if self.cpus <= 0:
            raise ValueError("cpus must be positive")
        if self.pids <= 0:
            raise ValueError("pids must be positive")
        if not _VALID_DOCKER_SIZE.fullmatch(self.memory):
            raise ValueError("memory must be a Docker size such as '256m'")
        if not _VALID_DOCKER_SIZE.fullmatch(self.tmpfs_size):
            raise ValueError("tmpfs_size must be a Docker size such as '64m'")


@dataclass(frozen=True)
class _ProcessResult:
    return_code: Optional[int]
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool


def check_docker_availability(
    docker_binary: str = "docker", timeout_seconds: float = 5.0
) -> DockerAvailability:

    try:
        completed = subprocess.run(
            [docker_binary, "version", "--format", "{{.Server.Version}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except FileNotFoundError:
        return DockerAvailability(False, f"Docker CLI not found: {docker_binary}")
    except subprocess.TimeoutExpired:
        return DockerAvailability(False, "Docker availability check timed out")
    except OSError as exc:
        return DockerAvailability(False, f"Could not invoke Docker: {exc}")

    version = completed.stdout.strip() or None
    if completed.returncode == 0 and version:
        return DockerAvailability(True, "Docker daemon is available", version)
    detail = completed.stderr.strip() or completed.stdout.strip()
    return DockerAvailability(
        False,
        f"Docker daemon is unavailable{': ' + detail if detail else ''}",
    )


def docker_available(docker_binary: str = "docker") -> bool:
    return check_docker_availability(docker_binary=docker_binary).available


def discover_pytest_node_ids(
    test_source: str, filename: str = _TEST_FILENAME
) -> list[str]:

    if Path(filename).name != filename or "::" in filename:
        raise ValueError("filename must be a plain file name")
    try:
        tree = ast.parse(test_source, filename=filename)
    except SyntaxError as exc:
        location = f"line {exc.lineno}" if exc.lineno else "unknown line"
        raise InvalidGeneratedTestsError(
            f"generated tests are not valid Python ({location}): {exc.msg}"
        ) from exc

    node_ids: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                node_ids.append(f"{filename}::{node.name}")
            continue
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if child.name.startswith("test_"):
                        node_ids.append(f"{filename}::{node.name}::{child.name}")

    if not node_ids:
        raise NoTestFunctionsError(
            "generated source must define at least one static pytest test function"
        )
    if len(node_ids) != len(set(node_ids)):
        raise InvalidGeneratedTestsError("generated pytest node IDs must be unique")
    return node_ids


class DockerPytestExecutor:

    def __init__(
        self,
        image: str = DEFAULT_RUNNER_IMAGE,
        limits: Optional[DockerLimits] = None,
        docker_binary: str = "docker",
        verify_image: bool = True,
    ) -> None:
        if not image or image.startswith("-"):
            raise ValueError("image must be a non-empty Docker image reference")
        self.image = image
        self.limits = limits or DockerLimits()
        self.docker_binary = docker_binary
        self.verify_image = verify_image
        self._image_id: Optional[str] = None

    def assert_ready(self) -> None:

        availability = check_docker_availability(self.docker_binary)
        if not availability.available:
            raise DockerUnavailableError(availability.reason)
        if self.verify_image:
            self._image_id = self._inspect_image_id()
        if self.verify_image and self._image_id is None:
            raise DockerImageUnavailableError(
                f"Docker image {self.image!r} is unavailable; build it with "
                "`make runner` before running generated tests"
            )

    def identity(self) -> dict[str, Any]:

        image_id = self._image_id
        if image_id is None and self.verify_image:
            image_id = self._inspect_image_id()
        return {
            "executor": type(self).__name__,
            "image_reference": self.image,
            "image_id": image_id or "unverified",
            "limits": asdict(self.limits),
            "network": "none",
            "read_only_root": True,
            "python_hash_seed": "0",
        }

    def build_command(
        self,
        *,
        workspace_dir: Path,
        output_dir: Path,
        node_id: str,
        container_name: str,
        collect_coverage: bool,
        module_name: str = "target",
    ) -> list[str]:

        _validate_module_name(module_name)
        if not node_id.startswith(f"{_TEST_FILENAME}::"):
            raise ValueError(f"unexpected pytest node ID: {node_id!r}")
        if not re.fullmatch(r"agentqa-[a-z0-9-]+", container_name):
            raise ValueError("container_name must be an AgentQA-scoped Docker name")

        container_node_id = f"/workspace/{node_id}"
        return self._build_command_for_nodes(
            workspace_dir=workspace_dir,
            output_dir=output_dir,
            node_ids=[container_node_id],
            container_name=container_name,
            collect_coverage=collect_coverage,
            module_name=module_name,
        )

    def _build_command_for_nodes(
        self,
        *,
        workspace_dir: Path,
        output_dir: Path,
        node_ids: Sequence[str],
        container_name: str,
        collect_coverage: bool,
        module_name: str,
        cpu_time_seconds: Optional[int] = None,
    ) -> list[str]:
        _validate_module_name(module_name)
        if not re.fullmatch(r"agentqa-[a-z0-9-]+", container_name):
            raise ValueError("container_name must be an AgentQA-scoped Docker name")
        if not node_ids:
            raise ValueError("at least one pytest node ID is required")
        for node_id in node_ids:
            if not node_id.startswith("/workspace/test_generated.py::"):
                raise ValueError(f"unexpected container pytest node ID: {node_id!r}")
        workspace = workspace_dir.resolve()
        output_dir.resolve()
        memory = self.limits.memory.lower()
        tmpfs_size = self.limits.tmpfs_size.lower()
        cpu_limit = cpu_time_seconds or self.limits.cpu_time_seconds
        return [
            self.docker_binary,
            "run",
            "--rm",
            "--init",
            "--pull",
            "never",
            "--name",
            container_name,
            "--label",
            "agentqa-lite.role=untrusted-test-runner",
            "--network",
            "none",
            "--ipc",
            "none",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={tmpfs_size},mode=1777",
            "--security-opt",
            "no-new-privileges:true",
            "--cap-drop",
            "ALL",
            "--pids-limit",
            str(self.limits.pids),
            "--memory",
            memory,
            "--memory-swap",
            memory,
            "--cpus",
            str(self.limits.cpus),
            "--ulimit",
            f"cpu={cpu_limit}:{cpu_limit}",
            "--ulimit",
            "nofile=128:128",
            "--ulimit",
            "fsize=16777216:16777216",
            "--user",
            "65534:65534",
            "--workdir",
            "/workspace",
            "--mount",
            f"type=bind,src={workspace},dst=/workspace,readonly",
            "--env",
            "HOME=/tmp",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            "--env",
            "PYTHONHASHSEED=0",
            "--env",
            "AGENTQA_RESULT_STDOUT=1",
            "--entrypoint",
            "python",
            self.image,
            "-I",
            "-B",
            f"/workspace/{_RUNNER_FILENAME}",
            json.dumps(list(node_ids), separators=(",", ":")),
            f"/workspace/{module_name}.py",
            f"/tmp/{_RESULT_FILENAME}",
            "1" if collect_coverage else "0",
            str(
                max(
                    1.0,
                    float(
                        self.limits.wall_timeout_seconds
                        if cpu_time_seconds is None
                        else self.limits.wall_timeout_seconds * len(node_ids)
                    )
                    - 0.5,
                )
            ),
        ]

    def execute(
        self,
        module_source: str,
        test_source: str,
        *,
        variant: Variant,
        collect_coverage: bool = False,
        module_name: str = "target",
        support_sources: Optional[Mapping[str, str]] = None,
    ) -> list[ExecutionResult]:

        return list(
            self.execute_suite(
                module_source,
                test_source,
                variant=variant,
                collect_coverage=collect_coverage,
                module_name=module_name,
                support_sources=support_sources,
            ).results
        )

    def execute_suite(
        self,
        module_source: str,
        test_source: str,
        *,
        variant: Variant,
        collect_coverage: bool = False,
        module_name: str = "target",
        support_sources: Optional[Mapping[str, str]] = None,
    ) -> SuiteExecution:

        _validate_variant(variant)
        _validate_module_name(module_name)
        validated_support = _validate_support_sources(support_sources, module_name)
        node_ids = discover_pytest_node_ids(test_source)
        self.assert_ready()

        results: list[ExecutionResult] = []
        aggregate_coverage: Optional[CoverageMetrics] = None
        with tempfile.TemporaryDirectory(prefix="agentqa-lite-") as temp_name:
            workspace = Path(temp_name)
            _write_suite(
                workspace,
                module_source,
                test_source,
                module_name,
                validated_support,
            )
            for node_id in node_ids:
                output_dir = workspace / f"output-{uuid.uuid4().hex}"
                output_dir.mkdir(mode=0o777)
                workspace.chmod(0o755)
                output_dir.chmod(0o777)
                container_name = f"agentqa-{uuid.uuid4().hex}"
                command = self.build_command(
                    workspace_dir=workspace,
                    output_dir=output_dir,
                    node_id=node_id,
                    container_name=container_name,
                    collect_coverage=False,
                    module_name=module_name,
                )
                process = _run_process(
                    command,
                    timeout_seconds=self.limits.wall_timeout_seconds,
                    timeout_cleanup=lambda name=container_name: self._remove_container(
                        name
                    ),
                )
                process = _materialise_container_result(
                    process, output_dir / _RESULT_FILENAME
                )
                results.append(
                    _to_execution_result(
                        process,
                        result_path=output_dir / _RESULT_FILENAME,
                        node_id=node_id,
                        variant=variant,
                    )
                )

            if collect_coverage and variant == "corrected":
                covered_results: list[ExecutionResult] = []
                for result in results:
                    if result.outcome != "passed":
                        continue
                    output_dir = workspace / f"coverage-{uuid.uuid4().hex}"
                    output_dir.mkdir(mode=0o777)
                    output_dir.chmod(0o777)
                    container_name = f"agentqa-{uuid.uuid4().hex}"
                    command = self._build_command_for_nodes(
                        workspace_dir=workspace,
                        output_dir=output_dir,
                        node_ids=[f"/workspace/{result.node_id}"],
                        container_name=container_name,
                        collect_coverage=True,
                        module_name=module_name,
                        cpu_time_seconds=self.limits.cpu_time_seconds,
                    )
                    process = _run_process(
                        command,
                        timeout_seconds=self.limits.wall_timeout_seconds,
                        timeout_cleanup=lambda name=container_name: self._remove_container(
                            name
                        ),
                    )
                    process = _materialise_container_result(
                        process, output_dir / _RESULT_FILENAME
                    )
                    coverage_run = _to_execution_result(
                        process,
                        result_path=output_dir / _RESULT_FILENAME,
                        node_id=result.node_id,
                        variant=variant,
                    )
                    if coverage_run.outcome != "passed" or coverage_run.coverage is None:
                        raise SandboxExecutionError(
                            "isolated corrected-test coverage was not produced: "
                            + coverage_run.stderr.strip()
                        )
                    covered_results.append(coverage_run)
                if covered_results:
                    aggregate_coverage = combine_coverage_metrics(
                        [result.coverage for result in covered_results if result.coverage]
                    )
                    coverage_duration = {
                        result.node_id: result.duration_seconds
                        for result in covered_results
                    }
                    results = [
                        replace(
                            result,
                            coverage=aggregate_coverage,
                            duration_seconds=(
                                result.duration_seconds
                                + coverage_duration.get(result.node_id, 0.0)
                            ),
                        )
                        for result in results
                    ]
        return SuiteExecution(tuple(results), aggregate_coverage)

    def _inspect_image_id(self) -> Optional[str]:
        try:
            completed = subprocess.run(
                [
                    self.docker_binary,
                    "image",
                    "inspect",
                    "--format",
                    "{{.Id}}",
                    self.image,
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            return None
        image_id = completed.stdout.strip()
        return image_id if completed.returncode == 0 and image_id else None

    def _image_available(self) -> bool:
        return self._inspect_image_id() is not None

    def _remove_container(self, container_name: str) -> None:
        try:
            subprocess.run(
                [self.docker_binary, "rm", "-f", container_name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            pass


class TrustedLocalPytestExecutor:

    def __init__(
        self,
        *,
        allow_trusted_execution: bool = False,
        timeout_seconds: float = 10.0,
        python_executable: str = sys.executable,
    ) -> None:
        if allow_trusted_execution is not True:
            raise UnsafeLocalExecutionError(
                "trusted local execution is disabled; pass "
                "allow_trusted_execution=True only for trusted synthetic tests"
            )
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        self.python_executable = python_executable

    def identity(self) -> dict[str, Any]:
        return {
            "executor": type(self).__name__,
            "trusted_test_only": True,
            "python_executable": str(Path(self.python_executable).resolve()),
            "timeout_seconds": self.timeout_seconds,
        }

    def execute(
        self,
        module_source: str,
        test_source: str,
        *,
        variant: Variant,
        collect_coverage: bool = False,
        module_name: str = "target",
        support_sources: Optional[Mapping[str, str]] = None,
    ) -> list[ExecutionResult]:
        return list(
            self.execute_suite(
                module_source,
                test_source,
                variant=variant,
                collect_coverage=collect_coverage,
                module_name=module_name,
                support_sources=support_sources,
            ).results
        )

    def execute_suite(
        self,
        module_source: str,
        test_source: str,
        *,
        variant: Variant,
        collect_coverage: bool = False,
        module_name: str = "target",
        support_sources: Optional[Mapping[str, str]] = None,
    ) -> SuiteExecution:
        _validate_variant(variant)
        _validate_module_name(module_name)
        validated_support = _validate_support_sources(support_sources, module_name)
        node_ids = discover_pytest_node_ids(test_source)
        results: list[ExecutionResult] = []
        aggregate_coverage: Optional[CoverageMetrics] = None

        with tempfile.TemporaryDirectory(prefix="agentqa-trusted-") as temp_name:
            workspace = Path(temp_name)
            _write_suite(
                workspace,
                module_source,
                test_source,
                module_name,
                validated_support,
            )
            for node_id in node_ids:
                output_dir = workspace / f"output-{uuid.uuid4().hex}"
                output_dir.mkdir()
                result_path = output_dir / _RESULT_FILENAME
                command = [
                    self.python_executable,
                    "-B",
                    str(workspace / _RUNNER_FILENAME),
                    json.dumps([str(workspace / node_id)], separators=(",", ":")),
                    str(workspace / f"{module_name}.py"),
                    str(result_path),
                    "0",
                    str(max(1.0, self.timeout_seconds - 0.5)),
                ]
                process = _run_process(command, timeout_seconds=self.timeout_seconds)
                results.append(
                    _to_execution_result(
                        process,
                        result_path=result_path,
                        node_id=node_id,
                        variant=variant,
                    )
                )

            if collect_coverage and variant == "corrected":
                covered_results: list[ExecutionResult] = []
                for result in results:
                    if result.outcome != "passed":
                        continue
                    output_dir = workspace / f"coverage-{uuid.uuid4().hex}"
                    output_dir.mkdir()
                    result_path = output_dir / _RESULT_FILENAME
                    command = [
                        self.python_executable,
                        "-B",
                        str(workspace / _RUNNER_FILENAME),
                        json.dumps(
                            [str(workspace / result.node_id)],
                            separators=(",", ":"),
                        ),
                        str(workspace / f"{module_name}.py"),
                        str(result_path),
                        "1",
                        str(max(1.0, self.timeout_seconds - 0.5)),
                    ]
                    process = _run_process(
                        command,
                        timeout_seconds=self.timeout_seconds,
                    )
                    coverage_run = _to_execution_result(
                        process,
                        result_path=result_path,
                        node_id=result.node_id,
                        variant=variant,
                    )
                    if coverage_run.outcome != "passed" or coverage_run.coverage is None:
                        raise SandboxExecutionError(
                            "isolated corrected-test coverage was not produced: "
                            + coverage_run.stderr.strip()
                        )
                    covered_results.append(coverage_run)
                if covered_results:
                    aggregate_coverage = combine_coverage_metrics(
                        [result.coverage for result in covered_results if result.coverage]
                    )
                    coverage_duration = {
                        result.node_id: result.duration_seconds
                        for result in covered_results
                    }
                    results = [
                        replace(
                            result,
                            coverage=aggregate_coverage,
                            duration_seconds=(
                                result.duration_seconds
                                + coverage_duration.get(result.node_id, 0.0)
                            ),
                        )
                        for result in results
                    ]

        return SuiteExecution(tuple(results), aggregate_coverage)


def _validate_variant(variant: str) -> None:
    if variant not in {"buggy", "corrected"}:
        raise ValueError("variant must be 'buggy' or 'corrected'")


def _validate_module_name(module_name: str) -> None:
    if not _VALID_MODULE_NAME.fullmatch(module_name):
        raise ValueError("module_name must be one plain Python identifier")
    if module_name in {_TEST_FILENAME.removesuffix(".py"), "_agentqa_runner"}:
        raise ValueError(f"reserved module_name: {module_name!r}")


def _validate_support_sources(
    support_sources: Optional[Mapping[str, str]], module_name: str
) -> dict[str, str]:
    if support_sources is None:
        return {}
    validated: dict[str, str] = {}
    reserved = {
        _TEST_FILENAME,
        _RUNNER_FILENAME,
        f"{module_name}.py",
        "conftest.py",
    }
    for filename, source in support_sources.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("support source names must be plain .py basenames")
        if not filename.endswith(".py"):
            raise ValueError("support source names must end in .py")
        stem = filename[:-3]
        if not _VALID_MODULE_NAME.fullmatch(stem) or filename in reserved:
            raise ValueError(f"invalid or reserved support source name: {filename!r}")
        if not isinstance(source, str):
            raise TypeError("support source values must be strings")
        validated[filename] = source
    return validated


def _write_suite(
    workspace: Path,
    module_source: str,
    test_source: str,
    module_name: str,
    support_sources: Mapping[str, str],
) -> None:
    files = {
        workspace / f"{module_name}.py": module_source,
        workspace / _TEST_FILENAME: test_source,
        workspace / _RUNNER_FILENAME: _CONTAINER_RUNNER,
    }
    files.update({workspace / name: source for name, source in support_sources.items()})
    for path, content in files.items():
        path.write_text(content, encoding="utf-8")
        path.chmod(0o444)


def _run_process(
    command: Sequence[str],
    *,
    timeout_seconds: float,
    timeout_cleanup: Optional[Any] = None,
) -> _ProcessResult:
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
    except FileNotFoundError as exc:
        raise SandboxExecutionError(f"executor command was not found: {command[0]}") from exc
    except OSError as exc:
        raise SandboxExecutionError(f"could not launch sandbox executor: {exc}") from exc

    captured: dict[str, str] = {}
    threads = [
        threading.Thread(
            target=_drain_bounded,
            args=(process.stdout, captured, "stdout"),
            daemon=True,
        ),
        threading.Thread(
            target=_drain_bounded,
            args=(process.stderr, captured, "stderr"),
            daemon=True,
        ),
    ]
    for thread in threads:
        thread.start()

    timed_out = False
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process(process)
        if timeout_cleanup is not None:
            timeout_cleanup()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - SIGKILL should win
            _terminate_process(process)
            process.wait()
    finally:
        for thread in threads:
            thread.join(timeout=5)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    return _ProcessResult(
        None if timed_out else process.returncode,
        captured.get("stdout", ""),
        captured.get("stderr", ""),
        time.monotonic() - started,
        timed_out,
    )


def _drain_bounded(
    stream: Any,
    destination: dict[str, str],
    key: str,
    max_bytes: int = _MAX_CAPTURE_BYTES,
) -> None:

    if stream is None:
        destination[key] = ""
        return
    tail = bytearray()
    dropped = 0
    while True:
        chunk = stream.read(64 * 1024)
        if not chunk:
            break
        if len(chunk) >= max_bytes:
            dropped += len(tail) + len(chunk) - max_bytes
            tail = bytearray(chunk[-max_bytes:])
            continue
        tail.extend(chunk)
        overflow = len(tail) - max_bytes
        if overflow > 0:
            del tail[:overflow]
            dropped += overflow
    decoded = bytes(tail).decode("utf-8", errors="replace")
    if dropped:
        decoded = f"[... {dropped} output bytes truncated ...]\n" + decoded
    destination[key] = decoded


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except (OSError, ProcessLookupError):
            pass
    try:
        process.kill()
    except OSError:
        pass


def _materialise_container_result(
    process: _ProcessResult, result_path: Path
) -> _ProcessResult:

    if process.timed_out or _RESULT_SENTINEL not in process.stdout:
        return process
    visible_stdout, encoded = process.stdout.rsplit(_RESULT_SENTINEL, 1)
    try:
        payload = json.loads(encoded.strip())
    except json.JSONDecodeError as exc:
        raise SandboxExecutionError(
            "sandbox supervisor emitted malformed result metadata"
        ) from exc
    if not isinstance(payload, dict):
        raise SandboxExecutionError("sandbox result metadata must be an object")
    result_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return replace(process, stdout=visible_stdout.rstrip("\n") + "\n")


def _to_execution_result(
    process: _ProcessResult,
    *,
    result_path: Path,
    node_id: str,
    variant: Variant,
) -> ExecutionResult:
    if process.timed_out:
        timeout_note = "test exceeded the executor wall-time limit"
        stderr = _append_diagnostic(process.stderr, timeout_note)
        return ExecutionResult(
            node_id=node_id,
            variant=variant,
            outcome="timeout",
            stdout=process.stdout,
            stderr=stderr,
            duration_seconds=process.duration_seconds,
            return_code=None,
        )

    if not result_path.is_file() and process.return_code in {124, 137, 143}:
        return ExecutionResult(
            node_id=node_id,
            variant=variant,
            outcome="timeout",
            stdout=process.stdout,
            stderr=_append_diagnostic(
                process.stderr, "sandbox terminated after reaching a resource limit"
            ),
            duration_seconds=process.duration_seconds,
            return_code=process.return_code,
        )
    if not result_path.is_file():
        detail = process.stderr.strip() or process.stdout.strip() or "no diagnostic output"
        raise SandboxExecutionError(
            f"sandbox runner did not produce {_RESULT_FILENAME}: {detail}"
        )
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SandboxExecutionError("sandbox runner produced invalid result metadata") from exc

    pytest_code = payload.get("pytest_return_code")
    if isinstance(pytest_code, bool) or not isinstance(pytest_code, int):
        raise SandboxExecutionError("sandbox result has no integer pytest return code")
    reported_outcome = payload.get("outcome")
    if reported_outcome in {"passed", "failed", "invalid", "timeout"}:
        outcome: Outcome = reported_outcome
    elif pytest_code == 0:
        outcome = "passed"
    elif pytest_code == 1:
        outcome = "failed"
    else:
        outcome = "invalid"

    stderr = process.stderr
    runner_error = payload.get("runner_error")
    if runner_error:
        stderr = _append_diagnostic(stderr, f"sandbox runner: {runner_error}")
    coverage_error = payload.get("coverage_error")
    if coverage_error:
        stderr = _append_diagnostic(stderr, f"coverage: {coverage_error}")
    coverage = _coverage_from_payload(payload.get("coverage"))

    return ExecutionResult(
        node_id=node_id,
        variant=variant,
        outcome=outcome,
        stdout=process.stdout,
        stderr=stderr,
        duration_seconds=process.duration_seconds,
        return_code=pytest_code,
        coverage=coverage,
    )


def _append_diagnostic(existing: str, diagnostic: str) -> str:
    if not existing:
        return diagnostic + "\n"
    separator = "" if existing.endswith("\n") else "\n"
    return f"{existing}{separator}{diagnostic}\n"


def _coverage_from_payload(payload: Any) -> Optional[CoverageMetrics]:
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise SandboxExecutionError("coverage metadata must be an object")
    try:
        missing_branches = tuple(
            (int(branch[0]), int(branch[1]))
            for branch in payload.get("missing_branches", [])
        )
        return CoverageMetrics(
            covered_lines=int(payload["covered_lines"]),
            total_lines=int(payload["total_lines"]),
            covered_branches=int(payload["covered_branches"]),
            total_branches=int(payload["total_branches"]),
            missing_lines=tuple(int(line) for line in payload.get("missing_lines", [])),
            missing_branches=missing_branches,
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise SandboxExecutionError("coverage metadata is malformed") from exc


_CONTAINER_RUNNER = r'''from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def write_result(path, payload):
    encoded = json.dumps(payload, sort_keys=True)
    if os.environ.get("AGENTQA_RESULT_STDOUT") == "1":
        sys.stdout.write("\n__AGENTQA_LITE_RESULT__=" + encoded + "\n")
        sys.stdout.flush()
    else:
        Path(path).write_text(encoded, encoding="utf-8")


def main():
    if len(sys.argv) != 6:
        raise SystemExit(
            "runner expects NODE_IDS_JSON TARGET RESULT COVERAGE_FLAG TIMEOUT_SECONDS"
        )
    node_ids_json, target_file, result_file, coverage_flag, timeout_text = sys.argv[1:]
    collect_coverage = coverage_flag == "1"
    payload = {"pytest_return_code": 4, "coverage": None}

    try:
        child_timeout = float(timeout_text)
        if child_timeout <= 0:
            raise ValueError("timeout must be positive")
    except Exception as exc:
        payload["runner_error"] = "invalid child timeout: " + repr(exc)
        write_result(result_file, payload)
        return

    try:
        node_ids = json.loads(node_ids_json)
        if not isinstance(node_ids, list) or not node_ids:
            raise ValueError("node list must be non-empty")
        if not all(isinstance(node_id, str) for node_id in node_ids):
            raise ValueError("every node ID must be a string")
    except Exception as exc:
        payload["runner_error"] = "invalid node list: " + repr(exc)
        write_result(result_file, payload)
        return

    try:
        import pytest  # noqa: F401
    except Exception as exc:
        payload["runner_error"] = "pytest is unavailable: " + repr(exc)
        write_result(result_file, payload)
        return

    if collect_coverage:
        try:
            import coverage  # noqa: F401
        except Exception as exc:
            payload["runner_error"] = "coverage.py is unavailable: " + repr(exc)
            write_result(result_file, payload)
            return

    pytest_args = [
        *node_ids,
        "-q",
        "--tb=short",
        "--disable-warnings",
        "-p",
        "no:cacheprovider",
    ]
    junit_file = str(Path(result_file).with_name("junit.xml"))
    pytest_args.append("--junitxml=" + junit_file)
    if collect_coverage:
        data_file = str(Path(result_file).with_name(".agentqa-coverage"))
        command = [
            sys.executable,
            "-B",
            "-m",
            "coverage",
            "run",
            "--branch",
            "--data-file=" + data_file,
            "--include=" + target_file,
            "-m",
            "pytest",
            *pytest_args,
        ]
    else:
        data_file = None
        command = [sys.executable, "-B", "-m", "pytest", *pytest_args]

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    try:
        completed = subprocess.run(
            command,
            cwd=str(Path(target_file).parent),
            capture_output=True,
            text=True,
            errors="replace",
            env=env,
            timeout=child_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        sys.stdout.write((exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        sys.stderr.write((exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        payload["pytest_return_code"] = 124
        payload["outcome"] = "timeout"
        write_result(result_file, payload)
        return
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    payload["pytest_return_code"] = completed.returncode

    if completed.returncode < 0 or completed.returncode in (124, 137, 143):
        payload["outcome"] = "timeout"
    else:
        try:
            root = ET.parse(junit_file).getroot()
            suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
            counts = {
                key: sum(int(suite.attrib.get(key, "0")) for suite in suites)
                for key in ("tests", "failures", "errors", "skipped")
            }
            if counts["errors"] or counts["skipped"] or counts["tests"] == 0:
                payload["outcome"] = "invalid"
            elif counts["failures"]:
                payload["outcome"] = "failed"
            elif completed.returncode == 0:
                payload["outcome"] = "passed"
            else:
                payload["outcome"] = "invalid"
        except Exception as exc:
            payload["outcome"] = "invalid"
            payload["runner_error"] = (
                "could not classify pytest JUnit output: " + repr(exc)
            )

    if collect_coverage:
        try:
            from coverage import Coverage

            report_file = str(Path(result_file).with_name("coverage.json"))
            cov = Coverage(data_file=data_file)
            cov.load()
            cov.json_report(morfs=[target_file], outfile=report_file, pretty_print=False)
            report = json.loads(Path(report_file).read_text(encoding="utf-8"))
            files = report.get("files", {})
            if len(files) != 1:
                raise RuntimeError("coverage report did not contain exactly one target")
            file_report = next(iter(files.values()))
            summary = file_report["summary"]
            payload["coverage"] = {
                "covered_lines": summary["covered_lines"],
                "total_lines": summary["num_statements"],
                "covered_branches": summary.get("covered_branches", 0),
                "total_branches": summary.get("num_branches", 0),
                "missing_lines": file_report.get("missing_lines", []),
                "missing_branches": file_report.get("missing_branches", []),
            }
        except Exception as exc:
            payload["coverage_error"] = repr(exc)

    write_result(result_file, payload)


if __name__ == "__main__":
    main()
'''


__all__ = [
    "CoverageMetrics",
    "DEFAULT_RUNNER_IMAGE",
    "DockerAvailability",
    "DockerImageUnavailableError",
    "DockerLimits",
    "DockerPytestExecutor",
    "DockerUnavailableError",
    "ExecutionResult",
    "InvalidGeneratedTestsError",
    "NoTestFunctionsError",
    "SandboxError",
    "SandboxExecutionError",
    "SuiteExecution",
    "TestExecutionResult",
    "TrustedLocalPytestExecutor",
    "UnsafeLocalExecutionError",
    "check_docker_availability",
    "discover_pytest_node_ids",
    "docker_available",
]
