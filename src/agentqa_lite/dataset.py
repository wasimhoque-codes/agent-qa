from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import (
    BenchmarkTask,
    Exclusion,
    TaskManifest,
    ValidationEvidence,
)

_EXCLUDED_STEMS = {"node"}
_DISALLOWED_IMPORTS = {
    "asyncio",
    "ftplib",
    "http",
    "random",
    "requests",
    "secrets",
    "socket",
    "subprocess",
    "time",
    "urllib",
}


class ManifestError(ValueError):
    """Raised when a frozen task manifest or its benchmark files have drifted."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(payload.encode("utf-8"))


def dependency_lock_hash() -> str:
    lock = Path(__file__).resolve().parents[2] / "requirements.lock"
    if not lock.is_file():
        raise ManifestError("requirements.lock is required for benchmark preparation")
    return sha256_file(lock)


def eligibility_implementation_hash() -> str:
    digest = hashlib.sha256()
    for filename in ("dataset.py", "models.py"):
        path = Path(__file__).resolve().parent / filename
        digest.update(filename.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_commit(root: Path, *, require_clean: bool = True) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    commit = completed.stdout.strip()
    if completed.returncode != 0 or not commit:
        raise ManifestError(
            "QuixBugs must be a Git checkout with a resolvable commit before freezing"
        )
    if require_clean:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if status.returncode != 0:
            raise ManifestError("could not verify that the QuixBugs checkout is clean")
        if status.stdout.strip():
            changed = ", ".join(
                line[3:] for line in status.stdout.splitlines()[:5] if len(line) > 3
            )
            raise ManifestError(
                "QuixBugs checkout has tracked or untracked changes; freeze a clean "
                f"commit first ({changed or 'working tree is dirty'})"
            )
    return commit


def _top_level_specification(tree: ast.Module) -> str:
    parts = [
        node.value.value.strip()
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and node.value.value.strip()
    ]
    return "\n\n".join(parts)


def _imports(tree: ast.Module) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _import_check(
    path: Path,
    timeout_seconds: float,
    *,
    support_dir: Path | None = None,
) -> tuple[bool, str]:
    support_setup = (
        f"sys.path.insert(0, {str(support_dir)!r}); " if support_dir else ""
    )
    snippet = (
        "import importlib.util, pathlib, sys; "
        f"p=pathlib.Path({str(path)!r}); "
        "sys.path.insert(0, str(p.parent)); "
        + support_setup
        + "s=importlib.util.spec_from_file_location('agentqa_prepare_target', p); "
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m)"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-B", "-c", snippet],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False, "import timed out"
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        return False, f"import failed: {detail[-1] if detail else 'unknown error'}"
    return True, "passed"


def _benchmark_test(
    root: Path,
    test_path: Path,
    *,
    corrected: bool,
    timeout_seconds: float,
) -> tuple[str, float]:
    command = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "--disable-warnings",
        "--tb=no",
        "-p",
        "no:cacheprovider",
    ]
    if corrected:
        command.append("--correct")
    command.append(test_path.relative_to(root).as_posix())
    started = time.monotonic()
    controlled_env = os.environ.copy()
    controlled_env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    controlled_env["PYTHONDONTWRITEBYTECODE"] = "1"
    controlled_env["PYTHONHASHSEED"] = "0"
    for variable in (
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONWARNINGS",
        "COVERAGE_PROCESS_START",
        "COVERAGE_FILE",
    ):
        controlled_env.pop(variable, None)
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            env=controlled_env,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return "timeout", time.monotonic() - started
    outcome = "passed" if completed.returncode == 0 else "failed"
    return outcome, time.monotonic() - started


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def prepare_quixbugs_manifest(
    benchmark_root: Path,
    output_path: Path,
    *,
    timeout_seconds: float = 12.0,
    validate_benchmark_tests: bool = True,
) -> TaskManifest:

    root = benchmark_root.expanduser().resolve()
    buggy_dir = root / "python_programs"
    corrected_dir = root / "correct_python_programs"
    tests_dir = root / "python_testcases"
    for required in (buggy_dir, corrected_dir, tests_dir):
        if not required.is_dir():
            raise FileNotFoundError(f"missing QuixBugs directory: {required}")

    tasks: list[BenchmarkTask] = []
    exclusions: list[Exclusion] = []

    benchmark_commit = _git_commit(root)
    discovered_paths = sorted(buggy_dir.glob("*.py"))
    module_paths: list[Path] = []
    for path in discovered_paths:
        if path.stem in _EXCLUDED_STEMS:
            exclusions.append(
                Exclusion(
                    task_id=path.stem,
                    reasons=["mechanical support module; not a benchmark program"],
                )
            )
        elif path.stem.endswith("_test") or path.stem == "__init__":
            exclusions.append(
                Exclusion(
                    task_id=path.stem,
                    reasons=["mechanical non-program Python file"],
                )
            )
        else:
            module_paths.append(path)
    for buggy_path in module_paths:
        task_id = buggy_path.stem
        corrected_path = corrected_dir / buggy_path.name
        test_path = tests_dir / f"test_{task_id}.py"
        reasons: list[str] = []
        if not corrected_path.is_file():
            reasons.append("missing corrected implementation")
        if not test_path.is_file():
            reasons.append("missing supplied benchmark test")
        if reasons:
            exclusions.append(Exclusion(task_id=task_id, reasons=reasons))
            continue

        try:
            buggy_tree = ast.parse(buggy_path.read_text(encoding="utf-8"))
            corrected_tree = ast.parse(corrected_path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError) as exc:
            exclusions.append(Exclusion(task_id=task_id, reasons=[f"parse failed: {exc}"]))
            continue

        buggy_functions = {
            node.name for node in buggy_tree.body if isinstance(node, ast.FunctionDef)
        }
        corrected_functions = {
            node.name for node in corrected_tree.body if isinstance(node, ast.FunctionDef)
        }
        if task_id not in buggy_functions or task_id not in corrected_functions:
            reasons.append("expected public function is not defined in both versions")

        specification = _top_level_specification(buggy_tree)
        if not specification:
            reasons.append("missing understandable natural-language specification")

        imports = _imports(buggy_tree) | _imports(corrected_tree)
        disallowed = sorted(imports & _DISALLOWED_IMPORTS)
        third_party = sorted(
            name
            for name in imports
            if name not in sys.stdlib_module_names and name not in {"node"}
        )
        if disallowed:
            reasons.append(f"nondeterministic or external-service imports: {', '.join(disallowed)}")
        if third_party:
            reasons.append(f"third-party imports: {', '.join(third_party)}")

        buggy_imported, buggy_import_detail = _import_check(
            buggy_path, timeout_seconds, support_dir=buggy_dir
        )
        correct_imported, correct_import_detail = _import_check(
            corrected_path, timeout_seconds, support_dir=buggy_dir
        )
        if not buggy_imported:
            reasons.append(f"buggy {buggy_import_detail}")
        if not correct_imported:
            reasons.append(f"corrected {correct_import_detail}")

        started = time.monotonic()
        if validate_benchmark_tests and not reasons:
            corrected_outcome, _ = _benchmark_test(
                root, test_path, corrected=True, timeout_seconds=timeout_seconds
            )
            buggy_outcome, _ = _benchmark_test(
                root, test_path, corrected=False, timeout_seconds=timeout_seconds
            )
        else:
            corrected_outcome = "not_run"
            buggy_outcome = "not_run"
        difference = (
            corrected_outcome == "passed" and buggy_outcome in {"failed", "timeout"}
        )
        if validate_benchmark_tests and not difference:
            reasons.append(
                "supplied tests did not demonstrate a buggy/corrected behavioural difference"
            )

        if reasons:
            exclusions.append(Exclusion(task_id=task_id, reasons=reasons))
            continue

        support_paths: list[Path] = []
        for imported_name in sorted(imports):
            helper_path = buggy_dir / f"{imported_name}.py"
            if helper_path.is_file():
                support_paths.append(helper_path)
        test_tree = ast.parse(test_path.read_text(encoding="utf-8"))
        for imported_name in sorted(_imports(test_tree)):
            helper_path = buggy_dir / f"{imported_name}.py"
            if helper_path.is_file() and helper_path not in support_paths:
                support_paths.append(helper_path)

        tasks.append(
            BenchmarkTask(
                task_id=task_id,
                function_name=task_id,
                buggy_path=_relative(root, buggy_path),
                corrected_path=_relative(root, corrected_path),
                benchmark_test_path=_relative(root, test_path),
                support_paths=[_relative(root, path) for path in support_paths],
                specification=specification,
                buggy_sha256=sha256_file(buggy_path),
                corrected_sha256=sha256_file(corrected_path),
                test_sha256=sha256_file(test_path),
                support_sha256={
                    _relative(root, path): sha256_file(path) for path in support_paths
                },
                validation=ValidationEvidence(
                    buggy_outcome=buggy_outcome,
                    corrected_outcome=corrected_outcome,
                    difference_demonstrated=difference,
                    duration_seconds=time.monotonic() - started,
                ),
            )
        )

    manifest = TaskManifest(
        benchmark_commit=benchmark_commit,
        benchmark_root_hint=root.as_posix(),
        prepared_at=datetime.now(timezone.utc).isoformat(),
        python_version=sys.version.split()[0],
        preparation_command="agentqa-lite prepare",
        preparation_timeout_seconds=timeout_seconds,
        benchmark_tests_validated=validate_benchmark_tests,
        eligibility_rules_version="1.0.0",
        dependency_lock_hash=dependency_lock_hash(),
        eligibility_implementation_hash=eligibility_implementation_hash(),
        tasks=tasks,
        exclusions=exclusions,
    )
    payload = manifest.model_dump(mode="json")
    payload["manifest_hash"] = ""
    manifest.manifest_hash = canonical_hash(payload)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_manifest(path: Path) -> TaskManifest:
    manifest = TaskManifest.model_validate_json(path.read_text(encoding="utf-8"))
    payload = manifest.model_dump(mode="json")
    expected = payload.pop("manifest_hash")
    payload["manifest_hash"] = ""
    actual = canonical_hash(payload)
    if actual != expected:
        raise ManifestError(f"manifest hash mismatch: expected {expected}, calculated {actual}")
    return manifest


def verify_task_files(manifest: TaskManifest, benchmark_root: Path) -> None:
    root = benchmark_root.expanduser().resolve()
    if manifest.dependency_lock_hash != dependency_lock_hash():
        raise ManifestError(
            "requirements.lock changed since benchmark preparation; re-run prepare"
        )
    if manifest.eligibility_implementation_hash != eligibility_implementation_hash():
        raise ManifestError(
            "eligibility implementation changed since benchmark preparation; re-run prepare"
        )
    current_commit = _git_commit(root)
    if current_commit != manifest.benchmark_commit:
        raise ManifestError(
            "QuixBugs commit changed: expected "
            f"{manifest.benchmark_commit}, found {current_commit}"
        )
    for task in manifest.tasks:
        checks = {
            task.buggy_path: task.buggy_sha256,
            task.corrected_path: task.corrected_sha256,
            task.benchmark_test_path: task.test_sha256,
            **task.support_sha256,
        }
        for relative, expected in checks.items():
            path = root / relative
            if not path.is_file():
                raise ManifestError(f"frozen benchmark file is missing: {path}")
            actual = sha256_file(path)
            if actual != expected:
                raise ManifestError(f"frozen benchmark file changed: {path}")
