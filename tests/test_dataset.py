import json
import subprocess

import pytest

from agentqa_lite.dataset import (
    ManifestError,
    load_manifest,
    prepare_quixbugs_manifest,
    verify_task_files,
)


def _fake_quixbugs(root) -> None:
    (root / "python_programs").mkdir(parents=True)
    (root / "correct_python_programs").mkdir()
    (root / "python_testcases").mkdir()
    (root / "python_programs" / "double.py").write_text(
        "def double(value):\n    return value\n\n'''Return two times value.'''\n",
        encoding="utf-8",
    )
    (root / "correct_python_programs" / "double.py").write_text(
        "def double(value):\n    return value * 2\n", encoding="utf-8"
    )
    (root / "python_testcases" / "test_double.py").write_text(
        "def test_double():\n    assert True\n", encoding="utf-8"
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
            "synthetic benchmark",
        ],
        cwd=root,
        check=True,
    )


def test_prepare_freezes_paths_specs_and_hashes(tmp_path) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    output = tmp_path / "manifest.json"
    manifest = prepare_quixbugs_manifest(
        root, output, validate_benchmark_tests=False
    )
    loaded = load_manifest(output)
    assert loaded.manifest_hash == manifest.manifest_hash
    assert [task.task_id for task in loaded.tasks] == ["double"]
    assert loaded.tasks[0].specification == "Return two times value."
    assert "correct_python_programs/double.py" == loaded.tasks[0].corrected_path
    verify_task_files(loaded, root)


def test_manifest_tampering_is_detected(tmp_path) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    output = tmp_path / "manifest.json"
    prepare_quixbugs_manifest(root, output, validate_benchmark_tests=False)
    payload = json.loads(output.read_text())
    payload["tasks"][0]["specification"] = "tampered"
    output.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ManifestError, match="hash mismatch"):
        load_manifest(output)


def test_prepare_rejects_dirty_checkout_and_records_mechanical_exclusions(
    tmp_path,
) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="checkout has tracked or untracked"):
        prepare_quixbugs_manifest(
            root, tmp_path / "dirty.json", validate_benchmark_tests=False
        )

    (root / "untracked.txt").unlink()
    (root / "python_programs" / "node.py").write_text(
        "class Node:\n    pass\n", encoding="utf-8"
    )
    (root / "python_programs" / "helper_test.py").write_text(
        "# non-program helper\n", encoding="utf-8"
    )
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
            "add mechanical files",
        ],
        cwd=root,
        check=True,
    )
    manifest = prepare_quixbugs_manifest(
        root, tmp_path / "manifest.json", validate_benchmark_tests=False
    )
    reasons = {item.task_id: item.reasons for item in manifest.exclusions}
    assert "mechanical support module" in reasons["node"][0]
    assert "mechanical non-program" in reasons["helper_test"][0]


def test_run_verification_rejects_commit_or_worktree_drift(tmp_path) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    output = tmp_path / "manifest.json"
    manifest = prepare_quixbugs_manifest(
        root, output, validate_benchmark_tests=False
    )
    (root / "untracked.txt").write_text("drift\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="checkout has tracked or untracked"):
        verify_task_files(manifest, root)


def test_prepare_import_check_allows_frozen_sibling_support_module(tmp_path) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    (root / "python_programs" / "node.py").write_text(
        "class Node:\n    pass\n", encoding="utf-8"
    )
    for directory in ("python_programs", "correct_python_programs"):
        (root / directory / "uses_node.py").write_text(
            "from node import Node\n\n"
            "def uses_node(value):\n    return isinstance(value, Node)\n\n"
            "'''Return whether value is a Node.'''\n",
            encoding="utf-8",
        )
    (root / "python_testcases" / "test_uses_node.py").write_text(
        "def test_uses_node():\n    assert True\n", encoding="utf-8"
    )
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
            "add sibling support task",
        ],
        cwd=root,
        check=True,
    )
    manifest = prepare_quixbugs_manifest(
        root, tmp_path / "manifest.json", validate_benchmark_tests=False
    )
    task = next(task for task in manifest.tasks if task.task_id == "uses_node")
    assert task.support_paths == ["python_programs/node.py"]


def test_benchmark_validation_ignores_host_pytest_addopts(tmp_path, monkeypatch) -> None:
    root = tmp_path / "QuixBugs"
    _fake_quixbugs(root)
    (root / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--correct', action='store_true')\n",
        encoding="utf-8",
    )
    (root / "python_testcases" / "test_double.py").write_text(
        "def test_double(request):\n"
        "    assert request.config.getoption('--correct')\n",
        encoding="utf-8",
    )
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
            "make benchmark test differential",
        ],
        cwd=root,
        check=True,
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    manifest = prepare_quixbugs_manifest(root, tmp_path / "manifest.json")
    assert [task.task_id for task in manifest.tasks] == ["double"]
