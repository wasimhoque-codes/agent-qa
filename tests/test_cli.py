from typer.testing import CliRunner

from agentqa_lite.cli import app


runner = CliRunner()


def test_cli_exposes_exact_three_workflow_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "prepare" in result.stdout
    assert "run" in result.stdout
    assert "analyse" in result.stdout


def test_run_rejects_budget_above_frozen_ceiling_before_side_effects(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    result = runner.invoke(
        app,
        ["run", "--manifest", str(missing), "--budget-usd", "15.01"],
    )
    assert result.exit_code == 2
    assert "cannot exceed" in result.stderr


def test_analyse_rejects_explicit_missing_call_ledger(tmp_path) -> None:
    records = tmp_path / "runs.jsonl"
    records.write_text("", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "analyse",
            "--records",
            str(records),
            "--calls",
            str(tmp_path / "missing-calls.jsonl"),
        ],
    )
    assert result.exit_code == 2
    assert "call ledger does not exist" in result.stderr
