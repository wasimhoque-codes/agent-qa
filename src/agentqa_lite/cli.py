from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import typer

from .config import (
    DEFAULT_BUDGET_USD,
    DEFAULT_REPLICATES,
    DEFAULT_RETRY_CAP,
    SELECTED_PYTHON_VERSION,
)
from .dataset import load_manifest, prepare_quixbugs_manifest
from .experiment import ExperimentRunner, verify_locked_dependencies
from .openai_client import OpenAIModelClient
from .records import AppendOnlyJSONL
from .sandbox import DEFAULT_RUNNER_IMAGE, DockerLimits, DockerPytestExecutor, SandboxError

app = typer.Typer(
    name="agentqa-lite",
    help="Run the reproducible AgentQA-Lite master's study.",
    no_args_is_help=True,
    add_completion=False,
)


def _abort(message: str, code: int = 2) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=code)


def _require_selected_python() -> None:
    current = sys.version_info[:3]
    if current != SELECTED_PYTHON_VERSION:
        expected = ".".join(str(part) for part in SELECTED_PYTHON_VERSION)
        actual = ".".join(str(part) for part in current)
        _abort(
            f"the frozen study requires Python {expected}; current interpreter is {actual}"
        )


@app.command()
def prepare(
    quixbugs_dir: Path = typer.Option(
        Path("data/QuixBugs"),
        "--quixbugs-dir",
        help="Path to a clean QuixBugs checkout at a resolvable commit.",
    ),
    output: Path = typer.Option(
        Path("data/task_manifest.json"),
        "--output",
        help="Frozen manifest destination.",
    ),
    timeout_seconds: float = typer.Option(
        12.0,
        "--timeout-seconds",
        min=1.0,
        help="Per-import and per-benchmark-test wall-time limit.",
    ),
) -> None:

    _require_selected_python()
    try:
        verify_locked_dependencies()
        manifest = prepare_quixbugs_manifest(
            quixbugs_dir,
            output,
            timeout_seconds=timeout_seconds,
            validate_benchmark_tests=True,
        )
    except Exception as exc:
        _abort(str(exc))
    typer.echo(f"Prepared {len(manifest.tasks)} eligible task(s).")
    typer.echo(f"Recorded {len(manifest.exclusions)} exclusion(s).")
    typer.echo(f"Manifest hash: {manifest.manifest_hash}")
    typer.echo(f"Wrote: {output.resolve()}")


@app.command(name="run")
def run_experiment(
    manifest_path: Path = typer.Option(
        Path("data/task_manifest.json"),
        "--manifest",
        help="Frozen task manifest produced by prepare.",
    ),
    quixbugs_dir: Optional[Path] = typer.Option(
        None,
        "--quixbugs-dir",
        help="Benchmark root; defaults to the manifest's preparation path.",
    ),
    output_dir: Path = typer.Option(
        Path("data/results"),
        "--output-dir",
        help="Append-only API and suite record directory.",
    ),
    project_calls: Path = typer.Option(
        Path("data/project_calls.jsonl"),
        "--project-calls",
        help="Project-global call ledger used for the $15 and 650-event hard stops.",
    ),
    replicates: int = typer.Option(
        DEFAULT_REPLICATES,
        "--replicates",
        min=1,
        max=DEFAULT_REPLICATES,
        help="Repetitions per eligible program (the frozen study uses 3).",
    ),
    budget_usd: float = typer.Option(
        DEFAULT_BUDGET_USD,
        "--budget-usd",
        min=0.01,
        help="Application spend stop; cannot exceed the study's $15 ceiling.",
    ),
    runner_image: str = typer.Option(
        DEFAULT_RUNNER_IMAGE,
        "--runner-image",
        help="Pre-built hardened pytest runner image.",
    ),
    test_timeout_seconds: float = typer.Option(
        10.0,
        "--test-timeout-seconds",
        min=1.0,
        max=60.0,
        help="Wall-time limit for each generated test container.",
    ),
) -> None:

    if budget_usd > DEFAULT_BUDGET_USD:
        _abort(
            f"--budget-usd cannot exceed the frozen ${DEFAULT_BUDGET_USD:.2f} hard ceiling"
        )
    _require_selected_python()
    if not manifest_path.is_file():
        _abort(f"manifest does not exist: {manifest_path}")
    try:
        manifest = load_manifest(manifest_path)
    except Exception as exc:
        _abort(str(exc))
    root = (quixbugs_dir or Path(manifest.benchmark_root_hint)).expanduser().resolve()
    executor = DockerPytestExecutor(
        image=runner_image,
        limits=DockerLimits(wall_timeout_seconds=test_timeout_seconds),
    )

    try:
        executor.assert_ready()
    except SandboxError as exc:
        _abort(str(exc))
    if not os.environ.get("OPENAI_API_KEY"):
        _abort("OPENAI_API_KEY is not set")

    output_dir.mkdir(parents=True, exist_ok=True)
    call_store = AppendOnlyJSONL(project_calls)
    result_store = AppendOnlyJSONL(output_dir / "runs.jsonl")
    model_client = OpenAIModelClient(
        call_store=call_store,
        budget_usd=budget_usd,
        retry_cap=DEFAULT_RETRY_CAP,

        max_attempts=1,
    )
    try:
        runner = ExperimentRunner(
            manifest=manifest,
            benchmark_root=root,
            executor=executor,
            model_client=model_client,
            result_store=result_store,
        )
        summary = runner.run(replicates=replicates)
    except Exception as exc:
        _abort(str(exc), code=1)
    typer.echo(f"Run ID: {summary['run_id']}")
    typer.echo(
        f"Completed {summary['completed_task_repetitions']} task/repetition pair(s); "
        f"skipped {summary['skipped_task_repetitions']} already complete."
    )
    typer.echo(f"Call ledger: {project_calls.resolve()}")
    typer.echo(f"Suite records: {(output_dir / 'runs.jsonl').resolve()}")


@app.command()
def analyse(
    records: Path = typer.Option(
        Path("data/results/runs.jsonl"),
        "--records",
        help="Suite-level append-only JSONL records.",
    ),
    manifest_path: Path = typer.Option(
        Path("data/task_manifest.json"),
        "--manifest",
        help="Frozen manifest used to verify every eligible task is complete.",
    ),
    output_dir: Path = typer.Option(
        Path("analysis"), "--output-dir", help="Offline analysis bundle directory."
    ),
    calls: Optional[Path] = typer.Option(
        Path("data/project_calls.jsonl"),
        "--calls",
        help=(
            "API call ledger for authoritative error/abandoned-attempt accounting; "
            "use the same project-global path supplied to run."
        ),
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        help="Select one frozen run when an append-only file contains multiple run IDs.",
    ),
    seed: int = typer.Option(1729, "--seed", help="Deterministic bootstrap seed."),
    bootstrap_resamples: int = typer.Option(
        5_000,
        "--bootstrap-resamples",
        min=1,
        help="Task-level paired bootstrap resamples.",
    ),
) -> None:

    if not records.is_file():
        _abort(f"records file does not exist: {records}")
    calls_path = calls
    if calls is not None and not calls.is_file():
        _abort(f"call ledger does not exist: {calls}")
    if calls_path is None:
        _abort(
            "confirmatory analysis requires the project-global call ledger "
            "through --calls"
        )
    if not manifest_path.is_file():
        _abort(f"manifest does not exist: {manifest_path}")
    try:
        analysis_manifest = load_manifest(manifest_path)
        verify_locked_dependencies()
    except Exception as exc:
        _abort(str(exc))
    try:
        from .analysis import analyse_jsonl

        result = analyse_jsonl(
            records,
            output_dir,
            calls_path=calls_path,
            run_id=run_id,
            require_complete_replicates=True,
            expected_task_ids=[task.task_id for task in analysis_manifest.tasks],
            expected_manifest_hash=analysis_manifest.manifest_hash,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            budget_usd=DEFAULT_BUDGET_USD,
        )
    except Exception as exc:
        _abort(str(exc), code=1)
    cost = result["cost_report"]
    typer.echo(f"Analysed {cost['suite_records']} suite record(s).")
    typer.echo(
        f"Recorded API cost ({cost['source']}): ${cost['total_cost_usd']:.6f}"
    )
    typer.echo(f"Report: {(output_dir / 'report.md').resolve()}")
