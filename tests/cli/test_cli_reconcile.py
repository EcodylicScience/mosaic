"""``mosaic reconcile``: the dataset lock, ``--stop-on-error`` and the options it lacks."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.job import job_context
from tests.helpers import make_dataset, run_fresh

runner = CliRunner()


def test_apply_refuses_while_a_run_holds_the_dataset_and_names_it(
    scenario_dataset: Dataset,
) -> None:
    with job_context(scenario_dataset, kind="feature", target="speed-angvel"):
        result = runner.invoke(
            app,
            ["reconcile", "--apply", "--manifest", str(scenario_dataset.manifest_path)],
        )

    assert result.exit_code == 1
    assert "feature speed-angvel" in result.stderr


def test_a_dry_run_takes_no_lock_and_runs_beside_a_run(
    scenario_dataset: Dataset,
) -> None:
    with job_context(scenario_dataset, kind="feature", target="speed-angvel"):
        result = runner.invoke(
            app,
            ["reconcile", "--manifest", str(scenario_dataset.manifest_path), "--json"],
        )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["applied"] is False


def test_stop_on_error_is_a_flag_of_the_verb(scenario_dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        [
            "reconcile",
            "--apply",
            "--stop-on-error",
            "--manifest",
            str(scenario_dataset.manifest_path),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["applied"] is True


def test_force_is_not_an_option_of_the_verb(scenario_dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        ["reconcile", "--force", "--manifest", str(scenario_dataset.manifest_path)],
    )

    assert result.exit_code == 2
    assert "No such option: --force" in result.output


def test_the_json_report_carries_no_forced_key(scenario_dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        ["reconcile", "--manifest", str(scenario_dataset.manifest_path), "--json"],
    )

    assert result.exit_code == 0, result.stderr
    assert "forced" not in json.loads(result.stdout)


def test_the_verb_registers_the_pass_over_the_working_roots(tmp_path: Path) -> None:
    """In a fresh interpreter, where nothing else has imported a tracker."""
    ds = make_dataset(tmp_path)
    arguments = [
        "reconcile",
        "--only",
        "tracking",
        "--manifest",
        str(ds.manifest_path),
        "--json",
    ]
    code = (
        "from typer.testing import CliRunner\n"
        "from mosaic.cli import app\n"
        f"result = CliRunner().invoke(app, {arguments!r})\n"
        "print(result.exit_code)"
    )

    assert run_fresh(code) == "0"
