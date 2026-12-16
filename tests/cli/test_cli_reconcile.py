"""``mosaic reconcile``: the dataset lock, ``--stop-on-error`` and the options it lacks."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.job import job_context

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
