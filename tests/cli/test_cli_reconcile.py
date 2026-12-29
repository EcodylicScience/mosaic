"""``mosaic reconcile``: the dataset lock, ``--stop-on-error`` and the options it lacks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.rename_history import rename_history_path
from mosaic.core.pipeline.tracks_index import read_tracks_index
from tests.helpers import (
    as_source_rows,
    converted_sleap_entries,
    invoke_json,
    make_dataset,
    run_fresh,
)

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


def test_apply_over_an_unreadable_rename_history_names_the_file(
    scenario_dataset: Dataset,
) -> None:
    history = rename_history_path(scenario_dataset.base_dir)
    history.parent.mkdir(parents=True)
    _ = history.write_text("{not json")

    result = runner.invoke(
        app,
        ["reconcile", "--apply", "--manifest", str(scenario_dataset.manifest_path)],
    )

    assert result.exit_code == 1
    assert str(history) in result.stderr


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


@pytest.mark.parametrize("outside", [False, True])
def test_reindex_keeps_source_rows_and_drops_a_stored_row_without_a_file(
    tmp_path: Path, outside: bool
) -> None:
    """Also with a ``tracks`` root outside the dataset, whose paths are absolute."""
    ds, _raw = converted_sleap_entries(
        tmp_path / "ds",
        ["stored", "read"],
        tracks_dir=tmp_path / "tables" if outside else None,
    )
    as_source_rows(ds, entries=[("", "read")])
    rows = read_tracks_index(ds)
    stored = rows[rows["sequence"] == "stored"].iloc[0]
    ds.resolve_path(str(stored["abs_path"])).unlink()
    arguments = ["reindex", "-m", str(ds.manifest_path), "--json"]

    dry = invoke_json(arguments)
    assert dry["total_dropped"] == 1
    assert len(read_tracks_index(ds)) == 2

    applied = invoke_json([*arguments, "--apply"])
    assert applied["total_dropped"] == 1
    assert list(read_tracks_index(ds)["sequence"]) == ["read"]
