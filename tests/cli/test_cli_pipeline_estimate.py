"""``mosaic pipeline plan --estimate``: the columns, the notes and the JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.cli._estimate_table import (
    duration_text,
    estimate_note,
    memory_cell,
    time_cell,
)
from mosaic.core import pipeline
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Recipe,
    plan_estimates,
    plan_pipeline,
    plan_wire,
    run_pipeline,
)
from mosaic.core.pipeline.graph import estimates as estimates_module
from mosaic.core.pipeline.graph.wire import LastRunWire, StepEstimateWire
from tests.helpers import (
    CHAIN_RECIPE,
    add_tracks_variant,
    chain_recipe,
    invoke_ok,
    make_dataset,
    step_params_digest,
    tree_snapshot,
    write_measured_run,
)

_VARIANT: Final = "convert-trex.0.2-1111111111"
_HEADER: Final = "step\ttype\truns\trun_id\tstatus\tcoverage\tlane\treason"
_ESTIMATE_HEADER: Final = (
    "step\ttype\truns\trun_id\tstatus\tcoverage\tlane\tmemory\ttime\treason"
)


def _dataset(tmp_path: Path, *, tracklets: bool = True) -> Dataset:
    """One table of 80 frames of two animals, so 160 rows."""
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_variant(
        dataset,
        _VARIANT,
        "seq_a",
        n_rows=80,
        std_format="mosaic_v1",
        carries_tracklets=tracklets,
    )
    return dataset


def _earlier_speed_run(dataset: Dataset) -> None:
    """A log of a run of ``speed`` that computed 160 rows in 6 minutes."""
    _ = write_measured_run(
        dataset.base_dir,
        1,
        storage="speed-angvel__from__tracks",
        version="0.3",
        digest=step_params_digest(dataset, chain_recipe(), "speed"),
        rows=160,
        seconds=360.0,
    )


def _command(
    dataset: Dataset, recipe: Recipe, tmp_path: Path, *flags: str
) -> list[str]:
    path = tmp_path / "recipe.json"
    _ = path.write_text(recipe.model_dump_json(), encoding="utf-8")
    return [
        "pipeline",
        "plan",
        "--recipe",
        f"@{path}",
        "--manifest",
        str(dataset.manifest_path),
        *flags,
    ]


def _cells(stdout: str) -> dict[str, dict[str, str]]:
    """The table rows of *stdout*, by step, each by column."""
    lines = stdout.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("step\t"))
    header = lines[start].split("\t")
    rows = [line.split("\t") for line in lines[start + 1 :]]
    return {
        row[0]: dict(zip(header, row, strict=True))
        for row in rows
        if len(row) == len(header)
    }


def test_the_table_shows_memory_and_time_and_a_note_per_gap(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    _earlier_speed_run(dataset)
    command = _command(dataset, chain_recipe(), tmp_path, "--estimate")
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(command)

    assert tree_snapshot(dataset.base_dir) == before
    assert _ESTIMATE_HEADER in result.stdout.splitlines()
    cells = _cells(result.stdout)
    assert cells["speed"]["memory"] == "5.0 MB measured"
    assert cells["speed"]["time"] == "6 min (2 workers)"
    assert cells["templates"]["memory"] == "-"
    assert cells["templates"]["time"] == "-"
    notes = [
        line for line in result.stderr.splitlines() if line.startswith("note: step ")
    ]
    assert notes == [
        "note: step 'speed': no calculated memory: speed-angvel has no formula. "
        "The last run finished on 2026-01-01 on a processor, 4 CPUs.",
        "note: step 'templates': no calculated memory: it reads step 'speed', "
        "which still has work to do. No time: no earlier run.",
    ]


def test_a_complete_step_has_dashes_and_no_note_and_a_fit_names_its_rows(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path)
    _ = run_pipeline(dataset, chain_recipe())
    steps = chain_recipe().model_dump(mode="json")["steps"]
    steps[1]["params"] = {"n_templates": 5}
    changed = Recipe.model_validate({**CHAIN_RECIPE, "steps": steps})

    result = invoke_ok(_command(dataset, changed, tmp_path, "--estimate"))

    cells = _cells(result.stdout)
    assert cells["speed"]["memory"] == cells["speed"]["time"] == "-"
    assert cells["templates"]["time"].endswith(" s fit")
    assert "note: step 'speed'" not in result.stderr
    [note] = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("note: step 'templates':")
    ]
    assert (
        "the fit read 160 rows, and this step reads 160. A fit time is not scaled."
        in note
    )
    assert "No time for the entries: the last run had other settings." in note


def test_the_table_is_unchanged_without_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path)
    _earlier_speed_run(dataset)

    def fails(*_: object, **__: object) -> None:
        raise AssertionError("an unasked plan must not estimate")

    monkeypatch.setattr(pipeline.graph, "plan_estimates", fails)

    result = invoke_ok(_command(dataset, chain_recipe(), tmp_path))

    assert _HEADER in result.stdout.splitlines()
    assert "note: step" not in result.stderr


def test_json_holds_the_estimates_of_the_python_call(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    _earlier_speed_run(dataset)

    result = invoke_ok(
        _command(dataset, chain_recipe(), tmp_path, "--estimate", "--json")
    )

    plan = plan_pipeline(dataset, chain_recipe())
    wire = plan_wire(plan, estimates=plan_estimates(dataset, plan))
    assert json.loads(result.stdout) == wire.model_dump(mode="json")
    assert all(step.estimate is not None for step in wire.steps)


def test_a_refused_plan_prints_the_estimates_of_its_other_steps(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path, tracklets=False)
    command = _command(dataset, chain_recipe(), tmp_path, "--estimate", "--json")

    result = CliRunner().invoke(app, command)

    assert result.exit_code == 1, result.stderr
    steps = {
        step["step"]: step["estimate"] for step in json.loads(result.stdout)["steps"]
    }
    assert steps["speed"]["memory_reason"].startswith("the plan refuses it: ")
    assert steps["templates"]["memory_reason"] == (
        "it reads step 'speed', which still has work to do"
    )


def test_a_caution_is_printed_with_the_free_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path)
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
    }
    stack: dict[str, JsonValue] = {
        "id": "stack",
        "type": "feature",
        "feature": "temporal-stack",
        "inputs": [{"step": "speed"}],
    }
    _ = run_pipeline(
        dataset,
        Recipe.model_validate({**CHAIN_RECIPE, "steps": [speed]}),
    )
    recipe = Recipe.model_validate({**CHAIN_RECIPE, "steps": [speed, stack]})
    monkeypatch.setattr(estimates_module, "usable_memory_bytes", lambda: (0, 1))

    result = invoke_ok(_command(dataset, recipe, tmp_path, "--estimate"))

    assert _cells(result.stdout)["stack"]["memory"].endswith(" calculated")
    [caution] = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("caution: step 'stack' memory: ")
    ]
    assert "this machine has 1 B free now" in caution


def _wire(
    *,
    memory_bytes: int | None = None,
    fit_seconds: float | None = None,
    apply_seconds: float | None = None,
    workers: int | None = 8,
    machine: str = "",
) -> StepEstimateWire:
    last_run = LastRunWire(
        run_id="run",
        finished_at="2026-01-02T03:04:05+00:00",
        same_params=False,
        rows=4_300_000,
        wall_seconds=None,
        peak_rss_bytes=None,
        workers=workers,
        parallel_mode="",
        machine=machine,
    )
    return StepEstimateWire(
        rows=None,
        memory_bytes=memory_bytes,
        memory_source=None if memory_bytes is None else "calculated",
        memory_bound=None if memory_bytes is None else "at_least",
        memory_reason="",
        fit_seconds=fit_seconds,
        apply_seconds=apply_seconds,
        runtime_reason="",
        last_run=last_run,
    )


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.2, "0 s"),
        (89.0, "89 s"),
        (90.0, "2 min"),
        (3300.0, "55 min"),
        (5340.0, "89 min"),
        (5400.0, "1.5 h"),
        (14_400.0, "4.0 h"),
    ],
)
def test_durations_read_in_seconds_minutes_and_hours(seconds: float, text: str) -> None:
    assert duration_text(seconds) == text


def test_the_cells_join_a_fit_and_the_entries_and_mark_a_lower_bound() -> None:
    assert time_cell(_wire()) == "-"
    assert time_cell(_wire(fit_seconds=3300.0)) == "55 min fit"
    assert time_cell(_wire(apply_seconds=360.0, workers=1)) == "6 min (1 worker)"
    assert time_cell(_wire(apply_seconds=360.0, workers=None)) == "6 min"
    both = _wire(fit_seconds=3300.0, apply_seconds=360.0)
    assert time_cell(both) == "55 min fit + 6 min (8 workers)"
    assert memory_cell(_wire()) == "-"
    assert memory_cell(_wire(memory_bytes=2_400_000_000)) == (
        "at least 2.4 GB calculated"
    )


def test_a_note_names_other_settings_and_leaves_an_unknown_machine_out() -> None:
    assert estimate_note(_wire(fit_seconds=3300.0)) == (
        "the last fit had other settings. A fit time is not scaled. "
        "The last run finished on 2026-01-02."
    )
