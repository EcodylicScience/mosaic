"""``mosaic pipeline plan --estimate``: the columns, the notes and the JSON."""

from __future__ import annotations

import json
import time
from collections.abc import Generator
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
from mosaic.core.scope import Scope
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


def _set_zone(monkeypatch: pytest.MonkeyPatch, zone: str) -> None:
    """Make *zone*, a POSIX ``TZ`` value, the local time zone."""
    monkeypatch.setenv("TZ", zone)
    time.tzset()


@pytest.fixture(autouse=True)
def utc_days(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Read the day of a last run in UTC, whatever zone the machine is in."""
    _set_zone(monkeypatch, "UTC0")
    yield
    monkeypatch.undo()
    time.tzset()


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
        dataset,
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
    assert note.startswith(
        "note: step 'templates': the last fit had other settings. The fit read "
        "160 rows, and this step reads 160. A fit time is not scaled. No "
        "calculated memory: extract-templates has no formula. The last run "
    )


def test_a_waiting_fit_names_the_rows_of_a_trial(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "ds")
    for sequence in ("seq_a", "seq_b", "seq_c", "seq_d"):
        add_tracks_variant(
            dataset, _VARIANT, sequence, n_rows=200, std_format="mosaic_v1"
        )
    trial = Scope(entries=[("", "seq_a"), ("", "seq_b")])
    _ = run_pipeline(dataset, chain_recipe(), scope=trial)

    result = invoke_ok(_command(dataset, chain_recipe(), tmp_path, "--estimate"))

    assert _cells(result.stdout)["templates"]["time"].endswith(" s fit")
    [note] = [
        line
        for line in result.stderr.splitlines()
        if line.startswith("note: step 'templates':")
    ]
    assert note.startswith(
        "note: step 'templates': the fit read 800 rows. A fit time is not scaled. "
        "No calculated memory, and no time for the entries: it reads step 'speed', "
        "which still has work to do. The last run finished on "
    )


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
    assert steps["speed"]["memory_reason"] == (
        "the plan refuses this step, and its problems say why"
    )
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


_OTHER: Final = "the last run had other settings"
_WAITS: Final = "it reads step 'a', which still has work to do"
_LAST: Final = "The last run finished on 2026-01-02."


def _wire(
    *,
    memory_bytes: int | None = None,
    fit_seconds: float | None = None,
    apply_seconds: float | None = None,
    workers: int | None = 8,
    rows: int | None = None,
    fit_rows: int | None = None,
    same_params: bool = True,
    memory_reason: str = "",
    runtime_reason: str = "",
    finished_at: str = "2026-01-02T03:04:05+00:00",
) -> StepEstimateWire:
    last_run = LastRunWire(
        run_id="run",
        finished_at=finished_at,
        same_params=same_params,
        rows=fit_rows,
        wall_seconds=None,
        peak_rss_bytes=None,
        workers=workers,
        parallel_mode="",
        machine="",
    )
    return StepEstimateWire(
        rows=rows,
        memory_bytes=memory_bytes,
        memory_source=None if memory_bytes is None else "calculated",
        memory_bound=None if memory_bytes is None else "at_least",
        memory_reason=memory_reason,
        fit_seconds=fit_seconds,
        apply_seconds=apply_seconds,
        runtime_reason=runtime_reason,
        last_run=last_run,
    )


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.0, "0 s"),
        (0.2, "under 1 s"),
        (0.9, "under 1 s"),
        (1.0, "1 s"),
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


@pytest.mark.parametrize(
    ("estimate", "sentences"),
    [
        pytest.param(
            _wire(
                fit_seconds=60.0,
                rows=1_200_000,
                fit_rows=4_300_000,
                same_params=False,
                runtime_reason=_OTHER,
            ),
            "the last fit had other settings. The fit read 4,300,000 rows, and "
            "this step reads 1,200,000. A fit time is not scaled. ",
            id="a fit with other settings",
        ),
        pytest.param(
            _wire(fit_seconds=60.0, rows=10, fit_rows=10, apply_seconds=1.0),
            "the fit read 10 rows, and this step reads 10. A fit time is not scaled. ",
            id="a fit with equal settings",
        ),
        pytest.param(
            _wire(
                fit_seconds=60.0,
                fit_rows=800,
                memory_reason=_WAITS,
                runtime_reason=_WAITS,
            ),
            "the fit read 800 rows. A fit time is not scaled. No calculated "
            f"memory, and no time for the entries: {_WAITS}. ",
            id="a waiting fit",
        ),
        pytest.param(
            _wire(
                fit_seconds=60.0,
                same_params=False,
                memory_reason=_WAITS,
                runtime_reason=f"{_WAITS}; {_OTHER}",
            ),
            "the last fit had other settings. A fit time is not scaled. No "
            f"calculated memory, and no time for the entries: {_WAITS}. ",
            id="a waiting fit with other settings",
        ),
        pytest.param(
            _wire(
                same_params=False,
                memory_reason=_WAITS,
                runtime_reason=f"{_WAITS}; {_OTHER}",
            ),
            "the last run had other settings. No calculated memory or time: "
            f"{_WAITS}. ",
            id="a waiting step with other settings",
        ),
        pytest.param(
            _wire(same_params=False, memory_reason=_WAITS, runtime_reason=_WAITS),
            f"no calculated memory or time: {_WAITS}. ",
            id="settings that are not known",
        ),
        pytest.param(
            _wire(rows=10, same_params=False, runtime_reason=_OTHER),
            f"no time: {_OTHER}. ",
            id="a ready step with other settings",
        ),
        pytest.param(
            _wire(memory_reason=_WAITS, runtime_reason=f"{_WAITS}; no earlier run"),
            f"no calculated memory: {_WAITS}. No time: no earlier run. ",
            id="a waiting step without a last run",
        ),
        pytest.param(_wire(rows=10, apply_seconds=1.0), "", id="nothing is missing"),
        pytest.param(
            _wire(apply_seconds=1.0, memory_reason="m"),
            "no calculated memory: m. ",
            id="memory alone",
        ),
        pytest.param(
            _wire(apply_seconds=1.0, runtime_reason="t"),
            "no fit time: t. ",
            id="no fit time",
        ),
        pytest.param(_wire(runtime_reason="t."), "no time: t. ", id="no time"),
        pytest.param(
            _wire(memory_reason="m", runtime_reason="t"),
            "no calculated memory: m. No time: t. ",
            id="two reasons",
        ),
        pytest.param(
            _wire(fit_seconds=60.0, memory_reason="m", runtime_reason="t"),
            "a fit time is not scaled. No calculated memory: m. No time for the "
            "entries: t. ",
            id="two reasons beside a fit",
        ),
        pytest.param(
            _wire(memory_bytes=1, apply_seconds=1.0, memory_reason="m"),
            "no calculated memory: m. ",
            id="beside a figure",
        ),
    ],
)
def test_a_note_says_each_thing_that_is_missing(
    estimate: StepEstimateWire, sentences: str
) -> None:
    last = _LAST if sentences else "the last run finished on 2026-01-02."

    assert estimate_note(estimate) == f"{sentences}{last}"


def test_the_day_of_the_last_run_is_the_local_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fourteen hours ahead of UTC.
    _set_zone(monkeypatch, "XXX-14")

    note = estimate_note(_wire(finished_at="2026-01-02T23:04:05+00:00"))

    assert note == "the last run finished on 2026-01-03."
