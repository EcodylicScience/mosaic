"""What a recipe over rows of storage ``source`` loses while a raw file is away.

Run ids stay, finished results are served, and each entry that could not be read
is listed as failed, so its run is partial. When the file is back, a new run
computes what was missing and nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.converted_table import SourceReadFailed
from mosaic.core.pipeline.graph import PipelineRun, failures, run_pipeline
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.source_cells import TrackStorage
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.pipeline.types import Feature
from mosaic.core.scope import Scope
from tests.helpers import (
    STORE_SEQUENCES,
    STORE_STEPS,
    FrameTypesReader,
    PathState,
    UntilBreakReader,
    WidthReader,
    assert_same_feature_outputs,
    feature_tables,
    file_digests,
    invoke_json,
    latest_events,
    read_raw_file,
    registered_store_plugins,
    source_store_dataset,
    store_recipe,
    store_recipe_payload,
    tree_snapshot,
)

NO_FIT: Final = tuple(step for step in STORE_STEPS if step != "fit")

LOST: Final = {
    "types": ("s4",),
    # s3 reads frames of its neighbor, and of the next member of its recording.
    "overlap": ("s3", "s4"),
    "series": ("s3", "s4"),
    "alpha": ("s4",),
    "joined": ("s4",),
}
"""The sequences that each step loses while the raw file of ``s4`` is away."""

LISTED: Final = {step: lost for step, lost in LOST.items() if step != "joined"}
"""Those that a step lists as failed. ``joined`` does not attempt ``s4``, which the
step above it lost, and is planned over the other three."""


@pytest.fixture(autouse=True, scope="module")
def plugins() -> Generator[None]:
    with registered_store_plugins():
        yield


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a later run try a failed entry at once, without the wait it records."""
    monkeypatch.setattr(failures, "BACKOFF_SECONDS", 0.0)


@pytest.fixture(autouse=True)
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary directory of the test's own, whose content it can list."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    return root


@contextmanager
def _away(ds: Dataset, sequences: Collection[str]) -> Generator[None]:
    """Move the raw files of *sequences* away for the block, and put them back."""
    moved = [
        (raw := read_raw_file(ds, sequence), raw.with_name(f"{raw.name}.away"))
        for sequence in sequences
    ]
    for raw, away in moved:
        _ = raw.rename(away)
    try:
        yield
    finally:
        for raw, away in moved:
            _ = away.rename(raw)


def _converted(root: Path, store: TrackStorage = "source") -> Dataset:
    ds = source_store_dataset(root)
    assert ds.convert_all_tracks(store=store).ok
    return ds


def _run(
    ds: Dataset, steps: Collection[str], store: TrackStorage = "source"
) -> PipelineRun:
    return run_pipeline(ds, store_recipe(store, steps=steps))


def _ids(run: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.run_id for outcome in run.outcomes}


def _states(run: PipelineRun) -> set[str]:
    return {outcome.state for outcome in run.outcomes}


def _tracks_content(ds: Dataset) -> tuple[dict[str, PathState], dict[str, str]]:
    """Every path under ``tracks/`` with its state, and the digest of every file."""
    root = ds.get_root("tracks")
    return tree_snapshot(root), file_digests(root)


def _keys(sequences: Collection[str]) -> list[str]:
    return sorted(make_entry_key("g", sequence) for sequence in sequences)


def _output_times(ds: Dataset) -> dict[str, int]:
    root = ds.get_root("features")
    return {name: (root / name).stat().st_mtime_ns for name in feature_tables(ds)}


def test_finished_results_are_served_without_the_raw_files(tmp_path: Path) -> None:
    ds = _converted(tmp_path / "ds")
    first = _run(ds, STORE_STEPS)
    written = _output_times(ds)
    rows = read_tracks_index(ds)

    # One entry away, and then every one.
    for gone in (("s2",), STORE_SEQUENCES):
        with _away(ds, gone):
            second = _run(ds, STORE_STEPS)

        assert _ids(second) == _ids(first), gone
        assert _states(second) == {"cached"}, gone
        assert all(not outcome.failed_entries for outcome in second.outcomes), gone
        assert _output_times(ds) == written, gone
        assert read_tracks_index(ds).equals(rows), gone


def _recipe_file(path: Path, steps: Collection[str]) -> Path:
    _ = path.write_text(
        json.dumps(store_recipe_payload("source", steps=steps)), encoding="utf-8"
    )
    return path


def _lost(report: dict[str, object]) -> dict[str, list[str]]:
    """The entries that each partial step of *report* lists as failed."""
    partial = report["partial"]
    assert isinstance(partial, list)
    found: dict[str, list[str]] = {}
    for step in json.loads(json.dumps(partial)):
        entries = [entry["key"] for entry in step["failed_entries"]]
        assert step["entries_failed"] == len(entries), step
        found[step["step"]] = sorted(entries)
    return found


def test_each_loss_is_listed_and_a_later_run_computes_it_alone(
    tmp_path: Path, scratch_root: Path
) -> None:
    stored = _converted(tmp_path / "stored", "table")
    expected = _run(stored, NO_FIT, "table")
    ds = _converted(tmp_path / "source")
    recipe = _recipe_file(tmp_path / "recipe.json", NO_FIT)
    command = ["pipeline", "run", "--recipe", str(recipe), "--json"]
    command += ["--manifest", str(ds.manifest_path)]
    tracks = _tracks_content(ds)

    with _away(ds, ("s4",)):
        report = invoke_json(command)

    assert _lost(report) == {step: _keys(lost) for step, lost in LISTED.items()}
    steps = json.loads(json.dumps(report["steps"]))
    assert {step["step"]: (step["covered"], step["target"]) for step in steps} == {
        "convert": (4, 4),
        **{step: (4 - len(lost), 4) for step, lost in LOST.items()},
    }
    status = ["pipeline", "status", "--request", str(report["request_id"]), "--json"]
    status += ["--manifest", str(ds.manifest_path)]
    assert invoke_json(status)["verdict"] == "partial"
    assert list(scratch_root.iterdir()) == []
    assert _tracks_content(ds) == tracks
    written = _output_times(ds)

    again = _run(ds, NO_FIT)

    assert _ids(again) == _ids(expected)
    assert all(not outcome.failed_entries for outcome in again.outcomes)
    times = _output_times(ds)
    assert {name: times[name] for name in written} == written
    assert len(times) - len(written) == sum(len(lost) for lost in LOST.values())
    assert_same_feature_outputs(ds, stored)


def test_a_fit_that_needs_an_unreachable_entry_fails_until_the_file_is_back(
    tmp_path: Path, scratch_root: Path
) -> None:
    stored = _converted(tmp_path / "stored", "table")
    expected = _run(stored, ("types", "fit"), "table")
    ds = _converted(tmp_path / "source")
    failed: list[str] = []
    tracks = _tracks_content(ds)

    with _away(ds, ("s4",)), pytest.raises(SourceReadFailed, match="g:s4"):
        _ = run_pipeline(
            ds,
            store_recipe("source", steps=("types", "fit")),
            on_step_error=lambda step, _error: failed.append(step),
        )

    assert failed == ["fit"]
    assert all(FrameTypesReader.name in name for name in feature_tables(ds))
    assert len(feature_tables(ds)) == len(STORE_SEQUENCES) - 1
    assert list(ds.get_root("features").rglob("centering.json")) == []
    assert list(scratch_root.iterdir()) == []
    assert _tracks_content(ds) == tracks

    again = _run(ds, ("types", "fit"))

    assert _ids(again) == _ids(expected)
    assert_same_feature_outputs(ds, stored)


def _width_reader() -> Feature:
    return WidthReader(WidthReader.Inputs(("tracks",)), {"series": "recording"})


def _stream_reader() -> Feature:
    return UntilBreakReader(
        UntilBreakReader.Inputs(("tracks",)), {"series": "recording"}
    )


def _make_unreadable(ds: Dataset, sequence: str, store: TrackStorage) -> None:
    """Keep the tracks of *sequence* from being read, as each storage can lose them."""
    if store == "source":
        read_raw_file(ds, sequence).unlink()
        return
    rows = read_tracks_index(ds)
    (cell,) = rows.loc[rows["sequence"] == sequence, "abs_path"]
    _ = ds.resolve_path(str(cell)).write_bytes(b"not parquet")


@pytest.mark.parametrize("store", ["table", "source"])
@pytest.mark.parametrize(
    ("reader", "failed", "written"),
    [
        # The walk of s3 alone reaches the member.
        pytest.param(_width_reader, ("s3",), ("s1", "s2"), id="width"),
        # A walk up to the next break reads every member, so none is finished.
        pytest.param(_stream_reader, ("s1", "s2", "s3"), (), id="until-break"),
    ],
)
def test_an_unreadable_series_member_fails_alike_in_both_storages(
    tmp_path: Path,
    reader: Callable[[], Feature],
    failed: tuple[str, ...],
    written: tuple[str, ...],
    store: TrackStorage,
) -> None:
    ds = _converted(tmp_path / "ds", store)
    _make_unreadable(ds, "s4", store)
    # s4 is read as a member of the recording and computed by no one.
    scope = Scope(entries=[("g", sequence) for sequence in ("s1", "s2", "s3")])

    if written:
        result = run_feature(ds, reader(), scope=scope)
        assert sorted(result.failed_entries) == _keys(failed)
    else:
        with pytest.raises(AllEntriesFailed):
            _ = run_feature(ds, reader(), scope=scope)

    events = latest_events(ds, "entry_error")
    assert sorted(str(event["key"]) for event in events) == _keys(failed)
    assert all("s4" in str(event["error"]) for event in events)
    assert sorted(name.rsplit("__", 1)[-1] for name in feature_tables(ds)) == [
        f"{sequence}.parquet" for sequence in written
    ]


def test_a_run_that_refuses_the_converted_values_leaves_no_file(
    tmp_path: Path, scratch_root: Path
) -> None:
    # The converter gives other values at each call, so a read refuses the table
    # that it has already written to its scratch file.
    ds = source_store_dataset(tmp_path / "ds", "read__unsteady")
    assert ds.convert_all_tracks(store="source").ok
    tracks = _tracks_content(ds)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, FrameTypesReader())

    errors = [str(event["error"]) for event in latest_events(ds, "entry_error")]
    assert len(errors) == len(STORE_SEQUENCES)
    assert all("other values than were measured" in error for error in errors)
    assert list(scratch_root.iterdir()) == []
    assert _tracks_content(ds) == tracks
