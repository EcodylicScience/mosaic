"""The storage that a ``convert-tracks`` step asks for its tables.

``store`` decides whether a conversion writes the tracks tables, and no run id. A
plan counts a conversion as done by the storage that the step asks for, so a run
makes the tables that a step below it needs.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.pipeline.graph import (
    Plan,
    Recipe,
    plan_pipeline,
    read_recipe,
    run_pipeline,
)
from mosaic.core.pipeline.graph.conversion_remainder import conversion_remainder
from mosaic.core.pipeline.inventory import TracksVariantRef, inventory
from mosaic.core.pipeline.source_cells import TrackStorage
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from tests.helpers import (
    as_source_rows,
    conversion_count,
    make_dataset,
    read_raw_file,
    registered_read_converters,
    scanned_read_dataset,
    write_read_file,
)

COMPANION = "read__companion"
LISTED = "read__listed"
SEQUENCES = ("s1", "s2")


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


def _convert_step(
    store: TrackStorage | None, src_format: str = COMPANION
) -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {"source_format": src_format}
    if store is not None:
        params["store"] = store
    return {"id": "convert", "type": "op", "kind": "convert-tracks", "params": params}


def _conversion(store: TrackStorage | None, src_format: str = COMPANION) -> Recipe:
    return read_recipe({"steps": [_convert_step(store, src_format)]})


def _chain(store: TrackStorage, source: JsonValue) -> Recipe:
    """A conversion with *store*, and a resample of the variant that *source* names."""
    params: dict[str, JsonValue] = {"target_fps": 5.0, "source_tracks_run_id": source}
    resample: dict[str, JsonValue] = {
        "id": "resample",
        "type": "op",
        "kind": "resample-tracks",
        "params": params,
        "after": ["convert"],
    }
    return read_recipe({"steps": [_convert_step(store), resample]})


def _scanned(root: Path) -> Dataset:
    return scanned_read_dataset(root, SEQUENCES)


def _variant(ds: Dataset, src_format: str = COMPANION) -> str:
    return ds.track_conversion_variant(src_format)


def _storages(ds: Dataset, variant: str) -> dict[str, str]:
    """The storage cell of each row of *variant*, by sequence."""
    rows = read_tracks_index(ds)
    rows = rows[rows["run_id"] == variant]
    return {
        str(sequence): str(storage)
        for sequence, storage in zip(rows["sequence"], rows["storage"], strict=True)
    }


def _tables(ds: Dataset, variant: str) -> list[Path]:
    return sorted((ds.get_root("tracks") / variant).rglob("*.parquet"))


def _conversions(ds: Dataset) -> list[int]:
    return [conversion_count(read_raw_file(ds, name)) for name in SEQUENCES]


def _ran(ds: Dataset, recipe: Recipe) -> None:
    for outcome in run_pipeline(ds, recipe).outcomes:
        assert outcome.state not in ("failed", "stalled"), outcome
        assert not outcome.failed_entries, outcome


def _plan(ds: Dataset, recipe: Recipe) -> Plan:
    plan = plan_pipeline(ds, recipe, refuse=False)
    assert not plan.problems, plan.problems
    return plan


@pytest.mark.parametrize("named_by", ["step reference", "literal id"])
def test_a_stored_table_asked_for_is_made_before_the_step_below_reads(
    tmp_path: Path, named_by: str
) -> None:
    ds = _scanned(tmp_path / "ds")
    assert ds.convert_all_tracks(store="source").ok
    variant = _variant(ds)
    source: JsonValue = {"step": "convert"} if named_by == "step reference" else variant
    recipe = _chain("table", source)

    assert not _plan(ds, recipe).step("convert").is_complete

    _ran(ds, recipe)

    assert _storages(ds, variant) == {"s1": "", "s2": ""}
    assert len(_tables(ds, variant)) == len(SEQUENCES)
    converted = _conversions(ds)
    assert _plan(ds, recipe).is_complete
    _ran(ds, recipe)
    assert _conversions(ds) == converted


@pytest.mark.parametrize(
    ("held", "asked", "done"),
    [
        ("source", None, True),
        ("source", "source", True),
        ("source", "table", False),
        ("table", None, True),
        ("table", "table", True),
        ("table", "source", True),
    ],
)
def test_a_plan_counts_a_conversion_as_done_by_the_storage_asked(
    tmp_path: Path,
    held: TrackStorage,
    asked: TrackStorage | None,
    done: bool,
) -> None:
    ds = _scanned(tmp_path / "ds")
    assert ds.convert_all_tracks(store=held).ok
    converted = _conversions(ds)
    recipe = _conversion(asked)

    assert _plan(ds, recipe).step("convert").is_complete is done

    _ran(ds, recipe)
    ran = [now - before for now, before in zip(_conversions(ds), converted)]
    assert ran == ([0, 0] if done else [1, 1])


@pytest.mark.parametrize("stored_first", [0, 1], ids=["new", "one entry stored"])
def test_a_second_run_of_a_conversion_that_keeps_no_table_does_nothing(
    tmp_path: Path, stored_first: int
) -> None:
    ds = _scanned(tmp_path / "ds")
    variant = _variant(ds)
    if stored_first:
        assert ds.convert_all_tracks(scope=Scope(entries=[("g", "s1")])).ok
    recipe = _conversion("source")

    _ran(ds, recipe)

    stored = {"s1": ""} if stored_first else {"s1": "source"}
    assert _storages(ds, variant) == {**stored, "s2": "source"}
    assert len(_tables(ds, variant)) == stored_first
    converted = _conversions(ds)
    assert _plan(ds, recipe).is_complete
    _ran(ds, recipe)
    assert _conversions(ds) == converted
    record = inventory(ds).record(TracksVariantRef(run_id=variant))
    assert record is not None
    assert record.status == "complete"


def test_an_unset_storage_keeps_each_entry_as_its_row_has_it(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds")
    variant = _variant(ds)
    assert ds.convert_all_tracks(scope=Scope(entries=[("g", "s1")]), store="source").ok

    _ran(ds, _conversion(None))

    assert _storages(ds, variant) == {"s1": "source", "s2": ""}


def test_a_stale_stored_table_is_measured_once_when_no_table_is_asked(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds")
    variant = _variant(ds)
    assert ds.convert_all_tracks().ok
    for name in SEQUENCES:
        _ = write_read_file(read_raw_file(ds, name), value=9.0)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=COMPANION,
        group_from_path=lambda _path: "g",
    )
    recipe = _conversion("source")

    _ran(ds, recipe)

    assert _storages(ds, variant) == {"s1": "source", "s2": "source"}
    assert not _tables(ds, variant)
    converted = _conversions(ds)
    _ran(ds, recipe)
    assert _conversions(ds) == converted


def test_a_table_is_made_for_a_file_that_names_no_sequence(tmp_path: Path) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("s1",))
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=LISTED,
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=True,
    )
    assert ds.convert_all_tracks(store="source").ok
    variant = _variant(ds, LISTED)
    recipe = _conversion("table", LISTED)
    assert _plan(ds, _conversion(None, LISTED)).is_complete
    assert not _plan(ds, recipe).is_complete

    _ran(ds, recipe)

    assert _storages(ds, variant) == {"s1": ""}
    assert _plan(ds, recipe).is_complete


# --- a scope over some of the files that name no sequence -------------------------


ONE = Scope(entries=[("g", "s1")])
"""The entry of the first file alone."""


def _two_unnamed_files(root: Path) -> Dataset:
    """Two raw files of one sequence each, which name none in the raw index."""
    ds = make_dataset(root.resolve())
    for name in SEQUENCES:
        _ = write_read_file(read_raw_file(ds, name), sequences=(name,), frames=12)
    _scan_listed(ds)
    return ds


def _scan_listed(ds: Dataset) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=LISTED,
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=True,
    )


def _fit_below(store: TrackStorage) -> Recipe:
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "convert"},
    }
    templates: dict[str, JsonValue] = {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": {"n_templates": 4},
    }
    return read_recipe({"steps": [_convert_step(store, LISTED), speed, templates]})


def _states(ds: Dataset, recipe: Recipe, scope: Scope) -> dict[str, str]:
    run = run_pipeline(ds, recipe, scope=scope)
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def test_a_file_outside_the_scope_that_keeps_no_table_leaves_the_step_complete(
    tmp_path: Path,
) -> None:
    ds = _two_unnamed_files(tmp_path / "ds")
    assert ds.convert_all_tracks(store="source").ok
    variant = _variant(ds, LISTED)
    recipe = _fit_below("table")

    assert _states(ds, recipe, ONE) == {
        "convert": "ran",
        "speed": "ran",
        "templates": "ran",
    }

    assert _storages(ds, variant) == {"s1": "", "s2": "source"}
    assert _states(ds, recipe, ONE) == {
        "convert": "cached",
        "speed": "cached",
        "templates": "cached",
    }
    assert plan_pipeline(ds, recipe, scope=ONE).is_complete


def test_a_file_with_an_entry_inside_and_outside_the_scope_waits_for_the_inside_one(
    tmp_path: Path,
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=SEQUENCES)
    _scan_listed(ds)
    assert ds.convert_all_tracks().ok
    as_source_rows(ds)
    variant = _variant(ds, LISTED)
    recipe = _conversion("table", LISTED)

    assert not plan_pipeline(ds, recipe, scope=ONE).is_complete

    _ = run_pipeline(ds, recipe, scope=ONE)

    assert _storages(ds, variant) == {"s1": "", "s2": "source"}
    assert plan_pipeline(ds, recipe, scope=ONE).is_complete


def _missing(ds: Dataset, store: TrackStorage | None) -> set[str]:
    """What a conversion step scoped to the first entry has left to convert."""
    params = ConvertTracksParams(source_format=LISTED, store=store)
    remainder = conversion_remainder(ds, params, _variant(ds, LISTED), scope=ONE)
    return {sequence for _, sequence in remainder.missing}


@pytest.mark.parametrize("store", [None, "table"])
def test_a_changed_file_outside_the_scope_stays_to_convert(
    tmp_path: Path, store: TrackStorage | None
) -> None:
    ds = _two_unnamed_files(tmp_path / "ds")
    assert ds.convert_all_tracks(store="source").ok
    _ = write_read_file(
        read_raw_file(ds, "s2"), sequences=("s2",), frames=12, value=5.0
    )
    _scan_listed(ds)

    assert "raw/s2.rt" in _missing(ds, store)


def test_a_file_outside_the_scope_without_a_digest_is_not_held(
    tmp_path: Path,
) -> None:
    ds = _two_unnamed_files(tmp_path / "ds")
    assert ds.convert_all_tracks(store="source").ok
    assert "raw/s2.rt" not in _missing(ds, "table")
    index = ds.get_root("tracks_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["abs_path"].str.endswith("s2.rt"), "md5"] = ""
    rows.to_csv(index, index=False)

    assert "raw/s2.rt" in _missing(ds, "table")


# --- a stored table beside a row that the file no longer lists --------------------


def _lists(ds: Dataset, sequence: str, value: float) -> None:
    """Write the one raw file so that it lists *sequence*, and scan it."""
    _ = write_read_file(
        read_raw_file(ds, "f"), sequences=(sequence,), value=value, frames=3
    )
    _scan_listed(ds)


@pytest.mark.parametrize("last", [None, "table", "source"])
def test_a_stored_table_of_a_changed_file_is_made_again_beside_an_abandoned_row(
    tmp_path: Path, last: TrackStorage | None
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    variant = _variant(ds, LISTED)
    _lists(ds, "s1", 1.0)
    _ran(ds, _conversion("source", LISTED))
    _lists(ds, "t", 2.0)
    _ran(ds, _conversion(None, LISTED))
    assert _storages(ds, variant) == {"s1": "source", "t": ""}
    _lists(ds, "t", 3.0)
    recipe = _conversion(last, LISTED)

    _ran(ds, recipe)

    converted = conversion_count(read_raw_file(ds, "f"))
    assert converted == 3
    assert _storages(ds, variant) == {
        "s1": "source",
        "t": "source" if last == "source" else "",
    }
    again = run_pipeline(ds, recipe)
    assert [outcome.state for outcome in again.outcomes] == ["cached"]
    assert conversion_count(read_raw_file(ds, "f")) == converted
    # Last, because a read of an unstored table converts the file.
    assert float(ds.load_tracks("g", "t")["X"].iloc[0]) == 3.0


def test_a_conversion_of_one_raw_file_judges_the_stored_table_alike(
    tmp_path: Path,
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    _lists(ds, "s1", 1.0)
    _ran(ds, _conversion("source", LISTED))
    _lists(ds, "t", 2.0)
    _ran(ds, _conversion(None, LISTED))
    _lists(ds, "t", 3.0)
    raw = pd.read_csv(ds.get_root("tracks_raw") / "index.csv", keep_default_na=False)

    _ = ds.convert_one_track(raw.iloc[0])

    assert float(ds.load_tracks("g", "t")["X"].iloc[0]) == 3.0
