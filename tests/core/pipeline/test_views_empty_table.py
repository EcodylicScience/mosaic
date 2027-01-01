"""A camera whose table has no rows is read as an empty table with its variant's columns."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import _views as views_module
from mosaic.core.pipeline.graph import plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.parquet_reader import empty_frame, parse_footer
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.core.track_library.sleap import empty_sleap_tracks
from mosaic.core.track_library.ultralytics_tracks import (
    UltralyticsTracksConverter,
    UltralyticsTracksParams,
)
from mosaic.core.track_converter import EntryHints
from tests.helpers import (
    ParallelViewsFeature,
    ViewsFeature,
    add_tracks_table,
    camera_variants,
    entry_error_reasons,
    make_dataset,
    mark_as_source,
    output_mtimes,
    record_no_rows,
    registered_features,
    result_outputs,
    set_tracks_cell,
    track_table,
    views_recipe,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")
STEP: Final = "lined"

Writer = Literal["sleap", "ultralytics"]


def _key(entry: Entry) -> str:
    return make_entry_key(*entry)


class _Describing(ParallelViewsFeature):
    """A views feature whose output states what each camera's table looks like."""

    name = "views-probe-describing"

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "camera": camera,
                    "rows": len(table),
                    "columns": json.dumps(_columns(table)),
                }
                for camera, table in sorted(views.items())
            ]
        )


def _columns(table: pd.DataFrame) -> list[list[str]]:
    return [[str(name), str(dtype)] for name, dtype in table.dtypes.items()]


def _sleap_empty(directory: Path) -> pd.DataFrame:
    return empty_sleap_tracks()


def _ultralytics_empty(directory: Path) -> pd.DataFrame:
    raw = directory / "predictions.parquet"
    pd.DataFrame(columns=["kpx0", "kpy0", "kpp0"], dtype="float64").to_parquet(raw)
    return UltralyticsTracksConverter().convert(
        raw, UltralyticsTracksParams(), EntryHints(fps=30.0)
    )


WRITERS: Final[dict[Writer, Callable[[Path], pd.DataFrame]]] = {
    "sleap": _sleap_empty,
    "ultralytics": _ultralytics_empty,
}


def _table_path(ds: Dataset, variant: str, entry: Entry) -> Path:
    return (
        tracks_variant_root(ds.get_root("tracks"), variant) / f"{_key(entry)}.parquet"
    )


def _empty(ds: Dataset, variant: str, entry: Entry, writer: Writer = "sleap") -> None:
    """Leave the table of *entry* as a tracker writes one that saw no animal."""
    path = _table_path(ds, variant, entry)
    WRITERS[writer](path.parent).to_parquet(path)
    (path.parent / "predictions.parquet").unlink(missing_ok=True)
    record_no_rows(ds, variant, entry)


def _add_columns(
    ds: Dataset, variant: str, entry: Entry, columns: Mapping[str, int | float | str]
) -> None:
    path = _table_path(ds, variant, entry)
    table = pd.read_parquet(path)
    for name, value in columns.items():
        table[name] = value
    table.to_parquet(path)


def _described(ds: Dataset, result: Result, entry: Entry) -> dict[str, object]:
    output = result_outputs(ds, result)[_key(entry)]
    of_b = output[output["camera"] == "b"]
    [columns] = of_b["columns"].astype(str).tolist()
    return {"rows": of_b["rows"].tolist(), "columns": json.loads(columns)}


def _cameras_with_two_entries(ds: Dataset) -> dict[str, str]:
    """Variants of ``a`` and ``b`` over ``X`` and ``Z``, ``b`` with its own column."""
    views = camera_variants(ds, X, Z)
    _add_columns(ds, views["b"], Z, {"only_b": 1.5})
    return views


@pytest.fixture(autouse=True)
def views_feature() -> Generator[None]:
    with registered_features(ViewsFeature):
        yield


@pytest.mark.parametrize("alone", [False, True], ids=["all", "scoped"])
@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("writer", ["sleap", "ultralytics"])
def test_a_table_without_rows_has_the_columns_of_its_variant(
    tmp_path: Path, writer: Writer, mode: str, alone: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _cameras_with_two_entries(ds)
    _empty(ds, views["b"], X, writer)

    result = run_feature(
        ds,
        _Describing(params={"views": views}),
        scope=Scope(entries=[X]) if alone else None,
        parallel_workers=2,
        parallel_mode=mode,
    )

    expected = _columns(pd.read_parquet(_table_path(ds, views["b"], Z)))
    assert _described(ds, result, X) == {"rows": [0], "columns": expected}


def test_a_blank_row_count_is_read_from_the_footer(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _cameras_with_two_entries(ds)
    _empty(ds, views["b"], X)
    set_tracks_cell(ds, "n_rows", "", entry=X)

    result = run_feature(ds, _Describing(params={"views": views}))

    expected = _columns(pd.read_parquet(_table_path(ds, views["b"], Z)))
    assert _described(ds, result, X) == {"rows": [0], "columns": expected}


@pytest.mark.parametrize("reverse", [False, True], ids=["index-order", "reversed"])
def test_the_columns_are_the_union_over_the_tables_with_rows(
    tmp_path: Path, reverse: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Y, Z)
    _add_columns(ds, views["b"], Z, {"first": 0.5, "second": 2.5})
    _add_columns(ds, views["b"], Y, {"first": 1})
    _empty(ds, views["b"], X)
    if reverse:
        path = tracks_index_path(ds)
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows.iloc[::-1].to_csv(path, index=False)

    result = run_feature(ds, _Describing(params={"views": views}))

    shared = _columns(track_table(*Y))
    assert _described(ds, result, X) == {
        "rows": [0],
        "columns": [*shared, ["first", "int64"], ["second", "float64"]],
    }


def test_a_torn_table_of_the_variant_gives_no_column(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Y, Z)
    _empty(ds, views["b"], X)
    _ = _table_path(ds, views["b"], Y).write_bytes(b"torn")
    path = _table_path(ds, views["b"], Z)
    table = pd.read_parquet(path)
    # An index that is not a range is stored as a column of the file.
    table.index = pd.Index(table.index.to_numpy() ** 2)
    table.to_parquet(path)

    result = run_feature(
        ds, _Describing(params={"views": views}), scope=Scope(entries=[X])
    )

    expected = _columns(pd.read_parquet(path))
    assert _described(ds, result, X) == {"rows": [0], "columns": expected}


def test_a_row_whose_columns_do_not_parse_gives_no_column(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Y, Z)
    _empty(ds, views["b"], X)
    mark_as_source(ds, [Y])
    set_tracks_cell(ds, "table_columns", "bad", entry=Y)

    result = run_feature(
        ds, _Describing(params={"views": views}), scope=Scope(entries=[X])
    )

    expected = _columns(pd.read_parquet(_table_path(ds, views["b"], Z)))
    assert _described(ds, result, X) == {"rows": [0], "columns": expected}


def test_an_empty_frame_has_the_types_of_the_read_table(tmp_path: Path) -> None:
    path = tmp_path / "table.parquet"
    pd.DataFrame(
        {
            "count": [1],
            "value": [0.5],
            "name": ["a"],
            "kind": pd.Categorical(["a"]),
            "parts": [[1, 2]],
        }
    ).to_parquet(path)

    frame = empty_frame(parse_footer(path).columns)

    assert len(frame) == 0
    assert _columns(frame) == _columns(pd.read_parquet(path))


def test_an_entry_of_tables_without_rows_is_written_empty(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _cameras_with_two_entries(ds)
    for variant in views.values():
        _empty(ds, variant, X)

    result = run_feature(ds, ViewsFeature(params={"views": views}), execution_id="ALL")

    table = result_outputs(ds, result)[_key(X)]
    assert len(table) == 0
    assert "only_b" in table.columns
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    assert rows.set_index("sequence").loc["x", "n_rows"] == 0
    assert entry_error_reasons(ds.base_dir, "ALL") == {}


def test_a_variant_without_a_table_with_rows_lacks_its_camera(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Z)
    for entry in (X, Z):
        _empty(ds, views["b"], entry)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(
            ds, ViewsFeature(params={"views": views}), execution_id="NO_ROWS"
        )

    assert entry_error_reasons(ds.base_dir, "NO_ROWS") == {
        _key(X): "view_missing",
        _key(Z): "view_missing",
    }


def _spy_on_variant_columns(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []
    read = views_module.variant_columns

    def spy(ds: Dataset, variant: str) -> pd.DataFrame | None:
        asked.append(variant)
        return read(ds, variant)

    monkeypatch.setattr(views_module, "variant_columns", spy)
    return asked


def test_the_columns_are_read_for_a_computed_entry_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "full")
    views = camera_variants(ds, X, Z)
    set_tracks_cell(ds, "n_rows", "", entry=X)
    asked = _spy_on_variant_columns(monkeypatch)

    _ = run_feature(ds, ViewsFeature(params={"views": views}))

    assert asked == []

    ds = make_dataset(tmp_path / "empty")
    views = camera_variants(ds, X, Y, Z)
    for entry in (X, Y):
        _empty(ds, views["b"], entry)

    _ = run_feature(ds, ViewsFeature(params={"views": views}))

    assert asked == [views["b"]]

    _ = run_feature(ds, ViewsFeature(params={"views": views}))

    assert asked == [views["b"]]


def test_a_new_column_of_another_table_waits_for_an_overwrite(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Z)
    _empty(ds, views["b"], X)
    recipe = views_recipe(views)
    _ = run_pipeline(ds, recipe)
    planned = plan_pipeline(ds, recipe).step(STEP)
    result = Result(feature=planned.storage_name, run_id=planned.run_id)
    assert result.run_id is not None
    before = output_mtimes(ds, result)

    table = track_table(*Z)
    table["added"] = 1.0
    add_tracks_table(ds, views["b"], table, camera="b", consumed_composition="raw-b")

    root = feature_run_root(ds, result.feature, result.run_id)
    params = read_run_params(root).params
    [record] = [
        record
        for record in inventory(ds, kinds=["feature"]).records
        if (record.name, record.run_id) == (result.feature, result.run_id)
    ]
    assert drifted_entries(ds, result.feature, result.run_id, params) == (Z,)
    assert record.drift == (Z,)
    assert plan_pipeline(ds, recipe).step(STEP).drift == (Z,)

    _ = run_pipeline(ds, recipe)

    after = output_mtimes(ds, result)
    assert after[_key(X)] == before[_key(X)]
    assert after[_key(Z)] != before[_key(Z)]
    assert "added" not in result_outputs(ds, result)[_key(X)].columns

    _ = run_feature(ds, ViewsFeature(params={"views": views}), overwrite=True)

    assert "added" in result_outputs(ds, result)[_key(X)].columns
