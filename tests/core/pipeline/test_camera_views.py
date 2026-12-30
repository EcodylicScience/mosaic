"""Several camera variants of one sequence, named as one mapping.

``CameraViews`` names a tracks variant or a feature run for each camera, and
``select_view_rows`` gives the tracks rows of the variants, one for each entry and
camera.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.tracks_index import (
    ROW_TABLE_COLUMNS,
    row_tables,
    select_view_rows,
    tracks_rows,
    write_tracks_row,
)
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.types import (
    BodyScaleResult,
    CameraViews,
    NNResult,
    Result,
    ResultColumn,
)
from tests.helpers import make_dataset, track_table

_A = "convert-x.0.1-aaaaaaaaaa"
_B = "convert-x.0.1-bbbbbbbbbb"


class _ViewParams(Params):
    views: CameraViews


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param({"b": "v2", "a": "v1"}, {"a": "v1", "b": "v2"}, id="variants"),
        pytest.param(
            {"b": {"feature": "speed"}, "a": {"feature": "speed", "run_id": "r"}},
            {"a": {"feature": "speed", "run_id": "r"}, "b": {"feature": "speed"}},
            id="runs",
        ),
    ],
)
def test_the_order_of_a_mapping_carries_no_meaning(
    first: dict[str, object], second: dict[str, object]
) -> None:
    one = _ViewParams.model_validate({"views": first})
    other = _ViewParams.model_validate({"views": second})

    assert one.views.ordered() == other.views.ordered()
    assert [camera for camera, _ in one.views.ordered()] == ["a", "b"]
    assert hash_params(one.identity_dump()) == hash_params(other.identity_dump())


def test_a_view_is_a_variant_name_or_a_feature_run() -> None:
    run = Result(feature="speed", run_id="0.1-abc")

    assert CameraViews({"b": "v2", "a": "v1"}).ordered() == [("a", "v1"), ("b", "v2")]
    assert CameraViews({"b": run, "a": run}).ordered() == [("a", run), ("b", run)]


@pytest.mark.parametrize(
    ("views", "message"),
    [
        pytest.param({}, "at least two cameras", id="no-camera"),
        pytest.param({"a": "v1"}, "at least two cameras", id="one-camera"),
        pytest.param({"": "v1", "b": "v2"}, "blank camera", id="empty-camera"),
        pytest.param({" ": "v1", "b": "v2"}, "blank camera", id="blank-camera"),
        pytest.param({"x/y": "v1", "b": "v2"}, "forward slash", id="path-camera"),
        pytest.param({"a": "", "b": "v2"}, "empty variant", id="empty-variant"),
        pytest.param({"a": "  ", "b": "v2"}, "empty variant", id="blank-variant"),
        pytest.param(
            {"a": "v1", "b": {"feature": "speed"}},
            "Input should be",
            id="mixed-kinds",
        ),
    ],
)
def test_a_mapping_that_names_no_views_is_refused(
    views: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _ = CameraViews.model_validate(views)


@pytest.mark.parametrize(
    "view",
    [
        pytest.param(NNResult(run_id="r"), id="nn"),
        pytest.param(BodyScaleResult(run_id="r"), id="body-scale"),
        pytest.param(
            ResultColumn(feature="speed", run_id="r", column="speed"), id="column"
        ),
    ],
)
def test_a_view_of_a_result_subclass_is_refused(view: Result[str]) -> None:
    plain = Result(feature="speed", run_id="r")

    with pytest.raises(ValidationError, match="camera 'b'.*plain Result"):
        _ = CameraViews({"a": plain, "b": view})


def _write_rows(
    ds: Dataset, variant: str, camera: str, sequences: Sequence[str]
) -> None:
    for sequence in sequences:
        table = ds.get_root("tracks") / variant / f"g__{sequence}.parquet"
        table.parent.mkdir(parents=True, exist_ok=True)
        track_table("g", sequence).to_parquet(table)
        write_tracks_row(
            ds,
            run_id=variant,
            group="g",
            sequence=sequence,
            out_path=table,
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera=camera,
        )


def _rows_of(frame: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    return [
        (row["group"], row["sequence"], row["camera"], row["run_id"])
        for row in index_records(frame)
    ]


def test_each_view_gives_the_rows_of_its_own_variant(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write_rows(ds, _B, "b", ["s"])
    _write_rows(ds, _A, "a", ["s", "only-a"])
    _write_rows(ds, "convert-x.0.1-cccccccccc", "a", ["s"])
    rows = tracks_rows(ds)

    selected = select_view_rows(rows, CameraViews({"b": _B, "a": _A}))

    assert _rows_of(selected) == [
        ("g", "s", "a", _A),
        ("g", "only-a", "a", _A),
        ("g", "s", "b", _B),
    ]
    assert list(selected.columns) == list(rows.columns)
    assert set(ROW_TABLE_COLUMNS) <= set(selected.columns)
    tables = row_tables(ds, index_records(selected))
    assert [table.is_file() for table in tables] == [True, True, True]


def test_a_row_of_another_camera_than_its_view_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write_rows(ds, _A, "b", ["s"])
    _write_rows(ds, _B, "a", ["s"])

    with pytest.raises(ValueError) as refused:
        _ = select_view_rows(tracks_rows(ds), CameraViews({"a": _A, "b": _B}))

    message = str(refused.value)
    assert _A in message
    assert "names camera 'b'" in message
    assert "under camera 'a'" in message


@pytest.mark.parametrize("column", ["blank", "absent"])
def test_a_row_of_no_camera_is_refused_with_the_remedies(
    tmp_path: Path, column: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write_rows(ds, _A, "a", ["s"])
    _write_rows(ds, _B, "", ["s"])
    rows = tracks_rows(ds)
    if column == "absent":
        rows = rows.drop(columns="camera")

    with pytest.raises(ValueError) as refused:
        _ = select_view_rows(rows, CameraViews({"a": _A, "b": _B}))

    message = str(refused.value)
    assert "mosaic reconcile --apply" in message
    assert "track the camera again" in message


def test_views_over_feature_runs_select_no_tracks_rows(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    run = Result(feature="speed", run_id="0.1-abc")

    with pytest.raises(ValueError, match="names a feature run"):
        _ = select_view_rows(tracks_rows(ds), CameraViews({"a": run, "b": run}))
