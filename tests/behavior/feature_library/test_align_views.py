"""The rows and columns of several camera tables on one camera's frames."""

from __future__ import annotations

import tracemalloc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.align_views import AlignViews, aligned_table
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.clock_index import (
    EntryClocks,
    clock_index_path,
    read_entry_clocks,
)
from mosaic.core.pipeline.graph import validation_report
from mosaic.core.pipeline.index import drifted_entries, feature_run_root
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.types import Result
from mosaic.core.pipeline.types.views import stand_in_views
from mosaic.core.session_clock import CameraClock, PairCounts, pair_frames
from mosaic.tracking import register_ops
from tests.helpers import (
    TREX_STEP,
    add_videos,
    camera_variant,
    declare_source,
    empty_tracks_table,
    entry_error_reasons,
    feature_record,
    frame_times,
    logged_events,
    make_dataset,
    output_bytes,
    result_outputs,
    stores_dir,
    view_clip,
    views_dir,
    write_clocked_store,
    write_view_frametimes,
)

_META = ["frame", "time", "group", "sequence"]
_NULL = float("nan")


def _clock(
    camera: str,
    times: Sequence[float],
    *,
    period_s: float = 0.1,
    first_frame: int = 0,
) -> CameraClock:
    """A clock whose media frames from *first_frame* on are at *times*."""
    session = np.asarray(times, dtype=np.float64)
    return CameraClock(
        camera=camera,
        kind="timestamps",
        provenance="measured",
        clock_id="one",
        placed=True,
        period_s=period_s,
        n_gaps=0,
        max_gap_s=0.0,
        residual_s=None,
        frame=first_frame + np.arange(session.size, dtype=np.int64),
        session_time=session,
    )


def _steady(camera: str, n_frames: int, *, start: float = 0.0) -> CameraClock:
    """A clock of *n_frames* at 10 fps from *start* on."""
    return _clock(camera, [start + 0.1 * frame for frame in range(n_frames)])


def _table(
    frames: Sequence[int] | npt.NDArray[np.int_],
    columns: Mapping[str, npt.ArrayLike] | None = None,
    *,
    time: bool = True,
    entry: tuple[str, str] = ("g", "s"),
) -> pd.DataFrame:
    """A table of *frames* of one entry, its time a tenth of the frame."""
    table = pd.DataFrame({"frame": np.asarray(frames, dtype=np.int64)})
    if time:
        table["time"] = table["frame"] * 0.1
    table["group"] = entry[0]
    table["sequence"] = entry[1]
    for name, values in (columns or {}).items():
        table[name] = np.asarray(values)
    return table


def _aligned(
    tables: Mapping[str, pd.DataFrame],
    clocks: Mapping[str, CameraClock],
    *,
    reference: str = "a",
    ids: Literal["per_view", "shared"] = "per_view",
    tolerance_s: float | None = None,
) -> tuple[pd.DataFrame, tuple[PairCounts, ...]]:
    return aligned_table(
        tables,
        clocks,
        reference=reference,
        ids=ids,
        tolerance_s=tolerance_s,
        who="align-views",
    )


def _floats(table: pd.DataFrame, column: str) -> list[float]:
    """The values of *column*, NaN for a null."""
    return table[column].to_numpy(dtype=np.float64, na_value=np.nan).tolist()


def _same(values: list[float], expected: Sequence[float]) -> bool:
    return np.allclose(values, expected, equal_nan=True)


def _two_cameras(n_frames: int = 3) -> dict[str, CameraClock]:
    return {"a": _steady("a", n_frames), "b": _steady("b", n_frames)}


def test_equal_clocks_put_each_value_on_its_frame() -> None:
    tables = {
        "b": _table([0, 1, 2], {"v": [10.0, 11.0, 12.0]}),
        "a": _table([0, 1, 2], {"v": [0.0, 1.0, 2.0]}),
    }

    out, counts = _aligned(tables, _two_cameras())

    assert list(out.columns) == [*_META, "v__a", "paired__b", "v__b"]
    assert out["frame"].dtype == np.int64
    assert out["frame"].tolist() == [0, 1, 2]
    assert _same(_floats(out, "time"), [0.0, 0.1, 0.2])
    assert out["group"].tolist() == ["g"] * 3
    assert out["sequence"].tolist() == ["s"] * 3
    assert out["paired__b"].dtype == bool
    assert out["paired__b"].tolist() == [True] * 3
    assert out["v__a"].dtype == np.float64
    assert out["v__a"].tolist() == [0.0, 1.0, 2.0]
    assert out["v__b"].tolist() == [10.0, 11.0, 12.0]
    assert [pair.paired for pair in counts] == [3]


def test_a_value_lands_on_the_frame_that_session_time_gives() -> None:
    a_times = [0.1 * frame for frame in range(12)]
    # Camera b starts two frames late and drops the frame at 0.5 s.
    b_times = [a_times[frame] for frame in (2, 3, 4, 6, 7, 8, 9, 10, 11)]
    clocks = {"a": _clock("a", a_times), "b": _clock("b", b_times)}
    tables = {
        "a": _table(range(12), {"v": np.arange(12.0)}),
        "b": _table(range(9), {"v": 100.0 + np.arange(9.0)}),
    }

    out, _ = _aligned(tables, clocks)

    expected = [_NULL, _NULL, 100, 101, 102, _NULL, 103, 104, 105, 106, 107, 108]
    assert out["frame"].tolist() == list(range(12))
    assert _same(_floats(out, "v__a"), np.arange(12.0).tolist())
    assert _same(_floats(out, "v__b"), expected)
    assert out["paired__b"].tolist() == [not np.isnan(v) for v in expected]


@pytest.mark.parametrize("reference", ["a", "b"])
def test_unpaired_frames_are_counted_from_the_reference(reference: str) -> None:
    clocks = {"a": _steady("a", 4), "b": _clock("b", [0.1, 0.2, 0.3, 5.0])}
    tables = {
        "a": _table(range(4), {"v": np.arange(4.0)}),
        "b": _table(range(4), {"v": np.arange(4.0)}),
    }
    other = "b" if reference == "a" else "a"

    out, counts = _aligned(tables, clocks, reference=reference)

    assert out["frame"].tolist() == [0, 1, 2, 3]
    lone = 0 if reference == "a" else 3
    assert out["paired__" + other].tolist() == [row != lone for row in range(4)]
    assert np.isnan(_floats(out, "v__" + other)[lone])
    assert counts == (pair_frames(clocks[reference], clocks[other]).counts,)
    assert counts[0].camera_a == reference
    assert (counts[0].unpaired_a, counts[0].unpaired_b) == (1, 1)


def test_shared_ids_join_on_the_animal() -> None:
    tables = {
        "a": _table([0, 0, 1, 1], {"id": [1, 2, 1, 2], "v": [1.0, 2.0, 3.0, 4.0]}),
        "b": _table([0, 0, 1, 1], {"id": [2, 3, 2, 3], "v": [5.0, 6.0, 7.0, 8.0]}),
    }

    out, counts = _aligned(tables, _two_cameras(2), ids="shared")

    # The counts are of frames, however many rows a frame has.
    assert (counts[0].paired, counts[0].unpaired_a, counts[0].unpaired_b) == (2, 0, 0)
    assert list(out.columns) == [*_META, "id", "v__a", "paired__b", "v__b"]
    assert out["frame"].tolist() == [0, 0, 0, 1, 1, 1]
    assert out["id"].dtype == np.int64
    assert out["id"].tolist() == [1, 2, 3, 1, 2, 3]
    assert _same(_floats(out, "v__a"), [1, 2, _NULL, 3, 4, _NULL])
    assert _same(_floats(out, "v__b"), [_NULL, 5, 6, _NULL, 7, 8])
    assert out["paired__b"].tolist() == [True] * 6


def test_a_reference_frame_of_another_camera_alone_is_interpolated() -> None:
    reference = _table([0, 1, 3, 4], {"v": np.arange(4.0)})
    reference["time"] = [100.0, 100.1, 200.3, 200.4]
    tables = {"a": reference, "b": _table(range(5), {"v": np.arange(5.0)})}

    out, _ = _aligned(tables, _two_cameras(5))

    assert out["frame"].tolist() == [0, 1, 2, 3, 4]
    assert _same(_floats(out, "time"), [100.0, 100.1, 150.2, 200.3, 200.4])
    assert np.isnan(_floats(out, "v__a")[2])


def test_time_does_not_step_backwards_where_the_clock_lost_frames() -> None:
    # The camera lost five frames after frame 9, and the reference table counts
    # time from the frame number and the mean rate.
    session = [0.1 * frame + (0.5 if frame >= 10 else 0.0) for frame in range(20)]
    clocks = {"a": _clock("a", session), "b": _clock("b", session)}
    rate = 19 / session[-1]
    rows = [frame for frame in range(20) if not 9 <= frame <= 14]
    reference = _table(rows, {"v": np.arange(len(rows), dtype=np.float64)})
    reference["time"] = reference["frame"] / rate
    tables = {"a": reference, "b": _table(range(20), {"v": np.arange(20.0)})}

    out, _ = _aligned(tables, clocks)

    assert out["frame"].tolist() == list(range(20))
    assert (np.diff(_floats(out, "time")) > 0).all()


def test_a_gap_is_interpolated_over_session_time() -> None:
    session = [0.0, 0.1, 0.2, 0.7, 0.8, 0.9]
    clocks = {"a": _clock("a", session), "b": _clock("b", session)}
    reference = _table([0, 5])
    # The two stated frames are 10 s and 10.9 s past their session times.
    reference["time"] = [10.0, 11.8]

    out, _ = _aligned({"a": reference, "b": _table(range(6))}, clocks)

    assert _same(_floats(out, "time"), [10.0, 10.2, 10.4, 11.4, 11.6, 11.8])


def test_frames_outside_the_stated_ones_keep_the_offset_of_the_end() -> None:
    reference = _table([2, 4])
    reference["time"] = [100.2, 200.4]

    out, _ = _aligned({"a": reference, "b": _table(range(7))}, _two_cameras(7))

    expected = [100.0, 100.1, 100.2, 150.3, 200.4, 200.5, 200.6]
    assert _same(_floats(out, "time"), expected)


def test_a_stated_time_is_kept_to_the_bit() -> None:
    # Values that no sum of a session time and an offset need give back, among
    # them one that steps backwards, which is the table's own statement.
    stated = [0.1 + 0.2, 1 / 3, 1e-9, 7 / 11]
    reference = _table([1, 1, 2, 4, 4, 5], {"id": [1, 2, 1, 1, 2, 1]})
    reference["time"] = [_NULL, stated[0], stated[1], stated[2], _NULL, stated[3]]
    other = _table(range(7), {"id": [1] * 7})

    out, _ = _aligned({"a": reference, "b": other}, _two_cameras(7), ids="shared")

    at = dict(zip(out["frame"].tolist(), _floats(out, "time")))
    assert [at[1], at[2], at[4], at[5]] == stated


def test_a_repeated_session_time_gives_no_step_backwards() -> None:
    session = [0.0, 0.1, 0.1, 0.1, 0.1, 0.2]
    clocks = {"a": _clock("a", session), "b": _clock("b", session)}
    reference = _table([0, 1, 3, 5])
    reference["time"] = [5.0, 6.0, 7.0, 8.0]
    tables = {"a": reference, "b": _table(range(6))}

    out, _ = _aligned(tables, clocks)

    assert (np.diff(_floats(out, "time")) >= 0).all()


def test_a_frame_at_the_session_time_of_a_stated_one_takes_its_time_to_the_bit() -> (
    None
):
    # Values whose sums of a time and a difference round to a neighbor, before
    # the first stated frame, before the later one and after the last one.
    session = [0.8, 0.8, 1.5, 2.0, 2.0, 2.0]
    clocks = {"a": _clock("a", session), "b": _clock("b", session)}
    # A null time keeps the row of a frame that no frame of b pairs with.
    reference = _table(range(6))
    reference["time"] = [_NULL, 0.2, _NULL, _NULL, 0.9, _NULL]

    out, _ = _aligned({"a": reference, "b": _table(range(6))}, clocks)

    time = _floats(out, "time")
    assert [time[0], time[3], time[5]] == [0.2, 0.9, 0.9]
    assert (np.diff(time) >= 0).all()


def test_frames_that_do_not_start_at_zero_are_read_by_their_number() -> None:
    # Camera b is one frame later than a, and a has no row for frame 102.
    clocks = {
        "a": _clock("a", [0.0, 0.1, 0.2, 0.3], first_frame=100),
        "b": _clock("b", [0.1, 0.2, 0.3, 0.4], first_frame=50),
    }
    reference = _table([100, 101, 103], {"v": [0.0, 1.0, 3.0]})
    reference["time"] = [7.0, 7.1, 7.3]
    tables = {
        "a": reference,
        "b": _table(range(50, 54), {"v": [10.0, 11.0, 12.0, 13.0]}),
    }

    out, _ = _aligned(tables, clocks)

    assert out["frame"].tolist() == [100, 101, 102, 103]
    assert _same(_floats(out, "time"), [7.0, 7.1, 7.2, 7.3])
    assert out["paired__b"].tolist() == [False, True, True, True]
    assert _same(_floats(out, "v__b"), [_NULL, 10.0, 11.0, 12.0])


def test_a_null_time_is_filled_as_a_missing_row_is() -> None:
    reference = _table(range(4))
    reference["time"] = [_NULL, 100.1, _NULL, _NULL]
    tables = {"a": reference, "b": _table(range(4))}

    out, _ = _aligned(tables, _two_cameras(4))

    assert _same(_floats(out, "time"), [100.0, 100.1, 100.2, 100.3])


def test_the_time_of_a_frame_is_the_first_non_null_of_its_rows() -> None:
    reference = _table([0, 0], {"id": [1, 2]})
    reference["time"] = [_NULL, 7.0]
    tables = {"a": reference, "b": _table([0, 0], {"id": [1, 2]})}

    out, _ = _aligned(tables, _two_cameras(1), ids="shared")

    assert _floats(out, "time") == [7.0, 7.0]


@pytest.mark.parametrize("column", [None, _NULL])
def test_a_reference_without_times_gives_session_time(column: float | None) -> None:
    reference = _table(range(3), time=False)
    if column is not None:
        reference["time"] = column
    clocks = {"a": _steady("a", 3, start=5.0), "b": _steady("b", 3, start=5.0)}

    out, _ = _aligned({"a": reference, "b": _table(range(3))}, clocks)

    assert _same(_floats(out, "time"), [5.0, 5.1, 5.2])


def test_each_other_camera_is_paired_with_the_reference() -> None:
    fast = [0.04 + 0.05 * frame for frame in range(4)]
    clocks = {
        "c": _clock("c", fast, period_s=0.05),
        "a": _steady("a", 3, start=0.04),
        "b": _steady("b", 3),
    }
    tables = {name: _table(range(3), {"v": np.arange(3.0)}) for name in clocks}

    out, counts = _aligned(tables, clocks, reference="b")

    assert list(out.columns) == [
        *_META,
        "paired__a",
        "v__a",
        "v__b",
        "paired__c",
        "v__c",
    ]
    assert [(pair.camera_a, pair.camera_b) for pair in counts] == [
        ("b", "a"),
        ("b", "c"),
    ]
    assert [pair.tolerance_s for pair in counts] == [0.05, 0.025]
    assert out["paired__a"].tolist() == [True, True, True]
    assert out["paired__c"].tolist() == [False, True, True]


@pytest.mark.parametrize("b_frames", [[0, 1], [0]])
def test_integers_and_booleans_are_nullable(
    b_frames: list[int], tmp_path: Path
) -> None:
    columns: dict[str, npt.ArrayLike] = {"count": [3, 4], "flag": [True, False]}
    tables = {
        "a": _table([0, 1], columns),
        "b": _table(
            b_frames,
            {"count": [3, 4][: len(b_frames)], "flag": [True, False][: len(b_frames)]},
        ),
    }

    out, _ = _aligned(tables, _two_cameras(2))
    path = tmp_path / "aligned.parquet"
    out.to_parquet(path)
    read = pd.read_parquet(path)

    for table in (out, read):
        for camera in ("a", "b"):
            assert table[f"count__{camera}"].dtype == pd.Int64Dtype()
            assert table[f"flag__{camera}"].dtype == pd.BooleanDtype()
    assert int(read["count__b"].isna().sum()) == 2 - len(b_frames)


def test_bookkeeping_and_camera_columns_are_left_out() -> None:
    table = _table(
        [0],
        {
            "nn_id": [2],
            "label": ["groom"],
            "fps": [10.0],
            "camera": ["a"],
            "arena": ["left"],
        },
    )

    out, _ = _aligned({"a": table, "b": table}, _two_cameras(1))

    assert list(out.columns) == [*_META, "arena__a", "paired__b", "arena__b"]


def _without(column: str) -> pd.DataFrame:
    return _table([0, 1], {"v": [1.0, 2.0]}).drop(columns=column)


_ONE_ROW = "one row per frame is needed"
_NO_ENTRY = "so its rows name no entry"
_INDIVIDUALS = (
    "rows are about individuals, and ids of two views do not name the same animals. "
    "Set ids='shared' if they do, or reduce each view with `frame-aggregate` first"
)


@pytest.mark.parametrize(
    ("table", "ids", "stated"),
    [
        (_without("frame"), "per_view", [_ONE_ROW, "'frame'", "summarize it"]),
        (_without("group"), "per_view", [_NO_ENTRY, "'group'"]),
        (_without("sequence"), "per_view", [_NO_ENTRY, "'sequence'"]),
        (_table([0, 1], {"id": [1, 1]}), "per_view", [_INDIVIDUALS]),
        (
            _table([0, 1], {"id1": [1, 1], "id2": [2, 2]}),
            "shared",
            ["id1, id2", "has id", "same identity columns"],
        ),
        (
            _table([0, 0], {"id": [1, 1], "arena": ["left", "right"]}),
            "shared",
            [
                "several rows for frame 0, one per `arena`",
                "`filter_expr` of `frame-aggregate`, such as `arena == 'left'`",
            ],
        ),
        (
            _table([0, 0], {"id": [1, 1], "v": [1.0, 2.0]}),
            "shared",
            ["several rows for frame 0.", "`filter_expr` of `frame-aggregate`."],
        ),
        (
            _table([0, 2], {"id": [1, 1]}),
            "shared",
            ["frame 2", "its clock lacks"],
        ),
        (
            _table([0, 1], {"id": [1, 1]}, entry=("g", "t")),
            "shared",
            ["('g', 't')", "('g', 's')"],
        ),
    ],
    ids=[
        "no-frame",
        "no-group",
        "no-sequence",
        "id-per-view",
        "other-identity",
        "repeated-arena",
        "repeated",
        "outside-clock",
        "two-entries",
    ],
)
def test_a_table_of_another_shape_is_refused(
    table: pd.DataFrame,
    ids: Literal["per_view", "shared"],
    stated: list[str],
) -> None:
    reference = _table([0, 1], {"id": [1, 1]} if ids == "shared" else None)

    with pytest.raises(ValueError) as refused:
        _ = _aligned({"a": reference, "b": table}, _two_cameras(2), ids=ids)

    message = str(refused.value)
    assert message.startswith("[align-views] camera 'b'")
    for text in stated:
        assert text in message
    if "such as" not in " ".join(stated):
        assert "such as" not in message
    if _NO_ENTRY in stated:
        assert _ONE_ROW not in message


def test_two_entries_in_one_table_are_refused() -> None:
    table = _table([0, 1])
    table.loc[1, "sequence"] = "t"

    with pytest.raises(ValueError, match="camera 'b'.*\\('g', 't'\\)"):
        _ = _aligned({"a": _table([0, 1]), "b": table}, _two_cameras(2))


@pytest.mark.parametrize("dtype", [object, "string", "category"])
def test_the_filter_for_a_missing_text_id_drops_the_rows_without_one(
    dtype: str | type,
) -> None:
    """``frame-aggregate`` applies it with ``DataFrame.query``."""
    ids = pd.Series(["left", None], dtype=dtype)
    table = _table([0, 1], {"id": ids})

    with pytest.raises(ValueError) as refused:
        _ = _aligned({"a": table, "b": table}, _two_cameras(2), ids="shared")

    stated = str(refused.value).rsplit("Drop them", 1)[1]
    expression = stated.split("`filter_expr` such as `")[1].split("`")[0]
    assert list(table.query(expression)["id"]) == ["left"]


def _pair_ids(id2: int) -> dict[str, npt.ArrayLike]:
    return {"id1": [0, 0], "id2": [1, id2]}


@pytest.mark.parametrize(
    ("columns", "stated"),
    [
        ({"id": [0, -2]}, "a negative `id`, -2"),
        ({"id": [0, -1]}, "a negative `id`, -1"),
        ({"id": np.asarray([0, -2], dtype=object)}, "a negative `id`, -2"),
        (_pair_ids(-2), "a negative `id2`, -2"),
    ],
    ids=["unassigned", "minus-one", "object-integers", "pair"],
)
def test_a_negative_id_is_refused(
    columns: dict[str, npt.ArrayLike], stated: str
) -> None:
    tables = {name: _table([0, 1], columns) for name in ("a", "b")}

    with pytest.raises(ValueError) as refused:
        _ = _aligned(tables, _two_cameras(2), ids="shared")

    message = str(refused.value)
    assert message.startswith("[align-views] camera 'a'")
    assert stated in message
    named = "id1, id2" if "id2" in columns else "id"
    assert f"`frame-aggregate`, with {named} in its `subgroup_col`" in message
    assert "`filter_expr`" in message


@pytest.mark.parametrize(
    ("frames", "ids"),
    [([0, 1], [1.0, _NULL]), ([0, 0, 1], [_NULL, _NULL, 1.0])],
    ids=["in-both-cameras", "two-in-a-frame"],
)
def test_a_missing_id_is_refused(frames: list[int], ids: list[float]) -> None:
    table = _table(frames, {"id": ids})
    missing = int(np.isnan(ids).sum())

    with pytest.raises(ValueError) as refused:
        _ = _aligned({"a": table, "b": table}, _two_cameras(2), ids="shared")

    message = str(refused.value)
    assert message.startswith("[align-views] camera 'a'")
    assert f"{missing} of its rows without `id`" in message
    assert "`frame-aggregate`, with id in its `subgroup_col`" in message
    assert "`filter_expr`" in message


@pytest.mark.parametrize(
    ("columns", "stated"),
    [
        ({"id": [-2, -3]}, "`id`"),
        ({"id": [_NULL, -2.0]}, "`id`"),
        ({"id1": [0, -2], "id2": [-2, 1]}, "`id1` and `id2`"),
    ],
    ids=["unassigned", "missing-or-unassigned", "pairs-without-both"],
)
def test_a_camera_without_an_identified_animal_is_refused_without_a_filter(
    columns: dict[str, npt.ArrayLike], stated: str
) -> None:
    named = {name: [0, 1] for name in columns}
    tables = {"a": _table([0, 1], named), "b": _table([0, 1], columns)}

    with pytest.raises(ValueError) as refused:
        _ = _aligned(tables, _two_cameras(2), ids="shared")

    message = str(refused.value)
    assert message.startswith("[align-views] camera 'b'")
    assert "has no identified animal in this entry" in message
    assert f"no row has {stated} of 0 or above" in message
    assert "cannot be aligned under ids='shared'" in message
    assert "frame-aggregate" not in message
    assert "filter_expr" not in message


@pytest.mark.parametrize("text", [None, object])
def test_text_ids_beside_number_ids_are_refused(text: type[object] | None) -> None:
    tables = {"a": _table([0], {"id": [1]}), "b": _table([0])}
    tables["b"]["id"] = pd.Series(["1"], dtype=text)

    with pytest.raises(ValueError) as refused:
        _ = _aligned(tables, _two_cameras(1), ids="shared")

    message = str(refused.value)
    assert message.startswith("[align-views] camera 'b'")
    assert f"`id` of dtype {tables['b']['id'].dtype}" in message
    assert "camera 'a' has it of dtype int64" in message


@pytest.mark.parametrize("dtype", ["Int64", "float64", "object"])
def test_number_ids_of_another_dtype_are_joined(
    dtype: Literal["Int64", "float64", "object"],
) -> None:
    other = _table([0, 0], {"v": [3.0, 4.0]})
    other["id"] = pd.Series([1, 2]).astype(dtype)
    tables = {"a": _table([0, 0], {"id": [1, 2], "v": [1.0, 2.0]}), "b": other}

    out, _ = _aligned(tables, _two_cameras(1), ids="shared")

    assert out["v__a"].tolist() == [1.0, 2.0]
    assert out["v__b"].tolist() == [3.0, 4.0]


def test_an_all_null_id_counts_as_absent() -> None:
    table = _table([0, 1], {"id": [_NULL, _NULL], "v": [1.0, 2.0]})

    out, _ = _aligned({"a": table, "b": table}, _two_cameras(2))

    assert list(out.columns) == [*_META, "v__a", "paired__b", "v__b"]
    assert out["frame"].tolist() == [0, 1]


def test_pair_rows_join_on_both_ids_and_the_perspective() -> None:
    columns: dict[str, npt.ArrayLike] = {
        "perspective": [0, 1],
        "id1": [1, 2],
        "id2": [2, 1],
    }
    tables = {
        "a": _table([0, 0], {**columns, "v": [1.0, 2.0]}),
        "b": _table([0, 0], {**columns, "v": [3.0, 4.0]}).iloc[::-1],
    }

    out, _ = _aligned(tables, _two_cameras(1), ids="shared")

    assert list(out.columns) == [
        *_META,
        "id1",
        "id2",
        "perspective",
        "v__a",
        "paired__b",
        "v__b",
    ]
    assert out["id1"].tolist() == [1, 2]
    assert out["v__a"].tolist() == [1.0, 2.0]
    assert out["v__b"].tolist() == [3.0, 4.0]


@pytest.mark.parametrize("camera", ["40290137", "cam.1", "cam@2", "top view"])
def test_a_camera_name_is_a_column_suffix(camera: str) -> None:
    clocks = {"a": _steady("a", 1), camera: _steady(camera, 1)}
    tables = {"a": _table([0], {"v": [1.0]}), camera: _table([0], {"v": [2.0]})}

    out, _ = _aligned(tables, clocks)

    assert _floats(out, f"v__{camera}") == [2.0]
    assert out[f"paired__{camera}"].tolist() == [True]


def test_two_columns_of_one_name_are_refused_with_both_sources() -> None:
    clocks = {"a": _steady("a", 1), "b__a": _steady("b__a", 1)}
    tables = {"a": _table([0], {"x__b": [1.0]}), "b__a": _table([0], {"x": [2.0]})}

    with pytest.raises(ValueError) as refused:
        _ = _aligned(tables, clocks)

    message = str(refused.value)
    assert "'x__b__a'" in message
    assert "'x__b' of camera 'a'" in message
    assert "'x' of camera 'b__a'" in message


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    """A table without rows as a tracker writes it, every column an object."""
    return pd.DataFrame({name: pd.Series(dtype=object) for name in columns})


def test_an_empty_reference_gives_session_time_and_nulls() -> None:
    tables = {
        "a": _empty([*_META, "v"]),
        "b": _table(range(3), {"v": [1, 2, 3]}),
    }
    clocks = {"a": _steady("a", 3, start=5.0), "b": _steady("b", 3, start=5.0)}

    out, _ = _aligned(tables, clocks)

    assert out["frame"].dtype == np.int64
    assert _same(_floats(out, "time"), [5.0, 5.1, 5.2])
    assert out["group"].tolist() == ["g"] * 3
    assert np.isnan(_floats(out, "v__a")).all()
    assert out["v__b"].tolist() == [1, 2, 3]


def test_an_empty_other_table_gives_nulls_beside_paired_frames() -> None:
    tables = {
        "a": _table(range(3), {"v": [1.0, 2.0, 3.0]}),
        "b": _empty([*_META, "v"]),
    }

    out, _ = _aligned(tables, _two_cameras())

    assert out["paired__b"].tolist() == [True] * 3
    assert out["v__b"].isna().all()


@pytest.mark.parametrize("empty", ["a", "b"])
def test_an_empty_table_takes_the_key_of_the_others(empty: str) -> None:
    full = "b" if empty == "a" else "a"
    tables = {
        empty: _empty([*_META, "id"]),
        full: _table([0, 1], {"id": [4, 4], "v": [1.0, 2.0]}),
    }

    out, _ = _aligned(tables, _two_cameras(2), ids="shared")

    assert out["frame"].dtype == np.int64
    assert out["frame"].tolist() == [0, 1]
    assert out["id"].dtype == np.int64
    assert out["id"].tolist() == [4, 4]


def test_an_empty_table_with_an_id_is_accepted_beside_frame_rows() -> None:
    tables = {
        "a": _table([0], {"v": [1.0]}),
        "b": _empty([*_META, "id", "v"]),
    }

    out, _ = _aligned(tables, _two_cameras(1))

    assert list(out.columns) == [*_META, "v__a", "paired__b", "v__b"]


@pytest.mark.parametrize("ids", ["per_view", "shared"])
def test_tables_that_are_all_empty_give_an_empty_table_with_every_column(
    ids: Literal["per_view", "shared"],
) -> None:
    columns = [*_META, "v"] if ids == "per_view" else [*_META, "id", "v"]
    tables = {"a": _empty(columns), "b": _empty(columns)}

    out, counts = _aligned(tables, {}, ids=ids)

    key = [] if ids == "per_view" else ["id"]
    assert list(out.columns) == [*_META, *key, "v__a", "paired__b", "v__b"]
    assert len(out) == 0
    assert out["frame"].dtype == np.int64
    assert out["paired__b"].dtype == bool
    assert counts == ()


def test_the_other_reference_keeps_the_names_and_swaps_the_flag() -> None:
    tables = {name: _table(range(3), {"v": np.arange(3.0)}) for name in ("a", "b")}

    from_a, _ = _aligned(tables, _two_cameras(), reference="a")
    from_b, _ = _aligned(tables, _two_cameras(), reference="b")

    assert list(from_a.columns) == [*_META, "v__a", "paired__b", "v__b"]
    assert list(from_b.columns) == [*_META, "paired__a", "v__a", "v__b"]


def test_session_times_can_be_negative() -> None:
    clocks = {"a": _steady("a", 3, start=-5.0), "b": _steady("b", 3, start=-4.9)}
    tables = {
        "a": _table(range(3), time=False),
        "b": _table(range(3), {"v": [0.0, 1.0, 2.0]}),
    }

    out, _ = _aligned(tables, clocks)

    assert _same(_floats(out, "time"), [-5.0, -4.9, -4.8])
    assert _same(_floats(out, "v__b"), [_NULL, 0.0, 1.0])


def test_the_join_of_a_long_recording_stays_small() -> None:
    n_frames, n_ids = 108_000, 4
    random = np.random.default_rng(0)
    frames = np.repeat(np.arange(n_frames), n_ids)
    tables = {
        name: _table(
            frames,
            {
                "id": np.tile(np.arange(n_ids), n_frames),
                **{f"v{i}": random.random(frames.size) for i in range(8)},
            },
        )
        for name in ("a", "b")
    }
    clocks = _two_cameras(n_frames)
    inputs = sum(int(t.memory_usage(deep=True).sum()) for t in tables.values())

    tracemalloc.start()
    try:
        out, _ = _aligned(tables, clocks, ids="shared")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(out) == n_frames * n_ids
    assert peak < 4 * inputs


@pytest.mark.parametrize(
    ("offset_s", "tolerance_s", "paired"),
    [
        (0.05, None, 1),
        (0.05, 1.0, 1),
        (0.049, None, 5),
        (0.04, None, 5),
        (0.04, 0.01, 0),
    ],
)
def test_cameras_half_a_period_apart_pair_once(
    offset_s: float, tolerance_s: float | None, paired: int
) -> None:
    clocks = {"a": _steady("a", 5), "b": _steady("b", 5, start=offset_s)}
    tables = {name: _table(range(5), {"v": np.arange(5.0)}) for name in clocks}

    out, counts = _aligned(tables, clocks, tolerance_s=tolerance_s)

    assert counts[0].paired == paired
    assert out["paired__b"].tolist() == [row < paired for row in range(5)]
    assert int(out["v__b"].notna().sum()) == paired


def test_cameras_without_a_common_moment_give_the_reference_rows() -> None:
    clocks = {"a": _steady("a", 3), "b": _steady("b", 3, start=100.0)}
    tables = {name: _table(range(3), {"v": np.arange(3.0)}) for name in clocks}

    out, counts = _aligned(tables, clocks)

    assert counts[0].paired == 0
    assert out["frame"].tolist() == [0, 1, 2]
    assert out["paired__b"].tolist() == [False] * 3
    assert out["v__b"].isna().all()
    assert out["v__a"].tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    ("reference", "paired", "unpaired_a", "unpaired_b"),
    [("a", 6, 6, 0), ("b", 6, 0, 6)],
)
def test_a_camera_at_half_the_rate_pairs_every_other_frame(
    reference: str, paired: int, unpaired_a: int, unpaired_b: int
) -> None:
    clocks = {
        "a": _clock("a", [frame / 60 for frame in range(12)], period_s=1 / 60),
        "b": _clock("b", [frame / 30 for frame in range(6)], period_s=1 / 30),
    }
    tables = {
        "a": _table(range(12), {"v": np.arange(12.0)}),
        "b": _table(range(6), {"v": np.arange(6.0)}),
    }
    other = "b" if reference == "a" else "a"

    out, counts = _aligned(tables, clocks, reference=reference)

    assert (counts[0].paired, counts[0].unpaired_a, counts[0].unpaired_b) == (
        paired,
        unpaired_a,
        unpaired_b,
    )
    assert int(out[f"paired__{other}"].sum()) == paired
    assert len(out) == (12 if reference == "a" else 6)


# --- A run of the feature ---------------------------------------------------------

E: Final[Entry] = ("g", "rec")
F: Final[Entry] = ("g", "rec2")
_FRAMES = 40
_FPS = 30.0
_OFFSETS: Final = {"a": 0.0, "b": 2 / _FPS + 0.005}
"""Camera ``b`` starts two frames and 5 ms after camera ``a``."""


def _clocked(
    base: Path,
    offsets: Mapping[str, float] = _OFFSETS,
    entries: Sequence[Entry] = (E,),
    *,
    fps: Mapping[tuple[Entry, str], float] | None = None,
    built: Sequence[Entry] | None = None,
) -> Dataset:
    """A dataset of one video per camera of *offsets*, timed by a declared rate.

    *fps* names the videos at another rate than 30, and *built* the entries whose
    clocks are built, by default all.
    """
    ds = make_dataset(base)
    rates: dict[tuple[Entry, str], float] = dict(fps or {})
    add_videos(
        ds,
        *(
            view_clip(
                camera,
                group=group,
                sequence=sequence,
                frames=_FRAMES,
                fps=rates.get(((group, sequence), camera), _FPS),
            )
            for group, sequence in entries
            for camera in offsets
        ),
    )
    _declare_offsets(ds, offsets)
    assert not ds.build_clocks(list(entries if built is None else built)).failed
    return ds


def _declare_offsets(ds: Dataset, offsets: Mapping[str, float]) -> None:
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": dict(offsets)}
    )


def _variants(ds: Dataset, *entries: Entry) -> dict[str, str]:
    """A tracks variant of each of the cameras ``a`` and ``b``, that of ``b`` moved."""
    return {
        "a": camera_variant(ds, "a", *entries),
        "b": camera_variant(ds, "b", *entries, moved=100.0),
    }


def _aggregates(
    ds: Dataset, variants: Mapping[str, str], agg: str = "mean"
) -> dict[str, dict[str, str]]:
    """A run of ``frame-aggregate`` over each camera's variant."""
    runs: dict[str, dict[str, str]] = {}
    for camera, variant in variants.items():
        feature = FrameAggregate(params={"columns": ["X"], "aggs": [agg]})
        result = run_feature(ds, feature, tracks_run_id=variant)
        assert result.run_id is not None
        runs[camera] = {"feature": result.feature, "run_id": result.run_id}
    return runs


def _aligner(views: object, **params: object) -> AlignViews:
    return AlignViews(
        params={"views": views, "reference_camera": "a", "ids": "shared", **params}
    )


def _camera_tables(
    ds: Dataset, views: Mapping[str, str | Mapping[str, str]], entry: Entry
) -> dict[str, pd.DataFrame]:
    """The stored table of *entry* of each view."""
    name = f"{make_entry_key(*entry)}.parquet"
    tables: dict[str, pd.DataFrame] = {}
    for camera, view in views.items():
        root = (
            tracks_variant_root(ds.get_root("tracks"), view)
            if isinstance(view, str)
            else feature_run_root(ds, view["feature"], view["run_id"])
        )
        tables[camera] = pd.read_parquet(root / name)
    return tables


def _expected(
    ds: Dataset,
    scratch: Path,
    views: Mapping[str, str | Mapping[str, str]],
    entry: Entry,
    *,
    ids: Literal["per_view", "shared"] = "shared",
) -> pd.DataFrame:
    """What :func:`aligned_table` gives for *entry*, as a parquet file holds it."""
    clocks = read_entry_clocks(ds, [entry])[entry].require(views)
    table, _ = aligned_table(
        _camera_tables(ds, views, entry),
        clocks,
        reference="a",
        ids=ids,
        tolerance_s=None,
        who="align-views",
    )
    path = scratch / "expected.parquet"
    table.to_parquet(path, index=False)
    return pd.read_parquet(path)


def _assert_output(found: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(found.reset_index(drop=True), expected)


@pytest.mark.parametrize("over", ["variants", "runs"])
def test_each_entry_is_the_aligned_table_of_its_cameras(
    tmp_path: Path, over: str
) -> None:
    """Camera ``b`` of the second entry runs at half the rate, so its pairs differ."""
    ds = _clocked(tmp_path / "ds", entries=(E, F), fps={(F, "b"): _FPS / 2})
    variants = _variants(ds, E, F)
    views: Mapping[str, str | Mapping[str, str]] = variants
    ids: Literal["per_view", "shared"] = "shared"
    if over == "runs":
        views, ids = _aggregates(ds, variants), "per_view"

    result = run_feature(ds, _aligner(views, ids=ids))

    outputs = result_outputs(ds, result)
    assert sorted(outputs) == [make_entry_key(*E), make_entry_key(*F)]
    for entry in (E, F):
        expected = _expected(ds, tmp_path, views, entry, ids=ids)
        _assert_output(outputs[make_entry_key(*entry)], expected)
    assert outputs[make_entry_key(*E)]["paired__b"].sum() == _FRAMES - 2


def test_thread_and_process_workers_write_equal_bytes(tmp_path: Path) -> None:
    ds = _clocked(tmp_path / "ds", entries=(E, F))
    feature = _aligner(_variants(ds, E, F))

    threads = run_feature(ds, feature, parallel_workers=2, parallel_mode="thread")
    written = output_bytes(ds, threads)
    processes = run_feature(
        ds, feature, parallel_workers=2, parallel_mode="process", overwrite=True
    )

    assert len(written) == 2
    assert output_bytes(ds, processes) == written


def test_the_tolerance_bounds_the_offset_of_a_pair(tmp_path: Path) -> None:
    """Every frame of camera ``b`` is 5 ms from its nearest frame of ``a``."""
    ds = _clocked(tmp_path / "ds")
    views = _variants(ds, E)

    narrow = run_feature(ds, _aligner(views, pair_tolerance_s=0.001))

    (output,) = result_outputs(ds, narrow).values()
    assert not output["paired__b"].any()


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("emptied", ["a", "b"])
def test_an_entry_is_read_from_the_camera_with_rows(
    tmp_path: Path, mode: str, emptied: str
) -> None:
    ds = _clocked(tmp_path / "ds", entries=(E, F))
    views = _variants(ds, E, F)
    empty_tracks_table(ds, views[emptied], E)

    result = run_feature(ds, _aligner(views), parallel_workers=2, parallel_mode=mode)

    output = result_outputs(ds, result)[make_entry_key(*E)]
    _assert_output(output, _expected(ds, tmp_path, views, E))
    assert len(output) > 0
    assert set(output["sequence"]) == {E[1]}
    assert output[f"X__{emptied}"].isna().all()


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_an_entry_without_a_row_reads_no_clock(tmp_path: Path, mode: str) -> None:
    """The entry has no built clock, so reading one would refuse it."""
    ds = _clocked(tmp_path / "ds", entries=(E, F), built=(F,))
    views = _variants(ds, E, F)
    for variant in views.values():
        empty_tracks_table(ds, variant, E)

    result = run_feature(
        ds,
        _aligner(views),
        parallel_workers=2,
        parallel_mode=mode,
        execution_id="EMPTY",
    )

    assert not result.failed_entries
    outputs = result_outputs(ds, result)
    empty, full = outputs[make_entry_key(*E)], outputs[make_entry_key(*F)]
    assert empty.empty
    assert list(empty.columns) == list(full.columns)
    events = logged_events(ds.base_dir, "EMPTY", "views_unpaired")
    assert [event["key"] for event in events] == [make_entry_key(*F)]


@pytest.mark.parametrize("column", ["group", "sequence"])
def test_views_without_an_entry_column_are_refused_before_any_clock(
    tmp_path: Path, column: str
) -> None:
    """A blank read for the column would ask for the clocks of another entry."""
    ds = _clocked(tmp_path / "ds")
    runs = _aggregates(ds, _variants(ds, E))
    for view in runs.values():
        root = feature_run_root(ds, view["feature"], view["run_id"])
        path = root / f"{make_entry_key(*E)}.parquet"
        pd.read_parquet(path).drop(columns=column).to_parquet(path, index=False)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _aligner(runs, ids="per_view"), execution_id="SHAPE")

    key = make_entry_key(*E)
    assert entry_error_reasons(ds.base_dir, "SHAPE") == {key: ""}
    (event,) = logged_events(ds.base_dir, "SHAPE", "entry_error")
    assert _NO_ENTRY in str(event["error"])
    assert f"'{column}'" in str(event["error"])


_VIEWS: Final = {"a": "trex.0.1-aaaaaaaaaa", "b": "trex.0.1-bbbbbbbbbb"}


@pytest.mark.parametrize(
    ("params", "stated"),
    [
        ({"views": _VIEWS, "reference_camera": "c"}, "reference_camera 'c'"),
        (
            {"views": {"": "x", "b": "y"}, "reference_camera": "b"},
            "blank camera",
        ),
        ({"reference_camera": "a"}, "views"),
        (
            {"views": _VIEWS, "reference_camera": "a", "pair_tolerance_s": 0},
            "pair_tolerance_s",
        ),
        (
            {"views": _VIEWS, "reference_camera": "a", "pair_tolerance_s": np.inf},
            "pair_tolerance_s",
        ),
        (
            {"views": _VIEWS, "reference_camera": "a", "pair_tolerance_s": _NULL},
            "pair_tolerance_s",
        ),
    ],
    ids=["unknown-reference", "blank-camera", "no-views", "zero", "inf", "nan"],
)
def test_params_that_name_no_run_are_refused(
    params: dict[str, object], stated: str
) -> None:
    with pytest.raises(ValueError, match=stated):
        _ = AlignViews(params=params)


def test_any_reference_camera_fits_cameras_that_are_not_known_yet() -> None:
    views = stand_in_views("trex.0.1-aaaaaaaaaa")

    assert AlignViews(params={"views": views, "reference_camera": "left"})


def test_a_recipe_over_every_camera_is_valid() -> None:
    register_ops()
    speed = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    lined: dict[str, object] = {
        "id": "lined",
        "type": "feature",
        "feature": "align-views",
        "inputs": [],
        "params": {
            "views": {"step": "speed", "cameras": "all"},
            "reference_camera": "a",
            "ids": "shared",
        },
    }

    report = validation_report({"steps": [dict(TREX_STEP), speed, lined]})

    assert report.problems == ()


# --- The clocks of an entry -------------------------------------------------------


def _spy_require(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The cameras of each call of ``EntryClocks.require``."""
    asked: list[list[str]] = []
    original = EntryClocks.require

    def require(self: EntryClocks, cameras: Sequence[str]) -> dict[str, CameraClock]:
        named = list(cameras)
        asked.append(sorted(named))
        return original(self, named)

    monkeypatch.setattr(EntryClocks, "require", require)
    return asked


@pytest.mark.parametrize("third", ["without-clock", "with-clock"])
def test_a_third_camera_is_not_asked_for_its_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, third: str
) -> None:
    offsets = {**_OFFSETS, "c": 0.0} if third == "with-clock" else dict(_OFFSETS)
    ds = _clocked(tmp_path / "ds", offsets)
    if third == "without-clock":
        add_videos(
            ds,
            view_clip("c", group=E[0], sequence=E[1], frames=_FRAMES, folder="other"),
        )
        assert not ds.build_clocks([E]).failed
    assert sorted(read_entry_clocks(ds, [E])[E].clocks) == sorted(offsets)
    views = _variants(ds, E)
    asked = _spy_require(monkeypatch)

    result = run_feature(ds, _aligner(views))

    assert not result.failed_entries
    assert asked == [["a", "b"]]


REC: Final[Entry] = ("", "rec")


def _three_stores(tmp_path: Path) -> Dataset:
    """A dataset of one synchronized store for each of ``a``, ``b`` and ``c``."""
    ds = make_dataset(tmp_path / "ds")
    for serial in "abc":
        _ = write_clocked_store(
            stores_dir(tmp_path), serial, frame_times(_FRAMES, period=1 / _FPS)
        )
    ds.index_media([stores_dir(tmp_path)])
    assert not ds.build_clocks([REC]).failed
    return ds


def _edit_rows(path: Path, camera: str, **cells: str) -> None:
    """Set *cells* in the rows of *camera*, or drop them when there are none."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    named = rows["camera"] == camera
    assert named.any()
    if not cells:
        rows = rows[~named]
    for column, value in cells.items():
        rows.loc[named, column] = value
    rows.to_csv(path, index=False)


@pytest.mark.parametrize("fault", ["no-row", "stale", "left-the-media"])
def test_a_third_camera_without_a_current_clock_refuses_the_entry(
    tmp_path: Path, fault: str
) -> None:
    ds = _three_stores(tmp_path)
    views = _variants(ds, REC)
    if fault == "no-row":
        _edit_rows(clock_index_path(ds), "c")
    elif fault == "stale":
        _edit_rows(clock_index_path(ds), "c", builder_version="0")
    else:
        _edit_rows(ds.get_root("media_raw") / "index.csv", "c")

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _aligner(views), execution_id="LOST")

    key = make_entry_key(*REC)
    assert entry_error_reasons(ds.base_dir, "LOST") == {key: "clock_missing"}
    (event,) = logged_events(ds.base_dir, "LOST", "entry_error")
    assert "camera 'c'" in str(event["error"])


def _sources_of(tmp_path: Path, clocks: Mapping[str, Mapping[str, object]]) -> Dataset:
    """A dataset of one video and ``frametimes.npy`` per camera of *clocks*.

    Each value is the camera's source folder and its declaration.
    """
    ds = make_dataset(tmp_path / "ds")
    times = frame_times(_FRAMES, start=100.0, period=1 / _FPS)
    folders: dict[str, dict[str, object]] = {}
    for camera, declared in clocks.items():
        folder = str(declared["folder"])
        add_videos(
            ds, view_clip(camera, frames=_FRAMES, fps=_FPS, folder=folder, group="")
        )
        _ = write_view_frametimes(ds, camera, times, folder=folder)
        kept = folders.setdefault(folder, {"offset_s": {}})
        for name, value in declared.items():
            if name == "offset_s":
                offsets = kept["offset_s"]
                assert isinstance(offsets, dict)
                offsets[camera] = value
            elif name != "folder":
                kept[name] = value
    for folder, declared in folders.items():
        declare_source(
            ds,
            ds.get_root("media_raw") / folder,
            clock={"kind": "timestamps", "reader": "frametimes_npy", **declared},
        )
    assert not ds.build_clocks([REC]).failed
    return ds


@pytest.mark.parametrize("apart", [False, True], ids=["one-clock", "two-clocks"])
def test_a_third_camera_without_an_offset_refuses_views_on_two_clocks(
    tmp_path: Path, apart: bool
) -> None:
    first: dict[str, object] = {"folder": "one", "clock_id": "host"}
    second = dict(first)
    if apart:
        first["offset_s"] = 0.0
        second = {"folder": "two", "clock_id": "host2", "offset_s": 0.0}
    ds = _sources_of(
        tmp_path,
        {"a": first, "b": second, "c": {"folder": "three", "clock_id": "far"}},
    )
    feature = _aligner(_variants(ds, REC))

    if not apart:
        assert not run_feature(ds, feature).failed_entries
        return
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature, execution_id="APART")

    (event,) = logged_events(ds.base_dir, "APART", "entry_error")
    assert "camera 'c' has no offset_s" in str(event["error"])


def _run_id(ds: Dataset, views: object, **params: object) -> str:
    result = run_feature(ds, _aligner(views, **params))
    assert result.run_id is not None
    return result.run_id


def test_the_run_id_moves_with_each_param(tmp_path: Path) -> None:
    ds = _clocked(tmp_path / "ds")
    variants = _variants(ds, E)
    runs = _aggregates(ds, variants)
    other_runs = {**runs, "b": _aggregates(ds, variants, "max")["b"]}
    base = _run_id(ds, runs, ids="per_view")

    moved = [
        _run_id(ds, runs, ids="shared"),
        _run_id(ds, runs, ids="per_view", reference_camera="b"),
        _run_id(ds, runs, ids="per_view", pair_tolerance_s=0.01),
        _run_id(ds, other_runs, ids="per_view"),
    ]

    assert len({base, *moved}) == 5
    assert _run_id(ds, dict(reversed(runs.items())), ids="per_view") == base


def _drifted(ds: Dataset, result: Result) -> tuple[Entry, ...]:
    assert result.run_id is not None
    root = feature_run_root(ds, result.feature, result.run_id)
    params = read_run_params(root).params
    return drifted_entries(ds, result.feature, result.run_id, params)


@pytest.mark.parametrize("changed", ["b", "c"])
def test_a_rebuilt_clock_computes_the_entry_again(tmp_path: Path, changed: str) -> None:
    """A clock of a camera that the views leave out names the entry too."""
    offsets = {**_OFFSETS, "c": 0.0}
    ds = _clocked(tmp_path / "ds", offsets)
    views = _variants(ds, E)
    feature = _aligner(views)
    result = run_feature(ds, feature)
    assert _drifted(ds, result) == ()

    _declare_offsets(ds, {**offsets, changed: offsets[changed] + 3 / _FPS})
    assert not ds.build_clocks([E]).failed

    assert _drifted(ds, result) == (E,)
    again = run_feature(ds, feature)
    assert again.run_id == result.run_id
    (output,) = result_outputs(ds, again).values()
    _assert_output(output, _expected(ds, tmp_path, views, E))


def test_an_unusable_clocks_index_fails_each_entry(tmp_path: Path) -> None:
    ds = _clocked(tmp_path / "ds", entries=(E, F))
    views = _variants(ds, E, F)
    path = clock_index_path(ds)
    pd.read_csv(path).drop(columns="digest").to_csv(path, index=False)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _aligner(views), execution_id="BROKEN")

    events = logged_events(ds.base_dir, "BROKEN", "entry_error")
    assert len(events) == 2
    for event in events:
        assert str(path) in str(event["error"])
    assert list(ds.get_root("features").rglob("*.parquet")) == []


def test_replaced_frame_times_are_noticed_by_the_next_build(tmp_path: Path) -> None:
    """A current clock is not compared with its companion file."""
    frametimes: dict[str, object] = {"folder": "one", "clock_id": "host"}
    ds = _sources_of(tmp_path, {"a": frametimes, "b": frametimes})
    feature = _aligner(_variants(ds, REC))
    first = output_bytes(ds, run_feature(ds, feature))

    later = frame_times(_FRAMES, start=100.0 + 2 / _FPS, period=1 / _FPS)
    _ = write_view_frametimes(ds, "b", later, folder="one")
    unbuilt = output_bytes(ds, run_feature(ds, feature, overwrite=True))
    assert not ds.build_clocks([REC]).failed
    rebuilt = output_bytes(ds, run_feature(ds, feature))

    assert unbuilt == first
    assert rebuilt != first


def test_a_linked_run_is_read_where_it_cannot_be_computed(tmp_path: Path) -> None:
    """The reader links the tracks and the run of another dataset and has no media."""
    source = _clocked(tmp_path / "source")
    views = _variants(source, E)
    aligned = run_feature(source, _aligner(views))
    ds = make_dataset(tmp_path / "reader")
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    assert feature_record(ds, aligned).drift == (E,)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _aligner(views), execution_id="LINKED")

    key = make_entry_key(*E)
    assert entry_error_reasons(ds.base_dir, "LINKED") == {key: "clock_missing"}
    (event,) = logged_events(ds.base_dir, "LINKED", "entry_error")
    error = str(event["error"])
    assert "come through the link 'source'" in error
    assert "use the linked result as an input" in error

    below = FrameAggregate(
        inputs=FrameAggregate.Inputs((aligned,)),
        params={"columns": ["X__a"], "aggs": ["mean"]},
    )
    result = run_feature(ds, below)

    assert not result.failed_entries
    assert list(result_outputs(ds, result)) == [key]
