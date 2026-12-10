"""The ``nwb_pose`` converter reads ndx-pose ``PoseEstimation`` containers.

The files are written by ``pynwb`` and ``ndx-pose`` (``tests/helpers/nwb.py``). None
is recorded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.track_converter import EntryHints, get_track_converter
from mosaic.core.track_library.conformance import converter_problems
from mosaic.core.track_library.nwb import (
    NwbKeypointParams,
    NwbPoseConverter,
    NwbPoseParams,
)
from tests.helpers import (
    NwbPoseSpec,
    NwbPositionSpec,
    NwbSeriesSpec,
    write_nwb_pose,
    write_nwb_position,
)

pytest.importorskip("pynwb")
pytest.importorskip("ndx_pose")

NAN = math.nan
NODES = ("nose", "head", "tail")
ROWS = 4


def _xy(offset: float) -> np.ndarray:
    """``(ROWS, 2)`` positions whose every value differs between series."""
    return offset + np.arange(2 * ROWS, dtype=np.float64).reshape(ROWS, 2)


def _series(
    name: str,
    offset: float,
    *,
    confidence: float | None = 0.5,
    timestamps: np.ndarray | None = None,
    unit: str | None = None,
) -> NwbSeriesSpec:
    return NwbSeriesSpec(
        name,
        _xy(offset),
        confidence=None if confidence is None else np.full(ROWS, confidence),
        timestamps=np.arange(ROWS) / 10 if timestamps is None else timestamps,
        unit=unit,
    )


def _three(unit: str | None = None) -> list[NwbSeriesSpec]:
    """One series per node, written out of the skeleton's order."""
    return [
        _series("tail", 200.0, confidence=0.7, unit=unit),
        _series("nose", 0.0, confidence=0.9, unit=unit),
        _series("head", 100.0, confidence=0.8, unit=unit),
    ]


def _file(
    tmp_path: Path,
    series: list[NwbSeriesSpec] | None = None,
    *,
    nodes: tuple[str, ...] | None = NODES,
    name: str = "pose",
) -> Path:
    spec = NwbPoseSpec(name, _three() if series is None else series, nodes=nodes)
    return write_nwb_pose(tmp_path / "clip.nwb", [spec])


def _convert(
    path: Path,
    params: Mapping[str, object] | None = None,
    *,
    hints: EntryHints | None = None,
) -> pd.DataFrame:
    parsed = NwbPoseParams.model_validate(params or {})
    return NwbPoseConverter().convert(path, parsed, hints or EntryHints())


def test_the_converter_is_registered_for_mosaic_v1_pixels() -> None:
    converter = get_track_converter("nwb_pose")

    assert isinstance(converter, NwbPoseConverter)
    assert converter.output_schema == "mosaic_v1"
    assert converter.version == "0.1"
    assert converter.carries_tracklets is None
    assert converter_problems(NwbPoseConverter) == []


def test_a_written_file_converts_to_the_written_values(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path))

    assert list(table["frame"]) == [0, 1, 2, 3]
    assert set(table["id"]) == {0}
    assert set(table["track_name"]) == {"pose"}
    # Keypoints follow the skeleton: nose, head, tail.
    np.testing.assert_array_equal(table["poseX0"], _xy(0.0)[:, 0])
    np.testing.assert_array_equal(table["poseY0"], _xy(0.0)[:, 1])
    np.testing.assert_array_equal(table["poseX1"], _xy(100.0)[:, 0])
    np.testing.assert_array_equal(table["poseY2"], _xy(200.0)[:, 1])
    expected_x = (_xy(0.0)[:, 0] + _xy(100.0)[:, 0] + _xy(200.0)[:, 0]) / 3
    np.testing.assert_allclose(table["X"], expected_x)
    assert set(table["group"]) == {""}
    assert set(table["sequence"]) == {"clip"}


def test_the_entry_names_the_group_and_the_sequence(tmp_path: Path) -> None:
    table = _convert(
        _file(tmp_path), hints=EntryHints(group="lab", sequence="session1")
    )

    assert set(table["group"]) == {"lab"}
    assert set(table["sequence"]) == {"session1"}


def test_two_containers_are_ids_in_path_order_with_their_names(tmp_path: Path) -> None:
    specs = [
        NwbPoseSpec("zebra", _three(), nodes=NODES, module="behavior"),
        NwbPoseSpec(
            "antelope",
            [
                _series("nose", 1000.0),
                _series("head", 1100.0),
                _series("tail", 1200.0),
            ],
            nodes=NODES,
            module="behavior",
        ),
    ]
    path = write_nwb_pose(tmp_path / "two.nwb", specs)

    table = _convert(path)

    names = table.groupby("id")["track_name"].first().to_dict()
    assert names == {0: "antelope", 1: "zebra"}
    antelope = table[table["id"] == 0]
    zebra = table[table["id"] == 1]
    np.testing.assert_array_equal(antelope["poseX0"], _xy(1000.0)[:, 0])
    np.testing.assert_array_equal(zebra["poseX0"], _xy(0.0)[:, 0])


def _two_skeletons(
    tmp_path: Path, first: tuple[str, ...], second: tuple[str, ...]
) -> Path:
    """Two containers of the same series, under skeletons that list the nodes."""
    specs = [
        NwbPoseSpec(
            name,
            [_series("nose", 0.0), _series("tail", 200.0)],
            nodes=nodes,
            module="behavior",
        )
        for name, nodes in (("a", first), ("b", second))
    ]
    return write_nwb_pose(tmp_path / "two.nwb", specs)


def test_containers_whose_skeletons_order_the_nodes_differently_are_refused(
    tmp_path: Path,
) -> None:
    path = _two_skeletons(tmp_path, ("nose", "tail"), ("tail", "nose"))

    with pytest.raises(ValueError, match="keypoints") as raised:
        _convert(path)

    assert "'a'" in str(raised.value)
    assert "'b'" in str(raised.value)


def test_containers_whose_skeletons_hold_other_nodes_are_refused(
    tmp_path: Path,
) -> None:
    path = _two_skeletons(tmp_path, ("nose", "tail"), ("nose", "tail", "head"))

    with pytest.raises(ValueError, match="keypoints"):
        _convert(path)


def test_containers_without_skeletons_whose_series_differ_are_refused(
    tmp_path: Path,
) -> None:
    specs = [
        NwbPoseSpec("a", [_series("nose", 0.0)], nodes=None, module="behavior"),
        NwbPoseSpec("b", [_series("tail", 0.0)], nodes=None, module="behavior"),
    ]
    path = write_nwb_pose(tmp_path / "two.nwb", specs)

    with pytest.raises(ValueError, match="keypoints"):
        _convert(path)


def test_the_keypoints_param_makes_the_names_of_two_skeletons_agree(
    tmp_path: Path,
) -> None:
    path = _two_skeletons(tmp_path, ("nose", "tail"), ("tail", "nose"))

    table = _convert(path, {"keypoints": ["nose", "tail"]})

    for track in (0, 1):
        rows = table[table["id"] == track]
        np.testing.assert_array_equal(rows["poseX0"], _xy(0.0)[:, 0])
        np.testing.assert_array_equal(rows["poseX1"], _xy(200.0)[:, 0])


def test_a_series_is_matched_to_its_node_by_prefix_and_case(tmp_path: Path) -> None:
    series = [
        _series("PoseEstimationSeriesTail", 200.0),
        _series("NOSE", 0.0),
        _series("PoseEstimationSeriesHead", 100.0),
    ]

    table = _convert(_file(tmp_path, series))

    np.testing.assert_array_equal(table["poseX0"], _xy(0.0)[:, 0])
    np.testing.assert_array_equal(table["poseX1"], _xy(100.0)[:, 0])
    np.testing.assert_array_equal(table["poseX2"], _xy(200.0)[:, 0])


def test_a_node_without_a_series_is_nan(tmp_path: Path) -> None:
    series = [_series("nose", 0.0), _series("tail", 200.0)]

    table = _convert(_file(tmp_path, series))

    assert table["poseX1"].isna().all()
    assert table["poseP1"].isna().all()
    np.testing.assert_array_equal(table["poseX2"], _xy(200.0)[:, 0])


def test_without_a_skeleton_the_keypoints_are_the_sorted_series_names(
    tmp_path: Path,
) -> None:
    table = _convert(_file(tmp_path, nodes=None))

    # head, nose, tail
    np.testing.assert_array_equal(table["poseX0"], _xy(100.0)[:, 0])
    np.testing.assert_array_equal(table["poseX1"], _xy(0.0)[:, 0])
    np.testing.assert_array_equal(table["poseX2"], _xy(200.0)[:, 0])


def test_the_scores_are_the_confidence_of_each_series(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path))

    assert set(table["poseP0"]) == {0.9}
    assert set(table["poseP1"]) == {0.8}
    assert set(table["poseP2"]) == {0.7}


def test_a_file_without_confidence_writes_no_score_columns(tmp_path: Path) -> None:
    series = [_series(name, i * 10.0, confidence=None) for i, name in enumerate(NODES)]

    table = _convert(_file(tmp_path, series))

    assert not [column for column in table.columns if column.startswith("poseP")]


def test_keypoints_select_and_order_by_name(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path), {"keypoints": ["tail", "wing", "nose"]})

    np.testing.assert_array_equal(table["poseX0"], _xy(200.0)[:, 0])
    assert table["poseX1"].isna().all()
    np.testing.assert_array_equal(table["poseX2"], _xy(0.0)[:, 0])
    assert "poseX3" not in table.columns


def test_aliases_rename_before_the_selection(tmp_path: Path) -> None:
    table = _convert(
        _file(tmp_path), {"aliases": {"tail": "base"}, "keypoints": ["base"]}
    )

    np.testing.assert_array_equal(table["poseX0"], _xy(200.0)[:, 0])
    assert "poseX1" not in table.columns


def test_aliases_that_give_two_nodes_one_name_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nose"):
        _ = _convert(_file(tmp_path), {"aliases": {"head": "nose"}})


def test_repeated_keypoints_are_refused() -> None:
    with pytest.raises(ValueError, match="nose"):
        _ = NwbPoseParams(keypoints=["nose", "nose"])


def test_the_time_of_a_row_is_the_timestamp_kept_as_stored(tmp_path: Path) -> None:
    stamps = np.array([5.0, 5.5, 5.5, 5.25])
    series = [
        _series(name, i * 10.0, timestamps=stamps) for i, name in enumerate(NODES)
    ]

    table = _convert(_file(tmp_path, series))

    np.testing.assert_array_equal(table["time"], stamps)
    assert list(table["frame"]) == [0, 1, 2, 3]


def test_the_time_of_a_series_on_a_rate_is_its_start_plus_row_over_rate(
    tmp_path: Path,
) -> None:
    series = [
        NwbSeriesSpec(
            name,
            _xy(i * 10.0),
            confidence=np.full(ROWS, 0.5),
            starting_time=2.0,
            rate=4.0,
        )
        for i, name in enumerate(NODES)
    ]

    table = _convert(_file(tmp_path, series))

    np.testing.assert_allclose(table["time"], [2.0, 2.25, 2.5, 2.75])


def _with_a_blank_row() -> list[NwbSeriesSpec]:
    series: list[NwbSeriesSpec] = []
    for i, name in enumerate(NODES):
        xy = _xy(i * 10.0)
        xy[1] = NAN
        series.append(
            NwbSeriesSpec(
                name,
                xy,
                confidence=np.full(ROWS, 0.5),
                timestamps=np.arange(ROWS) / 10,
            )
        )
    return series


def test_a_frame_with_no_position_is_dropped_unless_kept(tmp_path: Path) -> None:
    path = _file(tmp_path, _with_a_blank_row())

    dropped = _convert(path)
    kept = _convert(path, {"keep_empty_frames": True})

    assert list(dropped["frame"]) == [0, 2, 3]
    assert list(kept["frame"]) == [0, 1, 2, 3]
    assert math.isnan(kept["X"].iloc[1])
    assert kept["time"].iloc[1] == pytest.approx(0.1)


def test_keep_empty_frames_is_hashed_only_when_set() -> None:
    assert "keep_empty_frames" not in NwbPoseParams().identity_dump()
    assert NwbPoseParams(keep_empty_frames=True).identity_dump()["keep_empty_frames"]
    assert issubclass(NwbPoseParams, NwbKeypointParams)


def test_a_file_without_a_pose_estimation_is_refused(tmp_path: Path) -> None:
    position = NwbPositionSpec("where", [NwbSeriesSpec("snout", _xy(0.0))])
    path = write_nwb_position(tmp_path / "position.nwb", [position])

    with pytest.raises(ValueError, match="PoseEstimation"):
        _ = _convert(path)


def test_a_unit_other_than_pixels_is_refused_by_name(tmp_path: Path) -> None:
    series = _three(unit="meters")

    with pytest.raises(ValueError, match="meters"):
        _ = _convert(_file(tmp_path, series))


@pytest.mark.parametrize("unit", ["pixels", "pixel", "px", "Pixels", "PX"])
def test_every_spelling_of_pixels_is_read(tmp_path: Path, unit: str) -> None:
    table = _convert(_file(tmp_path, _three(unit=unit)))

    assert len(table) == ROWS


def test_containers_on_different_time_axes_are_refused_by_name(tmp_path: Path) -> None:
    later = np.arange(ROWS) / 10 + 100.0
    specs = [
        NwbPoseSpec("first", [_series("nose", 0.0)], nodes=("nose",)),
        NwbPoseSpec(
            "second", [_series("nose", 50.0, timestamps=later)], nodes=("nose",)
        ),
    ]
    path = write_nwb_pose(tmp_path / "axes.nwb", specs)

    with pytest.raises(ValueError, match="time axis") as raised:
        _ = _convert(path)

    assert "first" in str(raised.value)
    assert "second" in str(raised.value)


def test_series_of_one_container_on_different_axes_are_refused(tmp_path: Path) -> None:
    series = [
        _series("nose", 0.0),
        _series("head", 10.0, timestamps=np.arange(ROWS) / 10 + 1.0),
    ]

    with pytest.raises(ValueError, match="time axis"):
        _ = _convert(_file(tmp_path, series))


def test_a_series_that_matches_no_node_is_refused(tmp_path: Path) -> None:
    series = [_series("nose", 0.0), _series("antenna", 1.0)]

    with pytest.raises(ValueError, match="antenna"):
        _ = _convert(_file(tmp_path, series))


def test_two_series_that_match_one_node_are_refused(tmp_path: Path) -> None:
    series = [_series("nose", 0.0), _series("PoseEstimationSeriesNose", 1.0)]

    with pytest.raises(ValueError, match="nose"):
        _ = _convert(_file(tmp_path, series))


def test_frames_read_is_the_row_count_of_the_series(tmp_path: Path) -> None:
    assert NwbPoseConverter().frames_read(_file(tmp_path)) == ROWS


def test_frames_read_of_a_file_without_a_pose_estimation_is_refused(
    tmp_path: Path,
) -> None:
    position = NwbPositionSpec("where", [NwbSeriesSpec("snout", _xy(0.0))])
    path = write_nwb_position(tmp_path / "position.nwb", [position])

    with pytest.raises(ValueError, match="PoseEstimation"):
        _ = NwbPoseConverter().frames_read(path)
