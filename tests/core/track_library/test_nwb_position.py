"""The ``nwb_position`` converter reads ``SpatialSeries`` under ``Position``.

The files are written by ``pynwb`` (``tests/helpers/nwb.py``). None is recorded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.track_converter import EntryHints, get_track_converter
from mosaic.core.track_library.conformance import converter_problems
from mosaic.core.track_library.nwb import (
    NwbKeypointParams,
    NwbPoseParams,
    NwbPositionConverter,
    NwbPositionParams,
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
ROWS = 4


def _xy(offset: float) -> np.ndarray:
    """``(ROWS, 2)`` positions whose every value differs between series."""
    return offset + np.arange(2 * ROWS, dtype=np.float64).reshape(ROWS, 2)


def _series(
    name: str,
    offset: float,
    *,
    unit: str | None = None,
    plain: bool = False,
    timestamps: np.ndarray | None = None,
) -> NwbSeriesSpec:
    return NwbSeriesSpec(
        name,
        _xy(offset),
        unit=unit,
        plain=plain,
        timestamps=np.arange(ROWS) / 10 if timestamps is None else timestamps,
    )


def _file(
    tmp_path: Path,
    *containers: NwbPositionSpec,
    poses: list[NwbPoseSpec] | None = None,
) -> Path:
    return write_nwb_position(
        tmp_path / "clip.nwb", list(containers), poses=poses or []
    )


def _one(
    name: str, offset: float = 0.0, *, unit: str | None = None, series: str = "snout"
) -> NwbPositionSpec:
    return NwbPositionSpec(name, [_series(series, offset, unit=unit)])


def _convert(
    path: Path,
    params: Mapping[str, object] | None = None,
    *,
    hints: EntryHints | None = None,
) -> pd.DataFrame:
    parsed = NwbPositionParams.model_validate(params or {})
    return NwbPositionConverter().convert(path, parsed, hints or EntryHints())


def test_the_converter_is_registered_for_mosaic_cm_v1() -> None:
    converter = get_track_converter("nwb_position")

    assert isinstance(converter, NwbPositionConverter)
    assert converter.output_schema == "mosaic_cm_v1"
    assert converter.version == "0.1"
    assert converter.carries_tracklets is None
    assert converter_problems(NwbPositionConverter) == []


def test_a_written_file_converts_to_the_written_values_in_centimeters(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, _one("rat", 10.0, unit="centimeters"))

    table = _convert(path)

    assert list(table["frame"]) == [0, 1, 2, 3]
    assert set(table["id"]) == {0}
    assert set(table["track_name"]) == {"rat"}
    np.testing.assert_array_equal(table["poseX0"], _xy(10.0)[:, 0])
    np.testing.assert_array_equal(table["poseY0"], _xy(10.0)[:, 1])
    np.testing.assert_array_equal(table["X"], _xy(10.0)[:, 0])
    np.testing.assert_allclose(table["time"], [0.0, 0.1, 0.2, 0.3])
    assert set(table["group"]) == {""}
    assert set(table["sequence"]) == {"clip"}
    assert "poseP0" not in table.columns


def test_the_entry_names_the_group_and_the_sequence(tmp_path: Path) -> None:
    table = _convert(
        _file(tmp_path, _one("rat", unit="cm")),
        hints=EntryHints(group="lab", sequence="session1"),
    )

    assert set(table["group"]) == {"lab"}
    assert set(table["sequence"]) == {"session1"}


def test_two_containers_of_one_series_each_are_two_individuals(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        _one("zebra", 100.0, unit="cm", series="head"),
        _one("antelope", 500.0, unit="cm", series="back"),
    )

    table = _convert(path)

    names = table.groupby("id")["track_name"].first().to_dict()
    assert names == {0: "antelope", 1: "zebra"}
    # The keypoints are the series names, sorted: back, head.
    antelope = table[table["id"] == 0]
    np.testing.assert_array_equal(antelope["poseX0"], _xy(500.0)[:, 0])
    assert antelope["poseX1"].isna().all()
    zebra = table[table["id"] == 1]
    assert zebra["poseX0"].isna().all()
    np.testing.assert_array_equal(zebra["poseX1"], _xy(100.0)[:, 0])


def test_a_container_of_plain_time_series_beside_a_position_is_skipped(
    tmp_path: Path,
) -> None:
    labels = NwbPositionSpec(
        "Song labels",
        [_series("song", 0.0, plain=True)],
        container="BehavioralTimeSeries",
    )
    path = _file(tmp_path, labels, _one("rat", 1.0, unit="cm"))

    table = _convert(path)

    assert set(table["track_name"]) == {"rat"}


def test_a_behavioral_time_series_of_spatial_series_is_read(tmp_path: Path) -> None:
    joint = NwbPositionSpec(
        "Joint positions",
        [_series("body", 0.0, unit="cm"), _series("label", 9.0, plain=True)],
        container="BehavioralTimeSeries",
    )

    table = _convert(_file(tmp_path, joint))

    assert set(table["track_name"]) == {"Joint positions"}
    np.testing.assert_array_equal(table["poseX0"], _xy(0.0)[:, 0])


def test_a_pose_estimation_beside_a_position_is_not_read(tmp_path: Path) -> None:
    pose = NwbPoseSpec(
        "pose",
        [NwbSeriesSpec("nose", _xy(900.0), timestamps=np.arange(ROWS) / 10)],
        nodes=("nose",),
    )
    path = _file(tmp_path, _one("rat", 1.0, unit="cm"), poses=[pose])

    table = _convert(path)

    assert set(table["track_name"]) == {"rat"}


def test_a_pattern_of_one_group_makes_one_container_one_individual(
    tmp_path: Path,
) -> None:
    body = NwbPositionSpec(
        "processed_position",
        [_series("tail", 200.0, unit="cm"), _series("nose", 0.0, unit="cm")],
    )

    table = _convert(_file(tmp_path, body), {"series_pattern": "(?P<keypoint>.+)"})

    assert set(table["id"]) == {0}
    assert set(table["track_name"]) == {"processed_position"}
    # nose, tail
    np.testing.assert_array_equal(table["poseX0"], _xy(0.0)[:, 0])
    np.testing.assert_array_equal(table["poseX1"], _xy(200.0)[:, 0])
    expected = (_xy(0.0)[:, 0] + _xy(200.0)[:, 0]) / 2
    np.testing.assert_allclose(table["X"], expected)


def _two_flies(unit: str | None = "cm") -> NwbPositionSpec:
    return NwbPositionSpec(
        "joints",
        [
            _series("male head", 300.0, unit=unit),
            _series("female body", 0.0, unit=unit),
            _series("male body", 200.0, unit=unit),
            _series("female head", 100.0, unit=unit),
        ],
        container="BehavioralTimeSeries",
    )


_BOTH_GROUPS = "(?P<individual>female|male) (?P<keypoint>body|head)"


def test_a_pattern_of_both_groups_splits_a_container_into_individuals(
    tmp_path: Path,
) -> None:
    table = _convert(_file(tmp_path, _two_flies()), {"series_pattern": _BOTH_GROUPS})

    names = table.groupby("id")["track_name"].first().to_dict()
    assert names == {0: "female", 1: "male"}
    female = table[table["id"] == 0]
    np.testing.assert_array_equal(female["poseX0"], _xy(0.0)[:, 0])
    np.testing.assert_array_equal(female["poseX1"], _xy(100.0)[:, 0])
    male = table[table["id"] == 1]
    np.testing.assert_array_equal(male["poseX0"], _xy(200.0)[:, 0])
    np.testing.assert_array_equal(male["poseX1"], _xy(300.0)[:, 0])


@pytest.mark.parametrize(
    ("unit", "factor"),
    [
        ("meters", 100.0),
        ("meter", 100.0),
        ("m", 100.0),
        ("Meters", 100.0),
        ("centimeters", 1.0),
        ("centimeter", 1.0),
        ("cm", 1.0),
        ("millimeters", 0.1),
        ("millimeter", 0.1),
        ("mm", 0.1),
    ],
)
def test_every_spelling_of_a_length_unit_converts_to_centimeters(
    tmp_path: Path, unit: str, factor: float
) -> None:
    table = _convert(_file(tmp_path, _one("rat", 1.0, unit=unit)))

    np.testing.assert_allclose(table["poseX0"], _xy(1.0)[:, 0] * factor)
    np.testing.assert_allclose(table["poseY0"], _xy(1.0)[:, 1] * factor)


def test_the_conversion_and_offset_of_the_file_apply_before_the_unit(
    tmp_path: Path,
) -> None:
    series = NwbSeriesSpec(
        "snout",
        _xy(0.0),
        unit="meters",
        conversion=0.5,
        offset=2.0,
        timestamps=np.arange(ROWS) / 10,
    )

    table = _convert(_file(tmp_path, NwbPositionSpec("rat", [series])))

    np.testing.assert_allclose(table["poseX0"], (_xy(0.0)[:, 0] * 0.5 + 2.0) * 100.0)


@pytest.mark.parametrize(("unit", "factor"), [("m", 100.0), ("cm", 1.0), ("mm", 0.1)])
def test_the_unit_param_overrides_the_unit_of_the_file(
    tmp_path: Path, unit: str, factor: float
) -> None:
    path = _file(tmp_path, _one("rat", 1.0, unit="meters"))

    table = _convert(path, {"unit": unit})

    np.testing.assert_allclose(table["poseX0"], _xy(1.0)[:, 0] * factor)


def test_the_unit_param_makes_a_unit_the_file_states_wrongly_readable(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, _one("rat", 1.0, unit="pixels"))

    table = _convert(path, {"unit": "mm"})

    np.testing.assert_allclose(table["poseX0"], _xy(1.0)[:, 0] * 0.1)


def test_the_unit_is_one_of_four_values() -> None:
    assert NwbPositionParams().unit == "file"
    with pytest.raises(ValidationError):
        _ = NwbPositionParams.model_validate({"unit": "inches"})


def test_a_container_of_two_series_without_a_pattern_is_refused_by_name(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, _two_flies())

    with pytest.raises(ValueError, match="series_pattern") as raised:
        _ = _convert(path)

    message = str(raised.value)
    assert "joints" in message
    assert "female body" in message
    assert "(?P<keypoint>" in message
    assert "(?P<individual>" in message


def test_a_pixel_unit_is_refused_naming_the_unit_param(tmp_path: Path) -> None:
    path = _file(tmp_path, _one("rat", unit="pixels"))

    with pytest.raises(ValueError, match="pixels") as raised:
        _ = _convert(path)

    assert "unit" in str(raised.value)


def test_an_unknown_unit_is_refused_naming_the_unit_param(tmp_path: Path) -> None:
    path = _file(tmp_path, _one("rat", unit="furlongs"))

    with pytest.raises(ValueError, match="furlongs") as raised:
        _ = _convert(path)

    assert "unit" in str(raised.value)


def test_a_series_that_the_pattern_does_not_match_is_refused(tmp_path: Path) -> None:
    flies = _two_flies()
    odd = NwbPositionSpec("joints", [*flies.series, _series("food", 9.0, unit="cm")])
    path = _file(tmp_path, odd)

    with pytest.raises(ValueError, match="food"):
        _ = _convert(path, {"series_pattern": _BOTH_GROUPS})


def test_a_pattern_without_a_keypoint_group_is_refused() -> None:
    with pytest.raises(ValidationError, match="keypoint"):
        _ = NwbPositionParams(series_pattern="(?P<individual>.+)")


def test_a_pattern_that_is_not_a_regular_expression_is_refused() -> None:
    with pytest.raises(ValidationError, match="series_pattern"):
        _ = NwbPositionParams(series_pattern="(?P<keypoint>")


def test_the_same_individual_in_two_containers_is_refused(tmp_path: Path) -> None:
    first = NwbPositionSpec("first", [_series("female body", 0.0, unit="cm")])
    second = NwbPositionSpec("second", [_series("female head", 5.0, unit="cm")])
    path = _file(tmp_path, first, second)

    with pytest.raises(ValueError, match="female") as raised:
        _ = _convert(path, {"series_pattern": _BOTH_GROUPS})

    assert "first" in str(raised.value)
    assert "second" in str(raised.value)


def test_two_series_that_the_pattern_reads_as_one_keypoint_are_refused(
    tmp_path: Path,
) -> None:
    body = NwbPositionSpec(
        "rat", [_series("nose a", 0.0, unit="cm"), _series("nose b", 1.0, unit="cm")]
    )

    with pytest.raises(ValueError, match="nose"):
        _ = _convert(
            _file(tmp_path, body), {"series_pattern": r"(?P<keypoint>nose) \w"}
        )


def test_a_file_without_a_spatial_series_is_refused(tmp_path: Path) -> None:
    labels = NwbPositionSpec(
        "Song labels",
        [_series("song", 0.0, plain=True)],
        container="BehavioralTimeSeries",
    )
    pose = NwbPoseSpec(
        "pose",
        [NwbSeriesSpec("nose", _xy(0.0), timestamps=np.arange(ROWS) / 10)],
        nodes=("nose",),
    )
    path = _file(tmp_path, labels, poses=[pose])

    with pytest.raises(ValueError, match="SpatialSeries"):
        _ = _convert(path)


def test_containers_on_different_time_axes_are_refused_by_name(tmp_path: Path) -> None:
    later = NwbPositionSpec(
        "second",
        [_series("snout", 5.0, unit="cm", timestamps=np.arange(ROWS) / 10 + 100.0)],
    )
    path = _file(tmp_path, _one("first", unit="cm"), later)

    with pytest.raises(ValueError, match="time axis") as raised:
        _ = _convert(path)

    assert "first" in str(raised.value)
    assert "second" in str(raised.value)


def test_keypoints_select_and_order_by_name(tmp_path: Path) -> None:
    table = _convert(
        _file(tmp_path, _two_flies()),
        {"series_pattern": _BOTH_GROUPS, "keypoints": ["head", "wing", "body"]},
    )

    female = table[table["id"] == 0]
    np.testing.assert_array_equal(female["poseX0"], _xy(100.0)[:, 0])
    assert female["poseX1"].isna().all()
    np.testing.assert_array_equal(female["poseX2"], _xy(0.0)[:, 0])
    assert "poseX3" not in table.columns


def test_aliases_rename_before_the_selection(tmp_path: Path) -> None:
    table = _convert(
        _file(tmp_path, _two_flies()),
        {
            "series_pattern": _BOTH_GROUPS,
            "aliases": {"head": "front"},
            "keypoints": ["front"],
        },
    )

    female = table[table["id"] == 0]
    np.testing.assert_array_equal(female["poseX0"], _xy(100.0)[:, 0])
    assert "poseX1" not in table.columns


def test_a_series_in_a_row_of_nan_is_dropped_unless_kept(tmp_path: Path) -> None:
    xy = _xy(0.0)
    xy[1] = NAN
    spec = NwbSeriesSpec("snout", xy, unit="cm", timestamps=np.arange(ROWS) / 10)
    path = _file(tmp_path, NwbPositionSpec("rat", [spec]))

    dropped = _convert(path)
    kept = _convert(path, {"keep_empty_frames": True})

    assert list(dropped["frame"]) == [0, 2, 3]
    assert list(kept["frame"]) == [0, 1, 2, 3]
    assert kept["time"].iloc[1] == pytest.approx(0.1)


def test_a_file_with_every_row_blank_converts_to_an_empty_table(
    tmp_path: Path,
) -> None:
    spec = NwbSeriesSpec(
        "snout", np.full((ROWS, 2), NAN), unit="cm", timestamps=np.arange(ROWS) / 10
    )

    table = _convert(_file(tmp_path, NwbPositionSpec("rat", [spec])))

    assert table.empty


def test_keep_empty_frames_is_hashed_only_when_set() -> None:
    assert "keep_empty_frames" not in NwbPositionParams().identity_dump()
    assert NwbPositionParams(keep_empty_frames=True).identity_dump()[
        "keep_empty_frames"
    ]
    assert issubclass(NwbPositionParams, NwbKeypointParams)
    assert not issubclass(NwbPositionParams, NwbPoseParams)


def test_frames_read_is_the_row_count_of_the_series(tmp_path: Path) -> None:
    path = _file(tmp_path, _one("rat", unit="cm"))

    assert NwbPositionConverter().frames_read(path) == ROWS


def test_frames_read_of_a_file_without_a_spatial_series_is_refused(
    tmp_path: Path,
) -> None:
    pose = NwbPoseSpec(
        "pose",
        [NwbSeriesSpec("nose", _xy(0.0), timestamps=np.arange(ROWS) / 10)],
        nodes=("nose",),
    )
    path = write_nwb_pose(tmp_path / "pose.nwb", [pose])

    with pytest.raises(ValueError, match="SpatialSeries"):
        _ = NwbPositionConverter().frames_read(path)
