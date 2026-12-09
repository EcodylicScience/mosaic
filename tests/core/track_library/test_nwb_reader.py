"""The NWB reader checks a file's members, then reads its containers through pynwb.

The files are written by ``pynwb`` and ``ndx-pose`` (``tests/helpers/nwb.py``), and
the refusal fixtures are changed with ``h5py``. The case on a DANDI file skips
where the machine holds none.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import h5py
import numpy as np
import pytest

from mosaic.core.track_library.nwb import (
    NwbContainer,
    check_nwb_members,
    read_nwb,
)
from mosaic.core.track_library.safe_load import LIMIT_VARIABLE, UnsafeRawFileError
from tests.helpers import (
    NwbPoseSpec,
    NwbPositionSpec,
    NwbSeriesSpec,
    add_external_link,
    add_external_storage,
    add_soft_link,
    dandi_file,
    write_nwb_pose,
    write_nwb_position,
)

_ = pytest.importorskip("pynwb")
_ = pytest.importorskip("ndx_pose")

_NODES = ("nose", "head", "tail")
_REFERENCE_FILE = "001845/sub-ER1/sub-ER1_ses-01-rc100_behavior.nwb"


def _points(rows: int, *, scale: float = 1.0) -> np.ndarray:
    """A deterministic ``(rows, 2)`` array whose every value differs."""
    return scale * np.arange(2 * rows, dtype=np.float64).reshape(rows, 2)


def _pose_series(name: str, rows: int = 4) -> NwbSeriesSpec:
    return NwbSeriesSpec(
        name,
        _points(rows),
        confidence=np.linspace(0.5, 1.0, rows),
        timestamps=np.arange(rows) / 10,
    )


def _write_pose(
    tmp_path: Path, *series: NwbSeriesSpec, filename: str = "pose.nwb"
) -> Path:
    spec = NwbPoseSpec("pose", series, nodes=_NODES)
    return write_nwb_pose(tmp_path / filename, [spec])


def _only(containers: list[NwbContainer]) -> NwbContainer:
    assert len(containers) == 1
    return containers[0]


def test_reference_file_holds_one_pose_estimation_on_the_stored_timestamps() -> None:
    path = dandi_file(_REFERENCE_FILE)

    check_nwb_members(path)
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        container = _only(read_nwb(path, "pose"))

    assert raised == []
    assert container.name == "PoseEstimation_1-ER1-left_wtrack"
    assert container.skeleton_nodes == (
        "nose",
        "head",
        "neck",
        "body",
        "tail_base",
        "tail_end",
    )
    first = container.series[0]
    assert len(first.times) == 46559
    assert first.times[0] == pytest.approx(11512.573)


def test_a_pose_container_reads_its_series_nodes_and_confidence(
    tmp_path: Path,
) -> None:
    path = _write_pose(tmp_path, _pose_series("tail"), _pose_series("nose"))

    container = _only(read_nwb(path, "pose"))

    assert container.kind == "PoseEstimation"
    assert container.name == "pose"
    assert container.path == "/processing/behavior/pose"
    assert container.skeleton_nodes == _NODES
    assert [each.name for each in container.series] == ["nose", "tail"]
    nose = container.series[0]
    assert nose.unit == "pixels"
    np.testing.assert_array_equal(nose.values, _points(4))
    assert nose.confidence is not None
    np.testing.assert_allclose(nose.confidence, np.linspace(0.5, 1.0, 4))


def test_a_container_without_a_skeleton_has_no_nodes(tmp_path: Path) -> None:
    spec = NwbPoseSpec("pose", [_pose_series("nose")], nodes=None)
    path = write_nwb_pose(tmp_path / "pose.nwb", [spec])

    assert _only(read_nwb(path, "pose")).skeleton_nodes is None


def test_containers_in_every_processing_module_are_found_in_path_order(
    tmp_path: Path,
) -> None:
    specs = [
        NwbPoseSpec("b", [_pose_series("nose")], module="zeta"),
        NwbPoseSpec("a", [_pose_series("nose")], module="behavior"),
        NwbPoseSpec("c", [_pose_series("nose")], module="behavior"),
    ]
    path = write_nwb_pose(tmp_path / "pose.nwb", specs)

    found = read_nwb(path, "pose")

    assert [each.path for each in found] == [
        "/processing/behavior/a",
        "/processing/behavior/c",
        "/processing/zeta/b",
    ]


def test_a_container_of_the_other_type_is_skipped(tmp_path: Path) -> None:
    position = NwbPositionSpec("where", [NwbSeriesSpec("a", _points(4))])
    pose = NwbPoseSpec("pose", [_pose_series("nose")], nodes=_NODES)
    path = write_nwb_pose(tmp_path / "both.nwb", [pose], positions=[position])

    assert [each.name for each in read_nwb(path, "pose")] == ["pose"]
    assert [each.name for each in read_nwb(path, "position")] == ["where"]


def test_a_behavioral_time_series_of_plain_series_is_skipped(
    tmp_path: Path,
) -> None:
    plain = NwbPositionSpec(
        "Song labels",
        [NwbSeriesSpec("song", np.arange(4.0), plain=True)],
        container="BehavioralTimeSeries",
    )
    mixed = NwbPositionSpec(
        "Joints",
        [
            NwbSeriesSpec("plain", np.arange(4.0), plain=True),
            NwbSeriesSpec("female head", _points(4)),
        ],
        container="BehavioralTimeSeries",
    )
    path = write_nwb_position(tmp_path / "flies.nwb", [plain, mixed])

    container = _only(read_nwb(path, "position"))

    assert container.kind == "BehavioralTimeSeries"
    assert container.name == "Joints"
    assert [each.name for each in container.series] == ["female head"]


def test_a_file_without_a_container_of_the_type_reads_none(tmp_path: Path) -> None:
    path = write_nwb_position(tmp_path / "none.nwb", [])

    assert read_nwb(path, "pose") == []
    assert read_nwb(path, "position") == []


def test_values_are_in_the_series_unit_after_conversion_and_offset(
    tmp_path: Path,
) -> None:
    series = NwbSeriesSpec(
        "a",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        unit="millimeters",
        conversion=2.0,
        offset=1.0,
        timestamps=np.array([0.0, 1.0]),
    )
    path = write_nwb_position(
        tmp_path / "units.nwb", [NwbPositionSpec("where", [series])]
    )

    read = _only(read_nwb(path, "position")).series[0]

    assert read.unit == "millimeters"
    np.testing.assert_array_equal(read.values, [[3.0, 5.0], [7.0, 9.0]])


def test_a_series_on_a_rate_has_the_time_of_its_start_and_its_row(
    tmp_path: Path,
) -> None:
    series = NwbSeriesSpec("a", _points(4), starting_time=2.0, rate=4.0)
    path = write_nwb_position(
        tmp_path / "rate.nwb", [NwbPositionSpec("where", [series])]
    )

    read = _only(read_nwb(path, "position")).series[0]

    np.testing.assert_array_equal(read.times, [2.0, 2.25, 2.5, 2.75])


def test_repeated_and_backward_timestamps_are_kept_as_stored(
    tmp_path: Path,
) -> None:
    stored = np.array([5.0, 5.0, 6.0, 5.5, 7.0])
    series = NwbSeriesSpec("a", _points(5), timestamps=stored)
    path = write_nwb_position(
        tmp_path / "steps.nwb", [NwbPositionSpec("where", [series])]
    )

    read = _only(read_nwb(path, "position")).series[0]

    np.testing.assert_array_equal(read.times, stored)


def test_a_series_that_links_another_series_timestamps_reads_them(
    tmp_path: Path,
) -> None:
    first = _pose_series("nose")
    second = NwbSeriesSpec(
        "tail", _points(4, scale=2.0), confidence=np.ones(4), timestamps_of="nose"
    )
    path = _write_pose(tmp_path, first, second)
    with h5py.File(path) as handle:
        link = handle.get("processing/behavior/pose/tail/timestamps", getlink=True)
        assert isinstance(link, h5py.SoftLink)

    nose, tail = _only(read_nwb(path, "pose")).series

    np.testing.assert_array_equal(tail.times, nose.times)


def test_a_pose_series_without_confidence_has_none(tmp_path: Path) -> None:
    series = NwbSeriesSpec("nose", _points(4), timestamps=np.arange(4.0))
    path = _write_pose(tmp_path, series)

    assert _only(read_nwb(path, "pose")).series[0].confidence is None


@pytest.mark.parametrize("shape", [(4, 3), (4,)])
def test_a_series_that_is_not_two_dimensional_positions_is_refused(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    series = NwbSeriesSpec("a", np.zeros(shape), timestamps=np.arange(4.0))
    path = write_nwb_position(
        tmp_path / "shape.nwb", [NwbPositionSpec("where", [series])]
    )

    with pytest.raises(
        ValueError, match=r"shape\.nwb: series 'a' of .*where.*\(n, 2\)"
    ):
        _ = read_nwb(path, "position")


def test_confidence_of_another_length_than_the_rows_is_refused(
    tmp_path: Path,
) -> None:
    series = NwbSeriesSpec(
        "nose", _points(4), confidence=np.ones(3), timestamps=np.arange(4.0)
    )
    path = _write_pose(tmp_path, series)

    with pytest.raises(ValueError, match=r"pose\.nwb.*'nose'.*confidence"):
        _ = read_nwb(path, "pose")


def test_the_member_pass_accepts_the_soft_links_that_pynwb_writes(
    tmp_path: Path,
) -> None:
    first = _pose_series("nose")
    second = NwbSeriesSpec(
        "tail", _points(4), confidence=np.ones(4), timestamps_of="nose"
    )
    path = _write_pose(tmp_path, first, second)
    with h5py.File(path) as handle:
        link = handle.get("processing/behavior/pose/tail/timestamps", getlink=True)
        assert isinstance(link, h5py.SoftLink)

    check_nwb_members(path)


def test_the_member_pass_refuses_an_external_link(tmp_path: Path) -> None:
    path = _write_pose(tmp_path, _pose_series("nose"))
    other = _write_pose(tmp_path, _pose_series("nose"), filename="other.nwb")
    add_external_link(
        path,
        "processing/behavior/pose/nose/data",
        other,
        "processing/behavior/pose/nose/data",
    )

    with pytest.raises(UnsafeRawFileError, match="external link"):
        check_nwb_members(path)


def test_the_member_pass_refuses_a_dataset_stored_externally(
    tmp_path: Path,
) -> None:
    path = _write_pose(tmp_path, _pose_series("nose"))
    add_external_storage(
        path, "processing/behavior/pose/nose/data", tmp_path / "values.bin"
    )

    with pytest.raises(UnsafeRawFileError, match="external files"):
        check_nwb_members(path)


def test_the_member_pass_refuses_a_soft_link_to_nothing(tmp_path: Path) -> None:
    path = _write_pose(tmp_path, _pose_series("nose"))
    add_soft_link(
        path, "processing/behavior/pose/nose/data", "/processing/behavior/gone"
    )

    with pytest.raises(UnsafeRawFileError, match="no member"):
        check_nwb_members(path)


def test_the_member_pass_refuses_a_soft_link_to_a_soft_link(tmp_path: Path) -> None:
    path = _write_pose(tmp_path, _pose_series("nose"))
    add_soft_link(
        path,
        "processing/behavior/pose/nose/confidence",
        "/processing/behavior/pose/nose/timestamps",
    )
    add_soft_link(
        path,
        "processing/behavior/pose/nose/timestamps",
        "/processing/behavior/pose/nose/data",
    )

    with pytest.raises(UnsafeRawFileError, match="soft link"):
        check_nwb_members(path)


def test_the_reader_runs_the_member_pass_before_pynwb_opens_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pynwb

    def opened(*args: object, **kwargs: object) -> None:
        pytest.fail("pynwb opened a file whose members are refused")

    path = _write_pose(tmp_path, _pose_series("nose"))
    add_external_link(
        path,
        "processing/behavior/pose/nose/data",
        tmp_path / "gone.nwb",
        "data",
    )
    monkeypatch.setattr(pynwb, "NWBHDF5IO", opened)

    with pytest.raises(UnsafeRawFileError, match="external link"):
        _ = read_nwb(path, "pose")


def test_series_over_the_array_limit_are_refused_before_a_value_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pynwb.base import TimeSeries

    def read(self: TimeSeries) -> None:
        pytest.fail("a value was read")

    path = _write_pose(tmp_path, _pose_series("nose", rows=100))
    monkeypatch.setattr(TimeSeries, "get_data_in_units", read)
    monkeypatch.setattr(TimeSeries, "get_timestamps", read)
    monkeypatch.setenv(LIMIT_VARIABLE, "1000")

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = read_nwb(path, "pose")


def test_series_within_the_array_limit_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = 100
    path = _write_pose(tmp_path, _pose_series("nose", rows=rows))
    data_bytes = rows * 2 * 8
    confidence_bytes = rows * 8
    timestamp_bytes = rows * 8
    monkeypatch.setenv(
        LIMIT_VARIABLE, str(data_bytes + confidence_bytes + timestamp_bytes)
    )

    assert len(_only(read_nwb(path, "pose")).series[0].times) == rows


def test_a_file_that_pynwb_cannot_read_fails_with_the_file_named(
    tmp_path: Path,
) -> None:
    path = tmp_path / "plain.nwb"
    with h5py.File(path, "w") as handle:
        _ = handle.create_group("not_nwb")

    with pytest.raises(ValueError, match=r"plain\.nwb"):
        _ = read_nwb(path, "pose")


def test_an_error_of_the_read_is_chained_to_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pynwb import NWBHDF5IO

    def broken(self: NWBHDF5IO) -> None:
        raise KeyError("schema")

    path = _write_pose(tmp_path, _pose_series("nose"))
    monkeypatch.setattr(NWBHDF5IO, "read", broken)

    with pytest.raises(ValueError, match=r"pose\.nwb") as caught:
        _ = read_nwb(path, "pose")
    assert isinstance(caught.value.__cause__, KeyError)


def test_warnings_that_pynwb_raises_while_it_builds_do_not_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pynwb import NWBFile, NWBHDF5IO

    original = NWBHDF5IO.read

    def noisy(self: NWBHDF5IO) -> NWBFile:
        warnings.warn("cached namespace is older", UserWarning, stacklevel=2)
        return original(self)

    path = _write_pose(tmp_path, _pose_series("nose"))
    monkeypatch.setattr(NWBHDF5IO, "read", noisy)

    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        container = _only(read_nwb(path, "pose"))

    assert raised == []
    assert container.name == "pose"


def test_a_warning_other_than_a_user_warning_is_not_dropped_while_pynwb_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pynwb import NWBFile, NWBHDF5IO

    original = NWBHDF5IO.read

    def noisy(self: NWBHDF5IO) -> NWBFile:
        warnings.warn("schema is deprecated", DeprecationWarning, stacklevel=2)
        return original(self)

    path = _write_pose(tmp_path, _pose_series("nose"))
    monkeypatch.setattr(NWBHDF5IO, "read", noisy)

    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        _ = read_nwb(path, "pose")

    assert [str(each.message) for each in raised] == ["schema is deprecated"]
