"""The ``idtracker_matlab_mat`` converter: a ``trajectories.mat`` to pixel tracks."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.io import savemat

from mosaic.core.length_columns import scalable_columns
from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    FrameRateUnknownError,
)
from mosaic.core.track_library import idtracker
from mosaic.core.track_library.idtracker import (
    IdTrackerMatlabConverter,
    IdTrackerMatlabParams,
)
from mosaic.core.track_library.safe_load import LIMIT_VARIABLE, UnsafeRawFileError
from tests.helpers import write_idtracker_recording, write_v73_mat

FPS = 30.0
HINTS = EntryHints(group="tank1", sequence="day1")


def _convert(
    path: Path, *, hints: EntryHints = HINTS, **params: object
) -> pd.DataFrame:
    overrides: dict[str, object] = {"fps": FPS, **params}
    return IdTrackerMatlabConverter().convert(
        path, IdTrackerMatlabParams.from_overrides(overrides), hints
    )


def _save(path: Path, **variables: object) -> Path:
    """Write a v5 file of the given variables, which may be outside the format."""
    savemat(path, variables)
    return path


def _column(table: pd.DataFrame, name: str) -> npt.NDArray[np.float64]:
    return table[name].to_numpy(dtype=np.float64)


def _timed_at(table: pd.DataFrame, rate: float) -> None:
    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / rate)


def _companion_message(path: Path | None) -> str:
    assert path is not None
    return re.escape(str(path))


# --- registration and the table -----------------------------------------------


def test_the_converter_declares_the_pixel_schema_and_tracklets() -> None:
    converter = TRACK_CONVERTERS["idtracker_matlab_mat"]

    assert converter is IdTrackerMatlabConverter
    assert converter.version == "0.1"
    assert converter.output_schema == "mosaic_v1"
    assert converter.carries_tracklets is True
    assert not converter.enumerable
    assert not converter.merges_per_sequence


def test_the_default_table_has_a_row_per_fish_and_frame(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=12, fish=3, lost=[(4, 1), (11, 2)]
    )

    table = _convert(recording.trajectories)

    assert list(table.columns) == ["frame", "time", "id", "group", "sequence", "X", "Y"]
    assert len(table) == 12 * 3
    assert table["frame"].tolist() == np.repeat(np.arange(12), 3).tolist()
    assert table["id"].tolist() == np.tile(np.arange(3), 12).tolist()
    assert table["frame"].dtype == np.int64
    assert table["id"].dtype == np.int64
    assert table["time"].dtype == np.float64
    assert table["X"].dtype == np.float64
    assert table["Y"].dtype == np.float64
    assert set(table["group"]) == {"tank1"}
    assert set(table["sequence"]) == {"day1"}
    np.testing.assert_array_equal(
        _column(table, "X"), recording.positions[:, :, 0].reshape(-1)
    )
    np.testing.assert_array_equal(
        _column(table, "Y"), recording.positions[:, :, 1].reshape(-1)
    )
    lost = table[(table["frame"] == 4) & (table["id"] == 1)]
    assert np.isnan(lost[["X", "Y"]].to_numpy(dtype=np.float64)).all()
    assert len(table) == table.groupby(["frame", "id"]).ngroups


def test_time_is_the_frame_over_the_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(recording.trajectories)

    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / 30.0)


def test_the_sequence_defaults_to_the_files_stem(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(recording.trajectories, hints=EntryHints())

    assert set(table["sequence"]) == {"trajectories"}
    assert set(table["group"]) == {""}


def test_the_table_validates_as_mosaic_v1(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, lost=[(2, 0)])
    table = _convert(recording.trajectories)

    _, report = ensure_track_schema(
        table, "mosaic_v1", strict=True, source=str(recording.trajectories)
    )

    assert report["missing_required"] == []


def test_one_fish_and_one_frame_keep_their_axes(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=1, fish=1)

    table = _convert(recording.trajectories)

    assert len(table) == 1
    assert table["frame"].tolist() == [0]
    assert table["id"].tolist() == [0]
    assert _column(table, "X").tolist() == [0.0]
    assert _column(table, "Y").tolist() == [0.0]


def test_a_single_frame_of_several_fish_keeps_every_fish(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=1, fish=4)

    table = _convert(recording.trajectories)

    assert table["id"].tolist() == [0, 1, 2, 3]
    assert _column(table, "X").tolist() == [0.0, 10.0, 20.0, 30.0]


# --- keep_empty_frames ---------------------------------------------------------


def test_dropping_empty_frames_drops_exactly_the_lost_fish_frames(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=8, fish=3, lost=[(0, 2), (5, 0), (5, 1)]
    )

    table = _convert(recording.trajectories, keep_empty_frames=False)

    assert len(table) == 8 * 3 - 3
    dropped = {(0, 2), (5, 0), (5, 1)}
    kept = set(zip(table["frame"].tolist(), table["id"].tolist(), strict=True))
    assert kept == {(f, k) for f in range(8) for k in range(3)} - dropped
    assert not np.isnan(_column(table, "X")).any()
    assert table["frame"].tolist() == sorted(table["frame"].tolist())


def test_a_position_lost_in_one_coordinate_is_dropped_too(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=6, fish=2)
    positions = recording.positions.copy()
    positions[2, 0, 0] = np.nan
    positions[3, 1, 1] = np.nan
    path = _save(tmp_path / "half.mat", trajectories=positions)

    table = _convert(path, keep_empty_frames=False)

    kept = set(zip(table["frame"].tolist(), table["id"].tolist(), strict=True))
    assert (2, 0) not in kept
    assert (3, 1) not in kept
    assert len(table) == 6 * 2 - 2


def test_empty_frames_are_kept_by_default(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=5, fish=2, lost=[(1, 1)])

    assert len(_convert(recording.trajectories)) == 10
    assert len(_convert(recording.trajectories, keep_empty_frames=True)) == 10


def test_a_recording_that_loses_every_fish_converts_to_no_rows(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=2, fish=2, lost=[(f, k) for f in range(2) for k in range(2)]
    )

    table = _convert(recording.trajectories, keep_empty_frames=False)

    assert table.empty
    assert list(table.columns) == ["frame", "time", "id", "group", "sequence", "X", "Y"]


# --- identity_probability ------------------------------------------------------


def test_identity_probability_writes_id_prob_from_the_file(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=6, fish=3, lost=[(2, 1)], probabilities=True
    )

    table = _convert(recording.trajectories, identity_probability=True)

    assert recording.probabilities is not None
    assert list(table.columns)[-1] == "id_prob"
    assert table["id_prob"].dtype == np.float64
    np.testing.assert_array_equal(
        _column(table, "id_prob"), recording.probabilities.reshape(-1)
    )


def test_id_prob_follows_the_rows_that_are_kept(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=4, fish=2, lost=[(1, 0)], probabilities=True
    )

    table = _convert(
        recording.trajectories, identity_probability=True, keep_empty_frames=False
    )

    assert recording.probabilities is not None
    expected = np.delete(recording.probabilities.reshape(-1), 1 * 2 + 0)
    np.testing.assert_array_equal(_column(table, "id_prob"), expected)


def test_a_file_without_probabilities_gets_nan_never_ones(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, probabilities=False)

    table = _convert(recording.trajectories, identity_probability=True)

    assert table["id_prob"].dtype == np.float64
    assert len(table) > 0
    assert np.isnan(_column(table, "id_prob")).all()


def test_no_id_prob_is_written_by_default(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, probabilities=True)

    table = _convert(recording.trajectories)

    assert "id_prob" not in table.columns


def test_probabilities_of_another_shape_are_refused_when_read(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=6, fish=3)
    path = _save(
        tmp_path / "wrong.mat",
        trajectories=recording.positions,
        probtrajectories=np.ones((6, 4)),
    )

    with pytest.raises(ValueError, match=r"probtrajectories.*\(6, 4\).*\(6, 3\)"):
        _ = _convert(path, identity_probability=True)


def test_probabilities_are_not_read_unless_asked(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=6, fish=3)
    path = _save(
        tmp_path / "wrong.mat",
        trajectories=recording.positions,
        probtrajectories=np.ones((6, 4)),
    )

    assert len(_convert(path)) == 18


def test_complex_probabilities_are_refused(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=6, fish=3)
    path = _save(
        tmp_path / "complex.mat",
        trajectories=recording.positions,
        probtrajectories=np.ones((6, 3), dtype=np.complex128),
    )

    with pytest.raises(
        ValueError, match=r"probtrajectories.*floating-point or integer"
    ):
        _ = _convert(path, identity_probability=True)


# --- the rate ------------------------------------------------------------------


def test_the_explicit_rate_comes_before_the_media_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(
        recording.trajectories,
        hints=EntryHints(fps=25.0),
        fps=50.0,
        fallback_fps=10.0,
    )

    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / 50.0)


def test_the_media_rate_comes_before_the_fallback(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(
        recording.trajectories,
        hints=EntryHints(fps=25.0),
        fps=None,
        fallback_fps=10.0,
    )

    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / 25.0)


def test_the_fallback_rate_times_a_file_with_no_other(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(recording.trajectories, fps=None, fallback_fps=10.0)

    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / 10.0)


def test_a_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(FrameRateUnknownError, match="fps_default"):
        _ = _convert(recording.trajectories, fps=None)


# --- refusals ------------------------------------------------------------------


def test_a_v73_file_is_refused_with_the_remedy(tmp_path: Path) -> None:
    path = write_v73_mat(tmp_path / "v73.mat", "trajectories")

    with pytest.raises(ValueError, match=r"v7\.3.*-v7"):
        _ = _convert(path)


def test_a_file_that_is_not_a_mat_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "text.mat"
    _ = path.write_bytes(b"this is not a MATLAB file\n" * 20)

    with pytest.raises(ValueError, match=r"not a MATLAB v5/v7 MAT-file"):
        _ = _convert(path)


def test_a_file_without_trajectories_is_refused_naming_its_variables(
    tmp_path: Path,
) -> None:
    path = _save(tmp_path / "other.mat", positions=np.zeros((4, 2, 2)), extra=1.0)

    with pytest.raises(ValueError, match=r"no 'trajectories'.*positions.*extra"):
        _ = _convert(path)


@pytest.mark.parametrize(
    ("shape", "found"),
    [
        ((6, 3), r"\(6, 3\)"),
        ((6, 3, 3), r"\(6, 3, 3\)"),
        ((0, 3, 2), r"\(0, 3, 2\)"),
        ((6, 0, 2), r"\(6, 0, 2\)"),
    ],
)
def test_trajectories_of_another_shape_are_refused(
    tmp_path: Path, shape: tuple[int, ...], found: str
) -> None:
    path = _save(tmp_path / "shape.mat", trajectories=np.zeros(shape))

    with pytest.raises(
        ValueError,
        match=rf"trajectories has shape {found}.*\(frames, fish, 2\).*one frame and one fish",
    ):
        _ = _convert(path)


def test_complex_trajectories_are_refused(tmp_path: Path) -> None:
    path = _save(
        tmp_path / "complex.mat", trajectories=np.ones((4, 2, 2), dtype=np.complex128)
    )

    with pytest.raises(
        ValueError, match=r"trajectories.*complex128.*floating-point or integer"
    ):
        _ = _convert(path)


def test_text_trajectories_are_refused(tmp_path: Path) -> None:
    path = _save(tmp_path / "text.mat", trajectories=np.array(["abc", "def"]))

    with pytest.raises(ValueError, match=r"trajectories.*floating-point or integer"):
        _ = _convert(path)


def test_integer_trajectories_are_read_as_floats(tmp_path: Path) -> None:
    positions = np.arange(24, dtype=np.int16).reshape(4, 3, 2)
    path = _save(tmp_path / "integers.mat", trajectories=positions)

    table = _convert(path)

    assert table["X"].dtype == np.float64
    assert _column(table, "X").tolist() == positions[:, :, 0].reshape(-1).tolist()


def test_a_file_past_the_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = write_idtracker_recording(tmp_path, frames=12, fish=3)
    monkeypatch.setenv(LIMIT_VARIABLE, str(12 * 3 * 2 * 8 // 2))

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = _convert(recording.trajectories)


def test_a_bare_hdf5_file_is_refused_as_not_a_mat_file(tmp_path: Path) -> None:
    path = tmp_path / "bare.mat"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("trajectories", data=np.zeros(3))

    with pytest.raises(ValueError, match=r"not a MATLAB v5/v7 MAT-file"):
        _ = _convert(path)


# --- frames_read ---------------------------------------------------------------


def test_frames_read_is_the_written_frame_count(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, frames=17, fish=2)

    assert IdTrackerMatlabConverter().frames_read(recording.trajectories) == 17


def test_frames_read_counts_trailing_frames_that_are_all_lost(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=9, fish=2, lost=[(7, 0), (7, 1), (8, 0), (8, 1)]
    )

    assert IdTrackerMatlabConverter().frames_read(recording.trajectories) == 9
    assert len(_convert(recording.trajectories, keep_empty_frames=False)) == 7 * 2


def test_frames_read_of_a_file_without_trajectories_is_refused(tmp_path: Path) -> None:
    path = _save(tmp_path / "other.mat", positions=np.zeros((4, 2, 2)))

    with pytest.raises(ValueError, match=r"no 'trajectories'.*positions \(double\)"):
        _ = IdTrackerMatlabConverter().frames_read(path)


def test_both_readers_name_a_missing_trajectories_variable_alike(
    tmp_path: Path,
) -> None:
    path = _save(tmp_path / "other.mat", positions=np.zeros((4, 2, 2)), extra=1.0)

    with pytest.raises(ValueError) as converting:
        _ = _convert(path)
    with pytest.raises(ValueError) as counting:
        _ = IdTrackerMatlabConverter().frames_read(path)

    assert str(converting.value) == str(counting.value)


def test_frames_read_lists_the_variables_of_the_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path / "other.mat", positions=np.zeros((4, 2, 2)))
    listed: list[Path] = []
    list_variables = idtracker.mat_file_variables

    def counting(path: Path) -> list[tuple[str, tuple[int, ...], str]]:
        listed.append(path)
        return list_variables(path)

    monkeypatch.setattr(idtracker, "mat_file_variables", counting)

    with pytest.raises(ValueError, match="no 'trajectories'"):
        _ = IdTrackerMatlabConverter().frames_read(path)

    assert listed == [path]


def test_frames_read_refuses_a_file_past_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = write_idtracker_recording(tmp_path, frames=12, fish=3)
    monkeypatch.setenv(LIMIT_VARIABLE, "100")

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = IdTrackerMatlabConverter().frames_read(recording.trajectories)


# --- scaling -------------------------------------------------------------------


def test_only_the_positions_are_scaled(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, probabilities=True)

    table = _convert(recording.trajectories, identity_probability=True)

    assert scalable_columns(["id_prob"]) == []
    assert scalable_columns(list(table.columns)) == ["X", "Y"]


# --- the companion's body length -----------------------------------------------


def test_a_scalar_body_length_is_every_fishs_value(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=5, fish=3, datosegm={"bodylength": 41.5}
    )

    table = _convert(recording.trajectories, body_length=True)

    assert list(table.columns) == [
        "frame",
        "time",
        "id",
        "group",
        "sequence",
        "X",
        "Y",
        "tracker_body_length",
    ]
    assert table["tracker_body_length"].dtype == np.float64
    assert _column(table, "tracker_body_length").tolist() == [41.5] * 15


@pytest.mark.parametrize(
    "stored",
    [np.array([[40.0, 50.0, 60.0]]), np.array([[40.0], [50.0], [60.0]])],
    ids=["row", "column"],
)
def test_one_body_length_per_fish_is_each_fishs_value(
    tmp_path: Path, stored: npt.NDArray[np.float64]
) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=4, fish=3, lost=[(2, 1)], datosegm={"bodylength": stored}
    )

    table = _convert(recording.trajectories, body_length=True)

    assert table["tracker_body_length"].dtype == np.float64
    assert _column(table, "tracker_body_length").tolist() == [40.0, 50.0, 60.0] * 4
    lost = table[(table["frame"] == 2) & (table["id"] == 1)]
    assert _column(lost, "tracker_body_length").tolist() == [50.0]


def test_a_lone_fish_may_store_its_body_length_as_a_scalar(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=3, fish=1, datosegm={"bodylength": 33.0}
    )

    table = _convert(recording.trajectories, body_length=True)

    assert _column(table, "tracker_body_length").tolist() == [33.0] * 3


def test_integer_body_lengths_are_written_as_floats(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path,
        frames=2,
        fish=2,
        datosegm={"bodylength": np.array([[40, 50]], dtype=np.int16)},
    )

    table = _convert(recording.trajectories, body_length=True)

    assert table["tracker_body_length"].dtype == np.float64
    assert _column(table, "tracker_body_length").tolist() == [40.0, 50.0] * 2


def test_body_lengths_follow_the_rows_that_are_kept(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path,
        frames=3,
        fish=2,
        lost=[(1, 0)],
        datosegm={"bodylength": np.array([[40.0, 50.0]])},
    )

    table = _convert(recording.trajectories, body_length=True, keep_empty_frames=False)

    assert table["id"].tolist() == [0, 1, 1, 0, 1]
    assert _column(table, "tracker_body_length").tolist() == [
        40.0,
        50.0,
        50.0,
        40.0,
        50.0,
    ]


def test_the_body_length_follows_id_prob(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, probabilities=True, datosegm={"bodylength": 41.5}
    )

    table = _convert(
        recording.trajectories, identity_probability=True, body_length=True
    )

    assert list(table.columns)[-2:] == ["id_prob", "tracker_body_length"]


def test_no_body_length_is_written_unless_asked(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"bodylength": 41.5, "framerate": 25.0}
    )

    table = _convert(recording.trajectories)

    assert "tracker_body_length" not in table.columns


@pytest.mark.parametrize(
    ("stored", "found"),
    [
        (np.ones((100, 3)), r"\(100, 3\)"),
        (np.ones((1, 4)), r"\(1, 4\)"),
        (np.ones((4, 1)), r"\(4, 1\)"),
        (np.zeros((0, 0)), r"\(0, 0\)"),
    ],
    ids=["many-rows", "one-per-fish-too-many", "column-too-many", "empty"],
)
def test_a_body_length_of_another_layout_is_refused_naming_its_shape(
    tmp_path: Path, stored: npt.NDArray[np.float64], found: str
) -> None:
    recording = write_idtracker_recording(
        tmp_path, fish=3, datosegm={"bodylength": stored}
    )

    with pytest.raises(
        ValueError, match=rf"bodylength has shape {found}.*one value per fish"
    ):
        _ = _convert(recording.trajectories, body_length=True)


def test_a_text_body_length_is_refused(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"bodylength": "long"})

    with pytest.raises(ValueError, match=r"bodylength.*floating-point or integer"):
        _ = _convert(recording.trajectories, body_length=True)


def test_a_body_length_without_the_companion_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(
        ValueError,
        match=rf"{_companion_message(tmp_path / 'datosegm.mat')}.*body_length.*absent",
    ):
        _ = _convert(recording.trajectories, body_length=True)


def test_a_body_length_without_the_field_is_refused_naming_the_companion(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": 25.0, "other": 1.0}
    )

    with pytest.raises(
        ValueError,
        match=rf"{_companion_message(recording.datosegm)}.*'bodylength'.*lacks.*framerate.*other",
    ):
        _ = _convert(recording.trajectories, body_length=True)


# --- the companion's struct ----------------------------------------------------


def test_the_struct_is_read_as_the_variable_datosegm(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"bodylength": 41.5}, datosegm_variable="datosegm"
    )

    table = _convert(recording.trajectories, body_length=True)

    assert _column(table, "tracker_body_length")[0] == 41.5


def test_a_lone_struct_named_variable_is_read(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path,
        datosegm={"bodylength": 41.5, "framerate": 25.0},
        datosegm_variable="variable",
    )

    table = _convert(recording.trajectories, body_length=True, fps=None)

    assert _column(table, "tracker_body_length")[0] == 41.5
    _timed_at(table, 25.0)


def test_datosegm_is_preferred_to_another_struct(tmp_path: Path) -> None:
    _ = _save(
        tmp_path / "datosegm.mat",
        datosegm={"bodylength": 41.5},
        variable={"bodylength": 99.0},
    )
    recording = write_idtracker_recording(tmp_path)

    table = _convert(recording.trajectories, body_length=True)

    assert _column(table, "tracker_body_length")[0] == 41.5


def test_two_unnamed_structs_are_refused_naming_the_variables(tmp_path: Path) -> None:
    _ = _save(tmp_path / "datosegm.mat", first={"a": 1.0}, second={"a": 2.0})
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(
        ValueError,
        match=r"datosegm\.mat.*struct variable.*first \(struct\).*second \(struct\)",
    ):
        _ = _convert(recording.trajectories, fps=None, fallback_fps=10.0)


def test_a_datosegm_that_is_not_a_struct_is_refused_naming_the_variables(
    tmp_path: Path,
) -> None:
    _ = _save(
        tmp_path / "datosegm.mat", datosegm=np.zeros(3), variable={"bodylength": 1.0}
    )
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(
        ValueError,
        match=r"datosegm\.mat.*struct variable.*datosegm \(double\).*variable \(struct\)",
    ):
        _ = _convert(recording.trajectories, fps=None, fallback_fps=10.0)


def test_a_file_without_a_struct_is_refused_naming_the_variables(
    tmp_path: Path,
) -> None:
    _ = _save(tmp_path / "datosegm.mat", numbers=np.zeros(3), more=np.ones(2))
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(
        ValueError,
        match=r"datosegm\.mat.*struct variable.*numbers \(double\).*more \(double\)",
    ):
        _ = _convert(recording.trajectories, fps=None, fallback_fps=10.0)


def test_a_lone_struct_of_another_name_is_refused(tmp_path: Path) -> None:
    _ = _save(tmp_path / "datosegm.mat", metadata={"bodylength": 1.0})
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(ValueError, match=r"struct variable.*metadata \(struct\)"):
        _ = _convert(recording.trajectories, fps=None, fallback_fps=10.0)


def test_a_struct_array_is_refused_naming_its_shape(tmp_path: Path) -> None:
    segments = np.zeros((1, 2), dtype=[("bodylength", object)])
    segments[0, 0]["bodylength"] = 1.0
    segments[0, 1]["bodylength"] = 2.0
    _ = _save(tmp_path / "datosegm.mat", datosegm=segments)
    recording = write_idtracker_recording(tmp_path)

    with pytest.raises(ValueError, match=r"datosegm.*\(1, 2\).*one struct"):
        _ = _convert(recording.trajectories, fps=None, fallback_fps=10.0)


# --- the rate of the companion -------------------------------------------------


def test_the_explicit_rate_comes_before_the_files_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": 25.0})

    table = _convert(recording.trajectories, fps=50.0)

    _timed_at(table, 50.0)


def test_the_files_rate_comes_before_the_media_rate_and_the_fallback(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": 25.0})

    table = _convert(
        recording.trajectories,
        hints=EntryHints(fps=30.0),
        fps=None,
        fallback_fps=10.0,
    )

    _timed_at(table, 25.0)


def test_the_files_rate_times_a_recording_with_no_other_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": 25.0})

    table = _convert(recording.trajectories, fps=None)

    _timed_at(table, 25.0)


def test_a_rate_array_of_one_value_and_nan_gives_the_value(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[25.0, np.nan, 25.0]])}
    )

    table = _convert(recording.trajectories, fps=None)

    _timed_at(table, 25.0)


def test_a_rate_array_of_one_element_is_its_value(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[25.0]])}
    )

    _timed_at(_convert(recording.trajectories, fps=None), 25.0)


def test_a_rate_array_of_two_values_is_refused_naming_its_shape_and_values(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[25.0, 26.0]])}
    )

    with pytest.raises(
        ValueError,
        match=rf"{_companion_message(recording.datosegm)}: framerate has shape "
        r"\(1, 2\).*25.*26.*one frame rate",
    ):
        _ = _convert(recording.trajectories, fps=None)


def test_a_rate_array_of_many_values_names_at_most_three(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[20.0, 21.0, 22.0, 23.0, 24.0]])}
    )

    with pytest.raises(ValueError, match=r"\(1, 5\).*20.*21.*22") as caught:
        _ = _convert(recording.trajectories, fps=None)

    assert "23" not in str(caught.value).split(": framerate", 1)[1]


def test_a_rate_array_with_no_finite_value_is_refused(tmp_path: Path) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[np.nan, np.nan]])}
    )

    with pytest.raises(
        ValueError, match=r"framerate has shape \(1, 2\).*no finite value"
    ):
        _ = _convert(recording.trajectories, fps=None)


@pytest.mark.parametrize("stored", [0.0, np.nan, -25.0, np.inf])
def test_a_scalar_rate_that_is_not_finite_and_positive_is_refused(
    tmp_path: Path, stored: float
) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": stored})

    with pytest.raises(ValueError, match=r"framerate is .*finite rate above zero"):
        _ = _convert(recording.trajectories, fps=None)


def test_a_text_rate_is_refused(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": "fast"})

    with pytest.raises(ValueError, match=r"framerate.*floating-point or integer"):
        _ = _convert(recording.trajectories, fps=None)


def test_a_struct_without_a_rate_takes_the_media_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"bodylength": 41.5})

    table = _convert(recording.trajectories, hints=EntryHints(fps=24.0), fps=None)

    _timed_at(table, 24.0)


def test_a_struct_without_a_rate_takes_the_fallback_without_media(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"bodylength": 41.5})

    table = _convert(recording.trajectories, fps=None, fallback_fps=10.0)

    _timed_at(table, 10.0)


def test_no_companion_takes_the_media_rate(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    table = _convert(recording.trajectories, hints=EntryHints(fps=24.0), fps=None)

    _timed_at(table, 24.0)


def test_a_malformed_rate_does_not_fail_a_conversion_that_sets_the_rate(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(
        tmp_path, datosegm={"framerate": np.array([[25.0, 26.0]])}
    )

    table = _convert(recording.trajectories, fps=30.0)

    _timed_at(table, 30.0)


def test_a_malformed_rate_does_not_fail_a_body_length_conversion_that_sets_the_rate(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(
        tmp_path,
        datosegm={"framerate": np.array([[25.0, 26.0]]), "bodylength": 41.5},
    )

    table = _convert(recording.trajectories, fps=30.0, body_length=True)

    _timed_at(table, 30.0)
    assert _column(table, "tracker_body_length")[0] == 41.5


# --- the companion as a file ---------------------------------------------------


def test_companion_files_lists_datosegm_beside_the_file(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path, datosegm={"framerate": 25.0})

    assert IdTrackerMatlabConverter().companion_files(recording.trajectories) == (
        tmp_path / "datosegm.mat",
    )


def test_companion_files_lists_nothing_when_datosegm_is_absent(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)

    assert IdTrackerMatlabConverter().companion_files(recording.trajectories) == ()


def test_companion_files_lists_nothing_for_a_directory_of_that_name(
    tmp_path: Path,
) -> None:
    recording = write_idtracker_recording(tmp_path)
    (tmp_path / "datosegm.mat").mkdir()

    assert IdTrackerMatlabConverter().companion_files(recording.trajectories) == ()


def test_a_v73_companion_is_refused_naming_it_when_it_is_read(tmp_path: Path) -> None:
    recording = write_idtracker_recording(tmp_path)
    companion = write_v73_mat(tmp_path / "datosegm.mat", "datosegm")

    with pytest.raises(ValueError, match=rf"{_companion_message(companion)}.*v7\.3"):
        _ = _convert(recording.trajectories, fps=None)
    with pytest.raises(ValueError, match=rf"{_companion_message(companion)}.*v7\.3"):
        _ = _convert(recording.trajectories, body_length=True)
    assert len(_convert(recording.trajectories)) == 12 * 3


def test_an_oversized_companion_is_refused_naming_it_when_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = write_idtracker_recording(
        tmp_path, frames=2, fish=2, datosegm={"bodylength": np.ones(20000)}
    )
    monkeypatch.setenv(LIMIT_VARIABLE, "20000")

    with pytest.raises(
        UnsafeRawFileError, match=_companion_message(recording.datosegm)
    ):
        _ = _convert(recording.trajectories, fps=None)
    assert len(_convert(recording.trajectories)) == 4


def test_the_body_length_is_a_scalable_length() -> None:
    assert scalable_columns(["tracker_body_length"]) == ["tracker_body_length"]
