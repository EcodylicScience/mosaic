"""The idTracker converters: a MATLAB ``trajectories.mat`` and an idtracker.ai CSV."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.io import savemat

from mosaic.core.dataset import Dataset
from mosaic.core.length_columns import scalable_columns
from mosaic.core.manifest import TracksScanSource
from mosaic.core.pipeline.tracks_index import read_frames_read, read_tracks_index
from mosaic.core.pipeline.raw_companions import companions_of
from mosaic.core.pipeline.tracks_raw_index import RawEntryNamedTwice
from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    FrameRateUnknownError,
)
from mosaic.core.track_library import idtracker
from mosaic.core.track_library.idtracker import (
    IdTrackerAiCsvConverter,
    IdTrackerAiCsvParams,
    IdTrackerMatlabConverter,
    IdTrackerMatlabParams,
)
from mosaic.core.track_library.safe_load import LIMIT_VARIABLE, UnsafeRawFileError
from tests.helpers import (
    make_dataset,
    write_idtracker_recording,
    write_idtrackerai_csv,
    write_v73_mat,
)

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
        match=rf"{_companion_message(tmp_path / 'datosegm.mat')}: body_length reads the "
        r"'bodylength' field of this file, and the file is absent",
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


# === the idtracker.ai CSV export ================================================

CSV_FPS = 29.0
CSV_ID_PROBABILITIES = "id_probabilities.csv"
CSV_ATTRIBUTES = "attributes.json"


def _convert_csv(
    path: Path, *, hints: EntryHints = HINTS, **params: object
) -> pd.DataFrame:
    overrides: dict[str, object] = {"fps": CSV_FPS, **params}
    return IdTrackerAiCsvConverter().convert(
        path, IdTrackerAiCsvParams.from_overrides(overrides), hints
    )


def _write_bytes(
    directory: Path, content: bytes, name: str = "trajectories.csv"
) -> Path:
    path = directory / name
    _ = path.write_bytes(content)
    return path


def _probability_header_of(animals: int) -> str:
    return ",".join(f"id_probabilities{animal}" for animal in range(1, animals + 1))


def _shown(text: str) -> str:
    """*text* as a refusal quotes it, escaped for a pattern."""
    return re.escape(repr(text))


# --- registration and the table ------------------------------------------------


def test_the_csv_converter_declares_the_pixel_schema_and_tracklets() -> None:
    converter = TRACK_CONVERTERS["idtrackerai_csv"]

    assert converter is IdTrackerAiCsvConverter
    assert converter.Params is IdTrackerAiCsvParams
    assert converter.version == "0.1"
    assert converter.output_schema == "mosaic_v1"
    assert converter.carries_tracklets is True
    assert not converter.enumerable
    assert not converter.merges_per_sequence


def test_the_csv_table_has_a_row_per_animal_and_frame(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path, frames=12, animals=3, lost=[(4, 1), (11, 2)]
    )

    table = _convert_csv(export.trajectories)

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
        _column(table, "X"), export.positions[:, :, 0].reshape(-1)
    )
    np.testing.assert_array_equal(
        _column(table, "Y"), export.positions[:, :, 1].reshape(-1)
    )
    _timed_at(table, CSV_FPS)
    lost = table[(table["frame"] == 4) & (table["id"] == 1)]
    assert np.isnan(lost[["X", "Y"]].to_numpy(dtype=np.float64)).all()


def test_the_csv_sequence_defaults_to_the_files_stem(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    table = _convert_csv(export.trajectories, hints=EntryHints())

    assert set(table["sequence"]) == {"trajectories"}
    assert set(table["group"]) == {""}


def test_the_csv_table_validates_as_mosaic_v1(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, lost=[(2, 0)])
    table = _convert_csv(export.trajectories)

    _, report = ensure_track_schema(
        table, "mosaic_v1", strict=True, source=str(export.trajectories)
    )

    assert report["missing_required"] == []


def test_one_animal_and_one_frame_keep_their_axes(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=1, animals=1)

    table = _convert_csv(export.trajectories)

    assert len(table) == 1
    assert table["frame"].tolist() == [0]
    assert table["id"].tolist() == [0]
    assert _column(table, "X").tolist() == [0.0]
    assert _column(table, "Y").tolist() == [0.0]


def test_a_single_frame_of_several_animals_keeps_every_animal(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=1, animals=4)

    table = _convert_csv(export.trajectories)

    assert table["id"].tolist() == [0, 1, 2, 3]
    assert _column(table, "X").tolist() == [0.0, 10.0, 20.0, 30.0]


def test_a_file_without_a_final_newline_and_one_with_crlf_convert_alike(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=5, animals=2, lost=[(1, 1)])
    expected = _convert_csv(export.trajectories)
    text = export.trajectories.read_text(encoding="utf-8")

    _ = _write_bytes(tmp_path, text.rstrip("\n").encode())
    unterminated = _convert_csv(export.trajectories)
    _ = _write_bytes(tmp_path, text.replace("\n", "\r\n").encode())
    carriage = _convert_csv(export.trajectories)

    pd.testing.assert_frame_equal(unterminated, expected)
    pd.testing.assert_frame_equal(carriage, expected)


@pytest.mark.parametrize("keep_empty_frames", [True, False])
@pytest.mark.parametrize("identity_probability", [True, False])
def test_a_matlab_recording_and_a_csv_export_of_the_same_values_convert_alike(
    tmp_path: Path, keep_empty_frames: bool, identity_probability: bool
) -> None:
    lost = [(0, 2), (4, 1), (7, 0)]
    recording = write_idtracker_recording(
        tmp_path / "mat", frames=9, fish=3, lost=lost, probabilities=True
    )
    export = write_idtrackerai_csv(
        tmp_path / "csv", frames=9, animals=3, lost=lost, probabilities=True
    )
    expected = _convert(
        recording.trajectories,
        keep_empty_frames=keep_empty_frames,
        identity_probability=identity_probability,
        fps=CSV_FPS,
    )
    table = _convert_csv(
        export.trajectories,
        keep_empty_frames=keep_empty_frames,
        identity_probability=identity_probability,
    )

    pd.testing.assert_frame_equal(table, expected)


# --- keep_empty_frames ---------------------------------------------------------


def test_dropping_empty_frames_drops_exactly_the_lost_animal_frames(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, frames=8, animals=3, lost=[(0, 2), (5, 0), (5, 1)]
    )

    table = _convert_csv(export.trajectories, keep_empty_frames=False)

    dropped = {(0, 2), (5, 0), (5, 1)}
    kept = set(zip(table["frame"].tolist(), table["id"].tolist(), strict=True))
    assert len(table) == 8 * 3 - 3
    assert kept == {(f, k) for f in range(8) for k in range(3)} - dropped
    assert not np.isnan(_column(table, "X")).any()


def test_a_csv_position_lost_in_one_coordinate_is_dropped_too(tmp_path: Path) -> None:
    path = _write_bytes(
        tmp_path, b"x1,y1,x2,y2\n1,2,3,4\nnan,2,3,4\n1,2,3,nan\n1,2,3,4\n"
    )

    table = _convert_csv(path, keep_empty_frames=False)

    kept = set(zip(table["frame"].tolist(), table["id"].tolist(), strict=True))
    assert (1, 0) not in kept
    assert (2, 1) not in kept
    assert len(table) == 4 * 2 - 2


def test_csv_empty_frames_are_kept_by_default(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=5, animals=2, lost=[(1, 1)])

    assert len(_convert_csv(export.trajectories)) == 10
    assert len(_convert_csv(export.trajectories, keep_empty_frames=True)) == 10


# --- identity_probability ------------------------------------------------------


def test_the_csv_writes_id_prob_as_the_file_stores_it(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path, frames=6, animals=3, lost=[(2, 1)], probabilities=True
    )

    table = _convert_csv(export.trajectories, identity_probability=True)

    assert export.probabilities is not None
    assert list(table.columns)[-1] == "id_prob"
    assert table["id_prob"].dtype == np.float64
    np.testing.assert_array_equal(
        _column(table, "id_prob"), export.probabilities.reshape(-1)
    )


def test_a_stored_nan_probability_stays_nan_beside_a_finite_position(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=4, animals=2, probabilities=True)
    assert export.probabilities is not None
    stored = export.probabilities.copy()
    stored[1, 0] = np.nan
    frame = pd.DataFrame(stored, columns=_probability_header_of(2).split(","))
    frame.to_csv(tmp_path / CSV_ID_PROBABILITIES, index=False, na_rep="nan")

    table = _convert_csv(export.trajectories, identity_probability=True)

    id_prob = _column(table, "id_prob")
    assert np.isnan(id_prob[1 * 2 + 0])
    assert np.isfinite(_column(table, "X")[1 * 2 + 0])
    assert np.isnan(id_prob).sum() == 1
    np.testing.assert_array_equal(id_prob, stored.reshape(-1))


def test_csv_id_prob_follows_the_rows_that_are_kept(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path, frames=4, animals=2, lost=[(1, 0)], probabilities=True
    )

    table = _convert_csv(
        export.trajectories, identity_probability=True, keep_empty_frames=False
    )

    assert export.probabilities is not None
    expected = np.delete(export.probabilities.reshape(-1), 1 * 2 + 0)
    np.testing.assert_array_equal(_column(table, "id_prob"), expected)


def test_an_export_without_probabilities_gets_nan_never_ones(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, probabilities=False)

    table = _convert_csv(export.trajectories, identity_probability=True)

    assert table["id_prob"].dtype == np.float64
    assert len(table) > 0
    assert np.isnan(_column(table, "id_prob")).all()


def test_no_csv_id_prob_is_written_by_default(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, probabilities=True)

    assert "id_prob" not in _convert_csv(export.trajectories).columns


def test_the_probabilities_file_is_not_read_unless_asked(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3, probabilities=True)
    _ = _write_bytes(tmp_path, b"not,a,probability,table\n", CSV_ID_PROBABILITIES)

    assert len(_convert_csv(export.trajectories)) == 18


@pytest.mark.parametrize(
    ("content", "found"),
    [
        (_probability_header_of(2) + "\n" + "0.5,0.5\n" * 6, "2"),
        (_probability_header_of(4) + "\n" + "0.5,0.5,0.5,0.5\n" * 6, "4"),
    ],
    ids=["fewer-animals", "more-animals"],
)
def test_probabilities_of_another_animal_count_are_refused(
    tmp_path: Path, content: str, found: str
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3)
    companion = _write_bytes(tmp_path, content.encode(), CSV_ID_PROBABILITIES)

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(companion))}.*id_probabilities{found}.*"
        r"expected \[seconds,\]id_probabilities1,\.\.\.,id_probabilities3.*3 animals",
    ):
        _ = _convert_csv(export.trajectories, identity_probability=True)


def test_probabilities_of_another_row_count_are_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3)
    content = _probability_header_of(3) + "\n" + "0.5,0.5,0.5\n" * 5
    companion = _write_bytes(tmp_path, content.encode(), CSV_ID_PROBABILITIES)

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(companion))}.*5 data rows.*trajectories\.csv has 6",
    ):
        _ = _convert_csv(export.trajectories, identity_probability=True)


def test_probabilities_under_another_header_are_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3)
    content = "p1,p2,p3\n" + "0.5,0.5,0.5\n" * 6
    companion = _write_bytes(tmp_path, content.encode(), CSV_ID_PROBABILITIES)

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(companion))}.*'p1,p2,p3'.*expected "
        r"\[seconds,\]id_probabilities1,\.\.\.,id_probabilities3",
    ):
        _ = _convert_csv(export.trajectories, identity_probability=True)


# --- the version 6 layout: a leading seconds column --------------------------------


def test_a_version_6_export_converts_to_the_table_of_a_version_5_one(
    tmp_path: Path,
) -> None:
    version_5 = write_idtrackerai_csv(
        tmp_path / "v5", frames=9, animals=3, lost=[(2, 1)], probabilities=True
    )
    version_6 = write_idtrackerai_csv(
        tmp_path / "v6",
        frames=9,
        animals=3,
        lost=[(2, 1)],
        probabilities=True,
        rate=28.0,
    )

    assert version_6.trajectories.read_text().startswith("seconds,x1,y1,")
    pd.testing.assert_frame_equal(
        _convert_csv(version_6.trajectories, identity_probability=True),
        _convert_csv(version_5.trajectories, identity_probability=True),
    )


def test_the_seconds_column_is_not_the_rate_of_the_table(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, rate=28.0)

    _timed_at(_convert_csv(export.trajectories), CSV_FPS)


def test_the_seconds_cells_are_not_read(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"seconds,x1,y1\nabc,1,2\n,3,4\n")

    table = _convert_csv(path)

    assert _column(table, "X").tolist() == [1.0, 3.0]


def test_a_version_6_export_with_a_frame_rate_attribute_takes_the_attribute(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, rate=28.0, attributes={"frames_per_second": 28}
    )

    _timed_at(_convert_csv(export.trajectories, fps=None), 28.0)


def test_a_version_6_header_only_file_is_refused(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"seconds,x1,y1\n")

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(path))}: the file has a header and no data row",
    ):
        _ = _convert_csv(path)


def test_a_version_6_export_reports_its_frames(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=7, rate=28.0)

    assert IdTrackerAiCsvConverter().frames_read(export.trajectories) == 7


@pytest.mark.parametrize(
    "header",
    [
        "seconds",
        "seconds,seconds,x1,y1",
        "x1,seconds,y1",
        "x1,y1,seconds",
        "Seconds,x1,y1",
        "seconds,x1",
        "seconds,x2,y2",
    ],
)
def test_seconds_anywhere_but_first_or_with_a_bad_header_is_refused_quoting_it(
    tmp_path: Path, header: str
) -> None:
    path = _write_bytes(tmp_path, (header + "\n1,2,3,4\n").encode())

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(path))}.*header is {_shown(header)}.*"
        r"expected \[seconds,\]x1,y1,\.\.\.,xN,yN",
    ):
        _ = _convert_csv(path)


def test_the_probabilities_of_a_version_6_export_are_read(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, probabilities=True, rate=28.0)
    assert export.probabilities is not None

    table = _convert_csv(export.trajectories, identity_probability=True)

    np.testing.assert_array_equal(
        _column(table, "id_prob"), export.probabilities.reshape(-1)
    )


def test_probabilities_of_a_version_6_export_beside_version_5_positions_are_read(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3, probabilities=True)
    content = "seconds," + _probability_header_of(3) + "\n" + "0,0.5,0.5,0.5\n" * 6
    _ = _write_bytes(tmp_path, content.encode(), CSV_ID_PROBABILITIES)

    table = _convert_csv(export.trajectories, identity_probability=True)

    assert _column(table, "id_prob").tolist() == [0.5] * 18


def test_probabilities_under_a_misplaced_seconds_column_are_refused(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=6, animals=3)
    content = _probability_header_of(3) + ",seconds\n" + "0.5,0.5,0.5,0\n" * 6
    companion = _write_bytes(tmp_path, content.encode(), CSV_ID_PROBABILITIES)

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(companion))}.*expected "
        r"\[seconds,\]id_probabilities1,\.\.\.,id_probabilities3",
    ):
        _ = _convert_csv(export.trajectories, identity_probability=True)


# --- the rate ------------------------------------------------------------------


def test_the_csv_explicit_rate_comes_before_the_media_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    table = _convert_csv(
        export.trajectories, hints=EntryHints(fps=25.0), fps=50.0, fallback_fps=10.0
    )

    _timed_at(table, 50.0)


def test_the_csv_media_rate_comes_before_the_fallback(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    table = _convert_csv(
        export.trajectories, hints=EntryHints(fps=25.0), fps=None, fallback_fps=10.0
    )

    _timed_at(table, 25.0)


def test_the_csv_fallback_rate_times_a_file_with_no_other(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    table = _convert_csv(export.trajectories, fps=None, fallback_fps=10.0)

    _timed_at(table, 10.0)


def test_a_csv_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    with pytest.raises(FrameRateUnknownError, match="fps_default"):
        _ = _convert_csv(export.trajectories, fps=None)


# --- the null spellings --------------------------------------------------------


def test_every_null_spelling_reads_as_nan(tmp_path: Path) -> None:
    path = _write_bytes(
        tmp_path, b"x1,y1,x2,y2\nnan,NA,null,NaN\n,N/A,NULL,\n1,2,3,4\n"
    )

    table = _convert_csv(path)

    values = np.stack([_column(table, "X"), _column(table, "Y")], axis=1)
    assert np.isnan(values[:4]).all()
    assert values[4:].tolist() == [[1.0, 2.0], [3.0, 4.0]]


# --- refusals ------------------------------------------------------------------


def test_an_empty_csv_is_refused_naming_it(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"")

    with pytest.raises(
        ValueError, match=rf"{re.escape(str(path))}: the file has no header line"
    ):
        _ = _convert_csv(path)


@pytest.mark.parametrize(
    "header",
    [
        "x1,y1,x2",
        "y1,x1",
        "x1,y1,x3,y3",
        "frame,x1,y1",
        "time,x1,y1",
        "x0,y0",
        "X1,Y1",
        "x1,y1,x1,y1",
        "x1,y1,",
        "x1,x2,y1,y2",
    ],
)
def test_a_header_outside_the_format_is_refused_quoting_it(
    tmp_path: Path, header: str
) -> None:
    path = _write_bytes(tmp_path, (header + "\n1,2,3,4\n").encode())

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(path))}.*header is {_shown(header)}.*"
        r"expected \[seconds,\]x1,y1,\.\.\.,xN,yN",
    ):
        _ = _convert_csv(path)


def test_a_long_header_is_quoted_cut_at_200_characters(tmp_path: Path) -> None:
    header = ",".join(f"col{number}" for number in range(100))
    path = _write_bytes(tmp_path, (header + "\n").encode())

    with pytest.raises(ValueError, match=r"header is") as refused:
        _ = _convert_csv(path)

    message = str(refused.value)
    assert repr(header[:200] + "...") in message
    assert header[:201] not in message


def test_a_header_only_file_is_refused(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"x1,y1,x2,y2\n")

    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(path))}: the file has a header and no data row",
    ):
        _ = _convert_csv(path)


def test_a_cell_that_is_not_a_number_is_refused(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"x1,y1\n1,2\n3,abc\n")

    with pytest.raises(ValueError, match=rf"{re.escape(str(path))}.*abc"):
        _ = _convert_csv(path)


def test_a_row_with_a_missing_field_is_refused(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"x1,y1,x2,y2\n1,2,3,4\n5,6,7\n")

    with pytest.raises(ValueError, match=rf"{re.escape(str(path))}.*columns"):
        _ = _convert_csv(path)


# --- frames_read ---------------------------------------------------------------


def test_csv_frames_read_is_the_data_row_count(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=17, animals=2)

    assert IdTrackerAiCsvConverter().frames_read(export.trajectories) == 17


def test_csv_frames_read_counts_trailing_frames_that_are_all_lost(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, frames=9, animals=2, lost=[(7, 0), (7, 1), (8, 0), (8, 1)]
    )

    assert IdTrackerAiCsvConverter().frames_read(export.trajectories) == 9
    assert len(_convert_csv(export.trajectories, keep_empty_frames=False)) == 7 * 2


def test_csv_frames_read_of_a_header_only_file_is_zero(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"x1,y1\n")

    assert IdTrackerAiCsvConverter().frames_read(path) == 0


def test_csv_frames_read_refuses_a_header_outside_the_format(tmp_path: Path) -> None:
    path = _write_bytes(tmp_path, b"frame,x1,y1\n0,1,2\n")

    with pytest.raises(ValueError, match=rf"header is {_shown('frame,x1,y1')}"):
        _ = IdTrackerAiCsvConverter().frames_read(path)


# --- companion_files -----------------------------------------------------------


def test_the_csv_companions_are_the_attributes_and_probabilities_beside_the_file(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, probabilities=True, attributes={}, areas=True
    )

    companions = IdTrackerAiCsvConverter().companion_files(export.trajectories)

    assert companions == (tmp_path / CSV_ATTRIBUTES, tmp_path / CSV_ID_PROBABILITIES)
    assert list(companions) == sorted(companions)


def test_an_export_lists_only_the_companions_that_are_files(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={}, areas=True)
    (tmp_path / CSV_ID_PROBABILITIES).mkdir()

    companions = IdTrackerAiCsvConverter().companion_files(export.trajectories)

    assert companions == (tmp_path / CSV_ATTRIBUTES,)


def test_an_export_without_companions_lists_none(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, areas=True)

    assert IdTrackerAiCsvConverter().companion_files(export.trajectories) == ()


# --- attributes.json: the body length ------------------------------------------


def _attribute_path(directory: Path) -> str:
    return re.escape(str(directory / CSV_ATTRIBUTES))


def test_the_csv_body_length_is_every_animals_value_on_every_row(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path,
        frames=5,
        animals=3,
        lost=[(2, 1)],
        attributes={"body_length": 41.5},
    )

    table = _convert_csv(export.trajectories, body_length=True)

    assert list(table.columns)[-1] == "tracker_body_length"
    assert table["tracker_body_length"].dtype == np.float64
    assert _column(table, "tracker_body_length").tolist() == [41.5] * 15
    lost = table[(table["frame"] == 2) & (table["id"] == 1)]
    assert _column(lost, "tracker_body_length").tolist() == [41.5]


def test_an_integer_csv_body_length_converts_to_float64(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=2, attributes={"body_length": 40})

    table = _convert_csv(export.trajectories, body_length=True)

    assert table["tracker_body_length"].dtype == np.float64
    assert _column(table, "tracker_body_length").tolist() == [40.0] * 6


def test_the_csv_body_length_follows_id_prob_and_the_rows_kept(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path,
        frames=3,
        animals=2,
        lost=[(1, 0)],
        probabilities=True,
        attributes={"body_length": 41.5},
    )

    table = _convert_csv(
        export.trajectories,
        identity_probability=True,
        body_length=True,
        keep_empty_frames=False,
    )

    assert list(table.columns)[-2:] == ["id_prob", "tracker_body_length"]
    assert len(table) == 5
    assert _column(table, "tracker_body_length").tolist() == [41.5] * 5


def test_no_csv_body_length_is_written_unless_asked(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes={"body_length": 41.5, "frames_per_second": 25}
    )

    table = _convert_csv(export.trajectories)

    assert "tracker_body_length" not in table.columns


def test_a_csv_body_length_without_the_file_is_refused_naming_its_path(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path)

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}: body_length reads the 'body_length' "
        r"key of this file, and the file is absent",
    ):
        _ = _convert_csv(export.trajectories, body_length=True)


def test_a_csv_body_length_without_the_key_is_refused_naming_the_keys_held(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes={"frames_per_second": 29, "version": "5.2.5"}
    )

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*'body_length'.*lacks.*"
        r"frames_per_second.*version",
    ):
        _ = _convert_csv(export.trajectories, body_length=True)


@pytest.mark.parametrize(
    ("stored", "shown"),
    [("41.5", '"41.5"'), ([41.5], r"\[41\.5\]"), (True, "true"), (None, "null")],
    ids=["string", "list", "boolean", "null"],
)
def test_a_csv_body_length_that_is_not_a_number_is_refused_naming_it(
    tmp_path: Path, stored: object, shown: str
) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"body_length": stored})

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*body_length is {shown}.*JSON number",
    ):
        _ = _convert_csv(export.trajectories, body_length=True)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_a_csv_body_length_that_is_not_finite_is_refused_naming_the_token(
    tmp_path: Path, token: str
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes=f'{{"body_length": {token}, "frames_per_second": 25}}'
    )

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*body_length is {token}.*finite JSON number",
    ):
        _ = _convert_csv(export.trajectories, body_length=True)


def test_an_attributes_file_that_is_an_array_is_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes="[1, 2]")

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*JSON array.*expected an object",
    ):
        _ = _convert_csv(export.trajectories, body_length=True)


def test_an_attributes_file_that_is_not_json_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes='{"body_length": 4')

    with pytest.raises(
        ValueError, match=rf"{_attribute_path(tmp_path)}.*not valid JSON"
    ):
        _ = _convert_csv(export.trajectories, body_length=True)
    with pytest.raises(
        ValueError, match=rf"{_attribute_path(tmp_path)}.*not valid JSON"
    ):
        _ = _convert_csv(export.trajectories, fps=None)


def test_an_attributes_file_is_not_read_when_the_rate_is_set_and_no_length_asked(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, frames=4, attributes="not json")

    table = _convert_csv(export.trajectories)

    assert len(table) == 12
    _timed_at(table, CSV_FPS)


def test_a_csv_malformed_rate_does_not_fail_a_body_length_conversion_that_sets_it(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes={"frames_per_second": "29", "body_length": 41.5}
    )

    table = _convert_csv(export.trajectories, body_length=True)

    _timed_at(table, CSV_FPS)
    assert _column(table, "tracker_body_length")[0] == 41.5


# --- attributes.json: the frame rate -------------------------------------------


def test_the_csv_explicit_rate_comes_before_the_files_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"frames_per_second": 29})

    table = _convert_csv(export.trajectories, fps=50.0)

    _timed_at(table, 50.0)


def test_the_csv_files_rate_comes_before_the_media_rate_and_the_fallback(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"frames_per_second": 29})

    table = _convert_csv(
        export.trajectories,
        hints=EntryHints(fps=30.0),
        fps=None,
        fallback_fps=10.0,
    )

    _timed_at(table, 29.0)


def test_a_fractional_files_rate_is_read(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"frames_per_second": 29.97})

    _timed_at(_convert_csv(export.trajectories, fps=None), 29.97)


def test_an_attributes_file_without_a_rate_takes_the_media_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"body_length": 41.5})

    table = _convert_csv(export.trajectories, hints=EntryHints(fps=24.0), fps=None)

    _timed_at(table, 24.0)


def test_an_export_without_attributes_takes_the_media_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(tmp_path)

    table = _convert_csv(export.trajectories, hints=EntryHints(fps=24.0), fps=None)

    _timed_at(table, 24.0)


@pytest.mark.parametrize(
    ("stored", "shown", "rule"),
    [
        (0, "0", "finite rate above zero"),
        (-1, "-1", "finite rate above zero"),
        ("29", '"29"', "JSON number"),
        (True, "true", "JSON number"),
        (None, "null", "JSON number"),
    ],
    ids=["zero", "negative", "string", "boolean", "null"],
)
def test_a_files_rate_that_is_not_a_positive_number_is_refused_naming_it(
    tmp_path: Path, stored: object, shown: str, rule: str
) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"frames_per_second": stored})

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*frames_per_second is {shown}.*{rule}",
    ):
        _ = _convert_csv(export.trajectories, fps=None)


def test_a_files_rate_of_infinity_is_refused_naming_the_token(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes='{"frames_per_second": Infinity}'
    )

    with pytest.raises(
        ValueError,
        match=rf"{_attribute_path(tmp_path)}.*frames_per_second is Infinity"
        r".*finite JSON number",
    ):
        _ = _convert_csv(export.trajectories, fps=None)


def test_a_csv_rate_that_is_not_finite_does_not_fail_a_conversion_that_sets_it(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, attributes='{"frames_per_second": NaN, "body_length": 41.5}'
    )

    table = _convert_csv(export.trajectories, body_length=True)

    _timed_at(table, CSV_FPS)
    assert _column(table, "tracker_body_length")[0] == 41.5


# --- both companions at once ----------------------------------------------------


def test_both_companions_are_read_each_by_its_name(tmp_path: Path) -> None:
    export = write_idtrackerai_csv(
        tmp_path,
        frames=6,
        animals=3,
        probabilities=True,
        attributes={"frames_per_second": 29, "body_length": 41.5},
    )

    table = _convert_csv(
        export.trajectories, fps=None, identity_probability=True, body_length=True
    )

    assert export.probabilities is not None
    np.testing.assert_array_equal(
        _column(table, "id_prob"), export.probabilities.reshape(-1)
    )
    assert _column(table, "tracker_body_length").tolist() == [41.5] * 18
    _timed_at(table, 29.0)


def test_an_export_with_only_attributes_gives_nan_probabilities(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(tmp_path, attributes={"frames_per_second": 29})

    table = _convert_csv(export.trajectories, identity_probability=True)

    assert _column(table, "id_prob").size == 36
    assert np.isnan(_column(table, "id_prob")).all()


def test_the_csv_body_length_is_a_scalable_length_and_id_prob_is_not(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_csv(
        tmp_path, probabilities=True, attributes={"body_length": 41.5}
    )

    table = _convert_csv(
        export.trajectories, identity_probability=True, body_length=True
    )

    assert scalable_columns(["tracker_body_length"]) == ["tracker_body_length"]
    assert scalable_columns(list(table.columns)) == ["X", "Y", "tracker_body_length"]


# --- a scan that picks one kind of an export -----------------------------------

SESSION_PATTERN = r"^session_([^/]+)/trajectories/validated_csv/trajectories\.csv$"
KINDS = ("with_gaps_csv", "without_gaps_csv", "validated_csv")


def _session_dataset(root: Path) -> Dataset:
    """A dataset over two sessions, each with the three kinds of an export.

    A kind holds the frames of its position in ``KINDS``, 4 for the first, so the
    validated table of a session is the one of 6 frames.
    """
    ds = make_dataset(root.resolve())
    for session in ("a", "b"):
        for frames, kind in enumerate(KINDS, start=4):
            _ = write_idtrackerai_csv(
                ds.base_dir / "raw" / f"session_{session}" / "trajectories" / kind,
                frames=frames,
                animals=2,
                probabilities=True,
                attributes={"frames_per_second": 29},
                areas=True,
            )
    return ds


def _tracks_source(ds: Dataset, pattern: str, *patterns: str) -> TracksScanSource:
    return TracksScanSource(
        id="export",
        path=str(ds.base_dir / "raw"),
        patterns=patterns,
        src_format="idtrackerai_csv",
        sequence_path_pattern=pattern,
    )


def test_a_scan_picks_one_kind_per_session_and_names_the_sequence_from_the_folder(
    tmp_path: Path,
) -> None:
    ds = _session_dataset(tmp_path)
    ds.add_scan_source(
        _tracks_source(ds, SESSION_PATTERN, "validated_csv/trajectories.csv")
    )

    _ = ds.scan_tracks()

    rows = {row["sequence"]: row for row in ds.read_tracks_raw_index()}
    assert sorted(rows) == ["a", "b"]
    for sequence, row in rows.items():
        validated = ds.base_dir / "raw" / f"session_{sequence}" / "trajectories"
        assert ds.base_dir / row["abs_path"] == (
            validated / "validated_csv" / "trajectories.csv"
        )
        assert [record.name for record in companions_of(row)] == [
            CSV_ATTRIBUTES,
            CSV_ID_PROBABILITIES,
        ]

    outcome = ds.convert_all_tracks()

    assert (outcome.converted, outcome.failed) == (2, 0)
    index = read_tracks_index(ds)
    assert {
        str(row["sequence"]): read_frames_read(row) for _, row in index.iterrows()
    } == {"a": 6, "b": 6}
    table = ds.load_tracks("", "a")
    assert len(table) == 6 * 2
    _timed_at(table, 29.0)


def test_a_source_that_matches_two_kinds_of_one_session_is_refused_naming_both(
    tmp_path: Path,
) -> None:
    ds = _session_dataset(tmp_path)
    ds.add_scan_source(
        _tracks_source(
            ds,
            r"^session_([^/]+)/",
            "validated_csv/trajectories.csv",
            "with_gaps_csv/trajectories.csv",
        )
    )

    with pytest.raises(RawEntryNamedTwice) as refused:
        _ = ds.scan_tracks()

    session = ds.base_dir / "raw" / "session_a" / "trajectories"
    assert set(refused.value.files) == {
        (session / "validated_csv" / "trajectories.csv").resolve(),
        (session / "with_gaps_csv" / "trajectories.csv").resolve(),
    }
