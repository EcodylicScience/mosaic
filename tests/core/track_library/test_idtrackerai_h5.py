"""The idtracker.ai 6 ``trajectories.h5`` converter."""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.core.length_columns import scalable_columns
from mosaic.core.manifest import TracksScanSource
from mosaic.core.pipeline.tracks_index import read_frames_read, read_tracks_index
from mosaic.core.pipeline.tracks_raw_index import companions_of
from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    FrameRateUnknownError,
)
from mosaic.core.track_library.idtracker import (
    IdTrackerAiCsvConverter,
    IdTrackerAiCsvParams,
    IdTrackerAiH5Converter,
    IdTrackerAiH5Params,
)
from mosaic.core.track_library.safe_load import LIMIT_VARIABLE, UnsafeRawFileError
from tests.helpers import (
    make_dataset,
    write_idtrackerai_csv,
    write_idtrackerai_h5,
)

FPS = 29.0
HINTS = EntryHints(group="tank1", sequence="day1")


def _convert(
    path: Path, *, hints: EntryHints = HINTS, **params: object
) -> pd.DataFrame:
    overrides: dict[str, object] = {"fps": FPS, **params}
    return IdTrackerAiH5Converter().convert(
        path, IdTrackerAiH5Params.from_overrides(overrides), hints
    )


def _column(table: pd.DataFrame, name: str) -> npt.NDArray[np.float64]:
    return table[name].to_numpy(dtype=np.float64)


def _timed_at(table: pd.DataFrame, rate: float) -> None:
    np.testing.assert_allclose(_column(table, "time"), _column(table, "frame") / rate)


def _write(path: Path, **members: npt.ArrayLike) -> Path:
    """Write an HDF5 file of the given datasets, which may be outside the format."""
    with h5py.File(path, "w") as handle:
        for name, value in members.items():
            _ = handle.create_dataset(name, data=value)
    return path


def _set(path: Path, name: str, index: tuple[int, ...], value: float) -> None:
    """Store *value* at *index* of the dataset *name* of the file at *path*."""
    with h5py.File(path, "a") as handle:
        dataset = handle[name]
        assert isinstance(dataset, h5py.Dataset)
        dataset[index] = value


def _shown(path: Path) -> str:
    return re.escape(str(path))


# --- registration and the table ------------------------------------------------


def test_the_converter_declares_the_pixel_schema_and_tracklets() -> None:
    converter = TRACK_CONVERTERS["idtrackerai_h5"]

    assert converter is IdTrackerAiH5Converter
    assert converter.Params is IdTrackerAiH5Params
    assert converter.version == "0.1"
    assert converter.output_schema == "mosaic_v1"
    assert converter.carries_tracklets is True
    assert not converter.enumerable
    assert not converter.merges_per_sequence


def test_the_table_has_a_row_per_animal_and_frame(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(
        tmp_path, frames=12, animals=3, lost=[(4, 1), (11, 2)]
    )

    table = _convert(export.trajectories)

    assert list(table.columns) == ["frame", "time", "id", "group", "sequence", "X", "Y"]
    assert len(table) == 12 * 3
    assert table["frame"].tolist() == np.repeat(np.arange(12), 3).tolist()
    assert table["id"].tolist() == np.tile(np.arange(3), 12).tolist()
    assert table["frame"].dtype == np.int64
    assert table["id"].dtype == np.int64
    assert set(table["group"]) == {"tank1"}
    assert set(table["sequence"]) == {"day1"}
    np.testing.assert_array_equal(
        _column(table, "X"), export.positions[:, :, 0].reshape(-1)
    )
    np.testing.assert_array_equal(
        _column(table, "Y"), export.positions[:, :, 1].reshape(-1)
    )
    _timed_at(table, FPS)
    lost = table[(table["frame"] == 4) & (table["id"] == 1)]
    assert np.isnan(lost[["X", "Y"]].to_numpy(dtype=np.float64)).all()


def test_the_sequence_defaults_to_the_files_stem(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path)

    table = _convert(export.trajectories, hints=EntryHints())

    assert set(table["sequence"]) == {"trajectories"}
    assert set(table["group"]) == {""}


def test_the_table_validates_as_mosaic_v1(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, lost=[(2, 0)])
    table = _convert(export.trajectories)

    _, report = ensure_track_schema(
        table, "mosaic_v1", strict=True, source=str(export.trajectories)
    )

    assert report["missing_required"] == []


def test_one_animal_and_one_frame_keep_their_axes(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=1, animals=1)

    table = _convert(export.trajectories)

    assert len(table) == 1
    assert (table.at[0, "X"], table.at[0, "Y"]) == tuple(export.positions[0, 0])


def test_a_single_frame_of_several_animals_keeps_every_animal(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=1, animals=4)

    table = _convert(export.trajectories)

    assert table["id"].tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(_column(table, "X"), export.positions[0, :, 0])


def test_an_export_as_h5_and_as_csv_convert_alike(tmp_path: Path) -> None:
    lost = [(2, 1), (7, 0)]
    h5 = write_idtrackerai_h5(
        tmp_path / "h5", frames=9, animals=3, lost=lost, probabilities=True
    )
    csv = write_idtrackerai_csv(
        tmp_path / "csv", frames=9, animals=3, lost=lost, probabilities=True
    )

    from_h5 = _convert(h5.trajectories, identity_probability=True)
    from_csv = IdTrackerAiCsvConverter().convert(
        csv.trajectories,
        IdTrackerAiCsvParams.from_overrides({"fps": FPS, "identity_probability": True}),
        HINTS,
    )

    pd.testing.assert_frame_equal(from_h5, from_csv)


def test_the_other_members_of_a_session_are_not_read(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path)
    with h5py.File(export.trajectories, "a") as handle:
        _ = handle.create_dataset("areas/mean_text", data=np.array([b"a", b"b"]))
        handle["identities_groups"].attrs["note"] = "x"

    table = _convert(export.trajectories)

    assert len(table) == 12 * 3


# --- lost positions -------------------------------------------------------------


def test_dropping_empty_frames_drops_exactly_the_lost_animal_frames(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=6, animals=3, lost=[(1, 0), (4, 2)])

    table = _convert(export.trajectories, keep_empty_frames=False)

    assert len(table) == 18 - 2
    assert not table[(table["frame"] == 1) & (table["id"] == 0)].shape[0]
    assert np.isfinite(table[["X", "Y"]].to_numpy(dtype=np.float64)).all()


def test_a_position_lost_in_one_coordinate_is_dropped_too(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=4, animals=2)
    _set(export.trajectories, "trajectories", (2, 1, 1), np.nan)

    table = _convert(export.trajectories, keep_empty_frames=False)

    assert len(table) == 8 - 1
    assert table[(table["frame"] == 2) & (table["id"] == 1)].empty


def test_empty_frames_are_kept_by_default(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=5, animals=2, lost=[(3, 1)])

    table = _convert(export.trajectories)

    assert len(table) == 10


# --- probabilities --------------------------------------------------------------


def test_id_prob_is_the_stored_probability_of_each_row(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, probabilities=True, lost=[(3, 1)])
    assert export.probabilities is not None

    table = _convert(export.trajectories, identity_probability=True)

    assert list(table.columns)[-1] == "id_prob"
    np.testing.assert_array_equal(
        _column(table, "id_prob"), export.probabilities.reshape(-1)
    )


def test_a_stored_nan_probability_stays_nan_beside_a_finite_position(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=4, animals=2, probabilities=True)
    _set(export.trajectories, "id_probabilities", (1, 0, 0), np.nan)

    table = _convert(export.trajectories, identity_probability=True)

    row = table[(table["frame"] == 1) & (table["id"] == 0)]
    assert np.isnan(row["id_prob"].iloc[0])
    assert np.isfinite(row["X"].iloc[0])


def test_id_prob_follows_the_rows_that_are_kept(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(
        tmp_path, frames=6, animals=3, probabilities=True, lost=[(2, 1)]
    )
    assert export.probabilities is not None

    table = _convert(
        export.trajectories, identity_probability=True, keep_empty_frames=False
    )

    kept = np.isfinite(export.positions).all(axis=2).reshape(-1)
    np.testing.assert_array_equal(
        _column(table, "id_prob"), export.probabilities.reshape(-1)[kept]
    )


def test_a_file_without_probabilities_gets_nan_never_ones(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path)

    table = _convert(export.trajectories, identity_probability=True)

    assert len(table) == 36
    assert np.isnan(_column(table, "id_prob")).all()


def test_no_id_prob_is_written_by_default(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, probabilities=True)

    assert "id_prob" not in _convert(export.trajectories).columns


def test_the_probabilities_are_not_read_unless_asked(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=6, animals=3)
    with h5py.File(export.trajectories, "a") as handle:
        _ = handle.create_dataset("id_probabilities", data=np.ones((2, 2)))

    assert len(_convert(export.trajectories)) == 18


@pytest.mark.parametrize(
    "shape",
    [(6, 3), (6, 2, 1), (5, 3, 1), (6, 3, 2), (6, 3, 1, 1)],
    ids=["two_axes", "animals", "frames", "last_axis", "four_axes"],
)
def test_probabilities_of_another_shape_are_refused_naming_both(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=6, animals=3, probabilities=True)
    with h5py.File(export.trajectories, "a") as handle:
        del handle["id_probabilities"]
        _ = handle.create_dataset("id_probabilities", data=np.ones(shape))

    with pytest.raises(
        ValueError,
        match=rf"{_shown(export.trajectories)}: id_probabilities has shape "
        rf"{re.escape(str(shape))}, expected \(6, 3, 1\)",
    ):
        _ = _convert(export.trajectories, identity_probability=True)


def test_text_probabilities_are_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=2, animals=2, probabilities=True)
    with h5py.File(export.trajectories, "a") as handle:
        del handle["id_probabilities"]
        _ = handle.create_dataset("id_probabilities", data=np.full((2, 2, 1), b"a"))

    with pytest.raises(ValueError, match=r"id_probabilities holds \|S1 values"):
        _ = _convert(export.trajectories, identity_probability=True)


# --- the rate --------------------------------------------------------------------


def test_the_explicit_rate_comes_before_the_files_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"frames_per_second": 28})

    _timed_at(_convert(export.trajectories, fps=50.0), 50.0)


def test_the_files_rate_comes_before_the_media_rate_and_the_fallback(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"frames_per_second": 28})

    table = _convert(
        export.trajectories, hints=EntryHints(fps=25.0), fps=None, fallback_fps=10.0
    )

    _timed_at(table, 28.0)


def test_a_stored_integer_rate_and_a_float_rate_read_alike(tmp_path: Path) -> None:
    whole = write_idtrackerai_h5(tmp_path / "a", attributes={"frames_per_second": 28})
    real = write_idtrackerai_h5(tmp_path / "b", attributes={"frames_per_second": 29.97})

    _timed_at(_convert(whole.trajectories, fps=None), 28.0)
    _timed_at(_convert(real.trajectories, fps=None), 29.97)


def test_a_file_without_a_rate_takes_the_media_rate(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"body_length": 41.5})

    table = _convert(export.trajectories, hints=EntryHints(fps=24.0), fps=None)

    _timed_at(table, 24.0)


def test_a_file_without_a_rate_takes_the_fallback_without_media(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path)

    _timed_at(_convert(export.trajectories, fps=None, fallback_fps=10.0), 10.0)


def test_a_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path)

    with pytest.raises(FrameRateUnknownError):
        _ = _convert(export.trajectories, fps=None)


@pytest.mark.parametrize(
    ("stored", "shown", "rule"),
    [
        (0, "0", "finite rate above zero"),
        (-1, "-1", "finite rate above zero"),
        (float("nan"), "nan", "finite rate above zero"),
        (float("inf"), "inf", "finite rate above zero"),
        (np.bytes_(b"29"), "b'29'", "a number"),
        (True, "True", "a number"),
        (np.array([28, 29]), r"\[28 29\]", "a number"),
    ],
    ids=["zero", "negative", "nan", "infinity", "string", "boolean", "array"],
)
def test_a_rate_that_is_not_a_positive_number_is_refused_naming_it(
    tmp_path: Path, stored: object, shown: str, rule: str
) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"frames_per_second": stored})

    with pytest.raises(
        ValueError,
        match=rf"{_shown(export.trajectories)}.*frames_per_second is {shown}.*{rule}",
    ):
        _ = _convert(export.trajectories, fps=None)


def test_a_variable_length_string_rate_is_refused_by_the_safe_load_checks(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"frames_per_second": "29"})

    with pytest.raises(UnsafeRawFileError, match="variable-length"):
        _ = _convert(export.trajectories, fps=None)


def test_a_bad_stored_rate_does_not_fail_a_conversion_that_sets_the_rate(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(
        tmp_path, attributes={"frames_per_second": "x", "body_length": 41.5}
    )

    table = _convert(export.trajectories, body_length=True)

    _timed_at(table, FPS)
    assert _column(table, "tracker_body_length")[0] == 41.5


# --- the body length -------------------------------------------------------------


def test_the_body_length_is_every_animals_value_on_every_row(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(
        tmp_path, frames=5, animals=3, lost=[(2, 1)], attributes={"body_length": 57.7}
    )

    table = _convert(export.trajectories, body_length=True)

    assert list(table.columns)[-1] == "tracker_body_length"
    assert _column(table, "tracker_body_length").tolist() == [57.7] * 15


def test_an_integer_body_length_converts_to_float64(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"body_length": 40})

    table = _convert(export.trajectories, body_length=True)

    assert table["tracker_body_length"].dtype == np.float64


def test_the_body_length_follows_id_prob_and_the_rows_kept(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(
        tmp_path,
        frames=4,
        animals=2,
        lost=[(1, 0)],
        probabilities=True,
        attributes={"body_length": 41.5},
    )

    table = _convert(
        export.trajectories,
        identity_probability=True,
        body_length=True,
        keep_empty_frames=False,
    )

    assert list(table.columns)[-2:] == ["id_prob", "tracker_body_length"]
    assert len(table) == 7
    assert _column(table, "tracker_body_length").tolist() == [41.5] * 7


def test_no_body_length_is_written_unless_asked(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"body_length": 41.5})

    assert "tracker_body_length" not in _convert(export.trajectories).columns


def test_a_body_length_without_the_attribute_is_refused_naming_what_the_file_holds(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"frames_per_second": 28})

    with pytest.raises(
        ValueError,
        match=rf"{_shown(export.trajectories)}.*body_length.*attribute.*"
        r"It holds: frames_per_second",
    ):
        _ = _convert(export.trajectories, body_length=True)


def test_a_body_length_of_a_file_with_no_attributes_says_it_holds_none(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(tmp_path)

    with pytest.raises(ValueError, match=r"It holds: no attributes"):
        _ = _convert(export.trajectories, body_length=True)


@pytest.mark.parametrize(
    ("stored", "shown", "rule"),
    [
        (float("nan"), "nan", "a finite number"),
        (float("inf"), "inf", "a finite number"),
        (np.bytes_(b"57"), "b'57'", "a number"),
        (np.array([57.0, 58.0]), r"\[57\. 58\.\]", "a number"),
    ],
    ids=["nan", "infinity", "string", "array"],
)
def test_a_body_length_that_is_not_a_finite_number_is_refused_naming_it(
    tmp_path: Path, stored: object, shown: str, rule: str
) -> None:
    export = write_idtrackerai_h5(tmp_path, attributes={"body_length": stored})

    with pytest.raises(
        ValueError,
        match=rf"{_shown(export.trajectories)}.*body_length is {shown}.*{rule}",
    ):
        _ = _convert(export.trajectories, body_length=True)


def test_the_body_length_is_a_scalable_length_and_id_prob_is_not(
    tmp_path: Path,
) -> None:
    export = write_idtrackerai_h5(
        tmp_path, probabilities=True, attributes={"body_length": 41.5}
    )

    table = _convert(export.trajectories, identity_probability=True, body_length=True)

    assert scalable_columns(list(table.columns)) == ["X", "Y", "tracker_body_length"]


# --- a layout the converter has not seen -----------------------------------------


def test_a_file_that_is_not_hdf5_is_refused_naming_it(tmp_path: Path) -> None:
    path = tmp_path / "trajectories.h5"
    _ = path.write_bytes(b"x1,y1\n1,2\n")

    with pytest.raises(ValueError, match=rf"{_shown(path)}: not an HDF5 file"):
        _ = _convert(path)


def test_a_file_without_trajectories_is_refused_naming_its_members(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path / "trajectories.h5", positions=np.zeros((3, 2, 2)))

    with pytest.raises(
        ValueError,
        match=rf"{_shown(path)}: the file has no 'trajectories' dataset. "
        "It holds: positions",
    ):
        _ = _convert(path)


def test_trajectories_that_are_a_group_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "trajectories.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_group("trajectories")

    with pytest.raises(UnsafeRawFileError, match="is not a dataset"):
        _ = _convert(path)


@pytest.mark.parametrize(
    "shape",
    [(5, 2), (5, 2, 3), (5, 2, 2, 1), (0, 2, 2), (5, 0, 2)],
    ids=["two_axes", "three_columns", "four_axes", "no_frame", "no_animal"],
)
def test_trajectories_of_another_shape_are_refused_naming_it(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    path = _write(tmp_path / "trajectories.h5", trajectories=np.zeros(shape))

    with pytest.raises(
        ValueError,
        match=rf"{_shown(path)}: trajectories has shape {re.escape(str(shape))}, "
        r"expected \(frames, animals, 2\)",
    ):
        _ = _convert(path)


@pytest.mark.parametrize(
    "values",
    [np.zeros((3, 2, 2), dtype=complex), np.full((3, 2, 2), b"a")],
    ids=["complex", "text"],
)
def test_trajectories_that_are_not_real_numbers_are_refused(
    tmp_path: Path, values: npt.NDArray[np.generic]
) -> None:
    path = _write(tmp_path / "trajectories.h5", trajectories=values)

    with pytest.raises(
        ValueError, match=rf"{_shown(path)}: trajectories holds .*values"
    ):
        _ = _convert(path)


def test_integer_trajectories_are_read_as_floats(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "trajectories.h5",
        trajectories=np.arange(12, dtype=np.int32).reshape(3, 2, 2),
    )

    table = _convert(path)

    assert table["X"].dtype == np.float64
    assert _column(table, "X").tolist() == [0, 2, 4, 6, 8, 10]


def test_a_soft_link_in_place_of_trajectories_is_refused(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path)
    with h5py.File(export.trajectories, "a") as handle:
        _ = handle.create_dataset("elsewhere", data=np.zeros((2, 2, 2)))
        del handle["trajectories"]
        handle["trajectories"] = h5py.SoftLink("/elsewhere")

    with pytest.raises(UnsafeRawFileError, match="soft link"):
        _ = _convert(export.trajectories)


def test_a_file_past_the_limit_is_refused_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=100, animals=3)
    monkeypatch.setenv(LIMIT_VARIABLE, "1000")

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = _convert(export.trajectories)


# --- frames read ------------------------------------------------------------------


def test_frames_read_is_the_stored_frame_count(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, frames=9, lost=[(8, 0), (8, 1), (8, 2)])

    assert IdTrackerAiH5Converter().frames_read(export.trajectories) == 9


def test_frames_read_refuses_what_convert_refuses(tmp_path: Path) -> None:
    path = _write(tmp_path / "trajectories.h5", positions=np.zeros((3, 2, 2)))

    with pytest.raises(ValueError, match="the file has no 'trajectories' dataset"):
        _ = IdTrackerAiH5Converter().frames_read(path)


def test_frames_read_refuses_a_file_that_is_not_hdf5(tmp_path: Path) -> None:
    path = tmp_path / "trajectories.h5"
    _ = path.write_bytes(b"not hdf5")

    with pytest.raises(ValueError, match=r"not an HDF5 file"):
        _ = IdTrackerAiH5Converter().frames_read(path)


# --- companions and identity -------------------------------------------------------


def test_the_file_has_no_companions(tmp_path: Path) -> None:
    export = write_idtrackerai_h5(tmp_path, probabilities=True)
    _ = write_idtrackerai_csv(tmp_path, probabilities=True, attributes={})

    assert IdTrackerAiH5Converter().companion_files(export.trajectories) == ()


def test_options_leave_the_identity_at_their_defaults() -> None:
    assert IdTrackerAiH5Params().identity_dump() == {}
    dumped = IdTrackerAiH5Params(
        keep_empty_frames=False, identity_probability=True, body_length=True
    ).identity_dump()
    assert dumped == {
        "keep_empty_frames": False,
        "identity_probability": True,
        "body_length": True,
    }


# --- a scan -------------------------------------------------------------------------


def test_a_scan_converts_a_session_per_folder_and_records_its_frames(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path.resolve())
    for session, frames in (("a", 6), ("b", 8)):
        _ = write_idtrackerai_h5(
            ds.base_dir / "raw" / f"session_{session}" / "trajectories",
            frames=frames,
            animals=2,
            attributes={"frames_per_second": 29},
        )
    ds.add_scan_source(
        TracksScanSource(
            id="export",
            path=str(ds.base_dir / "raw"),
            patterns=("trajectories.h5",),
            src_format="idtrackerai_h5",
            sequence_path_pattern=r"^session_([^/]+)/",
        )
    )

    _ = ds.scan_tracks()

    rows = {row["sequence"]: row for row in ds.read_tracks_raw_index()}
    assert sorted(rows) == ["a", "b"]
    assert all(companions_of(row) == () for row in rows.values())

    outcome = ds.convert_all_tracks()

    assert (outcome.converted, outcome.failed) == (2, 0)
    index = read_tracks_index(ds)
    assert {
        str(row["sequence"]): read_frames_read(row) for _, row in index.iterrows()
    } == {"a": 6, "b": 8}
    table = ds.load_tracks("", "b")
    assert len(table) == 8 * 2
    _timed_at(table, 29.0)
