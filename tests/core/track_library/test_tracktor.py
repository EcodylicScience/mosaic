"""The Tracktor converters: a corrected ``.tsv`` and a raw ``.csv`` of one arena.

The release times each frame with a ``seconds_total`` column and drops frames, so
no frame rate gives a frame's time. These tests pin that the converted ``time`` is
that column, whatever rate the caller or the dataset knows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library import SpeedAngvel
from mosaic.core.length_columns import scalable_columns
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.schema import ensure_track_schema
from mosaic.core.scope import Scope
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    FrameRateUnknownError,
    TimedTrackConvertParams,
)
from mosaic.core.track_library.tracktor import (
    CARRIED_COLUMNS,
    CORRECTED_SUFFIX,
    RAW_SUFFIX,
    Carry,
    TracktorParams,
    TracktorRawParams,
    TracktorRawCsvConverter,
    TracktorTsvConverter,
    corrected_sibling,
    raw_sibling,
)
from tests.helpers import (
    TRACKTOR_STEM,
    TracktorRecording,
    result_outputs,
    tracktor_dataset,
    write_tracktor_recording,
)

HINTS = EntryHints(group="", sequence="arena")


def _recording(
    tmp_path: Path,
    *,
    frames: int = 80,
    flies: int = 6,
    first_frame: int = 3,
    write_tsv: bool = True,
    missing_position: tuple[int, int] | None = None,
) -> TracktorRecording:
    return write_tracktor_recording(
        tmp_path,
        frames=frames,
        flies=flies,
        first_frame=first_frame,
        write_tsv=write_tsv,
        missing_position=missing_position,
    )


def _tsv(path: Path, hints: EntryHints = HINTS, **params: object) -> pd.DataFrame:
    return TracktorTsvConverter().convert(
        path, TracktorParams.from_overrides(dict(params)), hints
    )


def _csv(path: Path, hints: EntryHints = HINTS, **params: object) -> pd.DataFrame:
    return TracktorRawCsvConverter().convert(
        path, TracktorRawParams.from_overrides(dict(params)), hints
    )


def _blank_raw_position(path: Path, frame: int, fly: int) -> None:
    """Write ``NA`` for the position of *fly* at *frame* in the raw table *path*."""
    prefix = f"{frame}.0,"
    suffix = f",Fly{fly},"
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        if line.startswith(prefix) and suffix in line:
            cells = line.split(",")
            cells[1] = "NA"
            cells[2] = "NA"
            lines[number] = ",".join(cells)
            break
    else:
        message = f"{path} has no row for frame {frame} and fly {fly}"
        raise AssertionError(message)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _positions(table: pd.DataFrame, fly: int) -> npt.NDArray[np.float64]:
    rows = table[table["id"] == fly]
    return rows[["X", "Y"]].to_numpy(dtype=np.float64)


# --- registration -------------------------------------------------------------


def test_the_two_formats_declare_pixels_and_what_their_ids_mean() -> None:
    corrected = TRACK_CONVERTERS["tracktor_corrected_tsv"]
    raw = TRACK_CONVERTERS["tracktor_raw_csv"]

    assert corrected is TracktorTsvConverter
    assert raw is TracktorRawCsvConverter
    for converter in (corrected, raw):
        assert converter.output_schema == "mosaic_v1"
        assert not converter.enumerable
        assert not converter.merges_per_sequence
    assert corrected.carries_tracklets is True
    assert raw.carries_tracklets is False


def test_only_the_raw_format_names_the_format_its_corrections_are_promoted_as() -> None:
    assert TracktorRawCsvConverter.correction_format == "tracktor_corrected_tsv"
    assert TracktorTsvConverter.correction_format is None


def test_the_params_carry_no_frame_rate() -> None:
    assert not issubclass(TracktorParams, TimedTrackConvertParams)
    assert set(TracktorParams.model_fields) == {
        "strict_schema",
        "first_frame",
        "keep_empty_frames",
        "carry",
    }
    assert TracktorParams().first_frame == 62
    assert TracktorParams().keep_empty_frames is False
    assert TracktorParams().carry == []


def test_a_negative_first_frame_is_refused() -> None:
    with pytest.raises(ValidationError):
        TracktorParams(first_frame=-1)


def test_the_first_frame_is_part_of_the_recipe() -> None:
    default = TracktorParams().identity_dump()

    assert default == {"first_frame": 62}
    assert TracktorParams(first_frame=3).identity_dump() == {"first_frame": 3}


# --- the corrected table ------------------------------------------------------


def test_the_corrected_table_validates_as_mosaic_v1(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv)
    _, report = ensure_track_schema(
        table, "mosaic_v1", strict=True, source=str(recording.tsv)
    )

    assert report["missing_required"] == []
    assert report["forbidden_present"] == []


def test_frames_before_the_first_frame_are_dropped(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv)

    assert table["frame"].min() == 61
    assert table["frame"].max() == recording.frames.max() - 1
    assert len(table) == (recording.frames >= 62).sum() * 6


def test_the_releases_first_frame_converts_to_frame_zero(tmp_path: Path) -> None:
    recording = _recording(tmp_path, first_frame=1)
    assert recording.seconds[0] == 0.0

    for table in (
        _tsv(recording.tsv, first_frame=0),
        _csv(recording.csv, first_frame=0),
    ):
        first = table[table["frame"] == 0]
        assert len(first) == 6
        assert (first["time"] == 0.0).all()
        np.testing.assert_array_equal(
            np.unique(table["frame"].to_numpy()), recording.frames - 1
        )


def test_first_frame_counts_in_the_releases_numbering(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    for table in (_tsv(recording.tsv), _csv(recording.csv)):
        assert table["frame"].min() == 61
        assert table["frame"].max() == recording.frames.max() - 1
    kept = _tsv(recording.tsv, first_frame=63)
    assert kept["frame"].min() == 62


def test_a_frame_numbered_below_the_releases_first_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path, first_frame=0)

    with pytest.raises(ValueError, match="numbers its frames from 1"):
        _ = _tsv(recording.tsv, first_frame=0)


def test_first_frame_states_the_axis_it_reads() -> None:
    schema = TracktorParams.model_json_schema()
    description = str(schema["properties"]["first_frame"]["description"])

    assert "release's numbering" in description
    assert "starts at 1" in description


def test_both_formats_are_at_version_0_2() -> None:
    assert TracktorTsvConverter.version == "0.2"
    assert TracktorRawCsvConverter.version == "0.2"


def test_a_lower_first_frame_keeps_the_frames_the_release_advises_against(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=3)

    assert table["frame"].min() == 2
    assert len(table) == len(recording.frames) * 6


def test_ids_are_the_fly_numbers_and_follow_the_animals(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=3)

    assert sorted(set(table["id"])) == [1, 2, 3, 4, 5, 6]
    for fly in range(1, 7):
        np.testing.assert_allclose(
            _positions(table, fly), recording.corrected[:, fly - 1], atol=1e-9
        )


def test_rows_are_sorted_by_frame_then_id_and_carry_the_hints(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, hints=EntryHints(group="g", sequence="s"))

    assert list(table["id"]) == [1, 2, 3, 4, 5, 6] * table["frame"].nunique()
    assert table["frame"].is_monotonic_increasing
    assert set(table["group"]) == {"g"}
    assert set(table["sequence"]) == {"s"}


def test_the_sequence_falls_back_to_the_recording_name(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, hints=EntryHints())

    assert set(table["sequence"]) == {TRACKTOR_STEM}
    assert set(table["group"]) == {""}


def test_a_row_without_a_position_has_no_row(tmp_path: Path) -> None:
    recording = _recording(tmp_path, missing_position=(70, 3))

    table = _tsv(recording.tsv)

    frame_70 = table[table["frame"] == 69]
    assert sorted(frame_70["id"]) == [1, 2, 4, 5, 6]
    assert len(table) == (recording.frames >= 62).sum() * 6 - 1


def _assert_every_row_kept_with_the_missing_one_empty(
    kept: pd.DataFrame,
    default: pd.DataFrame,
    recording: TracktorRecording,
) -> None:
    """*kept* holds each ``(frame, id)`` once, with NaN where (release frame 70, fly 3) has no position."""
    assert len(kept) == (recording.frames >= 62).sum() * 6
    assert not kept.duplicated(["frame", "id"]).any()
    missing = kept[(kept["frame"] == 69) & (kept["id"] == 3)]
    assert len(missing) == 1
    assert missing["X"].isna().all()
    assert missing["Y"].isna().all()
    neighbor = kept[(kept["frame"] == 69) & (kept["id"] == 4)]
    assert missing["time"].iloc[0] == neighbor["time"].iloc[0]
    assert missing["stimuli"].iloc[0] == neighbor["stimuli"].iloc[0]
    others = kept[~((kept["frame"] == 69) & (kept["id"] == 3))]
    pd.testing.assert_frame_equal(
        others.reset_index(drop=True), default.reset_index(drop=True)
    )


def test_keep_empty_frames_keeps_a_corrected_row_without_a_position(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, missing_position=(70, 3))

    default = _tsv(recording.tsv)
    kept = _tsv(recording.tsv, keep_empty_frames=True)

    assert len(default) == len(kept) - 1
    _assert_every_row_kept_with_the_missing_one_empty(kept, default, recording)


def test_keep_empty_frames_keeps_a_raw_row_without_a_position(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    _blank_raw_position(recording.csv, 70, 3)

    default = _csv(recording.csv)
    kept = _csv(recording.csv, keep_empty_frames=True)

    assert len(default) == len(kept) - 1
    _assert_every_row_kept_with_the_missing_one_empty(kept, default, recording)


def test_keep_empty_frames_does_not_change_a_file_without_a_missing_position(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    for convert, path in ((_tsv, recording.tsv), (_csv, recording.csv)):
        pd.testing.assert_frame_equal(
            convert(path), convert(path, keep_empty_frames=True)
        )


def test_keep_empty_frames_with_the_first_frame_at_zero_keeps_every_row(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, missing_position=(70, 3))
    _blank_raw_position(recording.csv, 70, 3)

    for convert, path in ((_tsv, recording.tsv), (_csv, recording.csv)):
        table = convert(path, first_frame=0, keep_empty_frames=True)

        assert len(table) == len(recording.frames) * 6
        assert table["frame"].min() == recording.frames.min() - 1
        assert not table.duplicated(["frame", "id"]).any()


def test_keep_empty_frames_still_needs_a_time_for_the_frame(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.startswith("70\t")]
    _ = recording.tsv.write_text("\n".join(kept) + "\n", encoding="utf-8")
    for fly in range(1, 7):
        _blank_raw_position(recording.csv, 70, fly)

    default = _csv(recording.csv)
    assert 69 not in set(default["frame"])
    with pytest.raises(
        ValueError,
        match=r"has frame 70, which its sibling .* lacks, so the frame has no time",
    ):
        _ = _csv(recording.csv, keep_empty_frames=True)


def test_smoothed_and_derived_columns_are_not_carried(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv)

    assert set(table.columns) == {
        "frame",
        "time",
        "id",
        "X",
        "Y",
        "group",
        "sequence",
        "stimuli",
        "strain",
        "sex",
        "n_inds",
        "place",
        "prefix",
    }


# --- time ---------------------------------------------------------------------


def test_time_is_the_seconds_total_column(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=3)

    times = table["time"].to_numpy(dtype=np.float64)
    frames = table["frame"].to_numpy(dtype=np.int64)
    np.testing.assert_allclose(times, np.repeat(recording.seconds, 6))
    np.testing.assert_array_equal(frames, np.repeat(recording.frames - 1, 6))


def test_time_is_not_the_frame_over_a_rate(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=3)

    one_fly = table[table["id"] == 1]
    steps = np.diff(one_fly["time"].to_numpy(dtype=np.float64))
    assert len({round(float(step), 6) for step in steps}) == 3
    for rate in (30.0, 53.0, 60.0):
        assert not np.allclose(
            one_fly["time"].to_numpy(dtype=np.float64),
            one_fly["frame"].to_numpy(dtype=np.float64) / rate,
        )


def test_a_measured_media_rate_does_not_time_the_table(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    without = _tsv(recording.tsv)
    with_rate = _tsv(
        recording.tsv, hints=EntryHints(group="", sequence="arena", fps=25.0)
    )

    pd.testing.assert_frame_equal(without, with_rate)


def test_the_table_records_no_frame_rate_column(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    for table in (_tsv(recording.tsv), _csv(recording.csv)):
        assert "fps" not in table.columns
        assert "frame_rate" not in table.columns


def test_a_dataset_default_rate_does_not_time_the_table(tmp_path: Path) -> None:
    dataset, recording = tracktor_dataset(
        tmp_path / "ds", "tracktor_corrected_tsv", "*_tracked_fixed_final.tsv"
    )
    dataset.meta["fps_default"] = 25.0

    _ = dataset.convert_all_tracks()

    table = dataset.load_tracks("", TRACKTOR_STEM)
    expected = recording.seconds[recording.frames >= 62]
    np.testing.assert_allclose(
        table[table["id"] == 1]["time"].to_numpy(dtype=np.float64), expected
    )
    assert "fps" not in table.columns
    assert "frame_rate" not in table.columns


# --- the per-frame and per-recording columns -----------------------------------


def test_stimuli_is_carried_per_frame_as_the_file_spells_it(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=3)

    stimuli = table["stimuli"].to_numpy(dtype=object).reshape(-1, 6)
    assert (stimuli == stimuli[:, :1]).all()
    assert tuple(stimuli[:, 0].tolist()) == recording.stimuli
    assert set(table["stimuli"]) == {"Y", "N"}


def test_the_recording_columns_are_constant_text_from_the_file(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv)

    assert set(table["strain"]) == {"DGRP101"}
    assert set(table["sex"]) == {"female"}
    assert set(table["n_inds"]) == {"6"}
    assert set(table["place"]) == {"no12"}
    assert set(table["prefix"]) == {"20211117111002"}


def test_a_column_that_changes_within_a_file_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    column = header.index("strain")
    cells = lines[5].split("\t")
    cells[column] = "DGRP102"
    lines[5] = "\t".join(cells)
    _ = recording.tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="strain"):
        _ = _tsv(recording.tsv)


def test_two_times_for_one_frame_are_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    column = header.index("seconds_total")
    cells = lines[2].split("\t")
    cells[column] = "99.000000"
    lines[2] = "\t".join(cells)
    _ = recording.tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="seconds_total"):
        _ = _tsv(recording.tsv, first_frame=3)


def test_a_fly_id_that_is_not_a_fly_number_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path, flies=2)
    text = recording.tsv.read_text(encoding="utf-8").replace("Fly2", "Bee2")
    _ = recording.tsv.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="Bee2"):
        _ = _tsv(recording.tsv)


def test_a_file_with_no_frame_at_or_after_the_first_frame_converts_to_no_rows(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, frames=20)

    table = _tsv(recording.tsv)

    assert len(table) == 0
    assert {"frame", "time", "id", "X", "Y", "group", "sequence"} <= set(table.columns)


# --- carried columns -----------------------------------------------------------

CARRIED_NUMBERS = [
    column
    for column, rule in CARRIED_COLUMNS.items()
    if rule.read_from == "corrected" and rule.kind != "label"
]
CARRIED_LABELS = [
    column
    for column, rule in CARRIED_COLUMNS.items()
    if rule.read_from == "corrected" and rule.kind == "label"
]
CARRIED_CENTERS = [
    column for column, rule in CARRIED_COLUMNS.items() if rule.read_from == "raw"
]
SMOOTHED = ["pos_x_wma", "pos_y_wma", "travelled_dist_diff", "angle_diff_based"]


def _file_numbers(path: Path, column: str) -> npt.NDArray[np.float64]:
    """*column* of the corrected table *path* as the file spells it, ``NA`` as NaN."""
    table = pd.read_csv(path, sep="\t", usecols=[column], na_values=["NA"])
    return table[column].to_numpy(dtype=np.float64)


def _file_texts(path: Path, column: str) -> set[str]:
    """The distinct values of *column* in the corrected table *path*, as text."""
    table = pd.read_csv(
        path, sep="\t", usecols=[column], dtype=str, keep_default_na=False
    )
    return set(table[column])


def _carry(*columns: str) -> list[dict[str, str]]:
    return [{"column": column} for column in columns]


def _drop_column(path: Path, column: str) -> None:
    """Rewrite the corrected table *path* without *column*."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    _ = table.drop(columns=[column]).to_csv(path, sep="\t", index=False)


def test_every_carried_column_is_covered_by_a_case() -> None:
    assert {"seconds_diff", *SMOOTHED} <= set(CARRIED_NUMBERS)
    assert {"age", "N"} <= set(CARRIED_LABELS)
    assert set(CARRIED_CENTERS) == {"center_x", "center_y"}


@pytest.mark.parametrize("column", CARRIED_NUMBERS)
def test_a_carried_number_is_the_files_value_as_float64(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=0, carry=_carry(column))

    assert table[column].dtype == np.float64
    np.testing.assert_array_equal(
        table[column].to_numpy(dtype=np.float64), _file_numbers(recording.tsv, column)
    )
    assert np.isfinite(table[column].to_numpy(dtype=np.float64)).any()


@pytest.mark.parametrize("column", SMOOTHED)
def test_a_smoothed_column_is_nan_before_frame_62_and_not_after(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=0, carry=_carry(column))

    before = table["frame"] < 61
    assert before.any()
    assert table.loc[before, column].isna().all()
    assert table.loc[~before, column].notna().all()


@pytest.mark.parametrize("column", CARRIED_LABELS)
def test_a_carried_label_is_the_files_one_text_value(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=0, carry=_carry(column))

    assert set(table[column]) == _file_texts(recording.tsv, column)
    assert all(isinstance(value, str) for value in table[column])


def test_carried_columns_leave_the_default_columns_as_they_are(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    default = _tsv(recording.tsv)
    carried = _tsv(recording.tsv, carry=_carry(*CARRIED_NUMBERS, *CARRIED_LABELS))

    assert list(carried.columns) == [
        *default.columns,
        *CARRIED_NUMBERS,
        *CARRIED_LABELS,
    ]
    pd.testing.assert_frame_equal(carried[list(default.columns)], default)


def test_a_rename_writes_the_column_under_the_new_name(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(
        recording.tsv,
        first_frame=0,
        carry=[
            {"column": "travelled_dist_diff", "name": "segment_length"},
            {"column": "age", "name": "fly_age"},
        ],
    )

    assert "travelled_dist_diff" not in table.columns
    assert "age" not in table.columns
    np.testing.assert_array_equal(
        table["segment_length"].to_numpy(dtype=np.float64),
        _file_numbers(recording.tsv, "travelled_dist_diff"),
    )
    assert set(table["fly_age"]) == _file_texts(recording.tsv, "age")


def test_an_angle_is_accepted_under_a_name_that_scale_to_cm_leaves_alone(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    table = _tsv(
        recording.tsv,
        first_frame=0,
        carry=[{"column": "angle_diff_based", "name": "tracktor_heading_rad"}],
    )

    np.testing.assert_array_equal(
        table["tracktor_heading_rad"].to_numpy(dtype=np.float64),
        _file_numbers(recording.tsv, "angle_diff_based"),
    )


def test_the_output_columns_follow_the_order_of_carry(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    default = list(_tsv(recording.tsv).columns)

    forward = _tsv(recording.tsv, carry=_carry("age", "seconds_diff", "pos_x_wma"))
    backward = _tsv(recording.tsv, carry=_carry("pos_x_wma", "seconds_diff", "age"))

    assert list(forward.columns) == [*default, "age", "seconds_diff", "pos_x_wma"]
    assert list(backward.columns) == [*default, "pos_x_wma", "seconds_diff", "age"]


def test_a_kept_row_without_a_position_carries_the_files_values(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, missing_position=(70, 3))
    carry = _carry("pos_x_wma", "seconds_diff", "age")
    file = pd.read_csv(recording.tsv, sep="\t", na_values=["NA"])
    recorded = file[(file["frame"] == 70) & (file["id"] == "Fly3")]
    assert len(recorded) == 1
    assert np.isfinite(recorded["pos_x_wma"].iloc[0])

    default = _tsv(recording.tsv, carry=carry)
    kept = _tsv(recording.tsv, keep_empty_frames=True, carry=carry)

    assert len(kept) == len(default) + 1
    row = kept[(kept["frame"] == 69) & (kept["id"] == 3)]
    assert len(row) == 1
    assert row["X"].isna().all()
    assert row["pos_x_wma"].iloc[0] == recorded["pos_x_wma"].iloc[0]
    assert row["seconds_diff"].iloc[0] == recorded["seconds_diff"].iloc[0]
    assert row["age"].iloc[0] == str(recorded["age"].iloc[0])
    others = kept[~((kept["frame"] == 69) & (kept["id"] == 3))]
    pd.testing.assert_frame_equal(
        others.reset_index(drop=True), default.reset_index(drop=True)
    )


def test_a_carried_number_follows_the_rows_the_positions_keep(tmp_path: Path) -> None:
    recording = _recording(tmp_path, missing_position=(70, 3))

    table = _tsv(recording.tsv, carry=_carry("pos_x_wma"))

    file = pd.read_csv(recording.tsv, sep="\t", na_values=["NA"])
    file = file[(file["frame"] >= 62) & file["pos_x"].notna()]
    assert len(table) == len(file)
    np.testing.assert_array_equal(
        table["pos_x_wma"].to_numpy(dtype=np.float64),
        file["pos_x_wma"].to_numpy(dtype=np.float64),
    )


def test_a_carried_number_follows_the_row_order_of_the_positions(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    shuffled = [lines[0], *reversed(lines[1:])]
    _ = recording.tsv.write_text("\n".join(shuffled) + "\n", encoding="utf-8")

    table = _tsv(recording.tsv, carry=_carry("pos_x_wma", "seconds_diff"))

    assert table["frame"].is_monotonic_increasing
    file = pd.read_csv(recording.tsv, sep="\t", na_values=["NA"])
    file["fly"] = file["id"].str.removeprefix("Fly").astype(int)
    file["frame"] -= 1
    joined = table.merge(file, left_on=["frame", "id"], right_on=["frame", "fly"])
    assert len(joined) == len(table)
    for column in ("pos_x_wma", "seconds_diff"):
        np.testing.assert_array_equal(
            joined[f"{column}_x"].to_numpy(dtype=np.float64),
            joined[f"{column}_y"].to_numpy(dtype=np.float64),
        )


def test_a_carry_entry_fills_its_name_from_the_table() -> None:
    for column, rule in CARRIED_COLUMNS.items():
        assert Carry(column=column).name == rule.written_as
        assert Carry.model_validate({"column": column, "name": None}).name == (
            rule.written_as
        )
    params = TracktorParams.from_overrides({"carry": _carry("age")})
    assert params.identity_dump()["carry"] == [{"column": "age", "name": "age"}]


def test_the_lengths_of_the_table_are_the_columns_scale_to_cm_scales() -> None:
    for column, rule in CARRIED_COLUMNS.items():
        scaled = scalable_columns([rule.written_as]) == [rule.written_as]
        assert scaled == (rule.kind == "length"), column


def test_a_column_outside_the_table_is_refused() -> None:
    with pytest.raises(
        ValidationError, match="which is not a column that can be carried"
    ) as raised:
        _ = TracktorParams.from_overrides({"carry": _carry("frame")})

    assert raised.value.error_count() == 1
    for column in CARRIED_COLUMNS:
        assert column in str(raised.value)


def test_a_carry_entry_that_is_not_a_mapping_is_refused() -> None:
    with pytest.raises(ValidationError, match="Input should be a valid dictionary"):
        _ = TracktorParams.from_overrides({"carry": ["age"]})


def test_an_empty_name_is_refused() -> None:
    with pytest.raises(
        ValidationError,
        match="an empty name, and a carried column is written under a non-empty name",
    ):
        _ = TracktorParams.from_overrides({"carry": [{"column": "age", "name": ""}]})


@pytest.mark.parametrize("name", ["time", "arena"])
def test_a_standard_column_is_refused_as_a_name(name: str) -> None:
    with pytest.raises(
        ValidationError, match=f"as '{name}', which is a standard column"
    ):
        _ = TracktorParams.from_overrides({"carry": [{"column": "age", "name": name}]})


def test_a_derived_quantity_is_refused_as_a_name() -> None:
    with pytest.raises(
        ValidationError,
        match="as 'ANGLE', which is one of the derived quantities that features compute",
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "angle_diff_based", "name": "ANGLE"}]}
        )


@pytest.mark.parametrize("name", ["stimuli", "strain"])
def test_a_column_the_converter_writes_is_refused_as_a_name(name: str) -> None:
    with pytest.raises(
        ValidationError, match=f"as '{name}', which the converter already writes"
    ):
        _ = TracktorParams.from_overrides({"carry": [{"column": "age", "name": name}]})


@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        ("poseX0", "poseX"),
        ("poseY12", "poseY"),
        ("poseZ0", "poseZ"),
        ("poseP3", "poseP"),
    ],
)
def test_a_keypoint_column_is_refused_as_a_name(name: str, prefix: str) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            f"carry writes column 'pos_x_wma' as '{name}', which starts with "
            f"'{prefix}', the prefix of a keypoint column, and a carried column "
            "is not a keypoint"
        ),
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "pos_x_wma", "name": name}]}
        )


@pytest.mark.parametrize(
    ("name", "prefix"),
    [("bbox_x", "bbox_"), ("midline_x", "midline_"), ("midline_length", "midline_")],
)
def test_a_point_set_column_is_refused_as_a_name(name: str, prefix: str) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            f"carry writes column 'pos_x_wma' as '{name}', which starts with "
            f"'{prefix}', the prefix of a point-set column, and a carried column "
            "is one recorded value, not a set of points"
        ),
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "pos_x_wma", "name": name}]}
        )


@pytest.mark.parametrize("name", ["X#smooth", "pos_x_wma#wma"])
def test_a_suffixed_column_is_refused_as_a_name(name: str) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            f"carry writes column 'pos_x_wma' as '{name}', which contains '#', "
            "the mark of a variant of a quantity that a tracker measures, and a "
            "carried column is written under a name without one"
        ),
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "pos_x_wma", "name": name}]}
        )


def test_a_point_name_is_refused_for_a_column_of_any_kind() -> None:
    with pytest.raises(ValidationError, match="the prefix of a keypoint column"):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "angle_diff_based", "name": "poseX0"}]}
        )


@pytest.mark.parametrize(
    ("column", "name"),
    [
        ("center_x", "arena_center_x"),
        ("center_y", "arena_center_y"),
        ("pos_x_wma", "pos_x_wma"),
        ("pos_y_wma", "pos_y_wma"),
        ("travelled_dist_diff", "travelled_dist_diff"),
        ("travelled_dist_diff", "segment_length"),
    ],
)
def test_a_length_name_that_is_no_point_family_is_accepted(
    column: str, name: str
) -> None:
    params = TracktorParams.from_overrides(
        {"carry": [{"column": column, "name": name}]}
    )

    assert params.carry[0].output_name == name


def test_two_entries_writing_one_name_are_refused() -> None:
    with pytest.raises(ValidationError, match="and two columns cannot share a name"):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "age", "name": "N"}, {"column": "N"}]}
        )


def test_a_column_carried_twice_is_refused() -> None:
    with pytest.raises(
        ValidationError,
        match="carry lists column 'age' twice, and a column is carried once",
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "age"}, {"column": "age", "name": "years"}]}
        )


def test_a_length_renamed_to_a_name_scale_to_cm_leaves_alone_is_refused() -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "'pos_x_wma', a length in pixels, as 'smoothed_x', which scale-to-cm "
            "does not scale, and a length must be written under a name it scales"
        ),
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "pos_x_wma", "name": "smoothed_x"}]}
        )


def test_an_angle_renamed_to_a_name_scale_to_cm_scales_is_refused() -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "'angle_diff_based', an angle, as 'speed', which scale-to-cm scales as "
            "a length, and only a length may be written under such a name"
        ),
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "angle_diff_based", "name": "speed"}]}
        )


def test_a_carried_label_that_changes_within_a_file_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    column = lines[0].split("\t").index("age")
    cells = lines[5].split("\t")
    cells[column] = "9to9"
    lines[5] = "\t".join(cells)
    _ = recording.tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert len(_tsv(recording.tsv)) > 0
    with pytest.raises(
        ValueError, match="age takes more than one value, .* one file is one recording"
    ):
        _ = _tsv(recording.tsv, carry=_carry("age"))


def test_a_file_without_a_carried_column_is_refused_naming_it(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    _drop_column(recording.tsv, "seconds_diff")

    assert len(_tsv(recording.tsv)) > 0
    with pytest.raises(ValueError, match="has no column 'seconds_diff'") as raised:
        _ = _tsv(recording.tsv, carry=_carry("seconds_diff"))

    assert str(recording.tsv) in str(raised.value)


def test_a_file_without_the_smoothed_columns_converts_when_none_is_asked(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    for column in SMOOTHED:
        _drop_column(recording.tsv, column)

    table = _tsv(recording.tsv)

    assert len(table) > 0
    assert not set(SMOOTHED) & set(table.columns)


def test_the_raw_format_refuses_a_carried_column() -> None:
    assert TracktorRawCsvConverter.Params is TracktorRawParams
    assert TracktorParams.from_overrides({"carry": _carry("age")}).carry
    assert TracktorRawParams().carry == []
    assert TracktorRawParams.from_overrides({"carry": []}).carry == []

    with pytest.raises(
        ValidationError,
        match=(
            r"tracktor_raw_csv does not carry columns \(age\): its ids swap between "
            "animals.* tracktor_corrected_tsv"
        ),
    ):
        _ = TracktorRawParams.from_overrides({"carry": _carry("age")})


# --- the arena center, read from the raw table ----------------------------------

CENTER_VALUES = {"center_x": 85.0, "center_y": 88.0}
"""What the helper's raw table records on every row, by source column."""


def _rewrite_raw_centers(path: Path, column: str, values: list[str]) -> None:
    """Replace *column* of the raw table *path*, row by row, cycling through *values*."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table[column] = [values[row % len(values)] for row in range(len(table))]
    _ = table.to_csv(path, index=False)


def _carry_centers(path: Path, *columns: str) -> pd.DataFrame:
    return _tsv(path, first_frame=0, carry=_carry(*columns))


@pytest.mark.parametrize("column", CARRIED_CENTERS)
def test_a_center_is_the_raw_tables_one_value_on_every_row_as_float64(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)
    written = CARRIED_COLUMNS[column].written_as

    table = _carry_centers(recording.tsv, column)

    assert written == f"arena_{column}"
    assert table[written].dtype == np.float64
    assert len(table) == len(recording.frames) * 6
    assert (table[written] == CENTER_VALUES[column]).all()
    assert column not in table.columns


def test_both_centers_are_written_in_the_order_of_carry(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    default = list(_tsv(recording.tsv).columns)

    table = _tsv(recording.tsv, carry=_carry("center_y", "age", "center_x"))

    assert list(table.columns) == [*default, "arena_center_y", "age", "arena_center_x"]
    assert (table["arena_center_x"] == 85.0).all()
    assert (table["arena_center_y"] == 88.0).all()


def test_a_center_is_written_on_the_rows_a_kept_position_less_row_adds(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, missing_position=(70, 2))

    table = _tsv(recording.tsv, keep_empty_frames=True, carry=_carry("center_x"))

    assert len(table) == (len(recording.frames) - (62 - 3)) * 6
    assert (table["arena_center_x"] == 85.0).all()


def test_a_center_with_no_row_to_follow_is_an_empty_column(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(recording.tsv, first_frame=10_000, carry=_carry("center_x"))

    assert len(table) == 0
    assert "arena_center_x" in table.columns


def test_a_center_renamed_to_another_length_name_is_accepted(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(
        recording.tsv,
        carry=[{"column": "center_x", "name": "segment_length"}],
    )

    assert "arena_center_x" not in table.columns
    assert (table["segment_length"] == 85.0).all()


def test_a_center_renamed_to_a_name_scale_to_cm_leaves_alone_is_refused() -> None:
    with pytest.raises(
        ValidationError,
        match="which scale-to-cm does not scale, and a length must be written",
    ):
        _ = TracktorParams.from_overrides(
            {"carry": [{"column": "center_x", "name": "arena_origin"}]}
        )


def test_a_center_without_its_raw_table_is_refused_naming_it(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    recording.csv.unlink()

    assert len(_tsv(recording.tsv)) > 0
    with pytest.raises(ValueError, match="which is read from the raw table") as raised:
        _ = _carry_centers(recording.tsv, "center_x")

    message = str(raised.value)
    assert str(recording.csv) in message
    assert "center_x" in message
    assert "absent" in message


def test_a_center_of_a_name_without_the_corrected_ending_is_refused_naming_the_rule(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    renamed = recording.tsv.with_name("corrected.rev3")
    _ = recording.tsv.rename(renamed)

    assert len(_tsv(renamed)) > 0
    with pytest.raises(ValueError, match="which is read from the raw table") as raised:
        _ = _carry_centers(renamed, "center_y")

    message = str(raised.value)
    assert str(renamed) in message
    assert "center_y" in message
    assert f"ends in {CORRECTED_SUFFIX}" in message
    assert "This file's name does not" in message


@pytest.mark.parametrize("column", CARRIED_CENTERS)
def test_a_center_that_changes_on_one_row_is_refused_naming_the_raw_table(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)
    table = pd.read_csv(recording.csv, dtype=str, keep_default_na=False)
    table.loc[len(table) // 2, column] = "86"
    _ = table.to_csv(recording.csv, index=False)

    assert len(_tsv(recording.tsv)) > 0
    with pytest.raises(ValueError, match="must be one finite value") as raised:
        _ = _carry_centers(recording.tsv, column)

    message = str(raised.value)
    assert str(recording.csv) in message
    assert f"{column} holds {sorted([CENTER_VALUES[column], 86.0])}" in message


def test_the_other_center_is_not_checked_when_it_is_not_asked(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    _rewrite_raw_centers(recording.csv, "center_y", ["88", "89"])

    table = _carry_centers(recording.tsv, "center_x")

    assert (table["arena_center_x"] == 85.0).all()


@pytest.mark.parametrize("column", CARRIED_CENTERS)
def test_a_nan_center_is_refused_naming_the_raw_table(
    tmp_path: Path, column: str
) -> None:
    recording = _recording(tmp_path)
    table = pd.read_csv(recording.csv, dtype=str, keep_default_na=False)
    table.loc[3, column] = "NA"
    _ = table.to_csv(recording.csv, index=False)

    with pytest.raises(ValueError, match="must be one finite value") as raised:
        _ = _carry_centers(recording.tsv, column)

    message = str(raised.value)
    assert str(recording.csv) in message
    assert f"{column} holds [{CENTER_VALUES[column]}, nan]" in message


def test_a_center_that_is_nan_throughout_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    _rewrite_raw_centers(recording.csv, "center_x", ["NA"])

    with pytest.raises(ValueError, match="must be one finite value") as raised:
        _ = _carry_centers(recording.tsv, "center_x")

    assert "center_x holds [nan]" in str(raised.value)


def test_an_infinite_center_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    _rewrite_raw_centers(recording.csv, "center_x", ["inf"])

    with pytest.raises(ValueError, match="must be one finite value") as raised:
        _ = _carry_centers(recording.tsv, "center_x")

    assert "center_x holds [inf]" in str(raised.value)


def test_a_raw_table_without_the_center_columns_is_refused_naming_them(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    table = pd.read_csv(recording.csv, dtype=str, keep_default_na=False)
    _ = table.drop(columns=["center_y"]).to_csv(recording.csv, index=False)

    assert len(_carry_centers(recording.tsv, "center_x")) > 0
    with pytest.raises(ValueError, match="has no column 'center_y'") as raised:
        _ = _carry_centers(recording.tsv, "center_y")

    message = str(raised.value)
    assert str(recording.csv) in message
    assert "which carry asks for" in message


def test_a_raw_table_with_no_rows_holds_no_center(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    table = pd.read_csv(recording.csv, dtype=str, keep_default_na=False)
    _ = table.iloc[0:0].to_csv(recording.csv, index=False)

    with pytest.raises(ValueError, match="center_x holds \\[\\]") as raised:
        _ = _carry_centers(recording.tsv, "center_x")

    assert str(recording.csv) in str(raised.value)


def test_a_center_is_read_only_when_it_is_asked_for(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    recording.csv.write_text("garbage\n", encoding="utf-8")

    table = _tsv(recording.tsv, carry=_carry("age"))

    assert len(table) > 0


def test_the_corrected_columns_are_read_beside_a_center(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _tsv(
        recording.tsv,
        first_frame=0,
        carry=_carry("pos_x_wma", "center_x", "age", "center_y"),
    )

    np.testing.assert_array_equal(
        table["pos_x_wma"].to_numpy(dtype=np.float64),
        _file_numbers(recording.tsv, "pos_x_wma"),
    )
    assert set(table["age"]) == _file_texts(recording.tsv, "age")
    assert (table["arena_center_x"] == 85.0).all()
    assert (table["arena_center_y"] == 88.0).all()


def test_a_center_is_scaled_by_scale_to_cm_with_the_other_lengths() -> None:
    names = [CARRIED_COLUMNS[column].written_as for column in CARRIED_CENTERS]

    assert scalable_columns(names) == names


# --- the raw table -------------------------------------------------------------


def test_the_raw_table_keeps_the_trackers_ids_and_takes_time_from_the_sibling(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    table = _csv(recording.csv, first_frame=3)

    for fly in range(1, 7):
        np.testing.assert_allclose(
            _positions(table, fly), recording.raw[:, fly - 1], atol=1e-9
        )
    swapped = table[(table["frame"] >= recording.swap_frame - 1) & (table["id"] == 1)]
    corrected = _tsv(recording.tsv, first_frame=3)
    corrected_two = corrected[
        (corrected["frame"] >= recording.swap_frame - 1) & (corrected["id"] == 2)
    ]
    np.testing.assert_allclose(
        swapped[["X", "Y"]].to_numpy(dtype=np.float64),
        corrected_two[["X", "Y"]].to_numpy(dtype=np.float64),
        atol=0.006,
    )
    for column in ("time", "stimuli", "strain", "sex", "n_inds", "place", "prefix"):
        assert list(table[column]) == list(corrected[column])


def test_the_raw_table_drops_the_same_frames_and_validates(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    table = _csv(recording.csv)
    _, report = ensure_track_schema(
        table, "mosaic_v1", strict=True, source=str(recording.csv)
    )

    assert report["missing_required"] == []
    assert table["frame"].min() == 61
    assert "center_x" not in table.columns


def test_the_raw_table_without_its_sibling_is_refused_and_never_timed_by_a_rate(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, write_tsv=False)

    with pytest.raises(ValueError, match="_tracked_fixed_final.tsv") as raised:
        _ = _csv(recording.csv, hints=EntryHints(group="", sequence="a", fps=60.0))

    assert not isinstance(raised.value, FrameRateUnknownError)
    assert "no time column" in str(raised.value)


def test_a_raw_frame_the_sibling_lacks_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    lines = recording.tsv.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if not line.startswith("70\t")]
    _ = recording.tsv.write_text("\n".join(kept) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="frame 70"):
        _ = _csv(recording.csv)


def test_a_raw_file_that_does_not_end_in_tracked_is_refused(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    renamed = recording.csv.with_name("arena.csv")
    _ = recording.csv.rename(renamed)

    with pytest.raises(ValueError, match="_tracked.csv"):
        _ = _csv(renamed)


# --- companion files -------------------------------------------------------------


def test_the_raw_format_lists_its_corrected_sibling_when_present(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    assert TracktorRawCsvConverter().companion_files(recording.csv) == (recording.tsv,)


def test_the_raw_format_lists_nothing_when_its_sibling_is_absent(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path, write_tsv=False)

    assert TracktorRawCsvConverter().companion_files(recording.csv) == ()


def test_a_raw_name_without_the_raw_ending_lists_nothing(tmp_path: Path) -> None:
    recording = _recording(tmp_path)
    renamed = recording.csv.with_name("arena.csv")
    _ = recording.csv.rename(renamed)

    assert TracktorRawCsvConverter().companion_files(renamed) == ()


def test_the_corrected_format_lists_its_raw_sibling_when_present(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)

    assert TracktorTsvConverter().companion_files(recording.tsv) == (recording.csv,)


def test_the_corrected_format_lists_nothing_when_its_sibling_is_absent(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    recording.csv.unlink()

    assert TracktorTsvConverter().companion_files(recording.tsv) == ()


def test_a_corrected_name_without_the_corrected_ending_lists_nothing(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    renamed = recording.tsv.with_name("arena.tsv")
    _ = recording.tsv.rename(renamed)

    assert TracktorTsvConverter().companion_files(renamed) == ()


def test_the_sibling_rules_map_one_ending_to_the_other(tmp_path: Path) -> None:
    recording = _recording(tmp_path)

    assert corrected_sibling(recording.csv) == recording.tsv
    assert raw_sibling(recording.tsv) == recording.csv
    assert corrected_sibling(recording.tsv) is None
    assert raw_sibling(recording.csv) is None
    assert corrected_sibling(tmp_path / f"arena{RAW_SUFFIX}") == (
        tmp_path / f"arena{CORRECTED_SUFFIX}"
    )


def test_the_raw_conversion_reads_the_file_its_companions_list(
    tmp_path: Path,
) -> None:
    recording = _recording(tmp_path)
    converter = TracktorRawCsvConverter()
    (companion,) = converter.companion_files(recording.csv)
    moved = companion.with_name("moved.tsv")
    _ = companion.rename(moved)

    assert converter.companion_files(recording.csv) == ()
    with pytest.raises(ValueError, match="no time column") as raised:
        _ = _csv(recording.csv)

    assert companion.name in str(raised.value)
    _ = moved.rename(companion)
    assert len(_csv(recording.csv)) > 0


# --- sequence names -------------------------------------------------------------


def test_both_formats_name_a_recording_the_same_way() -> None:
    corrected = TracktorTsvConverter()
    raw = TracktorRawCsvConverter()

    assert corrected.sequence_from_stem(f"{TRACKTOR_STEM}_tracked_fixed_final") == (
        TRACKTOR_STEM
    )
    assert raw.sequence_from_stem(f"{TRACKTOR_STEM}_tracked") == TRACKTOR_STEM
    assert corrected.sequence_from_stem("other") == "other"


# --- a dataset ------------------------------------------------------------------


def test_a_dataset_converts_a_corrected_file_with_no_frame_rate_anywhere(
    tmp_path: Path,
) -> None:
    dataset, recording = tracktor_dataset(
        tmp_path / "ds", "tracktor_corrected_tsv", "*_tracked_fixed_final.tsv"
    )

    _ = dataset.convert_all_tracks()

    index = read_tracks_index(dataset)
    assert len(index) == 1
    row = index.iloc[0]
    assert row["std_format"] == "mosaic_v1"
    assert row["sequence"] == TRACKTOR_STEM
    table = dataset.load_tracks("", TRACKTOR_STEM)
    assert table["frame"].min() == 61
    expected = recording.seconds[recording.frames >= 62]
    np.testing.assert_allclose(
        table[table["id"] == 1]["time"].to_numpy(dtype=np.float64), expected
    )


def test_a_dataset_converts_a_raw_file_beside_its_corrected_sibling(
    tmp_path: Path,
) -> None:
    dataset, _ = tracktor_dataset(tmp_path / "ds", "tracktor_raw_csv", "*_tracked.csv")

    _ = dataset.convert_all_tracks()

    table = dataset.load_tracks("", TRACKTOR_STEM)
    assert len(table) > 0


def test_a_dataset_fails_a_raw_file_without_its_sibling_and_names_it(
    tmp_path: Path,
) -> None:
    dataset, _ = tracktor_dataset(
        tmp_path / "ds", "tracktor_raw_csv", "*_tracked.csv", write_tsv=False
    )

    failures: list[tuple[str, BaseException]] = []
    outcome = dataset.convert_all_tracks(
        on_failure=lambda path, error: failures.append((path, error))
    )

    assert outcome.failed == 1
    assert len(failures) == 1
    assert "_tracked_fixed_final.tsv" in str(failures[0][1])
    assert read_tracks_index(dataset).empty


def test_speed_is_over_the_recorded_time_and_not_a_frame_rate(tmp_path: Path) -> None:
    dataset, recording = tracktor_dataset(
        tmp_path / "ds", "tracktor_corrected_tsv", "*_tracked_fixed_final.tsv"
    )
    _ = dataset.convert_all_tracks()

    result = run_feature(
        dataset, SpeedAngvel(), scope=Scope(entries=[("", TRACKTOR_STEM)])
    )

    (out,) = result_outputs(dataset, result).values()
    one = out[out["id"] == 1].sort_values("frame")
    keep = recording.frames >= 62
    positions = recording.corrected[keep, 0]
    seconds = recording.seconds[keep]
    expected = np.hypot(*np.diff(positions, axis=0).T) / np.diff(seconds)
    np.testing.assert_allclose(
        one["speed"].to_numpy(dtype=np.float64)[1:], expected, rtol=1e-9
    )
