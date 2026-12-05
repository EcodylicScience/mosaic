"""The 3D workflow converters: a CSV and an HDF5 export into ``mosaic_world_v1`` meters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pydantic import ValidationError

from mosaic.core.pipeline.tracks_index import read_frames_read, read_tracks_index
from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    FrameRateUnknownError,
)
from mosaic.core.track_library.safe_load import UnsafeRawFileError
from mosaic.core.track_library.zebrafish_3d_workflow import (
    Zebrafish3dWorkflowConverter,
    Zebrafish3dWorkflowH5Converter,
    Zebrafish3dWorkflowH5Params,
    Zebrafish3dWorkflowParams,
)
from tests.helpers import (
    ZEBRAFISH_3D_DIM_NAMES,
    make_dataset,
    write_zebrafish_3d_csv,
    write_zebrafish_3d_h5,
)

FRAMES = 12
FPS = 140.0


def _convert(
    path: Path,
    *,
    hints: EntryHints | None = None,
    **params: object,
) -> pd.DataFrame:
    overrides: dict[str, object] = {"fps": FPS, **params}
    return Zebrafish3dWorkflowConverter().convert(
        path,
        Zebrafish3dWorkflowParams.from_overrides(overrides),
        hints or EntryHints(group="wt", sequence="day1"),
    )


def _write(
    tmp_path: Path,
    *,
    fish: Sequence[int] = (1, 2),
    parts: Sequence[str] = ("head", "pec", "tail"),
    blank: Sequence[tuple[int, int, str | None]] = (),
) -> tuple[Path, npt.NDArray[np.float64]]:
    path = tmp_path / "zebrafish20240801_1428-pc2.csv"
    values = write_zebrafish_3d_csv(path, FRAMES, fish=fish, parts=parts, blank=blank)
    return path, values


def _pose(
    table: pd.DataFrame, fish_id: int, axis: str, keypoints: int = 3
) -> npt.NDArray[np.float64]:
    rows = table[table["id"] == fish_id]
    return np.column_stack(
        [rows[f"pose{axis}{k}"].to_numpy(dtype=np.float64) for k in range(keypoints)]
    )


# --- registration and the table -----------------------------------------------


def test_the_converter_declares_the_world_schema() -> None:
    converter = TRACK_CONVERTERS["zebrafish_3d_workflow_csv"]

    assert converter is Zebrafish3dWorkflowConverter
    assert converter.output_schema == "mosaic_world_v1"
    assert converter.carries_tracklets is None
    assert not converter.enumerable
    assert not converter.merges_per_sequence


def test_a_converted_table_validates_against_the_world_schema(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    table = _convert(path)
    _, report = ensure_track_schema(
        table, "mosaic_world_v1", strict=True, source=str(path)
    )

    assert report["missing_required"] == []
    assert len(table) == FRAMES * 2
    assert not any(column.startswith("poseP") for column in table.columns)


def test_ids_are_the_fish_numbers_and_keypoints_follow_header_order(
    tmp_path: Path,
) -> None:
    path, values = _write(tmp_path, fish=(3, 7), parts=("tail", "head", "pec"))

    table = _convert(path)

    assert sorted(set(table["id"])) == [3, 7]
    for index, fish in enumerate((3, 7)):
        for axis_index, axis in enumerate("XYZ"):
            np.testing.assert_allclose(
                _pose(table, fish, axis),
                values[:, index, :, axis_index] * 0.01,
            )


def test_rows_are_sorted_by_frame_then_id_and_carry_the_hints(tmp_path: Path) -> None:
    path, _ = _write(tmp_path, fish=(2, 1))

    table = _convert(path)

    assert list(table["frame"]) == [frame for frame in range(FRAMES) for _ in (1, 2)]
    assert list(table["id"]) == [1, 2] * FRAMES
    assert set(table["group"]) == {"wt"}
    assert set(table["sequence"]) == {"day1"}


def test_the_sequence_falls_back_to_the_file_stem(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    table = _convert(path, hints=EntryHints())

    assert set(table["sequence"]) == {"zebrafish20240801_1428-pc2"}
    assert set(table["group"]) == {""}


# --- units and axes -----------------------------------------------------------


def test_values_are_meters_under_the_default_unit(tmp_path: Path) -> None:
    path, values = _write(tmp_path)

    table = _convert(path)

    first = table[table["id"] == 1]
    np.testing.assert_allclose(first["poseX0"], values[:, 0, 0, 0] / 100)
    np.testing.assert_allclose(first["poseZ2"], values[:, 0, 2, 2] / 100)


def test_a_unit_factor_rescales_every_value(tmp_path: Path) -> None:
    path, values = _write(tmp_path)

    table = _convert(path, meters_per_unit=1.0)

    np.testing.assert_allclose(table[table["id"] == 2]["poseY1"], values[:, 1, 1, 1])


def test_axes_map_source_axes_to_world_axes(tmp_path: Path) -> None:
    path, values = _write(tmp_path)

    table = _convert(path, axes=("x", "-z", "y"))

    first = table[table["id"] == 1]
    source_x, source_y, source_z = (values[:, 0, :, axis] for axis in range(3))
    np.testing.assert_allclose(_pose(first, 1, "X"), source_x * 0.01)
    np.testing.assert_allclose(_pose(first, 1, "Y"), -source_z * 0.01)
    np.testing.assert_allclose(_pose(first, 1, "Z"), source_y * 0.01)
    np.testing.assert_allclose(first["Z"], source_y.mean(axis=1) * 0.01)


def test_a_reflection_is_refused_at_construction() -> None:
    with pytest.raises(ValidationError, match="reflection"):
        _ = Zebrafish3dWorkflowParams(axes=("x", "z", "y"))


def test_a_repeated_axis_is_refused_at_construction() -> None:
    with pytest.raises(ValidationError, match="more than once"):
        _ = Zebrafish3dWorkflowParams(axes=("x", "-x", "y"))


def test_an_unknown_axis_is_refused_at_construction() -> None:
    with pytest.raises(ValidationError, match="axis"):
        _ = Zebrafish3dWorkflowParams(axes=("x", "y", "w"))


def test_a_proper_rotation_is_accepted() -> None:
    axes = ("x", "-z", "y")

    assert Zebrafish3dWorkflowParams(axes=axes).axes == axes


def test_a_unit_factor_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="meters_per_unit"):
        _ = Zebrafish3dWorkflowParams(meters_per_unit=0.0)


# --- gaps and the body center -------------------------------------------------


def test_an_all_empty_fish_frame_has_no_row_and_a_partly_empty_one_keeps_it(
    tmp_path: Path,
) -> None:
    path, _ = _write(
        tmp_path, blank=[(3, 1, None), (5, 2, "pec"), (6, 1, "head"), (6, 1, "tail")]
    )

    table = _convert(path)

    assert len(table) == FRAMES * 2 - 1
    assert table[(table["frame"] == 3) & (table["id"] == 1)].empty
    assert not table[(table["frame"] == 3) & (table["id"] == 2)].empty
    partly = table[(table["frame"] == 5) & (table["id"] == 2)].iloc[0]
    assert np.isnan(partly["poseX1"])
    assert not np.isnan(partly["poseX0"])
    mostly = table[(table["frame"] == 6) & (table["id"] == 1)].iloc[0]
    assert np.isnan(mostly["poseZ0"])
    assert np.isnan(mostly["poseZ2"])
    assert not np.isnan(mostly["poseZ1"])


def test_the_body_center_is_the_mean_of_the_complete_keypoints(tmp_path: Path) -> None:
    path, values = _write(tmp_path, blank=[(4, 1, "pec")])

    table = _convert(path)

    first = table[table["id"] == 1].set_index("frame")
    np.testing.assert_allclose(
        first.loc[0, ["X", "Y", "Z"]].to_numpy(dtype=np.float64),
        values[0, 0].mean(axis=0) * 0.01,
    )
    np.testing.assert_allclose(
        first.loc[4, ["X", "Y", "Z"]].to_numpy(dtype=np.float64),
        values[4, 0][[0, 2]].mean(axis=0) * 0.01,
    )


def test_a_keypoint_with_an_empty_axis_is_left_out_of_the_center(
    tmp_path: Path,
) -> None:
    path, values = _write(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    cells = lines[3].split(",")
    cells[header.index("fish1_pec_y")] = ""
    lines[3] = ",".join(cells)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    row = _convert(path).query("frame == 2 and id == 1").iloc[0]

    assert np.isnan(row["poseY1"])
    assert row["poseX1"] == pytest.approx(values[2, 0, 1, 0] * 0.01)
    np.testing.assert_allclose(
        [row["X"], row["Y"], row["Z"]],
        values[2, 0][[0, 2]].mean(axis=0) * 0.01,
    )


def test_a_frame_with_no_complete_keypoint_has_no_center(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    cells = lines[2].split(",")
    for column in ("fish1_head_x", "fish1_pec_y", "fish1_tail_z"):
        cells[header.index(column)] = ""
    lines[2] = ",".join(cells)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    row = _convert(path).query("frame == 1 and id == 1").iloc[0]

    assert np.isnan([row["X"], row["Y"], row["Z"]]).all()


def test_a_file_with_nothing_but_gaps_gives_an_empty_valid_table(
    tmp_path: Path,
) -> None:
    path, _ = _write(
        tmp_path,
        blank=[(frame, number, None) for frame in range(FRAMES) for number in (1, 2)],
    )

    table = _convert(path)

    assert table.empty
    assert {"frame", "time", "id", "X", "Y", "Z", "group", "sequence"} <= set(
        table.columns
    )
    assert "poseZ2" in table.columns


# --- keeping empty fish-frames ------------------------------------------------


def test_keeping_empty_frames_writes_the_all_empty_fish_frame_with_nan(
    tmp_path: Path,
) -> None:
    path, _ = _write(
        tmp_path, blank=[(3, 1, None), (5, 2, "pec"), (6, 1, "head"), (6, 1, "tail")]
    )

    default = _convert(path)
    kept = _convert(path, keep_empty_frames=True)

    assert len(kept) == FRAMES * 2
    empty = kept[(kept["frame"] == 3) & (kept["id"] == 1)]
    assert len(empty) == 1
    row = empty.iloc[0]
    pose_columns = [f"pose{axis}{k}" for axis in "XYZ" for k in range(3)]
    assert np.isnan(row[pose_columns].to_numpy(dtype=np.float64)).all()
    assert np.isnan(row[["X", "Y", "Z"]].to_numpy(dtype=np.float64)).all()
    assert row["time"] == pytest.approx(3 / FPS)
    others = kept.drop(empty.index).reset_index(drop=True)
    assert_frame_equal(others, default)


def test_a_file_of_nothing_but_gaps_gives_a_row_per_frame_and_fish_when_kept(
    tmp_path: Path,
) -> None:
    path, _ = _write(
        tmp_path,
        blank=[(frame, number, None) for frame in range(FRAMES) for number in (1, 2)],
    )

    table = _convert(path, keep_empty_frames=True)

    assert len(table) == FRAMES * 2
    assert list(table["frame"]) == [frame for frame in range(FRAMES) for _ in (1, 2)]
    assert list(table["id"]) == [1, 2] * FRAMES
    assert table["poseX0"].isna().all()
    assert table["X"].isna().all()
    _, report = ensure_track_schema(
        table, "mosaic_world_v1", strict=True, source=str(path)
    )
    assert report["missing_required"] == []


# --- the frame count ----------------------------------------------------------


def test_frames_read_is_the_number_of_frames_in_the_file(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    assert Zebrafish3dWorkflowConverter().frames_read(path) == FRAMES


def test_frames_read_counts_the_frames_of_trailing_empty_rows(tmp_path: Path) -> None:
    path, _ = _write(
        tmp_path,
        blank=[(frame, number, None) for frame in (10, 11) for number in (1, 2)],
    )

    assert len(_convert(path)) == (FRAMES - 2) * 2
    assert Zebrafish3dWorkflowConverter().frames_read(path) == FRAMES


def test_frames_read_counts_each_frame_number_once(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    _ = path.write_text("\n".join([*lines, lines[-1]]) + "\n", encoding="utf-8")

    assert Zebrafish3dWorkflowConverter().frames_read(path) == FRAMES


def test_frames_read_refuses_a_header_outside_the_format(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    _with_header(path, "fish2_tail_z", "notes")

    with pytest.raises(ValueError, match="notes") as raised:
        _ = Zebrafish3dWorkflowConverter().frames_read(path)

    assert path.name in str(raised.value)


def test_frames_read_refuses_a_file_with_no_header(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    _ = path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty.csv"):
        _ = Zebrafish3dWorkflowConverter().frames_read(path)


# --- time ---------------------------------------------------------------------


def test_time_is_frame_over_the_explicit_rate(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    table = _convert(path)

    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / 140.0,
    )


def test_time_follows_the_measured_rate_when_fps_is_unset(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    table = _convert(path, hints=EntryHints(fps=70.0), fps=None)

    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / 70.0,
    )


def test_a_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)

    with pytest.raises(FrameRateUnknownError, match="fps_default"):
        _ = _convert(path, fps=None)


# --- the header ---------------------------------------------------------------


def _with_header(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    _ = path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("frame_index", "frame", "frame_index"),
        ("fish1_head_x", "fish1_head_u", "fish1_head_u"),
        ("fish2_tail_z", "notes", "notes"),
        ("fish1_head_x", "Fish1_head_x", "Fish1_head_x"),
    ],
    ids=["no-frame-index", "stray-axis", "stray-column", "wrong-case"],
)
def test_a_header_outside_the_format_is_refused(
    tmp_path: Path, old: str, new: str, named: str
) -> None:
    path, _ = _write(tmp_path)
    _with_header(path, old, new)

    with pytest.raises(ValueError, match=named) as raised:
        _ = _convert(path)

    assert path.name in str(raised.value)


def test_a_keypoint_missing_an_axis_is_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    _with_header(path, "fish1_pec_z", "fish1_pec_x")

    with pytest.raises(ValueError, match="fish1_pec") as raised:
        _ = _convert(path)

    assert path.name in str(raised.value)


def test_fish_with_different_parts_are_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    _with_header(path, "fish2_tail_x", "fish2_fin_x")
    _with_header(path, "fish2_tail_y", "fish2_fin_y")
    _with_header(path, "fish2_tail_z", "fish2_fin_z")

    with pytest.raises(ValueError, match="fish 2") as raised:
        _ = _convert(path)

    assert path.name in str(raised.value)


def test_fish_with_parts_in_another_order_are_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    text = path.read_text(encoding="utf-8").splitlines()
    header = text[0].split(",")
    swapped = [
        column.replace("fish2_head", "fish2_X").replace("fish2_pec", "fish2_head")
        for column in header
    ]
    text[0] = ",".join(swapped).replace("fish2_X", "fish2_pec")
    _ = path.write_text("\n".join(text) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="fish 2"):
        _ = _convert(path)


def test_a_repeated_column_is_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    _with_header(path, "fish2_head_x", "fish1_head_x")

    with pytest.raises(ValueError, match="fish1_head_x"):
        _ = _convert(path)


def test_an_empty_frame_index_is_refused(tmp_path: Path) -> None:
    path, _ = _write(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[3] = "," + lines[3].split(",", 1)[1]
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="frame_index"):
        _ = _convert(path)


def test_a_file_with_no_header_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    _ = path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty.csv"):
        _ = _convert(path)


# --- determinism and the dataset ----------------------------------------------


def test_one_file_converts_to_equal_frames_twice(tmp_path: Path) -> None:
    path, _ = _write(tmp_path, blank=[(2, 1, None), (7, 2, "head")])

    assert_frame_equal(_convert(path), _convert(path))


def test_the_axes_enter_the_variant_identity() -> None:
    plain = Zebrafish3dWorkflowParams().identity_dump()
    turned = Zebrafish3dWorkflowParams(axes=("x", "-z", "y")).identity_dump()

    assert plain["axes"] != turned["axes"]
    assert plain["meters_per_unit"] == 0.01
    assert "fps" not in plain


def test_a_dataset_converts_a_file_with_its_default_rate(tmp_path: Path) -> None:
    dataset = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))
    dataset.meta["fps_default"] = FPS
    _ = write_zebrafish_3d_csv(
        dataset.base_dir / "raw" / "zebrafish20240801_1428-pc2.csv", FRAMES
    )
    _ = dataset.index_tracks_raw(
        [dataset.base_dir / "raw"],
        patterns=["*.csv"],
        src_format="zebrafish_3d_workflow_csv",
    )

    _ = dataset.convert_all_tracks()

    index = read_tracks_index(dataset)
    assert len(index) == 1
    row = index.iloc[0]
    assert row["std_format"] == "mosaic_world_v1"
    assert row["sequence"] == "zebrafish20240801_1428-pc2"
    table = dataset.load_tracks("", "zebrafish20240801_1428-pc2")
    assert len(table) == FRAMES * 2
    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / FPS,
    )


@pytest.mark.parametrize("keep_empty_frames", [False, True])
def test_a_dataset_conversion_records_the_frame_count_whatever_the_option(
    tmp_path: Path, keep_empty_frames: bool
) -> None:
    dataset = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))
    dataset.meta["fps_default"] = FPS
    _ = write_zebrafish_3d_csv(
        dataset.base_dir / "raw" / "zebrafish20240801_1428-pc2.csv",
        FRAMES,
        blank=[(frame, number, None) for frame in (10, 11) for number in (1, 2)],
    )
    _ = dataset.index_tracks_raw(
        [dataset.base_dir / "raw"],
        patterns=["*.csv"],
        src_format="zebrafish_3d_workflow_csv",
    )

    _ = dataset.convert_all_tracks(params={"keep_empty_frames": keep_empty_frames})

    index = read_tracks_index(dataset)
    assert read_frames_read(index.iloc[0]) == FRAMES


# === the HDF5 ===================================================================

SMOOTH = "tracks_3D_smooth"
RAW = "tracks_3D_raw"
H5_STEM = "experiment1_tracking_results"


def _convert_h5(
    path: Path,
    *,
    hints: EntryHints | None = None,
    **params: object,
) -> pd.DataFrame:
    overrides: dict[str, object] = {"fps": FPS, **params}
    return Zebrafish3dWorkflowH5Converter().convert(
        path,
        Zebrafish3dWorkflowH5Params.from_overrides(overrides),
        hints or EntryHints(group="wt", sequence="day1"),
    )


def _write_h5(
    tmp_path: Path,
    *,
    frames: int = FRAMES,
    name: str = f"{H5_STEM}.h5",
    fish: int = 2,
    body_points: int = 3,
    arrays: Sequence[str] = (SMOOTH, RAW),
    dim_names: Sequence[str] | None = ZEBRAFISH_3D_DIM_NAMES,
    blank: Sequence[tuple[int, int, int | None]] = (),
) -> tuple[Path, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    path = tmp_path / name
    smooth, raw = write_zebrafish_3d_h5(
        path,
        frames,
        fish=fish,
        body_points=body_points,
        arrays=arrays,
        dim_names=dim_names,
        blank=blank,
    )
    return path, smooth, raw


def _rewrite(path: Path, name: str, values: npt.ArrayLike) -> None:
    """Replace dataset *name* of the file at *path* by *values*."""
    with h5py.File(path, "a") as handle:
        del handle[name]
        handle[name] = np.asarray(values)


def _frames_read(path: Path) -> int | None:
    return Zebrafish3dWorkflowH5Converter().frames_read(path)


# --- registration and the table -----------------------------------------------


def test_the_h5_converter_declares_the_world_schema() -> None:
    converter = TRACK_CONVERTERS["zebrafish_3d_workflow_h5"]

    assert converter is Zebrafish3dWorkflowH5Converter
    assert converter.src_format == "zebrafish_3d_workflow_h5"
    assert converter.version == "0.1"
    assert converter.Params is Zebrafish3dWorkflowH5Params
    assert converter.output_schema == "mosaic_world_v1"
    assert converter.carries_tracklets is None
    assert not converter.enumerable
    assert not converter.merges_per_sequence


def test_the_h5_defaults_are_the_smooth_array_and_every_fish_frame() -> None:
    params = Zebrafish3dWorkflowH5Params()

    assert params.arrays == "smooth"
    assert params.keep_empty_frames is True
    assert params.meters_per_unit == 0.01
    assert params.axes == ("x", "y", "z")


def test_a_converted_h5_table_validates_against_the_world_schema(
    tmp_path: Path,
) -> None:
    path, _, _ = _write_h5(tmp_path)

    table = _convert_h5(path)
    _, report = ensure_track_schema(
        table, "mosaic_world_v1", strict=True, source=str(path)
    )

    assert report["missing_required"] == []
    assert not any(column.startswith("poseP") for column in table.columns)


def test_the_default_table_has_a_row_for_every_fish_on_every_frame(
    tmp_path: Path,
) -> None:
    path, smooth, _ = _write_h5(tmp_path, blank=[(2, 1, None), (4, 0, 1)])

    table = _convert_h5(path)

    assert len(table) == FRAMES * 2
    assert list(table["frame"]) == [frame for frame in range(FRAMES) for _ in (0, 1)]
    assert list(table["id"]) == [0, 1] * FRAMES
    assert set(table["group"]) == {"wt"}
    assert set(table["sequence"]) == {"day1"}
    for fish in (0, 1):
        for axis_index, axis in enumerate("XYZ"):
            np.testing.assert_allclose(
                _pose(table, fish, axis),
                smooth[:, fish, :, axis_index] * 0.01,
                equal_nan=True,
            )


def test_the_all_empty_fish_frame_is_kept_with_nan(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, blank=[(2, 1, None)])

    table = _convert_h5(path)

    row = table[(table["frame"] == 2) & (table["id"] == 1)].iloc[0]
    columns = ["X", "Y", "Z", "poseX0", "poseY1", "poseZ2"]
    assert np.isnan(row[columns].to_numpy(dtype=np.float64)).all()
    assert table["time"].notna().all()


def test_the_center_is_the_mean_of_the_complete_keypoints(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path, blank=[(4, 0, 1)])

    table = _convert_h5(path)

    row = table[(table["frame"] == 4) & (table["id"] == 0)].iloc[0]
    complete = smooth[4, 0][[0, 2]]
    np.testing.assert_allclose(
        [row["X"], row["Y"], row["Z"]], complete.mean(axis=0) * 0.01
    )
    assert np.isnan(row["poseX1"])


def test_the_sequence_falls_back_to_the_file_stem_of_the_h5(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)

    table = _convert_h5(path, hints=EntryHints())

    assert set(table["sequence"]) == {H5_STEM}
    assert set(table["group"]) == {""}


# --- the arrays option --------------------------------------------------------


def test_raw_writes_the_raw_values(tmp_path: Path) -> None:
    path, smooth, raw = _write_h5(tmp_path)

    table = _convert_h5(path, arrays="raw")

    assert not np.allclose(raw, smooth)
    for axis_index, axis in enumerate("XYZ"):
        np.testing.assert_allclose(
            _pose(table, 1, axis), raw[:, 1, :, axis_index] * 0.01
        )
    assert "poseX3" not in table.columns


def test_both_writes_the_smooth_then_the_raw_keypoints(tmp_path: Path) -> None:
    path, smooth, raw = _write_h5(tmp_path)

    table = _convert_h5(path, arrays="both")

    for axis_index, axis in enumerate("XYZ"):
        pose = _pose(table, 0, axis, keypoints=6)
        np.testing.assert_allclose(pose[:, :3], smooth[:, 0, :, axis_index] * 0.01)
        np.testing.assert_allclose(pose[:, 3:], raw[:, 0, :, axis_index] * 0.01)
    assert "poseX6" not in table.columns
    first = table[table["id"] == 0]
    np.testing.assert_allclose(first["X"], smooth[:, 0, :, 0].mean(axis=1) * 0.01)


def test_both_takes_the_center_from_the_smooth_keypoints_alone(tmp_path: Path) -> None:
    path, smooth, raw = _write_h5(tmp_path)
    smooth[3, 0] = np.nan
    _rewrite(path, SMOOTH, smooth)

    table = _convert_h5(path, arrays="both")

    row = table[(table["frame"] == 3) & (table["id"] == 0)].iloc[0]
    columns = ["X", "Y", "Z", "poseX0", "poseZ2"]
    assert np.isnan(row[columns].to_numpy(dtype=np.float64)).all()
    np.testing.assert_allclose(
        [row["poseX3"], row["poseY4"], row["poseZ5"]],
        [raw[3, 0, 0, 0] * 0.01, raw[3, 0, 1, 1] * 0.01, raw[3, 0, 2, 2] * 0.01],
    )


def test_raw_centers_on_the_raw_keypoints(tmp_path: Path) -> None:
    path, _, raw = _write_h5(tmp_path)

    table = _convert_h5(path, arrays="raw")

    first = table[table["id"] == 0]
    np.testing.assert_allclose(first["Y"], raw[:, 0, :, 1].mean(axis=1) * 0.01)


def test_a_smooth_conversion_reads_no_raw_dataset(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path, arrays=(SMOOTH,))

    table = _convert_h5(path)

    np.testing.assert_allclose(_pose(table, 0, "X"), smooth[:, 0, :, 0] * 0.01)


# --- keeping empty fish-frames ------------------------------------------------


def test_dropping_empty_frames_drops_exactly_the_all_empty_fish_frames(
    tmp_path: Path,
) -> None:
    path, _, _ = _write_h5(tmp_path, blank=[(2, 1, None), (5, 0, None), (6, 0, 1)])

    table = _convert_h5(path, keep_empty_frames=False)

    assert len(table) == FRAMES * 2 - 2
    present = set(zip(table["frame"], table["id"], strict=True))
    assert (2, 1) not in present
    assert (5, 0) not in present
    assert (6, 0) in present


def test_dropping_empty_frames_under_both_keeps_one_with_raw_values(
    tmp_path: Path,
) -> None:
    path, smooth, _ = _write_h5(tmp_path, blank=[(5, 0, None)])
    smooth[2, 1] = np.nan
    _rewrite(path, SMOOTH, smooth)

    table = _convert_h5(path, arrays="both", keep_empty_frames=False)

    present = set(zip(table["frame"], table["id"], strict=True))
    assert (2, 1) in present
    assert (5, 0) not in present
    assert len(table) == FRAMES * 2 - 1


# --- units and axes -----------------------------------------------------------


def test_a_unit_factor_rescales_every_h5_value(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path)

    table = _convert_h5(path, meters_per_unit=1.0)

    np.testing.assert_allclose(table[table["id"] == 1]["poseY1"], smooth[:, 1, 1, 1])


def test_axes_map_source_axes_to_world_axes_in_the_h5(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path)

    table = _convert_h5(path, axes=("x", "-z", "y"))

    np.testing.assert_allclose(_pose(table, 1, "Y"), -smooth[:, 1, :, 2] * 0.01)
    np.testing.assert_allclose(_pose(table, 1, "Z"), smooth[:, 1, :, 1] * 0.01)


def test_a_reflection_is_refused_by_the_h5_params() -> None:
    with pytest.raises(ValidationError, match="reflection"):
        _ = Zebrafish3dWorkflowH5Params(axes=("x", "z", "y"))


def test_the_arrays_choice_is_one_of_three() -> None:
    with pytest.raises(ValidationError, match="arrays"):
        _ = Zebrafish3dWorkflowH5Params.from_overrides({"arrays": "filtered"})


# --- time ---------------------------------------------------------------------


def test_the_h5_time_is_frame_over_the_explicit_rate(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)

    table = _convert_h5(path)

    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / FPS,
    )


def test_the_h5_rate_is_the_measured_one_when_fps_is_unset(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)

    table = _convert_h5(path, hints=EntryHints(fps=70.0), fps=None)

    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / 70.0,
    )


def test_the_h5_rate_falls_back_to_the_dataset_default(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)

    table = _convert_h5(path, fps=None, fallback_fps=25.0)

    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / 25.0,
    )


def test_an_h5_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)

    with pytest.raises(FrameRateUnknownError, match="fps_default"):
        _ = _convert_h5(path, fps=None)


# --- the CSV and the HDF5 agree -----------------------------------------------


@pytest.mark.parametrize("keep_empty_frames", [False, True])
def test_a_csv_and_an_h5_of_the_same_values_convert_to_equal_tables(
    tmp_path: Path, keep_empty_frames: bool
) -> None:
    csv_path = tmp_path / "same.csv"
    _ = write_zebrafish_3d_csv(
        csv_path,
        FRAMES,
        fish=(0, 1),
        blank=[(2, 1, None), (4, 0, "pec"), (7, 0, None)],
    )
    h5_path, _, _ = _write_h5(
        tmp_path, arrays=(SMOOTH,), blank=[(2, 1, None), (4, 0, 1), (7, 0, None)]
    )

    from_csv = _convert(csv_path, keep_empty_frames=keep_empty_frames)
    from_h5 = _convert_h5(h5_path, keep_empty_frames=keep_empty_frames)

    assert_frame_equal(from_csv, from_h5)


# --- no frames ----------------------------------------------------------------


def test_a_file_of_no_frames_gives_an_empty_valid_table(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, frames=0)

    table = _convert_h5(path)
    _, report = ensure_track_schema(
        table, "mosaic_world_v1", strict=True, source=str(path)
    )

    assert table.empty
    assert report["missing_required"] == []
    assert "poseZ2" in table.columns
    assert _frames_read(path) == 0


# --- refusals -----------------------------------------------------------------


def test_a_file_with_no_dim_names_is_refused(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, dim_names=None)

    with pytest.raises(ValueError, match="has no tracks_dim_names") as raised:
        _ = _convert_h5(path)

    assert path.name in str(raised.value)
    assert SMOOTH in str(raised.value)


@pytest.mark.parametrize(
    "dim_names",
    [
        ("numFish", "numFrames", "numBodyPoints", "XYZ"),
        ("numFrames", "numFish", "numBodyPoints", "XY"),
        ("numFrames", "numFish", "numBodyPoints"),
    ],
)
def test_other_dim_names_are_refused(
    tmp_path: Path, dim_names: tuple[str, ...]
) -> None:
    path, _, _ = _write_h5(tmp_path, dim_names=dim_names)

    with pytest.raises(
        ValueError, match="numFrames, numFish, numBodyPoints, XYZ in that order"
    ) as raised:
        _ = _convert_h5(path)

    assert path.name in str(raised.value)
    assert dim_names[0] in str(raised.value)


@pytest.mark.parametrize(
    ("arrays", "choice", "missing"),
    [((SMOOTH,), "raw", RAW), ((RAW,), "smooth", SMOOTH), ((SMOOTH,), "both", RAW)],
)
def test_a_missing_array_is_refused_naming_what_the_file_holds(
    tmp_path: Path, arrays: tuple[str, ...], choice: str, missing: str
) -> None:
    path, _, _ = _write_h5(tmp_path, arrays=arrays)

    with pytest.raises(ValueError, match=f"has no {missing}") as raised:
        _ = _convert_h5(path, arrays=choice)

    message = str(raised.value)
    assert path.name in message
    assert "tracks_dim_names" in message
    assert arrays[0] in message


def test_an_array_of_three_axes_is_refused(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path)
    _rewrite(path, SMOOTH, smooth[:, 0])

    with pytest.raises(
        ValueError, match="has 3 axes, but the format needs 4"
    ) as raised:
        _ = _convert_h5(path)

    assert SMOOTH in str(raised.value)


def test_a_last_axis_of_two_is_refused(tmp_path: Path) -> None:
    path, smooth, _ = _write_h5(tmp_path)
    _rewrite(path, SMOOTH, smooth[..., :2])

    with pytest.raises(ValueError, match="last axis of 2, but XYZ needs 3"):
        _ = _convert_h5(path)


def test_no_fish_is_refused(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, fish=0)

    with pytest.raises(
        ValueError, match="holds no fish, but the format needs at least one fish"
    ) as raised:
        _ = _convert_h5(path)

    assert "(12, 0, 3, 3)" in str(raised.value)


def test_no_body_points_is_refused(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, body_points=0)

    with pytest.raises(
        ValueError,
        match="holds no body points, but the format needs at least one body point",
    ):
        _ = _convert_h5(path)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (np.zeros((FRAMES, 2, 3, 3), dtype=np.complex128), "complex128"),
        (np.full((FRAMES, 2, 3, 3), b"1.0", dtype="S3"), "|S3"),
        (np.zeros((FRAMES, 2, 3, 3), dtype=np.bool_), "bool"),
    ],
)
def test_an_array_that_is_not_real_numbers_is_refused(
    tmp_path: Path, values: npt.NDArray[np.generic], dtype: str
) -> None:
    path, _, _ = _write_h5(tmp_path)
    _rewrite(path, SMOOTH, values)

    with pytest.raises(
        ValueError, match="needs real integer or floating-point values"
    ) as raised:
        _ = _convert_h5(path)

    assert dtype in str(raised.value)


def test_an_integer_array_is_read_as_floats(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)
    _rewrite(path, SMOOTH, np.arange(FRAMES * 2 * 3 * 3).reshape(FRAMES, 2, 3, 3))

    table = _convert_h5(path)

    assert table["poseX0"].iloc[0] == 0.0
    assert table["poseY0"].iloc[0] == pytest.approx(0.01)


def test_both_refuses_arrays_of_unequal_shapes(tmp_path: Path) -> None:
    path, _, raw = _write_h5(tmp_path)
    _rewrite(path, RAW, raw[:-1])

    with pytest.raises(ValueError, match="Arrays 'both' needs one shape") as raised:
        _ = _convert_h5(path, arrays="both")

    message = str(raised.value)
    assert "(12, 2, 3, 3)" in message
    assert "(11, 2, 3, 3)" in message
    assert len(_convert_h5(path, arrays="smooth")) == FRAMES * 2


def test_an_external_link_to_an_array_is_refused(tmp_path: Path) -> None:
    other, _, _ = _write_h5(tmp_path, name="other.h5")
    path = tmp_path / "linked.h5"
    with h5py.File(path, "w") as handle:
        handle["tracks_dim_names"] = np.array(
            ["numFrames", "numFish", "numBodyPoints", "XYZ"], dtype=h5py.string_dtype()
        )
        handle[SMOOTH] = h5py.ExternalLink(str(other), f"/{SMOOTH}")

    with pytest.raises(UnsafeRawFileError, match="external link") as raised:
        _ = _convert_h5(path)

    assert raised.value.member == SMOOTH


def test_a_group_where_an_array_belongs_is_refused(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path)
    with h5py.File(path, "a") as handle:
        del handle[SMOOTH]
        _ = handle.create_group(SMOOTH)

    with pytest.raises(UnsafeRawFileError, match="not a dataset"):
        _ = _convert_h5(path)


def test_a_file_that_is_not_hdf5_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "notes.h5"
    _ = path.write_text("not hdf5", encoding="utf-8")

    with pytest.raises(OSError):
        _ = _convert_h5(path)


# --- the frame count ----------------------------------------------------------


@pytest.mark.parametrize(
    "arrays", [(SMOOTH,), (RAW,), (SMOOTH, RAW)], ids=["smooth", "raw", "both"]
)
def test_h5_frames_read_is_the_first_axis(
    tmp_path: Path, arrays: tuple[str, ...]
) -> None:
    path, _, _ = _write_h5(tmp_path, arrays=arrays)

    assert _frames_read(path) == FRAMES


def test_h5_frames_read_counts_trailing_frames_of_nan(tmp_path: Path) -> None:
    path, _, _ = _write_h5(
        tmp_path,
        blank=[(frame, fish, None) for frame in (10, 11) for fish in (0, 1)],
    )

    assert len(_convert_h5(path, keep_empty_frames=False)) == (FRAMES - 2) * 2
    assert _frames_read(path) == FRAMES


def test_h5_frames_read_refuses_arrays_that_disagree(tmp_path: Path) -> None:
    path, _, raw = _write_h5(tmp_path)
    _rewrite(path, RAW, raw[:-3])

    with pytest.raises(ValueError, match="12 frames") as raised:
        _ = _frames_read(path)

    assert "9 frames" in str(raised.value)
    assert "frame count of the file is not one number" in str(raised.value)
    assert path.name in str(raised.value)


def test_h5_frames_read_refuses_a_file_with_neither_array(tmp_path: Path) -> None:
    path, _, _ = _write_h5(tmp_path, arrays=())

    with pytest.raises(ValueError, match=f"has neither {SMOOTH} nor {RAW}"):
        _ = _frames_read(path)


def test_h5_frames_read_refuses_other_dim_names(tmp_path: Path) -> None:
    path, _, _ = _write_h5(
        tmp_path, dim_names=("numFish", "numFrames", "numBodyPoints", "XYZ")
    )

    with pytest.raises(ValueError, match="in that order"):
        _ = _frames_read(path)


def test_h5_frames_read_refuses_an_external_link(tmp_path: Path) -> None:
    other, _, _ = _write_h5(tmp_path, name="other.h5")
    path = tmp_path / "linked.h5"
    with h5py.File(path, "w") as handle:
        handle["tracks_dim_names"] = np.array(
            ["numFrames", "numFish", "numBodyPoints", "XYZ"], dtype=h5py.string_dtype()
        )
        handle[RAW] = h5py.ExternalLink(str(other), f"/{RAW}")

    with pytest.raises(UnsafeRawFileError, match="external link"):
        _ = _frames_read(path)


# --- a dataset ----------------------------------------------------------------


def test_a_dataset_converts_an_h5_and_records_its_frame_count(tmp_path: Path) -> None:
    dataset = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))
    dataset.meta["fps_default"] = FPS
    _ = write_zebrafish_3d_h5(
        dataset.base_dir / "raw" / f"{H5_STEM}.h5",
        FRAMES,
        blank=[(frame, fish, None) for frame in (10, 11) for fish in (0, 1)],
    )
    _ = dataset.index_tracks_raw(
        [dataset.base_dir / "raw"],
        patterns=["*.h5"],
        src_format="zebrafish_3d_workflow_h5",
    )

    _ = dataset.convert_all_tracks()

    index = read_tracks_index(dataset)
    assert len(index) == 1
    row = index.iloc[0]
    assert row["std_format"] == "mosaic_world_v1"
    assert row["sequence"] == H5_STEM
    assert read_frames_read(row) == FRAMES
    table = dataset.load_tracks("", H5_STEM)
    assert len(table) == FRAMES * 2
    assert sorted(set(table["id"])) == [0, 1]
    np.testing.assert_allclose(
        table["time"].to_numpy(dtype=np.float64),
        table["frame"].to_numpy(dtype=np.float64) / FPS,
    )
