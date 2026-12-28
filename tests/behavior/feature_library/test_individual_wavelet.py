"""``individual-wavelet`` output: one wavelet spectrogram per individual.

The values are those of ``log_power``, which ``pair-wavelet`` shares, so a track
without gaps or NaN equals the same series run through ``pair-wavelet``. A missing
frame reads as NaN, and a coefficient is NaN where its wavelet support covers one.
Under ``motionmapper`` the values are those of ``morlet_log_amplitude``, NaN within 8
scales of a NaN or a missing frame.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.individual_wavelet import IndividualWavelet
from mosaic.behavior.feature_library.pair_wavelet import PairWavelet
from mosaic.behavior.feature_library.wavelet import (
    log_power,
    morlet_band,
    morlet_log_amplitude,
    wavelet_band,
    wavelet_columns,
)
from mosaic.core.pipeline.column_contract import (
    MissingInputColumns,
    check_input_columns,
)
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.resample_tracks import resample_entry_table
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.series_context import SeriesPartRefused
from mosaic.core.pipeline.types import Result, SeriesContext, SeriesWindow
from tests.helpers import (
    add_tracks_table,
    blank_signal,
    divided_recording,
    drop_individual_rows,
    make_dataset,
    result_outputs,
    world_track_table,
    write_signal_tracks,
)

type FloatArray = npt.NDArray[np.float64]

FPS = 30.0
WAVELET = "cmor1.5-1.0"
IDENTITIES = (0, 1)
IDENTITY_COLUMNS = ["frame", "time", "id", "sequence", "group"]

# A band whose longest wavelet spans fewer rows than the track holds, so that a NaN
# blanks a run of rows and the ends of the track stay finite.
NARROW_BAND: dict[str, object] = {"f_min": 2.0, "f_max": 10.0, "n_freq": 5}
N_LONG = 400

METHODS = [
    pytest.param({}, id="pywt"),
    pytest.param({"method": "motionmapper", "omega0": 5.0}, id="motionmapper"),
]


def _feature(params: dict[str, object] | None = None) -> IndividualWavelet:
    return IndividualWavelet(
        IndividualWavelet.Inputs((Result(feature="keypoint-kinematics"),)),
        params=params,
    )


def _tracks(
    n_frames: int = 96,
    names: tuple[str, ...] = ("a", "b"),
    *,
    seed: int = 7,
    fps: float = FPS,
) -> pd.DataFrame:
    """One row per ``(frame, id)`` of two individuals, in a shuffled row order."""
    rng = np.random.default_rng(seed)
    blocks: list[pd.DataFrame] = []
    for identity in IDENTITIES:
        columns: dict[str, object] = {
            "frame": np.arange(n_frames, dtype=np.int64),
            "time": np.arange(n_frames) / fps,
            "id": identity,
            "sequence": "seq",
            "group": "grp",
        }
        for name in names:
            columns[name] = rng.normal(size=n_frames) + rng.normal() * 3.0
        blocks.append(pd.DataFrame(columns))
    table = pd.concat(blocks, ignore_index=True)
    order = np.random.default_rng(seed + 1).permutation(len(table))
    return table.iloc[order].reset_index(drop=True)


def _series(
    table: pd.DataFrame, identity: int, columns: list[str], order: str = "frame"
) -> FloatArray:
    rows = table[table["id"] == identity].sort_values(order)
    return rows[columns].to_numpy(dtype=float)


def _expected(
    table: pd.DataFrame,
    identity: int,
    columns: list[str],
    *,
    fps: float = FPS,
    f_min: float = 0.2,
    f_max: float = 5.0,
    n_freq: int = 25,
    log_floor: float = -3.0,
) -> pd.DataFrame:
    band = wavelet_band(WAVELET, f_min, f_max, n_freq, fps)
    values = log_power(_series(table, identity, columns), band, WAVELET, fps, log_floor)
    return pd.DataFrame(values, columns=wavelet_columns(columns, n_freq))


def _w_columns(out: pd.DataFrame) -> list[str]:
    return [c for c in out.columns if c.startswith("W_")]


def _individual(out: pd.DataFrame, identity: int) -> pd.DataFrame:
    return out[out["id"] == identity].reset_index(drop=True)


def test_every_column_equals_the_log_power_of_its_series_apart_from_the_other_individual() -> (
    None
):
    table = _tracks()

    out = _feature().apply(table)

    for identity in IDENTITIES:
        expected = _expected(table, identity, ["a", "b"])
        mine = _individual(out, identity)
        assert _w_columns(mine) == list(expected.columns)
        for column in expected.columns:
            assert mine[column].dtype == np.float32
            np.testing.assert_array_equal(
                mine[column].to_numpy(), expected[column].to_numpy(), err_msg=column
            )
    first = _individual(out, 0)[_w_columns(out)].to_numpy()
    second = _individual(out, 1)[_w_columns(out)].to_numpy()
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("method", METHODS)
def test_a_nan_blanks_a_run_of_rows_that_narrows_as_the_frequency_rises(
    method: dict[str, object],
) -> None:
    table = _tracks(N_LONG)
    nan_frame = N_LONG // 2
    table.loc[(table["id"] == 0) & (table["frame"] == nan_frame), "a"] = np.nan

    out = _feature({**NARROW_BAND, **method}).apply(table)

    first = _individual(out, 0)
    widths: list[int] = []
    for fi in range(5):
        blank = np.flatnonzero(first[f"W_a_f{fi}"].isna().to_numpy())
        assert blank.size > 0
        assert blank[-1] - blank[0] + 1 == blank.size, f"f{fi} run is not contiguous"
        assert blank[0] <= nan_frame <= blank[-1]
        assert blank.size < N_LONG
        widths.append(int(blank.size))
        assert not first[f"W_b_f{fi}"].isna().any()
    assert widths == sorted(widths, reverse=True)
    assert widths[0] > widths[-1]
    if method:
        scales = morlet_band(2.0, 10.0, 5, 5.0).scales
        assert widths == [2 * math.ceil(8 * s * FPS) + 1 for s in scales]
    second = _individual(out, 1)
    assert not second[_w_columns(second)].isna().any().any()


@pytest.mark.parametrize("method", METHODS)
def test_a_removed_frame_reads_as_a_nan_in_every_column_and_leaves_no_row(
    method: dict[str, object],
) -> None:
    table = _tracks(N_LONG)
    gap_frame = N_LONG // 2
    at_gap = (table["id"] == 0) & (table["frame"] == gap_frame)
    with_nan = table.copy()
    with_nan.loc[at_gap, ["a", "b"]] = np.nan
    without_row = table[~at_gap].reset_index(drop=True)
    params = {**NARROW_BAND, **method}

    expected = _feature(params).apply(with_nan)
    out = _feature(params).apply(without_row)

    assert len(out) == len(table) - 1
    first = _individual(out, 0)
    assert gap_frame not in first["frame"].to_numpy()
    kept = expected[~((expected["id"] == 0) & (expected["frame"] == gap_frame))]
    assert out[IDENTITY_COLUMNS].equals(kept[IDENTITY_COLUMNS].reset_index(drop=True))
    for column in _w_columns(out):
        np.testing.assert_array_equal(
            out[column].to_numpy(), kept[column].to_numpy(), err_msg=column
        )
    assert first[_w_columns(first)].isna().any().any()


@pytest.mark.parametrize("method", METHODS)
def test_a_track_without_gaps_equals_pair_wavelet_on_the_same_series(
    method: dict[str, object],
) -> None:
    table = _tracks()
    one = table[table["id"] == 0].sort_values("frame").reset_index(drop=True)
    pairs = one.drop(columns=["id"]).assign(perspective=0, id1=0, id2=1)
    params = {"cols": ["a", "b"], **method}

    out = _feature(params).apply(table)
    reference = PairWavelet(
        PairWavelet.Inputs((Result(feature="pair-posedistance-pca"),)),
        params=params,
    ).apply(pairs)

    mine = _individual(out, 0)
    assert _w_columns(mine) == _w_columns(reference)
    for column in _w_columns(reference):
        assert mine[column].dtype == reference[column].dtype
        np.testing.assert_array_equal(
            mine[column].to_numpy(), reference[column].to_numpy(), err_msg=column
        )


def test_columns_one_row_per_frame_and_id_and_the_sort() -> None:
    table = _tracks()

    out = _feature().apply(table)

    expected_w = [f"W_{col}_f{fi}" for col in ("a", "b") for fi in range(25)]
    assert list(out.columns) == expected_w + IDENTITY_COLUMNS
    assert not {"perspective", "id1", "id2"} & set(out.columns)
    assert len(out) == len(table)
    keys = out[["id", "frame"]]
    assert keys.equals(
        table[["id", "frame"]].sort_values(["id", "frame"], ignore_index=True)
    )
    assert out.index.equals(pd.RangeIndex(len(out)))
    assert out["sequence"].eq("seq").all()
    assert out["group"].eq("grp").all()
    assert list(out.attrs) == [
        "frequencies_hz",
        "scales",
        "wavelet",
        "fps",
        "pc_cols",
        "input_columns",
    ]
    band = wavelet_band(WAVELET, 0.2, 5.0, 25, FPS)
    assert out.attrs["frequencies_hz"] == band.frequencies.tolist()
    assert out.attrs["scales"] == band.scales.tolist()
    assert out.attrs["wavelet"] == WAVELET
    assert out.attrs["fps"] == FPS
    assert out.attrs["pc_cols"] == []
    assert out.attrs["input_columns"] == ["a", "b"]


def test_each_row_keeps_the_sequence_and_group_of_its_input_row() -> None:
    n_previous = 100
    table = _tracks(N_LONG)
    table["sequence"] = np.where(table["frame"] < n_previous, "previous", "current")
    table["group"] = np.where(table["id"] == 0, "left", "right")

    out = _feature(NARROW_BAND).apply(table)

    expected_sequence = np.where(out["frame"] < n_previous, "previous", "current")
    expected_group = np.where(out["id"] == 0, "left", "right")
    assert np.array_equal(out["sequence"].to_numpy(), expected_sequence)
    assert np.array_equal(out["group"].to_numpy(), expected_group)
    # The two sequences are one continuous track, so the transform spans both.
    expected = _expected(table, 0, ["a", "b"], f_min=2.0, f_max=10.0, n_freq=5)
    mine = _individual(out, 0)
    for column in expected.columns:
        np.testing.assert_array_equal(
            mine[column].to_numpy(), expected[column].to_numpy(), err_msg=column
        )


def test_time_orders_the_rows_when_frame_is_absent_and_consecutive_rows_are_samples() -> (
    None
):
    table = _tracks().drop(columns="frame")
    table["time"] = table["time"] * 15.0

    out = _feature().apply(table)

    assert list(out.columns)[-4:] == ["time", "id", "sequence", "group"]
    assert "frame" not in out.columns
    for identity in IDENTITIES:
        expected = _expected(
            table.assign(frame=table["time"]), identity, ["a", "b"], fps=2.0
        )
        mine = _individual(out, identity)
        assert mine["time"].is_monotonic_increasing
        for column in expected.columns:
            np.testing.assert_array_equal(
                mine[column].to_numpy(), expected[column].to_numpy(), err_msg=column
            )


def test_a_repeated_frame_of_one_individual_is_refused() -> None:
    table = _tracks()
    repeated = pd.concat([table, table.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match=r"^individual-wavelet: id .* repeated frames"):
        _feature().apply(repeated)


def test_a_non_integer_frame_is_refused() -> None:
    table = _tracks()
    table["frame"] = table["frame"].astype(float) + 0.5

    with pytest.raises(ValueError, match=r"^individual-wavelet: .*whole frame numbers"):
        _feature().apply(table)


def test_a_pair_table_is_refused_for_its_missing_id_column() -> None:
    pairs = _tracks().rename(columns={"id": "id1"}).assign(id2=1, perspective=0)

    with pytest.raises(ValueError, match=r"Missing required columns: \['id'\]"):
        _feature().apply(pairs)


@pytest.mark.parametrize("method", METHODS)
def test_an_empty_table_returns_a_frame_naming_the_order_column_and_id(
    method: dict[str, object],
) -> None:
    out = _feature(method).apply(_tracks().iloc[:0])

    assert out.empty
    assert list(out.columns) == ["frame", "id"]


def test_a_worker_rebuilds_a_motionmapper_feature_from_the_full_params_dump() -> None:
    params = IndividualWavelet.Params(method="motionmapper", omega0=5.0)

    rebuilt = IndividualWavelet(
        IndividualWavelet.Inputs((Result(feature="keypoint-kinematics"),)),
        params.model_dump(),
    )

    assert rebuilt.params.identity_dump() == params.identity_dump()


def test_motionmapper_output_is_float64_with_its_attributes() -> None:
    out = _feature({"method": "motionmapper", "omega0": 5.0}).apply(_tracks())

    assert all(out[c].dtype == np.float64 for c in _w_columns(out))
    assert out.attrs["method"] == "motionmapper"
    assert out.attrs["wavelet"] == "morlet"
    assert out.attrs["omega0"] == 5.0


def test_cols_takes_precedence_over_the_pc_prefix_columns() -> None:
    table = _tracks(names=("PC0", "PC1", "speed"))

    out = _feature({"cols": ["speed"]}).apply(table)

    assert out.attrs["input_columns"] == ["speed"]
    assert out.attrs["pc_cols"] == []
    assert _w_columns(out) == [f"W_speed_f{fi}" for fi in range(25)]
    expected = _expected(table, 1, ["speed"])
    np.testing.assert_array_equal(
        _individual(out, 1)["W_speed_f3"].to_numpy(), expected["W_speed_f3"].to_numpy()
    )


def test_cols_naming_only_absent_columns_raises() -> None:
    with pytest.raises(
        ValueError, match=r"\[individual-wavelet\] None of the requested"
    ):
        _feature({"cols": ["absent"]}).apply(_tracks())


def test_cols_is_met_by_any_one_of_its_columns_before_apply() -> None:
    """``apply`` transforms the named columns that exist, and needs only one."""
    feature = _feature({"cols": ["a", "absent"]})
    present = ["id", "time", "frame", "a"]

    check_input_columns(feature, present)
    with pytest.raises(MissingInputColumns, match="'a' or 'absent'"):
        check_input_columns(feature, ["id", "time", "frame", "b"])


def test_the_pc_prefix_columns_come_before_other_numeric_columns() -> None:
    table = _tracks(names=("PC0", "PC1", "speed"))

    out = _feature().apply(table)

    assert out.attrs["input_columns"] == ["PC0", "PC1"]
    assert out.attrs["pc_cols"] == ["PC0", "PC1"]
    assert not any(c.startswith("W_speed") for c in out.columns)


def test_without_cols_or_pc_columns_every_numeric_feature_column_is_read() -> None:
    table = _tracks(names=("speed", "area"), fps=FPS)

    out = _feature().apply(table)

    # Sorted by name, with the identity columns left out.
    assert out.attrs["input_columns"] == ["area", "speed"]


def test_a_table_with_no_numeric_feature_column_raises() -> None:
    with pytest.raises(
        ValueError, match=r"\[individual-wavelet\] Could not auto-detect"
    ):
        _feature().apply(_tracks(names=()))


def test_the_frame_rate_is_measured_from_the_time_column() -> None:
    table = _tracks(fps=60.0)

    out = _feature().apply(table)

    assert out.attrs["fps"] == pytest.approx(60.0)
    expected = _expected(table, 0, ["a", "b"], fps=60.0)
    np.testing.assert_allclose(
        _individual(out, 0)["W_a_f10"].to_numpy(),
        expected["W_a_f10"].to_numpy(),
        rtol=1e-5,
    )


def test_a_stated_fps_column_does_not_set_the_frame_rate() -> None:
    table = _tracks(fps=30.0).assign(fps=60.0)

    out = _feature().apply(table)

    assert out.attrs["fps"] == pytest.approx(30.0)


def test_a_table_without_time_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="individual-wavelet.*'time'"):
        _ = _feature().apply(_tracks().drop(columns="time"))


def test_a_sampling_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="sampling"):
        _ = _feature({"sampling": {"fps_default": 15.0}})


def test_twenty_frequencies_give_twenty_columns_per_input_column() -> None:
    out = _feature({"n_freq": 20}).apply(_tracks())

    w_columns = _w_columns(out)
    assert len(w_columns) == 2 * 20
    for column in ("a", "b"):
        assert [c for c in w_columns if c.startswith(f"W_{column}_")] == [
            f"W_{column}_f{fi}" for fi in range(20)
        ]
    assert len(out.attrs["frequencies_hz"]) == len(out.attrs["scales"]) == 20


def test_a_world_frame_tracks_table_is_computed_with_z_as_one_more_series(
    tmp_path: Path,
) -> None:
    """The transform interprets no coordinate, so a ``mosaic_world_v1`` table runs."""
    table = world_track_table("", "seq", n_rows=120)
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_table(
        dataset, "convert-world.0.1-aaaaaaaaaa", table, std_format="mosaic_world_v1"
    )
    feature = IndividualWavelet(
        IndividualWavelet.Inputs(("tracks",)), params={"cols": ["X", "Y", "Z"]}
    )

    result = run_feature(dataset, feature)

    assert result.run_id
    parquets = sorted(
        feature_run_root(dataset, result.feature, result.run_id).glob("*.parquet")
    )
    assert len(parquets) == 1
    out = pd.read_parquet(parquets[0])
    assert "W_Z_f0" in out.columns
    expected = _feature({"cols": ["X", "Y", "Z"]}).apply(table)
    assert _w_columns(out) == _w_columns(expected)
    assert any(column.startswith("W_Z_f") for column in _w_columns(out))
    for column in _w_columns(expected):
        np.testing.assert_allclose(
            out[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            equal_nan=True,
        )


def _quiet_column(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """A copy of *table* whose *column* is too small to rise above the floor."""
    quiet = table.copy()
    quiet[column] = quiet[column] * 1e-4
    return quiet


def _floor_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "log_floor" in record.getMessage()
    ]


@pytest.mark.parametrize(
    "params",
    [
        *METHODS,
        pytest.param({"log_floor": -3.1}, id="pywt-floor-not-representable"),
    ],
)
def test_a_column_whose_every_coefficient_sits_at_the_floor_is_warned_about_by_name(
    params: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    table = _quiet_column(_tracks(), "a")
    feature = _feature({**NARROW_BAND, **params})
    floor = float(str(params.get("log_floor", -3.0)))

    with caplog.at_level(logging.WARNING):
        out = feature.apply(table)

    [message] = _floor_warnings(caplog)
    assert message.startswith("[individual-wavelet]")
    assert "'a'" in message and "'b'" not in message
    assert re.search(r"\((\d[\d,]*) of \1 finite coefficients\)", message)
    assert f"log_floor {floor}" in message
    assert "lowering log_floor restores a column whose values are small" in message
    assert "does not vary carries nothing at any floor" in message
    a_values = out[[c for c in _w_columns(out) if c.startswith("W_a_")]].to_numpy()
    assert (a_values == a_values.dtype.type(floor)).all()


@pytest.mark.parametrize("params", METHODS)
def test_lowering_the_floor_below_the_coefficients_ends_the_warning(
    params: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    table = _quiet_column(_tracks(), "a")
    feature = _feature({**NARROW_BAND, **params, "log_floor": -40.0})

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(table)

    assert _floor_warnings(caplog) == []


@pytest.mark.parametrize("params", METHODS)
def test_a_column_with_some_coefficients_above_the_floor_is_not_warned_about(
    params: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    feature = _feature({**NARROW_BAND, **params})

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(_tracks())

    assert _floor_warnings(caplog) == []


def test_blank_coefficients_do_not_count_against_a_column_that_is_otherwise_clamped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _quiet_column(_tracks(n_frames=N_LONG), "a")
    table.loc[table["frame"] == 200, "a"] = np.nan
    feature = _feature(NARROW_BAND)

    with caplog.at_level(logging.WARNING):
        out = feature.apply(table)

    assert out["W_a_f0"].isna().any()
    [message] = _floor_warnings(caplog)
    assert "'a'" in message


def test_a_column_of_only_nan_coefficients_is_not_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _tracks()
    table["a"] = np.nan
    feature = _feature(NARROW_BAND)

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(table)

    assert _floor_warnings(caplog) == []


def test_every_clamped_column_is_named_in_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _quiet_column(_quiet_column(_tracks(), "a"), "b")
    feature = _feature(NARROW_BAND)

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(table)

    [message] = _floor_warnings(caplog)
    assert "'a'" in message and "'b'" in message


# --------------------------------------------------------------------------
# series: "recording"
# --------------------------------------------------------------------------

# A band whose longest wavelet reaches 49 frames (pywt) or 39 (motionmapper) on
# each side at 30 frames per second, so that a part of 300 frames holds a cut,
# a gap and its recovery between the edges. Its top frequency, 14 Hz, lies
# beside the Nyquist frequency of 15 Hz.
RECORDING_BAND: dict[str, object] = {"f_min": 5.0, "f_max": 14.0, "n_freq": 4}
PART_FRAMES = 300
CUT_FRAME = 150
GAP_FRAMES = range(140, 144)
LAST_FRAME_OF_FIRST = 270
FIRST_FRAME_OF_SECOND = 60


def _recording(params: dict[str, object] | None = None) -> IndividualWavelet:
    return _feature({"series": "recording", **(params or {})})


def _part_table() -> pd.DataFrame:
    """One recording part of two members, cut at ``CUT_FRAME``, with gaps.

    Individual 0 lacks ``GAP_FRAMES`` and every frame after ``LAST_FRAME_OF_FIRST``.
    Individual 1 starts at ``FIRST_FRAME_OF_SECOND``.
    """
    table = _tracks(PART_FRAMES)
    frame, identity = table["frame"], table["id"]
    gone = (
        ((identity == 0) & frame.isin(list(GAP_FRAMES)))
        | ((identity == 0) & (frame > LAST_FRAME_OF_FIRST))
        | ((identity == 1) & (frame < FIRST_FRAME_OF_SECOND))
    )
    table = table[~gone].reset_index(drop=True)
    table["sequence"] = np.where(table["frame"] < CUT_FRAME, "s1", "s2")
    return table


def _whole_series(
    table: pd.DataFrame, params: dict[str, object], first: int, last: int
) -> pd.DataFrame:
    """The registered transform applied once to each individual's whole part.

    Each individual's series is placed on the frames from *first* to *last*, a
    frame without a row as a row of NaN.
    """
    blocks: list[pd.DataFrame] = []
    for identity in IDENTITIES:
        placed = pd.DataFrame({"frame": np.arange(first, last + 1, dtype=np.int64)})
        rows = table[table["id"] == identity].set_index("frame")
        for column in ("a", "b"):
            placed[column] = rows[column].reindex(placed["frame"]).to_numpy()
        placed["time"] = placed["frame"] / FPS
        placed["id"] = identity
        placed["sequence"] = "seq"
        placed["group"] = "grp"
        blocks.append(placed)
    return _feature(params).apply(pd.concat(blocks, ignore_index=True))


def _assert_matches(out: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Each row of *out* equals the reference row of its id and frame.

    The coefficients agree within 1e-9 where finite, and the NaN masks are equal.
    """
    got = out.set_index(["id", "frame"]).sort_index()
    want = reference.set_index(["id", "frame"]).sort_index().loc[got.index]
    assert len(got) > 0
    for column in _w_columns(out):
        mine = got[column].to_numpy(dtype=float)
        theirs = want[column].to_numpy(dtype=float)
        np.testing.assert_array_equal(np.isnan(mine), np.isnan(theirs), err_msg=column)
        finite = ~np.isnan(theirs)
        np.testing.assert_allclose(
            mine[finite], theirs[finite], rtol=0, atol=1e-9, err_msg=column
        )


def _window_of(
    table: pd.DataFrame,
    feature: IndividualWavelet,
    entry: tuple[int, int],
    part: tuple[int, int] = (0, PART_FRAMES - 1),
) -> tuple[pd.DataFrame, SeriesWindow]:
    """The rows the run hands ``apply_window`` for the entry's frames, and their window.

    A side stops short of the part's end when the part holds a row at or beyond
    the width from the entry, and otherwise the window runs to the part's end.
    """
    first, last = entry
    entry_rows = table[table["frame"].between(first, last)]
    context = feature.series_context(entry_rows)
    assert context is not None
    assert context.width is not None
    first_at_end = first - context.width < part[0]
    last_at_end = last + context.width > part[1]
    window_first = part[0] if first_at_end else first - context.width
    window_last = part[1] if last_at_end else last + context.width
    rows = table[table["frame"].between(window_first, window_last)]
    window = SeriesWindow(
        context, first, last, window_first, window_last, first_at_end, last_at_end
    )
    return rows.reset_index(drop=True), window


@pytest.mark.parametrize("method", METHODS)
def test_a_series_is_the_part_axis_with_each_missing_frame_as_nan(
    method: dict[str, object],
) -> None:
    params = {**RECORDING_BAND, **method}
    table = _part_table()
    feature = _recording(params)

    out = feature.apply(table)

    reference = _whole_series(table, params, 0, PART_FRAMES - 1)
    _assert_matches(out, reference)
    width = feature.series_context(table)
    assert width is not None and width.width is not None
    reach = width.width
    lowest = {
        identity: reference[reference["id"] == identity].set_index("frame")["W_a_f0"]
        for identity in IDENTITIES
    }
    first, second = lowest[0], lowest[1]
    # Either side of the cut the second individual has finite coefficients.
    assert second.loc[CUT_FRAME - 1 : CUT_FRAME].notna().all()
    # Inside the gap's support the first individual is blank, and past its recovery
    # it is finite.
    gap_end = GAP_FRAMES[-1]
    assert first.loc[GAP_FRAMES[0] - 1 : gap_end + 1].isna().all()
    assert pd.notna(first.loc[gap_end + reach + 2])
    # The frames before an individual's first row and after its last are missing.
    assert second.loc[: FIRST_FRAME_OF_SECOND + reach - 1].isna().all()
    assert pd.notna(second.loc[FIRST_FRAME_OF_SECOND + reach + 1])
    assert first.loc[LAST_FRAME_OF_FIRST] != first.loc[LAST_FRAME_OF_FIRST]
    assert pd.notna(first.loc[LAST_FRAME_OF_FIRST - reach - 2])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "entry",
    [(150, 229), (0, 79), (220, 299), (0, 299), (100, 149)],
    ids=["interior", "part-start", "part-end", "whole-part", "up-to-the-cut"],
)
def test_a_window_of_the_width_reproduces_the_whole_part_for_the_entrys_rows(
    method: dict[str, object], entry: tuple[int, int]
) -> None:
    params = {**RECORDING_BAND, **method}
    table = _part_table()
    feature = _recording(params)
    rows, window = _window_of(table, feature, entry)

    out = feature.apply_window(rows, window)

    own = out[out["frame"].between(*entry)]
    assert len(own) == len(table[table["frame"].between(*entry)])
    _assert_matches(own, _whole_series(table, params, 0, PART_FRAMES - 1))
    assert len(rows) < len(table) or entry == (0, 299)


@pytest.mark.parametrize("method", METHODS)
def test_the_rows_of_a_part_are_the_same_under_any_division_of_it_into_entries(
    method: dict[str, object],
) -> None:
    params = {**RECORDING_BAND, **method}
    table = _part_table()
    feature = _recording(params)
    divisions = (
        [(0, 149), (150, 299)],
        [(0, 99), (100, 199), (200, 299)],
        [(0, 59), (60, 61), (62, 241), (242, 299)],
    )

    outputs: list[pd.DataFrame] = []
    for division in divisions:
        pieces: list[pd.DataFrame] = []
        for entry in division:
            rows, window = _window_of(table, feature, entry)
            out = feature.apply_window(rows, window)
            pieces.append(out[out["frame"].between(*entry)])
        outputs.append(
            pd.concat(pieces, ignore_index=True)
            .sort_values(["id", "frame"])
            .reset_index(drop=True)
        )

    reference = _whole_series(table, params, 0, PART_FRAMES - 1)
    for out in outputs:
        assert len(out) == len(table)
        _assert_matches(out, reference)


def _cut_and_run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    members: int,
    params: dict[str, object],
) -> pd.DataFrame:
    """Cut one recording into *members* members, run the feature, and join its outputs.

    The members hold the same two series of two individuals whatever the cut,
    and individual 0 has a gap of missing coordinates.
    """
    recording = divided_recording(
        root, monkeypatch, members=members, total_rows=PART_FRAMES, n_ids=2
    )
    write_signal_tracks(recording)
    blank_signal(recording, 0, GAP_FRAMES)
    feature = IndividualWavelet(
        IndividualWavelet.Inputs(("tracks",)),
        params={
            "series": "recording",
            "cols": ["X", "Y"],
            **RECORDING_BAND,
            **params,
        },
    )
    result = run_feature(recording.ds, feature, execution_id=f"cut-{members}")
    outputs = result_outputs(recording.ds, result)
    assert len(outputs) == members
    return pd.concat(outputs.values(), ignore_index=True)


@pytest.mark.parametrize("method", METHODS)
def test_a_recording_cut_two_ways_gives_the_same_coefficients_through_run_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: dict[str, object]
) -> None:
    whole = _cut_and_run(tmp_path / "whole", monkeypatch, 1, method)
    halves = _cut_and_run(tmp_path / "halves", monkeypatch, 2, method)
    quarters = _cut_and_run(tmp_path / "quarters", monkeypatch, 4, method)

    assert len(whole) == len(halves) == len(quarters) == PART_FRAMES * 2
    blanks = whole[_w_columns(whole)].isna().to_numpy()
    assert blanks.any() and not blanks.all()
    _assert_matches(halves, whole)
    _assert_matches(quarters, whole)
    _assert_matches(quarters, halves)
    _assert_matches(halves, quarters)


@pytest.mark.parametrize("method", METHODS)
def test_a_side_where_the_window_does_not_stop_at_the_part_end_is_blank_not_padded(
    method: dict[str, object],
) -> None:
    params = {**RECORDING_BAND, **method}
    table = _tracks(PART_FRAMES)
    feature = _recording(params)
    rows, window = _window_of(table, feature, (150, 229))
    assert not window.first_at_part_end and not window.last_at_part_end
    reach = window.context.width
    assert reach is not None

    out = feature.apply_window(rows, window)

    for identity in IDENTITIES:
        mine = _individual(out, identity).set_index("frame")[_w_columns(out)]
        assert mine.loc[window.window_first].isna().to_numpy().all()
        assert mine.loc[window.window_last].isna().to_numpy().all()
        assert mine.loc[window.entry_first : window.entry_last].notna().all().all()

    whole, whole_window = _window_of(table, feature, (0, PART_FRAMES - 1))
    padded = feature.apply_window(whole, whole_window)
    for identity in IDENTITIES:
        mine = _individual(padded, identity).set_index("frame")[_w_columns(out)]
        assert mine.notna().all().all()


def test_the_rate_of_the_window_is_the_one_the_context_carries() -> None:
    table = _tracks()
    feature = _recording()
    rows, window = _window_of(table, feature, (0, 95), part=(0, 95))
    slower = SeriesWindow(
        SeriesContext(width=window.context.width, rate=60.0),
        *(
            window.entry_first,
            window.entry_last,
            window.window_first,
            window.window_last,
            window.first_at_part_end,
            window.last_at_part_end,
        ),
    )

    out = feature.apply_window(rows, slower)

    assert out.attrs["fps"] == 60.0
    expected = _feature().apply(_tracks(fps=60.0))
    assert out.attrs["fps"] == expected.attrs["fps"]
    for column in _w_columns(out):
        np.testing.assert_array_equal(
            out.sort_values(["id", "frame"])[column].to_numpy(),
            expected.sort_values(["id", "frame"])[column].to_numpy(),
            err_msg=column,
        )


def test_a_context_without_a_width_and_rate_is_refused_by_name() -> None:
    table = _tracks()
    feature = _recording()
    rows, window = _window_of(table, feature, (0, 95), part=(0, 95))
    for context in (
        SeriesContext(until_break=True, rate=30.0),
        SeriesContext(width=10),
    ):
        with pytest.raises(
            ValueError, match=r"^\[individual-wavelet\].*width and a rate"
        ):
            _ = feature.apply_window(
                rows,
                SeriesWindow(
                    context,
                    window.entry_first,
                    window.entry_last,
                    window.window_first,
                    window.window_last,
                    True,
                    True,
                ),
            )


def test_a_row_outside_the_window_is_refused() -> None:
    table = _tracks()
    feature = _recording()
    rows, window = _window_of(table, feature, (10, 50), part=(0, 95))
    assert window.window_first == 0

    for first, last in ((5, 95), (0, 90)):
        narrow = SeriesWindow(window.context, 10, 50, first, last, True, True)
        with pytest.raises(ValueError, match=r"^\[individual-wavelet\].*outside"):
            _ = feature.apply_window(rows, narrow)


@pytest.mark.parametrize("method", METHODS)
def test_the_width_is_the_half_support_that_a_missing_frame_blanks(
    method: dict[str, object],
) -> None:
    params = {**RECORDING_BAND, **method}
    table = _tracks(N_LONG)
    nan_frame = N_LONG // 2
    table.loc[(table["id"] == 0) & (table["frame"] == nan_frame), "a"] = np.nan

    context = _recording(params).series_context(table)
    out = _feature(params).apply(table)

    blank = np.flatnonzero(_individual(out, 0)["W_a_f0"].isna().to_numpy())
    assert context is not None and context.width is not None
    assert context.width == max(nan_frame - blank[0], blank[-1] - nan_frame)
    assert context.rate == pytest.approx(FPS)
    assert context.width > 1
    assert context.breaks_on == ()


def test_the_width_of_the_motionmapper_transform_is_eight_scales_of_the_lowest_frequency() -> (
    None
):
    omega0 = 5.0
    scale = (omega0 + math.sqrt(2 + omega0**2)) / (4 * math.pi * 5.0)
    params = {**RECORDING_BAND, "method": "motionmapper", "omega0": omega0}

    context = _recording(params).series_context(_tracks())

    assert context is not None
    assert context.width == math.ceil(8 * scale * FPS)


def test_series_context_is_none_while_a_series_is_one_entry() -> None:
    assert _feature().series_context(_tracks()) is None
    assert _feature({"series": "entry"}).series_context(_tracks()) is None
    assert IndividualWavelet.temporal_reach(IndividualWavelet.Params()) is None
    assert (
        IndividualWavelet.temporal_reach(IndividualWavelet.Params(series="recording"))
        is None
    )


@pytest.mark.parametrize("method", METHODS)
def test_a_table_with_only_time_is_refused_under_recording_by_name(
    method: dict[str, object],
) -> None:
    table = _tracks().drop(columns="frame")
    feature = _recording(method)
    rows, window = _window_of(_tracks(), feature, (0, 95), part=(0, 95))
    expected = r"^individual-wavelet: series 'recording'"

    with pytest.raises(SeriesPartRefused, match=expected):
        _ = feature.series_context(table)
    with pytest.raises(SeriesPartRefused, match=expected):
        _ = feature.apply_window(table, window)
    with pytest.raises(SeriesPartRefused, match=expected):
        _ = feature.apply(table)
    assert len(feature.apply_window(rows, window)) == len(rows)
    assert len(_feature(method).apply(table)) == len(table)


def test_series_enters_the_identity_only_when_it_is_recording() -> None:
    default = IndividualWavelet.Params().identity_dump()

    assert "series" not in default
    assert IndividualWavelet.Params(series="entry").identity_dump() == default
    assert IndividualWavelet.Params(series="recording").identity_dump()["series"] == (
        "recording"
    )
    assert {**default, "series": "recording"} == (
        IndividualWavelet.Params(series="recording").identity_dump()
    )


def test_entry_output_is_what_the_transform_writes_on_disk(tmp_path: Path) -> None:
    """A run under the default, and under ``entry`` stated, writes the same bytes.

    They are the bytes of the transform of each series, as before the field existed.
    """
    table = _tracks(120)
    written: list[dict[str, pd.DataFrame]] = []
    for name, params in (("default", {}), ("entry", {"series": "entry"})):
        dataset = make_dataset(tmp_path / name, name=name, uuid=name)
        add_tracks_table(dataset, "convert-world.0.1-aaaaaaaaaa", table)
        feature = IndividualWavelet(
            IndividualWavelet.Inputs(("tracks",)),
            params={"cols": ["a", "b"], **params},
        )
        written.append(result_outputs(dataset, run_feature(dataset, feature)))

    assert written[0].keys() == written[1].keys() and len(written[0]) == 1
    (name,) = written[0]
    default, entry = written[0][name], written[1][name]
    pd.testing.assert_frame_equal(default, entry, check_exact=True)
    for identity in IDENTITIES:
        expected = _expected(table, identity, ["a", "b"])
        mine = default[default["id"] == identity].sort_values("frame")
        for column in expected.columns:
            np.testing.assert_array_equal(
                mine[column].to_numpy(), expected[column].to_numpy(), err_msg=column
            )


def test_the_fourier_kernel_is_refused_under_recording_with_its_reason() -> None:
    with pytest.raises(
        ValueError, match=r"(?s)kernel: fourier.*series: recording.*whole series"
    ):
        _ = IndividualWavelet.Params(
            method="motionmapper", omega0=5.0, series="recording", kernel="fourier"
        )


def test_the_fourier_kernel_transforms_each_individual_and_names_itself() -> None:
    table = _tracks(names=("a",))
    params: dict[str, object] = {
        "method": "motionmapper",
        "omega0": 5.0,
        "kernel": "fourier",
        **NARROW_BAND,
    }

    out = _feature(params).apply(table)

    expected = morlet_log_amplitude(
        _series(table, 0, ["a"]),
        morlet_band(2.0, 10.0, 5, 5.0),
        FPS,
        -3.0,
        kernel="fourier",
    )
    np.testing.assert_array_equal(
        _individual(out, 0)[_w_columns(out)].to_numpy(), expected
    )
    assert out.attrs["kernel"] == "fourier"


def _spacing_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "the frames of each series lie" in record.getMessage()
    ]


def _every(table: pd.DataFrame, step: int) -> pd.DataFrame:
    """The rows of *table* on every *step*-th frame."""
    return table[table["frame"] % step == 0].reset_index(drop=True)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("step", [2, 3, 6])
def test_every_nth_frame_blanks_the_output_and_warns_once(
    method: dict[str, object], step: int, caplog: pytest.LogCaptureFixture
) -> None:
    table = _every(_tracks(N_LONG), step)

    with caplog.at_level(logging.WARNING):
        out = _feature({**NARROW_BAND, **method}).apply(table)

    assert out[_w_columns(out)].isna().to_numpy().all()
    [message] = _spacing_warnings(caplog)
    assert message.startswith(
        f"[individual-wavelet] the frames of each series lie {step} apart, "
        "so the output is blank"
    )
    assert "run resample-tracks on the tracks first" in message
    assert "\n" not in message


def test_series_on_interleaved_frames_warn_without_the_resample_remedy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _tracks(N_LONG)
    table = table[table["frame"] % 2 == table["id"]].reset_index(drop=True)

    with caplog.at_level(logging.WARNING):
        out = _feature(NARROW_BAND).apply(table)

    assert out[_w_columns(out)].isna().to_numpy().all()
    [message] = _spacing_warnings(caplog)
    assert "2 apart" in message
    assert "run resample-tracks" not in message


def test_series_apart_in_time_on_offset_frames_warn_with_the_resample_remedy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _every(_tracks(N_LONG), 2)
    later = table["id"] == 1
    table.loc[later, "frame"] += N_LONG + 1
    table.loc[later, "time"] += (N_LONG + 1) / FPS

    with caplog.at_level(logging.WARNING):
        out = _feature(NARROW_BAND).apply(table)

    assert out[_w_columns(out)].isna().to_numpy().all()
    [message] = _spacing_warnings(caplog)
    assert "run resample-tracks on the tracks first" in message
    filled = _feature(NARROW_BAND).apply(resample_entry_table(table, FPS))
    for identity in IDENTITIES:
        own = _individual(filled, identity)
        assert np.isfinite(own[_w_columns(own)].to_numpy()).any()


def test_a_step_broken_by_longer_gaps_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _every(_tracks(N_LONG), 3)
    table = table[~table["frame"].between(90, 150)].reset_index(drop=True)

    with caplog.at_level(logging.WARNING):
        _ = _feature(NARROW_BAND).apply(table)

    [message] = _spacing_warnings(caplog)
    assert "3 apart" in message


def _sparse_tables() -> list[object]:
    """Tables whose frames are not regularly more than one apart."""
    table = _tracks(N_LONG)
    frame, identity = table["frame"], table["id"]
    rng = np.random.default_rng(3)
    tables: dict[str, pd.DataFrame] = {
        "every-frame": table,
        "one-gap": table[frame != 200],
        "many-gaps": table[rng.random(len(table)) < 0.6],
        "one-individual-spaced": table[(identity == 0) | (frame % 2 == 0)],
        "irregular": table[(frame % 5).isin([0, 2])],
        "one-row-per-series": table[frame == 7 + 2 * identity],
        "one-step-in-all": table[((identity == 0) & frame.isin([0, 95]))],
        "time-only": table.drop(columns="frame"),
        "empty": table.iloc[:0],
    }
    return [pytest.param(t.reset_index(drop=True), id=k) for k, t in tables.items()]


@pytest.mark.parametrize("table", _sparse_tables())
def test_a_table_not_regularly_spaced_is_not_warned_about(
    table: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _ = _feature(NARROW_BAND).apply(table)

    assert _spacing_warnings(caplog) == []


def test_an_individual_on_every_frame_keeps_its_values_beside_a_spaced_one() -> None:
    table = _tracks(N_LONG)
    mixed = table[(table["id"] == 0) | (table["frame"] % 2 == 0)]
    feature = _feature(NARROW_BAND)

    out = feature.apply(mixed.reset_index(drop=True))
    alone = feature.apply(table[table["id"] == 0].reset_index(drop=True))

    pd.testing.assert_frame_equal(
        _individual(out, 0).reset_index(drop=True),
        alone.reset_index(drop=True),
    )


@pytest.mark.parametrize("method", METHODS)
def test_the_windows_of_a_spaced_part_warn_once_between_them(
    method: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    table = _every(_part_table(), 2)
    feature = _recording({**RECORDING_BAND, **method})

    with caplog.at_level(logging.WARNING):
        for entry in [(0, 99), (100, 199), (200, 299)]:
            rows, window = _window_of(table, feature, entry)
            out = feature.apply_window(rows, window)
            assert out[_w_columns(out)].isna().to_numpy().all()

    [message] = _spacing_warnings(caplog)
    assert "2 apart" in message


def test_each_whole_recording_table_given_to_apply_is_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _every(_part_table(), 2)
    feature = _recording(RECORDING_BAND)

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(table)
        _ = feature.apply(table)

    assert len(_spacing_warnings(caplog)) == 2


def test_a_spaced_recording_is_warned_about_once_through_run_feature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recording = divided_recording(
        tmp_path, monkeypatch, members=4, total_rows=PART_FRAMES, n_ids=2
    )
    write_signal_tracks(recording)
    for identity in IDENTITIES:
        drop_individual_rows(recording, identity, range(1, PART_FRAMES, 2))
    feature = IndividualWavelet(
        IndividualWavelet.Inputs(("tracks",)),
        params={"series": "recording", "cols": ["X", "Y"], **RECORDING_BAND},
    )

    with caplog.at_level(logging.WARNING):
        result = run_feature(recording.ds, feature, execution_id="spaced")

    assert len(result_outputs(recording.ds, result)) == 4
    [message] = _spacing_warnings(caplog)
    assert "2 apart" in message


@pytest.mark.parametrize("method", METHODS)
def test_a_table_on_every_second_frame_is_filled_by_resample_tracks(
    method: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    table = _every(_tracks(N_LONG), 2)
    regridded = resample_entry_table(table, FPS)

    with caplog.at_level(logging.WARNING):
        out = _feature({**NARROW_BAND, **method}).apply(regridded)

    assert np.isfinite(out[_w_columns(out)].to_numpy()).any()
    assert _spacing_warnings(caplog) == []
