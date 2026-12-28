"""``pair-wavelet`` output, pinned column by column.

Every ``W_{column}_f{index}`` value is compared bit for bit with a reference that
repeats the feature's dtype sequence: float32 scales, one ``pywt.cwt`` call per
series, the power cast to float32 before the float32 ``tiny`` is added and the log
taken, then the clamp. A float64 reference of ``log(abs(coeffs) ** 2 + tiny)``
differs from the feature in the low bits, so it cannot stand in. The
``motionmapper`` tests compare with the float64 ``morlet_log_amplitude``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import pywt

from mosaic.behavior.feature_library.pair_wavelet import PairWavelet
from mosaic.behavior.feature_library.wavelet import (
    half_support,
    morlet_band,
    morlet_log_amplitude,
    wavelet_spectra,
)
from mosaic.core.pipeline.column_contract import (
    MissingInputColumns,
    check_input_columns,
)
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.loading import CoreSelector
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from mosaic.core.pipeline.writers import trim_feature_output
from tests.helpers import add_tracks_table, make_dataset, world_track_table

type FloatArray = npt.NDArray[np.float64]
type Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Band:
    """The band, wavelet and floor params of a run, and the reference's copy of them."""

    f_min: float = 0.2
    f_max: float = 5.0
    n_freq: int = 25
    wavelet: str = "cmor1.5-1.0"
    log_floor: float = -3.0

    def params(self) -> dict[str, object]:
        return {
            "f_min": self.f_min,
            "f_max": self.f_max,
            "n_freq": self.n_freq,
            "wavelet": self.wavelet,
            "log_floor": self.log_floor,
        }


N_FRAMES = 96
FPS = 30.0
PAIRS = ((0, 1), (0, 2))
PERSPECTIVES = (0, 1)
IDENTITY_COLUMNS = [
    "frame",
    "time",
    "perspective",
    "id1",
    "id2",
    "sequence",
    "group",
]


def _feature(params: dict[str, object] | None = None) -> PairWavelet:
    return PairWavelet(
        PairWavelet.Inputs((Result(feature="pair-posedistance-pca"),)),
        params=params,
    )


def _pairs(
    payload: dict[str, FloatArray] | None = None,
    *,
    seed: int = 7,
    fps: float = FPS,
    n_frames: int = N_FRAMES,
) -> pd.DataFrame:
    """Two pairs times two perspectives, in a shuffled row order.

    The rows are shuffled so that the sort by pair, perspective and frame is the
    feature's and not the input's. ``payload`` maps a column name to an array of
    ``n_frames`` values, drawn once and repeated for every series.
    """
    rng = np.random.default_rng(seed)
    blocks: list[pd.DataFrame] = []
    for id1, id2 in PAIRS:
        for perspective in PERSPECTIVES:
            columns: dict[str, object] = {
                "frame": np.arange(n_frames, dtype=np.int64),
                "time": np.arange(n_frames) / fps,
                "perspective": perspective,
                "id1": id1,
                "id2": id2,
                "sequence": "seq",
                "group": "grp",
            }
            names = ["PC0", "PC1"] if payload is None else list(payload)
            for name in names:
                columns[name] = rng.normal(size=n_frames) + rng.normal() * 3.0
            blocks.append(pd.DataFrame(columns))
    table = pd.concat(blocks, ignore_index=True)
    order = np.random.default_rng(seed + 1).permutation(len(table))
    return table.iloc[order].reset_index(drop=True)


def _reference(
    table: pd.DataFrame, in_cols: list[str], *, fps: float, band: Band = Band()
) -> pd.DataFrame:
    """The expected ``W_*`` columns, in the feature's sort order, by the dtype sequence."""
    freqs = np.logspace(
        math.log2(band.f_min), math.log2(band.f_max), band.n_freq, base=2.0
    )
    scales = (fps / (freqs * pywt.central_frequency(band.wavelet))).astype(np.float32)
    tiny = np.finfo(np.float32).tiny

    ordered = table.sort_values(["id1", "id2", "perspective", "frame"])
    blocks: list[pd.DataFrame] = []
    for _, series in ordered.groupby(["id1", "id2", "perspective"]):
        columns: dict[str, Float32Array] = {}
        for column in in_cols:
            coeffs, _ = pywt.cwt(
                series[column].to_numpy(dtype=float),
                scales,
                pywt.ContinuousWavelet(band.wavelet),
                sampling_period=1.0 / fps,
            )
            power = (np.abs(coeffs) ** 2).astype(np.float32)
            log_power = np.maximum(np.log(power + tiny), band.log_floor)
            for fi in range(band.n_freq):
                columns[f"W_{column}_f{fi}"] = log_power[fi]
        blocks.append(pd.DataFrame(columns))
    return pd.concat(blocks, ignore_index=True)


def _assert_bit_for_bit(out: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert list(expected.columns) == [c for c in out.columns if c.startswith("W_")]
    for column in expected.columns:
        assert out[column].dtype == np.float32
        np.testing.assert_array_equal(
            out[column].to_numpy(), expected[column].to_numpy(), err_msg=column
        )


@pytest.mark.parametrize(
    "band",
    [
        pytest.param(Band(), id="defaults"),
        pytest.param(
            Band(f_min=0.5, f_max=6.0, n_freq=7, wavelet="cmor2.0-1.5", log_floor=-1.0),
            id="band-wavelet-and-floor",
        ),
    ],
)
def test_every_column_equals_the_float32_reference_bit_for_bit(band: Band) -> None:
    table = _pairs(fps=FPS)

    out = _feature(band.params()).apply(table)

    expected = _reference(table, ["PC0", "PC1"], fps=FPS, band=band)
    assert len(out) == len(expected) == len(PAIRS) * len(PERSPECTIVES) * N_FRAMES
    _assert_bit_for_bit(out, expected)


MOTIONMAPPER: dict[str, object] = {
    "method": "motionmapper",
    "omega0": 5.0,
    "log_floor": -5.0,
}


def test_motionmapper_gives_the_float64_log_amplitude_of_each_series_bit_for_bit() -> (
    None
):
    table = _pairs(fps=FPS)
    band = morlet_band(0.2, 5.0, 25, 5.0)

    out = _feature(MOTIONMAPPER).apply(table)

    ordered = table.sort_values(["id1", "id2", "perspective", "frame"])
    expected = pd.concat(
        [
            pd.DataFrame(
                morlet_log_amplitude(
                    series[["PC0", "PC1"]].to_numpy(dtype=float), band, FPS, -5.0
                ),
                columns=[f"W_{c}_f{fi}" for c in ("PC0", "PC1") for fi in range(25)],
            )
            for _, series in ordered.groupby(["id1", "id2", "perspective"])
        ],
        ignore_index=True,
    )
    assert len(out) == len(expected) == len(PAIRS) * len(PERSPECTIVES) * N_FRAMES
    assert list(expected.columns) == [c for c in out.columns if c.startswith("W_")]
    for column in expected.columns:
        assert out[column].dtype == np.float64
        np.testing.assert_array_equal(
            out[column].to_numpy(), expected[column].to_numpy(), err_msg=column
        )


def test_motionmapper_keeps_the_column_order_and_attaches_its_attributes() -> None:
    table = _pairs(fps=FPS)

    out = _feature(MOTIONMAPPER).apply(table)

    expected_w = [f"W_{col}_f{fi}" for col in ("PC0", "PC1") for fi in range(25)]
    assert list(out.columns) == expected_w + IDENTITY_COLUMNS
    band = morlet_band(0.2, 5.0, 25, 5.0)
    assert list(out.attrs) == [
        "frequencies_hz",
        "scales",
        "wavelet",
        "fps",
        "pc_cols",
        "input_columns",
        "method",
        "omega0",
    ]
    assert out.attrs["frequencies_hz"] == band.frequencies.tolist()
    assert out.attrs["scales"] == band.scales.tolist()
    assert out.attrs["wavelet"] == "morlet"
    assert out.attrs["fps"] == FPS
    assert out.attrs["pc_cols"] == ["PC0", "PC1"]
    assert out.attrs["input_columns"] == ["PC0", "PC1"]
    assert out.attrs["method"] == "motionmapper"
    assert out.attrs["omega0"] == 5.0


def test_a_wavelet_name_beside_motionmapper_is_refused_unless_it_is_the_default() -> (
    None
):
    with pytest.raises(ValueError, match="wavelet names a PyWavelets wavelet"):
        _ = _feature({**MOTIONMAPPER, "wavelet": "cmor2.5-1.0"})

    plain = _feature(MOTIONMAPPER)
    explicit = _feature({**MOTIONMAPPER, "wavelet": "cmor1.5-1.0"})

    assert explicit.params.identity_dump() == plain.params.identity_dump()


def test_a_worker_rebuilds_a_motionmapper_feature_from_the_full_params_dump() -> None:
    params = PairWavelet.Params(method="motionmapper", omega0=5.0)

    rebuilt = PairWavelet(
        PairWavelet.Inputs((Result(feature="pair-posedistance-pca"),)),
        params.model_dump(),
    )

    assert rebuilt.params.identity_dump() == params.identity_dump()


def test_the_floor_clamps_and_the_unclamped_values_pass_through() -> None:
    table = _pairs(fps=FPS)

    out = _feature({"log_floor": -1.0}).apply(table)

    values = out[[c for c in out.columns if c.startswith("W_")]].to_numpy()
    assert (values == np.float32(-1.0)).any()
    assert (values > np.float32(-1.0)).any()
    assert values.min() == np.float32(-1.0)


def test_columns_order_sort_and_attrs() -> None:
    table = _pairs(fps=FPS)
    n_freq = 25

    out = _feature().apply(table)

    expected_w = [f"W_{col}_f{fi}" for col in ("PC0", "PC1") for fi in range(n_freq)]
    assert list(out.columns) == expected_w + IDENTITY_COLUMNS

    keys = out[["id1", "id2", "perspective", "frame"]]
    assert keys.equals(
        keys.sort_values(["id1", "id2", "perspective", "frame"]).reset_index(drop=True)
    )
    assert out.index.equals(pd.RangeIndex(len(out)))
    assert set(
        map(tuple, keys[["id1", "id2", "perspective"]].drop_duplicates().to_numpy())
    ) == {(id1, id2, perspective) for id1, id2 in PAIRS for perspective in PERSPECTIVES}
    assert out["sequence"].eq("seq").all()
    assert out["group"].eq("grp").all()

    freqs = np.logspace(math.log2(0.2), math.log2(5.0), n_freq, base=2.0)
    scales = FPS / (freqs * pywt.central_frequency("cmor1.5-1.0"))
    assert list(out.attrs) == [
        "frequencies_hz",
        "scales",
        "wavelet",
        "fps",
        "pc_cols",
        "input_columns",
    ]
    assert out.attrs["frequencies_hz"] == freqs.astype(np.float32).tolist()
    assert out.attrs["scales"] == scales.astype(np.float32).tolist()
    assert out.attrs["wavelet"] == "cmor1.5-1.0"
    assert out.attrs["fps"] == FPS
    assert out.attrs["pc_cols"] == ["PC0", "PC1"]
    assert out.attrs["input_columns"] == ["PC0", "PC1"]


def test_time_replaces_frame_as_the_order_column_when_frame_is_absent() -> None:
    table = _pairs(fps=FPS).drop(columns="frame")

    out = _feature().apply(table)

    assert "time" in out.columns
    assert "frame" not in out.columns
    assert (
        out.groupby(["id1", "id2", "perspective"])["time"]
        .apply(lambda column: column.is_monotonic_increasing)
        .all()
    )


def test_cols_takes_precedence_over_the_pc_prefix_columns() -> None:
    table = _pairs({"PC0": np.empty(0), "PC1": np.empty(0), "speed": np.empty(0)})

    out = _feature({"cols": ["speed"]}).apply(table)

    assert out.attrs["input_columns"] == ["speed"]
    assert out.attrs["pc_cols"] == []
    _assert_bit_for_bit(out, _reference(table, ["speed"], fps=30.0))


def test_cols_keeps_the_present_columns_in_the_order_given() -> None:
    table = _pairs({"PC0": np.empty(0), "speed": np.empty(0), "area": np.empty(0)})

    out = _feature({"cols": ["speed", "absent", "area"]}).apply(table)

    assert out.attrs["input_columns"] == ["speed", "area"]
    _assert_bit_for_bit(out, _reference(table, ["speed", "area"], fps=30.0))


def test_cols_is_met_by_any_one_of_its_columns_before_apply() -> None:
    """``apply`` transforms the named columns that exist, and needs only one."""
    feature = _feature({"cols": ["a", "absent"]})

    check_input_columns(feature, ["perspective", "time", "frame", "a"])
    with pytest.raises(MissingInputColumns, match="'a' or 'absent'"):
        check_input_columns(feature, ["perspective", "time", "frame", "b"])


def test_cols_naming_only_absent_columns_raises() -> None:
    table = _pairs()

    with pytest.raises(ValueError, match=r"\[pair-wavelet\] None of the requested"):
        _feature({"cols": ["absent", "also-absent"]}).apply(table)


def test_the_pc_prefix_columns_come_before_other_numeric_columns() -> None:
    table = _pairs({"PC0": np.empty(0), "PC1": np.empty(0), "speed": np.empty(0)})

    out = _feature().apply(table)

    assert out.attrs["input_columns"] == ["PC0", "PC1"]
    assert not any(c.startswith("W_speed") for c in out.columns)
    _assert_bit_for_bit(out, _reference(table, ["PC0", "PC1"], fps=30.0))


def test_the_pc_prefix_param_selects_the_columns_it_names() -> None:
    table = _pairs({"PC0": np.empty(0), "Q0": np.empty(0), "Q1": np.empty(0)})

    out = _feature({"pc_prefix": "Q"}).apply(table)

    assert out.attrs["input_columns"] == ["Q0", "Q1"]
    assert out.attrs["pc_cols"] == ["Q0", "Q1"]


def test_without_cols_or_pc_columns_every_numeric_feature_column_is_read() -> None:
    table = _pairs({"speed": np.empty(0), "area": np.empty(0)}, fps=FPS)

    out = _feature().apply(table)

    # Sorted by name, with the identity columns and the ``fps`` column left out.
    assert out.attrs["input_columns"] == ["area", "speed"]
    assert out.attrs["pc_cols"] == []
    _assert_bit_for_bit(out, _reference(table, ["area", "speed"], fps=FPS))


def test_a_table_with_no_numeric_feature_column_raises() -> None:
    table = _pairs({"PC0": np.empty(0)}).drop(columns=["PC0"])

    with pytest.raises(ValueError, match=r"\[pair-wavelet\] Could not auto-detect"):
        _feature().apply(table)


def test_the_frame_rate_is_measured_from_the_time_column() -> None:
    table = _pairs(fps=60.0)

    out = _feature().apply(table)

    assert out.attrs["fps"] == pytest.approx(60.0)
    _assert_bit_for_bit(out, _reference(table, ["PC0", "PC1"], fps=60.0))


def test_a_stated_fps_column_does_not_set_the_frame_rate() -> None:
    table = _pairs(fps=30.0).assign(fps=60.0)

    out = _feature().apply(table)

    assert out.attrs["fps"] == pytest.approx(30.0)


def test_a_table_without_time_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="pair-wavelet.*'time'"):
        _ = _feature().apply(_pairs().drop(columns="time"))


def test_a_sampling_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="sampling"):
        _ = _feature({"sampling": {"fps_default": 15.0}})


def test_twenty_frequencies_give_twenty_columns_per_input_column() -> None:
    table = _pairs(fps=FPS)

    out = _feature({"n_freq": 20}).apply(table)

    w_columns = [c for c in out.columns if c.startswith("W_")]
    assert len(w_columns) == 2 * 20
    for column in ("PC0", "PC1"):
        assert [c for c in w_columns if c.startswith(f"W_{column}_")] == [
            f"W_{column}_f{fi}" for fi in range(20)
        ]
    assert len(out.attrs["frequencies_hz"]) == len(out.attrs["scales"]) == 20
    _assert_bit_for_bit(
        out, _reference(table, ["PC0", "PC1"], fps=FPS, band=Band(n_freq=20))
    )


def _segment(first_frame: int, sequence: str, group: str, *, seed: int) -> pd.DataFrame:
    """The pairs of ``_pairs`` on frames from *first_frame*, named as one entry."""
    table = _pairs(seed=seed, fps=FPS)
    table["frame"] += first_frame
    table["sequence"] = sequence
    table["group"] = group
    return table


def test_overlapped_rows_carry_the_entry_of_their_own_frames() -> None:
    """Context rows of the neighbors do not name the entry's output rows.

    Under overlap the frame handed to ``apply`` starts with the previous entry's
    rows and ends with the next entry's. The rows kept for the entry name the
    entry, and the pair and perspective of their own series.
    """
    previous = _segment(0, "seg1", "grp", seed=11)
    own = _segment(N_FRAMES, "seg2", "grp", seed=12)
    following = _segment(2 * N_FRAMES, "seg3", "grp", seed=13)
    table = pd.concat([previous, own, following], ignore_index=True)
    selector = CoreSelector(
        order_col="frame",
        first=N_FRAMES,
        last=2 * N_FRAMES - 1,
        entry_key="grp__seg2",
    )

    out = trim_feature_output(_feature().apply(table), selector)

    assert out is not None
    assert len(out) == len(own)
    assert out["sequence"].eq("seg2").all()
    assert out["group"].eq("grp").all()
    expected = own[["id1", "id2", "perspective", "frame"]].sort_values(
        ["id1", "id2", "perspective", "frame"], ignore_index=True
    )
    assert out[["id1", "id2", "perspective", "frame"]].equals(expected)


def test_a_world_frame_tracks_table_is_computed_with_z_as_one_more_series(
    tmp_path: Path,
) -> None:
    """The transform interprets no coordinate, so a ``mosaic_world_v1`` table runs.

    The table is one animal's rows given the ``perspective`` column that the
    feature requires and no converter writes.
    """
    table = world_track_table("", "seq", n_rows=120)
    table["perspective"] = 0
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_table(
        dataset, "convert-world.0.1-aaaaaaaaaa", table, std_format="mosaic_world_v1"
    )
    params: dict[str, object] = {"cols": ["X", "Y", "Z"]}

    result = run_feature(dataset, PairWavelet(PairWavelet.Inputs(("tracks",)), params))

    assert result.run_id
    parquets = sorted(
        feature_run_root(dataset, result.feature, result.run_id).glob("*.parquet")
    )
    assert len(parquets) == 1
    out = pd.read_parquet(parquets[0])
    expected = _feature(params).apply(table)
    w_columns = [column for column in expected.columns if column.startswith("W_")]
    assert any(column.startswith("W_Z_f") for column in w_columns)
    assert [column for column in out.columns if column.startswith("W_")] == w_columns
    for column in w_columns:
        np.testing.assert_allclose(
            out[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            equal_nan=True,
        )


def _quiet_pairs(column: str) -> pd.DataFrame:
    """Pair rows whose *column* is too small to rise above the floor."""
    table = _pairs()
    table[column] = table[column] * 1e-4
    return table


def _floor_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "log_floor" in record.getMessage()
    ]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="pywt"),
        pytest.param({"method": "motionmapper", "omega0": 5.0}, id="motionmapper"),
        pytest.param({"log_floor": -3.1}, id="pywt-floor-not-representable"),
    ],
)
def test_a_column_whose_every_coefficient_sits_at_the_floor_is_warned_about_by_name(
    params: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    feature = _feature(params)
    floor = float(str(params.get("log_floor", -3.0)))

    with caplog.at_level(logging.WARNING):
        out = feature.apply(_quiet_pairs("PC0"))

    [message] = _floor_warnings(caplog)
    assert message.startswith("[pair-wavelet]")
    assert "'PC0'" in message and "'PC1'" not in message
    assert re.search(r"\((\d[\d,]*) of \1 finite coefficients\)", message)
    assert f"log_floor {floor}" in message
    assert "lowering log_floor restores a column whose values are small" in message
    assert "does not vary carries nothing at any floor" in message
    pc0 = out[[c for c in out.columns if c.startswith("W_PC0_")]].to_numpy()
    assert (pc0 == pc0.dtype.type(floor)).all()


def test_lowering_the_floor_below_the_coefficients_ends_the_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    feature = _feature({"log_floor": -40.0})

    with caplog.at_level(logging.WARNING):
        _ = feature.apply(_quiet_pairs("PC0"))

    assert _floor_warnings(caplog) == []


def test_a_column_with_some_coefficients_above_the_floor_is_not_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        _ = _feature().apply(_pairs())

    assert _floor_warnings(caplog) == []


def test_one_series_above_the_floor_keeps_its_column_from_the_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _quiet_pairs("PC0")
    loud = (table["id1"] == 0) & (table["id2"] == 2) & (table["perspective"] == 1)
    table.loc[loud, "PC0"] = np.random.default_rng(3).normal(size=int(loud.sum())) * 3

    with caplog.at_level(logging.WARNING):
        _ = _feature().apply(table)

    assert _floor_warnings(caplog) == []


N_LONG = 600
NARROW_BAND: dict[str, object] = {"f_min": 2.0, "f_max": 10.0, "n_freq": 5}
METHODS = [
    pytest.param({}, 1e-6, id="pywt"),
    pytest.param({"method": "motionmapper", "omega0": 5.0}, 1e-9, id="motionmapper"),
]
SERIES_KEYS = ["id1", "id2", "perspective"]
# The frames each series lacks, none of them its first or last one.
ABSENT: dict[tuple[int, int, int], range] = {
    (0, 1, 0): range(300, 307),
    (0, 1, 1): range(150, 151),
    (0, 2, 0): range(400, 450),
    (0, 2, 1): range(0, 0),
}


def _without_absent_rows(table: pd.DataFrame) -> pd.DataFrame:
    keep = np.ones(len(table), dtype=bool)
    for (id1, id2, perspective), frames in ABSENT.items():
        series = (
            table["id1"].eq(id1)
            & table["id2"].eq(id2)
            & table["perspective"].eq(perspective)
        )
        keep &= ~(series & table["frame"].isin(list(frames))).to_numpy()
    return table[keep].reset_index(drop=True)


@pytest.mark.parametrize(("method", "tolerance"), METHODS)
def test_a_value_beside_absent_frames_is_that_of_the_full_table_or_blank(
    method: dict[str, object], tolerance: float
) -> None:
    table = _pairs(n_frames=N_LONG)
    gapped = _without_absent_rows(table)
    params = {**NARROW_BAND, **method}
    feature = _feature(params)
    reach = half_support(feature.params, FPS)

    full = feature.apply(table)
    out = feature.apply(gapped)

    assert len(out) == len(gapped)
    assert out.attrs["fps"] == pytest.approx(FPS)
    w_columns = [c for c in out.columns if c.startswith("W_")]
    keys = [*SERIES_KEYS, "frame"]
    matched = out[keys].merge(full[[*keys, *w_columns]], on=keys, how="left")
    values = out[w_columns].to_numpy(dtype=float)
    expected = matched[w_columns].to_numpy(dtype=float)
    written = ~np.isnan(values)
    np.testing.assert_allclose(
        values[written], expected[written], rtol=0, atol=tolerance
    )
    for (id1, id2, perspective), absent in ABSENT.items():
        series = (
            out["id1"].eq(id1) & out["id2"].eq(id2) & out["perspective"].eq(perspective)
        ).to_numpy()
        series_values = values[series]
        if not absent:
            assert not np.isnan(series_values).any()
            continue
        frames = out["frame"].to_numpy(dtype=np.int64)[series]
        distance = np.maximum(absent[0] - frames, frames - absent[-1])
        assert np.isnan(series_values[distance == 1]).all()
        beyond = series_values[distance > reach]
        assert len(beyond) > 0
        assert not np.isnan(beyond).any()


@pytest.mark.parametrize(("method", "tolerance"), METHODS)
def test_a_series_without_gaps_is_the_transform_of_its_rows_bit_for_bit(
    method: dict[str, object], tolerance: float
) -> None:
    del tolerance
    table = _pairs(n_frames=N_LONG)
    table["frame"] += 1000
    params = {**NARROW_BAND, **method}
    feature = _feature(params)

    out = feature.apply(table)

    ordered = table.sort_values([*SERIES_KEYS, "frame"])
    fps = out.attrs["fps"]
    assert isinstance(fps, float)
    expected = np.concatenate(
        [
            wavelet_spectra(
                series[["PC0", "PC1"]].to_numpy(dtype=float), feature.params, fps
            )
            for _, series in ordered.groupby(SERIES_KEYS)
        ]
    )
    w_columns = [c for c in out.columns if c.startswith("W_")]
    np.testing.assert_array_equal(out[w_columns].to_numpy(), expected)


def test_without_frame_consecutive_rows_are_consecutive_samples() -> None:
    table = _without_absent_rows(_pairs(n_frames=N_LONG)).drop(columns="frame")
    feature = _feature(NARROW_BAND)

    out = feature.apply(table)

    ordered = table.sort_values([*SERIES_KEYS, "time"])
    fps = out.attrs["fps"]
    assert isinstance(fps, float)
    expected = np.concatenate(
        [
            wavelet_spectra(
                series[["PC0", "PC1"]].to_numpy(dtype=float), feature.params, fps
            )
            for _, series in ordered.groupby(SERIES_KEYS)
        ]
    )
    w_columns = [c for c in out.columns if c.startswith("W_")]
    assert not out[w_columns].isna().any().any()
    np.testing.assert_array_equal(out[w_columns].to_numpy(), expected)


def test_two_rows_of_one_series_at_one_frame_are_refused() -> None:
    table = _pairs()
    again = table[
        table["id1"].eq(0)
        & table["id2"].eq(2)
        & table["perspective"].eq(1)
        & table["frame"].isin([40, 41])
    ]
    table = pd.concat([table, again], ignore_index=True)

    match = (
        r"pair-wavelet: pair \(0, 2\), perspective 1 has 2 repeated frames, "
        r"the first at frame 40\."
    )
    with pytest.raises(ValueError, match=match):
        _ = _feature().apply(table)


def test_a_repeated_frame_without_pair_ids_is_refused_by_perspective() -> None:
    table = _pairs()
    table = table[table["id2"].eq(1)].drop(columns=["id1", "id2"])
    again = table[table["perspective"].eq(0) & table["frame"].eq(5)]
    table = pd.concat([table, again], ignore_index=True)

    match = r"pair-wavelet: perspective 0 has 1 repeated frame, the first at frame 5\."
    with pytest.raises(ValueError, match=match):
        _ = _feature().apply(table)


def test_a_frame_in_two_interaction_segments_is_refused_with_its_remedy() -> None:
    table = _pairs().assign(interaction_id=0)
    again = table[
        table["id1"].eq(0)
        & table["id2"].eq(1)
        & table["perspective"].eq(0)
        & table["frame"].isin([40, 41])
    ].assign(interaction_id=1)
    table = pd.concat([table, again], ignore_index=True)

    match = (
        r"the first at frame 40\..*pair-interaction-filter.*"
        r"morphological_structure_size to at least twice its frame_padding"
    )
    with pytest.raises(ValueError, match=match):
        _ = _feature().apply(table)


@pytest.mark.parametrize("value", [2.5, np.nan])
def test_a_frame_that_is_not_a_whole_number_is_refused(value: float) -> None:
    table = _pairs()
    table["frame"] = table["frame"].astype(float)
    table.loc[0, "frame"] = value

    with pytest.raises(ValueError, match="pair-wavelet: the 'frame' column"):
        _ = _feature().apply(table)


def _spacing_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "the frames of each series lie" in record.getMessage()
    ]


@pytest.mark.parametrize(
    "params",
    [{}, {"method": "motionmapper", "omega0": 5.0}],
    ids=["pywt", "motionmapper"],
)
@pytest.mark.parametrize("step", [2, 3, 6])
def test_every_nth_frame_blanks_the_output_and_warns_once(
    params: dict[str, object], step: int, caplog: pytest.LogCaptureFixture
) -> None:
    table = _pairs(n_frames=N_LONG)
    table = table[table["frame"] % step == 0].reset_index(drop=True)

    with caplog.at_level(logging.WARNING):
        out = _feature({**NARROW_BAND, **params}).apply(table)

    spectra = out.filter(regex="^W_")
    assert spectra.isna().to_numpy().all()
    [message] = _spacing_warnings(caplog)
    assert message.startswith(
        f"[pair-wavelet] the frames of each series lie {step} apart, "
        "so the output is blank"
    )
    assert "run resample-tracks on the tracks first" in message
    assert "\n" not in message


def _unspaced_tables() -> list[object]:
    """Tables whose frames are not regularly more than one apart."""
    table = _pairs(n_frames=N_LONG)
    frame = table["frame"]
    tables: dict[str, pd.DataFrame] = {
        "every-frame": table,
        "one-gap": table[frame != 200],
        "one-perspective-spaced": table[(table["perspective"] == 0) | (frame % 2 == 0)],
        "one-row-per-series": table[frame == 7 + 2 * table["perspective"]],
        "time-only": table.drop(columns="frame"),
    }
    return [pytest.param(t.reset_index(drop=True), id=k) for k, t in tables.items()]


@pytest.mark.parametrize("table", _unspaced_tables())
def test_a_table_not_regularly_spaced_is_not_warned_about(
    table: pd.DataFrame, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _ = _feature(NARROW_BAND).apply(table)

    assert _spacing_warnings(caplog) == []
