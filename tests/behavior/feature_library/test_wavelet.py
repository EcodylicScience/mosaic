"""The attributes of the wavelet features and the Morlet log-amplitude transform."""

from __future__ import annotations

import json
import logging
import math
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library.wavelet import (
    CLAMPED_SHARE_THRESHOLD,
    MorletBand,
    WaveletEdge,
    WaveletKernel,
    WaveletParams,
    log_power,
    morlet_band,
    morlet_log_amplitude,
    warn_if_mostly_clamped,
    wavelet_attrs,
    wavelet_band,
    wavelet_dtype,
    wavelet_spectra,
)
from tests.helpers import GOLDEN_DIR, narrowed_params


def test_the_attributes_describe_the_band_the_wavelet_and_the_inputs() -> None:
    params = WaveletParams(pc_prefix="PC")
    band = wavelet_band(params.wavelet, params.f_min, params.f_max, params.n_freq, 30.0)

    attrs = wavelet_attrs(params, 30.0, ["PC0", "speed", "PC1"])

    assert list(attrs) == [
        "frequencies_hz",
        "scales",
        "wavelet",
        "fps",
        "pc_cols",
        "input_columns",
    ]
    assert attrs["frequencies_hz"] == band.frequencies.tolist()
    assert attrs["scales"] == band.scales.tolist()
    assert attrs["wavelet"] == params.wavelet
    assert attrs["fps"] == 30.0
    assert attrs["pc_cols"] == ["PC0", "PC1"]
    assert attrs["input_columns"] == ["PC0", "speed", "PC1"]


def test_the_motionmapper_attributes_hold_the_morlet_band_and_name_the_method() -> None:
    params = WaveletParams(method="motionmapper", omega0=5.0, pc_prefix="PC")
    band = morlet_band(params.f_min, params.f_max, params.n_freq, 5.0)

    attrs = wavelet_attrs(params, 30.0, ["PC0", "speed", "PC1"])

    assert list(attrs) == [
        "frequencies_hz",
        "scales",
        "wavelet",
        "fps",
        "pc_cols",
        "input_columns",
        "method",
        "omega0",
    ]
    assert attrs["frequencies_hz"] == band.frequencies.tolist()
    assert attrs["scales"] == band.scales.tolist()
    assert attrs["wavelet"] == "morlet"
    assert attrs["fps"] == 30.0
    assert attrs["pc_cols"] == ["PC0", "PC1"]
    assert attrs["input_columns"] == ["PC0", "speed", "PC1"]
    assert attrs["method"] == "motionmapper"
    assert attrs["omega0"] == 5.0


def test_a_reflect_edge_is_named_after_omega0_in_the_motionmapper_attributes() -> None:
    zero = WaveletParams(method="motionmapper", omega0=5.0)
    reflect = WaveletParams(method="motionmapper", omega0=5.0, edge="reflect")

    assert "edge" not in wavelet_attrs(zero, 30.0, ["PC0"])
    attrs = wavelet_attrs(reflect, 30.0, ["PC0"])
    assert list(attrs)[-2:] == ["omega0", "edge"]
    assert attrs["edge"] == "reflect"


# The method and omega0 params.


@pytest.mark.parametrize("params", [WaveletParams(), WaveletParams(method="pywt")])
def test_the_pywt_method_dumps_without_method_omega0_edge_and_kernel(
    params: WaveletParams,
) -> None:
    dumped = params.identity_dump()

    left_out = ("method", "omega0", "edge", "kernel")
    assert not set(left_out) & set(dumped)
    full = WaveletParams().model_dump()
    assert dumped == {k: v for k, v in full.items() if k not in left_out}


def test_the_motionmapper_method_dumps_method_and_omega0_and_no_wavelet() -> None:
    dumped = WaveletParams(method="motionmapper", omega0=5.0).identity_dump()

    assert dumped["method"] == "motionmapper"
    assert dumped["omega0"] == 5.0
    assert "wavelet" not in dumped
    assert dumped["f_min"] == 0.2


def test_the_default_wavelet_beside_motionmapper_is_accepted_and_left_out_of_identity() -> (
    None
):
    plain = WaveletParams(method="motionmapper", omega0=5.0)
    explicit = WaveletParams(method="motionmapper", omega0=5.0, wavelet="cmor1.5-1.0")

    assert explicit.identity_dump() == plain.identity_dump()


def test_a_full_model_dump_rebuilds_a_motionmapper_params() -> None:
    plain = WaveletParams(method="motionmapper", omega0=5.0)

    rebuilt = WaveletParams(**plain.model_dump())

    assert rebuilt.identity_dump() == plain.identity_dump()


def test_motionmapper_without_omega0_is_refused_naming_omega0_and_berman() -> None:
    with pytest.raises(ValueError, match=r"omega0.*motionmapper.*5"):
        _ = WaveletParams(method="motionmapper")


def test_omega0_under_pywt_is_refused_naming_the_method() -> None:
    with pytest.raises(ValueError, match=r"omega0.*method: motionmapper"):
        _ = WaveletParams(omega0=5.0)


def test_another_wavelet_beside_motionmapper_is_refused() -> None:
    with pytest.raises(
        ValueError, match=r"wavelet names a PyWavelets wavelet.*Morlet.*omega0"
    ):
        _ = WaveletParams(method="motionmapper", omega0=5.0, wavelet="cmor2.5-1.0")


def test_an_omega0_of_zero_is_refused() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        _ = WaveletParams(method="motionmapper", omega0=0.0)


@pytest.mark.parametrize(
    ("without", "payload", "dumped"),
    [
        ("omega0", {"method": "motionmapper"}, {"method": "motionmapper"}),
        ("method", {"omega0": 5.0}, {"omega0": 5.0}),
        ("wavelet", {"method": "motionmapper", "omega0": 5.0}, {"omega0": 5.0}),
        (
            "edge",
            {"method": "motionmapper", "omega0": 5.0},
            {"method": "motionmapper", "omega0": 5.0},
        ),
    ],
)
def test_a_narrowed_model_validates_without_a_verdict_and_dumps_an_identity(
    without: str, payload: dict[str, object], dumped: dict[str, object]
) -> None:
    narrowed = narrowed_params(WaveletParams, {without})

    identity = narrowed.model_validate(payload).identity_dump()

    assert without not in identity
    assert {k: identity[k] for k in dumped} == dumped


def test_a_narrowed_model_dumps_as_the_full_model_does() -> None:
    narrowed = narrowed_params(WaveletParams, {"method", "omega0"}).model_validate({})

    assert narrowed.identity_dump() == WaveletParams().identity_dump()


# The edge param.


def test_the_zero_edge_is_the_default_and_leaves_identity_unchanged() -> None:
    plain = WaveletParams(method="motionmapper", omega0=5.0)
    explicit = WaveletParams(method="motionmapper", omega0=5.0, edge="zero")

    assert plain.edge == "zero"
    assert "edge" not in plain.identity_dump()
    assert explicit.identity_dump() == plain.identity_dump()
    assert "edge" not in WaveletParams().identity_dump()


def test_the_reflect_edge_enters_identity_and_survives_a_dump_round_trip() -> None:
    plain = WaveletParams(method="motionmapper", omega0=5.0)
    reflect = WaveletParams(method="motionmapper", omega0=5.0, edge="reflect")

    assert reflect.identity_dump()["edge"] == "reflect"
    assert reflect.identity_dump() != plain.identity_dump()
    assert WaveletParams(**reflect.model_dump()).edge == "reflect"


def test_an_unknown_edge_is_refused() -> None:
    with pytest.raises(ValidationError, match="edge"):
        _ = WaveletParams.model_validate(
            {"method": "motionmapper", "omega0": 5.0, "edge": "wrap"}
        )


def test_a_reflect_edge_under_pywt_is_refused_naming_the_method() -> None:
    with pytest.raises(ValueError, match=r"edge.*method: motionmapper"):
        _ = WaveletParams(edge="reflect")


def test_the_edge_reaches_the_motionmapper_spectra() -> None:
    signal = np.random.default_rng(11).standard_normal((300, 2))
    zero = WaveletParams(method="motionmapper", omega0=5.0, f_min=1.0, f_max=4.0)
    reflect = zero.model_copy(update={"edge": "reflect"})

    np.testing.assert_array_equal(
        wavelet_spectra(signal, zero, 30.0),
        morlet_log_amplitude(signal, morlet_band(1.0, 4.0, 25, 5.0), 30.0, -3.0),
    )
    assert not np.array_equal(
        wavelet_spectra(signal, reflect, 30.0), wavelet_spectra(signal, zero, 30.0)
    )


# The dispatch.


def test_the_pywt_method_dispatches_to_the_float32_log_power() -> None:
    params = WaveletParams(f_min=1.0, f_max=4.0, n_freq=3, log_floor=-2.0)
    signal = np.random.default_rng(1).standard_normal((200, 2))
    band = wavelet_band(params.wavelet, 1.0, 4.0, 3, 30.0)

    out = wavelet_spectra(signal, params, 30.0)

    np.testing.assert_array_equal(
        out, log_power(signal, band, params.wavelet, 30.0, -2.0)
    )
    assert out.dtype == np.float32
    assert wavelet_dtype(params) == np.float32


def test_the_motionmapper_method_dispatches_to_the_float64_log_amplitude() -> None:
    params = WaveletParams(
        method="motionmapper",
        omega0=5.0,
        f_min=1.0,
        f_max=4.0,
        n_freq=3,
        log_floor=-2.0,
    )
    signal = np.random.default_rng(1).standard_normal((200, 2))

    out = wavelet_spectra(signal, params, 30.0)

    np.testing.assert_array_equal(
        out, morlet_log_amplitude(signal, morlet_band(1.0, 4.0, 3, 5.0), 30.0, -2.0)
    )
    assert out.dtype == np.float64
    assert wavelet_dtype(params) == np.float64


@pytest.mark.parametrize(
    "params",
    [WaveletParams(), WaveletParams(method="motionmapper", omega0=5.0)],
    ids=["pywt", "motionmapper"],
)
def test_an_empty_series_is_refused_the_same_way_under_both_methods(
    params: WaveletParams,
) -> None:
    with pytest.raises(ValueError, match="empty"):
        _ = wavelet_spectra(np.empty((0, 2)), params, 30.0)


# The Morlet log-amplitude transform.

FPS = 50.0
OMEGA0 = 5.0


def _flat_log_amplitude(omega0: float) -> float:
    """The log amplitude of a unit cosine at any band frequency."""
    d = omega0 - math.sqrt(omega0**2 + 2)
    return d**2 / 8 - math.log(2 * math.sqrt(2 * math.pi))


def test_the_morlet_band_holds_float64_frequencies_and_scales_from_the_formula() -> (
    None
):
    band = morlet_band(0.5, 20.0, 25, OMEGA0)

    frequencies = np.logspace(math.log2(0.5), math.log2(20.0), 25, base=2.0)
    scales = (OMEGA0 + math.sqrt(2.0 + OMEGA0**2)) / (4.0 * math.pi * frequencies)
    assert band.omega0 == OMEGA0
    assert band.frequencies.dtype == np.float64
    assert band.scales.dtype == np.float64
    assert np.array_equal(band.frequencies, frequencies)
    assert np.array_equal(band.scales, scales)
    assert bool(np.all(np.diff(band.frequencies) > 0))
    assert not band.frequencies.flags.writeable
    assert not band.scales.flags.writeable
    assert morlet_band(0.5, 20.0, 25, OMEGA0) is band


@pytest.mark.parametrize("omega0", [5.0, 6.0])
def test_a_unit_cosine_at_a_band_frequency_has_one_log_amplitude_at_every_frequency(
    omega0: float,
) -> None:
    band = morlet_band(0.5, 5.0, 5, omega0)
    n_time = 4001
    time = np.arange(n_time) / FPS
    signal = np.stack([np.cos(2 * np.pi * f * time) for f in band.frequencies], axis=1)

    out = morlet_log_amplitude(signal, band, FPS, -np.inf)

    margin = math.ceil(8 * band.scales[0] * FPS)
    interior = slice(margin, n_time - margin)
    for j in range(len(band.frequencies)):
        np.testing.assert_allclose(
            out[interior, j * len(band.frequencies) + j],
            _flat_log_amplitude(omega0),
            atol=1e-9,
            rtol=0,
        )


def test_the_fft_transform_equals_a_direct_convolution_with_the_morlet_kernel() -> None:
    """Every row matches, the edges included, at 1e-9.

    The band keeps ``s * fps`` at least 8 samples and the series is longer than
    ``8 s fps``, so neither the aliasing of the sampled kernel nor the wrap of the
    padded transform reaches that tolerance.
    """
    band = morlet_band(2.0, 5.0, 4, OMEGA0)
    n_time = 201
    series = np.random.default_rng(7).standard_normal(n_time)
    assert float(np.min(band.scales)) * FPS >= 8
    assert n_time > 8 * float(np.max(band.scales)) * FPS
    dt = 1.0 / FPS
    lags = (np.arange(n_time)[:, None] - np.arange(n_time)[None, :]) * dt

    out = morlet_log_amplitude(series[:, None], band, FPS, -np.inf)

    for j, s in enumerate(band.scales):
        kernel = (
            np.pi**-0.25
            / np.sqrt(2 * np.pi * s)
            * np.exp(-1j * OMEGA0 * lags / s)
            * np.exp(-(lags**2) / (2 * s**2))
        )
        q = dt * (kernel @ series)
        amplitude = (
            np.abs(q)
            * np.pi**-0.25
            * np.exp(0.25 * (OMEGA0 - np.sqrt(OMEGA0**2 + 2)) ** 2)
            / np.sqrt(2 * s)
        )
        np.testing.assert_allclose(out[:, j], np.log(amplitude), atol=1e-9, rtol=0)


def test_the_output_is_float64() -> None:
    band = morlet_band(0.5, 5.0, 3, OMEGA0)
    signal = np.random.default_rng(0).standard_normal((300, 1))

    assert morlet_log_amplitude(signal, band, FPS, -3.0).dtype == np.float64


def test_a_zero_column_gives_the_floor_and_the_floor_clamps_from_below_only() -> None:
    band = morlet_band(0.5, 5.0, 5, OMEGA0)
    time = np.arange(2001) / FPS
    cosine = np.cos(2 * np.pi * band.frequencies[2] * time)[:, None]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zeros = morlet_log_amplitude(np.zeros((300, 1)), band, FPS, -4.5)
        unfloored = morlet_log_amplitude(cosine, band, FPS, -np.inf)
        above = morlet_log_amplitude(cosine, band, FPS, -2.0)
        below = morlet_log_amplitude(cosine, band, FPS, -1.0)

    assert np.all(zeros == -4.5)
    flat = _flat_log_amplitude(OMEGA0)
    assert -2.0 < flat < -1.0
    np.testing.assert_array_equal(above, np.maximum(unfloored, -2.0))
    np.testing.assert_array_equal(below, np.maximum(unfloored, -1.0))
    assert above[1000, 2] == pytest.approx(flat, abs=1e-9)
    assert below[1000, 2] == -1.0


def test_a_nan_blanks_eight_scales_on_each_side_in_its_own_column_only() -> None:
    band = morlet_band(0.5, 5.0, 5, OMEGA0)
    rng = np.random.default_rng(3)
    signal = rng.standard_normal((2001, 2))
    center = 1000
    signal[center, 0] = np.nan

    out = morlet_log_amplitude(signal, band, FPS, -5.0)

    assert math.ceil(8 * band.scales[0] * FPS) == 650
    rows = np.arange(2001)
    for j, s in enumerate(band.scales):
        reach = math.ceil(8 * s * FPS)
        blank = (rows >= center - reach) & (rows <= center + reach)
        np.testing.assert_array_equal(np.isnan(out[:, j]), blank)
    assert bool(np.all(np.isfinite(out[:, 5:])))
    assert np.flatnonzero(np.isnan(out[:, 0]))[[0, -1]].tolist() == [350, 1650]


def test_two_columns_give_the_first_columns_frequencies_first() -> None:
    band = morlet_band(1.0, 4.0, 3, OMEGA0)
    signal = np.random.default_rng(5).standard_normal((400, 2))

    both = morlet_log_amplitude(signal, band, FPS, -5.0)
    first = morlet_log_amplitude(signal[:, :1], band, FPS, -5.0)
    second = morlet_log_amplitude(signal[:, 1:], band, FPS, -5.0)

    assert both.shape == (400, 6)
    np.testing.assert_array_equal(both[:, :3], first)
    np.testing.assert_array_equal(both[:, 3:], second)


# The edge rule of the Morlet transform.


def test_the_zero_edge_is_the_default_rule_of_the_transform() -> None:
    band = morlet_band(0.5, 5.0, 5, OMEGA0)
    for n_time in (400, 401):
        signal = np.random.default_rng(n_time).standard_normal((n_time, 2))

        np.testing.assert_array_equal(
            morlet_log_amplitude(signal, band, FPS, -5.0, edge="zero"),
            morlet_log_amplitude(signal, band, FPS, -5.0),
        )


@pytest.mark.parametrize("n_time", [1500, 1501])
def test_the_reflect_edge_changes_only_rows_within_eight_scales_of_an_end(
    n_time: int,
) -> None:
    band = morlet_band(0.5, 5.0, 5, OMEGA0)
    signal = np.random.default_rng(7).standard_normal((n_time, 2)) + 3.0

    zero = morlet_log_amplitude(signal, band, FPS, -np.inf, edge="zero")
    reflect = morlet_log_amplitude(signal, band, FPS, -np.inf, edge="reflect")

    rows = np.arange(n_time)
    distance = np.minimum(rows, n_time - 1 - rows)
    for j, scale in enumerate(band.scales):
        reach = math.ceil(8 * scale * FPS)
        inside = distance <= reach
        for column in range(2):
            index = column * len(band.scales) + j
            np.testing.assert_allclose(
                reflect[~inside, index], zero[~inside, index], atol=1e-9, rtol=0
            )
            assert (
                float(np.max(np.abs(reflect[inside, index] - zero[inside, index])))
                > 0.1
            )


def test_the_reflect_edge_continues_a_cosine_that_is_even_about_each_end() -> None:
    band = morlet_band(1.0, 1.0, 1, OMEGA0)
    n_time = 501
    signal = np.cos(2 * np.pi * np.arange(n_time) / FPS)[:, None]

    zero = morlet_log_amplitude(signal, band, FPS, -np.inf, edge="zero")
    reflect = morlet_log_amplitude(signal, band, FPS, -np.inf, edge="reflect")

    np.testing.assert_allclose(
        reflect[:, 0], _flat_log_amplitude(OMEGA0), atol=1e-6, rtol=0
    )
    assert abs(zero[0, 0] - _flat_log_amplitude(OMEGA0)) > 0.3


def test_the_reflect_edge_reads_a_nan_as_zero_and_blanks_the_same_rows() -> None:
    band = morlet_band(0.5, 5.0, 5, OMEGA0)
    signal = np.random.default_rng(3).standard_normal((2001, 1))
    signal[1000, 0] = np.nan

    zero = morlet_log_amplitude(signal, band, FPS, -5.0, edge="zero")
    reflect = morlet_log_amplitude(signal, band, FPS, -5.0, edge="reflect")

    np.testing.assert_array_equal(np.isnan(reflect), np.isnan(zero))


def test_the_reflect_edge_accepts_a_series_of_one_sample() -> None:
    band = morlet_band(0.5, 5.0, 3, OMEGA0)

    out = morlet_log_amplitude(np.ones((1, 1)), band, FPS, -5.0, edge="reflect")

    assert out.shape == (1, 3)
    assert bool(np.all(np.isfinite(out)))


FLOOR = -3.0
N_CLAMP_ROWS = 1000


def _clamp_spectra(clamped_share: float, *, n_freq: int = 2) -> np.ndarray:
    """One column's spectra, *clamped_share* of them at the floor."""
    n_clamped = round(clamped_share * N_CLAMP_ROWS)
    spectra = np.full((N_CLAMP_ROWS, n_freq), FLOOR + 1.0)
    spectra[:n_clamped] = FLOOR
    return spectra


def _clamp_messages(
    values: np.ndarray, in_cols: list[str], caplog: pytest.LogCaptureFixture
) -> list[str]:
    params = WaveletParams(n_freq=values.shape[1] // len(in_cols), log_floor=FLOOR)
    with caplog.at_level(logging.WARNING):
        warn_if_mostly_clamped(values, in_cols, params, "[test-wavelet]")
    return [record.getMessage() for record in caplog.records]


def test_a_column_with_almost_every_coefficient_at_the_floor_warns_with_its_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    [message] = _clamp_messages(_clamp_spectra(0.995), ["a"], caplog)

    assert message.startswith("[test-wavelet]")
    assert "'a'" in message
    assert "1,990 of 2,000 finite coefficients" in message
    assert f"log_floor {FLOOR}" in message
    assert "lowering log_floor restores a column whose values are small" in message
    assert "does not vary carries nothing at any floor" in message


def test_a_column_at_the_threshold_warns_and_one_just_under_it_does_not(
    caplog: pytest.LogCaptureFixture,
) -> None:
    at_threshold = _clamp_messages(
        _clamp_spectra(CLAMPED_SHARE_THRESHOLD), ["a"], caplog
    )
    caplog.clear()
    under = _clamp_messages(_clamp_spectra(0.98), ["a"], caplog)

    assert (
        len(at_threshold) == 1
        and "1,980 of 2,000 finite coefficients" in at_threshold[0]
    )
    assert under == []


def test_a_fully_clamped_column_still_warns_with_every_count_at_the_floor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    [message] = _clamp_messages(_clamp_spectra(1.0), ["a"], caplog)

    assert "2,000 of 2,000 finite coefficients" in message


def test_a_column_with_no_finite_coefficient_does_not_warn_or_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    values = np.full((N_CLAMP_ROWS, 2), np.nan)

    assert _clamp_messages(values, ["a"], caplog) == []


def test_blank_coefficients_are_left_out_of_the_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spectra = _clamp_spectra(1.0)
    spectra[: N_CLAMP_ROWS // 2] = np.nan
    spectra[N_CLAMP_ROWS // 2 : N_CLAMP_ROWS // 2 + 5, 0] = FLOOR + 1.0

    [message] = _clamp_messages(spectra, ["a"], caplog)

    assert "995 of 1,000 finite coefficients" in message


def test_every_mostly_clamped_column_is_listed_with_its_own_counts_in_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    values = np.hstack(
        [_clamp_spectra(0.995), _clamp_spectra(1.0), _clamp_spectra(0.5)]
    )

    [message] = _clamp_messages(values, ["a", "b", "c"], caplog)

    assert "'a' (1,990 of 2,000 finite coefficients)" in message
    assert "'b' (2,000 of 2,000 finite coefficients)" in message
    assert "'c'" not in message


def test_one_coefficient_above_the_floor_is_not_reported_as_a_full_clamp(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spectra = np.full((37_000, 1), FLOOR)
    spectra[0, 0] = FLOOR + 1.0

    [message] = _clamp_messages(spectra, ["a"], caplog)

    assert "36,999 of 37,000 finite coefficients" in message
    assert "37,000 of 37,000" not in message


# The support of the Morlet transform.

NYQUIST_FPS = 30.0
NEAR_NYQUIST_TOPS = [6.0, 12.0, 14.0]
EDGES: list[WaveletEdge] = ["zero", "reflect"]


def _support(band: MorletBand, fps: float) -> int:
    """The half support in samples that the transform reads: eight scales of the lowest frequency."""
    return math.ceil(8 * float(np.max(band.scales)) * fps)


def _truncated_kernel(scale: float, fps: float) -> np.ndarray:
    """The Morlet kernel of *scale* sampled every ``1 / fps`` seconds, to eight scales."""
    reach = math.ceil(8 * scale * fps)
    t = np.arange(-reach, reach + 1) / fps
    return (
        np.pi**-0.25
        / np.sqrt(2 * np.pi * scale)
        * np.exp(-1j * OMEGA0 * t / scale)
        * np.exp(-(t**2) / (2 * scale**2))
        / fps
    )


@pytest.mark.parametrize("top", NEAR_NYQUIST_TOPS)
@pytest.mark.parametrize("edge", EDGES)
def test_a_window_of_the_support_reproduces_the_whole_series_up_to_the_nyquist_band(
    top: float, edge: WaveletEdge
) -> None:
    """A band whose top frequency nears Nyquist (15 Hz at 30 fps) reads eight scales."""
    band = morlet_band(3.0, top, 5, OMEGA0)
    support = _support(band, NYQUIST_FPS)
    signal = np.random.default_rng(0).standard_normal((6000, 1))
    first, last = 3000 - 100, 3000 + 100

    whole = morlet_log_amplitude(signal, band, NYQUIST_FPS, -50.0, edge=edge)
    window = morlet_log_amplitude(
        signal[first - support : last + support + 1],
        band,
        NYQUIST_FPS,
        -50.0,
        edge=edge,
    )

    np.testing.assert_allclose(
        window[support : support + (last - first) + 1],
        whole[first : last + 1],
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("top", NEAR_NYQUIST_TOPS)
@pytest.mark.parametrize("edge", EDGES)
def test_a_row_does_not_depend_on_samples_beyond_the_support(
    top: float, edge: WaveletEdge
) -> None:
    band = morlet_band(3.0, top, 5, OMEGA0)
    signal = np.random.default_rng(1).standard_normal((6000, 1))

    longer = morlet_log_amplitude(signal, band, NYQUIST_FPS, -50.0, edge=edge)
    shorter = morlet_log_amplitude(signal[:5000], band, NYQUIST_FPS, -50.0, edge=edge)

    np.testing.assert_allclose(longer[:4500], shorter[:4500], atol=1e-9, rtol=0)


@pytest.mark.parametrize("top", NEAR_NYQUIST_TOPS)
@pytest.mark.parametrize("edge", EDGES)
def test_the_transform_is_the_sampled_kernel_to_eight_scales_convolved_linearly(
    top: float, edge: WaveletEdge
) -> None:
    """Every row equals the direct convolution of the padded series, ends included."""
    band = morlet_band(3.0, top, 4, OMEGA0)
    support = _support(band, NYQUIST_FPS)
    series = np.random.default_rng(2).standard_normal(400)
    padded = np.pad(
        series, support, mode="reflect" if edge == "reflect" else "constant"
    )
    normalization = np.pi**-0.25 * np.exp(0.25 * (OMEGA0 - np.sqrt(OMEGA0**2 + 2)) ** 2)

    out = morlet_log_amplitude(series[:, None], band, NYQUIST_FPS, -np.inf, edge=edge)

    for j, scale in enumerate(band.scales):
        kernel = _truncated_kernel(float(scale), NYQUIST_FPS)
        reach = (len(kernel) - 1) // 2
        q = np.convolve(padded, kernel)[support + reach : support + reach + len(series)]
        expected = np.log(np.abs(q) * normalization / np.sqrt(2 * scale))
        np.testing.assert_allclose(out[:, j], expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("edge", EDGES)
def test_a_series_shorter_than_the_support_is_padded_by_the_support(
    edge: WaveletEdge,
) -> None:
    band = morlet_band(3.0, 6.0, 3, OMEGA0)
    support = _support(band, NYQUIST_FPS)
    series = np.random.default_rng(4).standard_normal(20)
    assert len(series) < support

    short = morlet_log_amplitude(series[:, None], band, NYQUIST_FPS, -50.0, edge=edge)

    padded = np.pad(
        series, support, mode="reflect" if edge == "reflect" else "constant"
    )
    longer = morlet_log_amplitude(
        padded[:, None], band, NYQUIST_FPS, -50.0, edge="zero"
    )
    np.testing.assert_allclose(
        short, longer[support : support + len(series)], atol=1e-9, rtol=0
    )


def test_only_the_motionmapper_method_names_its_kernel_in_the_identity() -> None:
    """The transform of ``motionmapper`` is a sampled kernel, so its runs hash apart."""
    pywt = WaveletParams().identity_dump()
    morlet = WaveletParams(method="motionmapper", omega0=5.0).identity_dump()

    assert "kernel" not in pywt
    assert morlet["kernel"] == "sampled"
    assert WaveletParams(method="pywt").identity_dump() == pywt
    assert WaveletParams(
        method="motionmapper", omega0=5.0, edge="reflect"
    ).identity_dump() == {**morlet, "edge": "reflect"}


# The Fourier form of the Morlet transform.

# Stored values of ``morlet_log_amplitude`` as mosaic computed it before commit
# ``ee426680a`` sampled the kernel in time. They were written by loading
# ``wavelet.py`` of that commit's parent from the history (``git show
# ee426680a^:src/mosaic/behavior/feature_library/wavelet.py``), calling its
# ``morlet_log_amplitude`` on ``_reference_signal`` of each case below with the
# band ``REFERENCE_BAND``, ``REFERENCE_FPS`` and a floor of ``REFERENCE_FLOOR``,
# and keeping every ``REFERENCE_STRIDE``th row, with NaN as null. They are
# compared at 1e-9 in the natural log of the amplitude.
REFERENCE = GOLDEN_DIR / "morlet_fourier_reference.json"
REFERENCE_FPS = 10.0
REFERENCE_BAND = (1.0, 4.0, 3, OMEGA0)  # up to 0.8 of the Nyquist frequency
REFERENCE_FLOOR = -50.0
REFERENCE_STRIDE = 5
# Eight scales of the lowest frequency are 65 samples, so 40 and 41 are shorter.
REFERENCE_LENGTHS = (40, 41, 150, 151)
REFERENCE_CASES: list[tuple[int, WaveletEdge, bool]] = [
    (n_time, edge, missing)
    for n_time in REFERENCE_LENGTHS
    for edge in EDGES
    for missing in (False, True)
]


def _reference_id(n_time: int, edge: WaveletEdge, missing: bool) -> str:
    return f"{n_time}-{edge}-{'missing' if missing else 'whole'}"


def _reference_signal(n_time: int, missing: bool) -> np.ndarray:
    """A slow drift, two sines and a fast one, with one sample blank if *missing*."""
    t = np.arange(n_time, dtype=np.float64)
    signal = (
        np.sin(0.9 * t) + 0.5 * np.sin(2.3 * t + 1.0) + 0.3 * np.sin(2.9 * t) + 0.01 * t
    )
    if missing:
        signal[n_time - 3] = np.nan
    return signal[:, None]


def _fourier(
    signal: np.ndarray, band: MorletBand, fps: float, edge: WaveletEdge = "zero"
) -> np.ndarray:
    return morlet_log_amplitude(
        signal, band, fps, REFERENCE_FLOOR, edge=edge, kernel="fourier"
    )


@pytest.mark.parametrize(
    ("n_time", "edge", "missing"),
    REFERENCE_CASES,
    ids=[_reference_id(*case) for case in REFERENCE_CASES],
)
def test_the_fourier_kernel_gives_the_values_of_the_earlier_transform(
    n_time: int, edge: WaveletEdge, missing: bool
) -> None:
    stored = json.loads(REFERENCE.read_text())[_reference_id(n_time, edge, missing)]
    expected = np.array(stored, dtype=np.float64)

    out = _fourier(
        _reference_signal(n_time, missing),
        morlet_band(*REFERENCE_BAND),
        REFERENCE_FPS,
        edge,
    )

    np.testing.assert_allclose(
        out[::REFERENCE_STRIDE], expected, atol=1e-9, rtol=0, equal_nan=True
    )


def test_the_sampled_kernel_is_the_default_and_differs_near_the_nyquist_band() -> None:
    band = morlet_band(*REFERENCE_BAND)
    signal = _reference_signal(151, False)

    default = morlet_log_amplitude(signal, band, REFERENCE_FPS, REFERENCE_FLOOR)
    sampled = morlet_log_amplitude(
        signal, band, REFERENCE_FPS, REFERENCE_FLOOR, kernel="sampled"
    )

    np.testing.assert_array_equal(default, sampled)
    assert float(np.max(np.abs(_fourier(signal, band, REFERENCE_FPS) - sampled))) > 0.1


def test_the_fourier_kernel_reads_beyond_the_blank_rows_of_a_missing_value() -> None:
    """The 0 read for a NaN reaches rows outside the reach that is blanked."""
    band = morlet_band(3.0, 4.0, 2, OMEGA0)
    signal = 100.0 + np.random.default_rng(3).standard_normal((600, 1))
    holed = signal.copy()
    holed[300] = np.nan
    zeroed = signal.copy()
    zeroed[300] = 0.0

    out = _fourier(holed, band, REFERENCE_FPS)

    reference = _fourier(zeroed, band, REFERENCE_FPS)
    finite = np.isfinite(out)
    np.testing.assert_array_equal(out[finite], reference[finite])
    reach = math.ceil(8 * band.scales[-1] * REFERENCE_FPS)
    far = np.abs(np.arange(600) - 300) > reach
    moved = np.abs(out[:, -1] - _fourier(signal, band, REFERENCE_FPS)[:, -1])
    assert float(np.max(moved[far])) > 0.01


def test_the_kernel_enters_the_identity_as_its_value_under_motionmapper_only() -> None:
    plain = WaveletParams(method="motionmapper", omega0=5.0)
    fourier = WaveletParams(method="motionmapper", omega0=5.0, kernel="fourier")

    assert plain.kernel == "sampled"
    assert plain.identity_dump()["kernel"] == "sampled"
    assert fourier.identity_dump() == {**plain.identity_dump(), "kernel": "fourier"}
    assert "kernel" not in WaveletParams().identity_dump()
    assert WaveletParams(**WaveletParams().model_dump()).kernel == "sampled"
    assert WaveletParams(**fourier.model_dump()).kernel == "fourier"


def test_the_fourier_kernel_under_pywt_is_refused_naming_the_method() -> None:
    with pytest.raises(ValueError, match=r"kernel.*method: motionmapper"):
        _ = WaveletParams(kernel="fourier")


def test_an_unknown_kernel_is_refused() -> None:
    with pytest.raises(ValidationError, match="kernel"):
        _ = WaveletParams.model_validate(
            {"method": "motionmapper", "omega0": 5.0, "kernel": "analytic"}
        )


def test_a_model_without_the_kernel_field_keeps_the_identity_of_the_sampled_one() -> (
    None
):
    payload: dict[str, object] = {"method": "motionmapper", "omega0": 5.0}

    identity = (
        narrowed_params(WaveletParams, {"kernel"})
        .model_validate(payload)
        .identity_dump()
    )

    assert identity == WaveletParams.model_validate(payload).identity_dump()


def test_the_attributes_name_the_kernel_only_when_it_is_fourier() -> None:
    plain = WaveletParams(method="motionmapper", omega0=5.0)
    fourier = plain.model_copy(update={"kernel": "fourier"})

    assert "kernel" not in wavelet_attrs(plain, 30.0, ["PC0"])
    assert wavelet_attrs(fourier, 30.0, ["PC0"])["kernel"] == "fourier"


@pytest.mark.parametrize("kernel", ["sampled", "fourier"])
def test_the_kernel_reaches_the_motionmapper_spectra(kernel: WaveletKernel) -> None:
    signal = np.random.default_rng(11).standard_normal((300, 2))
    params = WaveletParams(
        method="motionmapper", omega0=5.0, f_min=1.0, f_max=4.0, kernel=kernel
    )

    np.testing.assert_array_equal(
        wavelet_spectra(signal, params, 10.0),
        morlet_log_amplitude(
            signal, morlet_band(1.0, 4.0, 25, 5.0), 10.0, -3.0, kernel=kernel
        ),
    )
