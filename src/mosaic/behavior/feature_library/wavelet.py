"""Continuous wavelet transform of numeric columns, shared by the wavelet features.

The transform is a continuous wavelet transform with PyWavelets, by default the
complex Morlet wavelet ``cmor1.5-1.0`` at 25 frequencies. Each column gives the
natural log of the squared coefficient magnitude, clamped from below at
``log_floor``. Frequencies are geometrically spaced in ``[f_min, f_max]``, with
equal steps in log2 frequency.

**Dtypes.** The scales are float32 and each column is one ``pywt.cwt`` call. The
power is cast to float32 before the float32 ``tiny`` is added and the log taken,
then the clamp applies. A float64 computation of ``log(abs(coeffs) ** 2 + tiny)``
differs from this by up to 2.6e-4 relative, so a caller that matches the output
bit for bit repeats this sequence.

A second transform, :func:`morlet_log_amplitude`, follows Berman et al. 2014
("Mapping the stereotyped behaviour of freely moving fruit flies", J. R. Soc.
Interface 11:20140672). A Morlet wavelet of scale ``s`` seconds, with
``s = (omega0 + sqrt(2 + omega0**2)) / (4 * pi * f)`` at frequency ``f``, has the
Fourier factor ``H(w) = pi**-0.25 * sqrt(s) * exp(-(s * w + omega0) ** 2 / 2)`` at
angular frequency ``w``, and so the kernel
``pi**-0.25 * exp(-i * omega0 * t / s) * exp(-t**2 / (2 * s**2)) / sqrt(2 * pi * s)``
in time. Each column is convolved linearly, by FFT, with that kernel sampled every
``1 / fps`` seconds and cut at ``8 * s * fps`` samples on each side, where the
envelope is below 1.3e-14 of its peak. The series is padded by the longest such
reach, by default with zeros, the linear convolution of a finite series (Berman et
al. 2014, eq. C1). A coefficient therefore reads the samples within eight scales
of its row and no others, whatever the band or the length of the series. The log
amplitude is
``log(|q| * pi**-0.25 * exp((omega0 - sqrt(omega0**2 + 2)) ** 2 / 4) / sqrt(2 * s))``,
which gives a unit sinusoid at any band frequency one value. It runs in float64
throughout, and its output is float64.

``kernel`` chooses how the second transform applies the wavelet. ``sampled``, the
default, is the convolution above. ``fourier`` multiplies the spectrum of the
whole padded series by ``H(w)``, sampled on the FFT grid up to the Nyquist
frequency. It is the form of mosaic before 0.29.0, kept to match results that
were made with it. Far below the Nyquist frequency the two agree to rounding on a
series longer than the longest reach. ``H`` has not fallen to zero at the Nyquist
frequency for a band near it, the grid cuts it off with a step, and a coefficient
of such a band then depends on the whole series and on its length.

**Methods.** ``method`` chooses between them. ``pywt``, the default, is the
transform above. ``motionmapper`` is the second transform. :func:`wavelet_spectra`,
:func:`wavelet_dtype` and :func:`wavelet_attrs` are the one place the choice is
made. Both wavelet features call them, or :func:`spectra_on_frames`, which
places the rows of a series on their frames, and no transform function directly.

``who`` in the functions below is the name of the feature that opens each error
message.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, ClassVar, Literal, Self, override

import numpy as np
import numpy.typing as npt
import pandas as pd
import pywt
from pydantic import Field, model_validator
from scipy.signal import fftconvolve

from mosaic.core.params import Declared, Params, has_fields
from mosaic.core.timebase import frame_step

from .helpers import feature_columns

__all__ = [
    "CLAMPED_SHARE_THRESHOLD",
    "MorletBand",
    "WaveletBand",
    "WaveletEdge",
    "WaveletKernel",
    "WaveletMethod",
    "WaveletParams",
    "half_support",
    "log_power",
    "morlet_band",
    "morlet_log_amplitude",
    "spectra_on_frames",
    "warn_if_every_nth_frame",
    "warn_if_mostly_clamped",
    "wavelet_attrs",
    "wavelet_band",
    "wavelet_columns",
    "wavelet_dtype",
    "wavelet_input_columns",
    "wavelet_spectra",
]

log = logging.getLogger(__name__)

CLAMPED_SHARE_THRESHOLD = 0.99
"""The share of a column's finite coefficients at ``log_floor`` that draws a warning."""

_F_MIN_DESCRIPTION = "Minimum frequency of the CWT frequency band."

_F_MAX_DESCRIPTION = "Maximum frequency of the CWT frequency band."

_N_FREQ_DESCRIPTION = (
    "Number of frequency bins, dyadically spaced between f_min and f_max."
)

_METHOD_DESCRIPTION = (
    "The transform. pywt is the PyWavelets wavelet named by wavelet, with its "
    "float32 log power. motionmapper is the Morlet wavelet of Berman et al. "
    "2014 with omega0, its normalized amplitude by FFT, applied as kernel says "
    "to the series padded as edge says, and the float64 log amplitude."
)

_EDGE_DESCRIPTION = (
    "How motionmapper pads each series at its two ends before the transform. "
    "zero pads with zeros, the linear convolution of a finite series (Berman et "
    "al. 2014, eq. C1). reflect mirrors the series about its end samples "
    "(numpy.pad mode reflect). The rule changes only rows within about eight "
    "scales of an end, except under kernel fourier, where in a band near the "
    "Nyquist frequency it changes rows farther in. Applies under method "
    "motionmapper only."
)

_KERNEL_DESCRIPTION = (
    "How motionmapper applies the Morlet wavelet. sampled convolves the series "
    "with the wavelet sampled every 1 / fps seconds and cut at eight scales, so "
    "a row reads the rows within eight scales of it. fourier multiplies the "
    "spectrum of the whole padded series by the wavelet's Fourier factor. "
    "Choose it only to match results that were made with it, as mosaic before "
    "0.29.0 made them. Far below half the frame rate the two agree on a series "
    "longer than eight scales of f_min. Near it, fourier gives other values, "
    "which depend on the whole series and on its length, rows beyond those a "
    "missing value blanks and, under overlap_frames, the loaded length "
    "included. Applies under method motionmapper only."
)

_OMEGA0_DESCRIPTION = (
    "Central angular frequency of the Morlet wavelet. Required with method "
    "motionmapper and only then. Berman et al. 2014 use 5."
)

_DEFAULT_WAVELET = "cmor1.5-1.0"

_WAVELET_DESCRIPTION = (
    "Name of the PyWavelets continuous wavelet used for the CWT. It applies "
    "under method pywt only."
)

_LOG_FLOOR_DESCRIPTION = (
    "Minimum value the log-power spectrogram is clamped to, or the log "
    "amplitude under method motionmapper."
)

_PC_PREFIX_DESCRIPTION = (
    "Column-name prefix used to auto-detect principal-component input "
    "columns, for example PC0 and PC1."
)

_COLS_DESCRIPTION = (
    "Explicit input column names for the CWT. Unset, columns are "
    "auto-detected via pc_prefix, falling back to every numeric feature "
    "column when none match."
)

type WaveletMethod = Literal["pywt", "motionmapper"]
type WaveletEdge = Literal["zero", "reflect"]
type WaveletKernel = Literal["sampled", "fourier"]
type Float32Array = npt.NDArray[np.float32]
type Float64Array = npt.NDArray[np.float64]
type Complex128Array = npt.NDArray[np.complex128]


class WaveletParams(Params):
    """The band, wavelet, floor and input-column params of a wavelet feature."""

    f_min: Annotated[
        float,
        Field(gt=0),
        Declared(_F_MIN_DESCRIPTION, unit="Hz", descriptive_name="Minimum frequency"),
    ] = 0.2
    f_max: Annotated[
        float,
        Field(gt=0),
        Declared(_F_MAX_DESCRIPTION, unit="Hz", descriptive_name="Maximum frequency"),
    ] = 5.0
    n_freq: Annotated[
        int,
        Field(gt=0),
        Declared(_N_FREQ_DESCRIPTION, descriptive_name="Number of frequency bins"),
    ] = 25
    wavelet: Annotated[
        str, Declared(_WAVELET_DESCRIPTION, descriptive_name="PyWavelets wavelet name")
    ] = _DEFAULT_WAVELET
    log_floor: Annotated[
        float, Declared(_LOG_FLOOR_DESCRIPTION, descriptive_name="Minimum log value")
    ] = -3.0
    pc_prefix: Annotated[
        str,
        Declared(
            _PC_PREFIX_DESCRIPTION,
            descriptive_name="Prefix of principal component columns",
        ),
    ] = "PC"
    cols: Annotated[
        list[str] | None, Declared(_COLS_DESCRIPTION, descriptive_name="Columns to use")
    ] = None
    method: Annotated[
        WaveletMethod,
        Declared(_METHOD_DESCRIPTION, descriptive_name="Wavelet transform method"),
    ] = "pywt"
    omega0: Annotated[
        Annotated[float, Field(gt=0)] | None,
        Declared(
            _OMEGA0_DESCRIPTION, descriptive_name="Morlet central angular frequency"
        ),
    ] = None
    edge: Annotated[
        WaveletEdge, Declared(_EDGE_DESCRIPTION, descriptive_name="Edge padding method")
    ] = "zero"
    kernel: Annotated[
        WaveletKernel,
        Declared(_KERNEL_DESCRIPTION, descriptive_name="Morlet wavelet form"),
    ] = "sampled"

    value_terms: ClassVar[tuple[str, ...]] = ("kernel",)

    @model_validator(mode="after")
    def _method_fits_its_params(self) -> Self:
        if has_fields(self, "method", "omega0"):
            if self.method == "motionmapper" and self.omega0 is None:
                msg = (
                    "omega0 is required with method: motionmapper; "
                    "Berman et al. 2014 use 5"
                )
                raise ValueError(msg)
            if self.method == "pywt" and self.omega0 is not None:
                msg = "omega0 applies only with method: motionmapper"
                raise ValueError(msg)
        if (
            has_fields(self, "method", "edge")
            and self.method == "pywt"
            and self.edge != "zero"
        ):
            msg = "edge applies only with method: motionmapper"
            raise ValueError(msg)
        if (
            has_fields(self, "method", "kernel")
            and self.method == "pywt"
            and self.kernel != "sampled"
        ):
            msg = "kernel applies only with method: motionmapper"
            raise ValueError(msg)
        if (
            has_fields(self, "method", "wavelet")
            and self.method == "motionmapper"
            and self.wavelet != _DEFAULT_WAVELET
        ):
            msg = (
                "wavelet names a PyWavelets wavelet, and method: motionmapper "
                "uses the Morlet wavelet of omega0"
            )
            raise ValueError(msg)
        return self

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, less what leaves the result as it was.

        ``method`` is left out while it is ``pywt``, ``omega0`` while it is unset,
        ``edge`` while it is ``zero``, ``wavelet`` under ``motionmapper``, which
        does not read it, and ``kernel`` under ``pywt``, which does not read it.
        A run that sets none of them keeps the identity of a params set without
        them.

        Under ``motionmapper`` the dump holds ``kernel``, at its default too.
        A run written while the transform had only the Fourier form, before the
        sampled kernel, has no such term and holds other values than ``sampled``
        computes. The term is in :attr:`value_terms`, so ``mosaic reconcile``
        leaves such a run where it is.
        """
        dumped = super().identity_dump()
        if getattr(self, "method", "pywt") == "pywt":
            _ = dumped.pop("method", None)
        if getattr(self, "omega0", None) is None:
            _ = dumped.pop("omega0", None)
        if getattr(self, "edge", "zero") == "zero":
            _ = dumped.pop("edge", None)
        if getattr(self, "method", "pywt") == "motionmapper":
            _ = dumped.pop("wavelet", None)
            dumped["kernel"] = getattr(self, "kernel", "sampled")
        else:
            _ = dumped.pop("kernel", None)
        return dumped


@dataclass(frozen=True)
class WaveletBand:
    """The frequencies of a band in Hz and the wavelet scales that realize them."""

    frequencies: Float32Array
    scales: Float32Array


@lru_cache(maxsize=32)
def wavelet_band(
    wavelet: str, f_min: float, f_max: float, n_freq: int, fps: float
) -> WaveletBand:
    """Return the band of *n_freq* frequencies from *f_min* to *f_max* at *fps*.

    The result is cached on the arguments, and its arrays are read-only.

    Args:
        wavelet: The PyWavelets continuous wavelet name.
        f_min: The lowest frequency in Hz.
        f_max: The highest frequency in Hz.
        n_freq: The number of frequencies, spaced equally in log2 frequency.
        fps: The frame rate in frames per second.

    Returns:
        The float32 frequencies and scales.
    """
    freqs = np.logspace(math.log2(f_min), math.log2(f_max), n_freq, base=2.0)
    central_f: float = pywt.central_frequency(pywt.ContinuousWavelet(wavelet))
    scales = float(fps) / (freqs * central_f)
    frequencies = freqs.astype(np.float32)
    scales_f32 = scales.astype(np.float32)
    frequencies.setflags(write=False)
    scales_f32.setflags(write=False)
    return WaveletBand(frequencies=frequencies, scales=scales_f32)


@dataclass(frozen=True)
class MorletBand:
    """The frequencies of a band in Hz and the Morlet scales that realize them."""

    frequencies: Float64Array
    scales: Float64Array
    omega0: float


@lru_cache(maxsize=32)
def morlet_band(f_min: float, f_max: float, n_freq: int, omega0: float) -> MorletBand:
    """Return the band of *n_freq* frequencies from *f_min* to *f_max*.

    The scale at frequency ``f`` is
    ``(omega0 + sqrt(2 + omega0**2)) / (4 * pi * f)`` seconds, so the band does
    not depend on the frame rate. The result is cached on the arguments, and its
    arrays are float64 and read-only.

    Args:
        f_min: The lowest frequency in Hz.
        f_max: The highest frequency in Hz.
        n_freq: The number of frequencies, spaced equally in log2 frequency.
        omega0: The dimensionless Morlet center frequency.

    Returns:
        The ascending frequencies and their scales.
    """
    frequencies = np.logspace(math.log2(f_min), math.log2(f_max), n_freq, base=2.0)
    scales = (omega0 + math.sqrt(2.0 + omega0**2)) / (4.0 * math.pi * frequencies)
    frequencies.setflags(write=False)
    scales.setflags(write=False)
    return MorletBand(frequencies=frequencies, scales=scales, omega0=omega0)


def wavelet_attrs(
    params: WaveletParams, fps: float, in_cols: list[str]
) -> dict[str, object]:
    """The attributes a wavelet feature attaches to its output frame.

    Args:
        params: The feature's wavelet params.
        fps: The frame rate of the input.
        in_cols: The input columns, in the order transformed.

    Returns:
        The band, wavelet, frame rate and input columns, keyed by name. Under
        ``motionmapper`` the wavelet is ``"morlet"``, the scales are in seconds,
        and ``method`` and ``omega0`` follow the input columns, then ``edge``
        unless it is ``zero`` and ``kernel`` unless it is ``sampled``.
    """
    head: dict[str, object]
    tail: dict[str, object] = {}
    if params.method == "motionmapper":
        band = _morlet_band_of(params)
        head = {
            "frequencies_hz": band.frequencies.tolist(),
            "scales": band.scales.tolist(),
            "wavelet": "morlet",
        }
        tail = {"method": params.method, "omega0": band.omega0}
        if params.edge != "zero":
            tail["edge"] = params.edge
        if params.kernel != "sampled":
            tail["kernel"] = params.kernel
    else:
        pywt_band = _pywt_band_of(params, fps)
        head = {
            "frequencies_hz": pywt_band.frequencies.tolist(),
            "scales": pywt_band.scales.tolist(),
            "wavelet": str(params.wavelet),
        }
    return {
        **head,
        "fps": float(fps),
        "pc_cols": [c for c in in_cols if c.startswith(params.pc_prefix)],
        "input_columns": list(map(str, in_cols)),
        **tail,
    }


def wavelet_dtype(params: WaveletParams) -> type[np.float32] | type[np.float64]:
    """The dtype of the spectra: float32 under ``pywt``, float64 under ``motionmapper``."""
    return np.float64 if params.method == "motionmapper" else np.float32


def wavelet_spectra(
    signal: Float64Array, params: WaveletParams, fps: float
) -> Float32Array | Float64Array:
    """Return the log spectra of each column of *signal* under ``params.method``.

    Args:
        signal: The series, one column each, shape ``(n_time, n_columns)``.
        params: The feature's wavelet params.
        fps: The frame rate in frames per second.

    Returns:
        Array of shape ``(n_time, n_columns * n_freq)`` of dtype
        :func:`wavelet_dtype`, columns as :func:`wavelet_columns` names them.

    Raises:
        ValueError: If *signal* has no rows, under either method.
    """
    if params.method == "motionmapper":
        return morlet_log_amplitude(
            signal,
            _morlet_band_of(params),
            fps,
            params.log_floor,
            params.edge,
            params.kernel,
        )
    return log_power(
        signal, _pywt_band_of(params, fps), params.wavelet, fps, params.log_floor
    )


def spectra_on_frames(
    signal: Float64Array,
    at: npt.NDArray[np.int64],
    n_frames: int,
    params: WaveletParams,
    fps: float,
) -> Float32Array | Float64Array:
    """Return the spectra of a series whose rows lie at frames of a longer axis.

    The rows are placed on *n_frames* consecutive frames, the frames without a
    row reading as NaN, and :func:`wavelet_spectra` runs on that axis.

    Args:
        signal: The series, one column each, shape ``(n_rows, n_columns)``.
        at: The position of each row on the axis, without repeats.
        n_frames: The length of the axis.
        params: The feature's wavelet params.
        fps: The frame rate in frames per second.

    Returns:
        The spectra at the rows of *signal*, shape
        ``(n_rows, n_columns * n_freq)``.
    """
    placed = np.full((n_frames, signal.shape[1]), np.nan)
    placed[at] = signal
    return wavelet_spectra(placed, params, fps)[at]


def half_support(params: WaveletParams, fps: float) -> int:
    """Return the samples on each side of a row that its wavelet support covers.

    A coefficient is blank where its wavelet support covers a missing frame, so
    this is the farthest a missing frame blanks a row, at the lowest frequency,
    whose wavelet is the longest. Under ``pywt`` it is the larger of the two
    sides of the blank run that a missing frame leaves at the scale of
    ``f_min``, found on the transform itself. Under ``motionmapper`` it is
    ``ceil(8 * s * fps)``, where
    ``s = (omega0 + sqrt(2 + omega0**2)) / (4 * pi * f_min)`` seconds, the reach
    of the blanking in :func:`morlet_log_amplitude`. It is also the farthest
    row a coefficient reads, except under ``kernel="fourier"``, whose
    coefficients near the Nyquist frequency read the whole series.

    Args:
        params: The feature's wavelet params.
        fps: The frame rate in frames per second.

    Returns:
        The half support at ``f_min``, in samples.
    """
    if params.method == "motionmapper":
        scale = float(_morlet_band_of(params).scales.max())
        return math.ceil(8.0 * scale * float(fps))
    return _pywt_blank_reach(
        params.wavelet, float(_pywt_band_of(params, fps).scales.max())
    )


@lru_cache(maxsize=32)
def _pywt_blank_reach(wavelet: str, scale: float) -> int:
    """Return the farthest a NaN blanks a coefficient of *wavelet* at *scale*.

    The reach is measured on ``pywt.cwt`` itself, on a series of zeros with one
    NaN in the middle, lengthened until the blank run lies inside the series.
    """
    continuous = pywt.ContinuousWavelet(wavelet)
    scales = np.array([scale], dtype=np.float32)
    length = 1024
    while True:
        middle = length // 2
        probe = np.zeros(length, dtype=np.float64)
        probe[middle] = np.nan
        coeffs, _ = pywt.cwt(probe, scales, continuous)
        blank = np.flatnonzero(np.isnan(coeffs[0]))
        if blank[0] > 0 and blank[-1] < length - 1:
            return int(max(middle - blank[0], blank[-1] - middle))
        length *= 4


def _pywt_band_of(params: WaveletParams, fps: float) -> WaveletBand:
    return wavelet_band(params.wavelet, params.f_min, params.f_max, params.n_freq, fps)


def _morlet_band_of(params: WaveletParams) -> MorletBand:
    if params.omega0 is None:
        msg = "method: motionmapper needs omega0"
        raise ValueError(msg)
    return morlet_band(params.f_min, params.f_max, params.n_freq, params.omega0)


def log_power(
    signal: Float64Array,
    band: WaveletBand,
    wavelet: str,
    fps: float,
    log_floor: float,
) -> Float32Array:
    """Return the clamped log power of each column of *signal* at each frequency.

    Args:
        signal: The series, one column each, shape ``(n_time, n_columns)``.
        band: The band from :func:`wavelet_band`.
        wavelet: The PyWavelets continuous wavelet name.
        fps: The frame rate in frames per second.
        log_floor: The value the log power is clamped to from below.

    Returns:
        Float32 array of shape ``(n_time, n_columns * n_freq)``. The columns run
        input column major, then frequency, as :func:`wavelet_columns` names them.
    """
    n_time, n_columns = signal.shape
    n_freq = len(band.scales)
    continuous = pywt.ContinuousWavelet(wavelet)
    power = np.empty((n_columns, n_freq, n_time), dtype=np.float32)
    for column in range(n_columns):
        coeffs, _ = pywt.cwt(
            signal[:, column],
            band.scales,
            continuous,
            sampling_period=1.0 / float(fps),
        )
        power[column] = (np.abs(coeffs) ** 2).astype(np.float32)
    tiny = np.finfo(np.float32).tiny
    clamped = np.maximum(np.log(power + tiny), log_floor)
    return clamped.reshape(n_columns * n_freq, n_time).T


def morlet_log_amplitude(
    signal: Float64Array,
    band: MorletBand,
    fps: float,
    log_floor: float,
    edge: WaveletEdge = "zero",
    kernel: WaveletKernel = "sampled",
) -> Float64Array:
    """Return the clamped log amplitude of each column of *signal* at each frequency.

    Per column, a NaN sample reads as 0. The Morlet wavelet of each scale ``s``
    has the Fourier factor
    ``H(w) = pi**-0.25 * sqrt(s) * exp(-(s * w + omega0) ** 2 / 2)``, applied as
    *kernel* says.

    Under ``kernel="sampled"`` the series is padded by ``support`` samples at
    each end, the ``ceil(8 * s * fps)`` of the largest scale: under
    ``edge="zero"`` with zeros, the linear convolution of a finite series
    (Berman et al. 2014, eq. C1), and under ``edge="reflect"`` with its mirror
    about the end samples (``numpy.pad`` mode ``reflect``). It is convolved, by
    FFT and without wrap, with the Morlet kernel of each scale

        ``pi**-0.25 * exp(-i * omega0 * t / s) * exp(-t**2 / (2 * s**2)) / sqrt(2 * pi * s)``

    sampled at ``t = k / fps`` for ``|k| <= ceil(8 * s * fps)`` and scaled by
    ``1 / fps``. The kernel is that of ``H``, cut where its envelope is below
    1.3e-14 of its peak. A coefficient reads the samples within
    ``ceil(8 * s * fps)`` of its row and no others, for every band up to the
    Nyquist frequency, and the padding differs from a longer series only within
    that reach of an end.

    Under ``kernel="fourier"`` an odd length gets one zero appended to reach an
    even length ``M``, and ``M // 2`` samples go before and after, so the padded
    length is ``2 * M``. Under ``edge="zero"`` those samples are zeros. Under
    ``edge="reflect"`` they mirror the series about its end samples, and the
    rest of the padded length stays zero. The spectrum of the padded series is
    multiplied by ``H`` at ``w = 2 * pi * fftfreq`` in rad/s, and the samples of
    the series are kept. Where ``H`` has not fallen to zero at the Nyquist
    frequency, a coefficient depends on the whole series and on its length.

    The amplitude is
    ``|q| * pi**-0.25 * exp((omega0 - sqrt(omega0**2 + 2)) ** 2 / 4) / sqrt(2 * s)``
    and the output its natural log, clamped from below at *log_floor*. An
    amplitude of exactly 0 gives *log_floor*. A row within
    ``ceil(8 * s * fps)`` samples of a NaN of its column is NaN, under either
    kernel.

    Args:
        signal: The series, one column each, shape ``(n_time, n_columns)``.
        band: The band from :func:`morlet_band`.
        fps: The frame rate in frames per second.
        log_floor: The value the log amplitude is clamped to from below.
        edge: The padding rule at the two ends of each series.
        kernel: How the wavelet is applied to the padded series.

    Returns:
        Float64 array of shape ``(n_time, n_columns * n_freq)``. The columns run
        input column major, then ascending frequency, as :func:`wavelet_columns`
        names them.

    Raises:
        ValueError: If *signal* has no rows, as ``pywt.cwt`` refuses an empty
            series.
    """
    n_time = int(signal.shape[0])
    if n_time == 0:
        msg = "the series is empty"
        raise ValueError(msg)
    n_columns = int(signal.shape[1])
    n_freq = len(band.scales)
    omega0 = band.omega0
    reaches = [math.ceil(8.0 * float(scale) * float(fps)) for scale in band.scales]
    normalization = np.pi**-0.25 * np.exp(
        0.25 * (omega0 - np.sqrt(omega0**2 + 2.0)) ** 2
    )
    coefficients_of = (
        _fourier_coefficients(band, fps, n_time, edge)
        if kernel == "fourier"
        else _sampled_coefficients(band, fps, n_time, edge, reaches)
    )
    out = np.empty((n_time, n_columns * n_freq), dtype=np.float64)
    for column in range(n_columns):
        missing = np.isnan(signal[:, column])
        series = np.where(missing, 0.0, signal[:, column])
        nan_count = np.concatenate(([0], np.cumsum(missing)))
        rows = np.arange(n_time, dtype=np.intp)
        for j, (scale, reach, coefficients) in enumerate(
            zip(band.scales, reaches, coefficients_of(series))
        ):
            amplitude = np.abs(coefficients) * normalization / np.sqrt(2.0 * scale)
            with np.errstate(divide="ignore"):
                log_amplitude = np.maximum(np.log(amplitude), log_floor)
            if nan_count[-1]:
                near = (
                    nan_count[np.minimum(rows + reach + 1, n_time)]
                    - nan_count[np.maximum(rows - reach, 0)]
                )
                log_amplitude[near > 0] = np.nan
            out[:, column * n_freq + j] = log_amplitude
    return out


def _sampled_coefficients(
    band: MorletBand,
    fps: float,
    n_time: int,
    edge: WaveletEdge,
    reaches: list[int],
) -> Callable[[Float64Array], Iterator[Complex128Array]]:
    """Return the convolution of a series of *n_time* samples with each kernel.

    The kernels are sampled once, and the returned function gives one complex
    coefficient series per scale of *band*.
    """
    omega0 = band.omega0
    support = max(reaches)
    kernels: list[Complex128Array] = []
    for scale, reach in zip(band.scales, reaches):
        seconds = np.arange(-reach, reach + 1) / float(fps)
        kernels.append(
            np.pi**-0.25
            / np.sqrt(2.0 * np.pi * scale)
            * np.exp(-1j * omega0 * seconds / scale)
            * np.exp(-(seconds**2) / (2.0 * scale**2))
            / float(fps)
        )

    def coefficients(series: Float64Array) -> Iterator[Complex128Array]:
        padded = np.pad(
            series, support, mode="reflect" if edge == "reflect" else "constant"
        )
        for reach, kernel in zip(reaches, kernels):
            valid = fftconvolve(padded, kernel, mode="valid")
            central = valid[support - reach : support - reach + n_time]
            yield np.asarray(central, dtype=np.complex128)

    return coefficients


def _fourier_coefficients(
    band: MorletBand, fps: float, n_time: int, edge: WaveletEdge
) -> Callable[[Float64Array], Iterator[Complex128Array]]:
    """Return the product of a series' spectrum with each Fourier factor.

    The padded length sets the FFT grid, and so the values near the Nyquist
    frequency. The returned function gives one complex coefficient series per
    scale of *band*, for a series of *n_time* samples.
    """
    even = n_time + n_time % 2
    start = even // 2
    angular = 2.0 * np.pi * np.fft.fftfreq(2 * even, d=1.0 / float(fps))

    def coefficients(series: Float64Array) -> Iterator[Complex128Array]:
        padded = np.zeros(2 * even, dtype=np.float64)
        padded[start : start + n_time] = series
        if edge == "reflect":
            padded[: start + n_time + start] = np.pad(series, start, mode="reflect")
        spectrum = np.fft.fft(padded)
        for scale in band.scales:
            response = (
                np.pi**-0.25
                * np.sqrt(scale)
                * np.exp(-0.5 * (scale * angular + band.omega0) ** 2)
            )
            yield np.fft.ifft(spectrum * response)[start : start + n_time]

    return coefficients


def wavelet_columns(in_cols: list[str], n_freq: int) -> list[str]:
    """Return the ``W_{col}_f{fi}`` names, input column major, then frequency."""
    return [f"W_{col}_f{fi}" for col in in_cols for fi in range(n_freq)]


def warn_if_every_nth_frame(
    series_frames: Iterable[npt.NDArray[np.int64]], who: str, warned: set[int]
) -> None:
    """Log one warning if every series holds only every *n*-th frame, *n* above 1.

    Such a table lacks the frames between, so no wavelet support is free of a
    missing frame and every coefficient is NaN. The step *n* is the smallest gap
    between consecutive frames of any one series. The warning is logged when *n*
    is above 1, every gap of every series is a multiple of *n*, and at least two
    gaps equal *n*. A series on every frame, a series with one row and a table
    without rows give no warning.

    The remedy named is ``resample-tracks``, which reads one frame step for all
    individuals together (:func:`~mosaic.core.timebase.frame_step`). Where the
    frames of different series lie closer than *n*, such as two series on
    alternating frames, that step is below *n* and ``resample-tracks`` leaves the
    frames between missing, so the message says so instead.

    Args:
        series_frames: The frames of each series, ascending and without repeats.
        who: The message prefix, such as ``[individual-wavelet]``.
        warned: The steps already warned about, which gains the step logged here.
    """
    series = [frames for frames in series_frames if len(frames) > 0]
    if not series:
        return
    gaps = np.concatenate([np.diff(frames) for frames in series])
    if gaps.size == 0:
        return
    step = int(gaps.min())
    regular = step > 1 and not (gaps % step).any()
    if not regular or np.count_nonzero(gaps == step) < 2 or step in warned:
        return
    warned.add(step)
    remedy = "run resample-tracks on the tracks first and compute from that variant"
    if frame_step(np.concatenate(series).astype(np.float64)) < step:
        remedy = (
            "the frames of different series lie closer than that, so "
            "resample-tracks, which reads one frame step for all individuals, "
            "does not fill them"
        )
    log.warning(
        "%s the frames of each series lie %d apart, so the output is blank; %s",
        who,
        step,
        remedy,
    )


def warn_if_mostly_clamped(
    values: npt.NDArray[np.float32 | np.float64],
    in_cols: list[str],
    params: WaveletParams,
    who: str,
) -> None:
    """Log one warning naming the input columns that sit mostly at the floor.

    A column qualifies when at least :data:`CLAMPED_SHARE_THRESHOLD` of its
    finite coefficients, across all its frequencies, are at ``log_floor``. Such
    a column carries almost no information, and two such columns compare nearly
    equal. The warning gives each column's count of coefficients at the floor
    out of its finite coefficients. A column with no finite value is left out,
    since it is blank and not clamped.

    Args:
        values: The spectra, shape ``(n_rows, n_columns * n_freq)``, columns as
            :func:`wavelet_columns` names them.
        in_cols: The input columns that *values* holds spectra of.
        params: The feature's wavelet params.
        who: The message prefix, such as ``[individual-wavelet]``.
    """
    n_freq = params.n_freq
    spectra = values.reshape(len(values), len(in_cols), n_freq)
    finite = np.isfinite(spectra)
    at_floor = finite & (spectra <= np.asarray(params.log_floor, dtype=values.dtype))
    n_finite = finite.sum(axis=(0, 2))
    n_at_floor = at_floor.sum(axis=(0, 2))
    shares = n_at_floor / np.maximum(n_finite, 1)
    flagged = (n_finite > 0) & (shares >= CLAMPED_SHARE_THRESHOLD)
    entries = [
        f"{col!r} ({int(at):,} of {int(total):,} finite coefficients)"
        for col, at, total, flag in zip(in_cols, n_at_floor, n_finite, flagged)
        if flag
    ]
    if not entries:
        return
    noun = "column" if len(entries) == 1 else "columns"
    verb, pronoun = ("sits", "it") if len(entries) == 1 else ("sit", "them")
    log.warning(
        "%s %s %s %s at log_floor %s, so the result carries almost no "
        "information about %s; lowering log_floor restores a column whose "
        "values are small, but a column that does not vary carries nothing at "
        "any floor.",
        who,
        noun,
        ", ".join(entries),
        verb,
        params.log_floor,
        pronoun,
    )


def wavelet_input_columns(
    df: pd.DataFrame, params: WaveletParams, who: str
) -> list[str]:
    """Return the columns of *df* to transform.

    The columns that ``params.cols`` names win. Unset, the ``pc_prefix`` columns
    ``PC0``, ``PC1`` and so on follow, and when none exist every numeric feature
    column.

    Args:
        df: The input table.
        params: The feature's params.
        who: The feature name that opens each error message.

    Returns:
        The column names, in transform order.

    Raises:
        ValueError: If none of ``cols`` is in *df*, or no numeric feature column
            exists.
    """
    if params.cols:
        cols = [c for c in params.cols if c in df.columns]
        if not cols:
            raise ValueError(f"{who} None of the requested 'cols' are present in df.")
        return cols
    pc_cols = _pc_columns(df, params.pc_prefix)
    if pc_cols:
        return pc_cols
    num_cols = feature_columns(df)
    if not num_cols:
        raise ValueError(f"{who} Could not auto-detect numeric feature columns.")
    return num_cols


def _pc_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    pc_cols: list[str] = []
    i = 0
    while f"{prefix}{i}" in df.columns:
        pc_cols.append(f"{prefix}{i}")
        i += 1
    return pc_cols
