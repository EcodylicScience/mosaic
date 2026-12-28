"""IndividualWavelet feature -- CWT spectrograms of numeric columns of each individual.

The columns are chosen by ``cols``, else the ``pc_prefix`` columns, else every
numeric feature column. The transform is the one ``pair-wavelet`` runs, shared in
:mod:`mosaic.behavior.feature_library.wavelet`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self, final, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import model_validator

from mosaic.core.pipeline.column_contract import (
    AnyOf,
    Column,
    Conditional,
    ParamColumn,
    Payload,
    Prefix,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.params import Declared, has_fields
from mosaic.core.pipeline.series_context import require_frame
from mosaic.core.pipeline.types import (
    COLUMNS as C,
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    SeriesContext,
    SeriesWalk,
    SeriesWindow,
    TrackInput,
    resolve_order_col,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.timebase import uniform_grid_rate

from .derivatives import FrameAxis, IntArray, frame_axis
from .helpers import ensure_columns
from .registry import register_feature
from .wavelet import (
    WaveletParams,
    half_support,
    spectra_on_frames,
    warn_if_every_nth_frame,
    warn_if_mostly_clamped,
    wavelet_attrs,
    wavelet_columns,
    wavelet_dtype,
    wavelet_input_columns,
    wavelet_spectra,
)

_NAME = "individual-wavelet"
_WHO = f"[{_NAME}]"

_SERIES_DESCRIPTION = (
    "What a series is. entry places each individual's rows on the frames from "
    "its first to its last within one entry. recording places them on the frame "
    "axis of the whole recording part that holds the entry, from the part's "
    "first frame to its last: a frame where the individual has no row, before "
    "its first row and after its last included, is missing, a coefficient whose "
    "wavelet support covers a missing frame is blank, and the part's two ends "
    "are padded as edge says. A coefficient then depends only on the frames "
    "within its support, so the values do not depend on where the recording was "
    "cut into entries. It reads the entries beside an entry up to the half "
    "support of the wavelet at f_min, and refuses a table without frame, a part "
    "whose frames restart across its entries or whose entries step "
    "differently, and overlap_frames. It also refuses kernel fourier, whose "
    "values near half the frame rate depend on the whole series."
)

_FOURIER_UNDER_RECORDING = (
    "kernel: fourier cannot be combined with series: recording. Under recording "
    "an entry reads the entries beside it only up to eight scales of f_min, and "
    "a fourier coefficient near half the frame rate depends on the whole series "
    "and its length, so the values would not be those of the whole recording "
    "part. Use series: entry, or kernel: sampled"
)


@final
@register_feature
class IndividualWavelet:
    """
    CWT spectrograms of numeric columns of each individual.
    The columns are those ``cols`` names, else the ``pc_prefix`` columns, else
    every numeric feature column. A pair model reads them through a join to its
    pair rows.

    Expects input df to contain columns:
      - 'id'
      - 'frame' (preferred) or 'time' (if used as order column)
      - the payload columns to transform: ``cols``, else the ``pc_prefix``
        columns PC0..PC{k-1}, else every numeric feature column

    Returns a DataFrame with one row per input row, sorted by id and then the
    order column, with columns:
      - frame (or time if that was the order col)
      - id
      - W_{col}_f{fi} (log-power or log amplitude, clamped, for each column x
        frequency)
      and (optionally) the group and sequence of each input row.

    Stateless (no fitting). The frame rate is measured from the ``time`` column
    (frames over the time span), and the feature warns when the steps are uneven,
    because the transform reads its rows as evenly spaced. Frequencies are
    geometrically spaced in [f_min, f_max] (equal steps in log2 frequency). The transform and its
    parameters are those of ``pair-wavelet``.

    **Method.** ``method`` chooses the transform. ``pywt``, the default, is the
    PyWavelets transform above, with float32 output. ``motionmapper`` is the
    Morlet wavelet of Berman et al. (2014) with central angular frequency
    ``omega0``, which that method requires and the other refuses: each column
    gives the natural log of its normalized amplitude, computed by convolving the
    padded series with the wavelet in the Fourier domain, clamped from below
    at ``log_floor``, in float64. ``kernel`` says how the wavelet is applied:
    ``sampled``, the default, convolves with it in time, and ``fourier``
    multiplies the spectrum of the whole padded series by its Fourier factor, to
    match results made that way. ``edge`` sets the padding: ``zero``, the
    default, is the linear convolution of a finite series, and ``reflect``
    mirrors the series about its end samples. The rule changes only rows within 8
    scales of an end, except under ``fourier`` in a band near the Nyquist
    frequency. Under ``motionmapper`` a NaN, or a frame the table lacks,
    blanks the rows within 8 scales of it in the columns it touches, and no
    others, so each blank run is ``2 * ceil(8 * s * fps) + 1`` rows long. Under
    ``fourier``, rows outside a blank run can still depend on the missing value.
    A ``wavelet`` other than its default is refused under ``motionmapper``, and
    so are an ``edge`` other than ``zero`` and a ``kernel`` other than
    ``sampled`` under ``pywt``.

    **Clamped columns.** When at least 99 % of the finite coefficients of an input
    column, across all its frequencies, sit at ``log_floor``, the feature logs one
    warning naming the column, its share and the floor. Such a column carries almost
    no information. Lowering ``log_floor`` below the column's log coefficients
    (log power under ``pywt``, log amplitude under ``motionmapper``) restores a
    column whose values are small. A column that does not vary carries nothing
    at any floor.

    **Gaps.** With a ``frame`` column, each individual's rows are placed on the
    contiguous frames from its first to its last, the frames it lacks reading as
    NaN, and the transform runs on that range. With only a ``time`` column,
    consecutive rows are read as consecutive samples. A coefficient is NaN where
    its wavelet support covers a missing frame or a NaN of the column, and finite
    otherwise. The high frequencies recover close to a gap, and the low ones stay
    blank longer: a dropout blanks each frequency for half its wavelet's support
    on each side. A table that holds only every *n*-th frame, as a tracker's
    ``frame_step`` or a decimated media variant leaves it, is all NaN and the
    run warns; run ``resample-tracks`` on the tracks first.

    **Series.** ``series: "recording"`` reads each individual's series on the
    frame axis of the whole recording part that holds the entry, from the part's
    first frame to its last, so a coefficient does not depend on where the
    recording was cut into entries. Every frame at which the individual has no
    row is missing, including the frames before its first row and after its last,
    and a coefficient whose wavelet support covers one is NaN. The part's first
    and last frames are its edges, padded as ``edge`` says, and a side where the
    rows read stop short of them reads beyond as missing. The run reads the
    entries within the half support at ``f_min`` of each entry, those outside its
    scope included, and the rows of an entry are the same wherever the recording
    is cut. It refuses a table without ``frame``, a part whose frames restart
    across its entries or whose entries step differently, and ``overlap_frames``.
    It also refuses ``kernel: "fourier"``, whose coefficients are not bounded by
    the half support. The default, ``"entry"``, is the behavior above.

    **Track spaces.** The transform reads the columns it is given as series and
    interprets no coordinate, so it computes in every track space. Over
    ``mosaic_world_v1`` tracks a ``Z`` column is one more series.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.individual_wavelet.IndividualWavelet.Params`.
    """

    category = "per-frame"
    name = _NAME
    series_walk: ClassVar[SeriesWalk] = "width"
    # 0.3: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer transformed when ``cols`` is unset
    # (``BOOKKEEPING_COLS``).
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    # Each row keeps the group and sequence of its input row, and an individual's
    # rows from neighboring sequences are one track.
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # apply transforms the columns that cols names and needs only one of them,
    # so cols sits in an AnyOf, where a ParamColumn alone needs every column.
    # Unset, it transforms the pc_prefix columns, or else every payload column.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.time_col),
        AnyOf((ParamColumn("cols"),)),
        Payload(),
    )
    # One W_<column>_f<index> column per input column and frequency. The order
    # column keeps its name: frame, or time when frame is absent.
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("W_"), Column(C.id_col)),
        conditional=(
            *kept(C.frame_col, C.seq_col, C.group_col),
            Conditional(Column(C.time_col)),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(WaveletParams):
        focus_parameters: ClassVar[tuple[str, ...]] = ("f_min", "f_max", "n_freq")

        series: Annotated[
            Literal["entry", "recording"],
            Declared(_SERIES_DESCRIPTION, descriptive_name="Span of each series"),
        ] = "entry"

        @model_validator(mode="after")
        def _a_recording_series_has_a_bounded_reach(self) -> Self:
            if (
                has_fields(self, "series", "kernel")
                and self.series == "recording"
                and self.kernel == "fourier"
            ):
                raise ValueError(_FOURIER_UNDER_RECORDING)
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, with ``series`` left out while it is ``"entry"``.

            A run that reads each entry alone has the identity it had before the
            field existed.
            """
            return self.drop_at_default(super().identity_dump(), ("series",))

    def __init__(
        self,
        inputs: IndividualWavelet.Inputs,
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        # The frame steps apply_window has warned about, so that the windows of
        # one run give one warning and not one each.
        self._warned_steps: set[int] = set()

    @staticmethod
    def temporal_reach(params: IndividualWavelet.Params) -> int | None:
        """Return ``None``: the reach depends on a frame rate the data sets.

        Under ``pywt`` one row reads half the longest wavelet, ``scale *
        (upper_bound - lower_bound) / 2`` samples at the scale of ``f_min``, and
        the scale is the frame rate over ``f_min`` times the central frequency.
        Under ``motionmapper`` the support is ``8 s fps`` samples at the scale of
        ``f_min``, ``s = (omega0 + sqrt(2 + omega0^2)) / (4 pi f_min)`` seconds,
        and no row reads further under ``kernel: "sampled"``. Under
        ``"fourier"`` a row near the Nyquist frequency reads the whole series.
        The function
        :func:`~mosaic.behavior.feature_library.wavelet.half_support` computes
        the first two supports, and ``series_context`` returns it under ``series:
        "recording"``. The frame rate is measured from the input's ``time``
        column, and a table at 60 frames per second reads twice the samples of
        one at 30, so no params bound the reach.
        """
        return None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        order_col = resolve_order_col(df)
        if df.empty:
            return pd.DataFrame(columns=[order_col, C.id_col])
        if p.series == "recording":
            context = self._series_context(df)
            frames = df[C.frame_col]
            first, last = int(frames.min()), int(frames.max())
            window = SeriesWindow(context, first, last, first, last, True, True)
            return self._transform_window(df, window, set())
        ensure_columns(df, [C.id_col])
        fps = uniform_grid_rate(df, self.name)
        in_cols = wavelet_input_columns(df, p, _WHO)

        if order_col == C.frame_col:
            axis = _frame_axis(df)
            order, frames, starts, ends = (
                axis.order,
                axis.frames,
                axis.starts,
                axis.ends,
            )
            series = (frames[start:end] for start, end in zip(starts, ends))
            warn_if_every_nth_frame(series, _WHO, set())
        else:
            order, starts, ends = _rows_by_order(df, order_col)
            frames = None

        signal = df[in_cols].to_numpy(dtype=float)[order]
        values = np.empty((len(df), len(in_cols) * p.n_freq), dtype=wavelet_dtype(p))
        for start, end in zip(starts, ends):
            if frames is None:
                values[start:end] = wavelet_spectra(signal[start:end], p, fps)
                continue
            at = frames[start:end] - frames[start]
            values[start:end] = spectra_on_frames(
                signal[start:end], at, int(at[-1]) + 1, p, fps
            )

        return self._output(df, order_col, order, values, in_cols, fps)

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        """Return how far the transform reads beside an entry, or ``None``.

        Args:
            core: The entry's own table.

        Returns:
            ``None`` under ``series: "entry"``. Under ``"recording"`` the half
            support of the wavelet at ``f_min`` in samples, and the frame rate
            measured on *core*, which :meth:`apply_window` then uses.

        Raises:
            SeriesPartRefused: Under ``"recording"``, if *core* has no ``frame``.
        """
        if self.params.series == "entry":
            return None
        return self._series_context(core)

    def _series_context(self, core: pd.DataFrame) -> SeriesContext:
        require_frame(core, self.name)
        fps = uniform_grid_rate(core, self.name)
        return SeriesContext(width=half_support(self.params, fps), rate=fps)

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        """Transform each individual's series on the frame axis of *window*.

        Each individual is placed on the frames from ``window.window_first`` to
        ``window.window_last``, every frame without its row missing, the frames
        before its first row and after its last included. A side where the
        window stops at the part's end is padded as ``edge`` says. A side where
        it stops short reads beyond it as missing, so the rows within the half
        support of that side are blank and the rows of the entry, which lie
        farther, are those of the whole part.

        Args:
            df: The window's rows.
            window: The rows of the recording that *df* holds. Its context
                carries the half support and the frame rate that sized it.

        Returns:
            One row per row of *df*, sorted by id and frame, with the
            coefficients, ``frame``, ``id``, and ``time``, ``sequence`` and
            ``group`` where *df* has them. The caller keeps the entry's own rows.

        Raises:
            SeriesPartRefused: If *df* has no ``frame``.
            ValueError: If the window's context carries no width or no rate, or
                a row of *df* lies outside the window's frames.
        """
        return self._transform_window(df, window, self._warned_steps)

    def _transform_window(
        self, df: pd.DataFrame, window: SeriesWindow, warned: set[int]
    ) -> pd.DataFrame:
        """:meth:`apply_window`, warning about a frame step that *warned* lacks."""
        p = self.params
        require_frame(df, self.name)
        if df.empty:
            return pd.DataFrame(columns=[C.frame_col, C.id_col])
        ensure_columns(df, [C.id_col])
        fps, reach = window.context.rate, window.context.width
        if fps is None or reach is None:
            msg = (
                f"{_WHO} series 'recording' reads a width and a rate from the "
                "entry's context, and this one carries "
                f"width={reach} and rate={fps}"
            )
            raise ValueError(msg)
        in_cols = wavelet_input_columns(df, p, _WHO)
        axis = _frame_axis(df)
        series = (axis.frames[s:e] for s, e in zip(axis.starts, axis.ends))
        warn_if_every_nth_frame(series, _WHO, warned)
        signal = df[in_cols].to_numpy(dtype=float)[axis.order]
        values = np.empty((len(df), len(in_cols) * p.n_freq), dtype=wavelet_dtype(p))
        lead = 0 if window.first_at_part_end else reach
        trail = 0 if window.last_at_part_end else reach
        span = window.window_last - window.window_first + 1
        for start, end in zip(axis.starts, axis.ends):
            at = axis.frames[start:end] - window.window_first
            if at.min() < 0 or at.max() >= span:
                msg = (
                    f"{_WHO} a row lies outside the window's frames "
                    f"{window.window_first} to {window.window_last}"
                )
                raise ValueError(msg)
            values[start:end] = spectra_on_frames(
                signal[start:end], lead + at, lead + span + trail, p, fps
            )
        return self._output(df, C.frame_col, axis.order, values, in_cols, fps)

    def _output(
        self,
        df: pd.DataFrame,
        order_col: str,
        order: IntArray,
        values: npt.NDArray[np.float32 | np.float64],
        in_cols: list[str],
        fps: float,
    ) -> pd.DataFrame:
        """Return the spectra *values* of the rows of *df* in *order*, with their identity."""
        p = self.params
        warn_if_mostly_clamped(values, in_cols, p, _WHO)

        keep = [
            c
            for c in dict.fromkeys(
                (order_col, C.time_col, C.id_col, C.seq_col, C.group_col)
            )
            if c in df.columns
        ]
        spectra = pd.DataFrame(values, columns=wavelet_columns(in_cols, p.n_freq))
        identity = df[keep].iloc[order].reset_index(drop=True)
        out = pd.concat([spectra, identity], axis=1)

        out.attrs.update(wavelet_attrs(p, fps, in_cols))
        return out


def _frame_axis(df: pd.DataFrame) -> FrameAxis:
    """Order the rows by individual, then frame.

    The group and sequence of a row are left out of the axis, so that an
    individual's rows from neighboring sequences are one track.
    """
    axis_columns = [C.frame_col, C.id_col, "camera"]
    return frame_axis(df[[c for c in axis_columns if c in df.columns]], _NAME)


def _rows_by_order(
    df: pd.DataFrame, order_col: str
) -> tuple[IntArray, IntArray, IntArray]:
    """Order the rows by id, then *order_col*, and find each id's rows.

    Returns:
        The row permutation, and the first row and one past the last row of each
        id in that order.
    """
    codes = df.groupby(C.id_col, sort=True, dropna=False).ngroup().to_numpy()
    order = np.lexsort((df[order_col].to_numpy(), codes)).astype(np.int64)
    boundaries = np.flatnonzero(np.diff(codes[order]) != 0) + 1
    starts = np.concatenate(([0], boundaries)).astype(np.int64)
    ends = np.concatenate((boundaries, [len(df)])).astype(np.int64)
    return order, starts, ends
