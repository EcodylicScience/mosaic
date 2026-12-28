"""PairWavelet feature -- CWT spectrograms of numeric columns of pair rows.

The columns are chosen by ``cols``, else the ``pc_prefix`` columns, else every
numeric feature column.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, final

import numpy as np
import pandas as pd

from mosaic.core.pipeline.feature_levels import RelatesLevel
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
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
    resolve_order_col,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.timebase import uniform_grid_rate

from .derivatives import IntArray, find_repeated_frames, whole_frames
from .helpers import ensure_columns
from .registry import register_feature
from .wavelet import (
    WaveletParams,
    spectra_on_frames,
    warn_if_every_nth_frame,
    warn_if_mostly_clamped,
    wavelet_attrs,
    wavelet_columns,
    wavelet_input_columns,
    wavelet_spectra,
)

_NAME = "pair-wavelet"
_WHO = f"[{_NAME}]"


@final
@register_feature
class PairWavelet:
    """
    CWT spectrograms of numeric columns of pair rows.
    The columns are those ``cols`` names, else the ``pc_prefix`` columns, else
    every numeric feature column. It is the spectral stage of a behavioral map
    that follows the approach of Berman et al. (2014), MotionMapper.

    Expects input df to contain columns:
      - 'perspective' (0 = A->B, 1 = B->A)
      - 'frame' (preferred) or 'time' (if used as order column)
      - the payload columns to transform: ``cols``, else the ``pc_prefix``
        columns PC0..PC{k-1}, else every numeric feature column

    Returns a DataFrame with one row per input row whose ``id1``, ``id2`` and
    ``perspective`` are set, with columns:
      - frame (or time if that was the order col)
      - perspective
      - id1, id2 when the input has both
      - W_{col}_f{fi} (log-power or log amplitude, clamped, for each component
        x frequency)
      and (optionally) passthrough group/sequence if present in df.

    Stateless (no fitting). The frame rate is measured from the ``time`` column
    (frames over the time span), and the feature warns when the steps are uneven,
    because the transform reads its rows as evenly spaced. Frequencies are
    geometrically spaced in [f_min, f_max] (equal steps in log2 frequency).

    The transform is a continuous wavelet transform with PyWavelets, by default
    the complex Morlet wavelet ``cmor1.5-1.0`` at 25 frequencies. Each column
    gives the natural log of the squared coefficient magnitude, clamped from
    below at ``log_floor``.

    When at least 99 % of the finite coefficients of an input column, across all
    its frequencies and every series, sit at ``log_floor``, the feature logs one
    warning naming the column, its share and the floor. Such a column carries
    almost no information. Lowering ``log_floor`` below the column's log
    coefficients (log power under ``pywt``, log amplitude under ``motionmapper``)
    restores a column whose values are small. A column that does not vary
    carries nothing at any floor.

    **Gaps.** With a ``frame`` column, each series (one pair and perspective) is
    placed on the contiguous frames from its first to its last, the frames it
    lacks reading as NaN, and the transform runs on that range. No row is added
    for an absent frame. A coefficient is NaN where its wavelet support covers
    an absent frame or a NaN of the column, so the low frequencies stay blank
    longer than the high ones. A series with two rows at one frame is refused,
    and so is a frame that is not a whole number. With only a ``time`` column,
    consecutive rows are read as consecutive samples. A table that holds only
    every *n*-th frame, as a tracker's ``frame_step`` or a decimated media
    variant leaves it, lacks the frames between, so every coefficient is NaN and
    the run warns; run ``resample-tracks`` on the tracks first.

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
    frequency. A NaN, or a frame the table lacks, blanks the rows within 8
    scales of it in the columns it touches, and no others. Under ``fourier``,
    rows outside those can still depend on the missing value. A ``wavelet``
    other than its default is refused under ``motionmapper``, and so are an
    ``edge`` other than ``zero`` and a ``kernel`` other than ``sampled`` under
    ``pywt``.

    Differences from Berman et al. (2014):

    - The default transform is the PyWavelets log power, and ``motionmapper`` is
      the transform of the original.
    - The band defaults to 0.2 to 5 Hz, where the original used 1 to 50 Hz.
    - The spectrogram at each time point is not normalized to sum to one. The
      columns are the clamped log power, or the log amplitude under
      ``motionmapper``, and a ``global-scaler`` downstream standardizes each
      column across the templates instead.

    **Track spaces.** The transform reads the columns it is given as series and
    interprets no coordinate, so it computes in every track space. Over
    ``mosaic_world_v1`` tracks a ``Z`` column is one more series.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.pair_wavelet.PairWavelet.Params`.
    """

    category = "per-frame"
    name = _NAME
    # 0.4: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer transformed when ``cols`` is unset
    # (``BOOKKEEPING_COLS``).
    # 0.5: absent frames are no longer joined. A coefficient whose wavelet
    # support covers one is NaN.
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "pair"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # apply transforms the columns that cols names and needs only one of them,
    # so cols sits in an AnyOf, where a ParamColumn alone needs every column.
    # Unset, it transforms the pc_prefix columns, or else every payload column.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column("perspective"),
        Column(C.time_col),
        AnyOf((ParamColumn("cols"),)),
        Payload(),
    )
    # One W_<column>_f<index> column per input column and frequency. The order
    # column keeps its name: frame, or time when frame is absent.
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("W_"), Column("perspective")),
        conditional=(
            *kept(C.frame_col, "id1", "id2", C.seq_col, C.group_col),
            Conditional(Column(C.time_col)),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(WaveletParams):
        pass

    def __init__(
        self,
        inputs: PairWavelet.Inputs,
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    @staticmethod
    def temporal_reach(params: PairWavelet.Params) -> int | None:
        """Return ``None``: the reach depends on a frame rate the data sets.

        Under ``pywt`` one row reads half the longest wavelet, ``scale *
        (upper_bound - lower_bound) / 2`` samples at the scale of ``f_min``, and
        the scale is the frame rate over ``f_min`` times the central frequency.
        Under ``motionmapper`` the support is ``8 s fps`` samples at the scale of
        ``f_min``, ``s = (omega0 + sqrt(2 + omega0^2)) / (4 pi f_min)`` seconds,
        and no row reads further under ``kernel: "sampled"``. Under
        ``"fourier"`` a row of a band near the Nyquist frequency reads the whole
        series. The frame rate is measured from the input's ``time`` column, and a
        table at 60 frames per second reads twice the samples of one at 30, so no
        params bound the reach.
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
        fps = uniform_grid_rate(df, self.name)
        in_cols = wavelet_input_columns(df, p, _WHO)
        ensure_columns(df, ["perspective"])

        colnames = wavelet_columns(in_cols, p.n_freq)
        has_pair_ids = "id1" in df.columns and "id2" in df.columns
        group_keys = ["id1", "id2", "perspective"] if has_pair_ids else ["perspective"]

        out_blocks: list[pd.DataFrame] = []
        series_frames: list[IntArray] = []
        for _, g in df.groupby(group_keys):
            g = g.sort_values(order_col)
            persp = int(g["perspective"].iloc[0])
            signal = g[in_cols].to_numpy(dtype=float)  # (T, k)
            if order_col == C.frame_col:
                frames = _series_frames(g)
                series_frames.append(frames)
                at = frames - frames[0]
                flat = spectra_on_frames(signal, at, int(at[-1]) + 1, p, fps)
            else:
                flat = wavelet_spectra(signal, p, fps)
            block = pd.DataFrame(flat, columns=colnames)
            block[order_col] = g[order_col].to_numpy()
            if C.time_col in g.columns:
                block[C.time_col] = g[C.time_col].to_numpy()
            block["perspective"] = persp

            if has_pair_ids:
                block["id1"] = g["id1"].iloc[0]
                block["id2"] = g["id2"].iloc[0]

            # Per row: under overlap the series spans the neighboring entries.
            for col in (C.seq_col, C.group_col):
                if col in g.columns:
                    block[col] = g[col].to_numpy()

            out_blocks.append(block)

        if not out_blocks:
            return pd.DataFrame(columns=[order_col, "perspective"])

        out = pd.concat(out_blocks, ignore_index=True)
        warn_if_every_nth_frame(series_frames, _WHO, set())
        warn_if_mostly_clamped(out[colnames].to_numpy(), in_cols, p, _WHO)
        sort_keys: list[str] = []
        if "id1" in out.columns:
            sort_keys += ["id1", "id2"]
        sort_keys += ["perspective", order_col]
        out = out.sort_values(sort_keys).reset_index(drop=True)

        out.attrs.update(wavelet_attrs(p, fps, in_cols))
        return out


def _series_frames(series: pd.DataFrame) -> IntArray:
    """Return the frames of one series' rows, which are sorted by frame.

    Raises:
        ValueError: If a frame is not a whole number, or two rows share a frame.
    """
    frames = whole_frames(series, _NAME)
    repeated, hint = find_repeated_frames(series, frames, np.zeros_like(frames))
    if repeated.size == 0:
        return frames
    who = f"perspective {int(series['perspective'].iloc[0])}"
    if "id1" in series.columns and "id2" in series.columns:
        who = f"pair ({series['id1'].iloc[0]}, {series['id2'].iloc[0]}), {who}"
    noun = "frame" if repeated.size == 1 else "frames"
    if "interaction_id" in series.columns:
        segments = series["interaction_id"].to_numpy()
        if (segments[repeated] != segments[repeated + 1]).any():
            hint += (
                " pair-interaction-filter writes a frame twice where two of its "
                "padded segments overlap; set its morphological_structure_size "
                "to at least twice its frame_padding, or frame_padding to 0."
            )
    msg = (
        f"{_NAME}: {who} has {repeated.size} repeated {noun}, the first at frame "
        f"{frames[repeated[0]]}. One value per frame is needed, so one row per "
        f"(frame, id1, id2, perspective).{hint}"
    )
    raise ValueError(msg)
