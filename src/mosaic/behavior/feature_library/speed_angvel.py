from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final, override

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.individuals import iter_individuals
from mosaic.core.pipeline.column_contract import (
    META_KEPT,
    Column,
    Conditional,
    ParamColumn,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    TrackInputs,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params
from mosaic.core.timebase import step_seconds, warn_if_table_irregular

from .derivatives import savgol_filter_finite_runs
from .helpers import ensure_columns
from .registry import register_feature

_STEP_SIZE_DESCRIPTION = (
    "The additional row step for speed_step and angvel_step, computed "
    "beside the one-row difference. Unset, neither column is emitted. "
    "angvel_step also needs an ANGLE column in the input. The "
    "step is a row lag and its speed divides by the seconds the lag spans, "
    "so on a table with uneven time steps the lag spans uneven time and the "
    "run "
    "warns."
)

_SMOOTH_WINDOW_DESCRIPTION = (
    "The window Savitzky-Golay smoothing (polyorder 1) averages speed "
    "over to produce speed_smooth. Unset, speed_smooth is not emitted. "
    "Smoothing raises when the window is 0 or 1. Each run of consecutive "
    "rows that have a speed is smoothed alone within its series (an "
    "individual's rows, cut by segment_col and max_step_s), so no window "
    "reaches across a row without a speed. A run with fewer rows than the "
    "window is smoothed with the largest odd window that fits, and one with "
    "fewer than 3 rows keeps its unsmoothed speed. The window counts rows, "
    "not seconds, and the filter assumes evenly spaced rows: on a table "
    "with uneven time steps it spans uneven time and the run warns. Run "
    "resample-tracks first for even spacing, or set max_step_s to cut the "
    "series at a long step."
)

_SEGMENT_COL_DESCRIPTION = (
    "The column that cuts each individual's rows into series. A new series "
    "starts at every row whose value in this column differs from the "
    "individual's previous row, so a value that comes back after another "
    "starts a third series. A step, a multi-row step and the smoothing never "
    "reach across the start of a series, and a missing value equals another "
    "missing value. Unset, a column does not cut the rows."
)

_MAX_STEP_DESCRIPTION = (
    "The longest step between consecutive rows that gets a value. A longer "
    "step gets no value, and its later row starts a new series. Unset, a "
    "step has no longest."
)

_MIN_SMOOTH_WINDOW = 3
"""The shortest window that a first-order Savitzky-Golay filter smooths over."""


def _diff_with_step(arr: np.ndarray, step: int) -> np.ndarray:
    """Forward difference with a step; pads leading values with NaN."""
    out = np.full_like(arr, np.nan, dtype=float)
    if step < 1 or arr.size <= step:
        return out
    out[step:] = arr[step:] - arr[:-step]
    return out


def _angular_diff(arr: np.ndarray, step: int) -> np.ndarray:
    """Angle difference wrapped to [-pi, pi]."""
    raw = _diff_with_step(arr, step)
    raw = (raw + np.pi) % (2 * np.pi) - np.pi
    return raw


def _within_series(values: np.ndarray, series: np.ndarray, step: int) -> np.ndarray:
    """*values* with NaN where the step reaches back into another series.

    Args:
        values: A step's result for each row, NaN where the row has none.
        series: The series number of each row, from :func:`_series_numbers`.
        step: How many rows back the step reaches.

    Returns:
        A copy of *values* in which a row is NaN unless the row *step* before it
        is in its series.
    """
    out = values.copy()
    if series.size > step:
        out[step:][series[step:] != series[:-step]] = np.nan
    return out


def _compute_speed(
    x: np.ndarray,
    y: np.ndarray,
    step: int,
    time_arr: np.ndarray,
    series: np.ndarray,
) -> np.ndarray:
    """Translational speed: displacement over the seconds the rows span."""
    dx = _diff_with_step(x, step)
    dy = _diff_with_step(y, step)
    dist = np.sqrt(dx**2 + dy**2)
    return _within_series(dist / step_seconds(time_arr, lag=step), series, step)


def _compute_angvel(
    angle: np.ndarray,
    step: int,
    time_arr: np.ndarray,
    series: np.ndarray,
) -> np.ndarray:
    """Angular velocity: wrapped angle difference over the seconds the rows span."""
    dtheta = _angular_diff(angle, step)
    return _within_series(dtheta / step_seconds(time_arr, lag=step), series, step)


def _series_starts(
    time_arr: np.ndarray,
    segments: pd.Series | None,
    max_step_s: float | None,
) -> np.ndarray:
    """Whether each row starts a series.

    The first row does. So does a row whose segment differs from the previous
    row's, with a missing value equal to a missing value, and a row more than
    *max_step_s* seconds after the previous row.
    """
    starts = np.zeros(time_arr.shape[0], dtype=bool)
    starts[:1] = True
    if segments is not None:
        codes = pd.factorize(segments, use_na_sentinel=False)[0]
        starts[1:] |= codes[1:] != codes[:-1]
    if max_step_s is not None:
        with np.errstate(invalid="ignore"):
            starts[1:] |= np.diff(time_arr) > max_step_s
    return starts


@final
@register_feature
class SpeedAngvel:
    """
    Speed; angular velocity only with an ANGLE column (add one with derive-columns).

    Outputs (per frame):
      - speed: displacement magnitude between consecutive frames divided by dt,
        on the later of the two rows (a step's value lands on the row it ends
        at, so an individual's first row, and the first row of every series,
        has none)
      - vx / vy: the signed components of that same displacement over dt
      - angvel: wrapped heading difference (rad) divided by dt, only when the
        input has an ANGLE column
      - speed_step / angvel_step: same, but using a configurable step_size
        (omitted if step_size is None; angvel_step also needs ANGLE)
      - speed_smooth: Savitzky-Golay smoothed speed (polyorder=1), only present
        when smooth_window is set in Params. Each run of rows that have a
        speed is smoothed alone, and a row without one has none here either.
        The window counts rows, so on a
        table whose ``time`` steps are uneven it spans uneven seconds and the
        run warns, naming the largest step. ``step_size`` is a row lag and warns
        the same way.

    Turning:
      ``angvel`` and ``angvel_step`` are computed from ``ANGLE``, the body angle
      in radians. Over a table without that column the run succeeds, writes no
      turning column and gives no warning, and a plan of a recipe cautions about
      it. A ``derive-columns`` step above this
      one can write it and pass the positions through: name the column ``ANGLE``
      and compute ``arctan2`` of the front keypoint minus the rear one, such as
      ``arctan2(poseY0 - poseY1, poseX0 - poseX1)`` with keypoint 0 in front and
      keypoint 1 behind. ``heading`` cannot feed this feature, because its output
      has no positions.

    Time-delta (dt) computation:
      Speed and angular velocity divide by the seconds between the rows, read
      from the ``time`` column. A step of several rows divides by the seconds
      those rows span. The feature takes no frame rate: a frame count says how
      long a step lasted only on a table that dropped no frame, and the
      ``time`` column says it on every table. A row whose step is not positive
      has NaN speed and angular velocity.

    Series:
      An individual's rows are one series unless ``segment_col`` or
      ``max_step_s`` cuts them. A series starts at a row whose ``segment_col``
      value differs from the individual's previous row, and at a row more than
      ``max_step_s`` seconds after it. Speed, ``vx``, ``vy``, angular velocity,
      the ``step_size`` variants and ``speed_smooth`` are computed within one
      series: its first row has NaN like an individual's first row, a step of
      several rows never reaches back into an earlier series, and smoothing
      never reads across a series' start. Rows are cut where the value changes,
      not grouped by value: tracks of one id that alternate between two cameras
      get no step at all, because stepping from one camera's row to the next
      would difference two animals as one.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.speed_angvel.SpeedAngvel.Params`.
    """

    category = "per-frame"
    keywords: ClassVar[tuple[str, ...]] = ("turning rate",)
    name = "speed-angvel"
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    # Its input is read for the columns below alone: ``apply`` reads the id,
    # position, time and order columns, ``segment_col`` when set, ``ANGLE``
    # where present, and the identity columns it keeps (``declares_every_read``
    # in ``loading.py``).
    declares_every_read: ClassVar[bool] = True
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.x_col),
        Column(C.y_col),
        Column(C.time_col),
        ParamColumn("segment_col"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(Column("speed"), Column("vx"), Column("vy")),
        conditional=(
            Conditional(Column("angvel"), when_present=Column(C.orientation_col)),
            Conditional(Column("speed_smooth"), when_param="smooth_window"),
            Conditional(Column("speed_step"), when_param="step_size"),
            Conditional(
                Column("angvel_step"),
                when_param="step_size",
                when_present=Column(C.orientation_col),
            ),
            *META_KEPT,
        ),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("smooth_window", "max_step_s")
        value_terms: ClassVar[tuple[str, ...]] = ("smooth_runs",)

        step_size: Annotated[
            int | None,
            Declared(
                _STEP_SIZE_DESCRIPTION,
                unit="frames",
                descriptive_name="Row lag for multi-step speed",
            ),
        ] = Field(default=None, ge=1)
        smooth_window: Annotated[
            int | None,
            Declared(
                _SMOOTH_WINDOW_DESCRIPTION,
                unit="frames",
                descriptive_name="Speed smoothing window",
            ),
        ] = None
        segment_col: Annotated[
            str | None,
            Field(min_length=1),
            Declared(_SEGMENT_COL_DESCRIPTION, descriptive_name="Segment column"),
        ] = None
        max_step_s: Annotated[
            float | None,
            Field(gt=0.0),
            Declared(
                _MAX_STEP_DESCRIPTION, unit="s", descriptive_name="Maximum time step"
            ),
        ] = None

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, with the series fields left out while unset.

            A run that sets neither keeps the identity it had before they existed.

            A run that sets ``smooth_window`` adds ``smooth_runs``: its filter
            runs over each stretch of speeds alone, where a missing speed, such
            as the one of a series' first row, counted as 0.
            """
            dumped = self.drop_at_default(
                super().identity_dump(), ("segment_col", "max_step_s")
            )
            if self.smooth_window is not None:
                dumped["smooth_runs"] = "finite"
            return dumped

    def __init__(
        self,
        inputs: SpeedAngvel.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- State ---

    @staticmethod
    def temporal_reach(params: SpeedAngvel.Params) -> int:
        """Rows on each side that one row reads.

        A difference reaches back ``step_size`` rows (one without it). The
        Savitzky-Golay window of ``speed_smooth`` is centered on its row except
        at the ends of a run of speeds, which a gap, a series start or a
        sequence's end makes: there the filter fits the run's first or last
        window, so a row reads up to ``smooth_window - 1`` rows of speed on one
        side, and each speed reads one row further back. The reach counts rows, which are consecutive frames on a table that drops
        none. On one that does, the rows span uneven seconds. A series start
        only removes values, so ``segment_col`` and ``max_step_s`` do not
        lengthen the reach.
        """
        reach = params.step_size or 1
        if params.smooth_window is not None:
            reach = max(reach, params.smooth_window)
        return reach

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

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        required = [C.time_col]
        if self.params.segment_col is not None:
            required.append(self.params.segment_col)
        ensure_columns(df, required)
        if self.params.smooth_window is not None or self.params.step_size is not None:
            warn_if_table_irregular(df, self.name)
        order_col = resolve_order_col(df)
        # Sorting by id first yields the individuals in id order.
        out_parts = [
            self._compute_one_id(rows, order_col)
            for _, rows in iter_individuals(
                df.sort_values(C.id_col, kind="stable"), order_col
            )
        ]

        if not out_parts:
            return pd.DataFrame()
        return pd.concat(out_parts, axis=0, ignore_index=True)

    @staticmethod
    def _smooth_each_series(
        speed: np.ndarray, starts: np.ndarray, window: int
    ) -> np.ndarray:
        """Smooth *speed* (polyorder 1) within each series and each run of speeds.

        No window reads across a series start or a row without a speed.
        """
        pieces = np.split(speed, np.flatnonzero(starts)[1:])
        return np.concatenate(
            [
                savgol_filter_finite_runs(
                    piece, window, 1, shortest_window=_MIN_SMOOTH_WINDOW
                )
                for piece in pieces
            ]
        )

    def _compute_one_id(self, sub: pd.DataFrame, order_col: str) -> pd.DataFrame:
        """Measure one individual's rows, sorted by *order_col*."""
        x = sub[C.x_col].to_numpy(dtype=float)
        y = sub[C.y_col].to_numpy(dtype=float)
        angle = (
            sub[C.orientation_col].to_numpy(dtype=float)
            if C.orientation_col in sub.columns
            else None
        )
        time_arr = sub[C.time_col].to_numpy(dtype=float)

        segment_col = self.params.segment_col
        starts = _series_starts(
            time_arr,
            None if segment_col is None else sub[segment_col].reset_index(drop=True),
            self.params.max_step_s,
        )
        series = np.cumsum(starts)

        # Velocity components alongside the magnitude. They are the same
        # differencing the speed already does, and the converters used to write
        # them into the track table as VX/VY -- deriving them there made them
        # look like tracker output. Emitting them here costs one division each
        # and means nothing has to difference positions a second time.
        dt = step_seconds(time_arr)
        out = pd.DataFrame(
            {
                "speed": _compute_speed(x, y, 1, time_arr, series),
                "vx": _within_series(_diff_with_step(x, 1) / dt, series, 1),
                "vy": _within_series(_diff_with_step(y, 1) / dt, series, 1),
            },
            index=sub.index,
        )
        if angle is not None:
            out["angvel"] = _compute_angvel(angle, 1, time_arr, series)

        if self.params.smooth_window is not None:
            out["speed_smooth"] = self._smooth_each_series(
                out["speed"].to_numpy(), starts, self.params.smooth_window
            )

        step_size = self.params.step_size
        if step_size is not None:
            out["speed_step"] = _compute_speed(x, y, step_size, time_arr, series)
            if angle is not None:
                out["angvel_step"] = _compute_angvel(angle, step_size, time_arr, series)

        meta = C.meta_set() & set(sub.columns)
        return out.join(sub[sorted(meta)])
