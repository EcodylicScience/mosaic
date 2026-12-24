from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Self, final, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import model_validator

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.individuals import iter_individuals
from mosaic.core.pipeline.column_contract import (
    ORDER_COLUMN,
    Column,
    ParamColumn,
    ParamIs,
    Provides,
    Requirement,
    When,
)
from mosaic.core.pipeline.types import (
    COLUMNS,
    DependencyLookup,
    InputStream,
    TrackInputs,
    resolve_order_col,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params
from mosaic.core.pose_columns import pose_column_pairs
from mosaic.core.timebase import step_seconds, warn_if_table_irregular

from .derivatives import savgol_filter_finite_runs
from .helpers import ensure_columns
from .registry import register_feature


@dataclass(frozen=True)
class _FillMarks:
    """Per-row marks of the centroid positions that interpolation writes."""

    interpolated: npt.NDArray[np.bool_]
    interp_run_frames: npt.NDArray[np.int64]
    unbridgeable: npt.NDArray[np.bool_]


def _fill_runs(fill: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """The maximal runs of True in *fill*, each as ``(first, last)`` inclusive."""
    edges = np.diff(np.concatenate(([0], fill.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _fill_marks(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    time: npt.NDArray[np.float64],
    bad: npt.NDArray[np.bool_],
    speed_threshold: float | None,
) -> _FillMarks:
    """Mark the rows that interpolation fills, and the runs it cannot bridge.

    A row is filled when its position is missing or *bad*. A run of filled rows
    with an observed row on both sides is unbridgeable when the straight line
    between those two rows moves faster than *speed_threshold*: their distance
    over the seconds between their times. A run at a sequence edge is filled
    from one side and is never unbridgeable. Two rows at one time, or out of time
    order, have no speed and are not judged.
    """
    n = len(x)
    fill = ~np.isfinite(x) | ~np.isfinite(y) | bad
    run_frames = np.zeros(n, dtype=np.int64)
    unbridgeable = np.zeros(n, dtype=bool)
    for first, last in _fill_runs(fill):
        run_frames[first : last + 1] = last - first + 1
        if speed_threshold is None or first == 0 or last == n - 1:
            continue
        before, after = first - 1, last + 1
        seconds = float(time[after] - time[before])
        if not seconds > 0.0:
            continue
        distance = float(np.hypot(x[after] - x[before], y[after] - y[before]))
        if distance / seconds > speed_threshold:
            unbridgeable[first : last + 1] = True
    return _FillMarks(
        interpolated=fill, interp_run_frames=run_frames, unbridgeable=unbridgeable
    )


def _interpolation_axis(sub: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Where each row of one individual lies: its ``time``, else its row number.

    The row number stands in when the table has no ``time`` column, and when the
    times are not finite and strictly increasing, which leaves no time to
    interpolate on.
    """
    rows = np.arange(len(sub), dtype=np.float64)
    if COLUMNS.time_col not in sub.columns:
        return rows
    time = sub[COLUMNS.time_col].to_numpy(dtype=np.float64)
    if np.isfinite(time).all() and (np.diff(time) > 0.0).all():
        return time
    return rows


def _fill_on_axis(
    values: npt.NDArray[np.float64], axis: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Replace the non-finite *values* by linear interpolation on *axis*.

    A value before the first or after the last finite one takes that finite
    value. Without a finite value nothing is filled.
    """
    finite = np.isfinite(values)
    if not finite.any():
        return values
    return np.interp(axis, axis[finite], values[finite])


def _fill_angle_on_axis(
    values: npt.NDArray[np.float64], axis: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Replace the non-finite angles of *values* (radians) by interpolation on *axis*.

    The finite angles are unwrapped first, so a gap is bridged along the shorter
    turn and never across the +-pi seam. The result is wrapped to ``(-pi, pi]``
    where it was filled and left unchanged elsewhere. An angle before the first or
    after the last finite one takes that finite value. Without a finite angle
    nothing is filled.
    """
    finite = np.isfinite(values)
    if not finite.any() or finite.all():
        return values
    unwrapped = np.unwrap(values[finite])
    filled = np.interp(axis, axis[finite], unwrapped)
    out = values.copy()
    out[~finite] = np.angle(np.exp(1j * filled[~finite]))
    return out


def _median_with_nan(
    arr: npt.NDArray[np.float64], window: int
) -> npt.NDArray[np.float64]:
    """A centered running median over *window* rows that leaves non-finite rows alone.

    The median of a window reads only its finite values, so a missing row neither
    spreads nor counts. A window whose values are all missing gives the row's
    own value.
    """
    finite = np.isfinite(arr)
    if not finite.any():
        return arr
    smoothed = (
        pd.Series(arr)
        .rolling(window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64, copy=True)
    )
    smoothed[~finite] = np.nan
    return smoothed


def _smooth_angle(
    angle: npt.NDArray[np.float64],
    median_window: int | None,
    savgol_window: int | None,
    polyorder: int,
) -> npt.NDArray[np.float64]:
    """Smooth an angle series (radians) on its unit vector, and wrap to ``(-pi, pi]``.

    The cosine and sine are each filtered (running median, then Savitzky-Golay)
    and the angle is read back with ``atan2``, so a heading that crosses the +-pi
    seam is smoothed as the small turn it is. A non-finite angle stays missing,
    and no Savitzky-Golay window reaches across it.
    """
    finite = np.isfinite(angle)
    cos, sin = np.cos(angle), np.sin(angle)
    if median_window is not None:
        cos = _median_with_nan(cos, median_window)
        sin = _median_with_nan(sin, median_window)
    if savgol_window is not None:
        cos = savgol_filter_finite_runs(cos, savgol_window, polyorder)
        sin = savgol_filter_finite_runs(sin, savgol_window, polyorder)
    out = np.arctan2(sin, cos)
    out[~finite] = np.nan
    return out


_SPEED_THRESHOLD_DESCRIPTION = (
    "Unset, no frame is flagged bad. Set, a frame is flagged when its "
    "displacement from the previous row exceeds this speed times the "
    "seconds between the two rows, read from the time column, so a long "
    "gap allows a long move. In the unit of the X and Y position columns "
    "per second. Only the X, Y position is tested, so a keypoint that jumps "
    "alone is not flagged."
)

_INTERPOLATE_CENTROID_DESCRIPTION = (
    "Replace a bad frame's centroid position with linear interpolation "
    "between the nearest good frames, at the time of each frame (the "
    "frame's row position when the table has no time column), extending "
    "from the nearest good value at a sequence edge. Every remaining gap "
    "in each column is filled the same way."
)

_INTERPOLATE_POSE_DESCRIPTION = (
    "Replace a bad frame's pose keypoint positions with linear "
    "interpolation between the nearest good frames, at the time of each "
    "frame (the frame's row position when the table has no time column), "
    "extending from the nearest good value at a sequence edge. Every "
    "remaining gap in each column is filled the same way."
)

_EXPAND_FRAMES_DESCRIPTION = (
    "How many rows on each side of a speed-flagged row the bad flag extends. "
    "Rows, not seconds: on a table with uneven time steps the same count spans "
    "uneven time, and the run warns."
)

_SAVGOL_WINDOW_DESCRIPTION = (
    "Unset, no Savitzky-Golay smoothing is applied. Set, smooths centroid "
    "and pose positions regardless of the interpolation settings. Each run "
    "of an id's consecutive rows that have a value is filtered alone, so no "
    "window reaches across a missing value, and a run with fewer rows than "
    "the window is left unsmoothed. Must exceed savgol_polyorder. An "
    "odd value keeps the filter window centered. Rows, not seconds, and "
    "the filter assumes evenly spaced rows: on a table with uneven time steps "
    "the window spans uneven time and the run warns. Run resample-tracks "
    "first for even spacing."
)

_SAVGOL_POLYORDER_DESCRIPTION = "The polynomial order of the Savitzky-Golay filter."

_ANGLE_COLUMNS_DESCRIPTION = (
    "Angle columns, in radians, smoothed on their unit vector so a heading "
    "that crosses +-pi is smoothed as the small turn it is: the running median "
    "and the Savitzky-Golay filter act on the cosine and the sine, and the angle "
    "is read back wrapped to (-pi, pi]. With interpolate_pose a missing or bad "
    "row is filled first, along the shorter turn between the nearest good rows. "
    "Empty, every angle column passes through unchanged."
)

_POSITION_COLUMNS_DESCRIPTION = (
    "One more x and y column pair, in the unit of the pose keypoints, filled "
    "and smoothed as the keypoints are: filled with interpolate_pose, then the "
    "running median and the Savitzky-Golay filter. For a tracker's extra point, "
    "such as TRex's X#head and Y#head. Unset, those columns pass through "
    "unchanged."
)

_MEDIAN_WINDOW_DESCRIPTION = (
    "Unset, no running median is applied. Set, a centered running median over "
    "this many rows removes short spikes from the centroid, the pose keypoints, "
    "position_columns and angle_columns before the Savitzky-Golay filter. The "
    "median reads only the finite rows of its window. An odd value keeps the "
    "window centered. Rows, not seconds."
)

_LONG_RUN_FRAMES_DESCRIPTION = (
    "A filled centroid run of more rows than this is marked long_interp. "
    "Rows, not seconds: on a table with uneven time steps a run of this length "
    "spans uneven time."
)

_MARK_COLUMNS: tuple[str, ...] = (
    "interpolated",
    "interp_run_frames",
    "unbridgeable",
    "long_interp",
)
"""The interpolation marks of every output row."""


@final
@register_feature
class TrajectorySmooth:
    """
    Per-sequence feature that smooths and interpolates trajectory positions.

    Pipeline (per individual):
      1. Bad-frame detection: flag frames with speed > speed_threshold,
         expand flagged region by expand_frames in each direction.
      2. Bridge check: a run of rows to fill (a missing centroid or a bad
         frame) whose straight-line bridge between the observed rows on
         either side exceeds speed_threshold is unbridgeable. The speed gate
         alone never compares the rows on either side of a missing run, and
         fills a persistent jump between two individuals with a line.
      3. Interpolation: set positions to NaN at bad frames, linearly
         interpolate on the ``time`` column (on row position without
         one), forward/backward fill edges. Controlled separately
         for centroid (interpolate_centroid) and pose (interpolate_pose).
         Unbridgeable runs are filled too, so features that need
         continuous positions still run; a reduction to per-individual
         metrics excludes them through its ``exclude_cols``.
      4. Smoothing: with ``median_window``, a centered running median over
         the centroid, the pose keypoints, ``position_columns`` and
         ``angle_columns``; then savgol_filter on the same columns (always,
         regardless of interpolation flags), on each run of rows that have a
         value alone. A run shorter than ``savgol_window`` is left unsmoothed.
         An angle column is filled and smoothed on its unit vector, so the
         +-pi seam is no jump.

    Output is the full track DataFrame with smoothed positions replacing
    originals, plus these columns:

      - ``bad_frame``: the frame failed the speed gate, with expansion.
      - ``interpolated``: the centroid position was written by
        interpolation or an edge fill.
      - ``interp_run_frames``: the length of the filled run the row lies
        in, 0 for an observed row.
      - ``unbridgeable``: the row lies in an unbridgeable run. A run at a
        sequence edge is filled from one side and is never unbridgeable.
      - ``long_interp``: ``interpolated`` in a run longer than
        ``long_run_frames``.

    The windows ``expand_frames``, ``savgol_window`` and ``long_run_frames``
    count rows. On a table whose ``time`` steps are uneven they span uneven
    seconds, and the run warns, naming the largest step.

    Without ``interpolate_centroid`` the centroid is not filled, the marks
    are False and 0, and positions stay NaN. Without ``speed_threshold`` no
    run is unbridgeable.

    Downstream features consume the ``Result`` the run returned, or its
    storage name:
    ``Inputs((Result(feature="trajectory-smooth__from__tracks"),))``.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.trajectory_smooth.TrajectorySmooth.Params`.
    """

    category = "per-frame"
    name = "trajectory-smooth"
    version = "0.4"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(COLUMNS.id_col),
        ORDER_COLUMN,
        When(Column(COLUMNS.time_col), (ParamIs("speed_threshold"),)),
        ParamColumn("angle_columns"),
        ParamColumn("position_columns"),
    )
    provides: ClassVar[Provides] = Provides(
        passthrough=True,
        adds=(Column("bad_frame"), *(Column(name) for name in _MARK_COLUMNS)),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "speed_threshold",
            "savgol_window",
            "interpolate_pose",
        )
        value_terms: ClassVar[tuple[str, ...]] = ("savgol_runs",)

        speed_threshold: Annotated[
            float | None,
            Declared(
                _SPEED_THRESHOLD_DESCRIPTION,
                unit="units/s",
                descriptive_name="Maximum plausible speed",
            ),
        ] = None
        interpolate_centroid: Annotated[
            bool,
            Declared(
                _INTERPOLATE_CENTROID_DESCRIPTION,
                descriptive_name="Interpolate bad centroid positions",
            ),
        ] = True
        interpolate_pose: Annotated[
            bool,
            Declared(
                _INTERPOLATE_POSE_DESCRIPTION,
                descriptive_name="Interpolate bad keypoint positions",
            ),
        ] = False
        expand_frames: Annotated[
            int,
            Declared(
                _EXPAND_FRAMES_DESCRIPTION,
                unit="frames",
                descriptive_name="Rows flagged on each side",
            ),
        ] = 2
        savgol_window: Annotated[
            int | None,
            Declared(
                _SAVGOL_WINDOW_DESCRIPTION,
                unit="frames",
                descriptive_name="Savitzky-Golay window length",
            ),
        ] = None
        savgol_polyorder: Annotated[
            int,
            Declared(
                _SAVGOL_POLYORDER_DESCRIPTION, descriptive_name="Polynomial order"
            ),
        ] = 2
        long_run_frames: Annotated[
            int,
            Declared(
                _LONG_RUN_FRAMES_DESCRIPTION,
                unit="frames",
                descriptive_name="Long interpolation threshold",
            ),
        ] = 30
        angle_columns: Annotated[
            tuple[str, ...],
            Declared(
                _ANGLE_COLUMNS_DESCRIPTION,
                unit="rad",
                descriptive_name="Angle columns to smooth",
            ),
        ] = ()
        position_columns: Annotated[
            tuple[str, str] | None,
            Declared(
                _POSITION_COLUMNS_DESCRIPTION,
                descriptive_name="X and Y position columns",
            ),
        ] = None
        median_window: Annotated[
            int | None,
            Declared(
                _MEDIAN_WINDOW_DESCRIPTION,
                unit="frames",
                descriptive_name="Median filter window length",
            ),
        ] = None

        @model_validator(mode="after")
        def _check_named_columns(self) -> Self:
            """Refuse a window below 1 and a column named twice."""
            if self.median_window is not None and self.median_window < 1:
                raise ValueError(
                    f"trajectory-smooth: median_window is {self.median_window}; "
                    "set at least 1 row, or leave it unset."
                )
            named = [*self.angle_columns, *(self.position_columns or ())]
            repeated = sorted({c for c in named if named.count(c) > 1})
            if repeated:
                raise ValueError(
                    f"trajectory-smooth: {', '.join(repeated)} named twice across "
                    "angle_columns and position_columns. Name each column once."
                )
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less the smoothing extras while they are unset.

            A run that sets none of ``angle_columns``, ``position_columns`` and
            ``median_window`` has the identity it had before they existed.

            A run that sets ``savgol_window`` without both interpolations adds
            ``savgol_runs``: its filter runs over each stretch of values alone,
            where a missing value counted as 0. With both interpolations every
            filtered column has a value on every row or on none, so such a run
            reads what it read before and keeps its identifier.
            """
            dumped = self.drop_at_default(
                super().identity_dump(),
                ("angle_columns", "position_columns", "median_window"),
            )
            if self.savgol_window is not None and not (
                self.interpolate_centroid and self.interpolate_pose
            ):
                dumped["savgol_runs"] = "finite"
            return dumped

    def __init__(
        self,
        inputs: TrajectorySmooth.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- State (stateless feature) ---

    @staticmethod
    def temporal_reach(params: TrajectorySmooth.Params) -> int | None:
        """Rows on each side that one row reads, ``None`` under interpolation.

        A bad or missing frame is filled from the nearest good frames, however far
        away they are, so no param bounds an interpolating run. Without
        interpolation a row reads the Savitzky-Golay window, after it the
        running median (``median_window // 2`` rows more), and, for
        ``bad_frame``, a displacement flag expanded by ``expand_frames`` (the
        speed of a frame reads one further back). The window is centered on its
        row except at the ends of a run of values, which a gap or a sequence's
        end makes: there the filter fits the run's first or last window, so a row
        reads up to ``savgol_window - 1`` rows on one side. The reach counts
        rows, one per frame on a table that drops none. On one that does, a row
        window spans uneven seconds.
        """
        if params.interpolate_centroid or params.interpolate_pose:
            return None
        reach = 0
        if params.speed_threshold is not None:
            reach = params.expand_frames + 1
        smoothing = (params.savgol_window or 1) - 1 + (params.median_window or 1) // 2
        return max(reach, smoothing)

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
        if df is None or df.empty:
            return pd.DataFrame()

        p = self.params
        if p.speed_threshold is not None:
            ensure_columns(df, [COLUMNS.time_col])
        order_col = resolve_order_col(df)
        # Sorting first orders the individuals by their first row in time.
        df = df.sort_values(order_col).reset_index(drop=True)
        named = [*p.angle_columns, *(p.position_columns or ())]
        if named:
            ensure_columns(df, named)
        pose_pairs = pose_column_pairs(df.columns)
        if p.position_columns is not None:
            pose_pairs = [*pose_pairs, p.position_columns]
        warn_if_table_irregular(df, self.name)

        out_parts = [
            self._process_one_id(rows, p, order_col, pose_pairs)
            for _, rows in iter_individuals(df, order_col)
        ]

        if not out_parts:
            return pd.DataFrame()
        return pd.concat(out_parts, axis=0, ignore_index=True)

    # --- Internal helpers ---

    def _process_one_id(
        self,
        sub: pd.DataFrame,
        p: TrajectorySmooth.Params,
        order_col: str,
        pose_pairs: list[tuple[str, str]],
    ) -> pd.DataFrame:
        """Clean and smooth one individual's rows, sorted by *order_col* and indexed from 0."""
        x_col, y_col = COLUMNS.x_col, COLUMNS.y_col
        n = len(sub)

        # Standardize inf to NaN so interpolation and smoothing handle gaps correctly
        for col in sub.select_dtypes(include=[np.floating]).columns:
            sub[col] = sub[col].replace([np.inf, -np.inf], np.nan)

        has_centroid = x_col in sub.columns and y_col in sub.columns
        # Read only under a threshold, which is what needs seconds.
        time = (
            sub[COLUMNS.time_col].to_numpy(dtype=float)
            if p.speed_threshold is not None
            else np.zeros(n)
        )
        axis = _interpolation_axis(sub)

        # --- Step 1: Bad-frame detection ---
        if p.speed_threshold is not None and has_centroid:
            x = sub[x_col].to_numpy(dtype=float)
            y = sub[y_col].to_numpy(dtype=float)
            dx = np.diff(x, prepend=np.nan)
            dy = np.diff(y, prepend=np.nan)
            # A step allows the move its seconds allow, so a long gap is not a jump.
            allowed = p.speed_threshold * step_seconds(time)
            bad_mask = np.hypot(dx, dy) > allowed
            # Expand bad region
            if p.expand_frames > 0 and np.any(bad_mask):
                bad_indices = np.where(bad_mask)[0]
                expanded = set()
                for idx in bad_indices:
                    for offset in range(-p.expand_frames, p.expand_frames + 1):
                        ei = idx + offset
                        if 0 <= ei < n:
                            expanded.add(ei)
                bad_mask = np.zeros(n, dtype=bool)
                bad_mask[list(expanded)] = True
            sub["bad_frame"] = bad_mask
        else:
            sub["bad_frame"] = False

        bad = sub["bad_frame"].to_numpy(dtype=bool)

        # --- Step 2: Bridge check and interpolation marks ---
        if p.interpolate_centroid and has_centroid:
            marks = _fill_marks(
                sub[x_col].to_numpy(dtype=float),
                sub[y_col].to_numpy(dtype=float),
                time,
                bad,
                p.speed_threshold,
            )
            sub["interpolated"] = marks.interpolated
            sub["interp_run_frames"] = marks.interp_run_frames
            sub["unbridgeable"] = marks.unbridgeable
            sub["long_interp"] = marks.interpolated & (
                marks.interp_run_frames > p.long_run_frames
            )
        else:
            sub["interpolated"] = False
            sub["interp_run_frames"] = np.zeros(n, dtype=np.int64)
            sub["unbridgeable"] = False
            sub["long_interp"] = False

        # --- Step 3: Interpolation (centroid) ---
        if p.interpolate_centroid and has_centroid:
            sub.loc[bad, x_col] = np.nan
            sub.loc[bad, y_col] = np.nan
            for col in (x_col, y_col):
                sub[col] = _fill_on_axis(sub[col].to_numpy(dtype=float), axis)

        # --- Step 4: Interpolation (pose) ---
        if p.interpolate_pose and pose_pairs:
            for px_col, py_col in pose_pairs:
                sub.loc[bad, px_col] = np.nan
                sub.loc[bad, py_col] = np.nan
                for col in (px_col, py_col):
                    sub[col] = _fill_on_axis(sub[col].to_numpy(dtype=float), axis)

        # --- Step 4b: Interpolation (angles), along the shorter turn ---
        for angle_col in p.angle_columns:
            values = sub[angle_col].to_numpy(dtype=float, copy=True)
            if p.interpolate_pose:
                values[bad] = np.nan
                values = _fill_angle_on_axis(values, axis)
            sub[angle_col] = _smooth_angle(
                values, p.median_window, p.savgol_window, p.savgol_polyorder
            )

        # --- Step 5a: Running median ---
        if p.median_window is not None:
            median_cols = [*pose_pairs]
            if x_col in sub.columns and y_col in sub.columns:
                median_cols.append((x_col, y_col))
            for pair in median_cols:
                for col in pair:
                    sub[col] = _median_with_nan(
                        sub[col].to_numpy(dtype=float), p.median_window
                    )

        # --- Step 5: Savgol smoothing ---
        if p.savgol_window is not None:
            # Pose always, regardless of interpolate_pose.
            savgol_cols = [*pose_pairs]
            if x_col in sub.columns and y_col in sub.columns:
                savgol_cols.append((x_col, y_col))
            for pair in savgol_cols:
                for col in pair:
                    sub[col] = savgol_filter_finite_runs(
                        sub[col].to_numpy(dtype=float),
                        p.savgol_window,
                        p.savgol_polyorder,
                    )

        return sub
