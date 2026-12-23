"""
ApproachAvoidance feature.

Detects approach-avoidance (AA) events for all C(n,2) unordered pairs per sequence.

The decision logic follows trajognize (https://github.com/vasarhelyi/trajognize,
GPL-3.0) and the approach-avoidance analyses of Nagy et al. (2013), PNAS
110:13049, doi:10.1073/pnas.1305552110, and Nagy, Davidson, Vasarhelyi, Abel,
Kubinyi, El Hady and Vicsek (2024), Sci Rep 14:22857,
doi:10.1038/s41598-024-72437-5. See NOTICE.

Default decision logic follows trajognize AA:
  - role-specific speed thresholds (approacher vs avoider)
  - distance threshold
  - cosine thresholds between velocity and pair direction
  - approacher forward-motion gate vs body orientation
  - minimum event continuity (min_event_count of min_event_length frames)

Optional sliding-window averaging can be enabled, but it is OFF by default
to preserve trajognize-style framewise behavior.

Output columns (per frame and ordered pair):
  - frame, id1 (the focal), id2 (the other), perspective
  - label_id: primary non-directional AA label for visualization compatibility
  - aa_event: 1 if either direction is active
  - aa_event_directed: 1 if id1 approaches and id2 avoids
  - id1_tracked, id2_tracked: 1 where the focal and the other are tracked, with
    interpolation.keep_untracked_frames set
  - sequence, and group when the input has it
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, Literal, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.individuals import id_arenas, individual_pairs
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    ORDER_COLUMN,
    Column,
    Conditional,
    ParamIs,
    Provides,
    Requirement,
    When,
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
from mosaic.core.params import Declared, Params
from mosaic.core.timebase import step_seconds, uniform_grid_rate

from .helpers import (
    ID_TRACKED_COLUMNS,
    TRACKED_A,
    TRACKED_B,
    clean_tracks_grouped,
    ensure_columns,
    join_pair_tracks,
    report_pair_frames,
    track_frames,
    with_source_time,
)
from .registry import register_feature
from .types import KEEP_UNTRACKED_FIELD, InterpolationConfig

_INTERPOLATION_DESCRIPTION = (
    "Interpolation settings applied to position and orientation gaps "
    "before computing distances and velocities."
)

_VELOCITY_UNITS_DESCRIPTION = (
    "The time unit a computed speed is expressed in before comparing it "
    "against a velocity threshold. Per second divides each displacement "
    "by the seconds between its two rows, read from the time column."
)

_ANGLE_UNITS_DESCRIPTION = (
    "Unit of the orientation column, read when orientation_gate_cos is "
    "set. auto detects radians or degrees from the value range."
)

_CONSECUTIVE_FRAME_DELTA_DESCRIPTION = (
    "The expected frame step between consecutive rows. A velocity is "
    "left unset where the actual step does not match it."
)

_DISTANCE_THRESHOLD_DESCRIPTION = (
    "Maximum inter-animal distance, in position units, for a frame to be AA-eligible."
)

_APPROACHER_VELOCITY_THRESHOLD_DESCRIPTION = (
    "Minimum speed of the approaching animal, in position units per "
    "frame or per second as velocity_units selects."
)

_AVOIDER_VELOCITY_THRESHOLD_DESCRIPTION = (
    "Minimum speed of the avoiding animal, in position units per frame "
    "or per second as velocity_units selects."
)

_COS_APPROACHER_THRESHOLD_DESCRIPTION = (
    "Minimum cosine between the approacher's velocity and the direction "
    "toward its partner."
)

_COS_AVOIDER_THRESHOLD_DESCRIPTION = (
    "Minimum cosine between the avoider's velocity and the direction "
    "away from its partner."
)

_MIN_EVENT_LENGTH_DESCRIPTION = (
    "Length of the trailing window checked for qualifying rows."
)

_MIN_EVENT_COUNT_DESCRIPTION = (
    "Minimum count of qualifying rows within the min_event_length window "
    "required for a candidate row to count as part of an event. Values "
    "above min_event_length are silently clamped down to it."
)

_ORIENTATION_GATE_COS_DESCRIPTION = (
    "Unset, the orientation gate does not apply. Set, the approacher's "
    "body orientation must align with its velocity to at least this "
    "cosine, and a table with no orientation column raises. The default "
    "is cos(30 degrees)."
)

_SMOOTH_WINDOW_SEC_DESCRIPTION = (
    "Unset, thresholds apply framewise. Set, average distance, speed and "
    "cosine metrics over this many seconds before thresholding. The "
    "window is a whole number of rows at the frame rate measured from the "
    "time column, so a table that steps unevenly is warned about."
)


def heading_turn(
    angle_units: Literal["radians", "degrees", "auto"],
    *headings: pd.Series[float],
) -> float:
    """A full turn in the unit the orientation gate reads the *headings* in.

    ``auto`` reads degrees when a heading exceeds ``2 * pi`` in absolute value, as
    the gate does.
    """
    radians = 2 * np.pi
    if angle_units == "degrees":
        return 360.0
    if angle_units == "auto" and any(float(h.abs().max()) > radians for h in headings):
        return 360.0
    return radians


@final
@register_feature
class ApproachAvoidance:
    """Approach-avoidance events between every pair of individuals in a sequence.

    For N animals per sequence, evaluates all N*(N-1)/2 unordered pairs, and
    writes each as two rows -- one per ordered pair, keyed by
    ``(frame, id1, id2)``. ``id1`` is the focal, ``id2`` the other,
    and ``aa_event_directed`` is 1 where the focal approaches and the other
    avoids. ``aa_event`` and ``label_id`` are the non-directional union and are
    the same on both rows, as any symmetric quantity is.

    The direction used to live in two columns of one unordered row
    (``aa_event_12`` / ``aa_event_21``). That shape matched only half the rows of
    any both-perspectives feature it was merged with, and the merge read as a
    broadcast rather than refusing.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.approach_avoidance.ApproachAvoidance.Params`.
    """

    category = "per-frame"
    name = "approach-avoidance"
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "pair"
    follows_ids: bool = True
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.seq_col),
        Column(C.x_col),
        Column(C.y_col),
        ORDER_COLUMN,
        When(Column(C.orientation_col), (ParamIs("orientation_gate_cos"),)),
        When(Column(C.time_col), (ParamIs("velocity_units", equals="per_second"),)),
        When(Column(C.time_col), (ParamIs("smooth_window_sec"),)),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.frame_col),
            Column("id1"),
            Column("id2"),
            Column("perspective"),
            Column("label_id"),
            Column("aa_event"),
            Column("aa_event_directed"),
            Column(C.seq_col),
        ),
        conditional=(
            *kept(C.time_col, C.group_col),
            *(
                Conditional(Column(name), when_param=KEEP_UNTRACKED_FIELD)
                for name in ID_TRACKED_COLUMNS
            ),
        ),
        # The union of both directions, written on both rows of the pair.
        symmetric=(Column("aa_event"), Column("label_id")),
    )

    # A table of positions joined with heading's ANGLE, as on mosaic_v1 tracks
    # that do not record it. The requirements name the columns read.
    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        interpolation: Annotated[
            InterpolationConfig,
            Declared(
                _INTERPOLATION_DESCRIPTION,
                descriptive_name="Gap interpolation settings",
            ),
        ] = Field(default_factory=InterpolationConfig)
        velocity_units: Annotated[
            Literal["per_frame", "per_second"],
            Declared(
                _VELOCITY_UNITS_DESCRIPTION, descriptive_name="Time unit of speed"
            ),
        ] = "per_frame"
        angle_units: Annotated[
            Literal["radians", "degrees", "auto"],
            Declared(
                _ANGLE_UNITS_DESCRIPTION, descriptive_name="Unit of orientation column"
            ),
        ] = "radians"
        consecutive_frame_delta: Annotated[
            float,
            Declared(
                _CONSECUTIVE_FRAME_DELTA_DESCRIPTION,
                unit="frames",
                descriptive_name="Expected step between rows",
            ),
        ] = 1.0
        distance_threshold: Annotated[
            float,
            Declared(
                _DISTANCE_THRESHOLD_DESCRIPTION,
                descriptive_name="Maximum distance between individuals",
            ),
        ] = Field(default=200.0, gt=0)
        approacher_velocity_threshold: Annotated[
            float,
            Declared(
                _APPROACHER_VELOCITY_THRESHOLD_DESCRIPTION,
                descriptive_name="Minimum speed of approacher",
            ),
        ] = Field(default=5.0, ge=0)
        avoider_velocity_threshold: Annotated[
            float,
            Declared(
                _AVOIDER_VELOCITY_THRESHOLD_DESCRIPTION,
                descriptive_name="Minimum speed of avoider",
            ),
        ] = Field(default=5.0, ge=0)
        cos_approacher_threshold: Annotated[
            float,
            Declared(
                _COS_APPROACHER_THRESHOLD_DESCRIPTION,
                descriptive_name="Minimum approach direction cosine",
            ),
        ] = Field(default=0.8, ge=-1, le=1)
        cos_avoider_threshold: Annotated[
            float,
            Declared(
                _COS_AVOIDER_THRESHOLD_DESCRIPTION,
                descriptive_name="Minimum avoidance direction cosine",
            ),
        ] = Field(default=0.5, ge=-1, le=1)
        min_event_length: Annotated[
            int,
            Declared(
                _MIN_EVENT_LENGTH_DESCRIPTION,
                unit="frames",
                descriptive_name="Event window length",
            ),
        ] = Field(default=10, ge=1)
        min_event_count: Annotated[
            int,
            Declared(
                _MIN_EVENT_COUNT_DESCRIPTION,
                unit="frames",
                descriptive_name="Minimum qualifying rows per window",
            ),
        ] = Field(default=5, ge=1)
        orientation_gate_cos: Annotated[
            float | None,
            Declared(
                _ORIENTATION_GATE_COS_DESCRIPTION,
                descriptive_name="Minimum body-velocity alignment cosine",
            ),
        ] = Field(default=0.8660254037844386, ge=0, le=1)
        smooth_window_sec: Annotated[
            float | None,
            Declared(
                _SMOOTH_WINDOW_SEC_DESCRIPTION,
                unit="s",
                descriptive_name="Smoothing window length",
            ),
        ] = Field(default=None, gt=0)

    def __init__(
        self,
        inputs: ApproachAvoidance.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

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
        return with_source_time(self._rows(df), df)

    def _rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        p = self.params
        order_col = resolve_order_col(df)
        required = [C.id_col, C.seq_col, C.x_col, C.y_col]
        if p.orientation_gate_cos is not None:
            required.append(C.orientation_col)
        reads_time = p.velocity_units == "per_second" or p.smooth_window_sec is not None
        if reads_time:
            required.append(C.time_col)
        ensure_columns(df, required)
        # One rate for the whole table, measured once. It sets the window's rows.
        rate = (
            uniform_grid_rate(df, self.name)
            if p.smooth_window_sec is not None
            else None
        )

        cols = list(dict.fromkeys([order_col] + required))
        if C.group_col in df.columns:
            cols.append(C.group_col)
        df_small = df[cols].copy()
        if order_col == "frame":
            df_small[order_col] = df_small[order_col].astype(int, errors="ignore")

        group_cols = [C.seq_col, C.id_col]
        data_cols = [C.x_col, C.y_col]
        if C.orientation_col in df_small.columns:
            data_cols.append(C.orientation_col)

        keep = p.interpolation.keep_untracked_frames
        spans = track_frames(df_small, order_col)
        df_small = clean_tracks_grouped(
            df_small, group_cols, data_cols, order_col, p.interpolation
        )

        out_frames: list[pd.DataFrame] = []
        written: dict[tuple[str, int, int], npt.NDArray[np.generic]] = {}

        for sequence, gseq in df_small.groupby(C.seq_col):
            ids = sorted(gseq[C.id_col].unique())
            if len(ids) < 2:
                continue
            for id_a, id_b in individual_pairs(ids, id_arenas(df)):
                pair_df = self._compute_pair(gseq, id_a, id_b, order_col, rate)
                if pair_df is not None and not pair_df.empty:
                    out_frames.append(pair_df)
                    written[(str(sequence), int(id_a), int(id_b))] = pair_df[
                        "frame"
                    ].unique()

        report_pair_frames(self.name, df, spans, written, keep_untracked=keep)
        if not out_frames:
            return pd.DataFrame(
                columns=[
                    "frame",
                    "id1",
                    "id2",
                    "perspective",
                    "label_id",
                    "aa_event",
                    "aa_event_directed",
                    C.seq_col,
                    C.group_col,
                ]
            )

        out = pd.concat(out_frames, ignore_index=True)
        out = out.sort_values(["id1", "id2", "perspective", "frame"]).reset_index(
            drop=True
        )
        return out

    # ----------------------- Pair computation --------------------

    def _compute_pair(
        self,
        gseq: pd.DataFrame,
        id_a: int,
        id_b: int,
        order_col: str,
        rate: float | None,
    ) -> pd.DataFrame | None:
        p = self.params

        ori_gate_cos = p.orientation_gate_cos
        cols = [order_col, C.x_col, C.y_col]
        carried: list[str] = []
        if p.velocity_units == "per_second" and order_col != C.time_col:
            carried.append(C.time_col)
            cols.append(C.time_col)
        if ori_gate_cos is not None and C.orientation_col in gseq.columns:
            cols.append(C.orientation_col)
        A = gseq[gseq[C.id_col] == id_a][cols].copy()
        B = gseq[gseq[C.id_col] == id_b][cols].copy()

        if A.empty or B.empty:
            return None

        A = A.sort_values(order_col).rename(columns={order_col: "frame"})
        B = B.sort_values(order_col).rename(columns={order_col: "frame"})

        keep = p.interpolation.keep_untracked_frames
        headings = [C.orientation_col] if C.orientation_col in cols else []
        turn = heading_turn(
            p.angle_units, *(track[column] for track in (A, B) for column in headings)
        )
        j = join_pair_tracks(
            A,
            B,
            on="frame",
            keep_untracked=keep,
            carried=carried,
            angles=headings,
            angle_period=turn,
        )
        if j.empty or len(j) < 2:
            return None

        # Extract positions
        x_a = j[f"{C.x_col}_A"].to_numpy(dtype=np.float64)
        y_a = j[f"{C.y_col}_A"].to_numpy(dtype=np.float64)
        x_b = j[f"{C.x_col}_B"].to_numpy(dtype=np.float64)
        y_b = j[f"{C.y_col}_B"].to_numpy(dtype=np.float64)
        frames = j["frame"].to_numpy().astype(int)
        n = len(frames)
        eps = 1e-12
        expected_delta = p.consecutive_frame_delta

        # Trajognize-style velocity: frame-to-frame difference (not centered gradient).
        v_ax = np.full(n, np.nan, dtype=np.float64)
        v_ay = np.full(n, np.nan, dtype=np.float64)
        v_bx = np.full(n, np.nan, dtype=np.float64)
        v_by = np.full(n, np.nan, dtype=np.float64)
        if n > 1:
            frame_delta = np.diff(frames.astype(np.float64))
            valid_step = np.isclose(frame_delta, expected_delta)
            idx = np.where(valid_step)[0] + 1
            v_ax[idx] = x_a[idx] - x_a[idx - 1]
            v_ay[idx] = y_a[idx] - y_a[idx - 1]
            v_bx[idx] = x_b[idx] - x_b[idx - 1]
            v_by[idx] = y_b[idx] - y_b[idx - 1]

        if p.velocity_units == "per_second":
            # Each displacement over the seconds between its two rows.
            times = (j["frame"] if order_col == C.time_col else j[C.time_col]).to_numpy(
                dtype=np.float64
            )
            seconds = step_seconds(times)
            v_ax /= seconds
            v_ay /= seconds
            v_bx /= seconds
            v_by /= seconds

        speed_a = np.sqrt(v_ax * v_ax + v_ay * v_ay)
        speed_b = np.sqrt(v_bx * v_bx + v_by * v_by)

        # Pair direction d_12 points from id1 to id2 after canonicalization.
        # We'll canonicalize identities first, then remap signals accordingly.
        dx_ab = x_b - x_a
        dy_ab = y_b - y_a
        dist = np.sqrt(dx_ab * dx_ab + dy_ab * dy_ab)

        # Canonical pair order: id1 = min, id2 = max
        id1 = min(id_a, id_b)
        id2 = max(id_a, id_b)
        a_is_id1 = id_a == id1

        if a_is_id1:
            dx12 = dx_ab
            dy12 = dy_ab
            v1x, v1y = v_ax, v_ay
            v2x, v2y = v_bx, v_by
            speed1, speed2 = speed_a, speed_b
            ori1 = j.get(f"{C.orientation_col}_A")
            ori2 = j.get(f"{C.orientation_col}_B")
        else:
            dx12 = -dx_ab
            dy12 = -dy_ab
            v1x, v1y = v_bx, v_by
            v2x, v2y = v_ax, v_ay
            speed1, speed2 = speed_b, speed_a
            ori1 = j.get(f"{C.orientation_col}_B")
            ori2 = j.get(f"{C.orientation_col}_A")

        # Cosine metrics equivalent to trajognize:
        # direction 12: id1 approaches id2, id2 avoids id1
        cos_app_12 = (v1x * dx12 + v1y * dy12) / (np.maximum(dist * speed1, eps))
        cos_avoid_12 = (v2x * dx12 + v2y * dy12) / (np.maximum(dist * speed2, eps))
        # direction 21: id2 approaches id1, id1 avoids id2 (flip direction vector)
        cos_app_21 = (v2x * (-dx12) + v2y * (-dy12)) / (np.maximum(dist * speed2, eps))
        cos_avoid_21 = (v1x * (-dx12) + v1y * (-dy12)) / (
            np.maximum(dist * speed1, eps)
        )

        # Approacher orientation gate (trajognize v7 behavior).
        # When enabled (threshold is not None), requires the approacher's
        # velocity direction to align with its body orientation
        # (cos >= threshold). When None, the candidate masks below
        # simply omit the orientation term.
        cos_ori_vel_1: np.ndarray | None = None
        cos_ori_vel_2: np.ndarray | None = None
        if ori_gate_cos is not None:
            if ori1 is None or ori2 is None:
                raise ValueError(
                    "[approach-avoidance] Orientation gate enabled but orientation column "
                    f"'{C.orientation_col}' not available for merged pair."
                )
            th1 = ori1.to_numpy(dtype=np.float64)
            th2 = ori2.to_numpy(dtype=np.float64)
            unit_mode = p.angle_units
            if unit_mode == "degrees":
                th1 = np.deg2rad(th1)
                th2 = np.deg2rad(th2)
            elif unit_mode == "auto":
                if (
                    np.nanmax(np.abs(th1)) > 2 * np.pi
                    or np.nanmax(np.abs(th2)) > 2 * np.pi
                ):
                    th1 = np.deg2rad(th1)
                    th2 = np.deg2rad(th2)
            o1x, o1y = np.cos(th1), np.sin(th1)
            o2x, o2y = np.cos(th2), np.sin(th2)
            cos_ori_vel_1 = (v1x * o1x + v1y * o1y) / np.maximum(speed1, eps)
            cos_ori_vel_2 = (v2x * o2x + v2y * o2y) / np.maximum(speed2, eps)

        # Optional sliding-window smoothing (window_sec not None enables).
        window_sec = p.smooth_window_sec
        if window_sec is not None and rate is not None:
            win_frames = max(1, int(round(window_sec * rate)))
            dist_eval = self._sliding_nanmean(dist, win_frames)
            speed1_eval = self._sliding_nanmean(speed1, win_frames)
            speed2_eval = self._sliding_nanmean(speed2, win_frames)
            cos_app_12_eval = self._sliding_nanmean(cos_app_12, win_frames)
            cos_avoid_12_eval = self._sliding_nanmean(cos_avoid_12, win_frames)
            cos_app_21_eval = self._sliding_nanmean(cos_app_21, win_frames)
            cos_avoid_21_eval = self._sliding_nanmean(cos_avoid_21, win_frames)
        else:
            dist_eval = dist
            speed1_eval = speed1
            speed2_eval = speed2
            cos_app_12_eval = cos_app_12
            cos_avoid_12_eval = cos_avoid_12
            cos_app_21_eval = cos_app_21
            cos_avoid_21_eval = cos_avoid_21

        # Orientation eval: None when gate is off, optionally smoothed when on
        cos_ori_vel_1_eval: np.ndarray | None = None
        cos_ori_vel_2_eval: np.ndarray | None = None
        if cos_ori_vel_1 is not None and cos_ori_vel_2 is not None:
            if window_sec is not None and rate is not None:
                wf = max(1, int(round(window_sec * rate)))
                cos_ori_vel_1_eval = self._sliding_nanmean(cos_ori_vel_1, wf)
                cos_ori_vel_2_eval = self._sliding_nanmean(cos_ori_vel_2, wf)
            else:
                cos_ori_vel_1_eval = cos_ori_vel_1
                cos_ori_vel_2_eval = cos_ori_vel_2

        # Thresholds
        dist_thr = p.distance_threshold
        va_thr = p.approacher_velocity_threshold
        vb_thr = p.avoider_velocity_threshold
        cos_app_thr = p.cos_approacher_threshold
        cos_avoid_thr = p.cos_avoider_threshold

        base_valid = np.isfinite(speed1) & np.isfinite(speed2)

        common_ok = (
            base_valid
            & np.isfinite(dist_eval)
            & np.isfinite(speed1_eval)
            & np.isfinite(speed2_eval)
            & np.isfinite(cos_app_12_eval)
            & np.isfinite(cos_avoid_12_eval)
            & np.isfinite(cos_app_21_eval)
            & np.isfinite(cos_avoid_21_eval)
            & (dist_eval > 0.0)
            & (dist_eval <= dist_thr)
        )

        cand_12 = (
            common_ok
            & (speed1_eval >= va_thr)
            & (speed2_eval >= vb_thr)
            & (cos_app_12_eval >= cos_app_thr)
            & (cos_avoid_12_eval >= cos_avoid_thr)
        )

        cand_21 = (
            common_ok
            & (speed2_eval >= va_thr)
            & (speed1_eval >= vb_thr)
            & (cos_app_21_eval >= cos_app_thr)
            & (cos_avoid_21_eval >= cos_avoid_thr)
        )

        if (
            ori_gate_cos is not None
            and cos_ori_vel_1_eval is not None
            and cos_ori_vel_2_eval is not None
        ):
            cand_12 &= cos_ori_vel_1_eval >= ori_gate_cos
            cand_21 &= cos_ori_vel_2_eval >= ori_gate_cos

        min_event_length = max(1, p.min_event_length)
        min_event_count = max(1, p.min_event_count)
        if min_event_count > min_event_length:
            min_event_count = min_event_length

        aa_event_12 = self._min_count_window_gate(
            cand_12, frames, min_event_length, min_event_count
        ).astype(np.int8)
        aa_event_21 = self._min_count_window_gate(
            cand_21, frames, min_event_length, min_event_count
        ).astype(np.int8)

        aa_event = np.maximum(aa_event_12, aa_event_21)

        # One row per ordered pair. The direction that used to sit in two columns
        # of one row is now which row you are on; the symmetric union is written
        # the same on both, as a symmetric quantity always is.
        tracked_1, tracked_2 = (
            ((j[TRACKED_A], j[TRACKED_B]) if a_is_id1 else (j[TRACKED_B], j[TRACKED_A]))
            if keep
            else (None, None)
        )
        blocks: list[pd.DataFrame] = []
        for perspective, (focal, other, directed) in enumerate(
            ((id1, id2, aa_event_12), (id2, id1, aa_event_21))
        ):
            block = pd.DataFrame(
                {
                    "frame": frames,
                    "id1": focal,
                    "id2": other,
                    "perspective": perspective,
                    # An int8 copy of aa_event under the name that the
                    # visualization loaders look for first as a label column.
                    # It is bookkeeping, so no fit reads it as a measurement.
                    "label_id": aa_event.astype(np.int8, copy=False),
                    "aa_event": aa_event,
                    "aa_event_directed": directed,
                }
            )
            if tracked_1 is not None and tracked_2 is not None:
                focal_tracked, other_tracked = (
                    (tracked_1, tracked_2)
                    if perspective == 0
                    else (tracked_2, tracked_1)
                )
                focal_name, other_name = ID_TRACKED_COLUMNS
                block[focal_name] = focal_tracked.to_numpy()
                block[other_name] = other_tracked.to_numpy()
            blocks.append(block)
        out = pd.concat(blocks, ignore_index=True)

        for col in (C.seq_col, C.group_col):
            if col in gseq.columns:
                out[col] = gseq[col].iloc[0]

        return out

    @staticmethod
    def _sliding_mean(x: np.ndarray, win: int) -> np.ndarray:
        if win <= 1:
            return x
        # For even windows, asymmetric padding preserves output length == input length.
        left = win // 2
        right = win - 1 - left
        xp = np.pad(x, pad_width=(left, right), mode="reflect")
        ker = np.ones(win, dtype=np.float64) / float(win)
        return np.convolve(xp, ker, mode="valid")

    @staticmethod
    def _sliding_nanmean(x: np.ndarray, win: int) -> np.ndarray:
        if win <= 1:
            return x
        finite = np.isfinite(x)
        x0 = np.where(finite, x, 0.0)
        w = finite.astype(np.float64)
        num = ApproachAvoidance._sliding_mean(x0, win)
        den = ApproachAvoidance._sliding_mean(w, win)
        out = np.full_like(num, np.nan, dtype=np.float64)
        good = den > 0
        out[good] = num[good] / den[good]
        return out

    @staticmethod
    def _min_count_window_gate(
        candidate: np.ndarray,
        frames: np.ndarray,
        window_len: int,
        min_count: int,
    ) -> np.ndarray:
        """Trajognize-style continuity gate: >=min_count hits in last window_len frames."""
        if len(candidate) == 0:
            return np.zeros(0, dtype=bool)
        if window_len <= 1 and min_count <= 1:
            return candidate.astype(bool)

        cand = candidate.astype(np.int32, copy=False)
        fr = frames.astype(np.int64, copy=False)
        csum = np.concatenate([[0], np.cumsum(cand, dtype=np.int64)])
        left = np.searchsorted(fr, fr - int(window_len) + 1, side="left")
        idx = np.arange(len(fr), dtype=np.int64)
        counts = csum[idx + 1] - csum[left]
        return candidate & (counts >= int(min_count))
