from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.individuals import iter_individuals
from mosaic.core.pipeline.column_contract import (
    AnyOf,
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
    Inputs,
    InputStream,
    Result,
    TrackInput,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params

from .helpers import ego_rotate, ensure_columns, wrap_angle
from .registry import register_feature

_SPEED_COL_DESCRIPTION = (
    "The focal individual's speed column. Falls back to speed when absent."
)

_NN_ID_COL_DESCRIPTION = (
    "The nearest neighbor's id column. Falls back to nn_fishID when absent."
)

_NN_DX_EGO_COL_DESCRIPTION = (
    "The column that records the neighbor's x offset in the focal's ego frame."
)

_NN_DY_EGO_COL_DESCRIPTION = (
    "The column that records the neighbor's y offset in the focal's ego frame."
)

_NN_DX_WORLD_COL_DESCRIPTION = (
    "The column that records the neighbor's x offset in the world "
    "frame, rotated into the ego frame when either nn_dx_ego_col or "
    "nn_dy_ego_col is absent."
)

_NN_DY_WORLD_COL_DESCRIPTION = (
    "The column that records the neighbor's y offset in the world "
    "frame, rotated into the ego frame when either nn_dx_ego_col or "
    "nn_dy_ego_col is absent."
)

_FOCAL_COL_DESCRIPTION = (
    "The column flagging a focal individual. Used to look up whether "
    "each row's nearest neighbor is itself focal, published as "
    "neighbor_focal, and passed through to the output when present."
)

_DIFF_NUMFRAMES_DESCRIPTION = (
    "How far ahead the response delta is measured, unless "
    "diff_numframes_col overrides it for a row."
)

_DIFF_NUMFRAMES_COL_DESCRIPTION = (
    "The column that records a per-row lag in frames, used instead of "
    "diff_numframes wherever it rounds to a finite whole number of "
    "frames of at least one. Unset, or naming a column the table does "
    "not have, every row uses diff_numframes. Expresses a "
    "speed-adjusted delay (tau_i = tau_ref * S_ref / S_group) that one "
    "scalar cannot vary per entry."
)

_EMIT_BACKWARD_DESCRIPTION = (
    "Also emit the backward window: dx_back and dy_back, computed as "
    "the position at t minus the position at t-tau. A row with no "
    "valid backward window gets NaN instead of being dropped."
)

_WRAP_ANGLE_DESCRIPTION = (
    "Wrap the heading difference to [-pi, pi]. When False, the raw difference is kept."
)

_DIVIDE_DANGLE_BY_FRAMES_DESCRIPTION = (
    "Divide the heading change by the number of frames it spans. When "
    "False, the raw windowed difference is kept."
)

_SCALE_DANGLE_BY_FPS_DESCRIPTION = (
    "Multiply the heading change by the window's own frame rate, its "
    "frames over the seconds between its two rows (the time column). "
    "Together with divide_dangle_by_frames this gives radians per "
    "second, whatever frames the track dropped."
)

_TAG_COLS_DESCRIPTION = (
    "Extra columns passed through unchanged on the focal row, and "
    "looked up for the neighbor as neighbor_<tag_col> when the column "
    "exists on the full table."
)


_SPEED_FALLBACK = "speed"
"""The speed column read when the table lacks ``speed_col``."""

_NN_ID_FALLBACK = "nn_fishID"
"""The neighbor id column read when the table lacks ``nn_id_col``."""


def _row_lags(g: pd.DataFrame, lag_col: str | None, default_lag: int) -> np.ndarray:
    """Per-row lag in frames for one individual's rows.

    ``default_lag`` everywhere unless ``lag_col`` names a column, in which case
    each finite value >= 1 wins (rounded to whole frames, since the lag indexes
    rows). Non-finite or sub-frame entries fall back rather than raising: a lag
    derived from a per-fish median speed is undefined for a fish with no valid
    speed, and that is a reason to use the nominal delay, not to drop the fish.
    """
    if lag_col is None:
        return np.full(len(g), default_lag, dtype=np.int64)
    raw = g[lag_col].to_numpy(dtype=float)
    lags = np.rint(raw)
    usable = np.isfinite(lags) & (lags >= 1)
    return np.where(usable, lags, default_lag).astype(np.int64)


def windowed_delta(
    vals: np.ndarray, lags: np.ndarray, frame_idx: int, *, forward: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Difference across a per-row window, plus which rows have a valid one.

    ``vals`` is one individual's rows, already sorted, as ``(n, k)`` floats;
    ``lags`` is the per-row window in frames. Returns ``(delta, ok)`` where
    ``delta[i]`` is ``vals[i + lag] - vals[i]`` looking forward, or
    ``vals[i] - vals[i - lag]`` looking back.

    The gather is *positional* and then checked against the frame column, which
    is what makes a gap in the track fail: rows are contiguous in position but
    not necessarily in frame number, and a window that silently straddles a gap
    would report a displacement over the wrong elapsed time. With a uniform lag
    this reproduces ``shift(-lag)`` exactly, including its treatment of the
    ``lag`` rows at the boundary, which have no partner and are never valid.
    """
    n = len(vals)
    pos = np.arange(n)
    target = pos + lags if forward else pos - lags
    ok = (target >= 0) & (target < n)
    gathered = vals[np.where(ok, target, 0)]
    delta = gathered - vals if forward else vals - gathered
    # The frame column must advance by exactly the lag, or the window spans a gap.
    return delta, ok & (delta[:, frame_idx] == lags)


def scaled_dangle(
    dangle: np.ndarray,
    lags: np.ndarray,
    seconds: np.ndarray,
    *,
    divide_by_frames: bool,
    scale_by_rate: bool,
) -> np.ndarray:
    """A windowed heading change, per frame and per window rate as asked.

    ``divide_by_frames`` divides by the *lags* the windows span.
    ``scale_by_rate`` multiplies by each window's own frame rate, its lag over
    its *seconds*, so both together divide by the seconds a window lasted, and a
    window across dropped frames is not read as one at the table's mean rate.
    A window whose seconds are not positive has no rate and gives NaN.
    """
    out = dangle
    if divide_by_frames:
        out = out / lags
    if scale_by_rate:
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(seconds > 0.0, lags / seconds, np.nan)
        out = out * rate
    return out


@final
@register_feature
class NearestNeighborDelta:
    """Change in a focal individual's position, heading and speed, by its nearest neighbor.

    Measures how the focal changes position/heading/speed over the next
    `diff_numframes` frames relative to its nearest neighbor at the current frame.

    Expected inputs (via tracks or an Inputs() that merges tracks + nearest-neighbor feature):
      - position/heading/speed columns for the focal (`x`, `y`, `ANGLE`, `speed_col`)
      - nearest-neighbor id column (`nn_id_col`, default: 'nn_id')
      - neighbor offsets in ego frame (`nn_delta_x_ego` / `nn_delta_y_ego`); if missing, world
        offsets (`nn_delta_x` / `nn_delta_y`) are rotated using the focal heading.

    Outputs per focal row (filtered to frames with a valid future sample `diff_numframes` ahead):
      frame, id, group, sequence, nn_id, neighbor_x/y (ego), neighbor_focal (if available),
      dx, dy, dt, dangle (wrapped; optionally scaled by fps), dspeed, plus passthrough columns
      like group_size/event/Focal_fish when present. With `emit_backward`, also dx_back/dy_back
      (the same window run backwards, NaN where there is no valid past); with
      `diff_numframes_col`, also dt_frames (the per-row lag actually used).

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.nn_delta_response.NearestNeighborDelta.Params`.
    """

    category = "per-frame"
    keywords: ClassVar[tuple[str, ...]] = ("social force", "force map")
    name = "nn-delta-response"
    version = "0.4"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-blind"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    # A tracker does not measure speed. A feature such as speed-angvel derives
    # it, and the speed column comes from that feature's output.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        Column(C.id_col),
        Column(C.x_col),
        Column(C.y_col),
        Column(C.orientation_col),
        Column(C.time_col),
        AnyOf((ParamColumn("speed_col"), Column(_SPEED_FALLBACK))),
        AnyOf((ParamColumn("nn_id_col"), Column(_NN_ID_FALLBACK))),
    )
    provides: ClassVar[Provides] = Provides(
        passthrough=True,
        adds=(
            Column("nn_id"),
            Column("neighbor_x"),
            Column("neighbor_y"),
            Column("dx"),
            Column("dy"),
            Column("dt"),
            Column("dangle"),
            Column("dspeed"),
        ),
        conditional=(
            Conditional(
                Column("neighbor_focal"), when_present=ParamColumn("focal_col")
            ),
            Conditional(Column("dx_back"), when_param="emit_backward"),
            Conditional(Column("dy_back"), when_param="emit_backward"),
            Conditional(
                Column("dt_frames"),
                when_param="diff_numframes_col",
                when_present=ParamColumn("diff_numframes_col"),
            ),
            Conditional(
                ParamColumn("tag_cols", prefix="neighbor_"),
                when_present=ParamColumn("tag_cols"),
            ),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        speed_col: Annotated[
            str, Declared(_SPEED_COL_DESCRIPTION, descriptive_name="Speed column")
        ] = "SPEED"
        nn_id_col: Annotated[
            str,
            Declared(
                _NN_ID_COL_DESCRIPTION, descriptive_name="Nearest neighbor ID column"
            ),
        ] = "nn_id"
        nn_dx_ego_col: Annotated[
            str,
            Declared(
                _NN_DX_EGO_COL_DESCRIPTION,
                descriptive_name="Egocentric neighbor X column",
            ),
        ] = "nn_delta_x_ego"
        nn_dy_ego_col: Annotated[
            str,
            Declared(
                _NN_DY_EGO_COL_DESCRIPTION,
                descriptive_name="Egocentric neighbor Y column",
            ),
        ] = "nn_delta_y_ego"
        nn_dx_world_col: Annotated[
            str,
            Declared(
                _NN_DX_WORLD_COL_DESCRIPTION,
                descriptive_name="World-frame neighbor X column",
            ),
        ] = "nn_delta_x"
        nn_dy_world_col: Annotated[
            str,
            Declared(
                _NN_DY_WORLD_COL_DESCRIPTION,
                descriptive_name="World-frame neighbor Y column",
            ),
        ] = "nn_delta_y"
        focal_col: Annotated[
            str, Declared(_FOCAL_COL_DESCRIPTION, descriptive_name="Focal flag column")
        ] = "Focal_fish"
        diff_numframes: Annotated[
            int,
            Declared(
                _DIFF_NUMFRAMES_DESCRIPTION,
                unit="frames",
                descriptive_name="Response time lag",
            ),
        ] = Field(default=4, ge=1)
        diff_numframes_col: Annotated[
            str | None,
            Declared(
                _DIFF_NUMFRAMES_COL_DESCRIPTION,
                descriptive_name="Response time lag column",
            ),
        ] = None
        emit_backward: Annotated[
            bool,
            Declared(
                _EMIT_BACKWARD_DESCRIPTION,
                descriptive_name="Write backward movement change",
            ),
        ] = False
        wrap_angle: Annotated[
            bool, Declared(_WRAP_ANGLE_DESCRIPTION, descriptive_name="Wrap turn angle")
        ] = True
        divide_dangle_by_frames: Annotated[
            bool,
            Declared(
                _DIVIDE_DANGLE_BY_FRAMES_DESCRIPTION,
                descriptive_name="Divide turn by frame count",
            ),
        ] = True
        scale_dangle_by_fps: Annotated[
            bool,
            Declared(
                _SCALE_DANGLE_BY_FPS_DESCRIPTION,
                descriptive_name="Multiply turn by frame rate",
            ),
        ] = True
        tag_cols: Annotated[
            list[str],
            Declared(_TAG_COLS_DESCRIPTION, descriptive_name="Extra columns to copy"),
        ] = Field(default_factory=list)

    def __init__(
        self,
        inputs: NearestNeighborDelta.Inputs = Inputs(("tracks",)),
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
        if df.empty:
            return pd.DataFrame()

        p = self.params

        # The params' columns where the table has them, else the fallbacks the
        # declaration accepts in their place.
        speed_col = p.speed_col if p.speed_col in df.columns else _SPEED_FALLBACK
        nn_id_col = p.nn_id_col if p.nn_id_col in df.columns else _NN_ID_FALLBACK

        ensure_columns(df, [C.time_col])
        order_col = resolve_order_col(df)
        df = df.sort_values([order_col, C.id_col]).reset_index(drop=True)

        diff_n = p.diff_numframes

        # Optional neighbor focal lookup (frame + id -> focal flag)
        focal_lookup = None
        if p.focal_col in df.columns:
            focal_lookup = df[[C.frame_col, C.id_col, p.focal_col]].rename(
                columns={C.id_col: "_nid", p.focal_col: "neighbor_focal"}
            )

        lag_col = (
            p.diff_numframes_col
            if p.diff_numframes_col and p.diff_numframes_col in df.columns
            else None
        )
        delta_cols = [
            C.x_col,
            C.y_col,
            C.orientation_col,
            speed_col,
            C.frame_col,
            C.time_col,
        ]
        i_x, i_y, i_ang, i_spd, i_frm, i_sec = range(6)

        outputs: list[pd.DataFrame] = []
        for focal_id, g in iter_individuals(df, order_col):
            vals = g[delta_cols].to_numpy(dtype=float)
            lags = _row_lags(g, lag_col, diff_n)

            fwd, ok_fwd = windowed_delta(vals, lags, i_frm, forward=True)
            valid_mask = pd.Series(ok_fwd, index=g.index)
            if not ok_fwd.any():
                continue

            rows = g.loc[valid_mask].copy()
            sel_lags = lags[ok_fwd]
            rows["dx"] = fwd[ok_fwd, i_x]
            rows["dy"] = fwd[ok_fwd, i_y]
            rows["dt"] = fwd[ok_fwd, i_frm]
            dangle = fwd[ok_fwd, i_ang]
            if p.wrap_angle:
                dangle = wrap_angle(dangle)
            rows["dangle"] = scaled_dangle(
                dangle,
                sel_lags,
                fwd[ok_fwd, i_sec],
                divide_by_frames=p.divide_dangle_by_frames,
                scale_by_rate=p.scale_dangle_by_fps,
            )
            rows["dspeed"] = fwd[ok_fwd, i_spd]
            if lag_col is not None:
                rows["dt_frames"] = sel_lags

            # Backward window: the same gather run the other way. Model B's target
            # is |r(t+tau) - r(t)| - |r(t) - r(t-tau)|, so it needs both arms; rows
            # with no valid past (the first tau of a track, or across a frame gap)
            # get NaN so they drop out of Model B alone, not out of Model A too.
            if p.emit_backward:
                back, ok_back = windowed_delta(vals, lags, i_frm, forward=False)
                back = np.where(ok_back[:, None], back, np.nan)
                rows["dx_back"] = back[ok_fwd, i_x]
                rows["dy_back"] = back[ok_fwd, i_y]

            # Neighbor position in ego frame: prefer existing ego offsets, else rotate world offsets
            if p.nn_dx_ego_col in g.columns and p.nn_dy_ego_col in g.columns:
                rows["neighbor_x"] = g.loc[valid_mask, p.nn_dx_ego_col].to_numpy()
                rows["neighbor_y"] = g.loc[valid_mask, p.nn_dy_ego_col].to_numpy()
            elif p.nn_dx_world_col in g.columns and p.nn_dy_world_col in g.columns:
                dx_world = g.loc[valid_mask, p.nn_dx_world_col].to_numpy()
                dy_world = g.loc[valid_mask, p.nn_dy_world_col].to_numpy()
                heading = g.loc[valid_mask, C.orientation_col].to_numpy()
                nx, ny = ego_rotate(dx_world, dy_world, heading)
                rows["neighbor_x"] = nx
                rows["neighbor_y"] = ny
            else:
                rows["neighbor_x"] = np.nan
                rows["neighbor_y"] = np.nan

            # Neighbor focal flag (if available)
            if focal_lookup is not None:
                neighbor_meta = rows[[C.frame_col, nn_id_col]].rename(
                    columns={nn_id_col: "_nid"}
                )
                rows["neighbor_focal"] = neighbor_meta.merge(
                    focal_lookup, on=[C.frame_col, "_nid"], how="left"
                )["neighbor_focal"].to_numpy()

            rows["nn_id"] = g.loc[valid_mask, nn_id_col].to_numpy()
            rows[C.id_col] = focal_id
            if C.group_col in g.columns:
                rows[C.group_col] = g.loc[valid_mask, C.group_col].to_numpy()
            if C.seq_col in g.columns:
                rows[C.seq_col] = g.loc[valid_mask, C.seq_col].to_numpy()
            if C.time_col in g.columns:
                rows[C.time_col] = g.loc[valid_mask, C.time_col].to_numpy()
            for passthrough in ("group_size", "event", p.focal_col):
                if passthrough in g.columns and passthrough not in rows.columns:
                    rows[passthrough] = g.loc[valid_mask, passthrough].to_numpy()

            # Tag columns: passthrough + neighbor lookup
            for tag_col in p.tag_cols:
                if tag_col in g.columns and tag_col not in rows.columns:
                    rows[tag_col] = g.loc[valid_mask, tag_col].to_numpy()
                if tag_col in df.columns:
                    tag_lookup = df[[C.frame_col, C.id_col, tag_col]].rename(
                        columns={C.id_col: "_nid", tag_col: f"neighbor_{tag_col}"}
                    )
                    neighbor_meta = rows[[C.frame_col, nn_id_col]].rename(
                        columns={nn_id_col: "_nid"}
                    )
                    rows[f"neighbor_{tag_col}"] = neighbor_meta.merge(
                        tag_lookup, on=[C.frame_col, "_nid"], how="left"
                    )[f"neighbor_{tag_col}"].to_numpy()

            outputs.append(rows)

        if not outputs:
            return pd.DataFrame()

        out_df = pd.concat(outputs, ignore_index=True)
        col_order = [
            c
            for c in (
                C.frame_col,
                C.time_col,
                C.group_col,
                C.seq_col,
                C.id_col,
                "nn_id",
            )
            if c in out_df.columns
        ]
        col_order += [
            c
            for c in ("neighbor_x", "neighbor_y", "neighbor_focal")
            if c in out_df.columns
        ]
        col_order += [
            c
            for c in (
                "dx",
                "dy",
                "dt",
                "dangle",
                "dspeed",
                "dx_back",
                "dy_back",
                "dt_frames",
            )
            if c in out_df.columns
        ]
        for c in ("group_size", "event", p.focal_col):
            if c in out_df.columns and c not in col_order:
                col_order.append(c)
        for tag_col in p.tag_cols:
            for c in (tag_col, f"neighbor_{tag_col}"):
                if c in out_df.columns and c not in col_order:
                    col_order.append(c)
        col_order += [c for c in out_df.columns if c not in col_order]
        return out_df[col_order]
