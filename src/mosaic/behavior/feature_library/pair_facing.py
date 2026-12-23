"""
PairFacing -- per-frame directional facing metric for all ordered pairs.

Ported from ``Dish.compute_social_facing`` in BeesInADish
(Apis/BeesInADish/object_trex.py), developed with Valerie Kuklovsky,
University of Konstanz, and used with her permission. See NOTICE.

For every ordered (focal, target) pair of individuals in a sequence,
computes:

  - body_angle_deg:  focal's body-axis angle (head -> abdomen by default), deg
  - bearing_deg:     direction from focal head to target head, deg
  - angle_diff_deg:  |wrap180(bearing - body_angle)|, deg
  - distance:        head-to-head euclidean distance (cm if cm_per_pixel set,
                     else px)
  - is_facing:       (angle_diff_deg < angle_thresh_deg) AND
                     (distance < dist_thresh)

Unlike PairInteractionFilter (which checks *mutual* mouth-to-mouth orientation
for trophallaxis detection), PairFacing is **directional** -- one row per
ordered (focal, target) pair per frame. It is the building block for the
AttentionTarget feature.

Body-axis convention
--------------------
See ``PairFacing.Params.body_axis_from`` for the convention and its known
values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd

from mosaic.core.individuals import id_arenas, individual_pairs
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    ORDER_COLUMN,
    Column,
    Provides,
    Requirement,
    Template,
    kept,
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
from mosaic.core.pose_columns import resolve_keypoint_pairs

from .helpers import ensure_columns, with_frame_times
from .registry import register_feature


def _wrap180_deg(angle: np.ndarray) -> np.ndarray:
    """Wrap angles in degrees to [-180, 180]. Mirrors BeesInADish's wrap180."""
    return (angle + 180.0) % 360.0 - 180.0


_ANGLE_THRESH_DEG_DESCRIPTION = (
    "The maximum angle_diff_deg for is_facing to be true. angle_diff_deg is the "
    "angle between the focal's body axis, directed as body_axis_from sets, and "
    "the line from the focal's head to the target's head."
)

_DIST_THRESH_DESCRIPTION = (
    "The maximum distance for is_facing to be true, in the unit distance "
    "is reported in: centimeters when cm_per_pixel is set, pixels "
    "otherwise."
)

_CM_PER_PIXEL_DESCRIPTION = (
    "The scale factor applied to the head-to-head distance. Unset, "
    "distance and dist_thresh are read directly from the tracks with no "
    "scaling applied."
)

_POSE_HEAD_INDEX_DESCRIPTION = (
    "The pose keypoint index for the head, the number in the keypoint's "
    "column name: 3 is poseX3 and poseY3, and a table without that pair "
    "refuses. The default of 3 assumes the TRex bee layout described in the "
    "class docstring."
)

_POSE_ABDOMEN_INDEX_DESCRIPTION = (
    "The pose keypoint index for the abdomen tip, the number in the "
    "keypoint's column name: 5 is poseX5 and poseY5, and a table without "
    "that pair refuses. The default of 5 assumes the TRex bee layout "
    "described in the class docstring."
)

_BODY_AXIS_FROM_DESCRIPTION = (
    "The direction convention for the body axis. Known values are "
    "head_to_abdomen and abdomen_to_head. head_to_abdomen reproduces the "
    "original BeesInADish computation, under which is_facing triggers "
    "when the abdomen points toward the target. abdomen_to_head flips the "
    "sign so is_facing triggers when the head points toward the target."
)

_X_PREFIX_DESCRIPTION = "The column name prefix for pose X coordinates."

_Y_PREFIX_DESCRIPTION = "The column name prefix for pose Y coordinates."


@final
@register_feature
class PairFacing:
    """
    Per-frame directional facing metric for all ordered pairs of individuals.

    Output columns (one row per ordered pair per frame, keyed by
    ``(frame, id1, id2)``):
      - frame
      - id1 (the focal), id2 (the target), perspective
      - body_angle_deg
      - bearing_deg
      - angle_diff_deg
      - distance        (cm if cm_per_pixel set, else px)
      - is_facing       (bool)

    Assumes the TRex bee keypoint layout: 0=L-antenna, 1=R-antenna,
    2=proboscis, 3=head, 4=thorax, 5=abdomen tip. pose_head_index and
    pose_abdomen_index default to 3 and 5 under that layout.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.pair_facing.PairFacing.Params`.
    """

    category = "per-frame"
    name = "pair-facing"
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    temporal_reach = 0  # compares two animals within a frame
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "pair"
    follows_ids: bool = False
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        ORDER_COLUMN,
        Template("{x_prefix}{pose_head_index}"),
        Template("{y_prefix}{pose_head_index}"),
        Template("{x_prefix}{pose_abdomen_index}"),
        Template("{y_prefix}{pose_abdomen_index}"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.frame_col),
            Column("id1"),
            Column("id2"),
            Column("perspective"),
            Column("body_angle_deg"),
            Column("bearing_deg"),
            Column("angle_diff_deg"),
            Column("distance"),
            Column("is_facing"),
        ),
        conditional=kept(C.time_col, C.group_col, C.seq_col),
        # The head-to-head distance. The angles and is_facing are the focal's.
        symmetric=(Column("distance"),),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        angle_thresh_deg: Annotated[
            float,
            Declared(
                _ANGLE_THRESH_DEG_DESCRIPTION,
                unit="deg",
                descriptive_name="Maximum facing angle",
            ),
        ] = 45.0
        dist_thresh: Annotated[
            float,
            Declared(
                _DIST_THRESH_DESCRIPTION, descriptive_name="Maximum facing distance"
            ),
        ] = 3.0
        cm_per_pixel: Annotated[
            float | None,
            Declared(
                _CM_PER_PIXEL_DESCRIPTION,
                unit="cm/px",
                descriptive_name="Spatial scale",
            ),
        ] = None
        pose_head_index: Annotated[
            int,
            Declared(
                _POSE_HEAD_INDEX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Head keypoint index",
            ),
        ] = 3
        pose_abdomen_index: Annotated[
            int,
            Declared(
                _POSE_ABDOMEN_INDEX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Abdomen keypoint index",
            ),
        ] = 5
        body_axis_from: Annotated[
            str,
            Declared(
                _BODY_AXIS_FROM_DESCRIPTION,
                examples=["head_to_abdomen", "abdomen_to_head"],
                descriptive_name="Direction of body axis",
            ),
        ] = "head_to_abdomen"
        x_prefix: Annotated[
            str, Declared(_X_PREFIX_DESCRIPTION, descriptive_name="Prefix of X columns")
        ] = "poseX"
        y_prefix: Annotated[
            str, Declared(_Y_PREFIX_DESCRIPTION, descriptive_name="Prefix of Y columns")
        ] = "poseY"

    def __init__(
        self,
        inputs: PairFacing.Inputs = Inputs(("tracks",)),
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
            return self._empty_output()

        p = self.params
        if p.body_axis_from not in {"head_to_abdomen", "abdomen_to_head"}:
            raise ValueError(
                f"body_axis_from must be 'head_to_abdomen' or "
                f"'abdomen_to_head', got {p.body_axis_from!r}"
            )

        order_col = resolve_order_col(df)
        ensure_columns(df, [C.id_col])
        [(head_x, head_y)] = resolve_keypoint_pairs(
            [p.pose_head_index],
            df.columns,
            who=f"{self.name} pose_head_index",
            x_prefix=p.x_prefix,
            y_prefix=p.y_prefix,
        )
        [(abd_x, abd_y)] = resolve_keypoint_pairs(
            [p.pose_abdomen_index],
            df.columns,
            who=f"{self.name} pose_abdomen_index",
            x_prefix=p.x_prefix,
            y_prefix=p.y_prefix,
        )

        all_rows: list[pd.DataFrame] = []

        iter_groups = df.groupby(C.seq_col) if C.seq_col in df.columns else [(None, df)]

        for _, gseq in iter_groups:
            ids = sorted(gseq[C.id_col].unique())
            if len(ids) < 2:
                continue

            per_id: dict[object, pd.DataFrame] = {}
            for animal_id in ids:
                sub = (
                    gseq[gseq[C.id_col] == animal_id][
                        [order_col, head_x, head_y, abd_x, abd_y]
                    ]
                    .sort_values(order_col)
                    .rename(columns={order_col: C.frame_col})
                )
                per_id[animal_id] = sub

            for focal_id, target_id in individual_pairs(
                ids, id_arenas(df), ordered=True
            ):
                pair_df = self._compute_directed_pair(
                    per_id[focal_id],
                    per_id[target_id],
                    head_x,
                    head_y,
                    abd_x,
                    abd_y,
                )
                if pair_df is None or pair_df.empty:
                    continue
                pair_df["id1"] = focal_id
                pair_df["id2"] = target_id
                # The focal-first ordering is perspective 0; its mirror is 1.
                pair_df["perspective"] = 0 if focal_id < target_id else 1
                all_rows.append(pair_df)

        if not all_rows:
            return self._empty_output()

        out = pd.concat(all_rows, ignore_index=True)

        for col in (C.group_col, C.seq_col):
            if col in df.columns:
                out[col] = df[col].iloc[0]
        out = with_frame_times(out, df, order_col)

        cols = [
            C.frame_col,
            "id1",
            "id2",
            "perspective",
            "body_angle_deg",
            "bearing_deg",
            "angle_diff_deg",
            "distance",
            "is_facing",
        ]
        extra = [c for c in out.columns if c not in cols]
        return out[cols + extra]

    def _compute_directed_pair(
        self,
        df_f: pd.DataFrame,
        df_t: pd.DataFrame,
        head_x: str,
        head_y: str,
        abd_x: str,
        abd_y: str,
    ) -> pd.DataFrame | None:
        merged = df_f.merge(
            df_t[[C.frame_col, head_x, head_y]],
            on=C.frame_col,
            suffixes=("_f", "_t"),
        )
        if merged.empty:
            return None

        p = self.params

        fx = merged[f"{head_x}_f"].to_numpy(dtype=float)
        fy = merged[f"{head_y}_f"].to_numpy(dtype=float)
        ax = merged[abd_x].to_numpy(dtype=float)
        ay = merged[abd_y].to_numpy(dtype=float)
        tx = merged[f"{head_x}_t"].to_numpy(dtype=float)
        ty = merged[f"{head_y}_t"].to_numpy(dtype=float)

        if p.body_axis_from == "head_to_abdomen":
            body_angle = np.degrees(np.arctan2(ay - fy, ax - fx))
        else:
            body_angle = np.degrees(np.arctan2(fy - ay, fx - ax))

        bearing = np.degrees(np.arctan2(ty - fy, tx - fx))
        angle_diff = np.abs(_wrap180_deg(bearing - body_angle))

        distance_px = np.hypot(tx - fx, ty - fy)
        if p.cm_per_pixel is not None:
            distance = distance_px * float(p.cm_per_pixel)
        else:
            distance = distance_px

        valid = np.isfinite(angle_diff) & np.isfinite(distance)
        is_facing = (
            (angle_diff < p.angle_thresh_deg) & (distance < p.dist_thresh) & valid
        )

        return pd.DataFrame(
            {
                C.frame_col: merged[C.frame_col].to_numpy(),
                "body_angle_deg": body_angle,
                "bearing_deg": bearing,
                "angle_diff_deg": angle_diff,
                "distance": distance,
                "is_facing": is_facing,
            }
        )

    def _empty_output(self) -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                C.frame_col,
                "id1",
                "id2",
                "perspective",
                "body_angle_deg",
                "bearing_deg",
                "angle_diff_deg",
                "distance",
                "is_facing",
            ]
        )
