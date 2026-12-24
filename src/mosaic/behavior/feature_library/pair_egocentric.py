"""
PairEgocentricFeatures feature.

Extracted from features.py as part of feature_library modularization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.individuals import id_arenas, individual_pairs
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    Column,
    Conditional,
    Keypoints,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    POSE_CONFIG_DESCRIPTION,
    PoseConfig,
    TrackInputs,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params

from ._sampling_descriptions import SAMPLING_WITH_SMOOTHING_DESCRIPTION
from .helpers import (
    clean_tracks_grouped,
    ensure_columns,
    TRACKED_A,
    TRACKED_B,
    gradient_along,
    join_pair_tracks,
    pair_sample_times,
    report_pair_frames,
    smooth_1d,
    track_frames,
    unwrap_diff,
)
from .registry import register_feature
from .types import (
    INTERPOLATION_CONFIG_DESCRIPTION,
    KEEP_UNTRACKED_FIELD,
    InterpolationConfig,
    SamplingConfig,
)

_NECK_IDX_DESCRIPTION = (
    "The keypoint index of the neck, the number in its column name. Paired "
    "with tail_base_idx to compute heading. The direction runs from the "
    "tail-base to the neck, the direction the animal faces. It must "
    "name a selected keypoint, one listed in pose.pose_indices when that "
    "is set and one from 0 to pose.pose_n - 1 otherwise."
)

_TAIL_BASE_IDX_DESCRIPTION = (
    "The keypoint index of the tail base, the number in its column name. "
    "Paired with neck_idx to compute heading. The direction runs from the "
    "tail-base to the neck, the direction the animal faces. It must "
    "name a selected keypoint, one listed in pose.pose_indices when that "
    "is set and one from 0 to pose.pose_n - 1 otherwise."
)

_CENTER_MODE_DESCRIPTION = (
    "How the animal's center point is computed from its pose keypoints. "
    "mean averages every selected keypoint. An integer centers the animal "
    "on one keypoint, read as neck_idx is: it must name a selected keypoint, "
    "one listed in pose.pose_indices when that is set and one from 0 to "
    "pose.pose_n - 1 otherwise."
)

EGOCENTRIC_PAIR_COLUMNS: Final[tuple[str, ...]] = (
    "A_speed",
    "A_v_para",
    "A_v_perp",
    "A_ang_speed",
    "A_heading_cos",
    "A_heading_sin",
    "AB_dist",
    "AB_dx_egoA",
    "AB_dy_egoA",
    "rel_heading_cos",
    "rel_heading_sin",
    "B_speed",
    "B_v_para",
    "B_v_perp",
    "B_ang_speed",
)
"""The measurements of one pair row, in output order.

``pair-position`` writes the same columns from a centroid and a heading, and a
step reading the output of one reads the output of the other.
"""

TRACKED_PAIR_COLUMNS: Final[tuple[str, str]] = ("A_tracked", "B_tracked")
"""Whether the focal animal and the other animal are tracked in the frame.

Written while ``interpolation.keep_untracked_frames`` is set, 1 where the animal
is tracked and 0 where the frame holds its interpolated values. ``A_`` names the
focal on both perspective rows, as it does in :data:`EGOCENTRIC_PAIR_COLUMNS`.
"""


def add_tracked_flags(
    a_to_b: pd.DataFrame, b_to_a: pd.DataFrame, joined: pd.DataFrame
) -> None:
    """Add the tracked columns to the rows of a pair's two perspectives, in place.

    Args:
        a_to_b: The rows of the perspective whose focal is the first animal.
        b_to_a: The rows of the other, whose focal is the second animal.
        joined: The pair's rows from :func:`join_pair_tracks` with
            ``keep_untracked`` set, in the order of both perspectives' rows.
    """
    focal, other = TRACKED_PAIR_COLUMNS
    a_to_b[focal] = joined[TRACKED_A].to_numpy()
    a_to_b[other] = joined[TRACKED_B].to_numpy()
    b_to_a[focal] = joined[TRACKED_B].to_numpy()
    b_to_a[other] = joined[TRACKED_A].to_numpy()


PAIR_EGOCENTRIC_PROVIDES: Final = Provides(
    adds=(
        Column(C.frame_col),
        Column(C.time_col),
        Column("perspective"),
        Column("id1"),
        Column("id2"),
        Column(C.seq_col),
        *(Column(name) for name in EGOCENTRIC_PAIR_COLUMNS),
    ),
    conditional=(
        *kept(C.group_col),
        *(
            Conditional(Column(name), when_param=KEEP_UNTRACKED_FIELD)
            for name in TRACKED_PAIR_COLUMNS
        ),
    ),
    # One distance in both perspectives, and cos(-dth) = cos(dth). The rest swap
    # roles or flip sign.
    symmetric=(Column("AB_dist"), Column("rel_heading_cos")),
)
"""The output of ``pair-egocentric`` and ``pair-position``.

Each renames the order column to ``frame``, whether its values are frames or times.
Each reads ``sequence`` and copies it, and writes ``time``, the seconds of each row,
which a velocity divides by and a later step reads its frame rate from. Each writes
the tracked columns of the focal and the other animal while it keeps the frames
where one is untracked.
"""


@final
@register_feature
class PairEgocentricFeatures:
    """Egocentric and kinematic features of every pair, from pose keypoints.

    Produces a row-wise DataFrame with columns:
      - frame: the order column's values, frames or else times
      - time: the seconds of the row, which a velocity divides by
      - perspective: 0 for A->B, 1 for B->A
      - id1, id2: pair identifiers
      - feature columns (e.g., A_speed, AB_dx_egoA, ...)
      - A_tracked, B_tracked: 1 where the focal and the partner are tracked, with
        ``interpolation.keep_untracked_frames`` set
      - sequence, and group when the input has it

    This feature is *stateless* (no fitting). It computes features for all C(n,2)
    pairs per sequence, cleans/interpolates pose per animal, joins by the
    chosen order column, and computes A->B and B->A features for each pair. The
    join is inner, so a frame where either animal has no row after cleaning gets
    none, unless ``interpolation.keep_untracked_frames`` keeps it while one animal
    is tracked.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.pair_egocentric.PairEgocentricFeatures.Params`.
    """

    category = "per-frame"
    name = "pair-egocentric"
    # 0.2: an integer center_mode centers each animal on that keypoint.
    # 0.3: velocities divide by the seconds between rows, and ``time`` is written.
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "pair"
    follows_ids: bool = True
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.seq_col),
        Column(C.time_col),
        Keypoints(),
    )
    provides: ClassVar[Provides] = PAIR_EGOCENTRIC_PROVIDES

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "pose",
            "neck_idx",
            "tail_base_idx",
        )

        interpolation: Annotated[
            InterpolationConfig,
            Declared(
                INTERPOLATION_CONFIG_DESCRIPTION,
                descriptive_name="Gap interpolation settings",
            ),
        ] = Field(default_factory=InterpolationConfig)
        sampling: Annotated[
            SamplingConfig,
            Declared(
                SAMPLING_WITH_SMOOTHING_DESCRIPTION,
                descriptive_name="Smoothing settings",
            ),
        ] = Field(default_factory=SamplingConfig)
        pose: Annotated[
            PoseConfig,
            Declared(POSE_CONFIG_DESCRIPTION, descriptive_name="Keypoint settings"),
        ] = Field(default_factory=PoseConfig)
        neck_idx: Annotated[
            int,
            Declared(
                _NECK_IDX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Neck keypoint index",
            ),
        ] = 3
        tail_base_idx: Annotated[
            int,
            Declared(
                _TAIL_BASE_IDX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Tail base keypoint index",
            ),
        ] = 6
        center_mode: Annotated[
            Literal["mean"] | Annotated[int, Field(ge=0)],
            Declared(
                _CENTER_MODE_DESCRIPTION,
                keypoint="index",
                descriptive_name="Center point method",
            ),
        ] = "mean"

    def __init__(
        self,
        inputs: PairEgocentricFeatures.Inputs = Inputs(("tracks",)),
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
        p = self.params
        [neck] = p.pose.resolve_keypoints(
            [p.neck_idx], who="[pair-egocentric] neck_idx"
        )
        [tail] = p.pose.resolve_keypoints(
            [p.tail_base_idx], who="[pair-egocentric] tail_base_idx"
        )
        center: int | None = None
        if isinstance(p.center_mode, int):
            [center] = p.pose.resolve_keypoints(
                [p.center_mode], who="[pair-egocentric] center_mode"
            )
        x_cols, y_cols = p.pose.table_keypoint_columns(
            df.columns, who="[pair-egocentric] pose.pose_indices"
        )
        pose_cols = x_cols + y_cols
        order_col = resolve_order_col(df)

        required = [C.id_col, C.seq_col] + pose_cols
        ensure_columns(df, [*required, C.time_col])

        df_small = df[list(dict.fromkeys([order_col, C.time_col, *required]))]

        group_cols = [C.seq_col, C.id_col]

        keep = p.interpolation.keep_untracked_frames
        spans = track_frames(df_small, order_col)
        df_small = clean_tracks_grouped(
            df_small, group_cols, pose_cols, order_col, p.interpolation
        )

        # Build dyads (all C(n,2) pairs per sequence)
        pairs: list[tuple[str, int, int]] = []
        for seq, gseq in df_small.groupby(C.seq_col):
            ids: list[int] = sorted(gseq[C.id_col].unique())
            if len(ids) >= 2:
                for id_a, id_b in individual_pairs(ids, id_arenas(df)):
                    pairs.append((str(seq), int(id_a), int(id_b)))

        if not pairs:
            raise ValueError(
                "[pair-egocentric] No sequence with at least two IDs found."
            )

        out_frames: list[pd.DataFrame] = []
        written: dict[tuple[str, int, int], npt.NDArray[np.generic]] = {}
        for seq_key, id_a, id_b in pairs:
            gseq = df_small[df_small[C.seq_col] == seq_key]
            # The frame's time is one animal's, so only one side carries it.
            carried = [C.time_col] if order_col != C.time_col else []
            columns = [order_col, *carried, *pose_cols]
            df_a = gseq[gseq[C.id_col] == id_a][columns]
            df_b = gseq[gseq[C.id_col] == id_b][columns]
            if df_a.empty or df_b.empty:
                continue

            df_a = df_a.sort_values(order_col).rename(columns={order_col: C.frame_col})
            df_b = df_b.sort_values(order_col).rename(columns={order_col: C.frame_col})
            j = join_pair_tracks(
                df_a,
                df_b,
                on=C.frame_col,
                keep_untracked=keep,
                carried=carried,
            )
            written[(seq_key, id_a, id_b)] = j[C.frame_col].to_numpy()
            if j.empty:
                continue

            times = pair_sample_times(j, order_col)
            frames, AtoB, BtoA, names = self._build_ego_block_for_joined(
                j, times, x_cols, y_cols, neck, tail, center
            )

            # produce row-wise DataFrames
            dfA = pd.DataFrame(AtoB.T, columns=names)
            dfA[C.frame_col] = frames
            dfA[C.time_col] = times
            dfA["perspective"] = 0
            dfA["id1"] = id_a
            dfA["id2"] = id_b

            dfB = pd.DataFrame(BtoA.T, columns=names)
            dfB[C.frame_col] = frames
            dfB[C.time_col] = times
            dfB["perspective"] = 1
            dfB["id1"] = id_b
            dfB["id2"] = id_a
            if keep:
                add_tracked_flags(dfA, dfB, j)

            # optional pass-through for convenience (constant per call)
            for col in (C.seq_col, C.group_col):
                if col in df.columns:
                    dfA[col] = df[col].iloc[0]
                    dfB[col] = df[col].iloc[0]

            out_frames.extend([dfA, dfB])

        report_pair_frames(self.name, df, spans, written, keep_untracked=keep)
        if not out_frames:
            return pd.DataFrame(columns=["perspective", C.frame_col, "id1", "id2"])

        out = pd.concat(out_frames, ignore_index=True)
        out = out.sort_values([C.frame_col, "id1", "id2"]).reset_index(drop=True)
        return out

    # --- Internals ---
    def _safe_unit(
        self, vx: np.ndarray, vy: np.ndarray, eps: float = 1e-8
    ) -> tuple[np.ndarray, np.ndarray]:
        n = np.sqrt(vx * vx + vy * vy) + eps
        return vx / n, vy / n

    def _angle(self, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
        return np.arctan2(vy, vx)

    def _center_from_points(
        self, xs: np.ndarray, ys: np.ndarray, center: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The keypoint at position *center*, or the mean of all when ``None``."""
        if center is not None:
            return xs[:, center], ys[:, center]
        return xs.mean(axis=1), ys.mean(axis=1)

    def _build_ego_block_for_joined(
        self,
        j: pd.DataFrame,
        times: np.ndarray,
        x_cols: list[str],
        y_cols: list[str],
        neck: int,
        tail: int,
        center: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Measure one pair from its joined rows.

        *neck*, *tail* and *center* are positions in *x_cols* and *y_cols*, as
        :meth:`PoseConfig.resolve_keypoints` returns them. A ``None`` *center*
        centers each animal on the mean of its keypoints.
        """
        n_pts = len(x_cols)
        win = self.params.sampling.smooth_win

        xa = j[[f"{column}_A" for column in x_cols]].to_numpy()
        ya = j[[f"{column}_A" for column in y_cols]].to_numpy()
        xb = j[[f"{column}_B" for column in x_cols]].to_numpy()
        yb = j[[f"{column}_B" for column in y_cols]].to_numpy()
        frames = j[C.frame_col].to_numpy()

        # optional smoothing
        if win and win > 1:
            xa = np.vstack([smooth_1d(xa[:, k], win) for k in range(n_pts)]).T
            ya = np.vstack([smooth_1d(ya[:, k], win) for k in range(n_pts)]).T
            xb = np.vstack([smooth_1d(xb[:, k], win) for k in range(n_pts)]).T
            yb = np.vstack([smooth_1d(yb[:, k], win) for k in range(n_pts)]).T

        # centers
        cxA, cyA = self._center_from_points(xa, ya, center)
        cxB, cyB = self._center_from_points(xb, yb, center)

        # headings (neck - tail) and units
        hxA, hyA = xa[:, neck] - xa[:, tail], ya[:, neck] - ya[:, tail]
        hxB, hyB = xb[:, neck] - xb[:, tail], yb[:, neck] - yb[:, tail]
        uhxA, uhyA = self._safe_unit(hxA, hyA)
        uhxB, uhyB = self._safe_unit(hxB, hyB)
        # left-hand orthogonal
        uoxA, uoyA = -uhyA, uhxA
        uoxB, uoyB = -uhyB, uhxB

        # velocities of centers (per second)
        vAx = gradient_along(cxA, times)
        vAy = gradient_along(cyA, times)
        vBx = gradient_along(cxB, times)
        vBy = gradient_along(cyB, times)
        speedA = np.sqrt(vAx * vAx + vAy * vAy)
        speedB = np.sqrt(vBx * vBx + vBy * vBy)

        # heading angles + angular speed
        thA = self._angle(uhxA, uhyA)
        thB = self._angle(uhxB, uhyB)
        angspeedA = unwrap_diff(thA, times)
        angspeedB = unwrap_diff(thB, times)

        # ego projections of velocity
        vA_para = vAx * uhxA + vAy * uhyA
        vA_perp = vAx * uoxA + vAy * uoyA
        vB_para = vBx * uhxB + vBy * uhyB
        vB_perp = vBx * uoxB + vBy * uoyB

        # displacement A->B in world + A-centric ego coords of B
        dx = cxB - cxA
        dy = cyB - cyA
        distAB = np.sqrt(dx * dx + dy * dy)

        dxA = dx * uhxA + dy * uhyA
        dyA = dx * uoxA + dy * uoyA

        # B-centric ego coords of A
        dxB = (-dx) * uhxB + (-dy) * uhyB
        dyB = (-dx) * uoxB + (-dy) * uoyB

        # relative heading B wrt A
        dth = np.unwrap(thB) - np.unwrap(thA)
        rel_cos = np.cos(dth)
        rel_sin = np.sin(dth)

        names: list[str] = list(EGOCENTRIC_PAIR_COLUMNS)

        AtoB = np.vstack(
            [
                speedA,
                vA_para,
                vA_perp,
                angspeedA,
                np.cos(thA),
                np.sin(thA),
                distAB,
                dxA,
                dyA,
                rel_cos,
                rel_sin,
                speedB,
                vB_para,
                vB_perp,
                angspeedB,
            ]
        ).astype(np.float32)

        # For B->A, swap roles but keep same semantic ordering (B is 'self')
        BtoA = np.vstack(
            [
                speedB,
                vB_para,
                vB_perp,
                angspeedB,
                np.cos(thB),
                np.sin(thB),
                distAB,
                dxB,
                dyB,
                np.cos(-dth),
                np.sin(-dth),
                speedA,
                vA_para,
                vA_perp,
                angspeedA,
            ]
        ).astype(np.float32)

        return frames, AtoB, BtoA, names
