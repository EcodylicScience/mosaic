"""
PairPositionFeatures - egocentric dyadic features using only (x, y, angle).

Drop-in replacement for PairEgocentricFeatures when pose keypoints are not
available. Uses the ANGLE column directly for heading instead of computing
from neck->tail vector.

Output columns match PairEgocentricFeatures exactly, enabling use with
downstream features like PairWavelet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.individuals import id_arenas, individual_pairs
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    Column,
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

from ._sampling_descriptions import SAMPLING_WITH_SMOOTHING_DESCRIPTION
from .helpers import (
    clean_tracks_grouped,
    ensure_columns,
    gradient_along,
    join_pair_tracks,
    pair_sample_times,
    report_pair_frames,
    smooth_1d,
    track_frames,
    unwrap_diff,
)
from .pair_egocentric import (
    EGOCENTRIC_PAIR_COLUMNS,
    PAIR_EGOCENTRIC_PROVIDES,
    add_tracked_flags,
)
from .registry import register_feature
from .types import InterpolationConfig, SamplingConfig

_INTERPOLATION_DESCRIPTION = "Interpolation settings for missing position data."


@final
@register_feature
class PairPositionFeatures:
    """Egocentric and kinematic features of every pair, from position and heading.

    Unlike PairEgocentricFeatures which requires full pose keypoints, this feature
    works with minimal input: just (x, y, angle) per animal.

    For N animals per sequence, computes features for all N*(N-1)/2 unique pairs,
    each with two perspectives (A->B and B->A).

    Output columns (per row):
      - frame: frame number
      - time: the seconds of the row, which a velocity divides by
      - perspective: 0 for A->B, 1 for B->A
      - id1, id2: IDs of the two animals in this pair
      - A_speed, A_v_para, A_v_perp, A_ang_speed: focal kinematics
      - A_heading_cos, A_heading_sin: focal heading
      - AB_dist: inter-animal distance
      - AB_dx_egoA, AB_dy_egoA: partner position in focal's egocentric frame
      - rel_heading_cos, rel_heading_sin: relative heading
      - B_speed, B_v_para, B_v_perp, B_ang_speed: partner kinematics
      - A_tracked, B_tracked: 1 where the focal and the partner are tracked, with
        ``interpolation.keep_untracked_frames`` set
      - sequence, and group when the input has it

    A frame where either animal has no row after cleaning gets none, unless
    ``interpolation.keep_untracked_frames`` keeps it while one animal is tracked.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.pair_position.PairPositionFeatures.Params`.
    """

    category = "per-frame"
    name = "pair-position"
    version = "0.2"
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
        Column(C.x_col),
        Column(C.y_col),
        Column(C.orientation_col),
        Column(C.time_col),
    )
    provides: ClassVar[Provides] = PAIR_EGOCENTRIC_PROVIDES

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
        sampling: Annotated[
            SamplingConfig,
            Declared(
                SAMPLING_WITH_SMOOTHING_DESCRIPTION,
                descriptive_name="Smoothing settings",
            ),
        ] = Field(default_factory=SamplingConfig)

    def __init__(
        self,
        inputs: PairPositionFeatures.Inputs = Inputs(("tracks",)),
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
        order_col = resolve_order_col(df)

        required = [C.id_col, C.seq_col, C.x_col, C.y_col, C.orientation_col]
        ensure_columns(df, [*required, C.time_col])

        df_small = df[list(dict.fromkeys([order_col, C.time_col, *required]))]

        # Clean per-animal, per-sequence
        group_cols = [C.seq_col, C.id_col]
        data_cols = [C.x_col, C.y_col, C.orientation_col]

        keep = self.params.interpolation.keep_untracked_frames
        spans = track_frames(df_small, order_col)
        df_small = clean_tracks_grouped(
            df_small, group_cols, data_cols, order_col, self.params.interpolation
        )

        # Build all pairs for each sequence
        out_frames: list[pd.DataFrame] = []
        written: dict[tuple[str, int, int], npt.NDArray[np.generic]] = {}

        for sequence, gseq in df_small.groupby(C.seq_col):
            ids = sorted(gseq[C.id_col].unique())
            if len(ids) < 2:
                continue

            # All unique pairs
            for id_a, id_b in individual_pairs(ids, id_arenas(df)):
                pair_df = self._compute_pair_features(gseq, id_a, id_b, order_col, df)
                if pair_df is not None and not pair_df.empty:
                    out_frames.append(pair_df)
                    written[(str(sequence), int(id_a), int(id_b))] = pair_df[
                        C.frame_col
                    ].unique()

        report_pair_frames(self.name, df, spans, written, keep_untracked=keep)
        if not out_frames:
            # Return empty DataFrame with expected columns
            return pd.DataFrame(
                columns=[
                    C.frame_col,
                    "perspective",
                    "id1",
                    "id2",
                    *EGOCENTRIC_PAIR_COLUMNS,
                ]
            )

        out = pd.concat(out_frames, ignore_index=True)
        out = out.sort_values(["id1", "id2", "perspective", C.frame_col]).reset_index(
            drop=True
        )
        return out

    def _compute_pair_features(
        self,
        gseq: pd.DataFrame,
        id_a: int,
        id_b: int,
        order_col: str,
        orig_df: pd.DataFrame,
    ) -> pd.DataFrame | None:
        """Compute features for a single pair (A, B) with both perspectives."""
        # Extract data for each animal
        kinematic = [C.x_col, C.y_col, C.orientation_col]
        # The frame's time is one animal's, so only one side carries it.
        carried = [C.time_col] if order_col != C.time_col else []
        columns = [order_col, *carried, *kinematic]
        df_a = gseq[gseq[C.id_col] == id_a][columns]
        df_b = gseq[gseq[C.id_col] == id_b][columns]

        if df_a.empty or df_b.empty:
            return None

        # Sort and rename for merge
        df_a = df_a.sort_values(order_col).rename(columns={order_col: C.frame_col})
        df_b = df_b.sort_values(order_col).rename(columns={order_col: C.frame_col})

        keep = self.params.interpolation.keep_untracked_frames
        j = join_pair_tracks(
            df_a,
            df_b,
            on=C.frame_col,
            keep_untracked=keep,
            carried=carried,
            angles=[C.orientation_col],
        )
        if j.empty:
            return None

        # Build features
        times = pair_sample_times(j, order_col)
        frames, AtoB, BtoA, names = self._build_features(j, times)

        # Create DataFrames for both perspectives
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
        dfB["id1"] = id_b  # Swap: B is now the focal
        dfB["id2"] = id_a
        if keep:
            add_tracked_flags(dfA, dfB, j)

        # Pass through group/sequence
        for col in (C.seq_col, C.group_col):
            if col in orig_df.columns:
                val = orig_df[col].iloc[0]
                dfA[col] = val
                dfB[col] = val

        return pd.concat([dfA, dfB], ignore_index=True)

    def _build_features(
        self, j: pd.DataFrame, times: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Build egocentric features from joined pair data."""
        p = self.params
        win = p.sampling.smooth_win

        # Extract positions and angles
        cxA = j[f"{C.x_col}_A"].to_numpy()
        cyA = j[f"{C.y_col}_A"].to_numpy()
        cxB = j[f"{C.x_col}_B"].to_numpy()
        cyB = j[f"{C.y_col}_B"].to_numpy()
        thA = j[f"{C.orientation_col}_A"].to_numpy()
        thB = j[f"{C.orientation_col}_B"].to_numpy()
        frames = j[C.frame_col].to_numpy()

        # Optional smoothing
        if win and win > 1:
            cxA = smooth_1d(cxA, win)
            cyA = smooth_1d(cyA, win)
            cxB = smooth_1d(cxB, win)
            cyB = smooth_1d(cyB, win)
            thA = smooth_1d(thA, win)
            thB = smooth_1d(thB, win)

        # Unit heading vectors from angle
        uhxA, uhyA = np.cos(thA), np.sin(thA)
        uhxB, uhyB = np.cos(thB), np.sin(thB)

        # Orthogonal vectors (left-hand perpendicular)
        uoxA, uoyA = -uhyA, uhxA
        uoxB, uoyB = -uhyB, uhxB

        # Velocities (per second), over the rows' real spacing
        vAx = gradient_along(cxA, times)
        vAy = gradient_along(cyA, times)
        vBx = gradient_along(cxB, times)
        vBy = gradient_along(cyB, times)

        speedA = np.sqrt(vAx * vAx + vAy * vAy)
        speedB = np.sqrt(vBx * vBx + vBy * vBy)

        # Angular speed
        angspeedA = unwrap_diff(thA, times)
        angspeedB = unwrap_diff(thB, times)

        # Ego projections of velocity
        vA_para = vAx * uhxA + vAy * uhyA
        vA_perp = vAx * uoxA + vAy * uoyA
        vB_para = vBx * uhxB + vBy * uhyB
        vB_perp = vBx * uoxB + vBy * uoyB

        # Inter-animal displacement
        dx = cxB - cxA
        dy = cyB - cyA
        distAB = np.sqrt(dx * dx + dy * dy)

        # A-centric egocentric coords of B
        dxA = dx * uhxA + dy * uhyA
        dyA = dx * uoxA + dy * uoyA

        # B-centric egocentric coords of A
        dxB = (-dx) * uhxB + (-dy) * uhyB
        dyB = (-dx) * uoxB + (-dy) * uoyB

        # Relative heading
        dth = np.unwrap(thB) - np.unwrap(thA)
        rel_cos = np.cos(dth)
        rel_sin = np.sin(dth)

        names = list(EGOCENTRIC_PAIR_COLUMNS)

        # A->B perspective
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

        # B->A perspective (swap roles)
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
