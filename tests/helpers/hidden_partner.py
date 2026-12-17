"""Pair tables where one animal is hidden, and the four pair features run on them.

``pair-egocentric``, ``pair-position``, ``approach-avoidance`` and
``pair-posedistance-pca`` each clean the animals one by one and then join the two on
the frame. Animal 1 of these tables lacks the frames of ``HIDDEN_RANGE`` or holds
only NaN in those of ``NAN_RANGE``, while animal 0 is tracked throughout.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mosaic.core.pipeline.types import InputStream

if TYPE_CHECKING:
    from mosaic.behavior.feature_library.pairposedistancepca import PairPoseDistancePCA

KEYPOINTS = 7
TRACK_FRAMES = 60
HIDDEN_RANGE = range(20, 40)
HIDDEN_COUNT = len(HIDDEN_RANGE)
NAN_RANGE = range(10, 50)
PAIR_FRAME_RATE = 30.0
PCA: dict[str, object] = {"n_components": 2, "pose": {"pose_n": 3}}


def partner_row(frame: int, animal: int, *, hidden: range) -> dict[str, object]:
    """One animal's row of *frame*: NaN in every value of animal 1 while *hidden*."""
    x = 5.0 * animal + 0.3 * frame
    y = 2.0 * animal + 0.1 * frame + 0.5 * math.sin(frame / 3.0)
    angle = 0.05 * frame
    missing = animal == 1 and frame in hidden
    row: dict[str, object] = {
        "frame": frame,
        "time": frame / PAIR_FRAME_RATE,
        "id": animal,
        "X": np.nan if missing else x,
        "Y": np.nan if missing else y,
        "ANGLE": np.nan if missing else angle,
        "sequence": "s1",
        "group": "g1",
    }
    for keypoint in range(KEYPOINTS):
        offset = keypoint - KEYPOINTS // 2
        row[f"poseX{keypoint}"] = (
            np.nan
            if missing
            else x - offset * math.cos(angle) + 0.01 * frame * keypoint
        )
        row[f"poseY{keypoint}"] = (
            np.nan if missing else y - offset * math.sin(angle) + 0.02 * keypoint
        )
    return row


def hidden_partner_tracks(*, nan_rows: bool) -> pd.DataFrame:
    """Animal 1 has no rows for ``HIDDEN_RANGE``, or NaN rows for ``NAN_RANGE``.

    ``NAN_RANGE`` outlasts what interpolation and the edge fill bridge.
    """
    hidden = NAN_RANGE if nan_rows else HIDDEN_RANGE
    rows = [
        partner_row(frame, animal, hidden=hidden)
        for frame in range(TRACK_FRAMES)
        for animal in (0, 1)
        if nan_rows or not (animal == 1 and frame in hidden)
    ]
    return pd.DataFrame(rows)


def untracked_animal_tracks(animals: tuple[int, ...]) -> pd.DataFrame:
    """Animal 1 has a row per frame and no finite value, so cleaning removes it."""
    rows = [
        partner_row(frame, animal, hidden=range(0))
        for frame in range(TRACK_FRAMES)
        for animal in animals
    ]
    table = pd.DataFrame(rows)
    values = [column for column in table.columns if column.startswith("pose")]
    values += ["X", "Y", "ANGLE"]
    table.loc[table["id"].eq(1), values] = np.nan
    return table


def _interpolation(keep_untracked_frames: bool) -> dict[str, object]:
    """The ``interpolation`` override, left empty while the field is unset."""
    if not keep_untracked_frames:
        return {}
    return {"interpolation": {"keep_untracked_frames": True}}


def _egocentric(table: pd.DataFrame, keep_untracked_frames: bool) -> pd.DataFrame:
    from mosaic.behavior.feature_library.pair_egocentric import (
        PairEgocentricFeatures,
    )

    return PairEgocentricFeatures(
        params={
            "neck_idx": 0,
            "tail_base_idx": 2,
            "center_mode": "mean",
            **_interpolation(keep_untracked_frames),
        }
    ).apply(table)


def _position(table: pd.DataFrame, keep_untracked_frames: bool) -> pd.DataFrame:
    from mosaic.behavior.feature_library.pair_position import PairPositionFeatures

    return PairPositionFeatures(params=_interpolation(keep_untracked_frames)).apply(
        table
    )


def _approach(table: pd.DataFrame, keep_untracked_frames: bool) -> pd.DataFrame:
    from mosaic.behavior.feature_library.approach_avoidance import ApproachAvoidance

    return ApproachAvoidance(
        params={
            "orientation_gate_cos": None,
            **_interpolation(keep_untracked_frames),
        }
    ).apply(table)


def fitted_pca(table: pd.DataFrame, keep_untracked_frames: bool) -> PairPoseDistancePCA:
    """A ``pair-posedistance-pca`` fitted on *table*."""
    from mosaic.behavior.feature_library.pairposedistancepca import PairPoseDistancePCA

    feature = PairPoseDistancePCA(
        params={**PCA, **_interpolation(keep_untracked_frames)}
    )
    feature.fit(InputStream(lambda: iter([("g1/s1", table)]), n_entries=1))
    return feature


def _pca(table: pd.DataFrame, keep_untracked_frames: bool) -> pd.DataFrame:
    return fitted_pca(table, keep_untracked_frames).apply(table)


APPLY_PAIR_FEATURE: dict[str, Callable[[pd.DataFrame, bool], pd.DataFrame]] = {
    "pair-egocentric": _egocentric,
    "pair-position": _position,
    "approach-avoidance": _approach,
    "pair-posedistance-pca": _pca,
}
"""Each feature's name -> its apply on a table and ``keep_untracked_frames``."""


def apply_pair_feature(
    who: str, table: pd.DataFrame, *, keep_untracked_frames: bool = False
) -> pd.DataFrame:
    """Run the pair feature *who* on *table*."""
    return APPLY_PAIR_FEATURE[who](table, keep_untracked_frames)
