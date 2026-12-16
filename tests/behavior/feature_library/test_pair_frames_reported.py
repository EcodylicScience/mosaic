"""A pair feature reports the frames it loses where one animal is untracked.

Each of the four features writes a row only for a frame in which both animals
survive cleaning. A run that drops frames says how many, out of the frames that
both animals' tracks span.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.approach_avoidance import ApproachAvoidance
from mosaic.behavior.feature_library.pair_egocentric import PairEgocentricFeatures
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.behavior.feature_library.pairposedistancepca import PairPoseDistancePCA
from mosaic.core.pipeline.types import InputStream

KEYPOINTS = 7
FRAMES = 60
HIDDEN = range(20, 40)
HIDDEN_FRAMES = len(HIDDEN)
LONG_NAN = range(10, 50)
PCA: dict[str, object] = {"n_components": 2, "pose": {"pose_n": 3}}


def _row(frame: int, animal: int, *, hidden: range) -> dict[str, object]:
    x = 5.0 * animal + 0.3 * frame
    y = 2.0 * animal + 0.1 * frame + 0.5 * math.sin(frame / 3.0)
    angle = 0.05 * frame
    missing = animal == 1 and frame in hidden
    row: dict[str, object] = {
        "frame": frame,
        "time": frame / 30.0,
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


def _tracks(*, nan_rows: bool) -> pd.DataFrame:
    """Animal 1 has no rows for ``HIDDEN``, or NaN rows for ``LONG_NAN``, while animal 0 is tracked throughout.

    ``LONG_NAN`` outlasts what interpolation and the edge fill bridge.
    """
    hidden = LONG_NAN if nan_rows else HIDDEN
    rows = [
        _row(frame, animal, hidden=hidden)
        for frame in range(FRAMES)
        for animal in (0, 1)
        if nan_rows or not (animal == 1 and frame in hidden)
    ]
    return pd.DataFrame(rows)


def _with_untracked_animal(animals: tuple[int, ...]) -> pd.DataFrame:
    """Animal 1 has a row for every frame and no finite value in any of them, so cleaning removes all of its rows."""
    rows = [
        _row(frame, animal, hidden=range(0))
        for frame in range(FRAMES)
        for animal in animals
    ]
    table = pd.DataFrame(rows)
    values = [column for column in table.columns if column[:4] in ("poseX", "pose")]
    values += ["X", "Y", "ANGLE"]
    table.loc[table["id"].eq(1), values] = np.nan
    return table


def _egocentric(table: pd.DataFrame) -> pd.DataFrame:
    return PairEgocentricFeatures(
        params={"neck_idx": 0, "tail_base_idx": 2, "center_mode": "mean"}
    ).apply(table)


def _position(table: pd.DataFrame) -> pd.DataFrame:
    return PairPositionFeatures().apply(table)


def _approach(table: pd.DataFrame) -> pd.DataFrame:
    return ApproachAvoidance(params={"orientation_gate_cos": None}).apply(table)


def _pca(table: pd.DataFrame) -> pd.DataFrame:
    feature = PairPoseDistancePCA(params=PCA)
    feature.fit(InputStream(lambda: iter([("g1/s1", table)]), n_entries=1))
    return feature.apply(table)


APPLY: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "pair-egocentric": _egocentric,
    "pair-position": _position,
    "approach-avoidance": _approach,
    "pair-posedistance-pca": _pca,
}


def _reports(caplog: pytest.LogCaptureFixture, who: str) -> list[str]:
    """The reports of *who*, in order: the PCA's fit reports its entry before its apply does."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(f"[{who}]")
        and "frames that both animals' tracks span" in record.getMessage()
    ]


@pytest.mark.parametrize("who", APPLY)
def test_a_pair_feature_reports_the_frames_one_animal_lacks(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = _tracks(nan_rows=False)

    with caplog.at_level(logging.INFO):
        out = APPLY[who](table)

    written = FRAMES - HIDDEN_FRAMES
    assert out["frame"].nunique() == written
    report = _reports(caplog, who)[-1]
    assert f"{written} of {FRAMES} frames that both animals' tracks span" in report
    assert f"({HIDDEN_FRAMES} lost" in report
    assert "sequence s1" in report
    assert "ids 0 and 1" in report
    assert "g1/s1" in report


@pytest.mark.parametrize("who", APPLY)
def test_the_frames_cleaning_drops_are_counted_as_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = _tracks(nan_rows=True)

    with caplog.at_level(logging.INFO):
        out = APPLY[who](table)

    written = out["frame"].nunique()
    assert 0 < written < FRAMES
    report = _reports(caplog, who)[-1]
    assert f"{written} of {FRAMES} frames that both animals' tracks span" in report
    assert f"({FRAMES - written} lost" in report


@pytest.mark.parametrize("who", APPLY)
def test_a_pair_that_loses_nothing_is_reported_without_a_warning(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = _tracks(nan_rows=False)
    table = table[table["frame"].lt(HIDDEN.start) | table["frame"].ge(HIDDEN.stop)]
    table = table.assign(
        frame=lambda t: t["frame"].rank(method="dense").astype(int) - 1
    )

    with caplog.at_level(logging.INFO):
        APPLY[who](table)

    report = _reports(caplog, who)[-1]
    assert "(0 lost" in report
    assert all(
        record.levelno < logging.WARNING
        for record in caplog.records
        if record.getMessage() == report
    )


@pytest.mark.parametrize("who", APPLY)
def test_a_loss_is_reported_as_a_warning(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        APPLY[who](_tracks(nan_rows=False))

    report = _reports(caplog, who)[-1]
    levels = [r.levelno for r in caplog.records if r.getMessage() == report]
    assert levels
    assert set(levels) == {logging.WARNING}


@pytest.mark.parametrize("who", ["pair-position", "approach-avoidance"])
def test_a_table_whose_only_partner_cleaning_removes_reports_every_frame_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        out = APPLY[who](_with_untracked_animal((0, 1)))

    assert out.empty
    report = _reports(caplog, who)[-1]
    assert f"0 of {FRAMES} frames that both animals' tracks span" in report
    assert f"({FRAMES} lost" in report
    assert f"ids 0 and 1: 0 of {FRAMES}" in report


@pytest.mark.parametrize("who", APPLY)
def test_the_pairs_of_an_animal_that_cleaning_removes_are_counted_as_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        out = APPLY[who](_with_untracked_animal((0, 1, 2)))

    assert out["frame"].nunique() == FRAMES
    report = _reports(caplog, who)[-1]
    assert f"{FRAMES} of {3 * FRAMES} frames that both animals' tracks span" in report
    assert f"ids 0 and 1: 0 of {FRAMES}" in report
    assert f"ids 1 and 2: 0 of {FRAMES}" in report
    assert "ids 0 and 2" not in report
