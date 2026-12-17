"""A pair feature reports the frames it loses where one animal is untracked.

Each of the four features writes a row only for a frame in which both animals
survive cleaning. A run that drops frames says how many, out of the frames that
both animals' tracks span.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from tests.helpers import (
    HIDDEN_COUNT,
    HIDDEN_RANGE,
    TRACK_FRAMES,
    apply_pair_feature,
    hidden_partner_tracks,
    untracked_animal_tracks,
)

FRAMES = TRACK_FRAMES
HIDDEN = HIDDEN_RANGE
HIDDEN_FRAMES = HIDDEN_COUNT
WHO = [
    "pair-egocentric",
    "pair-position",
    "approach-avoidance",
    "pair-posedistance-pca",
]


def _apply(who: str, table: pd.DataFrame) -> pd.DataFrame:
    return apply_pair_feature(who, table)


def _reports(caplog: pytest.LogCaptureFixture, who: str) -> list[str]:
    """The reports of *who*, in order: the PCA's fit reports its entry before its apply does."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith(f"[{who}]")
        and "frames that both animals' tracks span" in record.getMessage()
    ]


@pytest.mark.parametrize("who", WHO)
def test_a_pair_feature_reports_the_frames_one_animal_lacks(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = hidden_partner_tracks(nan_rows=False)

    with caplog.at_level(logging.INFO):
        out = _apply(who, table)

    written = FRAMES - HIDDEN_FRAMES
    assert out["frame"].nunique() == written
    report = _reports(caplog, who)[-1]
    assert f"{written} of {FRAMES} frames that both animals' tracks span" in report
    assert f"({HIDDEN_FRAMES} lost" in report
    assert "sequence s1" in report
    assert "ids 0 and 1" in report
    assert "g1/s1" in report


@pytest.mark.parametrize("who", WHO)
def test_the_frames_cleaning_drops_are_counted_as_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = hidden_partner_tracks(nan_rows=True)

    with caplog.at_level(logging.INFO):
        out = _apply(who, table)

    written = out["frame"].nunique()
    assert 0 < written < FRAMES
    report = _reports(caplog, who)[-1]
    assert f"{written} of {FRAMES} frames that both animals' tracks span" in report
    assert f"({FRAMES - written} lost" in report


@pytest.mark.parametrize("who", WHO)
def test_a_pair_that_loses_nothing_is_reported_without_a_warning(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    table = table[table["frame"].lt(HIDDEN.start) | table["frame"].ge(HIDDEN.stop)]
    table = table.assign(
        frame=lambda t: t["frame"].rank(method="dense").astype(int) - 1
    )

    with caplog.at_level(logging.INFO):
        _apply(who, table)

    report = _reports(caplog, who)[-1]
    assert "(0 lost" in report
    assert all(
        record.levelno < logging.WARNING
        for record in caplog.records
        if record.getMessage() == report
    )


@pytest.mark.parametrize("who", WHO)
def test_a_loss_is_reported_as_a_warning(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        _apply(who, hidden_partner_tracks(nan_rows=False))

    report = _reports(caplog, who)[-1]
    levels = [r.levelno for r in caplog.records if r.getMessage() == report]
    assert levels
    assert set(levels) == {logging.WARNING}


@pytest.mark.parametrize("who", ["pair-position", "approach-avoidance"])
def test_a_table_whose_only_partner_cleaning_removes_reports_every_frame_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        out = _apply(who, untracked_animal_tracks((0, 1)))

    assert out.empty
    report = _reports(caplog, who)[-1]
    assert f"0 of {FRAMES} frames that both animals' tracks span" in report
    assert f"({FRAMES} lost" in report
    assert f"ids 0 and 1: 0 of {FRAMES}" in report


@pytest.mark.parametrize("who", WHO)
def test_the_pairs_of_an_animal_that_cleaning_removes_are_counted_as_lost(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        out = _apply(who, untracked_animal_tracks((0, 1, 2)))

    assert out["frame"].nunique() == FRAMES
    report = _reports(caplog, who)[-1]
    assert f"{FRAMES} of {3 * FRAMES} frames that both animals' tracks span" in report
    assert f"ids 0 and 1: 0 of {FRAMES}" in report
    assert f"ids 1 and 2: 0 of {FRAMES}" in report
    assert "ids 0 and 2" not in report
