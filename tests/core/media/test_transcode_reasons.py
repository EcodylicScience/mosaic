"""The media index records why a clip's transcode verdict is what it is.

A verdict alone does not tell a user whether a transcode is worth it or whether
the clip is damaged. The two reason columns sit beside the verdicts they explain.
"""

from __future__ import annotations

import dataclasses

from mosaic_media import CHROME_149, DEFAULT_THRESHOLDS, MediaFacts, derive

from mosaic.core.media.facts_columns import (
    MEDIA_INDEX_COLUMNS,
    facts_to_row,
    store_facts,
)
from mosaic.core.media.imgstore_io import STORE_VERDICT
from tests.helpers import EVEN_STORE_TIMING


def _facts(**changes: object) -> MediaFacts:
    base = store_facts(
        640,
        480,
        30.0,
        100,
        "h264",
        100 / 30.0,
        video_uuid="uid",
        identity_scheme="video/1",
        **EVEN_STORE_TIMING,
    )
    return dataclasses.replace(
        base,
        container="mov,mp4,m4a,3gp,3g2,mj2",
        pixel_format="yuv420p",
        moov_at_start=True,
        **changes,
    )


def test_the_reason_columns_sit_in_the_schema() -> None:
    assert "analysis_transcode_reasons" in MEDIA_INDEX_COLUMNS
    assert "stream_transcode_reasons" in MEDIA_INDEX_COLUMNS


def test_a_clean_clip_records_no_reason() -> None:
    facts = _facts()

    row = facts_to_row(facts, derive(facts, CHROME_149, DEFAULT_THRESHOLDS))

    assert row["analysis_transcode"] == ""
    assert row["analysis_transcode_reasons"] == ""
    assert row["stream_transcode_reasons"] == ""


def test_a_rotated_clip_records_the_reason_of_each_verdict() -> None:
    facts = _facts(rotation_degrees=90)

    row = facts_to_row(facts, derive(facts, CHROME_149, DEFAULT_THRESHOLDS))

    assert row["analysis_transcode"] == "required"
    assert row["analysis_transcode_reasons"] == "rotated"
    assert "rotated" in row["stream_transcode_reasons"].split(",")


def test_several_reasons_are_sorted_and_comma_separated() -> None:
    facts = _facts(rotation_degrees=90, square_pixels=False)

    row = facts_to_row(facts, derive(facts, CHROME_149, DEFAULT_THRESHOLDS))

    assert row["analysis_transcode_reasons"] == "non_square_pixels,rotated"


def test_a_store_records_no_reason() -> None:
    row = facts_to_row(_facts(), STORE_VERDICT)

    assert row["analysis_transcode_reasons"] == ""
    assert row["stream_transcode_reasons"] == ""
