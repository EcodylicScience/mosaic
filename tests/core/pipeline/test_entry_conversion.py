"""One function converts one entry's file into its table, without a dataset."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, override

import pandas as pd
import pytest

from mosaic.core.pipeline.entry_conversion import ConversionBounds, convert_entry_table
from mosaic.core.track_converter import EntryHints, TrackConverter, TrackConvertParams

OWN_GROUP = "read-from-the-file"
"""The group that the converter writes, unlike any group of an entry or a hint."""


class _OwnGroupConverter(TrackConverter[TrackConvertParams]):
    """A converter of a format that records its own group."""

    src_format: ClassVar[str] = "own_group"
    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "frame": [0, 1],
                "time": [0.0, 0.1],
                "id": [0, 0],
                "group": [OWN_GROUP, OWN_GROUP],
                "sequence": [hints.sequence, hints.sequence],
                "X": [1.0, 2.0],
                "Y": [1.0, 2.0],
            }
        )


@pytest.mark.parametrize(
    ("entry_group", "expected"),
    [
        pytest.param("hinted", OWN_GROUP, id="group-of-the-hints"),
        pytest.param("renamed", "renamed", id="another-group"),
    ],
)
def test_the_group_column_is_overwritten_only_for_a_group_unlike_the_hints(
    tmp_path: Path, entry_group: str, expected: str
) -> None:
    table = convert_entry_table(
        _OwnGroupConverter(),
        tmp_path / "raw",
        TrackConvertParams(),
        EntryHints(group="hinted", sequence="seq"),
        entry=(entry_group, "seq"),
        source="raw",
        bounds=ConversionBounds,
    )

    assert table["group"].tolist() == [expected, expected]
