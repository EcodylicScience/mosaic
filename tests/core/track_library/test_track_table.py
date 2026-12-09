"""``track_table`` times a row from a rate or from the file's own times."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.sleap import named_track_tables, track_table


def _xy(frames: int = 5, nodes: int = 2) -> np.ndarray:
    xy = np.arange(frames * nodes * 2, dtype=np.float64).reshape(frames, nodes, 2)
    xy[1] = np.nan
    return xy


def test_time_is_the_frame_over_the_rate() -> None:
    table = track_table(_xy(), None, 0, "g", "s", 10.0, False)

    assert table is not None
    assert table["frame"].tolist() == [0, 2, 3, 4]
    assert table["time"].tolist() == [0.0, 0.2, 0.3, 0.4]


def test_time_is_the_file_time_of_each_kept_frame() -> None:
    times = np.array([11.5, 11.7, 11.7, 11.6, 12.0])

    table = track_table(_xy(), None, 0, "g", "s", None, False, times=times)

    assert table is not None
    assert table["frame"].tolist() == [0, 2, 3, 4]
    assert table["time"].tolist() == [11.5, 11.7, 11.6, 12.0]


def test_time_is_the_file_time_of_each_empty_frame() -> None:
    times = np.array([0.5, 0.25, 0.75, 1.0, 2.0])

    table = track_table(_xy(), None, 0, "g", "s", None, True, times=times)

    assert table is not None
    assert table["frame"].tolist() == [0, 1, 2, 3, 4]
    assert table["time"].tolist() == times.tolist()


def test_a_track_present_on_no_frame_keeps_every_file_time() -> None:
    xy = np.full((3, 2, 2), np.nan)
    times = np.array([3.0, 4.0, 5.0])

    assert track_table(xy, None, 0, "g", "s", None, False, times=times) is None
    kept = track_table(xy, None, 0, "g", "s", None, True, times=times)
    assert kept is not None
    assert kept["time"].tolist() == [3.0, 4.0, 5.0]


def test_a_rate_and_times_together_are_refused() -> None:
    with pytest.raises(ValueError, match="exactly one of fps and times"):
        track_table(_xy(), None, 0, "g", "s", 10.0, False, times=np.arange(5.0))


def test_neither_a_rate_nor_times_is_refused() -> None:
    with pytest.raises(ValueError, match="exactly one of fps and times"):
        track_table(_xy(), None, 0, "g", "s", None, False)


def test_times_of_another_length_than_the_frame_axis_are_refused() -> None:
    with pytest.raises(ValueError, match="5 frames"):
        track_table(_xy(), None, 0, "g", "s", None, False, times=np.arange(4.0))


def test_named_tracks_are_numbered_in_order_and_carry_their_names() -> None:
    absent = np.full((5, 2, 2), np.nan)
    tracks = [("b", _xy(), None), ("silent", absent, None), ("a", _xy(), None)]

    table = named_track_tables(
        tracks,
        EntryHints(group=" g "),
        Path("/data/clip.nwb"),
        fps=10.0,
        keep_empty_frames=False,
    )

    assert table["id"].unique().tolist() == [0, 2]
    assert table.groupby("id")["track_name"].first().to_dict() == {0: "b", 2: "a"}
    assert set(table["sequence"]) == {"clip"}
    assert set(table["group"]) == {"g"}


def test_no_present_track_gives_the_empty_tracks_table() -> None:
    absent = np.full((5, 2, 2), np.nan)

    table = named_track_tables(
        [("silent", absent, None)],
        EntryHints(),
        Path("clip.nwb"),
        times=np.arange(5.0),
        keep_empty_frames=False,
    )

    assert table.empty
    assert list(table.columns) == ["frame", "time", "id", "group", "sequence"]
