"""A converted table inside its entry's recorded frames and size converts, and one outside fails.

A standalone entry's table may hold a frame up to two past its clips' recorded count
for each clip, a division's table none past its division, and a group member
without a division record is not bounded by frame. A body center more than 5% of
the width or the height outside the picture fails the entry in a converter whose
tables are in pixels. The media index answers both without opening a video, and a
refusal is the entry's failure on every conversion path.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.pipeline.tracks_raw_index import (
    TracksRawIndexScope,
    read_tracks_raw_index,
)
from mosaic.core.recording import OrderFacts
from tests.helpers import MediaClip, make_dataset, write_media_index, write_trex_npz

FRAMES = 6
"""The frames that an entry's clips record in all."""

type Entry = tuple[str, str]
type Convert = Callable[[Dataset], list[str]]


def _write_table(
    path: Path,
    frames: Sequence[int],
    x: float | Sequence[float] = 1.0,
    y: float | Sequence[float] = 1.0,
) -> None:
    """Write one TRex export with the given frame numbers and body center."""
    count = len(frames)
    centre_x = np.broadcast_to(np.asarray(x, dtype=float), (count,)).copy()
    centre_y = np.broadcast_to(np.asarray(y, dtype=float), (count,)).copy()
    numbered = np.asarray(frames, dtype=np.int64)
    write_trex_npz(
        path,
        n=count,
        columns={
            "frame": numbered,
            "time": numbered / 30.0,
            "X": centre_x,
            "Y": centre_y,
            "X#wcentroid": centre_x,
            "Y#wcentroid": centre_y,
            "poseX0": centre_x,
            "poseY0": centre_y,
        },
    )


def _dataset(
    tmp_path: Path,
    tables: Mapping[Entry, pd.DataFrame],
    media: Sequence[MediaClip] = (),
    *,
    src_format: str = "trex_npz",
    continuous: Sequence[str] = (),
) -> Dataset:
    """A dataset with a TRex file per entry in ``tracks_raw``, indexed."""
    dataset = make_dataset(tmp_path / "ds")
    dataset.meta["fps_default"] = 30.0
    if media:
        write_media_index(dataset, list(media))
    if continuous:
        dataset.set_continuous_groups(list(continuous))
    raw = dataset.get_root("tracks_raw")
    scopes: list[TracksRawIndexScope] = []
    for (group, sequence), table in tables.items():
        directory = raw / f"{group}_{sequence}"
        _write_table(
            directory / f"{sequence}_fish0.npz",
            table["frame"].tolist(),
            table["X"].tolist(),
            table["Y"].tolist(),
        )
        scopes.append(
            TracksRawIndexScope(
                directory=directory,
                group=group,
                sequence=sequence,
                src_format=src_format,
            )
        )
    _ = dataset.write_tracks_raw_index(scopes, patterns="*.npz")
    return dataset


def _table(
    frames: int | Iterable[int],
    x: float | Sequence[float] = 1.0,
    y: float | Sequence[float] = 1.0,
) -> pd.DataFrame:
    """A table of the given frames, a count meaning frames ``0`` up to it."""
    numbered = list(range(frames)) if isinstance(frames, int) else list(frames)
    return pd.DataFrame(
        {
            "frame": numbered,
            "X": np.broadcast_to(np.asarray(x, dtype=float), (len(numbered),)),
            "Y": np.broadcast_to(np.asarray(y, dtype=float), (len(numbered),)),
        }
    )


def _clip(sequence: str = "s1", *, group: str = "") -> MediaClip:
    """One clip of *sequence* that records ``FRAMES`` frames."""
    return MediaClip(
        sequence=sequence,
        group=group,
        filename=f"{group}_{sequence}.mp4",
        frame_count=FRAMES,
    )


def _first_row(dataset: Dataset) -> pd.Series:
    rows = read_tracks_raw_index(dataset.get_root("tracks_raw") / "index.csv")
    return pd.Series(rows[0])


def _convert_all(dataset: Dataset) -> list[str]:
    """The messages of the entries that ``convert_all_tracks`` loses, merging a TRex set."""
    failures: list[tuple[str, BaseException]] = []
    outcome = dataset.convert_all_tracks(
        on_failure=lambda key, exc: failures.append((key, exc))
    )
    assert outcome.failed == len(failures)
    return [str(exc) for _, exc in failures]


def _convert_all_unmerged(dataset: Dataset) -> list[str]:
    failures: list[tuple[str, BaseException]] = []
    outcome = dataset.convert_all_tracks(
        merge_per_sequence=False,
        on_failure=lambda key, exc: failures.append((key, exc)),
    )
    assert outcome.failed == len(failures)
    return [str(exc) for _, exc in failures]


def _convert_one(dataset: Dataset) -> list[str]:
    try:
        _ = dataset.convert_one_track(_first_row(dataset))
    except ValueError as error:
        return [str(error)]
    return []


def _convert_file(dataset: Dataset) -> list[str]:
    outcome = dataset.convert_track_file(_first_row(dataset), {}, overwrite=True)
    lost = [failure for _, failure in outcome.entry_failures]
    if outcome.failure is not None:
        lost.append(outcome.failure)
    return [str(failure.error) for failure in lost]


ROUTES = pytest.mark.parametrize(
    "convert",
    [_convert_all, _convert_all_unmerged, _convert_one, _convert_file],
    ids=["convert_all_tracks", "unmerged", "convert_one_track", "convert_track_file"],
)


def _converted(dataset: Dataset) -> list[str]:
    index = read_tracks_index(dataset)
    return sorted(index["sequence"])


# --- the frame bound of a standalone entry ---------------------------------


@ROUTES
def test_a_frame_two_past_the_recorded_count_fails_the_entry(
    tmp_path: Path, convert: Convert
) -> None:
    dataset = _dataset(tmp_path, {("", "s1"): _table(FRAMES + 3)}, [_clip()])

    (message,) = convert(dataset)

    assert "entry 's1'" in message
    assert f"frame {FRAMES + 2}" in message
    assert f"recorded {FRAMES} frames" in message
    assert "tolerance of 2 frames" in message


@ROUTES
def test_a_largest_frame_one_past_the_recorded_count_converts(
    tmp_path: Path, convert: Convert
) -> None:
    dataset = _dataset(tmp_path, {("", "s1"): _table(FRAMES + 2)}, [_clip()])

    assert convert(dataset) == []


def test_the_message_names_the_first_frame_past_the_bound_in_table_order(
    tmp_path: Path,
) -> None:
    table = _table([0, 1, 40, 2, 9])
    dataset = _dataset(tmp_path, {("", "s1"): table}, [_clip()])

    (message,) = _convert_all(dataset)

    assert "frame 40" in message
    assert "frame 9" not in message


def test_a_three_clip_entry_has_two_frames_of_tolerance_for_each_clip(
    tmp_path: Path,
) -> None:
    clips = [
        MediaClip(
            sequence="s1",
            filename=f"s1_{order}.mp4",
            video_order=order,
            video_uuid=f"clip-{order}",
            frame_count=FRAMES // 3,
        )
        for order in range(3)
    ]
    inside = _dataset(tmp_path / "in", {("", "s1"): _table(FRAMES + 6)}, clips)
    outside = _dataset(tmp_path / "out", {("", "s1"): _table(FRAMES + 7)}, clips)

    assert _convert_all(inside) == []
    (message,) = _convert_all(outside)
    assert f"frame {FRAMES + 6}" in message
    assert "tolerance of 6 frames" in message


def test_an_entry_without_indexed_media_converts_unbounded(tmp_path: Path) -> None:
    dataset = _dataset(
        tmp_path,
        {("", "s1"): _table(500, x=9000.0, y=9000.0)},
        [_clip("other")],
    )

    assert _convert_all(dataset) == []
    assert _converted(dataset) == ["s1"]


def test_a_dataset_without_a_media_index_converts_unbounded(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, {("", "s1"): _table(500, x=9000.0)})

    assert _convert_all(dataset) == []


# --- the body-center bound --------------------------------------------------


@ROUTES
@pytest.mark.parametrize(
    ("axis", "limit", "extent", "x", "y"),
    [
        ("X", 672, "width of 640", 680.0, 1.0),
        ("Y", 504, "height of 480", 1.0, 510.0),
    ],
    ids=["width", "height"],
)
def test_a_center_more_than_five_percent_past_the_picture_fails_the_entry(
    tmp_path: Path,
    convert: Convert,
    axis: str,
    limit: int,
    extent: str,
    x: float,
    y: float,
) -> None:
    table = _table(FRAMES, x=[1.0, 1.0, x, 1.0, 1.0, 1.0], y=[1.0, 1.0, y, 1, 1, 1])
    dataset = _dataset(tmp_path, {("", "s1"): table}, [_clip()])

    (message,) = convert(dataset)

    assert "s1" in message
    value = x if axis == "X" else y
    assert f"{axis} {value:g}" in message
    assert f"past {limit}" in message
    assert f"recorded {extent}" in message


@ROUTES
def test_a_center_within_five_percent_of_the_picture_converts(
    tmp_path: Path, convert: Convert
) -> None:
    table = _table(FRAMES, x=[-30.0, 1, 1, 1, 1, 670.0], y=[1, 1, 1, 1, 500.0, -20.0])
    dataset = _dataset(tmp_path, {("", "s1"): table}, [_clip()])

    assert convert(dataset) == []


def test_a_center_left_of_the_picture_by_more_than_the_margin_fails(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path, {("", "s1"): _table(FRAMES, x=[1, 1, -33.0, 1, 1, 1])}, [_clip()]
    )

    (message,) = _convert_all(dataset)

    assert "X -33" in message
    assert "past -32" in message


def test_a_missing_center_is_not_a_value_outside_the_picture(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path,
        {
            ("", "s1"): _table(
                FRAMES, x=[1, np.nan, 1, 1, 1, 1], y=[1, 1, np.nan, 1, 1, 1]
            )
        },
        [_clip()],
    )

    assert _convert_all(dataset) == []


def test_the_center_is_measured_against_the_largest_clip(tmp_path: Path) -> None:
    clips = [
        MediaClip(
            sequence="s1",
            filename=f"s1_{order}.mp4",
            video_order=order,
            video_uuid=f"clip-{order}",
            frame_count=FRAMES // 2,
            width=width,
            height=height,
        )
        for order, (width, height) in enumerate([(320, 240), (640, 480)])
    ]
    inside = _dataset(
        tmp_path / "in", {("", "s1"): _table(FRAMES, x=630.0, y=470.0)}, clips
    )
    outside = _dataset(tmp_path / "out", {("", "s1"): _table(FRAMES, x=680.0)}, clips)

    assert _convert_all(inside) == []
    (message,) = _convert_all(outside)
    assert "X 680" in message
    assert "past 672" in message
    assert "recorded width of 640" in message


def test_a_center_bound_applies_to_every_entry_whatever_its_frames(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path / "ds",
        {("rec", "s1"): _table(FRAMES, x=700.0)},
        [_clip(group="rec")],
        continuous=["rec"],
    )

    (message,) = _convert_all(dataset)

    assert "X 700" in message


def test_a_table_in_centimeters_is_not_bounded_by_size(tmp_path: Path) -> None:
    dataset = _dataset(
        tmp_path,
        {("", "s1"): _table(FRAMES, x=9000.0, y=-9000.0)},
        [_clip()],
        src_format="trex_npz_cm",
    )

    assert _convert_all(dataset) == []
    assert _converted(dataset) == ["s1"]


def test_a_table_in_centimeters_is_still_bounded_by_frame(tmp_path: Path) -> None:
    dataset = _dataset(
        tmp_path,
        {("", "s1"): _table(FRAMES + 3, x=9000.0)},
        [_clip()],
        src_format="trex_npz_cm",
    )

    (message,) = _convert_all(dataset)

    assert f"frame {FRAMES + 2}" in message


def _blank_sequence_file_beside_a_tier_matched_entry(tmp_path: Path) -> Dataset:
    """One entry that the media index names only apart from case, and a file with no sequence."""
    dataset = _dataset(
        tmp_path,
        {("", "S1"): _table(FRAMES + 3)},
        [_clip("s1")],
    )
    raw = dataset.get_root("tracks_raw")
    other = raw / "unnamed"
    _write_table(other / "x_fish0.npz", list(range(FRAMES)))
    _ = dataset.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=raw / "_S1", group="", sequence="S1", src_format="trex_npz"
            ),
            TracksRawIndexScope(
                directory=other, group="", sequence="", src_format="trex_npz"
            ),
        ],
        patterns="*.npz",
    )
    rows = read_tracks_raw_index(raw / "index.csv")
    assert sorted(row["sequence"] for row in rows) == ["", "S1"]
    return dataset


def test_an_entry_matched_by_tier_is_bounded_beside_a_file_that_names_no_sequence(
    tmp_path: Path,
) -> None:
    dataset = _blank_sequence_file_beside_a_tier_matched_entry(tmp_path)

    messages = _convert_all(dataset)

    assert any(f"frame {FRAMES + 2}" in message for message in messages)


# --- a division and a hand member ------------------------------------------


def _divided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: pd.DataFrame
) -> Dataset:
    """A dataset whose entry ``("rec", "s2")`` is a division of ``FRAMES`` frames."""
    dataset = _dataset(
        tmp_path,
        {("rec", "s2"): table},
        [_clip("s2", group="rec")],
        continuous=["rec"],
    )
    facts = OrderFacts(
        first_frame=10, frame_count=FRAMES, follows_gap=False, time_offset=10 / 30.0
    )

    def division_facts(entries: Iterable[Entry]) -> dict[Entry, OrderFacts]:
        return {entry: facts for entry in entries if entry == ("rec", "s2")}

    monkeypatch.setattr(dataset, "division_facts", division_facts)
    return dataset


def test_a_division_refusal_names_its_first_frame_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _divided(tmp_path, monkeypatch, _table([0, 1, 8, 2, 7]))

    (message,) = _convert_all(dataset)

    assert "frame 8" in message
    assert f"{FRAMES} frames" in message
    assert "numbered from 0" in message


def test_a_division_keeps_its_count_with_no_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inside = _divided(tmp_path / "in", monkeypatch, _table(FRAMES))
    outside = _divided(tmp_path / "out", monkeypatch, _table(FRAMES + 1))

    assert _convert_all(inside) == []
    (message,) = _convert_all(outside)
    assert f"frame {FRAMES}" in message


def test_a_hand_member_numbered_from_54000_converts_without_a_frame_bound(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path,
        {("rec", "s2"): _table(range(54000, 54000 + FRAMES))},
        [_clip("s2", group="rec")],
        continuous=["rec"],
    )

    assert _convert_all(dataset) == []
    assert _converted(dataset) == ["s2"]


# --- the facts are read once, by the process that owns the run -------------


def test_a_work_item_judges_the_bounds_from_the_facts_it_is_handed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path, {("", "s1"): _table(FRAMES + 3)}, [_clip()])
    facts = dataset.conversion_facts({dataset.track_conversion_variant("trex_npz")})

    def forbidden(self: Dataset, index_filename: str = "index.csv") -> pd.DataFrame:
        raise AssertionError("the media index is read for each work item")

    monkeypatch.setattr(Dataset, "_load_media_index", forbidden)
    outcome = dataset.convert_track_file(
        _first_row(dataset), {}, overwrite=True, facts=facts
    )

    assert outcome.failure is not None
    assert f"frame {FRAMES + 2}" in str(outcome.failure.error)
