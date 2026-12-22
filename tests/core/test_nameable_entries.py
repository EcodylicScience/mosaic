"""The entries a design may name: converted, media-only and scanned ones.

A study's tags and saved selections are written before its tracks are converted.
``Dataset.nameable_entries`` answers which entries they may name: those the tracks
index and the media index hold, and those a raw tracks row names. The inventory,
the plan and execution read the converted entries alone, and these pin that they
keep doing so.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.annotations.sequence_tags import import_sequence_tags
from mosaic.core.annotations.tag_selection import (
    selection_tag_table,
    tagged_recordings,
    tagged_scope,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.inventory.scan import reportable_universe
from mosaic.core.pipeline.tracks_raw_index import load_tracks_raw_index_frame
from mosaic.core.selections import save_selection
from tests.helpers import (
    MediaClip,
    add_raw_track_files,
    add_tracks_table,
    make_dataset,
    track_table,
    trex_groups_dataset,
    write_media_index,
)

GROUPS = {"day1": ["s1", "s2"], "day2": ["s3"]}
RAW: set[Entry] = {("day1", "s1"), ("day1", "s2"), ("day2", "s3")}


@pytest.fixture
def scanned(tmp_path: Path) -> Dataset:
    """Three TREx exports scanned into the raw index, none converted."""
    return trex_groups_dataset(tmp_path / "ds", GROUPS)


def test_a_scanned_entry_is_nameable_and_is_not_in_the_tracks_universe(
    scanned: Dataset,
) -> None:
    assert scanned.nameable_entries() == RAW
    assert reportable_universe(scanned) == frozenset()
    assert scanned.recording_entries() == set()


def test_a_raw_row_and_a_converted_entry_of_one_key_are_one_entry(
    scanned: Dataset,
) -> None:
    add_tracks_table(scanned, "trex", track_table("day1", "s1", n_rows=4), n_rows=4)

    assert scanned.nameable_entries() == RAW


def test_a_converted_entry_without_a_raw_row_is_nameable(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, "trex", track_table("g", "s", n_rows=4), n_rows=4)

    assert ds.nameable_entries() == {("g", "s")}


def test_a_media_only_entry_is_nameable(scanned: Dataset) -> None:
    write_media_index(
        scanned, [MediaClip(group="day3", sequence="v1", filename="v1.mp4")]
    )

    assert scanned.nameable_entries() == {*RAW, ("day3", "v1")}


def test_a_raw_file_naming_no_sequence_adds_no_entry_and_is_listed(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_raw_track_files(ds, named=["one"], unnamed=["several"])

    assert ds.nameable_entries() == {("", "one")}
    unnamed = ds.unnamed_raw_track_files()
    assert [path.name for path in unnamed] == ["several.npy"]


def test_a_promoted_correction_row_adds_no_entry(scanned: Dataset) -> None:
    index = scanned.get_root("tracks_raw") / "index.csv"
    frame = load_tracks_raw_index_frame(index)
    extra = frame.iloc[[0]].copy()
    extra["sequence"] = "corrected-only"
    extra["abs_path"] = "raw/day1/corrected.rev1.npz"
    frame = pd.concat([frame, extra], ignore_index=True)
    frame.to_csv(index, index=False)

    assert scanned.nameable_entries() == RAW
    assert scanned.unnamed_raw_track_files() == ()


def test_a_dataset_with_no_raw_index_names_what_it_holds(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    assert ds.nameable_entries() == set()
    assert ds.unnamed_raw_track_files() == ()


def test_tags_over_scanned_entries_select_before_any_conversion(
    scanned: Dataset,
) -> None:
    csv = scanned.base_dir / "design.csv"
    csv.write_text("group,sequence,split\nday1,s1,train\nday1,s2,val\nday2,s3,train\n")

    change = import_sequence_tags(scanned, csv)

    assert change.revision is not None
    resolved = selection_tag_table(scanned, None)
    assert tagged_scope(scanned, resolved, {"split": ["train"]}).entry_pairs == {
        ("day1", "s1"),
        ("day2", "s3"),
    }
    keys = tagged_recordings(scanned, resolved, {"split": ["val"]})
    assert [(key.group, key.sequence) for key in keys] == [("day1", "s2")]


def test_a_selection_over_scanned_entries_is_saved_and_survives_conversion(
    scanned: Dataset,
) -> None:
    saved = save_selection(scanned, "design", sorted(RAW))

    add_tracks_table(scanned, "trex", track_table("day1", "s1", n_rows=4), n_rows=4)
    assert saved.entries == sorted(RAW)
    assert scanned.nameable_entries() == RAW


def test_a_selection_naming_an_unknown_entry_is_still_refused(scanned: Dataset) -> None:
    with pytest.raises(ValueError, match="not in the dataset"):
        save_selection(scanned, "ghost", [("day1", "s1"), ("day9", "s9")])


def test_a_refusal_names_the_unconverted_file_that_names_no_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_raw_track_files(ds, unnamed=["several"])

    with pytest.raises(ValueError, match=r"several\.npy.*Convert"):
        save_selection(ds, "ghost", [("g", "s")])
