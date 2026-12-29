"""``recorded_rows`` names every entry that the variant's own tracks index rows.

The tracker bridge reuses a published table only for an entry that has a row, so
the answer tells an entry without a row apart from one whose row does not
establish a first frame. It also says whether the entry's media changed since the
row was written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.tracks_index import (
    RecordedRow,
    media_composition_for,
    read_tracks_index,
    recorded_rows,
    tracks_index_path,
    tracks_rows,
)
from mosaic.tracking.common.bridge import tracks_table_path

from tests.helpers import (
    add_tracks_table,
    make_dataset,
    track_table,
    write_media_index,
)

_VARIANT = "trex.0.1-aaaaaaaaaa"


def test_an_entry_with_a_row_records_its_first_frame(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, _VARIANT, track_table("g", "s1"), first_frame=3)

    assert recorded_rows(ds, _VARIANT) == {("g", "s1"): RecordedRow(first_frame=3)}


def test_a_row_without_a_first_frame_is_recorded_as_none(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, _VARIANT, track_table("g", "s1"))

    assert recorded_rows(ds, _VARIANT) == {("g", "s1"): RecordedRow(first_frame=None)}


def test_an_entry_with_an_empty_group_is_found_by_its_blank_group(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, _VARIANT, track_table("", "s1"), first_frame=0)

    assert recorded_rows(ds, _VARIANT) == {("", "s1"): RecordedRow(first_frame=0)}


def test_another_variants_rows_are_left_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, "trex.0.1-bbbbbbbbbb", track_table("g", "s1"), first_frame=1)

    assert recorded_rows(ds, _VARIANT) == {}


def test_a_table_on_disk_without_a_row_is_left_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = tracks_table_path(ds, _VARIANT, "g__s1")
    path.parent.mkdir(parents=True)
    track_table("g", "s1").to_parquet(path)

    assert recorded_rows(ds, _VARIANT) == {}


def test_a_row_of_a_linked_dataset_is_left_out(tmp_path: Path) -> None:
    """The linked row records a table in the linked dataset, not the own variant's."""
    library = make_dataset(tmp_path / "library", name="library")
    add_tracks_table(library, _VARIANT, track_table("g", "s1"), first_frame=3)
    project = make_dataset(tmp_path / "project", name="project")
    _ = project.add_link(
        DatasetLink(id="library", path="../library", provides=("tracks",))
    )
    assert len(tracks_rows(project)) == 1, "the merged read shows the linked row"

    assert recorded_rows(project, _VARIANT) == {}


@pytest.mark.parametrize(
    ("recorded", "current", "changed"),
    [
        ("uid-a", "uid-b", True),
        ("uid-a", "uid-a", False),
        ("", "uid-b", False),
        ("uid-a", "", False),
    ],
    ids=["replaced", "same", "unrecorded", "unidentified-now"],
)
def test_a_row_says_whether_its_media_changed(
    tmp_path: Path, recorded: str, current: str, changed: bool
) -> None:
    """An unknown media on either side is not a change."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, ["s1"], uids={"s1": recorded})
    add_tracks_table(ds, _VARIANT, track_table("", "s1"), first_frame=0)
    index = read_tracks_index(ds)
    index["consumed_media_composition"] = media_composition_for(ds, "", "s1")
    index.to_csv(tracks_index_path(ds), index=False)

    write_media_index(ds, ["s1"], uids={"s1": current})

    row = recorded_rows(ds, _VARIANT)[("", "s1")]
    assert row == RecordedRow(first_frame=0, media_changed=changed)
