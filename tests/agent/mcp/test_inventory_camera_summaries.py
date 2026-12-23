"""The camera summaries of a multi-camera dataset over ``get_inventory``.

The tool lists a sample of each summary beside its exact count, so that a large
dataset's inventory stays within the result budget. The inventory resource keeps
both lists whole.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.spec import MAX_RESULT_CHARS, GetInventoryInput, call_tool
from mosaic.agent.mcp.summaries import summarize
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from tests.helpers import (
    MediaClip,
    add_media_variant,
    add_tracks_table,
    add_tracks_variant_in_bulk,
    finish_media_variant,
    make_dataset,
    track_table,
    write_media_index,
)

if TYPE_CHECKING:
    from mosaic.agent.mcp.outputs import InventoryPage

_VARIANT = "trex.0.1-aaaaaaaaaa"
_SEQUENCES = [f"trial_{number:04d}" for number in range(400)]


def _write_two_camera_media(ds: Dataset, entries: Sequence[tuple[str, str]]) -> None:
    write_media_index(
        ds,
        [
            MediaClip(
                group=group,
                sequence=sequence,
                camera=camera,
                filename=f"{group}_{sequence}_{camera}.mp4",
                video_uuid=f"{group}-{sequence}-{camera}",
            )
            for group, sequence in entries
            for camera in ("left", "right")
        ],
    )


def _listing(ds: Dataset, **arguments: object) -> InventoryPage:
    """Answer ``get_inventory`` for *ds* and require that it is not refused."""
    backend = LocalBackend([ds.manifest_path], warm=False)
    answered = call_tool(
        backend, "get_inventory", {"dataset": ds.manifest.uuid, **arguments}
    )
    assert not isinstance(answered, ErrorEnvelope), answered.message
    from mosaic.agent.mcp.outputs import InventoryPage

    assert isinstance(answered, InventoryPage)
    return answered


@pytest.fixture(scope="module")
def large(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """400 two-camera entries, each with one tracker row of unknown camera."""
    ds = make_dataset(tmp_path_factory.mktemp("large"))
    _write_two_camera_media(ds, [("", sequence) for sequence in _SEQUENCES])
    add_tracks_variant_in_bulk(ds, _VARIANT, _SEQUENCES)
    return ds


@pytest.mark.parametrize("ref", [None, f"tracks-variant/{_VARIANT}"])
def test_a_large_multi_camera_dataset_is_answered_with_exact_counts(
    large: Dataset, ref: str | None
) -> None:
    found = _listing(large, **({} if ref is None else {"ref": ref}))

    assert len(found.model_dump_json()) <= MAX_RESULT_CHARS
    assert found.untracked_cameras_total == 800
    assert found.cameras_unknown_total == 400
    listed = [] if ref is not None else _SEQUENCES[:10]
    assert [entry.sequence for entry in found.untracked_cameras[::2]] == listed
    listed = [] if ref is not None else _SEQUENCES[:20]
    assert [entry.sequence for entry in found.cameras_unknown] == listed
    text = summarize(found)
    assert "800 untracked camera(s)" in text
    assert "400 entry(ies) with tracks of unknown camera" in text
    narrow = text.index("call again narrowed by entries")
    assert narrow < text.index("inventory resource, which lists both whole")


def test_the_inventory_resource_keeps_both_lists_whole(large: Dataset) -> None:
    backend = LocalBackend([large.manifest_path], warm=False)
    uuid = large.manifest.uuid
    assert uuid is not None

    document = backend.inventory_document(GetInventoryInput(dataset=uuid))

    assert len(document.untracked_cameras) == 800
    assert len(document.cameras_unknown) == 400


@pytest.fixture
def grouped(tmp_path: Path) -> Dataset:
    """Group ``a`` with one camera of one entry tracked, group ``b`` untracked."""
    ds = make_dataset(tmp_path)
    _write_two_camera_media(ds, [("a", "s1"), ("b", "s2")])
    add_tracks_table(ds, _VARIANT, track_table("a", "s1"), camera="left")
    return ds


@pytest.mark.parametrize(
    "selector", [{"groups": ["b"]}, {"sequences": ["s2"]}], ids=["group", "sequence"]
)
def test_a_selector_of_wholly_untracked_entries_lists_their_cameras(
    grouped: Dataset, selector: dict[str, list[str]]
) -> None:
    found = _listing(grouped, entries=selector, kinds=["tracks-variant"], status_not=[])

    assert found.untracked_cameras_total == 2
    assert [(e.group, e.sequence, e.camera) for e in found.untracked_cameras] == [
        ("b", "s2", "left"),
        ("b", "s2", "right"),
    ]
    assert [artifact.coverage.target for artifact in found.artifacts] == [0]


def test_a_selector_lists_an_entry_of_unknown_camera_with_no_table(
    grouped: Dataset,
) -> None:
    """Every camera is tracked, and no tracks table of the entry is on disk."""
    for camera in ("", "left", "right"):
        variant = f"trex.0.1-{len(camera):010d}"
        add_tracks_table(grouped, variant, track_table("b", "s2"), camera=camera)
        for table in (grouped.get_root("tracks") / variant).glob("*.parquet"):
            table.unlink()

    found = _listing(grouped, entries={"groups": ["b"]}, kinds=["tracks-variant"])

    assert found.untracked_cameras_total == 0
    assert [entry.sequence for entry in found.cameras_unknown] == ["s2"]


def test_a_selector_narrows_a_media_variant_over_untracked_entries(
    grouped: Dataset,
) -> None:
    """The variant holds one of the two cameras of an entry with no tracks."""
    run_id = "preprocess.0.1-aaaaaaaaaa"
    _ = add_media_variant(grouped, run_id, "s2", group="b", camera="left")
    finish_media_variant(grouped, run_id)

    found = _listing(
        grouped, entries={"groups": ["b"]}, kinds=["media-variant"], status_not=[]
    )

    [variant] = found.artifacts
    assert (variant.coverage.covered, variant.coverage.target) == (1, 2)
    assert variant.status == "partial"


def test_a_selector_naming_no_entry_reads_nothing(grouped: Dataset) -> None:
    found = _listing(
        grouped,
        entries={"groups": ["absent"]},
        kinds=["tracks-variant"],
        status_not=[],
    )

    assert [artifact.coverage.target for artifact in found.artifacts] == [0]
    assert (found.errors, found.untracked_cameras) == ((), ())
    assert (found.untracked_cameras_total, found.cameras_unknown_total) == (0, 0)


def test_a_dataset_without_multi_camera_entries_says_nothing_of_cameras(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(ds, ["s"])

    found = _listing(ds)

    assert (found.untracked_cameras_total, found.cameras_unknown_total) == (0, 0)
    assert "camera" not in summarize(found)
