"""Stores without a sync uuid whose serials a declared camera set joins.

The recording ``rec`` has one store per camera, named ``rec.<serial>`` or kept as
``rec`` in a folder of its camera. The cameras ``A`` and ``B`` are one set.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
import yaml

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaDivision, MediaScanSource
from mosaic.core.media.store_division import DivisionRefused
from mosaic.core.pipeline.media_index import MediaIndexScope, StoreGroupingError
from tests.helpers import (
    MOTIF_SYNC_UUID,
    MakeStore,
    add_tracks_table,
    make_dataset,
    track_table,
)

PAIR = (("A", "B"),)
DIVISION = MediaDivision(frames=10)
REC_IN_TWO_CAMERAS = [("", "rec", "A", "0"), ("", "rec", "B", "0")]
"""The group, sequence, camera and order of the two stores of ``rec``."""


def media_dataset(base: Path) -> Dataset:
    """A dataset at *base* with the roots that a media scan reads and writes."""
    return make_dataset(base, roots=("media_raw", "media", "tracks"))


def motif_store(
    make_imgstore: MakeStore,
    store: Path,
    serial: str,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Write the store *store* of camera *serial*, without a sync uuid."""
    extra: dict[str, object] = {"camera_serial": serial} if serial else {}
    extra.update(metadata or {})
    _ = make_imgstore(name=store.name, parent=store.parent, extra_metadata=extra)
    return store


def pair_in_one_folder(make_imgstore: MakeStore, folder: Path) -> tuple[Path, Path]:
    """Write ``rec.A`` and ``rec.B`` in *folder*."""
    return (
        motif_store(make_imgstore, folder / "rec.A", "A"),
        motif_store(make_imgstore, folder / "rec.B", "B"),
    )


def pair_in_two_folders(make_imgstore: MakeStore, folder: Path) -> tuple[Path, Path]:
    """Write ``camA/rec`` and ``camB/rec`` below *folder*."""
    return (
        motif_store(make_imgstore, folder / "camA" / "rec", "A"),
        motif_store(make_imgstore, folder / "camB" / "rec", "B"),
    )


def declare(
    dataset: Dataset,
    path: Path,
    *,
    camera_sets: tuple[tuple[str, ...], ...] = (),
    division: MediaDivision | None = None,
) -> None:
    """Declare *path* a media source of *dataset*, named by its folder."""
    dataset.add_scan_source(
        MediaScanSource(
            id=path.name, path=str(path), camera_sets=camera_sets, division=division
        )
    )


def placed(dataset: Dataset) -> list[tuple[str, str, str, str]]:
    """Each media row's group, sequence, camera and order, sorted."""
    return sorted(
        (row["group"], row["sequence"], row["camera"], row["video_order"])
        for row in dataset.read_media_index()
    )


def index_bytes(dataset: Dataset) -> bytes:
    """The media index of *dataset*."""
    return (dataset.get_root("media_raw") / "index.csv").read_bytes()


# --- grouping -------------------------------------------------------------------


def test_the_stores_of_a_set_are_the_cameras_of_one_entry(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = pair_in_one_folder(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)

    _ = dataset.scan_media()

    assert placed(dataset) == REC_IN_TWO_CAMERAS
    rows = dataset.read_media_index()
    assert {row["sync_uuid"] for row in rows} == {""}
    assert [row["camera_serial"] for row in rows] == ["A", "B"]


@pytest.mark.parametrize("ad_hoc", [False, True])
def test_a_set_declared_on_one_source_joins_the_stores_of_another(
    tmp_path: Path,
    make_imgstore: MakeStore,
    ad_hoc: bool,
) -> None:
    """``index_media`` reads the declared sets as a scan of the sources does."""
    first = motif_store(make_imgstore, tmp_path / "first" / "rec.A", "A").parent
    second = motif_store(make_imgstore, tmp_path / "second" / "rec.B", "B").parent
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, first)
    declare(dataset, second, camera_sets=PAIR)

    _ = dataset.index_media([first, second]) if ad_hoc else dataset.scan_media()

    assert placed(dataset) == REC_IN_TWO_CAMERAS


def test_one_scan_per_camera_writes_the_rows_of_one_scan_of_both(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = pair_in_two_folders(make_imgstore, stores)
    together = media_dataset(tmp_path / "together")
    apart = media_dataset(tmp_path / "apart")
    for dataset in (together, apart):
        declare(dataset, stores / "camA", camera_sets=PAIR)
        declare(dataset, stores / "camB")

    _ = together.scan_media()
    _ = apart.scan_media(only=["camA"])
    first = placed(apart)
    _ = apart.scan_media(only=["camB"])

    assert first == REC_IN_TWO_CAMERAS[:1]
    assert placed(together) == REC_IN_TWO_CAMERAS
    assert apart.read_media_index() == together.read_media_index()


def test_without_a_set_each_store_is_an_entry(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = pair_in_one_folder(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores)

    _ = dataset.scan_media()

    assert [sequence for _, sequence, *_ in placed(dataset)] == ["rec.A", "rec.B"]


@pytest.mark.parametrize(("serials", "advised"), [("AB", True), ("AA", False)])
def test_without_a_set_two_stores_of_one_name_are_refused(
    tmp_path: Path,
    make_imgstore: MakeStore,
    serials: str,
    advised: bool,
) -> None:
    """The refusal names ``camera_sets`` for stores of distinct serials alone."""
    stores = tmp_path / "stores"
    for folder, serial in zip(("cam1", "cam2"), serials, strict=True):
        _ = motif_store(make_imgstore, stores / folder / "rec", serial)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores)

    with pytest.raises(StoreGroupingError, match="cam1/rec.*cam2/rec") as refused:
        _ = dataset.scan_media()

    assert ("camera_sets" in str(refused.value)) is advised
    assert dataset.read_media_index() == []


def a_copy(make_imgstore: MakeStore, stores: Path) -> None:
    """Add a copy of ``rec.A`` beside the pair."""
    first, _ = pair_in_one_folder(make_imgstore, stores)
    _ = shutil.copytree(first, stores / "copy" / "rec.A")


def a_store_of_another_set(make_imgstore: MakeStore, stores: Path) -> None:
    """Add a store of camera ``C`` beside the pair."""
    _ = pair_in_one_folder(make_imgstore, stores)
    _ = motif_store(make_imgstore, stores / "rec.C", "C")


def a_synchronized_store(make_imgstore: MakeStore, stores: Path) -> None:
    """Write the store of ``A`` with a sync uuid and the store of ``B`` without."""
    synchronized = {
        "synchronizationuuid": MOTIF_SYNC_UUID,
        "synchronization": "framenumber",
    }
    _ = motif_store(make_imgstore, stores / "rec.A", "A", synchronized)
    _ = motif_store(make_imgstore, stores / "rec.B", "B")


@pytest.mark.parametrize(
    "write", [a_copy, a_store_of_another_set, a_synchronized_store]
)
def test_stores_that_no_one_set_joins_are_refused(
    tmp_path: Path,
    make_imgstore: MakeStore,
    write: Callable[[MakeStore, Path], None],
) -> None:
    stores = tmp_path / "stores"
    write(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=(("A", "B"), ("C", "D")))

    with pytest.raises(StoreGroupingError, match=r"derive the entry \('', 'rec'\)"):
        _ = dataset.scan_media()

    assert dataset.read_media_index() == []


def test_a_store_that_declares_no_synchronization_joins_its_set(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    """Its sync uuid names no recording that it shares."""
    stores = tmp_path / "stores"
    alone = {"synchronizationuuid": MOTIF_SYNC_UUID, "synchronization": "none"}
    _ = motif_store(make_imgstore, stores / "rec.A", "A", alone)
    _ = motif_store(make_imgstore, stores / "rec.B", "B")
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)

    _ = dataset.scan_media()

    assert placed(dataset) == REC_IN_TWO_CAMERAS
    assert {row["sync_uuid"] for row in dataset.read_media_index()} == {""}


def test_a_store_without_a_serial_keeps_its_own_entry(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = motif_store(make_imgstore, stores / "rec.A", "")
    _ = motif_store(make_imgstore, stores / "rec.B", "B")
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)

    _ = dataset.scan_media()

    assert placed(dataset) == [("", "rec", "B", "0"), ("", "rec.A", "", "0")]


def test_a_tracks_entry_of_the_shared_name_gives_both_cameras_its_group(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = pair_in_one_folder(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    add_tracks_table(dataset, "v1", track_table("tank", "rec", n_rows=10))
    declare(dataset, stores, camera_sets=PAIR)

    _ = dataset.scan_media()

    assert placed(dataset) == [("tank", "rec", "A", "0"), ("tank", "rec", "B", "0")]


@pytest.mark.parametrize("in_two_scans", [False, True])
@pytest.mark.parametrize(
    ("names", "camera_sets", "advised"),
    [
        (("rec_1.A", "rec_2.B"), PAIR, False),
        (("rec_1.A", "rec_2.B"), (), False),
        (("rec.A", "rec.B"), (), True),
    ],
)
def test_two_recordings_that_a_prefix_gives_one_entry_are_refused(
    tmp_path: Path,
    make_imgstore: MakeStore,
    names: tuple[str, str],
    camera_sets: tuple[tuple[str, ...], ...],
    advised: bool,
    in_two_scans: bool,
) -> None:
    """The refusal names ``camera_sets`` only where a set would join the stores."""
    folders = [
        motif_store(make_imgstore, tmp_path / f"cam{name[-1]}" / name, name[-1]).parent
        for name in names
    ]
    dataset = media_dataset(tmp_path / "dataset")
    add_tracks_table(dataset, "v1", track_table("tank", "rec", n_rows=10))
    declare(dataset, tmp_path / "elsewhere", camera_sets=camera_sets)
    if in_two_scans:
        _ = dataset.index_media(folders[:1], sequence_match_mode="prefix")
    before = dataset.read_media_index()
    searched = folders[1:] if in_two_scans else folders

    with pytest.raises(StoreGroupingError, match="'tank', 'rec'") as refused:
        _ = dataset.index_media(searched, sequence_match_mode="prefix")

    assert ("camera_sets" in str(refused.value)) is advised
    assert len(before) == int(in_two_scans)
    assert dataset.read_media_index() == before


# --- scopes ---------------------------------------------------------------------


def write_scope(dataset: Dataset, directory: Path) -> None:
    """Assign everything under *directory* to the entry ``g``, ``s``."""
    _ = dataset.write_media_index(
        [MediaIndexScope(directory=directory, group="g", sequence="s")]
    )


def test_a_scope_over_the_stores_of_a_set_writes_their_cameras(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    """Two stores of one camera are its clips."""
    stores = tmp_path / "stores"
    _ = pair_in_one_folder(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, tmp_path / "elsewhere", camera_sets=PAIR)

    write_scope(dataset, stores)
    two_stores = placed(dataset)
    _ = motif_store(make_imgstore, stores / "rec_2.A", "A")
    write_scope(dataset, stores)

    assert two_stores == [("g", "s", "A", "0"), ("g", "s", "B", "0")]
    assert placed(dataset) == [
        ("g", "s", "A", "0"),
        ("g", "s", "A", "1"),
        ("g", "s", "B", "0"),
    ]


def test_a_scope_over_a_serial_outside_the_set_is_refused(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    a_store_of_another_set(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=(("A", "B"), ("C", "D")))

    with pytest.raises(StoreGroupingError, match="'A', 'B', 'C'"):
        write_scope(dataset, stores)

    assert dataset.read_media_index() == []


# --- a set that is removed --------------------------------------------------------


def remove_set(dataset: Dataset, stores: Path) -> None:
    """Declare *stores* again without a camera set."""
    _ = dataset.remove_scan_source("media", stores.name)
    declare(dataset, stores)


def test_a_removed_set_leaves_the_stores_of_one_name_in_their_entry(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    _ = pair_in_two_folders(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)
    _ = dataset.scan_media()
    before = index_bytes(dataset)
    remove_set(dataset, stores)

    _ = dataset.scan_media()

    assert index_bytes(dataset) == before
    assert placed(dataset) == REC_IN_TWO_CAMERAS


def test_a_removed_set_does_not_stop_a_scan_of_stores_named_by_their_serial(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = tmp_path / "stores"
    pair = pair_in_one_folder(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)
    _ = dataset.scan_media()
    remove_set(dataset, stores)

    _ = dataset.scan_media()

    cameras = {row["abs_path"]: row["camera"] for row in dataset.read_media_index()}
    assert cameras == {str(pair[0].resolve()): "A", str(pair[1].resolve()): "B"}


@pytest.mark.parametrize("write_pair", [pair_in_one_folder, pair_in_two_folders])
def test_a_third_store_does_not_join_the_entry_of_a_removed_set(
    tmp_path: Path,
    make_imgstore: MakeStore,
    write_pair: Callable[[MakeStore, Path], tuple[Path, Path]],
) -> None:
    stores = tmp_path / "stores"
    _ = write_pair(make_imgstore, stores)
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR)
    _ = dataset.scan_media()
    remove_set(dataset, stores)
    before = index_bytes(dataset)
    third = motif_store(make_imgstore, tmp_path / "third" / "rec", "C")

    with pytest.raises(StoreGroupingError, match="third/rec"):
        _ = dataset.index_media([third.parent])

    assert index_bytes(dataset) == before


def test_two_indexed_stores_of_one_camera_are_not_the_cameras_of_an_entry(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    """A caller made them clips, and a scan that derives them again cannot."""
    stores = tmp_path / "stores"
    for folder in ("part1", "part2"):
        _ = motif_store(make_imgstore, stores / folder / "rec", "A")
    dataset = media_dataset(tmp_path / "dataset")
    _ = dataset.write_media_index(
        [MediaIndexScope(directory=stores, group="", sequence="rec")]
    )
    before = index_bytes(dataset)

    with pytest.raises(StoreGroupingError, match="part1/rec.*part2/rec"):
        _ = dataset.index_media([stores], reassign=True)

    assert index_bytes(dataset) == before


@pytest.mark.parametrize("ad_hoc", [True, False])
def test_a_scan_that_takes_the_cameras_of_two_stores_away_is_refused(
    tmp_path: Path, make_imgstore: MakeStore, ad_hoc: bool
) -> None:
    """Their scopes named the cameras, which a store without a serial cannot."""
    stores = tmp_path / "stores"
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores)
    _ = dataset.write_media_index(
        [
            MediaIndexScope(
                directory=motif_store(make_imgstore, stores / folder / "rec", ""),
                group="",
                sequence="rec",
                camera=camera,
            )
            for folder, camera in (("camTop", "top"), ("camSide", "side"))
        ]
    )
    before = index_bytes(dataset)
    assert placed(dataset) == [("", "rec", "side", "0"), ("", "rec", "top", "0")]

    with pytest.raises(StoreGroupingError, match="camSide/rec.*camTop/rec"):
        if ad_hoc:
            _ = dataset.index_media([stores], reassign=True)
        else:
            _ = dataset.scan_media(reassign=True)

    assert index_bytes(dataset) == before


def test_a_scan_that_makes_two_clips_two_cameras_is_refused(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    """The stores were clips of one camera before their metadata named serials."""
    stores = tmp_path / "stores"
    pair = [
        motif_store(make_imgstore, stores / folder / "rec", "")
        for folder in ("part1", "part2")
    ]
    dataset = media_dataset(tmp_path / "dataset")
    _ = dataset.write_media_index(
        [MediaIndexScope(directory=stores, group="", sequence="rec")]
    )
    assert placed(dataset) == [("", "rec", "", "0"), ("", "rec", "", "1")]
    before = index_bytes(dataset)
    for store, serial in zip(pair, "AB", strict=True):
        metadata = store / "metadata.yaml"
        named = {**yaml.safe_load(metadata.read_text()), "camera_serial": serial}
        _ = metadata.write_text(yaml.safe_dump(named))

    with pytest.raises(StoreGroupingError, match="part1/rec.*part2/rec"):
        _ = dataset.index_media([stores], reassign=True)

    assert index_bytes(dataset) == before


# --- division -------------------------------------------------------------------


def dividable_store(make_imgstore: MakeStore, store: Path, serial: str) -> None:
    """Write a store that :data:`DIVISION` cuts in two, of 12 frames at 4 fps."""
    _ = make_imgstore(
        name=store.name,
        parent=store.parent,
        fps=4.0,
        extra_metadata={"camera_serial": serial},
    )


@pytest.mark.parametrize("names", [("rec.A", "rec.B"), ("rec.A",)])
@pytest.mark.parametrize("by_scope", [True, False])
def test_a_store_of_a_set_is_not_divided(
    tmp_path: Path,
    make_imgstore: MakeStore,
    names: Sequence[str],
    by_scope: bool,
) -> None:
    """Also when the store is the only one of its set."""
    stores = tmp_path / "stores"
    for name in names:
        dividable_store(make_imgstore, stores / name, name[-1])
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, stores, camera_sets=PAIR, division=None if by_scope else DIVISION)
    scope = MediaIndexScope(
        directory=stores / "rec.A", group="", sequence="", division=DIVISION
    )

    with pytest.raises(DivisionRefused, match=r"camera set \['A', 'B'\]") as refused:
        _ = dataset.write_media_index([scope]) if by_scope else dataset.scan_media()

    assert refused.value.reason == "synchronized_store"
    assert dataset.read_media_index() == []


def test_a_dividing_source_that_finds_a_store_of_a_set_indexes_nothing(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    dividing = tmp_path / "dividing"
    dividable_store(make_imgstore, dividing / "alone", "X")
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, dividing, camera_sets=PAIR, division=DIVISION)
    _ = dataset.scan_media()
    before = index_bytes(dataset)
    dividable_store(make_imgstore, dividing / "other", "X")
    dividable_store(make_imgstore, dividing / "rec.A", "A")

    with pytest.raises(DivisionRefused) as refused:
        _ = dataset.scan_media()

    assert refused.value.reason == "synchronized_store"
    assert index_bytes(dataset) == before


def test_a_set_in_a_source_without_a_division_is_indexed_beside_a_dividing_one(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    whole = tmp_path / "whole"
    _ = pair_in_one_folder(make_imgstore, whole)
    dividing = tmp_path / "dividing"
    dividable_store(make_imgstore, dividing / "alone", "X")
    dataset = media_dataset(tmp_path / "dataset")
    declare(dataset, whole, camera_sets=PAIR)
    declare(dataset, dividing, division=DIVISION)

    _ = dataset.scan_media()

    rows = dataset.read_media_index()
    divided = [row for row in rows if row["division_rule"]]
    assert {row["camera_serial"] for row in divided} == {"X"}
    assert [int(row["frame_count"]) for row in divided] == [10, 2]
    assert [
        (row["sequence"], row["camera"]) for row in rows if not row["division_rule"]
    ] == [("rec", "A"), ("rec", "B")]
