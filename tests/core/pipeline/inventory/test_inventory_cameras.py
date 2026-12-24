"""Which cameras of a multi-camera entry an inventory reads as tracked.

An entry that the media index lists with several cameras is tracked per camera. The
inventory lists each camera that no tracker or ``infer-*`` row names, and each entry
that holds such a row with a blank camera, resolved once every camera of the entry is
tracked by the recipe of the blank row.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import CameraEntry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline import tracks_index as tracks_index_module
from mosaic.core.pipeline.inventory import (
    CamerasUnknown,
    DatasetInventory,
    InventoryCache,
    TracksVariantRef,
    inventory,
    inventory_wire,
)
from mosaic.core.pipeline.inventory import cameras as cameras_module
from mosaic.core.pipeline.inventory import scan as scan_module
from mosaic.core.pipeline.inventory.cameras import resolved_pairs
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    recipe_without_camera,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking import dataset_inventory
from tests.helpers import (
    TRACKER_RUNS,
    MediaClip,
    add_tracks_table,
    copy_of,
    install_fake_pose_inference,
    make_dataset,
    track_table,
    tree_snapshot,
    write_media_index,
)

_CONVERSION = "convert-trex_npz.0.2-aaaaaaaaaa"
_RESAMPLED = "resample-tracks.0.1-bbbbbbbbbb"


def _clips(*entries: tuple[str, str, Sequence[str]]) -> list[MediaClip]:
    return [
        MediaClip(
            group=group,
            sequence=sequence,
            camera=camera,
            filename=f"{group}_{sequence}_{camera}.mp4",
            video_uuid=f"{group}-{sequence}-{camera}",
        )
        for group, sequence, cameras in entries
        for camera in cameras
    ]


def _dataset(base: Path, *entries: tuple[str, str, Sequence[str]]) -> Dataset:
    ds = make_dataset(base)
    write_media_index(ds, _clips(*entries))
    return ds


def _two_cameras(base: Path) -> Dataset:
    return _dataset(base, ("g", "s", ("left", "right")))


def _variant(
    ds: Dataset,
    producer: str,
    *entries: tuple[str, str],
    camera: str = "",
    settings: dict[str, object] | None = None,
    version: str = "0.1",
    row_camera: str | None = None,
) -> str:
    """Record a variant of *producer* as its run does, one row per entry."""
    payload: dict[str, object] = {"threshold": 1} if settings is None else settings
    if camera:
        payload = {**payload, "camera": camera}
    run_id = tracks_run_id(producer, version, payload)
    _ = write_tracks_variant(ds.get_root("tracks"), run_id, producer, version, payload)
    for group, sequence in entries:
        add_tracks_table(
            ds,
            run_id,
            track_table(group, sequence),
            camera=camera if row_camera is None else row_camera,
        )
    return run_id


def _cameras(found: DatasetInventory) -> list[CameraEntry]:
    return sorted(found.untracked_cameras)


# --- untracked cameras ----------------------------------------------------------


def test_a_tracked_camera_leaves_the_other_listed(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path)
    _ = _variant(ds, "trex", ("g", "s"), camera="left")

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "right")]
    assert found.cameras_unknown == ()


@pytest.mark.parametrize("producer", [_CONVERSION, _RESAMPLED])
def test_a_row_of_no_tracker_tracks_no_camera(tmp_path: Path, producer: str) -> None:
    """A conversion or a derived op is no tracker, whatever camera its row names."""
    ds = _two_cameras(tmp_path)
    add_tracks_table(ds, producer, track_table("g", "s"), camera="left")

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "left"), ("g", "s", "right")]
    assert found.cameras_unknown == ()


def test_single_camera_and_nameless_entries_are_in_neither_summary(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, ("g", "solo", ("",)), ("", "", ("left", "right")))
    _ = _variant(ds, "trex", ("g", "solo"))

    found = inventory(ds)

    assert found.untracked_cameras == frozenset()
    assert found.cameras_unknown == ()
    assert resolved_pairs(ds) == frozenset()


def test_an_unlabeled_row_names_no_producer_and_tracks_nothing(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path)
    add_tracks_table(ds, "", track_table("g", "s"))

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "left"), ("g", "s", "right")]
    assert found.cameras_unknown == ()


def test_a_dataset_with_no_tracks_index_lists_every_camera(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path)

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "left"), ("g", "s", "right")]
    assert not (ds.get_root("tracks") / "index.csv").exists()


@pytest.mark.parametrize("tracked", [False, True])
def test_a_dataset_with_no_media_index_has_empty_summaries(
    tmp_path: Path, tracked: bool
) -> None:
    ds = make_dataset(tmp_path)
    if tracked:
        _ = _variant(ds, "trex", ("g", "s"))

    found = inventory(ds)

    assert found.untracked_cameras == frozenset()
    assert found.cameras_unknown == ()
    assert found.errors == ()
    assert resolved_pairs(ds) == frozenset()


def test_an_unreadable_media_index_is_an_error_of_the_tracks_kind(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path)
    index = ds.get_root(ds.resolve_media_root()) / "index.csv"
    _ = index.write_bytes(b"\xff\xfe\x00\x81")

    found = inventory(ds, kinds=["tracks-variant"])

    assert found.untracked_cameras == frozenset()
    [error] = found.errors
    assert error.startswith("tracks-variant: ")


def test_entries_that_share_one_entry_key_are_judged_apart(tmp_path: Path) -> None:
    ds = _dataset(
        tmp_path, ("a", "b__c", ("left", "right")), ("a__b", "c", ("left", "right"))
    )
    _ = _variant(ds, "trex", ("a", "b__c"), camera="left")

    assert _cameras(inventory(ds)) == [
        ("a", "b__c", "right"),
        ("a__b", "c", "left"),
        ("a__b", "c", "right"),
    ]


# --- cameras unknown ------------------------------------------------------------


@pytest.mark.parametrize("producer", ["trex", "infer-pose"])
def test_a_blank_row_is_resolved_once_every_camera_has_its_recipe(
    tmp_path: Path, producer: str
) -> None:
    ds = _two_cameras(tmp_path)
    blank = _variant(ds, producer, ("g", "s"))

    [unknown] = inventory(ds).cameras_unknown
    assert unknown == CamerasUnknown("g", "s", (blank,), resolved=False)
    assert _cameras(inventory(ds)) == [("g", "s", "left"), ("g", "s", "right")]

    _ = _variant(ds, producer, ("g", "s"), camera="left")
    [unknown] = inventory(ds).cameras_unknown
    assert not unknown.resolved
    assert resolved_pairs(ds) == frozenset()

    _ = _variant(ds, producer, ("g", "s"), camera="right")
    found = inventory(ds)
    assert found.cameras_unknown == (CamerasUnknown("g", "s", (blank,), resolved=True),)
    assert found.untracked_cameras == frozenset()
    assert resolved_pairs(ds) == {(blank, "g", "s")}


@pytest.mark.parametrize(
    ("settings", "version"), [({"threshold": 2}, "0.1"), (None, "0.2")]
)
def test_another_recipe_of_one_camera_does_not_resolve(
    tmp_path: Path, settings: dict[str, object] | None, version: str
) -> None:
    ds = _two_cameras(tmp_path)
    _ = _variant(ds, "trex", ("g", "s"))
    _ = _variant(ds, "trex", ("g", "s"), camera="left")
    _ = _variant(
        ds, "trex", ("g", "s"), camera="right", settings=settings, version=version
    )

    found = inventory(ds)

    assert [unknown.resolved for unknown in found.cameras_unknown] == [False]
    assert found.untracked_cameras == frozenset()


def test_two_blank_recipes_are_judged_one_by_one(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path)
    again = _variant(ds, "trex", ("g", "s"))
    other = _variant(ds, "trex", ("g", "s"), settings={"threshold": 2})
    for camera in ("left", "right"):
        _ = _variant(ds, "trex", ("g", "s"), camera=camera)

    found = inventory(ds)

    assert resolved_pairs(ds) == {(again, "g", "s")}
    assert found.cameras_unknown == (
        CamerasUnknown("g", "s", tuple(sorted((again, other))), resolved=False),
    )


@pytest.mark.parametrize("broken", ["blank", "right"])
@pytest.mark.parametrize("damage", ["missing", "garbage", "not-text"])
def test_an_unreadable_record_is_no_recipe(
    tmp_path: Path, broken: str, damage: str
) -> None:
    ds = _two_cameras(tmp_path)
    runs = {"blank": _variant(ds, "trex", ("g", "s"))}
    for camera in ("left", "right"):
        runs[camera] = _variant(ds, "trex", ("g", "s"), camera=camera)
    record = ds.get_root("tracks") / runs[broken] / "params.json"
    if damage == "missing":
        record.unlink()
    else:
        _ = record.write_bytes(b"{" if damage == "garbage" else b"\xff\xfe\x81")

    [unknown] = inventory(ds).cameras_unknown

    assert not unknown.resolved
    assert resolved_pairs(ds) == frozenset()


def test_a_row_of_a_camera_no_longer_indexed_covers_nothing(tmp_path: Path) -> None:
    ds = _two_cameras(tmp_path)
    _ = _variant(ds, "trex", ("g", "s"))
    _ = _variant(ds, "trex", ("g", "s"), camera="left")
    _ = _variant(ds, "trex", ("g", "s"), camera="center")

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "right")]
    assert [unknown.resolved for unknown in found.cameras_unknown] == [False]


def test_an_entry_with_an_unnamed_camera_is_never_resolved(tmp_path: Path) -> None:
    """A blank cell is unknown, so it never names the camera that has no name."""
    ds = _dataset(tmp_path, ("g", "s", ("", "right")))
    blank = _variant(ds, "trex", ("g", "s"))
    _ = _variant(ds, "trex", ("g", "s"), camera="right")

    found = inventory(ds)

    assert _cameras(found) == [("g", "s", "")]
    assert found.cameras_unknown == (
        CamerasUnknown("g", "s", (blank,), resolved=False),
    )


def test_the_recipe_is_the_producer_its_version_and_every_term_but_the_camera(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path)
    run_id = _variant(ds, "trex", ("g", "s"), camera="left", version="0.3")
    sidecar = read_tracks_variant(ds.get_root("tracks"), run_id)
    assert sidecar is not None

    assert recipe_without_camera(run_id, sidecar) == ("trex", "0.3", {"threshold": 1})
    assert recipe_without_camera("legacy", sidecar) is None


# --- the producers' own rows ----------------------------------------------------


def _producer(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, JsonValue]:
    if name != "infer-pose":
        _ = TRACKER_RUNS[name][0](monkeypatch)
        return TRACKER_RUNS[name][1](tmp_path)
    _ = install_fake_pose_inference(monkeypatch)
    model = tmp_path / "m.pt"
    _ = model.write_bytes(b"weights")
    return {"model": str(model)}


@pytest.mark.parametrize("producer", [*sorted(TRACKER_RUNS), "infer-pose"])
def test_a_producer_s_own_per_camera_runs_resolve_its_blank_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, producer: str
) -> None:
    """The entry is tracked while it has one camera, and then gains a second."""
    params = _producer(producer, tmp_path, monkeypatch)
    ds = _dataset(tmp_path / "ds", ("", "s", ("left",)))
    _ = run_op(ds, producer, params)
    write_media_index(ds, _clips(("", "s", ("left", "right"))))

    [unknown] = dataset_inventory(ds).cameras_unknown
    assert not unknown.resolved

    for camera in ("left", "right"):
        _ = run_op(ds, producer, {**params, "camera": camera})
    found = dataset_inventory(ds)

    assert [u.resolved for u in found.cameras_unknown] == [True]
    assert found.untracked_cameras == frozenset()
    cameras = sorted(record.camera for record in found.of_kind("tracks-variant"))
    assert cameras == ["", "left", "right"]
    tracked = found.of_kind("tracker-run")
    if producer != "infer-pose":
        assert sorted(record.camera for record in tracked) == ["", "left", "right"]


# --- a record's camera ----------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (("left", "left"), "left"),
        (("left", "right"), ""),
        (("left", ""), ""),
        (("", ""), ""),
    ],
)
def test_a_variant_s_camera_is_the_one_that_every_row_names(
    tmp_path: Path, rows: tuple[str, str], expected: str
) -> None:
    ds = _dataset(
        tmp_path, ("g", "a", ("left", "right")), ("g", "b", ("left", "right"))
    )
    for sequence, camera in zip(("a", "b"), rows, strict=True):
        add_tracks_table(ds, _RESAMPLED, track_table("g", sequence), camera=camera)

    record = inventory(ds).record(TracksVariantRef(run_id=_RESAMPLED))

    assert record is not None
    assert record.camera == expected


# --- linked datasets ------------------------------------------------------------


def _linked_pair(tmp_path: Path) -> tuple[Dataset, Dataset]:
    source = _two_cameras(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", provides=("tracks",))
    write_media_index(copy, _clips(("g", "s", ("left", "right"))))
    return source, copy


def test_a_linked_row_tracks_its_camera_and_resolves_nothing(tmp_path: Path) -> None:
    source, copy = _linked_pair(tmp_path)
    for camera in ("left", "right"):
        _ = _variant(source, "trex", ("g", "s"), camera=camera)
    blank = _variant(copy, "trex", ("g", "s"))

    found = inventory(copy)

    assert found.untracked_cameras == frozenset()
    assert found.cameras_unknown == (
        CamerasUnknown("g", "s", (blank,), resolved=False),
    )
    assert resolved_pairs(copy) == frozenset()


def test_a_linked_blank_row_is_not_listed_as_unknown(tmp_path: Path) -> None:
    source, copy = _linked_pair(tmp_path)
    _ = _variant(source, "trex", ("g", "s"))

    found = inventory(copy)

    assert found.cameras_unknown == ()
    assert _cameras(found) == [("g", "s", "left"), ("g", "s", "right")]


def test_an_own_row_shadows_a_linked_row_of_its_variant(tmp_path: Path) -> None:
    """The record names no camera, so the own blank row hides the linked cell."""
    source, copy = _linked_pair(tmp_path)
    run_id = _variant(source, "trex", ("g", "s"), row_camera="left")
    add_tracks_table(copy, run_id, track_table("g", "s"))

    assert _cameras(inventory(copy)) == [("g", "s", "left"), ("g", "s", "right")]


@pytest.mark.parametrize(("linked", "expected"), [("right", ""), ("left", "left")])
def test_a_variant_held_with_a_link_names_the_camera_of_every_part(
    tmp_path: Path, linked: str, expected: str
) -> None:
    source = _two_cameras(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", provides=("tracks",))
    add_tracks_table(source, _RESAMPLED, track_table("g", "other"), camera=linked)
    add_tracks_table(copy, _RESAMPLED, track_table("g", "s"), camera="left")

    record = inventory(copy).record(TracksVariantRef(run_id=_RESAMPLED))

    assert record is not None
    assert record.camera == expected


# --- scope and kinds ------------------------------------------------------------


def _two_entries(tmp_path: Path) -> Dataset:
    ds = _dataset(
        tmp_path, ("g", "a", ("left", "right")), ("h", "b", ("left", "right"))
    )
    _ = _variant(ds, "trex", ("g", "a"), ("h", "b"))
    return ds


@pytest.mark.parametrize(
    "scope", [Scope(entries=[("g", "a")]), Scope(groups=["g"])], ids=["pair", "group"]
)
def test_a_scope_narrows_both_summaries(tmp_path: Path, scope: Scope) -> None:
    ds = _two_entries(tmp_path)

    scanned = inventory(ds, scope=scope)
    narrowed = inventory_wire(ds, inventory(ds), scope=scope)

    assert {entry[1] for entry in scanned.untracked_cameras} == {"a"}
    assert [unknown.sequence for unknown in scanned.cameras_unknown] == ["a"]
    assert [entry.sequence for entry in narrowed.untracked_cameras] == ["a", "a"]
    assert [unknown.sequence for unknown in narrowed.cameras_unknown] == ["a"]


def test_the_summaries_belong_to_the_tracks_kind(tmp_path: Path) -> None:
    ds = _two_entries(tmp_path)

    scanned = inventory(ds, kinds=["feature"])
    narrowed = inventory_wire(ds, inventory(ds), kinds=["feature"])

    assert (scanned.untracked_cameras, scanned.cameras_unknown) == (frozenset(), ())
    assert (narrowed.untracked_cameras, narrowed.cameras_unknown) == ((), ())


# --- the wire -------------------------------------------------------------------


def test_the_wire_carries_both_summaries_whole_on_every_page(tmp_path: Path) -> None:
    ds = _two_entries(tmp_path)
    run_id = _variant(ds, "trex", ("g", "a"), camera="left")
    found = inventory(ds)

    wire = inventory_wire(ds, found, limit=1)
    by_variant = inventory_wire(ds, found, tracks_run_id=run_id)

    assert [(c.group, c.sequence, c.camera) for c in wire.untracked_cameras] == [
        ("g", "a", "right"),
        ("h", "b", "left"),
        ("h", "b", "right"),
    ]
    assert [(u.group, u.sequence, u.resolved) for u in wire.cameras_unknown] == [
        ("g", "a", False),
        ("h", "b", False),
    ]
    assert all(len(unknown.variants) == 1 for unknown in wire.cameras_unknown)
    assert by_variant.untracked_cameras == wire.untracked_cameras
    assert by_variant.cameras_unknown == wire.cameras_unknown
    whole = inventory_wire(ds, found, kinds=["tracks-variant"])
    assert sorted(artifact.camera for artifact in whole.artifacts) == ["", "left"]


# --- what a read costs ----------------------------------------------------------


def _count[**P, T](
    monkeypatch: pytest.MonkeyPatch,
    calls: list[str],
    module: object,
    name: str,
    function: Callable[P, T],
) -> None:
    def counted(*args: P.args, **kwargs: P.kwargs) -> T:
        calls.append(name)
        return function(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)


def _counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the index and media reads, and the record reads of the cameras.

    The media drift of a variant reads its record too, and is left out.
    """

    def no_drift(ds: Dataset, rows: object) -> tuple[tuple[str, str], ...]:
        del ds, rows
        return ()

    monkeypatch.setattr(scan_module, "media_drift", no_drift)
    calls: list[str] = []
    _count(
        monkeypatch,
        calls,
        cameras_module,
        "indexed_cameras",
        cameras_module.indexed_cameras,
    )
    for module in (cameras_module, scan_module):
        _count(monkeypatch, calls, module, "read_tracks_index", read_tracks_index)
    _count(
        monkeypatch,
        calls,
        tracks_index_module,
        "read_tracks_variant",
        read_tracks_variant,
    )
    assert tracks_index_module.read_tracks_index is read_tracks_index
    return calls


def test_one_read_of_each_index_serves_the_records_and_both_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_entries(tmp_path)
    for camera in ("left", "right"):
        _ = _variant(ds, "trex", ("g", "a"), ("h", "b"), camera=camera)
    calls = _counted_reads(monkeypatch)

    found = inventory(ds, kinds=["tracks-variant"])

    assert [unknown.resolved for unknown in found.cameras_unknown] == [True, True]
    assert calls.count("indexed_cameras") == 1
    assert calls.count("read_tracks_index") == 1
    # The blank variant and the two camera variants, once each over two entries.
    assert calls.count("read_tracks_variant") == 3


@pytest.mark.parametrize("cameras", [("",), ("left", "right")])
@pytest.mark.parametrize(("row_camera", "reads"), [("left", 0), ("", 1)])
def test_a_record_is_read_once_and_only_for_a_blank_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cameras: tuple[str, ...],
    row_camera: str,
    reads: int,
) -> None:
    ds = _dataset(tmp_path, ("g", "s", cameras))
    _ = _variant(ds, "trex", ("g", "s"), row_camera=row_camera)
    calls = _counted_reads(monkeypatch)

    _ = inventory(ds, kinds=["tracks-variant"])

    assert calls.count("read_tracks_variant") == reads


def test_the_summaries_write_nothing(tmp_path: Path) -> None:
    ds = _two_entries(tmp_path)
    for camera in ("left", "right"):
        _ = _variant(ds, "trex", ("g", "a"), camera=camera)
    before = tree_snapshot(ds.base_dir)

    _ = inventory(ds)
    _ = resolved_pairs(ds)

    assert tree_snapshot(ds.base_dir) == before


def test_a_held_inventory_follows_the_media_index(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, ("g", "s", ("left",)))
    _ = _variant(ds, "trex", ("g", "s"))
    cache = InventoryCache(ds)
    assert cache.get().cameras_unknown == ()

    write_media_index(ds, _clips(("g", "s", ("left", "right"))))
    _ = cache.revalidate()

    assert [unknown.sequence for unknown in cache.get().cameras_unknown] == ["s"]
    assert len(cache.get().untracked_cameras) == 2
