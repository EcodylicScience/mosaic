"""The camera that a :class:`MediaIndexScope` gives, and the one it leaves alone.

A scope without a camera leaves the choice to the rule of the scan, and one with a
camera, ``""`` included, replaces the serial that a store records. No scope lets two
serials share a camera, or leaves outputs behind. The serials are ``A`` and ``B``, and
every entry is the sequence ``rec``. A "blank tracks row" is one of a tracker's table
that names no camera.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import mosaic.core.dataset as dataset_module
import mosaic.core.media.camera_outputs as camera_outputs_module
from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import entry_camera_path
from mosaic.core.media.camera_sets import CameraHold, EntryMedia, place_cameras
from mosaic.core.media.rearrange import Arrangement, rearrange_media
from mosaic.core.pipeline.index_commit import write_index_file
from mosaic.core.pipeline.index_lock import index_lock_held_by_this_thread
from mosaic.core.pipeline.media_index import MediaIndexScope, StoreGroupingError
from mosaic.tracking import extract_frames, register_ops
from mosaic.tracking.frame_extraction.dataset_runs import ExtractFramesParams
from tests.helpers import (
    MOTIF_SYNC_UUID,
    MakeStore,
    declare_media_source,
    edit_media_rows,
    forget_tracking_kinds,
    frame_run,
    imported_table,
    make_dataset,
    media_index_bytes,
    motif_store,
    observed,
    old_rows,
    redeclare_media_source,
    tracker_table,
    unstored_import,
    write_h264_mp4,
)

register_ops()

SYNC = {"synchronizationuuid": MOTIF_SYNC_UUID}

type Output = Callable[[Dataset, str, str], str]
"""Records an output of one camera of an entry, and returns its run id."""

type Write = Callable[..., str]
"""Writes media scopes and returns what the write prints to stderr."""


# --- the dataset, its media and its writes ----------------------------------------


@pytest.fixture
def stores(tmp_path: Path) -> Path:
    """The folder of the media, which no scan has read."""
    folder = tmp_path / "stores"
    folder.mkdir()
    return folder


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """A dataset with every root."""
    return make_dataset(tmp_path / "dataset")


@pytest.fixture
def store_a(stores: Path, make_imgstore: MakeStore) -> Path:
    """A store of camera ``A`` without a sync uuid."""
    return motif_store(make_imgstore, stores / "rec.A", "A")


@pytest.fixture
def store_b(stores: Path, make_imgstore: MakeStore) -> Path:
    """A store of camera ``B`` without a sync uuid."""
    return motif_store(make_imgstore, stores / "rec.B", "B")


@pytest.fixture
def part_two(stores: Path, make_imgstore: MakeStore) -> Path:
    """A second store of camera ``A``."""
    return motif_store(make_imgstore, stores / "rec2.A", "A")


@pytest.fixture
def clip(stores: Path, requires_ffmpeg: None) -> Path:
    """A plain video."""
    del requires_ffmpeg
    path = stores / "clip.mp4"
    write_h264_mp4(path, frames=2, shade="from-name")
    return path


@pytest.fixture(params=["video", "store-without-a-serial"])
def unnamed(
    request: pytest.FixtureRequest, stores: Path, make_imgstore: MakeStore
) -> Path:
    """A file that names no camera."""
    if request.param == "video":
        found = request.getfixturevalue("clip")
        assert isinstance(found, Path)
        return found
    return motif_store(make_imgstore, stores / "plain", "")


@pytest.fixture
def write(dataset: Dataset, capsys: pytest.CaptureFixture[str]) -> Write:
    """Write scopes into ``dataset`` and return what is printed to stderr."""

    def written(*scopes: MediaIndexScope) -> str:
        _ = capsys.readouterr()
        _ = dataset.write_media_index(scopes)
        return capsys.readouterr().err

    return written


def scope(*files: Path, camera: str | None = None) -> MediaIndexScope:
    """A scope of *files* in the sequence ``rec``."""
    return MediaIndexScope(files=files, group="", sequence="rec", camera=camera)


def refusal(dataset: Dataset, *scopes: MediaIndexScope) -> str:
    """The message with which a write of *scopes* is refused, changing no index byte."""
    before = media_index_bytes(dataset)
    with pytest.raises(StoreGroupingError) as refused:
        _ = dataset.write_media_index(scopes)
    assert media_index_bytes(dataset) == before
    return str(refused.value)


def cameras(dataset: Dataset) -> dict[str, str]:
    """The camera of each media row, by the name of its file."""
    return {
        Path(row["abs_path"]).name: row["camera"] for row in dataset.read_media_index()
    }


def orders(dataset: Dataset) -> dict[str, str]:
    """The clip order of each media row, by the name of its file."""
    return {
        Path(row["abs_path"]).name: row["video_order"]
        for row in dataset.read_media_index()
    }


# --- a lone store -----------------------------------------------------------------


@pytest.mark.parametrize("camera", ["", None])
def test_a_lone_store_under_a_scope_has_no_camera(
    dataset: Dataset, store_a: Path, camera: str | None
) -> None:
    _ = dataset.write_media_index([scope(store_a, camera=camera)])

    (row,) = dataset.read_media_index()
    assert (row["camera"], row["camera_serial"]) == ("", "A")


def test_a_scope_names_no_camera_by_default() -> None:
    default = MediaIndexScope(files=(Path("a.mp4"),), group="", sequence="rec")

    assert default.camera is None


def test_the_frames_of_a_lone_store_are_directly_under_its_entry(
    dataset: Dataset, store_a: Path
) -> None:
    _ = dataset.write_media_index([scope(store_a, camera="")])

    run_id = extract_frames(dataset, ExtractFramesParams(n_frames=2, method="uniform"))

    run_root = dataset.get_root("frames") / "uniform" / run_id
    entry = entry_camera_path(run_root, "", "rec", "")
    assert entry.parent == run_root
    assert (entry / "run_info.json").is_file()
    assert len(list(entry.glob("*.png"))) == 2


# --- a file without a camera beside a lone store ----------------------------------


@pytest.mark.parametrize("given", [None, ""])
@pytest.mark.parametrize("order", ["together", "store-first", "file-first"])
def test_a_store_beside_a_file_without_a_camera_has_its_serial(
    dataset: Dataset,
    write: Write,
    store_a: Path,
    unnamed: Path,
    order: str,
    given: str | None,
) -> None:
    store, file = scope(store_a, camera=given), scope(unnamed)
    if order == "together":
        printed = write(scope(store_a, unnamed, camera=given))
    else:
        first, second = (store, file) if order == "store-first" else (file, store)
        _ = write(first)
        printed = write(second)

    assert cameras(dataset) == {"rec.A": "A", unnamed.name: ""}
    assert set(orders(dataset).values()) == {"0"}
    assert ("took their serial" in printed) is (order == "store-first")
    before = cameras(dataset)
    assert write(scope(store_a), scope(unnamed)) == ""
    assert cameras(dataset) == before


@pytest.mark.parametrize("output", [frame_run, tracker_table])
def test_a_file_without_a_camera_cannot_join_a_store_with_outputs(
    dataset: Dataset, write: Write, store_a: Path, unnamed: Path, output: Output
) -> None:
    _ = write(scope(store_a))
    run_id = output(dataset, "rec", "")

    message = refusal(dataset, scope(unnamed))

    assert run_id in message
    assert unnamed.name in message
    assert "MediaIndexScope" in message
    printed = write(scope(unnamed, camera="top"))
    if output is frame_run:
        assert cameras(dataset) == {"rec.A": "", unnamed.name: "top"}
        assert run_id in printed
        assert "mosaic reconcile" not in printed
    else:
        assert cameras(dataset) == {"rec.A": "A", unnamed.name: "top"}
        assert run_id in printed
        assert "mosaic reconcile" in printed


@pytest.mark.parametrize("output", [imported_table, unstored_import])
def test_imported_tracks_stop_no_write_over_a_lone_store(
    dataset: Dataset, write: Write, store_a: Path, unnamed: Path, output: Output
) -> None:
    """They name no camera, so another file joins and a camera can be stated."""
    _ = write(scope(store_a))
    run_id = output(dataset, "rec", "")

    printed = write(scope(unnamed))

    assert cameras(dataset) == {"rec.A": "A", unnamed.name: ""}
    assert "took their serial" in printed
    assert run_id not in printed
    _ = write(scope(store_a, camera="top"))
    assert cameras(dataset) == {"rec.A": "top", unnamed.name: ""}


# --- stores of two serials --------------------------------------------------------


@pytest.mark.parametrize("together", [True, False])
def test_lone_stores_of_two_serials_have_their_serials(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path, together: bool
) -> None:
    if together:
        assert write(scope(store_a), scope(store_b)) == ""
    else:
        _ = write(scope(store_a))
        assert "mosaic reconcile" not in write(scope(store_b))

    assert cameras(dataset) == {"rec.A": "A", "rec.B": "B"}


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("output", [None, frame_run, tracker_table])
def test_a_second_serial_joins_a_store_with_outputs(
    dataset: Dataset,
    stores: Path,
    write: Write,
    store_a: Path,
    store_b: Path,
    output: Output | None,
    declared: bool,
) -> None:
    """Also when a set is declared afterwards and one scope takes both stores."""
    _ = write(scope(store_a))
    run_id = "" if output is None else output(dataset, "rec", "")
    if declared:
        declare_media_source(dataset, stores, camera_sets=(("A", "B"),))
        printed = write(scope(store_a, store_b))
    else:
        printed = write(scope(store_b))

    held = output is frame_run
    assert cameras(dataset) == {"rec.A": "" if held else "A", "rec.B": "B"}
    assert ("mosaic reconcile" in printed) is (output is tracker_table)
    assert run_id in printed
    assert ("have no camera beside" in printed) is held


def test_a_named_camera_lets_a_file_without_one_join_a_tracked_store(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path, clip: Path
) -> None:
    _ = write(scope(store_a))
    run_id = tracker_table(dataset, "rec")

    printed = write(scope(store_b), scope(clip))

    assert cameras(dataset) == {"rec.A": "A", "rec.B": "B", "clip.mp4": ""}
    assert run_id in printed


# --- a camera that a scope states -------------------------------------------------


@pytest.mark.parametrize("camera", ["", "top"])
@pytest.mark.parametrize("indexed", [False, True])
def test_a_stated_camera_replaces_the_serial_of_a_synchronized_store(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    camera: str,
    indexed: bool,
) -> None:
    store = motif_store(make_imgstore, stores / "rec.A", "A", SYNC)
    if indexed:
        _ = dataset.write_media_index([scope(store)])
        assert cameras(dataset) == {"rec.A": "A"}

    _ = dataset.write_media_index([scope(store, camera=camera)])

    (row,) = dataset.read_media_index()
    assert (row["camera"], row["camera_serial"]) == (camera, "A")
    assert row["sync_uuid"] == MOTIF_SYNC_UUID


@pytest.mark.parametrize("indexed", [None, "", "top"])
def test_a_scope_without_a_camera_gives_a_synchronized_store_its_serial(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    write: Write,
    indexed: str | None,
) -> None:
    """Also when an earlier scope stated another, unless outputs name that one."""
    store = motif_store(make_imgstore, stores / "rec.A", "A", SYNC)
    if indexed is not None:
        _ = write(scope(store, camera=indexed))
        run_id = tracker_table(dataset, "rec", indexed)
        assert run_id in write(scope(store))
        assert cameras(dataset) == {"rec.A": indexed}
        (dataset.get_root("tracks") / "index.csv").unlink()

    _ = write(scope(store))

    assert cameras(dataset) == {"rec.A": "A"}


def test_a_store_of_a_declared_set_has_its_serial_while_it_is_alone(
    dataset: Dataset, stores: Path, store_a: Path
) -> None:
    declare_media_source(dataset, stores, camera_sets=(("A", "B"),))

    _ = dataset.write_media_index([scope(store_a)])

    assert cameras(dataset) == {"rec.A": "A"}


@pytest.mark.parametrize("camera", ["", "top"])
def test_one_camera_over_a_synchronized_pair_gives_the_serials(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    write: Write,
    monkeypatch: pytest.MonkeyPatch,
    camera: str,
) -> None:
    pair = [
        motif_store(make_imgstore, stores / f"rec.{serial}", serial, SYNC)
        for serial in "AB"
    ]
    listings = listed_outputs(dataset, monkeypatch)

    printed = write(scope(*pair, camera=camera))

    assert cameras(dataset) == {"rec.A": "A", "rec.B": "B"}
    assert repr(camera) in printed
    before = media_index_bytes(dataset)
    _ = write(scope(*pair, camera=camera))
    assert media_index_bytes(dataset) == before
    assert listings == []


def test_a_store_gives_its_camera_back_to_a_video_that_takes_it(
    dataset: Dataset, write: Write, store_a: Path, clip: Path
) -> None:
    _ = write(scope(store_a, camera="top"))
    assert cameras(dataset) == {"rec.A": "top"}

    printed = write(scope(clip, camera="top"))

    assert cameras(dataset) == {"rec.A": "A", "clip.mp4": "top"}
    assert "'top'" in printed


def test_a_video_cannot_take_the_camera_that_outputs_keep(
    dataset: Dataset, write: Write, store_a: Path, clip: Path
) -> None:
    _ = write(scope(store_a, camera="top"))
    run_id = tracker_table(dataset, "rec", "top")

    message = refusal(dataset, scope(clip, camera="top"))

    assert run_id in message
    assert "'top'" in message


def test_a_store_keeps_its_camera_when_another_store_asks_for_it(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path
) -> None:
    _ = write(scope(store_a, camera="top"))

    _ = write(scope(store_b, camera="top"))

    assert cameras(dataset) == {"rec.A": "top", "rec.B": "B"}


def test_a_video_may_take_the_serial_of_a_store(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path, clip: Path
) -> None:
    """The caller names it a clip of that camera, as an earlier release allowed."""
    _ = write(scope(store_a), scope(store_b))

    _ = write(scope(clip, camera="A"))

    assert cameras(dataset) == {"rec.A": "A", "rec.B": "B", "clip.mp4": "A"}
    assert orders(dataset) == {"rec.A": "0", "rec.B": "0", "clip.mp4": "1"}


# --- further parts of a serial ----------------------------------------------------


def test_an_old_assigned_row_keeps_its_camera_and_a_new_part_joins_it(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path
) -> None:
    _ = write(scope(store_a))
    old_rows(dataset)

    _ = write(scope(store_a))
    assert cameras(dataset) == {"rec.A": "A"}
    _ = write(scope(part_two))

    assert cameras(dataset) == {"rec.A": "A", "rec2.A": "A"}
    assert orders(dataset) == {"rec.A": "0", "rec2.A": "1"}


def test_a_stated_camera_reaches_the_other_part_of_the_serial(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path
) -> None:
    _ = write(scope(store_a))

    printed = write(scope(part_two, camera="A"))

    assert cameras(dataset) == {"rec.A": "A", "rec2.A": "A"}
    assert orders(dataset) == {"rec.A": "0", "rec2.A": "1"}
    assert str(store_a) in printed
    assert "another part" in printed


def test_a_tracked_part_refuses_the_camera_of_the_other(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path
) -> None:
    _ = write(scope(store_a))
    run_id = tracker_table(dataset, "rec")

    message = refusal(dataset, scope(part_two, camera="A"))

    assert run_id in message
    assert str(store_a) in message
    assert "without a camera" in message
    _ = write(scope(part_two))
    assert cameras(dataset) == {"rec.A": "", "rec2.A": ""}
    assert orders(dataset) == {"rec.A": "0", "rec2.A": "1"}


def test_a_tracked_part_takes_the_camera_of_the_other_beside_a_named_one(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path, store_b: Path
) -> None:
    _ = write(scope(store_a))
    run_id = tracker_table(dataset, "rec")

    printed = write(scope(part_two, camera="top"), scope(store_b))

    assert cameras(dataset) == {"rec.A": "top", "rec2.A": "top", "rec.B": "B"}
    assert run_id in printed
    assert "mosaic reconcile" in printed


def test_two_scopes_leave_each_part_its_own_camera(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    store_a: Path,
    part_two: Path,
) -> None:
    """A part that neither scope covers keeps the camera it has."""
    first = motif_store(make_imgstore, stores / "rec0.A", "A")
    _ = dataset.write_media_index([scope(first)])

    _ = dataset.write_media_index(
        [scope(store_a, camera="top"), scope(part_two, camera="side")]
    )

    assert cameras(dataset) == {"rec0.A": "", "rec.A": "top", "rec2.A": "side"}


@pytest.mark.parametrize("indexed", ["one-part", "both-parts"])
def test_a_restated_camera_reaches_the_other_part_as_a_new_one_does(
    dataset: Dataset,
    write: Write,
    store_a: Path,
    part_two: Path,
    store_b: Path,
    indexed: str,
) -> None:
    """One serial stays one camera, whether or not the index has the stated part."""
    _ = write(scope(store_a, camera=""), scope(part_two), scope(store_b))
    expected = {"rec.A": "", "rec2.A": "", "rec.B": "B"}
    assert cameras(dataset) == expected
    (dataset.get_root("media_raw") / "index.csv").unlink()

    if indexed == "one-part":
        _ = write(scope(store_a, camera=""), scope(store_b))
        _ = write(scope(store_a, camera=""), scope(part_two))
    else:
        _ = write(scope(store_a, part_two))
        assert cameras(dataset) == {"rec.A": "", "rec2.A": ""}
        _ = write(scope(store_a, camera=""), scope(store_b))

    assert cameras(dataset) == expected


def test_a_restated_camera_leaves_a_part_the_camera_of_its_own(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    write: Write,
    store_a: Path,
    part_two: Path,
    store_b: Path,
) -> None:
    """A new part takes the one that is stated."""
    _ = write(scope(store_a, camera="top"), scope(part_two, camera="side"))
    part_three = motif_store(make_imgstore, stores / "rec3.A", "A")

    _ = write(scope(store_a, camera="top"), scope(part_three), scope(store_b))

    assert cameras(dataset) == {
        "rec.A": "top",
        "rec2.A": "side",
        "rec3.A": "top",
        "rec.B": "B",
    }


@pytest.mark.parametrize("before", [False, True])
def test_a_new_part_beside_two_stated_cameras_has_its_serial(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    write: Write,
    store_a: Path,
    part_two: Path,
    before: bool,
) -> None:
    stated = (scope(store_a, camera="top"), scope(part_two, camera="side"))
    if before:
        _ = write(*stated)
    part_three = motif_store(make_imgstore, stores / "rec3.A", "A")

    _ = write(*stated, scope(part_three))

    assert cameras(dataset) == {"rec.A": "top", "rec2.A": "side", "rec3.A": "A"}


@pytest.mark.parametrize("metadata", [{}, SYNC], ids=["unsynced", "synced"])
@pytest.mark.parametrize(
    ("camera", "stated"),
    [("", ("", "")), ("top", ("top", "top")), ("top", (None, None))],
    ids=str,
)
def test_a_new_part_has_the_camera_of_its_serial_beside_a_store_that_asks_for_it(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    write: Write,
    metadata: dict[str, str],
    camera: str,
    stated: tuple[str | None, str | None],
) -> None:
    """The serial does not come to a camera that the index has for it already."""
    one, two, other = (
        motif_store(make_imgstore, stores / name, name[-1], metadata)
        for name in ("rec.A", "rec2.A", "rec.B")
    )
    _ = write(scope(one, camera=camera))
    first, second = stated
    again = [] if first is None else [scope(one, camera=first)]

    _ = write(*again, scope(two, camera=second), scope(other, camera=camera))

    assert cameras(dataset) == {"rec.A": camera, "rec2.A": camera, "rec.B": "B"}


def test_a_store_that_gives_its_camera_up_leaves_the_other_part(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path, clip: Path
) -> None:
    """The scope states the camera that the store had, and a video takes it."""
    _ = write(scope(store_a, camera="top"), scope(part_two, camera="side"))
    _ = frame_run(dataset, "rec", "side")

    _ = write(scope(store_a, camera="top"), scope(clip, camera="top"))

    assert cameras(dataset) == {"rec.A": "A", "rec2.A": "side", "clip.mp4": "top"}


LAYOUTS: list[dict[str, str | None]] = [
    {"rec.A": ""},
    {"rec.A": "", "rec2.A": None},
    {"rec.A": "", "rec2.A": None, "rec.B": None},
    {"rec.A": "top", "rec2.A": None, "rec.B": "top"},
    {"rec.A": "top", "rec2.A": "side", "rec3.A": None},
    {"rec.A": "top", "rec2.A": None, "clip.mp4": "top"},
    {"rec.A": "", "rec2.A": None, "clip.mp4": None},
    {"rec.A": "", "rec.B": "", "clip.mp4": "top"},
    {"rec.A": "B", "rec2.A": None, "rec.B": None},
]
"""The files of an entry, each with the camera that its scope states."""


@pytest.mark.parametrize("metadata", [{}, SYNC], ids=["unsynced", "synced"])
@pytest.mark.parametrize("output", [None, frame_run, tracker_table])
@pytest.mark.parametrize(
    ("layout", "part"),
    [(layout, part) for layout in LAYOUTS for part in layout],
    ids=str,
)
def test_a_second_identical_write_changes_no_row(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    clip: Path,
    layout: dict[str, str | None],
    part: str,
    output: Output | None,
    metadata: dict[str, str],
) -> None:
    """Outputs of one part, made after the first write, do not refuse the second."""
    scopes = [
        scope(
            clip
            if name == clip.name
            else motif_store(make_imgstore, stores / name, name[-1], metadata),
            camera=camera,
        )
        for name, camera in layout.items()
    ]
    _ = dataset.write_media_index(scopes)
    if output is not None:
        _ = output(dataset, "rec", cameras(dataset)[part])
    before = media_index_bytes(dataset)

    _ = dataset.write_media_index(scopes)

    assert media_index_bytes(dataset) == before


@pytest.mark.parametrize("tracked", [False, True])
def test_a_store_that_has_its_serial_for_a_shared_camera_leaves_the_other_part(
    dataset: Dataset,
    write: Write,
    store_a: Path,
    part_two: Path,
    clip: Path,
    tracked: bool,
) -> None:
    """The camera that its scope states again is not a new one for the serial."""
    _ = write(scope(store_a, camera="top"), scope(part_two, camera=""))
    if tracked:
        _ = tracker_table(dataset, "rec", "top")
    expected = {"rec.A": "top", "rec2.A": "A", "clip.mp4": ""}

    for _ in range(2):
        _ = write(scope(part_two, camera=""), scope(clip))
        assert cameras(dataset) == expected


# --- outputs of the camera that a scope would change ------------------------------


def listed_outputs(dataset: Dataset, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect one item per listing of camera outputs, none of them under the lock."""
    index = dataset.get_root("media_raw") / "index.csv"
    calls: list[str] = []

    def record(*_args: object, **_kwargs: object) -> None:
        assert not index_lock_held_by_this_thread(index)
        calls.append("cameras")

    monkeypatch.setattr(
        camera_outputs_module,
        "camera_outputs",
        observed(camera_outputs_module.camera_outputs, record),
    )
    return calls


def test_a_restated_camera_renames_no_store_that_no_scope_writes(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, write: Write
) -> None:
    """The store without a camera waits for media that joins, as in a scan."""
    one, two, other = (
        motif_store(make_imgstore, stores / name, name[-1], SYNC)
        for name in ("rec.A", "rec2.A", "rec.B")
    )
    _ = write(scope(one, camera=""), scope(two, camera="side"), scope(other))

    _ = write(scope(two, camera="side"))

    assert cameras(dataset) == {"rec.A": "", "rec2.A": "side", "rec.B": "B"}


def test_a_restated_camera_does_not_refuse_a_part_that_outputs_hold(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path, store_b: Path
) -> None:
    """The part without a camera is kept and reported when a store joins."""
    _ = write(scope(store_a, camera="top"), scope(part_two, camera=""))
    run_id = frame_run(dataset, "rec")

    printed = write(scope(store_a, camera="top"), scope(store_b))

    assert cameras(dataset) == {"rec.A": "top", "rec2.A": "", "rec.B": "B"}
    assert "rec2.A" in printed
    assert run_id in printed


def test_a_restated_camera_does_not_refuse_a_synchronized_part_with_tracks(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, write: Write
) -> None:
    one = motif_store(make_imgstore, stores / "rec.A", "A", SYNC)
    two = motif_store(make_imgstore, stores / "rec2.A", "A", SYNC)
    _ = write(scope(one, camera="top"), scope(two, camera="side"))
    run_id = tracker_table(dataset, "rec", "side")

    printed = write(scope(one, camera="top"), scope(two))

    assert cameras(dataset) == {"rec.A": "top", "rec2.A": "side"}
    assert "rec2.A stays in 'rec' at camera 'side'" in printed
    assert run_id in printed


def test_a_restated_camera_does_not_refuse_a_part_that_no_scope_writes(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, write: Write
) -> None:
    """The write adds nothing and changes no camera, so it lists no outputs."""
    one, two, other = (
        motif_store(make_imgstore, stores / name, name[-1], SYNC)
        for name in ("rec.A", "rec2.A", "rec.B")
    )
    _ = write(scope(one, camera=""), scope(two, camera="A"), scope(other))
    _ = frame_run(dataset, "rec")
    expected = {"rec.A": "", "rec2.A": "A", "rec.B": "B"}
    assert cameras(dataset) == expected

    printed = write(scope(two, camera="A"))

    assert cameras(dataset) == expected
    assert "1 store(s) have no camera" in printed
    assert "rec.A" in printed


def test_a_refusal_names_the_camera_that_other_media_has(
    dataset: Dataset, write: Write, store_a: Path, part_two: Path, clip: Path
) -> None:
    """The scope asked for it, and not for the serial that the store would take."""
    _ = write(scope(store_a))
    run_id = frame_run(dataset, "rec")
    _ = write(scope(clip, camera="top"))
    assert cameras(dataset) == {"rec.A": "", "clip.mp4": "top"}

    for stated in (store_a, part_two):
        message = refusal(dataset, scope(stated, camera="top"))
        assert run_id in message
        assert "camera 'top', which other media there has" in message
        assert "its serial 'A'" in message


@pytest.mark.parametrize("registered", [True, False])
def test_a_frame_run_keeps_the_camera_that_a_scope_would_clear(
    dataset: Dataset,
    write: Write,
    store_a: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
) -> None:
    _ = write(scope(store_a))
    old_rows(dataset)
    run_id = frame_run(dataset, "rec", "A")
    if not registered:
        forget_tracking_kinds(monkeypatch)
    listings = listed_outputs(dataset, monkeypatch)

    assert run_id in refusal(dataset, scope(store_a, camera=""))

    assert listings == ["cameras"]
    assert write(scope(store_a, camera="A")) == ""


@pytest.mark.parametrize("output", [None, imported_table])
def test_a_scope_clears_a_camera_that_no_output_names(
    dataset: Dataset, write: Write, store_a: Path, output: Output | None
) -> None:
    _ = write(scope(store_a))
    old_rows(dataset)
    if output is not None:
        _ = output(dataset, "rec", "")

    _ = write(scope(store_a, camera=""))

    assert cameras(dataset) == {"rec.A": ""}


def test_tracks_without_a_camera_keep_a_store_that_is_alone(
    dataset: Dataset, write: Write, store_a: Path
) -> None:
    _ = write(scope(store_a))
    run_id = tracker_table(dataset, "rec")

    assert run_id in refusal(dataset, scope(store_a, camera="A"))


@pytest.mark.parametrize("framed", [False, True])
def test_only_a_frame_run_keeps_a_tracked_store_beside_a_named_camera(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path, framed: bool
) -> None:
    _ = write(scope(store_a, camera=""), scope(store_b))
    assert cameras(dataset) == {"rec.A": "", "rec.B": "B"}
    tracks = tracker_table(dataset, "rec")
    frames = frame_run(dataset, "rec") if framed else ""

    if framed:
        message = refusal(dataset, scope(store_a, camera="A"))
        assert frames in message
        assert tracks not in message
    else:
        printed = write(scope(store_a, camera="A"))
        assert cameras(dataset) == {"rec.A": "A", "rec.B": "B"}
        assert tracks in printed
        assert "mosaic reconcile" in printed


def test_tracks_that_name_a_camera_keep_it_beside_another(
    dataset: Dataset, write: Write, store_a: Path, store_b: Path
) -> None:
    _ = write(scope(store_a), scope(store_b))
    run_id = tracker_table(dataset, "rec", "A")

    assert run_id in refusal(dataset, scope(store_a, camera="top"))


def test_an_arena_layout_keeps_the_camera_that_it_is_declared_for(
    dataset: Dataset, write: Write, store_a: Path
) -> None:
    layout = ArenaLayout(
        width=64,
        height=48,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=64, y1=48)),),
    )
    _ = write(scope(store_a, camera="top"))
    _ = dataset.set_arena_layout(layout, group="", sequence="rec", camera="top")

    assert "arena layout" in refusal(dataset, scope(store_a, camera="side"))


def test_a_store_without_a_serial_keeps_a_camera_with_outputs(
    dataset: Dataset, write: Write, stores: Path, make_imgstore: MakeStore
) -> None:
    plain = motif_store(make_imgstore, stores / "plain", "")
    _ = write(scope(plain, camera="top"))
    run_id = frame_run(dataset, "rec", "top")

    assert run_id in refusal(dataset, scope(plain, camera="side"))
    _ = write(scope(plain))

    assert cameras(dataset) == {"plain": "top"}


def test_a_camera_given_to_two_files_at_once_does_not_release_tracks() -> None:
    """Both are clips of the one camera, so the entry has no second one."""
    placed = place_cameras(
        [
            EntryMedia("", "", indexed="", explicit="top"),
            EntryMedia("", "top", holdable=False),
        ],
        lambda _old, _new: CameraHold(tracks=True, others=False),
    )

    assert placed.stopped == {0: "top"}


def test_a_store_that_needs_a_listing_only_under_the_lock_is_refused(
    dataset: Dataset,
    write: Write,
    store_a: Path,
    clip: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another write indexes the store after the outputs were listed."""
    _ = write(scope(store_a))
    index = dataset.get_root("media_raw") / "index.csv"
    indexed = index.read_bytes()
    index.unlink()
    real = write_index_file

    def racing(path: Path, *args: object, **kwargs: object) -> object:
        if not kwargs.get("dry_run") and path == index:
            monkeypatch.setattr(dataset_module, "write_index_file", real)
            _ = index.write_bytes(indexed)
        written: Callable[..., object] = real
        return written(path, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "write_index_file", racing)

    with pytest.raises(StoreGroupingError, match="again"):
        _ = dataset.write_media_index([scope(clip)])

    assert index.read_bytes() == indexed


# --- plain videos -----------------------------------------------------------------


@pytest.mark.parametrize("output", [None, frame_run, tracker_table])
def test_a_video_written_again_without_a_camera_has_none(
    dataset: Dataset, clip: Path, output: Output | None
) -> None:
    _ = dataset.write_media_index([scope(clip, camera="top")])
    if output is not None:
        _ = output(dataset, "rec", "top")

    _ = dataset.write_media_index([scope(clip)])

    assert cameras(dataset) == {"clip.mp4": ""}


@pytest.mark.parametrize("output", [frame_run, tracker_table])
def test_a_video_that_loses_its_camera_names_a_tracked_store(
    dataset: Dataset, write: Write, store_a: Path, clip: Path, output: Output
) -> None:
    """The video was a named camera, so the tracks were not in use beside it."""
    _ = write(scope(store_a, camera=""), scope(clip, camera="top"))
    assert cameras(dataset) == {"rec.A": "", "clip.mp4": "top"}
    run_id = output(dataset, "rec", "")

    if output is frame_run:
        assert run_id in refusal(dataset, scope(clip))
        return
    printed = write(scope(clip))

    assert cameras(dataset) == {"rec.A": "A", "clip.mp4": ""}
    assert run_id in printed
    assert "mosaic reconcile" in printed
    before = media_index_bytes(dataset)
    _ = write(scope(clip))
    assert media_index_bytes(dataset) == before


# --- names that no op can take ----------------------------------------------------


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("camera", ["a/b", "a\\b", "a\0b"])
def test_a_camera_that_is_no_name_is_refused_before_a_probe(
    dataset: Dataset,
    stores: Path,
    store_a: Path,
    store_b: Path,
    monkeypatch: pytest.MonkeyPatch,
    camera: str,
    listed: bool,
) -> None:
    _ = dataset.write_media_index([scope(store_a)])
    before = media_index_bytes(dataset)

    def probed(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a file was probed")

    monkeypatch.setattr(Dataset, "_probe_dir_rows", probed)
    named = (
        scope(store_b, camera=camera)
        if listed
        else MediaIndexScope(directory=stores, group="", sequence="rec", camera=camera)
    )

    with pytest.raises(ValueError, match="camera may not contain"):
        _ = dataset.write_media_index([named])

    assert media_index_bytes(dataset) == before


@pytest.mark.parametrize("listed", [True, False])
def test_a_camera_that_the_index_holds_already_is_not_checked(
    dataset: Dataset, stores: Path, store_a: Path, listed: bool
) -> None:
    _ = dataset.write_media_index([scope(store_a)])
    edit_media_rows(dataset, camera="a/b")
    before = media_index_bytes(dataset)

    if listed:
        report = rearrange_media(
            dataset, [Arrangement("", "rec", {"rec.A": 0})], apply=True
        )
        assert report.applied
    else:
        whole = MediaIndexScope(
            directory=stores, group="", sequence="rec", camera="a/b"
        )
        _ = dataset.write_media_index([whole])

    assert cameras(dataset) == {"rec.A": "a/b"}
    assert media_index_bytes(dataset) == before


def test_a_set_that_is_removed_leaves_the_stated_cameras(
    dataset: Dataset, stores: Path, store_a: Path, store_b: Path
) -> None:
    """The scopes of the pair can be written again one by one."""
    declare_media_source(dataset, stores, camera_sets=(("A", "B"),))
    _ = dataset.write_media_index([scope(store_a, store_b)])
    redeclare_media_source(dataset, stores)

    _ = dataset.write_media_index([scope(store_a), scope(store_b)])

    assert cameras(dataset) == {"rec.A": "A", "rec.B": "B"}
