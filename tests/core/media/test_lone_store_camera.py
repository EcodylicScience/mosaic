"""The camera and the entry that a scan gives a store without a sync uuid.

A store that is the only camera of its entry has the camera ``""``. A store that the
index has already keeps its camera and its entry, unless other media joins the entry
or the scan reassigns, and an output that a change would strand stops the change. The
serials are ``A``, ``B`` and ``C``. An "old row" is one of a release that gave every
store its serial as its camera.
"""

from __future__ import annotations

import builtins
import io
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import mosaic.core.pipeline.inventory as inventory_module
from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.spec import DatasetChange, call_tool
from mosaic.cli import app
from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaScanSource
from mosaic.core.pipeline.converted_table import SourceReadFailed
from mosaic.core.pipeline.index_lock import index_lock_held_by_this_thread
from mosaic.core.media.camera_sets import CameraHold, EntryMedia, place_cameras
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.media_index import MediaIndexScope, StoreGroupingError
from mosaic.core.pipeline.tracks_identity import (
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import TracksCameras, read_tracks_index
from mosaic.core.scan_findings import ScanFinding, ScanProblem
from mosaic.core.scope import Scope
from mosaic.tracking import extract_frames, register_ops
from mosaic.tracking.common.index import TrackerRunRowBase, tracker_index
from mosaic.tracking.frame_extraction.dataset_runs import ExtractFramesParams
from tests.helpers import (
    FRAMES_RUN,
    cameras_by_name,
    convert_as_source,
    edit_media_rows,
    forget_tracking_kinds,
    frame_run,
    imported_table,
    old_rows,
    tracker_table,
    MOTIF_SYNC_UUID,
    MakeStore,
    RecordingStarter,
    before_the_media_write,
    add_feature_run,
    add_labels,
    add_media_variant,
    add_recorded_variant,
    add_tracks_table,
    copy_of,
    declare_media_source,
    entry_predictions,
    extract_entry_camera,
    make_dataset,
    media_index_bytes,
    motif_store,
    observed,
    placed_media,
    raw_of,
    record_entry_predictions,
    redeclare_media_source,
    registered_read_converters,
    track_table,
    unstored_import,
    write_h264_mp4,
)

register_ops()

PAIR = (("A", "B"),)

runner = CliRunner()


# --- the dataset, its sources and its outputs -----------------------------------


@pytest.fixture
def stores(tmp_path: Path) -> Path:
    """The folder that the dataset declares a media source."""
    folder = tmp_path / "stores"
    folder.mkdir()
    return folder


@pytest.fixture
def dataset(tmp_path: Path, stores: Path) -> Dataset:
    """A dataset with every root and the source ``stores``."""
    made = make_dataset(tmp_path / "dataset")
    declare_media_source(made, stores)
    return made


def video(path: Path) -> Path:
    """Write a plain video whose bytes differ from those of another name."""
    write_h264_mp4(path, frames=2, shade="from-name")
    return path


def scan(
    dataset: Dataset, *, reassign: bool = False, only: Sequence[str] = ()
) -> tuple[ScanFinding, ...]:
    """Scan the media sources and return what the scan reports."""
    return dataset.scan_media(reassign=reassign, only=only).findings


def scan_changing_nothing(
    dataset: Dataset, *, reassign: bool = False
) -> tuple[ScanFinding, ...]:
    """Scan again, check that no index byte changed, and return the findings."""
    before = media_index_bytes(dataset)
    found = scan(dataset, reassign=reassign)
    assert media_index_bytes(dataset) == before
    return found


def problems(findings: Sequence[ScanFinding]) -> list[ScanProblem]:
    """The problem of each finding, sorted."""
    return sorted(finding.problem for finding in findings)


def message_of(findings: Sequence[ScanFinding], problem: ScanProblem) -> str:
    """The message of the one finding of *problem*."""
    (finding,) = [found for found in findings if found.problem == problem]
    return finding.message


def frame_prediction(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a predict-frames run of one camera of an entry."""
    run_id = "predict-frames.0.1-0b0b0b0b0b"
    _ = record_entry_predictions(
        dataset,
        entry_predictions(
            frames_run_id=FRAMES_RUN, group="", sequence=sequence, camera=camera
        ),
        run_id=run_id,
    )
    return run_id


def media_variant(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a media variant of one camera of an entry."""
    run_id = "preprocess.0.1-0c0c0c0c0c"
    _ = add_media_variant(dataset, run_id, sequence, camera=camera)
    return run_id


def inference_table(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracks table that ``infer-pose`` made."""
    return add_recorded_variant(dataset, "infer-pose", ("", sequence), camera=camera)


def table_made_from(dataset: Dataset, sequence: str, source: str) -> str:
    """Record a ``resample-tracks`` table made from the variant *source*."""
    payload = {"target_fps": 25.0, "source_tracks_run_id": source}
    run_id = tracks_run_id("resample-tracks", "0.1", payload, upstream=source)
    root = dataset.get_root("tracks")
    _ = write_tracks_variant(root, run_id, "resample-tracks", "0.1", payload)
    add_tracks_table(
        dataset,
        run_id,
        track_table("", sequence),
        consumed_source_roots=("tracks",),
        source=dataset.relative_to_root(root / source / f"{sequence}.parquet"),
    )
    return run_id


def drop_tracks_rows(dataset: Dataset, *variants: str) -> None:
    """Remove the tracks rows of *variants*, or every row without one."""
    path = dataset.get_root("tracks") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    gone = rows["run_id"].isin(variants) if variants else pd.Series(True, rows.index)
    rows[~gone].to_csv(path, index=False)


def orphaned_table(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a table made from a tracker's, whose own row is gone."""
    source = tracker_table(dataset, sequence, camera)
    run_id = table_made_from(dataset, sequence, source)
    drop_tracks_rows(dataset, source)
    return run_id


def tracker_run(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracker run that has no tracks row."""
    run_id = "trex.0.1-0d0d0d0d0d"
    work = dataset.get_root("trex") / run_id / sequence
    work.mkdir(parents=True)
    tracker_index(dataset.get_root("trex") / "index.csv", TrackerRunRowBase).append(
        [
            TrackerRunRowBase(
                abs_path=Path(dataset.relative_to_root(work)),
                run_id=run_id,
                group="",
                sequence=sequence,
                camera=camera,
                video_abs_path="",
                params_hash="",
            )
        ]
    )
    return run_id


type Output = Callable[[Dataset, str, str], str]
"""Records an output of one camera of an entry, and returns its run id."""


def drop_frames(dataset: Dataset) -> None:
    """Remove the frame runs."""
    shutil.rmtree(dataset.get_root("frames") / "uniform")


# --- a store that a scan finds ----------------------------------------------------


@pytest.mark.parametrize("ad_hoc", [False, True])
@pytest.mark.parametrize(
    "metadata",
    [{}, {"synchronization": "none", "synchronizationuuid": MOTIF_SYNC_UUID}],
    ids=["no-sync-uuid", "synchronization-none"],
)
def test_a_lone_store_has_no_camera(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    metadata: Mapping[str, object],
    ad_hoc: bool,
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A", metadata)

    _ = dataset.index_media([stores]) if ad_hoc else dataset.scan_media()

    assert placed_media(dataset) == [("", "rec.A", "", "0")]
    assert [row["camera_serial"] for row in dataset.read_media_index()] == ["A"]


def test_one_camera_of_a_synchronized_pair_keeps_its_serial(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    sync = {"synchronizationuuid": MOTIF_SYNC_UUID}
    _ = motif_store(make_imgstore, stores / "rec.A", "A", sync)

    assert scan(dataset) == ()

    assert placed_media(dataset) == [("", "rec", "A", "0")]


def test_a_synchronized_pair_is_derived_on_every_scan(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The keymap renames its rows, and no scan reports them."""
    sync = {"synchronizationuuid": MOTIF_SYNC_UUID}
    for serial in "AB":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial, sync)
    assert scan(dataset) == ()
    old_rows(dataset)
    assert scan_changing_nothing(dataset) == ()

    add_tracks_table(dataset, "v1", track_table("g", "rec"))
    assert scan(dataset) == ()

    assert placed_media(dataset) == [("g", "rec", "A", "0"), ("g", "rec", "B", "0")]


def test_the_frames_of_the_first_camera_are_found_after_its_sibling_joins(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    sync = {"synchronizationuuid": MOTIF_SYNC_UUID}
    _ = motif_store(make_imgstore, stores / "rec.A", "A", sync)
    _ = scan(dataset)
    run_id = extract_frames(dataset, ExtractFramesParams(n_frames=2, method="uniform"))
    _ = motif_store(make_imgstore, stores / "rec.B", "B", sync)

    _ = scan(dataset)

    rows = pd.read_csv(
        dataset.get_root("frames") / "uniform" / "index.csv",
        dtype=str,
        keep_default_na=False,
    )
    (frames,) = rows.to_dict("records")
    key = (frames["group"], frames["sequence"], frames["camera"])
    assert frames["run_id"] == run_id
    assert key in {
        (row["group"], row["sequence"], row["camera"])
        for row in dataset.read_media_index()
    }


# --- other media beside a lone store --------------------------------------------


@pytest.mark.parametrize(
    ("order", "reported"),
    [
        (("both",), []),
        (("video", "store"), []),
        (("store", "video"), ["camera_named"]),
    ],
    ids=["one-scan", "video-first", "store-first"],
)
def test_a_store_beside_a_plain_video_has_its_serial(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    order: tuple[str, ...],
    reported: list[ScanProblem],
) -> None:
    del requires_ffmpeg
    found: list[ScanFinding] = []
    for step in order:
        if step != "video":
            _ = motif_store(make_imgstore, stores / "rec.A", "A")
        if step != "store":
            _ = video(stores / "rec.A.mp4")
        found.extend(scan(dataset))

    assert cameras_by_name(dataset) == {
        "rec.A": ("rec.A", "A"),
        "rec.A.mp4": ("rec.A", ""),
    }
    assert {row["video_order"] for row in dataset.read_media_index()} == {"0"}
    assert problems(found) == reported
    assert scan_changing_nothing(dataset) == ()


def test_a_store_without_a_serial_that_derives_the_entry_is_refused(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    _ = motif_store(make_imgstore, stores / "other" / "rec", "")
    before = media_index_bytes(dataset)

    with pytest.raises(StoreGroupingError, match="other/rec"):
        _ = scan(dataset)

    assert media_index_bytes(dataset) == before


def test_the_change_reaches_a_row_that_the_scan_does_not_claim(
    tmp_path: Path,
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
) -> None:
    """The video is in another source, and the finding names that source."""
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    clips = tmp_path / "clips"
    _ = video(clips / "rec.A.mp4")
    declare_media_source(dataset, clips)

    found = scan(dataset, only=["clips"])

    assert placed_media(dataset) == [("", "rec.A", "", "0"), ("", "rec.A", "A", "0")]
    assert [(f.problem, f.source) for f in found] == [("camera_named", "clips")]


@pytest.mark.parametrize("reassign", [False, True])
@pytest.mark.parametrize(
    "output", [frame_run, tracker_table, inference_table, orphaned_table]
)
def test_an_output_of_the_unnamed_camera_leaves_a_video_out(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    output: Output,
    reassign: bool,
) -> None:
    """The other files of the scan are indexed, and the video joins afterwards."""
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    run_id = output(dataset, "rec.A", "")
    joining = video(stores / "rec.A.mp4")
    _ = video(stores / "other.mp4")

    found = scan(dataset, reassign=reassign)

    kept = {"rec.A": ("rec.A", ""), "other.mp4": ("other", "")}
    assert cameras_by_name(dataset) == kept
    assert problems(found) == ["file_left_out"]
    assert found[0].count == 1
    assert found[0].sample == (str(joining.resolve()),)
    assert run_id in found[0].message
    assert "reconcile" not in found[0].message
    assert scan_changing_nothing(dataset, reassign=reassign) == found

    if output is frame_run:
        drop_frames(dataset)
    else:
        drop_tracks_rows(dataset)
    found = scan(dataset)

    assert cameras_by_name(dataset) == {
        **kept,
        "rec.A": ("rec.A", "A"),
        "rec.A.mp4": ("rec.A", ""),
    }
    assert problems(found) == ["camera_named"]


def test_a_left_out_file_that_another_entry_has_stays_there(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
) -> None:
    """The tracks keymap would move the indexed video into the store's entry."""
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = video(stores / "clips" / "rec.mp4")
    _ = scan(dataset)
    index = dataset.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["name"] == "rec.mp4", ["sequence", "sequence_safe"]] = "elsewhere"
    rows["camera"] = ""
    rows.to_csv(index, index=False)
    _ = frame_run(dataset, "rec")

    found = scan_changing_nothing(dataset)

    message = message_of(found, "file_left_out")
    assert "keep the entry and the camera that the index has" in message
    assert "'elsewhere' at camera ''" in message
    assert "left out of the index" not in message
    assert "names no camera" not in message


# --- three media in one entry ----------------------------------------------------


@pytest.fixture
def entry_of_three(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, requires_ffmpeg: None
) -> Callable[[str], None]:
    """Adds ``camA/rec``, ``camB/rec`` or ``clips/rec.mp4`` to the source by name."""
    del requires_ffmpeg

    def add(name: str) -> None:
        if name == "video":
            _ = video(stores / "clips" / "rec.mp4")
        else:
            _ = motif_store(make_imgstore, stores / f"cam{name}" / "rec", name)
        if name == "A":
            _ = scan(dataset)
            redeclare_media_source(dataset, stores, camera_sets=PAIR)

    return add


def test_a_frame_run_keeps_the_store_unnamed_beside_a_named_camera(
    dataset: Dataset, entry_of_three: Callable[[str], None]
) -> None:
    entry_of_three("A")
    run_id = frame_run(dataset, "rec")
    entry_of_three("B")
    joined = scan(dataset)
    held = {"camA/rec": ("rec", ""), "camB/rec": ("rec", "B")}
    assert cameras_by_name(dataset) == held
    assert problems(joined) == ["camera_unnamed"]
    assert run_id in joined[0].message

    entry_of_three("video")
    with_video = scan(dataset)
    assert cameras_by_name(dataset) == held
    assert problems(with_video) == ["camera_unnamed", "file_left_out"]
    assert scan_changing_nothing(dataset) == with_video

    drop_frames(dataset)
    found = scan(dataset)

    assert cameras_by_name(dataset) == {
        "camA/rec": ("rec", "A"),
        "camB/rec": ("rec", "B"),
        "clips/rec.mp4": ("rec", ""),
    }
    assert problems(found) == ["camera_named"]


@pytest.mark.parametrize(
    "steps",
    [(("B", "video"),), (("B",), ("video",)), (("video",), ("B",))],
    ids=["one-scan", "store-first", "video-first"],
)
def test_tracks_do_not_hold_the_store_beside_a_named_camera(
    dataset: Dataset,
    entry_of_three: Callable[[str], None],
    steps: tuple[tuple[str, ...], ...],
) -> None:
    """Any order of the writes ends with the cameras of one write."""
    entry_of_three("A")
    run_id = tracker_table(dataset, "rec")
    named: list[ScanFinding] = []
    found: tuple[ScanFinding, ...] = ()
    for added in steps:
        for name in added:
            entry_of_three(name)
        found = scan(dataset)
        named.extend(f for f in found if f.problem == "camera_named")

    assert cameras_by_name(dataset) == {
        "camA/rec": ("rec", "A"),
        "camB/rec": ("rec", "B"),
        "clips/rec.mp4": ("rec", ""),
    }
    assert "file_left_out" not in problems(found)
    (finding,) = named
    assert run_id in finding.message
    assert scan_changing_nothing(dataset) == ()


def test_a_frame_run_decides_where_tracks_are_there_too(
    dataset: Dataset, entry_of_three: Callable[[str], None]
) -> None:
    entry_of_three("A")
    frames, tracks = frame_run(dataset, "rec"), tracker_table(dataset, "rec")
    entry_of_three("B")
    entry_of_three("video")

    found = scan(dataset)

    assert cameras_by_name(dataset) == {
        "camA/rec": ("rec", ""),
        "camB/rec": ("rec", "B"),
    }
    assert problems(found) == ["camera_unnamed", "file_left_out"]
    for finding in found:
        assert frames in finding.message
        assert tracks not in finding.message
        assert "reconcile" not in finding.message


@pytest.mark.parametrize("tracked", [False, True])
@pytest.mark.parametrize("release", ["reassign", "third-store"])
def test_an_unnamed_camera_stays_until_media_joins_or_a_scan_reassigns(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    entry_of_three: Callable[[str], None],
    release: str,
    tracked: bool,
) -> None:
    """Without the frame run nothing holds the store, tracks included."""
    entry_of_three("A")
    _ = frame_run(dataset, "rec")
    variant = tracker_table(dataset, "rec") if tracked else ""
    entry_of_three("B")
    _ = scan(dataset)
    drop_frames(dataset)

    unnamed = scan_changing_nothing(dataset)
    assert problems(unnamed) == ["camera_unnamed"]
    assert "reassign=True" in unnamed[0].message

    if release == "third-store":
        redeclare_media_source(dataset, stores, camera_sets=(("A", "B", "C"),))
        _ = motif_store(make_imgstore, stores / "camC" / "rec", "C")
        found = scan(dataset)
    else:
        found = scan(dataset, reassign=True)

    cameras = {name: camera for name, (_, camera) in cameras_by_name(dataset).items()}
    assert cameras["camA/rec"] == "A"
    assert cameras["camB/rec"] == "B"
    assert problems(found) == ["camera_named"]
    assert ("mosaic reconcile" in found[0].message) is tracked
    assert variant in found[0].message


# --- rows of an earlier release ---------------------------------------------------


def test_old_rows_keep_every_identity_cell(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    paths = [motif_store(make_imgstore, stores / f"rec.{s}", s) for s in "AB"]
    _ = scan(dataset)
    old_rows(dataset)
    before = placed_media(dataset)

    found = scan_changing_nothing(dataset)

    assert before == [("", "rec.A", "A", "0"), ("", "rec.B", "B", "0")]
    (kept,) = found
    assert (kept.problem, kept.count) == ("identity_kept", 2)
    assert set(kept.sample) == {str(path.resolve()) for path in paths}
    assert scan(dataset, reassign=True) == ()
    assert placed_media(dataset) == [("", "rec.A", "", "0"), ("", "rec.B", "", "0")]


def test_an_old_row_beside_a_plain_video_is_what_the_rule_gives(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, requires_ffmpeg: None
) -> None:
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = video(stores / "rec.A.mp4")
    _ = scan(dataset)
    old_rows(dataset)

    assert scan_changing_nothing(dataset) == ()
    assert scan_changing_nothing(dataset, reassign=True) == ()


# --- the name that a kept row is derived from -------------------------------------


@pytest.mark.parametrize("camera", ["", "A"])
@pytest.mark.parametrize("keymap", [(), ("rec",), ("rec.A",), ("rec", "rec.A")])
@pytest.mark.parametrize(
    ("in_set", "committed", "expected", "reported"),
    [
        (True, "rec", "bare", None),
        (True, "rec.A", "full", True),
        (True, "gone", "itself", True),
        (False, "rec", "bare", True),
        (False, "gone", "full", None),
        (False, "rec.A", "full", None),
    ],
    ids=["set-bare", "set-full", "set-neither", "bare", "neither", "full"],
)
def test_the_entry_of_an_indexed_store(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    in_set: bool,
    committed: str,
    expected: str,
    reported: bool | None,
    keymap: tuple[str, ...],
    camera: str,
) -> None:
    """Each row of the rule, whether or not tracks give a name another entry.

    The keymap gives a name the group ``g``, so a kept name follows its tracks.
    """
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    redeclare_media_source(dataset, stores, camera_sets=PAIR if in_set else ())
    _ = scan(dataset)
    edit_media_rows(
        dataset, group="", sequence=committed, sequence_safe=committed, camera=camera
    )
    for name in keymap:
        add_tracks_table(dataset, "v1", track_table("g", name))

    found = scan(dataset)

    names = {"bare": "rec", "full": "rec.A"}
    if expected == "itself":
        entry = ("", committed)
    else:
        name = names[expected]
        entry = ("g" if name in keymap else "", name)
    assert placed_media(dataset) == [(*entry, camera, "0")]
    if reported is None:
        # The entry is the derived one, and the camera may still not be.
        reported = camera != ("A" if in_set else "")
    assert problems(found) == (["identity_kept"] if reported else [])
    assert scan_changing_nothing(dataset) == found


def test_two_stores_whose_keymap_entry_is_gone_stay_together(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    add_tracks_table(dataset, "v1", track_table("g", "rec"))
    for serial in "AB":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial)
    _ = scan(dataset)
    drop_tracks_rows(dataset)
    together = [("g", "rec", "A", "0"), ("g", "rec", "B", "0")]
    assert placed_media(dataset) == together

    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]

    _ = scan(dataset, reassign=True)
    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]


def test_a_store_of_a_removed_set_keeps_the_entry_of_its_frames(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    run_id = extract_frames(dataset, ExtractFramesParams(n_frames=2, method="uniform"))
    redeclare_media_source(dataset, stores)

    for _ in range(2):
        assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]

    assert placed_media(dataset) == [("", "rec", "A", "0")]
    assert (dataset.get_root("frames") / "uniform" / run_id / "rec" / "A").is_dir()


def test_the_store_left_of_a_removed_set_keeps_its_entry(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    second = motif_store(make_imgstore, stores / "rec.B", "B")
    _ = scan(dataset)
    redeclare_media_source(dataset, stores)
    shutil.rmtree(second)

    assert problems(scan(dataset)) == ["identity_kept"]
    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]
    assert placed_media(dataset) == [("", "rec", "A", "0")]


def test_a_store_that_a_prefix_named_keeps_its_entry_without_the_tracks(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    stores = motif_store(make_imgstore, tmp_path / "stores" / "rec.A", "A").parent
    dataset = make_dataset(tmp_path / "dataset")
    add_tracks_table(dataset, "v1", track_table("", "rec"))
    _ = dataset.index_media([stores], sequence_match_mode="prefix")
    assert placed_media(dataset) == [("", "rec", "", "0")]
    drop_tracks_rows(dataset)
    declare_media_source(dataset, stores)

    for _ in range(2):
        assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]
    _ = scan(dataset, reassign=True)

    assert placed_media(dataset) == [("", "rec.A", "", "0")]


# --- a sibling after the set is declared ------------------------------------------


def test_a_sibling_of_a_store_named_by_its_serial_starts_the_shared_entry(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "rec.B", "B")

    assert problems(scan(dataset)) == ["identity_kept"]

    assert placed_media(dataset) == [("", "rec", "B", "0"), ("", "rec.A", "", "0")]
    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]
    assert scan(dataset, reassign=True) == ()
    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]


@pytest.mark.parametrize("output", [frame_run, frame_prediction, media_variant])
def test_a_sibling_of_a_store_with_frames_leaves_it_unnamed(
    dataset: Dataset, entry_of_three: Callable[[str], None], output: Output
) -> None:
    entry_of_three("A")
    run_id = output(dataset, "rec", "")
    entry_of_three("B")

    found = scan(dataset)

    assert placed_media(dataset) == [("", "rec", "", "0"), ("", "rec", "B", "0")]
    assert problems(found) == ["camera_unnamed"]
    assert run_id in found[0].message
    assert "reconcile" not in found[0].message


def test_a_sibling_of_an_untracked_store_names_it_without_advice(
    dataset: Dataset, entry_of_three: Callable[[str], None]
) -> None:
    entry_of_three("A")
    entry_of_three("B")

    found = scan(dataset)

    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]
    message = message_of(found, "camera_named")
    assert "reconcile" not in message
    assert "mosaic track" not in message
    assert "name no camera" not in message


def made_from_a_tracker(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracker's table and one made from it, and return the second."""
    return table_made_from(dataset, sequence, tracker_table(dataset, sequence, camera))


def table_without_a_variant(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracker's table whose row names no variant."""
    run_id = tracker_table(dataset, sequence, camera)
    path = dataset.get_root("tracks") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows["run_id"] == run_id, "run_id"] = ""
    rows.to_csv(path, index=False)
    return ""


@pytest.mark.parametrize(
    ("output", "said", "unsaid"),
    [
        (tracker_table, ["mosaic reconcile", "--apply"], ["resample-tracks"]),
        (inference_table, ["mosaic reconcile", "--apply"], ["resample-tracks"]),
        (
            made_from_a_tracker,
            ["mosaic reconcile", "--apply", "resample-tracks"],
            ["per camera first"],
        ),
        (orphaned_table, ["resample-tracks", "per camera first"], ["reconcile"]),
        (table_without_a_variant, ["mosaic track trex"], ["reconcile"]),
        (tracker_run, ["mosaic track trex"], ["reconcile"]),
    ],
)
def test_the_advice_follows_the_tracks_of_the_unnamed_camera(
    dataset: Dataset,
    entry_of_three: Callable[[str], None],
    output: Output,
    said: list[str],
    unsaid: list[str],
) -> None:
    entry_of_three("A")
    run_id = output(dataset, "rec", "")
    entry_of_three("B")
    tracks = sorted(dataset.get_root("tracks").rglob("*.parquet"))

    found = scan(dataset)

    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]
    message = message_of(found, "camera_named")
    assert run_id in message
    assert "Tracks of several cameras that name none" in message
    assert "will move" not in message
    assert [text for text in said if text not in message] == []
    assert [text for text in unsaid if text in message] == []
    if "mosaic reconcile" in said:
        # A variant with a recording still to join does not move.
        assert message.index("second camera") < message.index("mosaic reconcile")
    assert sorted(dataset.get_root("tracks").rglob("*.parquet")) == tracks


# --- a store that moved -----------------------------------------------------------


def test_a_moved_store_keeps_its_camera_and_a_copy_has_none(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    first = motif_store(make_imgstore, stores / "day1" / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = shutil.copytree(first, stores / "day1" / "copy.A")
    _ = scan(dataset)
    assert cameras_by_name(dataset) == {
        "day1/rec.A": ("rec.A", "A"),
        "day1/copy.A": ("copy.A", ""),
    }
    shutil.rmtree(stores / "day1" / "copy.A")
    _ = scan(dataset)

    _ = shutil.move(first, stores / "day2" / "rec.A")
    _ = scan(dataset)

    assert cameras_by_name(dataset) == {"day2/rec.A": ("rec.A", "A")}


def test_a_moved_store_that_was_assigned_keeps_its_camera_alone(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    first = motif_store(make_imgstore, stores / "day1" / "rec.A", "A")
    _ = dataset.write_media_index(
        [MediaIndexScope(directory=first, group="g", sequence="s")]
    )
    edit_media_rows(dataset, camera="A")
    (stores / "day2").mkdir()
    _ = shutil.move(first, stores / "day2" / "rec.A")

    _ = scan(dataset)

    assert placed_media(dataset) == [("", "rec.A", "A", "0")]


# --- reassigning ------------------------------------------------------------------


@pytest.mark.parametrize(
    "output", [frame_run, media_variant, tracker_table, tracker_run]
)
def test_an_output_of_the_named_camera_holds_it(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, output: Output
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    run_id = output(dataset, "rec.A", "A")

    found = scan_changing_nothing(dataset, reassign=True)

    assert placed_media(dataset) == [("", "rec.A", "A", "0")]
    assert problems(found) == ["kept_with_outputs"]
    assert run_id in found[0].message


def converted_labels(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record converted labels, which name no camera."""
    del camera
    _ = add_labels(dataset, "", sequence, [(0, 0, 1, 0)])
    return ""


def feature_run(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a feature run, which names no camera."""
    del camera
    _ = add_feature_run(dataset, "speed-angvel", "0.1-0e0e0e0e0e", [("", sequence)])
    return ""


def blank_tracker_table(dataset: Dataset, sequence: str, camera: str = "") -> str:
    """Record a tracker's table that names no camera."""
    del camera
    return tracker_table(dataset, sequence)


@pytest.mark.parametrize(
    "output",
    [
        imported_table,
        unstored_import,
        converted_labels,
        feature_run,
        blank_tracker_table,
    ],
)
def test_an_output_that_names_no_camera_does_not_hold_a_named_one(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, output: Output
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = output(dataset, "rec.A", "A")

    assert scan(dataset, reassign=True) == ()

    assert placed_media(dataset) == [("", "rec.A", "", "0")]


def test_a_frame_run_of_a_linked_dataset_does_not_hold_a_camera(
    tmp_path: Path, dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = frame_run(dataset, "rec.A", "A")
    copy = copy_of(dataset, tmp_path / "copy")
    declare_media_source(copy, stores)

    assert scan(copy, reassign=True) == ()

    assert placed_media(copy) == [("", "rec.A", "", "0")]


def test_the_camera_of_a_frame_run_holds_without_the_tracking_kinds(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = frame_run(dataset, "rec.A", "A")
    forget_tracking_kinds(monkeypatch)

    assert problems(scan_changing_nothing(dataset, reassign=True)) == [
        "kept_with_outputs"
    ]


def test_a_tracked_store_that_is_alone_has_no_camera_to_take(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    _ = tracker_table(dataset, "rec.A")

    assert scan_changing_nothing(dataset, reassign=True) == ()


@pytest.mark.parametrize("output", [frame_run, tracker_table])
def test_a_store_of_a_set_that_outputs_keep_unnamed_is_reported(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, output: Output
) -> None:
    """The scan that ``identity_kept`` advises says why it changed nothing."""
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    run_id = output(dataset, "rec", "")
    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]

    found = scan_changing_nothing(dataset, reassign=True)

    assert problems(found) == ["kept_with_outputs"]
    assert run_id in found[0].message
    assert "name no camera" in found[0].message
    assert ("other cameras" in found[0].message) is (output is tracker_table)


def test_a_lone_store_of_a_set_is_named_for_its_set(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    redeclare_media_source(dataset, stores, camera_sets=PAIR)

    message = message_of(scan(dataset, reassign=True), "camera_named")

    assert placed_media(dataset) == [("", "rec", "A", "0")]
    assert "a camera set declares their serial" in message


def assign(dataset: Dataset, clip: Path, sequence: str, camera: str = "") -> None:
    """Index *clip* as a camera of an entry, as a caller assigns it."""
    scope = MediaIndexScope(files=(clip,), group="", sequence=sequence, camera=camera)
    _ = dataset.write_media_index([scope])


def assign_beside_unnamed(dataset: Dataset, clip: Path) -> None:
    """Index *clip* as camera ``top`` of ``rec``, whose store stays without a camera.

    A frame run holds the store during the write and is removed afterwards.
    """
    _ = frame_run(dataset, "rec")
    assign(dataset, clip, "rec", "top")
    drop_frames(dataset)


def test_the_remedy_for_an_unnamed_store_keeps_what_a_scope_joined(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A reassigning scan would take the assigned store out of the entry again."""
    first = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    _ = frame_run(dataset, "rec.A")
    second = motif_store(make_imgstore, stores / "rec.B", "B")
    _ = capsys.readouterr()

    assign(dataset, second, "rec.A")

    unnamed = [("", "rec.A", "", "0"), ("", "rec.A", "B", "0")]
    assert placed_media(dataset) == unnamed
    remedy = "index it with a MediaIndexScope of camera='A'"
    printed = capsys.readouterr()
    assert f"Remove them, then {remedy}" in printed.out + printed.err
    assert remedy in message_of(scan(dataset), "camera_unnamed")

    drop_frames(dataset)
    assert remedy in message_of(scan_changing_nothing(dataset), "camera_unnamed")
    assign(dataset, first, "rec.A", "A")

    named = [("", "rec.A", "A", "0"), ("", "rec.A", "B", "0")]
    assert placed_media(dataset) == named
    assert scan(dataset) == ()
    assert placed_media(dataset) == named


def test_the_remedy_for_an_unnamed_store_without_assigned_media_is_a_scan(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    _ = frame_run(dataset, "rec")
    _ = motif_store(make_imgstore, stores / "camB" / "rec", "B")
    redeclare_media_source(dataset, stores, camera_sets=PAIR)

    message = message_of(scan(dataset), "camera_unnamed")

    assert "Remove them, then scan with reassign=True" in message
    assert "MediaIndexScope" not in message
    drop_frames(dataset)
    _ = scan(dataset, reassign=True)
    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]


def test_one_message_about_two_entries_undoes_no_assignment(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The entry that the message names has no assigned media, and the other has."""
    for name in ("one.A", "two.A"):
        _ = motif_store(make_imgstore, stores / name, "A")
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    _ = frame_run(dataset, "rec")
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "camB" / "rec", "B")
    _ = scan(dataset)
    _ = frame_run(dataset, "two.A")
    assign(dataset, motif_store(make_imgstore, stores / "two.B", "B"), "two.A")

    message = message_of(scan(dataset), "camera_unnamed")

    assert message.startswith("2 store(s)")
    assert "index it with a MediaIndexScope of camera='A'" in message
    assert "reassign" not in message


@pytest.mark.parametrize("output", [frame_run, tracker_table])
def test_a_reassigned_video_settles_beside_an_unnamed_store_in_one_scan(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    output: Output,
) -> None:
    """The store was beside a named camera, so its tracks were not in use.

    A frame run would become one of the video, and keeps both as they were.
    """
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    assign_beside_unnamed(dataset, video(stores / "clips" / "rec.mp4"))
    run_id = output(dataset, "rec", "")

    found = scan(dataset, reassign=True)

    if output is frame_run:
        assert cameras_by_name(dataset) == {
            "camA/rec": ("rec", ""),
            "clips/rec.mp4": ("rec", "top"),
        }
        assert problems(found) == ["camera_unnamed", "file_left_out"]
    else:
        assert cameras_by_name(dataset) == {
            "camA/rec": ("rec", "A"),
            "clips/rec.mp4": ("rec", ""),
        }
        assert problems(found) == ["camera_named"]
        rows = read_tracks_index(dataset)
        cameras = TracksCameras(dataset)
        assert [cameras.unknown(row) for row in index_records(rows)] == [True]
    assert run_id in found[0].message
    again = scan_changing_nothing(dataset, reassign=True)
    assert problems(again) == (problems(found) if output is frame_run else [])


def test_a_file_joins_a_store_that_a_kept_row_releases(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, requires_ffmpeg: None
) -> None:
    """A video that cannot leave an entry gives the store there its serial."""
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = motif_store(make_imgstore, stores / "camB" / "other", "B")
    _ = scan(dataset)
    assign_beside_unnamed(dataset, video(stores / "clips" / "other.mp4"))
    _ = frame_run(dataset, "other")
    _ = tracker_table(dataset, "rec")
    _ = video(stores / "clips" / "rec.mp4")

    found = scan(dataset, reassign=True)

    assert cameras_by_name(dataset) == {
        "camA/rec": ("rec", "A"),
        "camB/other": ("other", ""),
        "clips/other.mp4": ("rec", "top"),
        "clips/rec.mp4": ("rec", ""),
    }
    assert problems(found) == ["camera_named", "file_left_out"]
    assert "'rec' at camera 'top'" in message_of(found, "file_left_out")
    _ = scan_changing_nothing(dataset, reassign=True)


@pytest.mark.parametrize("output", [None, frame_run, tracker_table, imported_table])
@pytest.mark.parametrize("indexed", ["", "A"])
@pytest.mark.parametrize("name", ["rec", "rec.A"])
@pytest.mark.parametrize("in_set", [False, True])
@pytest.mark.parametrize(
    "joining", [(), ("video",), ("top",), ("B",), ("B", "video")], ids="-".join
)
def test_a_second_reassigning_scan_changes_nothing(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    joining: tuple[str, ...],
    in_set: bool,
    name: str,
    indexed: str,
    output: Output | None,
) -> None:
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "camA" / name, "A")
    _ = scan(dataset)
    edit_media_rows(dataset, camera=indexed)
    if output is not None:
        _ = output(dataset, name, indexed)
    if in_set:
        redeclare_media_source(dataset, stores, camera_sets=PAIR)
    if "B" in joining:
        sibling = name.replace("A", "B")
        _ = motif_store(make_imgstore, stores / "camB" / sibling, "B")
    if "video" in joining or "top" in joining:
        clip = video(stores / "clips" / f"{name}.mp4")
        if "top" in joining:
            assign(dataset, clip, name, "top")

    if "B" in joining and not in_set and name == "rec":
        # Two recordings that share a name, which every scan refuses.
        with pytest.raises(StoreGroupingError):
            _ = scan(dataset, reassign=True)
        return
    first = scan(dataset, reassign=True)

    again = scan_changing_nothing(dataset, reassign=True)
    # A name is given once. Everything else that a scan leaves is still so.
    assert again == tuple(f for f in first if f.problem != "camera_named")


@pytest.fixture
def store_to_move(dataset: Dataset, stores: Path, make_imgstore: MakeStore) -> Dataset:
    """The dataset with ``rec.A`` indexed alone and its set declared afterwards."""
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    return dataset


@pytest.mark.parametrize("output", [imported_table, unstored_import])
def test_imported_tracks_hold_the_entry_of_a_store(
    store_to_move: Dataset, output: Callable[[Dataset, str], str]
) -> None:
    run_id = output(store_to_move, "rec.A")
    found = scan_changing_nothing(store_to_move, reassign=True)

    assert placed_media(store_to_move) == [("", "rec.A", "", "0")]
    message = message_of(found, "kept_with_outputs")
    assert run_id in message
    assert "'rec'" in message
    assert "that mosaic computed" in message
    assert "give the entry the name" in message
    assert "MediaIndexScope" not in message
    assert scan_changing_nothing(store_to_move, reassign=True) == found


@pytest.mark.parametrize("indexed", [False, True], ids=["new", "indexed-before"])
@pytest.mark.parametrize("others", ["B", "BC"])
def test_a_scope_joins_the_other_stores_of_a_set_to_the_tracks(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    others: str,
    indexed: bool,
) -> None:
    """One scope takes them all while the set is declared, and a scan keeps them."""
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    run_id = tracker_table(dataset, "rec.A")
    files = [
        motif_store(make_imgstore, stores / f"rec.{serial}", serial)
        for serial in others
    ]
    if indexed:
        _ = scan(dataset)
    redeclare_media_source(dataset, stores, camera_sets=(("A", *others),))

    message = message_of(scan(dataset, reassign=True), "kept_with_outputs")

    assert run_id in message
    assert message.endswith(
        "To keep its tracks, index the other stores of the recording in 'rec.A' "
        "with a MediaIndexScope"
    )
    _ = dataset.write_media_index(
        [MediaIndexScope(files=tuple(files), group="", sequence="rec.A")]
    )
    joined = [("", "rec.A", serial, "0") for serial in ("A", *others)]
    assert placed_media(dataset) == joined
    _ = scan_changing_nothing(dataset)


def test_no_scope_is_named_when_the_set_is_together(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """Neither store name gives the entry, whose tracks row is gone."""
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    add_tracks_table(dataset, "v1", track_table("g", "rec"))
    for serial in "AB":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial)
    _ = scan(dataset)
    drop_tracks_rows(dataset)
    _ = extract_frames(dataset, ExtractFramesParams(n_frames=2, method="uniform"))

    found = scan_changing_nothing(dataset, reassign=True)

    assert "MediaIndexScope" not in message_of(found, "kept_with_outputs")
    _ = scan_changing_nothing(dataset)
    together = [("g", "rec", "A", "0"), ("g", "rec", "B", "0")]
    assert placed_media(dataset) == together


def test_no_scope_is_named_for_a_store_with_outputs_of_its_own(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The scope would leave the outputs of the other store without media."""
    for serial in "AB":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial)
    _ = scan(dataset)
    for serial in "AB":
        _ = tracker_table(dataset, f"rec.{serial}")
    redeclare_media_source(dataset, stores, camera_sets=PAIR)

    found = scan_changing_nothing(dataset, reassign=True)

    assert "MediaIndexScope" not in message_of(found, "kept_with_outputs")


@pytest.mark.parametrize("output", [None, tracker_table, frame_run])
def test_no_scope_is_named_for_a_store_with_outputs_in_the_shared_entry(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
    output: Output | None,
) -> None:
    """The second store is in the entry of the set already, tracked there or not."""
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    run_id = tracker_table(dataset, "rec.A")
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "rec.B", "B")
    _ = scan(dataset)
    if output is not None:
        _ = output(dataset, "rec", "B")
    calls: list[str] = []

    def listing(*_args: object, **_kwargs: object) -> None:
        calls.append("listed")

    monkeypatch.setattr(
        inventory_module, "inventory", observed(inventory_module.inventory, listing)
    )

    message = message_of(
        scan_changing_nothing(dataset, reassign=True), "kept_with_outputs"
    )

    assert calls == ["listed"]
    assert run_id in message
    assert ("MediaIndexScope" in message) == (output is None)
    apart = [("", "rec", "B", "0"), ("", "rec.A", "", "0")]
    assert placed_media(dataset) == apart


def test_the_entry_of_a_removed_set_is_not_kept_by_a_scope(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The message names no scope, because no set joins the stores."""
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    _ = imported_table(dataset, "rec")
    redeclare_media_source(dataset, stores)

    found = scan_changing_nothing(dataset, reassign=True)

    assert "MediaIndexScope" not in message_of(found, "kept_with_outputs")


def test_a_conversion_without_a_table_holds_a_store_until_its_row_is_dropped(
    store_to_move: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The sibling joins the set at once, and the first store follows it."""
    _ = unstored_import(store_to_move, "rec.A")
    raw_of(store_to_move, "rec.A").unlink()
    _ = motif_store(make_imgstore, stores / "rec.B", "B")

    assert problems(scan(store_to_move)) == ["identity_kept"]
    found = scan_changing_nothing(store_to_move, reassign=True)

    assert problems(found) == ["kept_with_outputs"]
    apart = [("", "rec", "B", "0"), ("", "rec.A", "", "0")]
    assert placed_media(store_to_move) == apart

    _ = store_to_move.drop_entries(scope=Scope(entries=[("", "rec.A")]))
    assert scan(store_to_move, reassign=True) == ()
    joined = [("", "rec", "A", "0"), ("", "rec", "B", "0")]
    assert placed_media(store_to_move) == joined


def test_a_conversion_without_a_table_is_measured_again_after_a_sibling_joins(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    """The scan names the store's camera, and the read says that the media changed."""
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    run_id = unstored_import(dataset, "rec")
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    _ = motif_store(make_imgstore, stores / "camB" / "rec", "B")

    found = scan(dataset)

    assert placed_media(dataset) == [("", "rec", "A", "0"), ("", "rec", "B", "0")]
    message = message_of(found, "camera_named")
    assert run_id not in message
    assert "reconcile" not in message
    with registered_read_converters():
        with pytest.raises(SourceReadFailed, match="the media of the entry changed"):
            _ = dataset.load_tracks("", "rec", auto_convert=False)
        assert convert_as_source(dataset).ok
        assert len(dataset.load_tracks("", "rec", auto_convert=False)) == 2


def test_a_store_that_stays_in_its_entry_is_named_beside_a_new_video(
    store_to_move: Dataset, stores: Path, requires_ffmpeg: None
) -> None:
    del requires_ffmpeg
    _ = imported_table(store_to_move, "rec.A")
    _ = video(stores / "rec.A.mp4")

    found = scan(store_to_move, reassign=True)

    assert cameras_by_name(store_to_move) == {
        "rec.A": ("rec.A", "A"),
        "rec.A.mp4": ("rec.A", ""),
    }
    assert problems(found) == ["camera_named", "kept_with_outputs"]


def test_tracks_of_a_linked_dataset_do_not_hold_an_entry(
    tmp_path: Path, store_to_move: Dataset, stores: Path
) -> None:
    _ = imported_table(store_to_move, "rec.A")
    copy = copy_of(store_to_move, tmp_path / "copy")
    declare_media_source(copy, stores, camera_sets=PAIR)

    assert scan(copy, reassign=True) == ()

    assert placed_media(copy) == [("", "rec", "A", "0")]


@pytest.mark.parametrize(
    ("outputs", "joins"),
    [
        ([imported_table], True),
        ([unstored_import], True),
        ([imported_table, "resampled"], True),
        ([tracker_table], False),
        ([orphaned_table], False),
    ],
    ids=["imported", "unstored", "resampled-import", "tracked", "resampled-tracks"],
)
def test_imported_tracks_never_hold_a_camera(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    outputs: Sequence[Output | str],
    joins: bool,
) -> None:
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    run_id = ""
    for output in outputs:
        run_id = (
            table_made_from(dataset, "rec.A", run_id)
            if isinstance(output, str)
            else output(dataset, "rec.A", "")
        )
    _ = video(stores / "rec.A.mp4")

    found = scan(dataset)

    if joins:
        assert cameras_by_name(dataset)["rec.A"] == ("rec.A", "A")
        message = message_of(found, "camera_named")
        assert run_id not in message
        assert "reconcile" not in message
        assert "name no camera" not in message
    else:
        assert cameras_by_name(dataset) == {"rec.A": ("rec.A", "")}
        assert run_id in message_of(found, "file_left_out")


def test_an_arena_layout_holds_the_camera_that_it_is_declared_for(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    layout = ArenaLayout(
        width=64,
        height=48,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=64, y1=48)),),
    )
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = dataset.set_arena_layout(layout, group="", sequence="rec.A", camera="A")

    found = scan_changing_nothing(dataset, reassign=True)
    assert "arena layout" in message_of(found, "kept_with_outputs")

    _ = dataset.set_arena_layout(layout, group="", sequence="rec.A")
    assert scan(dataset, reassign=True) == ()
    assert placed_media(dataset) == [("", "rec.A", "", "0")]


def test_outputs_that_cannot_be_listed_keep_the_entry(
    store_to_move: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = frame_run(store_to_move, "another")
    forget_tracking_kinds(monkeypatch)

    found = scan_changing_nothing(store_to_move, reassign=True)

    assert placed_media(store_to_move) == [("", "rec.A", "", "0")]
    assert "register_ops" in message_of(found, "kept_with_outputs")


# --- what a scan reads of the tracks -------------------------------------------------


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each parquet table and raw tracks file that is opened."""
    names: list[str] = []

    def note(path: object, *_args: object, **_kwargs: object) -> None:
        if isinstance(path, str | Path) and Path(path).suffix in (".parquet", ".rt"):
            names.append(Path(path).name)

    for module, name in (
        (pq, "ParquetFile"),
        (pq, "read_table"),
        (pq, "read_schema"),
        (pq, "read_metadata"),
        (pd, "read_parquet"),
        (io, "open"),
        (builtins, "open"),
    ):
        monkeypatch.setattr(module, name, observed(getattr(module, name), note))
    return names


@pytest.mark.parametrize("reassign", [False, True])
def test_a_scan_opens_no_tracks_table_and_no_raw_tracks_file(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    opened: list[str],
    reassign: bool,
) -> None:
    """A store joins a set and a pattern names a video, each with imported tracks."""
    del requires_ffmpeg
    names = ("camA/rec", "camA/rec.A")
    for name in names:
        _ = motif_store(make_imgstore, stores / name, "A")
    _ = video(stores / "day1" / "clip.mp4")
    _ = scan(dataset)
    for sequence in ("rec", "clip"):
        _ = unstored_import(dataset, sequence)
    stored = imported_table(dataset, "rec.A")
    _ = dataset.remove_scan_source("media", stores.name)
    dataset.add_scan_source(
        MediaScanSource(
            id=stores.name,
            path=str(stores),
            camera_sets=PAIR,
            entry_pattern=r"^(?P<sequence>day\d)/clip\.mp4$",
        )
    )
    _ = motif_store(make_imgstore, stores / "camB" / "rec", "B")
    opened.clear()

    found = scan(dataset, reassign=reassign)

    assert opened == []
    kept = "kept_with_outputs" if reassign else "identity_kept"
    assert problems(found) == ["camera_named", kept]
    assert cameras_by_name(dataset) == {
        "camA/rec": ("rec", "A"),
        "camB/rec": ("rec", "B"),
        "camA/rec.A": ("rec.A", ""),
        "day1/clip.mp4": ("clip", ""),
    }
    # What follows shows that such a read is noted.
    with registered_read_converters():
        _ = dataset.load_tracks("", "clip", auto_convert=False)
    assert "clip.rt" in opened
    _ = dataset.load_tracks("", "rec.A", run_id=stored, auto_convert=False)
    assert "rec.A.parquet" in opened


# --- when the outputs are listed --------------------------------------------------


def test_the_outputs_are_listed_once_and_outside_the_lock(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mosaic.core.media.camera_outputs as camera_outputs_module

    del requires_ffmpeg
    calls: list[str] = []
    index = dataset.get_root("media_raw") / "index.csv"

    def called(name: str) -> Callable[..., None]:
        def record(*_args: object, **_kwargs: object) -> None:
            assert not index_lock_held_by_this_thread(index)
            calls.append(name)

        return record

    monkeypatch.setattr(
        inventory_module,
        "inventory",
        observed(inventory_module.inventory, called("inventory")),
    )
    monkeypatch.setattr(
        camera_outputs_module,
        "camera_outputs",
        observed(camera_outputs_module.camera_outputs, called("cameras")),
    )
    for name in ("one.A", "two.A"):
        _ = motif_store(make_imgstore, stores / name, "A")
    _ = scan(dataset)
    _ = scan(dataset)
    _ = scan(dataset, reassign=True)
    assert calls == []

    _ = video(stores / "one.A.mp4")
    _ = scan(dataset)
    assert calls == ["cameras"]
    calls.clear()

    (stores / "one.A.mp4").unlink()
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    edit_media_rows(dataset, camera="")
    _ = scan(dataset)
    assert calls == []
    _ = scan(dataset, reassign=True)
    assert calls == ["inventory"]


def test_a_store_that_becomes_a_candidate_under_the_lock_is_kept(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another write indexes the store while the scan runs."""
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    index = dataset.get_root("media_raw") / "index.csv"
    indexed = index.read_bytes()
    index.unlink()
    redeclare_media_source(dataset, stores, camera_sets=PAIR)
    before_the_media_write(monkeypatch, lambda: index.write_bytes(indexed))

    found = scan(dataset, reassign=True)

    assert placed_media(dataset) == [("", "rec.A", "", "0")]
    assert "scan again" in message_of(found, "kept_with_outputs").lower()


def test_a_file_that_is_assigned_under_the_lock_is_not_left_out(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    requires_ffmpeg: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del requires_ffmpeg
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    _ = frame_run(dataset, "rec.A")
    joining = video(stores / "rec.A.mp4")
    before_the_media_write(
        monkeypatch,
        lambda: dataset.write_media_index(
            [
                MediaIndexScope(
                    files=(joining,), group="", sequence="rec.A", camera="top"
                )
            ]
        ),
    )

    found = scan(dataset)

    assert cameras_by_name(dataset) == {
        "rec.A": ("rec.A", ""),
        "rec.A.mp4": ("rec.A", "top"),
    }
    assert "file_left_out" not in problems(found)


def test_an_assigned_plain_video_is_derived_again(
    dataset: Dataset, stores: Path, requires_ffmpeg: None
) -> None:
    del requires_ffmpeg
    clip = video(stores / "clip.mp4")
    _ = dataset.write_media_index(
        [MediaIndexScope(files=(clip,), group="g", sequence="s", camera="top")]
    )
    _ = extract_entry_camera(
        dataset,
        run_id=FRAMES_RUN,
        group="g",
        sequence="s",
        camera="top",
        sizes={0: (8, 8)},
    )

    assert scan(dataset, reassign=True) == ()

    assert placed_media(dataset) == [("", "clip", "", "0")]


# --- where the findings go --------------------------------------------------------


def test_the_command_and_the_mcp_scan_return_the_findings(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    manifest = dataset.manifest_path
    backend = LocalBackend([manifest], warm=False, start_driver=RecordingStarter())

    printed = runner.invoke(
        app, ["scan", "-m", str(manifest), "--kind", "media", "--json"]
    )
    returned = call_tool(
        backend, "manage_dataset", {"action": "scan", "dataset": dataset.manifest.uuid}
    )

    assert printed.exit_code == 0, printed.output
    (finding,) = json.loads(printed.stdout)["findings"]
    assert (finding["problem"], finding["source"]) == ("identity_kept", "stores")
    assert isinstance(returned, DatasetChange), returned
    assert problems(returned.findings) == ["identity_kept"]


def test_index_media_prints_the_findings(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    _ = capsys.readouterr()

    _ = dataset.index_media([stores])

    assert "[WARN] media scan: " in capsys.readouterr().err
    assert placed_media(dataset) == [("", "rec.A", "A", "0")]


@pytest.mark.parametrize("held", [False, True])
def test_a_further_part_of_a_serial_takes_the_camera_of_the_first(held: bool) -> None:
    """Also where a frame run keeps the first unnamed beside a named camera."""
    placed = place_cameras(
        [
            EntryMedia("A", "", indexed=""),
            EntryMedia("A", None),
            EntryMedia("B", None),
        ],
        lambda _old, _new: CameraHold(tracks=False, others=held),
    )

    first = "" if held else "A"
    assert placed.cameras == (first, first, "B")
