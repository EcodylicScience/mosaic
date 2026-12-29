"""What ``mosaic reconcile`` makes of tracks of a store that then gets a sibling.

A store of camera ``A`` is indexed alone and tracked, and a set that joins ``A`` and
``B`` is declared before the store of ``B`` is indexed. The scan names both cameras.
The tracks of the first name none, and reconcile moves them where the run recorded
which store it read.
"""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.media.facts_columns import media_row_uuid
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.reconcile import ReconcileFinding, ReconcileReport
from mosaic.core.pipeline.tracks_index import entry_tracks_row, read_tracks_index
from mosaic.core.scan_findings import ScanFinding
from mosaic.tracking import register_ops
from tests.helpers import (
    TRACKER_RUNS,
    PreCameraEntry,
    declare_media_source,
    install_fake_pose_inference,
    make_dataset,
    media_index_bytes,
    motif_store,
    placed_media,
    redeclare_media_source,
    tree_snapshot,
    video_store_maker,
    write_pre_camera_variant,
)

register_ops()

pytestmark = pytest.mark.media

SETS = (("A", "B", "C"),)


class Recordings:
    """A dataset whose source folder gains one H.264 store at a time."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.stores = base / "stores"
        self.stores.mkdir()
        self.dataset: Dataset = make_dataset(base / "dataset")
        declare_media_source(self.dataset, self.stores)

    def add(self, serial: str, *recordings: str) -> None:
        """Write the store of *serial* of each recording, with a uuid of its own."""
        for name in recordings:
            uuid = hashlib.sha256(f"{serial}/{name}".encode()).hexdigest()[:32]
            make = video_store_maker((4, 2), store_metadata={"uuid": uuid})
            _ = motif_store(make, self.stores / f"cam{serial}" / name, serial)

    def scan(self) -> ScanFinding | None:
        """Scan, and return the ``camera_named`` finding, if any."""
        findings = self.dataset.scan_media().findings
        named = [found for found in findings if found.problem == "camera_named"]
        assert len(named) < 2
        return named[0] if named else None

    def join(self, serial: str, *recordings: str) -> ScanFinding:
        """Declare the set, add the stores of *serial*, and scan them in."""
        redeclare_media_source(self.dataset, self.stores, camera_sets=SETS)
        self.add(serial, *recordings)
        named = self.scan()
        assert named is not None
        return named


@pytest.fixture
def recordings(tmp_path: Path, requires_ffmpeg: None) -> Recordings:
    del requires_ffmpeg
    return Recordings(tmp_path)


type Track = Callable[..., str]
"""Tracks the dataset, over a camera when one is given, and returns the run id."""


@pytest.fixture
def track(
    recordings: Recordings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Track:
    """Tracks with Ultralytics, whose tool is a fake."""
    install, params_of = TRACKER_RUNS["ultralytics"]
    _ = install(monkeypatch)
    params = params_of(tmp_path)

    def run(camera: str = "") -> str:
        named: dict[str, JsonValue] = {"camera": camera} if camera else {}
        return str(run_op(recordings.dataset, "ultralytics", {**params, **named}))

    return run


def finding_of(report: ReconcileReport, run_id: str) -> ReconcileFinding:
    """The finding of the tracks variant *run_id*."""
    (found,) = [
        finding
        for finding in report.findings
        if finding.old_address == run_id and finding.key == "tracks"
    ]
    return found


def tables(dataset: Dataset, run_id: str) -> dict[str, bytes]:
    """The bytes of each table of a variant, by file name."""
    directory = dataset.get_root("tracks") / run_id
    return {path.name: path.read_bytes() for path in directory.glob("*.parquet")}


def stays(recordings: Recordings, run_id: str) -> ReconcileFinding:
    """Reconcile, check that *run_id* is listed and unchanged, and return why."""
    directory = recordings.dataset.get_root("tracks") / run_id
    before = tree_snapshot(directory)
    report = recordings.dataset.reconcile(apply=True)
    found = finding_of(report, run_id)
    assert found.verdict == "identity_shift_recompute"
    assert report.errors == ()
    assert tree_snapshot(directory) == before
    assert run_id in set(read_tracks_index(recordings.dataset)["run_id"])
    return found


def moves(recordings: Recordings, run_id: str, count: int) -> str:
    """Reconcile, check that *run_id* moved to camera ``A``, and return the new id."""
    dataset = recordings.dataset
    before = tables(dataset, run_id)
    assert len(before) == count
    report = dataset.reconcile(apply=True)
    found = finding_of(report, run_id)
    assert found.verdict == "identity_shift_relocatable"
    assert f"(tracker_rows: {count})" in found.reason
    assert report.errors == ()
    rows = read_tracks_index(dataset)
    moved = rows[rows["run_id"] == found.new_address]
    assert set(moved["camera"]) == {"A"}
    assert run_id not in set(rows["run_id"])
    assert tables(dataset, found.new_address) == before
    return found.new_address


def entries(count: int) -> list[tuple[str, str, str, str]]:
    """The media rows of *count* recordings of the cameras ``A`` and ``B``."""
    return [("", f"rec{i + 1}", camera, "0") for i in range(count) for camera in "AB"]


def test_a_tracker_s_variant_moves_to_the_camera_of_the_store(
    recordings: Recordings, track: Track
) -> None:
    """The moved rows record the entry before its second camera, which is drift.

    The next run publishes the tables again from the unchanged output of the camera,
    and they then record the entry as it is.
    """
    dataset = recordings.dataset
    recordings.add("A", "rec1", "rec2")
    _ = recordings.scan()
    run_id = track()
    before = tables(dataset, run_id)

    named = recordings.join("B", "rec1", "rec2")

    assert placed_media(dataset) == entries(2)
    assert tables(dataset, run_id) == before
    assert named.count == 2
    assert run_id in named.message
    assert "--apply" in named.message

    new = moves(recordings, run_id, 2)

    def status() -> str:
        (record,) = [
            record
            for record in inventory(dataset, kinds=["tracks-variant"]).records
            if record.run_id == new
        ]
        return record.status

    assert status() == "complete-but-drifted"
    assert new == track("A")
    assert status() == "complete"
    assert tables(dataset, new) == before
    for sequence in ("rec1", "rec2"):
        row = entry_tracks_row(dataset, "", sequence, None)
        assert list(row["run_id"]) == [new]


def test_a_scope_joins_the_second_store_to_the_entry_of_the_tracks(
    recordings: Recordings, track: Track
) -> None:
    """The way that a scan names for a store whose set would move it from its tracks."""
    dataset, stores = recordings.dataset, recordings.stores
    recordings.add("A", "rec.A")
    _ = recordings.scan()
    run_id = track()
    recordings.add("B", "rec.B")
    redeclare_media_source(dataset, stores, camera_sets=SETS)
    held = dataset.scan_media(reassign=True).findings
    assert any("with a MediaIndexScope" in finding.message for finding in held)

    scope = MediaIndexScope(
        files=(stores / "camB" / "rec.B",), group="", sequence="rec.A"
    )
    _ = dataset.write_media_index([scope])

    expected = [("", "rec.A", "A", "0"), ("", "rec.A", "B", "0")]
    assert placed_media(dataset) == expected
    written = media_index_bytes(dataset)
    for _ in range(2):
        _ = recordings.scan()
        assert media_index_bytes(dataset) == written
    _ = moves(recordings, run_id, 1)


def test_a_variant_of_a_release_without_cameras_moves_too(
    recordings: Recordings,
) -> None:
    dataset = recordings.dataset
    recordings.add("A", "rec1", "rec2")
    _ = recordings.scan()
    run_id = write_pre_camera_variant(
        dataset,
        "trex",
        [
            PreCameraEntry(
                row["sequence"],
                video=dataset.resolve_path(row["abs_path"]),
                video_uid=media_row_uuid(row),
            )
            for row in dataset.read_media_index()
        ],
    )

    named = recordings.join("B", "rec1", "rec2")

    assert run_id in named.message
    _ = moves(recordings, run_id, 2)


def test_an_inference_variant_of_a_store_is_listed(
    recordings: Recordings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its marker names a chunk of the store, which no media row has."""
    dataset = recordings.dataset
    _ = install_fake_pose_inference(monkeypatch)
    model = tmp_path / "best.pt"
    _ = model.write_bytes(b"weights")
    recordings.add("A", "rec1")
    _ = recordings.scan()
    run_id = str(run_op(dataset, "infer-pose", {"model": str(model)}))

    named = recordings.join("B", "rec1")

    assert placed_media(dataset) == entries(1)
    assert run_id in named.message
    _ = stays(recordings, run_id)

    for camera in "AB":
        _ = run_op(dataset, "infer-pose", {"model": str(model), "camera": camera})
    report = dataset.reconcile(apply=True)
    assert finding_of(report, run_id).verdict == "ok"


def test_a_variant_whose_working_directory_was_swept_is_listed(
    recordings: Recordings, track: Track
) -> None:
    recordings.add("A", "rec1")
    _ = recordings.scan()
    run_id = track()
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=90)
    _ = recordings.dataset.sweep_tracking(apply=True, now=later)
    assert not (recordings.dataset.get_root("ultralytics") / run_id / "rec1").exists()

    named = recordings.join("B", "rec1")

    assert placed_media(recordings.dataset) == entries(1)
    assert run_id in named.message
    _ = stays(recordings, run_id)


@pytest.mark.parametrize("tracked_again", [False, True])
def test_a_variant_waits_for_the_sibling_of_each_recording(
    recordings: Recordings, track: Track, tracked_again: bool
) -> None:
    """Tracking the camera again before that makes the id that it would move to."""
    recordings.add("A", "rec1", "rec2")
    _ = recordings.scan()
    run_id = track()

    named = recordings.join("B", "rec1")
    assert run_id in named.message
    _ = stays(recordings, run_id)
    if tracked_again:
        _ = track("A")

    assert recordings.join("B", "rec2").count == 1
    assert placed_media(recordings.dataset) == entries(2)

    if tracked_again:
        assert "superseded" in stays(recordings, run_id).reason
    else:
        _ = moves(recordings, run_id, 2)


def test_a_variant_of_two_serials_is_listed(
    recordings: Recordings, track: Track
) -> None:
    recordings.add("A", "rec1")
    recordings.add("C", "rec2")
    _ = recordings.scan()
    run_id = track()

    named = recordings.join("B", "rec1", "rec2")

    assert placed_media(recordings.dataset) == [
        ("", "rec1", "A", "0"),
        ("", "rec1", "B", "0"),
        ("", "rec2", "B", "0"),
        ("", "rec2", "C", "0"),
    ]
    assert run_id in named.message
    _ = stays(recordings, run_id)


def test_a_table_made_from_the_variant_stays(
    recordings: Recordings, track: Track, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = recordings.dataset
    recordings.add("A", "rec1", "rec2")
    _ = recordings.scan()
    run_id = track()
    params: dict[str, JsonValue] = {"target_fps": 10.0, "source_tracks_run_id": run_id}
    derived = str(run_op(dataset, "resample-tracks", params))
    before = tables(dataset, derived)

    named = recordings.join("B", "rec1", "rec2")

    assert derived in named.message
    assert "resample-tracks" in named.message
    _ = capsys.readouterr()
    _ = moves(recordings, run_id, 2)
    assert any(derived in line for line in capsys.readouterr().err.splitlines())
    assert tables(dataset, derived) == before
    rows: pd.DataFrame = read_tracks_index(dataset)
    assert derived in set(rows["run_id"])
