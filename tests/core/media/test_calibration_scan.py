"""The finding of a media scan about a calibration whose camera left the recording.

A scan renames or drops a calibrated camera as it renames or drops any other. It
then reports the calibration whose camera left. The serials are ``A``, ``B`` and
``C``.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import calibration_index, generations, verified_view
from mosaic.core.pipeline.calibration_index import unmatched_calibration_findings
from mosaic.core.pipeline.camera_index import camera_index_path
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.verified_view import VerifiedView
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    Observation,
    SharedView,
    visibility_limit,
)
from mosaic.core.recording import RecordingKey
from mosaic.core.scan_findings import ScanFinding
from tests.helpers import (
    MakeStore,
    SteppedClock,
    camera_clips,
    declare_media_source,
    finding_of,
    make_dataset,
    motif_store,
    old_rows,
    placed_media,
    problems,
    redeclare_media_source,
    ring_system,
    scan,
    track_index,
    tracker_table,
    tree_bytes,
    write_media_index,
)

PAIR = (("A", "B"),)
TRIPLE = (("A", "B", "C"),)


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


@dataclass(frozen=True)
class Change:
    """A calibrated recording and the change that takes a camera of it away.

    Attributes:
        sequence: The sequence of the calibrated recording.
        stored: The cameras that have a calibration.
        gone: The calibrated cameras that the change takes away.
        present: The cameras that the recording has afterwards.
        holder: The sequence and camera whose outputs would stop the change.
        apply: Makes the change and returns what its scan reports.
    """

    sequence: str
    stored: tuple[str, ...]
    gone: tuple[str, ...]
    present: tuple[str, ...]
    holder: tuple[str, str]
    apply: Callable[[], tuple[ScanFinding, ...]]


def calibrate(dataset: Dataset, sequence: str, *cameras: str) -> None:
    system = ring_system(*cameras, size=None)
    _ = dataset.set_calibration(system, [RecordingKey("", sequence)])


def lone_beside_second(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> Change:
    """A lone store of camera ``""`` gets its serial beside a second camera."""
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    calibrate(dataset, "rec", "")

    def apply() -> tuple[ScanFinding, ...]:
        redeclare_media_source(dataset, stores, camera_sets=PAIR)
        _ = motif_store(make_imgstore, stores / "camB" / "rec", "B")
        return scan(dataset)

    return Change("rec", ("",), ("",), ("A", "B"), ("rec", ""), apply)


def lone_of_set(dataset: Dataset, stores: Path, make_imgstore: MakeStore) -> Change:
    """A lone store takes its serial once a set declares it and the scan reassigns."""
    _ = motif_store(make_imgstore, stores / "camA" / "rec", "A")
    _ = scan(dataset)
    calibrate(dataset, "rec", "")

    def apply() -> tuple[ScanFinding, ...]:
        redeclare_media_source(dataset, stores, camera_sets=PAIR)
        return scan(dataset, reassign=True)

    return Change("rec", ("",), ("",), ("A",), ("rec", ""), apply)


def camera_leaves(dataset: Dataset, stores: Path, make_imgstore: MakeStore) -> Change:
    """Camera ``C`` moves to another entry once its set omits it."""
    redeclare_media_source(dataset, stores, camera_sets=TRIPLE)
    for serial in "ABC":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial)
    _ = scan(dataset)
    calibrate(dataset, "rec", "A", "B", "C")

    def apply() -> tuple[ScanFinding, ...]:
        redeclare_media_source(dataset, stores, camera_sets=PAIR)
        return scan(dataset, reassign=True)

    return Change("rec", ("A", "B", "C"), ("C",), ("A", "B"), ("rec", "C"), apply)


def returns_to_unnamed(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> Change:
    """A store that has its serial as its camera returns to ``""`` on reassigning."""
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    calibrate(dataset, "rec.A", "A")

    def apply() -> tuple[ScanFinding, ...]:
        return scan(dataset, reassign=True)

    return Change("rec.A", ("A",), ("A",), ("",), ("rec.A", "A"), apply)


Setup = Callable[[Dataset, Path, MakeStore], Change]


@pytest.mark.parametrize(
    "setup", [lone_beside_second, camera_leaves, returns_to_unnamed]
)
def test_a_camera_that_left_is_reported_until_the_calibration_is_set_again(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore, setup: Setup
) -> None:
    change = setup(dataset, stores, make_imgstore)
    cameras_root = dataset.get_root("cameras")
    before = tree_bytes(cameras_root)

    found = change.apply()

    finding = finding_of(found, "calibration_unmatched")
    gone = ", ".join(map(repr, change.gone))
    present = ", ".join(map(repr, change.present))
    assert f"'{change.sequence}'" in finding.message
    assert f"camera(s) {gone}," in finding.message
    assert f"has {present}." in finding.message
    assert "Set the calibration again" in finding.message
    assert (finding.kind, finding.source, finding.count) == (
        "media",
        "",
        len(change.gone),
    )
    stored = {row.camera: row for row in dataset.calibrations()}
    assert finding.sample == tuple(str(stored[c].path) for c in change.gone)
    assert tree_bytes(cameras_root) == before
    assert {c: row.camera_indexed for c, row in stored.items()} == {
        camera: camera not in change.gone for camera in change.stored
    }
    system = dataset.calibration("", change.sequence)
    served = set[str]() if system is None else set(system.cameras)
    assert served & set(change.present) == set(change.stored) & set(change.present)

    calibrate(dataset, change.sequence, *change.present)

    assert "calibration_unmatched" not in problems(scan(dataset))
    assert [row.camera for row in dataset.calibrations()] == list(change.present)


@pytest.mark.parametrize("holder", [False, True], ids=["calibration", "tracks"])
@pytest.mark.parametrize("setup", [lone_of_set, camera_leaves, returns_to_unnamed])
def test_a_calibration_does_not_hold_a_camera_and_tracks_do(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    setup: Setup,
    holder: bool,
) -> None:
    change = setup(dataset, stores, make_imgstore)
    if holder:
        _ = tracker_table(dataset, *change.holder)

    found = problems(change.apply())

    assert ("kept_with_outputs" in found) is holder
    assert ("calibration_unmatched" in found) is not holder


def test_a_recording_whose_media_all_left_is_reported(
    dataset: Dataset, stores: Path, make_imgstore: MakeStore
) -> None:
    store = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    calibrate(dataset, "rec.A", "")
    shutil.rmtree(store)
    # An empty source folder reads as an unmounted share, whose rows stay.
    _ = (stores / "notes.txt").write_text("")

    finding = finding_of(scan(dataset), "calibration_unmatched")

    assert placed_media(dataset) == []
    (row,) = dataset.calibrations()
    assert "no media are indexed" in finding.message
    assert str(row.path) in finding.message
    assert "mosaic reindex" in finding.message
    assert "--root cameras" in finding.message
    assert "Set the calibration again" not in finding.message


def test_a_group_that_is_no_longer_continuous_is_reported(dataset: Dataset) -> None:
    write_media_index(dataset, camera_clips(("day", "s1", ["a"])))
    dataset.set_continuous_groups(["day"])
    _ = dataset.set_calibration(ring_system("a"), [RecordingKey("day", "")])
    assert scan(dataset) == ()
    dataset.set_continuous_groups([])

    finding = finding_of(scan(dataset), "calibration_unmatched")

    assert "'day'" in finding.message
    assert "continuous_groups" in finding.message
    assert "--root cameras" in finding.message


@pytest.mark.parametrize("write", ["index_media", "write_media_index"])
def test_the_other_media_writes_print_the_finding(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
    write: Literal["index_media", "write_media_index"],
) -> None:
    store = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    calibrate(dataset, "rec.A", "")
    shutil.rmtree(store)
    _ = capsys.readouterr()

    if write == "index_media":
        _ = dataset.index_media([stores])
    else:
        scope = MediaIndexScope(directory=stores, group="", sequence="other")
        _ = dataset.write_media_index([scope])

    assert "the calibration of 'rec.A'" in capsys.readouterr().err


def test_an_unreadable_cameras_index_does_not_fail_the_scan(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
) -> None:
    change = lone_beside_second(dataset, stores, make_imgstore)
    index = dataset.get_root("cameras") / "index.csv"
    _ = index.write_bytes(b"\xff\xfe\x00")
    _ = capsys.readouterr()

    found = change.apply()

    assert "calibration_unmatched" not in problems(found)
    assert str(index) in capsys.readouterr().err
    assert [(row[1], row[2]) for row in placed_media(dataset)] == [
        ("rec", "A"),
        ("rec", "B"),
    ]


def foreign_tracked_index(dataset: Dataset, index: Path) -> None:
    """Make *index* tracked and write it past the fence, as another release would."""
    track_index(dataset.base_dir, index)
    _ = index.write_bytes(index.read_bytes() + b"\n")


@pytest.fixture
def new_process(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Forget the frames that this process verified, as a new process has none."""

    def forget() -> None:
        monkeypatch.setattr(verified_view, "_PROCESS", VerifiedView())

    return forget


@pytest.mark.parametrize("write", ["scan_media", "index_media", "write_media_index"])
def test_a_foreign_write_of_the_cameras_index_does_not_fail_a_media_write(
    dataset: Dataset,
    stores: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
    new_process: Callable[[], None],
    write: Literal["scan_media", "index_media", "write_media_index"],
) -> None:
    _ = motif_store(make_imgstore, stores / "rec.A", "A")
    _ = scan(dataset)
    old_rows(dataset)
    calibrate(dataset, "rec.A", "A")
    foreign_tracked_index(dataset, camera_index_path(dataset))
    added = motif_store(make_imgstore, stores / "more" / "new.C", "C")
    new_process()
    _ = capsys.readouterr()

    with visibility_limit(0.0):
        if write == "scan_media":
            assert problems(scan(dataset)) == ["identity_kept"]
        elif write == "index_media":
            _ = dataset.index_media([stores])
        else:
            scope = MediaIndexScope(directory=added.parent, group="", sequence="new")
            _ = dataset.write_media_index([scope])

    err = capsys.readouterr().err
    assert "calibrations were not compared" in err
    if write != "write_media_index":
        assert "keep the entry and the camera" in err
    assert len(dataset.read_media_index()) == 2


def test_a_media_index_that_cannot_be_read_gives_no_finding(
    dataset: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    write_media_index(dataset, camera_clips(("", "s1", ["a"])))
    _ = dataset.set_calibration(ring_system("a"), [RecordingKey("", "s1")])
    path = dataset.get_root("media_raw") / "index.csv"
    _ = path.write_bytes(b"\xff\xfe\x00")
    _ = capsys.readouterr()

    assert unmatched_calibration_findings(dataset) == ()

    assert "calibrations were not compared" in capsys.readouterr().err


def write_one_more_media_row(dataset: Dataset, index: Path) -> None:
    """Commit a generation of the media index with camera ``a`` of ``s1`` added."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        row = base.iloc[[0]].copy()
        row["sequence"], row["camera"] = "s1", "a"
        row["abs_path"] = dataset.relative_to_root(index.parent / "a.mp4")
        return IndexBuild(pd.concat([base, row], ignore_index=True), None)

    _ = write_index_file(index, build)


def media_behind(dataset: Dataset) -> tuple[Path, bytes]:
    """A tracked media index, and the bytes of the generation before camera ``a``."""
    write_media_index(dataset, camera_clips(("", "other", ["z"])))
    index = dataset.get_root("media_raw") / "index.csv"
    track_index(dataset.base_dir, index)
    older = index.read_bytes()
    write_one_more_media_row(dataset, index)
    _ = dataset.set_calibration(ring_system("a"), [RecordingKey("", "s1")])
    return index, older


def cameras_behind(dataset: Dataset) -> tuple[Path, bytes]:
    """A tracked cameras index, and the bytes of the generation that had camera ``b``.

    The media and the calibration have since dropped ``b``.
    """
    write_media_index(dataset, camera_clips(("", "s1", ["a", "b"])))
    _ = dataset.set_calibration(ring_system("a", "b"), [RecordingKey("", "s1")])
    index = camera_index_path(dataset)
    track_index(dataset.base_dir, index)
    older = index.read_bytes()
    write_media_index(dataset, camera_clips(("", "s1", ["a"])))
    _ = dataset.set_calibration(ring_system("a"), [RecordingKey("", "s1")])
    return index, older


@pytest.mark.parametrize("behind", [media_behind, cameras_behind])
def test_an_older_generation_of_an_index_is_not_compared(
    dataset: Dataset,
    capsys: pytest.CaptureFixture[str],
    new_process: Callable[[], None],
    behind: Callable[[Dataset], tuple[Path, bytes]],
) -> None:
    index, older = behind(dataset)
    current = index.read_bytes()
    _ = index.write_bytes(older)
    new_process()
    _ = capsys.readouterr()

    with visibility_limit(0.0):
        assert unmatched_calibration_findings(dataset) == ()
    assert "calibrations were not compared" in capsys.readouterr().err

    _ = index.write_bytes(current)
    new_process()

    assert unmatched_calibration_findings(dataset) == ()
    assert capsys.readouterr().err == ""


def test_the_report_waits_a_minute_for_a_record_and_no_longer(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_media_index(dataset, camera_clips(("", "s1", ["a"])))
    _ = dataset.set_calibration(ring_system("a"), [RecordingKey("", "s1")])
    foreign_tracked_index(dataset, camera_index_path(dataset))
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)
    stepped = SteppedClock(1000.0)
    wait_until = generations.wait_until

    def stepped_wait[T](
        observe: Callable[[], Observation[T]],
        *,
        what: str,
        progress: Callable[[], int] | None,
        directories: Sequence[Path],
        view: SharedView,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> Observation[T]:
        del clock, sleep
        return wait_until(
            observe,
            what=what,
            progress=progress,
            directories=directories,
            view=view,
            clock=stepped,
            sleep=stepped.sleep,
        )

    monkeypatch.setattr(generations, "wait_until", stepped_wait)

    assert unmatched_calibration_findings(dataset) == ()

    assert stepped.now == pytest.approx(1060.0)
    assert "calibrations were not compared" in capsys.readouterr().err


def test_without_a_calibration_the_media_index_is_not_read(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The committed read of the media index can wait a minute on a slow share."""
    write_media_index(dataset, camera_clips(("", "s1", ["a"])))

    def read(path: Path) -> pd.DataFrame:
        pytest.fail(f"read {path}")

    monkeypatch.setattr(calibration_index, "read_committed_index", read)

    assert unmatched_calibration_findings(dataset) == ()
