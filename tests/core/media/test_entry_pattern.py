"""The entry and the camera that the ``entry_pattern`` of a source gives a video.

A clip here is a small file whose text stands for its content, and the probe is
replaced by one that reads the text (``Probes``). One test scans real videos.

The folder ``nas`` has the clips. ``SESSIONS`` names ``<session>/videos/CameraN/N.mp4``
and a scan without a pattern names the same file by its stem, which many of them share.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from mosaic_media import MediaProbeError
from typer.testing import CliRunner

import mosaic.core.dataset as dataset_module
import mosaic.core.pipeline.inventory as inventory_module
from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.spec import DatasetChange, call_tool
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaScanSource
from mosaic.core.media.facts_columns import ProbeMetadata
from mosaic.core.media.pattern_rows import PatternRows
from mosaic.core.media.probe_row import row_from_facts
from mosaic.core.media.scan_arrangement import StoredKey
from mosaic.core.pipeline.entry_pattern import PatternNames, entry_pattern_rule
from mosaic.core.pipeline.index_lock import index_lock_held_by_this_thread
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_index import drifted_media_entries
from mosaic.core.pipeline.tracks_raw_index import SequenceCaptureError
from mosaic.core.scan_findings import ScanFinding, ScanProblem
from mosaic.tracking import register_ops
from tests.helpers import (
    MakeStore,
    RecordingStarter,
    add_tracks_table,
    before_the_media_write,
    clip_facts,
    forget_tracking_kinds,
    frame_run,
    imported_table,
    make_dataset,
    media_index_bytes,
    motif_store,
    observed,
    set_tracks_cell,
    track_table,
    tracker_table,
    unstored_import,
    write_h264_mp4,
)

register_ops()

SESSIONS = r"^(?P<sequence>[^/]+)/videos/(?P<camera>Camera\d+)/\d+\.mp4$"
"""Names a session's clip by its session folder and its camera folder."""

ONE_CAMERA = r"^(?P<sequence>[^/]+)/videos/[^/]+/\d+\.mp4$"
"""``SESSIONS`` without a camera."""

STEM_CAMERA = r"(?P<camera>[^/]+)/(?P<sequence>[^/]+)\.mp4$"
"""Names a clip by its stem, as a scan without a pattern does, and by its folder."""

runner = CliRunner()

type Place = tuple[str, str, str, str]
"""The group, sequence, camera and order of a row."""


# --- the clips, the sources and the scan --------------------------------------------


@pytest.fixture
def nas(tmp_path: Path) -> Path:
    """The folder of the clips."""
    folder = tmp_path.resolve() / "nas"
    folder.mkdir()
    return folder


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """A dataset with every root and no source."""
    return make_dataset(tmp_path / "dataset")


class Probes:
    """The clips probed so far, by name, and the probe that stands in for ffprobe."""

    def __init__(self) -> None:
        self.paths: list[Path] = []

    def probe(self, path: Path) -> ProbeMetadata:
        self.paths.append(path)
        text = path.read_text()
        if text == "unreadable":
            message = f"{path} does not decode"
            raise MediaProbeError(message)
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        return row_from_facts(clip_facts(video_uuid=digest))

    def taken(self) -> list[str]:
        """The names of the clips probed since the last call, sorted."""
        names = sorted(f"{path.parent.name}/{path.name}" for path in self.paths)
        self.paths.clear()
        return names


@pytest.fixture(autouse=True)
def probes(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Probes:
    """Replace the probe in this process, except for a test of real videos."""
    spy = Probes()
    if "requires_ffmpeg" not in request.fixturenames:
        monkeypatch.setattr(dataset_module, "probe_video_metadata", spy.probe)
        monkeypatch.setattr(dataset_module, "default_max_workers", lambda: 1)
    return spy


def clip(path: Path, text: str = "") -> Path:
    """Write a clip whose content no other path has, or *text*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text or str(path))
    return path


def sessions(
    nas: Path,
    names: Iterable[str] = ("s1", "s2"),
    cameras: Iterable[str] = ("Camera1", "Camera2", "Camera3"),
    clips: Iterable[int] = (0, 3500, 10500),
) -> None:
    """Write ``<session>/videos/<camera>/<clip>.mp4`` for every combination."""
    for session, camera, start in itertools.product(names, cameras, clips):
        _ = clip(nas / session / "videos" / camera / f"{start}.mp4")


def source(
    path: Path,
    pattern: str | None = None,
    *,
    name: str = "",
    files: tuple[str, ...] = (),
) -> MediaScanSource:
    """A media source over *path*, with the id *name* or its folder's name."""
    return MediaScanSource(
        id=name or path.name, path=str(path), entry_pattern=pattern, files=files
    )


def declare(dataset: Dataset, *sources: MediaScanSource) -> None:
    """Make *sources* the media sources of *dataset*, in this order."""
    for old in dataset.scan_sources("media"):
        _ = dataset.remove_scan_source("media", old.id)
    for new in sources:
        dataset.add_scan_source(new)


def scan(
    dataset: Dataset,
    *,
    reassign: bool = False,
    only: Sequence[str] = (),
    prune: bool = False,
) -> tuple[ScanFinding, ...]:
    """Scan the media sources and return what the scan reports."""
    return dataset.scan_media(
        reassign=reassign, only=only, prune_unsourced=prune
    ).findings


def scan_changing_nothing(
    dataset: Dataset, *, reassign: bool = False
) -> tuple[ScanFinding, ...]:
    """Scan, check that no index byte changed, and return the findings."""
    before = media_index_bytes(dataset)
    found = scan(dataset, reassign=reassign)
    assert media_index_bytes(dataset) == before
    return found


def index_rows(dataset: Dataset) -> dict[str, dict[str, str]]:
    """Each media row by its path below ``nas``, or by its name."""
    found: dict[str, dict[str, str]] = {}
    for row in dataset.read_media_index():
        path = Path(row["abs_path"])
        parts = path.parts
        key = "/".join(parts[parts.index("nas") + 1 :]) if "nas" in parts else path.name
        assert key not in found, f"{key} has two rows"
        found[key] = row
    return found


def places(dataset: Dataset) -> dict[str, Place]:
    """The group, sequence, camera and order of each media row."""
    return {
        key: (row["group"], row["sequence"], row["camera"], row["video_order"])
        for key, row in index_rows(dataset).items()
    }


def session_places(
    names: Iterable[str] = ("s1", "s2"),
    cameras: Iterable[str] = ("Camera1", "Camera2", "Camera3"),
    clips: Sequence[int] = (0, 3500, 10500),
) -> dict[str, Place]:
    """What ``SESSIONS`` gives the clips of :func:`sessions`, in the order *clips*."""
    return {
        f"{session}/videos/{camera}/{start}.mp4": ("", session, camera, str(order))
        for session, camera in itertools.product(names, cameras)
        for order, start in enumerate(clips)
    }


def problems(findings: Sequence[ScanFinding]) -> list[ScanProblem]:
    """The problem of each finding, sorted."""
    return sorted(finding.problem for finding in findings)


def finding_of(findings: Sequence[ScanFinding], problem: ScanProblem) -> ScanFinding:
    """The one finding of *problem*."""
    (finding,) = [found for found in findings if found.problem == problem]
    return finding


def assign(
    dataset: Dataset, path: Path, sequence: str, camera: str = "", group: str = ""
) -> None:
    """Assign one file its entry and camera."""
    _ = dataset.write_media_index(
        [MediaIndexScope(files=(path,), group=group, sequence=sequence, camera=camera)]
    )


def listings(dataset: Dataset, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether the media index is locked at each listing of outputs from now on."""
    calls: list[bool] = []
    index = dataset.get_root("media_raw") / "index.csv"

    def listing(*_args: object, **_kwargs: object) -> None:
        calls.append(index_lock_held_by_this_thread(index))

    monkeypatch.setattr(
        inventory_module, "inventory", observed(inventory_module.inventory, listing)
    )
    return calls


def drop_tracks(dataset: Dataset) -> None:
    """Remove the tracks tables and their rows."""
    root = dataset.get_root("tracks")
    index = root / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.iloc[:0].to_csv(index, index=False)
    for folder in [item for item in root.iterdir() if item.is_dir()]:
        shutil.rmtree(folder)


def blank_source(dataset: Dataset, sequence: str) -> None:
    """Blank the ``assignment_source`` of an entry, as a row of an earlier release."""
    index = dataset.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["sequence"] == sequence, "assignment_source"] = ""
    rows.to_csv(index, index=False)


def scan_by_command_and_mcp(dataset: Dataset) -> tuple[ScanFinding, ...]:
    """Scan with the command and then the MCP tool, which report the same findings."""
    manifest = dataset.manifest_path
    backend = LocalBackend([manifest], warm=False, start_driver=RecordingStarter())
    printed = runner.invoke(
        app, ["scan", "-m", str(manifest), "--kind", "media", "--json"]
    )
    returned = call_tool(
        backend, "manage_dataset", {"action": "scan", "dataset": dataset.manifest.uuid}
    )
    assert printed.exit_code == 0, printed.output
    assert isinstance(returned, DatasetChange), returned
    found = tuple(
        ScanFinding.model_validate_json(json.dumps(finding))
        for finding in json.loads(printed.stdout)["findings"]
    )
    assert found == tuple(returned.findings)
    return found


# --- the names of one path ----------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path", "names"),
    [
        (SESSIONS, "s1/videos/Camera2/0.mp4", PatternNames("", "s1", "Camera2")),
        (SESSIONS, "s1/overview.mp4", None),
        (
            r"^(?P<group>[^/]+)/(?P<sequence>[^/]+)/.*\.mp4$",
            "wt/s1/0.mp4",
            PatternNames("wt", "s1", ""),
        ),
        (
            r"^(?P<sequence>[^/]+)/(?:(?P<camera>cam\d)/)?(\d+)\.mp4$",
            "s1/0.mp4",
            PatternNames("", "s1", ""),
        ),
        # Searched, and not matched from the start of the path.
        (r"(?P<sequence>rec\d+)", "a/b/rec12.mp4", PatternNames("", "rec12", "")),
    ],
)
def test_the_names_of_a_path(
    pattern: str, path: str, names: PatternNames | None
) -> None:
    rule = entry_pattern_rule(pattern, path_root=Path("/data"), source="videos")

    assert rule(Path("/data") / path) == names


@pytest.mark.parametrize("path", ["-0.mp4", " -0.mp4", "x.mp4"])
def test_a_sequence_that_names_nothing_is_refused(path: str) -> None:
    rule = entry_pattern_rule(
        r"^((?P<sequence>[^-]*)-\d+|x)\.mp4$", path_root=Path("/data"), source="videos"
    )

    with pytest.raises(SequenceCaptureError, match="'videos'") as refused:
        _ = rule(Path("/data") / path)

    assert f"/data/{path}" in str(refused.value)


# --- a folder that was never scanned --------------------------------------------------


def test_a_pattern_names_the_cameras_of_each_session(
    dataset: Dataset, nas: Path, requires_ffmpeg: None
) -> None:
    del requires_ffmpeg
    for name, start in itertools.product(("s1", "s2"), (0, 3500, 10500)):
        for number in (1, 2, 3):
            folder = nas / name / "videos" / f"Camera{number}"
            write_h264_mp4(folder / f"{start}.mp4", frames=2, shade=start // 100)
    declare(dataset, source(nas, SESSIONS))

    assert scan(dataset) == ()

    assert places(dataset) == session_places()
    assert {row["assignment_source"] for row in dataset.read_media_index()} == {
        "scan-pattern"
    }
    assert scan_changing_nothing(dataset) == ()
    assert scan_changing_nothing(dataset, reassign=True) == ()


def test_a_group_is_named_and_a_camera_without_a_part_is_empty(
    dataset: Dataset, nas: Path
) -> None:
    _ = clip(nas / "wt" / "s1" / "cam1" / "0.mp4")
    _ = clip(nas / "wt" / "s2" / "0.mp4")
    pattern = r"^(?P<group>[^/]+)/(?P<sequence>[^/]+)/(?:(?P<camera>cam\d)/)?\d+\.mp4$"
    declare(dataset, source(nas, pattern))

    assert scan(dataset) == ()

    assert places(dataset) == {
        "wt/s1/cam1/0.mp4": ("wt", "s1", "cam1", "0"),
        "wt/s2/0.mp4": ("wt", "s2", "", "0"),
    }


def test_cameras_may_have_different_numbers_of_clips(
    dataset: Dataset, nas: Path
) -> None:
    for number in range(1, 7):
        sessions(nas, ["s1"], [f"Camera{number}"], range(number))
    declare(dataset, source(nas, SESSIONS))

    assert scan(dataset) == ()

    assert places(dataset) == {
        key: place
        for number in range(1, 7)
        for key, place in session_places(
            ["s1"], [f"Camera{number}"], range(number)
        ).items()
    }


@pytest.mark.parametrize("reassign", [False, True])
def test_a_clip_that_arrives_is_the_last_one(
    dataset: Dataset, nas: Path, probes: Probes, reassign: bool
) -> None:
    """Also before a clip that sorts after it."""
    sessions(nas, ["s1"], ["Camera1"])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    _ = probes.taken()
    _ = clip(nas / "s1/videos/Camera1/7000.mp4")

    found = scan(dataset, reassign=reassign)

    assert places(dataset) == session_places(
        ["s1"], ["Camera1"], (0, 3500, 10500, 7000)
    )
    # The order differs from the natural one, which a reassigning scan reports.
    assert problems(found) == (["identity_kept"] if reassign else [])
    if not reassign:
        assert probes.taken() == ["Camera1/7000.mp4"]
    assert scan_changing_nothing(dataset) == ()
    assert scan_changing_nothing(dataset, reassign=True) == ()


def test_the_clips_of_two_sources_follow_the_order_of_the_sources(
    dataset: Dataset, nas: Path
) -> None:
    named = r"^(?P<sequence>s\d)-\d+\.mp4$"
    for name in ("b/s1-3500.mp4", "b/s1-10500.mp4", "a/s1-100.mp4", "a/s1-20.mp4"):
        _ = clip(nas / name)
    declare(dataset, source(nas / "b", named), source(nas / "a", named))

    assert scan(dataset) == ()

    assert places(dataset) == {
        "b/s1-3500.mp4": ("", "s1", "", "0"),
        "b/s1-10500.mp4": ("", "s1", "", "1"),
        "a/s1-20.mp4": ("", "s1", "", "2"),
        "a/s1-100.mp4": ("", "s1", "", "3"),
    }


# --- a folder that was scanned by stem before ------------------------------------------


def test_the_files_of_a_stem_scan_move_with_reassign(
    dataset: Dataset, nas: Path, probes: Probes
) -> None:
    sessions(nas)
    declare(dataset, source(nas))
    assert scan(dataset) == ()
    by_stem = places(dataset)
    declare(dataset, source(nas, SESSIONS))

    found = scan_changing_nothing(dataset)

    kept = finding_of(found, "identity_kept")
    assert problems(found) == ["identity_kept"]
    assert (kept.count, len(kept.sample)) == (18, 5)
    assert "'s1'" in kept.message
    assert scan_changing_nothing(dataset) == found
    _ = probes.taken()

    late = clip(nas / "s1/videos/Camera1/7000.mp4")
    found = scan_changing_nothing(dataset)
    assert places(dataset) == by_stem
    assert probes.taken() == []
    left_out = finding_of(found, "file_left_out")
    assert (left_out.count, left_out.sample) == (1, (str(late),))
    assert "'s1'" in left_out.message
    assert "reassign=True" in left_out.message
    assert "MediaIndexScope" not in left_out.message
    assert scan_changing_nothing(dataset) == found

    assert scan(dataset, reassign=True) == ()
    moved = session_places() | session_places(
        ["s1"], ["Camera1"], (0, 3500, 7000, 10500)
    )
    assert places(dataset) == moved
    assert scan_changing_nothing(dataset, reassign=True) == ()
    assert scan_changing_nothing(dataset) == ()


def test_a_file_beside_an_assigned_one_is_left_out(dataset: Dataset, nas: Path) -> None:
    """``reassign=True`` would undo the assignment. The scope is named first."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    assign(dataset, nas / "s1/videos/Camera1/0.mp4", "mine", "top", group="g")
    declare(dataset, source(nas, SESSIONS))
    before = index_rows(dataset)
    _ = clip(nas / "s1/videos/Camera2/0.mp4")

    found = scan_changing_nothing(dataset)

    assert index_rows(dataset) == before
    # The assigned row is no guess that a scan reports.
    assert problems(found) == ["file_left_out"]
    message = found[0].message
    assert message.index("MediaIndexScope") < message.index("reassign=True")
    assert "'g:mine'" in message


def test_a_file_joins_an_assigned_one_that_has_the_names(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    assign(dataset, nas / "s1/videos/Camera1/0.mp4", "s1", "Camera1")
    declare(dataset, source(nas, SESSIONS))
    _ = clip(nas / "s1/videos/Camera2/0.mp4")

    assert scan(dataset) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1", "Camera2"], [0])
    kept = index_rows(dataset)["s1/videos/Camera1/0.mp4"]
    assert kept["assignment_source"] == "assigned"


def test_a_clip_that_the_target_has_already_stays_first(
    dataset: Dataset, nas: Path
) -> None:
    named = r"^(?P<sequence>s\d)-\d+\.mp4$"
    _ = clip(nas / "a" / "s1-0.mp4")
    _ = clip(nas / "b" / "s1-3500.mp4")
    declare(dataset, source(nas / "a"))
    _ = scan(dataset)
    declare(dataset, source(nas / "a", named), source(nas / "b", named))
    assert scan(dataset, only=["b"]) == ()

    found = scan(dataset, reassign=True)

    late = {
        "a/s1-0.mp4": ("", "s1", "", "1"),
        "b/s1-3500.mp4": ("", "s1", "", "0"),
    }
    assert places(dataset) == late
    assert problems(found) == ["identity_kept"]
    assert "'s1'" in found[0].message
    assert "rearrange_media" in found[0].message
    assert scan_changing_nothing(dataset, reassign=True) == ()


def test_an_order_made_by_hand_is_kept_and_reported_once(
    dataset: Dataset, nas: Path
) -> None:
    folder = nas / "s1/videos/Camera1"
    first, second = clip(folder / "0.mp4"), clip(folder / "3500.mp4")
    _ = dataset.write_media_index(
        [
            MediaIndexScope(
                files=(first, second),
                group="",
                sequence="s1",
                camera="Camera1",
                order_by_name={"3500.mp4": 0, "0.mp4": 1},
            )
        ]
    )
    declare(dataset, source(nas, SESSIONS))
    assert scan_changing_nothing(dataset) == ()
    _ = clip(folder / "7000.mp4")

    found = scan(dataset, reassign=True)

    assert places(dataset) == session_places(["s1"], ["Camera1"], (3500, 0, 7000))
    assert found == ()
    _ = clip(folder / "100.mp4")
    assert problems(scan(dataset, reassign=True)) == ["identity_kept"]
    assert scan_changing_nothing(dataset, reassign=True) == ()
    assert places(dataset) == session_places(["s1"], ["Camera1"], (3500, 0, 7000, 100))


def test_a_clip_behind_an_earlier_one_is_in_order(dataset: Dataset, nas: Path) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    sessions(nas, ["s1"], ["Camera1"], [3500])

    assert scan(dataset, reassign=True) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1"], (0, 3500))


# --- what outputs hold in a reassigning scan ------------------------------------------


@pytest.mark.parametrize("output", [imported_table, unstored_import])
def test_outputs_of_an_entry_hold_every_recording_that_would_leave_it(
    dataset: Dataset, nas: Path, output: Callable[[Dataset, str], str]
) -> None:
    """The entry ``0`` has a clip of both sessions. Neither moves in part."""
    sessions(nas, clips=[0, 3500])
    declare(dataset, source(nas))
    _ = scan(dataset)
    run_id = output(dataset, "0")
    declare(dataset, source(nas, SESSIONS))
    before = places(dataset)

    found = scan_changing_nothing(dataset, reassign=True)

    held = finding_of(found, "kept_with_outputs")
    assert problems(found) == ["kept_with_outputs"]
    assert held.count == 12
    assert "'s1'" in held.message
    assert run_id in held.message
    assert "that mosaic computed" in held.message
    assert scan_changing_nothing(dataset, reassign=True) == found
    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]

    late = clip(nas / "s1/videos/Camera1/7000.mp4")
    found = scan_changing_nothing(dataset, reassign=True)
    assert problems(found) == ["file_left_out", "kept_with_outputs"]
    assert finding_of(found, "file_left_out").sample == (str(late),)
    assert places(dataset) == before
    late.unlink()

    drop_tracks(dataset)
    assert scan(dataset, reassign=True) == ()
    assert places(dataset) == session_places(clips=(0, 3500))


def test_the_clips_that_stay_in_an_entry_are_counted_again(
    dataset: Dataset, nas: Path
) -> None:
    """A clip leaves ``0`` for its session, and the row of ``overview`` is dropped."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    for sequence in ("0", "overview"):
        assign(dataset, clip(nas.parent / f"beside-{sequence}.mp4"), sequence)
    beside = ("beside-0.mp4", "beside-overview.mp4")
    assert [places(dataset)[name][3] for name in beside] == ["1", "1"]
    declare(dataset, source(nas, SESSIONS))

    _ = scan(dataset, reassign=True)

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0]) | {
        "beside-0.mp4": ("", "0", "", "0"),
        "beside-overview.mp4": ("", "overview", "", "0"),
    }


def test_a_recording_without_outputs_moves_beside_one_that_is_held(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0, 3500])
    sessions(nas, ["s2"], ["Camera1"], [1, 3500])
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = tracker_table(dataset, "1")
    declare(dataset, source(nas, SESSIONS))

    found = scan(dataset, reassign=True)

    held = {
        "s2/videos/Camera1/1.mp4": ("", "1", "", "0"),
        "s2/videos/Camera1/3500.mp4": ("", "3500", "", "0"),
    }
    moved = session_places(["s1"], ["Camera1"], (0, 3500))
    assert places(dataset) == moved | held
    assert problems(found) == ["kept_with_outputs"]
    assert "'s2'" in found[0].message
    assert scan_changing_nothing(dataset, reassign=True) == found


@pytest.mark.parametrize(
    ("output", "holds"),
    [
        (frame_run, True),
        (tracker_table, True),
        (imported_table, False),
        (unstored_import, False),
    ],
)
def test_a_pattern_that_only_adds_a_camera(
    dataset: Dataset,
    nas: Path,
    output: Callable[[Dataset, str], str],
    holds: bool,
) -> None:
    _ = clip(nas / "cam1" / "rec.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    run_id = output(dataset, "rec")
    declare(dataset, source(nas, STEM_CAMERA))

    found = scan(dataset, reassign=True)

    if holds:
        assert places(dataset) == {"cam1/rec.mp4": ("", "rec", "", "0")}
        assert problems(found) == ["kept_with_outputs"]
        assert run_id in found[0].message
        assert "'cam1'" in found[0].message
        assert scan_changing_nothing(dataset, reassign=True) == found
    else:
        assert places(dataset) == {"cam1/rec.mp4": ("", "rec", "cam1", "0")}
        assert found == ()


def test_outputs_that_cannot_be_listed_hold_a_recording(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "junk.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = frame_run(dataset, "another")
    declare(dataset, source(nas, SESSIONS))
    forget_tracking_kinds(monkeypatch)

    found = scan_changing_nothing(dataset, reassign=True)

    held = finding_of(found, "kept_with_outputs")
    assert "register_ops" in held.message
    assert held.count == 2


def test_a_recording_is_held_whole_beside_a_store_that_outputs_keep(
    dataset: Dataset, nas: Path, make_imgstore: MakeStore
) -> None:
    """One clip of ``rec`` has no camera and cannot join the store of that entry."""
    _ = motif_store(make_imgstore, nas / "rec", "A")
    _ = clip(nas / "rec-0.mp4")
    _ = clip(nas / "rec-top-0.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    run_id = frame_run(dataset, "rec")
    before = places(dataset)
    declare(dataset, source(nas, r"^(?P<sequence>rec)-(?:(?P<camera>top)-)?\d+\.mp4$"))

    found = scan_changing_nothing(dataset, reassign=True)

    assert places(dataset) == before
    assert problems(found) == ["kept_with_outputs"]
    assert found[0].count == 2
    assert run_id in found[0].message
    shutil.rmtree(dataset.get_root("frames") / "uniform")
    assert problems(scan(dataset, reassign=True)) == ["camera_named", "camera_unnamed"]
    assert {row["sequence"] for row in dataset.read_media_index()} == {"rec"}


@pytest.mark.parametrize("reassign", [False, True])
def test_the_outputs_are_listed_once_or_not_at_all(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch, reassign: bool
) -> None:
    sessions(nas, ["s1", "s2"], ["Camera1"], [0, 3500])
    _ = clip(nas / "junk.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    declare(dataset, source(nas, SESSIONS))
    _ = clip(nas / "s1/videos/Camera1/7000.mp4")
    calls = listings(dataset, monkeypatch)

    _ = scan(dataset, reassign=reassign)

    assert calls == ([False] if reassign else [])


# --- a file that the pattern misses ---------------------------------------------------


def test_a_missed_file_that_the_index_does_not_have_is_not_probed(
    dataset: Dataset, nas: Path, probes: Probes
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    rendered = clip(nas / "s1" / "videos" / "overview.mp4")
    declare(dataset, source(nas, SESSIONS))

    found = scan(dataset)

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])
    assert probes.taken() == ["Camera1/0.mp4"]
    (finding,) = found
    assert finding.problem == "entry_pattern_missed"
    assert (finding.count, finding.sample) == (1, (str(rendered),))
    assert finding.pattern == SESSIONS
    assert "keep" not in finding.message
    assert scan_changing_nothing(dataset, reassign=True) == found


@pytest.mark.parametrize("scale", [None, 0.02])
@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("reassign", [False, True])
def test_an_assigned_row_that_the_pattern_misses_keeps_every_cell(
    dataset: Dataset, nas: Path, scale: float | None, prune: bool, reassign: bool
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    missed = clip(nas / "overview.mp4")
    assign(dataset, missed, "mine", "top", group="g")
    _ = dataset.set_media_calibration(scale)
    declare(dataset, source(nas, SESSIONS))
    before = index_rows(dataset)["overview.mp4"]

    found = scan(dataset, reassign=reassign, prune=prune)

    assert index_rows(dataset)["overview.mp4"] == before
    assert problems(found) == ["entry_pattern_missed"]
    assert "1 of them keeps the row that the index has" in found[0].message


@pytest.mark.parametrize(
    ("holder", "stays"),
    [
        (None, False),
        ("scale", True),
        ("blank source", True),
        (imported_table, True),
        (unstored_import, True),
        (tracker_table, True),
        (frame_run, True),
    ],
)
def test_a_derived_row_that_the_pattern_misses(
    dataset: Dataset,
    nas: Path,
    probes: Probes,
    holder: Callable[[Dataset, str], str] | str | None,
    stays: bool,
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    run_id = ""
    if callable(holder):
        run_id = holder(dataset, "overview")
    elif holder == "scale":
        _ = dataset.set_media_calibration(0.02, sequence="overview")
    elif holder == "blank source":
        blank_source(dataset, "overview")
    declare(dataset, source(nas, SESSIONS))
    before = index_rows(dataset)["overview.mp4"]
    _ = probes.taken()

    found = scan_changing_nothing(dataset)
    assert probes.taken() == []
    assert problems(found) == ["entry_pattern_missed", "identity_kept"]
    assert "keeps" in finding_of(found, "entry_pattern_missed").message

    found = scan(dataset, reassign=True)

    rows = index_rows(dataset)
    if stays:
        assert rows["overview.mp4"] == before
        message = finding_of(found, "entry_pattern_missed").message
        assert "keeps the row that the index has" in message
    else:
        assert "overview.mp4" not in rows
        assert "keep" not in finding_of(found, "entry_pattern_missed").message
    if run_id:
        held = finding_of(found, "kept_with_outputs")
        assert run_id in held.message
        assert held.sample == (str(nas / "overview.mp4"),)
    else:
        assert problems(found) == ["entry_pattern_missed"]
    assert scan_changing_nothing(dataset, reassign=True) == found


@pytest.mark.parametrize("reassign", [False, True])
def test_a_pattern_that_matches_nothing_changes_no_row(
    dataset: Dataset, nas: Path, reassign: bool
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0, 3500])
    assign(dataset, clip(nas / "mine.mp4"), "mine", "top")
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = dataset.set_media_calibration(0.02, sequence="3500")
    _ = clip(nas / "new.mp4")
    declare(dataset, source(nas, r"^(?P<sequence>nothing)$"))

    found = scan_changing_nothing(dataset, reassign=reassign)

    assert problems(found) == ["entry_pattern_unmatched"]
    assert "3 of them keep the row that the index has" in found[0].message


def test_a_source_of_stores_reports_no_missed_file(
    dataset: Dataset, nas: Path, make_imgstore: MakeStore
) -> None:
    _ = motif_store(make_imgstore, nas / "rec.A", "A")
    declare(dataset, source(nas, SESSIONS))

    assert scan(dataset) == ()
    assert places(dataset) == {"rec.A": ("", "rec.A", "", "0")}

    _ = clip(nas / "overview.mp4")
    found = scan(dataset)
    assert problems(found) == ["entry_pattern_unmatched"]
    assert "none of the 1" in found[0].message


def test_a_missed_file_that_is_deleted_leaves_the_index(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    missed = clip(nas / "overview.mp4")
    assign(dataset, missed, "mine")
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    assert "overview.mp4" in places(dataset)
    missed.unlink()

    assert scan(dataset) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])


@pytest.mark.parametrize("assigned", [False, True])
@pytest.mark.parametrize("other", [None, "first", "last"])
def test_a_missed_file_that_is_replaced_is_measured_once(
    dataset: Dataset, nas: Path, probes: Probes, assigned: bool, other: str | None
) -> None:
    """*other* is where a second source that names the file is declared."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    missed = clip(nas / "overview.mp4")
    if assigned:
        assign(dataset, missed, "mine", "top")
    declare(dataset, source(nas))
    _ = scan(dataset)
    sequence = "mine" if assigned else "overview"
    _ = dataset.set_media_calibration(0.02, sequence=sequence)
    variant = "convert-x.0.1-0123456789"
    add_tracks_table(dataset, variant, track_table("", sequence))
    composition = media_compositions_for(dataset, [("", sequence)])[("", sequence)]
    set_tracks_cell(dataset, "consumed_media_composition", composition)
    assert drifted_media_entries(dataset, variant) == ()
    sources = [source(nas, SESSIONS)]
    if other is not None:
        naming = source(
            nas.parent,
            r"^nas/(?P<sequence>overview)\.(?P<camera>mp4)$",
            name="naming",
            files=("nas/overview.mp4",),
        )
        sources.insert(0 if other == "first" else 1, naming)
    declare(dataset, *sources)
    before = index_rows(dataset)["overview.mp4"]
    _ = probes.taken()
    _ = clip(missed, "another video, and a longer one")

    found = scan(dataset)

    assert probes.taken() == ["nas/overview.mp4"]
    after = index_rows(dataset)["overview.mp4"]
    assert after["size_bytes"] == str(missed.stat().st_size)
    assert after["video_uuid"] not in ("", before["video_uuid"])
    assert after["media_facts"] != before["media_facts"]
    kept = (
        "group",
        "sequence",
        "camera",
        "video_order",
        "cm_per_pixel",
        "assignment_source",
    )
    assert {name: after[name] for name in kept} == {name: before[name] for name in kept}
    assert drifted_media_entries(dataset, variant) == (("", sequence),)
    renamed = [f for f in found if f.problem == "identity_kept" and f.source != "nas"]
    if other is None or assigned:
        assert renamed == []
    else:
        assert "'mp4'" in renamed[0].message
    _ = scan_changing_nothing(dataset)
    assert probes.taken() == []


@pytest.mark.parametrize("matched", [True, False])
@pytest.mark.parametrize("broken", [1, 7])
def test_a_missed_file_that_no_longer_decodes_keeps_its_row(
    dataset: Dataset, nas: Path, matched: bool, broken: int
) -> None:
    """A file that did not change or that can be read is not counted with it."""
    if matched:
        sessions(nas, ["s1"], ["Camera1"], [0])
    names = [f"view{number}.mp4" for number in range(broken)]
    for name in (*names, "same.mp4", "replaced.mp4"):
        assign(dataset, clip(nas / name), Path(name).stem, "top")
    declare(dataset, source(nas, SESSIONS))
    before = index_rows(dataset)
    for name in names:
        _ = clip(nas / name, "unreadable")
    _ = clip(nas / "replaced.mp4", "another video, and a longer one")

    found = scan(dataset)

    after = index_rows(dataset)
    assert after["replaced.mp4"]["video_uuid"] != before["replaced.mp4"]["video_uuid"]
    for name in (*names, "same.mp4"):
        assert after[name] == before[name]
    (finding,) = found
    problem = "entry_pattern_missed" if matched else "entry_pattern_unmatched"
    assert finding.problem == problem
    listed = ", ".join(str(nas / name) for name in names[:5])
    assert finding.message.endswith(
        f". {broken + 2} of them keep the row that the index has. Of these, "
        + (
            f"1 could not be read and keeps the measurement that the index has: {listed}"
            if broken == 1
            else f"{broken} could not be read and keep the measurement that the index "
            f"has: {listed} and 2 more"
        )
    )
    assert scan_changing_nothing(dataset) == found
    assert scan_by_command_and_mcp(dataset) == found


def test_a_dropped_row_whose_file_no_longer_decodes_is_not_counted_as_kept(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    missed = clip(nas / "overview.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = clip(missed, "unreadable")
    declare(dataset, source(nas, SESSIONS))

    (finding,) = scan(dataset, reassign=True)

    assert finding.problem == "entry_pattern_missed"
    assert finding.message.endswith(f"not named by it: {missed}")
    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])


def test_a_file_whose_sibling_no_longer_decodes_waits_for_the_next_scan(
    dataset: Dataset, nas: Path
) -> None:
    """The index did not change while the scan ran, and the message does not say it did."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = clip(nas / "s1/videos/Camera1/0.mp4", "unreadable")
    _ = clip(nas / "s1/videos/Camera1/5.mp4")
    declare(dataset, source(nas, SESSIONS))

    (finding,) = scan(dataset)

    assert finding.problem == "file_left_out"
    assert finding.message == (
        "1 new video(s) were left out of the index. "
        f"{nas / 's1/videos/Camera1/5.mp4'} belongs to 's1'. It was not probed, because "
        "another video of that entry was indexed elsewhere when the scan started. "
        "Scan again."
    )
    assert places(dataset) == {}
    assert scan(dataset) == ()
    assert places(dataset) == session_places(["s1"], ["Camera1"], [5])


# --- where the path of a file comes from ------------------------------------------------


def test_a_listed_file_is_named_by_its_path_below_the_source(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1", "Camera2"], [0])
    listed = ("s1/videos/Camera1/0.mp4",)
    declare(dataset, source(nas, SESSIONS, files=listed))

    assert scan(dataset) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])


def test_a_source_below_a_link_is_named_from_the_link(
    tmp_path: Path, dataset: Dataset, nas: Path
) -> None:
    sessions(nas)
    link = tmp_path / "link"
    link.symlink_to(nas, target_is_directory=True)
    declare(dataset, source(link, SESSIONS))

    assert scan(dataset) == ()

    assert places(dataset) == session_places()
    assert scan_changing_nothing(dataset) == ()


@pytest.mark.parametrize("listed", [False, True])
def test_a_linked_folder_keeps_its_name(
    tmp_path: Path, dataset: Dataset, nas: Path, probes: Probes, listed: bool
) -> None:
    """The walk does not enter a linked folder. Its files are listed or linked."""
    elsewhere = clip(tmp_path.resolve() / "elsewhere" / "0.mp4")
    if listed:
        (nas / "s1" / "videos").mkdir(parents=True)
        (nas / "s1/videos/Camera1").symlink_to(elsewhere.parent)
        files = ("s1/videos/Camera1/0.mp4",)
    else:
        (nas / "s1/videos/Camera1").mkdir(parents=True)
        (nas / "s1/videos/Camera1/0.mp4").symlink_to(elsewhere)
        files = ()
    declare(dataset, source(nas, SESSIONS, files=files))

    assert scan(dataset) == ()

    assert places(dataset) == {"0.mp4": ("", "s1", "Camera1", "0")}
    _ = probes.taken()
    assert scan_changing_nothing(dataset) == ()
    assert probes.taken() == []


def test_a_file_that_two_paths_of_a_source_reach_has_one_row(
    dataset: Dataset, nas: Path
) -> None:
    """The pattern misses the first path, and the second and the third name it."""
    video = clip(nas / "a.mp4")
    for name in ("s2", "s10"):
        folder = nas / name / "videos" / "Camera1"
        folder.mkdir(parents=True)
        (folder / "0.mp4").symlink_to(video)
    declare(dataset, source(nas, SESSIONS))

    assert scan(dataset) == ()

    assert places(dataset) == {"a.mp4": ("", "s2", "Camera1", "0")}


@pytest.mark.parametrize(
    ("folder", "pattern", "why"),
    [
        ("s1", r"^(?P<sequence>x?)[^/]*/", "names no sequence"),
        (
            "s1/deep",
            r"^(?P<sequence>.+)/[^/]+\.mp4$",
            "sequence may not contain a forward slash",
        ),
        ("a__b/s1", r"^(?P<group>[^/]+)/(?P<sequence>[^/]+)/", "'__'"),
        ("s1/deep", r"^(?P<sequence>s1)/(?P<camera>.+)$", "camera"),
    ],
)
def test_a_name_that_cannot_be_used_is_refused_before_a_probe(
    dataset: Dataset,
    nas: Path,
    probes: Probes,
    folder: str,
    pattern: str,
    why: str,
) -> None:
    other = nas.parent / "other"
    _ = clip(other / "plain.mp4")
    declare(dataset, source(other))
    _ = scan(dataset)
    before = media_index_bytes(dataset)
    _ = probes.taken()
    _ = clip(other / "new.mp4")
    refused = clip(nas / folder / "0.mp4")
    declare(dataset, source(other), source(nas, pattern))

    with pytest.raises(ValueError, match="entry_pattern") as error:
        _ = scan(dataset)

    assert str(refused) in str(error.value)
    assert why in str(error.value)
    assert probes.taken() == []
    assert media_index_bytes(dataset) == before


# --- cameras with and without a name ------------------------------------------------------


def test_an_entry_with_a_named_and_an_unnamed_camera_is_reported(
    dataset: Dataset, nas: Path
) -> None:
    _ = clip(nas / "s1" / "cam1" / "0.mp4")
    unnamed = clip(nas / "s1" / "0.mp4")
    pattern = r"^(?P<sequence>s\d)/(?:(?P<camera>cam\d)/)?\d+\.mp4$"
    declare(dataset, source(nas, pattern))

    found = scan(dataset)

    written = {
        "s1/0.mp4": ("", "s1", "", "0"),
        "s1/cam1/0.mp4": ("", "s1", "cam1", "0"),
    }
    assert places(dataset) == written
    (finding,) = found
    assert finding.problem == "camera_unnamed"
    assert (finding.count, finding.sample) == (1, (str(unnamed),))
    assert "'s1'" in finding.message
    assert scan_changing_nothing(dataset) == found


def test_an_unnamed_file_that_was_there_before_is_reported(
    dataset: Dataset, nas: Path
) -> None:
    """The file is of no source, and the pattern gives its entry a named camera."""
    outside = clip(nas.parent / "outside.mp4")
    assign(dataset, outside, "s1")
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS))

    found = scan(dataset)

    assert [(f.problem, f.source) for f in found] == [("camera_unnamed", "nas")]
    assert found[0].sample == (str(outside),)


def test_a_mixed_entry_that_no_pattern_names_is_left_alone(
    dataset: Dataset, nas: Path
) -> None:
    assign(dataset, clip(nas / "a.mp4"), "s1", "cam1")
    assign(dataset, clip(nas / "b.mp4"), "s1")
    declare(dataset, source(nas))

    assert scan_changing_nothing(dataset) == ()


# --- the tracks keymap, and a pattern that is removed ---------------------------------------


@pytest.mark.parametrize("reassign", [False, True])
def test_tracks_do_not_rename_a_video(
    dataset: Dataset, nas: Path, reassign: bool
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    add_tracks_table(dataset, "v1", track_table("g", "0"))

    assert scan_changing_nothing(dataset, reassign=reassign) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])


def test_the_names_stay_when_the_pattern_is_removed(
    dataset: Dataset, nas: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions(nas, ["s1"], clips=[0])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    declare(dataset, source(nas))
    before = media_index_bytes(dataset)

    found = scan_changing_nothing(dataset)

    assert problems(found) == ["identity_kept"]
    assert found[0].count == 3
    assert "'0'" in found[0].message
    _ = capsys.readouterr()
    _ = dataset.index_media([nas])
    assert media_index_bytes(dataset) == before
    assert "keep the entry and the camera" in capsys.readouterr().err

    assert scan(dataset, reassign=True) == ()
    assert {row["sequence"] for row in dataset.read_media_index()} == {"0"}
    assert {row["camera"] for row in dataset.read_media_index()} == {""}


# --- a source whose pattern is removed ---------------------------------------------------


SIDES = r"^(?P<sequence>[^/]+)/(?P<camera>left|right)/\d+\.mp4$"
"""Names a trial's clip by its trial folder and the side it was filmed from."""


@pytest.fixture
def trial(dataset: Dataset, nas: Path) -> dict[str, Place]:
    """Index both sides of ``trial02`` by ``SIDES``, then remove the pattern."""
    for side in ("left", "right"):
        _ = clip(nas / "trial02" / side / "0.mp4")
    declare(dataset, source(nas, SIDES))
    _ = scan(dataset)
    declare(dataset, source(nas))
    return places(dataset)


@pytest.mark.parametrize("other", [False, True])
@pytest.mark.parametrize("output", [tracker_table, imported_table, frame_run])
def test_outputs_hold_the_names_of_a_removed_pattern(
    dataset: Dataset,
    nas: Path,
    trial: dict[str, Place],
    output: Callable[..., str],
    other: bool,
) -> None:
    """*other* declares a second source, which has a pattern."""
    if other:
        beside = clip(nas.parent / "beside" / "s1/videos/Camera1/0.mp4").parents[3]
        declare(dataset, source(nas), source(beside, SESSIONS))
        _ = scan(dataset)
        trial = places(dataset)
    run_id = output(dataset, "trial02", "left")

    found = scan_changing_nothing(dataset, reassign=True)

    assert places(dataset) == trial
    (held,) = found
    assert (held.problem, held.source, held.count) == ("kept_with_outputs", "nas", 2)
    assert held.message.startswith(
        f"2 video(s) were not derived again. {nas / 'trial02/left/0.mp4'} stays "
        "'trial02' at camera 'left', where the scan would move it to '0' at camera "
        "''. The videos of '0' move together, and 'trial02' has outputs: "
    )
    assert run_id in held.message
    assert problems(scan_changing_nothing(dataset)) == ["identity_kept"]

    late = clip(nas / "trial03" / "left" / "0.mp4")
    found = scan_changing_nothing(dataset, reassign=True)
    assert problems(found) == ["file_left_out", "kept_with_outputs"]
    assert finding_of(found, "file_left_out").sample == (str(late),)
    late.unlink()

    if output is frame_run:
        shutil.rmtree(dataset.get_root("frames") / "uniform")
    else:
        drop_tracks(dataset)
    assert scan(dataset, reassign=True) == ()
    assert {row[1:3] for name, row in places(dataset).items() if "trial" in name} == {
        ("0", "")
    }


def test_outputs_hold_the_names_of_a_removed_pattern_in_index_media(
    dataset: Dataset,
    nas: Path,
    trial: dict[str, Place],
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = tracker_table(dataset, "trial02", "left")
    before = media_index_bytes(dataset)
    _ = capsys.readouterr()

    _ = dataset.index_media([nas], reassign=True)

    assert media_index_bytes(dataset) == before
    assert places(dataset) == trial
    assert run_id in capsys.readouterr().err


@pytest.mark.parametrize(
    ("output", "holds"),
    [(frame_run, True), (tracker_table, True), (imported_table, False)],
)
def test_a_removed_pattern_that_only_gave_a_camera(
    dataset: Dataset, nas: Path, output: Callable[..., str], holds: bool
) -> None:
    _ = clip(nas / "cam1" / "rec.mp4")
    declare(dataset, source(nas, STEM_CAMERA))
    _ = scan(dataset)
    run_id = output(dataset, "rec", "cam1")
    declare(dataset, source(nas))

    found = scan(dataset, reassign=True)

    if holds:
        assert places(dataset) == {"cam1/rec.mp4": ("", "rec", "cam1", "0")}
        assert problems(found) == ["kept_with_outputs"]
        assert run_id in found[0].message
        assert scan_changing_nothing(dataset, reassign=True) == found
    else:
        assert places(dataset) == {"cam1/rec.mp4": ("", "rec", "", "0")}
        assert found == ()


def test_outputs_hold_the_names_of_a_changed_pattern(
    dataset: Dataset, nas: Path, trial: dict[str, Place]
) -> None:
    run_id = frame_run(dataset, "trial02", "left")
    declare(dataset, source(nas, r"^[^/]+/(?P<sequence>left|right)/\d+\.mp4$"))

    found = scan_changing_nothing(dataset, reassign=True)

    assert places(dataset) == trial
    assert problems(found) == ["kept_with_outputs"]
    assert run_id in found[0].message


def test_outputs_hold_the_row_of_a_changed_pattern_that_misses_it(
    dataset: Dataset, nas: Path, trial: dict[str, Place]
) -> None:
    run_id = frame_run(dataset, "trial02", "left")
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS))

    found = scan(dataset, reassign=True)

    assert places(dataset) == trial | session_places(["s1"], ["Camera1"], [0])
    assert problems(found) == ["entry_pattern_missed", "kept_with_outputs"]
    held = finding_of(found, "kept_with_outputs")
    assert held.count == 2
    assert run_id in held.message


@pytest.mark.parametrize("named", [False, True])
def test_outputs_hold_no_other_video_of_a_source_without_a_pattern(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    """*named* adds a video to which a removed pattern gave its stem.

    An assigned video is derived again, and the row of a stem stays as it is. Neither
    lists an output.
    """
    if named:
        _ = clip(nas / "kept" / "s3.mp4")
        declare(dataset, source(nas, r"(?P<sequence>s3)\.mp4$"))
        _ = scan(dataset)
    _ = clip(nas / "plain.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    assign(dataset, clip(nas / "mine.mp4"), "s", "top")
    for sequence, camera in (("s", "top"), ("plain", ""), ("s3", "")):
        _ = tracker_table(dataset, sequence, camera)
    _ = clip(nas / "new.mp4")
    calls = listings(dataset, monkeypatch)

    assert scan(dataset, reassign=True) == ()

    stems = ["mine.mp4", "new.mp4", "plain.mp4", *(["kept/s3.mp4"] if named else [])]
    assert places(dataset) == {name: ("", Path(name).stem, "", "0") for name in stems}
    assert calls == []


@pytest.mark.parametrize("reassign", [False, True])
def test_a_new_video_of_a_source_without_a_pattern_beside_held_ones(
    dataset: Dataset, nas: Path, reassign: bool
) -> None:
    """An ordinary scan indexes it by its stem, and a reassigning one leaves it out."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = tracker_table(dataset, "0")
    new = clip(nas.parent / "plain" / "s1.mp4")
    declare(dataset, source(nas, SESSIONS), source(new.parent))
    before = places(dataset)

    found = scan(dataset, reassign=reassign)

    if reassign:
        assert places(dataset) == before
        assert finding_of(found, "file_left_out").sample == (str(new),)
    else:
        assert places(dataset) == before | {"s1.mp4": ("", "s1", "", "0")}


@pytest.mark.parametrize("named", [False, True], ids=["by-stem", "by-pattern"])
def test_a_reassigning_scan_uses_the_rule_only_for_rows_that_a_pattern_named(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS if named else None))
    _ = scan(dataset)
    declare(dataset, source(nas))
    index = dataset.get_root("media_raw") / "index.csv"
    used: list[bool] = []
    rule = PatternRows.without_pattern

    def without_pattern(stored_key: StoredKey) -> PatternRows:
        used.append(index_lock_held_by_this_thread(index))
        return rule(stored_key)

    monkeypatch.setattr(PatternRows, "without_pattern", without_pattern)

    _ = scan(dataset, reassign=True)

    assert set(used) == ({False, True} if named else set())
    assert places(dataset) == {"s1/videos/Camera1/0.mp4": ("", "0", "", "0")}


def test_a_row_that_a_pattern_names_while_the_scan_runs_is_kept(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan reads no such row before the lock, so the outputs are not listed."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    by_pattern = places(dataset)
    index = dataset.get_root("media_raw") / "index.csv"
    written = index.read_text()
    _ = index.write_text(written.splitlines()[0] + "\n")
    declare(dataset, source(nas))
    before_the_media_write(monkeypatch, lambda: index.write_text(written))

    found = scan(dataset, reassign=True)

    assert places(dataset) == by_pattern
    assert "scan again" in finding_of(found, "kept_with_outputs").message.lower()


def test_the_outputs_of_a_removed_pattern_are_listed_once(
    dataset: Dataset,
    trial: dict[str, Place],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del trial
    calls = listings(dataset, monkeypatch)

    _ = scan(dataset, reassign=True)

    assert calls == [False]


def test_a_video_that_a_pattern_names_while_the_scan_runs_is_kept(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its outputs were not listed before the lock."""
    _ = clip(nas / "trial02" / "left" / "0.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)

    def name() -> None:
        declare(dataset, source(nas, SIDES))
        _ = scan(dataset, reassign=True)
        _ = tracker_table(dataset, "trial02", "left")
        declare(dataset, source(nas))

    before_the_media_write(monkeypatch, name)

    found = scan(dataset, reassign=True)

    assert places(dataset) == {"trial02/left/0.mp4": ("", "trial02", "left", "0")}
    assert problems(found) == ["kept_with_outputs"]
    assert "Scan again" in found[0].message


def test_a_store_that_outputs_keep_holds_the_names_of_both_sources(
    dataset: Dataset, nas: Path, make_imgstore: MakeStore
) -> None:
    """The video of the removed pattern cannot join the store, so the other stays."""
    _ = motif_store(make_imgstore, nas / "rec", "A")
    _ = clip(nas / "left" / "rec.mp4")
    other = clip(nas.parent / "beside" / "rec-top.mp4")
    declare(
        dataset,
        source(nas, r"^(?P<sequence>left)/rec\.mp4$"),
        source(other.parent),
    )
    _ = scan(dataset)
    _ = frame_run(dataset, "rec")
    before = places(dataset)
    declare(
        dataset,
        source(nas),
        source(other.parent, r"^(?P<sequence>rec)-(?P<camera>top)\.mp4$"),
    )

    found = scan_changing_nothing(dataset, reassign=True)

    assert places(dataset) == before
    assert problems(found) == ["kept_with_outputs", "kept_with_outputs"]


# --- two sources that reach one file --------------------------------------------------------


@pytest.mark.parametrize("missing_first", [True, False])
@pytest.mark.parametrize("indexed", [False, True])
def test_the_source_that_names_a_file_wins(
    dataset: Dataset, nas: Path, missing_first: bool, indexed: bool
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    if indexed:
        declare(dataset, source(nas))
        _ = scan(dataset)
    names_it = source(
        nas.parent,
        r"^nas/(?P<sequence>over)(?P<camera>view)\.mp4$",
        name="naming",
        files=("nas/overview.mp4",),
    )
    misses_it = source(nas, SESSIONS)
    order = [misses_it, names_it] if missing_first else [names_it, misses_it]
    declare(dataset, *order)

    found = scan(dataset)

    named = {"overview.mp4": ("", "over", "view", "0")}
    if indexed:
        assert places(dataset)["overview.mp4"] == ("", "overview", "", "0")
        assert problems(found) == [
            "entry_pattern_missed",
            "identity_kept",
            "identity_kept",
        ]
        found = scan(dataset, reassign=True)
    assert places(dataset) == session_places(["s1"], ["Camera1"], [0]) | named
    assert problems(found) == ["entry_pattern_missed"]
    assert scan_changing_nothing(dataset) == found


def test_a_file_has_its_place_among_the_clips_of_the_source_that_names_it(
    dataset: Dataset, nas: Path
) -> None:
    """The first source misses ``100.mp4``, which gives the file no place."""
    for name in ("20", "100"):
        _ = clip(nas / f"s1/videos/Camera1/{name}.mp4")
    misses_it = source(
        nas.parent,
        r"^(?P<sequence>nothing)$",
        files=("nas/s1/videos/Camera1/100.mp4",),
    )
    declare(dataset, misses_it, source(nas, SESSIONS))

    assert problems(scan(dataset)) == ["entry_pattern_unmatched"]

    assert places(dataset) == session_places(["s1"], ["Camera1"], (20, 100))


def test_a_named_file_that_no_longer_decodes_leaves_the_index(
    dataset: Dataset, nas: Path
) -> None:
    """As a file of a source without a pattern does."""
    sessions(nas, ["s1"], ["Camera1"], [0, 3500])
    declare(dataset, source(nas, SESSIONS))
    _ = scan(dataset)
    _ = clip(nas / "s1/videos/Camera1/0.mp4", "unreadable")

    assert scan(dataset) == ()

    assert places(dataset) == session_places(["s1"], ["Camera1"], [3500])


def test_a_dropped_row_returns_with_the_source_that_names_it(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    names_it = source(
        nas.parent,
        r"^nas/(?P<sequence>over)(?P<camera>view)\.mp4$",
        name="naming",
        files=("nas/overview.mp4",),
    )
    declare(dataset, source(nas, SESSIONS), names_it)

    _ = scan(dataset, reassign=True, only=["nas"])
    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])

    _ = scan(dataset)
    assert places(dataset)["overview.mp4"] == ("", "over", "view", "0")


# --- an index that changes while the scan runs ------------------------------------------------


@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("reassign", [False, True])
@pytest.mark.parametrize("which", ["missed", "left-out"])
def test_a_row_that_is_assigned_while_the_scan_runs_is_kept(
    dataset: Dataset,
    nas: Path,
    monkeypatch: pytest.MonkeyPatch,
    which: str,
    reassign: bool,
    prune: bool,
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    declare(dataset, source(nas))
    _ = scan(dataset)
    _ = tracker_table(dataset, "0")
    declare(dataset, source(nas, SESSIONS))
    late = clip(
        nas / ("overview.mp4" if which == "missed" else "s1/videos/Camera2/0.mp4")
    )
    during: list[Mapping[str, str]] = []

    def assigned() -> None:
        assign(dataset, late, "mine", "top", group="g")
        during.append(index_rows(dataset)[str(late.relative_to(nas))])

    before_the_media_write(monkeypatch, assigned)

    _ = scan(dataset, reassign=reassign, prune=prune)

    assert len(during) == 1
    assert index_rows(dataset)[str(late.relative_to(nas))] == during[0]
    assert during[0]["assignment_source"] == "assigned"
    _ = scan(dataset)
    assert index_rows(dataset)[str(late.relative_to(nas))] == during[0]


@pytest.mark.parametrize("change", ["assigned", "calibrated"])
def test_a_row_that_the_scan_chose_to_drop_is_kept_when_it_changed(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    missed = clip(nas / "overview.mp4")
    declare(dataset, source(nas))
    _ = scan(dataset)
    declare(dataset, source(nas, SESSIONS))

    def changed() -> None:
        if change == "assigned":
            assign(dataset, missed, "mine", "top")
        else:
            _ = dataset.set_media_calibration(0.02, sequence="overview")

    before_the_media_write(monkeypatch, changed)

    _ = scan(dataset, reassign=True)

    row = index_rows(dataset)["overview.mp4"]
    if change == "assigned":
        assert (row["sequence"], row["camera"]) == ("mine", "top")
    else:
        assert (row["sequence"], row["cm_per_pixel"]) == ("overview", "0.02")


def test_a_row_that_leaves_while_the_scan_runs_does_not_return(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    assign(dataset, nas / "overview.mp4", "mine")
    declare(dataset, source(nas, SESSIONS))
    index = dataset.get_root("media_raw") / "index.csv"
    empty = index.read_text().splitlines()[0] + "\n"
    before_the_media_write(monkeypatch, lambda: index.write_text(empty))

    _ = scan(dataset)

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])


def test_a_file_that_could_join_only_under_the_lock_waits_for_the_next_scan(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was left out and not probed when its sibling took the names."""
    sessions(nas, ["s1"], ["Camera1"], [0])
    first = nas / "s1/videos/Camera1/0.mp4"
    assign(dataset, first, "mine")
    declare(dataset, source(nas, SESSIONS))
    _ = clip(nas / "s1/videos/Camera2/0.mp4")
    before_the_media_write(monkeypatch, lambda: assign(dataset, first, "s1", "Camera1"))

    found = scan(dataset)

    assert places(dataset) == session_places(["s1"], ["Camera1"], [0])
    assert "Scan again" in finding_of(found, "file_left_out").message
    assert scan(dataset) == ()
    assert places(dataset) == session_places(["s1"], ["Camera1", "Camera2"], [0])


@pytest.mark.parametrize("sequence", ["mine", "s1"])
def test_a_change_that_is_needed_only_under_the_lock_is_not_made(
    dataset: Dataset, nas: Path, monkeypatch: pytest.MonkeyPatch, sequence: str
) -> None:
    """The outputs of the entry, or of the camera in the same entry, were not listed."""
    video = clip(nas / "s1/videos/Camera1/0.mp4")
    declare(dataset, source(nas, SESSIONS))
    before_the_media_write(monkeypatch, lambda: assign(dataset, video, sequence, "top"))

    found = scan(dataset, reassign=True)

    assert places(dataset) == {"s1/videos/Camera1/0.mp4": ("", sequence, "top", "0")}
    assert "scan again" in finding_of(found, "kept_with_outputs").message.lower()


# --- a sample of small layouts ----------------------------------------------------------------------

CASES = 16
"""How many layouts are drawn."""

SEED = 37
"""A seed whose first ``CASES`` layouts reach each of ``RULES``."""

SAMPLED = tuple(
    f"{folder}/{session}/videos/{camera}/{start}.mp4"
    for folder, session, camera, start in itertools.product(
        ("a", "b"), ("s1", "s2"), ("Camera1", "Camera2"), (20, 100)
    )
) + ("a/overview.mp4", "b/s1/20.mp4")
"""The files that a layout draws from. ``SESSIONS`` misses the last two."""


@dataclass(frozen=True, slots=True)
class Layout:
    """An indexed folder, what arrives in it, and the scan that follows.

    The sources ``a`` and ``b`` are the two folders of ``nas``. States left out:
    stores, whose rule ``test_camera_rules.py`` samples; links and a file that two
    sources reach, which change the owner of a file and not a rule sampled here;
    calibrated, replaced and unreadable files, and an index that changes while the scan
    runs, because each needs a fixed state that the tests above build; and a group,
    which only spells the entry.

    Attributes:
        before: The files that the first scan indexes.
        after: The files that arrive then.
        by_stem: The sources without a pattern in the first scan.
        removed: The sources without a pattern in the scan that follows.
        assigned: The file that a scope assigns, and its place, if any.
        output: What makes an output of ``holder``, or ``None``.
        holder: The entry with the output, named by its sequence.
        reassign: Whether the scan derives the indexed files again.
    """

    before: tuple[str, ...]
    after: tuple[str, ...]
    by_stem: tuple[str, ...]
    removed: tuple[str, ...]
    assigned: tuple[str, str, str] | None
    output: Callable[[Dataset, str], str] | None
    holder: str
    reassign: bool

    @property
    def named(self) -> dict[str, tuple[str, str]]:
        """The sequence and camera that the scan would give each file, if any."""
        found: dict[str, tuple[str, str]] = {}
        for name in (*self.before, *self.after):
            match = re.search(SESSIONS, name[2:])
            if name[0] in self.removed:
                found[name] = (Path(name).stem, "")
            elif match is not None:
                found[name] = (match["sequence"], match["camera"])
        return found

    @property
    def splits(self) -> bool:
        """Whether both sources have files of one entry, before or after the scan."""
        files = [(name[0], entry) for name, (entry, _) in self.named.items()]
        if self.assigned is not None:
            files.append((self.assigned[0][0], self.assigned[1]))
        feeds = [{entry for of, entry in files if of == name} for name in ("a", "b")]
        return bool(feeds[0] & feeds[1])

    def holdable(self, name: str) -> bool:
        """Whether outputs can hold an indexed file.

        A source without a pattern holds only what a pattern named.
        """
        assigned = self.assigned is not None and self.assigned[0] == name
        by_pattern = name[0] not in self.by_stem and re.search(SESSIONS, name[2:])
        return name[0] not in self.removed or bool(by_pattern and not assigned)


def drawn_layout(rng: random.Random) -> Layout:
    """One layout, in which the sources share an entry in about half of the draws."""
    apart = rng.random() < 0.5
    files = [
        name
        for name in SAMPLED
        if rng.random() < 0.5 and not (apart and name[:4] in ("a/s2", "b/s1"))
    ]
    rng.shuffle(files)
    before = tuple(files[: rng.randint(0, len(files))])
    assigned = None
    if before and rng.random() < 0.4:
        place = rng.choice([("mine", "top"), ("s1", "Camera1"), ("20", "")])
        assigned = (rng.choice(before), *place)
    return Layout(
        before=before,
        after=tuple(files[len(before) :]),
        by_stem=rng.choice([("a", "b"), ("a",), ("b",), ()]),
        removed=rng.choice([(), (), (), ("a",), ("b",), ("a", "b")]),
        assigned=assigned,
        output=rng.choice([None, imported_table, tracker_table, frame_run]),
        holder=rng.choice(["20", "100", "s1", "mine", "overview"]),
        reassign=rng.random() < 0.6,
    )


def scanned_layout(
    layout: Layout, base: Path, nas: Path, *, one_by_one: bool = False
) -> tuple[Dataset, dict[str, Place], tuple[ScanFinding, ...]]:
    """Index *layout* in a new dataset and scan it.

    Returns:
        The dataset, its rows before the scan, and what the scan reports.
    """
    shutil.rmtree(nas)
    nas.mkdir()
    for folder in ("a", "b"):
        (nas / folder).mkdir()
    dataset = make_dataset(base)
    for name in layout.before:
        # One time for each layout's files, which the index records.
        os.utime(clip(nas / name), (1_700_000_000, 1_700_000_000))
    first = [
        source(nas / name, None if name in layout.by_stem else SESSIONS)
        for name in ("a", "b")
    ]
    declare(dataset, *first)
    _ = scan(dataset)
    if layout.assigned is not None:
        name, sequence, camera = layout.assigned
        assign(dataset, nas / name, sequence, camera)
    before = places(dataset)
    if layout.output is not None:
        _ = layout.output(dataset, layout.holder)
    for name in layout.after:
        os.utime(clip(nas / name), (1_700_000_000, 1_700_000_000))
    then = [
        source(nas / name, None if name in layout.removed else SESSIONS)
        for name in ("a", "b")
    ]
    declare(dataset, *then)
    found = [
        finding
        for only in ((["a"], ["b"]) if one_by_one else ((),))
        for finding in scan(dataset, reassign=layout.reassign, only=only)
    ]
    return dataset, before, tuple(found)


RULES = (
    "apart",
    "stays",
    "held",
    "held without a pattern",
    "moved",
    "moved without a pattern",
    "left out",
    "joined",
    "dropped",
)
"""What :func:`check_layout` counts, and the comparison of one scan with two."""


def check_layout(
    layout: Layout,
    before: Mapping[str, Place],
    after: Mapping[str, Place],
    reported: Callable[[str, ScanProblem], bool],
    seen: Counter[str],
) -> None:
    """Check the rows after the scan of *layout* against those *before* it.

    *reported* says whether the scan reports a file with a problem.
    """
    named = layout.named
    for name, (_, sequence, camera, _) in before.items():
        row = after.get(name)
        moves = row is None or row[1:3] != (sequence, camera)
        if not layout.reassign:
            assert not moves, (name, layout)
            seen["stays"] += 1
        elif (
            layout.output is not None
            and sequence == layout.holder
            and layout.holdable(name)
        ):
            # Another camera of the same entry strands only what names this one, which
            # is "" for the frame run and for the table of the tracker.
            leaves = name not in named or named[name][0] != sequence
            if leaves or (not camera and layout.output is not imported_table):
                assert not moves, (name, layout)
                seen["held"] += 1
                seen["held without a pattern"] += name[0] in layout.removed
        elif moves:
            assert row is None or row[1:3] == named[name], (name, layout)
            seen["dropped" if row is None else "moved"] += 1
            seen["moved without a pattern"] += name[0] in layout.removed
        if layout.reassign and not moves and named.get(name) != (sequence, camera):
            # A missed file stays for no outputs when it is assigned, or when the
            # pattern names nothing in its source.
            assigned = layout.assigned is not None and layout.assigned[0] == name
            alone = name[0] not in {other[0] for other in named}
            if name in named or not (assigned or alone):
                assert reported(name, "kept_with_outputs"), (name, layout)
    for name in layout.after:
        if name not in named:
            assert name not in after, (name, layout)
        elif name in after:
            assert after[name][1:3] == named[name], (name, layout)
            seen["joined"] += 1
        else:
            assert reported(name, "file_left_out"), (name, layout)
            assert name[0] not in layout.removed or layout.reassign, (name, layout)
            seen["left out"] += 1
    # No recording is split between its names and other places by this scan.
    # A source without a pattern takes a new file on an ordinary scan as it always does.
    for target in {entry for entry, _ in named.values()}:
        members = [
            name
            for name, (entry, _) in named.items()
            if entry == target
            and (name[0] not in layout.removed or layout.reassign)
            and (name not in before or layout.holdable(name))
        ]
        arrived = {name for name in members if name not in before and name in after}
        stays = {n for n in members if n in before and after[n][1:3] != named[n]}
        assert not (arrived and stays), layout
    counted: dict[tuple[str, str], list[int]] = {}
    for _, sequence, camera, order in after.values():
        counted.setdefault((sequence, camera), []).append(int(order))
    for orders in counted.values():
        assert sorted(orders) == list(range(len(orders))), layout


def test_the_rules_hold_over_a_sample_of_layouts(
    tmp_path: Path, nas: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawing, rng = random.Random(SEED), random.Random(0)
    walk = Path.rglob
    seen: Counter[str] = Counter()

    def shuffled(self: Path, pattern: str) -> list[Path]:
        found = sorted(walk(self, pattern))
        rng.shuffle(found)
        return found

    for number in range(CASES):
        layout = drawn_layout(drawing)
        base = tmp_path / str(number)
        dataset, before, found = scanned_layout(layout, base / "one", nas)
        after = places(dataset)

        def reported(
            name: str,
            problem: ScanProblem,
            found: tuple[ScanFinding, ...] = found,
        ) -> bool:
            # A finding of many files names only some of them.
            return any(
                finding.problem == problem
                and (
                    str(nas / name) in finding.sample
                    or finding.count != len(finding.sample)
                )
                for finding in found
            )

        check_layout(layout, before, after, reported, seen)
        written = media_index_bytes(dataset)

        _ = scan_changing_nothing(dataset, reassign=layout.reassign)

        with monkeypatch.context() as patched:
            patched.setattr(Path, "rglob", shuffled)
            other, _, _ = scanned_layout(layout, base / "two", nas)
        assert media_index_bytes(other) == written, layout

        # Two scans know less than one of an entry that both sources feed.
        if not layout.splits:
            seen["apart"] += 1
            single, _, _ = scanned_layout(layout, base / "three", nas, one_by_one=True)
            assert places(single) == after, layout

    # The sample reaches each rule.
    assert all(seen[rule] for rule in RULES), seen


# --- where the findings go ----------------------------------------------------------------------


def test_the_command_and_the_mcp_scan_return_the_findings(
    dataset: Dataset, nas: Path
) -> None:
    sessions(nas, ["s1"], ["Camera1"], [0])
    _ = clip(nas / "overview.mp4")
    declare(dataset, source(nas, SESSIONS))

    (finding,) = scan_by_command_and_mcp(dataset)

    assert (finding.problem, finding.count) == ("entry_pattern_missed", 1)
