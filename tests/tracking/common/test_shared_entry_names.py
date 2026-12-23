"""Two entries with one entry key: the entry that sorts first is read, the other lost.

``(a, b__c)`` and ``(a__b, c)`` both key as ``a__b__c``, and so do a nameless entry
whose file is ``b.mp4`` and the entry ``b``. A media write refuses the first pair
today, and an index written before that refusal holds it. A run reads the entry
that sorts first by ``(group, sequence)`` and fails the other alone with an
``entry_error``. Which entry that is does not depend on the camera that the params
name, on whether the run's scope names that entry, or on whether its media can be
read.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import MediaLayout, MediaScanSource
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import (
    media_composition_for,
    read_tracks_index,
)
from mosaic.core.scope import Scope
from mosaic.runlog import reduce_run_log, run_log_path
from mosaic.tracking.common.index import tracker_index_path
from tests.helpers import (
    TRACKER_RUNS,
    MediaClip,
    PathState,
    entry_error_lines,
    file_digests,
    in_a_batch,
    install_fake_pose_inference,
    make_dataset,
    tracker_run_dataset,
    tree_snapshot,
    write_h264_mp4,
    write_media_index,
)

_ATTEMPT = "exec-shared-name"


@dataclass(frozen=True)
class _Pair:
    """Clips of two entries with one key, the entry that sorts first and the other."""

    clips: list[MediaClip]
    first: Entry
    later: Entry


def _pair(first_camera: str = "", later_camera: str = "") -> _Pair:
    """``(a, b__c)`` and ``(a__b, c)``, each of one camera."""
    return _Pair(
        [
            MediaClip(
                group="a",
                sequence="b__c",
                camera=first_camera,
                filename="first.mp4",
                video_uuid="uid-first",
            ),
            MediaClip(
                group="a__b",
                sequence="c",
                camera=later_camera,
                filename="later.mp4",
                video_uuid="uid-later",
            ),
        ],
        ("a", "b__c"),
        ("a__b", "c"),
    )


_STEM = _Pair(
    [
        MediaClip(sequence="", filename="b.mp4", video_uuid="uid-first"),
        MediaClip(sequence="b", filename="other.mp4", video_uuid="uid-later"),
    ],
    ("", ""),
    ("", "b"),
)
"""A nameless entry that a scope labels ``b``, and the entry ``b``."""


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    """Start each test with no record held by this process."""
    forget_pending()


def _lost_line(pair: _Pair) -> str:
    key = make_entry_key(*pair.later)
    if pair is _STEM:
        key = "b"
    return (
        f"{pair.later!r} shares the output name {key} with {pair.first!r}, "
        "which sorts first by group and sequence"
    )


@pytest.fixture(params=["trex", "infer-pose"])
def kind(request: pytest.FixtureRequest) -> str:
    chosen: str = request.param
    return chosen


def _params(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, JsonValue]:
    """Install the fake tool of *kind* and return the params that a run needs."""
    if kind == "infer-pose":
        _ = install_fake_pose_inference(monkeypatch)
        model = tmp_path / "m.pt"
        _ = model.write_bytes(b"weights")
        return {"model": str(model)}
    install, params = TRACKER_RUNS[kind]
    _ = install(monkeypatch)
    return params(tmp_path)


def _run(
    ds: Dataset,
    kind: str,
    params: dict[str, JsonValue],
    pair: _Pair,
    *,
    scoped: bool,
) -> None:
    scope = Scope(entries=[pair.later, pair.first]) if scoped else None
    _ = run_op(ds, kind, params, scope=scope, execution_id=_ATTEMPT)


@pytest.mark.parametrize("batched", [False, True], ids=["plain", "batch"])
@pytest.mark.parametrize("scoped", [False, True], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("pair", [_pair(), _STEM], ids=["separator", "stem"])
def test_the_later_entry_is_a_loss_and_the_first_is_published(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    pair: _Pair,
    scoped: bool,
    batched: bool,
) -> None:
    ds = tracker_run_dataset(tmp_path, pair.clips)
    params = _params(kind, tmp_path, monkeypatch)
    if batched:
        in_a_batch(monkeypatch, _ATTEMPT)

    _run(ds, kind, params, pair, scoped=scoped)

    (line,) = entry_error_lines(ds, _ATTEMPT)
    assert _lost_line(pair) in line
    snapshot = reduce_run_log(run_log_path(ds.base_dir, _ATTEMPT))
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)
    table = read_tracks_index(ds)
    published = list(zip(table["group"], table["sequence"], strict=True))
    assert published == [("", "b") if pair is _STEM else pair.first]


@pytest.mark.parametrize(
    ("cameras", "camera", "scoped", "errors"),
    [
        (("x", "y"), "y", False, 1),
        (("x", "y"), "y", True, 2),
    ],
    ids=["first-skipped", "first-refused"],
)
def test_the_later_entry_is_lost_when_the_first_is_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    cameras: tuple[str, str],
    camera: str,
    scoped: bool,
    errors: int,
) -> None:
    """The later entry holds the named camera. The first, which owns the key, does not."""
    pair = _pair(*cameras)
    ds = tracker_run_dataset(tmp_path, pair.clips)
    params = {**_params(kind, tmp_path, monkeypatch), "camera": camera}

    with pytest.raises(AllEntriesFailed):
        _run(ds, kind, params, pair, scoped=scoped)

    lines = entry_error_lines(ds, _ATTEMPT)
    assert len(lines) == errors
    assert any(_lost_line(pair) in line for line in lines)
    assert read_tracks_index(ds).empty


def _owner_outputs(
    ds: Dataset, kind: str, key: str
) -> tuple[str, dict[str, str], PathState, dict[str, PathState]]:
    """Return the index rows, the table and the work directory that *key* names."""
    (table,) = ds.get_root("tracks").glob(f"*/{key}.parquet")
    (work,) = (ds.base_dir / "_tracking" / kind).glob(f"*/{key}")
    return (
        read_tracks_index(ds).to_csv(index=False),
        file_digests(table.parent),
        tree_snapshot(table)["."],
        tree_snapshot(work),
    )


@pytest.mark.parametrize("pair", [_pair(), _STEM], ids=["separator", "stem"])
def test_the_later_entry_scoped_alone_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, pair: _Pair
) -> None:
    ds = tracker_run_dataset(tmp_path, pair.clips)
    params = _params(kind, tmp_path, monkeypatch)
    _ = run_op(
        ds, kind, params, scope=Scope(entries=[pair.first]), execution_id="exec-first"
    )
    key = "b" if pair is _STEM else make_entry_key(*pair.first)
    before = _owner_outputs(ds, kind, key)

    with pytest.raises(AllEntriesFailed):
        _ = run_op(
            ds, kind, params, scope=Scope(entries=[pair.later]), execution_id=_ATTEMPT
        )

    (line,) = entry_error_lines(ds, _ATTEMPT)
    assert _lost_line(pair) in line
    assert f"Give {pair.later!r}, not the other entry, another name" in line
    assert _owner_outputs(ds, kind, key) == before


@pytest.mark.parametrize("scoped", [False, True], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("pair", [_pair(), _STEM], ids=["separator", "stem"])
def test_an_owner_whose_media_cannot_be_routed_still_owns_its_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    pair: _Pair,
    scoped: bool,
) -> None:
    """A rotated clip needs a transcode that has not run."""
    ds = tracker_run_dataset(
        tmp_path, [replace(pair.clips[0], rotation=90), pair.clips[1]]
    )
    params = _params(kind, tmp_path, monkeypatch)

    with pytest.raises(AllEntriesFailed):
        _run(ds, kind, params, pair, scoped=scoped)

    lines = entry_error_lines(ds, _ATTEMPT)
    assert len(lines) == 2
    assert any(_lost_line(pair) in line for line in lines)
    assert read_tracks_index(ds).empty


def _files(root: Path) -> dict[str, PathState]:
    return {
        path: state for path, state in tree_snapshot(root).items() if not state.is_dir
    }


@pytest.mark.media
@pytest.mark.parametrize(
    ("pair", "layout", "indexed", "renamed", "new_name"),
    [
        (_pair(), "stem", "c.mp4", "d.mp4", "d"),
        (_STEM, "per_sequence", "b/other.mp4", "d/other.mp4", "d"),
    ],
    ids=["separator", "stem"],
)
def test_renaming_the_refused_entry_lets_both_entries_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requires_ffmpeg: None,
    pair: _Pair,
    layout: MediaLayout,
    indexed: str,
    renamed: str,
    new_name: str,
) -> None:
    """The later entry is renamed by its file, or by the folder that names it."""
    ds = make_dataset(tmp_path / "ds")
    source = ds.get_root("media_raw") / "later"
    write_h264_mp4(source / indexed)
    later = replace(pair.clips[1], filename=f"later/{indexed}")
    write_media_index(ds, [pair.clips[0], later])
    params = _params("trex", tmp_path, monkeypatch)
    _ = run_op(
        ds, "trex", params, scope=Scope(entries=[pair.first]), execution_id="first"
    )
    key = "b" if pair is _STEM else make_entry_key(*pair.first)
    (table,) = ds.get_root("tracks").glob(f"*/{key}.parquet")
    (work,) = (ds.base_dir / "_tracking" / "trex").glob(f"*/{key}")
    (row,) = read_tracks_index(ds).to_dict("records")
    # A run that finds the owner tracked marks its work directory and writes no file.
    before = (tree_snapshot(table)["."], _files(work))

    (source / renamed).parent.mkdir(exist_ok=True)
    _ = (source / indexed).rename(source / renamed)
    ds.add_scan_source(MediaScanSource(id="later", path=str(source), layout=layout))
    _ = ds.scan_media()
    _ = run_op(ds, "trex", params, execution_id=_ATTEMPT)

    assert entry_error_lines(ds, _ATTEMPT) == []
    rows = {
        (str(found["group"]), str(found["sequence"])): found
        for found in read_tracks_index(ds).to_dict("records")
    }
    owner = (str(row["group"]), str(row["sequence"]))
    assert sorted(rows) == sorted([owner, ("", new_name)])
    assert (tree_snapshot(table)["."], _files(work)) == before
    assert (
        rows[owner]["consumed_media_composition"] == row["consumed_media_composition"]
    )
    assert rows[("", new_name)]["consumed_media_composition"] == media_composition_for(
        ds, "", new_name
    )
    assert media_composition_for(ds, "", new_name) != row["consumed_media_composition"]
    runs = pd.read_csv(tracker_index_path(ds, "trex"), dtype=str, keep_default_na=False)
    videos = {
        (str(found["group"]), str(found["sequence"])): ds.resolve_path(
            str(found["video_abs_path"])
        )
        for found in runs.to_dict("records")
    }
    assert sorted(videos) == sorted([owner, ("", new_name)])
    assert videos[("", new_name)] == source / renamed
    assert videos[owner].name == pair.clips[0].filename
