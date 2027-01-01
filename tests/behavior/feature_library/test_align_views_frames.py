"""Which tables of a camera ``align-views`` refuses, by what their rows say.

A table that is on other frames than its camera's clock puts rows of another
moment on a frame with ``paired__`` true. Most cameras here are timed by a
declared rate, and their tables are published as a tracker publishes them.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.align_views import AlignViews
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.graph import plan_pipeline
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.placement import EntryAxis
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.types import Result
from mosaic.tracking import register_ops
from mosaic.tracking.common.bridge import publish_tracks_table
from tests.helpers import (
    MediaClip,
    add_tracks_table,
    add_videos,
    declare_source,
    frame_times,
    logged_events,
    make_dataset,
    make_variable_rate,
    recipe_of,
    record_variant_camera,
    result_outputs,
    stores_dir,
    track_table,
    transcode_view,
    view_clip,
    views_dir,
    write_clocked_store,
    write_division_rows,
    write_media_index,
)

_FPS: Final = 30.0
_FRAMES: Final = 100
_FIRST_ROW: Final = 30
"""The frame of its member from which on a published table has rows."""
_CAMERAS: Final = ("a", "b")
_MOVED: Final = {"a": 0.0, "b": 1000.0}
_GROUP: Final = "run"
S0: Final[Entry] = (_GROUP, "s0")
S1: Final[Entry] = (_GROUP, "s1")
S2: Final[Entry] = (_GROUP, "s2")
REC: Final[Entry] = ("", "rec")

_AGGREGATE: Final = {"columns": ["X"], "aggs": ["mean"]}

_RESAMPLED: Final = "align before resampling"
_UNKNOWN: Final = "nothing says what"
_LOST: Final = "no longer address the video"

Over = Literal["variants", "runs"]
OVER: Final[tuple[Over, ...]] = ("variants", "runs")
Views = dict[str, str] | dict[str, dict[str, str]]


def _variant(camera: str, producer: str = "trex") -> str:
    return f"{producer}.0.1-{camera * 10}"


# --- A dataset and its tables ------------------------------------------------------


def _other_video(clip: MediaClip) -> MediaClip:
    """*clip* as the video of another length that replaced it: another file."""
    return dataclasses.replace(
        clip,
        filename=f"views/{clip.frame_count}/{clip.filename.removeprefix('views/')}",
        video_uuid=f"{clip.video_uuid}-{clip.frame_count}",
    )


def _index_videos(
    ds: Dataset,
    frames: Mapping[Entry, int],
    cameras: Sequence[str] = _CAMERAS,
) -> None:
    """Write the media index anew: a video per entry and camera, of *frames* frames.

    A video of another length is another video.
    """
    clips = [
        view_clip(camera, group=group, sequence=sequence, frames=count, fps=_FPS)
        for (group, sequence), count in frames.items()
        for camera in cameras
    ]
    named = [
        clip if clip.frame_count == _FRAMES else _other_video(clip) for clip in clips
    ]
    for clip in named:
        (ds.get_root("media_raw") / clip.filename).parent.mkdir(
            parents=True, exist_ok=True
        )
    write_media_index(ds, named)


def _empty_dataset(base: Path) -> Dataset:
    return make_dataset(
        base, roots=("media_raw", "media", "tracks", "clocks", "features", "arenas")
    )


def _dataset(
    base: Path, frames: Mapping[Entry, int], *, cameras: Sequence[str] = _CAMERAS
) -> Dataset:
    """A dataset of the entries of *frames* at a declared rate, with clocks.

    The entries of the group ``run`` are members of one continuous recording.
    """
    register_ops()
    ds = _empty_dataset(base)
    _index_videos(ds, frames, cameras)
    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": dict.fromkeys(cameras, 0.0)},
    )
    if any(group == _GROUP for group, _ in frames):
        ds.set_continuous_groups([_GROUP])
    assert not ds.build_clocks(list(frames)).failed
    return ds


def _track(
    ds: Dataset,
    camera: str,
    entry: Entry,
    *,
    rows_from: int = _FIRST_ROW,
    moved: float | None = None,
    frames_read: int | None = None,
    short: int | None = None,
    known_tail_loss: int | None = None,
    windowed: bool = False,
    producer: str = "trex",
) -> str:
    """Publish the table of *camera* over *entry* as a tracker does.

    The tool reads the media that the entry has now, numbers its rows from 0, and
    has rows from frame *rows_from* on. ``X`` is the tool's frame number plus
    *moved*.

    Args:
        ds: The dataset.
        camera: The camera that the run names.
        entry: The entry.
        rows_from: The first of the tool's frames that has a row.
        moved: What is added to ``X``, by default one value per camera.
        frames_read: The frames that the tool read, by default all.
        short: How many frames fewer than all the tool read, with *frames_read*
            unset. A negative number reads more.
        known_tail_loss: The loss at the end of the file that the row records.
        windowed: Whether the run read under a frame window, so that the row
            records no media frames.
        producer: The tracker.

    Returns:
        The variant.
    """
    group, sequence = entry
    resolved = ds.resolve_media(group, sequence, camera)
    count = sum(facts.frame_count for facts in resolved.facts)
    axis = EntryAxis.of_entry_media(
        resolved.facts,
        windowed=windowed,
        first_frame=resolved.first_frame,
        time_offset=resolved.time_offset,
    )
    table = track_table(
        group, sequence, n_rows=count - rows_from, start_frame=rows_from
    )
    table["X"] = table["frame"] + (_MOVED.get(camera, 0.0) if moved is None else moved)
    table = table.drop(columns="feat_a")
    if frames_read is None and short is not None:
        frames_read = count - short
    elif frames_read is None and producer != "sleap":
        frames_read = count
    _ = publish_tracks_table(
        ds,
        table,
        kind=producer,
        group=group,
        sequence=sequence,
        tracks_variant=_variant(camera, producer),
        producer_run_id=f"{producer}.0.1-run",
        source=ds.get_root("tracks"),
        consumed=list(resolved.paths),
        axis=axis,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        carries_tracklets=True,
        camera=camera,
    )
    return _variant(camera, producer)


def _tracked(
    ds: Dataset, *entries: Entry, cameras: Sequence[str] = _CAMERAS
) -> dict[str, str]:
    """A tracker variant of each camera over *entries*."""
    for entry in entries:
        for camera in cameras:
            _ = _track(ds, camera, entry)
    return {camera: _variant(camera) for camera in cameras}


def _row(
    ds: Dataset,
    variant: str,
    camera: str,
    entry: Entry,
    frames: Sequence[int] | range,
    *,
    source: str = "",
    first_frame: int | None = None,
    media_frames: int | None = None,
    frames_read: int | None = None,
    moved: float | None = None,
) -> None:
    """Write the row and table of *variant*, numbered by *frames*, by hand.

    *source* is the variant of the table that this one was made from.
    """
    table = track_table(*entry, n_rows=len(frames), start_frame=frames[0])
    table["X"] = table["frame"] + (_MOVED[camera] if moved is None else moved)
    source_table = (
        ds.get_root("tracks") / source / f"{make_entry_key(*entry)}.parquet"
        if source
        else Path()
    )
    add_tracks_table(
        ds,
        variant,
        table,
        std_format="trex_v2",
        consumed_source_roots=("tracks",) if source else ("tracks_raw",),
        source=source_table if source else "",
        first_frame=first_frame,
        media_frames=media_frames,
        frames_read=frames_read,
        consumed_composition=f"raw-{camera}",
        camera=camera,
    )


def _speeds(ds: Dataset, variants: Mapping[str, str]) -> dict[str, Result]:
    """A run of ``speed-angvel`` over each camera's variant."""
    return {
        camera: run_feature(ds, SpeedAngvel(), tracks_run_id=variant)
        for camera, variant in variants.items()
    }


def _means(ds: Dataset, variants: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """A run of ``frame-aggregate`` over each camera's variant."""
    runs: dict[str, dict[str, str]] = {}
    for camera, variant in variants.items():
        feature = FrameAggregate(params=dict(_AGGREGATE))
        result = run_feature(ds, feature, tracks_run_id=variant)
        assert result.run_id is not None
        runs[camera] = {"feature": result.feature, "run_id": result.run_id}
    return runs


def _views(ds: Dataset, variants: Mapping[str, str], over: Over) -> Views:
    return dict(variants) if over == "variants" else _means(ds, variants)


# --- A run of align-views ----------------------------------------------------------


def _params(views: Views) -> dict[str, JsonValue]:
    over_variants = all(isinstance(view, str) for view in views.values())
    named: dict[str, JsonValue] = {
        camera: view if isinstance(view, str) else dict[str, JsonValue](view)
        for camera, view in views.items()
    }
    return {
        "views": named,
        "reference_camera": "a",
        "ids": "shared" if over_variants else "per_view",
    }


def _align(
    ds: Dataset, views: Views, attempt: str
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Run ``align-views``, and return its outputs and each failed entry's error.

    An entry that fails keeps an earlier output, so the outputs of failed
    entries are left out.
    """
    feature = AlignViews(params=dict(_params(views)))
    outputs: dict[str, pd.DataFrame] = {}
    try:
        result = run_feature(ds, feature, execution_id=attempt)
    except AllEntriesFailed:
        result = None
    errors = {
        str(event["key"]): str(event["error"])
        for event in logged_events(ds.base_dir, attempt, "entry_error")
    }
    if result is not None:
        outputs = {
            key: table
            for key, table in result_outputs(ds, result).items()
            if key not in errors
        }
    return outputs, errors


def _refusal(ds: Dataset, views: Views, attempt: str, entry: Entry = REC) -> str:
    """The error of *entry*, which the run refuses."""
    outputs, errors = _align(ds, views, attempt)
    key = make_entry_key(*entry)
    assert key not in outputs
    assert key in errors, errors
    return errors[key]


def _written(
    ds: Dataset, views: Views, attempt: str, entry: Entry = REC
) -> pd.DataFrame:
    """The output of *entry*, which the run writes."""
    outputs, errors = _align(ds, views, attempt)
    key = make_entry_key(*entry)
    assert key not in errors, errors[key]
    return outputs[key]


def _value(views: Views, camera: str) -> str:
    """The output column of the position of *camera*."""
    return f"X__{camera}" if isinstance(views[camera], str) else f"X_mean__{camera}"


def _set_cells(path: Path, where: Mapping[str, str], **cells: str) -> None:
    """Set *cells* in the rows of the index at *path* that *where* names."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    named = pd.Series(True, index=rows.index)
    for column, value in where.items():
        named &= rows[column] == value
    assert named.any()
    for column, value in cells.items():
        rows.loc[named, column] = value
    rows.to_csv(path, index=False)


def _drop_rows(ds: Dataset, variant: str) -> None:
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != variant].to_csv(path, index=False)


# --- Resampled tables and tables of unknown origin ---------------------------------


def _new_variant(ds: Dataset, kind: str, params: Mapping[str, object]) -> str:
    """Run the op *kind* and return the variant that it wrote."""
    before = set(read_tracks_index(ds)["run_id"])
    _ = run_op(ds, kind, dict(params))
    (variant,) = set(read_tracks_index(ds)["run_id"]) - before
    return str(variant)


def _resample(ds: Dataset, source: str) -> str:
    return _new_variant(
        ds, "resample-tracks", {"target_fps": 15.0, "source_tracks_run_id": source}
    )


def _assign_arenas(ds: Dataset, source: str) -> str:
    layout = ArenaLayout.grid(xs=(0, 5000), ys=(0, 100), capacity=None)
    _ = ds.set_arena_layout(layout, group=REC[0], sequence=REC[1])
    return _new_variant(ds, "assign-arenas", {"source_tracks_run_id": source})


@pytest.mark.parametrize("over", OVER)
def test_a_tracker_table_behind_assign_arenas_is_aligned(
    tmp_path: Path, over: Over
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    variants["b"] = _assign_arenas(ds, variants["b"])

    views = _views(ds, variants, over)
    out = _written(ds, views, "RUN")

    assert out[_value(views, "b")].notna().sum() == _FRAMES - _FIRST_ROW


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("arenas", [False, True], ids=["resampled", "then-arenas"])
def test_a_resampled_table_is_refused(tmp_path: Path, over: Over, arenas: bool) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    resampled = _resample(ds, variants["b"])
    variants["b"] = _assign_arenas(ds, resampled) if arenas else resampled

    error = _refusal(ds, _views(ds, variants, over), "RUN")

    assert _RESAMPLED in error
    assert "camera 'b'" in error
    assert repr(resampled) in error


@pytest.mark.parametrize("over", OVER)
def test_a_table_over_one_whose_rows_are_gone_is_of_unknown_origin(
    tmp_path: Path, over: Over
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    identities = _variant("b", "assign-identities")
    _row(
        ds,
        identities,
        "b",
        REC,
        range(_FIRST_ROW, _FRAMES),
        source=variants["b"],
        first_frame=0,
    )
    variants["b"] = _assign_arenas(ds, identities)
    views = _views(ds, variants, over)
    _drop_rows(ds, identities)

    error = _refusal(ds, views, "RUN")

    assert _UNKNOWN in error
    assert repr(identities) in error


def test_a_resampled_table_that_only_a_fit_read_is_no_reason_to_refuse(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    resampled = _resample(ds, variants["b"])
    fit = _speeds(ds, {"b": resampled})["b"]
    views = _means(ds, variants)
    root = feature_run_root(ds, views["b"]["feature"], views["b"]["run_id"])
    path = root / "params.json"
    document = json.loads(path.read_text())
    document["_resolved"].append(
        {"where": "params.model", "feature": fit.feature, "run_id": fit.run_id}
    )
    _ = path.write_text(json.dumps(document))

    out = _written(ds, views, "RUN")

    assert out["X_mean__b"].notna().sum() == _FRAMES - _FIRST_ROW


def test_a_run_whose_record_cannot_be_read_is_of_unknown_origin(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    speeds = _speeds(ds, variants)
    views: dict[str, dict[str, str]] = {}
    tables: dict[str, pd.DataFrame] = {}
    for camera, speed in speeds.items():
        feature = FrameAggregate(
            FrameAggregate.Inputs((speed,)),
            {"columns": ["speed"], "aggs": ["mean"]},
        )
        result = run_feature(ds, feature)
        assert result.run_id is not None
        views[camera] = {"feature": result.feature, "run_id": result.run_id}
        tables[camera] = result_outputs(ds, result)[make_entry_key(*REC)]
    aligner = AlignViews(params=dict(_params(views)))
    aligner.bind_dataset(ds)
    lost = speeds["b"]
    assert lost.run_id is not None
    # A run of the feature refuses the view's cameras as unknown before this.
    # The record goes here after the tables of the views were loaded.
    (feature_run_root(ds, lost.feature, lost.run_id) / "params.json").unlink()

    with pytest.raises(ValueError, match=_UNKNOWN) as refused:
        _ = aligner.apply_views(tables)

    assert repr(str(lost.run_id)) in str(refused.value)
    assert "camera 'b'" in str(refused.value)


# --- Linked datasets ---------------------------------------------------------------


@pytest.mark.parametrize("resampled", [False, True], ids=["tracker", "resampled"])
def test_a_run_of_a_linked_dataset_is_judged_by_the_linked_rows(
    tmp_path: Path, resampled: bool
) -> None:
    source = _empty_dataset(tmp_path / "source")
    variants = {camera: _variant(camera) for camera in _CAMERAS}
    for camera, variant in variants.items():
        _row(source, variant, camera, REC, range(_FIRST_ROW, _FRAMES), first_frame=0)
    if resampled:
        made = _variant("b", "resample-tracks")
        _row(source, made, "b", REC, range(15, 50), source=variants["b"])
        variants["b"] = made
    views = _means(source, variants)
    ds = _dataset(tmp_path / "here", {REC: _FRAMES})
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    if resampled:
        assert _RESAMPLED in _refusal(ds, views, "RUN")
    else:
        out = _written(ds, views, "RUN")
        assert out["X_mean__b"].notna().sum() == _FRAMES - _FIRST_ROW


# --- The first frame ---------------------------------------------------------------

_MEMBERS: Final = (S0, S1, S2)


def _numbered(found: int, clock: int) -> str:
    return f"numbered from frame {found}, and its clock starts at frame {clock}"


class _Recording:
    """Three members, tracked and, over runs, aggregated, and one aligned run."""

    def __init__(self, base: Path, over: Over, first: int = _FRAMES) -> None:
        self.over: Over = over
        self.frames: dict[Entry, int] = {entry: _FRAMES for entry in _MEMBERS}
        self.frames[S0] = first
        self.ds: Dataset = _dataset(base, self.frames)
        self.variants: dict[str, str] = _tracked(self.ds, *_MEMBERS)
        self.views: Views = _views(self.ds, self.variants, over)

    def grow(self) -> None:
        self.frames[S0] = _FRAMES + 20
        _index_videos(self.ds, self.frames)
        assert not self.ds.build_clocks(list(_MEMBERS)).failed

    def track(self, *cameras: str) -> None:
        for entry in _MEMBERS:
            for camera in cameras:
                _ = _track(self.ds, camera, entry)

    def compute(self, *cameras: str) -> None:
        if self.over == "runs":
            chosen = {camera: self.variants[camera] for camera in cameras}
            _ = _means(self.ds, chosen)

    def named(self) -> tuple[Entry, ...]:
        """The entries that the plan of the aligned run names as changed."""
        step: dict[str, JsonValue] = {
            "id": "lined",
            "type": "feature",
            "feature": "align-views",
            "inputs": [],
            "params": _params(self.views),
        }
        planned = plan_pipeline(self.ds, recipe_of(step), refuse=False)
        return planned.step("lined").drift


@pytest.mark.parametrize("over", OVER)
def test_a_grown_recording_refuses_the_members_that_were_not_tracked_again(
    tmp_path: Path, over: Over
) -> None:
    recording = _Recording(tmp_path, over)
    first, errors = _align(recording.ds, recording.views, "FIRST")
    assert not errors
    assert sorted(first) == sorted(make_entry_key(*entry) for entry in _MEMBERS)

    recording.grow()

    assert set(recording.named()) == set(_MEMBERS)
    outputs, errors = _align(recording.ds, recording.views, "GROWN")
    assert sorted(outputs) == [make_entry_key(*S0)]
    for entry, start in ((S1, 100), (S2, 200)):
        error = errors[make_entry_key(*entry)]
        assert "camera 'a'" in error
        assert _numbered(start, start + 20) in error


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize(("again", "stale"), [("a", "b"), ("b", "a")])
def test_the_first_frame_of_each_camera_is_compared(
    tmp_path: Path, over: Over, again: str, stale: str
) -> None:
    recording = _Recording(tmp_path, over)
    _ = _align(recording.ds, recording.views, "FIRST")
    recording.grow()
    recording.track(again)
    recording.compute(again)

    assert set(recording.named()) == set(_MEMBERS)
    outputs, errors = _align(recording.ds, recording.views, "AGAIN")

    assert sorted(outputs) == [make_entry_key(*S0)]
    for entry, start in ((S1, 100), (S2, 200)):
        error = errors[make_entry_key(*entry)]
        assert f"camera {stale!r}" in error
        assert _numbered(start, start + 20) in error


def test_a_run_that_was_not_computed_again_keeps_the_old_first_frame(
    tmp_path: Path,
) -> None:
    recording = _Recording(tmp_path, "runs")
    _ = _align(recording.ds, recording.views, "FIRST")
    recording.grow()
    recording.track("a", "b")
    recording.compute("a")

    error = _refusal(recording.ds, recording.views, "RUN", S1)

    assert "camera 'b'" in error
    assert _numbered(100, 120) in error


@pytest.mark.parametrize("over", OVER)
def test_members_tracked_again_give_the_values_of_a_fresh_dataset(
    tmp_path: Path, over: Over
) -> None:
    recording = _Recording(tmp_path / "old", over)
    _ = _align(recording.ds, recording.views, "FIRST")
    recording.grow()
    recording.track("a", "b")
    recording.compute("a", "b")

    assert set(recording.named()) == set(_MEMBERS)
    outputs, errors = _align(recording.ds, recording.views, "AGAIN")

    assert not errors
    fresh = _Recording(tmp_path / "fresh", over, first=_FRAMES + 20)
    expected, fresh_errors = _align(fresh.ds, fresh.views, "FRESH")
    assert not fresh_errors
    assert sorted(outputs) == sorted(expected)
    for key, table in expected.items():
        pd.testing.assert_frame_equal(outputs[key], table)


def test_assign_arenas_over_an_old_table_fails_as_the_table_does(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {S0: _FRAMES, S1: _FRAMES})
    variants = _tracked(ds, S0, S1)
    layout = ArenaLayout.grid(xs=(0, 5000), ys=(0, 100), capacity=None)
    _ = ds.set_arena_layout(layout, group=_GROUP, sequence="")
    assigned = _new_variant(
        ds, "assign-arenas", {"source_tracks_run_id": variants["b"]}
    )
    _index_videos(ds, {S0: _FRAMES + 20, S1: _FRAMES})
    assert not ds.build_clocks([S0, S1]).failed
    _ = _track(ds, "a", S1)

    error = _refusal(ds, {"a": variants["a"], "b": assigned}, "RUN", S1)

    assert "camera 'b'" in error
    assert _numbered(100, 120) in error


@pytest.mark.parametrize("over", OVER)
def test_a_member_added_in_front_refuses_a_table_numbered_from_0(
    tmp_path: Path, over: Over
) -> None:
    ds = _dataset(tmp_path, {S1: _FRAMES})
    variants = _tracked(ds, S1)
    views = _views(ds, variants, over)
    _ = _written(ds, views, "FIRST", S1)

    _index_videos(ds, {S0: _FRAMES, S1: _FRAMES})
    assert not ds.build_clocks([S0, S1]).failed

    assert _numbered(0, 100) in _refusal(ds, views, "ADDED", S1)
    if over == "runs":
        _ = _track(ds, "a", S1)
        _ = _track(ds, "b", S1)
        assert _numbered(0, 100) in _refusal(ds, views, "TRACKED", S1)


@pytest.mark.parametrize("over", OVER)
def test_a_table_without_a_recorded_first_frame_is_aligned(
    tmp_path: Path, over: Over
) -> None:
    ds = _dataset(tmp_path, {S0: _FRAMES, S1: _FRAMES})
    variants = {camera: _variant(camera, "convert-trex_npz") for camera in _CAMERAS}
    for camera, variant in variants.items():
        _row(ds, variant, camera, S1, range(130, 200))

    out = _written(ds, _views(ds, variants, over), "RUN", S1)

    assert out["frame"].tolist() == list(range(130, 200))


def test_a_run_row_with_an_empty_tracks_cell_is_aligned(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {S0: _FRAMES, S1: _FRAMES})
    views = _means(ds, _tracked(ds, S1))
    for view in views.values():
        _set_cells(
            feature_index_path(ds, view["feature"]),
            {"run_id": view["run_id"]},
            consumed_tracks_composition="",
        )

    out = _written(ds, views, "RUN", S1)

    assert out["frame"].tolist() == list(range(130, 200))


def test_the_first_frame_is_compared_before_the_origin(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    variants["b"] = _variant("b", "assign-arenas")
    # A chained row without consumed roots is of unknown origin.
    add_tracks_table(
        ds,
        variants["b"],
        track_table(*REC, n_rows=50, start_frame=50),
        std_format="trex_v2",
        consumed_source_roots=(),
        first_frame=40,
        camera="b",
    )

    error = _refusal(ds, variants, "RUN")

    assert _numbered(40, 0) in error


def _joined(ds: Dataset, variant: str, speed: Result) -> dict[str, str]:
    """A run of ``frame-aggregate`` over the table of *variant* and a speed run."""
    feature = FrameAggregate(
        FrameAggregate.Inputs(("tracks", speed)),
        {"columns": ["X", "speed"], "aggs": ["mean"]},
    )
    result = run_feature(ds, feature, tracks_run_id=variant, overwrite=True)
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def _member_added_in_front(ds: Dataset) -> None:
    """Add a member of 20 frames before ``s1``, and build the clocks again."""
    _index_videos(ds, {S0: 20, S1: _FRAMES})
    assert not ds.build_clocks([S0, S1]).failed


def test_a_run_that_joins_an_input_numbered_from_0_is_refused(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, {S1: _FRAMES})
    variants = _tracked(ds, S1)
    speeds = _speeds(ds, variants)
    _member_added_in_front(ds)
    _ = _tracked(ds, S1)

    views = {
        camera: _joined(ds, variant, speeds[camera])
        for camera, variant in variants.items()
    }

    assert _numbered(0, 20) in _refusal(ds, views, "STALE", S1)
    again = _speeds(ds, variants)
    views = {
        camera: _joined(ds, variant, again[camera])
        for camera, variant in variants.items()
    }
    out = _written(ds, views, "COMPUTED", S1)
    # The tracker's frame 0 is frame 20 of the clock.
    assert out["X_mean__b"].tolist() == (out["frame"] - 20 + _MOVED["b"]).tolist()


def _joined_beside_a_converted_table(
    base: Path, *, numbered_from: int
) -> tuple[Dataset, Views, Entry]:
    """``b`` joins a converted table and the speeds of a tracker's table.

    The member ``s1`` starts at frame 20. The tracker's table is numbered from
    there, and the converted one, which records no first frame, from
    *numbered_from*.
    """
    ds = _dataset(base, {S1: _FRAMES})
    _member_added_in_front(ds)
    variants = _tracked(ds, S1)
    speed = _speeds(ds, {"b": variants["b"]})["b"]
    converted = _variant("b", "convert-trex_npz")
    first = numbered_from + _FIRST_ROW
    _row(
        ds,
        converted,
        "b",
        S1,
        range(first, numbered_from + _FRAMES),
        moved=_MOVED["b"] + 20 - numbered_from,
    )
    views: Views = {
        **_means(ds, {"a": variants["a"]}),
        "b": _joined(ds, converted, speed),
    }
    return ds, views, S1


def test_a_joined_input_without_a_recorded_first_frame_is_aligned(
    tmp_path: Path,
) -> None:
    ds, views, entry = _joined_beside_a_converted_table(tmp_path, numbered_from=20)

    out = _written(ds, views, "RUN", entry)

    paired = out[out["X_mean__b"].notna()]
    assert len(paired) > 0
    assert paired["X_mean__b"].tolist() == (paired["frame"] + _MOVED["b"]).tolist()


def test_a_joined_run_without_a_term_is_refused_beside_an_unrecorded_table(
    tmp_path: Path,
) -> None:
    """No part has a term, so one row that records a first frame speaks for all."""
    ds = _dataset(tmp_path, {S1: _FRAMES})
    variants = _tracked(ds, S1)
    speed = _speeds(ds, {"b": variants["b"]})["b"]
    converted = _variant("b", "convert-trex_npz")
    _row(ds, converted, "b", S1, range(_FIRST_ROW, _FRAMES))
    joined = _joined(ds, converted, speed)
    _member_added_in_front(ds)
    _ = _track(ds, "a", S1)
    views = {**_means(ds, {"a": variants["a"]}), "b": joined}

    error = _refusal(ds, views, "RUN", S1)

    assert "camera 'b'" in error
    assert _numbered(0, 20) in error


# --- A table of another file than the clock's --------------------------------------


def _transcoded(
    base: Path, frames: int = _FRAMES, *, cameras: Sequence[str] = _CAMERAS
) -> Dataset:
    """A dataset of one entry whose camera ``b`` is read from a derivative."""
    ds = _dataset(base, {REC: _FRAMES}, cameras=cameras)
    make_variable_rate(ds, "b")
    _transcode(ds, frames)
    return ds


def _transcode(ds: Dataset, frames: int, *, fps: float = _FPS) -> None:
    """Write the analysis derivative of camera ``b`` and build the clocks."""
    clip = view_clip("b", frames=_FRAMES, fps=_FPS)
    _ = transcode_view(ds, clip, frames=frames, fps=fps)
    assert not ds.build_clocks([REC]).failed


def _file_of(held: int, clock: int) -> str:
    return f"made from a file of {held} frames, and its clock counts {clock}"


@pytest.mark.parametrize("over", OVER)
def test_a_table_of_an_earlier_derivative_is_refused(
    tmp_path: Path, over: Over
) -> None:
    ds = _transcoded(tmp_path / "old")
    variants = _tracked(ds, REC)
    views = _views(ds, variants, over)
    _ = _written(ds, views, "FIRST")

    _transcode(ds, _FRAMES + 20)

    error = _refusal(ds, views, "TRANSCODED")
    assert "camera 'b'" in error
    assert _file_of(100, 120) in error

    _ = _track(ds, "b", REC)
    if over == "runs":
        _ = _means(ds, variants)
    out = _written(ds, views, "TRACKED")

    fresh = _transcoded(tmp_path / "fresh", _FRAMES + 20)
    expected = _written(fresh, _views(fresh, _tracked(fresh, REC), over), "FRESH")
    pd.testing.assert_frame_equal(out, expected)


# --- Lost frames -------------------------------------------------------------------


def _read(read: int, media: int) -> str:
    return f"read {read} of the {media} frames of its media"


@pytest.mark.parametrize("over", OVER)
@pytest.mark.parametrize("behind", [False, True], ids=["tool", "behind-identities"])
def test_a_table_whose_tool_lost_frames_is_refused(
    tmp_path: Path, over: Over, behind: bool
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    _ = _track(ds, "b", REC, short=10)
    if behind:
        identities = _variant("b", "assign-identities")
        _row(
            ds,
            identities,
            "b",
            REC,
            range(_FIRST_ROW, _FRAMES),
            source=variants["b"],
            first_frame=0,
            media_frames=_FRAMES,
            frames_read=_FRAMES - 10,
        )
        variants["b"] = identities

    error = _refusal(ds, _views(ds, variants, over), "RUN")

    assert "camera 'b'" in error
    assert _read(90, 100) in error
    assert _LOST in error


@pytest.mark.parametrize(
    "cells",
    [
        {"frames_read": str(_FRAMES - 1), "known_tail_loss": "1"},
        {"frames_read": ""},
        {"media_frames": ""},
    ],
    ids=["tail-shortfall", "blank-frames-read", "blank-media-frames"],
)
def test_a_tail_shortfall_and_blank_counts_are_accepted(
    tmp_path: Path, cells: dict[str, str]
) -> None:
    ds = _dataset(tmp_path, {REC: _FRAMES})
    variants = _tracked(ds, REC)
    _set_cells(tracks_index_path(ds), {"run_id": variants["b"]}, **cells)

    out = _written(ds, variants, "RUN")

    assert out["X__b"].notna().sum() == _FRAMES - _FIRST_ROW


# --- What is not detected ----------------------------------------------------------

# Each case returns the dataset, the views and the entry that the run writes. The
# position of camera ``b`` at frame ``n`` of its clock is ``n + _MOVED["b"]``, and
# the table that the case leaves behind holds no such value.

type _Case = Callable[[Path], tuple[Dataset, Views, Entry]]

_STALE: Final = _MOVED["b"] + 0.5
"""What a table of other frames than the clock's adds to a frame number in ``X``."""


def _no_recorded_first_frame(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {S0: _FRAMES, S1: _FRAMES})
    variants = {camera: _variant(camera, "convert-trex_npz") for camera in _CAMERAS}
    _row(ds, variants["a"], "a", S1, range(100, 180))
    # Numbered from 20 frames further on than the member starts.
    _row(ds, variants["b"], "b", S1, range(120, 200), moved=_MOVED["b"] - 20)
    return ds, dict(variants), S1


def _stale_derivative(base: Path) -> tuple[Dataset, dict[str, str]]:
    """A transcoded ``b`` tracked, whose table is then on other frames."""
    ds = _transcoded(base)
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, moved=_STALE)
    return ds, variants


def _derivative_of_another_rate(base: Path) -> tuple[Dataset, Views, Entry]:
    ds, variants = _stale_derivative(base)
    _transcode(ds, _FRAMES, fps=25.0)
    return ds, dict(variants), REC


def _original_changed_beside_the_derivative(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds, variants = _stale_derivative(base)
    path = ds.get_root("media_raw") / "index.csv"
    _set_cells(path, {"camera": "a"}, video_uuid="replaced")
    _transcode(ds, _FRAMES + 20)
    return ds, dict(variants), REC


def _run_before_the_tracker_ran_again(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, moved=_STALE)
    views = _means(ds, variants)
    _ = _track(ds, "b", REC)
    return ds, views, REC


def _arenas_before_the_tracker_ran_again(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    source = _track(ds, "b", REC, moved=_STALE)
    variants["b"] = _assign_arenas(ds, source)
    _ = _track(ds, "b", REC)
    return ds, dict(variants), REC


def _converted_on_the_original(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _transcoded(base, _FRAMES + 20)
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _variant("b", "convert-trex_npz")
    _row(ds, variants["b"], "b", REC, range(_FIRST_ROW, _FRAMES), moved=_STALE)
    return ds, dict(variants), REC


def _replaced_original(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, moved=_STALE)
    path = ds.get_root("media_raw") / "index.csv"
    _set_cells(
        path, {"camera": "b"}, video_uuid="replaced", frame_count=str(_FRAMES + 20)
    )
    assert not ds.build_clocks([REC]).failed
    return ds, dict(variants), REC


def _windowed_before_a_transcode(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _transcoded(base)
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, windowed=True, moved=_STALE)
    _transcode(ds, _FRAMES + 20)
    return ds, dict(variants), REC


def _lost_frames_that_no_count_records(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = {"a": _track(ds, "a", REC, producer="sleap")}
    variants["b"] = _track(ds, "b", REC, producer="sleap", moved=_STALE)
    return ds, dict(variants), REC


def _read_more_frames(base: Path) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, short=-10, moved=_STALE)
    return ds, dict(variants), REC


def _chained_over_a_gone_tool_row(
    base: Path, *, lost: bool
) -> tuple[Dataset, Views, Entry]:
    ds = _transcoded(base)
    variants = _tracked(ds, REC, cameras=("a",))
    source = _track(ds, "b", REC, short=10 if lost else None, moved=_STALE)
    identities = _variant("b", "assign-identities")
    _row(
        ds,
        identities,
        "b",
        REC,
        range(_FIRST_ROW, _FRAMES),
        source=source,
        first_frame=0,
        media_frames=_FRAMES,
        frames_read=_FRAMES - 10 if lost else _FRAMES,
        moved=_STALE,
    )
    _drop_rows(ds, source)
    variants["b"] = identities
    if not lost:
        _transcode(ds, _FRAMES + 20)
    return ds, dict(variants), REC


def _earlier_derivative_without_the_tool_row(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    return _chained_over_a_gone_tool_row(base, lost=False)


def _lost_frames_without_the_tool_row(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    return _chained_over_a_gone_tool_row(base, lost=True)


def _camera_added_beside_the_derivative(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds, variants = _stale_derivative(base)
    add_videos(ds, view_clip("c", frames=_FRAMES, fps=_FPS))
    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": dict.fromkeys("abc", 0.0)},
    )
    _transcode(ds, _FRAMES + 20)
    return ds, dict(variants), REC


def _linked_listing_other_cameras(base: Path) -> tuple[Dataset, Views, Entry]:
    source = _transcoded(base / "source", cameras=("b",))
    ds = _transcoded(base / "here", _FRAMES + 20)
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(source, "b", REC, moved=_STALE)
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))
    return ds, dict(variants), REC


def _no_recorded_media_composition(base: Path) -> tuple[Dataset, Views, Entry]:
    ds, variants = _stale_derivative(base)
    _set_cells(
        tracks_index_path(ds),
        {"run_id": variants["b"]},
        consumed_media_composition="",
    )
    _transcode(ds, _FRAMES + 20)
    return ds, dict(variants), REC


def _identities_before_the_tracker_ran_again(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    source = _track(ds, "b", REC, short=10, moved=_STALE)
    variants["b"] = _variant("b", "assign-identities")
    _row(
        ds,
        variants["b"],
        "b",
        REC,
        range(_FIRST_ROW, _FRAMES - 10),
        source=source,
        first_frame=0,
        media_frames=_FRAMES,
        frames_read=_FRAMES - 10,
        moved=_STALE,
    )
    _ = _track(ds, "b", REC)
    return ds, dict(variants), REC


def _run_without_its_tracks_row(ds: Dataset, variants: Mapping[str, str]) -> Views:
    """A run over each variant, after which the row of ``b`` is removed.

    The record of each variant names its camera, which the run is then known by.
    """
    for camera, variant in variants.items():
        record_variant_camera(ds, variant, camera)
    views = _means(ds, variants)
    _drop_rows(ds, variants["b"])
    return views


def _moved_clock_without_the_tracks_row(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {S1: _FRAMES})
    variants = _tracked(ds, S1, cameras=("a",))
    variants["b"] = _track(ds, "b", S1, moved=_STALE)
    views = _run_without_its_tracks_row(ds, variants)
    _member_added_in_front(ds)
    _ = _track(ds, "a", S1)
    _ = _means(ds, {"a": variants["a"]})
    return ds, views, S1


def _earlier_derivative_without_the_tracks_row(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds, variants = _stale_derivative(base)
    views = _run_without_its_tracks_row(ds, variants)
    _transcode(ds, _FRAMES + 20)
    return ds, views, REC


def _lost_frames_without_the_tracks_row(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    ds = _dataset(base, {REC: _FRAMES})
    variants = _tracked(ds, REC, cameras=("a",))
    variants["b"] = _track(ds, "b", REC, short=10, moved=_STALE)
    return ds, _run_without_its_tracks_row(ds, variants), REC


def _joined_from_0_beside_an_unrecorded_table(
    base: Path,
) -> tuple[Dataset, Views, Entry]:
    return _joined_beside_a_converted_table(base, numbered_from=0)


@pytest.mark.parametrize(
    "case",
    [
        _no_recorded_first_frame,
        _derivative_of_another_rate,
        _original_changed_beside_the_derivative,
        _run_before_the_tracker_ran_again,
        _arenas_before_the_tracker_ran_again,
        _converted_on_the_original,
        _replaced_original,
        _windowed_before_a_transcode,
        _lost_frames_that_no_count_records,
        _read_more_frames,
        _earlier_derivative_without_the_tool_row,
        _lost_frames_without_the_tool_row,
        _camera_added_beside_the_derivative,
        _linked_listing_other_cameras,
        _no_recorded_media_composition,
        _identities_before_the_tracker_ran_again,
        _moved_clock_without_the_tracks_row,
        _earlier_derivative_without_the_tracks_row,
        _lost_frames_without_the_tracks_row,
        _joined_from_0_beside_an_unrecorded_table,
    ],
)
def test_what_no_row_shows_is_written_with_values_of_another_time(
    tmp_path: Path, case: _Case
) -> None:
    ds, views, entry = case(tmp_path)

    out = _written(ds, views, "RUN", entry)

    paired = out[out["paired__b"] & out[_value(views, "b")].notna()]
    assert len(paired) > 0
    assert not (paired[_value(views, "b")] == paired["frame"] + _MOVED["b"]).any()


# --- Healthy tables ----------------------------------------------------------------


def _assert_tracked_and_aligned(
    ds: Dataset,
    entry: Entry,
    cameras: Sequence[str],
    over: Over,
    *,
    media_frames: int,
    rows_from: int,
) -> None:
    variants = {
        camera: _track(ds, camera, entry, rows_from=rows_from) for camera in cameras
    }
    rows = read_tracks_index(ds)
    of_entry = rows[rows["sequence"] == entry[1]]
    assert of_entry["media_frames"].astype(int).tolist() == [media_frames] * 2
    views = _views(ds, variants, over)
    feature = AlignViews(params={**_params(views), "reference_camera": cameras[0]})

    result = run_feature(ds, feature, execution_id="HEALTHY")

    assert not result.failed_entries, logged_events(
        ds.base_dir, "HEALTHY", "entry_error"
    )
    out = result_outputs(ds, result)[make_entry_key(*entry)]
    assert out[f"paired__{cameras[1]}"].any()


@pytest.mark.parametrize("over", OVER)
def test_a_store_is_accepted(tmp_path: Path, over: Over) -> None:
    register_ops()
    ds = _empty_dataset(tmp_path / "ds")
    for serial in ("A", "B"):
        _ = write_clocked_store(stores_dir(tmp_path), serial, frame_times(10))
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.scan_media()
    assert not ds.build_clocks([REC]).failed

    _assert_tracked_and_aligned(ds, REC, ("A", "B"), over, media_frames=10, rows_from=3)


def _divided_cameras(tmp_path: Path) -> tuple[Dataset, Entry]:
    """Two cameras of a divided recording, and its second division.

    A scan refuses to divide a synchronized set, so each camera's store is
    divided alone and the rows are then edited to name one recording.
    """
    register_ops()
    ds = _empty_dataset(tmp_path / "ds")
    names = {"A": "left", "B": "right"}
    stores = {
        camera: write_clocked_store(
            stores_dir(tmp_path), "", frame_times(20), recording=name
        )
        for camera, name in names.items()
    }
    declare_source(ds, stores_dir(tmp_path))
    _ = ds.scan_media()
    divisions = {
        camera: write_division_rows(ds, store, 10, name=names[camera])
        for camera, store in stores.items()
    }
    for camera, name in names.items():
        for row in divisions[camera]:
            _set_cells(
                ds.get_root("media_raw") / "index.csv",
                {"group": name, "sequence": row["sequence"]},
                group="long",
                camera=camera,
            )
    ds.set_continuous_groups(["long"])
    second = ("long", divisions["A"][1]["sequence"])
    assert not ds.build_clocks([second]).failed
    return ds, second


@pytest.mark.parametrize("over", OVER)
def test_a_division_is_accepted(tmp_path: Path, over: Over) -> None:
    ds, second = _divided_cameras(tmp_path)

    _assert_tracked_and_aligned(
        ds, second, ("A", "B"), over, media_frames=10, rows_from=3
    )


@pytest.mark.parametrize("over", OVER)
def test_a_continuous_member_is_accepted(tmp_path: Path, over: Over) -> None:
    ds = _dataset(tmp_path, {S0: _FRAMES, S1: _FRAMES})

    _assert_tracked_and_aligned(
        ds, S1, _CAMERAS, over, media_frames=_FRAMES, rows_from=_FIRST_ROW
    )


@pytest.mark.parametrize("over", OVER)
def test_a_transcoded_video_is_accepted(tmp_path: Path, over: Over) -> None:
    ds = _transcoded(tmp_path, _FRAMES + 20)
    variants = _tracked(ds, REC)
    rows = read_tracks_index(ds)
    assert rows[rows["run_id"] == variants["b"]]["media_frames"].astype(
        int
    ).tolist() == [_FRAMES + 20]

    out = _written(ds, _views(ds, variants, over), "RUN")

    assert out["paired__b"].any()
