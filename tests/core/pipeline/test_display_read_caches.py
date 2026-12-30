"""A process cache of index reads serves a read only in the mode that filled it.

A display read returns a file that matches no listed record at once, and a read inside
a pin returns the shipped frame. A cache keyed by the stamp of the file would hand
either answer to a later read of the same file in another mode: a plan would then be
made over a frame no record vouches for, or a worker would read a generation other
than its parent's. Each cache here therefore keys on how the context reads the file.
"""

from __future__ import annotations

import errno
import shutil
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.manifest import DatasetLink
from mosaic.core.media.store_division import MediaRowKey
from mosaic.core.pipeline import label_series_index
from mosaic.core.pipeline.arena_index import arena_index_path, cached_arena_lookup
from mosaic.core.pipeline.clock_index import (
    ClockMissing,
    cached_clock_rows,
    clock_index_path,
    clocks_compositions,
    read_entry_clocks,
)
from mosaic.core.pipeline.generations import GenerationBuild, IndexGenerationStale
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    hold_pending,
    overlaid_index,
)
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.inventory import InventoryCache
from mosaic.core.pipeline.inventory import cache as cache_module
from mosaic.core.pipeline.label_series import TAGS_SERIES
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.tag_reads import cached_tag_table
from mosaic.core.pipeline.tracks_index import (
    tracks_index_path,
    tracks_rows,
    unpinned_candidates,
)
from mosaic.core.pipeline.verified_view import display_reads, process_view
from mosaic.core.pipeline.rows_file import index_frame_from_bytes
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    INDEX_NAME,
    MediaClip,
    SteppedClock,
    add_feature_run,
    add_recorded_variant,
    add_track_sequences,
    camera_clips,
    commit_over,
    declare_source,
    index_text,
    key_append,
    make_dataset,
    observed,
    rate_views,
    transcode_view,
    record_numbers,
    refused_reads,
    replace_file,
    scanned_pair,
    tag_table,
    track_index,
    view_clip,
    views_dir,
    write_media_index,
    write_tags,
)

LIMIT: Final = 30.0
SHORT_LIMIT: Final = "0.3"
"""The limit a verified read refuses after, set once the display read is done."""
A: Entry = ("", "seq_a")
B: Entry = ("", "seq_b")
C: Entry = ("", "seq_c")


@pytest.fixture(autouse=True)
def a_limit_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    add_track_sequences(dataset, "seq_a", "seq_b")
    return dataset


def _layout(width: int) -> ArenaLayout:
    return ArenaLayout(
        width=width,
        height=100,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=width, y1=100)),),
    )


def _unmatch(base_dir: Path, index: Path) -> None:
    """Track *index*, then replace it with bytes that no record names."""
    track_index(base_dir, index)
    replace_file(index, index.read_bytes() + b"\n")


def _shorten_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, SHORT_LIMIT)


def test_an_overlay_merged_over_a_display_read_is_not_a_verified_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")
    index = tmp_path / INDEX_NAME
    replace_file(index, index_text("a"))
    track_index(tmp_path, index)
    replace_file(index, index_text("a", "outside"))
    hold_pending(tmp_path, [key_append(INDEX_NAME, "z")])
    with display_reads():
        shown = overlaid_index(index)
    assert shown is not None
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = overlaid_index(index)


def test_an_arena_lookup_read_for_display_is_not_a_verified_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    _unmatch(ds.base_dir, arena_index_path(ds))
    with display_reads():
        assert cached_arena_lookup(ds).rows
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = cached_arena_lookup(ds)


def test_an_arena_lookup_inside_a_pin_reads_the_shipped_frame(ds: Dataset) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    index = arena_index_path(ds)
    track_index(ds.base_dir, index)
    _ = process_view().verify(index, generation=record_numbers(ds.base_dir, index)[-1])
    shipment = process_view().ship()
    _ = ds.set_arena_layout(_layout(300), group="", sequence="seq_b")
    assert cached_arena_lookup(ds).row(ds, B) is not None

    with shipment.pinned():
        pinned = cached_arena_lookup(ds)

    assert pinned.row(ds, A) is not None
    assert pinned.row(ds, B) is None


def test_a_tag_table_read_for_display_is_not_a_verified_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_tags(ds, tag_table({A: {"site": "x"}}, {"site": "text"}))
    _unmatch(ds.base_dir, series_index_path(ds, TAGS_SERIES))
    with display_reads():
        assert cached_tag_table(ds, None) is not None
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = cached_tag_table(ds, None)


def _media(ds: Dataset) -> Path:
    write_media_index(ds, [MediaClip(sequence="seq_a", filename="a.mp4")])
    return ds.get_root(ds.resolve_media_root()) / "index.csv"


def test_media_rows_read_for_display_are_not_a_verified_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unmatch(ds.base_dir, _media(ds))
    key = MediaRowKey.of(str(ds.base_dir / "absent.mp4"), None)
    with display_reads():
        _ = ds.media_rows_of([key])
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = ds.media_rows_of([key])


def test_a_media_rate_read_for_display_is_not_a_verified_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unmatch(ds.base_dir, _media(ds))
    with display_reads():
        _ = ds.measured_entry_fps(*A)
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = ds.measured_entry_fps(*A)


def test_an_inventory_held_from_display_reads_is_read_again_for_a_verified_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unmatch(ds.base_dir, tracks_index_path(ds))
    held = InventoryCache(ds)
    with display_reads():
        assert held.get().records
    _shorten_the_limit(monkeypatch)

    with pytest.raises(IndexGenerationStale):
        _ = held.revalidate()


def test_a_display_read_keeps_using_its_own_cache_entry(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    _unmatch(ds.base_dir, arena_index_path(ds))
    with display_reads():
        first = cached_arena_lookup(ds)
    _shorten_the_limit(monkeypatch)
    with pytest.raises(IndexGenerationStale):
        _ = cached_arena_lookup(ds)

    with display_reads():
        again = cached_arena_lookup(ds)

    assert again.rows == first.rows


@pytest.mark.parametrize("tracked", [True, False])
def test_an_arena_lookup_from_a_refused_open_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, tracked: bool
) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    index = arena_index_path(ds)
    if tracked:
        track_index(ds.base_dir, index)

    with display_reads():
        with refused_reads(monkeypatch, index):
            assert not cached_arena_lookup(ds).rows
        again = cached_arena_lookup(ds)

    assert again.refusal is None
    assert again.row(ds, A) is not None


def test_an_arena_lookup_from_a_refused_media_index_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = _media(ds)
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    track_index(ds.base_dir, media)

    with display_reads():
        with refused_reads(monkeypatch, media):
            assert A not in cached_arena_lookup(ds).cameras
        again = cached_arena_lookup(ds)

    assert A in again.cameras


@pytest.mark.parametrize("display", [True, False])
def test_an_arena_lookup_of_the_held_frame_behind_a_refused_open_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, display: bool
) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    index = arena_index_path(ds)
    track_index(ds.base_dir, index)
    assert cached_arena_lookup(ds).row(ds, A) is not None
    _ = ds.set_arena_layout(_layout(300), group="", sequence="seq_b")

    with display_reads() if display else nullcontext():
        with refused_reads(monkeypatch, index):
            assert cached_arena_lookup(ds).row(ds, B) is None
        again = cached_arena_lookup(ds)

    assert again.row(ds, B) is not None


@pytest.mark.parametrize("tracked", [True, False])
def test_a_tag_table_from_a_refused_open_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, tracked: bool
) -> None:
    _ = write_tags(ds, tag_table({A: {"site": "x"}}, {"site": "text"}))
    index = series_index_path(ds, TAGS_SERIES)
    if tracked:
        track_index(ds.base_dir, index)

    with display_reads():
        with refused_reads(monkeypatch, index):
            assert cached_tag_table(ds, None) is None
        again = cached_tag_table(ds, None)

    assert again is not None


def test_a_tag_table_whose_payload_was_refused_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_tags(ds, tag_table({A: {"site": "x"}}, {"site": "text"}))

    def refuse(path: Path) -> str:
        raise OSError(errno.EINVAL, "Invalid argument", str(path))

    with monkeypatch.context() as patched:
        patched.setattr(label_series_index, "file_digest", refuse)
        assert cached_tag_table(ds, None) is None

    assert cached_tag_table(ds, None) is not None


def test_an_arena_lookup_from_a_good_read_is_cached(ds: Dataset) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    track_index(ds.base_dir, arena_index_path(ds))

    with display_reads():
        first = cached_arena_lookup(ds)
        again = cached_arena_lookup(ds)

    assert again is first


def test_an_overlay_merged_over_a_refused_open_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")
    index = tmp_path / INDEX_NAME
    replace_file(index, index_text("a"))
    track_index(tmp_path, index)
    hold_pending(tmp_path, [key_append(INDEX_NAME, "z")])

    with display_reads():
        with refused_reads(monkeypatch, index):
            shown = overlaid_index(index)
        again = overlaid_index(index)

    assert shown is not None
    assert shown["key"].tolist() == ["z"]
    assert again is not None
    assert again["key"].tolist() == ["a", "z"]


def test_an_inventory_built_over_a_refused_open_is_read_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tracks_index_path(ds)
    track_index(ds.base_dir, index)
    held = InventoryCache(ds)

    with display_reads():
        with refused_reads(monkeypatch, index):
            assert not held.get().of_kind("tracks-variant")
        report = held.revalidate()
        again = held.get()
        settled = held.revalidate()

    assert report.changed == (index,)
    assert again.records == _fresh_records(ds)
    assert again.of_kind("tracks-variant")
    assert not settled.stale


def _fresh_records(ds: Dataset) -> tuple[object, ...]:
    with display_reads():
        return InventoryCache(ds).get().records


STORAGE: Final = "store"
FIRST_RUN: Final = "0.1-1111111111"
SECOND_RUN: Final = "0.1-2222222222"


def _feature_runs(held: InventoryCache) -> list[str]:
    return [record.run_id for record in held.get().of_kind("feature")]


@pytest.mark.parametrize("tracked", [True, False])
def test_a_partial_reread_over_a_refused_open_is_made_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, tracked: bool
) -> None:
    _ = add_feature_run(ds, STORAGE, FIRST_RUN, entries=[A])
    index = feature_index_path(ds, STORAGE)
    if tracked:
        track_index(ds.base_dir, index)
    held = InventoryCache(ds)

    with display_reads():
        assert _feature_runs(held) == [FIRST_RUN]
        _ = add_feature_run(ds, STORAGE, SECOND_RUN, entries=[A])
        with refused_reads(monkeypatch, index):
            assert held.revalidate().changed == (index,)
            assert SECOND_RUN not in _feature_runs(held)
        report = held.revalidate()
        settled = held.revalidate()

    assert report.changed == (index,)
    assert _feature_runs(held) == [FIRST_RUN, SECOND_RUN]
    assert not settled.stale


def test_a_partial_reread_over_a_refused_tracks_index_rereads_every_kind(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracks = tracks_index_path(ds)
    track_index(ds.base_dir, tracks)
    _ = add_feature_run(ds, STORAGE, FIRST_RUN, entries=[A])
    held = InventoryCache(ds)

    with display_reads():
        _ = held.get()
        _ = add_feature_run(ds, STORAGE, SECOND_RUN, entries=[A])
        with refused_reads(monkeypatch, tracks):
            _ = held.revalidate()
        report = held.revalidate()

    assert report.changed == (tracks,)
    assert held.get().records == _fresh_records(ds)


def test_an_inventory_that_could_not_open_a_params_file_is_read_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = add_feature_run(ds, STORAGE, FIRST_RUN, entries=[A])
    held = InventoryCache(ds)

    with display_reads():
        with refused_reads(monkeypatch, run_root / "params.json"):
            _ = held.get()
        report = held.revalidate()

    assert report.changed == (feature_index_path(ds, STORAGE),)
    assert held.get().records == _fresh_records(ds)


def test_a_refused_index_whose_folder_then_goes_leaves_the_inventory(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = add_feature_run(ds, STORAGE, FIRST_RUN, entries=[A])
    index = feature_index_path(ds, STORAGE)
    track_index(ds.base_dir, index)
    held = InventoryCache(ds)

    with display_reads():
        assert _feature_runs(held) == [FIRST_RUN]
        _ = add_feature_run(ds, STORAGE, SECOND_RUN, entries=[A])
        with refused_reads(monkeypatch, index):
            _ = held.revalidate()
        shutil.rmtree(index.parent)
        report = held.revalidate()

    assert report.changed == (index,)
    assert _feature_runs(held) == []


def test_a_params_file_refused_past_the_limit_is_read_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = feature_index_path(ds, STORAGE)
    run_root = add_feature_run(ds, STORAGE, FIRST_RUN, entries=[A])
    params = run_root / "params.json"
    name = params.relative_to(ds.base_dir).as_posix()
    _ = commit_over(
        OS_VIEW,
        ds.base_dir,
        index,
        lambda base: GenerationBuild(
            base.copy(), None, sidecars={name: params.read_bytes()}
        ),
        SteppedClock(),
    )
    held = InventoryCache(ds)
    _shorten_the_limit(monkeypatch)

    with refused_reads(monkeypatch, params):
        _ = held.get()
    report = held.revalidate()

    assert report.changed == (index,)
    assert held.get().records == InventoryCache(ds).get().records
    assert not held.revalidate().stale


def test_an_inventory_over_a_refused_index_it_does_not_stamp_is_read_again(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    unstamped = ds.base_dir / "elsewhere" / "index.csv"
    replace_file(unstamped, index_text("a"))
    track_index(ds.base_dir, unstamped)

    def read_unstamped(*_args: object, **_kwargs: object) -> None:
        _ = process_view().read(unstamped)

    held = InventoryCache(ds)
    with display_reads():
        with monkeypatch.context() as patched, refused_reads(monkeypatch, unstamped):
            patched.setattr(
                cache_module,
                "inventory",
                observed(cache_module.inventory, read_unstamped),
            )
            _ = held.get()
        report = held.revalidate()
        settled = held.revalidate()

    assert tracks_index_path(ds) in report.changed
    assert not settled.stale


def _held_media_index(ds: Dataset) -> Path:
    """A tracked media index that this process verified, replaced by a newer one."""
    write_media_index(ds, [MediaClip(sequence="seq_a", filename="a.mp4", fps=30.0)])
    index = ds.get_root(ds.resolve_media_root()) / "index.csv"
    track_index(ds.base_dir, index)
    assert ds.measured_entry_fps(*A) == 30.0
    older = index.read_bytes()
    write_media_index(ds, [MediaClip(sequence="seq_a", filename="a.mp4", fps=15.0)])
    newer = index.read_bytes()
    replace_file(index, older)
    _ = commit_over(
        OS_VIEW,
        ds.base_dir,
        index,
        lambda _base: GenerationBuild(index_frame_from_bytes(newer), None),
        SteppedClock(),
    )
    return index


@pytest.mark.parametrize("display", [True, False])
def test_a_media_rate_of_the_held_frame_behind_a_refused_open_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, display: bool
) -> None:
    index = _held_media_index(ds)

    with display_reads() if display else nullcontext():
        with refused_reads(monkeypatch, index):
            assert ds.measured_entry_fps(*A) == 30.0
        assert ds.measured_entry_fps(*A) == 15.0


@pytest.mark.parametrize("display", [True, False])
def test_media_rows_of_the_held_frame_behind_a_refused_open_are_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, display: bool
) -> None:
    index = _held_media_index(ds)
    key = MediaRowKey.of(str((index.parent / "a.mp4").resolve()), None)

    def rate() -> float:
        return float(str(ds.media_rows_of([key])[key]["fps"]))

    with display_reads() if display else nullcontext():
        with refused_reads(monkeypatch, index):
            assert rate() == 30.0
        assert rate() == 15.0


def test_the_cameras_of_a_refused_media_index_are_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = add_recorded_variant(
        ds, "trex", C, std_format="mosaic_v1", carries_tracklets=False
    )
    # Written last, so that this process holds no frame of it.
    write_media_index(ds, camera_clips((*C, ("left", "right"))))
    media = ds.get_root(ds.resolve_media_root()) / "index.csv"
    track_index(ds.base_dir, media)

    def tracks_of_unknown_camera_left_out() -> bool:
        rows = unpinned_candidates(ds, tracks_rows(ds), warn=False)
        return "seq_c" not in set(rows["sequence"])

    with display_reads():
        with refused_reads(monkeypatch, media):
            assert not tracks_of_unknown_camera_left_out()
        assert tracks_of_unknown_camera_left_out()


REC: Entry = ("", "rec")


def _built_pair(tmp_path: Path) -> Dataset:
    ds = scanned_pair(tmp_path)
    assert clock_index_path(ds).is_file()
    return ds


def test_a_clock_digest_and_row_from_a_refused_open_are_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _built_pair(tmp_path)
    index = clock_index_path(ds)
    track_index(ds.base_dir, index)

    with display_reads():
        with refused_reads(monkeypatch, index):
            assert not clocks_compositions(ds, [REC])
            with pytest.raises(ClockMissing) as refused:
                _ = read_entry_clocks(ds, [REC])
            message = str(refused.value)
            assert "refused to open" in message
            assert "clocks build" not in message
        assert clocks_compositions(ds, [REC])
        assert read_entry_clocks(ds, [REC])
    # The index is good, so nothing says to move it.
    assert "is not a clocks index" not in capsys.readouterr().err


@pytest.mark.parametrize("refused_index", ["media_raw", "media"])
def test_a_refused_open_of_a_media_index_is_the_reason_of_a_missing_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused_index: str
) -> None:
    clips = [view_clip(camera, codec="mjpeg") for camera in "ab"]
    ds = rate_views(tmp_path, *clips, offsets={"a": 0.0, "b": 0.0})
    for clip in clips:
        _ = transcode_view(ds, clip)
    _ = ds.build_clocks()
    index = ds.get_root(refused_index) / "index.csv"
    track_index(ds.base_dir, index)

    with display_reads():
        with refused_reads(monkeypatch, index):
            with pytest.raises(ClockMissing) as refused:
                _ = read_entry_clocks(ds, [REC])
        assert read_entry_clocks(ds, [REC])

    message = str(refused.value)
    assert f"refused to open the index {index}" in message
    assert "mosaic scan" not in message and "clocks build" not in message


@pytest.mark.parametrize("display", [True, False])
def test_a_clock_digest_of_the_held_frame_behind_a_refused_open_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, display: bool
) -> None:
    ds = rate_views(
        tmp_path, view_clip("a"), view_clip("b"), offsets={"a": 0.0, "b": 0.25}
    )
    _ = ds.build_clocks()
    index = clock_index_path(ds)
    track_index(ds.base_dir, index)
    first = clocks_compositions(ds, [REC])
    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": 0.5}},
    )
    _ = ds.build_clocks()

    with display_reads() if display else nullcontext():
        with refused_reads(monkeypatch, index):
            assert clocks_compositions(ds, [REC]) == first
        assert clocks_compositions(ds, [REC]) != first


def test_the_media_of_a_refused_open_is_not_cached_for_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built_pair(tmp_path)
    media = ds.get_root(ds.resolve_media_root()) / "index.csv"
    track_index(ds.base_dir, media)

    with display_reads():
        with refused_reads(monkeypatch, media):
            with pytest.raises(ClockMissing, match="refused to open the index"):
                _ = read_entry_clocks(ds, [REC])
        assert read_entry_clocks(ds, [REC])


def test_a_link_read_behind_a_refused_open_is_not_cached_for_the_clocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_dataset(tmp_path / "library", name="library")
    add_track_sequences(source, "rec")
    reader = make_dataset(tmp_path / "reader", name="reader")
    _ = reader.add_link(
        DatasetLink(id="library", path=str(source.base_dir), provides=("tracks",))
    )
    index = tracks_index_path(source)
    track_index(source.base_dir, index)

    with display_reads():
        with refused_reads(monkeypatch, index):
            assert cached_clock_rows(reader).link_of(REC) == ""
        assert cached_clock_rows(reader).link_of(REC) == "library"
