"""A process cache of index reads serves a read only in the mode that filled it.

A display read returns a file that matches no listed record at once, and a read inside
a pin returns the shipped frame. A cache keyed by the stamp of the file would hand
either answer to a later read of the same file in another mode: a plan would then be
made over a frame no record vouches for, or a worker would read a generation other
than its parent's. Each cache here therefore keys on how the context reads the file.
"""

from __future__ import annotations

import errno
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.media.store_division import MediaRowKey
from mosaic.core.pipeline import label_series_index
from mosaic.core.pipeline.arena_index import arena_index_path, cached_arena_lookup
from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    hold_pending,
    overlaid_index,
)
from mosaic.core.pipeline.inventory import InventoryCache
from mosaic.core.pipeline.label_series import TAGS_SERIES
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.tag_reads import cached_tag_table
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.verified_view import display_reads, process_view
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    INDEX_NAME,
    MediaClip,
    add_track_sequences,
    index_text,
    key_append,
    make_dataset,
    record_numbers,
    replace_file,
    tag_table,
    track_index,
    write_media_index,
    write_tags,
)

LIMIT: Final = 30.0
SHORT_LIMIT: Final = "0.3"
"""The limit a verified read refuses after, set once the display read is done."""
A: Entry = ("", "seq_a")
B: Entry = ("", "seq_b")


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


@contextmanager
def _refused(monkeypatch: pytest.MonkeyPatch, index: Path) -> Generator[None]:
    """Refuse every open of *index* in the block, as a caching CIFS client does."""
    real_read_bytes = Path.read_bytes
    refusals: list[Path] = []

    def read_bytes(path: Path) -> bytes:
        if path == index:
            refusals.append(path)
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return real_read_bytes(path)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_bytes", read_bytes)
        yield
    assert refusals


@pytest.mark.parametrize("tracked", [True, False])
def test_an_arena_lookup_from_a_refused_open_is_not_cached(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, tracked: bool
) -> None:
    _ = ds.set_arena_layout(_layout(200), group="", sequence="seq_a")
    index = arena_index_path(ds)
    if tracked:
        track_index(ds.base_dir, index)

    with display_reads():
        with _refused(monkeypatch, index):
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
        with _refused(monkeypatch, media):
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
        with _refused(monkeypatch, index):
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
        with _refused(monkeypatch, index):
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
        with _refused(monkeypatch, index):
            shown = overlaid_index(index)
        again = overlaid_index(index)

    assert shown is not None
    assert shown["key"].tolist() == ["z"]
    assert again is not None
    assert again["key"].tolist() == ["a", "z"]
