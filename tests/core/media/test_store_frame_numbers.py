"""A store's frame numbers are the camera's own, read from the chunk indexes.

The tests of a directory store run without ffmpeg.
"""

from __future__ import annotations

import errno
import zipfile
from pathlib import Path
from typing import IO, NoReturn

import numpy as np
import numpy.typing as npt
import pytest
import yaml

from mosaic.core.media import imgstore_native
from mosaic.core.media.imgstore_native import NativeStore
from mosaic.core.media.store_division import StoreWindow
from tests.helpers import MakeStore, video_store_maker

FPS = 4.0
NUMBERS = (5, 6, 7, 8, 9, 12, 13, 14, 15, 16)
"""The camera's numbers of two chunks of 5 frames, with 10 and 11 dropped."""


def _video_store(parent: Path) -> Path:
    make = video_store_maker((5, 5), fps=FPS, frame_numbers=NUMBERS)
    store, _ = make(parent=parent)
    return store


def _renumber_directory_index(index: Path) -> list[int]:
    """Add 100 to each number of *index*, so a number differs from a position."""
    with np.load(index) as data:
        numbers = data["frame_number"] + 100
        times = data["frame_time"]
    np.savez(index, frame_number=numbers, frame_time=times)
    return [int(number) for number in numbers]


@pytest.mark.media
def test_two_chunks_join_their_numbers(tmp_path: Path) -> None:
    with NativeStore(_video_store(tmp_path)) as store:
        numbers = store.frame_numbers
        assert numbers is not None
        assert numbers.dtype == np.int64
        assert numbers.tolist() == list(NUMBERS)
        assert not numbers.flags.writeable
        np.testing.assert_array_equal(store.frame_times, np.arange(10) / FPS)


def test_a_directory_store_returns_its_numbers(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    expected = [
        number
        for chunk in ("000000", "000001")
        for number in _renumber_directory_index(path / chunk / "index.npz")
    ]
    with NativeStore(path) as store:
        numbers = store.frame_numbers
    assert numbers is not None
    assert numbers.tolist() == expected == list(range(100, 108))


@pytest.mark.media
def test_a_yaml_index_returns_its_numbers(tmp_path: Path) -> None:
    path = _video_store(tmp_path)
    for index in sorted(path.glob("*.npz")):
        with np.load(index) as data:
            document = {key: data[key].tolist() for key in data.files}
        _ = index.with_suffix(".yaml").write_text(yaml.safe_dump(document))
        index.unlink()
    with NativeStore(path) as store:
        numbers = store.frame_numbers
    assert numbers is not None
    assert numbers.tolist() == list(NUMBERS)


@pytest.mark.media
def test_a_store_without_numbers_gives_none(tmp_path: Path) -> None:
    make = video_store_maker((5, 5), fps=FPS, frame_numbers=None)
    path, _ = make(parent=tmp_path)
    with NativeStore(path) as store:
        assert store.frame_numbers is None
        assert store.frame_count == 10


def _rewrite_second_index(store: Path, numbers: object, extension: str) -> None:
    """Write chunk 1's index with *numbers*, or none for ``None``, and its own times."""
    npz = store / "000001" / "index.npz"
    with np.load(npz) as data:
        times = data["frame_time"]
    if extension == ".yaml":
        document = {"frame_time": times.tolist(), "frame_number": numbers}
        _ = npz.with_suffix(".yaml").write_text(yaml.safe_dump(document))
        npz.unlink()
    elif numbers is None:
        np.savez(npz, frame_time=times)
    else:
        np.savez(npz, frame_number=np.asarray(numbers), frame_time=times)


_NOT_NUMBERS: tuple[tuple[str, str, object], ...] = (
    ("absent", ".npz", None),
    ("short", ".npz", [5, 6]),
    ("nan", ".npz", [np.nan, 6.0, 7.0]),
    ("infinite", ".npz", [5.0, 6.0, np.inf]),
    ("fraction", ".npz", [5.2, 6.9, 7.1]),
    ("object", ".npz", np.array([5, 6, 7], dtype=object)),
    ("boolean", ".npz", [False, True, True]),
    ("text", ".npz", ["a", "b", "c"]),
    ("column", ".npz", [[5], [6], [7]]),
    ("float-past-int64", ".npz", [5.0, 6.0, 1e19]),
    ("unsigned-past-int64", ".npz", np.array([5, 6, 2**63], dtype=np.uint64)),
    ("yaml-null", ".yaml", [5, None, 7]),
    ("yaml-nan", ".yaml", [5.0, float("nan"), 7.0]),
    ("yaml-ragged", ".yaml", [[5], [6, 7], 8]),
    ("yaml-past-int64", ".yaml", [5, 6, 2**70]),
)


def _assert_opens_without_numbers(store: Path, times: npt.NDArray[np.float64]) -> None:
    with NativeStore(store) as opened:
        assert opened.frame_numbers is None
        assert opened.frame_count == len(times)
        np.testing.assert_array_equal(opened.frame_times, times)


@pytest.mark.parametrize(
    ("extension", "numbers"),
    [case[1:] for case in _NOT_NUMBERS],
    ids=[case[0] for case in _NOT_NUMBERS],
)
def test_one_chunk_without_a_number_for_each_frame_gives_none(
    make_imgstore: MakeStore, extension: str, numbers: object
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    with NativeStore(path) as store:
        times = store.frame_times
    _rewrite_second_index(path, numbers, extension)
    _assert_opens_without_numbers(path, times)


def test_a_damaged_number_array_gives_none(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    with NativeStore(path) as store:
        times = store.frame_times
    _rewrite_second_index(path, [5, 6, 7], ".npz")
    index = path / "000001" / "index.npz"
    content = index.read_bytes()
    stored = np.array([5, 6, 7]).tobytes()
    assert content.count(stored) == 1
    _ = index.write_bytes(content.replace(stored, np.array([5, 6, 9]).tobytes()))
    _assert_opens_without_numbers(path, times)


def test_an_unsupported_number_member_gives_none(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    with NativeStore(path) as store:
        times = store.frame_times
    index = path / "000001" / "index.npz"
    content = bytearray(index.read_bytes())
    # The member's entry in the zip directory: its name starts at byte 46, and
    # its flags at byte 8. Bit 5 declares patched data, which zipfile refuses.
    entry = content.rindex(b"frame_number.npy") - 46
    assert content[entry : entry + 4] == b"PK\x01\x02"
    content[entry + 8] |= 0x20
    _ = index.write_bytes(bytes(content))
    _assert_opens_without_numbers(path, times)


def test_a_failed_read_of_the_numbers_is_raised(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    open_member = zipfile.ZipFile.open

    def stale(archive: zipfile.ZipFile, name: str) -> IO[bytes]:
        if name == "frame_number.npy":
            raise OSError(errno.ESTALE, "Stale file handle")
        return open_member(archive, name)

    monkeypatch.setattr(zipfile.ZipFile, "open", stale)
    with pytest.raises(OSError, match="Stale file handle"):
        _ = NativeStore(path)


@pytest.mark.parametrize("extension", [".npz", ".yaml"])
def test_whole_floats_are_numbers(make_imgstore: MakeStore, extension: str) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    _rewrite_second_index(path, [105.0, 106.0, 107.0], extension)
    with NativeStore(path) as store:
        numbers = store.frame_numbers
    assert numbers is not None
    assert numbers.dtype == np.int64
    assert numbers.tolist() == [0, 1, 2, 3, 4, 105, 106, 107]


@pytest.mark.media
def test_a_window_returns_its_numbers(tmp_path: Path) -> None:
    make = video_store_maker((5, 5, 5), frame_numbers=range(20, 35))
    path, _ = make(parent=tmp_path)
    with NativeStore(path, StoreWindow(1, 2)) as store:
        numbers = store.frame_numbers
    assert numbers is not None
    assert numbers.tolist() == list(range(25, 35))


@pytest.mark.media
def test_the_numbers_are_read_without_a_video_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _video_store(tmp_path)

    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("a video chunk was opened")

    monkeypatch.setattr(imgstore_native, "VideoReader", refuse)
    with NativeStore(path) as store:
        numbers = store.frame_numbers
    assert numbers is not None
    assert numbers.tolist() == list(NUMBERS)
