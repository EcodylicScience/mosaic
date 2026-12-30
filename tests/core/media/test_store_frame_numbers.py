"""A store's frame numbers are the camera's own, read from the chunk indexes.

The tests of a directory store run without ffmpeg.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import shutil
import zipfile
from pathlib import Path
from typing import IO, NoReturn

import numpy as np
import numpy.typing as npt
import pytest
import yaml
from mosaic_media import MediaProbeError

from mosaic.core.media import imgstore_native
from mosaic.core.media.imgstore_native import NativeStore
from mosaic.core.media.store_division import StoreWindow
from tests.helpers import MakeStore, fail_read, video_store_maker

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
    # Bit 5 declares patched data, which zipfile refuses.
    _ = index.write_bytes(_set_flag(index.read_bytes(), b"frame_number.npy", 0x20))
    _assert_opens_without_numbers(path, times)


@pytest.mark.parametrize("nth", [1, 2])
def test_a_failed_read_of_the_numbers_is_raised(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch, nth: int
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    fail_read(monkeypatch, path / "000001" / "index.npz", nth)
    with pytest.raises(OSError, match="Stale file handle"):
        _ = NativeStore(path)


def _set_flag(content: bytes, member: bytes, flag: int) -> bytes:
    """*content* with a *flag* in the entry of *member* in the zip directory."""
    changed = bytearray(content)
    entry = changed.rindex(member) - 46
    assert changed[entry : entry + 4] == b"PK\x01\x02"
    changed[entry + 8] |= flag
    return bytes(changed)


def _misplaced(content: bytes) -> bytes:
    """*content* whose zip directory is recorded 1000 bytes after its place."""
    changed = bytearray(content)
    end = changed.rindex(b"PK\x05\x06")
    place = int.from_bytes(changed[end + 16 : end + 20], "little") + 1000
    changed[end + 16 : end + 20] = place.to_bytes(4, "little")
    return bytes(changed)


def test_an_encrypted_number_member_gives_none(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    with NativeStore(path) as store:
        times = store.frame_times
    index = path / "000001" / "index.npz"
    _ = index.write_bytes(_set_flag(index.read_bytes(), b"frame_number.npy", 0x1))
    _assert_opens_without_numbers(path, times)


def _damaged_times(index: Path) -> bytes:
    """The bytes of *index* with one changed frame time, which its checksum shows."""
    with np.load(index) as data:
        stored = data["frame_time"].tobytes()
    content = index.read_bytes()
    assert content.count(stored) == 1
    return content.replace(stored, stored[:-1] + b"\x01")


@pytest.mark.parametrize(
    "damage", ["cut", "empty", "text", "times", "encrypted", "misplaced"]
)
def test_a_damaged_archive_is_refused_with_the_file_named(
    make_imgstore: MakeStore, damage: str
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    index = path / "000001" / "index.npz"
    content = index.read_bytes()
    damaged = {
        "cut": content[: len(content) // 2],
        "empty": b"",
        "text": b"not an archive",
        "times": _damaged_times(index),
        "encrypted": _set_flag(content, b"frame_time.npy", 0x1),
        "misplaced": _misplaced(content),
    }
    _ = index.write_bytes(damaged[damage])
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(path)
    assert str(index) in str(refusal.value)
    assert not isinstance(refusal.value.__cause__, OSError)


def test_an_error_of_the_parser_is_damage(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)

    def invalid(*_args: object, **_kwargs: object) -> NoReturn:
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(np, "load", invalid)
    with pytest.raises(MediaProbeError, match="index.npz") as refusal:
        _ = NativeStore(path)
    assert refusal.value.__cause__ is None


@pytest.mark.parametrize("member", ["frame_number.npy", "frame_time.npy"])
def test_a_lack_of_memory_is_not_damage(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch, member: str
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    open_member = zipfile.ZipFile.open

    def scarce(archive: zipfile.ZipFile, name: str) -> IO[bytes]:
        if name == member:
            raise MemoryError
        return open_member(archive, name)

    monkeypatch.setattr(zipfile.ZipFile, "open", scarce)
    with pytest.raises(MemoryError):
        _ = NativeStore(path)


@pytest.mark.filterwarnings("ignore:missing index")
def test_a_chunk_that_left_with_its_index_is_a_failed_read(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    opened = Path.open

    def leaving(
        self: Path, mode: str = "r", buffering: int = -1
    ) -> IO[str] | IO[bytes]:
        if self.parent == path / "000001":
            shutil.rmtree(self.parent, ignore_errors=True)
        return opened(self, mode, buffering)

    monkeypatch.setattr(Path, "open", leaving)
    with pytest.raises(FileNotFoundError, match="000001"):
        _ = NativeStore(path)


def test_a_present_chunk_without_an_index_is_skipped(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    (path / "000001" / "index.npz").unlink()
    with pytest.warns(UserWarning, match="missing index"):
        store = NativeStore(path)
    assert store.frame_count == 5
    assert [chunk.frame_count for chunk in store.chunk_table()] == [5, None]


def test_a_present_chunk_of_a_short_name_is_skipped(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    (path / "7").mkdir()
    with pytest.warns(UserWarning, match="missing index for imgstore chunk 7"):
        store = NativeStore(path)
    assert store.frame_count == 8


def test_links_and_other_entries_beside_the_chunks(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    chunk = path / "000001"
    _ = chunk.rename(path.parent / "elsewhere")
    chunk.symlink_to(path.parent / "elsewhere")
    (path / "000002").symlink_to(path / "gone")
    (path / "000003").symlink_to(path / "000003")
    (path / "000004").symlink_to(path / "metadata.yaml" / "inside")
    _ = (path / "000005").write_bytes(b"")
    (path / "notes").mkdir()
    with NativeStore(path) as store:
        assert store.frame_count == 8
        assert [record.chunk_id for record in store.chunk_table()] == [0, 1]


@dataclasses.dataclass(frozen=True)
class _OfflineEntry:
    """A listed entry whose kind cannot be asked."""

    name: str
    path: str

    def __fspath__(self) -> str:
        return self.path

    def is_dir(self) -> bool:
        raise OSError(errno.EIO, "Input/output error")

    def is_file(self) -> bool:
        raise OSError(errno.EIO, "Input/output error")


def test_a_chunk_whose_kind_cannot_be_asked_is_a_failed_read(
    make_imgstore: MakeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)

    def listed(folder: Path | str) -> contextlib.nullcontext[list[_OfflineEntry]]:
        names = sorted(os.listdir(folder))
        entries = [_OfflineEntry(name, os.path.join(folder, name)) for name in names]
        return contextlib.nullcontext(entries)

    monkeypatch.setattr(os, "scandir", listed)
    with pytest.raises(OSError, match="Input/output error"):
        _ = NativeStore(path)


def test_an_array_in_place_of_an_archive_is_refused(make_imgstore: MakeStore) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    index = path / "000001" / "index.npz"
    with index.open("wb") as f:
        np.save(f, np.arange(3.0))
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(path)
    assert str(index) in str(refusal.value)


@pytest.mark.parametrize(
    "content",
    ["frame_time: [0.0, 0.1", "frame_time: [a, b]", "frame_time: {a: 1}"],
    ids=["cut", "text", "mapping"],
)
def test_a_damaged_yaml_index_is_refused_with_the_file_named(
    make_imgstore: MakeStore, content: str
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    (path / "000001" / "index.npz").unlink()
    index = path / "000001" / "index.yaml"
    _ = index.write_text(content)
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(path)
    assert str(index) in str(refusal.value)


def test_a_store_that_is_not_there_names_the_failed_read(tmp_path: Path) -> None:
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(tmp_path / "gone")
    assert isinstance(refusal.value.__cause__, FileNotFoundError)
    (tmp_path / "store").mkdir()
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(tmp_path / "store")
    assert isinstance(refusal.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize("shape", [["a", "b", 3], [48, None, 3]])
def test_a_shape_that_is_no_numbers_is_refused(
    make_imgstore: MakeStore, shape: list[object]
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    metadata = path / "metadata.yaml"
    document = yaml.safe_load(metadata.read_text())
    document["__store"]["imgshape"] = shape
    _ = metadata.write_text(yaml.safe_dump(document))
    with pytest.raises(MediaProbeError) as refusal:
        _ = NativeStore(path)
    assert str(metadata) in str(refusal.value)


@pytest.mark.parametrize(
    ("recorded", "mode"), [({}, ""), ({"synchronization": "ptp"}, "ptp")]
)
def test_a_store_returns_its_synchronization(
    make_imgstore: MakeStore, recorded: dict[str, object], mode: str
) -> None:
    path, _ = make_imgstore(nframes=8, chunksize=5)
    metadata = path / "metadata.yaml"
    document = yaml.safe_load(metadata.read_text())
    _ = document.pop("synchronization", None)
    _ = metadata.write_text(yaml.safe_dump({**document, **recorded}))
    with NativeStore(path) as store:
        assert store.synchronization == mode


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
