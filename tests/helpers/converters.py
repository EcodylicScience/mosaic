"""Track converters of small JSON files, for tests of a read that converts.

Each raw file is what :func:`write_read_file` writes. Every call of ``convert`` and
of ``enumerate_sequences`` appends a line to a file beside the one it reads, so the
calls of a process pool are counted as those of one process are
(:func:`conversion_count`).

:func:`registered_read_converters` registers them in this process.
:func:`install_read_converters` also declares them as entry points, which a spawned
worker loads, and :func:`read_x` opens a reference there.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, override

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.converted_table import ConvertedOnRead
from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    TimedTrackConvertParams,
    TrackConverter,
    TrackConvertParams,
    register_track_converter,
)
from tests.helpers.datasets import make_dataset

COMPANION_SUFFIX: Final = ".scale"
"""What the companion of a :class:`CompanionReadConverter` file adds to its name."""


def write_read_file(
    path: Path,
    *,
    value: float = 1.0,
    frames: int = 3,
    group: str = "",
    sequences: Sequence[str] = (),
    start: int = 0,
    columns: Mapping[str, float | str] | None = None,
) -> Path:
    """Write a raw file of the converters here and return its path.

    Args:
        path: The file to write. Its parent is created.
        value: What the converted ``X`` starts from.
        frames: The rows of the converted table.
        group: The group that the file records, which an enumerable format lists.
        sequences: The sequences that the file records, the file's stem when empty.
        start: The first frame of the converted table.
        columns: Further columns of the converted table, each of one value.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "value": value,
        "frames": frames,
        "group": group,
        "sequences": list(sequences) or [path.stem],
        "start": start,
        "columns": dict(columns or {}),
    }
    _ = path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def companion_of(path: Path) -> Path:
    """The companion that a :class:`CompanionReadConverter` reads beside *path*."""
    return path.with_name(path.name + COMPANION_SUFFIX)


def _counter(path: Path, kind: str) -> Path:
    return path.with_name(f"{path.name}.{kind}")


def _count_call(path: Path, kind: str) -> int:
    """Record one call for *path* and return how many there are now."""
    counter = _counter(path, kind)
    with counter.open("a", encoding="utf-8") as handle:
        _ = handle.write(f"{os.getpid()}\n")
    return len(counter.read_text(encoding="utf-8").splitlines())


def conversion_count(path: Path) -> int:
    """How many times a converter here has converted the file at *path*."""
    return len(conversion_processes(path))


def listing_count(path: Path) -> int:
    """How many times a converter here has listed the file at *path*."""
    counter = _counter(path, "listings")
    if not counter.exists():
        return 0
    return len(counter.read_text(encoding="utf-8").splitlines())


def conversion_processes(path: Path) -> list[int]:
    """The process of each conversion of the file at *path*, in their order."""
    counter = _counter(path, "calls")
    if not counter.exists():
        return []
    return [int(line) for line in counter.read_text(encoding="utf-8").splitlines()]


@dataclass(frozen=True, slots=True)
class _RawFile:
    value: float
    frames: int
    group: str
    sequences: list[str]
    start: int
    columns: dict[str, float | str]


def _read(path: Path) -> _RawFile:
    payload: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    value, frames = payload["value"], payload["frames"]
    group, sequences = payload["group"], payload["sequences"]
    start, columns = payload["start"], payload["columns"]
    assert isinstance(value, float)
    assert isinstance(frames, int)
    assert isinstance(group, str)
    assert is_object_list(sequences)
    assert isinstance(start, int)
    assert is_str_mapping(columns)
    return _RawFile(
        value,
        frames,
        group,
        [str(sequence) for sequence in sequences],
        start,
        {
            name: cell if isinstance(cell, str) else float(str(cell))
            for name, cell in columns.items()
        },
    )


def _table(raw: _RawFile, value: float, hints: EntryHints) -> pd.DataFrame:
    """The table of *raw* with ``X`` and ``Y`` starting from *value*."""
    frames = range(raw.frames)
    table = pd.DataFrame(
        {
            "frame": [raw.start + frame for frame in frames],
            "time": [(raw.start + frame) / 10 for frame in frames],
            "id": [0] * raw.frames,
            "group": [hints.group] * raw.frames,
            "sequence": [hints.sequence] * raw.frames,
            "X": [value + frame for frame in frames],
            "Y": [value - frame for frame in frames],
        }
    )
    return table.assign(**raw.columns)


class CompanionReadConverter(TrackConverter[TrackConvertParams]):
    """Scales ``X`` by the number in the companion beside the file, if there is one."""

    src_format: ClassVar[str] = "read__companion"
    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        companion = companion_of(path)
        return (companion,) if companion.exists() else ()

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        value = raw.value
        companion = companion_of(path)
        if companion.exists():
            value *= float(companion.read_text(encoding="utf-8"))
        return _table(raw, value, hints)


class SideFileParams(TrackConvertParams):
    """The params of :class:`SideFileConverter`."""

    side: str = ""


class SideFileConverter(TrackConverter[SideFileParams]):
    """Adds to ``X`` the number in a file that a param names."""

    src_format: ClassVar[str] = "read__side_file"
    output_schema: ClassVar[str] = "mosaic_v1"
    Params: ClassVar[type[TrackConvertParams]] = SideFileParams

    @override
    def convert(
        self, path: Path, params: SideFileParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        value = raw.value
        if params.side:
            value += float(Path(params.side).read_text(encoding="utf-8"))
        return _table(raw, value, hints)


class ObjectColumnsConverter(TrackConverter[TrackConvertParams]):
    """Returns object columns and an unordered index, which parquet does not keep."""

    src_format: ClassVar[str] = "read__objects"
    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        table = _table(raw, raw.value, hints)
        table["X"] = table["X"].astype(object)
        table["note"] = pd.Series(
            [None if frame % 2 else "seen" for frame in range(raw.frames)], dtype=object
        )
        table.index = pd.Index(range(raw.frames, 0, -1))
        return table


class UnsteadyConverter(TrackConverter[TrackConvertParams]):
    """Gives other values at each call."""

    src_format: ClassVar[str] = "read__unsteady"
    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        calls = _count_call(path, "calls")
        raw = _read(path)
        return _table(raw, raw.value + calls, hints)


class PrintingConverter(TrackConverter[TrackConvertParams]):
    """Prints as it converts."""

    src_format: ClassVar[str] = "read__printing"
    output_schema: ClassVar[str] = "mosaic_v1"

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        print(f"reading {path.name}")
        return _table(raw, raw.value, hints)


class ListedConverter(TrackConverter[TrackConvertParams]):
    """An enumerable format whose file records the group of its sequences."""

    src_format: ClassVar[str] = "read__listed"
    output_schema: ClassVar[str] = "mosaic_v1"
    enumerable: ClassVar[bool] = True

    @override
    def enumerate_sequences(self, path: Path) -> list[tuple[str, str]]:
        _ = _count_call(path, "listings")
        raw = _read(path)
        return [(raw.group, sequence) for sequence in raw.sequences]

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        return _table(raw, raw.value, hints)


class GroupValuedConverter(ListedConverter):
    """A :class:`ListedConverter` whose values depend on the group it is hinted."""

    src_format: ClassVar[str] = "read__group_valued"

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        table = super().convert(path, params, hints)
        table["X"] = table["X"] + len(hints.group)
        return table


class UnlistableConverter(ListedConverter):
    """A :class:`ListedConverter` whose listing raises."""

    src_format: ClassVar[str] = "read__unlistable"

    @override
    def enumerate_sequences(self, path: Path) -> list[tuple[str, str]]:
        msg = f"{path.name} records no list of sequences"
        raise ValueError(msg)


class TimedReadConverter(TrackConverter[TimedTrackConvertParams]):
    """Times the rows with the rate of its params."""

    src_format: ClassVar[str] = "read__timed"
    output_schema: ClassVar[str] = "mosaic_v1"
    Params: ClassVar[type[TrackConvertParams]] = TimedTrackConvertParams

    @override
    def convert(
        self, path: Path, params: TimedTrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        _ = _count_call(path, "calls")
        raw = _read(path)
        table = _table(raw, raw.value, hints)
        rate = params.fps or params.fallback_fps or 10.0
        table["time"] = [frame / rate for frame in range(raw.frames)]
        return table


_PLAIN_CONVERTERS: Final[tuple[type[TrackConverter[TrackConvertParams]], ...]] = (
    CompanionReadConverter,
    ObjectColumnsConverter,
    UnsteadyConverter,
    PrintingConverter,
    ListedConverter,
    GroupValuedConverter,
    UnlistableConverter,
)


@contextmanager
def registered_read_converters() -> Generator[None]:
    """Register every converter here for the block."""
    for converter in _PLAIN_CONVERTERS:
        _ = register_track_converter(converter)
    _ = register_track_converter(SideFileConverter)
    _ = register_track_converter(TimedReadConverter)
    try:
        yield
    finally:
        for converter in (*_PLAIN_CONVERTERS, SideFileConverter, TimedReadConverter):
            _ = TRACK_CONVERTERS.pop(converter.src_format, None)


def install_read_converters(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    """Declare every converter here as an installed entry point.

    The distribution is written into *directory*, which is put on ``sys.path``. A
    process that is spawned afterwards inherits the path and loads the converters
    as it loads those of any installed package.
    """
    names = [
        (converter.src_format, converter.__name__)
        for converter in (*_PLAIN_CONVERTERS, SideFileConverter, TimedReadConverter)
    ]
    dist_info = directory / "read_converters-1.0.dist-info"
    dist_info.mkdir(parents=True)
    _ = (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: read-converters\nVersion: 1.0\n",
        encoding="utf-8",
    )
    lines = [f"{src_format} = {__name__}:{name}" for src_format, name in names]
    _ = (dist_info / "entry_points.txt").write_text(
        "\n".join(["[mosaic.track_converters]", *lines]) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "path", [str(directory), *sys.path])
    importlib.invalidate_caches()


def scanned_read_dataset(
    root: Path,
    files: Mapping[str, Mapping[str, object]] | Sequence[str],
    *,
    src_format: str = "read__companion",
    group: str = "g",
    frames: int = 12,
    columns: Mapping[str, float | str] | None = None,
) -> Dataset:
    """A dataset with one scanned raw file per sequence of *files*, unconverted.

    Takes the arguments of :func:`converted_read_dataset`.
    """
    ds = make_dataset(root.resolve())
    for position, sequence in enumerate(files):
        _ = write_read_file(
            read_raw_file(ds, sequence),
            value=float(position + 1),
            frames=frames,
            start=position * frames,
            columns=columns,
        )
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=src_format,
        group_from_path=lambda _path: group,
    )
    return ds


def converted_read_dataset(
    root: Path,
    files: Mapping[str, Mapping[str, object]] | Sequence[str],
    *,
    src_format: str = "read__companion",
    group: str = "g",
    frames: int = 12,
    columns: Mapping[str, float | str] | None = None,
) -> Dataset:
    """A dataset with one raw file and one converted table per sequence of *files*.

    Each sequence starts where the one before ends, so the sequences of a
    continuous group share one frame axis. The raw file of a sequence is
    :func:`read_raw_file`. A converter here has to be registered.

    Args:
        root: The dataset's directory.
        files: The sequences, in the order of their frames.
        src_format: The converter of the raw files.
        group: The group of every sequence.
        frames: The frames of each sequence.
        columns: Further columns of every table, each of one value.
    """
    ds = scanned_read_dataset(
        root,
        files,
        src_format=src_format,
        group=group,
        frames=frames,
        columns=columns,
    )
    outcome = ds.convert_all_tracks()
    assert outcome.ok, outcome.failures
    return ds


def read_raw_file(ds: Dataset, sequence: str) -> Path:
    """The raw file of *sequence* in a dataset of :func:`converted_read_dataset`."""
    return ds.base_dir / "raw" / f"{sequence}.rt"


def read_x(reference: ConvertedOnRead) -> list[float]:
    """The ``X`` column of the table that *reference* opens, for a worker to run."""
    with reference.opened() as path:
        table = pd.read_parquet(path, columns=["X"])
    return [float(value) for value in table["X"]]
