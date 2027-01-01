"""The raw files of a dataset's declared sources, as their own scans find them.

:func:`walk_source` walks a source with the walk that its scan makes and measures and
digests no file. :func:`links_below` finds the links that lead to what it walked,
:func:`store_files` lists an image store, and :class:`Companions` lists the files
beside a raw file that a conversion or a clock reads.
"""

from __future__ import annotations

import errno
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mosaic.core.dataset import Dataset, companion_rule_of, walk_media_source
from mosaic.core.manifest import (
    AnyScanSource,
    LabelsScanSource,
    MediaScanSource,
    RawScanSource,
    SourceKind,
)
from mosaic.core.media.imgstore_io import STORE_MD_FILENAME
from mosaic.core.pipeline.clock_build import FRAMETIMES_NAME
from mosaic.core.pipeline.tracks_raw_index import CompanionRule, walked_paths
from mosaic.core.project_file.raw_links import RawLink

__all__ = [
    "Companions",
    "DeclaredSource",
    "RealPaths",
    "SourceWalk",
    "links_below",
    "printable",
    "store_files",
    "walk_source",
]


class RealPaths:
    """Real paths, with each folder resolved once.

    A dataset on a network drive holds many files below few folders, and resolving
    each file by itself asks the file system about every folder above it again.
    """

    def __init__(self) -> None:
        self._known: dict[Path, Path] = {}

    def __call__(self, path: Path) -> Path:
        found = self._known.get(path)
        if found is None:
            parent, name = path.parent, path.name
            if parent == path or name in ("", ".."):
                found = Path(os.path.realpath(path))
            else:
                found = self(parent) / name
                if os.path.islink(found):
                    found = Path(os.path.realpath(found))
            self._known[path] = found
        return found


@dataclass(frozen=True, slots=True)
class DeclaredSource:
    """A declared source and where its folder is.

    Attributes:
        source: The source.
        folder: Its folder as the dataset spells it, absolute, after the path map.
        parts: The names that lead from the dataset to the folder, or ``None`` for
            a folder outside it.
    """

    source: AnyScanSource
    folder: Path
    parts: tuple[str, ...] | None

    @property
    def kind(self) -> SourceKind:
        return self.source.kind

    @property
    def series(self) -> bool:
        source = self.source
        return isinstance(source, LabelsScanSource) and source.series is not None

    @property
    def src_format(self) -> str:
        source = self.source
        if isinstance(source, RawScanSource) and not self.series:
            return source.src_format
        return ""


@dataclass
class SourceWalk:
    """What the scan of one source takes.

    Attributes:
        declared: The source.
        location: The location of its folder.
        files: The paths of the files it walks, also those that the walk drops as
            repeats. For a label series these are the payloads.
        stores: The paths of the image stores it walks.
        unreadable: The files and folders that cannot be read, with the error.
        listed: Each file below the folder of an outside source that is not a list
            of files, whether the scan takes it or not. A link to a file is one.
        linked: Each link to a folder below such a folder, which is not entered.
    """

    declared: DeclaredSource
    location: Path
    files: list[Path] = field(default_factory=list[Path])
    stores: list[Path] = field(default_factory=list[Path])
    unreadable: list[tuple[Path, OSError]] = field(
        default_factory=list[tuple[Path, OSError]]
    )
    listed: list[Path] = field(default_factory=list[Path])
    linked: list[Path] = field(default_factory=list[Path])

    def located(self, path: Path) -> Path:
        """The location of a *path* that the walk gives."""
        return self.location / path.relative_to(self.declared.folder)


def _list_folder(walk: SourceWalk) -> None:
    """List what lies below the folder of *walk*, following no link.

    The folders that cannot be listed are recorded too, which a glob skips.
    """

    def record(error: OSError) -> None:
        walk.unreadable.append((Path(error.filename), error))

    for folder, folders, names in os.walk(walk.declared.folder, onerror=record):
        walk.listed.extend(Path(folder, name) for name in names)
        for name in folders:
            path = Path(folder, name)
            if path.is_symlink():
                walk.linked.append(path)


def printable(name: str) -> str:
    """*name* with what UTF-8 cannot hold written as an escape."""
    return name.encode("utf-8", "backslashreplace").decode("utf-8")


def _check_store_records(walk: SourceWalk) -> None:
    """Record each ``metadata.yaml`` of an image store that cannot be read.

    A scan reads a folder with such a file as no image store, so an export would
    leave the store behind.
    """
    source = walk.declared.source
    folder = walk.declared.folder
    if source.mode == "files":
        records = [folder / entry / STORE_MD_FILENAME for entry in source.files]
    else:
        records = [
            path
            for path in walk.listed
            if path.name == STORE_MD_FILENAME
            and (source.recursive or folder in (path.parent, path.parent.parent))
        ]
    for record in records:
        if os.path.isfile(record) and not os.access(record, os.R_OK):
            error = PermissionError(errno.EACCES, "Permission denied", str(record))
            walk.unreadable.append((record, error))


def walk_source(
    ds: Dataset, declared: DeclaredSource, location: Path, real: RealPaths
) -> SourceWalk:
    """Walk the source *declared* as its scan does.

    Args:
        ds: The dataset.
        declared: The source and its folder.
        location: The location of the folder.
        real: Resolves a walked path.
    """
    walk = SourceWalk(declared, location)
    source = declared.source
    if declared.parts is None:
        try:
            _ = os.stat(declared.folder)
        except PermissionError as error:
            walk.unreadable.append((declared.folder, error))
            return walk
        except OSError:
            pass
        if source.mode != "files":
            _list_folder(walk)
        if isinstance(source, MediaScanSource):
            _check_store_records(walk)
    if isinstance(source, MediaScanSource):
        media = walk_media_source(ds, source)
        walk.files.extend(path for path, _ in media.candidates)
        walk.stores.extend(media.store_paths)
        walk.unreadable.extend(media.unreadable)
    elif isinstance(source, LabelsScanSource) and source.series is not None:
        walk.files.extend(ds.series_payloads(source))
    else:
        search = [declared.folder]
        if source.mode == "files":
            search = [declared.folder / entry for entry in source.files]
            search = [path for path in search if path.exists()]
        walk.files.extend(
            walked_paths(
                search,
                source.patterns,
                recursive=source.recursive,
                exclude_patterns=source.exclude_patterns,
                repeated=walk.files,
                resolve=real,
            )
        )
    return walk


def links_below(walk: SourceWalk, seen: set[Path]) -> list[RawLink]:
    """The links on the way from the source's folder to each path that it walks.

    The folder itself and each path are included. *seen* holds the locations that
    were looked at, so that each is looked at once.
    """
    found: list[RawLink] = []
    folder = walk.declared.folder
    for path in (folder, *walk.files, *walk.stores):
        current = path
        # From the path up to the source's folder, which every walked path is in.
        while True:
            location = walk.located(current)
            if location in seen:
                break
            seen.add(location)
            if os.path.islink(current):
                found.append(RawLink(location, str(location)))
            if current == folder or current == current.parent:
                break
            current = current.parent
    return found


def store_files(
    store: Path,
) -> tuple[list[Path], list[Path], list[tuple[Path, OSError]]]:
    """The files below the image store *store*, and the links among them.

    No link is followed. The folders that cannot be listed are returned last, each
    with its error.
    """
    files: list[Path] = []
    links: list[Path] = []
    unreadable: list[tuple[Path, OSError]] = []

    def record(error: OSError) -> None:
        unreadable.append((Path(error.filename), error))

    for folder, folders, names in os.walk(store, onerror=record):
        folders.sort()
        for name in folders:
            path = Path(folder, name)
            if path.is_symlink():
                links.append(path)
        for name in sorted(names):
            path = Path(folder, name)
            (links if path.is_symlink() else files).append(path)
    return files, links, unreadable


class Companions:
    """The files that lie beside a raw file and are read with it."""

    def __init__(self) -> None:
        self._rules: dict[str, CompanionRule] = {}

    def beside(self, path: Path, formats: Sequence[str], media: bool) -> list[Path]:
        """The companions of *path* that are there.

        Args:
            path: A raw file.
            formats: The converter formats that take or name the file. ``""`` is
                none.
            media: Whether media takes or names it, whose frame times a clock reads.
        """
        found: dict[Path, None] = {}
        for src_format in formats:
            if not src_format:
                continue
            rule = self._rules.get(src_format)
            if rule is None:
                rule = self._rules[src_format] = companion_rule_of(src_format)
            found.update(dict.fromkeys(rule(path)))
        frame_times = path.with_name(FRAMETIMES_NAME)
        if media and frame_times.is_file():
            found[frame_times] = None
        return [companion for companion in found if companion != path]
