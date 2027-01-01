"""From a file's real path to its member of a project file.

A raw file that a scan walks inside the dataset keeps that path. The declared sources
outside the dataset get one place each, below ``imported/``, and sources over equal or
nested folders share one, so that a file is copied once and each source still walks the
files that it walked before. A file that a row names and no source holds goes to
``_files`` below ``imported/``, in a folder named after a digest of its own folder.
The images of a label revision from outside go to ``imported/labels/_images``, in a
folder named after a digest of the revision's old image root.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from mosaic.core.file_names import folded_name
from mosaic.core.manifest import SourceKind
from mosaic.core.pipeline.reserved_folders import EMPTY_FOLDER_NAME, MARKER_NAME
from mosaic.core.project_file.documents import PlannedMember
from mosaic.core.project_file.spellings import FolderSpellings

__all__ = [
    "FILES_FOLDER",
    "IMAGES_FOLDER",
    "IMPORTED_FOLDER",
    "ImportedKind",
    "OutsideSource",
    "Parts",
    "Places",
    "empty_folder_member",
    "marker_member",
]

type Parts = tuple[str, ...]
"""The names that lead from the dataset to a path."""

ImportedKind = Literal["media", "tracks", "labels", "shared"]
"""The folder below ``imported/``: a source kind, or ``shared`` for several."""

IMPORTED_FOLDER: Final = "imported"
"""The folder of the dataset that holds what an export copied from outside."""

FILES_FOLDER: Final = "_files"
"""The folder below ``imported/<kind>/`` for files that no source holds."""

IMAGES_FOLDER: Final = "_images"
"""The folder below ``imported/labels/`` for the images of label revisions."""

_KIND_ORDER: Final[dict[SourceKind, int]] = {"media": 0, "tracks": 1, "labels": 2}

_DIGEST_LENGTH: Final = 16

_MARKER: Final = b'{"format": "mosaic-project-file", "version": 1}'


@dataclass(frozen=True, slots=True)
class OutsideSource:
    """A declared source whose folder lies outside the dataset.

    Attributes:
        kind: The source's kind.
        id: The source's id.
        folder: The real path of its folder, which exists.
    """

    kind: SourceKind
    id: str
    folder: Path


@dataclass(slots=True)
class _Group:
    """Outside sources whose folders are equal or nested, and their one place."""

    folder: Path
    sources: list[tuple[int, OutsideSource]] = field(
        default_factory=list[tuple[int, OutsideSource]]
    )
    parts: Parts = ()


def _nested(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def _kind_of(kinds: Iterable[SourceKind]) -> ImportedKind:
    found = set(kinds)
    return found.pop() if len(found) == 1 else "shared"


class Places:
    """The member of each outside file, built once for a plan.

    :meth:`walked` records the files that a scan or a raw folder walks, which take
    precedence over everything else. :meth:`named` records a file that a row or a
    companion names. :meth:`allocate` then places the named files that have no member
    yet, :meth:`unify` gives each folder one spelling, and :meth:`member` answers for
    any real path.
    """

    def __init__(
        self, sources: Sequence[OutsideSource], taken: Iterable[Parts] = ()
    ) -> None:
        """Give each group of *sources* its place.

        Args:
            sources: The outside sources, in the order media, tracks, labels and
                the declared order within a kind.
            taken: The paths of the dataset below ``imported/``, whose names no
                new place may take.
        """
        self._taken: set[tuple[str, ...]] = set()
        for parts in taken:
            if len(parts) > 2 and parts[0] == IMPORTED_FOLDER:
                self._taken.add(_folded(parts[:3]))
                if parts[2] in (FILES_FOLDER, IMAGES_FOLDER) and len(parts) > 3:
                    self._taken.add(_folded(parts[:4]))
        self._members: dict[Path, Parts] = {}
        self._kinds: dict[Path, set[SourceKind]] = {}
        self._digests: dict[tuple[ImportedKind, Path], Parts] = {}
        self._image_folders: dict[Path, Parts] = {}
        self._groups: list[_Group] = []
        self._source_parts: dict[tuple[SourceKind, str], Parts] = {}
        self._source_folders = {(s.kind, s.id): s.folder for s in sources}
        self._walked: set[Path] = set()
        self._spellings = FolderSpellings()
        self._group_sources(sources)

    def _group_sources(self, sources: Sequence[OutsideSource]) -> None:
        ordered = sorted(sources, key=lambda source: _KIND_ORDER[source.kind])
        groups: list[_Group] = []
        for order, source in enumerate(ordered):
            joined = [g for g in groups if _nested(g.folder, source.folder)]
            folder = min(
                [source.folder, *(g.folder for g in joined)],
                key=lambda found: len(found.parts),
            )
            group = _Group(folder, [(order, source)])
            for other in joined:
                group.sources.extend(other.sources)
                groups.remove(other)
            groups.append(group)
        self._groups = sorted(
            groups, key=lambda g: min(order for order, _ in g.sources)
        )
        for group in self._groups:
            listed = sorted(group.sources, key=lambda item: item[0])
            kind = _kind_of(source.kind for _, source in listed)
            name = self._free((IMPORTED_FOLDER, kind), listed[0][1].id)
            group.parts = (IMPORTED_FOLDER, kind, name, group.folder.name or "root")
            for _, source in listed:
                below = source.folder.relative_to(group.folder).parts
                self._source_parts[source.kind, source.id] = (*group.parts, *below)

    def _free(self, parent: Parts, name: str) -> str:
        """*name* below *parent*, with a suffix when it is taken, and take it."""
        found, count = name, 1
        while _folded((*parent, found)) in self._taken:
            count += 1
            found = f"{name}-{count}"
        self._taken.add(_folded((*parent, found)))
        return found

    def source_parts(self, kind: SourceKind, source_id: str) -> Parts | None:
        """The place of the folder of an outside source, or ``None`` for another."""
        return self._source_parts.get((kind, source_id))

    def walked(self, real: Path, parts: Parts) -> None:
        """Record that *real* is walked at *parts*. The first record of a file holds."""
        _ = self._members.setdefault(real, parts)
        self._walked.add(real)

    def named(self, real: Path, kind: SourceKind) -> None:
        """Record that rows of *kind* name the outside file *real*."""
        self._kinds.setdefault(real, set()).add(kind)

    def allocate(self) -> None:
        """Place each named file that no walk placed."""
        for real in sorted(self._kinds, key=Path.as_posix):
            if real in self._members:
                continue
            held = self._held(real)
            if held is not None:
                self._members[real] = held
                continue
            kind = _kind_of(self._kinds[real])
            folder = self._digests.get((kind, real.parent))
            if folder is None:
                parent = (IMPORTED_FOLDER, kind, FILES_FOLDER)
                folder = (*parent, self._free(parent, _digest_of(real.parent)))
                self._digests[kind, real.parent] = folder
            self._members[real] = (*folder, real.name)

    def unify(self) -> set[str]:
        """Give each folder below ``imported/`` one spelling.

        Returns:
            The paths of each folder that walks spell in two ways.
        """
        for real, parts in self._members.items():
            if parts[:1] == (IMPORTED_FOLDER,):
                walked = real in self._walked
                self._spellings.add(parts, real, walked=walked)
        for key, parts in self._source_parts.items():
            self._spellings.add(parts, self._source_folders[key])
        torn = self._spellings.choose()
        for real, parts in self._members.items():
            if parts[:1] == (IMPORTED_FOLDER,):
                self._members[real] = self.spell(parts, real)
        for key, parts in self._source_parts.items():
            self._source_parts[key] = self.spell(parts, self._source_folders[key])
        return torn

    def spell(self, parts: Parts, path: Path) -> Parts:
        """*parts*, which stand for *path*, with each folder in its one spelling."""
        return self._spellings.spell(parts, path)

    def images_folder(self, root: Path) -> Parts:
        """The place of the folder *root*, which label revisions name images in."""
        folder = self._image_folders.get(root)
        if folder is None:
            parent = (IMPORTED_FOLDER, "labels", IMAGES_FOLDER)
            folder = (*parent, self._free(parent, _digest_of(root)))
            self._image_folders[root] = folder
        return folder

    def _held(self, real: Path) -> Parts | None:
        """The place of *real* in the folder of a group, or ``None`` outside each."""
        for group in self._groups:
            if real.is_relative_to(group.folder):
                return (*group.parts, *real.relative_to(group.folder).parts)
        return None

    def member(self, real: Path) -> Parts | None:
        """The place of the file *real*, or ``None`` when it has none."""
        return self._members.get(real)


def _digest_of(folder: Path) -> str:
    """The digest that names the place of the files of *folder*."""
    path = os.fsencode(folder.as_posix())
    return hashlib.sha256(path).hexdigest()[:_DIGEST_LENGTH]


def _folded(parts: Parts) -> tuple[str, ...]:
    return tuple(folded_name(part) for part in parts)


def marker_member(folder: Literal["imported", "linked"]) -> PlannedMember:
    """The member that marks *folder* of the dataset in a project file."""
    return PlannedMember(
        name=f"dataset/{folder}/{MARKER_NAME}",
        size=len(_MARKER),
        source=None,
        content=_MARKER,
    )


def empty_folder_member(folder: str) -> PlannedMember:
    """The member that makes *folder*, a member name, in a project file."""
    name = f"{folder}/{EMPTY_FOLDER_NAME}"
    return PlannedMember(name=name, size=0, source=None, content=b"")
