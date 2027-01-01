"""What the folders of outside sources keep and an export does not copy.

An export copies what a scan takes and what a row or a label revision names. The
rest of a source's folder stays in the original, and a note for each folder says so.
"""

from __future__ import annotations

import errno
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from mosaic.core.file_names import folded_name, one_file
from mosaic.core.pipeline.label_series import SERIES_MARKER
from mosaic.core.pipeline.markers import is_atomic_temp, is_claim_file
from mosaic.core.project_file.raw_files import RealPaths, SourceWalk, printable

__all__ = ["left_behind_notes"]

_NAMES_SHOWN: Final = 5
"""The names that a note gives."""

_SERIES_BOOKKEEPING: Final = frozenset({"index.csv", "index.csv.lock"})
"""The files at the top of a label series that mosaic writes."""

_NOTHING: Final = "link to nothing"
_LOOP: Final = "looping link"


@dataclass
class _Folder:
    """The folder of outside sources, and what stays in it by name.

    Attributes:
        spelled: The folder as the first source spells it.
        files: The files that no scan takes.
        nowhere: The links to nothing that nothing else reports, each with what
            it is.
        linked: The links to folders that are not entered.
    """

    spelled: Path
    files: list[str] = field(default_factory=list[str])
    nowhere: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    linked: list[str] = field(default_factory=list[str])

    def note(self) -> str:
        """The note about this folder, ``""`` when nothing stays in it."""
        copied: list[str] = []
        if self.files:
            count = _counted(len(self.files), "file")
            copied.append(f"{count} that no scan takes")
        for kind, noun in ((_NOTHING, "link to nothing"), (_LOOP, "looping link")):
            found = sum(1 for _, what in self.nowhere if what == kind)
            if found:
                copied.append(_counted(found, noun))
        verbs: list[str] = []
        if copied:
            verbs.append(f"does not copy {' and '.join(copied)}")
        if self.linked:
            count = _counted(len(self.linked), "linked subfolder")
            verbs.append(f"does not enter {count}")
        if not verbs:
            return ""
        names = sorted(
            [
                *self.files,
                *(f"{name} ({kind})" for name, kind in self.nowhere),
                *(f"{name}/" for name in self.linked),
            ]
        )
        shown = ", ".join(names[:_NAMES_SHOWN])
        more = len(names) - _NAMES_SHOWN
        if more > 0:
            shown = f"{shown} and {more} more"
        did = " and ".join(verbs)
        return printable(f"The export {did} of the folder `{self.spelled}`: {shown}")


def _counted(count: int, noun: str) -> str:
    """*count* of the things that *noun* names."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _bookkeeping(name: str) -> bool:
    """Whether the file *name* is one that mosaic or the system writes."""
    return (
        name == ".DS_Store"
        or name.startswith(("._", ".mosaic"))
        or is_claim_file(name)
        or is_atomic_temp(name)
    )


def _identity(path: Path) -> tuple[int, int] | None:
    """What names the folder at *path*, however it is spelled."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


def _leads_nowhere(path: Path) -> str:
    """What the link at *path* is when it leads to no file, else ``""``."""
    try:
        _ = os.stat(path)
    except FileNotFoundError:
        return _NOTHING
    except OSError as error:
        return _LOOP if error.errno == errno.ELOOP else ""
    return ""


class _Search:
    """One call of :func:`left_behind_notes`."""

    def __init__(
        self,
        walks: Sequence[SourceWalk],
        base: Path,
        real: RealPaths,
        kept: set[Path],
        reported: set[Path],
    ) -> None:
        self.walks: Sequence[SourceWalk] = walks
        self.base: Path = base
        self.real: RealPaths = real
        self.kept: set[Path] = kept
        self.reported: set[Path] = reported
        self.folded: dict[str, Path] = {folded_name(str(path)): path for path in kept}
        self.stores: set[Path] = {real(path) for walk in walks for path in walk.stores}
        self.folders: dict[tuple[int, int], _Folder] = {}
        # Each folder's innermost listed folder, with that folder's spelling here.
        self.around: dict[Path, tuple[_Folder, Path] | None] = {}
        self.seen: dict[str, list[Path]] = {}
        self.series: set[tuple[int, int]] = set()
        for walk in walks:
            if walk.listed or walk.linked:
                found = _identity(walk.declared.folder)
                if found is not None:
                    _ = self.folders.setdefault(found, _Folder(walk.declared.folder))
            if walk.declared.series:
                self.claim_series(walk)

    def claim_series(self, walk: SourceWalk) -> None:
        """Record the label series that the source of *walk* claims."""
        # A payload lies at <series>/<key>/rev<N>/<name>.
        tops = [path.parents[2] for path in walk.files]
        for top in (walk.declared.folder, *tops):
            found = _identity(top)
            if found is not None and (top / SERIES_MARKER).is_file():
                self.series.add(found)

    def inside(self, folder: Path) -> tuple[_Folder, Path] | None:
        """The innermost listed folder that is *folder* or lies around it."""
        if folder in self.around:
            return self.around[folder]
        identity = _identity(folder)
        held = None if identity is None else self.folders.get(identity)
        found: tuple[_Folder, Path] | None = None
        if held is not None:
            found = held, folder
        elif folder.parent != folder:
            found = self.inside(folder.parent)
        self.around[folder] = found
        return found

    def first(self, path: Path) -> bool:
        """Whether the entry at *path* is seen for the first time."""
        others = self.seen.setdefault(folded_name(str(path)), [])
        for other in others:
            if other == path or os.path.samestat(os.lstat(other), os.lstat(path)):
                return False
        others.append(path)
        return True

    def copied(self, real: Path) -> bool:
        """Whether the project file holds the file *real*, or a report names it."""
        if real in self.kept or real.is_relative_to(self.base):
            return True
        same = self.folded.get(folded_name(str(real)))
        if same is not None and one_file(same, real):
            return True
        return not self.stores.isdisjoint(real.parents)

    def file(self, path: Path) -> None:
        """Judge the file, or the link that is not to a folder, at *path*."""
        name = path.name
        if _bookkeeping(name):
            return
        if name in _SERIES_BOOKKEEPING and _identity(path.parent) in self.series:
            return
        real = self.real(path)
        location = self.real(path.parent) / name
        # A loop resolves to itself, and a link to nothing to what is not there.
        kind = _leads_nowhere(path) if path.is_symlink() else ""
        if kind:
            if real in self.kept or location in self.reported:
                return
            real = location
        elif self.copied(real):
            return
        found = self.inside(real.parent)
        if found is None:
            real, found = location, self.inside(location.parent)
        if found is None or not self.first(real):
            return
        folder, top = found
        shown = real.relative_to(top).as_posix()
        if kind:
            folder.nowhere.append((shown, kind))
        else:
            folder.files.append(shown)

    def linked(self, path: Path, walk: SourceWalk) -> None:
        """Judge the link to a folder at *path*, which *walk* lists."""
        # A scan that reads through the link takes what it finds there.
        if any(found.is_relative_to(path) for found in (*walk.files, *walk.stores)):
            return
        target = self.real(path)
        if target.is_relative_to(self.base) or self.inside(target) is not None:
            return
        declared = {
            _identity(other.declared.folder)
            for other in self.walks
            if other.declared.parts is None
        }
        location = self.real(path.parent) / path.name
        found = self.inside(location.parent)
        if _identity(target) in declared or found is None or not self.first(location):
            return
        folder, top = found
        folder.linked.append(location.relative_to(top).as_posix())

    def notes(self) -> list[str]:
        for walk in self.walks:
            for path in walk.listed:
                self.file(path)
            for path in walk.linked:
                self.linked(path, walk)
        return [note for folder in self.folders.values() if (note := folder.note())]


def left_behind_notes(
    walks: Sequence[SourceWalk],
    base: Path,
    real: RealPaths,
    kept: set[Path],
    reported: set[Path],
) -> list[str]:
    """One note for each folder of an outside source that keeps something.

    A file counts once, under the innermost folder that holds it. A linked
    subfolder is named only when it leads to what no folder of a source and no
    folder of the dataset holds.

    Args:
        walks: The walks of the sources.
        base: The real path of the dataset folder.
        real: Resolves a walked path.
        kept: The real paths that the export copies or names otherwise.
        reported: The locations of the links that refuse the export.
    """
    return _Search(walks, base, real, kept, reported).notes()
