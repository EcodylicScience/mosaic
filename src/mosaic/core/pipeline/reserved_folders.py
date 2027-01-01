"""The folders that an export adds to a dataset, and the rule a scan has for them.

An export puts the data from outside a dataset below ``imported/`` and the data of
linked datasets below ``linked/``, each with a marker file. A source declared above
such a folder leaves it alone: a scan walks and claims nothing in it, so the rows of
its files stay. A source declared inside it is scanned as any other, and a listed
file of a ``files`` source is taken wherever it is. A folder of either name without
the marker is a user's own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

__all__ = [
    "EMPTY_FOLDER_NAME",
    "MARKER_NAME",
    "RESERVED_FOLDERS",
    "ReservedFolders",
]

RESERVED_FOLDERS: Final = ("imported", "linked")
"""The names that an export uses for the folders it adds to a dataset."""

MARKER_NAME: Final = ".mosaic-project-file"
"""The file that says an export added its folder. Only its presence is read.

A scan takes no file of this name.
"""

EMPTY_FOLDER_NAME: Final = ".mosaic-empty-folder"
"""The file that holds a folder with no other file in a project file.

It marks nothing, and a scan takes no file of this name.
"""


class ReservedFolders:
    """Which paths below one folder lie in a folder that an export added."""

    def __init__(self, base: Path) -> None:
        """Judge the paths below *base*, the folder that a walk or a claim covers."""
        self._base: Path = base
        self._marked: dict[Path, bool] = {}

    def contains(self, path: Path) -> bool:
        """Whether *path* lies in a marked folder below the base, or is one.

        Only the names below the base count, so the files of a source declared
        inside a marked folder are not contained. A path without a reserved name
        is answered without file access, and the answer for each folder that has
        one is kept.
        """
        if frozenset(RESERVED_FOLDERS).isdisjoint(path.parts):
            return False
        if not path.is_relative_to(self._base):
            return False
        folder = self._base
        for name in path.relative_to(self._base).parts:
            folder /= name
            if name in RESERVED_FOLDERS and self._is_marked(folder):
                return True
        return False

    def _is_marked(self, folder: Path) -> bool:
        marked = self._marked.get(folder)
        if marked is None:
            marked = self._marked[folder] = (folder / MARKER_NAME).is_file()
        return marked
