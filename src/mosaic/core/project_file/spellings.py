"""One spelling for each folder that a disk reads as one.

Two spellings of a folder, such as ``far/A`` and ``far/a``, name one folder on a
disk that ignores case or Unicode form. A project file that held both could not be
imported there. Names below ``imported/`` mirror folders on disk, so each such
folder is given one spelling. A scan reads names from the folders it walks, so a
spelling that a walk gives is never changed, and two walks that give two are not
unified. Folders that the disk tells apart keep their names.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path

from mosaic.core.file_names import folded_name, one_file

__all__ = ["FolderSpellings", "mirrored"]

# ``imported/<kind>/<name>``: names that a plan chooses, which no folder on disk has.
_CHOSEN = 3


def mirrored(parts: tuple[str, ...], path: Path) -> Iterator[tuple[int, Path]]:
    """Each leading length of *parts* that stands for *path* or a folder above it.

    The names are compared from the end, as long as each is the name on disk.
    """
    for end in range(len(parts), 0, -1):
        if folded_name(parts[end - 1]) != folded_name(path.name):
            return
        yield end, path
        path = path.parent


class FolderSpellings:
    """The spellings of the folders that the names of a plan stand for.

    :meth:`add` records each name with its path on disk, :meth:`choose` settles one
    spelling for each folder, and :meth:`spell` applies it. The disk is asked only
    about paths that are spelled in two ways, and once for each.
    """

    def __init__(self) -> None:
        # By folded name, each path on disk with its names and whether a walk
        # gave each.
        self._seen: dict[tuple[str, ...], dict[Path, dict[str, bool]]] = {}
        # By folded name, the spelling of each path on disk.
        self._chosen: dict[tuple[str, ...], dict[Path, str]] = {}

    def add(self, parts: tuple[str, ...], path: Path, *, walked: bool = False) -> None:
        """Record that *parts* stand for *path*.

        Args:
            parts: The name in the dataset.
            path: The file or folder on disk.
            walked: Whether a walk gave these names.
        """
        for end, disk in mirrored(parts, path):
            if end <= _CHOSEN:
                return
            key = tuple(folded_name(part) for part in parts[:end])
            names = self._seen.setdefault(key, {}).setdefault(disk, {})
            name = parts[end - 1]
            names[name] = names.get(name, False) or walked

    def choose(self) -> set[str]:
        """Settle one spelling for each folder, the one that a walk gives if any.

        Returns:
            The paths of each folder that walks spell in two ways.
        """
        torn: set[str] = set()
        for key, paths in self._seen.items():
            chosen = self._chosen[key] = {}
            for folder in _folders(paths):
                names: dict[str, bool] = {}
                for path in folder:
                    for name, walked in paths[path].items():
                        names[name] = names.get(name, False) or walked
                given = sorted(name for name, walked in names.items() if walked)
                if len(given) > 1:
                    torn.update(
                        str(path) for path in folder if any(paths[path].values())
                    )
                    # A torn file keeps each name, so that no row reads as one
                    # that names it by another.
                    if not folder[0].is_dir():
                        chosen.update({path: path.name for path in folder})
                        continue
                chosen.update(dict.fromkeys(folder, min(given or names)))
        return torn

    def spell(self, parts: tuple[str, ...], path: Path) -> tuple[str, ...]:
        """*parts*, which stand for *path*, with each folder in its one spelling.

        A folder that no name was recorded for takes the spelling seen here first.
        """
        found = list(parts)
        for end, disk in mirrored(parts, path):
            if end <= _CHOSEN:
                break
            key = tuple(folded_name(part) for part in parts[:end])
            chosen = self._chosen.setdefault(key, {})
            name = chosen.get(disk)
            if name is None:
                same = (n for other, n in chosen.items() if one_file(other, disk))
                # Not the last name: two spellings of an image file stay two, and
                # the report says under which one the file is held.
                name = next(same, None) if end < len(parts) else None
                name = chosen[disk] = parts[end - 1] if name is None else name
            found[end - 1] = name
        return tuple(found)


def _folders(paths: Collection[Path]) -> list[list[Path]]:
    """The *paths* of one folded name, gathered by what each leads to on disk."""
    found: list[list[Path]] = []
    for path in paths:
        for folder in found:
            if one_file(folder[0], path):
                folder.append(path)
                break
        else:
            found.append([path])
    return found
