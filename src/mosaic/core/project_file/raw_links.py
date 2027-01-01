"""Which links among raw files an export can replace by what they point to.

A link in a raw folder, below a source or among the files of an outside source is
replaced only when a scan of the import then finds what a scan of the original found,
under the same entry names. :func:`refused_links` accepts a closed list of links and
gives every other one the condition that it fails. It reads no file's content.

A link is named by its *location*: the path of the link itself, with the folders above
a source resolved, so that one link has one location however it is reached.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import NamedTuple

from mosaic.core.manifest import SourceKind
from mosaic.core.media.imgstore_io import is_imgstore
from mosaic.core.pipeline.label_series import (
    LABEL_SERIES,
    is_under_label_series,
    revision_of,
)

__all__ = [
    "LinkFacts",
    "RawLink",
    "RefusedLink",
    "SourceFolder",
    "Taker",
    "refused_links",
]


class Taker(NamedTuple):
    """A source that walks a path.

    Attributes:
        kind: The source's kind.
        src_format: The source's converter format, ``""`` for media and a label
            series.
        series: Whether the source is of a label series.
    """

    kind: SourceKind
    src_format: str
    series: bool = False


@dataclass(frozen=True, slots=True)
class SourceFolder:
    """The folder of a declared source.

    Attributes:
        location: The location of the folder.
        kind: The source's kind.
        outside: Whether the source lies outside the dataset.
    """

    location: Path
    kind: SourceKind
    outside: bool


@dataclass(frozen=True, slots=True)
class RawLink:
    """A link among raw files.

    Attributes:
        location: The location of the link.
        shown: The name of the link in a refusal.
    """

    location: Path
    shown: str


@dataclass(frozen=True, slots=True)
class RefusedLink:
    """A link that the export does not accept.

    Attributes:
        link: The link.
        target: The real path that it leads to.
        condition: The condition that it fails.
        renamed_entry: Whether it names a tracks or labels file by another name,
            which can change the entry's name or make it read as changed.
    """

    link: RawLink
    target: Path
    condition: str
    renamed_entry: bool = False


@dataclass
class LinkFacts:
    """What the links are judged against. Each path but a real one is a location.

    Attributes:
        raw_folders: The raw folders of the dataset.
        sources: The folder of each declared source.
        taken: The sources that walk each location.
        paths_of: The locations of each real file that a scan walks or that lies
            in a raw folder.
        named: The kind and format of each raw row that names a real file.
        is_media_variant: Whether a real path is a media variant.
        companions: The files that lie beside a path as companions, from the
            formats that take or name it and, for media, the frame times.
    """

    raw_folders: Sequence[Path]
    sources: Sequence[SourceFolder]
    taken: Mapping[Path, set[Taker]]
    paths_of: Mapping[Path, set[Path]]
    named: Mapping[Path, set[tuple[SourceKind, str]]]
    is_media_variant: Callable[[Path], bool]
    companions: Callable[[Path, Sequence[str], bool], Sequence[Path]]
    _is_store: Callable[[Path], bool] = field(init=False)

    def __post_init__(self) -> None:
        self._is_store = cache(is_imgstore)

    def is_store(self, path: Path) -> bool:
        return self._is_store(path)

    def in_store(self, path: Path) -> bool:
        """Whether *path* lies inside an image store."""
        return any(self._is_store(parent) for parent in path.parents)


_REVISION_PAYLOADS = frozenset(spec.payload_filename for spec in LABEL_SERIES.values())


def _is_revision_file(path: Path) -> bool:
    payload = path.name in _REVISION_PAYLOADS and revision_of(path.parent.name)
    return bool(payload) or is_under_label_series(path)


def _below(path: Path, folder: Path) -> bool:
    """Whether *path* lies strictly below *folder*."""
    return path != folder and path.is_relative_to(folder)


def _elsewhere(facts: LinkFacts, real: Path, location: Path) -> Path | None:
    """Another location of the file *real* than *location*, or ``None``."""
    others = facts.paths_of.get(real, set()) - {location}
    return min(others) if others else None


def _root_condition(facts: LinkFacts, link: RawLink, target: Path) -> str:
    """The condition that a raw folder or source folder that is a link fails."""
    location = link.location
    if facts.is_store(target):
        return "it leads to an image store"
    if not target.is_dir():
        return "it leads to a file"
    if any(_below(location, source.location) for source in facts.sources):
        return "it lies below the folder of another source"
    outside = any(s.outside and s.location == location for s in facts.sources)
    if outside and target.name != location.name:
        renamed = "it lies outside the dataset and its target has another name"
        return f"{renamed}; declare the source at {target}"
    for real, paths in facts.paths_of.items():
        for path in paths:
            if not path.is_relative_to(location):
                continue
            if real not in facts.named and facts.taken.keys().isdisjoint(paths):
                continue
            other = _elsewhere(facts, real, path)
            if other is not None:
                return f"a file below it is also at {other}"
    return ""


def _file_condition(facts: LinkFacts, link: RawLink, target: Path) -> tuple[str, bool]:
    """The condition that a link to a file or to an image store fails.

    Returns:
        The condition, ``""`` when it fails none, and whether it renames an entry.
    """
    location = link.location
    store = facts.is_store(target)
    takers = facts.taken.get(location, set())
    named = facts.named.get(target, set())
    covered = any(_below(location, source.location) for source in facts.sources)
    if facts.is_media_variant(target):
        return "it leads to a media variant", False
    # A raw row can name a link that no source covers, which is in a raw folder.
    if not takers and (covered or not named):
        return "a scan takes no file there", False
    if facts.in_store(target):
        return "it leads into an image store", False
    kinds = {t.kind for t in takers} if takers else {kind for kind, _ in named}
    if target.name != location.name and (store or kinds != {"media"}):
        return "its target has another name", bool(kinds - {"media"})
    other = _elsewhere(facts, target, location)
    if other is not None:
        return f"the same file is also at {other}", False
    formats = sorted({t.src_format for t in takers} | {form for _, form in named})
    media = "media" in kinds
    if any(facts.companions(path, formats, media) for path in (location, target)):
        return "a companion file lies beside it or beside its target", False
    if any(t.series for t in takers) or any(
        _is_revision_file(path) for path in (location, target)
    ):
        return "it is a file of a label revision", False
    return "", False


def _below_tables_source(facts: LinkFacts, location: Path) -> bool:
    """Whether *location* lies below the folder of a tracks or labels source."""
    return any(
        source.kind != "media" and _below(location, source.location)
        for source in facts.sources
    )


def refused_links(facts: LinkFacts, links: Sequence[RawLink]) -> list[RefusedLink]:
    """Each of *links* that the export does not accept, sorted by its name.

    Args:
        facts: What the links are judged against.
        links: The links among raw files.
    """
    roots = {*facts.raw_folders, *(source.location for source in facts.sources)}
    refused: list[RefusedLink] = []
    for link in links:
        target = link.location.resolve()
        renamed = False
        if not link.location.exists():
            condition = "it leads to nothing"
        elif facts.in_store(link.location):
            condition = "it lies inside an image store"
        elif link.location in roots:
            condition = _root_condition(facts, link, target)
        elif target.is_file() or facts.is_store(target):
            condition, renamed = _file_condition(facts, link, target)
            if (
                not condition
                and facts.is_store(target)
                and _below_tables_source(facts, link.location)
            ):
                condition = (
                    "an image store lies below the folder of a tracks or labels source"
                )
        else:
            condition = (
                "it leads to a folder, and only a raw folder or a source folder "
                "may be a link"
            )
        if condition:
            refused.append(RefusedLink(link, target, condition, renamed))
    return sorted(refused, key=lambda item: item.link.shown)
