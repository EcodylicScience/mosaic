"""The raw files that an export copies in from outside the dataset.

:func:`gather` walks each declared source, resolves each cell that names a raw file or
a derivative, judges the links among raw files and gives each outside file its place
(:class:`~mosaic.core.project_file.places.Places`). A label revision from outside
brings its manifest, its exports and its images. What it returns says which files
to add to the project file and what a cell that named one of them now names.
"""

from __future__ import annotations

import os
import posixpath
import stat
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.file_names import folded_name, one_file
from mosaic.core.manifest import SourceKind
from mosaic.core.annotations.pose_annotations import read_pose_annotations
from mosaic.core.media.imgstore_io import is_imgstore
from mosaic.core.pipeline.label_series import (
    MANIFEST_FILENAME,
    SERIES_MARKER,
    series_spec,
)
from mosaic.core.pipeline.label_series_index import read_revision_manifest
from mosaic.core.pipeline.preprocess_layout import media_variant_filter
from mosaic.core.project_file.left_behind import left_behind_notes
from mosaic.core.project_file.left_out import NAME_RULES, LeftOutRules
from mosaic.core.project_file.path_table import (
    FILE_PATHS,
    PathField,
    anchor_directory,
    rewritten,
)
from mosaic.core.project_file.places import (
    IMPORTED_FOLDER,
    OutsideSource,
    Parts,
    Places,
)
from mosaic.core.project_file.raw_files import (
    Companions,
    DeclaredSource,
    RealPaths,
    SourceWalk,
    links_below,
    store_files,
    walk_source,
)
from mosaic.core.project_file.raw_links import (
    LinkFacts,
    RawLink,
    RefusedLink,
    SourceFolder,
    Taker,
    refused_links,
)
from mosaic.user_paths import user_path

__all__ = [
    "Cell",
    "CellKey",
    "Copy",
    "DatasetFiles",
    "IMAGE_PAYLOAD",
    "LabelImage",
    "Missing",
    "Outside",
    "gather",
    "image_paths",
]

IMAGE_PAYLOAD: Final = series_spec("keypoints").payload_filename
"""The payload of the one series whose revisions name images."""

type CellKey = tuple[str, str]
"""A path cell, by the anchor of its field and its text."""


@dataclass(frozen=True, slots=True)
class Cell:
    """A cell that names a raw file or a derivative.

    Attributes:
        file: The file that holds it, relative to the dataset.
        holder: The folder of that file.
        field: The cell's field.
        text: The cell as the file holds it.
        kind: The kind of the file that it names.
        row: Whether a row of an index holds it. A path that such a cell names and
            that is not there is missing.
        src_format: The converter format of a raw tracks row, ``""`` otherwise.
        companions: The names of the companions that the row records.
        series: Whether the row is of a label series, and names a revision.
    """

    file: str
    holder: Path
    field: PathField
    text: str
    kind: SourceKind
    row: bool
    src_format: str = ""
    companions: tuple[str, ...] = ()
    series: bool = False

    @property
    def key(self) -> CellKey:
        return (self.field.anchor, self.text)


@dataclass(frozen=True, slots=True)
class DatasetFiles:
    """What the walk of the dataset folder found, that the raw files depend on.

    Attributes:
        files: The names that lead from the dataset to each file.
        links: The links among raw files, by the names that lead to each.
        raw: The raw folders, by the names that lead to each.
        preprocess_links: Each followed link at or below the media variants, with
            the real path of its target.
    """

    files: Sequence[Parts]
    links: Sequence[Parts]
    raw: Sequence[Parts]
    preprocess_links: Sequence[tuple[Path, Parts]]


@dataclass(frozen=True, slots=True)
class Missing:
    """A file or folder that a row or a source names and that cannot be copied."""

    file: str
    field: str
    cell: str
    path: str
    error: str


@dataclass(frozen=True, slots=True)
class LabelImage:
    """An image path of a label revision that the export must judge.

    Attributes:
        payload: The payload that names it, by the names from the dataset joined
            with ``/``, as the project file holds it.
        path: The image path as the payload records it.
        root: The folder that a reader of the revision resolves a relative
            ``path`` against, or ``None`` when none is recorded that can be read.
        outside: Whether the revision lies outside the dataset.
    """

    payload: str
    path: str
    root: Path | None
    outside: bool


@dataclass(frozen=True, slots=True)
class Copy:
    """A file from outside the dataset that the project file holds.

    Attributes:
        parts: Its place, by the names that lead from the dataset.
        real: Its real path.
        status: Its status when it was found readable.
        content: The bytes that are written in place of the file's, or ``None``.
    """

    parts: Parts
    real: Path
    status: os.stat_result
    content: bytes | None = None


@dataclass
class Outside:
    """The outside raw files of a dataset and their places.

    Attributes:
        copies: The files to add, by their names from the dataset.
        source_parts: The new folder of each outside source, by kind and id.
        links: The links among raw files that the export does not accept.
        torn: The folders and files that walks spell in two ways.
        missing: What is named and cannot be copied.
        unplaceable: Files that an export cannot give a place of their own, such
            as a folder that is no image store, a file of the dataset that an
            outside source takes, a listed file that a scan skips, and two files
            that one computer cannot hold side by side.
        process_state: The files of an image store that are left out, counted by
            rule.
        notes: What the report should say about the sources.
        left_notes: What the report should say about what stays in the folders of
            the sources, which it says last.
        images: The image paths of outside revisions that are absolute or that
            are read against the dataset.
        unsafe_images: The image paths of outside revisions that leave their
            image root, which are not copied, each with its root.
        respelled: Each image path under which a file is held, with the other
            spellings of it that label files record.
        unparsed: The payloads whose image paths could not be read.
        left_folders: The files from outside whose place lies below a folder
            that the next export would leave out, each with that folder.
        left_names: The files from outside whose own name that export would
            leave out.
        left_taken: The files of the dataset that a source takes and whose name
            leaves them out, by their names from the dataset, each with its rule.
        shared_manifests: The manifests of outside revisions that another source
            takes.
    """

    base: Path
    raw: Sequence[Parts]
    places: Places
    copies: dict[str, Copy] = field(default_factory=dict[str, Copy])
    source_parts: dict[tuple[SourceKind, str], Parts] = field(
        default_factory=dict[tuple[SourceKind, str], Parts]
    )
    links: list[RefusedLink] = field(default_factory=list[RefusedLink])
    torn: set[str] = field(default_factory=set[str])
    missing: list[Missing] = field(default_factory=list[Missing])
    unplaceable: set[str] = field(default_factory=set[str])
    process_state: dict[str, int] = field(default_factory=dict[str, int])
    notes: list[str] = field(default_factory=list[str])
    left_notes: list[str] = field(default_factory=list[str])
    reals: dict[CellKey, Path] = field(default_factory=dict[CellKey, Path])
    spelled: dict[CellKey, Path] = field(default_factory=dict[CellKey, Path])
    gone: set[CellKey] = field(default_factory=set[CellKey])
    images: list[LabelImage] = field(default_factory=list[LabelImage])
    unsafe_images: set[str] = field(default_factory=set[str])
    respelled: dict[str, set[str]] = field(default_factory=dict[str, set[str]])
    unparsed: list[str] = field(default_factory=list[str])
    left_folders: dict[str, str] = field(default_factory=dict[str, str])
    left_names: set[str] = field(default_factory=set[str])
    left_taken: dict[str, str] = field(default_factory=dict[str, str])
    shared_manifests: set[str] = field(default_factory=set[str])

    def renamed(self, cell: PathField, text: str) -> Parts | None:
        """The new place of the file that a cell names, or ``None`` to keep it.

        A file from outside is named at its place. A file of the dataset that a
        walk takes at another path is named there, and so is a raw file that the
        cell reaches through a link of a derived folder.
        """
        key = (cell.anchor, text)
        real = self.reals.get(key)
        if real is None or key in self.gone:
            return None
        member = self.places.member(real)
        if not real.is_relative_to(self.base):
            return member
        inside = real.relative_to(self.base).parts
        if member is not None:
            return None if member == inside else member
        spelled = self.spelled[key]
        if not cell.raw or spelled == real or not spelled.is_relative_to(self.base):
            return None
        names = spelled.relative_to(self.base).parts
        in_raw = any(names[: len(root)] == root for root in self.raw)
        return None if in_raw else inside


def _location(declared: DeclaredSource, base: Path) -> Path:
    """The location of a source's folder."""
    if declared.parts is not None:
        return base.joinpath(*declared.parts)
    folder = declared.folder
    if folder.name in ("", ".."):
        return Path(os.path.realpath(folder))
    return Path(os.path.realpath(folder.parent)) / folder.name


def _starts(parts: Parts, folder: Parts) -> bool:
    return parts[: len(folder)] == folder


def image_paths(payload: Path) -> list[str] | None:
    """The image paths that a keypoint payload records, or ``None`` if unreadable."""
    try:
        state = read_pose_annotations(payload)
    except (OSError, ValueError):
        return None
    return [frame.image_path.as_posix() for frame in state.frames]


def _readable(path: Path) -> os.stat_result | str:
    """The status of *path*, or why it cannot be copied."""
    try:
        status = os.stat(path)
    except OSError as error:
        return error.strerror or str(error)
    mode = os.R_OK | os.X_OK if stat.S_ISDIR(status.st_mode) else os.R_OK
    return status if os.access(path, mode) else "permission denied"


def _unreadable(path: Path) -> str:
    """Why *path* cannot be copied, or ``""`` when it can be."""
    found = _readable(path)
    return found if isinstance(found, str) else ""


class _Gather:
    """One call of :func:`gather`."""

    def __init__(
        self,
        ds: Dataset,
        declared: Sequence[DeclaredSource],
        dataset: DatasetFiles,
        cells: Sequence[Cell],
    ) -> None:
        self.ds: Dataset = ds
        self.real: RealPaths = RealPaths()
        self.base: Path = self.real(ds.base_dir)
        self.dataset: DatasetFiles = dataset
        self.cells: Sequence[Cell] = cells
        self.walks: list[SourceWalk] = [
            walk_source(ds, source, _location(source, self.base), self.real)
            for source in declared
        ]
        self.companion: Companions = Companions()
        self.named: dict[Path, set[tuple[SourceKind, str]]] = {}
        self.recorded: dict[Path, set[str]] = {}
        self.rows: dict[Path, list[Cell]] = {}
        self.result: Outside = Outside(self.base, dataset.raw, Places(()))
        self.present: set[Parts] = set(dataset.files)
        self.refused: set[Path] = set()
        self.failed: set[Path] = set()
        self.rules: LeftOutRules = LeftOutRules.of(ds)
        # The files that no place holds, because of a name.
        self.left: set[Path] = set()
        self.members: dict[str, str] = {}
        # The spellings that a walk gives, and one spelling for each file.
        self.given: set[Path] = set()
        self.spellings: dict[str, Path] = {}
        # Each cell's path as the dataset reads it, links kept.
        self.found: dict[CellKey, Path] = {}
        for walk in self.walks:
            for path in (*walk.files, *walk.stores):
                self.give(self.real(path))
        for parts in dataset.files:
            self.give(self.base.joinpath(*parts))

    def give(self, real: Path) -> None:
        """Record *real*, a spelling that a walk gives."""
        self.given.add(real)
        _ = self.spellings.setdefault(folded_name(str(real)), real)

    def one_spelling(self, real: Path) -> Path:
        """The spelling under which the file *real* is copied.

        A spelling that a walk gives is kept, because a scan lists that one. For
        another, it is the one that was seen first: spellings that differ by case
        or Unicode form name one file on a computer that ignores both.
        """
        if real in self.given:
            return real
        found = self.spellings.setdefault(folded_name(str(real)), real)
        return found if found != real and one_file(found, real) else real

    # -- cells ----------------------------------------------------------------

    def resolve_cells(self) -> None:
        """Resolve each cell, and record the raw files that rows name."""
        ds = self.ds
        anchored: list[Path] = []
        directories: dict[tuple[str, Path], Path] = {}
        for cell in self.cells:
            path = user_path(cell.text)
            if not path.is_absolute():
                key = (cell.field.anchor, cell.holder)
                folder = directories.get(key)
                if folder is None:
                    folder = directories[key] = anchor_directory(
                        ds, cell.field.anchor, cell.holder / "index.csv"
                    )
                path = folder / path
            anchored.append(path)
        resolved = ds.resolve_paths(anchored)
        for cell, path, found in zip(self.cells, anchored, resolved, strict=True):
            real = self.one_spelling(self.real(found))
            key = cell.key
            self.found[key] = found
            self.result.reals[key] = real
            self.result.spelled[key] = Path(os.path.normpath(path))
            self.named.setdefault(real, set()).add((cell.kind, cell.src_format))
            self.recorded.setdefault(real, set()).update(cell.companions)
            self.rows.setdefault(real, []).append(cell)

    def outside(self, real: Path) -> bool:
        return not real.is_relative_to(self.base)

    def miss(self, real: Path, error: str) -> None:
        """Keep each cell that names *real*, and record each row that does."""
        for cell in self.rows.get(real, ()):
            self.result.gone.add(cell.key)
            if cell.row:
                self.result.missing.append(
                    Missing(cell.file, cell.field.name, cell.text, str(real), error)
                )

    def fail(self, path: Path, error: str) -> None:
        """Record that *path*, which the export should copy, cannot be copied."""
        if path not in self.failed:
            self.failed.add(path)
            self.result.missing.append(Missing("", "", "", str(path), error))
            self.miss(path, error)

    def is_refused(self, location: Path) -> bool:
        """Whether *location* is a refused link or lies below one."""
        return bool(self.refused) and not self.refused.isdisjoint(
            (location, *location.parents)
        )

    # -- sources --------------------------------------------------------------

    def source_folders(self) -> list[OutsideSource]:
        """The outside sources to give a place, each with its folder's real path.

        A source whose folder cannot be read is missing, and so is one whose
        folder is not there while rows lie in it.
        """
        found: list[OutsideSource] = []
        for walk in self.walks:
            declared = walk.declared
            if declared.parts is not None:
                continue
            folder = declared.folder
            field_name = f"sources.{declared.kind}.{declared.source.id}.path"
            try:
                _ = os.stat(folder)
            except (FileNotFoundError, NotADirectoryError):
                error = ""
            except OSError as failed:
                error = failed.strerror or str(failed)
            else:
                error = _unreadable(folder)
            real = self.real(folder)
            below = (
                not error
                and not os.path.exists(folder)
                and any(
                    self.outside(path) and path.is_relative_to(real)
                    for path in self.rows
                )
            )
            if error or below:
                self.result.missing.append(
                    Missing(
                        "dataset.yaml",
                        field_name,
                        declared.source.path,
                        str(folder),
                        error or "no such folder",
                    )
                )
            if not error and folder.is_dir():
                found.append(OutsideSource(declared.kind, declared.source.id, real))
        return found

    def note_shared_files(self) -> None:
        """Name the outside sources of one kind that take the same files.

        The dataset can hold them where their paths are spelled differently. In an
        import both are relative, and a scan can refuse them.
        """
        taken = [
            (
                walk.declared,
                {self.real(path) for path in (*walk.files, *walk.stores)},
            )
            for walk in self.walks
            if walk.declared.parts is None and not walk.declared.series
        ]
        for position, (first, reals) in enumerate(taken):
            for second, others in taken[position + 1 :]:
                if first.kind == second.kind and not reals.isdisjoint(others):
                    lead = (
                        f"{first.kind} sources `{first.source.id}` and "
                        f"`{second.source.id}` take the same files"
                    )
                    self.result.notes.append(
                        f"{lead}, so a scan after an import can refuse them. "
                        "Remove one of them"
                    )

    # -- links ----------------------------------------------------------------

    def takers(self) -> tuple[dict[Path, set[Taker]], dict[Path, set[Path]]]:
        """The sources that walk each location, and the locations of each file."""
        taken: dict[Path, set[Taker]] = {}
        paths_of: dict[Path, set[Path]] = {}
        for walk in self.walks:
            declared = walk.declared
            taker = Taker(declared.kind, declared.src_format, declared.series)
            for path in (*walk.files, *walk.stores):
                location = walk.located(path)
                taken.setdefault(location, set()).add(taker)
                paths_of.setdefault(self.real(location), set()).add(location)
        for parts in self.dataset.files:
            if any(_starts(parts, root) for root in self.dataset.raw):
                location = self.base.joinpath(*parts)
                paths_of.setdefault(self.real(location), set()).add(location)
        return taken, paths_of

    def companion_links(self, walk: SourceWalk) -> list[RawLink]:
        """The companions of an outside source's files that are links."""
        found: list[RawLink] = []
        formats = (walk.declared.src_format,)
        media = walk.declared.kind == "media"
        for path in walk.files:
            for companion in self.companion.beside(path, formats, media):
                if companion.is_symlink():
                    location = walk.located(companion)
                    found.append(RawLink(location, str(location)))
        return found

    def judge_links(self) -> None:
        taken, paths_of = self.takers()
        links = {
            self.base.joinpath(*parts): RawLink(
                self.base.joinpath(*parts), "/".join(parts)
            )
            for parts in self.dataset.links
        }
        seen: set[Path] = set()
        for walk in self.walks:
            if walk.declared.parts is not None:
                continue
            found = [*links_below(walk, seen), *self.companion_links(walk)]
            for link in found:
                _ = links.setdefault(link.location, link)
        facts = LinkFacts(
            raw_folders=[self.base.joinpath(*root) for root in self.dataset.raw],
            sources=[
                SourceFolder(
                    walk.location, walk.declared.kind, walk.declared.parts is None
                )
                for walk in self.walks
            ],
            taken=taken,
            paths_of=paths_of,
            named=self.named,
            is_media_variant=media_variant_filter(self.ds),
            companions=self.companion.beside,
        )
        self.result.links = refused_links(facts, list(links.values()))
        self.refused = {item.link.location for item in self.result.links}

    # -- places ---------------------------------------------------------------

    def place(self, sources: Sequence[OutsideSource]) -> None:
        """Give each walked and named outside file its place."""
        imported = [p for p in self.dataset.files if p[:1] == (IMPORTED_FOLDER,)]
        places = self.result.places = Places(sources, imported)

        # A raw file that a scan walks inside the dataset keeps that path.
        for walk in self.walks:
            if walk.declared.parts is None:
                continue
            for path in (*walk.files, *walk.stores):
                location = walk.located(path)
                # A link that refuses gives its target no place.
                if not self.is_refused(location):
                    places.walked(
                        self.real(location), location.relative_to(self.base).parts
                    )
        raw_files = [
            parts
            for parts in self.dataset.files
            if any(_starts(parts, root) for root in self.dataset.raw)
        ]
        # A link to a file or to an image store gives its target its place.
        for parts in (*raw_files, *self.dataset.links):
            location = self.base.joinpath(*parts)
            if not self.is_refused(location):
                places.walked(self.real(location), parts)

        for walk in self.walks:
            declared = walk.declared
            folder = places.source_parts(declared.kind, declared.source.id)
            if declared.parts is not None or folder is None:
                continue
            for path in (*walk.files, *walk.stores):
                real = self.real(path)
                # A file of the dataset is not renamed.
                if self.outside(real):
                    below = path.relative_to(declared.folder).parts
                    places.walked(real, (*folder, *below))

        # A file that was copied below a followed link at the media variants
        # keeps that name.
        variants: dict[Path, Parts] = {}
        for target, link in self.dataset.preprocess_links:
            _ = variants.setdefault(target, link)
        for real in self.named if variants else ():
            for target in (real, *real.parents):
                link = variants.get(target)
                if link is not None:
                    places.walked(real, (*link, *real.relative_to(target).parts))
                    break

        # A store below a linked raw folder has no file of its own name.
        trees = [
            (self.real(self.base.joinpath(*parts)), parts)
            for parts in self.dataset.links
            if parts in self.dataset.raw
        ]
        for real in self.named:
            for target, link in trees:
                if self.outside(real) and real.is_relative_to(target):
                    places.walked(real, (*link, *real.relative_to(target).parts))

        for real, kinds in self.named.items():
            if not self.outside(real):
                continue
            if not real.exists():
                self.miss(real, "no such file")
                continue
            error = _unreadable(real)
            if error:
                self.miss(real, error)
                continue
            if real.is_dir() and not is_imgstore(real):
                self.result.unplaceable.add(str(real))
                continue
            for kind, _ in kinds:
                places.named(real, kind)
        places.allocate()
        self.result.torn = places.unify()
        for source in sources:
            parts = places.source_parts(source.kind, source.id)
            if parts is not None:
                self.result.source_parts[source.kind, source.id] = parts

    # -- copies ---------------------------------------------------------------

    def add(
        self,
        parts: Parts,
        real: Path,
        *,
        content: bytes | None = None,
        once: bool = False,
    ) -> str | None:
        """Add the file *real* at *parts*, unless the dataset holds it there.

        Args:
            parts: The place of the file.
            real: The real path of the file.
            content: The bytes that are written in place of the file's.
            once: Whether a second spelling of a name that holds the same file is
                dropped, where it would otherwise have no place.

        Returns:
            The name that holds the file, when this one was dropped as a second
            spelling of it.
        """
        if parts[:1] != (IMPORTED_FOLDER,) or parts in self.present:
            return None
        # The next export would leave it out, and the file it names be lost.
        matched = self.rules.matched(parts, real)
        if matched is not None:
            self.leave(real, len(parts) - len(matched[0]))
            return None
        status = _readable(real)
        if isinstance(status, str):
            self.fail(real, status)
            return None
        parts = self.result.places.spell(parts, real)
        name = "/".join(parts)
        held = self.members.setdefault(folded_name(name), name)
        other = self.result.copies.get(held)
        # One name takes one file. Two spellings of one take none of two names.
        if other is not None and one_file(other.real, real) != (held == name):
            if once and held != name:
                return held
            self.result.unplaceable.update((str(other.real), str(real)))
        else:
            copy = Copy(parts, real, status, content)
            kept = self.result.copies.setdefault(name, copy)
            # Another source took the file, and holds it with its own bytes.
            if content is not None and kept.content is None:
                self.result.shared_manifests.add(str(real))
        return None

    def leave(self, real: Path, above: int) -> None:
        """Record *real*, whose name, *above* folders up, no export copies."""
        self.left.add(real)
        if above:
            self.result.left_folders[str(real)] = str(real.parents[above - 1])
        else:
            self.result.left_names.add(str(real))

    def note_left_names(self) -> None:
        """Record each file of the dataset that a source takes and loses.

        A folder that a name leaves out is named by the walk of the dataset.
        """
        for walk in self.walks:
            if walk.declared.parts is None:
                continue
            for path in walk.files:
                parts = walk.located(path).relative_to(self.base).parts
                matched = self.rules.matched(parts, path)
                if matched is not None and matched[0] == parts:
                    if matched[1] in NAME_RULES:
                        self.result.left_taken["/".join(parts)] = matched[1]

    def note_left_behind(self) -> None:
        """Name what each folder of an outside source keeps and the export leaves."""
        kept = {copy.real for copy in self.result.copies.values()}
        kept.update(self.given, self.named, self.failed, self.left)
        reported = {refused.link.location for refused in self.result.links}
        self.result.left_notes.extend(
            left_behind_notes(self.walks, self.base, self.real, kept, reported)
        )

    def add_path(
        self, path: Path, real: Path, formats: Sequence[str], media: bool
    ) -> None:
        """Add the file or image store at *path*, with what lies beside it."""
        parts = self.result.places.member(real)
        if parts is None or parts[:1] != (IMPORTED_FOLDER,):
            return
        if real.is_dir():
            self.add_store(parts, real)
            return
        _ = self.add(parts, real)
        for companion in self.companion.beside(path, formats, media):
            if not self.is_refused(companion):
                _ = self.add((*parts[:-1], companion.name), self.real(companion))

    def add_store(self, parts: Parts, store: Path) -> None:
        """Add the files of the image store *store*, and refuse each link in it."""
        files, links, unreadable = store_files(store)
        for link in links:
            refused = RefusedLink(
                RawLink(link, str(link)),
                self.real(link),
                "it lies inside an image store",
            )
            self.result.links.append(refused)
        for path, error in unreadable:
            self.fail(path, error.strerror or str(error))
        rules = LeftOutRules(None, None)
        for path in files:
            below = path.relative_to(store).parts
            matched = rules.matched(below, path)
            if matched is None:
                _ = self.add((*parts, *below), path)
            else:
                rule = matched[1]
                count = self.result.process_state.get(rule, 0)
                self.result.process_state[rule] = count + 1
                # A file of the store can have the name, so it is named.
                if rules.named((*parts, *below), rule, folder=False):
                    self.result.left_taken[str(path)] = rule

    def copy(self) -> None:
        """Add each outside file of a source and each that a row names."""
        for walk in self.walks:
            declared = walk.declared
            if declared.parts is not None:
                continue
            formats = (declared.src_format,)
            media = declared.kind == "media"
            for path in (*walk.files, *walk.stores):
                if self.is_refused(walk.located(path)):
                    continue
                real = self.real(path)
                if self.outside(real):
                    self.add_path(path, real, formats, media)
                else:
                    self.result.unplaceable.add(str(real))
            for path, found in walk.unreadable:
                self.fail(path, found.strerror or str(found))
        for real, found in self.named.items():
            member = self.result.places.member(real)
            if not self.outside(real) or member is None:
                continue
            formats = sorted(form for _, form in found)
            media = any(kind == "media" for kind, _ in found)
            self.add_path(real, real, formats, media)
            for name in sorted(self.recorded.get(real, ())):
                companion = real.with_name(name)
                if companion.is_file():
                    _ = self.add((*member[:-1], name), self.real(companion))
                elif not companion.exists():
                    self.fail(companion, "no such file")

    # -- label revisions ------------------------------------------------------

    def revisions(self) -> None:
        """Add what lies beside each outside payload, and its images.

        The payloads are those that an outside series source takes and those
        that a series row names.
        """
        found: dict[Path, Path] = {}
        for walk in self.walks:
            if walk.declared.series and walk.declared.parts is None:
                for path in walk.files:
                    _ = found.setdefault(self.real(path), path)
        for cell in self.cells:
            if cell.series:
                real = self.result.reals[cell.key]
                _ = found.setdefault(real, self.found[cell.key])
        for real, path in found.items():
            if self.outside(real):
                self.revision(path, real)

    def refuse_link(self, link: Path, condition: str) -> None:
        """Record *link* as a link that the export does not accept."""
        raw = RawLink(link, str(link))
        self.result.links.append(RefusedLink(raw, self.real(link), condition))

    def beside(self, path: Path) -> bool:
        """Whether the file *path* of a revision can be copied, and why not."""
        if path.is_symlink():
            self.refuse_link(path, "it is a file of a label revision")
        elif not path.is_file():
            self.fail(path, "no such file")
        else:
            return True
        return False

    def revision(self, path: Path, real: Path) -> None:
        """Add the revision whose payload is at *path*."""
        member = self.result.places.member(real)
        # A payload that is not copied has its refusal or its missing line.
        if member is None or "/".join(member) not in self.result.copies:
            return
        if path.is_symlink():
            self.refuse_link(path, "it is a file of a label revision")
            return
        folder = self.real(path.parent)
        manifest_path = folder / MANIFEST_FILENAME
        if not self.beside(manifest_path):
            return
        try:
            manifest = read_revision_manifest(folder / path.name)
            content = manifest_path.read_bytes()
        except (OSError, ValueError):
            self.fail(manifest_path, "not a revision manifest")
            return
        for name in sorted(manifest.exports):
            if Path(name).name != name:
                self.fail(manifest_path, f"its export {name!r} is no file name")
            elif self.beside(folder / name):
                _ = self.add((*member[:-1], name), folder / name)
        # The marker is what keeps a scan of another source out of the series. It
        # is not copied to a folder that holds more than this source's files.
        marker = folder.parent.parent / SERIES_MARKER
        if len(member) >= 6 and marker.is_file():
            _ = self.add((*member[:-3], SERIES_MARKER), marker)
        self.image_root(folder, path.name, member, manifest.image_root, content)

    def image_root(
        self,
        folder: Path,
        payload: str,
        member: Parts,
        recorded: str,
        content: bytes,
    ) -> None:
        """Place the images of a revision, and add its manifest with their root.

        A root that is this dataset is named from the revision's new folder, and
        any other root gets a folder below ``imported/labels/_images``. A manifest
        that records no root reads its images beside the payload.
        """
        old = folder
        new = member[:-1]
        local = False
        if recorded:
            old = Path(os.path.realpath(self.ds.resolve_path(recorded, folder)))
            local = old == self.base or one_file(old, self.base)
            new = (
                ()
                if local
                else self.result.places.images_folder(self.one_spelling(old))
            )

        def place(_cell: str, _field: PathField) -> str:
            return posixpath.relpath("/".join(new) or ".", "/".join(member[:-1]))

        changed = rewritten(
            folder / MANIFEST_FILENAME, content, FILE_PATHS[MANIFEST_FILENAME], place
        )
        manifest_parts = (*member[:-1], MANIFEST_FILENAME)
        _ = self.add(manifest_parts, folder / MANIFEST_FILENAME, content=changed)
        if payload != IMAGE_PAYLOAD:
            return
        named = "/".join(member)
        images = image_paths(folder / payload)
        if images is None:
            self.result.unparsed.append(named)
            return
        for image in images:
            if user_path(image).is_absolute():
                self.result.images.append(LabelImage(named, image, None, outside=True))
            elif ".." in Path(image).parts:
                self.result.unsafe_images.add(f"{old.as_posix()}/{image}")
            elif local:
                found = LabelImage(named, image, old, outside=True)
                self.result.images.append(found)
            else:
                self.image(old, image, new)

    def image(self, root: Path, image: str, place: Parts) -> None:
        """Add the image *image* of the outside folder *root* below *place*."""
        path = root / image
        real = self.real(path)
        if not real.is_relative_to(root):
            self.result.unsafe_images.add(f"{root.as_posix()}/{image}")
            return
        below = path.relative_to(root).parts
        current = root
        for name in below:
            current /= name
            if current.is_symlink():
                condition = "it lies below the image root of a label revision"
                self.refuse_link(current, condition)
                return
        if not real.is_file():
            self.fail(path, "no such file")
            return
        held = self.add((*place, *below), real, once=True)
        if held is not None:
            kept = "/".join(held.split("/")[len(place) :])
            self.result.respelled.setdefault(kept, set()).add("/".join(below))

    def listed(self) -> None:
        """Judge each listed file of an outside source after the copies.

        One that is not there is missing. One that no walk and no row copied, such
        as a file that a scan skips, has no place.
        """
        copied = {copy.real for copy in self.result.copies.values()}
        for walk in self.walks:
            declared = walk.declared
            if declared.parts is not None:
                continue
            field_name = f"sources.{declared.kind}.{declared.source.id}.files"
            for entry in declared.source.files:
                path = declared.folder / entry
                real = self.one_spelling(self.real(path))
                error = _unreadable(path)
                if error:
                    missing = Missing(
                        "dataset.yaml", field_name, entry, str(real), error
                    )
                    self.result.missing.append(missing)
                elif (
                    path.is_file()
                    and real not in copied
                    and real not in self.failed
                    and real not in self.left
                    and not self.is_refused(walk.located(path))
                ):
                    self.result.unplaceable.add(str(real))


def gather(
    ds: Dataset,
    declared: Sequence[DeclaredSource],
    dataset: DatasetFiles,
    cells: Sequence[Cell],
) -> Outside:
    """The outside raw files of *ds*, their places and the links that refuse.

    Args:
        ds: The dataset.
        declared: The declared sources, media, tracks, labels, in the declared
            order within a kind.
        dataset: What the walk of the dataset folder found.
        cells: Each cell that names a raw file or a derivative.
    """
    found = _Gather(ds, declared, dataset, cells)
    found.resolve_cells()
    sources = found.source_folders()
    found.note_shared_files()
    found.judge_links()
    found.place(sources)
    found.copy()
    found.revisions()
    found.listed()
    found.note_left_names()
    found.note_left_behind()
    return found.result
