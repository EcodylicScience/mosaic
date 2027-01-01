"""What an export writes, and why it cannot.

:func:`plan_export` reads the manifest from disk, walks the dataset, rewrites in
memory each file that holds a path, and returns the members of the project file with
a report. It reads the dataset and writes nothing.
"""

from __future__ import annotations

import errno
import os
import posixpath
import re
import shlex
import stat
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Final

import yaml
from pandas.errors import ParserError
from pydantic import JsonValue, TypeAdapter

from mosaic.archive_members import plain_name_problem
from mosaic.core.dataset import Dataset, reopen_dataset
from mosaic.core.file_names import folded_name, one_entry, one_file
from mosaic.core.json_value import JsonValue as SplitValue
from mosaic.core.media.imgstore_io import is_imgstore
from mosaic.core.pipeline.graph.model import OpStepSpec
from mosaic.core.pipeline.graph.recipe_store import load_recipe, pipelines_root
from mosaic.core.manifest import (
    MANIFEST_FILENAMES,
    DatasetManifest,
    SourceKind,
    manifest_text,
)
from mosaic.core.pipeline.commit import UncommittedRows, refuse_uncommitted_rows
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.file_digest import listing_digest, output_digest
from mosaic.core.pipeline.graph.driver_lease import (
    DriverLease,
    drivers_root,
    lease_is_live,
    live_step_process,
    read_driver_lease,
)
from mosaic.core.pipeline.graph.rollup import request_rollup
from mosaic.core.pipeline.graph.store import (
    RequestUnreadable,
    load_request,
    request_ids,
)
from mosaic.core.pipeline.markers import process_running_since
from mosaic.core.pipeline.models import (
    DATA_YAML_KINDS,
    YOLO_SPLIT_KEYS,
    yolo_dataset_root,
    yolo_list_entries,
    yolo_split_roots,
)
from mosaic.core.pipeline.preprocess_index import PREPROCESS_KIND
from mosaic.core.pipeline.process_liveness import is_local
from mosaic.core.pipeline.raw_companions import companions_of
from mosaic.core.pipeline.label_series import (
    LABEL_SERIES,
    MANIFEST_FILENAME,
    SERIES_MARKER,
)
from mosaic.core.pipeline.label_series_index import read_revision_manifest
from mosaic.core.pipeline.reserved_folders import RESERVED_FOLDERS, ReservedFolders
from mosaic.core.pipeline.rows_file import index_frame_from_bytes
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.project_file.documents import (
    LINK_TARGET,
    SPELLING_NOTE,
    CopiedIn,
    ExportRefusal,
    IndexUnreadable,
    KeptPath,
    KeptReason,
    LeftOut,
    LeftOutReason,
    PlannedMember,
    Refused,
    Report,
)
from mosaic.core.project_file.left_out import (
    LeftOutRules,
    root_parts,
)
from mosaic.core.project_file.outside import (
    IMAGE_PAYLOAD,
    Cell,
    DatasetFiles,
    LabelImage,
    Missing,
    Outside,
    gather,
    image_paths,
)
from mosaic.core.project_file.path_table import (
    FILE_PATHS,
    GIVEN_PATH_COLUMNS,
    INDEX_PATHS,
    Anchor,
    KeptCell,
    PathField,
    Place,
    placed_in_dataset,
    rewritten,
    yaml_mapping,
    with_output_digests,
)
from mosaic.core.project_file.places import (
    IMPORTED_FOLDER,
    empty_folder_member,
    marker_member,
)
from mosaic.core.project_file.raw_files import DeclaredSource, printable
from mosaic.core.project_file.spellings import mirrored
from mosaic.user_paths import user_path

__all__ = ["ExportPlan", "plan_export", "plan_members"]

_DATASET: Final = "dataset/"

_USERS_NOTE: Final = (
    "Run logs and driver leases name the users and hosts that ran the work."
)

_LEASE_SUFFIX: Final = ".lease.json"

# The model-row columns that name the training data, which may lie outside.
_TRAINING_DATA: Final = ("data_yaml", "data_path")

# The column of an index that names the file that a row was converted from.
_CONVERTED_FROM: Final = "source_abs_path"

# The columns that name a derivative of a raw file, which is copied like one.
_DERIVATIVES: Final = ("analysis_derivative_path", "playback_derivative_path")

# The kind of the file that a cell of each index or document names, when not media.
_CELL_KINDS: Final[Mapping[str, SourceKind]] = {
    "tracks_raw": "tracks",
    "tracks": "tracks",
    "labels_raw": "labels",
    "labels": "labels",
    "empty_sources.json": "labels",
}

# The documents of FILE_PATHS whose raw paths are copied in.
_COPYING_DOCUMENTS: Final = ("run_info.json", "empty_sources.json")

_PROVENANCE_DOCUMENTS: Final = ("config.yaml", "training.json")

_KEPT_REASONS: Final[Mapping[KeptCell, KeptReason]] = {
    "unparsed": "unparsed",
    "other_folder": "outside_provenance",
    "foreign_index": "foreign_index",
}

_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_ITEMS: Final = TypeAdapter(list[object])
_YAML_SUFFIXES: Final = frozenset({".yaml", ".yml"})

# A key as a file spells it: plain or quoted, before a colon that spaces and line
# breaks can precede.
_AFTER_KEY: Final = r"""["']?\s*:"""
_CLASSES_KEY: Final = re.compile(rf"(?<![\w-])(?:names|nc){_AFTER_KEY}")
_SPLIT_KEY: Final = re.compile(rf"(?<![\w-])(?:train|val){_AFTER_KEY}")
# An escape that can spell a key in other letters.
_KEY_ESCAPE: Final = re.compile(r"\\[xuU\r\n]")

_LIST_START: Final = 8192
"""How many bytes of a split list are searched for a NUL, which no list holds."""

_LISTED_IMAGES: Final = 10
"""How many image paths a note names before it counts the rest."""

_SHOWN: Final = 10


@dataclass(frozen=True)
class ExportPlan:
    """What an export of one dataset writes.

    Attributes:
        manifest: The manifest that the plan was made from, as it was on disk.
        members: The ``dataset/`` members, in the order they are written.
        report: The report that the file records.
        refusals: Every reason why the plan found that the dataset cannot be
            exported. An export writes no file unless it is empty, and it can
            still refuse with it empty: the plan knows no target file, so it does
            not check one. The ``export`` command's dry run checks its target
            beside the plan. The plan also takes no lock, so it does not see a job
            that holds the dataset lock, and only the export itself refuses for one.
        files: The number of members.
        bytes: Their size in all.
    """

    manifest: DatasetManifest
    members: tuple[PlannedMember, ...]
    report: Report
    refusals: tuple[Refused, ...]
    files: int
    bytes: int


@dataclass(frozen=True, slots=True)
class _File:
    """One file that the walk found, at the path where it found it."""

    parts: tuple[str, ...]
    path: Path
    status: os.stat_result

    @property
    def name(self) -> str:
        return _DATASET + "/".join(self.parts)


@dataclass(frozen=True, slots=True)
class _Link:
    """A link that leads outside the dataset."""

    target: Path
    parts: tuple[str, ...]
    copied: bool
    folder: bool

    @property
    def order(self) -> tuple[bool, bool]:
        """Sorts the links by which names a path first.

        A copied link comes before a left-out one, and a folder before a single
        file, which a walk may find first.
        """
        return not self.copied, not self.folder


@dataclass
class _Walked:
    """What a walk of the dataset folder found."""

    files: list[_File] = field(default_factory=list[_File])
    raw_links: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])
    linked: list[_Link] = field(default_factory=list["_Link"])
    copied_in: list[CopiedIn] = field(default_factory=list[CopiedIn])
    not_utf8: list[str] = field(default_factory=list[str])
    unreadable: list[str] = field(default_factory=list[str])
    left_out: list[LeftOut] = field(default_factory=list[LeftOut])
    process_state: Counter[str] = field(default_factory=Counter[str])

    def link(
        self, parts: tuple[str, ...], target: Path, *, copied: bool, folder: bool
    ) -> None:
        """Record a link to *target*, which lies outside the dataset."""
        self.linked.append(_Link(target, parts, copied, folder))
        if copied:
            member = _DATASET + "/".join(parts)
            # A name below the dataset is refused when it is not UTF-8. A target
            # is only reported, so it is recorded in a form that can be written.
            source = printable(str(target))
            line = CopiedIn(member=member, source=source, kind=LINK_TARGET)
            self.copied_in.append(line)

    def cannot_read(self, parts: Sequence[str]) -> None:
        self.unreadable.append(printable("/".join(parts)) or ".")

    def leave_out(self, parts: Sequence[str], reason: LeftOutReason) -> None:
        self.left_out.append(LeftOut(path="/".join(parts), reason=reason))


def _encodes(name: str) -> bool:
    try:
        _ = name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _within(parts: tuple[str, ...], folder: tuple[str, ...] | None) -> bool:
    """Whether *parts* lies below *folder*."""
    if folder is None:
        return False
    return len(parts) > len(folder) and parts[: len(folder)] == folder


def _touches(link: tuple[str, ...], folder: tuple[str, ...]) -> bool:
    """Whether *link* is *folder*, lies below it or leads to it."""
    shared = min(len(link), len(folder))
    return link[:shared] == folder[:shared]


def _file_count(entry: os.DirEntry[str]) -> int:
    if not entry.is_dir(follow_symlinks=False):
        return 1
    return sum(len(files) for _, _, files in os.walk(entry.path))


class _Walk:
    """A walk of a dataset folder that follows links.

    A link among raw files is recorded. One that leads to a folder is followed only
    where it is itself a raw folder or a source folder, or an image store.
    """

    def __init__(
        self,
        base: Path,
        rules: LeftOutRules,
        raw: Sequence[tuple[str, ...]],
        folder_links: Sequence[tuple[str, ...]],
        preprocess: tuple[str, ...] | None,
    ) -> None:
        self._base: Path = Path(os.path.realpath(base))
        self._rules: LeftOutRules = rules
        self._raw: Sequence[tuple[str, ...]] = raw
        self._folder_links: frozenset[tuple[str, ...]] = frozenset(folder_links)
        self._preprocess: tuple[str, ...] | None = preprocess
        self.found: _Walked = _Walked()
        self._folder(base, (), frozenset({str(self._base)}))

    def _folder(
        self, path: Path, parts: tuple[str, ...], above: frozenset[str]
    ) -> None:
        # A folder that lists and does not open gives its names and no file.
        if not os.access(path, os.R_OK | os.X_OK):
            self.found.cannot_read(parts)
            return
        with os.scandir(path) as listing:
            entries = sorted(listing, key=lambda entry: entry.name)
        for entry in entries:
            self._entry(entry, (*parts, entry.name), above)

    def _outside_target(self, entry: os.DirEntry[str]) -> Path | None:
        """The target of *entry* when it is a link that leads outside the dataset."""
        if not entry.is_symlink():
            return None
        target = Path(os.path.realpath(entry.path))
        return None if target.is_relative_to(self._base) else target

    def _among_raw(self, parts: tuple[str, ...]) -> bool:
        """Whether a link at *parts* is among raw files, not among media variants."""
        variants = self._preprocess
        if variants is not None and parts[: len(variants)] == variants:
            return False
        return any(_touches(parts, folder) for folder in self._raw)

    def _entry(
        self, entry: os.DirEntry[str], parts: tuple[str, ...], above: frozenset[str]
    ) -> None:
        found = self.found
        pattern = self._rules.pattern(parts, entry.path)
        if pattern is not None:
            count = _file_count(entry)
            # A folder of the user can have such a name, so the report names it.
            folder = entry.is_dir()
            if count and self._rules.named(parts, pattern, folder=folder):
                path = printable("/".join(parts))
                line = LeftOut(path=path, reason="process_state", count=count)
                found.left_out.append(line)
            else:
                found.process_state[pattern] += count
            # A path below it is placed as it is where the folder is no link.
            target = self._outside_target(entry)
            if target is not None:
                found.link(parts, target, copied=False, folder=entry.is_dir())
            return
        if not _encodes(entry.name):
            found.not_utf8.append("/".join(map(printable, parts)))
            return
        is_link = entry.is_symlink()
        target = self._outside_target(entry)
        if is_link and self._among_raw(parts):
            found.raw_links.append(parts)
            if (
                os.path.isdir(entry.path)
                and parts not in self._folder_links
                and not is_imgstore(Path(entry.path))
            ):
                return
        try:
            status = os.stat(entry.path)
        except (FileNotFoundError, NotADirectoryError):
            found.leave_out(parts, "dangling_link")
            return
        except PermissionError:
            found.cannot_read(parts)
            return
        except OSError as error:
            if error.errno != errno.ELOOP:
                raise
            found.leave_out(parts, "looping_link")
            return
        if stat.S_ISDIR(status.st_mode):
            real = os.path.realpath(entry.path)
            # A link to a folder above the dataset holds the dataset.
            if real in above or (is_link and self._base.is_relative_to(real)):
                found.leave_out(parts, "looping_link")
                return
            if target is not None:
                found.link(parts, target, copied=True, folder=True)
            self._folder(Path(entry.path), parts, above | {real})
        elif stat.S_ISREG(status.st_mode):
            # Asks for the permission and reads nothing.
            if not os.access(entry.path, os.R_OK):
                found.cannot_read(parts)
                return
            if target is not None:
                found.link(parts, target, copied=True, folder=False)
            found.files.append(_File(parts, Path(entry.path), status))
        else:
            found.leave_out(parts, "special_file")


@dataclass(frozen=True, slots=True)
class _Named:
    """A cell of an index that names a path inside the dataset.

    Attributes:
        cell: The cell as the dataset holds it.
        placed: The cell as the project file holds it.
        anchor: The folder that a relative ``placed`` is read against.
        series: Whether the index is of a label series.
        left_behind: Whether the file may be one that a tracker wrote, which no
            export copies.
    """

    cell: str
    placed: str
    anchor: Path
    series: bool
    left_behind: bool
    imported: bool = False


def _linked_folders(
    links: Iterable[_Link], base: Path, trackers: Sequence[tuple[str, ...]]
) -> list[tuple[Path, Path]]:
    """The targets through which a path outside the dataset is named inside it.

    A copied link names all that lies below its target. A left-out link names only
    what lies below a tracker root, since no export holds what else is behind it.
    """
    folders: list[tuple[Path, Path]] = []
    for link in sorted(links, key=lambda link: link.order):
        if link.copied:
            folders.append((link.target, base.joinpath(*link.parts)))
            continue
        for root in trackers:
            if root[: len(link.parts)] == link.parts:
                target = link.target.joinpath(*root[len(link.parts) :])
                folders.append((Path(os.path.realpath(target)), base.joinpath(*root)))
            elif link.parts[: len(root)] == root:
                folders.append((link.target, base.joinpath(*link.parts)))
    return folders


def _member_of(
    names: Sequence[str], members: Mapping[str, PlannedMember], parts: tuple[str, ...]
) -> bool:
    """Whether the path of *parts* is a member or a folder of members.

    *names* holds the names of *members*, sorted. The dataset folder is one.
    """
    name = _DATASET + "/".join(parts)
    below = bisect_left(names, f"{name}/")
    return (
        not parts
        or name in members
        or (below < len(names) and names[below].startswith(f"{name}/"))
    )


def _copies(member: PlannedMember, path: Path) -> bool:
    """Whether *member* is a copy of the file at *path*."""
    return member.source is not None and one_file(member.source, path)


def _read_as(member: PlannedMember, names: tuple[str, ...]) -> bool:
    """Whether this disk reads the file of *member* under *names* too.

    *names* lead to the file from a folder above it, spelled as a label file
    spells them.
    """
    if member.source is None or len(names) > len(member.source.parents):
        return False
    other = member.source.parents[len(names) - 1].joinpath(*names)
    return one_file(member.source, other)


def _unplaced(cell: str, _field: PathField) -> str:
    """The place of a file whose paths are cut and not replaced."""
    return cell


def _list_lines(listed: Iterable[str]) -> Iterator[str]:
    """The lines of a split list as a training splits them, one at a time.

    A training drops the whitespace before the first line that holds a name.
    """
    leading = True
    for chunk in listed:
        for line in chunk.splitlines():
            if leading:
                line = line.lstrip()
                leading = not line
            yield line


def _may_be_training_set(text: str) -> bool:
    """Whether parsing *text* can give the keys of a training set.

    Parsing a large file takes seconds and hundreds of megabytes, so a file
    that spells neither kind of key is not parsed. A NUL stands for an encoding
    that this search does not read, such as UTF-16, and leaves it to the parser.
    """
    if "\0" in text or _KEY_ESCAPE.search(text):
        return True
    return bool(_CLASSES_KEY.search(text) and _SPLIT_KEY.search(text))


def _is_preparation(parts: tuple[str, ...], models: tuple[str, ...] | None) -> bool:
    """Whether *parts* is a file of the run folder of an op that writes a data.yaml."""
    return (
        models is not None
        and _within(parts, models)
        and len(parts) == len(models) + 3
        and parts[len(models)] in DATA_YAML_KINDS
    )


def _is_revision_folder(folder: Path) -> bool:
    """Whether *folder* holds the payload of a label revision."""
    return any((folder / s.payload_filename).is_file() for s in LABEL_SERIES.values())


def _copied(file: _File) -> PlannedMember:
    status = file.status
    return PlannedMember(
        name=file.name,
        size=status.st_size,
        source=file.path,
        source_size=status.st_size,
        source_mtime_ns=status.st_mtime_ns,
    )


def _planned(file: _File, content: bytes | None) -> PlannedMember:
    """The member of *file*, with *content* in place of its bytes when given."""
    member = _copied(file)
    if content is None:
        return member
    return PlannedMember(
        name=member.name,
        size=len(content),
        source=member.source,
        source_size=member.source_size,
        source_mtime_ns=member.source_mtime_ns,
        content=content,
    )


def _strings(node: JsonValue, keys: tuple[str, ...]) -> Iterable[tuple[str, str]]:
    """Each text value of a parsed document, with the keys that lead to it."""
    if isinstance(node, str):
        yield ".".join(keys), node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, (*keys, key))
    elif isinstance(node, list):
        for item in node:
            yield from _strings(item, keys)


def _is_absolute(path: str) -> bool:
    return bool(path) and user_path(path).is_absolute()


def _preprocess_links(
    links: Iterable[_Link], variants: tuple[str, ...] | None
) -> list[tuple[Path, tuple[str, ...]]]:
    """Each copied link at or below the media variants, or above them.

    Each is given as the real path of its target and the names of the folder that
    it holds.
    """
    found: list[tuple[Path, tuple[str, ...]]] = []
    for link in links:
        if variants is None or not link.copied:
            continue
        if link.parts[: len(variants)] == variants:
            found.append((link.target, link.parts))
        elif variants[: len(link.parts)] == link.parts:
            target = link.target.joinpath(*variants[len(link.parts) :])
            found.append((Path(os.path.realpath(target)), variants))
    return found


def _held_below(names: Iterable[str], folder: str, base: Path) -> bool:
    """Whether a name of *names* lies below *folder*, spelled as the disk reads it."""
    count = folder.count("/") + 1
    disk = base.joinpath(*folder.removeprefix(_DATASET).split("/"))
    for name in names:
        parts = name.split("/")
        head = "/".join(parts[:count])
        if len(parts) <= count or folded_name(head) != folded_name(folder):
            continue
        if head == folder or one_file(base / head.removeprefix(_DATASET), disk):
            return True
    return False


def _one_name(
    members: Mapping[str, PlannedMember], folders: Mapping[str, Path]
) -> set[str]:
    """The paths that an import on this computer would write to one name.

    Each member and each folder above it is compared as an import's disk compares
    them, and refused where this disk holds both spellings as one file or folder.

    Args:
        members: The planned members by name.
        folders: The disk folders that names without a file stand for.
    """
    seen: dict[str, dict[str, Path]] = {}
    found: list[tuple[str, Path]] = list(folders.items())
    for name, member in members.items():
        if member.source is not None:
            parts = tuple(name.split("/"))
            found.extend(
                ("/".join(parts[:end]), disk)
                for end, disk in mirrored(parts, member.source)
            )
    for name, disk in found:
        _ = seen.setdefault(folded_name(name), {}).setdefault(name, disk)
    torn: set[str] = set()
    for spellings in seen.values():
        disks = list(spellings.values())
        for position, first in enumerate(disks):
            for second in disks[position + 1 :]:
                if one_entry(first, second):
                    torn.update((str(first), str(second)))
    return torn


def _refused_spellings(lead: str, paths: set[str]) -> Refused:
    """The refusal of *paths*, some of which are two spellings of one name."""
    # Composed and decomposed letters look the same in print.
    if len({unicodedata.normalize("NFC", path) for path in paths}) < len(paths):
        lead = f"{lead}. Some of them differ only in Unicode form, so they look alike"
    return _refused("outside_files", lead, paths)


def _add_copies(planner: _Planner, outside: Outside) -> tuple[list[str], list[str]]:
    """Plan each file that *outside* copies in, and the marker of its folder.

    Returns:
        The names of the members added, in order, and the names that are not UTF-8.
    """
    added: list[str] = []
    unnamed: list[str] = []
    for below, copy in sorted(outside.copies.items()):
        if not _encodes(below):
            unnamed.append(printable(below))
            continue
        name = _DATASET + below
        status = copy.status
        planner.members[name] = PlannedMember(
            name=name,
            size=status.st_size if copy.content is None else len(copy.content),
            source=copy.real,
            source_size=status.st_size,
            source_mtime_ns=status.st_mtime_ns,
            content=copy.content,
        )
        planner.copied_in.append(
            CopiedIn(member=name, source=printable(str(copy.real)), kind=copy.parts[1])
        )
        added.append(name)
    # A scan of the import finds the folder of each source, also one with no file.
    inside = {
        declared.parts
        for declared in planner.declared
        if declared.parts and not declared.series and declared.folder.is_dir()
    }
    for parts in sorted(inside | set(outside.source_parts.values())):
        folder = _DATASET + "/".join(parts)
        if not _held_below(planner.members, folder, outside.base):
            member = empty_folder_member(folder)
            planner.members[member.name] = member
            added.append(member.name)
    if added:
        marker = marker_member("imported")
        if marker.name not in planner.members:
            planner.members[marker.name] = marker
            added.append(marker.name)
    return added, unnamed


class _Planner:
    """One call of :func:`plan_members`."""

    def __init__(self, ds: Dataset) -> None:
        self._ds: Dataset = ds
        self._base: Path = ds.base_dir
        self.linked: list[tuple[Path, Path]] = []
        self.trackers: list[tuple[str, ...]] = [
            parts for key in TRACKING_ROOTS if (parts := root_parts(ds, key))
        ]
        self.named: dict[_Named, None] = {}
        self.members: dict[str, PlannedMember] = {}
        self.kept: dict[KeptPath, None] = {}
        self.outside_files: set[str] = set()
        self.outside_revision: set[str] = set()
        self.label_images: list[LabelImage] = []
        self.linked_images: set[str] = set()
        # Images that an import would read from another place, and images that
        # only an import finds.
        self.moved_images: set[str] = set()
        self.found_images: set[str] = set()
        self.respelled: dict[str, set[str]] = {}
        # The folder that no export copies, for each label image that lies in it.
        self.left_images: dict[str, str] = {}
        self.unsafe_images: set[str] = set()
        # The folder that no export copies, for each cell that names a file in it.
        self.left_folders: dict[str, str] = {}
        # Each cell whose own name no export copies.
        self.left_names: set[str] = set()
        self.declared: list[DeclaredSource] = []
        self.raw: list[tuple[str, ...]] = []
        self.outside: Outside | None = None
        self.renamed_rows: set[str] = set()
        self.yaml_notes: list[str] = []
        self.split_lists: set[Path] = set()
        self.lost: dict[str, str] = {}
        self.copied_in: list[CopiedIn] = []

    # -- paths ---------------------------------------------------------------

    def keep(self, file: str, name: str, path: str, reason: KeptReason) -> None:
        entry = KeptPath(file=file, field=name, path=path, reason=reason)
        self.kept[entry] = None

    def _leaves(self, path: str, anchor: Path) -> bool:
        """Whether *path*, relative to *anchor*, leads out of the dataset."""
        return not Path(os.path.normpath(anchor / path)).is_relative_to(self._base)

    def _anchor(self, anchor: Anchor, file: Path) -> Path:
        """The folder of *anchor* as the dataset spells it."""
        match anchor:
            case "dataset":
                return self._base
            case "media":
                return self._base / user_path(self._ds.roots.get("media", ""))
            case "source":
                root = self._ds.roots.get(self._ds.resolve_media_root(), "")
                return self._base / user_path(root)
            case "folder":
                return file.parent

    def _anchor_parts(self, anchor: Anchor, file: _File) -> tuple[str, ...] | None:
        """The names that lead to the folder of *anchor* in the project file."""
        match anchor:
            case "dataset":
                return ()
            case "media":
                return root_parts(self._ds, "media")
            case "source":
                return root_parts(self._ds, self._ds.resolve_media_root())
            case "folder":
                return file.parts[:-1]

    def _imported(self, cell: str, field: PathField, file: _File) -> str | None:
        """The cell that names the new place of its file, or ``None`` to keep it."""
        if self.outside is None or field.form == "manifest_file":
            return None
        parts = self.outside.renamed(field, cell)
        anchor = self._anchor_parts(field.anchor, file)
        if parts is None or anchor is None:
            return None
        return posixpath.relpath("/".join(parts), "/".join(anchor) or ".")

    def _series_member(self, cell: str, file: _File) -> str | None:
        """The cell of a label series whose file has another path in the export."""
        if self.outside is None:
            return None
        key = ("dataset", cell)
        real = self.outside.reals.get(key)
        if real is None or key in self.outside.gone:
            return None
        parts = self.outside.places.member(real)
        inside = real.is_relative_to(self.outside.base)
        if parts is None or (
            inside
            and (
                parts[:1] == (IMPORTED_FOLDER,)
                or real.relative_to(self.outside.base).parts == parts
            )
        ):
            return None
        return posixpath.join(*parts)

    def _recording(
        self,
        file: _File,
        outside: Callable[[PathField, str], None],
        inside: Callable[[PathField, str, str, bool], None] | None,
        *,
        series: bool = False,
    ) -> Place:
        """:func:`placed_in_dataset`, telling *outside* each path that leaves.

        A cell whose file the export copies elsewhere names it there. *inside* is
        told of each path in the dataset, as it is, as it is placed and whether
        it was renamed.
        """
        inner = placed_in_dataset(self._ds, file.path, self.linked)

        def place(cell: str, field: PathField) -> str:
            if series:
                renamed = self._series_member(cell, file)
            else:
                renamed = self._imported(cell, field, file)
            if renamed is not None:
                if inside is not None:
                    inside(field, cell, renamed, True)
                return renamed
            if self.outside is not None and (field.anchor, cell) in self.outside.gone:
                return inner(cell, field)
            placed = inner(cell, field)
            if field.form != "manifest_file" and (
                _is_absolute(placed)
                or self._leaves(placed, self._anchor(field.anchor, file.path))
            ):
                outside(field, cell)
            elif inside is not None:
                inside(field, cell, placed, False)
            return placed

        return place

    def _rewritten(
        self,
        file: _File,
        content: bytes,
        fields: Sequence[PathField],
        outside: Callable[[PathField, str], None],
        inside: Callable[[PathField, str, str, bool], None] | None = None,
        *,
        series: bool = False,
    ) -> bytes | None:
        relative = "/".join(file.parts)

        def kept(field: PathField, cell: str, why: KeptCell) -> None:
            self.keep(relative, field.name, cell, _KEPT_REASONS[why])

        place = self._recording(file, outside, inside, series=series)
        return rewritten(file.path, content, fields, place, kept=kept)

    # -- files ---------------------------------------------------------------

    def document(self, file: _File, name: str) -> None:
        """Plan a file of :data:`FILE_PATHS`."""
        relative = "/".join(file.parts)

        def outside(field: PathField, path: str) -> None:
            # Only the images of a keypoint payload are read against an image root.
            if (
                name == MANIFEST_FILENAME
                and (file.path.parent / IMAGE_PAYLOAD).is_file()
            ):
                self.outside_revision.add(relative)
            else:
                self.keep(relative, field.name, path, "outside_provenance")

        content = file.path.read_bytes()
        new = self._rewritten(file, content, FILE_PATHS[name], outside)
        self.members[file.name] = _planned(file, new)

    # -- training sets -------------------------------------------------------

    def yaml_document(self, file: _File) -> None:
        """Plan a user's YAML file: a training set as a ``data.yaml``, any other
        byte for byte.

        A training set is a mapping with ``names`` or ``nc``, and with ``train``
        or ``val``.
        """
        text = file.path.read_text(encoding="utf-8", errors="ignore")
        declared = yaml_mapping(text) if _may_be_training_set(text) else None
        if (
            declared is not None
            and ("names" in declared or "nc" in declared)
            and ("train" in declared or "val" in declared)
        ):
            self.data_yaml(file, prepared=False, raw=False)
        else:
            self.members[file.name] = _copied(file)

    def data_yaml(self, file: _File, *, prepared: bool, raw: bool) -> None:
        """Plan a training set's YAML, and list the absolute paths that it keeps.

        A ``path`` that names the folder of the file is removed for a training to
        read the copy. A raw file is copied as it is, unless *prepared* says that
        mosaic wrote it.
        """
        relative = "/".join(file.parts)

        def kept(field: PathField, cell: str, why: KeptCell) -> None:
            # Of a user's file only an unread whole is listed here. The paths it
            # keeps are listed below, where a relative one is not among them.
            if prepared or not cell:
                self.keep(relative, field.name, cell, _KEPT_REASONS[why])

        content = file.path.read_bytes()
        new = None
        if prepared or not raw:
            fields = FILE_PATHS["data.yaml"]
            new = rewritten(file.path, content, fields, _unplaced, kept=kept)
        self.members[file.name] = _planned(file, new)
        if new is not None and not prepared:
            note = (
                f"`{relative}`: the `path:` line is removed, because it named the "
                "folder of the file in the exported dataset"
            )
            self.yaml_notes.append(note)
        self._split_paths(file, content if new is None else new)

    def _split_paths(self, file: _File, content: bytes) -> None:
        """List the absolute paths of a training set, and note what leads back.

        A path leads back when a training from the copy would read it in the
        exported dataset: an absolute one into that dataset, or a relative one
        that leaves the dataset and returns by the name of its folder. A split
        list is read for such lines.
        """
        # As a training reads it.
        declared = yaml_mapping(content.decode("utf-8", errors="ignore"))
        if declared is None:
            return
        relative = "/".join(file.parts)
        values: dict[str, list[str]] = {}
        for key in ("path", *YOLO_SPLIT_KEYS):
            value = declared.get(key)
            listed = (
                _ITEMS.validate_python(value) if isinstance(value, list) else [value]
            )
            values[key] = [item for item in listed if isinstance(item, str) and item]
            for item in values[key]:
                if Path(item).is_absolute():
                    self.keep(relative, key, item, "outside_provenance")

        path = declared.get("path")
        root = yolo_dataset_root(file.path.parent, path)
        # The root as it is spelled from the folder of the file.
        spelled = path if isinstance(path, str) else ""
        folder = file.parts[:-1]
        leading: dict[str, None] = {}
        for key, items in values.items():
            for item in items:
                if key == "path":
                    target, spelling = root, item
                else:
                    target, spelling = root / item, os.path.join(spelled, item)
                if not self._leads_back(folder, target, spelling):
                    continue
                # A relative split below an absolute root is the root's doing.
                if key != "path" and not Path(item).is_absolute():
                    if Path(spelled).is_absolute():
                        leading[f"path: {spelled}"] = None
                        continue
                leading[f"{key}: {item}"] = None
        if leading:
            self._note_leading(relative, list(leading))

        for key in YOLO_SPLIT_KEYS:
            value = declared.get(key)
            split: SplitValue = (
                value if isinstance(value, str) else list[SplitValue](values[key])
            )
            try:
                targets = yolo_split_roots(split, root)
            except (OSError, ValueError, RuntimeError):
                continue
            # A split that is a file is read as a list, whatever its name.
            for target in targets:
                self._split_list(target)

    def _split_list(self, listing: Path) -> None:
        """Note the split list *listing* when a line of it leads back."""
        # A pipe would block the read, and a list is named by many training sets.
        if listing in self.split_lists or not os.path.isfile(listing):
            return
        self.split_lists.add(listing)
        parts = self._dataset_parts(listing)
        folder = None if parts is None else parts[:-1]
        judged: set[Path] = set()
        try:
            with listing.open("rb") as start:
                if b"\0" in start.read(_LIST_START):
                    return
            with listing.open(encoding="utf-8", errors="ignore") as listed:
                for line, image in yolo_list_entries(listing, _list_lines(listed)):
                    # Any other line is read from the working directory.
                    if not (line.startswith("./") or image.is_absolute()):
                        continue
                    # The images of one folder, spelled one way, lead back together.
                    spelled = Path(line).parent
                    if spelled in judged:
                        continue
                    judged.add(spelled)
                    if self._leads_back(folder, image.parent, line):
                        name = str(listing) if parts is None else "/".join(parts)
                        self._note_leading(name, [line])
                        return
        except OSError:
            return

    def _dataset_parts(self, path: Path) -> tuple[str, ...] | None:
        """The parts of the real path *path* in the dataset, ``None`` outside it."""
        base = Path(os.path.realpath(self._base))
        if path.is_relative_to(base):
            return path.relative_to(base).parts
        for target, link in self.linked:
            if path.is_relative_to(target):
                return (link / path.relative_to(target)).relative_to(base).parts
        return None

    def _note_leading(self, name: str, spellings: Sequence[str]) -> None:
        named = ", ".join(f"`{spelling}`" for spelling in spellings)
        note = (
            f"`{name}` keeps {named}, which leads into the exported dataset. "
            "A training on it in the copy reads the images there and deletes "
            "their label caches, for as long as that dataset is there"
        )
        self.yaml_notes.append(note)

    def _leads_back(
        self, folder: tuple[str, ...] | None, target: Path, spelling: str
    ) -> bool:
        """Whether *target* is in this dataset however the copy is placed.

        Args:
            folder: The parts of the folder of the file that spells *target*,
                ``None`` for a file that is not copied.
            target: The place that the file names.
            spelling: The place as the file spells it.
        """
        if folder is not None and not Path(spelling).is_absolute():
            inside = os.path.normpath(os.path.join(".", *folder, spelling))
            if Path(inside).parts[:1] != ("..",):
                return False
        try:
            real = Path(os.path.realpath(target))
        except ValueError:  # a NUL names no place
            return False
        written = Path(os.path.normpath(target))
        roots = [self._base, *(linked for linked, _ in self.linked)]
        # By the file system: a disk can read two spellings as one folder.
        return any(
            one_file(place, root)
            for place in (real, *real.parents, written, *written.parents)
            for root in roots
        )

    # -- other files ---------------------------------------------------------

    def provenance(self, file: _File) -> None:
        """Plan a file that a tool wrote, and list the absolute paths in it."""
        relative = "/".join(file.parts)
        if file.path.suffix == ".cache":
            # A label cache is not read. It holds the image paths of this dataset.
            self.keep(relative, "", str(self._base), "outside_provenance")
        else:
            try:
                text = file.path.read_text(encoding="utf-8")
                document = (
                    _JSON.validate_json(text)
                    if file.path.suffix == ".json"
                    else _JSON.validate_python(yaml.safe_load(text))
                )
            except (ValueError, yaml.YAMLError):
                self.keep(relative, "", "", "unparsed")
            else:
                for keys, value in _strings(document, ()):
                    if _is_absolute(value):
                        self.keep(relative, keys, value, "outside_provenance")
        self.members[file.name] = _copied(file)

    def index(self, file: _File, root: str, *, series: bool) -> None:
        """Plan the index *file* of the root key *root*."""
        relative = "/".join(file.parts)

        def outside(field: PathField, path: str) -> None:
            if root == "models" and field.name in _TRAINING_DATA:
                self.keep(relative, field.name, path, "outside_provenance")
            elif series:
                self.outside_revision.add(path)
            else:
                self.outside_files.add(path)

        def inside(field: PathField, cell: str, placed: str, renamed: bool) -> None:
            left_behind = field.name == _CONVERTED_FROM or (
                root == "models" and field.name in _TRAINING_DATA
            )
            anchor = self._anchor(field.anchor, file.path)
            if renamed:
                parts = self._anchor_parts(field.anchor, file) or ()
                anchor = self._base.joinpath(*parts)
                # A tracks or labels composition takes the name of the cell.
                if (
                    root in ("tracks_raw", "labels_raw")
                    and field.name == "abs_path"
                    and Path(placed).name != user_path(cell).name
                ):
                    self.renamed_rows.add(cell)
            named = _Named(cell, placed, anchor, series, left_behind, renamed)
            self.named[named] = None

        content = file.path.read_bytes()
        if not content.strip():
            self.members[file.name] = _copied(file)
            return
        new = self._rewritten(
            file, content, INDEX_PATHS[root], outside, inside, series=series
        )
        current = content if new is None else new
        self._given(relative, root, current)
        digests = self._folder_digests(current)
        if digests:
            updated = with_output_digests(current, digests)
            new = current if updated is None else updated
        self.members[file.name] = _planned(file, new)

    def _given(self, relative: str, root: str, content: bytes) -> None:
        """List the absolute paths of the columns that record what a user gave."""
        columns = GIVEN_PATH_COLUMNS.get(root, ())
        if not columns:
            return
        frame = index_frame_from_bytes(content)
        for column in columns:
            if column not in frame.columns:
                continue
            for cell in (str(value) for value in frame[column]):
                values: Iterable[tuple[str, str]] = [("", cell)]
                if cell.startswith(("{", "[")):
                    try:
                        values = list(_strings(_JSON.validate_json(cell), ()))
                    except ValueError:
                        self.keep(relative, column, cell, "unparsed")
                for keys, value in values:
                    if _is_absolute(value):
                        name = f"{column}.{keys}" if keys else column
                        self.keep(relative, name, value, "outside_provenance")

    def _folder_digests(self, content: bytes) -> dict[str, str]:
        """The new ``output_digest`` of each row whose folder changes in the file.

        Only a row whose recorded digest matched the folder gets one, so that a
        folder that differed before still differs.
        """
        frame = index_frame_from_bytes(content)
        if "abs_path" not in frame.columns or "output_digest" not in frame.columns:
            return {}
        names = sorted(self.members)
        digests: dict[str, str] = {}
        for cell, recorded in zip(frame["abs_path"], frame["output_digest"]):
            path, digest = str(cell), str(recorded)
            if not path or not digest or _is_absolute(path):
                continue
            folder = self._ds.resolve_path(path)
            if not folder.is_dir() or output_digest(folder) != digest:
                continue
            prefix = f"{_DATASET}{Path(os.path.normpath(path)).as_posix()}/"
            below: list[tuple[str, int]] = []
            for name in names[bisect_left(names, prefix) :]:
                if not name.startswith(prefix):
                    break
                below.append((name.removeprefix(prefix), self.members[name].size))
            planned = listing_digest(below)
            if planned != digest:
                digests[path] = planned
        return digests

    def manifest(self, file: _File, manifest: DatasetManifest) -> None:
        """Plan the manifest, with its roots and source paths relative."""
        place = placed_in_dataset(self._ds, file.path)
        # A root or a source that leads outside is refused, not named through a link.
        path_field = PathField("path", raw=True)

        def relative(path: str) -> str:
            return place(path, path_field) if path else path

        sources = manifest.sources
        for kind in ("media", "tracks", "labels"):
            moved = self.outside.source_parts if self.outside else {}
            sources = sources.with_kind(
                kind,
                [
                    source.model_copy(
                        update={
                            "path": "/".join(moved[kind, source.id])
                            if (kind, source.id) in moved
                            else relative(source.path)
                        }
                    )
                    for source in manifest.sources.of_kind(kind)
                ],
            )

        def root_of(key: str, value: str) -> str:
            placed = relative(value)
            # A root that steps above the dataset and back in by the name of its
            # folder leaves a copy under another name, which an import refuses.
            if placed and Path(os.path.normpath(placed)).parts[:1] == ("..",):
                parts = root_parts(self._ds, key)
                if parts is not None:
                    return "/".join(parts) or "."
            return placed

        roots = {key: root_of(key, value) for key, value in manifest.roots.items()}
        placed = manifest.model_copy(update={"roots": roots, "sources": sources})
        text = manifest_text(placed, as_json=file.path.suffix.lower() == ".json")
        self.members[file.name] = _planned(file, text.encode("utf-8"))

    def refuse_lost(self) -> None:
        """Record as outside each cell whose file the project file does not hold.

        Every path that an index names inside the dataset must be a member or a
        folder of members, or name nothing on disk. An empty folder holds nothing to
        copy. A file that a tracker wrote may stay behind, where the column records
        what a row was made from.
        """
        names = sorted(self.members)
        for named in self.named:
            held = named.anchor / user_path(named.placed)
            parts = Path(os.path.normpath(held)).relative_to(self._base).parts
            if _member_of(names, self.members, parts):
                continue
            if named.imported:
                self.lost[named.cell] = _DATASET + "/".join(parts)
                continue
            if named.left_behind and any(
                parts[: len(root)] == root for root in self.trackers
            ):
                continue
            if not held.exists() or (held.is_dir() and not any(held.iterdir())):
                continue
            found = self.outside_revision if named.series else self.outside_files
            found.add(named.cell)
            folder = self._left_folder(parts)
            if folder is not None:
                self.left_folders[named.cell] = folder
            elif LeftOutRules.of(self._ds).matched(parts, held) is not None:
                self.left_names.add(named.cell)

    def _left_folder(self, parts: tuple[str, ...]) -> str | None:
        """The folder above *parts* that no export copies, if one does."""
        matched = LeftOutRules.of(self._ds).matched(parts)
        if matched is None or len(matched[0]) == len(parts):
            return None
        return "/".join(matched[0])

    def images(self, file: _File) -> None:
        """Plan the payload of a keypoint revision, which is copied as it is.

        The images that it names are judged by :meth:`judge_images`, once every
        member is planned.
        """
        self.members[file.name] = _copied(file)
        relative = "/".join(file.parts)
        paths = image_paths(file.path)
        if paths is None:
            self.keep(relative, "", "", "unparsed")
            return
        try:
            recorded = read_revision_manifest(file.path).image_root
        except (OSError, ValueError):
            root = None
        else:
            # As a reader of the revision resolves it: through the links.
            root = Path(os.path.realpath(file.path.parent / (recorded or ".")))
        for path in paths:
            self.label_images.append(LabelImage(relative, path, root, outside=False))

    def judge_images(self, images: Iterable[LabelImage]) -> None:
        """Refuse or list each image path that an import would not find.

        A payload is never rewritten, so an absolute path of it keeps naming the
        original. One that names storage that the dataset reaches through a link
        is refused. Any other is listed, or not copied for a revision from
        outside. A relative path is judged by :meth:`_judge_relative`.
        """
        names = sorted(self.members)
        by_folded = {folded_name(name): name for name in names}
        roots: dict[str, Path | None] = {}
        for image in images:
            if _is_absolute(image.path):
                real = Path(os.path.realpath(self._ds.resolve_path(image.path)))
                if any(real.is_relative_to(target) for target, _ in self.linked):
                    self.linked_images.add(image.path)
                elif image.outside:
                    self.unsafe_images.add(image.path)
                else:
                    self.keep(
                        image.payload, "frames.image", image.path, "label_payload"
                    )
            elif image.root is not None:
                if image.payload not in roots:
                    roots[image.payload] = self._imported_root(image.payload)
                exported = roots[image.payload] or image.root
                self._judge_relative(image, image.root, exported, names, by_folded)

    def _imported_root(self, payload: str) -> Path | None:
        """The image root that an import reads for *payload*, in this dataset.

        The manifest is read as the project file holds it, from its own place,
        where a link of the dataset is a plain folder. ``None`` if the project
        file holds no manifest beside the payload.
        """
        folder = PurePosixPath(_DATASET + payload).parent
        member = self.members.get((folder / MANIFEST_FILENAME).as_posix())
        if member is None:
            return None
        content = member.content
        if content is None and member.source is not None:
            content = member.source.read_bytes()
        if content is None:
            return None
        document = _JSON.validate_json(content)
        recorded = document.get("image_root") if isinstance(document, dict) else None
        below = folder.as_posix().removeprefix(_DATASET)
        root = recorded if isinstance(recorded, str) else "."
        return Path(os.path.normpath(self._base / below / root))

    def _judge_relative(
        self,
        image: LabelImage,
        root: Path,
        exported: Path,
        names: Sequence[str],
        by_folded: Mapping[str, str],
    ) -> None:
        """Refuse or report *image*, a relative path that is read against *root*.

        An import reads it against *exported*, and must read the same file there
        as the dataset does, or none where the dataset reads none.
        """
        original = root / image.path
        found = original.exists()
        held = Path(os.path.normpath(exported / image.path))
        if held.is_relative_to(self._base):
            parts = held.relative_to(self._base).parts
            name = _DATASET + "/".join(parts)
            member = self.members.get(name)
            if member is not None:
                if not found:
                    self.found_images.add(image.path)
                elif not _copies(member, original):
                    self.moved_images.add(str(original))
                return
            if _member_of(names, self.members, parts):
                return
            other = by_folded.get(folded_name(name))
            if other is not None and _copies(self.members[other], original):
                # Held under the spelling of the disk, and not under this one.
                kept = other.split("/")[-len(Path(image.path).parts) :]
                self.respelled.setdefault("/".join(kept), set()).add(image.path)
                return
            if not found and other is not None:
                spelled = len(Path(image.path).parts)
                if _read_as(self.members[other], held.parts[-spelled:]):
                    self.found_images.add(image.path)
                    return
        if not found:
            return
        # The same folder, reached by the real path of the dataset.
        same = Path(os.path.realpath(self._base)) / os.path.relpath(
            exported, self._base
        )
        if root != Path(os.path.normpath(same)):
            self.moved_images.add(str(original))
            return
        self.outside_revision.add(image.path)
        if held.is_relative_to(self._base):
            folder = self._left_folder(held.relative_to(self._base).parts)
            if folder is not None:
                self.left_images[image.path] = folder

    def image_notes(self) -> list[str]:
        """What the report says about the images that label files name."""
        notes: list[str] = []
        for kept, others in sorted(self.respelled.items()):
            spellings = ", ".join(f"`{other}`" for other in sorted(others))
            note = (
                f"{SPELLING_NOTE} `{kept}` and {spellings}, which differ "
                "by case or Unicode form. The project file holds it once, as "
                f"`{kept}`, so a computer that tells the spellings apart does not "
                "find it under another one"
            )
            notes.append(note)
        if self.found_images:
            count = len(self.found_images)
            first = sorted(self.found_images)[:_LISTED_IMAGES]
            listed = ", ".join(f"`{path}`" for path in first)
            if count > len(first):
                listed = f"{listed} and {count - len(first)} more"
            note = (
                f"The dataset finds no image for {count} label image paths, but an "
                f"import finds a file of that name: {listed}"
            )
            notes.append(note)
        return notes

    # -- what the dataset declares -------------------------------------------

    def declared_folder(self, path: str) -> tuple[str, ...] | None:
        """The names that lead to a declared folder, or ``None`` outside."""
        spelled = Path(os.path.normpath(self._base / user_path(path)))
        if not spelled.is_relative_to(self._base):
            spelled = self._ds.resolve_path(spelled).resolve()
        if not spelled.is_relative_to(self._base):
            return None
        return spelled.relative_to(self._base).parts

    def raw_folders(self) -> list[tuple[str, ...]]:
        """The raw folders and source folders inside the dataset.

        The raw folders are also kept in :attr:`raw` and each declared source in
        :attr:`declared`. A root outside the dataset is recorded as outside.
        """
        ds = self._ds
        raw: list[tuple[str, ...]] = []
        for key in ("media_raw", "tracks_raw", "labels_raw", ds.resolve_media_root()):
            parts = root_parts(ds, key)
            if parts is not None:
                raw.append(parts)
        self.raw = list(raw)
        for key in ds.roots:
            if ds.has_root(key) and root_parts(ds, key) is None:
                self.outside_files.add(str(ds.get_root(key)))
        for kind in ("media", "tracks", "labels"):
            for source in ds.manifest.sources.of_kind(kind):
                parts = self.declared_folder(source.path)
                folder = ds.resolve_source_path(source)
                declared = DeclaredSource(source, folder, parts)
                self.declared.append(declared)
                if parts is not None:
                    raw.append(parts)
        return raw

    # -- outside files -------------------------------------------------------

    def cells(
        self,
        documents: Sequence[tuple[_File, str]],
        indexes: Sequence[tuple[_File, str, bool]],
    ) -> list[Cell]:
        """Each cell that names a raw file or a derivative, to be copied in."""
        found: list[Cell] = []
        for file, name in documents:
            if name in _COPYING_DOCUMENTS:
                self._document_cells(file, name, found)
        # Every index is parsed here first.
        for file, root, series in indexes:
            try:
                self._index_cells(file, root, series, found)
            except (ParserError, UnicodeDecodeError) as error:
                raise IndexUnreadable("/".join(file.parts), str(error)) from error
        return found

    def _document_cells(self, file: _File, name: str, found: list[Cell]) -> None:
        kind: SourceKind = _CELL_KINDS.get(name, "media")
        relative = "/".join(file.parts)

        def place(cell: str, field: PathField) -> str:
            if field.raw and field.form != "manifest_file":
                found.append(
                    Cell(relative, file.path.parent, field, cell, kind, row=False)
                )
            return cell

        _ = rewritten(file.path, file.path.read_bytes(), FILE_PATHS[name], place)

    def _index_cells(
        self, file: _File, root: str, series: bool, found: list[Cell]
    ) -> None:
        content = file.path.read_bytes()
        if not content.strip():
            return
        kind: SourceKind = _CELL_KINDS.get(root, "media")
        relative = "/".join(file.parts)
        rows: dict[str, tuple[str, tuple[str, ...]]] = {}
        if root == "tracks_raw":
            frame = index_frame_from_bytes(content)
            for record in frame.to_dict(orient="records"):
                row = {str(key): str(value) for key, value in record.items()}
                names = tuple(entry.name for entry in companions_of(row))
                rows[row.get("abs_path", "")] = (row.get("src_format", ""), names)
        inner = placed_in_dataset(self._ds, file.path, self.linked)

        def place(cell: str, field: PathField) -> str:
            copied = (
                field.raw
                or field.name in _DERIVATIVES
                or field.name == _CONVERTED_FROM
                or (root == "preprocess" and field.name == "abs_path")
            )
            if not copied or (
                field.name == _CONVERTED_FROM
                and self._in_tracker_root(inner(cell, field))
            ):
                return cell
            src_format, names = "", ()
            if field.name == "abs_path":
                src_format, names = rows.get(cell, ("", ()))
            found.append(
                Cell(
                    relative,
                    file.path.parent,
                    field,
                    cell,
                    kind,
                    row=True,
                    src_format=src_format,
                    companions=names,
                    series=series,
                )
            )
            return cell

        _ = rewritten(file.path, content, INDEX_PATHS[root], place)

    def _in_tracker_root(self, placed: str) -> bool:
        """Whether a placed cell names a file below a tracker root."""
        if _is_absolute(placed):
            return False
        parts = Path(os.path.normpath(placed)).parts
        return any(parts[: len(root)] == root for root in self.trackers)


def _driver_runs_here(lease: DriverLease) -> bool:
    """Whether the driver that *lease* names still runs on this host.

    A driver that runs its steps in its own process does not count by its process,
    which can be a notebook that idles after a run it did not finish.
    """
    return (
        not lease.in_process
        and is_local(lease.host, lease.pid_ns)
        and process_running_since(lease.pid, lease.started_at)
    )


def _running_jobs(base: Path) -> list[tuple[str, str]]:
    """Each request that a process still works on, and what that process is.

    A driver counts while its lease is live, and on this host for as long as its
    process runs, however old the lease, unless it runs its steps in its own
    process. A step or a cleanup counts while it reads ``alive``, also without a
    driver: a step outlives a driver that is killed. One that cannot be judged from
    here does not count.
    """
    found: dict[str, str] = {}
    for path in drivers_root(base).glob(f"*{_LEASE_SUFFIX}"):
        request_id = path.name.removesuffix(_LEASE_SUFFIX)
        lease = read_driver_lease(base, request_id)
        if lease is not None and (lease_is_live(lease) or _driver_runs_here(lease)):
            found[request_id] = f"request {request_id} is driven on host {lease.host}"
    for request_id in request_ids(base):
        if request_id in found:
            continue
        try:
            request = load_request(base, request_id)
        except RequestUnreadable:
            continue
        rollup = request_rollup(base, request)
        lease = read_driver_lease(base, request_id)
        for attempt in (*rollup.steps, rollup.cleanup):
            if attempt is None:
                continue
            # One attempt at a time: the first that may run can be one that cannot
            # be judged, before one that is alive.
            process = live_step_process(replace(rollup, steps=(attempt,)), lease)
            if process is not None and process.liveness == "alive":
                # A cleanup's attempt has no step id.
                what = f"step {process.step_id!r}" if process.step_id else "the cleanup"
                found[request_id] = (
                    f"{what} of request {request_id} runs on "
                    f"host {process.host} as pid {process.pid}"
                )
                break
    return sorted(found.items())


def uncommitted_rows_message(error: UncommittedRows) -> str:
    """Why rows that are not committed refuse an export, with the commands for them."""
    parts: list[str] = []
    if error.commands:
        lines = "\n".join(f"  {command}" for command in error.commands)
        parts.append(
            "Rows of an attempt are not committed. Commit each batch, then export "
            f"again:\n{lines}"
        )
    if error.finished_commands:
        lines = "\n".join(f"  {command}" for command in error.finished_commands)
        parts.append(
            "A commit ended without some rows files, and no commit applies them. Run "
            "that work again under a new batch, then leave the files out:\n"
            f"{lines}"
        )
    return "\n".join(parts)


def _lies_in(declared: DeclaredSource, name: str) -> bool:
    """Whether the folder or a listed file of a source lies in *name*."""
    parts = declared.parts
    if parts is None:
        return False
    listed = ((*parts, *Path(entry).parts) for entry in declared.source.files)
    return any(path[:1] == (name,) for path in (parts, *listed))


def _unmarked_folders(
    base: Path, manifest: Path, declared: Sequence[DeclaredSource]
) -> Iterable[Refused]:
    """Refuse each name of :data:`RESERVED_FOLDERS` that no export added.

    A scan finds no file after a rename for a source whose folder or listed files
    lie there, so the refusal gives the commands that move the source.
    """
    marked = ReservedFolders(base)
    for name in RESERVED_FOLDERS:
        if not os.path.lexists(base / name) or marked.contains(base / name):
            continue
        lead = f"`{name}` is a name that an export uses"
        commands = [
            f"  mosaic sources remove -m {shlex.quote(str(manifest))} "
            f"--kind {item.kind} --id {item.source.id} --drop-rows"
            for item in declared
            if _lies_in(item, name)
        ]
        if commands:
            steps = (
                "Rename it, remove each of them with its rows, add it again with its "
                "new paths, then scan:"
            )
            message = "\n".join([f"{lead}, and sources lie in it. {steps}", *commands])
        else:
            message = f"{lead}. Rename it and scan again"
        yield Refused(reason="reserved_folder", message=message, paths=(name,))


def _refused(reason: ExportRefusal, lead: str, paths: Iterable[str]) -> Refused:
    listed = tuple(sorted(paths))
    shown = ", ".join(listed[:_SHOWN])
    more = f" and {len(listed) - _SHOWN} more" if len(listed) > _SHOWN else ""
    return Refused(reason=reason, message=f"{lead}: {shown}{more}", paths=listed)


def _denied_name(base: Path, error: PermissionError) -> str:
    """The name, from *base*, of what is closed on the way to the path of *error*.

    That is the first folder below *base* that does not open, or the path itself.
    """
    named = Path(os.path.relpath(str(error.filename), base))
    for folder in reversed(named.parents[:-1]):
        if not os.access(base / folder, os.R_OK | os.X_OK):
            named = folder
            break
    return printable(named.as_posix())


def _unreadable_refusal(paths: Iterable[str]) -> Refused:
    lead = (
        "These cannot be read. Give yourself the permission to read them, or move "
        "them out of the dataset"
    )
    return _refused("unreadable", lead, paths)


def _unresolved(base: Path, value: str, members: Sequence[str]) -> bool:
    """Whether an import does not find what an op step's *value* names.

    A value that names no file or folder names nothing to find.
    """
    path = user_path(value)
    try:
        if not (path if path.is_absolute() else base / path).exists():
            return False
    except OSError:
        return False
    if path.is_absolute():
        return True
    name = _DATASET + Path(os.path.normpath(value)).as_posix()
    if name in members:
        return False
    below = bisect_left(members, f"{name}/")
    return not (below < len(members) and members[below].startswith(f"{name}/"))


def _input_notes(base: Path, names: Iterable[str]) -> list[str]:
    """A note for each op step of a saved recipe that reads what an import lacks."""
    members = sorted(names)
    notes: dict[str, None] = {}
    for path in sorted(pipelines_root(base).glob("*.json")):
        try:
            recipe = load_recipe(path)
        except (OSError, ValueError):
            continue
        for step in recipe.steps:
            if not isinstance(step, OpStepSpec):
                continue
            for _, value in _strings(step.params, ()):
                if value and _unresolved(base, value, members):
                    lead = f"step `{step.id}` of `{recipe.name or path.stem}` reads"
                    note = (
                        f"{lead} `{value}`, which an import does not find. It does "
                        "not plan as done where that is missing"
                    )
                    notes[note] = None
    return list(notes)


def _missing_refusal(missing: Sequence[Missing]) -> Refused:
    errors = {item.path: item.error for item in missing}
    lines = "\n".join(f"  {path}: {error}" for path, error in sorted(errors.items()))
    message = (
        "Files that rows or sources name are missing or cannot be read. Restore "
        "them, or leave them out, which keeps their cells as recorded:\n" + lines
    )
    return Refused(reason="missing", message=message, paths=tuple(sorted(errors)))


def _raw_link_refusal(outside: Outside, rows: Iterable[str]) -> Refused | None:
    """The refusal of the links that an export does not accept, if any."""
    listed = {item.link.shown: item for item in outside.links}
    renamed = sorted(rows)
    if not listed and not renamed:
        return None
    lines = [
        f"  {shown} -> {item.target}: {item.condition}"
        for shown, item in sorted(listed.items())
    ]
    lines += [f"  {cell}: a row names its file by another name" for cell in renamed]
    message = (
        "An export cannot replace these links without changing what a scan finds. "
        "Replace each by its file, or move it out of the raw folder, then scan:\n"
        + "\n".join(lines)
    )
    if renamed or any(item.renamed_entry for item in listed.values()):
        message += (
            "\nFor a renamed link to a track or label file, the entry can get "
            "another name or read as changed, and its results are then computed "
            "again."
        )
    paths = (*sorted(listed), *renamed)
    return Refused(reason="raw_link", message=message, paths=paths)


def plan_export(ds: Dataset, *, leave_out_missing: bool = False) -> ExportPlan:
    """Plan the export of *ds*. Reads only and takes no lock.

    Rows that no commit has taken are among the refusals. A job that holds the
    dataset lock is not: the plan takes no lock, and only the export finds it. A
    request that a driver or a step process still works on is among them. A job
    that belongs to no request is noticed only through the dataset lock.

    A dataset that cannot be exported raises nothing: the plan's ``refusals`` say
    why. An index that does not parse is the exception, because no plan can be made
    of it.

    Args:
        ds: The dataset.
        leave_out_missing: Go on when a file from outside the dataset that a
            row or a source names is missing or cannot be read. Its cell keeps
            what it records, and the report lists it. A missing file inside the
            dataset keeps its cell whatever this says.

    Returns:
        The members and the report.

    Raises:
        IndexUnreadable: An index of the dataset does not parse.
    """
    return plan_members(ds, leave_out_missing=leave_out_missing)


def plan_members(
    ds: Dataset, *, leave_out_missing: bool, with_links: bool = False
) -> ExportPlan:
    """:func:`plan_export`, where a declared link is not a refusal with *with_links*."""
    # The status is taken before the read, so that a later edit is noticed: editing
    # the manifest does not take the dataset lock.
    manifest_status = os.stat(ds.manifest_path)
    ds = reopen_dataset(ds)
    base = ds.base_dir
    planner = _Planner(ds)
    raw = planner.raw_folders()
    media = root_parts(ds, "media")
    variants = None if media is None else (*media, PREPROCESS_KIND)
    folder_links = [
        *planner.raw,
        *(source.parts for source in planner.declared if source.parts is not None),
    ]
    walked = _Walk(base, LeftOutRules.of(ds), raw, folder_links, variants).found
    real_base = Path(os.path.realpath(base))
    # Nothing else is planned: planning reads the files and folders of the dataset.
    if walked.unreadable:
        refused = _unreadable_refusal(walked.unreadable)
        return ExportPlan(ds.manifest, (), Report(), (refused,), 0, 0)
    planner.linked = _linked_folders(walked.linked, real_base, planner.trackers)

    # An index can lie in a folder that no export copies, which the walk left.
    try:
        indexes = {
            index.path.resolve(): (
                index.root_key,
                index.root_key == "labels_raw"
                and (index.path.parent / SERIES_MARKER).is_file(),
            )
            for index in iter_dataset_indexes(ds)
            if index.path.is_file()
        }
    except PermissionError as error:
        refused = _unreadable_refusal([_denied_name(base, error)])
        return ExportPlan(ds.manifest, (), Report(), (refused,), 0, 0)
    manifest_path = ds.manifest_path.resolve()
    frames = root_parts(ds, "frames")
    labels = root_parts(ds, "labels")
    labels_raw = root_parts(ds, "labels_raw")
    models = root_parts(ds, "models")

    # The indexes come last: their digests cover the files that are planned before.
    later: list[tuple[_File, str, bool]] = []
    documents: list[tuple[_File, str]] = []
    manifest_file: _File | None = None
    for file in walked.files:
        name = file.parts[-1]
        if name == manifest_path.name and file.path.resolve() == manifest_path:
            manifest_file = _File(file.parts, file.path, manifest_status)
            planner.members[file.name] = _copied(manifest_file)
            continue
        if name == "index.csv":
            entry = indexes.get(file.path.resolve())
            if entry is not None:
                later.append((file, *entry))
                # Listed as it is until it is planned, for a folder that holds it.
                planner.members[file.name] = _copied(file)
                continue
        if (
            (name == "run_info.json" and _within(file.parts, frames))
            or (
                name == MANIFEST_FILENAME
                and (
                    _within(file.parts, labels_raw)
                    or _is_revision_folder(file.path.parent)
                )
            )
            or (name == "empty_sources.json" and _within(file.parts, labels))
        ):
            documents.append((file, name))
            planner.members[file.name] = _copied(file)
        elif name == "data.yaml":
            prepared = _is_preparation(file.parts, models)
            among_raw = any(_within(file.parts, folder) for folder in raw)
            planner.data_yaml(file, prepared=prepared, raw=among_raw)
        elif name == IMAGE_PAYLOAD and (
            _within(file.parts, labels_raw)
            or (file.path.parent / MANIFEST_FILENAME).is_file()
        ):
            planner.images(file)
        elif _within(file.parts, models) and (
            name in _PROVENANCE_DOCUMENTS or file.path.suffix == ".cache"
        ):
            planner.provenance(file)
        elif file.path.suffix.lower() in _YAML_SUFFIXES and not any(
            _within(file.parts, folder) for folder in raw
        ):
            planner.yaml_document(file)
        else:
            planner.members[file.name] = _copied(file)
    cells = planner.cells(documents, later)
    dataset_files = DatasetFiles(
        files=[file.parts for file in walked.files],
        links=walked.raw_links,
        raw=planner.raw,
        preprocess_links=_preprocess_links(walked.linked, variants),
    )
    outside = planner.outside = gather(ds, planner.declared, dataset_files, cells)
    copied, unnamed = _add_copies(planner, outside)
    for pattern, count in outside.process_state.items():
        walked.process_state[pattern] += count
    # Each has a line of its own in place of its count.
    for name, pattern in sorted(outside.left_taken.items()):
        if walked.process_state[pattern]:
            walked.process_state[pattern] -= 1
            line = LeftOut(path=printable(name), reason="process_state")
            walked.left_out.append(line)
    for file, name in documents:
        planner.document(file, name)
    if manifest_file is not None:
        planner.manifest(manifest_file, ds.manifest)
    # A folder that a digest covers may hold a deeper index.
    later.sort(key=lambda item: -len(item[0].parts))
    for file, root, series in later:
        planner.index(file, root, series=series)
    planner.refuse_lost()
    planner.judge_images([*planner.label_images, *outside.images])
    planner.unsafe_images |= outside.unsafe_images
    for kept, others in outside.respelled.items():
        planner.respelled.setdefault(kept, set()).update(others)
    for payload in outside.unparsed:
        planner.keep(payload, "", "", "unparsed")

    members = tuple(planner.members[file.name] for file in walked.files)
    members += tuple(planner.members[name] for name in copied)
    for path in sorted(planner.unsafe_images):
        walked.left_out.append(
            LeftOut(path=printable(path), reason="unsafe_image_path")
        )
    missing = outside.missing
    if leave_out_missing:
        for path in sorted({item.path for item in missing}):
            walked.left_out.append(LeftOut(path=printable(path), reason="missing"))
        for item in missing:
            if item.file:
                planner.keep(item.file, item.field, item.cell, "missing")
    left_out = [
        LeftOut(path=pattern, reason="process_state", count=count)
        for pattern, count in sorted(walked.process_state.items())
        if count
    ]
    report = Report(
        copied_in=(*walked.copied_in, *planner.copied_in),
        left_out=(*left_out, *walked.left_out),
        kept_paths=tuple(planner.kept),
        notes=(
            _USERS_NOTE,
            *outside.notes,
            *planner.image_notes(),
            *planner.yaml_notes,
            *_input_notes(base, (m.name for m in members)),
            # Last: many folders must not push the other notes out of sight.
            *outside.left_notes,
        ),
    )

    refusals: list[Refused] = []
    links = ds.manifest.links
    if links and not with_links:
        lead = "This version cannot export a link to another dataset. Remove each"
        refusals.append(_refused("links", lead, [link.id for link in links]))
    for request_id, running in _running_jobs(base):
        # A cancel in a copy of the dataset folder would stop the original's job.
        wait = "Wait for it to end, or cancel it in the dataset where it was started"
        message = f"{running}. {wait}"
        refusals.append(
            Refused(reason="job_running", message=message, paths=(request_id,))
        )
    try:
        refuse_uncommitted_rows(base, manifest=ds.manifest_path)
    except UncommittedRows as pending:
        batches = (*pending.batches, *pending.finished_batches)
        refusals.append(
            Refused(
                reason="uncommitted_rows",
                message=uncommitted_rows_message(pending),
                paths=batches,
            )
        )
    except PermissionError as error:
        refusals.append(_unreadable_refusal([_denied_name(base, error)]))
    links_refused = _raw_link_refusal(outside, planner.renamed_rows)
    if links_refused is not None:
        refusals.append(links_refused)
    outside_revision = planner.outside_revision - {*planner.left_images}
    if outside_revision:
        lead = (
            "This version cannot export these label revisions or label images from "
            "outside the dataset or from a folder that it leaves out"
        )
        refusals.append(_refused("outside_revision", lead, outside_revision))
    if planner.left_images:
        folders = ", ".join(
            f"`{folder}`" for folder in sorted(set(planner.left_images.values()))
        )
        lead = (
            f"These label images lie below a folder that no export copies ({folders}). "
            "Move them out of it and save the labels again"
        )
        refusals.append(_refused("outside_revision", lead, planner.left_images))
    if planner.moved_images:
        lead = (
            "An import would read another image than the dataset does, or none, in "
            "place of these. The image root of their label revision leads elsewhere "
            "once a link on the way to it is a folder. Move the revisions and their "
            "images into the dataset in place of the link"
        )
        refusals.append(_refused("outside_revision", lead, planner.moved_images))
    if planner.linked_images:
        lead = (
            "Label files name these images by their path on storage that the "
            "dataset reaches through a link. An export cannot rewrite a label file, "
            "so an import would not find them. Move the images into the dataset in "
            "place of the link, then save the labels again. For a revision that "
            "was claimed from another dataset, save the labels again in that dataset"
        )
        refusals.append(_refused("outside_revision", lead, planner.linked_images))
    if missing and not leave_out_missing:
        refusals.append(_missing_refusal(missing))
    # A file that two walks spell in two ways is named by the refusal of its own.
    unplaced = (planner.outside_files | outside.unplaceable) - outside.torn
    left = {
        cell: planner.left_folders[cell] for cell in unplaced & {*planner.left_folders}
    }
    left |= outside.left_folders
    if left:
        folders = ", ".join(f"`{folder}`" for folder in sorted(set(left.values())))
        lead = (
            f"These files lie below a folder that no export copies ({folders}). "
            "Move them out of it and correct the link or the index"
        )
        refusals.append(_refused("outside_files", lead, left))
        unplaced -= {*left}
    left_names = outside.left_names | (unplaced & planner.left_names)
    unplaced -= planner.left_names
    if left_names:
        lead = (
            "These files have a name that no export copies. Rename each and "
            "correct the link or the index"
        )
        refusals.append(_refused("outside_files", lead, left_names))
    if unplaced:
        lead = (
            "This version cannot export these files from outside the dataset or "
            "from a folder that it leaves out"
        )
        refusals.append(_refused("outside_files", lead, unplaced))
    folders = {
        _DATASET + "/".join(parts): source.folder
        for source in planner.declared
        if (parts := outside.source_parts.get((source.kind, source.source.id)))
    }
    if outside.torn:
        lead = (
            "Two scans spell one name on this disk in two ways, which a project "
            "file cannot hold as two. Write the source path the same way in both, "
            "and each pattern or listed file that names the folder"
        )
        refusals.append(_refused_spellings(lead, outside.torn))
    torn = _one_name(planner.members, folders)
    if torn:
        lead = (
            "Two spellings are one name on this disk, which the file cannot hold "
            "as two. Spell each the same way where it is declared and in the "
            "indexes"
        )
        refusals.append(_refused_spellings(lead, torn))
    if outside.shared_manifests:
        lead = (
            "Another source takes the manifest of these label revisions. Exclude "
            "it from that source"
        )
        refusals.append(_refused("outside_files", lead, outside.shared_manifests))
    refusals.extend(_unmarked_folders(base, ds.manifest_path, planner.declared))
    if walked.not_utf8 or unnamed:
        lead = "A name that is not UTF-8 cannot be exported. Rename each"
        refusals.append(_refused("not_utf8", lead, [*walked.not_utf8, *unnamed]))
    unusable = [m.name for m in members if plain_name_problem(m.name)]
    if unusable:
        lead = "A name cannot be a name in a project file. Rename each"
        paths = [name.removeprefix(_DATASET) for name in unusable]
        refusals.append(_refused("unusable_name", lead, paths))
    found = [base / name for name in MANIFEST_FILENAMES if (base / name).exists()]
    if not found or found[0].resolve() != manifest_path:
        lead = (
            "An import finds the manifest by its name, so it must be the dataset's "
            "dataset.yaml, dataset.yml or dataset.json"
        )
        refusals.append(_refused("manifest_name", lead, [manifest_path.name]))

    # A refused export places some cells at files that it does not copy.
    if planner.lost and not refusals:
        cell, name = next(iter(planner.lost.items()))
        msg = f"{cell} is placed at {name}, which is not a member"
        raise ValueError(msg)

    return ExportPlan(
        manifest=ds.manifest,
        members=members,
        report=report,
        refusals=tuple(refusals),
        files=len(members),
        bytes=sum(member.size for member in members),
    )
