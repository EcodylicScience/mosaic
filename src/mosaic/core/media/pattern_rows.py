"""The rows of the plain videos that an ``entry_pattern`` names, misses or named before.

:func:`settle_files` names every file of the scanned sources and gives each to one
source, before a file is probed. :class:`PatternRows` then decides over the committed
rows which files keep what the index has, which new files stay out and, with
``reassign=True``, which move. The files of an entry move together or stay together. A
move does not split a recording between two entries.

A reassigning scan holds the files that a pattern named also when their source has no
pattern any more. Their names are then those that the scan derived.

Nothing here opens a file, reads an index or lists an output. Like
:mod:`~mosaic.core.media.scan_arrangement`, the decision names the outputs that it
needs. A caller lists them before it takes the index lock and decides again.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.entry import to_safe_name
from mosaic.core.pipeline.entry_pattern import PatternNames, entry_pattern_rule
from mosaic.core.pipeline.tracks_raw_index import path_below
from mosaic.core.recording import natural_key

from .camera_sets import CameraChange
from .facts_columns import (
    MEDIA_IDENTITY_COLUMNS,
    PATTERN_ASSIGNMENT_SOURCE,
    is_store_row,
    media_row_entry,
    read_link_cell,
)
from .scan_arrangement import (
    UNLISTED,
    EntryHold,
    ListedOutputs,
    MediaArrangement,
    MediaNote,
    MediaRow,
    StoredKey,
    is_assigned,
)

if TYPE_CHECKING:
    from mosaic.core.entry import Entry

__all__ = [
    "FoundFile",
    "PatternDecision",
    "PatternFiles",
    "PatternRows",
    "SourceFiles",
    "SourceMisses",
    "settle_files",
]

type Place = tuple[Entry, str]
"""An entry and a camera."""


# --- the files of the scanned sources -------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceFiles:
    """The plain videos that the walk of one source found.

    Attributes:
        source: The source's id.
        pattern: Its ``entry_pattern``, or ``None``.
        path_root: The folder that the pattern is searched below.
        paths: The files, as the walk found them.
    """

    source: str
    pattern: str | None
    path_root: Path
    paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class FoundFile:
    """A file that a pattern names, or that patterns miss and no source takes.

    Attributes:
        path: The file, as the walk found it.
        source: The source that names it, or the first one that misses it.
        stored: The path that its row stores.
        names: What the pattern gives it, ``None`` for a missed file.
        droppable: Whether each pattern that misses it matches another file.
    """

    path: Path
    source: str
    stored: str
    names: PatternNames | None = None
    droppable: bool = False


@dataclass(frozen=True, slots=True)
class SourceMisses:
    """How many files one pattern was searched in, and which it misses.

    Attributes:
        source: The source's id.
        pattern: Its ``entry_pattern``.
        path_root: The folder that the pattern is searched below.
        total: How many plain videos the source has.
        missed: The files that the pattern misses, by resolved path.
    """

    source: str
    pattern: str
    path_root: Path
    total: int
    missed: Mapping[str, Path]


@dataclass(frozen=True, slots=True)
class PatternFiles:
    """The plain videos of the scanned sources, each given to one source.

    Every mapping has the resolved path of a file as its key.

    Attributes:
        named: The files that a pattern names.
        missed: The files that patterns miss and that no source of the scan takes.
        positions: The place of each of them in the order of the sources and, within
            a source, in the natural order of the paths below it.
        misses: What each pattern misses, by source, for the sources with a video.
    """

    named: Mapping[str, FoundFile]
    missed: Mapping[str, FoundFile]
    positions: Mapping[str, int]
    misses: tuple[SourceMisses, ...]

    def to_scan(self, source: SourceFiles, probed: Collection[str]) -> set[Path]:
        """The paths of *source* that its scan probes or takes the measurement of.

        Args:
            source: The files that the walk of the source found.
            probed: The files of patterns to take, by resolved path.
        """
        if source.pattern is None:
            return {p for p in source.paths if str(p.resolve()) not in self.named}
        return {
            found.path
            for resolved, found in (*self.named.items(), *self.missed.items())
            if found.source == source.source and resolved in probed
        }

    def sources(self) -> dict[str, str]:
        """The source of each file, by the path that its row stores."""
        found = (*self.named.values(), *self.missed.values())
        return {file.stored: file.source for file in found}


def settle_files(
    sources: Sequence[SourceFiles], stored_path: Callable[[Path], str]
) -> PatternFiles:
    """Name the files of *sources* and give each to one source.

    The first source that names a file, or that takes it without a pattern, has it. A
    file that several paths of one source reach is named by the first of them, in
    natural order, that the pattern matches.

    Args:
        sources: The plain videos of each source, in declaration order.
        stored_path: The form in which a row stores a path.

    Returns:
        The files.

    Raises:
        SequenceCaptureError: If a pattern matches a file but names no sequence.
        ValueError: If a pattern gives a name that an entry cannot have.
    """
    taken: dict[str, FoundFile | None] = {}
    missed: dict[str, FoundFile] = {}
    unmatched: set[str] = set()
    order: list[tuple[str, str]] = []
    misses: list[SourceMisses] = []
    for source in sources:
        if source.pattern is None:
            for path in source.paths:
                _ = taken.setdefault(str(path.resolve()), None)
            continue
        rule = entry_pattern_rule(
            source.pattern, path_root=source.path_root, source=source.source
        )
        by_file: dict[str, FoundFile] = {}
        for path in sorted(
            source.paths,
            key=lambda path: natural_key(path_below(source.path_root, path)),
        ):
            names = rule(path)
            resolved = str(path.resolve())
            known = by_file.get(resolved)
            if known is None or (known.names is None and names is not None):
                # A later path that names the file also gives it its place.
                _ = by_file.pop(resolved, None)
                by_file[resolved] = FoundFile(
                    path, source.source, stored_path(path), names
                )
        order.extend((source.source, key) for key in by_file)
        misses_it = {key: found for key, found in by_file.items() if not found.names}
        for key, found in by_file.items():
            if found.names is None:
                _ = missed.setdefault(key, found)
            else:
                _ = taken.setdefault(key, found)
        if len(misses_it) == len(by_file):
            unmatched.update(misses_it)
        if by_file:
            misses.append(
                SourceMisses(
                    source.source,
                    source.pattern,
                    source.path_root,
                    total=len(by_file),
                    missed={key: found.path for key, found in misses_it.items()},
                )
            )
    positions: dict[str, int] = {}
    for source_id, key in order:
        found = taken.get(key) or missed.get(key)
        if found is not None and found.source == source_id:
            positions[key] = len(positions)
    return PatternFiles(
        named={key: found for key, found in taken.items() if found is not None},
        missed={
            key: replace(found, droppable=key not in unmatched)
            for key, found in missed.items()
            if key not in taken
        },
        positions=positions,
        misses=tuple(misses),
    )


def _identity_cells(names: PatternNames) -> dict[str, str]:
    """The cells that *names* gives a row, apart from its order."""
    return {
        "group": names.group,
        "sequence": names.sequence,
        "group_safe": to_safe_name(names.group) if names.group else "",
        "sequence_safe": to_safe_name(names.sequence),
        "camera": names.camera,
        "assignment_source": PATTERN_ASSIGNMENT_SOURCE,
    }


# --- the committed rows -----------------------------------------------------------------


def _video_rows(
    rows: Iterable[Mapping[str, object]], stored_key: StoredKey
) -> dict[str, Mapping[str, object]]:
    """The rows of plain videos in *rows*, by resolved path."""
    found: dict[str, Mapping[str, object]] = {}
    for row in rows:
        key = None if is_store_row(row) else stored_key(row)
        if key is not None:
            found[key.abs_path] = row
    return found


def _camera(row: Mapping[str, object]) -> str:
    """A row's camera as its cell has it.

    A pattern can name a camera ``nan``, which :func:`read_link_cell` reads as none.
    """
    return str(row.get("camera", "") or "")


def _place(row: Mapping[str, object]) -> Place:
    return media_row_entry(row), _camera(row)


def _names_place(names: PatternNames) -> Place:
    return names.entry, names.camera


def _keep_identity(row: MediaRow, committed: Mapping[str, object]) -> None:
    row.update({k: committed[k] for k in MEDIA_IDENTITY_COLUMNS if k in committed})


def _identity(row: Mapping[str, object]) -> tuple[object, ...]:
    return tuple(row.get(column, "") for column in MEDIA_IDENTITY_COLUMNS)


def _can_drop(row: Mapping[str, object]) -> bool:
    """Whether a scan derived *row* and no calibration keeps it.

    A row of an earlier release has a blank ``assignment_source`` and may be assigned.
    """
    derived = read_link_cell(row, "assignment_source").startswith("scan-")
    return derived and not read_link_cell(row, "cm_per_pixel")


# --- the decision -------------------------------------------------------------------------


@dataclass(slots=True)
class PatternDecision:
    """What becomes of the files of a pattern scan.

    Attributes:
        fresh: The scanned rows to write, those of other files included.
        kept: The committed rows that stay as they stand.
        entries: The entries whose clips are counted again.
        notes: What the scan reports.
        unlisted_entries: The entries whose outputs were needed and not listed.
        unlisted_cameras: The changes whose outputs were needed and not listed.
    """

    fresh: list[MediaRow] = field(default_factory=list)
    kept: list[MediaRow] = field(default_factory=list)
    entries: set[Entry] = field(default_factory=set)
    notes: list[MediaNote] = field(default_factory=list)
    unlisted_entries: set[Entry] = field(default_factory=set)
    unlisted_cameras: set[CameraChange] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class PatternRows:
    """The rule for the rows of a pattern scan, made before a file is probed.

    Attributes:
        files: The files.
        probed: The files that the scan probes or takes the measurement of: the named
            ones that may join their entry, and the missed ones that the index has.
        droppable: The identity of the row of each missed file that a reassigning scan
            may drop, by resolved path.
        reassign: Whether the scan derives the identity of indexed rows again.
        stored_key: The key of a row with its path resolved.

    The rule of a scan without a pattern has no files.
    """

    files: PatternFiles
    probed: frozenset[str]
    droppable: Mapping[str, tuple[object, ...]]
    reassign: bool
    stored_key: StoredKey

    @classmethod
    def before_probe(
        cls,
        files: PatternFiles,
        committed: Iterable[Mapping[str, object]],
        *,
        reassign: bool,
        stored_key: StoredKey,
    ) -> PatternRows:
        """Return the rule over the index as the scan reads it, before it probes.

        Args:
            files: The files.
            committed: Every row of the index.
            reassign: Whether the scan derives the identity of indexed rows again.
            stored_key: The key of a row with its path resolved.
        """
        rows = _video_rows(committed, stored_key)
        probed = set(files.named) | (files.missed.keys() & rows.keys())
        droppable: dict[str, tuple[object, ...]] = {}
        if reassign:
            for key, found in files.missed.items():
                row = rows.get(key)
                if row is not None and found.droppable and _can_drop(row):
                    droppable[key] = _identity(row)
        else:
            for members in _by_target(files.named).values():
                if _elsewhere(members, rows) is not None:
                    probed -= {key for key, _ in members if key not in rows}
        return cls(files, frozenset(probed), droppable, reassign, stored_key)

    @classmethod
    def without_pattern(cls, stored_key: StoredKey) -> PatternRows:
        """Return the rule of a reassigning scan in which no source has a pattern."""
        files = PatternFiles(named={}, missed={}, positions={}, misses=())
        return cls.before_probe(files, (), reassign=True, stored_key=stored_key)

    def _derived(
        self,
        fresh: Iterable[Mapping[str, object]],
        committed: Iterable[Mapping[str, object]],
    ) -> dict[str, FoundFile]:
        """The files of sources without a pattern that a reassigning scan can hold.

        They are those whose committed row a pattern named, and the new ones. A row
        that a scan derived or a caller assigned is derived again, held by nothing.

        Returns:
            The files by resolved path, with the names that their rows have.
        """
        if not self.reassign:
            return {}
        rows = _video_rows(committed, self.stored_key)
        found: dict[str, FoundFile] = {}
        for key, row in _video_rows(fresh, self.stored_key).items():
            prior = rows.get(key)
            if self.path_of(row) or (
                prior is not None
                and read_link_cell(prior, "assignment_source")
                != PATTERN_ASSIGNMENT_SOURCE
            ):
                continue
            (group, sequence), camera = _place(row)
            stored = read_link_cell(row, "abs_path")
            names = PatternNames(group, sequence, camera)
            found[key] = FoundFile(Path(key), "", stored, names)
        return found

    def path_of(self, row: Mapping[str, object]) -> str:
        """The resolved path of *row* where it is one of the files, else ``""``."""
        return self._decided_path(row, self.files.named)

    def cells_of(self, path: Path) -> dict[str, str]:
        """The identity cells that a pattern gives the file at *path*, none if missed."""
        found = self.files.named.get(str(path.resolve()))
        if found is None or found.names is None:
            return {}
        return _identity_cells(found.names)

    def rows_kept(
        self, misses: SourceMisses, written: Iterable[Mapping[str, object]]
    ) -> dict[str, Path]:
        """The files of *misses* that keep a row in the index as *written*.

        A file that another source takes keeps none of its own.

        Returns:
            The files by resolved path, in the order of *misses*.
        """
        rows = _video_rows(written, self.stored_key)
        return {
            key: path
            for key, path in misses.missed.items()
            if key in self.files.missed and key in rows
        }

    def without_sources(self, sources: Collection[str]) -> PatternRows:
        """The rule over the files of every source but *sources*."""
        files = self.files
        named = {k: f for k, f in files.named.items() if f.source not in sources}
        missed = {k: f for k, f in files.missed.items() if f.source not in sources}
        kept = named.keys() | missed.keys()
        return replace(
            self,
            files=replace(
                files,
                named=named,
                missed=missed,
                misses=tuple(m for m in files.misses if m.source not in sources),
            ),
            probed=self.probed & kept,
            droppable={k: v for k, v in self.droppable.items() if k in kept},
        )

    def unread(self, scanned: Iterable[Mapping[str, object]]) -> set[str]:
        """The files whose probe failed, by resolved path.

        Args:
            scanned: The rows of every file that was measured or kept its measurement.
        """
        return set(self.probed) - {self.path_of(row) for row in scanned}

    def arrange(
        self,
        fresh: Sequence[MediaRow],
        preserved: Sequence[MediaRow],
        committed: Sequence[Mapping[str, object]],
        listed: ListedOutputs,
        arrange_stores: Callable[
            [Sequence[MediaRow], Sequence[MediaRow]], MediaArrangement
        ],
        *,
        carried: Sequence[Mapping[str, object]] = (),
    ) -> MediaArrangement:
        """Decide the rows of the files, then those of the stores beside them.

        The files of sources without a pattern that :meth:`_derived` returns are held
        or moved with those that a pattern names.

        A reassigning scan can move a file to an entry whose store outputs keep
        without a camera, and *arrange_stores* then sends the file back alone. The
        other files of that entry stay too, and both are decided again.

        Args:
            fresh: Every scanned row.
            preserved: The rows of the index that the scan does not claim.
            committed: Every row of the index.
            listed: The outputs listed so far.
            arrange_stores: Decides the rows with a store, from the scanned rows and
                the preserved ones.
            carried: The rows that moved files had, each with its new path. The
                order notes count them as clips that their entries had.

        Returns:
            The rows to write, with what was changed and what to report.
        """
        # Each row of a file is decided here, whatever the scan claims. A file whose
        # probe failed is the exception.
        failed = self.unread(fresh) - self.files.missed.keys()
        beside = [
            row
            for row in preserved
            if not (path := self.path_of(row)) or path in failed
        ]
        named = {**self.files.named, **self._derived(fresh, committed)}
        blocked: dict[Entry, MediaNote] = {}
        unlisted_entries: set[Entry] = set()
        unlisted_cameras: set[CameraChange] = set()
        while True:
            decision = self.decide(
                [dict(row) for row in fresh],
                committed,
                named=named,
                listed=listed,
                blocked=blocked,
            )
            result = arrange_stores(decision.fresh, [*beside, *decision.kept])
            unlisted_entries |= decision.unlisted_entries | result.unlisted_entries
            unlisted_cameras |= decision.unlisted_cameras | result.unlisted_cameras
            sent_back = (
                self._sent_back(result.notes, named, blocked) if self.reassign else {}
            )
            if not sent_back:
                break
            blocked.update(sent_back)
        result.entries |= decision.entries
        result.unlisted_entries = unlisted_entries
        result.unlisted_cameras = unlisted_cameras
        written = self.written_notes(
            result.fresh, result.preserved, [*committed, *carried]
        )
        result.notes = [*decision.notes, *result.notes, *written]
        return result

    def _sent_back(
        self,
        notes: Iterable[MediaNote],
        named: Mapping[str, FoundFile],
        blocked: Mapping[Entry, MediaNote],
    ) -> dict[Entry, MediaNote]:
        """The entries that an indexed file could not join, with the note of the first."""
        stored = {found.stored for found in named.values()}
        found: dict[Entry, MediaNote] = {}
        for note in notes:
            if (
                note.problem == "file_left_out"
                and note.stays is not None
                and note.stored in stored
                and note.entry not in blocked
            ):
                _ = found.setdefault(note.entry, note)
        return found

    def decide(
        self,
        fresh: Sequence[MediaRow],
        committed: Iterable[Mapping[str, object]],
        *,
        named: Mapping[str, FoundFile],
        listed: ListedOutputs,
        blocked: Mapping[Entry, MediaNote],
    ) -> PatternDecision:
        """Decide the entry and the camera of every file, over the *committed* rows.

        A named file whose probe failed is not decided on, and its row leaves the
        index as that of any other file.

        Args:
            fresh: Every scanned row. The rows of the files are changed in place.
            committed: Every row of the index.
            named: The files with names, by resolved path.
            listed: The outputs listed so far. A row whose outputs are needed and not
                listed stays as it is.
            blocked: The target entries whose files stay, because one of them cannot
                join a store there, with what was noted of that file.

        Returns:
            The rows to write and what to report.
        """
        paths = [self._decided_path(row, named) for row in fresh]
        scanned = {path: row for path, row in zip(paths, fresh, strict=True) if path}
        deciding = _Deciding(
            self,
            named,
            scanned,
            _video_rows(committed, self.stored_key),
            listed,
            blocked,
        )
        deciding.run()
        result = deciding.result
        result.fresh = [
            row
            for path, row in zip(paths, fresh, strict=True)
            if path not in deciding.out
        ]
        return result

    def _decided_path(
        self, row: Mapping[str, object], named: Mapping[str, FoundFile]
    ) -> str:
        """The resolved path of *row* where its place is decided here, else ``""``."""
        key = None if is_store_row(row) else self.stored_key(row)
        path = "" if key is None else key.abs_path
        return path if path in named or path in self.files.missed else ""

    def session_positions(
        self,
        fresh: Iterable[Mapping[str, object]],
        prior_order: Mapping[tuple[str, str, str], int],
    ) -> dict[tuple[str, str, str], int]:
        """The position of each named file that has no order under its entry.

        Args:
            fresh: The rows that the scan writes.
            prior_order: The order that the index has, by group, sequence and path.
        """
        found: dict[tuple[str, str, str], int] = {}
        for row in fresh:
            path = self.path_of(row)
            key = (*media_row_entry(row), path)
            if path in self.files.named and key not in prior_order:
                found[key] = self.files.positions[path]
        return found

    def written_notes(
        self,
        fresh: Sequence[Mapping[str, object]],
        preserved: Sequence[Mapping[str, object]],
        committed: Iterable[Mapping[str, object]],
    ) -> list[MediaNote]:
        """What to report of the rows as the scan writes them.

        Args:
            fresh: The scanned rows that are written.
            preserved: The rows of the index that stay.
            committed: Every row of the index.
        """
        rows = (*fresh, *preserved)
        notes = self._unnamed(rows)
        if self.reassign:
            notes.extend(self._out_of_order(rows, committed))
        return notes

    def _unnamed(self, rows: Sequence[Mapping[str, object]]) -> list[MediaNote]:
        """The rows without a camera beside a named one, in the entries of a pattern."""
        reporters: dict[Entry, str] = {}
        for row in rows:
            found = self.files.named.get(self.path_of(row))
            if found is not None and found.names is not None:
                entry = media_row_entry(row)
                if entry == found.names.entry:
                    _ = reporters.setdefault(entry, found.stored)
        members: dict[Entry, list[Mapping[str, object]]] = {}
        for row in rows:
            entry = media_row_entry(row)
            if entry in reporters:
                members.setdefault(entry, []).append(row)
        notes: list[MediaNote] = []
        for entry, beside in sorted(members.items()):
            if not any(_camera(row) for row in beside):
                continue
            for row in beside:
                # A store with a serial is reported with what gives it a camera.
                if _camera(row) or read_link_cell(row, "camera_serial"):
                    continue
                stored = read_link_cell(row, "abs_path")
                notes.append(
                    MediaNote(
                        "camera_unnamed",
                        stored,
                        stored if self.path_of(row) else reporters[entry],
                        entry,
                        video="unnamed",
                    )
                )
        return notes

    def _out_of_order(
        self,
        rows: Iterable[Mapping[str, object]],
        committed: Iterable[Mapping[str, object]],
    ) -> list[MediaNote]:
        """The files added behind clips that come after them in natural order."""
        before = _video_rows(committed, self.stored_key)
        held: dict[Place, int] = {}
        added: list[tuple[Place, int, str]] = []
        for row in rows:
            path = self.path_of(row)
            if not path:
                continue
            place, position = _place(row), self.files.positions[path]
            prior = before.get(path)
            if prior is not None and media_row_entry(prior) == place[0]:
                held[place] = max(position, held.get(place, position))
            else:
                added.append((place, position, read_link_cell(row, "abs_path")))
        return [
            MediaNote(
                "identity_kept", stored, stored, entry, camera=camera, video="order"
            )
            for (entry, camera), position, stored in sorted(added)
            if position < held.get((entry, camera), position)
        ]


type _Members = list[tuple[str, FoundFile]]


def _by_target(files: Mapping[str, FoundFile]) -> dict[Entry, _Members]:
    """The named files of each entry, by resolved path, in the order of the entries."""
    found: dict[Entry, _Members] = {}
    for key, file in sorted(files.items()):
        if file.names is not None:
            found.setdefault(file.names.entry, []).append((key, file))
    return dict(sorted(found.items()))


def _elsewhere(
    members: _Members, committed: Mapping[str, Mapping[str, object]]
) -> Mapping[str, object] | None:
    """The row that one of *members* has under another entry or camera, an assigned first."""
    found: Mapping[str, object] | None = None
    for key, file in members:
        row = committed.get(key)
        if row is None or file.names is None or _place(row) == _names_place(file.names):
            continue
        if is_assigned(row):
            return row
        found = found or row
    return found


class _Deciding:
    """One decision over the committed rows."""

    def __init__(
        self,
        rules: PatternRows,
        named: Mapping[str, FoundFile],
        scanned: Mapping[str, MediaRow],
        committed: Mapping[str, Mapping[str, object]],
        listed: ListedOutputs,
        blocked: Mapping[Entry, MediaNote],
    ) -> None:
        self.rules = rules
        self.named = named
        self.scanned = scanned
        self.committed = committed
        self.listed = listed
        self.blocked = blocked
        self.out: set[str] = set()
        self.result = PatternDecision()

    def run(self) -> None:
        """Decide each target entry, then the missed files."""
        present = {
            key: file
            for key, file in self.named.items()
            if key in self.scanned or key not in self.rules.probed
        }
        for target, members in _by_target(present).items():
            if self.rules.reassign:
                self._move(target, members)
            else:
                self._stay(target, members)
        for key, file in sorted(self.rules.files.missed.items()):
            self._missed(key, file)

    # --- an ordinary scan ---------------------------------------------------------

    def _stay(self, target: Entry, members: _Members) -> None:
        """Keep the indexed files, and let the new ones in unless that splits them."""
        elsewhere = _elsewhere(members, self.committed)
        for key, file in members:
            assert file.names is not None
            row = self.committed.get(key)
            wanted = file.names.camera
            if row is None:
                if elsewhere is not None:
                    entry, camera = _place(elsewhere)
                    note = MediaNote(
                        "file_left_out",
                        file.stored,
                        file.stored,
                        target,
                        camera=camera,
                        target=entry,
                        wanted=wanted,
                        assigned=is_assigned(elsewhere),
                        video="elsewhere",
                    )
                    self._leave_out(key, note)
                elif key not in self.scanned:
                    self.result.notes.append(
                        MediaNote(
                            "file_left_out",
                            file.stored,
                            file.stored,
                            target,
                            wanted=wanted,
                            video="late",
                        )
                    )
                else:
                    self.result.entries.add(target)
                continue
            if _place(row) == (target, wanted) and not is_assigned(row):
                self.result.entries.add(target)
                if key not in self.scanned:
                    self.result.kept.append(dict(row))
                continue
            self._keep(key, row)
            if not is_assigned(row):
                entry, camera = _place(row)
                self.result.notes.append(
                    MediaNote(
                        "identity_kept",
                        file.stored,
                        file.stored,
                        entry,
                        camera=camera,
                        target=target,
                        wanted=wanted,
                        video="names",
                    )
                )

    def _keep(self, key: str, row: Mapping[str, object]) -> None:
        """Keep the identity of a committed row, or the row where none was scanned."""
        scanned = self.scanned.get(key)
        if scanned is None:
            self.result.kept.append(dict(row))
        else:
            _keep_identity(scanned, row)
        if not is_assigned(row):
            self.result.entries.add(media_row_entry(row))

    def _leave_out(self, key: str, note: MediaNote) -> None:
        self.out.add(key)
        self.result.notes.append(note)

    # --- a reassigning scan ---------------------------------------------------------

    def _move(self, target: Entry, members: _Members) -> None:
        """Move the files of *target* together, or keep them all where they are."""
        self.result.entries.add(target)
        changes: list[MediaNote] = []
        new: list[tuple[str, FoundFile]] = []
        for key, file in members:
            assert file.names is not None
            row = self.committed.get(key)
            if row is None:
                new.append((key, file))
            elif _place(row) != _names_place(file.names):
                changes.append(self._change(file, row, target, file.names.camera))
        cause = self.blocked.get(target) or next(
            (note for note in changes if _holds(note)), None
        )
        if cause is None:
            self.result.entries.update(note.entry for note in changes)
            return
        for key, _ in members:
            row = self.committed.get(key)
            if row is not None:
                self._keep(key, row)
        self.result.notes.extend(
            note if note is cause else replace(note, cause=cause)
            for note in sorted(changes, key=lambda note: note is not cause)
        )
        for key, file in new:
            note = MediaNote(
                "file_left_out",
                file.stored,
                file.stored,
                target,
                video="held",
                cause=cause,
            )
            self._leave_out(key, note)

    def _change(
        self, file: FoundFile, row: Mapping[str, object], target: Entry, wanted: str
    ) -> MediaNote:
        """What moving the file of *row* to *target* changes, with what holds it."""
        entry, camera = _place(row)
        note = MediaNote(
            "kept_with_outputs",
            file.stored,
            file.stored,
            entry,
            camera=camera,
            target=target,
            wanted=wanted,
            video="target",
        )
        if entry != target:
            return replace(note, hold=self._entry_hold(entry))
        change = CameraChange(*entry, old=camera, new=wanted)
        outputs = self.listed.cameras.get(change)
        if outputs is None:
            self.result.unlisted_cameras.add(change)
        return replace(note, outputs=outputs, unlisted=outputs is None)

    def _entry_hold(self, entry: Entry) -> EntryHold:
        hold = self.listed.entries.get(entry)
        if hold is not None:
            return hold
        self.result.unlisted_entries.add(entry)
        return EntryHold(why=UNLISTED)

    # --- the missed files -------------------------------------------------------------

    def _missed(self, key: str, file: FoundFile) -> None:
        """Keep the row of a missed file, or drop it where the scan chose to."""
        row = self.committed.get(key)
        if row is None:
            self.out.add(key)
            return
        if self.rules.droppable.get(key) == _identity(row) and _can_drop(row):
            entry, camera = _place(row)
            hold = self._entry_hold(entry)
            if not hold.labels and not hold.why:
                self.out.add(key)
                self.result.entries.add(entry)
                return
            self.result.notes.append(
                MediaNote(
                    "kept_with_outputs",
                    file.stored,
                    file.stored,
                    entry,
                    camera=camera,
                    hold=hold,
                    video="missed",
                )
            )
        self._keep(key, row)


def _holds(note: MediaNote) -> bool:
    """Whether outputs, or that they were not listed, stop the change of *note*."""
    if note.unlisted or note.hold.labels or note.hold.why:
        return True
    if note.outputs is None:
        return False
    hold = note.outputs.hold
    return hold.tracks or hold.others
