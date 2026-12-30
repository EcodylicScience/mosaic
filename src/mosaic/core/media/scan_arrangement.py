"""The entry and the camera of the media rows that a scan or a media scope writes.

A scan derives each row again from its file. :func:`arrange_media` then decides, over
every row of the entries that the scan writes, which rows keep what the index has.
An ordinary scan moves no image store to another entry because a camera set was
declared or removed, and keeps its camera unless other media joins it. A scan with
``reassign=True`` applies the rule again, except where outputs would be left behind.
:func:`arrange_scopes` decides the cameras of the rows that a caller assigned, by the
same rule. It leaves out no file, and says which rows stop the write instead.

Neither changes the rows it is given or reads an output itself. Each reports which
outputs it needs, so that a caller can list them before it takes the index lock and
call again.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .camera_sets import (
    CameraChange,
    CameraHold,
    CameraOutputs,
    EntryMedia,
    NamedEntry,
    PlacedCameras,
    StoreNames,
    camera_set_of,
    place_cameras,
    store_entry,
)
from .facts_columns import (
    MEDIA_IDENTITY_COLUMNS,
    is_store_row,
    media_row_entry,
    media_row_key,
    media_row_uuid,
    read_link_cell,
)

if TYPE_CHECKING:
    from mosaic.core.entry import Entry
    from mosaic.core.scan_findings import ScanProblem

    from .store_division import MediaRowKey

type MediaRow = dict[str, object]
type StoredKey = Callable[[Mapping[str, object]], MediaRowKey | None]
"""The key of a row with its path resolved, ``None`` for a row without a path."""


type NamedBy = Literal["rule", "scope", "part"]
"""What gives a store its camera: the rule, its own scope or that of another part."""

type VideoNote = Literal[
    "names",
    "order",
    "target",
    "missed",
    "elsewhere",
    "held",
    "late",
    "unnamed",
]
"""What a note says of a plain video of an ``entry_pattern``.

``names``: the row keeps an entry or a camera that a reassigning scan would change.
``order``: the file was added behind clips that come after it in natural order.
``target``: the files of the target entry stay, because outputs keep one of them.
``missed``: outputs keep the row of a file that the pattern misses. ``elsewhere``: a
new file stays out, because another file of its entry is indexed elsewhere. ``held``: a
new file stays out, because the files of its entry stay. ``late``: a new file was
not probed, because another file of its entry was indexed elsewhere when the scan
started, and none is when the scan writes. ``unnamed``: the row has no camera beside a
named one.
"""


@dataclass(frozen=True, slots=True)
class EntryHold:
    """What keeps a store in its entry.

    Attributes:
        labels: The outputs of the entry, by label.
        why: Why the outputs could not be listed, ``""`` when they were.
    """

    labels: tuple[str, ...] = ()
    why: str = ""


@dataclass(slots=True)
class ListedOutputs:
    """The outputs that were listed for a write, before its lock.

    Attributes:
        entries: The outputs of each entry that a store would leave.
        cameras: The outputs of each camera that a store would lose.
    """

    entries: dict[Entry, EntryHold] = field(default_factory=dict)
    cameras: dict[CameraChange, CameraOutputs] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MediaNote:
    """One row that a write left as it was, left out, named or could not change.

    Attributes:
        problem: What happened.
        stored: The row's stored path.
        reporter: The stored path of a scanned file, whose source reports the note.
        entry: The entry of the row, or the one that a left-out file would join.
        camera: The camera that the row has.
        target: The entry that the row would have, where it differs.
        wanted: The camera that the row would have.
        hold: What keeps the row in its entry.
        outputs: What names the row's camera, ``None`` when it was not asked, or
            when it was not listed.
        unlisted: Whether the outputs were needed and not listed.
        assigned: Whether a caller assigned the row. For ``camera_unnamed``, whether
            a caller assigned any media of the entry.
        stays: The entry and the camera at which a left-out file is kept, ``None``
            for a file that the index does not have.
        named_by: What gives the row the camera that it has or would have.
        shared: The camera that the row was to have and other media has, so that
            ``wanted`` is its serial, or ``None``.
        video: What the note says of a plain video of a pattern, ``None`` for a note
            about a store or what joins one.
        cause: The note of the file that keeps the others of its target, where it is
            another one.
        can_join: Whether a scope can index the other stores of the row's camera set
            in its entry: some are outside it, and no outputs hold those.
        former: For ``file_moved``, the stored path of the row that this one
            replaces.
        scales: For ``file_moved``, the ``cm_per_pixel`` that the row keeps and the
            one that the replaced row had, where they differ.
    """

    problem: ScanProblem
    stored: str
    reporter: str
    entry: Entry
    camera: str = ""
    target: Entry | None = None
    wanted: str = ""
    hold: EntryHold = EntryHold()
    outputs: CameraOutputs | None = None
    unlisted: bool = False
    assigned: bool = False
    stays: tuple[Entry, str] | None = None
    named_by: NamedBy = "rule"
    shared: str | None = None
    video: VideoNote | None = None
    cause: MediaNote | None = None
    can_join: bool = False
    former: str = ""
    scales: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class SharedCamera:
    """A store that has its serial because other media of its entry has a camera.

    Attributes:
        stored: The store's stored path.
        entry: The entry.
        camera: The camera that the other media has.
        serial: The store's serial.
    """

    stored: str
    entry: Entry
    camera: str
    serial: str


@dataclass(slots=True)
class MediaArrangement:
    """The rows of a write with their entries and cameras decided.

    Attributes:
        fresh: The scanned or assigned rows to write.
        preserved: The rows of the index that the write does not replace.
        entries: Each entry in which a row was changed.
        notes: What the write reports.
        refused: What stops the write of a scope: a file that would become a clip of
            a store that outputs keep, or an explicit camera that outputs stop.
        shared: The stores that could not have the camera of other media.
        unlisted_entries: The entries whose outputs were needed and not listed.
        unlisted_cameras: The changes whose outputs were needed and not listed.
    """

    fresh: list[MediaRow]
    preserved: list[MediaRow]
    entries: set[Entry] = field(default_factory=set)
    notes: list[MediaNote] = field(default_factory=list)
    refused: list[MediaNote] = field(default_factory=list)
    shared: list[SharedCamera] = field(default_factory=list)
    unlisted_entries: set[Entry] = field(default_factory=set)
    unlisted_cameras: set[CameraChange] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _Scope:
    """What the scope of an assigned row says of it.

    Attributes:
        camera: The scope's camera, or ``None`` where it states none.
        in_set: Whether a declared set holds the store's serial.
    """

    camera: str | None
    in_set: bool


@dataclass(slots=True)
class _Row:
    """A row under arrangement.

    Attributes:
        cells: The row, copied before it is changed.
        fresh: Whether the scan found it.
        prior: The committed row of the file, if any. A preserved row is its own.
        names: The two names of a store without a sync uuid.
        fixed: Whether the row keeps the camera that its cells have.
        hold: What keeps the row in its entry.
        target: The entry that the row would have without the hold.
        out: Whether the row is not written.
        scope: What the scope that assigns the row says, ``None`` in a scan.
    """

    cells: MediaRow
    fresh: bool
    prior: Mapping[str, object] | None = None
    names: StoreNames | None = None
    fixed: bool = False
    hold: EntryHold | None = None
    target: Entry | None = None
    out: bool = False
    scope: _Scope | None = None

    @property
    def assigned(self) -> bool:
        """Whether a caller assigned the row."""
        return is_assigned(self.cells)

    @property
    def serial(self) -> str:
        """The store's serial. A row of an earlier release has it as its camera."""
        if not is_store_row(self.cells):
            return ""
        serial = read_link_cell(self.cells, "camera_serial")
        return serial or (_camera(self.cells) if not self.fresh else "")

    @property
    def derives(self) -> bool:
        """Whether a scan derived the row of a store without a sync uuid."""
        return self.fresh and self.names is not None and not self.assigned


def arrange_media(
    fresh: Sequence[MediaRow],
    preserved: Sequence[MediaRow],
    committed: Sequence[Mapping[str, object]],
    names: Mapping[MediaRowKey, StoreNames],
    *,
    reassign: bool,
    listed: ListedOutputs,
    stored_key: StoredKey,
) -> MediaArrangement:
    """Decide the entry and the camera of every row of the entries a scan writes.

    Args:
        fresh: The scanned rows, with their assigned identity restored.
        preserved: The rows of the index that the scan does not replace.
        committed: Every row of the index.
        names: The two names of each scanned store without a sync uuid, by the key
            of its scanned row.
        reassign: Whether the scan derives the identity of indexed rows again.
        listed: The outputs listed so far. A row whose outputs are needed and not
            listed stays as it is.
        stored_key: The key of a row with its path resolved.

    Returns:
        The rows to write, with what was changed and what to report.
    """
    if not any(is_store_row(row) for row in (*fresh, *preserved)):
        return MediaArrangement(list(fresh), list(preserved))
    index = _Committed(committed, stored_key)
    done = _Pass(fresh, preserved, index, names, reassign=reassign, listed=listed).run()
    result = MediaArrangement(
        fresh=[row.cells for row in done.rows if row.fresh and not row.out],
        preserved=[row.cells for row in done.rows if not row.fresh],
        entries=done.changed,
        unlisted_entries=done.unlisted_entries,
        unlisted_cameras=done.unlisted_cameras,
    )
    result.notes = done.notes()
    if not reassign:
        # What a reassigning scan that no output holds would write.
        again = _Pass(fresh, preserved, index, names, reassign=True, listed=None)
        result.notes.extend(done.kept_beside(again.run()))
    return result


def arrange_scopes(
    fresh: Sequence[MediaRow],
    preserved: Sequence[MediaRow],
    committed: Sequence[Mapping[str, object]],
    cameras: Mapping[MediaRowKey, str | None],
    *,
    camera_sets: Sequence[frozenset[str]],
    listed: ListedOutputs,
    stored_key: StoredKey,
) -> MediaArrangement:
    """Decide the camera of every row of the entries that media scopes write.

    Args:
        fresh: The assigned rows, a plain video with the camera that its scope gives.
        preserved: The rows of the index that the write does not replace.
        committed: Every row of the index.
        cameras: The camera that the scope of each row states, by the row's key, and
            ``None`` for a scope that states none. A division is not in it.
        camera_sets: The declared camera sets of the dataset.
        listed: The outputs listed so far.
        stored_key: The key of a row with its path resolved.

    Returns:
        Copies of the rows to write, with what was changed, what to report and what
        stops the write.
    """
    if not any(is_store_row(row) for row in (*fresh, *preserved)):
        return MediaArrangement(
            [dict(row) for row in fresh], [dict(row) for row in preserved]
        )
    index = _Committed(committed, stored_key)
    placing = _Pass(fresh, preserved, index, {}, reassign=False, listed=listed)
    for row in placing.rows:
        key = media_row_key(row.cells)
        if row.fresh and key in cameras:
            sync_uuid = read_link_cell(row.cells, "sync_uuid")
            in_set = bool(camera_set_of(row.serial, sync_uuid, camera_sets))
            row.scope = _Scope(cameras[key], in_set)
    done = placing.place()
    return MediaArrangement(
        fresh=[row.cells for row in done.rows if row.fresh],
        preserved=[row.cells for row in done.rows if not row.fresh],
        entries=done.changed,
        notes=done.notes(),
        refused=done.refused(),
        shared=done.shared(),
        unlisted_cameras=done.unlisted_cameras,
    )


class _Committed:
    """The committed rows, looked up as the row of a scanned file."""

    def __init__(
        self, rows: Sequence[Mapping[str, object]], stored_key: StoredKey
    ) -> None:
        self._stored_key = stored_key
        self._by_key: dict[MediaRowKey, Mapping[str, object]] = {}
        self._stores: dict[str, list[tuple[Path, Mapping[str, object]]]] = {}
        for row in rows:
            key = stored_key(row)
            if key is None:
                continue
            self._by_key[key] = row
            uuid = media_row_uuid(row)
            if uuid and key.window is None and is_store_row(row):
                self._stores.setdefault(uuid, []).append((Path(key.abs_path), row))

    def of(self, row: Mapping[str, object]) -> Mapping[str, object] | None:
        """The committed row of the file that *row* scanned.

        A store without one takes the one row with its uuid whose path is gone, so
        a store that was moved keeps its camera and a copy of it does not.
        """
        key = self._stored_key(row)
        if key is None:
            return None
        found = self._by_key.get(key)
        if found is not None or key.window is not None or not is_store_row(row):
            return found
        gone = [
            moved
            for path, moved in self._stores.get(media_row_uuid(row), ())
            if not path.exists()
        ]
        return gone[0] if len(gone) == 1 else None


@dataclass(frozen=True, slots=True)
class _LeftOut:
    """A file that cannot join an entry.

    Attributes:
        row: The file's row.
        cells: The row as the scan derived it.
        fixed: Whether the row kept its camera before.
        note: What the scan reports.
    """

    row: _Row
    cells: MediaRow
    fixed: bool
    note: MediaNote


class _Pass:
    """One arrangement of the rows of a scan, or of the scopes of a write.

    ``listed`` is ``None`` for an arrangement that no output holds.
    """

    def __init__(
        self,
        fresh: Sequence[MediaRow],
        preserved: Sequence[MediaRow],
        index: _Committed,
        names: Mapping[MediaRowKey, StoreNames],
        *,
        reassign: bool,
        listed: ListedOutputs | None,
    ) -> None:
        self.rows = [_Row(dict(row), fresh=False, prior=row) for row in preserved]
        for cells in fresh:
            row = _Row(dict(cells), fresh=True, prior=index.of(cells))
            row.names = names.get(media_row_key(cells))
            self.rows.append(row)
        self.reassign = reassign
        self.listed = listed
        self.changed: set[Entry] = set()
        self.unlisted_entries: set[Entry] = set()
        self.unlisted_cameras: set[CameraChange] = set()
        self._left_out: dict[int, _LeftOut] = {}
        self._let_in: set[int] = set()
        self._placed: list[tuple[Entry, list[_Row], PlacedCameras]] = []

    def run(self) -> _Pass:
        """Choose the entries, then the cameras."""
        for row in self.rows:
            if row.derives:
                self._choose_entry(row)
        while True:
            self._choose_cameras()
            # A left-out file that the index has goes back to its own entry, which
            # changes the media there. That can name the store of the entry, and
            # another file left out of it can then join.
            if not self._leave_out() and not self._let_back_in():
                break
        self._write_cameras()
        return self

    def place(self) -> _Pass:
        """Choose the cameras alone, leaving out no file."""
        self._choose_cameras()
        self._write_cameras()
        return self

    # --- entries -----------------------------------------------------------------

    def _choose_entry(self, row: _Row) -> None:
        """Give a derived store the entry that it keeps or takes."""
        names, prior = row.names, row.prior
        if names is None or prior is None or is_assigned(prior):
            return
        before = media_row_entry(prior)
        kept = store_entry(names, before)
        if not self.reassign:
            if kept is None:
                self._restore(row, prior, _ENTRY_COLUMNS)
                self.changed.add(before)
            elif kept.entry != names.derived.entry:
                self._name(row, kept)
            return
        target = names.derived.entry
        # A keymap that names the row otherwise renames it on any scan.
        stays = kept is None or kept.entry != target
        if before == target or not stays or self.listed is None:
            return
        if names.in_set and target not in self.listed.entries:
            # Asked for with the outputs of *before*, for what _set_can_join says.
            self.unlisted_entries.add(target)
        hold = self.listed.entries.get(before)
        if hold is None:
            self.unlisted_entries.add(before)
            hold = EntryHold(why=UNLISTED)
        if hold.labels or hold.why:
            self._restore(row, prior, MEDIA_IDENTITY_COLUMNS)
            row.fixed, row.hold, row.target = True, hold, target

    def _name(self, row: _Row, named: NamedEntry) -> None:
        row.cells.update(
            group=named.group,
            sequence=named.sequence,
            group_safe=named.group_safe,
            sequence_safe=named.sequence_safe,
        )
        self.changed.add(named.entry)

    def _restore(
        self, row: _Row, prior: Mapping[str, object], columns: Iterable[str]
    ) -> None:
        row.cells.update({name: prior[name] for name in columns if name in prior})

    # --- cameras -----------------------------------------------------------------

    def _choose_cameras(self) -> None:
        self._placed = [
            (entry, rows, place_cameras(self._media(rows), self._outputs(entry)))
            for entry, rows in self._by_entry().items()
        ]

    def _write_cameras(self) -> None:
        for entry, rows, placed in self._placed:
            for row, camera in zip(rows, placed.cameras, strict=True):
                if _camera(row.cells) == camera:
                    continue
                row.cells["camera"] = camera
                self.changed.add(entry)

    def _by_entry(self) -> dict[Entry, list[_Row]]:
        """The rows of each entry that is written and that holds a store."""
        written = {
            media_row_entry(row.cells) for row in self.rows if row.fresh and not row.out
        }
        found: dict[Entry, list[_Row]] = {}
        for row in self.rows:
            entry = media_row_entry(row.cells)
            if not row.out and entry in written:
                found.setdefault(entry, []).append(row)
        return {
            entry: rows
            for entry, rows in found.items()
            if any(is_store_row(row.cells) for row in rows)
        }

    def _media(self, rows: Iterable[_Row]) -> list[EntryMedia]:
        """The rows of one entry as :func:`place_cameras` reads them."""
        return [self._entry_media(row) for row in rows]

    def _entry_media(self, row: _Row) -> EntryMedia:
        camera = _camera(row.cells)
        if not row.fresh:
            return EntryMedia(
                row.serial, camera, indexed=camera, division=_is_division(row)
            )
        prior = row.prior
        before = None if prior is None else _camera(prior)
        same = prior is not None and (
            media_row_entry(prior) == media_row_entry(row.cells)
        )
        indexed = before if same else None
        if row.scope is not None and is_store_row(row.cells):
            # A sync uuid says that the store is one camera of several, so its camera
            # is derived again, as a scan derives it.
            synced = bool(read_link_cell(row.cells, "sync_uuid"))
            return EntryMedia(
                row.serial,
                camera=None if synced else before,
                indexed=indexed,
                grouped=synced or row.scope.in_set,
                explicit=row.scope.camera,
            )
        if row.derives and not row.fixed:
            assert row.names is not None
            return EntryMedia(
                row.serial,
                camera=None if self.reassign else before,
                indexed=indexed,
                grouped=row.names.in_set,
            )
        return EntryMedia(
            row.serial,
            camera,
            indexed=indexed,
            grouped=bool(read_link_cell(row.cells, "sync_uuid")),
            holdable=row.names is not None or row.assigned,
            division=_is_division(row),
        )

    def _outputs(self, entry: Entry) -> Callable[[str, str], CameraHold]:
        """What holds a camera of *entry*, noting what is not listed."""

        def outputs_of(old: str, new: str) -> CameraHold:
            if self.listed is None:
                return CameraHold(tracks=False, others=False)
            change = CameraChange(*entry, old=old, new=new)
            found = self.listed.cameras.get(change)
            if found is None:
                self.unlisted_cameras.add(change)
                return CameraHold(tracks=True, others=True)
            return found.hold

        return outputs_of

    def _camera_outputs(self, entry: Entry, old: str, new: str) -> CameraOutputs | None:
        """The outputs listed for a change, ``None`` when they are not listed."""
        if self.listed is None:
            return None
        return self.listed.cameras.get(CameraChange(*entry, old=old, new=new))

    def _leave_out(self) -> bool:
        """Drop the files that cannot join, or give them back what the index has.

        Returns:
            Whether a file was.
        """
        found = False
        for entry, rows, placed in self._placed:
            for index, (old, new) in placed.left_out.items():
                row = rows[index]
                if not row.fresh or id(row) in self._left_out:
                    continue
                found = True
                prior = row.prior
                note = self._left_out_note(row, entry, old, new)
                self._left_out[id(row)] = _LeftOut(
                    row, dict(row.cells), row.fixed, note
                )
                if prior is None:
                    row.out = True
                else:
                    self._restore(row, prior, MEDIA_IDENTITY_COLUMNS)
                    row.fixed = True
        return found

    def _left_out_note(self, row: _Row, entry: Entry, old: str, new: str) -> MediaNote:
        """The file of *row* cannot join the store that is kept at the camera *old*."""
        outputs = self._camera_outputs(entry, old, new)
        prior = row.prior
        return MediaNote(
            "file_left_out",
            _stored(row),
            _stored(row),
            entry,
            camera=old,
            wanted=new,
            outputs=outputs,
            unlisted=outputs is None,
            stays=None if prior is None else (media_row_entry(prior), _camera(prior)),
        )

    def _let_back_in(self) -> bool:
        """Derive a left-out file again when its entry has no unnamed store now.

        A file is let in once, so two entries cannot pass their files back and forth.

        Returns:
            Whether a file was.
        """
        placed = {entry for entry, _, _ in self._placed}
        waiting = {media_row_entry(row.cells) for row in self._stores_without_camera()}
        found = False
        for key, left in list(self._left_out.items()):
            entry = left.note.entry
            if key in self._let_in or entry not in placed or entry in waiting:
                continue
            found = True
            self._let_in.add(key)
            del self._left_out[key]
            left.row.cells.update(left.cells)
            left.row.fixed, left.row.out = left.fixed, False
        return found

    # --- what to report ----------------------------------------------------------

    def notes(self) -> list[MediaNote]:
        """What the write did or left, apart from ``identity_kept``."""
        notes = [left.note for left in self._left_out.values()]
        for entry, rows, placed in self._placed:
            reporter = next(_stored(row) for row in rows if row.fresh)
            named = any(placed.cameras)
            assigned = any(row.assigned for row in rows)
            for index, row in enumerate(rows):
                camera = placed.cameras[index]
                note = _Noted(
                    row,
                    entry,
                    camera,
                    _stored(row) if row.fresh else reporter,
                )
                if row.hold is not None:
                    joinable = self._set_can_join(row, entry)
                    notes.append(
                        note.kept_entry(row.hold, row.target, can_join=joinable)
                    )
                wanted = placed.held.get(index)
                if (not row.serial and wanted is None) or _is_division(row):
                    continue
                # A store that its entry holds is reported above, camera included.
                told = row.hold is not None
                if not told and wanted is not None and (camera or not named):
                    outputs = self._camera_outputs(entry, camera, wanted)
                    notes.append(note.held(wanted, outputs))
                elif not told and not camera and named:
                    # Without a change to stop, only the state is reported.
                    outputs = (
                        CameraOutputs()
                        if wanted is None
                        else self._camera_outputs(entry, camera, wanted)
                    )
                    notes.append(note.unnamed(outputs, assigned=assigned))
                elif camera and _camera_before(row, entry) == "":
                    outputs = self._camera_outputs(entry, "", camera)
                    by = _named_by(row, given=index in placed.given)
                    # What a scope states of its own store is told only for its tracks.
                    if by != "scope" or (outputs and outputs.hold.tracks):
                        notes.append(note.named(outputs, by))
        return notes

    def _set_can_join(self, held: _Row, entry: Entry) -> bool:
        """Whether a scope can index the other stores of *held*'s set in *entry*."""
        if held.names is None or not held.names.in_set:
            return False
        apart = [
            row
            for row in self.rows
            if row.names is not None
            and row.names.in_set
            and row.names.bare.entry == held.names.bare.entry
            and media_row_entry(row.cells) != entry
        ]
        return bool(apart) and not any(self._has_outputs(row) for row in apart)

    def _has_outputs(self, row: _Row) -> bool:
        """Whether outputs may name the entry that the index has for a store of a set.

        A store that would leave that entry has a hold for them. For a store that is in
        the entry of its set already, the outputs of that entry decide.
        """
        if row.hold is not None:
            return True
        assert row.names is not None
        shared = row.names.bare.entry
        if row.prior is None or media_row_entry(row.prior) != shared:
            return False
        listed = None if self.listed is None else self.listed.entries.get(shared)
        return listed is None or bool(listed.labels or listed.why)

    def refused(self) -> list[MediaNote]:
        """What stops the write of a scope."""
        found: list[MediaNote] = []
        for entry, rows, placed in self._placed:
            for index, wanted in placed.stopped.items():
                row, camera = rows[index], placed.cameras[index]
                note = _Noted(row, entry, camera, _stored(row)).held(
                    wanted, self._camera_outputs(entry, camera, wanted)
                )
                found.append(
                    replace(
                        note,
                        named_by=_named_by(row, given=True),
                        shared=placed.shared.get(index),
                    )
                )
            found.extend(
                self._left_out_note(rows[index], entry, old, new)
                for index, (old, new) in placed.left_out.items()
            )
        return found

    def shared(self) -> list[SharedCamera]:
        """The stores that have their serial because other media has their camera."""
        return [
            SharedCamera(_stored(rows[index]), entry, camera, rows[index].serial)
            for entry, rows, placed in self._placed
            for index, camera in placed.shared.items()
            if index not in placed.held
        ]

    def kept_beside(self, again: _Pass) -> list[MediaNote]:
        """The derived rows to which *again*, a reassigning pass, gives another place."""
        told = {id(row) for row in self._stores_without_camera(beside_named=True)}
        waiting = {left.note.entry for left in self._left_out.values()}
        kept: list[MediaNote] = []
        for row, other in zip(self.rows, again.rows, strict=True):
            entry = media_row_entry(row.cells)
            if (
                not row.derives
                or row.prior is None
                or id(row) in told
                or entry in waiting
            ):
                continue
            target = media_row_entry(other.cells)
            wanted = _camera(other.cells)
            if (target, wanted) == (entry, _camera(row.cells)):
                continue
            kept.append(
                MediaNote(
                    "identity_kept",
                    _stored(row),
                    _stored(row),
                    entry,
                    camera=_camera(row.cells),
                    target=target,
                    wanted=wanted,
                )
            )
        return kept

    def _stores_without_camera(self, *, beside_named: bool = False) -> list[_Row]:
        """The stores with a serial at ``""``, or those of them beside a named camera."""
        return [
            row
            for _, rows, placed in self._placed
            if any(placed.cameras) or not beside_named
            for row, camera in zip(rows, placed.cameras, strict=True)
            if row.serial and not camera and not _is_division(row)
        ]


@dataclass(frozen=True, slots=True)
class _Noted:
    """A placed row, as its notes name it."""

    row: _Row
    entry: Entry
    camera: str
    reporter: str

    def kept_entry(
        self, hold: EntryHold, target: Entry | None, *, can_join: bool
    ) -> MediaNote:
        """The outputs of its entry keep the row there."""
        return MediaNote(
            "kept_with_outputs",
            _stored(self.row),
            self.reporter,
            self.entry,
            camera=self.camera,
            target=target,
            hold=hold,
            unlisted=hold.why == UNLISTED,
            can_join=can_join,
        )

    def held(self, wanted: str, outputs: CameraOutputs | None) -> MediaNote:
        """The outputs of its camera keep the row at it."""
        return MediaNote(
            "kept_with_outputs",
            _stored(self.row),
            self.reporter,
            self.entry,
            camera=self.camera,
            wanted=wanted,
            outputs=outputs,
            unlisted=outputs is None,
            assigned=self.row.assigned,
        )

    def unnamed(self, outputs: CameraOutputs | None, *, assigned: bool) -> MediaNote:
        """The row has no camera beside a named one, in an entry with media *assigned*."""
        return MediaNote(
            "camera_unnamed",
            _stored(self.row),
            self.reporter,
            self.entry,
            wanted=self.row.serial,
            outputs=outputs,
            unlisted=outputs is None,
            assigned=assigned,
        )

    def named(self, outputs: CameraOutputs | None, by: NamedBy) -> MediaNote:
        """The row took a camera."""
        return MediaNote(
            "camera_named",
            _stored(self.row),
            self.reporter,
            self.entry,
            camera=self.camera,
            outputs=outputs,
            named_by=by,
        )


UNLISTED = "the index changed while the scan ran, so their outputs were not listed"
"""Why the outputs of an entry that a write came to need under its lock are unknown."""

_ENTRY_COLUMNS = ("group", "sequence", "group_safe", "sequence_safe")


def _named_by(row: _Row, *, given: bool) -> NamedBy:
    """What gives a row its camera, *given* saying whether an explicit one does."""
    if not given:
        return "rule"
    return "part" if row.scope is None or row.scope.camera is None else "scope"


def _camera(row: Mapping[str, object]) -> str:
    return read_link_cell(row, "camera")


def _stored(row: _Row) -> str:
    return read_link_cell(row.cells, "abs_path")


def _is_division(row: _Row) -> bool:
    return media_row_key(row.cells).window is not None


def is_assigned(row: Mapping[str, object]) -> bool:
    """Whether a caller assigned *row* its entry and camera."""
    return read_link_cell(row, "assignment_source") == "assigned"


def _camera_before(row: _Row, entry: Entry) -> str | None:
    """The camera that the index has for a row in *entry*, ``None`` when it joins."""
    if row.prior is None or media_row_entry(row.prior) != entry:
        return None
    return _camera(row.prior)
