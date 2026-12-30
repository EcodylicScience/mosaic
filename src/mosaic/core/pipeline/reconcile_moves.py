"""The record of a relocation, written before the move and read by the next pass.

A relocation is three writes: the run directory moves, the run's sidecars are
restamped, and the index rows are remapped. A process killed, or a filesystem error
raised, between the first and the last leaves the run at its new root and its rows
naming the old one, and the next pass finds no directory under the old name.

A reconciler therefore writes a :class:`MoveRecord` before it moves anything, runs
the three steps from the record, and deletes the record last. The move is done with
those three. The rename history, the failure records and the run logs follow it
(:func:`follow_move`), and a step of those that fails leaves the record, marked
``finished`` once the history holds the rename, so that the next apply repeats only
what is left. While a record stays, a later move from or to its ids is refused
(:attr:`~mosaic.core.pipeline.reconcile.ReconcileState.reserved`). Every step is
idempotent from the record alone, so :func:`resume_recorded_moves`, which each
reconciler calls first, finishes a move that was cut off: the new root exists, the
old one does not, and the rows may still name the old id. A record whose old root
still exists and whose new root does not was cut off before the move, and the pass
discards it and makes the move again. A tracks variant has moved unless it was
written again under the old id (:func:`was_written_again`). Its old directory may
exist without that: a run refused every entry under the old id leaves only the
variant's params there.

A record stores the paths inside the dataset relative to its root, so a dataset
opened at another place finishes the move.

The records are ``<base_dir>/.mosaic/reconcile/moves/<kind>-<old id>-<hash>.json``,
written atomically.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from mosaic.core.entry import Entry
from mosaic.core.index_backup import backup_index
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.dataset_indexes import reconcilable_index
from mosaic.core.pipeline.reconcile_renames import (
    RenameNotRecorded,
    follow_rename,
    repeat_follow,
    storage_of,
)
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcileState,
    Verdict,
)
from mosaic.core.pipeline.linked_rows import LINK_ID_COLUMN
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.rows_file import IndexMutation
from mosaic.core.pipeline.tracks_index import (
    is_source_row,
    read_tracks_index,
    tracks_rows,
)
from mosaic.core.pipeline.verified_view import index_present

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset

__all__ = [
    "MovableIndex",
    "MoveRecord",
    "RunReading",
    "TargetRow",
    "VariantEntries",
    "delete_move_record",
    "drop_rows_of_deleted_target",
    "follow_move",
    "holds_table",
    "mark_tracks_moved",
    "movable_run_index",
    "move_record_path",
    "pending_moves",
    "reading_of_move",
    "relocate_by_record",
    "require_index",
    "resume_recorded_moves",
    "retract_move",
    "target_rows",
    "variant_entries",
    "was_written_again",
    "write_move_record",
]


@dataclass(frozen=True, slots=True)
class MoveRecord:
    """What a relocation does, in enough detail to finish it without recomputing.

    Attributes:
        key: The artifact kind.
        old_address: The run id the index rows name before the move.
        new_address: The run id they name after it.
        index_path: The index whose rows are remapped.
        old_root: The run directory before the move, resolved.
        new_root: The run directory after the move.
        variant_kind: The label kind of a labels variant, else empty.
        params_payload: The ``params.json`` the moved run is given, for a feature
            run whose recorded upstream ids change. For a camera move of a tracks
            variant or a working root, the run's params with ``camera`` added.
            Else ``None``.
        finished: For a ``tracking`` move, whether its steps are done. Such a
            record stays until the runs over the old variant are relocated. For
            any other move, whether the move and its history entry are done, so
            that only the failure records and run logs are left.
        tracks_moved: Whether the tracks move that a ``tracking`` record follows
            has been made. Such a record is not discarded when a variant of the
            old id is written again.
        source: The file the record was read from, ``None`` for one not yet
            written. It is not part of the record.
    """

    key: ReconcileKey
    old_address: str
    new_address: str
    index_path: str
    old_root: str
    new_root: str
    variant_kind: str = ""
    params_payload: dict[str, object] | None = None
    finished: bool = False
    tracks_moved: bool = False
    source: Path | None = field(default=None, compare=False)


def _records_directory(base_dir: Path) -> Path:
    return base_dir / ".mosaic" / "reconcile" / "moves"


def _record_path(base_dir: Path, record: MoveRecord) -> Path:
    """The file of *record*, whose paths are in their stored form."""
    if record.source is not None:
        return record.source
    place = hashlib.sha256(record.index_path.encode()).hexdigest()[:8]
    return _records_directory(base_dir) / (
        f"{record.key}-{record.old_address}-{place}.json"
    )


def _stored(ds: Dataset, record: MoveRecord) -> MoveRecord:
    """*record* with its paths as the file holds them."""

    def form(path: str) -> str:
        return ds.relative_to_root(path) if Path(path).is_absolute() else path

    return replace(
        record,
        index_path=form(record.index_path),
        old_root=form(record.old_root),
        new_root=form(record.new_root),
    )


def write_move_record(ds: Dataset, record: MoveRecord) -> None:
    """Record *record* durably, before the move it describes is made."""
    record = _stored(ds, record)
    data = asdict(record)
    del data["source"]
    atomic_write(
        _record_path(ds.base_dir, record),
        lambda path: path.write_text(json.dumps(data, indent=2)),
    )


def mark_tracks_moved(ds: Dataset, old_address: str, new_address: str) -> None:
    """Record that the tracks variant *old_address* has moved to *new_address*.

    The move of a tracks variant calls this once its rows are remapped, before its
    own record is deleted. The ``tracking`` record of the same move, where there
    is one, is marked, so that a later run under the old id cannot make it read as
    a move never made.
    """
    for record in pending_moves(ds.base_dir):
        move = (record.key, record.old_address, record.new_address)
        if move == ("tracking", old_address, new_address):
            write_move_record(ds, replace(record, tracks_moved=True))


def move_record_path(ds: Dataset, record: MoveRecord) -> Path:
    """The file that holds *record*."""
    return _record_path(ds.base_dir, _stored(ds, record))


def delete_move_record(ds: Dataset, record: MoveRecord) -> None:
    """Remove *record*, once every step of its move is done."""
    move_record_path(ds, record).unlink(missing_ok=True)


def pending_moves(base_dir: Path) -> list[MoveRecord]:
    """The recorded moves still on disk, in name order.

    A move stays while it is not finished, or while something that follows it is
    left.

    A path stored relative to the dataset root is returned under *base_dir*.
    """
    records: list[MoveRecord] = []
    for path in sorted(_records_directory(base_dir).glob("*.json")):
        record = MoveRecord(**json.loads(path.read_text()), source=path)
        records.append(
            replace(
                record,
                index_path=str(base_dir / record.index_path)
                if record.index_path
                else "",
                old_root=str(base_dir / record.old_root),
                new_root=str(base_dir / record.new_root),
            )
        )
    return records


def holds_table(directory: Path) -> bool:
    """Whether *directory* holds a table."""
    return any(directory.rglob("*.parquet"))


def was_written_again(ds: Dataset, old: str) -> bool:
    """Whether the tracks variant *old* was written again after its directory moved.

    A move takes the directory along, so it was when the directory exists and
    either holds a table or the index has a ``source`` row under *old*. Such a row
    has no table, and a conversion makes the directory before it writes the row.
    """
    directory = ds.get_root("tracks") / old
    if not directory.exists():
        return False
    if holds_table(directory):
        return True
    rows = read_tracks_index(ds)
    return any(map(is_source_row, index_records(rows[rows["run_id"] == old])))


def require_index(record: MoveRecord) -> None:
    """Refuse a move whose record names an index that is not there.

    Raises:
        FileNotFoundError: The rows the move remaps cannot be read.
    """
    if record.index_path and not Path(record.index_path).exists():
        raise FileNotFoundError(f"the index {record.index_path} does not exist")


@runtime_checkable
class MovableIndex(Protocol):
    """The methods of an index that a re-address of its rows needs."""

    path: Path

    def read(self, run_id: str | None = None) -> pd.DataFrame: ...

    def needs_no_file(self, cells: Mapping[str, object]) -> bool: ...

    def prune_missing(
        self,
        resolver: Callable[[str], Path],
        *,
        only_run: str | None = None,
    ) -> pd.DataFrame: ...

    def remap_run_id(
        self,
        old_run_id: str,
        new_run_id: str,
        *,
        path_rewrite: Callable[[str], str] | None = None,
        path_columns: Sequence[str] = ("abs_path",),
        sidecars: Sequence[IndexMutation] = (),
        cells: Mapping[str, str] = ...,
        resolver: Callable[[str], Path] | None = None,
    ) -> int: ...


def movable_run_index(producer: str, path: Path) -> MovableIndex | None:
    """The run index of *producer* at *path*, ``None`` when the producer keeps none."""
    opener = reconcilable_index(producer)
    index = None if opener is None else opener(path)
    return index if isinstance(index, MovableIndex) else None


@dataclass(frozen=True, slots=True)
class TargetRow:
    """A row under the new id of a move, which keeps that id in use.

    Attributes:
        entry: The group and sequence of the row.
        path: The file the row names.
        needs_no_file: Whether the row records no file, so none is at *path*
            (:meth:`~mosaic.core.pipeline.index_csv.IndexRowBase.needs_no_file`).
    """

    entry: Entry
    path: Path
    needs_no_file: bool


def target_rows(ds: Dataset, index: MovableIndex, new_address: str) -> list[TargetRow]:
    """The rows of *index* under *new_address* that keep a move from taking the id.

    Asked before a move whose target directory is absent. A row that records no
    file, a ``source`` row of the tracks index, is a finished measurement and
    keeps the id in use, so no move takes that id. Any other row does when its
    file exists, which then belongs to a run. The other rows are those of a
    deleted run, which the move drops.
    """
    if not index_present(index.path):
        return []
    found: list[TargetRow] = []
    for row in index_records(index.read()):
        if row["run_id"] != new_address:
            continue
        needs_no_file = index.needs_no_file(row)
        stored = row["abs_path"]
        if needs_no_file or (stored and ds.resolve_path(stored).exists()):
            entry = (row["group"], row["sequence"])
            found.append(TargetRow(entry, ds.resolve_path(stored), needs_no_file))
    return found


def drop_rows_of_deleted_target(
    ds: Dataset, record: MoveRecord, index: MovableIndex
) -> None:
    """Drop the rows of *index* that a deleted run left under the new id of *record*.

    Called before the directory moves, because a moved file stands where the row of
    a deleted one says. A repeat after that move drops nothing: the rows under the
    new id may then be the moved ones, or those of a run made since.
    """
    if Path(record.old_root).exists() and not Path(record.new_root).exists():
        _ = index.prune_missing(ds.resolve_path, only_run=record.new_address)


def retract_move(state: ReconcileState, key: ReconcileKey, old_address: str) -> None:
    """Withdraw from *state* a move that failed, and block its artifact.

    The move is not finished, and its rows may name either id, so nothing above
    may follow it. The move of a tracks variant takes that of its working root
    with it.
    """
    _ = state.remap.pop((key, old_address), None)
    if key == "tracks":
        _ = state.remap.pop(("tracking", old_address), None)
    state.record_blocked(key, old_address)


@dataclass(frozen=True)
class VariantEntries:
    """The entries that each tracks variant has a row for.

    Attributes:
        own: The entries of each variant in the dataset's own index.
        linked: The variants that each entry has rows of in a linked dataset, not
            counting a row that an own row of the variant hides.
        links_read: Whether every linked dataset that provides tracks was read.
    """

    own: dict[str, set[tuple[str, str]]]
    linked: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    links_read: bool = True


def variant_entries(ds: Dataset) -> VariantEntries:
    """The entries of the tracks variants of *ds* and of the datasets it links.

    A linked dataset that cannot be read contributes none, and ``links_read`` tells.
    One that declares no ``tracks`` root holds no tracks, and is passed over.
    """
    own = _entries_by_variant(read_tracks_index(ds))
    if not ds.manifest.links:
        return VariantEntries(own)
    try:
        rootless = {
            linked.link.id
            for linked in ds.lookup_order("tracks")
            if linked.link is not None and not linked.dataset.has_root("tracks")
        }
        if rootless:
            ds = ds.without_links(rootless)
        merged = tracks_rows(ds)
    except (OSError, ValueError):
        return VariantEntries(own, links_read=False)
    linked: dict[tuple[str, str], set[str]] = {}
    for run_id, entries in _entries_by_variant(
        merged[merged[LINK_ID_COLUMN] != ""]
    ).items():
        for entry in entries:
            linked.setdefault(entry, set()).add(run_id)
    return VariantEntries(own, linked, not ds.unreachable_links("tracks"))


def _entries_by_variant(frame: pd.DataFrame) -> dict[str, set[tuple[str, str]]]:
    entries: dict[str, set[tuple[str, str]]] = {}
    for run_id, group, sequence in zip(
        frame["run_id"], frame["group"], frame["sequence"], strict=True
    ):
        entries.setdefault(str(run_id), set()).add((str(group), str(sequence)))
    return entries


type RunReading = Literal[
    "before",
    "later",
    "shared",
    "linked",
    "mixed",
    "source_moved",
    "unplaced",
    "undecided",
]


def reading_of_move(
    ds: Dataset,
    variants: VariantEntries,
    old: str,
    new: str,
    named: Collection[str],
    entries: set[tuple[str, str]],
    *,
    earlier: bool = False,
    others: Collection[str] | None = None,
) -> RunReading:
    """Which rows a run that names *old* read, *old* moving or having moved to *new*.

    The own rows of *old* and *new* are the rows that move. Once *old* is written
    again (:func:`was_written_again`) beside the directory of *new*, its rows are
    written later and only those of *new* have moved. A run that names *new* too was
    made after the move: it read the rows of *new* there, and nothing of it moved.

    A linked dataset may hold a variant of the same id, which does not move with this
    one. An entry was read through a link when a linked dataset has a row of it under
    *old*, or, once that dataset has moved its variant, under another id of the same
    op and version, and no other variant that the run names has the entry. An own row
    hides a linked one.

    The first line that fits decides. "Later", "moved" and "linked" say that an entry
    of the run has such a row, and "links read" that every linked dataset was read:

    ===========  =====  =========  ==========  ============
    own rows     linked names new  links read  reading
    ===========  =====  =========  ==========  ============
    later        any    yes        any         later
    later+moved  any    no         any         shared
    later        any    no         any         later
    moved        some   no         any         mixed
    moved        same   no         any         shared (1)
    moved        none   no         no          undecided (2)
    moved        none   no         any         before
    any          some   yes        any         linked
    none         some   no         any         linked
    any          none   yes        no          undecided (2)
    none         none   no         no          undecided (2)
    any          none   yes        any         unplaced
    none         none   no         any         unplaced
    ===========  =====  =========  ==========  ============

    1. A linked dataset has a row of a moved entry under *old*, which the own row hid
       until the move. A run made since an *earlier* pass made the move read that one,
       and a run from before it that did not follow then read the row that moved.
    2. When an entry has no row. A linked dataset that cannot be read may hold it.

    Only a run that reads ``before`` follows the move. One that reads ``shared`` may be
    from before the move or from after it, so it is reported for a recompute. A run
    over own rows and over an entry of a link that has been removed reads ``before``
    too: nothing tells that entry from one whose own row was dropped.

    A run over camera views reads a table of each entry under every variant that it
    names, one variant for each camera, so a row of one camera's variant tells
    nothing about the table of another. *others* holds the ids of the other
    cameras' variants: their rows place no entry, and their linked rows are no rows
    that *old* named. An entry of such a run with no row under *old* or *new* makes
    it read ``undecided`` while a linked dataset is unread, and then
    ``source_moved`` when a linked dataset has a row that *old* may have named: the
    linked dataset has moved its variant since. Both go before the lines of the
    table from "mixed" on. :func:`readings_of_run` judges the run as a whole.

    Args:
        ds: The dataset.
        variants: What :func:`variant_entries` returns.
        old: The run id before the move.
        new: The run id after it.
        named: Every tracks variant that the run names.
        entries: The entries that the run read.
        earlier: Whether an earlier pass finished the move.
        others: For a run over camera views, the ids of the other cameras'
            variants, before and after their moves. ``None`` for a run over a
            tracks input.
    """
    own_old = variants.own.get(old, set())
    own_new = variants.own.get(new, set())
    moved_directory = ds.get_root("tracks") / new
    written_again = moved_directory.exists() and was_written_again(ds, old)
    made_since = new in named

    later = entries & own_old if written_again else set[tuple[str, str]]()
    moved = set[tuple[str, str]]()
    if not made_since:
        moved = entries & (own_new if written_again else own_old | own_new)
    if later:
        return "shared" if moved else "later"

    named = set(named) - set(others or ())
    unmoved = entries - moved
    placed = {entry for entry in unmoved if _has_row(variants, named, entry)}
    linked_old = {
        entry for entry in unmoved if old in variants.linked.get(entry, set())
    }
    rowless = unmoved - placed - linked_old
    linked_moved = set[tuple[str, str]]()
    if others is None:
        linked_moved = {
            entry for entry in rowless if _has_moved_linked(variants, old, entry, ())
        }
    elif found := _reading_of_rowless(variants, old, rowless, others):
        return found
    linked = linked_old | linked_moved
    if linked:
        return "mixed" if moved else "linked"
    if earlier and any(old in variants.linked.get(entry, set()) for entry in moved):
        return "shared"
    if not variants.links_read and unmoved - placed:
        return "undecided"
    return "before" if moved else "unplaced"


@dataclass(frozen=True, slots=True)
class RunReadings:
    """Which rows a run read, for each camera move of a variant that it names.

    Attributes:
        by_move: The reading of each move, by the old id.
        source_moved: The variant that a linked dataset has moved, when the run
            reads ``source_moved``.
    """

    by_move: dict[str, RunReading] = field(default_factory=dict)
    source_moved: str = ""


def readings_of_run(
    ds: Dataset,
    variants: VariantEntries,
    named: Sequence[str],
    entries: set[tuple[str, str]],
    moves: Mapping[str, str],
    *,
    views: bool,
    other_moves: Mapping[str, str] | None = None,
    earlier: Collection[str] = (),
) -> RunReadings:
    """Which rows a run read, for each of its camera *moves*.

    A run over a tracks input reads each move by :func:`reading_of_move`. A run
    over camera views is judged entry by entry and variant by variant, the
    variants that do not move here included, and as a whole: while any variant is
    ``undecided``, every move is; failing that, when any variant reads
    ``source_moved``, every move does. Moving the other cameras alone would give
    the run an address that no run mints. A run with no camera move is not judged.

    Args:
        ds: The dataset.
        variants: What :func:`variant_entries` returns.
        named: Every tracks variant that the run names.
        entries: The entries that the run read.
        moves: The new id of each variant of *named* that a camera move takes there.
        views: Whether the run reads camera views.
        other_moves: The new id of each variant of *named* that moves for another
            reason.
        earlier: The old ids of the moves that an earlier pass finished.
    """
    all_moves = {**(other_moves or {}), **moves}

    def others(variant: str) -> set[str] | None:
        if not views:
            return None
        rest = set(named) - {variant, all_moves.get(variant)}
        return rest | {all_moves[one] for one in rest if one in all_moves}

    by_move: dict[str, RunReading] = {
        old: reading_of_move(
            ds,
            variants,
            old,
            new,
            named,
            entries,
            earlier=old in earlier,
            others=others(old),
        )
        for old, new in moves.items()
    }
    if not views or not moves:
        return RunReadings(by_move)
    found: dict[str, RunReading] = dict(by_move)
    for variant in named:
        if variant in all_moves:
            continue
        rowless = {
            entry for entry in entries if not _has_row(variants, (variant,), entry)
        }
        reading = _reading_of_rowless(
            variants, variant, rowless, others(variant) or set[str]()
        )
        if reading:
            found[variant] = reading
    moved = next((v for v in named if found.get(v) == "source_moved"), "")
    whole: RunReading | None = "source_moved" if moved else None
    if "undecided" in found.values():
        whole, moved = "undecided", ""
    if whole is not None:
        by_move = dict.fromkeys(moves, whole)
    return RunReadings(by_move, moved)


def _reading_of_rowless(
    variants: VariantEntries,
    variant: str,
    rowless: set[tuple[str, str]],
    others: Collection[str],
) -> Literal["undecided", "source_moved"] | None:
    """What the entries without a row of *variant* tell of a run over views."""
    if not rowless:
        return None
    if not variants.links_read:
        return "undecided"
    if any(_has_moved_linked(variants, variant, entry, others) for entry in rowless):
        return "source_moved"
    return None


def _has_row(
    variants: VariantEntries, named: Collection[str], entry: tuple[str, str]
) -> bool:
    """Whether a variant of *named* has a row of *entry*, own or linked."""
    linked = variants.linked.get(entry, set())
    return any(
        entry in variants.own.get(run_id, set()) or run_id in linked for run_id in named
    )


def _has_moved_linked(
    variants: VariantEntries,
    old: str,
    entry: tuple[str, str],
    others: Collection[str],
) -> bool:
    """Whether a linked row of *entry* may be one that *old* named before it moved.

    A row of a variant in *others* is not.
    """
    recipe = parse_op_run_id(old)
    return recipe is not None and any(
        found is not None
        and (found.kind, found.version) == (recipe.kind, recipe.version)
        for found in map(
            parse_op_run_id, variants.linked.get(entry, set()).difference(others)
        )
    )


type _Finish = Callable[[MoveRecord], None]


def _ids_of(record: MoveRecord, *run_ids: str) -> set[tuple[ReconcileKey, str, str]]:
    """*run_ids* of *record*, as :attr:`ReconcileState.reserved` holds them."""
    storage = storage_of(record)
    return {(record.key, storage, run_id) for run_id in run_ids}


@dataclass(frozen=True, slots=True)
class _Followed:
    """How far the follow steps of a move came.

    Attributes:
        recorded: Whether the history holds the rename.
        errors: A message for each step that failed, empty when the record is
            deleted.
    """

    recorded: bool
    errors: tuple[str, ...] = ()


def follow_move(
    ds: Dataset, record: MoveRecord, state: ReconcileState, *, stop_on_error: bool
) -> _Followed:
    """Run the follow steps of the done move *record*, and delete the record.

    The move stands whatever fails here, so nothing is retracted. A step that fails
    leaves the record, and *state* then reserves the ids that a later move must not
    take (:attr:`~mosaic.core.pipeline.reconcile.ReconcileState.reserved`). Without
    the history entry the record stays as it is, and the next apply resumes the
    move. When only the later steps failed, the record is marked ``finished``, and
    the next apply repeats those steps alone. Under *stop_on_error* it is not
    marked, so that the next apply resumes the move and takes the runs above it
    along.

    Args:
        ds: The dataset.
        record: A move whose directory and index rows are done.
        state: The state of the pass.
        stop_on_error: Whether the caller stops at the first error.

    Returns:
        How far the steps came.
    """
    old, new = record.old_address, record.new_address
    moved = f"{record.key}/{old}: moved to {new}, but"
    try:
        follow_rename(ds, record, state)
        delete_move_record(ds, record)
    except RenameNotRecorded as exc:
        state.reserved |= _ids_of(record, old, new)
        return _Followed(False, (f"{moved} the rename is not recorded: {exc}",))
    except Exception as exc:  # the move is made; the record stays and the error is listed (rw-losses-reported)
        errors = [f"{moved} the steps that follow the move did not finish: {exc}"]
        if stop_on_error:
            state.reserved |= _ids_of(record, old, new)
        else:
            state.reserved |= _ids_of(record, old)
            try:
                write_move_record(ds, replace(record, finished=True))
            except Exception as mark:  # listed beside what failed first
                state.reserved |= _ids_of(record, new)
                errors.append(
                    f"{moved} {move_record_path(ds, record)} is not marked: {mark}"
                )
        return _Followed(True, tuple(errors))
    return _Followed(True)


def relocate_by_record(
    ds: Dataset,
    record: MoveRecord,
    finding: ReconcileFinding,
    finish: _Finish,
    state: ReconcileState,
    *,
    stop_on_error: bool = False,
) -> tuple[ReconcileFinding, tuple[str, ...]]:
    """Make the relocation *record* describes: record it, move, follow it.

    The record is written before anything moves, so a stop anywhere after the move
    leaves what a later pass needs to finish it, and it is deleted only after
    *finish* has completed every step and the rename is followed
    (:func:`follow_move`). *finish* runs outside the index lock: it is filesystem
    work of unbounded duration, and the lock's atomic write must be the only write
    held under it.

    Args:
        ds: The dataset.
        record: The move.
        finding: The finding being applied.
        finish: The reconciler's idempotent steps of a move, from its record.
        state: The pass state.
        stop_on_error: Whether the caller stops at the first error.

    Returns:
        *finding* recording the action ``relocated``, and the errors of the steps
        that follow the move. The caller adds the finding first and then records
        each error, so that stopping on one lists the move.

    Raises:
        Exception: *finish* failed. The move is not done, and both of its ids are
            reserved.
    """
    write_move_record(ds, record)
    try:
        finish(record)
    except Exception:
        state.reserved |= _ids_of(record, record.old_address, record.new_address)
        raise
    followed = follow_move(ds, record, state, stop_on_error=stop_on_error)
    return finding.with_action("relocated"), followed.errors


type _Outcome = Literal["finish", "discard", "missing", "both"]


def _outcome(ds: Dataset, record: MoveRecord) -> _Outcome:
    old_exists = Path(record.old_root).exists()
    new_exists = Path(record.new_root).exists()
    if new_exists and (
        not old_exists
        or (record.key == "tracks" and not was_written_again(ds, record.old_address))
    ):
        return "finish"
    if old_exists and not new_exists:
        return "discard"
    return "both" if old_exists else "missing"


def _record_finding(
    record: MoveRecord, verdict: Verdict, reason: str
) -> ReconcileFinding:
    """A finding about the move that *record* holds."""
    return ReconcileFinding(
        key=record.key,
        verdict=verdict,
        old_address=record.old_address,
        new_address=record.new_address,
        index_path=Path(record.index_path),
        run_root=record.new_root,
        reason=reason,
    )


def _repeat_marked(
    ds: Dataset,
    record: MoveRecord,
    state: ReconcileState,
    builder: PassBuilder,
    *,
    apply: bool,
) -> None:
    """Make the follow steps that the marked *record* is left with.

    A repeat that finishes deletes the record and is an ``ok`` finding, which
    counts as no rename. A dry run says that steps are left.
    """
    if not apply:
        left = _record_finding(
            record,
            "ok",
            "the rename is made, and steps that follow it are left for apply",
        )
        builder.add(replace(left, from_marked_record=True))
        return
    old = record.old_address
    try:
        repeated = repeat_follow(ds, record, state)
        delete_move_record(ds, record)
    except (
        Exception
    ) as exc:  # the record stays and the error is listed (rw-losses-reported)
        state.reserved |= _ids_of(record, old)
        builder.error(
            f"{record.key}/{old}: cannot follow the rename of the recorded move "
            f"{move_record_path(ds, record)}: {exc}"
        )
        return
    reason = f"the run logs follow the rename to {repeated.new_id}"
    features = record.key == "features"
    if repeated.written_again:
        reason += f"; {old} was written again, so the logs started since stay"
        if features:
            reason += f", and so do the failure records under {old}"
    elif features:
        reason += ", and so do the failure records"
    finding = _record_finding(record, "ok", reason)
    builder.add(
        replace(
            finding,
            new_address=repeated.new_id,
            action="reported",
            from_marked_record=True,
        )
    )


def resume_recorded_moves(
    ds: Dataset,
    key: ReconcileKey,
    state: ReconcileState,
    builder: PassBuilder,
    *,
    apply: bool,
    finish: _Finish,
) -> None:
    """Finish the recorded moves of *key*, before the pass reads anything.

    A marked record has moved and is recorded in the history, so only the steps
    after it are repeated, and it adds nothing to the moves of the pass. Any other
    record is a move to finish. It is reported as a ``relocated`` finding that says
    it was interrupted, and enters *state* as a move so the kinds above this one
    read the new address. A dry run reports it and writes nothing. A move whose
    both roots exist, or neither, is an error that leaves the record where it is
    for a person to read. The ids of each record that stays are reserved. For
    tracks and labels, the new id of a move finished here is pending for the rest
    of the pass, so that it does not move on in the pass that finishes it.

    Args:
        ds: The dataset.
        key: The artifact kind of the calling reconciler.
        state: The pass state, which learns of each move to finish.
        builder: Where the finding, the backup and any error are recorded.
        apply: Whether to make the changes.
        finish: The reconciler's idempotent steps of a move, from its record.
    """
    records = [
        replace(
            record,
            index_path=str(ds.resolve_path(record.index_path))
            if record.index_path
            else "",
            old_root=str(ds.resolve_path(record.old_root)),
            new_root=str(ds.resolve_path(record.new_root)),
        )
        for record in pending_moves(ds.base_dir)
        if record.key == key
    ]
    for record in records:
        if record.finished:
            _repeat_marked(ds, record, state, builder, apply=apply)
    for record in records:
        if record.finished:
            continue
        old, new = record.old_address, record.new_address
        held = _ids_of(record, old, new)
        try:
            outcome = _outcome(ds, record)
        except (OSError, ValueError) as exc:
            # The outcome is unknown, so the record stays and nothing is touched.
            state.reserved |= held
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: cannot tell what the recorded move "
                f"{move_record_path(ds, record)} left: {exc}"
            )
            continue
        if outcome == "discard":
            if apply:
                try:
                    delete_move_record(ds, record)
                except Exception as exc:  # the record stays, holds its ids and is listed (rw-losses-reported)
                    state.reserved |= held
                    builder.error(
                        f"{key}/{old}: cannot delete the record "
                        f"{move_record_path(ds, record)} of a move to {new} that "
                        f"was not made: {exc}"
                    )
            continue
        if outcome == "both":
            state.reserved |= held
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {new} left both "
                f"{record.old_root} and {record.new_root}; move the incomplete "
                "one out of the way and run `mosaic reconcile --apply` again"
            )
            continue
        state.pending.add((key, old))
        if outcome == "missing":
            state.reserved |= held
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {new} left neither "
                f"{record.old_root} nor {record.new_root}; delete the record "
                f"{move_record_path(ds, record)} once the run is accounted for"
            )
            continue
        state.record_move(key, old, new)
        finding = _record_finding(
            record,
            "identity_shift_relocatable",
            "an interrupted move is recorded and "
            + ("completed" if apply else "is completed by apply"),
        )
        if not apply:
            _hold_back(state, key, new)
            builder.add(finding)
            continue
        try:
            require_index(record)
            builder.backed_up(backup_index(Path(record.index_path)))
            finish(record)
        except Exception as exc:  # noqa: BLE001 - a bad record must not abort the sweep; the record stays and the error is listed (rw-losses-reported)
            state.reserved |= held
            retract_move(state, key, old)
            builder.error(
                f"{key}/{old}: cannot finish the recorded move "
                f"{move_record_path(ds, record)}: {exc}"
            )
            continue
        builder.add(finding.with_action("relocated"))
        followed = follow_move(ds, record, state, stop_on_error=builder.stop_on_error)
        if followed.recorded:
            _hold_back(state, key, new)
        for message in followed.errors:
            builder.error(message)


def _hold_back(state: ReconcileState, key: ReconcileKey, new_id: str) -> None:
    """Leave the variant at *new_id*, moved there in this pass, to a later one.

    A feature run can move on in the same pass, because the run above it follows
    both moves.
    """
    if key != "features":
        state.pending.add((key, new_id))
