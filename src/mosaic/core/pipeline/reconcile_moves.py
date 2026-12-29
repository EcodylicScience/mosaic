"""The record of a relocation, written before the move and read by the next pass.

A relocation is three writes: the run directory moves, the run's sidecars are
restamped, and the index rows are remapped. A process killed, or a filesystem error
raised, between the first and the last leaves the run at its new root and its rows
naming the old one, and the next pass finds no directory under the old name.

A reconciler therefore writes a :class:`MoveRecord` before it moves anything, runs
the three steps from the record, and deletes the record last. Every step is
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
from mosaic.core.pipeline.reconcile_renames import follow_rename
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcileState,
    ReconcileStopped,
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
        finished: Whether the steps of a ``tracking`` move are done. Such a record
            stays until the runs over the old variant are relocated.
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
    """The recorded moves not yet finished, in name order.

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
    """
    own = _entries_by_variant(read_tracks_index(ds))
    if not ds.manifest.links:
        return VariantEntries(own)
    try:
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
    "before", "later", "shared", "linked", "mixed", "unplaced", "undecided"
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

    Args:
        ds: The dataset.
        variants: What :func:`variant_entries` returns.
        old: The run id before the move.
        new: The run id after it.
        named: Every tracks variant that the run names.
        entries: The entries that the run read.
        earlier: Whether an earlier pass finished the move.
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

    unmoved = entries - moved
    placed = {entry for entry in unmoved if _has_row(variants, named, entry)}
    linked = {
        entry
        for entry in unmoved
        if old in variants.linked.get(entry, set())
        or (entry not in placed and _has_moved_linked(variants, old, entry))
    }
    if linked:
        return "mixed" if moved else "linked"
    if earlier and any(old in variants.linked.get(entry, set()) for entry in moved):
        return "shared"
    if not variants.links_read and unmoved - placed:
        return "undecided"
    return "before" if moved else "unplaced"


def _has_row(
    variants: VariantEntries, named: Collection[str], entry: tuple[str, str]
) -> bool:
    """Whether a variant of *named* has a row of *entry*, own or linked."""
    linked = variants.linked.get(entry, set())
    return any(
        entry in variants.own.get(run_id, set()) or run_id in linked for run_id in named
    )


def _has_moved_linked(
    variants: VariantEntries, old: str, entry: tuple[str, str]
) -> bool:
    """Whether a linked row of *entry* may be one that *old* named before it moved."""
    recipe = parse_op_run_id(old)
    return recipe is not None and any(
        found is not None
        and (found.kind, found.version) == (recipe.kind, recipe.version)
        for found in map(parse_op_run_id, variants.linked.get(entry, set()))
    )


type _Finish = Callable[[MoveRecord], None]


def relocate_by_record(
    ds: Dataset,
    record: MoveRecord,
    finding: ReconcileFinding,
    finish: _Finish,
    state: ReconcileState,
) -> ReconcileFinding:
    """Make the relocation *record* describes: record it, move, delete the record.

    The record is written before anything moves, so a stop anywhere after the move
    leaves what a later pass needs to finish it, and it is deleted only after
    *finish* has completed every step and the rename is followed
    (:func:`~mosaic.core.pipeline.reconcile_renames.follow_rename`). *finish* runs
    outside the index lock: it is filesystem work of unbounded duration, and the
    lock's atomic write must be the only write held under it.

    Args:
        ds: The dataset.
        record: The move.
        finding: The finding being applied.
        finish: The reconciler's idempotent steps of a move, from its record.
        state: The pass state, which the rename is followed with.

    Returns:
        *finding* recording the action ``relocated``.
    """
    write_move_record(ds, record)
    finish(record)
    follow_rename(ds, record, state)
    delete_move_record(ds, record)
    return finding.with_action("relocated")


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


def resume_recorded_moves(
    ds: Dataset,
    key: ReconcileKey,
    state: ReconcileState,
    builder: PassBuilder,
    *,
    apply: bool,
    finish: _Finish,
) -> None:
    """Finish the cut-off moves recorded for *key*, before the pass reads anything.

    A move to finish is reported as a ``relocated`` finding that says it was
    interrupted, and enters *state* as a move so the kinds above this one read the
    new address. A dry run reports it and writes nothing. A move whose both roots
    exist, or neither, is an error that leaves the record where it is for a person
    to read.

    Args:
        ds: The dataset.
        key: The artifact kind of the calling reconciler.
        state: The pass state, which learns of each move to finish.
        builder: Where the finding, the backup and any error are recorded.
        apply: Whether to make the changes.
        finish: The reconciler's idempotent steps of a move, from its record.
    """
    for record in pending_moves(ds.base_dir):
        if record.key != key:
            continue
        record = replace(
            record,
            index_path=str(ds.resolve_path(record.index_path))
            if record.index_path
            else "",
            old_root=str(ds.resolve_path(record.old_root)),
            new_root=str(ds.resolve_path(record.new_root)),
        )
        old = record.old_address
        try:
            outcome = _outcome(ds, record)
        except (OSError, ValueError) as exc:
            # The outcome is unknown, so the record stays and nothing is touched.
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: cannot tell what the recorded move "
                f"{move_record_path(ds, record)} left: {exc}"
            )
            continue
        if outcome == "discard":
            if apply:
                delete_move_record(ds, record)
            continue
        if outcome == "both":
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {record.new_address} left both "
                f"{record.old_root} and {record.new_root}; move the incomplete "
                "one out of the way and run `mosaic reconcile --apply` again"
            )
            continue
        state.pending.add((key, old))
        if outcome == "missing":
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {record.new_address} left "
                f"neither {record.old_root} nor {record.new_root}; delete the "
                f"record {move_record_path(ds, record)} once the run is "
                f"accounted for"
            )
            continue
        state.record_move(key, old, record.new_address)
        finding = ReconcileFinding(
            key=key,
            verdict="identity_shift_relocatable",
            old_address=old,
            new_address=record.new_address,
            index_path=Path(record.index_path),
            run_root=record.new_root,
            reason=(
                "an interrupted move is recorded and "
                + ("completed" if apply else "is completed by apply")
            ),
        )
        if not apply:
            builder.add(finding)
            continue
        try:
            require_index(record)
            builder.backed_up(backup_index(Path(record.index_path)))
            finish(record)
            follow_rename(ds, record, state)
        except ReconcileStopped:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad record must not abort the sweep; the record stays and the error is listed (rw-losses-reported)
            retract_move(state, key, old)
            builder.error(
                f"{key}/{old}: cannot finish the recorded move "
                f"{move_record_path(ds, record)}: {exc}"
            )
            continue
        delete_move_record(ds, record)
        builder.add(finding.with_action("relocated"))
