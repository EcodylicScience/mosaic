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
discards it and makes the move again.

The records are ``<base_dir>/.mosaic/reconcile/moves/<kind>-<old id>-<hash>.json``,
written atomically.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mosaic.core.index_backup import backup_index
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcileState,
    ReconcileStopped,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "MoveRecord",
    "delete_move_record",
    "pending_moves",
    "relocate_by_record",
    "resume_recorded_moves",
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
            run whose recorded upstream ids change, else ``None``.
    """

    key: ReconcileKey
    old_address: str
    new_address: str
    index_path: str
    old_root: str
    new_root: str
    variant_kind: str = ""
    params_payload: dict[str, object] | None = None


def _records_directory(base_dir: Path) -> Path:
    return base_dir / ".mosaic" / "reconcile" / "moves"


def _record_path(base_dir: Path, record: MoveRecord) -> Path:
    place = hashlib.sha256(record.index_path.encode()).hexdigest()[:8]
    return _records_directory(base_dir) / (
        f"{record.key}-{record.old_address}-{place}.json"
    )


def write_move_record(ds: Dataset, record: MoveRecord) -> None:
    """Record *record* durably, before the move it describes is made."""
    atomic_write(
        _record_path(ds.base_dir, record),
        lambda path: path.write_text(json.dumps(asdict(record), indent=2)),
    )


def delete_move_record(ds: Dataset, record: MoveRecord) -> None:
    """Remove *record*, once every step of its move is done."""
    _record_path(ds.base_dir, record).unlink(missing_ok=True)


def pending_moves(base_dir: Path) -> list[MoveRecord]:
    """The recorded moves not yet finished, in name order."""
    records: list[MoveRecord] = []
    for path in sorted(_records_directory(base_dir).glob("*.json")):
        data = json.loads(path.read_text())
        records.append(MoveRecord(**data))
    return records


type _Finish = Callable[[MoveRecord], None]


def relocate_by_record(
    ds: Dataset, record: MoveRecord, finding: ReconcileFinding, finish: _Finish
) -> ReconcileFinding:
    """Make the relocation *record* describes: record it, move, delete the record.

    The record is written before anything moves, so a stop anywhere after the move
    leaves what a later pass needs to finish it, and it is deleted only after
    *finish* has completed every step. *finish* runs outside the index lock: it is
    filesystem work of unbounded duration, and the lock's atomic write must be the
    only write held under it.

    Args:
        ds: The dataset.
        record: The move.
        finding: The finding being applied.
        finish: The reconciler's idempotent steps of a move, from its record.

    Returns:
        *finding* recording the action ``relocated``.
    """
    write_move_record(ds, record)
    finish(record)
    delete_move_record(ds, record)
    return finding.with_action("relocated")


type _Outcome = Literal["finish", "discard", "missing", "both"]


def _outcome(record: MoveRecord) -> _Outcome:
    old_exists = Path(record.old_root).exists()
    new_exists = Path(record.new_root).exists()
    if new_exists and not old_exists:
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
        outcome = _outcome(record)
        old = record.old_address
        if outcome == "discard":
            if apply:
                delete_move_record(ds, record)
            continue
        if outcome == "both":
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {record.new_address} left both "
                f"{record.old_root} and {record.new_root}; keep the complete one "
                f"and delete the record {_record_path(ds.base_dir, record)}"
            )
            continue
        state.pending.add((key, old))
        if outcome == "missing":
            state.record_blocked(key, old)
            builder.error(
                f"{key}/{old}: a recorded move to {record.new_address} left "
                f"neither {record.old_root} nor {record.new_root}; delete the "
                f"record {_record_path(ds.base_dir, record)} once the run is "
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
            builder.backed_up(backup_index(Path(record.index_path)))
            finish(record)
        except ReconcileStopped:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad record must not abort the sweep; the record stays and the error is listed (rw-losses-reported)
            builder.error(f"{key}/{old}: cannot finish the recorded move: {exc}")
            continue
        delete_move_record(ds, record)
        builder.add(finding.with_action("relocated"))
