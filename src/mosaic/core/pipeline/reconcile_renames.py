"""What a finished relocation records about the id it renamed.

A move is done once its directory and index rows are. The steps that follow it are
the history entry, the failure records of a feature run and the run-log lines.
:mod:`mosaic.core.pipeline.reconcile_moves` runs them with :func:`follow_rename`
before it deletes the move record. The history comes first, because the run logs
are read against it, and the other two do not depend on each other.

A record that is marked keeps the last two, and :func:`repeat_follow` makes them
for the id that the run has by then. Each step is safe to repeat: a failure record
that has moved is no longer under the old id, and a run log that has its line no
longer folds to it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.rename_history import (
    RenameHistory,
    read_rename_history,
    record_rename,
)
from mosaic.core.pipeline.run_log_renames import RunLogs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.reconcile import ReconcileState
    from mosaic.core.pipeline.reconcile_moves import MoveRecord
    from mosaic.core.pipeline.rename_history import RenameEntry
    from mosaic.core.pipeline.run_log_renames import TracksRead

__all__ = [
    "RenameNotRecorded",
    "Repeated",
    "follow_rename",
    "repeat_follow",
    "storage_of",
]


class RenameNotRecorded(Exception):
    """A rename that could not be added to the history, so no later step ran."""


class _StepsFailed(Exception):
    """The failure records, the run logs, or both, did not follow a rename."""


@dataclass(frozen=True, slots=True)
class Repeated:
    """What the repeat of a marked record did.

    Attributes:
        new_id: The id that the renamed run has now.
        written_again: Whether the old id was written again, so that its later logs
            and failure records stay.
    """

    new_id: str
    written_again: bool


def storage_of(record: MoveRecord) -> str:
    """The storage of *record*, as a rename history entry names it."""
    if record.key == "features":
        return Path(record.index_path).parent.name
    return record.variant_kind


def follow_rename(ds: Dataset, record: MoveRecord, state: ReconcileState) -> None:
    """Record in the dataset the rename that *record* made.

    The rename is added to the history first, then the failure records of a
    feature run move to the new id, and each ended run log that names the run takes
    it. The rename is added each time, also when a later pass finishes the move from
    its record. A rename listed twice changes no id that the history gives, and one
    left out could lose a rename, because an id can be written and renamed again.

    Args:
        ds: The dataset.
        record: A move whose directory and index rows are done.
        state: The state of the pass. It holds the run logs, which the first
            rename of the pass reads.

    Raises:
        RenameNotRecorded: The history could not be written, so no later step ran.
        Exception: The failure records or the run logs did not follow. The
            history holds the rename.
    """
    try:
        history = record_rename(
            ds.base_dir,
            kind=record.key,
            storage=storage_of(record),
            old_run_id=record.old_address,
            new_run_id=record.new_address,
        )
    except (
        Exception
    ) as exc:  # the caller keeps the record unmarked whatever stopped the write
        raise RenameNotRecorded(str(exc)) from exc
    _follow(ds, record, history.entries[-1], history, state, written_again=False)


def repeat_follow(ds: Dataset, record: MoveRecord, state: ReconcileState) -> Repeated:
    """Make the steps that the marked *record* is left with.

    The run can have moved on since, so the steps go from the old id to the id that
    it has now: the history gives it from the last entry of this rename on, by the
    order of the entries. When the old id has a directory again, a log that started
    at or after the rename and the failure records under the old id stay, because
    they belong to what was written there.

    Args:
        ds: The dataset.
        record: A record whose move and history entry are done.
        state: The state of the pass.

    Returns:
        What the steps did.

    Raises:
        ValueError: The history holds no entry of this rename.
        RenameHistoryUnreadable: The history does not read.
        Exception: The failure records or the run logs did not follow.
    """
    history = read_rename_history(ds.base_dir)
    key, storage = record.key, storage_of(record)
    old, new = record.old_address, record.new_address
    made = [
        position
        for position, entry in enumerate(history.entries)
        if (entry.kind, entry.storage, entry.old_run_id, entry.new_run_id)
        == (key, storage, old, new)
    ]
    if not made:
        msg = (
            f"the rename history holds no rename of {old} to {new}; delete the "
            "record to give up the run logs and failure records that are left"
        )
        raise ValueError(msg)
    entry = history.entries[made[-1]]
    current = RenameHistory(history.entries[made[-1] :]).current(key, storage, old)
    written_again = Path(record.old_root).exists()
    target = replace(
        record,
        new_address=current,
        new_root=str(Path(record.new_root).parent / current),
    )
    _follow(
        ds,
        target,
        entry.model_copy(update={"new_run_id": current}),
        history,
        state,
        written_again=written_again,
    )
    return Repeated(current, written_again)


def _follow(
    ds: Dataset,
    record: MoveRecord,
    rename: RenameEntry,
    history: RenameHistory,
    state: ReconcileState,
    *,
    written_again: bool,
) -> None:
    """Move the failure records and write the run-log lines of *rename*.

    Both are tried, so that one that fails does not hold up the other.
    """
    failures: list[str] = []
    # Only a feature step records failures. Those under an id that was written
    # again belong to the new run.
    if record.key == "features" and not written_again:
        from mosaic.core.pipeline.graph.claims import move_failure_records

        try:
            move_failure_records(
                ds.base_dir, rename.storage, rename.old_run_id, rename.new_run_id
            )
        except (
            Exception
        ) as exc:  # the run logs still follow, and the error is raised below
            failures.append(str(exc))
    try:
        op = _log_op(record)
        tracks_read = _tracks_read(record, history)
        if state.run_logs is None:
            # Held only once read, so a later move of the pass tries again.
            state.run_logs = RunLogs.read(ds.base_dir)
        state.run_logs.follow(
            rename,
            op=op,
            tracks_read=tracks_read,
            before=rename.renamed_at if written_again else None,
        )
    except Exception as exc:  # raised below with what the failure records met
        failures.append(str(exc))
    if failures:
        raise _StepsFailed("; ".join(failures))


def _log_op(record: MoveRecord) -> str:
    """The log kind that the rename of a tracks or labels variant matches.

    A feature run is matched by its storage, so its op is blank.
    """
    if record.key == "features":
        return ""
    if record.key == "labels":
        return "convert-labels"
    from mosaic.core.pipeline.tracks_identity import (
        converted_format,
        read_tracks_variant,
    )

    root = Path(record.new_root)
    sidecar = read_tracks_variant(root.parent, record.new_address)
    if sidecar is not None:
        op = sidecar.op
    else:
        # The variant is gone by now, and the old id names its op.
        parsed = parse_op_run_id(record.old_address)
        if parsed is None:
            msg = f"cannot read the params.json of the tracks variant at {root}"
            raise ValueError(msg)
        op = parsed.kind
    # One op converts every source format.
    return "convert-tracks" if converted_format(op) is not None else op


def _tracks_read(record: MoveRecord, history: RenameHistory) -> TracksRead | None:
    """How the tracks variants that a log of the moved run lists read now.

    ``None`` leaves the lists: for a tracks or labels variant, and for a run
    without a ``params.json``. A variant that the run's ``params.json`` no longer
    names is replaced by the id it has now, when the document names that one. A
    run that did not follow a move of its tracks still names the old variant.
    """
    if record.key != "features":
        return None
    from mosaic.core.pipeline.inventory.params import read_run_params

    read = read_run_params(Path(record.new_root))
    if read.state == "absent":
        return None
    if read.params is None:
        msg = f"{record.new_root}: {read.finding}"
        raise ValueError(msg)
    named = frozenset(read.params.variant_ids()[0])

    def listed_now(variants: Sequence[str], since: datetime | None) -> list[str]:
        found: list[str] = []
        for variant in variants:
            current = variant
            if variant not in named:
                renamed = history.current("tracks", "", variant, since=since)
                if renamed in named:
                    current = renamed
            found.append(current)
        return found

    return listed_now
