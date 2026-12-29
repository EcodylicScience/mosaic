"""What a finished relocation records about the id it renamed.

:mod:`mosaic.core.pipeline.reconcile_moves` calls :func:`follow_rename` once a move
is made and before its record is deleted, so a stop or an error leaves the record,
and the next pass repeats every step. Each step is safe to repeat: a failure record
that has moved is no longer under the old id, and a run log that has its line no
longer folds to it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.pipeline.rename_history import record_rename
from mosaic.core.pipeline.run_log_renames import RunLogs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.reconcile import ReconcileState
    from mosaic.core.pipeline.reconcile_moves import MoveRecord
    from mosaic.core.pipeline.rename_history import RenameHistory
    from mosaic.core.pipeline.run_log_renames import TracksRead

__all__ = ["follow_rename"]


def follow_rename(ds: Dataset, record: MoveRecord, state: ReconcileState) -> None:
    """Record in the dataset the rename that *record* made.

    The rename is added to the history first, then the failure records of a
    feature run move to the new id, then each ended run log that names the run
    takes it. The history comes first because the run logs are read against it.

    The rename is added each time, also when a later pass finishes the move from
    its record. A rename listed twice changes no id that the history gives, and one
    left out could lose a rename, because an id can be written and renamed again.

    Args:
        ds: The dataset.
        record: A move whose directory and index rows are done.
        state: The state of the pass. It holds the run logs, which the first
            rename of the pass reads.

    Raises:
        RenameHistoryUnreadable: The history exists and does not read as one.
        ValueError: The ``params.json`` of the moved run or tracks variant cannot
            be read.
        OSError: A failure record or a run log cannot be read, written or moved.
    """
    if record.key == "features":
        storage = Path(record.index_path).parent.name
    else:
        storage = record.variant_kind
    history = record_rename(
        ds.base_dir,
        kind=record.key,
        storage=storage,
        old_run_id=record.old_address,
        new_run_id=record.new_address,
    )
    if record.key == "features":
        # Only a feature step records failures.
        from mosaic.core.pipeline.graph.claims import move_failure_records

        move_failure_records(
            ds.base_dir, storage, record.old_address, record.new_address
        )
    op = _log_op(record)
    tracks_read = _tracks_read(record, history)
    if state.run_logs is None:
        # Held only once read, so a later move of the pass tries again.
        state.run_logs = RunLogs.read(ds.base_dir)
    state.run_logs.follow(history.entries[-1], op=op, tracks_read=tracks_read)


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
    if sidecar is None:
        msg = f"cannot read the params.json of the tracks variant at {root}"
        raise ValueError(msg)
    # One op converts every source format.
    return "convert-tracks" if converted_format(sidecar.op) is not None else sidecar.op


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
