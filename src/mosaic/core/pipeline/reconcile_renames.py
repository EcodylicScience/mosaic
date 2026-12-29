"""What a finished relocation records about the id it renamed.

:mod:`mosaic.core.pipeline.reconcile_moves` calls :func:`follow_rename` once a move
is made and before its record is deleted, so a stop or an error leaves the record,
and the next pass repeats every step. Each step is safe to repeat.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.pipeline.rename_history import record_rename

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.reconcile import ReconcileState
    from mosaic.core.pipeline.reconcile_moves import MoveRecord

__all__ = ["follow_rename"]


def follow_rename(ds: Dataset, record: MoveRecord, state: ReconcileState) -> None:
    """Record in the dataset the rename that *record* made.

    The rename is added each time, also when a later pass finishes the move from
    its record. A rename listed twice changes no id that the history gives, and one
    left out could lose a rename, because an id can be written and renamed again.

    Args:
        ds: The dataset.
        record: A move whose directory and index rows are done.
        state: The state of the pass.

    Raises:
        RenameHistoryUnreadable: The history exists and does not read as one.
    """
    del state
    if record.key == "features":
        storage = Path(record.index_path).parent.name
    else:
        storage = record.variant_kind
    _ = record_rename(
        ds.base_dir,
        kind=record.key,
        storage=storage,
        old_run_id=record.old_address,
        new_run_id=record.new_address,
    )
