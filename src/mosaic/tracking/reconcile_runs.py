"""The forward pass over the working roots of re-addressed tracking runs.

A run's working root, ``_tracking/<kind>/<run_id>/``, has the name of the tracks
variant that the run made. When a variant moves to the id of the camera it was read
from, the tracks pass records a :class:`~mosaic.core.pipeline.reconcile_moves.MoveRecord`
of key ``"tracking"`` before it moves the variant, and this pass moves what the run
left to the same id:

- the working root,
- its ``run_params.json``,
- the completion markers of each entry, and
- for a tracker, the rows of its run index.

Every step is repeatable from the record, so a later pass finishes a move that was
cut off. The paths of a move are taken from the dataset as it is opened. The
record stays, marked finished, until the features pass has relocated the runs over
the old variant, and each pass in between names the move to the passes above it.

A working root that was swept moves nothing, and its rows are still remapped,
where its index was not swept with it. A
record whose tracks move was never made is discarded, because the tracks pass
records it again when it makes the move. Once the move was made the record stays:
a run that names no camera may write the old id again, and a run that was refused
every entry leaves a variant with no table and a working root with no entry output,
which hold nothing back and are left where they are. Once the move is finished, a
variant written again under the old id is reported with the runs from before the
move that the record still names.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.index_backup import backup_index
from mosaic.core.pipeline._utils import atomic_write, hash_params, json_ready
from mosaic.core.pipeline.markers import (
    MARKER_SCHEMA_VERSION,
    PhaseMarker,
    phase_marker_path,
    write_phase_marker,
)
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcilePass,
    ReconcileState,
    ReconcileStopped,
    register_identity_reconciler,
)
from mosaic.core.pipeline.reconcile_moves import (
    MovableIndex,
    MoveRecord,
    delete_move_record,
    drop_rows_of_deleted_target,
    holds_table,
    movable_run_index,
    move_record_path,
    pending_moves,
    require_index,
    write_move_record,
)
from mosaic.core.pipeline.reconcile_features import runs_by_reading
from mosaic.core.pipeline.reconcile_variants import relocated_cell
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS, tracking_root_default
from mosaic.core.pipeline.tracks_identity import read_tracks_variant
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.verified_view import index_present
from mosaic.tracking.common.index import tracker_kinds

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["TrackingReconciler"]


class TrackingReconciler:
    """Move the working roots and run rows of re-addressed variants.

    Registered under ``"tracking"``.
    """

    key: ReconcileKey = "tracking"
    # A record is finished once the tracks move that it follows is done.
    depends_on: tuple[ReconcileKey, ...] = ("tracks",)

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds

    def reconcile(
        self,
        state: ReconcileState,
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcilePass:
        builder = PassBuilder(stop_on_error=stop_on_error and apply)
        reported: set[str] = set()
        records = pending_moves(self._ds.base_dir)
        # The tracks moves that the tracks pass has not finished.
        unfinished = {
            (record.old_address, record.new_address)
            for record in records
            if record.key == "tracks" and not record.finished
        }
        for record in records:
            if record.key != self.key:
                continue
            old, new = record.old_address, record.new_address
            if record.variant_kind in TRACKING_ROOTS:
                index_path, old_root_path, new_root_path = self._places(
                    record.variant_kind, old, new
                )
                record = replace(
                    record,
                    index_path=index_path,
                    old_root=old_root_path,
                    new_root=new_root_path,
                )
            if (
                (old, new) in unfinished
                and self._has_variant(new)
                and state.is_blocked("tracks", old)
            ):
                # The tracks pass failed to finish the move in this pass, and
                # reports it. The working root follows once its rows have moved.
                reported.add(old)
                continue
            marked = record.tracks_moved or record.finished
            if not marked and not self._tracks_moved(old, new):
                if (old, new) in unfinished and self._has_variant(new):
                    # The variant's directory has moved, and the tracks pass
                    # reports what stopped it.
                    reported.add(old)
                    continue
                if apply:
                    try:
                        delete_move_record(self._ds, record)
                        continue
                    except (
                        Exception
                    ) as exc:  # the record stays and is listed (rw-losses-reported)
                        message = (
                            f"{self.key}/{old}: cannot delete the record "
                            f"{move_record_path(self._ds, record)} of a move that "
                            f"was not made: {exc}"
                        )
                    reported.add(old)
                    builder.error(message)
                # A dry run of a pass that makes the tracks move again reports
                # the move below instead.
                elif (self.key, old) not in state.remap:
                    reported.add(old)
                    builder.add(
                        self._finding(
                            record,
                            "the tracks variant has not moved, so apply discards "
                            "the record of this move",
                        )
                    )
                continue
            reported.add(old)
            if marked and not self._has_variant(new):
                root = self._ds.get_root("tracks")
                builder.error(
                    f"{self.key}/{old}: the tracks variant moved to {new}, and "
                    f"{root / new} is gone; restore it, or remove the feature runs over "
                    f"{old} and delete the move record "
                    f"{move_record_path(self._ds, record)}"
                )
                continue
            if marked and self._written_again(old):
                if record.finished:
                    self._enter(state, old, new, earlier=True)
                    held = self._held_finding(record)
                    builder.add(held.with_action("reported") if apply else held)
                else:
                    root = self._ds.get_root("tracks")
                    builder.error(
                        f"{self.key}/{old}: tracks variant {old} was written again "
                        f"after it moved to {new}; delete {root / old}, run "
                        "`mosaic reindex --apply`, then `mosaic reconcile --apply`"
                    )
                continue
            if apply and not record.tracks_moved:
                record = replace(record, tracks_moved=True)
                write_move_record(self._ds, record)
            if record.finished:
                self._enter(state, old, new, earlier=True)
                continue
            old_root, new_root = Path(record.old_root), Path(record.new_root)
            if (
                old_root.exists()
                and new_root.exists()
                and _holds_entry_output(old_root)
            ):
                state.record_blocked(self.key, old)
                builder.error(
                    f"{self.key}/{old}: a recorded move to {new} left both "
                    f"{old_root} and {new_root}; move the incomplete one out of "
                    "the way and run `mosaic reconcile --apply` again"
                )
                continue
            self._enter(state, old, new)
            finding = self._finding(
                record,
                "the working root follows its tracks variant"
                if apply
                else "the working root follows its tracks variant when applied",
            )
            if not apply:
                builder.add(finding)
                continue
            try:
                unparsed = self._finish(record, builder)
            except ReconcileStopped:
                raise
            except Exception as exc:  # noqa: BLE001 - a bad record must not abort the sweep; the record stays and the error is listed (rw-losses-reported)
                builder.error(
                    f"{self.key}/{old}: cannot finish the recorded move "
                    f"{move_record_path(self._ds, record)}: {exc}"
                )
                continue
            builder.add(finding.with_action("relocated"))
            for message in unparsed:
                builder.error(f"{self.key}/{old}: {message}")
        if not apply:
            self._report_planned(state, builder, reported)
        return builder.build()

    def _enter(
        self, state: ReconcileState, old: str, new: str, *, earlier: bool = False
    ) -> None:
        """Name the move to the passes above, which relocate the runs over *old*."""
        if earlier:
            state.earlier.add((self.key, old))
        state.record_move("tracks", old, new)
        state.record_move(self.key, old, new)

    def _tracks_moved(self, old: str, new: str) -> bool:
        """Whether the tracks variant *old* is now *new*."""
        return self._has_variant(new) and not (
            self._has_variant(old) and holds_table(self._ds.get_root("tracks") / old)
        )

    def _has_variant(self, run_id: str) -> bool:
        """Whether the tracks variant *run_id* has a directory."""
        return (
            self._ds.has_root("tracks")
            and (self._ds.get_root("tracks") / run_id).exists()
        )

    def _written_again(self, old: str) -> bool:
        """Whether the tracks variant *old* has a directory and rows.

        A run refused every entry leaves a directory with no rows.
        """
        return self._has_variant(old) and old in set(
            read_tracks_index(self._ds)["run_id"]
        )

    def _held_finding(self, record: MoveRecord) -> ReconcileFinding:
        """What a finished record over a variant written again leaves to do."""
        old, new = record.old_address, record.new_address
        runs = runs_by_reading(self._ds, old, new)
        named = f"Feature runs from before the move: {_listed(runs['before'])}. "
        if runs["shared"]:
            named += (
                f"Cannot be told apart, to compute again: {_listed(runs['shared'])}. "
            )
        if runs["undecided"]:
            named += f"Undecided, not relocated: {_listed(runs['undecided'])}. "
        if runs["unplaced"]:
            named += (
                "No row tells what they read, to compute again: "
                f"{_listed(runs['unplaced'])}. "
            )
        if runs["source_moved"]:
            named += (
                "Over a linked variant that has moved since, to compute again: "
                f"{_listed(runs['source_moved'])}. "
            )
        if runs["mixed"]:
            named += (
                f"Partly over linked rows, to compute again: {_listed(runs['mixed'])}. "
            )
        return ReconcileFinding(
            key=self.key,
            verdict="identity_shift_recompute",
            old_address=old,
            new_address=new,
            index_path=tracks_index_path(self._ds),
            run_root=record.old_root,
            reason=(
                f"tracks variant {old} was written again after it moved to {new}. "
                f"{named}A pass relocates those from before the move whose "
                "features it can rebuild. For the rest, reconcile "
                "from a process that has their features registered, or delete "
                f"{move_record_path(self._ds, record)}, which gives up relocating "
                "them"
            ),
        )

    def _places(self, kind: str, old: str, new: str) -> tuple[str, str, str]:
        """The run index, ``""`` if none, and the old and new working roots."""
        kind_root = (
            self._ds.get_root(kind)
            if self._ds.has_root(kind)
            else self._ds.base_dir / tracking_root_default(kind)
        )
        index = str(kind_root / "index.csv") if kind in tracker_kinds() else ""
        return index, str(kind_root / old), str(kind_root / new)

    def _finding(self, record: MoveRecord, reason: str) -> ReconcileFinding:
        index_path = (
            Path(record.index_path)
            if record.index_path
            else tracks_index_path(self._ds)
        )
        return ReconcileFinding(
            key=self.key,
            verdict="identity_shift_relocatable",
            old_address=record.old_address,
            new_address=record.new_address,
            index_path=index_path,
            run_root=record.old_root,
            reason=reason,
        )

    def _report_planned(
        self, state: ReconcileState, builder: PassBuilder, reported: set[str]
    ) -> None:
        """Report, in a dry run, each move that the tracks pass would record."""
        planned = [
            (old, new)
            for (key, old), new in state.remap.items()
            if key == self.key and old not in reported
        ]
        for old, new in planned:
            variant = read_tracks_variant(self._ds.get_root("tracks"), old)
            if variant is None:
                builder.error(
                    f"{self.key}/{old}: the variant's params.json cannot be read"
                )
                continue
            kind = variant.op
            index_path, old_root, new_root = self._places(kind, old, new)
            record = MoveRecord(
                key=self.key,
                old_address=old,
                new_address=new,
                index_path=index_path,
                old_root=old_root,
                new_root=new_root,
                variant_kind=kind,
            )
            builder.add(
                self._finding(record, "the working root follows its tracks variant")
            )

    def _finish(self, record: MoveRecord, builder: PassBuilder) -> list[str]:
        """The steps of the move, each safe to repeat from its record.

        Returns:
            A message for each marker that does not parse and is left as it is.

        Raises:
            OSError: A file cannot be read, moved or written. The record stays.
        """
        settings = record.params_payload
        camera = None if settings is None else settings.get("camera")
        if settings is None or not isinstance(camera, str):
            raise ValueError("the record names no camera")
        params_hash = hash_params(settings)
        former = hash_params(
            {name: value for name, value in settings.items() if name != "camera"}
        )
        kind = record.variant_kind
        root = TRACKING_ROOTS[kind]
        old_root, new_root = Path(record.old_root), Path(record.new_root)
        ds = self._ds

        def moved(cell: str) -> str:
            return relocated_cell(ds, cell, old_root, new_root)

        # An index swept with both working roots has no rows to remap.
        if old_root.exists() or new_root.exists():
            require_index(record)
        unparsed: list[str] = []
        index = self._run_index(record)
        if index is not None:
            builder.backed_up(backup_index(index.path))
            drop_rows_of_deleted_target(ds, record, index)
        if old_root.exists() and not new_root.exists():
            _ = shutil.move(str(old_root), str(new_root))
        if new_root.is_dir():
            params_path = new_root / "run_params.json"
            if params_path.exists():
                atomic_write(
                    params_path,
                    lambda path: path.write_text(
                        json.dumps(json_ready(settings), indent=2)
                    ),
                )
            for work in sorted(path for path in new_root.iterdir() if path.is_dir()):
                for phase in root.phases:
                    path = phase_marker_path(work, phase)
                    try:
                        marker = _parsed_marker(path, phase)
                    except FileNotFoundError:
                        continue
                    except ValueError:
                        unparsed.append(f"{path} does not parse, and is left")
                        continue
                    write_phase_marker(
                        work,
                        marker.model_copy(
                            update={
                                "run_id": record.new_address,
                                # TRex records a digest of each phase's own
                                # parameters, which a camera does not change.
                                "params_hash": params_hash
                                if marker.params_hash == former
                                else marker.params_hash,
                                # The source of a run over an export lies in the
                                # working directory.
                                "source": moved(marker.source),
                                "recorded_output": moved(marker.recorded_output),
                            }
                        ),
                    )
        if index is not None:
            _ = index.remap_run_id(
                record.old_address,
                record.new_address,
                path_rewrite=moved,
                path_columns=("abs_path", *root.path_columns),
                cells={"camera": camera, "params_hash": params_hash},
                resolver=ds.resolve_path,
            )
        write_move_record(ds, replace(record, finished=True))
        return unparsed

    def _run_index(self, record: MoveRecord) -> MovableIndex | None:
        """The run index that *record* names, ``None`` when it names none or it is gone.

        Raises:
            ValueError: No run index is registered for the producer.
        """
        path = Path(record.index_path)
        if not record.index_path or not index_present(path):
            return None
        index = movable_run_index(record.variant_kind, path)
        if index is None:
            raise ValueError(f"no run index is registered for {record.variant_kind!r}")
        return index


def _listed(runs: list[str]) -> str:
    return ", ".join(runs) if runs else "none"


def _holds_entry_output(run_root: Path) -> bool:
    """Whether an entry directory of *run_root* holds a file.

    A run refused every entry writes only the run's own files beside the entry
    directories, and removes each entry directory that it leaves empty.
    """
    return any(
        path.is_symlink() or not path.is_dir()
        for work in run_root.iterdir()
        if work.is_dir()
        for path in work.rglob("*")
    )


def _parsed_marker(path: Path, phase: str) -> PhaseMarker:
    """The completion marker of *phase* at *path*.

    :func:`~mosaic.core.pipeline.markers.read_phase_marker` reads a marker that
    cannot be read as absent, which here would leave it naming the old id.

    Raises:
        OSError: The file cannot be read.
        ValueError: It is not a marker of *phase* that this release understands.
    """
    marker = PhaseMarker.model_validate_json(path.read_text())
    if marker.phase != phase or marker.schema_version > MARKER_SCHEMA_VERSION:
        raise ValueError(f"{path} is not a {phase} marker")
    return marker


register_identity_reconciler("tracking", TrackingReconciler)
