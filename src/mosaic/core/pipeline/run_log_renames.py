"""The run logs that name a renamed run, and the lines that give them its new id.

:meth:`RunLogs.read` folds the run logs of a dataset once, and
:meth:`RunLogs.follow` appends a ``run_id`` line to each ended log that names the
run that a rename moved, so every reader of run logs gives the new id. A feature
log whose tracks variants moved with it takes a ``tracks_variant`` line too.

Only the log of an ended attempt is written, because a run log has one writer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.pipeline.process_liveness import last_process_liveness
from mosaic.runlog import (
    append_to_ended_log,
    fold_run_records,
    parse_instant,
    parse_run_records,
    run_log_dir,
)

if TYPE_CHECKING:
    from mosaic.core.pipeline.rename_history import RenameEntry

__all__ = ["RunLogs"]

_WRITER_ENDED: Final = frozenset({"ended", "dead"})

type TracksRead = Callable[[Sequence[str], datetime | None], Sequence[str]]
"""The tracks variants that a log lists and its start, to the variants it lists now."""


@dataclass(slots=True)
class _Log:
    """What one run log folds to, of the fields that a rename reads."""

    path: Path
    execution_id: str
    kind: str
    target: str
    run_id: str
    tracks_variant: str
    started_at: str

    def names(self, rename: RenameEntry, op: str) -> bool:
        """Whether the log names the run that *rename* moved."""
        if self.run_id != rename.old_run_id:
            return False
        if rename.kind == "features":
            return self.kind == "feature" and self.target == rename.storage
        # A step that computes nothing records ``op`` and the op as its target.
        return (self.target if self.kind == "op" else self.kind) == op


def _records(path: Path) -> list[Mapping[str, object]]:
    """The records of the log at *path*, none when there is no such file.

    :func:`~mosaic.runlog.read_run_records` reads a file that the operating system
    refuses as empty. A rename would then leave that log under the old id and
    nothing would return to it, so any other ``OSError`` is raised.
    """
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return []
    return parse_run_records(content).records


def _fold(path: Path, records: Sequence[Mapping[str, object]]) -> _Log | None:
    """The log at *path* that holds *records*, ``None`` for no records."""
    snapshot = fold_run_records(path.stem, records)
    if snapshot is None:
        return None
    return _Log(
        path=path,
        execution_id=path.stem,
        kind=snapshot["kind"],
        target=snapshot["target"],
        run_id=snapshot["run_id"],
        tracks_variant=snapshot["tracks_variant"],
        started_at=snapshot["started_at"],
    )


@dataclass(slots=True)
class RunLogs:
    """The run logs of one dataset, read once for the renames of a pass."""

    _logs: list[_Log]
    _unread: list[Path]

    @classmethod
    def read(cls, base_dir: Path) -> RunLogs:
        """Fold each run log of the dataset at *base_dir* once.

        A log that cannot be read is kept by its path, and each
        :meth:`follow` tries it again.

        Args:
            base_dir: The dataset root.

        Returns:
            The logs, none when the dataset has no run-log directory.

        Raises:
            OSError: The directory exists and cannot be listed.
        """
        run_dir = run_log_dir(base_dir)
        try:
            paths = sorted(p for p in run_dir.iterdir() if p.suffix == ".jsonl")
        except FileNotFoundError:
            paths = []
        logs = cls([], [])
        for path in paths:
            try:
                logs._hold(path)
            except OSError:
                logs._unread.append(path)
        return logs

    def _hold(self, path: Path) -> None:
        """Fold the log at *path* and keep what it names.

        Raises:
            OSError: The log exists and cannot be read.
        """
        log = _fold(path, _records(path))
        if log is not None:
            self._logs.append(log)

    def follow(
        self,
        rename: RenameEntry,
        *,
        op: str,
        tracks_read: TracksRead | None,
        before: datetime | None = None,
    ) -> None:
        """Give each ended log that names the renamed run the new id.

        A matched log is read again just before its lines are written, because
        the first read can be old by then. It is left as it is when its last
        process has not ended, or when it no longer names the old id. A log that
        fails does not stop the others.

        Args:
            rename: The finished rename.
            op: The log kind that a tracks or label rename matches: the op's
                ``kind``, which a step that computes nothing records as its
                ``target``. A feature rename ignores it.
            tracks_read: From the tracks variants that a log lists and its start
                to the variants it lists now, ``None`` to leave the lists. A list
                that changes is written before the ``run_id`` line, so that a
                second pass after a stop still finds the log by its old id.
            before: Leave each log that started at or after this time, which
                names what was written under the old id since. A log without a
                readable start is changed.

        Raises:
            OSError: A log cannot be read, or a matched one cannot be written.
                The other logs have their lines.
        """
        failures: list[OSError] = []
        for path in tuple(self._unread):
            try:
                self._hold(path)
            except OSError as exc:
                failures.append(exc)
            else:
                self._unread.remove(path)
        for position, held in enumerate(self._logs):
            if not held.names(rename, op):
                continue
            try:
                self._write(position, held, rename, op, tracks_read, before)
            except OSError as exc:
                failures.append(exc)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise OSError("; ".join(map(str, failures)))

    def _write(
        self,
        position: int,
        held: _Log,
        rename: RenameEntry,
        op: str,
        tracks_read: TracksRead | None,
        before: datetime | None,
    ) -> None:
        """Write the lines of *rename* into the log *held*, if it still takes them."""
        records = _records(held.path)
        log = _fold(held.path, records)
        if log is None or not log.names(rename, op):
            return
        started = parse_instant(log.started_at)
        if before is not None and started is not None and started >= before:
            return
        # The status of the whole fold keeps the end of an earlier process,
        # so a resumed attempt that still runs would read as ended.
        if last_process_liveness(log.execution_id, records) not in _WRITER_ENDED:
            return
        tracks_variant = log.tracks_variant
        if tracks_read is not None and tracks_variant:
            read = tracks_read(tracks_variant.split(","), started)
            # The form that ``JsonlRunLog.tracks_variant`` writes.
            tracks_variant = ",".join(sorted({v for v in read if v}))
            if tracks_variant != log.tracks_variant:
                append_to_ended_log(
                    log.path,
                    {"ev": "tracks_variant", "tracks_variant": tracks_variant},
                )
        append_to_ended_log(
            log.path,
            {
                "ev": "run_id",
                "run_id": rename.new_run_id,
                "renamed_from": rename.old_run_id,
                "renamed_at": rename.renamed_at.isoformat(),
            },
        )
        self._logs[position] = replace(
            log, run_id=rename.new_run_id, tracks_variant=tracks_variant
        )
