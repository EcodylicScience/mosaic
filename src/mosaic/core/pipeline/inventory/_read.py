"""Every index one inventory reads, read exactly once.

``mosaic`` holds no caching decorators anywhere, and the cost shows: one
``Dataset.reconcile`` call makes three full passes over every index in the
dataset, because three separate walks each open the files for themselves. An
inventory would make that worse -- the run enumerator, the row reader and the
drift check all want the same feature index.

This is not a store and it is not shared between calls. It is one object living
for the length of one scan, holding what it has already read so it does not read
it again a moment later. Anything longer-lived revalidates through
``cache.py``, and the stamps that makes possible are collected here as a
by-product of reading rather than by a second walk over the same files.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from mosaic.core.pipeline.index_commit import stamp_with_overlay
from mosaic.core.pipeline.index_stamp import IndexStamp
from mosaic.core.pipeline.parquet_reader import ParquetFooterMemo
from mosaic.core.pipeline.process_liveness import snapshot_liveness
from mosaic.core.pipeline.tracks_identity import VariantSidecar
from mosaic.core.pipeline.tracks_index import TracksCameras
from mosaic.runlog import (
    TERMINAL_STATUSES,
    RunLogSnapshot,
    batch_commit_state,
    commit_execution_id,
    parse_instant,
    read_run_records,
    read_runs,
    record_text,
    run_log_dir,
)


if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset


__all__ = ["IndexReader"]


class IndexReader:
    """One scan's view of the index files, each read at most once.

    Keyed on the resolved path, so two roots reaching one file through different
    routes share the read rather than disagreeing about it. *footers* is the
    memo of parquet footers that a holder of several scans keeps between them.
    """

    def __init__(self, footers: ParquetFooterMemo | None = None) -> None:
        self.footers: ParquetFooterMemo = (
            ParquetFooterMemo() if footers is None else footers
        )
        self._frames: dict[Path, pd.DataFrame] = {}
        self._stamps: dict[Path, IndexStamp] = {}
        self._attempts: dict[Path, dict[str, bool]] = {}
        self._sidecars: dict[Path, VariantSidecar | None] = {}
        self._cameras: dict[Path, TracksCameras] = {}

    def tracks_cameras(self, ds: Dataset) -> TracksCameras:
        """The camera reader of *ds*, which reads each variant record once."""
        held = self._cameras.get(ds.base_dir)
        if held is None:
            held = TracksCameras(ds, self._sidecars)
            self._cameras[ds.base_dir] = held
        return held

    def frame(self, path: Path, reader: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        """The frame at *path*, read once per instance.

        *reader* is required rather than defaulted to a bare ``read_csv``,
        because every index here has a typed reader and a bare one corrupts
        cells: an all-digit ``run_id`` comes back as an integer and a blank cell
        as a float NaN. Making the caller name its reader is what stops this
        becoming the place that reintroduces that.

        The stamp of *path* counts the uncommitted changes that this process holds for
        it, which its reader merges over the file in attempt mode, so a view built
        before such a change reads as moved after it.

        Args:
            path: The index CSV, stamped whether or not the read succeeds.
            reader: Produces the frame. Expected to answer an absent file with an
                empty frame, which every typed reader in the package does.

        Returns:
            The frame, or an empty one if *reader* raised. Never an exception:
            each pass over an inventory decides what an absent index means, and
            for all of them it means "nothing here" rather than "error".
        """
        key = self._key(path)
        cached = self._frames.get(key)
        if cached is not None:
            return cached
        self._stamps[key] = stamp_with_overlay(path)
        try:
            frame = reader()
        except (OSError, ValueError, KeyError):
            frame = pd.DataFrame()
        self._frames[key] = frame
        return frame

    def run_ended(self, base_dir: Path, run_id: str) -> bool:
        """Whether every attempt that named *run_id* in *base_dir*'s run-logs has ended.

        An attempt has ended when its log records a terminal event, or when
        :func:`~mosaic.core.pipeline.process_liveness.snapshot_liveness` finds its
        process gone. One that may still run, or that cannot be judged, has not.
        An attempt that recorded its index rows in a batch has also not ended until
        its batch's commit has: its rows reach the index only through the commit, so
        output files that run ahead of the rows are not damage while the commit is
        pending, and are once the commit ended without rowing them. A commit that
        ended is ``committed``, ``failed`` or given up, and a failed commit that the
        gate places again reads as pending from the start of the new one. An attempt
        whose ``started`` event is not visible has not ended either, since a host
        that lags behind the share cannot tell it from one in a batch. A run that no
        log names has no attempt to have ended, and reads ``False``.

        The logs of a dataset are read once per instance, at the first call. The
        run-log files are not stamped, so a held inventory does not notice an
        attempt that ends without writing an index row.
        """
        key = self._key(run_log_dir(base_dir))
        ended = self._attempts.get(key)
        if ended is None:
            ended = dict[str, bool]()
            for snapshot in read_runs(key):
                name = snapshot["run_id"]
                settled = snapshot_liveness(snapshot) in (
                    "ended",
                    "dead",
                ) and _batch_commit_ended(base_dir, snapshot)
                ended[name] = ended.get(name, True) and settled
            self._attempts[key] = ended
        return ended.get(run_id, False)

    def stamps(self) -> dict[Path, IndexStamp]:
        """What this reader touched, and what it looked like. A copy."""
        return dict(self._stamps)

    def note(self, path: Path) -> None:
        """Stamp *path* without reading it.

        For a file whose *existence* was consulted but whose contents were not,
        so a later revalidation still notices it appearing or going away.
        """
        key = self._key(path)
        if key not in self._stamps:
            self._stamps[key] = stamp_with_overlay(path)

    @staticmethod
    def _key(path: Path) -> Path:
        try:
            return path.resolve()
        except OSError:
            return path


def _batch_commit_ended(base_dir: Path, snapshot: RunLogSnapshot) -> bool:
    """Whether the commit of the batch that *snapshot*'s attempt wrote its rows in ended.

    An attempt of no batch has nothing to commit. An attempt whose ``started`` event
    is not visible reads as not ended: its snapshot has no start, and a host that
    lags behind the share cannot tell it from one in a batch.
    """
    if not snapshot["started_at"]:
        return False
    batch = snapshot["rows_batch"]
    if not batch:
        return True
    if batch_commit_state(base_dir, batch).status != "pending":
        return True
    return _inline_commit_failed(base_dir, snapshot)


def _inline_commit_failed(base_dir: Path, snapshot: RunLogSnapshot) -> bool:
    """Whether an attempt that committed its own rows ended with that commit failed.

    The attempt's terminal event carries ``commit: failed`` when its commit could
    not take the claim or was interrupted, and the commit run-log may then be absent
    or not terminal. The commit is placed again by writing a ``started`` event to
    that run-log, after the attempt's terminal event, and reads as pending from then.
    """
    name = snapshot["execution_id"]
    if snapshot["rows_batch"] != name:
        return False
    records = read_run_records(run_log_dir(base_dir), name)
    last_start = max(
        (number for number, rec in enumerate(records) if rec.get("ev") == "started"),
        default=-1,
    )
    terminals = [
        rec for rec in records[last_start + 1 :] if rec.get("ev") in TERMINAL_STATUSES
    ]
    if not terminals or terminals[-1].get("commit") != "failed":
        return False
    ended_at = parse_instant(record_text(terminals[-1], "t"))
    if ended_at is None:
        return True
    for rec in read_run_records(run_log_dir(base_dir), commit_execution_id(name)):
        if rec.get("ev") != "started":
            continue
        resumed_at = parse_instant(record_text(rec, "t"))
        if resumed_at is not None and resumed_at > ended_at:
            return False
    return True
