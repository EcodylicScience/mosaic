"""Which earlier run of a step its estimate is taken from, or why there is none.

An estimate reads what an earlier attempt of the same storage and feature version
cost from that attempt's run-log. A run *counts* when it finished, was no cache
hit and no probe, fitted or computed an entry, and its ``params.json`` records
the step's frame range, time range, overlap and join (:class:`RowsRead`). Input
rows are counted from file footers, which a filter does not reduce, and the
params digest covers none of the four. A run of a feature definition also counts
only when its ``params.json`` records the digest of the step's definition,
because other files of a definition keep its storage and may keep its version.
Of the runs that count, the newest with the params of the step wins, else the
newest.

Where the candidates come from depends on the step. A fit is found through the
dataset's own feature index: ``fit_scope.json`` of each run of the version names
the attempt that fitted it. Nothing links another run to its log, so for any
other step the candidates are the newest run-logs whose ``started`` line names the
storage and a machine, which only the process that runs a job writes. Linked
datasets are not searched.

Reading is bounded: at most :data:`FIRST_LINE_LOGS` first lines, the fit records
of at most :data:`FIT_RUNS_READ` runs of a version, those with the newest index
rows, the ``params.json`` of each run that a log read names, for a definition
also that of those indexed runs, and :data:`LOGS_READ_PER_STORAGE` whole logs per
storage, of which at most :data:`COUNTED_RUNS` that count are compared. Nothing
here writes, and a missing, broken or vanishing index, record, log or
``params.json`` gives a reason rather than an error.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.filter_bounds import TimeWindow
from mosaic.run_cost import RunCost, run_cost_from_read
from mosaic.runlog import (
    FirstLine,
    fold_run_records,
    read_first_lines,
    read_run_log,
    run_log_dir,
)

from ..fit_scope import FitScope, read_fit_scope
from ..index import feature_index, feature_index_path, feature_run_root
from ..input_join import InputJoin
from ..inventory.params import RunParams, read_run_params

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["LastRun", "LastRuns", "NoLastRun", "RowsRead", "RunSearch"]

FIRST_LINE_LOGS: Final = 500
"""How many of the newest run-logs have their first line read."""

FIRST_LINE_BYTES: Final = 4096
"""The most bytes read of each of those logs."""

FIT_RUNS_READ: Final = 500
"""The most runs of one version whose fit records are read."""

LOGS_READ_PER_STORAGE: Final = 10
"""The most whole logs read for one storage."""

COUNTED_RUNS: Final = 5
"""How many runs that count end the search."""

_NO_EARLIER_RUN: Final = "no earlier run"
_NONE_OVER_THESE_ROWS: Final = (
    "no earlier run over the same frames and with the same overlap and join"
)
_ROWS_NOT_KNOWN: Final = (
    "the frames that the earlier run covered are not recorded or cannot be read"
)
_UNREADABLE_INDEX: Final = "the feature index cannot be read"


type RowsMatch = Literal["same", "other", "unknown"]
"""Whether a run read the rows of a step, other rows, or rows that are not known."""


@dataclass(frozen=True, slots=True)
class RowsRead:
    """Which rows of its inputs a run reads and how it merges them.

    Attributes:
        frame_range: The first frame and the frame after the last, ``None`` for an
            open bound.
        time_range: The window of ``time`` in seconds.
        overlap_frames: The frames read from neighboring entries.
        join: The declared merge, ``None`` when none is declared.
    """

    frame_range: tuple[int | None, int | None] = (None, None)
    time_range: TimeWindow = TimeWindow()
    overlap_frames: int = 0
    join: InputJoin | None = None

    def compare(self, params: RunParams) -> RowsMatch:
        """How the rows that *params* records compare with these.

        Every ``params.json`` of a run records its frame range as two bounds, each
        a frame or ``None``, so one without that says nothing of the rows. A file
        without a time range, an overlap or a join was written before the run
        could be given one, and reads as none.
        """
        bounds = params.frame_range
        if len(bounds) != 2 or not all(
            bound is None or isinstance(bound, int) for bound in bounds
        ):
            return "unknown"
        same = (
            bounds == list(self.frame_range)
            and (params.time_range or [None, None]) == list(self.time_range)
            and params.overlap_frames == self.overlap_frames
            and params.join == self.join
        )
        return "same" if same else "other"


@dataclass(frozen=True, slots=True)
class RunSearch:
    """What the last run of one step is looked for with.

    Attributes:
        storage: The step's feature storage directory.
        version: The feature's version.
        fits: Whether the step fits or depends on its scope. Both write a fit
            record, which the candidates then come from.
        definition: The digest of the feature definition that the step runs,
            ``None`` for a built-in feature.
        rows_read: The rows that the step reads and how it merges them.
    """

    storage: str
    version: str
    fits: bool
    definition: str | None
    rows_read: RowsRead


@dataclass(frozen=True, slots=True)
class LastRun:
    """The run a step's estimate is taken from.

    Attributes:
        cost: What the attempt cost.
        finished_at: When it finished.
        same_params: Whether it ran with the params of the step.
        one_of_several: Whether it may be one attempt of several, such as one task
            of a job array: it recorded its rows in another batch than its own.
        rows: The input rows it computed, or, for a fit over its own stream,
            those the fit read. ``None`` for a fit whose training set is not its
            stream, or that applied another fit.
    """

    cost: RunCost
    finished_at: str
    same_params: bool
    one_of_several: bool
    rows: int | None


@dataclass(frozen=True, slots=True)
class NoLastRun:
    """Why no earlier run stands for a step.

    Attributes:
        reason: The sentence, without the step's name.
    """

    reason: str


@dataclass(frozen=True, slots=True)
class _Candidate:
    """An attempt that may be the last run, and the fit record that named it."""

    execution_id: str
    record: FitScope | None = None


@dataclass(frozen=True, slots=True)
class _Fitted:
    """The attempts that fitted the runs of one version of a storage.

    Attributes:
        candidates: The attempts, newest first.
        runs_left_out: Whether the version has more runs than were read.
    """

    candidates: tuple[_Candidate, ...] = ()
    runs_left_out: bool = False


@dataclass(frozen=True, slots=True)
class _Attempt:
    """One whole log, read and folded."""

    cost: RunCost
    finished_at: str
    cache_hit: bool
    rows_batch: str

    def counts(self, version: str) -> bool:
        """Whether this attempt stands for a run of *version*."""
        cost = self.cost
        return (
            cost.status == "finished"
            and not self.cache_hit
            and not cost.probe
            and cost.feature_version == version
            and (cost.fit_seconds > 0 or cost.entries_measured > 0)
        )


@dataclass(frozen=True, slots=True)
class _Found:
    """What the search of one step found.

    Attributes:
        counted: The runs that count, newest first.
        records: The fit record that named each, for a step that fits.
        reason: Why ``counted`` is empty, ``""`` when it is not.
    """

    counted: tuple[_Attempt, ...] = ()
    records: tuple[FitScope | None, ...] = ()
    reason: str = ""


class LastRuns:
    """Finds the last run of each step of one call, over reads they share.

    The first lines are read once, when a step first needs them, and so are the
    index of a version of a storage, each fit record and each whole log,
    whichever step reads it first. The reads of a storage are spent in
    the order of *searches*, and the answer for a step uses only the logs read up
    to its own turn. It is therefore the same whether the step is asked alone,
    first or last, so long as *searches* lists the steps that come before it.

    Args:
        ds: The dataset whose runs are searched.
        searches: What to look for, by step id, in plan order. Every step that
            computes something and comes before one that is asked about belongs
            in it, whether or not it is asked about.
    """

    def __init__(self, ds: Dataset, searches: Mapping[str, RunSearch]) -> None:
        self._ds: Dataset = ds
        self._searches: dict[str, RunSearch] = dict(searches)
        self._order: list[str] = list(self._searches)
        self._run_dir = run_log_dir(ds.base_dir)
        self._first_lines: list[FirstLine] | None = None
        # By storage, version and definition digest, ``None`` for an index that
        # cannot be read.
        self._fitted: dict[tuple[str, str, str | None], _Fitted | None] = {}
        # By storage and run id, ``None`` for a ``params.json`` that does not read.
        self._params: dict[tuple[str, str], RunParams | None] = {}
        self._records: dict[tuple[str, str], FitScope | None] = {}
        self._logs: dict[str, dict[str, _Attempt | None]] = {}
        self._found: dict[str, _Found] = {}

    def find(self, step_id: str, params_digest: str | None) -> LastRun | NoLastRun:
        """The last run of the step *step_id*.

        Args:
            step_id: A key of the searches this object was made with.
            params_digest: The digest of the step's params as they enter its run
                id, ``None`` when it cannot be told yet, which no run matches.

        Returns:
            The run, or why there is none.

        Raises:
            KeyError: *step_id* is not among the searches.
        """
        search = self._searches[step_id]
        found = self._search_through(step_id)
        if not found.counted:
            return NoLastRun(found.reason)
        position = next(
            (
                index
                for index, attempt in enumerate(found.counted)
                if params_digest is not None
                and attempt.cost.params_digest == params_digest
            ),
            0,
        )
        attempt = found.counted[position]
        cost = attempt.cost
        return LastRun(
            cost=cost,
            finished_at=attempt.finished_at,
            same_params=params_digest is not None
            and cost.params_digest == params_digest,
            one_of_several=attempt.rows_batch not in ("", cost.execution_id),
            rows=self._rows(search.storage, cost, found.records[position]),
        )

    def _rows(self, storage: str, cost: RunCost, record: FitScope | None) -> int | None:
        """The rows the run computed, or those its fit read, when that is known."""
        if cost.fit_seconds <= 0:
            return cost.rows_measured
        if record is None and cost.run_id:
            record = self._fit_record(storage, cost.run_id)
        if record is None or record.source != "stream" or record.via:
            return None
        return cost.fit_input_rows

    def _search_through(self, step_id: str) -> _Found:
        """Search every step up to *step_id* that has not been searched yet."""
        for earlier in self._order[: self._order.index(step_id) + 1]:
            if earlier not in self._found:
                self._found[earlier] = self._search(self._searches[earlier])
        return self._found[step_id]

    def _search(self, search: RunSearch) -> _Found:
        """Read the candidates of *search*, newest first, until enough count."""
        runs_left_out = False
        if search.fits:
            fitted = self._fit_candidates(search)
            if fitted is None:
                return _Found(reason=_UNREADABLE_INDEX)
            candidates = fitted.candidates
            runs_left_out = fitted.runs_left_out
        else:
            candidates = self._logged_candidates(search.storage)
        logs = self._logs.setdefault(search.storage, {})
        counted: list[_Attempt] = []
        records: list[FitScope | None] = []
        passed_over: set[RowsMatch] = set()
        for candidate in candidates:
            if len(counted) == COUNTED_RUNS:
                break
            execution_id = candidate.execution_id
            if execution_id not in logs:
                if len(logs) >= LOGS_READ_PER_STORAGE:
                    continue
                logs[execution_id] = self._read(execution_id)
            attempt = logs[execution_id]
            if (
                attempt is None
                or not attempt.counts(search.version)
                or not self._ran_definition(search, attempt.cost.run_id)
            ):
                continue
            match = self._rows_match(search, attempt.cost.run_id)
            if match != "same":
                passed_over.add(match)
                continue
            counted.append(attempt)
            records.append(candidate.record)
        if counted:
            return _Found(tuple(counted), tuple(records))
        if len(logs) >= LOGS_READ_PER_STORAGE:
            return _Found(
                reason=f"{_NO_EARLIER_RUN} among the {LOGS_READ_PER_STORAGE} logs "
                "read for this storage"
            )
        if runs_left_out:
            return _Found(
                reason=f"{_NO_EARLIER_RUN} among the {FIT_RUNS_READ} newest runs of this version"
            )
        # A run known to have read other rows says more than one that says nothing.
        if "other" in passed_over:
            return _Found(reason=_NONE_OVER_THESE_ROWS)
        if "unknown" in passed_over:
            return _Found(reason=_ROWS_NOT_KNOWN)
        return _Found(reason=_NO_EARLIER_RUN)

    def _ran_definition(self, search: RunSearch, run_id: str) -> bool:
        """Whether the run is one of the definition that *search* names, if any."""
        if search.definition is None:
            return True
        params = self._run_params(search.storage, run_id)
        definition = None if params is None else params.definition
        return definition is not None and definition.digest == search.definition

    def _rows_match(self, search: RunSearch, run_id: str) -> RowsMatch:
        """How the rows of the run compare with those that *search* names."""
        params = self._run_params(search.storage, run_id)
        return "unknown" if params is None else search.rows_read.compare(params)

    def _run_params(self, storage: str, run_id: str) -> RunParams | None:
        """The ``params.json`` of a run of this dataset, ``None`` when it does not read."""
        if not run_id:
            return None
        key = (storage, run_id)
        if key not in self._params:
            run_root = feature_run_root(self._ds, storage, run_id)
            self._params[key] = read_run_params(run_root).params
        return self._params[key]

    def _fit_record(self, storage: str, run_id: str) -> FitScope | None:
        """The fit record of a run of this dataset, ``None`` when it does not read."""
        key = (storage, run_id)
        if key not in self._records:
            try:
                record = read_fit_scope(feature_run_root(self._ds, storage, run_id))
            except UnicodeDecodeError:  # the reader raises for bytes that are no text
                record = None
            self._records[key] = record
        return self._records[key]

    def _fit_candidates(self, search: RunSearch) -> _Fitted | None:
        """The attempts that fitted the runs of the storage, newest first.

        The runs are those of the version in this dataset's own index. Of more
        than :data:`FIT_RUNS_READ`, those with the newest rows are read. A run of
        another definition digest, or whose record cannot be read or names no
        attempt, is passed over.

        Returns:
            The attempts, ``None`` when the index cannot be read.
        """
        key = (search.storage, search.version, search.definition)
        if key not in self._fitted:
            self._fitted[key] = self._read_fitted(search)
        return self._fitted[key]

    def _read_fitted(self, search: RunSearch) -> _Fitted | None:
        """Read the index of the storage and the fit records of its runs.

        The attempts are ordered by their ids, which sort by the time they were
        made, and not by the runs' rows: applying a fit to further entries adds
        newer rows to an old run.
        """
        storage = search.storage
        path = feature_index_path(self._ds, storage)
        try:
            rows = feature_index(path).read()
            of_version = rows.loc[rows["version"] == search.version]
            newest: dict[str, str] = {}
            for run_id, started_at in zip(
                of_version["run_id"].tolist(),
                of_version["started_at"].tolist(),
                strict=True,
            ):
                run, started = str(run_id), str(started_at)
                newest[run] = max(started, newest.get(run, started))
        except FileNotFoundError:
            return _Fitted()
        except Exception:  # whatever an index holds that does not read
            return None
        runs = sorted(newest, key=lambda run: (newest[run], run), reverse=True)
        attempts: dict[str, FitScope] = {}
        for run_id in runs[:FIT_RUNS_READ]:
            if not self._ran_definition(search, run_id):
                continue
            record = self._fit_record(storage, run_id)
            if record is not None and record.execution_id:
                attempts[record.execution_id] = record
        return _Fitted(
            candidates=tuple(
                _Candidate(execution_id, attempts[execution_id])
                for execution_id in sorted(attempts, reverse=True)
            ),
            runs_left_out=len(runs) > FIT_RUNS_READ,
        )

    def _logged_candidates(self, storage: str) -> list[_Candidate]:
        """The newest attempts whose first line names *storage* and a machine."""
        if self._first_lines is None:
            self._first_lines = read_first_lines(
                self._run_dir, limit=FIRST_LINE_LOGS, max_bytes=FIRST_LINE_BYTES
            )
        return [
            _Candidate(line.execution_id)
            for line in self._first_lines
            if line.target == storage and line.kind == "feature" and line.names_machine
        ]

    def _read(self, execution_id: str) -> _Attempt | None:
        """The whole log of *execution_id*, ``None`` when it is gone or empty."""
        read = read_run_log(self._run_dir, execution_id)
        cost = run_cost_from_read(execution_id, read)
        snapshot = fold_run_records(execution_id, read.records)
        if cost is None or snapshot is None:
            return None
        return _Attempt(
            cost=cost,
            finished_at=snapshot["finished_at"],
            cache_hit=snapshot["cache_hit"],
            rows_batch=snapshot["rows_batch"],
        )
