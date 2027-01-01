"""The work of one entry of a feature run, in every mode and at every worker count.

One path computes an entry wherever it runs, in the run's own thread, a pool thread
or a worker process: load the input unless the run handed it over, check the input's
columns, refuse an arena-blind input that spans arenas, apply, trim under overlap,
and write the output. Under overlap the load reads the entry's input and its
neighboring entries' inputs. The task reads the entry's inputs and writes the entry's
output, and nothing else. The run's process alone writes the index and the run-log,
from the report the task returns.

An entry error (missing pair rows, a table that cannot be converted when it is read, of
the entry or of a neighbor, the column check, the arena refusal, ``apply``, a trim or an
Arrow conversion that refuses the entry's data) raises, and the run records it as the
entry's loss. A feature that reads its series across a recording has its members read
and its window applied after the entry's own load, so an error of a member, an
unreadable file included, is such an entry error too. An input failure (any other error
of the load) and an output failure (any other error of the trim or the write, an
``OSError`` above all) are returned as an
:class:`~mosaic.core.pipeline.entry_pool.EntryFailure`, and the run raises it as its own
failure.
"""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core._pair_counts import collect_pair_counts
from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.helpers import make_entry_key
from mosaic.core._uncovered_labels import LabeledFrames, collect_uncovered_rows
from mosaic.core.timebase import IrregularNotice, collect_irregular_notices

from ._loaders import LoadSpec
from ._utils import FeatureMeta
from ._views import ViewMissing
from .admission import WorkerMeasure
from .arena_guard import refuse_arena_blind
from .column_contract import check_input_columns
from .converted_table import SourceReadFailed
from .entry_pool import EntryFailure, worker_dataset
from .input_join import InputJoin
from .loading import (
    EMPTY_INPUT_REFUSALS,
    ColumnProjection,
    CoreSelector,
    EntryRowsMissing,
    UnmatchedRows,
    core_selector,
    entry_bounds_filters,
    load_entry_data,
    load_neighbor,
    load_parquet_dataframe,
    nn_pair_filter,
    with_neighbors,
)
from .memory_watch import (
    NonreclaimablePeak,
    max_rss_bytes,
    peak_nonreclaimable_while,
    process_nonreclaimable_bytes,
    process_rss_bytes,
)
from .pacing import PacedCollector
from .parquet_reader import (
    FooterRecord,
    ParquetFooterMemo,
    memoized_footers,
    release_arrow_memory,
)
from .series_cell import SeriesReach
from .series_context import (
    MemberRows,
    SeriesLoad,
    StreamedEntry,
    StreamEvent,
    StreamPart,
    stream_part,
    walk_width,
)
from .types import (
    COLUMNS,
    AppliesViews,
    ReadsSeriesContext,
    SeriesContext,
    SeriesWindow,
)
from .writers import (
    FeatureOutput,
    is_entry_output_error,
    refuse_complex_columns,
    trim_feature_output,
    write_output,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.session_clock import PairCounts

    from .table_reference import TableReference
    from .types import Feature, NNResult

__all__ = [
    "EntryLoad",
    "EntryReport",
    "EntryTask",
    "NeighborLoad",
    "Overlap",
    "PairFilter",
    "SeriesProbe",
    "apply_noting_irregular_time",
    "apply_series",
    "check_entry_table",
    "load_entry_table",
    "probe_series_context",
    "run_entry",
    "run_entry_in_process",
    "run_streamed_entry",
    "stream_recording_part",
]


def apply_noting_irregular_time[A, T](
    apply: Callable[[A], T], table: A
) -> tuple[T, tuple[IrregularNotice, ...]]:
    """Run *apply* on *table* and return what it returned with the notices it raised.

    *table* is what *apply* takes: one table, or the table of each camera.

    A method that reads its rows as evenly spaced warns when a table steps
    unevenly (:func:`~mosaic.core.timebase.warn_if_irregular`). The notices are
    collected where the entry runs, a worker process included, and returned beside
    the output so the calling process records them in the run-log.
    """
    with collect_irregular_notices() as notices:
        output = apply(table)
    return output, tuple(notices)


@dataclass(frozen=True)
class PairFilter:
    """The nearest-neighbor filter of one entry's load, as its worker builds it.

    Attributes:
        dataset: What :func:`~mosaic.core.pipeline.entry_pool.dataset_ref` gave
            for the run's mode: the dataset itself for a thread, the manifest
            path for a process, which opens it.
        spec: The nearest-neighbor run whose table gives each individual's
            neighbor.
        group: The entry's group.
        sequence: The entry's sequence.
    """

    dataset: Dataset | str
    spec: NNResult
    group: str
    sequence: str


@dataclass(frozen=True)
class NeighborLoad:
    """The load of a neighboring entry's input, read as context around an entry.

    Attributes:
        file_specs: The neighboring entry's input files and how each is read, in
            declared order.
        pair_filter: The nearest-neighbor filter of the neighboring entry, built
            from that entry's group and sequence, ``None`` for none.
        entry_key: The entry's key, which a series walk names. Blank for a
            neighbor under overlap.
        missing_inputs: Under a declared merge, the positions of the later
            inputs that hold no file for the entry. Read by a series walk, whose
            member the merge then refuses. Empty for a neighbor under overlap.
    """

    file_specs: tuple[tuple[TableReference, LoadSpec], ...]
    pair_filter: PairFilter | None
    entry_key: str = ""
    missing_inputs: tuple[int, ...] = ()


@dataclass(frozen=True)
class Overlap:
    """The neighboring entries read around an entry, and the width of the window.

    Attributes:
        frames: The frames kept of each neighboring entry: the last of the
            previous entry's and the first of the following entry's.
        previous: The entry before, ``None`` where the entry has none.
        following: The entry after, ``None`` where the entry has none.
    """

    frames: int
    previous: NeighborLoad | None
    following: NeighborLoad | None


@dataclass(frozen=True)
class EntryLoad:
    """The load of one entry's input, as the run hands it to the worker that loads it.

    Attributes:
        entry_key: The entry's manifest key, which the time window's error names.
        file_specs: The entry's input files and how each is read, in declared
            order.
        projection: The columns read from each input, ``None`` for every column.
        expands_individuals: Whether the load widens individual-level inputs onto
            the pair rows of input 0 and raises
            :class:`~mosaic.core.pipeline.loading.PairRowsMissing` (an
            :class:`~mosaic.core.pipeline.loading.EntryRowsMissing`) when input 0
            holds none.
        pair_filter: The nearest-neighbor filter that the load applies first,
            ``None`` for none.
        overlap: The neighboring entries read around the entry. The load takes
            the frame interval of the entry's own rows, adds the windows of the
            neighboring entries, and the output is trimmed to the interval.
            ``None`` without overlap, where the output is not trimmed.
        frame_start: The first frame kept, ``None`` for no lower bound.
        frame_end: The frame after the last kept, ``None`` for no upper bound.
        time_window: The window of ``time`` kept.
        footers: The footers of the inputs that the run read to size the entry,
            each keyed by the path spelled as in *file_specs*. The load parses
            only the footers of inputs that are missing here or moved since.
        join: The step's declared merge, ``None`` for the undeclared one.
        missing_inputs: The positions of the later inputs that hold no file for
            the entry, which the declared merge refuses before it reads a file,
            and over views the positions of the cameras that hold none.
        series: The members of the entry's recording part that a series walk
            reads around the entry, ``None`` for a feature that does not read
            its series across a recording. Each member is loaded whole with the
            entry's merge, projection and filters.
        views: The cameras of a feature over views, in sorted order, those that
            hold no table of the entry included, ``None`` for any other feature.
            A table of *file_specs* belongs to the next camera whose position is
            not in *missing_inputs*, and each is loaded on its own.
        views_over_runs: Whether each view is a feature run. An entry whose
            tables all have no rows then writes nothing. Over tracks variants a
            table of no rows is read as that camera's frame in *empty_tables*.
        empty_tables: Over tracks variants, the frame of no rows of each camera
            whose table of the entry has none, with the columns of its variant,
            ``None`` when no table of the variant has rows. A camera whose table
            has no rows and has no frame here lacks the entry.
        view_causes: Over views, why each camera that the entry lacks has no
            table (:func:`~mosaic.core.pipeline._views.missing_view_causes`).
    """

    entry_key: str
    file_specs: tuple[tuple[TableReference, LoadSpec], ...]
    projection: ColumnProjection | None
    expands_individuals: bool
    pair_filter: PairFilter | None
    overlap: Overlap | None
    frame_start: int | None
    frame_end: int | None
    time_window: TimeWindow
    footers: tuple[FooterRecord, ...]
    join: InputJoin | None = None
    missing_inputs: tuple[int, ...] = ()
    series: SeriesLoad[NeighborLoad] | None = None
    views: tuple[str, ...] | None = None
    views_over_runs: bool = False
    empty_tables: Mapping[str, pd.DataFrame | None] = field(
        default_factory=dict[str, pd.DataFrame | None], compare=False
    )
    view_causes: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True, eq=False)
class EntryTask:
    """One entry to compute, as the run hands it to a worker.

    A task may hold a frame, so it compares by identity.

    Attributes:
        meta: The entry and its output path.
        source: The entry's input, either loaded by the run or the load that the
            task runs.
        arena_count: The arenas of the entry's recording, as
            :func:`~mosaic.core.pipeline.arena_guard.entry_arena_count` counts
            them, for an arena-blind feature. ``None`` for any other feature.
        covered: The frames that each label file of this entry covers, by its
            path (:mod:`~mosaic.core._uncovered_labels`).
    """

    meta: FeatureMeta
    source: pd.DataFrame | EntryLoad
    arena_count: int | None = None
    covered: Mapping[Path, LabeledFrames] = field(
        default_factory=dict[Path, LabeledFrames]
    )

    @property
    def key(self) -> str:
        """The entry's key."""
        return make_entry_key(self.meta.group, self.meta.sequence)


@dataclass(frozen=True)
class EntryReport:
    """What one entry's task wrote, returned once its output is in place.

    Attributes:
        written: Whether the task wrote an output. A load of no rows writes none,
            and its other figures are 0.
        rows: The rows of the output written.
        output_bytes: The memory of the output frame, its index included, 0 for
            no output.
        input_bytes: The memory of the table the task loaded, its index included,
            0 for a table the run handed over, which the run counted.
        notices: The uneven-time notices that ``apply`` raised.
        unmatched: The rows that the merge of the entry's own load left out, one
            record for each input position that dropped rows. Also carried by a
            report that is not ``written``, where input 0 or the filters left no
            row to write. A neighboring entry's load adds none.
        seconds_after_apply: The seconds from the end of ``apply`` to the
            task's return, the write included.
        worker: The memory of the worker process that ran the task, ``None``
            where the task ran in the run's own process or the measure failed.
        build_seconds: The seconds the worker spent building the feature before
            this task, 0 where it found the feature built or the task ran in the
            run's own process.
        reach: The members that a series walk loaded around the entry and why
            each side ended, ``None`` for an entry that read none.
        without_state: The rows of the entry's own table that the output holds
            no state for, which only the run walk counts.
        output_digest: The digest of the output's bytes, taken from the staged
            file before its rename, ``""`` for a task that wrote none.
        pair_counts: The counts of each camera pair that ``apply_views`` noted
            (:func:`~mosaic.core._pair_counts.note_pair_counts`), empty when it
            noted none.
        uncovered: The rows that ``apply`` read outside the frames of their label
            file, by entry key.
    """

    written: bool
    rows: int
    output_bytes: int
    input_bytes: int
    notices: tuple[IrregularNotice, ...]
    seconds_after_apply: float
    worker: WorkerMeasure | None = None
    build_seconds: float = 0.0
    unmatched: tuple[UnmatchedRows, ...] = ()
    reach: SeriesReach | None = None
    without_state: int = 0
    output_digest: str = ""
    pair_counts: tuple[PairCounts, ...] = ()
    uncovered: Mapping[str, int] = field(default_factory=dict[str, int])


def _nearest_neighbor_filters(
    pair_filter: PairFilter | None,
) -> list[Callable[[pd.DataFrame], pd.DataFrame]]:
    """The nearest-neighbor filter of *pair_filter*, none for an empty lookup.

    The lookup is built from the dataset that *pair_filter* names, opened without
    creating its roots.
    """
    if pair_filter is None:
        return []
    nearest = nn_pair_filter(
        worker_dataset(pair_filter.dataset, ensure_roots=False),
        pair_filter.group,
        pair_filter.sequence,
        pair_filter.spec,
    )
    return [] if nearest is None else [nearest]


def _neighboring_entry_input(
    load: EntryLoad, neighbor: NeighborLoad | None
) -> pd.DataFrame | None:
    """The input of *neighbor* as *load* reads it, ``None`` for no context."""
    if neighbor is None:
        return None
    return load_neighbor(
        neighbor.file_specs,
        _nearest_neighbor_filters(neighbor.pair_filter),
        expands_individuals=load.expands_individuals,
        projection=load.projection,
        join=load.join,
    )


def load_entry_table(
    load: EntryLoad, unmatched: list[UnmatchedRows]
) -> tuple[pd.DataFrame, CoreSelector | None] | None:
    """The entry's table and its trim, ``None`` for an entry of no rows.

    The entry's filters are the run's, in its order: the nearest-neighbor filter,
    when the lookup is not empty, then the bounds of the frames and the time
    window. The lookup is built before the load. Under overlap the frame interval
    of the entry's own rows is read before any neighboring entry is loaded. The
    previous entry then the following entry is loaded whole, under its own
    nearest-neighbor filter and the entry's widening and projection, and windowed
    by frame value around the entry's rows. A neighboring entry that holds no rows
    its merge needs gives no context.

    The rows that the entry's own merge leaves out are appended to *unmatched*,
    whether or not the load gives rows. A neighboring entry's merge is not
    counted.

    The footers that *load* carries are known to the load's reads, so a footer
    whose file did not move is not parsed again. That includes the footer of an
    empty input at any position, which the loader reads to check the input's
    level under ``expands_individuals`` and to choose which refusal the load
    raises: it comes from the records too. The neighbor table is no input of
    the entry, and its footer is read once per entry.

    Args:
        load: The entry's load.
        unmatched: The list that the entry's own merge appends its records to.

    Returns:
        The table and, under overlap, the selector of the entry's own rows, which
        the trim reads. ``None`` where the entry's own load gives no rows.
    """
    with memoized_footers(ParquetFooterMemo.from_records(load.footers)):
        filters = _nearest_neighbor_filters(load.pair_filter)
        filters.extend(
            entry_bounds_filters(
                load.entry_key, load.frame_start, load.frame_end, load.time_window
            )
        )
        table = load_entry_data(
            list(load.file_specs),
            filters=filters,
            expands_individuals=load.expands_individuals,
            projection=load.projection,
            join=load.join,
            unmatched=unmatched,
            missing_inputs=load.missing_inputs,
        )
        if table is None:
            return None
        overlap = load.overlap
        if overlap is None:
            return table, None
        selector = core_selector(table, load.entry_key)
        if overlap.frames > 0:
            previous = _neighboring_entry_input(load, overlap.previous)
            following = _neighboring_entry_input(load, overlap.following)
            table = with_neighbors(table, previous, following, overlap.frames)
        return table, selector


def _load_member(
    load: EntryLoad, member: NeighborLoad, unmatched: list[UnmatchedRows] | None
) -> pd.DataFrame | None:
    """Load *member*, a member of the entry's recording part, as the entry is loaded.

    The member is loaded whole: its nearest-neighbor filter, the run's frame and
    time filters, and the entry's widening, projection and declared merge. The
    rows the merge drops are appended to *unmatched* when it is given.
    """
    filters = _nearest_neighbor_filters(member.pair_filter)
    filters.extend(
        entry_bounds_filters(
            member.entry_key, load.frame_start, load.frame_end, load.time_window
        )
    )
    return load_entry_data(
        list(member.file_specs),
        filters=filters,
        expands_individuals=load.expands_individuals,
        projection=load.projection,
        join=load.join,
        unmatched=unmatched,
        missing_inputs=member.missing_inputs,
    )


def _member_rows(load: EntryLoad, member: NeighborLoad) -> pd.DataFrame | None:
    """The rows of *member* as context, ``None`` for none.

    An input that has a file for the member and no rows the merge needs (an
    empty-input refusal of :class:`~mosaic.core.pipeline.loading.EntryRowsMissing`)
    reads as a member of no rows, and its frames are missing. A member whose rows
    break a declared merge, or whose file cannot be read, raises: its rows exist
    and cannot be placed. The rows the merge drops are not recorded, as a
    neighbor's are not.
    """
    try:
        return _load_member(load, member, None)
    except EMPTY_INPUT_REFUSALS:
        return None


def _stream_member_rows(
    load: EntryLoad, member: NeighborLoad, *, own: bool
) -> MemberRows:
    """Load *member* for the run walk, with the rows its own merge left out.

    A member that is an entry to compute (*own*) is loaded as its task loads it:
    an empty-input refusal raises, and the rows the merge drops are returned. Any
    other member reads as :func:`_member_rows` reads it.
    """
    with memoized_footers(ParquetFooterMemo.from_records(load.footers)):
        if not own:
            return _member_rows(load, member), ()
        unmatched: list[UnmatchedRows] = []
        table = _load_member(load, member, unmatched)
        return table, tuple(unmatched)


@dataclass(frozen=True, slots=True)
class SeriesProbe:
    """What asking a feature for its context of one entry's table came to.

    Attributes:
        answered: Whether the entry's table was read and the feature answered. It
            is false for an entry of no rows, a load that raised and a
            ``series_context`` call that raised, where the entry says nothing
            about the feature.
        context: The context the feature declared. ``None`` when the feature
            declares none, which an answered probe tells from one that did not
            answer.
        rows: The entry's table as the probe read it, for the run walk to take
            where it reads the entry. ``None`` for a probe that did not answer.
        unmatched: The rows that the merge of the entry's own load left out.
    """

    answered: bool
    context: SeriesContext | None = None
    rows: pd.DataFrame | None = None
    unmatched: tuple[UnmatchedRows, ...] = ()


def probe_series_context(feature: Feature, load: EntryLoad) -> SeriesProbe:
    """Ask *feature* for the context it declares for the table that *load* reads.

    The run asks this on the entries of a recording part in recording order until
    one answers, to choose the part's walk. An entry whose load gives no rows or
    raises, and one whose ``series_context`` call raises, does not answer: the run
    asks the next entry, and each entry reports its own error when it is computed.

    Args:
        feature: The feature, which reads its series across a recording.
        load: The load of the entry to probe, without a series.

    Returns:
        Whether the entry answered and the context it gave.
    """
    if not isinstance(feature, ReadsSeriesContext):
        return SeriesProbe(answered=True)
    unmatched: list[UnmatchedRows] = []
    try:
        loaded = load_entry_table(load, unmatched)
    except Exception:
        return SeriesProbe(answered=False)
    if loaded is None:
        return SeriesProbe(answered=False)
    try:
        context = feature.series_context(loaded[0])
    except Exception:
        return SeriesProbe(answered=False)
    return SeriesProbe(
        answered=True, context=context, rows=loaded[0], unmatched=tuple(unmatched)
    )


def apply_series(
    feature: Feature,
    load: EntryLoad,
    series: SeriesLoad[NeighborLoad],
    core: pd.DataFrame,
) -> tuple[FeatureOutput, CoreSelector | None, SeriesReach | None]:
    """Apply *feature* to the entry's window of its recording part, writing nothing.

    The feature's ``series_context`` is asked of the entry's own table. A context
    of ``None`` leaves the entry to ``apply``. A width reads the members around
    the entry (:func:`~mosaic.core.pipeline.series_context.walk_width`) and the
    feature's ``apply_window`` transforms the window. The members are loaded
    inside the memo of the footers the run parsed.

    Returns:
        The output, the selector of the entry's own frames that trims it (``None``
        where ``apply`` computed it), and what the walk loaded.

    Raises:
        SeriesMemberMissing: If an absent member must be read.
        SeriesPartRefused: If the members cannot be read as one series.
        Exception: Whatever a member's load or ``apply_window`` raises.
    """
    if not isinstance(feature, ReadsSeriesContext):
        return feature.apply(core), None, None
    context = feature.series_context(core)
    if context is None:
        return feature.apply(core), None, None
    with memoized_footers(ParquetFooterMemo.from_records(load.footers)):
        window_rows, window, reach = walk_width(
            series,
            load.entry_key,
            core,
            context,
            lambda member: _member_rows(load, member),
        )
    selector = CoreSelector(
        order_col=COLUMNS.frame_col,
        first=window.entry_first,
        last=window.entry_last,
        entry_key=load.entry_key,
    )
    return feature.apply_window(window_rows, window), selector, reach


def check_entry_table(
    feature: Feature,
    table: pd.DataFrame,
    arena_count: int | None,
    *,
    view: str | None = None,
) -> None:
    """Refuse an entry's table that lacks the feature's columns or spans arenas it cannot.

    *view* is the camera of a table that a feature over several cameras reads,
    which the refusal then names.

    Raises:
        MissingInputColumns: The table lacks a column the feature requires.
        ArenaBlindFeature: *arena_count* is given and the feature is arena-blind
            over a table that spans arenas.
    """
    check_input_columns(
        feature,
        table.columns,
        numeric=table.select_dtypes(include="number").columns,
        view=view,
    )
    if arena_count is not None:
        refuse_arena_blind(feature.name, table, arena_count, view=view)


def _write_entry_output(
    feature: Feature,
    meta: FeatureMeta,
    output: FeatureOutput,
    selector: CoreSelector | None,
) -> tuple[int, int, str]:
    """Trim an entry's output to its frames, check it, and write it.

    The output is written without creating its directory. Both the entry's task
    and the run walk write an entry through this function.

    Returns:
        The rows written, the memory of the output frame and the digest of the
        written file's bytes, taken before its rename.

    Raises:
        Exception: The entry's own error in its output: a trim's refusal, a
            complex column, or Arrow's refusal to convert it. An ``OSError`` of
            the write.
    """
    if selector is not None:
        output = trim_feature_output(output, selector)
    rows = 0 if output is None else len(output)
    output_bytes = 0 if output is None else int(output.memory_usage(index=True).sum())
    refuse_complex_columns(
        output, feature=feature.name, entry=make_entry_key(meta.group, meta.sequence)
    )
    written_digest = write_output(meta, output, create_parent=False)
    return rows, output_bytes, written_digest


def run_streamed_entry(
    feature: Feature, meta: FeatureMeta, streamed: StreamedEntry
) -> EntryReport | EntryFailure:
    """Write the states that the run walk decoded for one entry.

    The entry's rows are written as :func:`run_entry` writes an entry's output,
    and the report carries the members the walk read and the rows of the entry
    that hold no state.

    Returns:
        The report of the output written, or the failure of an ``OSError`` of the
        write, which ends the run.

    Raises:
        Exception: The entry's own error in its output, as :func:`run_entry`
            raises it.
    """
    started = time.monotonic()
    key = make_entry_key(meta.group, meta.sequence)
    output = streamed.output
    try:
        rows, output_bytes, written_digest = _write_entry_output(
            feature, meta, output, streamed.selector
        )
    except Exception as error:
        if is_entry_output_error(error):
            raise
        return EntryFailure.capture(key, error, portable=False)
    del output
    with suppress(Exception):
        release_arrow_memory()
    return EntryReport(
        written=True,
        rows=rows,
        output_bytes=output_bytes,
        input_bytes=0,
        notices=streamed.notices,
        seconds_after_apply=time.monotonic() - started,
        unmatched=streamed.unmatched,
        reach=streamed.reach,
        without_state=max(0, streamed.rows - rows),
        output_digest=written_digest,
    )


def stream_recording_part(
    feature: Feature,
    part: StreamPart[NeighborLoad],
    context: SeriesContext,
    load: EntryLoad,
    *,
    preloaded: Mapping[str, MemberRows],
    arena_counts: Callable[[str], int | None],
    check_cancel: Callable[[], None],
    note: Callable[[str], None],
) -> Iterator[StreamEvent]:
    """Stream one recording part through the feature's ``apply_window``.

    Each member is loaded as *load* loads an entry, with its own nearest-neighbor
    filter, and the runs the stream closes are decoded in this process. See
    :func:`~mosaic.core.pipeline.series_context.stream_part`.

    Args:
        feature: The feature, which reads its series across a recording.
        part: The part's members and the entries to compute.
        context: The context the feature declared for the part.
        load: The load of one entry of the part, which gives the members' merge,
            projection and filters.
        preloaded: The tables that the run has already read, by entry key, for a
            member that is an entry to compute. The stream takes each one in
            place of loading the member again.
        arena_counts: The arenas of an entry's recording, by entry key, for an
            arena-blind feature, ``None`` for any other.
        check_cancel: Raises when the run is cancelled.
        note: Receives the note for a run open across many members.

    Returns:
        The events of the stream.

    Raises:
        TypeError: If *feature* does not read its series across a recording.
    """
    if not isinstance(feature, ReadsSeriesContext):
        message = f"{feature.name} does not read its series across a recording"
        raise TypeError(message)

    taken = dict(preloaded)

    def read(member: NeighborLoad, own: bool) -> MemberRows:
        held = taken.pop(member.entry_key, None) if own else None
        return _stream_member_rows(load, member, own=own) if held is None else held

    def check(key: str, table: pd.DataFrame) -> None:
        check_entry_table(feature, table, arena_counts(key))

    def decode(
        rows: pd.DataFrame, window: SeriesWindow
    ) -> tuple[pd.DataFrame, tuple[IrregularNotice, ...]]:
        return apply_noting_irregular_time(
            lambda df: feature.apply_window(df, window), rows
        )

    return stream_part(
        part,
        context,
        read=read,
        check=check,
        decode=decode,
        check_cancel=check_cancel,
        note=note,
    )


def _unwritten_report(unmatched: tuple[UnmatchedRows, ...]) -> EntryReport:
    """The report of an entry whose load gave no rows, which writes no output."""
    return EntryReport(
        written=False,
        rows=0,
        output_bytes=0,
        input_bytes=0,
        notices=(),
        seconds_after_apply=0.0,
        unmatched=unmatched,
    )


def _load_views(
    load: EntryLoad, cameras: tuple[str, ...]
) -> dict[str, pd.DataFrame] | None:
    """The table of each camera of the entry, ``None`` for an entry of no rows.

    Each table is read on its own, under the memo of the footers that the run
    parsed. Over tracks variants a table of no rows is replaced by the camera's
    frame in ``load.empty_tables``, which has the columns of its variant, and a
    camera without one lacks the entry. Over runs a camera whose table has no
    rows lacks the entry.

    Raises:
        ViewMissing: A camera holds no table of the entry, or none with rows and
            no frame for it. Over runs an entry whose tables all have no rows
            raises nothing.
    """
    absent = [cameras[position] for position in load.missing_inputs]
    if absent:
        raise ViewMissing(load.entry_key, absent, load.view_causes)
    if not load.file_specs:
        return None
    tables: dict[str, pd.DataFrame] = {}
    with memoized_footers(ParquetFooterMemo.from_records(load.footers)):
        for camera, (table, spec) in zip(cameras, load.file_specs, strict=True):
            loaded = load_parquet_dataframe(
                table,
                spec,
                projection=load.projection,
                keep_empty=not load.views_over_runs,
            )
            if loaded is not None and loaded.empty:
                # A tracker's table of no rows has few columns. Each entry gets
                # its own copy of the frame, which the run shares between them.
                carried = load.empty_tables.get(camera)
                loaded = None if carried is None else carried.copy()
            if loaded is not None:
                tables[camera] = loaded
    if not tables and load.views_over_runs:
        return None
    empty = [camera for camera in cameras if camera not in tables]
    if empty:
        raise ViewMissing(load.entry_key, empty, load.view_causes)
    return tables


@dataclass(frozen=True, eq=False)
class _AppliedViews:
    """What ``apply_views`` made of the tables of one entry's cameras.

    Attributes:
        output: What it returned.
        notices: The uneven-time notices that it raised.
        input_bytes: The memory of the tables, their indexes included.
        pair_counts: The counts of each camera pair that it noted.
    """

    output: FeatureOutput
    notices: tuple[IrregularNotice, ...]
    input_bytes: int
    pair_counts: tuple[PairCounts, ...]


def _apply_views(
    feature: Feature,
    key: str,
    load: EntryLoad,
    cameras: tuple[str, ...],
    arena_count: int | None,
) -> _AppliedViews | EntryReport | EntryFailure:
    """Load the table of each camera of an entry, check each and apply to them.

    Returns:
        What ``apply_views`` returned, with what it noted and the memory of the
        tables. The report of an entry of no rows, or the failure of the load.

    Raises:
        ViewMissing: As :func:`_load_views`.
        Exception: As :func:`run_entry` raises it for a table that cannot be read
            when converted, and for the column check, the arena refusal and
            ``apply_views``.
    """
    if not isinstance(feature, AppliesViews):
        message = f"{feature.name} has no apply_views to read its cameras with"
        raise TypeError(message)
    try:
        tables = _load_views(load, cameras)
    except (EntryRowsMissing, SourceReadFailed):
        raise
    except Exception as error:
        return EntryFailure.capture(key, error, portable=False)
    if tables is None:
        return _unwritten_report(())
    for camera, table in tables.items():
        check_entry_table(feature, table, arena_count, view=camera)
    input_bytes = sum(
        int(table.memory_usage(index=True).sum()) for table in tables.values()
    )
    with collect_pair_counts() as pair_counts:
        output, notices = apply_noting_irregular_time(feature.apply_views, tables)
    return _AppliedViews(output, notices, input_bytes, tuple(pair_counts))


def run_entry(
    feature: Feature,
    task: EntryTask,
    after_apply: Callable[[], None] | None,
) -> EntryReport | EntryFailure:
    """Compute one entry and write its output.

    A load of views reads the table of each camera on its own and calls
    ``apply_views`` in place of ``apply``.

    A task that holds a table uses it as it is. A task that holds a load reads,
    merges and filters the entry's input first, and under overlap adds the frames
    of its neighboring entries and trims the output to its own frames. A load of no
    rows writes nothing, skips *after_apply*, and returns a report that is not
    ``written``. Both reports carry the rows that the merge of the entry's own
    load left out.

    The output is written without creating its directory, so a run root that a
    removal deleted is not made again and the write fails instead.

    Nothing after the rename may raise. An exception there would record an
    ``entry_error`` for an output on disk without a row, which the run's
    completeness check still counts. The report is therefore built from values
    computed before the write, and a failed release of pyarrow's memory is
    ignored.

    Args:
        feature: The feature to apply.
        task: The entry.
        after_apply: Called once after ``apply`` returns and before the output is
            written.

    Returns:
        The report of the output written or of a load of no rows, or the
        failure of the load, the trim or the write, with its error as raised,
        which ends the run. A load's failure is any error of the load other than missing
        entry rows and a table that cannot be converted: an unreadable or corrupt input,
        a neighboring entry's input or a neighbor table, or a time window over rows
        without ``time``. A trim's or a write's failure is any ``OSError``.

    Raises:
        EntryRowsMissing: An input holds no rows for the entry while the merge needs
            them, as a widening load that finds no pair rows in input 0
            (:class:`~mosaic.core.pipeline.loading.PairRowsMissing`), or a camera of
            the views holds none
            (:class:`~mosaic.core.pipeline._views.ViewMissing`).
        SourceReadFailed: A table of the entry or of a neighbor is converted when
            it is read, and cannot be.
        MissingInputColumns: The input lacks a column the feature requires.
        ArenaBlindFeature: The feature is arena-blind and the input spans arenas.
        Exception: Whatever ``apply`` raises, or the error of a notice that does
            not pickle, or the entry's own error in its output: a trim's
            refusal, or Arrow's refusal to convert it
            (:func:`~mosaic.core.pipeline.writers.is_entry_output_error`). Each
            ends that entry alone.
    """
    selector: CoreSelector | None = None
    reach: SeriesReach | None = None
    unmatched: list[UnmatchedRows] = []
    series = task.source.series if isinstance(task.source, EntryLoad) else None
    table: pd.DataFrame | None = None
    pair_counts: tuple[PairCounts, ...] = ()
    uncovered: Mapping[str, int] = {}
    if isinstance(task.source, EntryLoad) and task.source.views is not None:
        views = _apply_views(
            feature, task.key, task.source, task.source.views, task.arena_count
        )
        if isinstance(views, EntryReport | EntryFailure):
            return views
        output, notices = views.output, views.notices
        input_bytes, pair_counts = views.input_bytes, views.pair_counts
    else:
        if isinstance(task.source, EntryLoad):
            try:
                loaded = load_entry_table(task.source, unmatched)
            except (EntryRowsMissing, SourceReadFailed):
                raise
            except Exception as error:
                return EntryFailure.capture(task.key, error, portable=False)
            if loaded is None:
                return _unwritten_report(tuple(unmatched))
            table, selector = loaded
            input_bytes = int(table.memory_usage(index=True).sum())
        else:
            table = task.source
            input_bytes = 0
        check_entry_table(feature, table, task.arena_count)
        if isinstance(task.source, EntryLoad) and series is not None:
            source = task.source
            (output, selector, reach), notices = apply_noting_irregular_time(
                lambda core: apply_series(feature, source, series, core), table
            )
        else:
            with collect_uncovered_rows(task.covered) as noted:
                output, notices = apply_noting_irregular_time(feature.apply, table)
            uncovered = noted.counts
    applied = time.monotonic()
    if after_apply is not None:
        after_apply()
    # A notice that does not pickle fails here, as the entry's error, and not
    # after the output is written.
    _ = pickle.dumps(notices)
    try:
        rows, output_bytes, written_digest = _write_entry_output(
            feature, task.meta, output, selector
        )
    except Exception as error:
        if is_entry_output_error(error):
            raise
        return EntryFailure.capture(task.key, error, portable=False)
    del output, table
    with suppress(Exception):
        release_arrow_memory()
    return EntryReport(
        written=True,
        rows=rows,
        output_bytes=output_bytes,
        input_bytes=input_bytes,
        notices=notices,
        seconds_after_apply=time.monotonic() - applied,
        unmatched=tuple(unmatched),
        reach=reach,
        output_digest=written_digest,
        pair_counts=pair_counts,
        uncovered=uncovered,
    )


_COLLECTOR: Final = PacedCollector()
"""The collector of this worker process, fed the bytes each task loaded and wrote."""


def run_entry_in_process(
    feature: Feature, task: EntryTask
) -> EntryReport | EntryFailure:
    """Run :func:`run_entry` in a worker process, and measure the worker's memory.

    A failure is returned in a form that crosses the process boundary
    (:meth:`~mosaic.core.pipeline.entry_pool.EntryFailure.portable`).

    The measure, the garbage collection and the report after the write each catch
    an exception, for the reason :func:`run_entry` gives: a failed measure leaves
    the report's ``worker`` ``None``, and a failed collection is ignored.

    The worker's collector is fed the bytes of the input the task loaded and of
    the output it wrote.

    Returns:
        The report of :func:`run_entry`, with the worker's own memory: its
        resident memory after ``load_state`` and before the load or ``apply``;
        its high-water mark at that moment; and its high-water mark after its
        output was written. The same for its anonymous and shared memory, where
        ``/proc`` gives it: the figure before the load or ``apply``, and the
        largest figure read from then to after its output was written. A run
        hands a process worker no table, because the cross join, the one shape
        the run loads, is not process-capable, so nothing is subtracted from the
        base and the peak contains the load. A table handed in a unit test counts
        in the base. ``seconds_after_apply`` runs to this function's return.
    """
    # A worker that built the feature for this task built it before this call, so
    # the base contains the feature's loaded state, and it is read before the
    # load.
    base = process_rss_bytes()
    base_nonreclaimable = process_nonreclaimable_bytes()
    peak_before = max_rss_bytes()
    outcome: EntryReport | EntryFailure | None = None
    sampled: NonreclaimablePeak | None = None
    returned = 0.0
    try:
        with peak_nonreclaimable_while() as sampled:
            outcome = run_entry(feature, task, None)
            returned = time.monotonic()
    except Exception:
        # Without an outcome the entry raised, and its error is the entry's.
        # With one, the sampler's exit raised after the write, and the peak is
        # unknown.
        if outcome is None:
            raise
        sampled = None
    if isinstance(outcome, EntryFailure):
        return outcome.portable()
    worker: WorkerMeasure | None = None
    if sampled is not None:
        with suppress(Exception):
            worker = WorkerMeasure(
                base_rss_bytes=base,
                peak_before_rss_bytes=peak_before,
                peak_rss_bytes=max_rss_bytes(),
                base_nonreclaimable_bytes=base_nonreclaimable,
                peak_nonreclaimable_bytes=sampled.peak,
            )
    with suppress(Exception):
        _ = _COLLECTOR.finished(outcome.input_bytes + outcome.output_bytes)
    return replace(
        outcome,
        worker=worker,
        seconds_after_apply=outcome.seconds_after_apply + time.monotonic() - returned,
    )
