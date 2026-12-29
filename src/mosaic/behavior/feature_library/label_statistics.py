"""LabelStatistics -- a behavioural fingerprint per series from a label sequence.

Reduces a categorical sequence to one row per ``(group, sequence, id)``, per
pair for pair rows, or per entry or subgroup for a table without either: how
much of the time each state occupies, how often it starts, how long its bouts
last, and what follows it. That row is what two series are compared by -- a
fingerprint -- and it means the same thing whatever produced the sequence:
annotated ground truth, an ARHMM's syllables, a k-means cluster per frame.

It reads labels, not coordinates, so it computes in every track space.
"""

from __future__ import annotations

import json
import numbers
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, ClassVar, Final, Self, cast, final, override

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, TypeAdapter, model_validator

from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.feature_levels import RelatesLevel

# Its argument is a bare ``dict``, so its signature is partly Unknown.
from mosaic.core.helpers import detect_label_format  # pyright: ignore[reportUnknownVariableType]
from mosaic.core.helpers import labels_of
from mosaic.core.individuals import PAIR_ORDER, series_columns
from mosaic.core.label_intervals import (
    SCENE_LEVEL,
    LabelSegments,
    label_vocabulary,
    segments_from_npz,
)
from mosaic.core.multi_label import refuse_multi_label
from mosaic.core.revision_labels import LabelInput, open_label_arrays
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.timebase import frame_step, row_seconds
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.column_contract import (
    Column,
    Conditional,
    ParamColumn,
    Prefix,
    Provides,
    Requirement,
    ParamIs,
    When,
    kept,
)
from mosaic.core.pipeline.parquet_reader import read_parquet_column_names
from mosaic.core.pipeline.types import (
    COLUMNS as C,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    Inputs,
    InputStream,
    LabelsSourceSpec,
    Result,
    ResultColumn,
    TrackInput,
    path_lookup,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.writers import read_parquet_table_columns

from .helpers import ensure_columns
from .registry import register_feature

__all__ = ["LabelStatistics", "state_suffix"]

_LABELS_DESCRIPTION = (
    "Where the label sequence comes from. A GroundTruthLabelsSource reads "
    "each entry's converted label file from labels/<kind>/, through its "
    "segment sidecar when the file carries one. A ResultColumn reads a "
    "categorical column of a feature's output: from that feature's run when "
    "it names a feature, from this feature's own input when its feature is "
    "left empty."
)

_STATES_DESCRIPTION = (
    "The fixed vocabulary of states, which gives every entry the same "
    "columns -- a state an entry never shows reads as zero usage and zero "
    "bouts rather than as a missing column. An integer names a label id or "
    "a numeric column value, a string a label name or a text column value. "
    "Unset for a ResultColumn, it is the distinct values of the column over "
    "every entry in scope, less those in ignore, integers ascending and then "
    "strings in code-point order, so the run depends on its scope. A "
    "fractional value, a scope without a value and more than 1,000 distinct "
    "values are refused. Unset for ground truth, it is the label file's "
    "label_names in file order, less those in ignore, so it can differ between "
    "entries whose files were converted with different vocabularies; a file "
    "that declares no label_ids has no vocabulary to default to and is "
    "refused. A label or value in neither states nor ignore is refused. A "
    "label file's quality_label_ids join ignore, unless states names them."
)

_FPS_DESCRIPTION = (
    "The frame rate that converts bout lengths to seconds and bout counts "
    "to rates, the same for every row. Unset, each row lasts the seconds to "
    "the next row, read from the input's time column, so a bout across "
    "dropped frames lasts what the clock says, and an input without a usable "
    "time column is refused."
)

_MIN_BOUT_FRAMES_DESCRIPTION = (
    "The shortest bout kept. A shorter run or segment is dropped before "
    "any statistic is taken: it adds to no usage and no coverage, is no "
    "bout, and takes part in no transition. A bout's length is its rows "
    "times the entry's frame step, so on a table holding every k-th frame a "
    "bout of r rows has length r*k."
)

_IGNORE_DESCRIPTION = (
    "Labels or values excluded from every statistic, such as a background "
    "or an unsure class. Their frames count toward n_frames only, so they "
    "lower coverage. Matched as states are, and refused when also listed in "
    "states. A label file's quality_label_ids join it, unless states names "
    "them."
)

_SUBGROUP_COL_DESCRIPTION = (
    "The column that splits a table without an id or pair columns into series, "
    "one row of statistics per value, such as the event column that ffgroups "
    "adds and collective-motion-metrics keeps as its subgroup. A column of "
    "another feature's output is joined on frame and this column. Unset, such "
    "a table is one series. Refused beside an id or pair columns (id1, id2, "
    "perspective), which already key the series."
)

_TRANSITIONS_DESCRIPTION = (
    "Write p__<a>__<b>, the probability that a bout of one state is followed "
    "by a bout of another, for every ordered pair of distinct states. With k "
    "states that is k (k - 1) columns. Off, they are left out, and "
    "transition_entropy is still written."
)

_STATISTIC_COLUMNS: Final = (
    "n_frames",
    "coverage",
    "n_bouts",
    "entropy",
    "transition_entropy",
)
_STATE_PREFIXES: Final = (
    "usage__",
    "bouts__",
    "rate_per_min__",
    "bout_mean_s__",
    "bout_median_s__",
)
_TRANSITION_PREFIX: Final = "p__"
_STATISTIC_PREFIXES: Final = (*_STATE_PREFIXES, _TRANSITION_PREFIX)

_STATES_FILE: Final = "states.json"
"""The states a run collected over its scope, in its run root."""

_SAVED_STATES: Final = TypeAdapter(list[int | str])

_MAX_COLLECTED_STATES: Final = 1000
"""The most states a column is collected into before it reads as a measurement."""

_UNLABELLED: Final = -1
"""The code of a frame no state names: unlabelled, ignored, or outside the labels."""

_NO_LABEL: Final = int(np.iinfo(np.int64).min)
"""A label file's "no label here", outside every int32 label id.

Not ``-1``: a file may declare ``-1`` as a label id of its own, and a sentinel
it can collide with would read that label's frames as unlabelled.
"""

_EVENT_FORMAT: Final = "individual_pair_v1"
_MULTI_LABEL_REMEDY: Final = (
    "Its fingerprint counts time per state over the whole sequence, and a "
    "`multi_label_v1` file scores each triple over its own frames."
)

_SUFFIX_INVALID = re.compile(r"[^0-9A-Za-z]+")


def state_suffix(state: str | int) -> str:
    """The column suffix a state is spelled with: ``usage__<suffix>``.

    A string keeps its ASCII letters and digits; every run of anything else,
    underscores included, becomes one underscore, and leading and trailing ones
    are dropped -- ``"rear up"`` and ``"rear__up"`` both become ``rear_up``.
    Collapsing underscores is what keeps ``p__<a>__<b>`` readable back into its
    two states: no suffix can contain the ``__`` that separates them. An
    integer is its decimal spelling, with ``neg`` for a minus sign.

    Raises:
        ValueError: When nothing identifier-safe is left of a string.
    """
    if isinstance(state, int):
        return f"neg{-state}" if state < 0 else str(state)
    suffix = _SUFFIX_INVALID.sub("_", state).strip("_")
    if not suffix:
        raise ValueError(
            f"state {state!r} has no letters or digits to name a column with"
        )
    return suffix


def _suffixes(states: Sequence[str | int]) -> tuple[str, ...]:
    """Each state's suffix, refusing two states that would share a column."""
    suffixes = tuple(state_suffix(state) for state in states)
    seen: dict[str, str | int] = {}
    for state, suffix in zip(states, suffixes):
        if suffix in seen:
            raise ValueError(
                f"states {seen[suffix]!r} and {state!r} would both be spelled "
                f"{suffix!r} in a column name; rename one"
            )
        seen[suffix] = state
    return suffixes


type _Key = tuple[int | None, str | None]
"""How a label or a value can be named: by integer, by string, or by both."""


def _matches(ref: str | int, key: _Key) -> bool:
    """Whether the state or ignore entry *ref* names the label or value *key*."""
    as_int, as_text = key
    if isinstance(ref, int):
        return as_int is not None and ref == as_int
    return as_text is not None and ref == as_text


@dataclass(frozen=True, slots=True)
class _Ignore:
    """The labels or values left out of every statistic, and where they came from.

    ``params`` is the params' ``ignore``, ``quality`` the label file's
    ``quality_label_ids``.
    """

    params: tuple[str | int, ...]
    quality: tuple[int, ...] = ()

    @property
    def refs(self) -> tuple[str | int, ...]:
        """Every label or value ignored, matched as a state is."""
        return (*self.params, *self.quality)

    def __str__(self) -> str:
        if not self.quality:
            return str(list(self.params))
        return (
            f"{list(self.params)} plus the file's quality_label_ids "
            f"{list(self.quality)}"
        )


def _code_table(
    keys: Sequence[_Key],
    states: Sequence[str | int],
    ignore: _Ignore,
    shown: Sequence[object],
    unmatched: Callable[[object], str] | None = None,
) -> NDArray[np.int32]:
    """Each key's state index, or ``_UNLABELLED`` for an ignored one.

    One pass over the distinct labels or values, never over frames. *unmatched*
    words the refusal of one that no state and no ignore entry names, for states
    the user did not name.
    """
    table = np.empty(len(keys), dtype=np.int32)
    for position, key in enumerate(keys):
        hits = [index for index, ref in enumerate(states) if _matches(ref, key)]
        if len(hits) > 1:
            raise ValueError(
                f"{LabelStatistics.name}: states {[states[i] for i in hits]} all "
                f"name {shown[position]!r}; name each label once"
            )
        if hits:
            table[position] = hits[0]
        elif any(_matches(ref, key) for ref in ignore.refs):
            table[position] = _UNLABELLED
        elif unmatched is not None:
            raise ValueError(unmatched(shown[position]))
        else:
            raise ValueError(
                f"{LabelStatistics.name}: {shown[position]!r} is in neither states "
                f"{list(states)} nor ignore {ignore}. Add it to one, so the "
                "statistics say what was done with it."
            )
    return table


def _factorized(values: pd.Series) -> tuple[NDArray[np.int64], list[object]]:
    """A code per row, ``-1`` for a null, and the distinct values the codes index."""
    codes, uniques = pd.factorize(values)
    distinct: list[object] = np.asarray(uniques, dtype=object).tolist()
    return np.asarray(codes, dtype=np.int64), distinct


def _value_key(value: object) -> _Key:
    """A column value's key: an integral number by integer, a string by text.

    A fractional number gets neither, so no state can name it and it is refused
    as unmatched rather than truncated onto a neighbouring state.
    """
    if isinstance(value, str):
        return (None, value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if number.is_integer():
            return (int(number), None)
    return (None, None)


@dataclass(frozen=True, slots=True)
class _PerFrame:
    """A state code per input row, ``_UNLABELLED`` where no state applies."""

    codes: NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class _EventFile:
    """An event file's arrays as read: one frame, label id and actor per event."""

    frame: NDArray[np.int64]
    label: NDArray[np.int64]
    actor: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _Events:
    """An event file's per-frame events, mapped to state codes, in file order.

    ``actor`` is the first of each event's ``individual_ids``: the individual the
    event is about, :data:`SCENE_LEVEL` for one about the scene.
    """

    frame: NDArray[np.int64]
    code: NDArray[np.int32]
    actor: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _Intervals:
    """Annotated segments, already mapped to state codes; ignored ones removed."""

    start: NDArray[np.int64]
    end: NDArray[np.int64]
    code: NDArray[np.int32]
    individual: NDArray[np.int64] | None


@dataclass(frozen=True, slots=True)
class _Bouts:
    """One individual's retained bouts in onset order, and the rows they cover."""

    state: NDArray[np.int64]
    length: NDArray[np.int64]
    seconds: NDArray[np.float64]
    covered: NDArray[np.int64]
    covered_any: int


def _min_rows(min_bout_frames: int, step: int) -> int:
    """The fewest rows a kept bout has: ``rows * step >= min_bout_frames``."""
    return -(-min_bout_frames // step)


def _runs(
    frames: NDArray[np.int64],
    codes: NDArray[np.int32],
    n_states: int,
    min_rows: int,
    step: int,
    elapsed: NDArray[np.float64],
) -> _Bouts:
    """Bouts as maximal runs of one code over consecutive rows, lengths in rows.

    *elapsed* is the running total of the rows' seconds, one longer than
    *frames*, so a bout of rows ``a`` up to ``b`` lasts ``elapsed[b] - elapsed[a]``.

    Two rows are consecutive when they are less than one and a half steps apart:
    the next sample of a regular axis is one step on, and a missed one two. A
    longer gap ends a run as a change of state does -- an individual lost for a
    stretch was not observed in any state during it.
    """
    n = frames.size
    begins = np.ones(n, dtype=bool)
    # 2 * gap < 3 * step is gap < 1.5 * step, in integers.
    begins[1:] = (codes[1:] != codes[:-1]) | (
        2 * (frames[1:] - frames[:-1]) >= 3 * step
    )
    first = np.flatnonzero(begins)
    length = np.diff(np.append(first, n)).astype(np.int64)
    state = codes[first].astype(np.int64)
    keep = (state != _UNLABELLED) & (length >= min_rows)
    seconds = elapsed[first + length] - elapsed[first]
    state = state[keep]
    length = length[keep]
    seconds = seconds[keep]
    covered = np.bincount(state, weights=length, minlength=n_states)
    return _Bouts(
        state=state,
        length=length,
        seconds=seconds,
        covered=np.rint(covered).astype(np.int64),
        covered_any=int(length.sum()),
    )


def _union_count(
    frames: NDArray[np.int64], start: NDArray[np.int64], end: NDArray[np.int64]
) -> int:
    """How many of *frames* (sorted, unique) lie in the union of the intervals."""
    if start.size == 0:
        return 0
    order = np.lexsort((end, start))
    start = start[order]
    reach = np.maximum.accumulate(end[order])
    begins = np.ones(start.size, dtype=bool)
    begins[1:] = start[1:] > reach[:-1]
    first = np.flatnonzero(begins)
    last = np.append(first[1:] - 1, start.size - 1)
    inside = np.searchsorted(frames, reach[last]) - np.searchsorted(
        frames, start[first]
    )
    return int(inside.sum())


def _event_codes(
    frames: NDArray[np.int64], events: _Events, mask: NDArray[np.bool_]
) -> NDArray[np.int32]:
    """A state code per frame of *frames* (sorted, unique) from the masked events.

    Where several events fall on one frame the one listed last wins, the rule
    every reader of an event file applies.
    """
    out = np.full(frames.size, _UNLABELLED, dtype=np.int32)
    frame = events.frame[mask]
    if frame.size == 0:
        return out
    code = events.code[mask]
    # Sorted by frame and, within a frame, by listing order, so the last entry
    # of each frame is the event listed last.
    order = np.lexsort((np.arange(frame.size, dtype=np.int64), frame))
    frame, code = frame[order], code[order]
    last = np.flatnonzero(np.append(frame[1:] != frame[:-1], True))
    event_frame, event_code = frame[last], code[last]
    at = np.searchsorted(event_frame, frames)
    hit = at < event_frame.size
    hit[hit] = event_frame[at[hit]] == frames[hit]
    out[hit] = event_code[at[hit]]
    return out


def _segment_bouts(
    frames: NDArray[np.int64],
    intervals: _Intervals,
    mask: NDArray[np.bool_],
    n_states: int,
    min_rows: int,
    elapsed: NDArray[np.float64],
) -> _Bouts:
    """Bouts as the segments themselves, overlaps and nesting preserved.

    A segment's length is the number of this individual's rows it covers, so
    a segment reaching past the frames the input holds counts what it covers
    there. Usage is the union per state, so two overlapping segments of one
    state do not count their shared frames twice.
    """
    start = intervals.start[mask]
    end = intervals.end[mask]
    code = intervals.code[mask].astype(np.int64)
    first_row = np.searchsorted(frames, start)
    last_row = np.searchsorted(frames, end)
    length = last_row - first_row
    seconds = elapsed[last_row] - elapsed[first_row]
    keep = length >= min_rows
    start, end, code, length = start[keep], end[keep], code[keep], length[keep]
    seconds = seconds[keep]
    position = np.arange(start.size, dtype=np.int64)
    order = np.lexsort((position, end, start))
    covered = np.array(
        [
            _union_count(frames, start[code == state], end[code == state])
            for state in range(n_states)
        ],
        dtype=np.int64,
    )
    return _Bouts(
        state=code[order],
        length=length[order].astype(np.int64),
        seconds=seconds[order],
        covered=covered,
        covered_any=_union_count(frames, start, end),
    )


def _entropy_bits(weights: NDArray[np.float64]) -> float:
    """Shannon entropy in bits of *weights* normalised to sum 1; NaN if all zero."""
    total = float(weights.sum())
    if total <= 0.0:
        return float("nan")
    p = weights[weights > 0] / total
    # + 0.0 turns the -0.0 of a single certain state into 0.0.
    return float(-(p * np.log2(p)).sum()) + 0.0


@final
@register_feature
class LabelStatistics:
    """
    Per-series behavioural statistics of a label sequence: a fingerprint.

    A series is an individual, an ordered pair, or the entry or its subgroup for
    a table that has neither.

    One row per ``(group, sequence, id)``. A table of pair rows, which has
    ``id1``, ``id2`` and ``perspective`` (or some of them) and no ``id``, gives
    one row per combination of them, each a series of its own, sorted by those
    columns. A table that has ``id`` is keyed by ``id`` whatever else it
    carries. A table without an ``id`` or pair columns, such as
    ``collective-motion-metrics`` writes, is one series per entry and gives one
    row per ``(group, sequence)``, without an ``id`` column. ``subgroup_col``
    splits such a table by a column, one row per
    ``(group, sequence, <subgroup_col>)``, and each subgroup is a series of
    its own. The sequence is either ground-truth labels
    (``GroundTruthLabelsSource``) or a categorical column of a feature's output
    (``ResultColumn``), such as ``arhmm``'s ``syllable`` or a cluster id.

    **Collected states.** A ``ResultColumn`` without ``states`` collects them:
    the distinct values of the column over every entry in scope, less those in
    ``ignore``, integers ascending and then strings in code-point order. The
    run saves them as ``states.json`` in its run root and every entry has the
    same columns. The run depends on its scope, so a run over other entries is
    another run. ``states`` set, or ground truth, depends on no other entry.

    Output columns, with ``s`` each state's suffix (:func:`state_suffix`) and
    ``fps`` the frame rate:

      - ``group``, ``sequence``, then ``id``, the pair columns,
        ``subgroup_col`` or none
      - ``n_frames``: the distinct frames this series has rows on, which is
        the axis every fraction is over
      - ``coverage``: fraction of ``n_frames`` covered by any retained bout
      - ``n_bouts``: retained bouts, all states
      - ``entropy``: Shannon entropy, bits, of the usages normalised to sum 1
      - ``transition_entropy``: bits; the entropy of the next bout's state given
        the current one's, over the off-diagonal transition matrix, each row
        weighted by how often its state starts a transition
      - ``usage__s``: fraction of ``n_frames`` covered by ``s``
      - ``bouts__s``: number of bouts of ``s``
      - ``rate_per_min__s``: bouts of ``s`` per minute the individual was present
      - ``bout_mean_s__s`` / ``bout_median_s__s``: bout duration in seconds
      - ``p__a__b`` for every ordered pair of distinct states: the probability
        that a bout of ``a`` is followed by one of ``b``. ``transitions=False``
        leaves these out

    Counts are int64 and the other measurements float32. A state that never
    occurs has zero usage, bouts and rate. What is undefined is NaN, never zero:
    the bout duration of a state with no bouts, the ``p__a__*`` row of a state
    no transition leaves, and either entropy with nothing to take it over.

    **The frame step.** A table need not hold every frame: one tracked on a
    media variant decimated by ``k`` is published on source frames and holds
    every ``k``-th. The entry's step is the smallest gap between its distinct
    frames, over all individuals -- 1 for a row on every frame, ``k`` there --
    and each row stands for one step. A bout's length, the time an individual
    was present and ``min_bout_frames`` are all counted that way, so a bout of
    ``r`` rows lasts the sum of their rows' seconds: each row lasts the seconds to
    the individual's next row, read from ``time`` and scaled to one step, so a bout
    across dropped frames lasts what the clock says. With ``fps`` set, a row lasts
    ``step / fps`` seconds.

    **Bouts.** From a per-frame sequence, a bout is a maximal run of one state
    over consecutive rows of the individual. Rows less than one and a half
    steps apart are consecutive, so a regular axis's next sample continues a
    run and a missed sample ends it: an individual lost for a stretch was not
    observed in any state during it. From the segment sidecar of a label file
    (:mod:`mosaic.core.label_intervals`), a bout is a segment, and segments may
    overlap or nest -- so usages may sum past 1 and a nested bout is a bout of
    its own rather than painted over. A segment's length is the number of the
    individual's rows it covers. ``min_bout_frames`` and ``ignore`` remove bouts
    before anything is counted. Transitions are between consecutive retained
    bouts in onset order (start, then end, then listing order), whatever gap or
    removed bout lies between them; two consecutive bouts of one state are not a
    transition.

    **Unlabelled frames** -- beyond a dense array, without an event in an event
    file, outside every segment, or null in a column -- count toward
    ``n_frames`` and nothing else.

    **Whose labels.** A column read from a feature's output is joined on
    ``(frame, id)`` when that output has an ``id`` and on ``frame`` alone when
    it does not, with ``subgroup_col`` in place of ``id`` on a table without
    one. A dense label file is scene-level: every individual in the entry is
    given the same sequence over the frames it is present in. An event file
    (``individual_pair_v1``) names an individual per event, the first of its
    ``individual_ids`` -- the subject of a BORIS event, the actor of a directed
    pair such as CalMS21's ``[resident, intruder]`` -- and the event counts for
    that individual alone; an event whose first id is ``-1`` is scene-level and
    counts for every individual. Where several events fall on one of an
    individual's frames, the one listed last wins, as in every other reader of
    an event file. A segment sidecar names an individual per segment through
    ``seg_individual``; a segment of ``-1``, or a sidecar without that array,
    is scene-level and counts for every individual. An individual of an event
    or a segment that is not among the input's ids is in no row. A series that
    is no individual, a table without an ``id`` or one of its subgroups, takes
    only the scene-level events and segments; a file with an event or a segment
    that names an individual is refused for it.

    The input supplies the entries, the frame axis and the individuals. The
    default is ``tracks``; a feature's output works as well, and is how a
    ``ResultColumn`` with an empty ``feature`` reaches its column. Every row
    must carry ``frame``, and an ``id`` unless the table is group-level. The
    input must carry ``group`` and ``sequence``, which say whose entry the rows
    are, as ``tracks`` and the output of ``arhmm`` do.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.label_statistics.LabelStatistics.Params`.
    """

    category = "summary"
    name = "label-statistics"
    version = "0.2"
    parallelizable = True
    # True for the class, which a step's params can only narrow: an instance
    # depends on its scope only while it collects its states.
    scope_dependent = True
    # A summary learns nothing that is applied to other data.
    fits = False
    # A summary has no frame axis for the overlap trim to work on, and an entry's
    # labels are looked up by the one (group, sequence) its frame carries.
    relates: RelatesLevel = "none"
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    # One row per series of the input, so the output is keyed as the input is: by
    # id for individuals, by the subgroup column or not at all without an id.
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        Column(C.group_col),
        Column(C.seq_col),
        ParamColumn("subgroup_col"),
        When(Column(C.time_col), (ParamIs("fps", negated=True),)),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.group_col),
            Column(C.seq_col),
            *(Column(name) for name in _STATISTIC_COLUMNS),
            *(Prefix(prefix) for prefix in _STATE_PREFIXES),
        ),
        conditional=(
            Conditional(Prefix(_TRANSITION_PREFIX), when_param="transitions"),
            *kept(C.id_col),
            # Not kept(): a table with an id and pair keys writes id alone, and
            # no condition says "present, and id absent". Unconditioned, the
            # keys are possible columns of every output and guaranteed of none.
            *(Conditional(Column(name)) for name in PAIR_ORDER),
            Conditional(ParamColumn("subgroup_col"), when_param="subgroup_col"),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "labels",
            "min_bout_frames",
            "ignore",
        )

        # A plain default rather than a default_factory: from_overrides merges a
        # dict override into a factory's default, and a ResultColumn's keys
        # merged into a GroundTruthLabelsSource's validate as neither -- which
        # is the dict every process worker and every recipe hands in.
        labels: Annotated[
            LabelsSourceSpec,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = GroundTruthLabelsSource()
        states: Annotated[
            list[str | int] | None,
            Declared(_STATES_DESCRIPTION, descriptive_name="States to report"),
        ] = None
        # allow_inf_nan: an infinite rate passes gt=0 and makes every duration
        # zero and every presence zero minutes long.
        fps: Annotated[
            float | None,
            Field(gt=0.0, allow_inf_nan=False),
            Declared(_FPS_DESCRIPTION, unit="fps", descriptive_name="Frame rate"),
        ] = None
        min_bout_frames: Annotated[
            int,
            Field(ge=1),
            Declared(
                _MIN_BOUT_FRAMES_DESCRIPTION,
                unit="frames",
                descriptive_name="Minimum bout length",
            ),
        ] = 1
        ignore: Annotated[
            list[str | int],
            Declared(_IGNORE_DESCRIPTION, descriptive_name="Labels to ignore"),
        ] = Field(default_factory=list[str | int])
        subgroup_col: Annotated[
            str | None,
            Declared(_SUBGROUP_COL_DESCRIPTION, descriptive_name="Subgroup column"),
        ] = None

        transitions: Annotated[
            bool,
            Declared(
                _TRANSITIONS_DESCRIPTION,
                descriptive_name="Write transition probabilities",
            ),
        ] = True

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less each later field that holds its default.

            A run with ``subgroup_col`` unset and ``transitions`` on has the
            identity it had before the two fields existed.
            """
            return self.drop_at_default(
                super().identity_dump(), ("subgroup_col", "transitions")
            )

        @model_validator(mode="after")
        def _subgroup_names_no_output_column(self) -> Self:
            """Refuse a ``subgroup_col`` that would repeat a column of the output."""
            name = self.subgroup_col
            if name is not None and (
                name
                in {C.group_col, C.seq_col, C.id_col, *PAIR_ORDER, *_STATISTIC_COLUMNS}
                or name.startswith(_STATISTIC_PREFIXES)
            ):
                raise ValueError(
                    f"subgroup_col={name!r} is a column of the output, which "
                    "would then hold it twice. Name a column of the input that "
                    "is not one of the statistics, group, sequence, id or a pair column"
                )
            return self

        @model_validator(mode="after")
        def _selects_no_behavior(self) -> Self:
            """Refuse ``labels.behavior`` at construction, before a run id exists.

            The fingerprint reads no behavior, and a set one would be hashed
            into the run id and ignored.
            """
            if isinstance(self.labels, GroundTruthLabelsSource):
                self.labels.refuse_behavior("label-statistics", "labels")
            return self

        @model_validator(mode="after")
        def _check_vocabulary(self) -> Self:
            """Refuse at construction, where a raise is visible.

            ``run_feature`` records an exception out of ``apply`` as one failed
            entry and carries on, so a vocabulary that can never work would
            otherwise fail every entry one at a time.
            """
            if self.states is not None:
                if not self.states:
                    raise ValueError("states must name at least one state")
                repeated = sorted(
                    {repr(s) for s in self.states if self.states.count(s) > 1}
                )
                if repeated:
                    raise ValueError(f"states repeats {repeated}")
                both = [s for s in self.states if s in self.ignore]
                if both:
                    raise ValueError(f"{both} are listed in both states and ignore")
                _ = _suffixes(self.states)
            return self

    def __init__(
        self,
        inputs: LabelStatistics.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.scope_dependent = self.scope_dependent_for(self.params)
        self._labels_lookup: DependencyLookup | None = None
        self._states: tuple[str | int, ...] | None = None

    @staticmethod
    def scope_dependent_for(params: LabelStatistics.Params) -> bool:
        """Whether a run with *params* collects its states over its scope.

        Args:
            params: Validated params, or unchecked ones that a plan builds. A
                labels source that is not ground truth, such as one the plan
                could not validate, reads as a column.

        Returns:
            True when ``states`` is unset and the labels are not ground truth.
        """
        return params.states is None and not isinstance(
            params.labels, GroundTruthLabelsSource
        )

    # --- State protocol ---
    #
    # Only a run that collects its states has any: the other runs are stateless
    # per-entry summaries.

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        """Take the labels lookup, and read the states a collecting run saved.

        Args:
            run_root: The run root that holds ``states.json``.
            artifact_paths: Unused.
            dependency_lookups: Holds ``labels`` when the labels are read from
                files.

        Returns:
            False only for a run that collects its states and has saved none.
        """
        # Present for ground truth, and for a ResultColumn naming a feature;
        # absent for one that reads its column off the input.
        self._labels_lookup = dependency_lookups.get("labels")
        self._states = None
        if not self.scope_dependent:
            return True
        path = run_root / _STATES_FILE
        if not path.exists():
            return False
        self._states = tuple(_SAVED_STATES.validate_json(path.read_bytes()))
        return True

    def fit(self, inputs: InputStream) -> None:
        """Collect the states of a class column over the entries of *inputs*.

        Does nothing unless the run collects its states.

        Args:
            inputs: The entries of the scope.

        Raises:
            ValueError: A value is fractional or not a number or a string, the
                scope holds no value to make a state of, two values would share
                a column suffix, or there are more than 1,000 distinct values.
        """
        labels = self.params.labels
        if not self.scope_dependent or not isinstance(labels, ResultColumn):
            return
        integers: set[int] = set()
        strings: set[str] = set()
        for _, df in inputs():
            if df.empty:
                continue
            ensure_columns(df, [C.frame_col])
            entry = (
                self._single_text(df, C.group_col),
                self._single_text(df, C.seq_col),
            )
            values = self._column_values(df, labels, entry, self._series_keys(df))
            for value in _factorized(values)[1]:
                key = _value_key(value)
                if key == (None, None):
                    raise ValueError(
                        f"{self.name}: column {labels.column!r} of entry {entry} "
                        f"holds {value!r}, which is no whole number and no string, "
                        "so it names no state. Name a column of classes"
                    )
                if any(_matches(ref, key) for ref in self.params.ignore):
                    continue
                integer, text = key
                if integer is not None:
                    integers.add(integer)
                if text is not None:
                    strings.add(text)
            if len(integers) + len(strings) > _MAX_COLLECTED_STATES:
                raise ValueError(
                    f"{self.name}: column {labels.column!r} holds more than "
                    f"{_MAX_COLLECTED_STATES:,} distinct values, so it looks like a "
                    "measurement. Name the states with states, or leave values out "
                    "with ignore"
                )
        states = (*sorted(integers), *sorted(strings))
        if not states:
            raise ValueError(
                f"{self.name}: no value of column {labels.column!r} in the scope "
                f"is a state: it holds none, or only values in ignore "
                f"{self.params.ignore}"
            )
        _ = _suffixes(states)
        self._states = states

    def save_state(self, run_root: Path) -> None:
        """Write the collected states to ``states.json``, if the run has any.

        Args:
            run_root: The run root that ``load_state`` reads them from.
        """
        if self._states is None:
            return
        text = json.dumps(list(self._states)) + "\n"
        atomic_write(
            run_root / _STATES_FILE,
            lambda temporary: temporary.write_text(text, encoding="utf-8"),
        )

    def _column_states(self) -> tuple[str | int, ...]:
        """The states a column is coded with: ``states``, or those collected."""
        if not self.scope_dependent:
            return tuple(self.params.states or ())
        if self._states is None:
            raise RuntimeError(f"{self.name} has not collected its states yet")
        return self._states

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        ensure_columns(df, [C.frame_col])
        keys = self._series_keys(df)
        group = self._single_text(df, C.group_col)
        sequence = self._single_text(df, C.seq_col)
        try:
            seconds = row_seconds(df, keys, self.name, fps=self.params.fps)
        except ValueError as exc:
            raise ValueError(
                f"{exc} It needs a frame rate to turn bout lengths into seconds "
                "and bout counts into rates: set fps, or give it an input whose "
                f"{C.time_col} column advances with {C.frame_col}."
            ) from exc
        frame = self._frame_numbers(df)
        series_code, series_values = self._series_codes(df, keys)

        labels = self.params.labels
        if isinstance(labels, ResultColumn):
            states = self._column_states()
            source: _PerFrame | _Events | _Intervals = self._column_source(
                df, labels, (group, sequence), states, keys
            )
        else:
            states, source = self._ground_truth_source(frame, labels, (group, sequence))
        suffixes = _suffixes(states)
        n_states = len(states)
        # Every length below is counted in rows, and each row stands for one
        # step of the frame axis.
        step = int(frame_step(frame.astype(np.float64)))
        min_rows = _min_rows(self.params.min_bout_frames, step)

        order = np.lexsort((frame, series_code))
        bounds = np.searchsorted(series_code[order], np.arange(len(series_values) + 1))
        rows: list[dict[str, object]] = []
        for k, values in enumerate(series_values):
            at = order[bounds[k] : bounds[k + 1]]
            individual = values[0] if keys == [C.id_col] else None
            frames = frame[at]
            first = np.ones(frames.size, dtype=bool)
            first[1:] = frames[1:] != frames[:-1]
            elapsed = np.concatenate(([0.0], np.cumsum(seconds[at][first])))
            if isinstance(source, _PerFrame):
                codes = source.codes[at]
                clash = ~first[1:] & (codes[1:] != codes[:-1])
                if clash.any():
                    raise ValueError(
                        f"{self.name}: {self._series_name(keys, values)} has two "
                        f"rows on frame {int(frames[1:][clash][0])} carrying "
                        f"different labels{self._subgroup_hint(keys)}"
                    )
                bouts = _runs(
                    frames[first], codes[first], n_states, min_rows, step, elapsed
                )
            elif isinstance(source, _Events):
                mask = self._owned_by(
                    source.actor, source.frame.size, individual, "events"
                )
                codes = _event_codes(frames[first], source, mask)
                bouts = _runs(frames[first], codes, n_states, min_rows, step, elapsed)
            else:
                mask = self._owned_by(
                    source.individual, source.start.size, individual, "segments"
                )
                bouts = _segment_bouts(
                    frames[first], source, mask, n_states, min_rows, elapsed
                )
            rows.append(
                {
                    C.group_col: group,
                    C.seq_col: sequence,
                    **dict(zip(keys, values, strict=True)),
                    **self._statistics(
                        bouts,
                        int(first.sum()),
                        float(elapsed[-1]),
                        suffixes,
                        transitions=self.params.transitions,
                    ),
                }
            )
        return self._frame_of(rows, suffixes, keys)

    # --- Entry identity and axes ---

    def _series_keys(self, df: pd.DataFrame) -> list[str]:
        """The columns that split *df* into the series that get a row each.

        The ``id`` of a table that has one, else its pair columns, else
        ``subgroup_col`` when it is set, else none: the whole table is one
        series, as ``arhmm`` reads a table with neither.

        Raises:
            ValueError: ``subgroup_col`` is set beside an ``id`` or pair
                columns, or the table lacks it.
        """
        keys = series_columns(df)
        subgroup = self.params.subgroup_col
        if keys:
            if subgroup is not None:
                raise ValueError(
                    f"{self.name}: subgroup_col={subgroup!r} is set, but the "
                    f"input has {keys}, which already key each row of "
                    "statistics. Leave subgroup_col unset for a table with an "
                    "id or pair columns"
                )
            return keys
        if subgroup is None:
            return []
        ensure_columns(df, [subgroup])
        return [subgroup]

    @staticmethod
    def _series_name(keys: Sequence[str], values: Sequence[object]) -> str:
        """What an error calls the series *values* of *keys*."""
        if not keys:
            return "the table"
        return ", ".join(
            f"{key} {value!r}" for key, value in zip(keys, values, strict=True)
        )

    @staticmethod
    def _subgroup_hint(keys: Sequence[str]) -> str:
        """The remedy for rows that share a frame in a table without a key."""
        if keys:
            return ""
        return (
            ". If the rows on a frame are subgroups, set subgroup_col to the "
            "column that tells them apart"
        )

    def _single_text(self, df: pd.DataFrame, column: str) -> str:
        """The one value of *column* in this entry, refusing an input without it.

        Not defaulted to ``""``: ``apply`` is handed rows and no entry, and a
        guessed entry would put the right statistics under the wrong
        ``(group, sequence)`` -- or look up another entry's label file.
        """
        if column not in df.columns:
            raise ValueError(
                f"{self.name}: the input has no {column!r} column, so the entry "
                "its rows belong to is unknown. Give it an input that carries "
                f"{C.group_col!r} and {C.seq_col!r}, such as tracks; to read a "
                "column of an output that lacks them, name that feature in the "
                "ResultColumn instead."
            )
        values = pd.unique(df[column])
        if len(values) != 1:
            raise ValueError(
                f"{self.name}: expected one {column} per entry, got {len(values)}"
            )
        return str(cast("object", values[0]))

    def _frame_numbers(self, df: pd.DataFrame) -> NDArray[np.int64]:
        """The frame column as int64, refusing a missing or fractional frame."""
        raw = df[C.frame_col].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all() or not (raw == np.floor(raw)).all():
            raise ValueError(
                f"{self.name}: the {C.frame_col} column holds a missing or "
                "fractional value; bouts are counted on whole frames"
            )
        return raw.astype(np.int64)

    def _series_codes(
        self, df: pd.DataFrame, keys: Sequence[str]
    ) -> tuple[NDArray[np.int64], list[tuple[object, ...]]]:
        """A dense code per row for its series, and each series' key values.

        The codes follow the sorted order of the key tuples. Without *keys* the
        table is one series, whose values are empty.

        Raises:
            ValueError: A row has a null in a key column.
        """
        if not keys:
            return np.zeros(len(df), dtype=np.int64), [()]
        codes: list[NDArray[np.int64]] = []
        uniques: list[list[object]] = []
        for key in keys:
            column_codes, column_uniques = pd.factorize(df[key], sort=True)
            column_array = np.asarray(column_codes, dtype=np.int64)
            if (column_array < 0).any():
                raise ValueError(
                    f"{self.name}: some rows carry no {key}; every statistic is "
                    "per series"
                )
            codes.append(column_array)
            distinct_values: list[object] = np.asarray(
                column_uniques, dtype=object
            ).tolist()
            uniques.append(distinct_values)
        distinct, inverse = np.unique(
            np.stack(codes, axis=1), axis=0, return_inverse=True
        )
        rows: list[list[int]] = distinct.tolist()
        values = [
            tuple(column[code] for column, code in zip(uniques, row, strict=True))
            for row in rows
        ]
        return np.asarray(inverse, dtype=np.int64).reshape(-1), values

    # --- Label sources ---

    def _entry_label_input(self, entry: tuple[str, str], what: str) -> LabelInput:
        """The entry's file or revision in the labels lookup, refusing an entry with none."""
        found = (self._labels_lookup or {}).get(entry)
        if found is None:
            raise ValueError(
                f"{self.name}: no {what} for entry {entry}. Narrow the scope to "
                "the entries that have them."
            )
        return found

    def _entry_label_path(self, entry: tuple[str, str], what: str) -> Path:
        """The entry's file in the lookup of an upstream run's outputs."""
        return path_lookup({entry: self._entry_label_input(entry, what)})[entry]

    def _column_source(
        self,
        df: pd.DataFrame,
        labels: ResultColumn,
        entry: tuple[str, str],
        states: Sequence[str | int],
        series: Sequence[str],
    ) -> _PerFrame:
        """A state code per input row from a categorical column.

        Raises:
            ValueError: The column cannot be read, or holds a value that is in
                neither *states* nor ``ignore``.
        """
        row_codes, distinct = _factorized(
            self._column_values(df, labels, entry, series)
        )
        table = _code_table(
            [_value_key(value) for value in distinct],
            states,
            _Ignore(tuple(self.params.ignore)),
            distinct,
            partial(self._not_collected, labels, len(states))
            if self.scope_dependent
            else None,
        )
        codes = np.full(row_codes.size, _UNLABELLED, dtype=np.int32)
        present = row_codes >= 0
        codes[present] = table[row_codes[present]]
        return _PerFrame(codes=codes)

    def _not_collected(self, labels: ResultColumn, count: int, value: object) -> str:
        """Why *value* is refused where the run collected *count* states."""
        source = (
            f"The {labels.feature!r} run named in labels"
            if labels.feature
            else "The step's input"
        )
        return (
            f"{self.name}: column {labels.column!r} holds {value!r}, which this run "
            f"did not collect: it is none of its {count:,} states and is not in "
            f"ignore {self.params.ignore}. {source} was probably recomputed since. "
            "A refit (refit=True, or --refit on the command line) collects the "
            "states again, or name the states with states"
        )

    def _column_values(
        self,
        df: pd.DataFrame,
        labels: ResultColumn,
        entry: tuple[str, str],
        series: Sequence[str],
    ) -> pd.Series:
        """The value of the labels column on each row of *df*, null where none is.

        A column of another feature's output is joined on ``frame`` and the
        *series* keys when that output has all of them, on ``frame`` alone when
        it lacks them.

        Raises:
            ValueError: The output lacks *column* or ``frame``, has more than one
                row per join key, or, for a table of pairs, is keyed by ``id`` or
                by some of the pair keys only.
        """
        column = labels.column
        if not labels.feature:
            ensure_columns(df, [column])
            return df[column]
        path = self._entry_label_path(entry, f"{labels.feature!r} output")
        names = read_parquet_column_names(path) or ()
        if column not in names or C.frame_col not in names:
            raise ValueError(
                f"{self.name}: {labels.feature!r} output for {entry} has no "
                f"{column!r} or no {C.frame_col!r} column"
            )
        keys = [C.frame_col, *self._join_keys(series, names, labels, entry)]
        upstream = read_parquet_table_columns(path, [*keys, column])
        if upstream.duplicated(keys).any():
            raise ValueError(
                f"{self.name}: {labels.feature!r} output for {entry} has more "
                f"than one row per {keys}, so its {column!r} cannot be read "
                "as one value per frame"
            )
        # The join keys take the input's dtypes, so an int frame meets an
        # int frame however either parquet stored it.
        for key in keys:
            upstream[key] = upstream[key].astype(df[key].dtype)
        joined = df[keys].merge(upstream, on=keys, how="left")
        return joined[column]

    def _join_keys(
        self,
        series: Sequence[str],
        names: Sequence[str],
        labels: ResultColumn,
        entry: tuple[str, str],
    ) -> list[str]:
        """The *series* keys that the upstream output named *names* is joined on."""
        if series and all(key in names for key in series):
            return list(series)
        if series and series[0] in PAIR_ORDER:
            held = [name for name in (C.id_col, *PAIR_ORDER) if name in names]
            if held:
                raise ValueError(
                    f"{self.name}: {labels.feature!r} output for {entry} is keyed "
                    f"by {held}, and the input holds pairs keyed by {list(series)}. "
                    "Read a column of an output with all of those, or of one with "
                    f"neither them nor {C.id_col}"
                )
        return []

    def _ground_truth_source(
        self,
        frame: NDArray[np.int64],
        labels: GroundTruthLabelsSource,
        entry: tuple[str, str],
    ) -> tuple[tuple[str | int, ...], _PerFrame | _Events | _Intervals]:
        """The entry's states and its labels: segments if the file has them.

        The source's ``mask`` drops the segments and events of a masked label
        and leaves a masked frame of the dense array outside the labels, and
        its ``remap`` gives every other label its target before the states are
        matched. A file may declare ``-1`` as a label of its own, so a masked
        frame is never mapped to ``-1``.
        """
        source = self._entry_label_input(entry, f"labels/{labels.kind} file")
        vocabulary, content, quality_label_ids = self._read_label_file(source, entry)
        ignore = _Ignore(tuple(self.params.ignore), quality_label_ids)
        states = self._ground_truth_states(vocabulary, ignore, entry)

        if isinstance(content, LabelSegments):
            kept = ~labels.masked(content.label)
            distinct, inverse = np.unique(
                labels.relabel(content.label[kept]), return_inverse=True
            )
            code = self._label_table(vocabulary, distinct, states, ignore)[inverse]
            keep = code != _UNLABELLED
            return states, _Intervals(
                start=content.start_frame[kept][keep],
                end=content.end_frame[kept][keep],
                code=code[keep],
                individual=None
                if content.individual is None
                else content.individual[kept][keep],
            )

        if isinstance(content, _EventFile):
            kept = ~labels.masked(content.label)
            distinct, inverse = np.unique(
                labels.relabel(content.label[kept]), return_inverse=True
            )
            table = self._label_table(vocabulary, distinct, states, ignore)
            return states, _Events(
                frame=content.frame[kept],
                code=table[inverse],
                actor=content.actor[kept],
            )

        # Looked up once per distinct frame, not once per row: every individual
        # on a frame shares that frame's label.
        unique_frames, frame_inverse = np.unique(frame, return_inverse=True)
        per_frame = np.full(unique_frames.size, _NO_LABEL, dtype=np.int64)
        inside = (unique_frames >= 0) & (unique_frames < content.size)
        per_frame[inside] = labels.relabel(
            content[unique_frames[inside]], unlabeled=_NO_LABEL
        )
        distinct, inverse = np.unique(per_frame, return_inverse=True)
        labelled = distinct != _NO_LABEL
        table = np.full(distinct.size, _UNLABELLED, dtype=np.int32)
        table[labelled] = self._label_table(
            vocabulary, distinct[labelled], states, ignore
        )
        return states, _PerFrame(codes=table[inverse][frame_inverse])

    def _read_label_file(
        self, source: LabelInput, entry: tuple[str, str]
    ) -> tuple[
        dict[int, str],
        LabelSegments | _EventFile | NDArray[np.int64],
        tuple[int, ...],
    ]:
        """The vocabulary, content and quality label ids of a label source.

        The source is a converted label file or one entry of a behavior revision.
        The content is its segments, its events or its dense array. The quality
        label ids are the source's ``quality_label_ids``, empty when it has none. A
        ``multi_label_v1`` source is refused.

        Without a sidecar the file is told apart the way
        ``load_labels_for_feature_frames`` tells it apart -- an event file by
        ``detect_label_format``, otherwise the dense ``labels`` array -- but read
        here rather than through it. That reader's symmetric deduplication drops a
        pair event whose first id is the larger, and keeps an individual-level
        ``[subject, -1]`` event a BORIS converter writes. A per-individual
        statistic needs the events of both directions of a pair, so this one keeps
        them all.
        """
        archive = open_label_arrays(source, allow_pickle=True)
        refuse_multi_label(
            detect_label_format(archive), source, self.name, _MULTI_LABEL_REMEDY
        )
        vocabulary = label_vocabulary(archive)
        quality = tuple(
            int(label_id)
            for label_id in np.asarray(
                archive.get("quality_label_ids", ()), dtype=np.int64
            ).ravel()
        )
        segments = segments_from_npz(archive)
        if segments is not None:
            return vocabulary, segments, quality
        if detect_label_format(archive) == _EVENT_FORMAT:
            pairs = np.asarray(archive["individual_ids"], dtype=np.int64)
            events = _EventFile(
                frame=np.asarray(archive["frames"], dtype=np.int64).ravel(),
                label=labels_of(archive, source),
                actor=pairs.reshape(-1, 2)[:, 0],
            )
            if not events.frame.size == events.label.size == events.actor.size:
                raise ValueError(
                    f"{self.name}: the event file for {entry} holds "
                    f"{events.frame.size} frames, {events.label.size} labels "
                    f"and {events.actor.size} individual_ids"
                )
            return vocabulary, events, quality
        if "labels" in archive:
            dense = labels_of(archive, source)
            return vocabulary, dense, quality
        raise ValueError(
            f"{self.name}: the label file for {entry} holds no segment sidecar, "
            "no events and no labels array"
        )

    def _ground_truth_states(
        self,
        vocabulary: dict[int, str],
        ignore: _Ignore,
        entry: tuple[str, str],
    ) -> tuple[str | int, ...]:
        """``states`` when set, else the file's label names less *ignore*.

        A file declaring no ``label_ids`` is refused rather than given the
        labels it happens to hold: those differ between entries, and the
        columns would differ with them -- a state one entry never shows would
        be missing there rather than zero.
        """
        if self.params.states is not None:
            return tuple(self.params.states)
        if not vocabulary:
            raise ValueError(
                f"{self.name}: the label file for {entry} declares no "
                "label_ids, so it has no vocabulary to default states to. Set "
                "states, so every entry gets the same columns."
            )
        states = tuple(
            name
            for label_id, name in vocabulary.items()
            if not any(_matches(ref, (label_id, name)) for ref in ignore.refs)
        )
        if not states:
            raise ValueError(
                f"{self.name}: ignore {ignore} removes every label the "
                f"file for {entry} declares, {list(vocabulary.values())}, so "
                "there is no state left to describe"
            )
        return states

    def _label_table(
        self,
        vocabulary: dict[int, str],
        label_ids: NDArray[np.int64],
        states: Sequence[str | int],
        ignore: _Ignore,
    ) -> NDArray[np.int32]:
        """Each label id's state index, matched by id and by name."""
        ids = [int(label_id) for label_id in label_ids.tolist()]
        shown: list[object] = [vocabulary.get(label_id, label_id) for label_id in ids]
        return _code_table(
            [(label_id, vocabulary.get(label_id)) for label_id in ids],
            states,
            ignore,
            shown,
        )

    def _owned_by(
        self,
        owner: NDArray[np.int64] | None,
        count: int,
        id_value: object | None,
        what: str,
    ) -> NDArray[np.bool_]:
        """Which segments or events count for *id_value*: its own and the scene's.

        *owner* is each one's individual (``seg_individual``, or an event's
        actor), :data:`SCENE_LEVEL` for the scene; None means all are the scene's.
        A None *id_value* is a series that is no individual: it takes the
        scene's, and a segment or event naming an individual is refused, because
        nothing says which of them the series stands for.

        Raises:
            ValueError: When *id_value* is None and some of *owner* name an
                individual, or when *id_value* is not an integer and some of
                *owner* are not the scene's.
        """
        if owner is None:
            return np.ones(count, dtype=bool)
        scene = owner == SCENE_LEVEL
        if id_value is None:
            named = int((~scene).sum())
            if named:
                raise ValueError(
                    f"{self.name}: {named} {what} name an individual, and a "
                    "table without an id, such as one of pairs, takes only "
                    "scene-level labels"
                )
            return scene
        as_int, _ = _value_key(id_value)
        if as_int is None:
            if not scene.all():
                raise ValueError(
                    f"{self.name}: id {id_value!r} is not an integer, so the "
                    f"{what}' individual ids cannot name it"
                )
            return scene
        return scene | (owner == as_int)

    # --- Statistics ---

    @staticmethod
    def _statistics(
        bouts: _Bouts,
        n_frames: int,
        present_seconds: float,
        suffixes: tuple[str, ...],
        *,
        transitions: bool,
    ) -> dict[str, object]:
        """One individual's row, from its retained bouts; lengths are in rows."""
        n_states = len(suffixes)
        usage = bouts.covered.astype(np.float64) / n_frames
        bout_count = np.bincount(bouts.state, minlength=n_states)
        minutes = present_seconds / 60.0

        source = bouts.state[:-1]
        target = bouts.state[1:]
        moves = source != target
        counts = np.bincount(
            source[moves] * n_states + target[moves], minlength=n_states * n_states
        ).reshape(n_states, n_states)
        leaving = counts.sum(axis=1)
        n_transitions = int(leaving.sum())
        transition_entropy = (
            float(
                sum(
                    leaving[a]
                    / n_transitions
                    * _entropy_bits(counts[a].astype(np.float64))
                    for a in range(n_states)
                    if leaving[a] > 0
                )
            )
            if n_transitions
            else float("nan")
        )

        row: dict[str, object] = {
            "n_frames": n_frames,
            "coverage": bouts.covered_any / n_frames,
            "n_bouts": int(bouts.state.size),
            "entropy": _entropy_bits(usage),
            "transition_entropy": transition_entropy,
        }
        for index, suffix in enumerate(suffixes):
            row[f"usage__{suffix}"] = float(usage[index])
        for index, suffix in enumerate(suffixes):
            row[f"bouts__{suffix}"] = int(bout_count[index])
        for index, suffix in enumerate(suffixes):
            row[f"rate_per_min__{suffix}"] = float(bout_count[index]) / minutes
        per_state = [bouts.seconds[bouts.state == index] for index in range(n_states)]
        for durations, suffix in zip(per_state, suffixes):
            row[f"bout_mean_s__{suffix}"] = (
                float(durations.mean()) if durations.size else float("nan")
            )
        for durations, suffix in zip(per_state, suffixes):
            row[f"bout_median_s__{suffix}"] = (
                float(np.median(durations)) if durations.size else float("nan")
            )
        if not transitions:
            return row
        for a, from_suffix in enumerate(suffixes):
            for b, to_suffix in enumerate(suffixes):
                if a == b:
                    continue
                row[f"{_TRANSITION_PREFIX}{from_suffix}__{to_suffix}"] = (
                    float(counts[a, b]) / float(leaving[a])
                    if leaving[a]
                    else float("nan")
                )
        return row

    @staticmethod
    def _frame_of(
        rows: list[dict[str, object]],
        suffixes: tuple[str, ...],
        keys: Sequence[str],
    ) -> pd.DataFrame:
        """The rows as a frame, counts int64 and measurements float32."""
        out = pd.DataFrame(rows)
        counts = {"n_frames", "n_bouts", *(f"bouts__{s}" for s in suffixes)}
        identity = {C.group_col, C.seq_col, *keys}
        for column in out.columns:
            name = str(column)
            if name in identity:
                continue
            out[name] = out[name].astype(np.int64 if name in counts else np.float32)
        return out
