"""Data loading, artifact resolution, and key-data helpers.

Moved from ``mosaic.behavior.feature_library.helpers`` to live closer to the
pipeline infrastructure they depend on.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.runlog import JsonScalar

from ..filter_bounds import TimeWindow
from ..helpers import (
    UNLABELED,
    EventMatcher,
    LabelEvents,
    RowEvents,
    events_for_frames,
    events_matcher,
    filter_time_range,
    label_events,
    label_file_background,
    label_format_of,
    load_labels_for_feature_frames,
    matching_events,
    revision_rows_without_ids,
)
from ..label_intervals import label_vocabulary
from ..multi_label import (
    MULTI_LABEL_FORMAT,
    MultiLabelFile,
    MultiLabelRows,
    controlled_rows,
    multi_label_file,
    multi_label_refusal,
    multi_label_rows,
    refuse_multi_label,
)
from ..revision_labels import LabelInput, RevisionLabels, open_label_arrays
from ..schema import ARENA_COLUMN
from ..scope import Scope
from ._loaders import JoblibLoadSpec, LoadSpec, ParquetLoadSpec
from .column_contract import (
    ParamColumn,
    Provides,
    contract_fields,
    declared_provides,
    declared_requires,
    needs_of,
    param_values,
    resolve_names,
)
from .index import (
    feature_run_roots,
    feature_run_rows,
    latest_feature_run_root,
    resolve_artifact_file,
)
from .input_join import InputJoin
from .parquet_reader import ParquetUnreadable, read_parquet_column_names
from .types import ArtifactSpec, NNResult
from .types.data_config import (
    ALIGN_COLS,
    COLUMNS,
    ID_COLS,
    META_COLS,
    NON_PAYLOAD_COLS,
    SUMMARY_KEY_ORDER,
    SUMMARY_KEYS,
    resolve_order_col,
)
from .types.labels import GroundTruthLabelsSource, LabelsSource

if TYPE_CHECKING:
    from ..params import Params
    from ..dataset import Dataset
    from .table_reference import TableReference
    from .types import Feature

_ALIGN_COLS = ALIGN_COLS

# Features whose inputs legitimately align on frame alone. A closed set rather than
# a per-feature flag: ``Feature`` is a Protocol with 44 standalone implementations,
# so a required attribute is 44 edits, and it cannot live on ``Inputs`` whose dump
# feeds every downstream identifier. ``interaction-crop-pipeline`` merges tracks
# against a pair-level filter and groups afterwards, so its fan-out costs memory
# rather than correctness.
CROSS_JOIN_FEATURES: frozenset[str] = frozenset({"interaction-crop-pipeline"})


def stacks_inputs(feature: object) -> bool:
    """Whether a feature (or feature class) reads several inputs as one stack.

    The other reading of a multi-input step. A merge joins the inputs
    column-wise on the entries they all hold. A **stack** unions their entries:
    each entry is read from the one input that holds it, and the inputs are
    alike runs over disjoint parts of the data, such as one classifier run per
    fold. A feature declares it with the optional class attribute
    ``stacks_inputs = True``, which :func:`~mosaic.core.pipeline.manifest.build_manifest`
    and the recipe planner both read. Unlike :data:`CROSS_JOIN_FEATURES` it is
    open: it changes which entries a step sees, not how rows are joined, and a
    feature outside the registry can declare it.
    """
    return getattr(feature, "stacks_inputs", False) is True


_WIDENING_EMITS: frozenset[str] = frozenset({"as-input", "pair"})


def expands_individuals(feature: object) -> bool:
    """Whether a feature (or feature class) widens individual inputs onto pair rows.

    A feature whose ``emits`` is ``as-input`` or ``pair`` and whose input 0 is
    pair-level reads each individual-level input joined twice onto the pair
    rows, once as the focal ``id1`` and once as the other ``id2`` (see
    :func:`merge_naming`). Its output stays keyed by the pair rows, so an
    ``as-input`` feature still resolves to its first input's level. A feature
    declared ``individual`` or ``unidentified`` keeps the alignment refusal,
    and so does a feature in :data:`CROSS_JOIN_FEATURES`, whose frame-only
    merge is a different join. ``run_feature``, ``mosaic pipeline verify`` and
    the recipe declarations all read it here.
    """
    return (
        getattr(feature, "emits", None) in _WIDENING_EMITS
        and getattr(feature, "name", None) not in CROSS_JOIN_FEATURES
    )


class MultiInputAlignmentError(ValueError):
    """Two inputs cannot be aligned without inventing or dropping rows."""


class EntryRowsMissing(MultiInputAlignmentError):
    """An entry whose rows its merge cannot place.

    An input holds no rows the merge needs, and dropping the empty input would
    change what the merged frame means. Or a declared merge
    (:class:`~mosaic.core.pipeline.input_join.InputJoin`) refuses the entry: an
    input it needs holds no output (:class:`JoinedInputMissing`), or the rows
    break the declaration (:class:`JoinRefused`). The run records the entry as
    an ``entry_error`` instead of merging the rest.
    """


class PairRowsMissing(EntryRowsMissing):
    """Input 0 of a widening merge holds no pair rows for an entry.

    Dropping the empty input would leave the individual rows of a later input
    as the entry's merged frame, under a consumer whose output is keyed by pair
    rows.
    """


class IndividualRowsMissing(EntryRowsMissing):
    """An individual-level input of a widening merge holds no rows for an entry.

    Leaving it out would give the entry's pair rows no ``<column>__id1`` and
    ``<column>__id2`` columns for it, which the run's other entries carry. It is
    the counterpart of :class:`PairRowsMissing`, whose input 0 is the pair side.
    """


class BroadcastRowsMissing(EntryRowsMissing):
    """An input that joins by the entry or by its summary keys holds no rows.

    Leaving it out would give the entry a merged frame without its columns,
    which differs from the run's other entries.
    """


class InputRowsMissing(EntryRowsMissing):
    """An input holds no rows for an entry while another input loaded rows.

    The rule behind every :class:`EntryRowsMissing` of an empty input: the
    merge cannot place the empty input's columns, so the entry would be written
    without them while the run's other entries carry them. This is the error for
    an empty input that is neither :class:`BroadcastRowsMissing` nor
    :class:`IndividualRowsMissing`, such as a pair-level input at a later
    position or an individual-level input of a merge that does not widen.
    """


class JoinedInputMissing(EntryRowsMissing):
    """A later input of a declared merge holds no output for the entry.

    The declaration keeps every row of input 0, which a missing input could not
    cover.
    """


class JoinRefused(EntryRowsMissing):
    """The rows of an entry break the join a step declares.

    A later input repeats a key, leaves a row of the inputs before it uncovered
    under ``missing: "refuse"``, holds a row that matches none under
    ``extra: "refuse"``, or would widen individual rows onto pair rows.
    """


EMPTY_INPUT_REFUSALS: Final = (
    InputRowsMissing,
    BroadcastRowsMissing,
    PairRowsMissing,
    IndividualRowsMissing,
)
"""The refusals of an input that has a file and no rows for an entry, which a
series reads as no rows for a member that is not an entry to compute. The
other :class:`EntryRowsMissing` subclasses refuse a declared merge."""

UNMATCHED_SAMPLE: Final = 5
"""The key tuples that a refusal or an :class:`UnmatchedRows` names per side."""


@dataclass(frozen=True, slots=True)
class UnmatchedRows:
    """The rows of one merge position that matched no row on the other side.

    Attributes:
        position: The declared position of the input that was merged.
        keys: The columns joined on. Empty for a join by the entry.
        merged_unmatched: The rows of the merged side that matched no later row.
        incoming_unmatched: The rows of the later input that matched no merged
            row.
        merged_first: Up to :data:`UNMATCHED_SAMPLE` distinct key tuples of the
            first, in row order. Where individual rows widen onto pair rows, a
            pair row's tuples name the individual rows that it lacks.
        incoming_first: The same for the second.
    """

    position: int
    keys: tuple[str, ...]
    merged_unmatched: int
    incoming_unmatched: int
    merged_first: tuple[tuple[JsonScalar, ...], ...]
    incoming_first: tuple[tuple[JsonScalar, ...], ...]


def join_refusal(n_inputs: int, *, stacks: bool, cross_join: bool) -> str:
    """The sentence that refuses a join declaration where it has no meaning.

    Args:
        n_inputs: The step's number of inputs.
        stacks: Whether the feature stacks its inputs (:func:`stacks_inputs`).
        cross_join: Whether the feature is a cross-join consumer
            (:data:`CROSS_JOIN_FEATURES`).

    Returns:
        The sentence, ``""`` when the declaration applies.
    """
    prefix = "join declares how later inputs merge onto input 0, and this "
    if n_inputs < 2:
        return f"{prefix}step has one input"
    if stacks:
        return f"{prefix}feature stacks its inputs instead of merging them"
    if cross_join:
        return f"{prefix}feature joins its inputs on frame alone"
    return ""


def widening_join_refusal(position: int) -> str:
    """The sentence that refuses a declared join at a position that would widen.

    Args:
        position: The declared position of the input that would widen onto the
            rows of the inputs before it.
    """
    return (
        f"cannot merge input {position}: a declared join keeps the rows of input 0 "
        "and does not widen individual rows onto pair rows"
    )


@dataclass(frozen=True, slots=True)
class AlignmentVerdict:
    """Whether two column sets can be joined, and on what.

    Exported so a caller composing a chain before running it uses the same rule the
    merge enforces, rather than learning at execution.

    Attributes:
        keys: The shared alignment columns.
        levels: The entity level of each input.
        compatible: Whether the inputs can be joined.
        reason: The refusal's text, ``""`` when compatible.
        cause: Why they cannot be joined. ``"levels"`` for inputs at different
            concrete entity levels that share no identity column, ``"no_keys"``
            for inputs that share no alignment column, ``""`` when compatible.
            A caller branches on the cause and never on the reason's text.
    """

    keys: frozenset[str]
    levels: tuple[str, ...]
    compatible: bool
    reason: str
    cause: Literal["", "levels", "no_keys"]


def entity_level_of(columns: Iterable[str]) -> str:
    """``"pair"`` / ``"individual"`` / ``"global"`` from column names alone.

    Name-based, so it answers for a parquet schema without reading data -- which is
    what lets a submit-time check resolve a run's level cheaply.

    **There is one pair spelling, and that is the point.** It used to accept
    ``id_a``/``id_b`` and ``id_A``/``id_B`` beside ``id1``/``id2``, and still
    missed the ``focal_id``-with-a-target pair that ``pair-facing`` and
    ``attention-target`` wrote -- so both read as ``"global"``, no identity, and a
    join against an individual-level input was permitted on ``frame`` alone. A
    list of names that grows every time a feature invents one is a list somebody
    forgets to extend; every producer now writes ``id1`` (the focal) and ``id2``
    (the other), and a feature that does not is caught by
    ``tests/behavior/feature_library/test_pair_identity_convention.py`` rather
    than silently read as unidentified here.
    """
    present = set(columns)
    if "id1" in present and "id2" in present:
        return "pair"
    return "individual" if COLUMNS.id_col in present else "global"


_NO_SHARED_ALIGNMENT = "no shared alignment columns"


def alignment_keys(column_sets: Sequence[Iterable[str]]) -> frozenset[str]:
    """The columns that a merge of these inputs joins on: the shared ``ALIGN_COLS``."""
    sets = [set(columns) for columns in column_sets]
    return frozenset(_ALIGN_COLS.intersection(*sets)) if sets else frozenset()


def alignment_verdict(column_sets: Sequence[Iterable[str]]) -> AlignmentVerdict:
    """Can these inputs be joined? The rule behind :class:`MultiInputAlignmentError`.

    Incompatible when two inputs carry identity at different levels and the keys
    they share carry no identity at all: joining an individual frame to a pair frame
    on ``frame`` alone is a per-frame cartesian product, not an alignment.

    "Carries identity" is ``ID_COLS``, not "a key that is not ``frame`` or ``time``".
    The two were the same set until ``perspective`` joined ``ALIGN_COLS``, and they
    mean different things: ``perspective`` separates two rows of one pair but names
    no individual, so an individual-level frame that happens to carry one must not
    read as sharing identity with a pair-level frame.
    """
    sets = [set(columns) for columns in column_sets]
    keys = alignment_keys(sets)
    levels = tuple(entity_level_of(columns) for columns in sets)
    identity = keys & ID_COLS
    concrete = {level for level in levels if level != "global"}
    if len(concrete) > 1 and not identity:
        return AlignmentVerdict(
            keys,
            levels,
            False,
            f"inputs are at different entity levels ({', '.join(levels)}) and share "
            f"no identity column, so joining on {sorted(keys) or 'nothing'} would "
            f"pair every row of one with every row of the other",
            "levels",
        )
    if not keys:
        return AlignmentVerdict(keys, levels, False, _NO_SHARED_ALIGNMENT, "no_keys")
    return AlignmentVerdict(keys, levels, True, "", "")


@dataclass(frozen=True, slots=True)
class MergeNaming:
    """What merging one more input does to the column names.

    Attributes:
        keys: The columns joined on, sorted.
        dropped: The incoming identity and bookkeeping columns that the merged
            side already contains, dropped from the incoming input. For a
            widening merge, every one of them except the order column and ``id``.
        renamed: Each incoming payload column that the merged side already
            contains, mapped to its numbered name ``<column>__<position>``.
        columns: Every column of the merged frame afterwards.
        widened: For a widening merge, each incoming payload column mapped to
            its names for the focal and the other individual,
            ``<column>__id1`` and ``<column>__id2``. Empty otherwise.
    """

    keys: tuple[str, ...]
    dropped: tuple[str, ...]
    renamed: Mapping[str, str]
    columns: frozenset[str]
    widened: Mapping[str, tuple[str, str]] = field(
        default_factory=dict[str, tuple[str, str]]
    )


def widens(merged: Iterable[str], incoming: Iterable[str]) -> bool:
    """Whether merging *incoming* into *merged* widens individual rows onto pair rows.

    Only under :func:`expands_individuals`, which the caller asks first: the
    merged side is pair-level and the incoming input is individual-level.
    """
    return (
        entity_level_of(merged) == "pair" and entity_level_of(incoming) == "individual"
    )


def widening_hint(levels: Iterable[str]) -> str:
    """The refusal's remedy for a widening consumer that reads its pair input late.

    ``""`` unless *levels* mix individual and pair inputs, so the merge and
    ``can_join`` append the same words to the same refusal.
    """
    present = set(levels)
    if {"individual", "pair"} <= present:
        return (
            "; widening individual rows onto pair rows needs the pair-level input first"
        )
    return ""


def _shared_order_column(left: frozenset[str], right: frozenset[str]) -> str | None:
    """The order column both sides carry, preferred as ``resolve_order_col`` prefers."""
    if COLUMNS.order_by == "frames":
        preference = (COLUMNS.frame_col, COLUMNS.time_col)
    else:
        preference = (COLUMNS.time_col, COLUMNS.frame_col)
    return next((name for name in preference if name in left and name in right), None)


_PAIR_SLOTS: tuple[str, str] = ("id1", "id2")


def _widened_naming(
    left: frozenset[str], right: frozenset[str], position: int
) -> MergeNaming:
    """The naming of a widening merge: payload twice, identity and bookkeeping dropped.

    The keys are the shared order column alone, or, where the sides share none,
    ``id`` followed by the summary keys both sides have in ``SUMMARY_KEY_ORDER``.
    """
    order = _shared_order_column(left, right)
    payload = sorted(right - NON_PAYLOAD_COLS)
    widened: dict[str, tuple[str, str]] = {}
    for column in payload:
        names = tuple(f"{column}__{slot}" for slot in _PAIR_SLOTS)
        if any(name in left for name in names):
            names = tuple(f"{column}__{position}__{slot}" for slot in _PAIR_SLOTS)
        widened[column] = (names[0], names[1])
    dropped = tuple(sorted((right & NON_PAYLOAD_COLS) - {order, COLUMNS.id_col}))
    added = frozenset(name for names in widened.values() for name in names)
    if order is not None:
        keys = (order,)
    else:
        keys = (
            COLUMNS.id_col,
            *(key for key in SUMMARY_KEY_ORDER if key in left and key in right),
        )
    return MergeNaming(
        keys=keys,
        dropped=dropped,
        renamed={},
        columns=left | added,
        widened=widened,
    )


def merge_naming(
    merged: Iterable[str],
    incoming: Iterable[str],
    position: int,
    *,
    widen: bool = False,
    keys: Collection[str] | None = None,
    project_sources: bool = False,
) -> MergeNaming:
    """The column names after merging *incoming*, the input at *position*.

    The naming rule of a multi-input merge, apart from the data. The merge
    applies it, and pipeline validation applies it to declared column sets. The
    two then agree on the columns of a step's merged input.

    A collided ``NON_PAYLOAD_COLS`` column is **dropped** from the incoming
    input, and not numbered. Identity is either joined on or constant within an
    entry, and the two copies state the same value. Of two bookkeeping copies
    the merged frame keeps the first input's, and a later ``nn_id`` that names
    a different neighbor is lost. A numbered copy such as ``perspective__1`` or
    ``nn_id__1`` matches no exclusion list, and ``perspective__1`` was once read
    downstream as a measurement and fitted as data. Only payload keeps the
    ``__<position>`` suffix. Value readers repeat the suffix when either input
    already carries that literal name.

    A widening merge (*widen*, see :func:`widens`) joins an individual-level
    input onto pair rows, once on ``id1`` and once on ``id2``, with the order
    column, or with the summary keys that both sides have where they share no
    order column. Each of its payload columns appears twice, as ``<column>__id1``
    for the focal and ``<column>__id2`` for the other, or as
    ``<column>__<position>__id1`` and ``<column>__<position>__id2`` when the
    merged side already holds one of those names. Its identity and bookkeeping
    columns are dropped, and the pair side's stand.

    Args:
        merged: The columns merged so far.
        incoming: The next input's columns.
        position: The next input's declared position among the step's inputs.
        widen: Whether the merge widens *incoming* onto pair rows.
        keys: The columns joined on, in place of the shared ``ALIGN_COLS``. A
            collided column in *keys* is a key and is neither dropped nor
            renamed. Ignored for a widening merge.
        project_sources: Keep every source column addressable, including
            bookkeeping columns and literals that match a generated name.
    """
    left = frozenset(merged)
    right = frozenset(incoming)
    if widen:
        return _widened_naming(left, right, position)
    joined = alignment_keys([left, right]) if keys is None else frozenset(keys)
    collided = sorted((right - joined) & left)
    dropped = (
        ()
        if project_sources
        else tuple(column for column in collided if column in NON_PAYLOAD_COLS)
    )
    reserved: set[str] = set(left | right) if project_sources else set()
    renamed: dict[str, str] = {}
    for column in collided:
        if column in dropped:
            continue
        name = f"{column}__{position}"
        while name in reserved:
            name = f"{name}__{position}"
        renamed[column] = name
        if project_sources:
            reserved.add(name)
    kept = (right - frozenset(dropped) - frozenset(renamed)) | frozenset(
        renamed.values()
    )
    return MergeNaming(
        keys=tuple(sorted(joined)),
        dropped=dropped,
        renamed=renamed,
        columns=left | kept,
    )


FallbackKind = Literal["summary", "entry"]
"""How inputs that share no alignment column join: on summary keys, or by the entry."""


FallbackSide = Literal["merged", "incoming"]
"""Which side of a merge position: the inputs merged so far, or the next input."""


@dataclass(frozen=True, slots=True)
class FallbackJoin:
    """How two inputs that share no alignment column join, decided from names.

    Attributes:
        keys: The summary keys joined on, sorted. Empty for a join by the entry
            and where no join is decided.
        kind: ``"summary"`` for a join on the summary keys both sides have,
            ``"entry"`` for a join by the entry (a cross join within it), and
            ``None`` where neither applies and the merge's own refusal stands.
        side: The unidentified side that has a summary key the other side
            lacks, ``None`` when no side does. With *kind* ``None`` the
            position refuses.
        unshared: That side's summary keys that the other side lacks, in
            ``SUMMARY_KEY_ORDER``. Empty exactly when *side* is ``None``.
        single: For a join by the entry that carries *side*'s summary keys
            onto the other side's rows, the other side, which must then have
            one row. ``None`` elsewhere.
    """

    keys: tuple[str, ...]
    kind: FallbackKind | None
    side: FallbackSide | None = None
    unshared: tuple[str, ...] = ()
    single: FallbackSide | None = None


def fallback_join(merged: Iterable[str], incoming: Iterable[str]) -> FallbackJoin:
    """How *incoming* joins *merged* where they share no alignment column.

    A pure function of two column sets, which the merge and the plan-time check
    both read. A side is unidentified when it has none of ``ID_COLS``.

    An unidentified side that has a summary key the other side lacks refuses,
    because its value cannot be repeated onto rows it does not describe: the
    result names the side and every such key. The exception is a join by the
    entry where the other side is unidentified and has none of
    ``SUMMARY_KEYS``: the result keeps the side and the keys, and names the
    other side as *single*, the one that must have one row. Else the sides join
    on the ``SUMMARY_KEYS`` that both have. Else a join by the entry applies
    where one side is unidentified. With neither side unidentified and no
    shared key nothing is decided.

    Args:
        merged: The columns merged so far.
        incoming: The next input's columns.
    """
    left = frozenset(merged)
    right = frozenset(incoming)
    sides: tuple[tuple[FallbackSide, frozenset[str], frozenset[str]], ...] = (
        ("merged", left, right),
        ("incoming", right, left),
    )
    for side, columns, other in sides:
        if columns & ID_COLS:
            continue
        unshared = tuple(
            key for key in SUMMARY_KEY_ORDER if key in columns and key not in other
        )
        if not unshared:
            continue
        if other & ID_COLS or other & SUMMARY_KEYS:
            return FallbackJoin((), None, side, unshared)
        single: FallbackSide = "incoming" if side == "merged" else "merged"
        return FallbackJoin((), "entry", side, unshared, single)
    shared = tuple(sorted(SUMMARY_KEYS & left & right))
    if shared:
        return FallbackJoin(shared, "summary")
    if not left & ID_COLS or not right & ID_COLS:
        return FallbackJoin((), "entry")
    return FallbackJoin((), None)


def _unshared_refusal(fallback: FallbackJoin, position: int) -> str:
    """The merge's refusal of a *fallback* that names an unshared summary key."""
    merged_side, incoming_side = "the inputs before it", f"input {position}"
    if fallback.side == "merged":
        side, other = merged_side, incoming_side
    else:
        side, other = incoming_side, merged_side
    key = fallback.unshared[0]
    return (
        f"cannot merge input {position}: {side} names nobody and has {key}, "
        f"which {other} lacks. Its {key} cannot be repeated onto rows it does "
        "not describe"
    )


MergeKind = Literal["shared", "widen", "summary", "entry"]
"""How a merge position joins.

On shared keys, by widening, on summary keys alone, or by the entry.
"""


@dataclass(frozen=True, slots=True)
class MergeStep:
    """The column-level decision of one merge position.

    Attributes:
        kind: ``"shared"`` for a join on the shared alignment columns and the
            summary keys both sides have, ``"widen"`` for individual rows
            widened onto pair rows, ``"summary"`` for a join on the summary
            keys alone, ``"entry"`` for a join by the entry (a cross join).
        keys: The columns joined on, sorted for a shared or summary join. For
            a widening join the shared order column, or ``id`` followed by the
            shared summary keys in ``SUMMARY_KEY_ORDER``, so that the join also
            takes ``id1`` and ``id2`` as the pair rows' slots. Empty for a join
            by the entry.
        naming: What the merge does to the column names.
        summary_keys: The summary keys a shared join uses as keys, sorted. Empty
            for any other kind.
        refusal: The refusal's text, ``""`` when the position merges.
        single: For a join by the entry that carries an unidentified side's
            summary keys, the side that must have one row, else ``None``.
        single_refusal: The text with which a merge refuses when the *single*
            side has more than one row, ``""`` when *single* is ``None``.
    """

    kind: MergeKind
    keys: tuple[str, ...]
    naming: MergeNaming
    summary_keys: tuple[str, ...]
    refusal: str
    single: FallbackSide | None = None
    single_refusal: str = ""


def merge_step(
    merged: Iterable[str],
    incoming: Iterable[str],
    position: int,
    *,
    cross_join: bool,
    expands_individuals: bool,
    project_sources: bool = False,
) -> MergeStep:
    """How merging *incoming*, the input at *position*, into *merged* joins.

    A pure function of the two column sets: the one decision a merge position
    makes from column names. The merge folds it over the columns of the loaded
    frames and applies each decision to the data, adding only the checks that
    read rows.

    Under *expands_individuals* an individual-level input after pair rows
    widens onto them, on the shared order column or else on ``id`` and the
    summary keys both sides have, and adds nothing to ``summary_keys`` either way.
    Otherwise :func:`alignment_verdict` decides, and a *cross_join* consumer joins
    on the shared alignment columns it finds. A join on shared keys (kind
    ``"shared"``) uses the shared ``ALIGN_COLS`` and every ``SUMMARY_KEYS`` column
    that both sides have, except for a *cross_join* consumer, which uses the
    alignment columns alone. Where the sides share no
    alignment column and the consumer is not a *cross_join* one,
    :func:`fallback_join` decides: a join on the summary keys, a join by the
    entry, or its refusal. Neither adds to ``summary_keys``. A join by the entry
    that carries an unidentified side's summary keys also names the side that
    must have one row and the text that refuses otherwise.

    Args:
        merged: The columns merged so far.
        incoming: The next input's columns.
        position: The next input's declared position among the step's inputs.
        cross_join: Whether the consumer declares a frame-only merge.
        expands_individuals: Whether the consumer widens individual inputs onto
            pair rows.
        project_sources: Preserve every source column, as in merge_naming.
    """
    left = frozenset(merged)
    right = frozenset(incoming)
    prefix = f"cannot merge input {position}: "
    if expands_individuals and widens(left, right):
        naming = merge_naming(left, right, position, widen=True)
        return MergeStep("widen", naming.keys, naming, (), "")
    verdict = alignment_verdict([left, right])
    if verdict.cause == "no_keys" and not cross_join:
        fallback = fallback_join(left, right)
        naming = merge_naming(
            left, right, position, keys=fallback.keys, project_sources=project_sources
        )
        if fallback.kind is None and fallback.unshared:
            refusal = _unshared_refusal(fallback, position)
            return MergeStep("shared", (), naming, (), refusal)
        if fallback.kind is not None:
            single_refusal = (
                _unshared_refusal(fallback, position) if fallback.single else ""
            )
            return MergeStep(
                fallback.kind,
                fallback.keys,
                naming,
                (),
                "",
                fallback.single,
                single_refusal,
            )
    summary_keys = (
        ()
        if cross_join or not verdict.keys
        else tuple(sorted(SUMMARY_KEYS & left & right))
    )
    naming = merge_naming(
        left,
        right,
        position,
        keys=verdict.keys.union(summary_keys),
        project_sources=project_sources,
    )
    refusal = ""
    if not verdict.compatible and not cross_join:
        hint = (
            widening_hint(verdict.levels)
            if expands_individuals and verdict.cause == "levels"
            else ""
        )
        refusal = f"{prefix}{verdict.reason}{hint}"
    elif not naming.keys:
        refusal = f"{prefix}{_NO_SHARED_ALIGNMENT}"
    return MergeStep("shared", naming.keys, naming, summary_keys, refusal)


def summary_join_cell(
    column_sets: Sequence[Iterable[str] | None],
    *,
    cross_join: bool,
    expands_individuals: bool,
    join: InputJoin | None = None,
) -> str:
    """The summary keys that the shared-key join of the merge joins, as a cell.

    Folds :func:`merge_step` over *column_sets* as the merge folds it over the
    loaded frames, and returns the sorted union of each position's
    ``summary_keys`` joined with ``,``. A refusal ends the fold, since the
    entry's merge fails there, and so does a widening position under *join*,
    which refuses to widen. A cross-join consumer, a widening position and a
    position that shares no summary key add none.

    Args:
        column_sets: The columns of each input, by declared position. ``None``
            for an input the cell leaves out, such as one that loads no rows,
            which the load of an undeclared merge refuses.
        cross_join: Whether the consumer declares a frame-only merge.
        expands_individuals: Whether the consumer widens individual inputs onto
            pair rows.
        join: The step's declared merge, ``None`` for the undeclared one.

    Returns:
        The keys, and ``""`` when none is joined.
    """
    merged: frozenset[str] | None = None
    joined: set[str] = set()
    for position, columns in enumerate(column_sets):
        if columns is None:
            continue
        if merged is None:
            merged = frozenset(columns)
            continue
        step = merge_step(
            merged,
            columns,
            position,
            cross_join=cross_join,
            expands_individuals=expands_individuals,
        )
        if step.refusal or (join is not None and step.kind == "widen"):
            break
        joined.update(step.summary_keys)
        merged = step.naming.columns
    return ",".join(sorted(joined))


def entry_summary_join(
    file_specs: Sequence[tuple[TableReference, LoadSpec]],
    *,
    cross_join: bool,
    expands_individuals: bool,
    join: InputJoin | None = None,
) -> str:
    """The summary keys the shared-key join joins for one entry, read from footers.

    Each input's column names and row count come from one ``footer()``, which a
    footer memo answers without a second parse for a stored table. The cell
    leaves out an input that holds no rows, a spec that is not a parquet and a
    file whose footer cannot be read. The load of an undeclared merge fails on
    the first, so its cell is never written, and leaves out the other two. Under
    *join* an input whose footer records no rows is kept, because the declared
    merge reads it as a zero-row frame of its footer's columns.

    Args:
        file_specs: The entry's input files, in declared order.
        cross_join: Whether the consumer declares a frame-only merge.
        expands_individuals: Whether the consumer widens individual inputs onto
            pair rows.
        join: The step's declared merge, ``None`` for the undeclared one.

    Returns:
        What :func:`summary_join_cell` returns for those columns.
    """
    column_sets: list[tuple[str, ...] | None] = []
    for table, load_spec in file_specs:
        names: tuple[str, ...] | None = None
        if isinstance(load_spec, ParquetLoadSpec):
            try:
                footer = table.footer()
            except ParquetUnreadable:
                footer = None
            if footer is not None and (footer.n_rows > 0 or join is not None):
                names = tuple(column.name for column in footer.columns)
        column_sets.append(names)
    return summary_join_cell(
        column_sets,
        cross_join=cross_join,
        expands_individuals=expands_individuals,
        join=join,
    )


@dataclass(frozen=True, slots=True)
class ColumnProjection:
    """The columns of an input table that a step's output depends on.

    Attributes:
        names: The columns read where the table has them.
        prefixes: The prefixes of column families, each family read whole.
    """

    names: frozenset[str]
    prefixes: tuple[str, ...] = ()

    def select(self, available: Sequence[str]) -> list[str]:
        """The columns of *available* to read, in their order there."""
        return [
            name
            for name in available
            if name in self.names or name.startswith(self.prefixes)
        ]


_CARRIED_COLUMNS_FIELD = "keep_columns"
"""The params field that names input columns an aggregate's output carries."""


def _carries_columns(provides: Provides) -> bool:
    """Whether an output carries the columns its ``keep_columns`` names."""
    refs = [
        *provides.adds,
        *(conditional.column for conditional in provides.conditional),
    ]
    return any(
        isinstance(ref, ParamColumn) and ref.field == _CARRIED_COLUMNS_FIELD
        for ref in refs
    )


def declares_every_read(feature: object) -> bool:
    """Whether a feature (or feature class) declares every column it reads.

    A feature declares it with the optional class attribute
    ``declares_every_read = True``, and its input tables are then read for the
    columns of :func:`input_projection` alone. Before setting it, audit
    ``apply``, ``fit`` and every helper they call for each column they read:
    each must be named by ``requires``, be the ``when_present`` column of a
    ``provides`` condition, or be an identity, bookkeeping or ``arena`` column.
    A column read only where present, or named by a param that no declaration
    reads, rules the attribute out until it is declared. Undeclared, a feature
    reads every column.
    """
    return getattr(feature, "declares_every_read", False) is True


def reads_multi_label(feature: object) -> bool:
    """Whether a feature (or feature class) reads a labels revision as multi-label bouts.

    A feature declares it with the optional class attribute
    ``multi_label_reader = True``. A revision of the ``behavior`` root then opens
    as ``multi_label_v1``, one array per category with overlapping bouts, in
    place of ``individual_pair_v1``, one label per frame. A feature that
    declares nothing reads per frame.
    """
    return getattr(feature, "multi_label_reader", False) is True


def input_projection(feature: Feature) -> ColumnProjection | None:
    """The columns of its input table that *feature*'s output depends on.

    They are the identity, bookkeeping and ``arena`` columns, the columns its
    ``requires`` names under its params, and the input columns whose presence
    its ``provides`` makes a condition of an output column.

    ``None`` means every column. It is returned for a feature that does not
    declare every column it reads (:func:`declares_every_read`), and when the
    output may depend on columns the declarations do not list: a step of more
    than one input, whose merge names collided columns by what each input
    holds; a feature that declares no ``requires`` or no ``provides``; a
    requirement of any payload column, or one whose params value cannot be read
    as column names; an output that passes its input through, writes a family
    per payload column, carries the columns that ``keep_columns`` names, or
    holds a column the data alone decides.
    """
    if not declares_every_read(feature) or len(feature.inputs.root) != 1:
        return None
    requires = declared_requires(type(feature))
    provides = declared_provides(type(feature))
    if requires is None or provides is None:
        return None
    if provides.passthrough or provides.payload_families or _carries_columns(provides):
        return None
    if any(
        conditional.when_present is None and not conditional.when_param
        for conditional in provides.conditional
    ):
        return None
    values = param_values(feature.params, contract_fields(requires, provides))
    named = [
        *needs_of(requires, values),
        *(
            resolve_names(conditional.when_present, values)
            for conditional in provides.conditional
            if conditional.when_present is not None
        ),
    ]
    if any(one.unknown or one.payload for one in named):
        return None
    names = set(NON_PAYLOAD_COLS | {ARENA_COLUMN})
    prefixes: list[str] = []
    for one in named:
        names.update(one.columns)
        prefixes.extend((*one.prefixes, *one.possible_prefixes))
    return ColumnProjection(frozenset(names), tuple(dict.fromkeys(prefixes)))


def _projected_columns(
    table: TableReference, projection: ColumnProjection
) -> list[str] | None:
    """The columns of *table* to read, ``None`` for every column.

    All when the footer cannot be read, when the projection keeps every column,
    or when it keeps none, so that the read is the one it would be without it.
    """
    available = table.column_names()
    if available is None:
        return None
    selected = projection.select(available)
    if not selected or len(selected) == len(available):
        return None
    return selected


def _read_parquet_table(
    table: TableReference, load_spec: LoadSpec, projection: ColumnProjection | None
) -> pd.DataFrame | None:
    """The rows of *table* with the columns of *projection*, ``None`` for a non-parquet spec.

    A file with no rows reads as a zero-row frame whose columns carry the
    file's types.
    """
    if not isinstance(load_spec, ParquetLoadSpec):
        return None
    columns = None if projection is None else _projected_columns(table, projection)
    with table.opened() as path:
        return (
            pd.read_parquet(path)
            if columns is None
            else pd.read_parquet(path, columns=columns)
        )


def load_parquet_dataframe(
    table: TableReference,
    load_spec: LoadSpec,
    df_filter: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    projection: ColumnProjection | None = None,
    *,
    keep_empty: bool = False,
) -> pd.DataFrame | None:
    """Load a parquet table as a DataFrame, applying filter if given.

    With *projection*, only the columns it selects are read (see
    :func:`input_projection`), and otherwise every column.

    Returns None for non-parquet specs or if the result is empty after
    filtering. With *keep_empty* an empty result is returned as the frame of
    zero rows.
    """
    df = _read_parquet_table(table, load_spec, projection)
    if df is None:
        return None
    if df_filter is not None:
        df = df_filter(df)
    if df.empty and not keep_empty:
        return None
    return df


def _column_names(df: pd.DataFrame) -> list[str]:
    """*df*'s column labels as strings, the only labels a parquet file stores."""
    labels: list[object] = list(df.columns)
    return [str(label) for label in labels]


def _widen_onto_pairs(
    merged: pd.DataFrame,
    individuals: pd.DataFrame,
    step: MergeStep,
    declared: int,
    unmatched: list[UnmatchedRows] | None,
) -> pd.DataFrame:
    """Join *individuals* onto the pair rows of *merged*, as ``id1`` and as ``id2``.

    The keys of *step* are the order column alone, which joins with ``id``, or
    ``id`` and the summary keys both sides have. A pair row that lacks an
    individual row in either slot, and an individual row that no slot names, are
    appended to *unmatched* when it is given.
    """
    keyed = list(step.keys)
    if COLUMNS.id_col not in keyed:
        keyed.append(COLUMNS.id_col)
    _refuse_missing_summary_keys(merged, individuals, step, declared)
    if individuals.duplicated(keyed).any():
        raise MultiInputAlignmentError(
            f"cannot merge input {declared}: it repeats a ({', '.join(keyed)}) "
            "row, so a pair row would match more than one"
        )
    others = [key for key in keyed if key != COLUMNS.id_col]
    pairs = merged
    for slot_index, slot in enumerate(_PAIR_SLOTS):
        part = individuals[keyed].rename(columns={COLUMNS.id_col: slot})
        for column, pair in step.naming.widened.items():
            part[pair[slot_index]] = individuals[column]
        merged = merged.merge(part, how="inner", on=[*others, slot])
    if unmatched is not None:
        _record_widening(
            pairs,
            individuals,
            len(pairs) - len(merged),
            keyed,
            others,
            declared,
            unmatched,
        )
    return merged


def _unmatched_side(
    rows: pd.DataFrame, other: pd.DataFrame, names: list[str], derived: int | None
) -> tuple[int, tuple[tuple[JsonScalar, ...], ...]]:
    """The count and the first key tuples of the rows of *rows* that *other* lacks.

    *derived* is the count where the join's size gives it, ``None`` where it does
    not and the rows are probed. A side with no unmatched row is not probed.
    """
    if derived == 0:
        return 0, ()
    without = _without_match(rows, other, names)
    return (len(without) if derived is None else derived), _key_tuples(without, names)


def _record_shared(
    merged: pd.DataFrame,
    incoming: pd.DataFrame,
    joined: pd.DataFrame,
    on_cols: list[str],
    declared: int,
    unmatched: list[UnmatchedRows],
    *,
    merged_repeats: bool,
    both_repeat: bool,
) -> None:
    """Append the rows that the inner join of *merged* and *incoming* dropped.

    Where *merged* is unique on the keys, each row of *incoming* yields at most
    one row of *joined*, so *incoming* lost its rows less the joined ones, and
    each matched row of *merged* stands for one distinct key tuple of *joined*.
    Where *merged* repeats a key and *incoming* does not, the same holds with
    the roles swapped. A side whose count the sizes do not give (*both_repeat*,
    which only a cross-join consumer may) is probed for it, and a side with
    unmatched rows is probed for its first key tuples.
    """
    merged_count = None
    incoming_count = None
    if not merged_repeats:
        merged_count = len(merged) - _distinct_keys(joined, on_cols)
        incoming_count = len(incoming) - len(joined)
    elif not both_repeat:
        merged_count = len(merged) - len(joined)
        incoming_count = len(incoming) - _distinct_keys(joined, on_cols)
    merged_unmatched, merged_first = _unmatched_side(
        merged, incoming, on_cols, merged_count
    )
    incoming_unmatched, incoming_first = _unmatched_side(
        incoming, merged, on_cols, incoming_count
    )
    _record_unmatched(
        unmatched,
        declared,
        tuple(on_cols),
        merged_unmatched,
        incoming_unmatched,
        merged_first,
        incoming_first,
    )


def _distinct_keys(rows: pd.DataFrame, names: list[str]) -> int:
    """The number of distinct key tuples among the rows of *rows*."""
    return len(rows) - int(rows.duplicated(names).sum())


def _record_widening(
    pairs: pd.DataFrame,
    individuals: pd.DataFrame,
    dropped: int,
    keyed: list[str],
    others: list[str],
    declared: int,
    unmatched: list[UnmatchedRows],
) -> None:
    """Append the rows that a widening of *individuals* onto *pairs* drops.

    Reads the key columns alone. *keyed* names the columns of *individuals* that
    the join matches and *others* those of them that *pairs* carries under the
    same name. *dropped* is the number of pair rows the widening dropped: the
    individuals are unique on *keyed*, so a pair row matches at most one in each
    slot, and the slots are probed only when *dropped* is not 0, to name the
    individual rows the dropped pair rows lack.
    """
    slot_keys = [
        pairs[[*others, slot]].rename(columns={slot: COLUMNS.id_col})[keyed]
        for slot in _PAIR_SLOTS
    ]
    missing_first: tuple[tuple[JsonScalar, ...], ...] = ()
    if dropped:
        missing = pd.concat(
            [_without_match(slot_key, individuals, keyed) for slot_key in slot_keys]
        ).sort_index(kind="stable")
        missing_first = _key_tuples(missing, keyed)
    named = pd.concat(slot_keys).drop_duplicates()
    individuals_without = _without_match(individuals, named, keyed)
    _record_unmatched(
        unmatched,
        declared,
        tuple(keyed),
        dropped,
        len(individuals_without),
        missing_first,
        _key_tuples(individuals_without, keyed),
    )


def _refuse_missing_summary_keys(
    merged: pd.DataFrame, incoming: pd.DataFrame, step: MergeStep, declared: int
) -> None:
    """Refuse a join on a summary key that is ``NaN`` in some row of either side.

    pandas matches a ``NaN`` key to a ``NaN`` key, so such a row would join
    rows that name no bin or arena.
    """
    for key in (key for key in step.keys if key in SUMMARY_KEYS):
        for side, table in (
            ("the inputs before it", merged),
            (f"input {declared}", incoming),
        ):
            missing = int(table[key].isna().sum()) if key in table else 0
            if missing:
                raise MultiInputAlignmentError(
                    f"cannot merge input {declared}: {key} is missing in {missing} "
                    f"rows of {side}, and a summary key names a bin or an arena"
                )


def _refuse_uncovered(
    merged: pd.DataFrame, incoming: pd.DataFrame, keys: list[str], declared: int
) -> None:
    """Refuse a row of the covered side that matches no row of the broadcast side.

    The broadcast side is the one unique on *keys*, the incoming side when both
    are. A row of the broadcast side that matches nothing is not refused, and
    the inner join drops it.
    """
    if incoming.duplicated(keys).any():
        broadcast, covered = merged, incoming
        broadcast_side, covered_side = "the inputs before it", f"input {declared}"
    else:
        broadcast, covered = incoming, merged
        broadcast_side, covered_side = f"input {declared}", "the inputs before it"
    uncovered = _without_match(covered, broadcast, keys)
    if uncovered.empty:
        return
    first = uncovered.iloc[0]
    values = ", ".join(f"{key}={first[key]}" for key in keys)
    raise MultiInputAlignmentError(
        f"cannot merge input {declared}: {len(uncovered)} rows of {covered_side} "
        f"have no row with the same {', '.join(keys)} in {broadcast_side}, the "
        f"first at {values}"
    )


def _named(incoming: pd.DataFrame, naming: MergeNaming) -> pd.DataFrame:
    """*incoming* with the columns that *naming* drops removed and its renames applied."""
    if naming.dropped:
        incoming = incoming.drop(columns=list(naming.dropped))
    if naming.renamed:
        incoming = incoming.rename(columns=dict(naming.renamed))
    return incoming


def _merge_on_shared_keys(
    merged: pd.DataFrame,
    incoming: pd.DataFrame,
    step: MergeStep,
    declared: int,
    *,
    cross_join: bool,
    unmatched: list[UnmatchedRows] | None,
) -> pd.DataFrame:
    """Inner-join *incoming* onto *merged* on the keys of *step*.

    Applies the naming of :func:`merge_step` and adds the checks that read rows:
    a ``NaN`` summary key, a key set that is not unique on either side, and, for
    a join on summary keys alone, a row of one side that the other does not
    cover. The rows that the join drops are appended to *unmatched* when it is
    given, counted from the key columns alone.
    """
    on_cols = list(step.keys)
    _refuse_missing_summary_keys(merged, incoming, step, declared)
    merged_repeats = bool(merged.duplicated(on_cols).any())
    if not cross_join and merged_repeats and incoming.duplicated(on_cols).any():
        raise MultiInputAlignmentError(
            f"cannot merge input {declared}: {on_cols} is not unique on either "
            "side, so the join would multiply rows"
        )
    if step.kind == "summary":
        _refuse_uncovered(merged, incoming, on_cols, declared)
    joined = merged.merge(_named(incoming, step.naming), how="inner", on=on_cols)
    if unmatched is not None:
        both_repeat = (
            merged_repeats and cross_join and bool(incoming.duplicated(on_cols).any())
        )
        _record_shared(
            merged,
            incoming,
            joined,
            on_cols,
            declared,
            unmatched,
            merged_repeats=merged_repeats,
            both_repeat=both_repeat,
        )
    return joined


def _merge_by_entry(
    merged: pd.DataFrame, incoming: pd.DataFrame, step: MergeStep, declared: int
) -> pd.DataFrame:
    """Join every row of one side to the row of the other, which holds the entry's value.

    A *step* that names a ``single`` side refuses unless that side has one row.
    The side's value is the entry's, and the other side carries summary keys that
    describe its own rows. Otherwise one side must have one row.
    """
    if step.single is not None:
        holder = merged if step.single == "merged" else incoming
        if len(holder) > 1:
            raise MultiInputAlignmentError(step.single_refusal)
    if len(merged) > 1 and len(incoming) > 1:
        raise MultiInputAlignmentError(
            f"cannot merge input {declared}: it shares no key with the inputs "
            "before it and joins by the entry, and both sides have more than one "
            "row. An input joined by the entry has one row per entry, or one per "
            "bin or arena when both sides have bin_start and bin_end or arena"
        )
    return merged.merge(_named(incoming, step.naming), how="cross")


_ENTRY_KEY: Final = "_mosaic_entry_key"
"""The constant column that a declared join by the entry matches on."""


def _json_scalar(value: object) -> JsonScalar:
    """*value*, a Python cell of a key column, as a JSON scalar."""
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _key_tuples(
    keys: pd.DataFrame, names: Sequence[str]
) -> tuple[tuple[JsonScalar, ...], ...]:
    """Up to :data:`UNMATCHED_SAMPLE` distinct key tuples of *keys*, in row order."""
    if not names:
        return ()
    distinct = keys[list(names)].drop_duplicates().head(UNMATCHED_SAMPLE).astype(object)
    return tuple(
        tuple(_json_scalar(cell) for cell in row)
        for row in distinct.itertuples(index=False, name=None)
    )


def _tuples_text(tuples: tuple[tuple[JsonScalar, ...], ...]) -> str:
    return ", ".join(f"({', '.join(str(cell) for cell in one)})" for one in tuples)


def _without_match(
    rows: pd.DataFrame, other: pd.DataFrame, names: list[str]
) -> pd.DataFrame:
    """The key columns of the rows of *rows* that match no row of *other*."""
    probe = rows[names].merge(
        other[names].drop_duplicates(), how="left", on=names, indicator=True
    )
    return rows[names][(probe["_merge"] == "left_only").to_numpy()]


def _record_unmatched(
    unmatched: list[UnmatchedRows],
    declared: int,
    keys: tuple[str, ...],
    merged_count: int,
    incoming_count: int,
    merged_first: tuple[tuple[JsonScalar, ...], ...],
    incoming_first: tuple[tuple[JsonScalar, ...], ...],
) -> None:
    """Append an :class:`UnmatchedRows` unless both sides matched every row."""
    if merged_count or incoming_count:
        unmatched.append(
            UnmatchedRows(
                position=declared,
                keys=keys,
                merged_unmatched=merged_count,
                incoming_unmatched=incoming_count,
                merged_first=merged_first,
                incoming_first=incoming_first,
            )
        )


def _nullable_columns(incoming: pd.DataFrame, keys: Collection[str]) -> pd.DataFrame:
    """*incoming* with its integer and boolean payload columns nullable.

    A left join gives a row that matches nothing null cells, which an integer or
    a boolean numpy column cannot hold.
    """
    casts: dict[str, str] = {}
    for name in _column_names(incoming):
        if name in keys:
            continue
        dtype = incoming[name].dtype
        if pd.api.types.is_bool_dtype(dtype):
            casts[name] = "boolean"
        elif pd.api.types.is_integer_dtype(dtype):
            casts[name] = "Int64"
    return incoming.astype(casts) if casts else incoming


def _unmatched_refusal(
    declared: int,
    count: int,
    side: str,
    other: str,
    keys: tuple[str, ...],
    tuples: tuple[tuple[JsonScalar, ...], ...],
) -> str:
    """The refusal of *count* rows of *side* that match no row of *other*.

    A join by the entry has no keys to name, so its text says so and ends
    without key tuples.
    """
    prefix = f"cannot merge input {declared}: {count} rows of {side} have no row"
    if not keys:
        return f"{prefix} in {other}, and input {declared} joins by the entry"
    return (
        f"{prefix} with the same {', '.join(keys)} in {other}: {_tuples_text(tuples)}"
    )


def _refuse_repeated(
    incoming: pd.DataFrame, keys: tuple[str, ...], declared: int
) -> None:
    """Refuse an input with several rows for one value of *keys*, or for the entry."""
    if keys:
        repeated = incoming.duplicated(list(keys)).to_numpy(dtype=np.bool_)
    else:
        repeated = np.arange(len(incoming)) > 0
    if not repeated.any():
        return
    text = (
        f"cannot merge input {declared}: it repeats {int(repeated.sum())} rows of "
        f"{', '.join(keys) or 'the entry'}, so a row "
        "of the inputs before it would match more than one"
    )
    if keys:
        first = _key_tuples(incoming.loc[repeated], keys)[0]
        values = ", ".join(f"{key}={cell}" for key, cell in zip(keys, first))
        text = f"{text}, the first at {values}"
    raise JoinRefused(text)


def _merge_declared(
    merged: pd.DataFrame,
    incoming: pd.DataFrame,
    step: MergeStep,
    declared: int,
    join: InputJoin,
    unmatched: list[UnmatchedRows] | None,
) -> pd.DataFrame:
    """Left-join *incoming* onto the rows of *merged* as *join* declares.

    In order: *incoming* must be unique on the keys of *step* (or hold one row
    where it joins by the entry), the rows of *merged* that *incoming* does not
    cover are kept or refused, and the rows of *incoming* that match no row of
    *merged* are dropped or refused. The merged side keeps its row order and
    row count. A dropped row is appended to *unmatched* when it is given.

    Raises:
        JoinRefused: A position that widens individual rows onto pair rows, a
            repeated key, or a row the declaration refuses.
        MultiInputAlignmentError: A ``NaN`` summary key.
    """
    if step.kind == "widen":
        raise JoinRefused(widening_join_refusal(declared))
    _refuse_missing_summary_keys(merged, incoming, step, declared)
    if step.single == "merged" and len(merged) > 1:
        raise JoinRefused(step.single_refusal)
    on = list(step.keys) or [_ENTRY_KEY]
    if not step.keys:
        merged = merged.assign(**{_ENTRY_KEY: 0})
        incoming = incoming.assign(**{_ENTRY_KEY: 0})
    _refuse_repeated(incoming, step.keys, declared)
    merged_without = _without_match(merged, incoming, on)
    incoming_without = _without_match(incoming, merged, on)
    merged_first = _key_tuples(merged_without, step.keys)
    incoming_first = _key_tuples(incoming_without, step.keys)
    if join.missing == "refuse" and len(merged_without):
        raise JoinRefused(
            _unmatched_refusal(
                declared,
                len(merged_without),
                "the inputs before it",
                f"input {declared}",
                step.keys,
                merged_first,
            )
        )
    if join.extra == "refuse" and len(incoming_without):
        raise JoinRefused(
            _unmatched_refusal(
                declared,
                len(incoming_without),
                f"input {declared}",
                "the inputs before it",
                step.keys,
                incoming_first,
            )
        )
    if join.extra == "drop" and len(incoming_without) and unmatched is not None:
        _record_unmatched(
            unmatched,
            declared,
            step.keys,
            len(merged_without),
            len(incoming_without),
            merged_first,
            incoming_first,
        )
    named = _nullable_columns(_named(incoming, step.naming), on)
    joined = merged.merge(named, how="left", on=on)
    return joined if step.keys else joined.drop(columns=[_ENTRY_KEY])


def _merge_declared_inputs(
    dfs: Iterable[tuple[int, pd.DataFrame]],
    join: InputJoin,
    *,
    cross_join: bool,
    expands_individuals: bool,
    unmatched: list[UnmatchedRows] | None,
) -> pd.DataFrame | None:
    """Merge the inputs of a declared step onto the rows of the first.

    The first item is the base, whether or not it holds rows. Each later item
    takes :func:`merge_step`'s keys and naming and goes through
    :func:`_merge_declared`. ``None`` when the merged side holds no row.
    """
    it = iter(dfs)
    first = next(it, None)
    if first is None:
        return None
    merged = first[1]
    for declared, df_next in it:
        step = merge_step(
            _column_names(merged),
            _column_names(df_next),
            declared,
            cross_join=cross_join,
            expands_individuals=expands_individuals,
        )
        if step.refusal:
            raise MultiInputAlignmentError(step.refusal)
        merged = _merge_declared(merged, df_next, step, declared, join, unmatched)
    return None if merged.empty else merged


_INCOMING_ROW: Final = "_mosaic_incoming_row"
"""The column that names a row of the later input in :func:`_matched_rows`."""

_ROW_KEYS: Final = META_COLS | SUMMARY_KEYS
"""The columns that name a row, and that :func:`merge_onto_first` keeps apart."""


def _matched_rows(
    known: pd.DataFrame,
    incoming: pd.DataFrame,
    keys: tuple[str, ...],
    base: Collection[str],
) -> npt.NDArray[np.int64]:
    """The row of *incoming* that each row of *known* matches, ``-1`` for none.

    *known* holds the keys of each row, and *incoming* is unique on *keys*. The
    keys outside *base* came from other inputs and are null where those had no
    match. A row with such a null matches on its other keys, if *incoming* is
    unique on them, and otherwise has no match.
    """
    matched = np.full(len(known), -1, dtype=np.int64)
    added = [key for key in keys if key not in base]
    absent = known[added].isna().to_numpy(dtype=np.bool_)
    patterns = absent @ (1 << np.arange(len(added), dtype=np.int64))
    numbered = incoming[list(keys)].assign(**{_INCOMING_ROW: np.arange(len(incoming))})
    for pattern in np.unique(patterns):
        rows = patterns == pattern
        unknown = {key for bit, key in enumerate(added) if int(pattern) >> bit & 1}
        on = [key for key in keys if key not in unknown]
        if unknown and (not on or bool(incoming.duplicated(on).any())):
            continue
        joined = known.loc[rows, on].merge(
            numbered[[*on, _INCOMING_ROW]], how="left", on=on
        )
        matched[rows] = joined[_INCOMING_ROW].fillna(-1).to_numpy(dtype=np.int64)
    return matched


def merge_onto_first(
    dfs: Iterable[tuple[int, pd.DataFrame]],
    source_columns: dict[tuple[int, str], str],
    unmatched: list[UnmatchedRows] | None,
) -> pd.DataFrame | None:
    """Join every later input onto the rows of the first.

    The merged frame has the rows of the first input in their order. A later
    input is matched on the keys that it shares with the inputs before it. A key
    that the first input lacks holds the value of the first later input that
    gives the row one, and a row where it is still null is matched without it
    (:func:`_matched_rows`).

    Such a key has its own name in the merged frame. The column of each later
    input stands beside it under a numbered name, null where that input has no
    match, and *source_columns* names that one. The rows of each side without a
    match are appended to *unmatched* when it is given, as counts without key
    tuples. A join by the entry is not counted.

    Raises:
        JoinRefused: A later input has several rows for one value of its keys.
        MultiInputAlignmentError: A later input cannot be aligned with the inputs
            before it, or a summary key is ``NaN``.
    """
    it = iter(dfs)
    first = next(it, None)
    if first is None:
        return None
    merged = first[1].reset_index(drop=True)
    base = _column_names(merged)
    source_columns.update(((first[0], name), name) for name in base)
    for declared, incoming in it:
        names = _column_names(incoming)
        step = merge_step(
            _column_names(merged),
            names,
            declared,
            cross_join=False,
            expands_individuals=False,
            project_sources=True,
        )
        if step.refusal:
            raise MultiInputAlignmentError(step.refusal)
        _refuse_missing_summary_keys(merged[base], incoming, step, declared)
        if step.single == "merged" and len(merged) > 1:
            raise JoinRefused(step.single_refusal)
        _refuse_repeated(incoming, step.keys, declared)
        if step.keys:
            matched = _matched_rows(merged, incoming, step.keys, base)
        else:
            matched = np.zeros(len(merged), dtype=np.int64)
        if step.keys and unmatched is not None:
            _record_unmatched(
                unmatched,
                declared,
                step.keys,
                int((matched < 0).sum()),
                len(incoming) - len(np.unique(matched[matched >= 0])),
                (),
                (),
            )
        taken = _nullable_columns(incoming, ()).reset_index(drop=True).reindex(matched)
        taken.index = merged.index
        row_keys = [name for name in names if name in _ROW_KEYS]
        naming = merge_naming(
            {*_column_names(merged), *row_keys},
            names,
            declared,
            keys=(),
            project_sources=True,
        )
        merged = pd.concat([merged, _named(taken, naming)], axis=1)
        for name in row_keys:
            if name in base:
                continue
            values = taken[name]
            if isinstance(values.dtype, pd.CategoricalDtype):
                values = values.astype(object)
            merged[name] = (
                merged[name].combine_first(values) if name in merged else values
            )
        source_columns.update(
            ((declared, name), naming.renamed.get(name, name)) for name in names
        )
    return merged


def _merge_parquet_inputs(
    dfs: Iterable[tuple[int, pd.DataFrame]],
    *,
    cross_join: bool = False,
    expands_individuals: bool = False,
    source_columns: dict[tuple[int, str], str] | None = None,
    empty_inputs: Sequence[tuple[int, tuple[str, ...]]] = (),
    join: InputJoin | None = None,
    unmatched: list[UnmatchedRows] | None = None,
) -> pd.DataFrame | None:
    """Merge parquet inputs on the identity columns they share.

    Each item carries the input's **declared** position, not its position among the
    ones that happened to load: the suffix on a collided column used to count
    survivors, so with an empty middle input a later input's column was renamed to
    an earlier input's index and read back as the wrong column entirely.

    Refuses rather than inventing rows -- see :func:`alignment_verdict`. Two escapes,
    both narrow: *cross_join* for a feature that declares a frame-only merge, and
    the multiplicity check below, which allows a one-to-many join (a per-frame table
    against a per-frame-per-id one) while refusing many-to-many.

    With *expands_individuals* (see :func:`expands_individuals`), an
    individual-level input after pair rows is widened onto them instead of
    refused. Inputs that share no alignment column join on their summary keys,
    or by the entry (see :func:`fallback_join`), each row of one side taking the
    row of the other that it matches.

    Each position folds :func:`merge_step` over the columns of the frames, which
    decides the keys, the names and the refusals that columns alone settle. The
    merge applies that decision and checks the rows.

    *empty_inputs* holds the declared position and footer names of each input that
    loaded no rows. It is read once *dfs* is exhausted, so a caller that fills it
    while *dfs* loads passes the list itself.

    With *join* the merge is the declared one (:func:`_merge_declared_inputs`):
    *dfs* holds every input, an empty one as a zero-row frame with its types, the
    first is the base, and *empty_inputs* is not read. A row that the declaration
    drops is appended to *unmatched* when it is given. Without it, a shared,
    summary or widening position that drops a row on either side appends its
    counts to *unmatched*, read from the key columns alone, and the merged
    frame is the one the merge returns without it.

    Raises:
        BroadcastRowsMissing: Another input loaded rows, and an empty input names
            no identity column and shares no alignment column with the merged
            inputs (see :func:`_unplaceable_empty_input`).
        IndividualRowsMissing: Under *expands_individuals*, the merged inputs are
            pair rows and an empty input is individual-level (see
            :func:`_unwidened_empty_input`).
        InputRowsMissing: Another input loaded rows, and any other input is empty.
            The merge places no empty input's columns, so the entry fails
            instead of carrying fewer columns than the run's other entries.
    """
    if join is not None:
        return _merge_declared_inputs(
            dfs,
            join,
            cross_join=cross_join,
            expands_individuals=expands_individuals,
            unmatched=unmatched,
        )
    it = iter(dfs)
    first = next(it, None)
    if first is None:
        return None
    merged = first[1]
    if source_columns is not None:
        source_columns.update(
            ((first[0], name), name) for name in _column_names(merged)
        )

    for declared, df_next in it:
        incoming = _column_names(df_next)
        step = merge_step(
            _column_names(merged),
            incoming,
            declared,
            cross_join=cross_join,
            expands_individuals=expands_individuals,
            project_sources=source_columns is not None,
        )
        if step.refusal:
            raise MultiInputAlignmentError(step.refusal)
        if source_columns is not None:
            for name in incoming:
                if name not in step.naming.dropped and name not in step.naming.widened:
                    source_columns[declared, name] = step.naming.renamed.get(name, name)
        if step.kind == "widen":
            merged = _widen_onto_pairs(merged, df_next, step, declared, unmatched)
        elif step.kind == "entry":
            merged = _merge_by_entry(merged, df_next, step, declared)
        else:
            merged = _merge_on_shared_keys(
                merged,
                df_next,
                step,
                declared,
                cross_join=cross_join,
                unmatched=unmatched,
            )

    lost = _unplaceable_empty_input(merged, empty_inputs)
    if lost is not None:
        raise BroadcastRowsMissing(
            f"input {lost} has no rows for this entry, and the other inputs "
            "join it by the entry or by its summary keys. Their rows cannot be "
            "written without its columns"
        )
    if expands_individuals:
        unwidened = _unwidened_empty_input(merged, empty_inputs)
        if unwidened is not None:
            raise IndividualRowsMissing(
                f"input {unwidened} holds no individual rows for this entry, so "
                "the pair rows of the merged inputs would lack the columns it "
                "widens them with"
            )
    if empty_inputs:
        raise InputRowsMissing(
            f"input {empty_inputs[0][0]} holds no rows for this entry while "
            "another input does, so the entry would be written without its columns"
        )
    if merged.empty:
        return None
    return merged


def entry_bounds_filters(
    entry_key: str,
    frame_start: int | None,
    frame_end: int | None,
    time_window: TimeWindow,
) -> list[Callable[[pd.DataFrame], pd.DataFrame]]:
    """The filters of an entry's frame bounds and time window, in that order.

    An unset bound adds no filter. The run's filter factory and a worker that
    loads its entry both filter through these.

    Args:
        entry_key: The manifest key of the entry, which the time window's error
            names.
        frame_start: The first frame kept, ``None`` for no lower bound.
        frame_end: The frame after the last kept, ``None`` for no upper bound.
        time_window: The window of ``time`` kept.

    Returns:
        The filters. The time window's filter raises :class:`ValueError` for a
        table without a ``time`` column.
    """
    filters: list[Callable[[pd.DataFrame], pd.DataFrame]] = []
    if frame_start is not None or frame_end is not None:

        def frame_filter(df: pd.DataFrame) -> pd.DataFrame:
            return filter_time_range(
                df, filter_start_frame=frame_start, filter_end_frame=frame_end
            )

        filters.append(frame_filter)
    if time_window.is_set:

        def window_filter(df: pd.DataFrame) -> pd.DataFrame:
            if COLUMNS.time_col not in df.columns:
                raise ValueError(
                    f"a time filter reads the {COLUMNS.time_col!r} column, and "
                    f"the rows of {entry_key!r} have none. Filter by frame "
                    "with filter_start_frame and filter_end_frame"
                )
            return filter_time_range(
                df,
                filter_start_time=time_window.start,
                filter_end_time=time_window.end,
                time_col=COLUMNS.time_col,
            )

        filters.append(window_filter)
    return filters


def _unplaceable_empty_input(
    merged: pd.DataFrame, empty: Sequence[tuple[int, tuple[str, ...]]]
) -> int | None:
    """The first empty input whose columns the merged frame would lose, else ``None``.

    An empty input is lost when its footer names none of ``ID_COLS`` and shares
    none of ``ALIGN_COLS`` with the columns of the merged inputs. Such an input
    joins by the entry or by its summary keys, so it adds its columns to every
    row of the entry.

    Args:
        merged: The merge of the inputs that loaded rows, named as the
            shared-key join names them.
        empty: Each empty input's declared position and footer names.
    """
    merged_columns = frozenset(_column_names(merged))
    for position, names in empty:
        columns = frozenset(names)
        if not columns & ID_COLS and not columns & merged_columns & _ALIGN_COLS:
            return position
    return None


def _unwidened_empty_input(
    merged: pd.DataFrame, empty: Sequence[tuple[int, tuple[str, ...]]]
) -> int | None:
    """The first empty individual-level input that would widen the pair rows, else ``None``.

    Applies where the merged inputs are pair rows. An individual-level input
    that loaded none adds no ``<column>__id1`` or ``<column>__id2`` to them.

    Args:
        merged: The merge of the inputs that loaded rows.
        empty: Each empty input's declared position and footer names.
    """
    if entity_level_of(_column_names(merged)) != "pair":
        return None
    for position, names in empty:
        if entity_level_of(names) == "individual":
            return position
    return None


def load_entry_data(
    file_specs: list[tuple[TableReference, LoadSpec]],
    filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]] = (),
    *,
    cross_join: bool = False,
    expands_individuals: bool = False,
    projection: ColumnProjection | None = None,
    join: InputJoin | None = None,
    keep_first: bool = False,
    unmatched: list[UnmatchedRows] | None = None,
    missing_inputs: Sequence[int] = (),
    source_columns: dict[tuple[int, str], str] | None = None,
    read_frame: Callable[[int, TableReference], pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    """Load and merge data for a single manifest entry.

    All manifest entries are parquet. Multiple inputs are merged via
    inner join on shared alignment columns. DataFrames are loaded
    lazily and merged incrementally to minimize peak memory. An input that
    loads no rows fails the entry while another input loads rows, because the
    merge cannot place its columns. Only an empty input whose footer cannot be
    read is left out. *projection* selects the columns each table is read for,
    and ``None`` reads every column.

    With *join*, input 0 is the base and every other input is joined onto its
    rows as the declaration says (:func:`_merge_declared`). An input that loads
    no rows is read as a zero-row frame with the types of its footer, and takes
    part in the merge like any other. *unmatched* collects the rows the
    declaration drops. *missing_inputs* lists the positions of the inputs that
    hold no file for the entry.

    With *keep_first*, every row of input 0 is kept and every other input is
    joined onto those rows (:func:`merge_onto_first`), and *join* is not read. An
    input that loads no rows fails the entry, as in the ordinary join.

    For a join without a declaration, *source_columns* records where each input
    column appears in the merged frame, keyed by declared position and column
    name.
    A prepared selection supplies *read_frame* to read its checked columns
    at each input position.

    Raises:
        JoinedInputMissing: *missing_inputs* is not empty. Raised before a file
            is read.
        JoinRefused: Under *join*, the rows break the declaration.
        PairRowsMissing: Under *expands_individuals*, input 0 is pair-level and
            holds no rows, and a later individual-level input does. Leaving
            input 0 out would merge individual rows for a consumer keyed by
            pair rows.
        BroadcastRowsMissing: Another input loaded rows, and an input that loaded
            none names no identity column and shares no alignment column with the
            merged inputs. Leaving it out would give the entry a frame without the
            columns that the run's other entries have.
        IndividualRowsMissing: Under *expands_individuals*, input 0 loaded pair
            rows and an individual-level input loaded none. Leaving it out would
            give the entry's pair rows no ``__id1`` and ``__id2`` columns for it.
        InputRowsMissing: Another input loaded rows, and any other input whose
            footer can be read loaded none. Leaving it out would give the entry
            fewer columns than the run's other entries. Under *keep_first*, any
            input loaded none.
    """
    if missing_inputs:
        raise JoinedInputMissing(
            f"input {min(missing_inputs)} holds no output for this entry, and the "
            "step keeps every row of input 0"
        )
    empty: list[tuple[int, tuple[str, ...]]] = []

    def _load_declared() -> Iterator[tuple[int, pd.DataFrame]]:
        for declared, (table, load_spec) in enumerate(file_specs):
            df = _read_parquet_table(table, load_spec, projection)
            if df is not None:
                yield declared, df

    def _load_dfs() -> Iterator[tuple[int, pd.DataFrame]]:
        pair_input_empty = False
        for declared, (table, load_spec) in enumerate(file_specs):
            df = (
                load_parquet_dataframe(table, load_spec, projection=projection)
                if read_frame is None
                else read_frame(declared, table)
            )
            if df is None:
                names = (
                    table.column_names()
                    if isinstance(load_spec, ParquetLoadSpec)
                    else None
                )
                if names is not None:
                    empty.append((declared, names))
                pair_input_empty = pair_input_empty or (
                    declared == 0
                    and expands_individuals
                    and names is not None
                    and entity_level_of(names) == "pair"
                )
                continue
            if pair_input_empty and entity_level_of(_column_names(df)) == "individual":
                raise PairRowsMissing(
                    f"input 0 holds no pair rows for this entry, so the "
                    f"individual rows of input {declared} have none to widen onto"
                )
            yield declared, df

    def _load_nonempty() -> Iterator[tuple[int, pd.DataFrame]]:
        for declared, df in _load_declared():
            if df.empty:
                raise InputRowsMissing(f"input {declared} holds no rows for this entry")
            yield declared, df

    if keep_first:
        merged = merge_onto_first(
            _load_nonempty(),
            {} if source_columns is None else source_columns,
            unmatched,
        )
    else:
        merged = _merge_parquet_inputs(
            _load_dfs() if join is None else _load_declared(),
            cross_join=cross_join,
            expands_individuals=expands_individuals,
            empty_inputs=empty,
            source_columns=source_columns,
            join=join,
            unmatched=unmatched,
        )
    if merged is None:
        return None
    for fn in filters:
        merged = fn(merged)
        if merged.empty:
            return None
    return merged


def order_values(df: pd.DataFrame, order_col: str) -> npt.NDArray[np.float64]:
    """The order column as a float array, with unreadable cells as NaN.

    Confined to one annotated function for the reason ``read_parquet_table`` is:
    ``pd.to_numeric`` is typed as returning a scalar-or-array union, so every
    direct call leaves its result partially unknown and the unknown spreads into
    whatever compares against it.

    Float rather than int because the order column may be ``time``, and because a
    NaN is how an unreadable cell has to arrive -- it compares false against both
    ends of an interval, which is the right answer for a row whose frame cannot
    be read.
    """
    return np.asarray(pd.to_numeric(df[order_col], errors="coerce"), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class CoreSelector:
    """Which of an overlapped output's rows belong to the entry being computed.

    Replaces the ``(core_start, core_end)`` row offsets, which were measured on
    the *input* and applied to the *output*. That was only ever sound for a
    feature returning one row per input row in input order, and the ``Feature``
    protocol has never required either: a feature that sorts by ``(id, frame)``
    scatters the core rows into one block per individual, one that filters
    returns fewer, and one that reduces to a row per frame returns N times fewer.
    Each produced a right-sized, wrong-content output with no error.

    A frame interval says the same thing about the output that it says about the
    input, whatever the feature did to the rows in between, and it is exact
    because ``verify_overlap_supported`` has already established that the three
    segments do not share frame numbers.

    Attributes:
        order_col: The column the interval is read on.
        first: Lowest frame belonging to the entry, inclusive.
        last: Highest frame belonging to the entry, inclusive.
        entry_key: Named only so a refusal can say which entry it was trimming.
    """

    order_col: str
    first: int
    last: int
    entry_key: str = ""

    def mask(self, df: pd.DataFrame) -> npt.NDArray[np.bool_]:
        """Which rows of *df* fall inside the interval.

        An array rather than a ``Series`` so the result carries no index: it is
        applied to the frame it was computed from, and an index-aligned boolean
        would silently reindex against an output whose index the feature reset.
        """
        values = order_values(df, self.order_col)
        return (values >= self.first) & (values <= self.last)


def core_selector(df: pd.DataFrame, entry_key: str) -> CoreSelector:
    """The frame interval of an entry's own rows, before any neighbor is added.

    Args:
        df: The entry's own table.
        entry_key: The entry's key, which a refusal to trim names.

    Returns:
        The selector on the order column of *df*, from its first to its last
        value.
    """
    order_col = resolve_order_col(df)
    core_frames = pd.to_numeric(df[order_col], errors="coerce")
    return CoreSelector(
        order_col=order_col,
        first=int(core_frames.min()),
        last=int(core_frames.max()),
        entry_key=entry_key,
    )


def load_neighbor(
    file_specs: Sequence[tuple[TableReference, LoadSpec]],
    filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]],
    *,
    expands_individuals: bool,
    projection: ColumnProjection | None,
    join: InputJoin | None,
) -> pd.DataFrame | None:
    """Load the input of a neighboring entry with that entry's own filters applied.

    A neighboring entry with an input that holds no rows its merge needs
    (:class:`EntryRowsMissing`, such as pair rows or the per-entry rows of a
    broadcast input), or whose rows break the declared merge, gives no context,
    as one that loads no rows does. The rows the merge drops are not recorded:
    the run reports the entry's own load.

    Args:
        file_specs: The neighboring entry's input files and how each is read.
        filters: The neighboring entry's filters, built for that entry.
        expands_individuals: Whether the load widens individual-level inputs onto
            the pair rows of input 0, as the entry's own load does.
        projection: The columns read from each input, as the entry's load reads
            them, ``None`` for every column.
        join: The step's declared merge, ``None`` for the undeclared one.

    Returns:
        The neighboring entry's table, or ``None`` for no context.
    """
    try:
        return load_entry_data(
            list(file_specs),
            filters=filters,
            expands_individuals=expands_individuals,
            projection=projection,
            join=join,
        )
    except EntryRowsMissing:
        return None


def _frame_window(
    df: pd.DataFrame | None, overlap_frames: int, *, keep_tail: bool
) -> pd.DataFrame | None:
    """The last (or first) *overlap_frames* frame numbers of a neighboring entry.

    Frames, not rows. ``.iloc[-N:]`` took N *rows*, so a table of M individuals
    yielded ceil(N/M) frames of context, fewer where the last frames had
    dropouts, and it assumed the parquet was stored in temporal order -- which
    the id-major converters do not guarantee. Hence ``max()``/``min()`` over the
    column rather than a position.

    Gaps make the row count vary, which is what "N frames of context" should
    mean. A window that selects nothing is legal -- the neighboring entry's last N frame
    numbers can all be dropouts -- and the caller treats it as an absent
    neighboring entry. ``overlap_frames`` wider than the neighboring entry selects
    all of it, with no special case.
    """
    if df is None or df.empty or COLUMNS.frame_col not in df.columns:
        return df if df is not None and not df.empty else None
    frames = pd.to_numeric(df[COLUMNS.frame_col], errors="coerce")
    if frames.isna().all():
        return None
    if keep_tail:
        window = df[frames > int(frames.max()) - overlap_frames]
    else:
        window = df[frames < int(frames.min()) + overlap_frames]
    return None if window.empty else window


def with_neighbors(
    df: pd.DataFrame,
    previous: pd.DataFrame | None,
    following: pd.DataFrame | None,
    overlap_frames: int,
) -> pd.DataFrame:
    """The entry's table between the frames of the neighboring entries around it.

    Each neighboring entry is windowed by frame value, after its own filters ran:
    the nearest-neighbor filter is built from a feature table keyed on the frames
    as written, so it has to meet them unaltered.

    Args:
        df: The entry's own table.
        previous: The input of the entry before, or ``None`` for none.
        following: The input of the entry after, or ``None`` for none.
        overlap_frames: The frames kept of each neighboring entry, the last of
            *previous* and the first of *following*.

    Returns:
        *previous*'s tail, *df* and *following*'s head, concatenated with a
        fresh index.
    """
    window_before = _frame_window(previous, overlap_frames, keep_tail=True)
    window_after = _frame_window(following, overlap_frames, keep_tail=False)
    parts = [part for part in (window_before, df, window_after) if part is not None]
    return pd.concat(parts, ignore_index=True)


def _integers(values: npt.NDArray[np.generic]) -> npt.NDArray[np.int64]:
    """*values* as integers, a float truncated toward zero as ``int()`` does.

    Raises:
        ValueError: A float value is NaN or infinite, which ``int()`` refuses.
    """
    if values.dtype.kind == "f" and not bool(np.isfinite(values).all()):
        raise ValueError("cannot convert a NaN or infinite value to an integer")
    return values.astype(np.int64)


@dataclass(frozen=True, slots=True)
class NeighborLookup:
    """Each individual's nearest neighbor in each frame, from a neighbor table.

    A key is an integer ``(frame, id)`` and holds one neighbor id. Of the rows
    naming one key, the last row with a neighbor sets it, and a row whose
    neighbor is NaN sets nothing. An empty lookup is false.

    Attributes:
        keys: Each ``(frame, id)`` key once.
        neighbors: The neighbor id of each key, in the order of *keys*.
    """

    keys: pd.MultiIndex
    neighbors: npt.NDArray[np.int64]

    @classmethod
    def from_rows(
        cls,
        frames: npt.NDArray[np.generic],
        ids: npt.NDArray[np.generic],
        neighbors: npt.NDArray[np.generic],
    ) -> NeighborLookup:
        """The lookup of a neighbor table's ``frame``, ``id`` and ``nn_id``.

        A float frame or id is truncated toward zero, as ``int()`` does.

        Raises:
            ValueError: A row with a neighbor has a NaN or infinite frame or
                id.
        """
        present = ~np.isnan(neighbors)
        keys = pd.MultiIndex.from_arrays(
            [_integers(frames[present]), _integers(ids[present])]
        )
        last = ~keys.duplicated(keep="last")
        return cls(keys=keys[last], neighbors=_integers(neighbors[present])[last])

    @classmethod
    def empty(cls) -> NeighborLookup:
        """The lookup of no row, which keeps every pair."""
        none = np.zeros(0, np.int64)
        return cls.from_rows(none, none, none.astype(np.float64))

    def __len__(self) -> int:
        return len(self.neighbors)

    def neighbor_of(
        self, frames: npt.NDArray[np.int64], ids: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
        """Whether each ``(frame, id)`` has a neighbor, and which one.

        Returns:
            A boolean array of the keys found, and an array of their neighbor
            ids that holds 0 where a key is not found.
        """
        if not len(self):
            return np.zeros(len(frames), dtype=bool), np.zeros(len(frames), np.int64)
        positions = self.keys.get_indexer(pd.MultiIndex.from_arrays([frames, ids]))
        found = positions >= 0
        return found, np.where(found, self.neighbors[positions], 0)


def build_nn_lookup(
    ds: Dataset,
    group: str,
    sequence: str,
    pair_filter_spec: NNResult,
) -> NeighborLookup:
    """
    Build a per-frame nearest-neighbor lookup for a given sequence.

    Returns each ``(frame, individual_id)``'s ``nn_id`` from the
    nearest-neighbor feature parquet, which is read for those columns alone.
    Returns an empty lookup when the NN feature has not been computed for this
    sequence (fail-open).

    ``NNResult`` is a ``Result``, so on the ``run_feature`` path
    :func:`~mosaic.core.pipeline.resolve.resolve_references` has already pinned
    ``pair_filter_spec.run_id`` and the fallback below does not fire. It used to:
    a pair filter resolved to "latest" here, at load time, while the identifier
    that named the run knew only ``None`` -- the same defect as an unpinned
    ``templates``, in a fourth place.
    """

    feature_name = pair_filter_spec.feature
    run_id = pair_filter_spec.run_id
    if run_id is None:
        run_id, _ = latest_feature_run_root(ds, feature_name)

    idx_df = feature_run_rows(
        ds,
        feature_name,
        run_id,
        filter_ext=".parquet",
        scope=Scope(entries=[(group, sequence)]),
    )
    if idx_df.empty:
        return NeighborLookup.empty()

    nn_path = ds.resolve_path(idx_df.iloc[0]["abs_path"])
    names = read_parquet_column_names(nn_path)
    if names is None:
        # An absent or unreadable file raises here, as a read of it does.
        names = tuple(_column_names(pd.read_parquet(nn_path)))

    # below is probably too defensive, NNResult (as a per sequence result) has a known parquet schema
    frame_col = "frame" if "frame" in names else ("time" if "time" in names else None)
    if frame_col is None or "id" not in names or "nn_id" not in names:
        return NeighborLookup.empty()

    df_nn = pd.read_parquet(nn_path, columns=[frame_col, "id", "nn_id"])
    return NeighborLookup.from_rows(
        df_nn[frame_col].to_numpy(), df_nn["id"].to_numpy(), df_nn["nn_id"].to_numpy()
    )


def nn_pair_mask(df: pd.DataFrame, nn_lookup: NeighborLookup) -> npt.NDArray[np.bool_]:
    """
    Return a boolean mask for rows in a pair-feature DataFrame where at
    least one individual in the pair considers the other its nearest neighbor.

    For pair (id1, id2) at frame F the row is kept when:
      - the neighbor of ``(F, id1)`` is ``id2`` (id1's NN is id2), **or**
      - the neighbor of ``(F, id2)`` is ``id1`` (id2's NN is id1).

    Returns all-True when the DataFrame lacks the required columns or
    when *nn_lookup* is empty (fail-open).
    """
    frame_col = (
        "frame" if "frame" in df.columns else ("time" if "time" in df.columns else None)
    )
    if (
        not nn_lookup
        or frame_col is None
        or "id1" not in df.columns
        or "id2" not in df.columns
    ):
        return np.ones(len(df), dtype=bool)

    frames = df[frame_col].to_numpy(dtype=np.int64)
    id1s = df["id1"].to_numpy(dtype=np.int64)
    id2s = df["id2"].to_numpy(dtype=np.int64)

    first_found, first_neighbor = nn_lookup.neighbor_of(frames, id1s)
    second_found, second_neighbor = nn_lookup.neighbor_of(frames, id2s)
    return (first_found & (first_neighbor == id2s)) | (
        second_found & (second_neighbor == id1s)
    )


def named_pair_filter(params: Params) -> NNResult | None:
    """The nearest-neighbor run that the ``pair_filter`` of *params* names, if any."""
    value = getattr(params, "pair_filter", None)
    if isinstance(value, NNResult) and value.feature:
        return value
    return None


def nn_pair_filter(
    ds: Dataset, group: str, sequence: str, spec: NNResult
) -> Callable[[pd.DataFrame], pd.DataFrame] | None:
    """Build the filter that keeps the nearest-neighbor pairs of one entry.

    The run's filter factory and an entry's task both build the filter here, so
    each keeps the same rows of an entry.

    Args:
        ds: The dataset that holds the neighbor run, directly or through a link.
        group: The entry's group.
        sequence: The entry's sequence.
        spec: The nearest-neighbor run whose table gives each individual's
            neighbor.

    Returns:
        ``None`` for an empty lookup, which an entry the neighbor run lacks gives
        and which filters nothing. Otherwise a function that keeps the rows of
        :func:`nn_pair_mask` and resets the index.

    Raises:
        Exception: Whatever :func:`build_nn_lookup` raises, such as the error of
            a neighbor table that cannot be read.
    """
    nn_lookup = build_nn_lookup(ds, group, sequence, spec)
    if not nn_lookup:
        return None

    def keep_neighbor_pairs(df: pd.DataFrame) -> pd.DataFrame:
        mask = nn_pair_mask(df, nn_lookup)
        return df.loc[mask].reset_index(drop=True)

    return keep_neighbor_pairs


def row_individual_pairs(df: pd.DataFrame) -> np.ndarray | None:
    """Each row's ``(id1, id2)``, for aligning labels to rows rather than to frames.

    A pair row gives its ``id1`` (the focal) and ``id2``. An individual row gives
    ``(id, -1)``, so an individual label and every pair label focal on that
    individual match it. A missing id is ``-1``, a wildcard.

    Returns:
        An ``(len(df), 2)`` int64 array, or ``None`` when *df* carries no id
        column, or carries ids that are not integers (names, say). ``None``
        means the frame alone aligns a row to its label, as it did before rows
        carried individuals.
    """
    if "id1" in df.columns and "id2" in df.columns:
        columns = [df["id1"], df["id2"]]
    elif COLUMNS.id_col in df.columns:
        columns = [df[COLUMNS.id_col], pd.Series(-1, index=df.index)]
    else:
        return None
    pairs = np.empty((len(df), 2), dtype=np.int64)
    for position, column in enumerate(columns):
        numeric = pd.to_numeric(column, errors="coerce")
        if bool((numeric.isna() & column.notna()).any()):
            return None
        filled = numeric.fillna(-1).to_numpy(dtype=np.float64)
        if not np.all(np.mod(filled, 1) == 0):
            return None
        pairs[:, position] = filled.astype(np.int64)
    return pairs


def _projection(
    path: LabelInput, labels: LabelsSource, reader: str
) -> tuple[GroundTruthLabelsSource, str]:
    """The labels source and its ``behavior``, for a ``multi_label_v1`` file.

    Raises:
        MultiLabelRefused: *labels* is no ground-truth source or sets no
            ``behavior``. The message lists the file's behaviors and names *reader*.
    """
    if isinstance(labels, GroundTruthLabelsSource) and labels.behavior is not None:
        return labels, labels.behavior
    names = [str(name) for name in multi_label_file(path).label_names]
    raise multi_label_refusal(
        path, reader, f"Set `behavior` on the labels source to one of {names}."
    )


def _behavior_column(
    path: LabelInput,
    rows: MultiLabelRows,
    source: GroundTruthLabelsSource,
    behavior: str,
) -> npt.NDArray[np.int64]:
    """The labels of *behavior* in *rows* after the controls of *source*.

    A label is 1 where the behavior happens, 0 where it was scored as not
    happening and :data:`~mosaic.core.helpers.UNLABELED` elsewhere.

    Raises:
        ValueError: A remap target is not an id of the file, or the controls leave no
            behavior of that name.
    """
    controlled = controlled_rows(rows, remap=source.remap, mask=source.mask, path=path)
    if behavior not in controlled.label_names:
        raise ValueError(
            f"{path}: behavior {behavior!r} is not a behavior of the labels after "
            f"remap and mask, which hold {list(controlled.label_names)}. Name one "
            "of them."
        )
    column = controlled.label_names.index(behavior)
    cells = controlled.values[:, column].astype(np.int64)
    return np.where(cells < 0, UNLABELED, cells)


def _projected_labels(
    path: LabelInput,
    df: pd.DataFrame,
    labels: LabelsSource,
    default_label: int | None,
) -> np.ndarray:
    """One behavior of a ``multi_label_v1`` file as 1, 0 or ``UNLABELED`` per row."""
    source, behavior = _projection(path, labels, "labels_for_rows")
    if default_label is not None:
        raise ValueError(
            f"{path}: default_label is {default_label}, which a {MULTI_LABEL_FORMAT} "
            "file takes no value for: a row no interval scores is unlabeled. "
            "Leave `default_label` unset."
        )
    ids = row_individual_pairs(df)
    if ids is None and isinstance(path, RevisionLabels):
        raise revision_rows_without_ids(path)
    rows = multi_label_rows(path, _row_frames(df), ids)
    return _behavior_column(path, rows, source, behavior)


def labels_for_rows(
    path: LabelInput,
    df: pd.DataFrame,
    labels: LabelsSource,
    *,
    default_label: int | None = None,
) -> np.ndarray:
    """One label per row of *df*, from the label file or revision entry at *path*.

    The one per-row alignment: extract-labeled-templates, ``load_values`` and the
    scoring helpers all call it, so a row is labeled one way everywhere. A row is
    matched by its frame and its own individuals (:func:`row_individual_pairs`),
    so a pair row takes the label of its own direction, and a row no event
    matches takes the file's background class -- :data:`~mosaic.core.helpers.UNLABELED`
    (``-1``) for a file with none. A :class:`GroundTruthLabelsSource` then
    applies its ``mask`` and ``remap`` (:meth:`GroundTruthLabelsSource.relabel`).

    Rows without ids are aligned by frame alone, and are refused for a file that
    holds a pair stored in one direction with its first id the larger and no mirrored
    event, which that rule would drop and leave its frame unlabeled.

    A ``multi_label_v1`` file is read through the ``behavior`` of a
    :class:`GroundTruthLabelsSource`: its ``mask`` and ``remap`` act on the file's
    behaviors (:func:`~mosaic.core.multi_label.controlled_rows`), and the label is
    1 where the behavior happens, 0 where it was scored as not happening and
    :data:`~mosaic.core.helpers.UNLABELED` elsewhere. No other format takes a
    ``behavior``.

    An entry of a behavior revision labels individuals and pairs, so a row reads the
    entries of its own level alone: an individual row of ``o`` takes ``[o, -1]`` and a
    pair row ``(o, q)`` takes ``[o, q]``. A row whose first id is ``-1`` reads
    :data:`~mosaic.core.helpers.UNLABELED`, in every column of the multi-label
    reading. Only a file keeps the wildcard.

    Args:
        path: The ``.npz`` label file of the row's entry, or the entry of a
            revision.
        df: Rows with a ``frame`` column.
        labels: The labels source *path* was resolved for.
        default_label: The label for an unmatched row. ``None`` takes the
            file's background class. A ``multi_label_v1`` file takes none, and
            neither does a revision.

    Returns:
        An int64 array of ``len(df)`` labels.

    Raises:
        ValueError: *df* has no ``frame`` column; *labels* sets a ``behavior`` and
            the file is of another format; a ``multi_label_v1`` file is given
            a ``default_label`` or a ``behavior`` its controls leave out; a
            revision is given a ``default_label`` or rows without ids; the file's
            ``labels`` have more than one dimension; or *df* has no ids and the file
            holds a pair stored in one direction alone, its first id the larger.
        MultiLabelRefused: The file is ``multi_label_v1`` and *labels* sets no
            ``behavior``.
    """
    label_format = label_format_of(path, allow_pickle=True)
    if label_format == MULTI_LABEL_FORMAT:
        return _projected_labels(path, df, labels, default_label)
    if isinstance(labels, GroundTruthLabelsSource) and labels.behavior is not None:
        raise ValueError(
            f"{path}: labels.behavior is {labels.behavior!r}, which selects a "
            f"behavior of a {MULTI_LABEL_FORMAT} file, and this is a "
            f"{label_format} file. Leave `behavior` unset."
        )
    aligned = load_labels_for_feature_frames(
        path,
        _row_frames(df),
        default_label=default_label,
        individual_filter=row_individual_pairs(df),
    )
    if isinstance(labels, GroundTruthLabelsSource):
        return labels.relabel(aligned)
    return aligned


def label_class_names(path: LabelInput, labels: LabelsSource) -> dict[int, str]:
    """The class names of the labels :func:`labels_for_rows` gives for *path*.

    Args:
        path: The ``.npz`` label file, or the entry of a revision.
        labels: The labels source *path* was resolved for.

    Returns:
        ``{0: "none", 1: <behavior>}`` for a ``multi_label_v1`` file, which
        *labels* reads through its ``behavior``. For another file, the class ids
        it records mapped to their names, empty when it records none.

    Raises:
        MultiLabelRefused: The file is ``multi_label_v1`` and *labels* sets no
            ``behavior``.
    """
    if label_format_of(path, allow_pickle=True) != MULTI_LABEL_FORMAT:
        return label_vocabulary(open_label_arrays(path, allow_pickle=True))
    _, behavior = _projection(path, labels, "label_class_names")
    return {0: "none", 1: behavior}


def events_for_rows(path: LabelInput, df: pd.DataFrame) -> RowEvents:
    """The event of the label file or revision entry at *path* that labels each row.

    Rows are matched as :func:`labels_for_rows` matches them, so
    ``events_for_rows(path, df).labels`` is its result with ``default_label``
    unset, before label controls. A reader gathers any other per-event column of
    the file from the rows' ``positions``, and ``matches`` counts the events each
    row matched.

    Args:
        path: The ``.npz`` label file of the rows' entry, or the entry of a
            revision, whose rows match by their own ids.
        df: Rows with a ``frame`` column.

    Returns:
        Each row's event position, match count and label
        (:class:`~mosaic.core.helpers.RowEvents`).

    Raises:
        ValueError: *df* has no ``frame`` column, or *path* is a revision and the
            rows carry no ids.
        MultiLabelRefused: The file is ``multi_label_v1``, which holds intervals
            and no events.
    """
    refuse_multi_label(
        label_format_of(path, allow_pickle=True),
        path,
        "label-predictions",
        "A predictions kind is an event file.",
    )
    return events_for_frames(
        path, _row_frames(df), individual_filter=row_individual_pairs(df)
    )


_SELF_DIRECTION: Final = -1
"""The ``perspective`` of the rows of one track, which a self head writes."""


@dataclass(frozen=True)
class RowLayout:
    """The rows of a prediction table, as the events of a label file address them.

    Attributes:
        shape: ``pair`` for rows of ``id1`` and ``id2``, ``individual`` for rows
            of ``id``, and ``frame`` for rows with no integer ids, which a frame
            alone aligns to a label.
        direction: For ``pair`` rows, the one perspective whose rows are scored:
            ``0`` is the row whose ``id1`` is the lower id and ``1`` the row whose
            ``id1`` is the higher, the rule every pair feature writes its
            ``perspective`` column by, and ``-1`` the rows of one track, whose
            second id is ``-1``. ``None`` scores every direction.
        undirected: Whether a pair is one row per frame whichever direction an
            event names it in, as ``mean_probabilities`` scores it.
    """

    shape: Literal["pair", "individual", "frame"]
    direction: int | None = None
    undirected: bool = False

    @classmethod
    def of(
        cls, df: pd.DataFrame, *, direction: int | None = None, undirected: bool = False
    ) -> RowLayout:
        """The layout of the rows of *df*, with the direction and pairing given."""
        if row_individual_pairs(df) is None:
            return cls("frame")
        if "id1" in df.columns and "id2" in df.columns:
            return cls("pair", direction, undirected)
        return cls("individual")


@dataclass(frozen=True)
class UnpredictedRows:
    """The labeled rows that no prediction row covers.

    Attributes:
        frames: The frame of each row.
        labels: The class of each row, after the labels source's ``mask`` and
            ``remap``. Never :data:`~mosaic.core.helpers.UNLABELED`.
        n_conflicting: Undirected pairs no row covers that are dropped because
            their two directions carry different labels, the class a direction no
            event names being the file's background. A direction that a
            ``multi_label_v1`` file leaves unscored carries none. A pair a row
            covers is counted by the scorer.
    """

    frames: npt.NDArray[np.int64]
    labels: npt.NDArray[np.int64]
    n_conflicting: int = 0


def unpredicted_label_rows(
    path: LabelInput,
    labels: LabelsSource,
    layout: RowLayout,
    df: pd.DataFrame | None = None,
) -> UnpredictedRows:
    """The labeled rows of the label file or revision entry at *path* that no row of *df* covers.

    A scorer that walks the rows of a prediction table never meets a labeled row
    the table lacks, so a model that drops hard frames would be scored on the
    rest. This enumerates the rows the file labels, in the row space of the
    table (*layout*), and keeps the ones no row matches. The file's own events
    are the rows, so a frame the file leaves to its background class is not one.

    A row is one a prediction table of that layout would hold and an event
    labels: ``(frame, id1, id2)`` for ``pair`` rows, in both directions of each
    named pair, and ``(frame, id)`` for ``individual`` rows, where an event
    ``(i, j)`` labels the row of ``i``. Its class is the one :func:`labels_for_rows`
    gives it, the last event matching it by the wildcard rule, then the labels
    source's ``mask`` and ``remap``, so a row whose class is
    :data:`~mosaic.core.helpers.UNLABELED` is not one. A row no event labels is
    not one, so a frame the file leaves to its background class holds none. An
    event of an individual or of the scene counts once when it labels none of
    those rows. Rows with no ids are one per ``frame``, labeled by its last event,
    with the reverse of a stored pair dropped. A row is covered when some
    row of *df* at its frame matches it by the same wildcard rule.

    An entry of a behavior revision labels individuals and pairs, so each row reads
    the events of its own level alone and only the keys of the layout's level are
    rows: ``pair`` rows are the events with a partner and ``individual`` rows the
    events without one. A row whose first id is ``-1`` covers nothing, and rows
    without ids (the ``frame`` layout) are refused.

    A ``multi_label_v1`` file is read through the ``behavior`` of *labels*. Its
    rows are the frames that a scored range of the behavior, or of a behavior the
    controls send to it, covers: ``(frame, id1, id2)`` in the range's own
    direction for ``pair`` rows, ``(frame, id, -1)`` for the range of one track
    and for ``individual`` rows, and ``(frame, -1, -1)`` for the scene and for
    rows without ids. A row's class is the projected value of its own ids, and a
    row it leaves unscored is not one. Under the direction ``-1`` only the rows of
    one track and of the scene count. A row of one track covers only the key of
    its own individual whose second id is ``-1``, and no pair key.

    Args:
        path: The ``.npz`` label file of the entry, or the entry of a revision.
        labels: The labels source *path* was resolved for.
        layout: The rows of the prediction table. Under a ``direction`` only the
            keys of that direction, and the rows of that ``perspective``, count.
        df: The entry's prediction rows, with a ``frame`` column, or ``None`` for
            an entry with no table, whose every labeled row is then unpredicted.

    Returns:
        The labeled rows with no prediction row, in order of frame.

    Raises:
        SegmentsOnlyLabels: The file is ``segments_v1``, which holds no frames.
        MultiLabelRefused: The file is ``multi_label_v1`` and *labels* sets no
            ``behavior``.
        ValueError: *df* has no ``frame`` column, or the controls of *labels*
            leave no behavior of its name, or *path* is a revision and *layout*
            has no ids.
    """
    own_level = isinstance(path, RevisionLabels)
    if own_level and layout.shape == "frame":
        raise revision_rows_without_ids(path)
    if label_format_of(path, allow_pickle=True) == MULTI_LABEL_FORMAT:
        return _unpredicted_behavior_rows(path, labels, layout, df)
    events = label_events(path)
    table = pd.DataFrame(
        {
            "frame": events.frames,
            "first": events.individual_ids[:, 0],
            "second": events.individual_ids[:, 1],
            "label": events.labels,
        }
    )
    if own_level:
        at_level = (
            table["second"] >= 0 if layout.shape == "pair" else table["second"] < 0
        )
        table = table.loc[at_level]
    elif layout.shape == "frame":
        first, second = table["first"], table["second"]
        table = table.loc[(first <= second) | (first < 0) | (second < 0)]
        table = table.assign(first=-1, second=-1)
    elif layout.shape == "individual":
        table = table.assign(second=-1)
    keys = (
        table.groupby(["frame", "first", "second"], sort=True)["label"]
        .last()
        .reset_index()
    )
    keys["label"] = _with_controls(labels, keys["label"].to_numpy())
    keys = keys.loc[keys["label"] != UNLABELED]
    n_conflicting = 0
    if layout.shape == "pair" and layout.undirected:
        keys, conflicting = _undirected_keys(path, events, keys, labels)
        n_conflicting = int(
            (~_covered_keys(conflicting, layout, df, events_matcher(path))).sum()
        )
    elif layout.shape != "frame":
        keys = _directed_keys(path, events, keys, labels, layout)
    covered = _covered_keys(keys, layout, df, events_matcher(path))
    left = keys.loc[~covered]
    return UnpredictedRows(
        frames=left["frame"].to_numpy(dtype=np.int64),
        labels=left["label"].to_numpy(dtype=np.int64),
        n_conflicting=n_conflicting,
    )


def _scored_frames(
    starts: npt.NDArray[np.int64], ends: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.int64]]:
    """Each frame of the ranges ``[start, end)``, and the position of its range."""
    lengths = ends - starts
    owner = np.repeat(np.arange(starts.size), lengths)
    first_of_owner = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return owner, starts[owner] + np.arange(owner.size) - first_of_owner


def _members_of(
    path: LabelInput,
    file: MultiLabelFile,
    source: GroundTruthLabelsSource,
    behavior: str,
) -> set[int]:
    """The ids of the behaviors of *file* that the controls send to *behavior*.

    Each behavior's own cells are one positive column of a matrix. The column
    that the controls give *behavior* then holds a positive cell for each behavior
    sent to it.
    """
    count = len(file.label_ids)
    own_cells = MultiLabelRows(
        values=np.where(np.eye(count, dtype=np.bool_), 1, -1).astype(np.int8),
        label_ids=tuple(int(label) for label in file.label_ids),
        label_names=tuple(str(name) for name in file.label_names),
    )
    sent = _behavior_column(path, own_cells, source, behavior)
    return {
        identifier
        for identifier, cell in zip(own_cells.label_ids, sent, strict=True)
        if cell == 1
    }


def _behavior_keys(
    file: MultiLabelFile, members: set[int], layout: RowLayout
) -> pd.DataFrame:
    """The rows of *layout* that a scored range of one of *members* covers.

    Returns:
        One row per distinct key, with ``frame``, ``first`` and ``second``, in
        order of frame.
    """
    held = np.isin(file.scored_label, sorted(members))
    owner, frames = _scored_frames(
        file.scored_start_frame[held], file.scored_end_frame[held]
    )
    first = file.scored_individual[held][owner]
    second = file.scored_target[held][owner]
    if layout.shape == "frame":
        first = np.full_like(first, -1)
    if layout.shape != "pair":
        second = np.full_like(second, -1)
    keys = pd.DataFrame({"frame": frames, "first": first, "second": second})
    if layout.shape == "pair":
        named = (keys["first"] >= 0) & (keys["second"] >= 0)
        if layout.undirected:
            ordered_first, ordered_second = _ordered_ids(keys["first"], keys["second"])
            keys = keys.assign(first=ordered_first, second=ordered_second)
        elif layout.direction == _SELF_DIRECTION:
            keys = keys.loc[~named]
        elif layout.direction is not None:
            keys = keys.loc[
                ~named | _in_direction(keys["first"], keys["second"], layout.direction)
            ]
    return keys.drop_duplicates().sort_values(["frame", "first", "second"])


def _key_labels(
    path: LabelInput,
    source: GroundTruthLabelsSource,
    behavior: str,
    keys: pd.DataFrame,
    *,
    reverse: bool = False,
) -> npt.NDArray[np.int64]:
    """The projected label of the row of each key, or of its reverse."""
    ids = keys[["second", "first"] if reverse else ["first", "second"]]
    matrix = multi_label_rows(
        path, keys["frame"].to_numpy(dtype=np.int64), ids.to_numpy(dtype=np.int64)
    )
    return _behavior_column(path, matrix, source, behavior)


def _undirected_behavior_keys(
    path: LabelInput, source: GroundTruthLabelsSource, behavior: str, keys: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The labeled keys of undirected pairs, and the pairs whose directions differ.

    A pair takes the label of its direction that is labeled, and is dropped as
    conflicting when both directions are labeled and differ. A key with a second
    id of ``-1`` keeps its own label.

    Returns:
        The labeled keys and the conflicting pairs, each with ``frame``,
        ``first``, ``second`` and ``label``.
    """
    named = (keys["first"] >= 0) & (keys["second"] >= 0)
    pairs: pd.DataFrame = keys.loc[named]
    wildcard: pd.DataFrame = keys.loc[~named]
    forward = _key_labels(path, source, behavior, pairs)
    backward = _key_labels(path, source, behavior, pairs, reverse=True)
    label, disagree = _pair_label(forward, backward)
    labeled = pairs.assign(label=label)
    names = ["frame", "first", "second", "label"]
    agreed: pd.DataFrame = labeled.loc[~disagree, names]
    conflicting: pd.DataFrame = labeled.loc[disagree, names]
    own = wildcard.assign(label=_key_labels(path, source, behavior, wildcard))
    return pd.concat([agreed, own]), conflicting


def _unpredicted_behavior_rows(
    path: LabelInput,
    labels: LabelsSource,
    layout: RowLayout,
    df: pd.DataFrame | None,
) -> UnpredictedRows:
    """:func:`unpredicted_label_rows` for a ``multi_label_v1`` file."""
    source, behavior = _projection(path, labels, "unpredicted_label_rows")
    file = multi_label_file(path)
    if isinstance(path, RevisionLabels):
        df = _rows_of_an_individual(df)
    keys = _behavior_keys(file, _members_of(path, file, source, behavior), layout)
    conflicting: pd.DataFrame
    if layout.shape == "pair" and layout.undirected:
        keys, conflicting = _undirected_behavior_keys(path, source, behavior, keys)
    else:
        conflicting = keys.iloc[0:0]
        keys = keys.assign(label=_key_labels(path, source, behavior, keys))
    labeled: pd.DataFrame = keys.loc[keys["label"] != UNLABELED].sort_values(
        ["frame", "first", "second"]
    )
    left = labeled.loc[~_covered_keys(labeled, layout, df, matching_events)]
    return UnpredictedRows(
        frames=left["frame"].to_numpy(dtype=np.int64),
        labels=left["label"].to_numpy(dtype=np.int64),
        n_conflicting=int(
            (~_covered_keys(conflicting, layout, df, matching_events)).sum()
        ),
    )


def _rows_of_an_individual(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """*df* without the rows whose first id is ``-1``, which a revision reads as
    unlabeled and so no key of it can lean on.

    Rows that carry no ids stay.
    """
    if df is None:
        return None
    ids = row_individual_pairs(df)
    return df if ids is None else df.loc[ids[:, 0] >= 0]


def _in_direction(first: pd.Series, second: pd.Series, direction: int) -> pd.Series:
    """Whether each pair of ids is a row of *direction*: ``0`` when the first id is
    the lower one, ``1`` when it is the higher."""
    return (first < second) == (direction == 0)


def _pair_label(
    forward: npt.NDArray[np.int64], backward: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """The label of an undirected pair from its two directions' labels.

    A direction left :data:`~mosaic.core.helpers.UNLABELED` is ignored and the
    labeled one wins. A pair whose two directions are labeled and differ
    conflicts.

    Returns:
        Each pair's label, and whether its directions conflict.
    """
    disagree = (forward != UNLABELED) & (backward != UNLABELED) & (forward != backward)
    return np.where(forward != UNLABELED, forward, backward), disagree


def _ordered_ids(first: pd.Series, second: pd.Series) -> tuple[pd.Series, pd.Series]:
    """*first* and *second* with each pair of two ids put lowest first."""
    both = (first >= 0) & (second >= 0)
    return (
        first.where(~both, np.minimum(first, second)),
        second.where(~both, np.maximum(first, second)),
    )


def _with_controls(
    labels: LabelsSource, values: npt.ArrayLike
) -> npt.NDArray[np.int64]:
    """*values* after the ``mask`` and ``remap`` of *labels*, when it has them."""
    if isinstance(labels, GroundTruthLabelsSource):
        return labels.relabel(values)
    return np.asarray(values, dtype=np.int64)


def _directed_keys(
    path: LabelInput,
    events: LabelEvents,
    keys: pd.DataFrame,
    labels: LabelsSource,
    layout: RowLayout,
) -> pd.DataFrame:
    """The rows of the pairs, or of the individuals, that *events* label.

    The rows considered are those of the individuals the events name: both
    directions of each named pair, or each named individual. A row counts when an
    event labels it, by the wildcard rule, and takes the label :func:`labels_for_rows`
    gives it: the last matching event, so a later event of an individual or of the
    scene overrides an earlier event of the pair, then ``mask`` and ``remap``. A row
    left :data:`~mosaic.core.helpers.UNLABELED` is dropped, and a ``direction`` keeps
    the pairs whose first id is the lower one for ``0`` and the higher one for ``1``.
    A frame a file leaves to its background class holds no row. The keys of an
    individual or scene event that label none of these rows are counted once, as no
    row of theirs is known.

    Args:
        path: The label file of *events*.
        events: The file's events.
        keys: The rows of the events, one per distinct key.
        labels: The labels source, whose controls apply.
        layout: The rows of the prediction table, ``pair`` or ``individual``.

    Returns:
        The rows, with ``frame``, ``first``, ``second`` and ``label``.
    """
    ids = events.individual_ids
    pair = layout.shape == "pair"
    named = (ids[:, 0] >= 0) & (ids[:, 1] >= 0)
    match = events_matcher(path)
    if pair:
        candidates = pd.DataFrame(
            {
                "frame": np.tile(events.frames[named], 2),
                "first": np.concatenate([ids[named, 0], ids[named, 1]]),
                "second": np.concatenate([ids[named, 1], ids[named, 0]]),
            }
        )
    else:
        individual = (ids[:, 0] >= 0) & (ids[:, 1] < 0)
        candidates = pd.DataFrame(
            {
                "frame": np.concatenate(
                    [
                        events.frames[named],
                        events.frames[named],
                        events.frames[individual],
                    ]
                ),
                "first": np.concatenate(
                    [ids[named, 0], ids[named, 1], ids[individual, 0]]
                ),
                "second": -1,
            }
        )
    candidates = (
        candidates.drop_duplicates()
        .sort_values(["frame", "first", "second"])
        .reset_index(drop=True)
    )
    frames = candidates["frame"].to_numpy(dtype=np.int64)
    row_ids = candidates[["first", "second"]].to_numpy(dtype=np.int64)
    positions, _ = match(frames, row_ids, events.frames, ids)
    free = _unlabeled_by(keys, frames, row_ids, match, individual=not pair)
    rows = candidates.loc[positions >= 0]
    rows = rows.assign(
        label=_row_labels(
            path,
            events,
            labels,
            rows["frame"].to_numpy(dtype=np.int64),
            rows["first"].to_numpy(dtype=np.int64),
            rows["second"].to_numpy(dtype=np.int64),
        )
    )
    if pair and layout.direction is not None:
        rows = rows.loc[_in_direction(rows["first"], rows["second"], layout.direction)]
    names = ["frame", "first", "second", "label"]
    return pd.concat([rows.loc[rows["label"] != UNLABELED, names], free[names]])


def _unlabeled_by(
    keys: pd.DataFrame,
    row_frames: npt.NDArray[np.int64],
    row_ids: npt.NDArray[np.int64],
    match: EventMatcher,
    *,
    individual: bool,
) -> pd.DataFrame:
    """The keys of an individual or scene event that none of the given rows matches.

    A key a named row matches labels that row, which is then its own row, and
    counts there. The rest are the rows such an event labels that no event names,
    counted once.
    """
    wildcard_mask = keys["first"] < 0
    if not individual:
        wildcard_mask = wildcard_mask | (keys["second"] < 0)
    wildcard: pd.DataFrame = keys.loc[wildcard_mask]
    _, matched = match(
        wildcard["frame"].to_numpy(dtype=np.int64),
        wildcard[["first", "second"]].to_numpy(dtype=np.int64),
        row_frames,
        row_ids,
    )
    names = ["frame", "first", "second", "label"]
    unmatched: pd.DataFrame = wildcard.loc[matched == 0, names]
    return unmatched


def _undirected_keys(
    path: LabelInput, events: LabelEvents, keys: pd.DataFrame, labels: LabelsSource
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of the undirected pairs *events* name, and the conflicting pairs.

    A pair is one row, which ``mean_probabilities`` labels from its two
    directions and drops when they differ. Each direction takes the label that
    :func:`labels_for_rows` gives its row: the last event matching it by the
    wildcard rule, else the file's background class, then ``mask`` and ``remap``.
    A direction left :data:`~mosaic.core.helpers.UNLABELED` is ignored, so a pair
    conflicts only when both are labeled and differ. A pair with neither labeled is
    no row. The keys of an individual or scene event stay rows only when no pair
    row they label exists.

    Args:
        path: The label file of *events*.
        events: The file's events.
        keys: The rows of the events, one per distinct key.
        labels: The labels source, whose controls apply.

    Returns:
        The rows and the conflicting pairs, each with ``frame``, ``first``,
        ``second`` (``first`` the lower id) and ``label``.
    """
    ids = events.individual_ids
    named = (ids[:, 0] >= 0) & (ids[:, 1] >= 0)
    pairs = (
        pd.DataFrame(
            {
                "frame": events.frames[named],
                "first": np.minimum(ids[named, 0], ids[named, 1]),
                "second": np.maximum(ids[named, 0], ids[named, 1]),
            }
        )
        .drop_duplicates()
        .sort_values(["frame", "first", "second"])
        .reset_index(drop=True)
    )
    frames = pairs["frame"].to_numpy(dtype=np.int64)
    low = pairs["first"].to_numpy(dtype=np.int64)
    high = pairs["second"].to_numpy(dtype=np.int64)
    forward = _row_labels(path, events, labels, frames, low, high)
    backward = _row_labels(path, events, labels, frames, high, low)
    pairs["label"], disagree = _pair_label(forward, backward)
    is_row = (forward != UNLABELED) | (backward != UNLABELED)
    both_directions = np.column_stack(
        [np.concatenate([low, high]), np.concatenate([high, low])]
    )
    free = _unlabeled_by(
        keys,
        np.concatenate([frames, frames]),
        both_directions,
        events_matcher(path),
        individual=False,
    )
    names = ["frame", "first", "second", "label"]
    pair_rows: pd.DataFrame = pairs.loc[is_row & ~disagree, names]
    return pd.concat([pair_rows, free[names]]), pairs.loc[disagree, names]


def _row_labels(
    path: LabelInput,
    events: LabelEvents,
    labels: LabelsSource,
    frames: npt.NDArray[np.int64],
    first: npt.NDArray[np.int64],
    second: npt.NDArray[np.int64],
) -> npt.NDArray[np.int64]:
    """The label :func:`labels_for_rows` gives the row of each id pair at *frames*."""
    positions, _ = events_matcher(path)(
        frames, np.column_stack([first, second]), events.frames, events.individual_ids
    )
    matched = positions >= 0
    raw = np.empty(len(frames), dtype=np.int64)
    raw[matched] = events.labels[positions[matched]]
    if not matched.all():
        raw[~matched] = label_file_background(path)
    return _with_controls(labels, raw)


def _covered_keys(
    keys: pd.DataFrame,
    layout: RowLayout,
    df: pd.DataFrame | None,
    match: EventMatcher,
) -> npt.NDArray[np.bool_]:
    """Whether a row of *df* matches each of *keys*.

    A key of an individual or of the scene, in a ``pair`` layout, asks whether the
    table holds a row of that individual at that frame, as the first or the second
    id and whatever its perspective, because the rows of the perspective or of the
    low-first order never hold every individual first. A row of one track (a
    second id of ``-1``, a self row) covers only a key whose second id is ``-1``
    and whose first id is its own, matched forward, and covers no key of a pair.
    Under the direction :data:`_SELF_DIRECTION` only the rows of that perspective
    cover. *match* is the rule that matches a key to a row, the wildcard rule of a
    file or the own-level rule of a revision.
    """
    frames = keys["frame"].to_numpy(dtype=np.int64)
    if df is None or df.empty:
        return np.zeros(len(keys), dtype=np.bool_)
    rows = df
    if layout.direction is not None and "perspective" in rows.columns:
        rows = rows.loc[rows["perspective"] == layout.direction]
    row_frames = _row_frames(rows).astype(np.int64)
    ids = None if layout.shape == "frame" else row_individual_pairs(rows)
    if ids is None:
        return np.isin(frames, row_frames)
    if layout.undirected:
        first, second = _ordered_ids(pd.Series(ids[:, 0]), pd.Series(ids[:, 1]))
        ids = np.column_stack([first, second])
    key_ids = keys[["first", "second"]].to_numpy(dtype=np.int64)
    if layout.shape != "pair":
        _, matches = match(frames, key_ids, row_frames, ids)
        return matches > 0
    own_track = ids[:, 1] < 0
    _, matches = match(frames, key_ids, row_frames[~own_track], ids[~own_track])
    covered = matches > 0
    holder = rows if layout.direction == _SELF_DIRECTION else df
    every = row_individual_pairs(holder)
    if every is not None:
        every_frames = _row_frames(holder).astype(np.int64)
        single = every[:, 1] < 0
        pairs = every[~single]
        pair_frames = every_frames[~single]
        _, forward = match(frames, key_ids, pair_frames, pairs)
        _, backward = match(frames, key_ids, pair_frames, pairs[:, ::-1])
        _, own = match(frames, key_ids, every_frames[single], every[single])
        wildcard = (key_ids < 0).any(axis=1)
        covered = np.where(
            wildcard,
            (forward > 0) | (backward > 0) | ((own > 0) & (key_ids[:, 1] < 0)),
            covered,
        )
    return covered


def _row_frames(df: pd.DataFrame) -> np.ndarray:
    """The ``frame`` column of *df*, which aligns its rows to a label file."""
    if COLUMNS.frame_col not in df.columns:
        raise ValueError(
            f"labels align to rows by their {COLUMNS.frame_col!r} column, which "
            f"these rows lack"
        )
    return df[COLUMNS.frame_col].to_numpy()


def resolve_sequence_identity(
    entry_key: str,
    entry_map: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    """Map an entry key to (group, sequence).

    Looks up in entry_map, falls back to ("", entry_key).
    """
    if entry_key in entry_map:
        return entry_map[entry_key]
    return "", entry_key


def get_feature_run_root(
    ds: Dataset,
    feature_name: str,
    run_id: str | None = None,
) -> tuple[str, Path]:
    """
    Resolve (run_id, run_root_path) for a feature.

    If run_id is None, picks the latest finished run. A run that a linked dataset
    holds resolves to that dataset's run root.
    """
    if run_id is None:
        run_id, run_root = latest_feature_run_root(ds, feature_name)
    else:
        from .inventory.params import linked_run_root

        run_root = linked_run_root(ds, feature_name, run_id)
    return str(run_id), run_root


def load_joblib_artifact(ds: Dataset, artifact: ArtifactSpec) -> object:
    """
    Load a joblib artifact from a feature run root.

    Args:
        ds: Dataset instance
        artifact: Typed artifact specification with feature, run_id, pattern, and load
            spec.

    Returns:
        The loaded object, or obj[key] if load spec has a key
    """
    if not isinstance(artifact.load, JoblibLoadSpec):
        raise ValueError(
            f"load_joblib_artifact requires JoblibLoadSpec, "
            f"got {type(artifact.load).__name__}"
        )
    run_id = artifact.run_id
    if run_id is None:
        run_id, _ = latest_feature_run_root(ds, artifact.feature)
    for root in feature_run_roots(ds, artifact.feature, run_id):
        resolved = resolve_artifact_file(
            "artifact", artifact.feature, root, artifact.pattern
        )
        if resolved is not None:
            break
    else:
        raise FileNotFoundError(
            f"No files matching '{artifact.pattern}' in the run roots of "
            f"{artifact.feature!r} run {run_id!r}"
        )
    return artifact.from_path(resolved)
