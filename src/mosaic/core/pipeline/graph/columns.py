"""The columns of each step of a recipe, propagated from declarations.

A step's output columns follow from its declared ``provides``, its params and its
merged input. Its merged input follows from its inputs' outputs by the decision of
the merge (:func:`~mosaic.core.pipeline.loading.merge_step`). A topological
walk of the recipe therefore states, for every step and with no dataset, the
columns its input is guaranteed to contain and the columns it may contain.

**Two sets per step, because a recipe cannot decide every column.** A column is
*guaranteed* when the recipe decides every condition on it: a params field set, an
upstream column itself guaranteed. It is *possible* when a condition is left to an
upstream column that is only possible, or to the data. The output of a step
without a ``provides`` declaration is *unbounded*: it may contain any column. A
requirement reading it is a caution and not a problem, and an undeclared feature
does not cause a refusal.

The registered track schemas describe the tracks (:func:`tracks_provides`), and
this module does not restate them. A converter also writes columns that its
schema does not name, such as SLEAP's ``poseP0`` and TRex's ``X#head``, and a
step's params may name one. The tracks therefore may contain any column that no
declaration names literally (:func:`tracks_columns`), and a requirement on one is
a caution. A plan reads the tables that a step reads, and states their columns
(:func:`measured_columns`).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, Literal

from mosaic.core.schema import (
    STANDARD_COLUMNS,
    get_track_schema,
    keypoint_families,
    registered_track_schemas,
)

from ..column_contract import (
    Column,
    ColumnRef,
    Conditional,
    NamedColumns,
    PAIR_COUNTING_AGGS,
    PairRead,
    PairRule,
    ParamIs,
    ParamValues,
    Prefix,
    Provides,
    Requirement,
    condition_holds,
    declared_names,
    needs_of,
    resolve_names,
)
from ..loading import CROSS_JOIN_FEATURES, MergeNaming, merge_naming, merge_step
from ..storage_names import feature_slug_of
from ..types import Feature, Result
from ..types.data_config import (
    BOOKKEEPING_COLS,
    META_COLS,
    NON_PAYLOAD_COLS,
    SUMMARY_KEYS,
)
from .compatibility import (
    TRACKS_DECLARATION,
    Declaration,
    DeclarationCatalog,
    can_connect,
)
from .model import TRACKS_INPUT
from .wire import (
    ColumnNames,
    ColumnProvider,
    ConditionalColumns,
    NeedStatus,
    ProvidedColumns,
)

__all__ = [
    "ColumnSet",
    "LackingColumn",
    "UNKNOWN_COLUMNS",
    "column_holders",
    "converter_tracks_columns",
    "copied_columns",
    "declared_vocabulary",
    "lacking_columns",
    "may_share_summary_key",
    "measured_columns",
    "merged_input",
    "names_wire",
    "need_status",
    "output_columns",
    "pair_rule_read",
    "provided_wire",
    "provider_phrase",
    "providers_of",
    "requires_wire",
    "tracks_columns",
    "tracks_provides",
    "widening_position",
]

_NO_NAMES: Final[frozenset[str]] = frozenset()

_FAMILY_SEPARATOR: Final = "__"
"""What joins a payload family's column to the rest of a member's name."""

_PERSPECTIVE: Final = "perspective"
"""The column that tells the two rows of a pair apart."""


@dataclass(frozen=True, slots=True)
class ColumnSet:
    """The columns of one step's output, or of one step's merged input.

    Attributes:
        guaranteed: Columns it always contains.
        possible: Columns it may contain, the guaranteed ones included.
        guaranteed_prefixes: Column families it always contains a member of.
        possible_prefixes: Column families it may contain members of, the
            guaranteed ones included.
        unbounded: Whether it may also contain undeclared columns, because a
            step behind it declares none.
        unlisted: Whether it may also contain columns outside *vocabulary*, as
            the tracks may.
        vocabulary: The columns that some declaration names literally. Their
            sources are declared, and an unlisted column is any other.
        symmetric: Columns that hold one value on the two perspective rows of
            a pair in a frame, as a declaration behind them states
            (``Provides.symmetric``).
        symmetric_prefixes: Column families whose every member is symmetric.
        mirrored: Whether the rows hold both perspective rows of every pair
            they hold. A fact of the rows, apart from any column's value.
    """

    guaranteed: frozenset[str] = _NO_NAMES
    possible: frozenset[str] = _NO_NAMES
    guaranteed_prefixes: frozenset[str] = _NO_NAMES
    possible_prefixes: frozenset[str] = _NO_NAMES
    unbounded: bool = False
    unlisted: bool = False
    vocabulary: frozenset[str] = _NO_NAMES
    symmetric: frozenset[str] = _NO_NAMES
    symmetric_prefixes: frozenset[str] = _NO_NAMES
    mirrored: bool = False

    def admits(self, column: str) -> bool:
        """Whether this set may contain *column*."""
        if self.unbounded or column in self.possible:
            return True
        if self.unlisted and column not in self.vocabulary:
            return True
        return any(column.startswith(prefix) for prefix in self.possible_prefixes)

    def is_symmetric(self, column: str) -> bool:
        """Whether *column* holds one value on the two perspective rows of a pair."""
        return column in self.symmetric or any(
            column.startswith(prefix) for prefix in self.symmetric_prefixes
        )


UNKNOWN_COLUMNS: Final = ColumnSet(unbounded=True)
"""The output of an undeclared step, or of a step that did not check out."""


@dataclass(frozen=True, slots=True)
class _Symmetry:
    """The symmetric columns and families of a set, and whether its rows are mirrored."""

    columns: frozenset[str] = _NO_NAMES
    prefixes: frozenset[str] = _NO_NAMES
    mirrored: bool = False


def _column_set(
    guaranteed: Iterable[str],
    possible: Iterable[str],
    guaranteed_prefixes: Iterable[str],
    possible_prefixes: Iterable[str],
    *,
    unbounded: bool,
    unlisted: bool,
    vocabulary: Iterable[str],
    symmetry: _Symmetry = _Symmetry(),
) -> ColumnSet:
    """A set whose possible columns and prefixes include its guaranteed ones."""
    sure = frozenset(guaranteed)
    sure_prefixes = frozenset(guaranteed_prefixes)
    return ColumnSet(
        guaranteed=sure,
        possible=sure | frozenset(possible),
        guaranteed_prefixes=sure_prefixes,
        possible_prefixes=sure_prefixes | frozenset(possible_prefixes),
        unbounded=unbounded,
        unlisted=unlisted,
        vocabulary=frozenset(vocabulary),
        symmetric=symmetry.columns,
        symmetric_prefixes=symmetry.prefixes,
        mirrored=symmetry.mirrored,
    )


# --- one requirement against one set ----------------------------------------------


def _meets_a_family(need: NamedColumns, families: Collection[str]) -> bool:
    """Whether a member of one of *families* may meet *need*.

    A member of any family meets a payload requirement, because a family is a
    measurement such as the pose keypoints.
    """
    if need.payload and families:
        return True
    if any(column.startswith(family) for column in need.columns for family in families):
        return True
    return any(
        family.startswith(prefix) or prefix.startswith(family)
        for prefix in need.prefixes
        for family in families
    )


def _may_be_unlisted(need: NamedColumns, available: ColumnSet) -> bool:
    """Whether a column that no declaration names may meet *need* in *available*."""
    if not available.unlisted:
        return False
    if need.prefixes or need.payload:
        return True
    return any(column not in available.vocabulary for column in need.columns)


def need_status(need: NamedColumns, available: ColumnSet) -> NeedStatus:
    """How a merged input described by *available* answers *need*."""
    if (
        need.met_by(available.guaranteed)
        or (need.payload and bool(available.guaranteed_prefixes))
        or any(
            family.startswith(prefix)
            for prefix in need.prefixes
            for family in available.guaranteed_prefixes
        )
    ):
        return "guaranteed"
    if need.met_by(available.possible) or _meets_a_family(
        need, available.possible_prefixes
    ):
        return "possible"
    if available.unbounded or need.unknown:
        return "unknown"
    if _may_be_unlisted(need, available):
        return "possible"
    return "absent"


# --- the merge ----------------------------------------------------------------------


def _shared(sets: Iterable[frozenset[str]]) -> frozenset[str]:
    """The names every one of *sets* holds."""
    shared: frozenset[str] | None = None
    for one in sets:
        shared = one if shared is None else shared & one
    return _NO_NAMES if shared is None else shared


def widening_position(inputs: Sequence[ColumnSet]) -> int | None:
    """The first position of a widening consumer's inputs where the merge widens.

    Folds the guaranteed columns of *inputs* as :func:`merged_input` does, with
    the widening gate open, so the answer holds for every merge of the step: a
    position that the columns guarantee widens individual rows onto pair rows.
    A position whose widening depends on columns that the recipe leaves open
    is not reported. A cross-join consumer never widens, so it is not asked.

    Args:
        inputs: The columns of each input in declared order.

    Returns:
        The declared position, ``None`` when no position is guaranteed to widen.
    """
    if not inputs:
        return None
    merged = inputs[0].guaranteed
    for position, incoming in enumerate(inputs[1:], start=1):
        step = merge_step(
            merged,
            incoming.guaranteed,
            position,
            cross_join=False,
            expands_individuals=True,
        )
        if step.kind == "widen":
            return position
        merged = step.naming.columns
    return None


@dataclass(frozen=True, slots=True)
class _Fold:
    """One position of the left-to-right fold of a step's inputs.

    Attributes:
        position: The declared position of the incoming input.
        incoming: The columns of the incoming input.
        naming: What the merge does to the possible names at this position.
        widened: Whether the guaranteed columns make this position widen.
        guaranteed: The guaranteed columns merged so far, this input included.
        possible: The possible columns merged so far, this input included.
    """

    position: int
    incoming: ColumnSet
    naming: MergeNaming
    widened: bool
    guaranteed: frozenset[str]
    possible: frozenset[str]


def _fold_steps(
    inputs: Sequence[ColumnSet], *, cross_join: bool, widen: bool
) -> Iterator[_Fold]:
    """The merge's decision at each later position of *inputs*, in order.

    Applies :func:`~mosaic.core.pipeline.loading.merge_step` to the guaranteed
    sets, and to the possible sets unless the guaranteed ones widen, which the
    possible sets then follow.
    """
    guaranteed = inputs[0].guaranteed
    possible = inputs[0].possible
    for position, incoming in enumerate(inputs[1:], start=1):
        sure = merge_step(
            guaranteed,
            incoming.guaranteed,
            position,
            cross_join=cross_join,
            expands_individuals=widen,
        )
        widened = sure.kind == "widen"
        if widened:
            naming = merge_naming(possible, incoming.possible, position, widen=True)
        else:
            naming = merge_step(
                possible,
                incoming.possible,
                position,
                cross_join=cross_join,
                expands_individuals=False,
            ).naming
        guaranteed = sure.naming.columns
        possible = naming.columns
        yield _Fold(position, incoming, naming, widened, guaranteed, possible)


def column_holders(
    inputs: Sequence[ColumnSet],
    column: str,
    *,
    cross_join: bool = False,
    widen: bool = False,
) -> list[tuple[int, str]]:
    """The inputs that may write *column*, each with the name the merge gives it.

    Folds the possible columns of *inputs* as :func:`merged_input` does. The
    first input that holds *column* keeps its name, and a later input whose
    column the merge numbers carries the numbered name, ``<column>__<position>``.
    An input whose column is a key of the join, or is dropped as identity, is
    not a holder, and neither is one that a widening position turns into
    ``__id1`` and ``__id2`` columns. Only a column that an input names literally
    is held: an unbounded input or a family prefix holds none.

    Args:
        inputs: The columns of each input in declared order.
        column: The column a step names.
        cross_join: Whether the consumer joins on the alignment columns alone.
        widen: Whether the consumer widens individual inputs onto pair rows.

    Returns:
        ``(position, name)`` for each holder in declared order, the name being
        *column* for the first.
    """
    if not inputs:
        return []
    holders = [(0, column)] if column in inputs[0].possible else []
    for fold in _fold_steps(inputs, cross_join=cross_join, widen=widen):
        if fold.widened or column not in fold.incoming.possible:
            continue
        numbered = fold.naming.renamed.get(column)
        if numbered is not None:
            holders.append((fold.position, numbered))
        elif not holders:
            holders.append((fold.position, column))
    return holders


def merged_input(
    inputs: Sequence[ColumnSet],
    *,
    stack: bool = False,
    widen: bool = False,
    cross_join: bool = False,
) -> ColumnSet:
    """The columns of a step's merged input, from the columns of each input.

    With *stack*, for a step that reads its inputs as one stack of disjoint
    entries, no column is renamed: a column is guaranteed when every input
    guarantees it, and possible when any input may contain it.

    Applies the decision of the merge
    (:func:`~mosaic.core.pipeline.loading.merge_step`) once to the guaranteed sets
    and once to the possible ones. A column of the first input keeps its name. A
    colliding payload column of a later input is numbered
    ``<column>__<position>``, and a colliding identity or bookkeeping column is
    dropped. A summary key that both sides have is a key of the join and is neither
    dropped nor numbered, as the merge joins it. Over the guaranteed sets the rule
    gives the columns of every merge. Over the possible sets it gives the columns
    that some merge may contain. A summary key that only one side holds keeps its
    name, and one that both hold is joined, so no merge outside a *cross_join*
    consumer writes a numbered summary key.

    A *cross_join* consumer joins on the alignment columns alone, so it numbers a
    collided summary key.

    With *widen*, for a step that expands individuals, an individual-level
    input after a pair-level input 0 is named as the widening merge names it,
    each payload column as ``<column>__id1`` and ``<column>__id2``. The levels
    are read from the guaranteed sets, and the possible sets follow them.

    A symmetric column keeps its symmetry under the name the merge gives it. A
    widened column is not symmetric, because its two names hold two
    individuals' values. Under *stack*, a column is symmetric when every input
    declares it so. The undeclared merge is an inner join, so the rows are
    mirrored only when every pair-level input's are: an input missing a mirror
    row drops that row's partner from the join. A declared merge keeps input
    0's rows, so the same rule can only under-claim there. A widened
    individual-level input drops a pair's two rows together, since both need
    the same two individuals. A stack is mirrored when every input is.
    """
    if not inputs:
        return ColumnSet()
    if stack and len(inputs) > 1:
        return _column_set(
            _shared(one.guaranteed for one in inputs),
            (name for one in inputs for name in one.possible),
            _shared(one.guaranteed_prefixes for one in inputs),
            (prefix for one in inputs for prefix in one.possible_prefixes),
            unbounded=any(one.unbounded for one in inputs),
            unlisted=any(one.unlisted for one in inputs),
            vocabulary=(name for one in inputs for name in one.vocabulary),
            symmetry=_Symmetry(
                columns=_shared(one.symmetric for one in inputs),
                prefixes=_shared(one.symmetric_prefixes for one in inputs),
                mirrored=all(one.mirrored for one in inputs),
            ),
        )
    first = inputs[0]
    guaranteed = first.guaranteed
    possible = first.possible
    symmetric = set(first.symmetric)
    symmetric_prefixes = set(first.symmetric_prefixes)
    for fold in _fold_steps(inputs, cross_join=cross_join, widen=widen):
        guaranteed = fold.guaranteed
        possible = fold.possible
        if fold.widened:
            continue
        symmetric_prefixes.update(fold.incoming.symmetric_prefixes)
        for column in fold.incoming.symmetric:
            if column in fold.naming.dropped:
                continue
            symmetric.add(fold.naming.renamed.get(column, column))
    pair_inputs = [one for one in inputs if one.admits(_PERSPECTIVE)]
    input_prefixes = (prefix for one in inputs for prefix in one.possible_prefixes)
    return _column_set(
        guaranteed,
        possible,
        (prefix for one in inputs for prefix in one.guaranteed_prefixes),
        (prefix for one in inputs for prefix in one.possible_prefixes),
        unbounded=any(one.unbounded for one in inputs),
        unlisted=any(one.unlisted for one in inputs),
        vocabulary=(name for one in inputs for name in one.vocabulary),
        symmetry=_Symmetry(
            columns=frozenset(symmetric),
            prefixes=_unshadowed(
                symmetric_prefixes, possible, input_prefixes, symmetric
            ),
            mirrored=bool(pair_inputs) and all(one.mirrored for one in pair_inputs),
        ),
    )


# --- a step's output ----------------------------------------------------------------

type _Outcome = Literal["met", "unmet", "undecided"]
"""Whether a condition is met, as far as the recipe decides it."""


def _combined(outcomes: Iterable[_Outcome]) -> _Outcome:
    """The outcome of several conditions that must all be met."""
    seen = set(outcomes)
    if "unmet" in seen:
        return "unmet"
    if "undecided" in seen:
        return "undecided"
    return "met"


def _presence(need: NamedColumns, merged: ColumnSet) -> _Outcome:
    """Whether the merged input contains *need*, as far as the recipe decides."""
    status = need_status(need, merged)
    if status == "guaranteed":
        return "met"
    if status == "absent":
        return "unmet"
    return "undecided"


def _param_outcome(
    field_name: str, values: ParamValues, equals: str | int | float | None = None
) -> _Outcome:
    """Whether the params field *field_name* is set, or holds *equals* when given.

    ``met`` when no field is named, ``undecided`` when the step's values lack it.
    """
    if not field_name:
        return "met"
    holds = condition_holds(ParamIs(field_name, equals=equals), values)
    if holds is None:
        return "undecided"
    return "met" if holds else "unmet"


def _presence_outcomes(
    ref: ColumnRef | None, count: int, values: ParamValues, merged: ColumnSet
) -> tuple[list[_Outcome], _Outcome]:
    """The presence condition, per output column and for the entry as a whole.

    Pairs by position when the condition names as many columns as the entry
    does, and otherwise requires every column it names of every output column.
    """
    if ref is None:
        return ["met"] * count, "met"
    named = resolve_names(ref, values)
    if named.unknown:
        return ["undecided"] * count, "undecided"
    each: list[_Outcome] = [
        _presence(NamedColumns(columns=(column,)), merged) for column in named.columns
    ]
    each.extend(
        _presence(NamedColumns(prefixes=(prefix,)), merged) for prefix in named.prefixes
    )
    whole = _combined(each) if each else "unmet"
    if count > 1 and len(named.columns) == count and not named.prefixes:
        return each, whole
    return [whole] * count, whole


def copied_columns(provides: Provides, values: ParamValues) -> tuple[str, ...]:
    """The columns that *provides* copies from the merged input when it has them.

    These are the entries that :func:`~mosaic.core.pipeline.column_contract.kept`
    declares: a conditional entry that is present exactly when its input has the
    column.
    """
    return tuple(
        column
        for conditional in provides.conditional
        if conditional.when_present == conditional.column
        for column in resolve_names(conditional.column, values).columns
    )


def _conditional_outcomes(
    conditional: Conditional, count: int, values: ParamValues, merged: ColumnSet
) -> tuple[list[_Outcome], _Outcome]:
    """Whether a conditional entry's columns appear, per column and as a whole."""
    if not conditional.when_param and conditional.when_present is None:
        return ["undecided"] * count, "undecided"
    param = _param_outcome(conditional.when_param, values, conditional.when_equals)
    each, whole = _presence_outcomes(conditional.when_present, count, values, merged)
    return [_combined((param, one)) for one in each], _combined((param, whole))


@dataclass(frozen=True, slots=True)
class LackingColumn:
    """An output column that a step will not write for lack of an input column.

    Attributes:
        column: The output column.
        needs: The input columns and families it follows from.
        certain: Whether the input lacks them. Otherwise it may lack them.
    """

    column: str
    needs: NamedColumns
    certain: bool


def lacking_columns(
    provides: Provides, merged: ColumnSet, values: ParamValues
) -> Iterator[LackingColumn]:
    """The named columns of *provides* whose input column *merged* does not guarantee.

    Read from each conditional entry with a ``when_present`` whose params
    condition is met, and so whose columns the step is set to write. Left out
    are the columns a step only copies from its input, the identity and
    bookkeeping columns, and the families, which follow the dimensions of the
    input's measurements.

    Args:
        provides: The step's declared output.
        merged: The columns of the step's merged input.
        values: The step's params, every field the declaration reads included.
    """
    for conditional in provides.conditional:
        ref = conditional.when_present
        if ref is None or ref == conditional.column:
            continue
        if (
            _param_outcome(conditional.when_param, values, conditional.when_equals)
            != "met"
        ):
            continue
        columns = resolve_names(conditional.column, values).columns
        needs = resolve_names(ref, values)
        if not needs.columns and not needs.prefixes:
            continue
        each, _ = _presence_outcomes(ref, len(columns), values, merged)
        # Paired by position, as :func:`_presence_outcomes` pairs them.
        paired = len(columns) > 1 and len(needs.columns) == len(columns)
        for position, (column, outcome) in enumerate(zip(columns, each, strict=True)):
            if outcome == "met" or column in NON_PAYLOAD_COLS:
                continue
            yield LackingColumn(
                column=column,
                needs=NamedColumns(columns=(needs.columns[position],))
                if paired and not needs.prefixes
                else needs,
                certain=outcome == "unmet",
            )


def output_columns(
    provides: Provides | None,
    merged: ColumnSet,
    values: ParamValues,
    views: Mapping[str, ColumnSet] | None = None,
) -> ColumnSet:
    """The columns of a step's output, from its declaration, params and input.

    A family named after an input payload column is a prefix of the output:
    guaranteed when the input guarantees the column, possible when it may
    contain it. A family meets a payload requirement and makes a named column
    possible. It does not guarantee a named column.

    The families that a reference names as possible
    (:attr:`~mosaic.core.pipeline.column_contract.NamedColumns.possible_prefixes`)
    are possible families of the output: those of ``adds`` always, and those of
    a conditional reference unless its condition is unmet. None is guaranteed.

    A passthrough output keeps the input's symmetric columns, less those it
    writes again, and a family named after a symmetric input column is a
    symmetric family: ``temporal-stack`` groups pair rows by pair and
    perspective, and ``global-scaler``, ``scale-to-cm`` and ``scale-to-bl``
    scale a column by one value per run or entry. ``scale-to-cm`` and
    ``scale-to-bl`` in derive mode, the default, write ``<column><suffix>``,
    which is no member of the column's family, so a sum over it reads every row.
    ``provides.symmetric`` adds its own. The rows are the input's, mirrored or
    not, for a passthrough or a family writer, which keep every row, and
    otherwise mirrored as ``provides`` declares.

    An output that declares ``view_columns`` also holds the columns of the
    views (:func:`_with_view_columns`).

    Args:
        provides: The step's declared output, ``None`` when undeclared.
        merged: The columns of the step's merged input.
        values: The step's params, every field the declaration reads included.
        views: The columns of each camera's view, keyed by camera. ``None``
            where the cameras are not known. Read for ``view_columns`` alone.
    """
    if provides is None:
        return UNKNOWN_COLUMNS
    if provides.view_columns:
        own = output_columns(replace(provides, view_columns=False), merged, values)
        return _with_view_columns(own, views)
    start = merged if provides.passthrough else ColumnSet()
    guaranteed = set(start.guaranteed)
    possible = set(start.possible)
    sure_prefixes = set(start.guaranteed_prefixes)
    maybe_prefixes = set(start.possible_prefixes)
    unbounded = start.unbounded
    # The input that the output's columns are named after, by passthrough or by
    # family. Its unlisted columns name output columns outside the vocabulary.
    named_after = merged if provides.payload_families else start
    if provides.payload_families:
        sure_prefixes.update(_payload_names(merged.guaranteed))
        sure_prefixes.update(merged.guaranteed_prefixes)
        maybe_prefixes.update(_payload_names(merged.possible))
        maybe_prefixes.update(merged.possible_prefixes)
        unbounded = unbounded or merged.unbounded
    written: list[NamedColumns] = []
    for ref in provides.adds:
        named = resolve_names(ref, values)
        written.append(named)
        unbounded = unbounded or named.unknown
        guaranteed.update(named.columns)
        sure_prefixes.update(named.prefixes)
        maybe_prefixes.update(named.possible_prefixes)
    for conditional in provides.conditional:
        named = resolve_names(conditional.column, values)
        written.append(named)
        unbounded = unbounded or named.unknown
        each, whole = _conditional_outcomes(
            conditional, len(named.columns), values, merged
        )
        for column, outcome in zip(named.columns, each, strict=True):
            if outcome == "met":
                guaranteed.add(column)
            elif outcome == "undecided":
                possible.add(column)
        if whole == "met":
            sure_prefixes.update(named.prefixes)
        elif whole == "undecided":
            maybe_prefixes.update(named.prefixes)
        if whole != "unmet":
            maybe_prefixes.update(named.possible_prefixes)
    return _column_set(
        guaranteed,
        possible,
        sure_prefixes,
        maybe_prefixes,
        unbounded=unbounded,
        unlisted=named_after.unlisted,
        vocabulary=named_after.vocabulary,
        symmetry=_output_symmetry(provides, merged, values, start, written),
    )


def _with_view_columns(
    own: ColumnSet, views: Mapping[str, ColumnSet] | None
) -> ColumnSet:
    """*own*, the declared columns of a step, with the columns of its *views*.

    An identity column (``META_COLS``) keeps its name, and is guaranteed when
    every view guarantees it. Each other column of a view, bookkeeping and
    ``camera`` left out, is named ``<column>__<camera>``, and a family keeps its
    prefix. A symmetric column is symmetric under its new name, and the rows are
    mirrored when those of every view are. Without known cameras the set is
    unbounded.
    """
    if not views:
        return replace(own, unbounded=True)
    left_out = BOOKKEEPING_COLS | {"camera"}
    identity = META_COLS.intersection(*(view.guaranteed for view in views.values()))
    guaranteed = set(own.guaranteed | identity)
    possible = set(own.possible | identity)
    sure_prefixes = set(own.guaranteed_prefixes)
    maybe_prefixes = set(own.possible_prefixes)
    vocabulary = set(own.vocabulary)
    symmetric = set(own.symmetric)
    for camera, view in views.items():
        names = {
            column: f"{column}{_FAMILY_SEPARATOR}{camera}"
            for column in view.possible - left_out - META_COLS
        }
        guaranteed.update(names[column] for column in view.guaranteed & names.keys())
        possible.update(names.values())
        possible.update(view.possible & META_COLS)
        sure_prefixes.update(view.guaranteed_prefixes)
        maybe_prefixes.update(view.possible_prefixes)
        # A name that a view's sources declare is not an unlisted column, under
        # its own name or the camera's.
        vocabulary.update(view.vocabulary)
        vocabulary.update(
            f"{column}{_FAMILY_SEPARATOR}{camera}" for column in view.vocabulary
        )
        symmetric.update(
            name for column, name in names.items() if view.is_symmetric(column)
        )
    return _column_set(
        guaranteed,
        possible,
        sure_prefixes,
        maybe_prefixes,
        unbounded=own.unbounded or any(view.unbounded for view in views.values()),
        unlisted=own.unlisted or any(view.unlisted for view in views.values()),
        vocabulary=vocabulary,
        symmetry=_Symmetry(
            columns=frozenset(symmetric),
            prefixes=own.symmetric_prefixes
            | _view_families(views.values(), possible, symmetric),
            mirrored=own.mirrored or all(view.mirrored for view in views.values()),
        ),
    )


def _view_families(
    views: Collection[ColumnSet],
    possible: Collection[str],
    symmetric: Collection[str],
) -> frozenset[str]:
    """The families of *views* that stay symmetric in the output of all of them.

    A family keeps its prefix, so the views share it. It is left out when a view
    may hold a family of that prefix that is not symmetric, or a column or
    family under it that is not, and when a view is unbounded. *possible* and
    *symmetric* are the output's columns, named by camera.
    """
    if any(view.unbounded for view in views):
        return frozenset()
    asymmetric = {
        prefix
        for view in views
        for prefix in view.possible_prefixes - view.symmetric_prefixes
    }
    shared = {prefix for view in views for prefix in view.symmetric_prefixes}
    return _unshadowed(shared - asymmetric, possible, asymmetric, symmetric)


def _output_symmetry(
    provides: Provides,
    merged: ColumnSet,
    values: ParamValues,
    start: ColumnSet,
    written: Sequence[NamedColumns],
) -> _Symmetry:
    """The symmetric columns of a step's output, and whether its rows are mirrored.

    Args:
        provides: The step's declared output.
        merged: The columns of the step's merged input.
        values: The step's params.
        start: What the output copies of *merged*: all of it for a passthrough,
            nothing otherwise.
        written: The columns that ``adds`` and ``conditional`` name.
    """
    rewritten = {column for named in written for column in named.columns}
    rewritten_prefixes = {
        prefix
        for named in written
        for prefix in (*named.prefixes, *named.possible_prefixes)
    }
    columns = {
        column
        for column in start.symmetric
        if column not in rewritten
        and not any(column.startswith(prefix) for prefix in rewritten_prefixes)
    }
    prefixes = {
        prefix
        for prefix in start.symmetric_prefixes
        if not any(
            prefix.startswith(other) or other.startswith(prefix)
            for other in rewritten_prefixes
        )
    }
    if provides.payload_families:
        families = _symmetric_families(merged)
        columns.update(families.columns)
        prefixes.update(families.prefixes)
    for ref in provides.symmetric:
        named = resolve_names(ref, values)
        columns.update(named.columns)
        prefixes.update(named.prefixes)
    keeps_rows = provides.passthrough or provides.payload_families
    return _Symmetry(
        columns=frozenset(columns),
        prefixes=frozenset(prefixes),
        mirrored=provides.is_mirrored or (keeps_rows and merged.mirrored),
    )


def _symmetric_families(merged: ColumnSet) -> _Symmetry:
    """The families named after a symmetric payload column of *merged*.

    A family is its column, the exact name, and the names under
    ``<column>__`` (:data:`_FAMILY_SEPARATOR`), as ``temporal-stack`` writes
    ``speed__pool_mean`` from ``speed``. A longer name that only begins with
    the column's, such as ``distance_from_centroid`` beside ``distance``, is
    no member. A family is left out when a column or family that *merged* may
    contain falls under its prefix and is not symmetric, since its members
    would share the prefix.
    """
    columns = set(merged.symmetric)
    prefixes = set(merged.symmetric_prefixes)
    for column in _payload_names(merged.possible):
        if merged.is_symmetric(column):
            columns.add(column)
            prefixes.add(f"{column}{_FAMILY_SEPARATOR}")
    return _Symmetry(
        columns=frozenset(columns),
        prefixes=_unshadowed(
            prefixes, merged.possible, merged.possible_prefixes, columns
        ),
    )


def _unshadowed(
    prefixes: Iterable[str],
    possible: Iterable[str],
    possible_prefixes: Iterable[str],
    symmetric: Collection[str],
) -> frozenset[str]:
    """The symmetric *prefixes* that no column or family outside them falls under.

    A column under a prefix that is not itself symmetric, such as a widened
    individual measurement, would read as symmetric by the prefix, and the
    prefix is dropped. Dropping one leaves its members reading every row.
    """
    kept = frozenset(prefixes)
    others = [
        name
        for name in (*possible, *possible_prefixes)
        if name not in symmetric and name not in kept
    ]
    return frozenset(
        prefix
        for prefix in kept
        if not any(other.startswith(prefix) for other in others)
    )


def _payload_names(columns: Iterable[str]) -> list[str]:
    """The payload columns among *columns*: those outside ``NON_PAYLOAD_COLS``."""
    return [column for column in columns if column not in NON_PAYLOAD_COLS]


def pair_rule_read(
    merged: ColumnSet,
    columns: Sequence[str],
    aggs: Sequence[str],
    pairs: PairRule,
    filter_expr: str | None,
    *,
    has_subsets: bool = False,
    bin_columns: Sequence[str] = (),
) -> PairRead | None:
    """The rows that an aggregate's sums, counts and durations read of pair rows.

    ``None`` when none of *aggs* is a sum, a count or a duration. A rule written
    as ``once`` or ``each_perspective`` stands. ``auto`` reads ``once`` when no
    *filter_expr* is set and no subsets, *merged* may hold ``perspective``, its
    rows are mirrored, and every one of *columns* and *bin_columns* is symmetric,
    and every row (``each_perspective``) otherwise. One rule serves every column,
    so a single column that is not symmetric makes every sum, count and duration
    read every row. A filter, or a subset's filter, can keep one row of a pair
    (on ``id1`` or ``perspective``, say), and ``once`` would then miss pairs. A
    value bin drops the rows outside its bins, so it filters too, but only by a
    value it can tell apart: a symmetric column has one value on both rows of a
    pair, which a bin keeps or drops together, while any other column, ``id1``
    among them, can keep one row. An undeclared or unbounded input has no
    symmetric column, and its ``auto`` reads every row. The other aggregations
    read every row whatever the rule, and the rule says nothing.

    Args:
        merged: The columns of the aggregate's merged input.
        columns: The columns it aggregates.
        aggs: Its aggregations.
        pairs: Its pair rule as written.
        filter_expr: Its row filter, ``None`` or empty when unset.
        has_subsets: Whether it names subsets, each a row filter.
        bin_columns: The columns it bins by value.
    """
    if not PAIR_COUNTING_AGGS.intersection(aggs):
        return None
    if pairs != "auto":
        return pairs
    if (
        not filter_expr
        and not has_subsets
        and merged.admits(_PERSPECTIVE)
        and merged.mirrored
        and all(merged.is_symmetric(column) for column in (*columns, *bin_columns))
    ):
        return "once"
    return "each_perspective"


def tracks_provides() -> Provides:
    """The dataset's tracks, as the registered track schemas describe them.

    The standard columns are guaranteed. Every schema that a built-in converter
    or tracker declares requires them. The legacy ``trex_v1`` requires neither
    ``X`` nor ``Y``, and a converter answers to it by default. Before ``apply``,
    a feature requiring one refuses an entry whose table lacks it
    (:func:`~mosaic.core.pipeline.column_contract.check_input_columns`). Each
    other column that a registered schema requires, recommends or allows as a
    measured quantity is possible, and so is each optional text column of a
    schema, ``arena`` among them, which the ``assign-arenas`` op writes. So is
    each column family that a schema requires a member of, and each ``pose``
    family of a schema's ``pose_axes``, which a 3D schema carries without
    requiring. The registry is read at each call, and a schema registered later
    is included.
    """
    known: set[str] = set()
    families: set[str] = set()
    for schema in registered_track_schemas().values():
        known.update(
            schema.required, schema.recommended, schema.allows, schema.optional_text
        )
        families.update(schema.required_prefixes)
        families.update(f"pose{axis}" for axis in schema.pose_axes)
    possible = sorted(known - STANDARD_COLUMNS)
    return Provides(
        adds=tuple(Column(name) for name in sorted(STANDARD_COLUMNS)),
        conditional=(
            *(Conditional(Column(name)) for name in possible),
            *(Conditional(Prefix(family)) for family in sorted(families)),
        ),
    )


def _producer_columns(item: str | Result, catalog: DeclarationCatalog) -> ColumnSet:
    """The columns an input's producer may write, from its declaration alone.

    The dataset's tracks as the registered schemas describe them
    (:func:`tracks_columns`, the set that validation reads, so the answer here and
    the plan agree on which summary keys the tracks may hold), a feature as the
    declaration it was registered with, and :data:`UNKNOWN_COLUMNS` for a
    producer the catalog does not know or that declares no output. Each condition
    of a declared output reads as undecided, because the producer's own input is
    not known here, so a column it keeps from its input is possible.
    """
    if isinstance(item, str):
        return tracks_columns(catalog)
    declared = catalog.get(feature_slug_of(item.feature))
    if declared is None or declared.provides is None:
        return UNKNOWN_COLUMNS
    return output_columns(declared.provides, UNKNOWN_COLUMNS, {})


def may_share_summary_key(feature: Feature) -> bool:
    """Whether two inputs of a step may both have a summary key.

    The merge joins a summary key at a position that joins on shared alignment
    columns only where both sides have it, so a step whose inputs cannot both hold
    one joins none, and a run records a blank ``consumed_summary_join`` for every
    entry without reading an input footer. Each input's columns come from its
    producer's declaration: the tracks through :func:`tracks_columns` and a feature
    through the catalog's ``Declaration.provides``, under the definition scope in
    force. A producer that declares no output may provide any column, so the answer
    is yes.

    A step of one input and a consumer in ``CROSS_JOIN_FEATURES``, which merges
    on its alignment columns alone, answer no.

    Args:
        feature: The step, whose ``inputs`` name the producers.
    """
    from .resolve import declaration_catalog

    items = feature.inputs.root
    if len(items) < 2 or feature.name in CROSS_JOIN_FEATURES:
        return False
    catalog = declaration_catalog()
    produced = [_producer_columns(item, catalog) for item in items]
    return any(
        sum(columns.admits(key) for columns in produced) >= 2
        for key in sorted(SUMMARY_KEYS)
    )


def declared_vocabulary(catalog: DeclarationCatalog) -> frozenset[str]:
    """Every column that a declaration in *catalog* names literally."""
    return frozenset(
        name
        for declared in catalog.entries.values()
        for name in declared_names(declared.requires, declared.provides)
    )


def measured_columns(tables: Iterable[Collection[str]]) -> ColumnSet | None:
    """The columns of a step's tracks, from the column names of each table it reads.

    Guaranteed: each column in every table. Possible: each column in some table.
    The set admits only those, because the tables are read. A column that some
    tables contain and others lack stays possible, and the entries whose tables
    lack it fail at run time.

    ``None`` for an empty *tables*, which says nothing about the columns.
    """
    read = [frozenset(table) for table in tables]
    if not read:
        return None
    first, *rest = read
    return _column_set(
        first.intersection(*rest),
        first.union(*rest),
        (),
        (),
        unbounded=False,
        unlisted=False,
        vocabulary=(),
    )


def tracks_columns(catalog: DeclarationCatalog) -> ColumnSet:
    """The columns of the dataset's tracks, as an input of a step.

    The columns of :func:`tracks_provides`, and any column outside the
    vocabulary: the columns that a registered schema or a declaration in
    *catalog* names literally. A column in the vocabulary has its sources
    declared, and the tracks contain one only where a schema names it.
    """
    listed = output_columns(tracks_provides(), ColumnSet(), {})
    return replace(
        listed,
        unlisted=True,
        vocabulary=listed.possible | declared_vocabulary(catalog),
    )


def converter_tracks_columns(
    catalog: DeclarationCatalog, schema_name: str, writes_keypoints: bool
) -> ColumnSet:
    """The columns of the tracks that a converter of *schema_name* is declared to write.

    What :func:`tracks_columns` describes, and in addition the columns that the
    converter's schema requires, as guaranteed. So are the keypoint families
    (:func:`~mosaic.core.schema.keypoint_families`) when the converter declares
    ``writes_keypoints``. The guarantee is the converter's declaration: a
    schema's required columns are enforced at conversion only under
    ``strict_schema``, which is off by default, and a table that lacks one is
    refused when a step reads it. A schema that is not registered adds nothing.
    """
    listed = tracks_columns(catalog)
    schema = get_track_schema(schema_name)
    if schema is None:
        return listed
    names = frozenset(schema.required)
    families = frozenset(schema.required_prefixes)
    if writes_keypoints:
        families |= keypoint_families(schema_name)
    return replace(
        listed,
        guaranteed=listed.guaranteed | names,
        possible=listed.possible | names,
        guaranteed_prefixes=listed.guaranteed_prefixes | families,
        possible_prefixes=listed.possible_prefixes | families,
    )


# --- who provides a column ------------------------------------------------------------


def _supplies(named: NamedColumns, need: NamedColumns) -> bool:
    """Whether columns named by an output entry could meet *need*."""
    return need.met_by(named.columns) or _meets_a_family(
        need, (*named.prefixes, *named.possible_prefixes)
    )


def _provider(
    feature: str, provides: Provides, values: ParamValues, need: NamedColumns
) -> ColumnProvider | None:
    """How *feature* supplies *need* under its default params, if it does."""
    for ref in provides.adds:
        if _supplies(resolve_names(ref, values), need):
            return ColumnProvider(
                feature=feature, when_param="", when_equals=None, when_present=()
            )
    for conditional in provides.conditional:
        if not conditional.when_param and conditional.when_present is None:
            continue
        if conditional.when_present == conditional.column:
            continue
        if not _supplies(resolve_names(conditional.column, values), need):
            continue
        present = (
            ()
            if conditional.when_present is None
            else _labels(resolve_names(conditional.when_present, values))
        )
        return ColumnProvider(
            feature=feature,
            when_param=conditional.when_param,
            when_equals=conditional.when_equals,
            when_present=present,
        )
    return None


def _labels(named: NamedColumns) -> tuple[str, ...]:
    """The names and families of *named*, as plain strings."""
    families = (*named.prefixes, *named.possible_prefixes)
    return (*named.columns, *(f"{prefix}*" for prefix in families))


def _other_space(provider: Declaration, consumer: Declaration) -> bool:
    """Whether *provider* and *consumer* both read tracks in disjoint track spaces.

    One recipe's tracks are in one space, so such a provider could not read the
    tracks the consumer reads, and a plan would refuse one of the two. A consumer
    reading only features is not judged here: the producer of its input reads the
    tracks, and that producer's own step is checked against them.
    """
    return (
        provider.consumes.accepts_tracks
        and consumer.consumes.accepts_tracks
        and bool(provider.track_spaces)
        and bool(consumer.track_spaces)
        and set(provider.track_spaces).isdisjoint(consumer.track_spaces)
    )


def providers_of(
    need: NamedColumns,
    catalog: DeclarationCatalog,
    tracks: ColumnSet,
    besides: str = "",
    consumer: Declaration | None = None,
) -> tuple[ColumnProvider, ...]:
    """The inputs whose output would contain *need*: the tracks, then features.

    The tracks come first when they guarantee *need*, and the features follow,
    sorted by slug and read under their default params. A feature passing its
    input through, or keeping a column of its input (``kept``), counts here only
    for the columns it adds. It copies a column of its input only when that input
    has it, and the tracks or another provider decide that.

    Args:
        need: The requirement.
        catalog: The declarations to search.
        tracks: The columns of the dataset's tracks.
        besides: A slug to leave out: the step's feature.
        consumer: The step's declaration. An input that it cannot read
            (:func:`~mosaic.core.pipeline.graph.compatibility.can_connect`) is
            left out, and so is a feature computing in other track spaces
            (:func:`_other_space`).
    """

    def readable(declaration: Declaration) -> bool:
        if consumer is None:
            return True
        return bool(
            can_connect(declaration.produces, consumer.consumes)
        ) and not _other_space(declaration, consumer)

    found: list[ColumnProvider] = []
    if need_status(need, tracks) == "guaranteed" and readable(TRACKS_DECLARATION):
        found.append(
            ColumnProvider(
                feature=TRACKS_INPUT, when_param="", when_equals=None, when_present=()
            )
        )
    for name in catalog.names():
        declared = catalog.get(name)
        if (
            declared is None
            or declared.produces.kind != "feature"
            or declared.provides is None
            or name == besides
            or not readable(declared)
        ):
            continue
        provider = _provider(name, declared.provides, declared.param_defaults, need)
        if provider is not None:
            found.append(provider)
    return tuple(found)


def provider_phrase(provider: ColumnProvider) -> str:
    """One provider as a message names it, its condition included."""
    if provider.feature == TRACKS_INPUT:
        return "the tracks input"
    conditions: list[str] = []
    if provider.when_param:
        holds = (
            "is set" if provider.when_equals is None else f"is {provider.when_equals}"
        )
        conditions.append(f"{provider.when_param} {holds}")
    if provider.when_present:
        conditions.append(f"its input has {' and '.join(provider.when_present)}")
    if not conditions:
        return provider.feature
    return f"{provider.feature} (when {' and '.join(conditions)})"


# --- the wire -------------------------------------------------------------------------


def names_wire(named: NamedColumns) -> ColumnNames:
    """*named* as the JSON an editor reads."""
    return ColumnNames(
        label=named.label,
        columns=named.columns,
        prefixes=named.prefixes,
        params=named.params,
        unknown=named.unknown,
        payload=named.payload,
    )


def requires_wire(
    requires: Sequence[Requirement], values: ParamValues
) -> tuple[ColumnNames, ...]:
    """A declared ``requires``, read under *values*, as the JSON an editor reads."""
    return tuple(names_wire(need) for need in needs_of(requires, values))


def provided_wire(provides: Provides, values: ParamValues) -> ProvidedColumns:
    """A declared ``provides``, read under *values*, as the JSON an editor reads.

    The families that a reference names only as possible
    (:attr:`~mosaic.core.pipeline.column_contract.NamedColumns.possible_prefixes`)
    follow the conditional entries, one entry per reference. The entry of an
    ``adds`` reference has neither condition, since the data decides it, and
    that of a conditional reference has the conditions of the reference. The
    entry of the reference itself lists its columns alone.
    """

    def when_present_wire(ref: ColumnRef | None) -> ColumnNames | None:
        return None if ref is None else names_wire(resolve_names(ref, values))

    def family_entry(
        ref: ColumnRef,
        when_param: str,
        when_equals: str | int | float | None,
        when_present: ColumnRef | None,
    ) -> list[ConditionalColumns]:
        named = resolve_names(ref, values)
        if not named.possible_prefixes:
            return []
        families = NamedColumns(prefixes=named.possible_prefixes, params=named.params)
        return [
            ConditionalColumns(
                names=names_wire(families),
                when_param=when_param,
                when_equals=when_equals,
                when_present=when_present_wire(when_present),
            )
        ]

    return ProvidedColumns(
        passthrough=provides.passthrough,
        adds=tuple(names_wire(resolve_names(ref, values)) for ref in provides.adds),
        conditional=(
            *(
                ConditionalColumns(
                    names=names_wire(resolve_names(conditional.column, values)),
                    when_param=conditional.when_param,
                    when_equals=conditional.when_equals,
                    when_present=when_present_wire(conditional.when_present),
                )
                for conditional in provides.conditional
            ),
            *(
                entry
                for ref in provides.adds
                for entry in family_entry(ref, "", None, None)
            ),
            *(
                entry
                for conditional in provides.conditional
                for entry in family_entry(
                    conditional.column,
                    conditional.when_param,
                    conditional.when_equals,
                    conditional.when_present,
                )
            ),
        ),
        payload_families=provides.payload_families,
        view_columns=provides.view_columns,
    )
