"""The step scopes that a recipe names, and what a plan says about step scopes.

A recipe step's ``scope`` names split roles and sequence tags, which one dataset
resolves to its own groups or entries. :func:`resolve_recipe_scopes` turns them into
ordinary step scopes, so everything after it reads one mapping of step scopes. A
caller's scope for a step replaces the recipe's, and one for a camera of a step narrows
within it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from mosaic.core.pipeline.label_series_index import SeveralOrigins
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.tag_reads import ResolvedTagTable
from mosaic.core.scope import Scope
from mosaic.core.splits import groups_with_role
from mosaic.core.wording import and_listed

from .heldout import listed
from .model import Recipe, RecipeScope
from .step_ids import held_ids, split_step_id
from .wire import Problem

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry

__all__ = [
    "camera_cautions",
    "drop_served_scopes",
    "replacement_cautions",
    "resolve_recipe_scopes",
    "unnarrowed_pins",
]


@dataclass(frozen=True, slots=True)
class ScopeNotes:
    """What a plan says once about its step scopes.

    Attributes:
        cautions: The cautions on step scopes, at ``step_scopes.<key>``.
        phrases: What the recipe names, such as ``role train``, for each recipe
            step whose scope the plan resolved from the recipe.
        unresolved: The recipe steps whose names did not resolve, which have no
            run id.
    """

    cautions: tuple[Problem, ...] = ()
    phrases: Mapping[str, str] = field(default_factory=dict[str, str])
    unresolved: frozenset[str] = frozenset()

    def phrase_of(self, step_id: str) -> str | None:
        """The phrase of the planned id *step_id*, ``None`` for no recipe scope."""
        return self.phrases.get(split_step_id(step_id)[0])


@dataclass(frozen=True, slots=True)
class RecipeScopes:
    """The step scopes of a plan, those that the recipe names among them.

    Attributes:
        step_scopes: The caller's step scopes, and the resolved scope of each other
            recipe step that has one.
        problems: Why a name did not resolve, at ``step_scopes.<step>``.
        unresolved: The message of each recipe step whose names did not resolve.
            Such a step has no run id.
        damaged_tables: The error of each recipe step whose tag table was found
            changed or does not parse. The plan raises it unless the step serves
            runs.
        notes: The cautions on tag values that no entry has, and the phrase of each
            resolved step.
        replaced: The phrase of each recipe step whose scope a caller's scope
            replaces.
    """

    step_scopes: dict[str, Scope]
    problems: tuple[Problem, ...] = ()
    unresolved: Mapping[str, str] = field(default_factory=dict[str, str])
    damaged_tables: Mapping[str, ValueError] = field(
        default_factory=dict[str, ValueError]
    )
    notes: ScopeNotes = field(default_factory=ScopeNotes)
    replaced: Mapping[str, str] = field(default_factory=dict[str, str])


class _Unresolved(Exception):
    """Why a recipe scope names nothing on this dataset."""


class _DamagedTable(Exception):
    """The tag table that a recipe scope reads was changed or does not parse."""

    def __init__(self, error: ValueError) -> None:
        super().__init__(error)
        self.error: ValueError = error


def resolve_recipe_scopes(
    ds: Dataset,
    recipe: Recipe,
    step_scopes: Mapping[str, Scope],
    *,
    held: Collection[str],
    tag_table: Callable[[str], ResolvedTagTable],
) -> RecipeScopes:
    """Resolve the names of each recipe step's ``scope`` on *ds*.

    Roles become the groups that have them, and sequence tags the entries that hold
    them, within those groups when both are given. A step that *step_scopes* names,
    or that *held* holds to a run, is not looked up, so the dataset may lack its names.
    A key ``<step>@<camera>`` of *step_scopes* leaves the step to be looked up, since
    it narrows within the recipe's scope.

    Args:
        ds: The dataset whose roles and tags are read.
        recipe: The recipe as written, so a step planned per camera is named once.
        step_scopes: The caller's step scopes, keyed as written.
        held: The planned ids that are bound or pinned to a run.
        tag_table: Returns the one tag table of the plan, given what is reading it.

    Returns:
        The step scopes of the plan, with what did not resolve.

    A tag table that was changed or does not parse is kept in
    :attr:`RecipeScopes.damaged_tables` and not raised, because whether the step
    that reads it serves runs is not yet known.
    """
    scopes = dict(step_scopes)
    problems: list[Problem] = []
    unresolved: dict[str, str] = {}
    damaged: dict[str, ValueError] = {}
    cautions: list[Problem] = []
    phrases: dict[str, str] = {}
    replaced: dict[str, str] = {}
    for step in recipe.steps:
        if step.scope is None:
            continue
        if step.id in step_scopes:
            replaced[step.id] = _phrase(step.scope)
            continue
        if step.id in held:
            continue
        where = f"step_scopes.{step.id}"
        phrase = _phrase(step.scope)
        lead = f"the recipe scopes this step to {phrase}"
        try:
            scope, unmatched = _resolved_scope(ds, step.id, step.scope, tag_table)
        except _Unresolved as exc:
            message = f"{lead}; {exc}"
            problems.append(Problem(step.id, where, message))
            unresolved[step.id] = message
            continue
        except _DamagedTable as exc:
            damaged[step.id] = exc.error
            continue
        scopes[step.id] = scope
        phrases[step.id] = phrase
        if unmatched:
            message = f"{lead}; no recording has {' or '.join(unmatched)}"
            cautions.append(Problem(step.id, where, message))
    return RecipeScopes(
        step_scopes=scopes,
        problems=tuple(problems),
        unresolved=unresolved,
        damaged_tables=damaged,
        notes=ScopeNotes(cautions=tuple(cautions), phrases=phrases),
        replaced=replaced,
    )


def drop_served_scopes(
    found: RecipeScopes, served: Collection[str]
) -> tuple[tuple[str, ...], RecipeScopes]:
    """What the recipe says of steps that serve runs, which is left out.

    A step whose every planned id is bound or pinned takes no step scope. Which ids
    a step is planned as is known once it is expanded per camera, after its names
    were looked up.

    Args:
        found: The step scopes of the plan.
        served: The recipe steps whose every planned id is held to a run.

    Returns:
        The keys of :attr:`RecipeScopes.step_scopes` that the recipe gave such a
        step, for the caller to delete, and *found* without the problems, the
        cautions and the phrases of those steps.
    """
    dropped = tuple(step_id for step_id in found.notes.phrases if step_id in served)
    notes = ScopeNotes(
        cautions=tuple(
            caution for caution in found.notes.cautions if caution.step not in served
        ),
        phrases={
            step_id: phrase
            for step_id, phrase in found.notes.phrases.items()
            if step_id not in served
        },
    )
    return dropped, replace(
        found,
        problems=tuple(
            problem for problem in found.problems if problem.step not in served
        ),
        unresolved={
            step_id: message
            for step_id, message in found.unresolved.items()
            if step_id not in served
        },
        damaged_tables={
            step_id: error
            for step_id, error in found.damaged_tables.items()
            if step_id not in served
        },
        notes=notes,
    )


def replacement_cautions(
    replaced: Mapping[str, str],
    *,
    given: Mapping[str, str],
    guarded_by_tag: Collection[str],
) -> tuple[Problem, ...]:
    """What a plan says of each recipe scope that a caller's scope replaces.

    Args:
        replaced: What the recipe names, such as ``role train``, for each step whose
            scope a caller's scope replaces.
        given: The caller's scope of each such step, as the message writes it.
        guarded_by_tag: The steps that fit and whose recipe scope names a tag.
    """
    cautions: list[Problem] = []
    for step_id, phrase in replaced.items():
        message = (
            f"the recipe scopes this step to {phrase}; this request replaces that "
            f"with {given[step_id]}"
        )
        if step_id in guarded_by_tag:
            message += (
                ". The held-out guard protects only groups with a role, so it does "
                "not know a test set that a tag alone marks"
            )
        cautions.append(Problem(step_id, f"step_scopes.{step_id}", message))
    return tuple(cautions)


def camera_cautions(
    given: Mapping[str, Scope],
    *,
    step_scopes: Mapping[str, Scope],
    phrases: Mapping[str, str],
    intended: Mapping[str, frozenset[Entry]],
    held: Collection[str],
    refused: Collection[str],
) -> tuple[Problem, ...]:
    """What a recipe scope takes out of a caller's scope for one camera of its step.

    A key that the plan refuses has its problem and no caution. A scope that the
    recipe's leaves no entry has the caution where the plan does not refuse it, as
    while a conversion defers the entries or on an unread step.

    Args:
        given: The caller's step scopes, keyed as written.
        step_scopes: The step scopes of the plan.
        phrases: What the recipe names, for each step whose scope came from it.
        intended: The entries of each planned id of an expanded step, before any
            step scope.
        held: The planned ids that are bound or pinned to a run.
        refused: The places where the plan has a problem.
    """
    cautions: list[Problem] = []
    for key in sorted(given):
        step_id, camera = split_step_id(key)
        if not camera or step_id not in phrases or key not in intended or key in held:
            continue
        own = frozenset(filter(given[key].selecting(), intended[key]))
        kept = frozenset(filter(step_scopes[step_id].selecting(), own))
        where = f"step_scopes.{key}"
        if kept == own or where in refused:
            continue
        taken = sorted(own - kept)
        count = "1 entry" if len(taken) == 1 else f"{len(taken)} entries"
        message = (
            f"the recipe scopes {step_id!r} to {phrases[step_id]}, which takes "
            f"{count} out of your scope for {key!r}: "
            f"{listed([str(entry) for entry in taken])}"
        )
        cautions.append(Problem(key, where, message))
    return tuple(cautions)


def _phrase(scope: RecipeScope) -> str:
    """What *scope* names, as ``role train and quality 'good' or 'fair'``."""
    parts = [f"role {' or '.join(scope.roles)}"] if scope.roles else []
    for name, values in (scope.sequence_tags or {}).items():
        parts.append(
            f"{name} {' or '.join(map(repr, values))}" if values else f"tag {name!r}"
        )
    return " and ".join(parts)


def _resolved_scope(
    ds: Dataset,
    step_id: str,
    named: RecipeScope,
    tag_table: Callable[[str], ResolvedTagTable],
) -> tuple[Scope, list[str]]:
    """The scope that *named* selects on *ds*, and the tag values no entry has.

    Each value is as a message names it, with its tag's name before it when *named*
    holds more than one tag.

    Raises:
        _Unresolved: A named role has no group, there is no one tag table to read,
            or the tag selection is refused.
        _DamagedTable: The tag table was changed or does not parse.
    """
    groups: list[str] | None = None
    if named.roles is not None:
        lacking = [role for role in named.roles if not groups_with_role(ds, role)]
        if lacking:
            msg = (
                f"no group of this dataset has the role {' or '.join(lacking)}. "
                "Give a group the role with `mosaic splits set`"
            )
            raise _Unresolved(msg)
        groups = list(groups_with_role(ds, *named.roles))
    if named.sequence_tags is None:
        return Scope(groups=groups), []

    # Imported here, because the graph package does not load the tag table reader
    # for a recipe that names no tag.
    from mosaic.core.annotations.tag_selection import (
        TagSelectionInvalid,
        tagged_scope,
        unmatched_tag_values,
    )

    try:
        resolved = tag_table(f"the scope of step {step_id!r}")
    except IdentityDeferred as exc:
        msg = f"{exc.because}. `mosaic sequence-tags import` saves a revision"
        raise _Unresolved(msg) from exc
    except SeveralOrigins as exc:
        msg = f"{exc.args[0]} in tag_revision"
        raise _Unresolved(msg) from exc
    except ValueError as exc:
        # A changed table (LabelSeriesTamperedError) or one that does not parse.
        raise _DamagedTable(exc) from exc
    try:
        scope = tagged_scope(ds, resolved, named.sequence_tags, groups=groups)
    except TagSelectionInvalid as exc:
        raise _Unresolved(str(exc)) from exc
    unmatched = unmatched_tag_values(resolved.table, named.sequence_tags)
    several = len(named.sequence_tags) > 1
    # Two spellings of one value, such as "3" and 3 of a number tag, are one.
    return scope, [
        f"{name} {value!r}" if several else repr(value)
        for name, values in unmatched.items()
        for value in dict.fromkeys(values)
    ]


def unnarrowed_pins(
    step_scopes: Mapping[str, Scope],
    *,
    expansions: Mapping[str, tuple[str, ...]],
    bound: Collection[str],
    pinned: Collection[str],
    given: Collection[str],
) -> tuple[tuple[str, ...], ScopeNotes]:
    """What the step scopes ask of pinned steps, which take none.

    Args:
        step_scopes: The step scopes, keyed as written.
        expansions: The planned ids of each expanded step.
        bound: The planned ids that are bound to a run.
        pinned: The planned ids that are pinned to a run.
        given: The keys that the caller wrote, which alone have a caution. Empty for
            a plan of a submitted request, whose record does not say who gave a
            scope.

    Returns:
        The keys to drop, each naming ids that are all held to a run with at least
        one of them pinned, and the notes.
    """
    held = held_ids(bound, pinned)
    dropped: list[str] = []
    cautions: list[Problem] = []
    for key in sorted(step_scopes):
        planned_ids = expansions.get(key, (key,))
        named = [name for name in planned_ids if name in pinned]
        if not named:
            continue
        if held.issuperset(planned_ids):
            dropped.append(key)
        if key in given:
            verb = "is" if len(named) == 1 else "are"
            ids = and_listed([repr(name) for name in named])
            message = (
                f"the step scope does not narrow {ids}, which {verb} pinned to a run"
            )
            cautions.append(Problem(key, f"step_scopes.{key}", message))
    return tuple(dropped), ScopeNotes(cautions=tuple(cautions))
