"""Keeping held-out groups out of a fit, and saying what a new group would refit.

A dataset's manifest may give a group the role ``test`` or ``sealed``
(:mod:`mosaic.core.splits`). A step that learns from the entries it covers must
not cover such a group, or the held-out score measures what the model was fitted
on. This module holds the two questions a planner asks of that rule. Both are
pure: they read the facts a plan already resolved and touch no dataset.

**The guard** (:func:`held_out_fit_problem`) refuses a step whose identity covers
its entries (``scope_dependent``) and that learns from them (``fits``) when its
target holds a held-out group. Both flags are read off the *built* feature,
because several features narrow them per instance: a step given a ``model`` to
apply fits nothing and may cover the test group. A scope-free fitter (a
classifier fitted from a templates run) is not flagged here, because its fit set
is the templates step's target and that step is.

**The refit set** (:func:`refit_set`) answers "if these groups joined the
dataset, which steps would get a new run?". A ``scope_dependent`` step whose
target would take the group hashes a new entry set, and so does every step
downstream of it through an edge that enters an identity. Each moved step is a
*refit* when it fits and a *re-score* when it only moves because an input moved
or it only scores. It is the basis of the ``assume_added`` check of
``plan_recipe`` and ``mosaic pipeline plan``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.splits import groups_with_role, held_out_groups, role_of

from .step_ids import held_ids, split_step_id
from .topo import edges, topological_order
from .wire import Problem

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mosaic.core.entry import Entry
    from mosaic.core.manifest import SplitRole
    from mosaic.core.scope import Scope

    from .model import Recipe
    from .plan import Plan, PlannedStep

__all__ = [
    "MovedStep",
    "StepFacts",
    "assume_added_cautions",
    "deferred_fit_cautions",
    "deferred_scope_problem",
    "held_out_fit_problem",
    "listed",
    "refit_set",
    "step_facts",
]

_PLACEHOLDER_SEQUENCE: Final = ""
"""The sequence of the entry a group that has not joined yet is asked about."""

_LISTED_GROUPS: Final = 8
"""How many groups a message names before it counts the rest."""

type Joins = Literal["yes", "maybe", "no"]


# --- the guard -----------------------------------------------------------------


def held_out_fit_problem(
    planned: PlannedStep,
    target: Iterable[Entry],
    splits: Mapping[str, SplitRole],
    *,
    narrowed: bool,
    scope_key: str | None = None,
    recipe_scoped: bool = False,
) -> Problem | None:
    """The problem of a fitting step whose *target* holds a held-out group.

    Args:
        planned: The planned step, whose ``scope_dependent`` and ``fits`` were
            read off the built feature.
        target: The entries the step is planned over, its step scope applied.
        splits: The role of each group the manifest names.
        narrowed: Whether the step has a step scope of its own, which decides
            where the problem points.
        scope_key: The key of that step scope, ``None`` for the step's id.
        recipe_scoped: Whether that step scope is the recipe's, which the message
            then says to change there.

    Returns:
        ``None`` unless the step is ``scope_dependent`` and ``fits`` and its
        target holds a group of role ``test`` or ``sealed``. The problem names
        the step, the groups with their roles and the two ways out.
    """
    if not (planned.scope_dependent and planned.fits) or not splits:
        return None
    held = set(held_out_groups(splits))
    inside = sorted({group for group, _ in target} & held)
    if not inside:
        return None
    step = planned.step_id
    where = f"step_scopes.{scope_key or step}" if narrowed else "scope"
    return Problem(step, where, _leak_message(planned, inside, splits, recipe_scoped))


def deferred_scope_problem(
    planned: PlannedStep,
    splits: Mapping[str, SplitRole],
    *,
    request_scope: Scope | None,
    step_scope: Scope | None,
    scope_key: str | None,
    recipe_scoped: bool = False,
) -> Problem | None:
    """The problem of a fitting step whose scope names a held-out group outright.

    A graph that converts first has no entries to ask :func:`held_out_fit_problem`
    about, but a step scope or a request scope that *names* a group (``groups``,
    or the groups of ``entries``) says where the step reads whatever the
    conversion writes. A selector of ``sequences`` alone names no group and is
    left to :func:`deferred_fit_cautions`.

    Args:
        planned: The planned step.
        splits: The role of each group the manifest names.
        request_scope: The selector the plan was asked for, ``None`` for none.
        step_scope: The step's own scope, ``None`` when it has none.
        scope_key: The key of the step scope, ``None`` when the step has none.
        recipe_scoped: Whether that step scope is the recipe's.

    Returns:
        ``None`` unless the step is ``scope_dependent`` and ``fits`` and a scope
        names a group of role ``test`` or ``sealed``. The step scope is read first,
        and the problem points at it. The request's scope is read only if the step
        scope names no group.
    """
    if not (planned.scope_dependent and planned.fits) or not splits:
        return None
    step = planned.step_id
    for selector, where in (
        (step_scope, f"step_scopes.{scope_key}"),
        (request_scope, "scope"),
    ):
        inside = sorted(_named_held_out(selector, splits))
        if inside:
            return Problem(
                step, where, _leak_message(planned, inside, splits, recipe_scoped)
            )
        if selector is not None and (
            selector.groups is not None or selector.entry_pairs is not None
        ):
            # The request's scope only narrows the groups that a step scope names.
            return None
    return None


def _named_held_out(scope: Scope | None, splits: Mapping[str, SplitRole]) -> set[str]:
    """The held-out groups that *scope* names by group or by an entry."""
    if scope is None or scope.is_unset:
        return set()
    pairs = scope.entry_pairs
    named = scope.groups if pairs is None else [group for group, _ in pairs]
    return set(named or ()) & set(held_out_groups(splits))


def _leak_message(
    planned: PlannedStep,
    inside: Sequence[str],
    splits: Mapping[str, SplitRole],
    recipe_scoped: bool,
) -> str:
    """The sentence of a fit that covers the held-out groups *inside*.

    A scope that the recipe gives the step is changed there, because a step scope
    would replace it and with it the tags that it names.
    """
    named = listed([f"{group!r} ({role_of(splits, group)})" for group in inside])
    step = planned.step_id
    reference = json.dumps({"step": step})
    remedy = (
        f"Scope {step!r} to the training groups ({_train_groups(splits)}) with a "
        "step scope"
    )
    if recipe_scoped:
        remedy = (
            f'Change the "scope" of step {split_step_id(step)[0]!r} in the recipe so '
            'that it selects no held-out group, for example with "roles": ["train"] '
            "and any tags that it names"
        )
    return (
        f"{planned.runs} fits on the entries it covers, and those include the "
        f"held-out group(s) {named}. {remedy}, and use what it fits on the "
        f"other groups in a step that reads it as {reference} in its model, "
        "templates or label_map param"
    )


def _train_groups(splits: Mapping[str, SplitRole]) -> str:
    """The training groups of *splits*, for a message that scopes a step to them."""
    train = groups_with_role(splits, "train")
    return listed([repr(group) for group in train]) or "the training groups"


def deferred_fit_cautions(plan: Plan) -> tuple[Problem, ...]:
    """What the guard cannot yet see in a plan that waits on a conversion.

    A plan for a dataset with no tracks, whose graph converts raw files, has no
    entries to ask the guard about, so a fitting step over every entry passes it.
    The step is refused when it runs, after the steps above it have, if the
    conversion writes a group of role ``test`` or ``sealed``. This names each such
    step up front. It is a caution because nothing can enumerate the groups the
    conversion will write. A step bound or pinned to a run is not executed and is
    left out, as are the steps whose scope names a held-out group, which
    :func:`deferred_scope_problem` refuses.

    Args:
        plan: The plan. Its ``deferred_by``, ``splits``, ``bound``, ``pinned``
            and ``request_scope`` are read.

    Returns:
        One caution for each step that is ``scope_dependent``, ``fits``, is
        neither bound nor pinned, and has no step scope. Empty unless the plan
        is deferred and the manifest names a held-out group.
    """
    held = held_out_groups(plan.splits)
    if plan.deferred_by is None or not held:
        return ()
    if _named_held_out(plan.request_scope, plan.splits):
        return ()
    named = listed([f"{group!r} ({role_of(plan.splits, group)})" for group in held])
    return tuple(
        Problem(
            planned.step_id,
            "scope",
            f"{planned.runs} fits on the entries it covers, which are the ones "
            f"{plan.deferred_by!r} converts, and the dataset holds no tracks to "
            f"check them against. If that includes the held-out group(s) {named} "
            f"this step is refused when it runs. Scope {planned.step_id!r} to "
            f"the training groups ({_train_groups(plan.splits)}) with a step scope",
        )
        for planned in plan.steps
        if planned.scope_dependent
        and planned.fits
        and plan.step_scope(planned.step_id) is None
        and planned.step_id not in plan.bound
        and planned.step_id not in plan.pinned
    )


# --- the refit set --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StepFacts:
    """What :func:`refit_set` needs to know of one step beyond the recipe.

    Attributes:
        step_id: The step's id.
        scope_dependent: Whether its identity covers the set of entries it is
            asked for.
        fits: Whether it learns from them.
        scope: The step scope narrowing it, ``None`` when it has none.
        held: Whether it is bound or pinned to a run, which it serves whatever
            stands above it.
        unresolved: Whether its recipe scope did not resolve, so it has no run id.
    """

    step_id: str
    scope_dependent: bool = False
    fits: bool = False
    scope: Scope | None = None
    held: bool = False
    unresolved: bool = False


@dataclass(frozen=True, slots=True)
class MovedStep:
    """One step whose run would change if the assumed groups joined.

    Attributes:
        step_id: The step's id.
        action: ``"refit"`` when the step fits, and ``"re-score"`` when it only
            moves because an input moved or it only scores.
        joins: The assumed groups its own target would take, empty when it moves
            only because a step above it did.
        via: The steps above it that moved, empty when it moves on its own.
        uncertain: Whether the answer rests on a ``sequences`` selector, which
            cannot say whether a group that is not indexed yet holds a named
            sequence. The answer then errs towards moving.
    """

    step_id: str
    action: Literal["refit", "re-score"]
    joins: tuple[str, ...] = ()
    via: tuple[str, ...] = ()
    uncertain: bool = field(default=False)


def _joins(scope: Scope | None, group: str) -> Joins:
    """Whether *scope* would take a group that is not in the dataset yet.

    ``Scope.selects`` is asked about a placeholder entry of the group. An
    ``entries`` selector names exact entries, so it may take the group when it
    names an entry of it, which nothing can tell before the group is indexed. A
    ``sequences`` selector may match a sequence the group holds, likewise.
    """
    if scope is None or scope.is_unset:
        return "yes"
    pairs = scope.entry_pairs
    if pairs is not None:
        return "maybe" if any(named == group for named, _ in pairs) else "no"
    placeholder = (group, _PLACEHOLDER_SEQUENCE)
    if scope.sequences is None:
        return "yes" if scope.selects(placeholder) else "no"
    unsequenced = scope.model_copy(update={"sequences": None})
    return "maybe" if unsequenced.selects(placeholder) else "no"


def _both(first: Joins, second: Joins) -> Joins:
    if "no" in (first, second):
        return "no"
    return "maybe" if "maybe" in (first, second) else "yes"


def _identity_parents(recipe: Recipe) -> dict[str, list[str]]:
    """The steps that each step reads into its identity, by step id.

    That is every edge but ``after``.
    """
    parents: dict[str, list[str]] = {}
    for edge in edges(recipe):
        if edge.site != "after" and edge.producer not in parents.setdefault(
            edge.consumer, []
        ):
            parents[edge.consumer].append(edge.producer)
    return parents


def _without_run_id(recipe: Recipe, facts: Mapping[str, StepFacts]) -> tuple[str, ...]:
    """The steps that an unresolved recipe scope leaves with no run id, in order.

    A step whose recipe scope did not resolve has none, and neither has a step that
    reads one through an edge that enters its identity, unless it is held to a run.
    """
    parents = _identity_parents(recipe)
    without: dict[str, None] = {}
    for step in topological_order(recipe):
        fact = facts.get(step.id, StepFacts(step.id))
        if fact.held:
            continue
        if fact.unresolved or any(p in without for p in parents.get(step.id, ())):
            without[step.id] = None
    return tuple(without)


def refit_set(
    recipe: Recipe,
    facts: Mapping[str, StepFacts],
    groups: Iterable[str],
    *,
    scope: Scope | None = None,
) -> tuple[MovedStep, ...]:
    """The steps whose run would change if *groups* joined the dataset.

    A ``scope_dependent`` step moves when both the request's *scope* and its own
    step scope would take a group. A step moves when a step it reads through an
    edge that enters its identity moved, which is every edge but ``after``. A
    ``held`` step does not move, and neither does a step that has no run id because
    a recipe scope above it, or its own, did not resolve.

    Args:
        recipe: The recipe, read for its edges and its order.
        facts: What each step declares, keyed by step id. A step missing from it
            is neither ``scope_dependent`` nor fitting, so it moves only with a
            parent.
        groups: The groups assumed to join.
        scope: The request's selector. ``None`` and an unset one cover the
            dataset, so any new group joins.

    Returns:
        The moved steps in topological order. Pure: the same inputs always give
        the same answer.
    """
    assumed = tuple(dict.fromkeys(groups))
    parents = _identity_parents(recipe)
    without = _without_run_id(recipe, facts)
    moved: dict[str, MovedStep] = {}
    for step in topological_order(recipe):
        fact = facts.get(step.id, StepFacts(step.id))
        if fact.held or step.id in without:
            continue
        taken: list[tuple[str, Joins]] = []
        if fact.scope_dependent:
            for group in assumed:
                answer = _both(_joins(scope, group), _joins(fact.scope, group))
                if answer != "no":
                    taken.append((group, answer))
        above = tuple(parent for parent in parents.get(step.id, ()) if parent in moved)
        if not taken and not above:
            continue
        moved[step.id] = MovedStep(
            step_id=step.id,
            action="refit" if fact.fits else "re-score",
            joins=tuple(group for group, _ in taken),
            via=above,
            uncertain=any(answer == "maybe" for _, answer in taken)
            or any(moved[parent].uncertain for parent in above),
        )
    return tuple(moved.values())


def step_facts(plan: Plan) -> dict[str, StepFacts]:
    """The :class:`StepFacts` of every step of *plan*, keyed by step id.

    A step that the plan expands per camera has the facts of each planned id, and
    those of the recipe's step, which :func:`refit_set` reads off the document. The
    recipe's step fits when any of its ids does, since a bound one fits nothing. Its
    facts leave out a scope on one camera alone, so such a scope makes the answer
    name a step too many and never one too few. An id that is bound or pinned to a
    run adds nothing to them, and the recipe's step is held when all its ids are.
    A step with a free id whose recipe scope did not resolve counts as unresolved as
    a whole, so the answer can say that it has no run id though a held camera has one.
    """
    steps = {planned.step_id: planned for planned in plan.steps}
    planned_as = {step_id: (step_id,) for step_id in steps} | {
        step_id: planned_ids
        for step_id, planned_ids in plan.expansions.items()
        if planned_ids
    }
    held = held_ids(plan.bound, plan.pinned)
    facts: dict[str, StepFacts] = {}
    for step_id, planned_ids in planned_as.items():
        free = [name for name in planned_ids if name not in held]
        facts[step_id] = StepFacts(
            step_id=step_id,
            scope_dependent=any(steps[name].scope_dependent for name in free),
            fits=any(steps[name].fits for name in free),
            scope=plan.step_scope(step_id),
            held=not free,
            unresolved=bool(free)
            and split_step_id(step_id)[0] in plan.scope_notes.unresolved,
        )
    return facts


def listed(items: Sequence[str], limit: int = _LISTED_GROUPS) -> str:
    """The first *limit* of *items* joined by commas, then a count of the rest."""
    shown = ", ".join(items[:limit])
    rest = len(items) - limit
    return shown + (f" and {rest} more" if rest > 0 else "")


def _listed(names: Sequence[str]) -> str:
    return listed([repr(name) for name in names])


def _outside_recipe_scopes(
    recipe: Recipe, plan: Plan, groups: Sequence[str]
) -> list[str]:
    """Which of *groups* the recipe scopes of *plan* would not take, a clause each.

    Steps that leave the same groups out share one clause, in the recipe's order.
    """
    left_out: dict[tuple[str, ...], list[str]] = {}
    for step in topological_order(recipe):
        if step.id not in plan.scope_notes.phrases:
            continue
        scope = plan.step_scope(step.id)
        outside = tuple(group for group in groups if _joins(scope, group) == "no")
        if outside:
            left_out.setdefault(outside, []).append(step.id)
    clauses: list[str] = []
    for outside, steps in left_out.items():
        one = len(outside) == 1
        subject = f"group {outside[0]!r}" if one else f"groups {_listed(outside)}"
        clause = (
            f"{subject} would not join {listed(steps)}, because no recording of "
            f"{'it' if one else 'them'} matches the roles and tags of the recipe "
            "scope"
        )
        clauses.append(clause)
    return clauses


def _no_run_id_clauses(recipe: Recipe, facts: Mapping[str, StepFacts]) -> list[str]:
    """Which steps have no run id for an unresolved recipe scope, in one clause."""
    without = _without_run_id(recipe, facts)
    if not without:
        return []
    unresolved = [
        step_id
        for step_id in without
        if facts.get(step_id, StepFacts(step_id)).unresolved
    ]
    if len(without) == 1:
        cause = "its recipe scope does not resolve"
    elif len(unresolved) == 1:
        cause = f"the recipe scope of {unresolved[0]} does not resolve"
    else:
        cause = f"the recipe scopes of {listed(unresolved)} do not resolve"
    verb = "has" if len(without) == 1 else "have"
    return [f"{listed(without)} {verb} no run id, because {cause}"]


def assume_added_cautions(
    recipe: Recipe,
    plan: Plan,
    groups: Iterable[str],
    *,
    scope: Scope | None = None,
) -> tuple[Problem, ...]:
    """What *plan* would refit if *groups* joined the dataset, as cautions.

    A group already in the plan's scope is reported as such and left out of the
    answer: planning it shows what it does. For the others the caution lists the
    steps that would refit and the ones that would only re-score. A refit step
    that would take a group whose role is ``test`` or ``sealed`` is marked, since
    the planner refuses that fit. A step marked with ``?`` moves only if a
    ``sequences`` selector matches a sequence the new group holds.

    A step whose scope the plan took from the recipe takes a new group only if one
    of the group's recordings can match the roles and tags of the recipe scope. The
    caution names each such step beside the groups it would not take.

    A step that has no run id because a recipe scope did not resolve is named as
    such, not as one that would refit. A step that is bound or pinned to a run
    serves it, and is not named.

    Args:
        recipe: The recipe that was planned.
        plan: Its plan, read for the steps' flags and step scopes.
        groups: The groups assumed to join.
        scope: The selector the plan was asked for, ``None`` for none.

    Returns:
        Cautions at ``assume_added``, in the order the groups were given. None
        refuses a plan.
    """
    # Imported here, because plan imports this module.
    from .plan import covered_entries

    present = {group for group, _ in covered_entries(plan)}
    named = tuple(dict.fromkeys(groups))
    found: list[Problem] = [
        Problem(
            "",
            "assume_added",
            f"group {group!r} is already in this plan's scope, so there is "
            "nothing to assume; the plan shows what it covers",
        )
        for group in named
        if group in present
    ]
    new = tuple(group for group in named if group not in present)
    if not new:
        return tuple(found)
    facts = step_facts(plan)
    moved = refit_set(recipe, facts, new, scope=scope)
    held = set(held_out_groups(plan.splits))
    subject = f"group {new[0]!r}" if len(new) == 1 else f"groups {_listed(new)}"
    roles = ", ".join(
        f"{group!r} is {role}" for group in new if (role := role_of(plan.splits, group))
    )
    note = f" ({roles})" if roles else ""
    left = [
        *_outside_recipe_scopes(recipe, plan, new),
        *_no_run_id_clauses(recipe, facts),
    ]
    if not moved:
        found.append(
            Problem(
                "",
                "assume_added",
                "; ".join(
                    [f"if {subject} joined{note}, no step's run would change", *left]
                ),
            )
        )
        return tuple(found)

    def label(step: MovedStep) -> str:
        leaked = sorted(held & set(step.joins))
        text = step.step_id + ("?" if step.uncertain else "")
        if step.action == "refit" and leaked:
            text += f" (refused: its fit would include {_listed(leaked)})"
        return text

    refits = [label(step) for step in moved if step.action == "refit"]
    rescores = [label(step) for step in moved if step.action == "re-score"]
    parts: list[str] = []
    if refits:
        parts.append("these steps would refit: " + ", ".join(refits))
    if rescores:
        parts.append("these would only re-score: " + ", ".join(rescores))
    if any(step.uncertain for step in moved):
        parts.append(
            "? marks a step that moves only if its sequences or entries selector "
            "matches something the new group holds"
        )
    parts += left
    found.append(
        Problem("", "assume_added", f"if {subject} joined{note}, " + "; ".join(parts))
    )
    return tuple(found)
