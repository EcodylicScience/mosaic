"""The id of a recipe step that a plan expands per camera, and what names it.

A plan replaces such a step by ``<step>@<camera>``. A caller addresses the planned steps
by that id, or all of them by the recipe step's id. This module answers which of a
caller's keys name a planned id, and which scope narrows it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Final

from mosaic.core.scope import Scope

__all__ = [
    "EXPANSION_SEPARATOR",
    "bare_id_message",
    "expanded_step_id",
    "held_ids",
    "id_is_named",
    "names_in_both",
    "scope_of_both",
    "split_step_id",
    "step_scope_keys",
    "step_scope_of",
    "unknown_camera_hint",
]

EXPANSION_SEPARATOR: Final = "@"
"""What separates a recipe step's id from a camera in an expanded id."""


def expanded_step_id(step_id: str, camera: str) -> str:
    """Return the id of the recipe step *step_id* expanded for *camera*."""
    return f"{step_id}{EXPANSION_SEPARATOR}{camera}"


def split_step_id(step_id: str) -> tuple[str, str]:
    """Split the id of a planned step into its recipe step and its camera.

    The split is at the first ``@``: the id of a planned recipe step holds none,
    because validation refuses it, while a camera's name may hold one.

    An id recorded before that refusal may itself hold ``@``. A reader of
    recorded ids therefore asks the plan's expansions and does not split.

    Args:
        step_id: The id of a planned step.

    Returns:
        The recipe step's id and the camera, ``""`` for an id with no separator.
    """
    step, _, camera = step_id.partition(EXPANSION_SEPARATOR)
    return step, camera


def id_is_named(names: Collection[str], step_id: str) -> bool:
    """Whether *names* holds the planned id *step_id* or the id of its recipe step."""
    return step_id in names or split_step_id(step_id)[0] in names


def held_ids(bind: Iterable[str], pins: Iterable[str]) -> frozenset[str]:
    """The planned ids that a run stands in for, which take no step scope.

    Args:
        bind: The ids that are bound to a run.
        pins: The ids that are pinned to a run.
    """
    return frozenset(bind) | frozenset(pins)


def step_scope_keys(
    step_scopes: Mapping[str, Scope], step_id: str, *, held: Collection[str] = ()
) -> tuple[str, ...]:
    """The keys of *step_scopes* that narrow the planned id *step_id*, its own first.

    *held* is as for :func:`step_scope_of`.
    """
    if step_id in held:
        return ()
    named = (step_id, split_step_id(step_id)[0])
    return tuple(key for key in dict.fromkeys(named) if key in step_scopes)


def step_scope_of(
    step_scopes: Mapping[str, Scope], step_id: str, *, held: Collection[str] = ()
) -> Scope | None:
    """The scope of *step_scopes* that narrows the planned id *step_id*.

    A scope under a recipe step's id narrows every id that the step is planned as,
    and one under ``<step>@<camera>`` narrows that id. With both, the scope selects
    what both select, and names an empty list where they have nothing in common.

    Args:
        step_scopes: The scopes as a caller wrote them, by step id.
        step_id: The id of a planned step.
        held: The ids that a bind or a pin holds to a run (:func:`held_ids`). Such
            an id takes no scope, neither its own nor that of the recipe's step.

    Returns:
        The scope, or ``None`` when no key names the step.
    """
    found: Scope | None = None
    for key in step_scope_keys(step_scopes, step_id, held=held):
        scope = step_scopes[key]
        found = scope if found is None else scope_of_both(found, scope)
    return found


def scope_of_both(first: Scope, second: Scope) -> Scope:
    """The selector of the entries that *first* and *second* both select.

    A scope naming entries keeps those that the other selects. Two scopes of
    groups and sequences intersect field by field, ``None`` standing for every
    name, so an empty list selects none.
    """
    named, other = (first, second) if first.entries is not None else (second, first)
    if named.entries is not None:
        selects = other.selecting()
        return Scope(
            entries=sorted(
                entry for entry in (named.entry_pairs or ()) if selects(entry)
            )
        )
    return Scope(
        groups=names_in_both(first.groups, second.groups),
        sequences=names_in_both(first.sequences, second.sequences),
    )


def names_in_both(
    first: list[str] | None, second: list[str] | None
) -> list[str] | None:
    """The names in both lists, ``None`` standing for every name."""
    if first is None:
        return second
    if second is None:
        return first
    return [name for name in dict.fromkeys(first) if name in set(second)]


def unknown_camera_hint(step_id: str, expansions: Mapping[str, tuple[str, ...]]) -> str:
    """The planned ids of a step, for a message about an id with an unknown camera.

    Args:
        step_id: An id that no planned step has.
        expansions: The planned ids of each expanded step.

    Returns:
        The sentence after a full stop, to put at the end of a message, or ``""``
        when *step_id* names no camera of an expanded step.
    """
    planned_ids = [
        name
        for name in expansions.get(split_step_id(step_id)[0], ())
        if name not in expansions
    ]
    if not planned_ids:
        return ""
    return f". The plan has {', '.join(repr(name) for name in planned_ids)}"


def bare_id_message(
    field: str, verb: str, step_id: str, planned_ids: Iterable[str]
) -> str:
    """Why *field*, which names one run, cannot name an expanded step by its recipe id.

    Args:
        field: The field of the request, ``bind`` or ``pins``.
        verb: What the field does to a step.
        step_id: The recipe step's id.
        planned_ids: The ids that the plan has for it, its own included or not.
    """
    expanded = [name for name in planned_ids if name != step_id]
    lead = f"{field} {step_id!r} names a step this plan expands per camera"
    if not expanded:
        return (
            f"{lead}, and the steps that it reads have no camera in common, so it is "
            f"planned for none"
        )
    return f"{lead}; {verb} one of {', '.join(expanded)}"
