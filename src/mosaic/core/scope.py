"""What a caller asks a run to cover, before anything resolves it.

A selector, never a resolution. It names entries, or it names groups and
sequences whose cross product an index enumerates, or it names nothing and
means every indexed entry. What a run resolved to, and what it read while
resolving, is :class:`~mosaic.core.pipeline._utils.ResolvedScope`. This is a
different thing from :class:`~mosaic.core.dataset.ResolvedScopeEntry`, which
is the per-camera result of resolving a media scope.

A leaf beside :mod:`mosaic.core.entry`, importing that module and
:mod:`mosaic.core.strict_model` and nothing else. The manifest, the command
line, the graph and an external consumer all need to name a scope, and none of
them should pay for the loader and artifact machinery to do it.

**The camera is part of the entry key, never a parallel narrowing.** Each op
declares ``scope_camera``, a :data:`ScopeCameraRule`. The ops that declare
``"narrows"`` read the camera of a scope. Every other op, and every feature,
refuses a camera-addressed scope. A recipe step reads one camera through its
expansion into one step per camera. The arity an op declares counts entries. A
``cameras`` list beside ``entries`` would therefore change what a single-entry
op covers while the count it is checked against stays at one.
:data:`~mosaic.core.entry.CameraEntry` states the rule this follows: the cameras
of one recording share a ``(group, sequence)``, and the camera belongs in the
key.

``entries`` is a union of two lists rather than a list of a union. One scope
addresses entries or camera-entries. A mixed list matches neither member and is
refused, because a pair means every camera of an entry and a triple means one of
them, and a selection holding both says nothing about whether the pair includes
the camera the triple names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar, Literal, Self, TypeIs

from pydantic import ConfigDict, field_validator, model_validator

from mosaic.core.entry import CameraEntry, Entry
from mosaic.core.strict_model import StrictModel

__all__ = [
    "SCOPE_PARAM_KEYS",
    "Scope",
    "ScopeCameraRule",
    "camera_grain_refusal",
    "camera_scope_refusal",
    "empty_selector_refusal",
    "scope_in_params_refusal",
]


type ScopeCameraRule = Literal["narrows", "refuses"]
"""What one op does with a scope that names cameras.

- ``"narrows"``: the op reads :attr:`Scope.cameras` and covers only the named
  cameras.
- ``"refuses"``: the op does not read the camera of a scope and refuses a
  camera-addressed one.
"""


def _is_camera_grain(
    entries: list[Entry] | list[CameraEntry],
) -> TypeIs[list[CameraEntry]]:
    """Whether *entries* holds ``(group, sequence, camera)`` triples.

    A pydantic union already refused a list mixing the two grains. The first
    element already states the grain of every element.
    """
    return bool(entries) and len(entries[0]) == 3


def _deduplicate[T: tuple[str, ...]](items: list[T]) -> list[T]:
    """Collapse a repeated item, keeping the order it first appeared in."""
    seen: set[T] = set()
    unique: list[T] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


class Scope(StrictModel):
    """The entries a run covers, as the caller named them.

    Attributes:
        entries: The entries to cover, as ``(group, sequence)`` pairs or
            ``(group, sequence, camera)`` triples. Excludes *groups* and
            *sequences*. An empty list names no entry, which is not the same as
            naming none at all.
        groups: Cover every sequence in these groups. Combines with *sequences*
            as a cross product.
        sequences: Cover this sequence name in every group.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    entries: list[Entry] | list[CameraEntry] | None = None
    groups: list[str] | None = None
    sequences: list[str] | None = None

    @field_validator("entries")
    @classmethod
    def _deduplicate_entries(
        cls, entries: list[Entry] | list[CameraEntry] | None
    ) -> list[Entry] | list[CameraEntry] | None:
        """Collapse a repeated entry, keeping the order the caller gave.

        A duplicate names one entry twice rather than covering more. An
        identity payload sorts its members and does not collapse them. Collapsing
        here keeps one run's name independent of how many times a caller repeated
        an entry.
        """
        if entries is None:
            return None
        # Both arms call the same function on the same value, and still cannot
        # collapse into one call outside the branch. ``entries`` has the static
        # type ``list[Entry] | list[CameraEntry]``, a union of two list types.
        # ``_deduplicate`` is generic over one list type at a time. Each branch
        # binds its type parameter to ``Entry`` or to ``CameraEntry`` instead of
        # to their union. Widening ``_deduplicate``'s parameter to
        # ``Sequence[T]`` to admit the union in one call binds its type
        # parameter to ``Entry | CameraEntry`` instead. The resulting
        # ``list[Entry | CameraEntry]`` does not satisfy the declared
        # ``list[Entry] | list[CameraEntry]`` return type.
        if _is_camera_grain(entries):
            return _deduplicate(entries)
        return _deduplicate(entries)

    @model_validator(mode="after")
    def _entries_exclude_the_pair(self) -> Self:
        """Refuse ``entries`` given together with ``groups`` or ``sequences``.

        The three used to intersect, which narrowed an enumeration the caller
        had already written out. Two ways to say one thing, and the narrower
        one is what ``entries`` alone already says.

        Presence decides it, not truthiness. An empty ``entries`` list names no
        entry, which is a statement rather than an omission, and it excludes the
        pair as a populated one does.

        Only the selectors the caller gave are named. Naming all three
        regardless tells a caller to drop one they never wrote.

        Raises:
            ValueError: *entries* was given beside *groups* or *sequences*.
        """
        if self.entries is None:
            return self
        also = [
            name
            for name, value in (("groups", self.groups), ("sequences", self.sequences))
            if value is not None
        ]
        if not also:
            return self
        joined = " and ".join(also)
        refusal = (
            f"entries names the exact entries to cover and cannot be combined "
            f"with {joined}. Give entries alone, or give {joined} alone and "
            f"let the index enumerate them."
        )
        raise ValueError(refusal)

    @property
    def is_unset(self) -> bool:
        """Whether the caller named no selector at all.

        Distinct from a selector that names nothing. ``Scope()`` covers every
        indexed entry. ``Scope(entries=[])`` and ``Scope(groups=["absent"])``
        cover none. An op that refuses an unscoped run needs to tell them
        apart, and a resolved entry count cannot.
        """
        return self.entries is None and self.groups is None and self.sequences is None

    @property
    def addresses_cameras(self) -> bool:
        """Whether ``entries`` holds ``(group, sequence, camera)`` triples."""
        return self.entries is not None and _is_camera_grain(self.entries)

    @property
    def cameras(self) -> set[str]:
        """The cameras a camera-addressed selector narrows to.

        Empty where the selector names pairs or nothing, which both mean every
        camera of every entry named. The one op that reads a camera filters its
        rows by this set. Naming two cameras of one entry narrows to those
        two without changing the entry count an arity declaration is
        checked against.
        """
        if self.entries is None or not _is_camera_grain(self.entries):
            return set()
        return {entry[2] for entry in self.entries}

    @property
    def entry_pairs(self) -> set[Entry] | None:
        """The ``(group, sequence)`` pairs ``entries`` names, or ``None``.

        A camera-addressed selector reduces to its pairs. Every index whose row
        is keyed without a camera narrows on these, and there are enough of
        them -- the tracks index, each feature index, the labels index, a
        feature manifest -- that the reduction belongs here instead of at each
        one.

        ``None`` where ``entries`` is unset, which keeps the empty selection
        (a set naming no entry) distinct from the absent one.
        """
        if self.entries is None:
            return None
        return {(entry[0], entry[1]) for entry in self.entries}

    def selects(self, entry: Entry) -> bool:
        """Return whether this selector names *entry*, an index aside.

        ``entries`` names its pairs, and a camera-addressed one names the pair of
        each camera. ``groups`` and ``sequences`` name their cross product, and
        an unset one names every value. A caller that tests many entries takes
        :meth:`selecting` once instead, because this builds the pairs each time.

        Args:
            entry: The ``(group, sequence)`` pair to test.

        Returns:
            Whether the selector names *entry*.
        """
        return self.selecting()(entry)

    def selecting(self) -> Callable[[Entry], bool]:
        """Return the test that :meth:`selects` applies, built once for many entries."""
        pairs = self.entry_pairs
        if pairs is not None:
            return pairs.__contains__
        groups = None if self.groups is None else frozenset(self.groups)
        sequences = None if self.sequences is None else frozenset(self.sequences)

        def selected(entry: Entry) -> bool:
            group, sequence = entry
            return (groups is None or group in groups) and (
                sequences is None or sequence in sequences
            )

        return selected

    def overlaps(self, other: Scope) -> bool:
        """Return whether some entry is selected by this selector and by *other*.

        The selectors alone decide it, without an index. An entry that both
        name counts whether or not an index contains it. A camera-addressed
        selector counts as its ``(group, sequence)`` pairs. Two selectors
        naming different cameras of one entry overlap. A selector that names
        an empty set of entries overlaps none, itself included.

        Args:
            other: The selector to compare with.

        Returns:
            Whether an entry exists that both selectors name.
        """
        mine, theirs = self.entry_pairs, other.entry_pairs
        if mine is not None and theirs is not None:
            return not mine.isdisjoint(theirs)
        if mine is not None:
            selected = other.selecting()
            return any(selected(entry) for entry in mine)
        if theirs is not None:
            selected = self.selecting()
            return any(selected(entry) for entry in theirs)
        return _names_meet(self.groups, other.groups) and _names_meet(
            self.sequences, other.sequences
        )


def _names_meet(first: list[str] | None, second: list[str] | None) -> bool:
    """Return whether two ``groups`` or two ``sequences`` lists share a name.

    ``None`` names every value, and an empty list names none.
    """
    if first is None:
        return second is None or bool(second)
    if second is None:
        return bool(first)
    return not set(first).isdisjoint(second)


SCOPE_PARAM_KEYS = frozenset(Scope.model_fields)
"""The selector field names, refused inside a params mapping.

No feature and no op declares a field under any of these names. A run accepting
one would take a narrowing its own model never validated, and a caller naming a
scope there has named it somewhere the model never reads.

Derived from the model so that a fourth selector is covered the day it is
declared. Both command lines that refuse it -- ``mosaic run`` and
``mosaic-queue submit`` -- read it from here.
"""


def scope_in_params_refusal(params: Mapping[str, object], *, prefix: str = "") -> str:
    """Why *params* names a scope it may not, or ``""`` when it names settings alone.

    A feature's or an op's model validates a params mapping, and none of them
    declares a field under a selector name. A scope belongs to the attempt and
    arrives through the selector the caller states beside it.

    Every offending key is named, and each is answered with the name that
    replaces it. Reporting the first alone sends a caller round the loop once per
    key, and each round costs a scheduled job.

    Args:
        params: The mapping as the caller wrote it.
        prefix: Prepended to each name. ``"--"`` for a command line.

    Returns:
        The refusal, or ``""`` where *params* names settings alone.
    """
    named = sorted(SCOPE_PARAM_KEYS & set(params))
    if not named:
        return ""
    listed = ", ".join(named)
    flags = ", ".join(f"{prefix}{key}" for key in named)
    return (
        f"{prefix}params names the scope key(s) {listed}, which no feature and "
        f"no op declares. Name the scope with {flags} instead, and leave "
        f"{prefix}params to the settings the model validates."
    )


def empty_selector_refusal(scope: Scope) -> str:
    """Why a run may not take *scope*, or ``""`` where no list of it is empty.

    An explicitly empty selector names no entry on every input, and the run
    would compute nothing. A caller who names nothing almost certainly meant
    every sequence.

    Args:
        scope: The selector a caller sent.

    Returns:
        The refusal, or ``""``.
    """
    for name, narrowing in (
        ("groups", scope.groups),
        ("sequences", scope.sequences),
        ("entries", scope.entries),
    ):
        if narrowing is not None and not narrowing:
            return (
                f"Scope({name}=[]) selects nothing, so the run would compute "
                f"nothing. Omit the scope to mean every sequence."
            )
    return ""


def camera_grain_refusal(scope: Scope | None) -> str:
    """Why *scope* may not narrow to a camera, or ``""`` where it does not.

    mosaic-queue's ``RunSpec`` reads this sentence, as does a recipe planned,
    submitted or run with a camera-addressed scope, because a graph's entries
    are ``(group, sequence)`` pairs. An op or a feature run states the rule with
    :func:`camera_scope_refusal`, from what it declares to do with a camera.

    The sentence is audience-neutral. A caller reaching it is a command line, a
    queue building an argv, or a control plane constructing a spec in Python,
    and it names the axis instead of a flag.

    Args:
        scope: The selector a caller sent, or ``None`` where none was given.

    Returns:
        The refusal, or ``""`` where the selector names no camera.
    """
    if scope is None or not scope.addresses_cameras:
        return ""
    named = sorted(scope.cameras)
    noun = "camera" if len(named) == 1 else "cameras"
    listed = ", ".join(named)
    return (
        f"This scope narrows to the {noun} {listed}, which a submitted run "
        f"cannot honor. Name the entry without a camera. Only export-store "
        f"reads the camera axis of a scope. A tracker or infer-* op takes its "
        f"camera as a parameter."
    )


def camera_scope_refusal(
    name: str, scope: Scope | None, scope_camera: ScopeCameraRule
) -> str:
    """Why the step *name* may not take *scope*, or ``""`` where it may.

    Args:
        name: The op kind or feature name, or what the command line scopes.
        scope: The selector a caller sent, or ``None`` where none was given.
        scope_camera: What the step does with a scope that names cameras.

    Returns:
        The refusal, or ``""`` where the selector names no camera or the step
        narrows to it.
    """
    if scope is None or not scope.addresses_cameras or scope_camera == "narrows":
        return ""
    named = sorted(scope.cameras)
    noun = "camera" if len(named) == 1 else "cameras"
    listed = ", ".join(named)
    return (
        f"This scope narrows to the {noun} {listed}, and {name} does not read "
        f"the camera of a scope. Name the entry as (group, sequence). A tracker "
        f"or infer-* op takes the camera in its `camera` param, and a feature "
        f"reads one camera through the tracks variant that `tracks_run_id` names."
    )
