"""An ethogram on its own, and the file that carries it between databases.

A control plane's database owns its ethograms. This module is the format one is
handed over in: its behaviors with their colors and shortcut keys, the sets they are
grouped in, its modifiers and timeline events, and the rules that say which
behaviors exclude each other.

**Names, not ids.** A behavior refers to its set by name, and a rule or a pair to
what it is about. An id has no meaning in another database. Names are unique within
their list without regard to case, and a reference spells the name exactly. The
events of a scoring keep their ids, in the format of
:mod:`~mosaic.core.annotations.behavior_events`.

**Order is display order** for sets, behaviors, modifiers and timeline events. Pairs
and set pair rules have no order of their own, so the definition holds them in one.

**Which behaviors exclude each other.** Two behaviors of one type follow one rule:
two in no set are ``per_pair``, a member and a behavior in no set follow the set's
``with_unset``, two members of a set its ``within``, and members of two sets the
rule stated for the two, or ``free`` without one. Under ``per_pair`` they are
exclusive when the pair is listed. A type whose ``all_exclusive`` is on makes every
two of its behaviors exclusive, and holds no pair and no set pair rule.

**A contradiction is refused when the definition is built**, so writing and reading
share one check.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Final, Literal

from pydantic import ConfigDict, Field

from mosaic.core.annotations.behavior_events import CategoryScope, CategoryType
from mosaic.core.annotations.versioned_file import read_versioned_file
from mosaic.core.json_value import JsonValue
from mosaic.core.strict_model import StrictModel
from mosaic.core.typed_attribute import TypedAttributeType, validate_constraints

__all__ = [
    "ETHOGRAM_FORMAT",
    "ETHOGRAM_VERSION",
    "EthogramBehavior",
    "EthogramDefinition",
    "EthogramModifier",
    "EthogramSet",
    "EthogramTimelineEvent",
    "ExclusivityRule",
    "PerType",
    "SetPairRule",
    "ethogram_file_payload",
    "read_ethogram_file",
]

ETHOGRAM_FORMAT: Final = "mosaic-ethogram"
"""The ``format`` every file of this kind declares."""

ETHOGRAM_VERSION: Final = 1
"""The newest version this module reads and the one it writes."""

type ExclusivityRule = Literal["exclusive", "free", "per_pair"]
"""Whether two behaviors exclude each other: always, never, or when listed as a pair."""

_BEHAVIOR_TYPES: Final[tuple[CategoryType, ...]] = ("interval", "point")


@dataclass(frozen=True, slots=True)
class PerType[T]:
    """One value for each behavior type.

    Attributes:
        interval: The value for behaviors with a duration.
        point: The value for behaviors at one frame.
    """

    interval: T
    point: T

    def of(self, behavior_type: CategoryType) -> T:
        """The value for *behavior_type*."""
        return self.interval if behavior_type == "interval" else self.point


@dataclass(frozen=True, slots=True)
class EthogramSet:
    """A named group of behaviors, with its rules.

    Attributes:
        name: What it is called.
        description: What it is for, or ``None``.
        shortcut: The key that selects it, or ``None``.
        within: The rule between two of its behaviors, by behavior type.
        with_unset: The rule between one of its behaviors and one in no set.
    """

    name: str
    description: str | None
    shortcut: str | None
    within: PerType[ExclusivityRule]
    with_unset: PerType[ExclusivityRule]


@dataclass(frozen=True, slots=True)
class EthogramBehavior:
    """One behavior.

    Attributes:
        name: What it is called.
        description: How it is recognized, or ``None``.
        type: ``"interval"`` for a behavior with a duration, ``"point"`` for one
            that happens at a frame.
        scope: ``"individual"`` for a behavior of one individual, ``"directed"``
            for one an individual does to a partner, ``"symmetrical"`` for one
            that holds between two individuals alike.
        set: The name of the set it is in, or ``None``.
        color: The color it is drawn in.
        shortcut: The key that scores it, or ``None``.
    """

    name: str
    description: str | None
    type: CategoryType
    scope: CategoryScope
    set: str | None
    color: str
    shortcut: str | None


@dataclass(frozen=True, slots=True)
class EthogramModifier:
    """One typed attribute that a scored behavior can carry.

    Attributes:
        name: What it is called.
        description: What it records, or ``None``.
        type: The attribute's type, one of the typed attribute grammar's six.
        type_constraints: What the type allows, such as a categorical's options.
    """

    name: str
    description: str | None
    type: TypedAttributeType
    type_constraints: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class EthogramTimelineEvent:
    """One typed attribute scored on a sequence's timeline, without an individual.

    Attributes:
        name: What it is called.
        description: What it records, or ``None``.
        event_type: ``"interval"`` or ``"point"``, as for a behavior.
        type: The type of the value it carries.
        type_constraints: What the type allows.
        color: The color it is drawn in.
        shortcut: The key that scores it, or ``None``.
    """

    name: str
    description: str | None
    event_type: CategoryType
    type: TypedAttributeType
    type_constraints: Mapping[str, JsonValue]
    color: str
    shortcut: str | None


@dataclass(frozen=True, slots=True)
class SetPairRule:
    """The rule between the behaviors of two sets, for one behavior type.

    Attributes:
        sets: The names of the two sets.
        type: The behavior type it holds for.
        rule: The rule.
    """

    sets: tuple[str, str]
    type: CategoryType
    rule: ExclusivityRule


@dataclass(frozen=True, slots=True)
class EthogramDefinition:
    """A whole ethogram.

    A ``free`` set pair rule says what its absence says and is dropped. Pairs and set
    pair rules are held in display order, whatever order they are given in.

    Attributes:
        name: What it is called.
        description: What it is for, or ``None``.
        all_exclusive: Whether every two behaviors of a type are exclusive.
        sets: Its behavior sets, in display order.
        behaviors: Its behaviors, in display order.
        modifiers: Its modifiers, in display order.
        timeline_events: Its timeline events, in display order.
        set_pair_rules: The rules between two sets that are not ``free``.
        exclusive_pairs: The names of each two behaviors marked exclusive. A
            directed or symmetrical behavior may be paired with itself.

    Raises:
        ValueError: The ethogram contradicts itself. The message names what does.
    """

    name: str
    description: str | None
    all_exclusive: PerType[bool]
    sets: tuple[EthogramSet, ...]
    behaviors: tuple[EthogramBehavior, ...]
    modifiers: tuple[EthogramModifier, ...]
    timeline_events: tuple[EthogramTimelineEvent, ...]
    set_pair_rules: tuple[SetPairRule, ...]
    exclusive_pairs: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        """Refuse a contradiction, and hold the unordered parts in one order."""
        if not self.name.strip():
            msg = "the ethogram has a blank name"
            raise ValueError(msg)
        _check_names("set", [item.name for item in self.sets])
        _check_names("behavior", [item.name for item in self.behaviors])
        _check_names("modifier", [item.name for item in self.modifiers])
        _check_names("timeline event", [item.name for item in self.timeline_events])
        scored = (
            *(("behavior", item) for item in self.behaviors),
            *(("timeline event", item) for item in self.timeline_events),
        )
        for kind, item in scored:
            if not item.color.strip():
                msg = f"the {kind} {item.name!r} has a blank color"
                raise ValueError(msg)
        _check_shortcuts(("set", item.name, item.shortcut) for item in self.sets)
        _check_shortcuts((kind, item.name, item.shortcut) for kind, item in scored)
        modifiers = tuple(_with_own_constraints("modifier", m) for m in self.modifiers)
        timeline_events = tuple(
            _with_own_constraints("timeline event", e) for e in self.timeline_events
        )
        object.__setattr__(self, "modifiers", modifiers)
        object.__setattr__(self, "timeline_events", timeline_events)
        self._check_sets()
        set_pair_rules = self._ordered_set_pair_rules()
        object.__setattr__(self, "set_pair_rules", set_pair_rules)
        object.__setattr__(self, "exclusive_pairs", self._ordered_pairs())

    def _check_sets(self) -> None:
        names = {item.name for item in self.sets}
        for behavior in self.behaviors:
            if behavior.set is not None and behavior.set not in names:
                msg = (
                    f"behavior {behavior.name!r} is in the set {behavior.set!r}, "
                    "which the ethogram does not declare"
                )
                raise ValueError(msg)
        for behavior_type in _BEHAVIOR_TYPES:
            if not self.all_exclusive.of(behavior_type):
                continue
            for item in self.sets:
                for field, rules in (
                    ("within", item.within),
                    ("with_unset", item.with_unset),
                ):
                    if rules.of(behavior_type) != "exclusive":
                        msg = (
                            f"set {item.name!r} has the {field} rule "
                            f"{rules.of(behavior_type)!r} for {behavior_type} "
                            "behaviors, which all_exclusive makes exclusive"
                        )
                        raise ValueError(msg)

    def _ordered_set_pair_rules(self) -> tuple[SetPairRule, ...]:
        """The set pair rules that are not ``free``, checked and in display order."""
        order = {item.name: position for position, item in enumerate(self.sets)}
        found: dict[tuple[int, int, int], SetPairRule] = {}
        for rule in self.set_pair_rules:
            first, second = rule.sets
            where = f"the {rule.type} rule between the sets {first!r} and {second!r}"
            for name in rule.sets:
                if name not in order:
                    msg = f"{where} names {name!r}, which the ethogram does not declare"
                    raise ValueError(msg)
            if first == second:
                msg = f"{where} pairs a set with itself"
                raise ValueError(msg)
            if self.all_exclusive.of(rule.type):
                msg = f"{where} is stated although all_exclusive is on for the type"
                raise ValueError(msg)
            if order[first] > order[second]:
                first, second = second, first
            key = (order[first], order[second], _BEHAVIOR_TYPES.index(rule.type))
            if key in found:
                msg = (
                    f"the {rule.type} rule between the sets {first!r} and "
                    f"{second!r} is stated twice"
                )
                raise ValueError(msg)
            found[key] = SetPairRule((first, second), rule.type, rule.rule)
        return tuple(found[key] for key in sorted(found) if found[key].rule != "free")

    def _ordered_pairs(self) -> tuple[tuple[str, str], ...]:
        """The exclusive pairs, checked and in display order.

        Reads the set pair rules, which are ordered before.
        """
        order = {item.name: position for position, item in enumerate(self.behaviors)}
        found: set[tuple[int, int]] = set()
        for pair in self.exclusive_pairs:
            where = f"the exclusive pair {pair[0]!r} and {pair[1]!r}"
            for name in pair:
                if name not in order:
                    msg = f"{where} names {name!r}, which the ethogram does not declare"
                    raise ValueError(msg)
            low, high = sorted((order[pair[0]], order[pair[1]]))
            self._check_pair(where, self.behaviors[low], self.behaviors[high])
            if (low, high) in found:
                msg = (
                    f"the exclusive pair {self.behaviors[low].name!r} and "
                    f"{self.behaviors[high].name!r} is listed twice"
                )
                raise ValueError(msg)
            found.add((low, high))
        return tuple(
            (self.behaviors[low].name, self.behaviors[high].name)
            for low, high in sorted(found)
        )

    def _check_pair(
        self, where: str, first: EthogramBehavior, second: EthogramBehavior
    ) -> None:
        if first.type != second.type:
            msg = f"{where} is of two types, {first.type} and {second.type}"
            raise ValueError(msg)
        if first.name == second.name and first.scope == "individual":
            msg = f"{where} pairs a behavior of one individual with itself"
            raise ValueError(msg)
        if self.all_exclusive.of(first.type):
            msg = f"{where} is listed although all_exclusive is on for the type"
            raise ValueError(msg)
        rule = self._rule_between(first, second)
        if rule != "per_pair":
            msg = f"{where} is listed, but the rule for the two is {rule}"
            raise ValueError(msg)

    def _rule_between(
        self, first: EthogramBehavior, second: EthogramBehavior
    ) -> ExclusivityRule:
        """The rule that the sets of two behaviors of one type give the two."""
        sets = {item.name: item for item in self.sets}
        match first.set, second.set:
            case None, None:
                return "per_pair"
            case str() as name, None:
                return sets[name].with_unset.of(first.type)
            case None, str() as name:
                return sets[name].with_unset.of(first.type)
            case str() as name, str() as other if name == other:
                return sets[name].within.of(first.type)
            case _:
                named = {first.set, second.set}
                for rule in self.set_pair_rules:
                    if set(rule.sets) == named and rule.type == first.type:
                        return rule.rule
                return "free"


def _check_names(kind: str, names: Sequence[str]) -> None:
    """Refuse a blank name, and one that repeats another without regard to case."""
    seen: set[str] = set()
    for name in names:
        if not name.strip():
            msg = f"a {kind} has a blank name"
            raise ValueError(msg)
        folded = name.casefold()
        if folded in seen:
            msg = f"the {kind} name {name!r} is used twice, compared without case"
            raise ValueError(msg)
        seen.add(folded)


def _check_shortcuts(items: Iterable[tuple[str, str, str | None]]) -> None:
    """Refuse a shortcut that is not one character, and one that two *items* share.

    Args:
        items: The kind, name and shortcut of each item.
    """
    owners: dict[str, str] = {}
    for kind, name, shortcut in items:
        if shortcut is None:
            continue
        owner = f"the {kind} {name!r}"
        if len(shortcut) != 1:
            msg = f"{owner} has the shortcut {shortcut!r}, which is not one character"
            raise ValueError(msg)
        if shortcut in owners:
            msg = f"the shortcut {shortcut!r} is used by {owners[shortcut]} and {owner}"
            raise ValueError(msg)
        owners[shortcut] = owner


def _with_own_constraints[ItemT: (EthogramModifier, EthogramTimelineEvent)](
    kind: str, item: ItemT
) -> ItemT:
    """*item* with checked constraints that no caller holds, in one form.

    A bound of a ``float`` attribute becomes a float, and a negative zero becomes
    zero, so that equal bounds are written alike.
    """
    constraints = copy.deepcopy(dict(item.type_constraints))
    try:
        validate_constraints(item.type, constraints)
        if item.type == "float":
            for key, bound in constraints.items():
                if isinstance(bound, (int, float)):
                    constraints[key] = float(bound) + 0.0
    except (ValueError, OverflowError) as exc:
        msg = f"the {kind} {item.name!r}: {exc}"
        raise ValueError(msg) from exc
    return replace(item, type_constraints=constraints)


# --- Writing ---------------------------------------------------------------------


def ethogram_file_payload(ethogram: EthogramDefinition) -> bytes:
    """The bytes of *ethogram*'s file: indented UTF-8 JSON, the same for equal ones."""
    text = json.dumps(
        _document(ethogram), indent=2, ensure_ascii=False, allow_nan=False
    )
    return f"{text}\n".encode()


def _document(ethogram: EthogramDefinition) -> dict[str, JsonValue]:
    return {
        "format": ETHOGRAM_FORMAT,
        "version": ETHOGRAM_VERSION,
        "name": ethogram.name,
        "description": ethogram.description,
        "all_exclusive": {
            "interval": ethogram.all_exclusive.interval,
            "point": ethogram.all_exclusive.point,
        },
        "sets": [
            {
                "name": item.name,
                "description": item.description,
                "shortcut": item.shortcut,
                "within": _rules_document(item.within),
                "with_unset": _rules_document(item.with_unset),
            }
            for item in ethogram.sets
        ],
        "behaviors": [
            {
                "name": item.name,
                "description": item.description,
                "type": item.type,
                "scope": item.scope,
                "set": item.set,
                "color": item.color,
                "shortcut": item.shortcut,
            }
            for item in ethogram.behaviors
        ],
        "modifiers": [
            {
                "name": item.name,
                "description": item.description,
                "type": item.type,
                "type_constraints": _sorted_constraints(item.type_constraints),
            }
            for item in ethogram.modifiers
        ],
        "timeline_events": [
            {
                "name": item.name,
                "description": item.description,
                "event_type": item.event_type,
                "type": item.type,
                "type_constraints": _sorted_constraints(item.type_constraints),
                "color": item.color,
                "shortcut": item.shortcut,
            }
            for item in ethogram.timeline_events
        ],
        "set_pair_rules": [
            {"sets": list(item.sets), "type": item.type, "rule": item.rule}
            for item in ethogram.set_pair_rules
        ],
        "exclusive_pairs": [list(pair) for pair in ethogram.exclusive_pairs],
    }


def _rules_document(rules: PerType[ExclusivityRule]) -> dict[str, JsonValue]:
    return {"interval": rules.interval, "point": rules.point}


def _sorted_constraints(constraints: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {key: constraints[key] for key in sorted(constraints)}


# --- Reading ---------------------------------------------------------------------


class _Record(StrictModel):
    """A record of the file. Every key is required, and no value is converted."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", strict=True)


class _SwitchesRecord(_Record):
    """The ``all_exclusive`` switches as the file holds them."""

    interval: bool = Field(description="Whether every two intervals are exclusive.")
    point: bool = Field(description="Whether every two points are exclusive.")


class _RulesRecord(_Record):
    """One rule per behavior type as the file holds it."""

    interval: ExclusivityRule = Field(description="The rule for interval behaviors.")
    point: ExclusivityRule = Field(description="The rule for point behaviors.")

    def per_type(self) -> PerType[ExclusivityRule]:
        """The rules as the definition holds them."""
        return PerType(interval=self.interval, point=self.point)


class _SetRecord(_Record):
    """A behavior set as the file holds it."""

    name: str = Field(description="What the set is called.")
    description: str | None = Field(description="What it is for, or null.")
    shortcut: str | None = Field(description="The key that selects it, or null.")
    within: _RulesRecord = Field(description="The rule between two of its behaviors.")
    with_unset: _RulesRecord = Field(
        description="The rule between one of its behaviors and one in no set."
    )


class _BehaviorRecord(_Record):
    """A behavior as the file holds it."""

    name: str = Field(description="What the behavior is called.")
    description: str | None = Field(description="How it is recognized, or null.")
    type: CategoryType = Field(
        description="interval for a behavior with a duration, point for one at a frame."
    )
    scope: CategoryScope = Field(
        description="individual, directed to a partner, or symmetrical between two."
    )
    set: str | None = Field(description="The name of the set it is in, or null.")
    color: str = Field(description="The color it is drawn in.")
    shortcut: str | None = Field(description="The key that scores it, or null.")


class _ModifierRecord(_Record):
    """A modifier as the file holds it."""

    name: str = Field(description="What the modifier is called.")
    description: str | None = Field(description="What it records, or null.")
    type: TypedAttributeType = Field(
        description="The attribute's type: label, text, int, float, bool or categorical."
    )
    type_constraints: dict[str, JsonValue] = Field(
        description="What the type allows, such as a categorical's options."
    )


class _TimelineEventRecord(_Record):
    """A timeline event as the file holds it."""

    name: str = Field(description="What the timeline event is called.")
    description: str | None = Field(description="What it records, or null.")
    event_type: CategoryType = Field(
        description="interval for an event with a duration, point for one at a frame."
    )
    type: TypedAttributeType = Field(description="The type of the value it carries.")
    type_constraints: dict[str, JsonValue] = Field(description="What the type allows.")
    color: str = Field(description="The color it is drawn in.")
    shortcut: str | None = Field(description="The key that scores it, or null.")


class _SetPairRuleRecord(_Record):
    """A rule between two sets as the file holds it."""

    sets: tuple[str, str] = Field(description="The names of the two sets.")
    type: CategoryType = Field(description="The behavior type it holds for.")
    rule: ExclusivityRule = Field(description="The rule.")


class _EthogramFile(_Record):
    """A ``mosaic-ethogram`` file."""

    format: Literal["mosaic-ethogram"] = Field(description="Always mosaic-ethogram.")
    version: Literal[1] = Field(description="The format version, 1.")
    name: str = Field(description="What the ethogram is called.")
    description: str | None = Field(description="What it is for, or null.")
    all_exclusive: _SwitchesRecord = Field(
        description="Whether every two behaviors of a type are exclusive."
    )
    sets: list[_SetRecord] = Field(description="Its behavior sets, in display order.")
    behaviors: list[_BehaviorRecord] = Field(
        description="Its behaviors, in display order."
    )
    modifiers: list[_ModifierRecord] = Field(
        description="Its modifiers, in display order."
    )
    timeline_events: list[_TimelineEventRecord] = Field(
        description="Its timeline events, in display order."
    )
    set_pair_rules: list[_SetPairRuleRecord] = Field(
        description="The rules between two sets. Two sets without one are free."
    )
    exclusive_pairs: list[tuple[str, str]] = Field(
        description="The names of each two behaviors marked exclusive."
    )


def read_ethogram_file(path: str | Path | bytes) -> EthogramDefinition:
    """Read a file :func:`ethogram_file_payload` wrote, or the bytes it returned.

    Args:
        path: The file, or the payload's bytes, which a message names "the payload".

    Raises:
        ValueError: The file is not this format, is a newer version of it than this
            mosaic reads, or holds an ethogram that contradicts itself. The message
            names *path*.
    """
    parsed = read_versioned_file(
        path if isinstance(path, bytes) else Path(path),
        _EthogramFile,
        format_name=ETHOGRAM_FORMAT,
        newest_version=ETHOGRAM_VERSION,
    )
    try:
        return _definition(parsed)
    except ValueError as exc:
        where = "the payload" if isinstance(path, bytes) else str(path)
        msg = f"{where} holds an ethogram that is refused: {exc}"
        raise ValueError(msg) from exc


def _definition(parsed: _EthogramFile) -> EthogramDefinition:
    return EthogramDefinition(
        name=parsed.name,
        description=parsed.description,
        all_exclusive=PerType(
            interval=parsed.all_exclusive.interval, point=parsed.all_exclusive.point
        ),
        sets=tuple(
            EthogramSet(
                name=item.name,
                description=item.description,
                shortcut=item.shortcut,
                within=item.within.per_type(),
                with_unset=item.with_unset.per_type(),
            )
            for item in parsed.sets
        ),
        behaviors=tuple(
            EthogramBehavior(
                name=item.name,
                description=item.description,
                type=item.type,
                scope=item.scope,
                set=item.set,
                color=item.color,
                shortcut=item.shortcut,
            )
            for item in parsed.behaviors
        ),
        modifiers=tuple(
            EthogramModifier(
                name=item.name,
                description=item.description,
                type=item.type,
                type_constraints=item.type_constraints,
            )
            for item in parsed.modifiers
        ),
        timeline_events=tuple(
            EthogramTimelineEvent(
                name=item.name,
                description=item.description,
                event_type=item.event_type,
                type=item.type,
                type_constraints=item.type_constraints,
                color=item.color,
                shortcut=item.shortcut,
            )
            for item in parsed.timeline_events
        ),
        set_pair_rules=tuple(
            SetPairRule(sets=item.sets, type=item.type, rule=item.rule)
            for item in parsed.set_pair_rules
        ),
        exclusive_pairs=tuple(parsed.exclusive_pairs),
    )
