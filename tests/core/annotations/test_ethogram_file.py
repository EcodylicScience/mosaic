"""An ethogram is saved as one readable file, and read back as the same ethogram.

The file carries an ethogram between databases, so it names behaviors and sets and
holds no id. These tests pin that what is written reads back equal, that one
ethogram has one form, and that an ethogram which contradicts itself is refused when
it is built and when it is read.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from mosaic.core.annotations.ethogram_file import (
    EthogramBehavior,
    EthogramDefinition,
    EthogramModifier,
    EthogramSet,
    EthogramTimelineEvent,
    ExclusivityRule,
    PerType,
    SetPairRule,
    ethogram_file_payload,
    read_ethogram_file,
)
from mosaic.core.annotations.behavior_events import CategoryScope, CategoryType
from mosaic.core.json_value import JsonValue

EXAMPLE = """{
  "format": "mosaic-ethogram",
  "version": 1,
  "name": "Mouse social",
  "description": null,
  "all_exclusive": {
    "interval": false,
    "point": false
  },
  "sets": [
    {
      "name": "Locomotion",
      "description": null,
      "shortcut": "1",
      "within": {
        "interval": "per_pair",
        "point": "free"
      },
      "with_unset": {
        "interval": "free",
        "point": "free"
      }
    }
  ],
  "behaviors": [
    {
      "name": "Chase",
      "description": null,
      "type": "interval",
      "scope": "directed",
      "set": "Locomotion",
      "color": "#cc3311",
      "shortcut": "c"
    }
  ],
  "modifiers": [
    {
      "name": "Intensity",
      "description": null,
      "type": "int",
      "type_constraints": {}
    }
  ],
  "timeline_events": [
    {
      "name": "Light on",
      "description": null,
      "event_type": "point",
      "type": "label",
      "type_constraints": {},
      "color": "#ddaa33",
      "shortcut": null
    }
  ],
  "set_pair_rules": [],
  "exclusive_pairs": [
    [
      "Chase",
      "Chase"
    ]
  ]
}
"""

FREE: PerType[ExclusivityRule] = PerType("free", "free")
PER_PAIR: PerType[ExclusivityRule] = PerType("per_pair", "per_pair")
EXCLUSIVE: PerType[ExclusivityRule] = PerType("exclusive", "exclusive")


def _set(
    name: str,
    *,
    shortcut: str | None = None,
    within: PerType[ExclusivityRule] = PER_PAIR,
    with_unset: PerType[ExclusivityRule] = FREE,
) -> EthogramSet:
    return EthogramSet(
        name=name,
        description=None,
        shortcut=shortcut,
        within=within,
        with_unset=with_unset,
    )


def _behavior(
    name: str,
    *,
    type: CategoryType = "interval",
    scope: CategoryScope = "individual",
    set: str | None = None,
    color: str = "#123456",
    shortcut: str | None = None,
) -> EthogramBehavior:
    return EthogramBehavior(
        name=name,
        description=None,
        type=type,
        scope=scope,
        set=set,
        color=color,
        shortcut=shortcut,
    )


def _event(
    name: str, *, color: str = "#654321", shortcut: str | None = None
) -> EthogramTimelineEvent:
    return EthogramTimelineEvent(
        name=name,
        description=None,
        event_type="point",
        type="label",
        type_constraints={},
        color=color,
        shortcut=shortcut,
    )


def _modifier(name: str) -> EthogramModifier:
    return EthogramModifier(
        name=name, description=None, type="bool", type_constraints={}
    )


def _full() -> EthogramDefinition:
    return EthogramDefinition(
        name="M\u00e4use",
        description="Two mice in an open field",
        all_exclusive=PerType(interval=False, point=False),
        sets=(
            _set("Posture", shortcut="2"),
            replace(_set("Contact", shortcut="1"), description="Touching"),
        ),
        behaviors=(
            _behavior("Rear", set="Posture", shortcut="r"),
            _behavior("Crouch", set="Posture"),
            replace(
                _behavior("Sniff", scope="directed", set="Contact", shortcut="s"),
                description="Nose to body",
            ),
            _behavior("Huddle", scope="symmetrical"),
            _behavior("Groom"),
            _behavior("Jump", type="point", set="Posture"),
        ),
        modifiers=(
            EthogramModifier(
                name="Side",
                description="Which side",
                type="categorical",
                type_constraints={"options": ["right", "left"]},
            ),
            EthogramModifier(
                name="Count",
                description=None,
                type="int",
                type_constraints={"max": 5, "min": 0},
            ),
        ),
        timeline_events=(_event("Light on", shortcut="l"), _event("Door")),
        set_pair_rules=(
            SetPairRule(sets=("Posture", "Contact"), type="interval", rule="per_pair"),
            SetPairRule(sets=("Posture", "Contact"), type="point", rule="exclusive"),
        ),
        exclusive_pairs=(
            ("Rear", "Crouch"),
            ("Rear", "Sniff"),
            ("Huddle", "Huddle"),
            ("Huddle", "Groom"),
        ),
    )


def _empty() -> EthogramDefinition:
    return EthogramDefinition(
        name="Empty",
        description=None,
        all_exclusive=PerType(interval=False, point=False),
        sets=(),
        behaviors=(),
        modifiers=(),
        timeline_events=(),
        set_pair_rules=(),
        exclusive_pairs=(),
    )


def _all_intervals_exclusive() -> EthogramDefinition:
    return replace(
        _empty(),
        all_exclusive=PerType(interval=True, point=False),
        sets=(
            _set(
                "A",
                within=PerType("exclusive", "free"),
                with_unset=PerType("exclusive", "free"),
            ),
            _set(
                "B",
                within=PerType("exclusive", "free"),
                with_unset=PerType("exclusive", "free"),
            ),
        ),
        behaviors=(_behavior("Rear"), _behavior("Groom")),
    )


# ------------------------------------------------------------- one ethogram, one form


def test_the_example_is_read_and_written_as_it_stands() -> None:
    ethogram = read_ethogram_file(EXAMPLE.encode())

    assert ethogram == EthogramDefinition(
        name="Mouse social",
        description=None,
        all_exclusive=PerType(interval=False, point=False),
        sets=(_set("Locomotion", shortcut="1", within=PerType("per_pair", "free")),),
        behaviors=(
            _behavior(
                "Chase",
                scope="directed",
                set="Locomotion",
                color="#cc3311",
                shortcut="c",
            ),
        ),
        modifiers=(
            EthogramModifier(
                name="Intensity", description=None, type="int", type_constraints={}
            ),
        ),
        timeline_events=(_event("Light on", color="#ddaa33"),),
        set_pair_rules=(),
        exclusive_pairs=(("Chase", "Chase"),),
    )
    assert ethogram_file_payload(ethogram).decode() == EXAMPLE


@pytest.mark.parametrize("build", [_full, _empty, _all_intervals_exclusive])
def test_an_ethogram_reads_back_as_the_one_that_was_written(
    tmp_path: Path, build: Callable[[], EthogramDefinition]
) -> None:
    ethogram = build()
    path = tmp_path / "ethogram.json"
    _ = path.write_bytes(ethogram_file_payload(ethogram))

    assert read_ethogram_file(path) == ethogram
    assert read_ethogram_file(str(path)) == ethogram


def test_text_outside_ascii_stays_readable_in_the_file() -> None:
    assert "M\u00e4use" in ethogram_file_payload(_full()).decode("utf-8")


def test_the_order_of_pairs_and_of_set_pair_rules_is_not_a_change() -> None:
    ethogram = _full()
    shuffled = replace(
        ethogram,
        set_pair_rules=tuple(
            replace(rule, sets=(rule.sets[1], rule.sets[0]))
            for rule in reversed(ethogram.set_pair_rules)
        ),
        exclusive_pairs=tuple(
            (second, first) for first, second in reversed(ethogram.exclusive_pairs)
        ),
    )

    assert shuffled == ethogram
    assert ethogram_file_payload(shuffled) == ethogram_file_payload(ethogram)


def test_the_order_of_constraint_keys_is_not_a_change() -> None:
    ethogram = _full()
    side, count = ethogram.modifiers
    reordered = replace(
        ethogram,
        modifiers=(side, replace(count, type_constraints={"min": 0, "max": 5})),
    )

    assert ethogram_file_payload(reordered) == ethogram_file_payload(ethogram)


def test_the_order_of_behaviors_and_options_is_kept() -> None:
    read = read_ethogram_file(ethogram_file_payload(_full()))

    assert [behavior.name for behavior in read.behaviors][:3] == [
        "Rear",
        "Crouch",
        "Sniff",
    ]
    assert read.modifiers[0].type_constraints == {"options": ["right", "left"]}


def test_a_free_set_pair_rule_is_the_same_as_none() -> None:
    ethogram = replace(_empty(), sets=(_set("A"), _set("B")))
    stated = replace(
        ethogram,
        set_pair_rules=(SetPairRule(sets=("A", "B"), type="interval", rule="free"),),
    )

    assert stated == ethogram


def test_a_change_to_the_constraints_given_does_not_reach_the_definition() -> None:
    options: list[JsonValue] = ["left", "right"]
    constraints: dict[str, JsonValue] = {"options": options}
    ethogram = replace(
        _empty(),
        modifiers=(EthogramModifier("Side", None, "categorical", constraints),),
        timeline_events=(
            replace(_event("Phase"), type="categorical", type_constraints=constraints),
        ),
    )
    before = ethogram_file_payload(ethogram)

    options.append("left")
    constraints["junk"] = 1

    assert ethogram_file_payload(ethogram) == before
    assert read_ethogram_file(before) == ethogram


@pytest.mark.parametrize(("bound", "equal"), [(1, 1.0), (0.0, -0.0)])
def test_equal_bounds_of_a_float_are_written_alike(bound: float, equal: float) -> None:
    def payload(low: float) -> bytes:
        modifier = EthogramModifier("Speed", None, "float", {"min": low})
        return ethogram_file_payload(replace(_empty(), modifiers=(modifier,)))

    assert payload(bound) == payload(equal)


# ------------------------------------------------------------------ which rule holds


def _two_types(
    *pairs: tuple[str, str],
    within: PerType[ExclusivityRule] = FREE,
    with_unset: PerType[ExclusivityRule] = FREE,
    between: PerType[ExclusivityRule] = FREE,
) -> EthogramDefinition:
    """Two sets with the same rules, each with an interval and a point behavior.

    ``Free i`` and ``Free p`` are in no set and come first in display order.
    """
    return replace(
        _empty(),
        sets=(
            _set("A", within=within, with_unset=with_unset),
            _set("B", within=within, with_unset=with_unset),
        ),
        behaviors=(
            _behavior("Free i"),
            _behavior("Free p", type="point"),
            _behavior("A1 i", set="A"),
            _behavior("A2 i", set="A"),
            _behavior("A1 p", type="point", set="A"),
            _behavior("A2 p", type="point", set="A"),
            _behavior("B i", set="B"),
            _behavior("B p", type="point", set="B"),
            _behavior("Late i"),
            _behavior("Late p", type="point"),
        ),
        set_pair_rules=(
            SetPairRule(("A", "B"), "interval", between.interval),
            SetPairRule(("A", "B"), "point", between.point),
        ),
        exclusive_pairs=pairs,
    )


INTERVAL_ONLY: PerType[ExclusivityRule] = PerType("per_pair", "exclusive")
POINT_ONLY: PerType[ExclusivityRule] = PerType("exclusive", "per_pair")

type BlockBuilder = Callable[
    [tuple[str, str], PerType[ExclusivityRule]], EthogramDefinition
]

BLOCKS: dict[str, tuple[BlockBuilder, tuple[str, str]]] = {
    "two members of a set": (
        lambda pair, rules: _two_types(pair, within=rules),
        ("A1", "A2"),
    ),
    "no set and a member": (
        lambda pair, rules: _two_types(pair, with_unset=rules),
        ("Free", "A1"),
    ),
    "a member and no set": (
        lambda pair, rules: _two_types(pair, with_unset=rules),
        ("A1", "Late"),
    ),
    "members of two sets": (
        lambda pair, rules: _two_types(pair, between=rules),
        ("A1", "B"),
    ),
}


@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize(
    ("suffix", "allowing", "refusing"),
    [("i", INTERVAL_ONLY, POINT_ONLY), ("p", POINT_ONLY, INTERVAL_ONLY)],
)
def test_a_pair_follows_the_rule_of_its_sets_and_its_type(
    block: str,
    suffix: str,
    allowing: PerType[ExclusivityRule],
    refusing: PerType[ExclusivityRule],
) -> None:
    build, (first, second) = BLOCKS[block]
    pair = (f"{first} {suffix}", f"{second} {suffix}")

    ethogram = build(pair, allowing)

    assert ethogram.exclusive_pairs == (pair,)
    assert read_ethogram_file(ethogram_file_payload(ethogram)) == ethogram
    with pytest.raises(ValueError, match="the rule for the two is exclusive"):
        _ = build(pair, refusing)


def test_all_exclusive_of_one_type_leaves_the_other_its_pairs_and_rules() -> None:
    rules: PerType[ExclusivityRule] = PerType("exclusive", "per_pair")
    point_rule = SetPairRule(("A", "B"), "point", "per_pair")
    ethogram = replace(
        _two_types(within=rules, with_unset=rules),
        all_exclusive=PerType(interval=True, point=False),
        set_pair_rules=(point_rule,),
        exclusive_pairs=(("A1 p", "B p"),),
    )

    assert ethogram.set_pair_rules == (point_rule,)
    assert ethogram.exclusive_pairs == (("A1 p", "B p"),)


# ------------------------------------------------------------------ what is allowed


def test_a_behavior_and_a_timeline_event_may_share_a_name() -> None:
    _ = replace(
        _empty(), behaviors=(_behavior("Door"),), timeline_events=(_event("Door"),)
    )


def test_a_set_and_a_behavior_may_share_a_shortcut() -> None:
    _ = replace(
        _empty(),
        sets=(_set("A", shortcut="1"),),
        behaviors=(_behavior("Rear", shortcut="1"),),
    )


# ------------------------------------------------------------------ what is refused


def _with_pairs(*pairs: tuple[str, str]) -> EthogramDefinition:
    return replace(
        _empty(),
        sets=(
            _set("A"),
            _set("B", within=EXCLUSIVE),
            _set("C", with_unset=EXCLUSIVE),
        ),
        behaviors=(
            _behavior("Rear", set="A"),
            _behavior("Crouch", set="A"),
            _behavior("Sniff", set="B"),
            _behavior("Lick", set="B"),
            _behavior("Run", set="C"),
            _behavior("Groom"),
            _behavior("Jump", type="point"),
        ),
        exclusive_pairs=pairs,
    )


def _with_set_rules(*rules: SetPairRule) -> EthogramDefinition:
    return replace(_empty(), sets=(_set("A"), _set("B")), set_pair_rules=rules)


REFUSED: dict[str, tuple[Callable[[], object], str]] = {
    "blank ethogram name": (lambda: replace(_empty(), name=" "), "the ethogram"),
    "blank behavior name": (
        lambda: replace(_empty(), behaviors=(_behavior(""),)),
        "behavior",
    ),
    "blank set name": (lambda: replace(_empty(), sets=(_set(""),)), "set"),
    "blank modifier name": (
        lambda: replace(_empty(), modifiers=(_modifier(""),)),
        "modifier",
    ),
    "blank event name": (
        lambda: replace(_empty(), timeline_events=(_event(""),)),
        "timeline event",
    ),
    "blank behavior color": (
        lambda: replace(_empty(), behaviors=(_behavior("Rear", color=""),)),
        "'Rear'.*color",
    ),
    "blank event color": (
        lambda: replace(_empty(), timeline_events=(_event("Door", color=""),)),
        "'Door'.*color",
    ),
    "long shortcut": (
        lambda: replace(_empty(), behaviors=(_behavior("Rear", shortcut="ab"),)),
        "'Rear'.*'ab'",
    ),
    "empty shortcut": (
        lambda: replace(_empty(), sets=(_set("A", shortcut=""),)),
        "'A'.*shortcut",
    ),
    "repeated behavior": (
        lambda: replace(_empty(), behaviors=(_behavior("Rear"), _behavior("rear"))),
        "behavior.*'rear'",
    ),
    "repeated set": (
        lambda: replace(_empty(), sets=(_set("A"), _set("a"))),
        "set.*'a'",
    ),
    "repeated modifier": (
        lambda: replace(_empty(), modifiers=(_modifier("M"), _modifier("m"))),
        "modifier.*'m'",
    ),
    "repeated event": (
        lambda: replace(_empty(), timeline_events=(_event("Door"), _event("door"))),
        "timeline event.*'door'",
    ),
    "set shortcut twice": (
        lambda: replace(
            _empty(), sets=(_set("A", shortcut="1"), _set("B", shortcut="1"))
        ),
        "shortcut '1'",
    ),
    "shortcut of a behavior and an event": (
        lambda: replace(
            _empty(),
            behaviors=(_behavior("Rear", shortcut="d"),),
            timeline_events=(_event("Door", shortcut="d"),),
        ),
        "shortcut 'd' is used by the behavior 'Rear' and the timeline event 'Door'",
    ),
    "color of an event that shares a behavior's name": (
        lambda: replace(
            _empty(),
            behaviors=(_behavior("Door"),),
            timeline_events=(_event("Door", color=""),),
        ),
        "timeline event 'Door' has a blank color",
    ),
    "a bound too large for a float": (
        lambda: replace(
            _empty(),
            modifiers=(EthogramModifier("Speed", None, "float", {"min": 10**400}),),
        ),
        "modifier 'Speed'",
    ),
    "unknown set": (
        lambda: replace(_empty(), behaviors=(_behavior("Rear", set="A"),)),
        "'Rear'.*'A'",
    ),
    "set in another case": (
        lambda: replace(
            _empty(), sets=(_set("A"),), behaviors=(_behavior("Rear", set="a"),)
        ),
        "'Rear'.*'a'",
    ),
    "rule of an unknown set": (
        lambda: _with_set_rules(SetPairRule(("A", "X"), "interval", "exclusive")),
        "'X'",
    ),
    "rule of a set with itself": (
        lambda: _with_set_rules(SetPairRule(("A", "A"), "interval", "exclusive")),
        "'A'.*itself",
    ),
    "second rule for two sets": (
        lambda: _with_set_rules(
            SetPairRule(("A", "B"), "interval", "exclusive"),
            SetPairRule(("B", "A"), "interval", "free"),
        ),
        "'A'.*'B'.*twice",
    ),
    "pair of an unknown behavior": (lambda: _with_pairs(("Rear", "Fly")), "'Fly'"),
    "pair of two types": (lambda: _with_pairs(("Groom", "Jump")), "'Groom'.*'Jump'"),
    "individual with itself": (
        lambda: _with_pairs(("Groom", "Groom")),
        "'Groom'.*itself",
    ),
    "repeated pair": (
        lambda: _with_pairs(("Rear", "Crouch"), ("Crouch", "Rear")),
        "'Rear'.*'Crouch'.*twice",
    ),
    "pair in an exclusive set": (
        lambda: _with_pairs(("Sniff", "Lick")),
        "'Sniff'.*'Lick'.*exclusive",
    ),
    "pair of a set and no set": (
        lambda: _with_pairs(("Run", "Groom")),
        "'Run'.*'Groom'.*exclusive",
    ),
    "pair of two sets without a rule": (
        lambda: _with_pairs(("Rear", "Sniff")),
        "'Rear'.*'Sniff'.*free",
    ),
    "modifier constraints": (
        lambda: replace(
            _empty(),
            modifiers=(replace(_modifier("Side"), type="categorical"),),
        ),
        "'Side'.*options",
    ),
    "event constraints": (
        lambda: replace(
            _empty(),
            timeline_events=(replace(_event("Door"), type_constraints={"min": 1}),),
        ),
        "'Door'.*min",
    ),
    "within under all exclusive": (
        lambda: replace(
            _all_intervals_exclusive(),
            sets=(_set("A", within=FREE, with_unset=EXCLUSIVE),),
        ),
        "'A'.*within.*interval",
    ),
    "with unset under all exclusive": (
        lambda: replace(
            _all_intervals_exclusive(),
            sets=(_set("A", within=EXCLUSIVE, with_unset=FREE),),
        ),
        "'A'.*with_unset.*interval",
    ),
    "set rule under all exclusive": (
        lambda: replace(
            _all_intervals_exclusive(),
            set_pair_rules=(SetPairRule(("A", "B"), "interval", "free"),),
        ),
        "'A'.*'B'.*all_exclusive",
    ),
    "pair under all exclusive": (
        lambda: replace(
            _all_intervals_exclusive(), exclusive_pairs=(("Rear", "Groom"),)
        ),
        "'Rear'.*'Groom'.*all_exclusive",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_an_ethogram_that_contradicts_itself_is_refused(case: str) -> None:
    build, message = REFUSED[case]

    with pytest.raises(ValueError, match=message):
        _ = build()


def _edited(edit: Callable[[dict[str, JsonValue]], object]) -> bytes:
    document: dict[str, JsonValue] = json.loads(EXAMPLE)
    _ = edit(document)
    return json.dumps(document).encode()


def test_a_refused_state_in_a_file_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "ethogram.json"
    _ = path.write_bytes(
        _edited(lambda d: d.update(exclusive_pairs=[["Chase", "Fly"]]))
    )

    with pytest.raises(ValueError, match=r"ethogram\.json holds.*'Fly'"):
        _ = read_ethogram_file(path)


def test_a_refused_state_in_bytes_names_the_payload() -> None:
    with pytest.raises(ValueError, match="the payload holds"):
        _ = read_ethogram_file(_edited(lambda d: d.update(name="")))


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(_edited(lambda d: d.update(format="other")), id="format"),
        pytest.param(_edited(lambda d: d.update(id=3)), id="unknown key"),
        pytest.param(_edited(lambda d: d.pop("sets")), id="missing key"),
        pytest.param(
            _edited(
                lambda d: d.update(all_exclusive={"interval": "yes", "point": False})
            ),
            id="coerced value",
        ),
        pytest.param(b"{", id="invalid JSON"),
    ],
)
def test_a_file_of_another_shape_is_refused(raw: bytes) -> None:
    with pytest.raises(ValueError, match="the payload is not a mosaic-ethogram file"):
        _ = read_ethogram_file(raw)


def test_a_newer_version_is_refused_as_newer() -> None:
    with pytest.raises(ValueError, match="version 2.*Upgrade mosaic"):
        _ = read_ethogram_file(_edited(lambda d: d.update(version=2, extra=1)))
