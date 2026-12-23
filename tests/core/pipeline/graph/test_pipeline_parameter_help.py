"""The parameter help cards read against the catalog, and their join to it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pytest

from mosaic.core.help_cards import load_help_cards
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.graph import (
    describe_step_type,
    editor_catalog,
    param_rows,
    read_help_cards,
    step_type_detail,
)
from mosaic.core.pipeline.graph.param_table import MAX_PARAM_DEPTH, param_fields
from mosaic.core.pipeline.graph.wire import ReferenceKind

_COVERED_DEFAULTS: Final[Mapping[str, JsonValue]] = {
    "individual-aggregate.bin_s": None,
    "sequence-aggregate.bin_s": None,
    "arhmm.n_lags": 1,
    "arhmm.n_states": 50,
    "collective-motion-metrics.heading_source": "auto",
    "extract-labeled-templates.n_per_class": None,
    "extract-templates.n_templates": None,
    "extract-templates.strategy": "random",
    "ffgroups.distance_cutoff": 50.0,
    "ffgroups.min_event_duration": 1,
    "global-kmeans.k": 100,
    "global-tsne.perplexity": 50,
    "nn-delta-bins.binmax": 14.0,
    "nn-delta-bins.max_for_avg": 5.0,
    "speed-angvel.smooth_window": None,
    "temporal-stack.half": 60,
    "temporal-stack.sigma_stack": 30.0,
    "vame.pose_confidence": 0.99,
    "individual-wavelet.f_max": 5.0,
    "pair-wavelet.f_max": 5.0,
    "individual-wavelet.f_min": 0.2,
    "pair-wavelet.f_min": 0.2,
    "xgboost.class_weight": "balanced",
}
"""The default of each covered parameter. A card may discuss its parameter's
default, so a changed one means that the card has to be read again."""


def _rows() -> set[str]:
    """``<step type>.<path>`` of every row of every step type's parameter table."""
    return {
        f"{entry.name}.{row.path}"
        for entry in editor_catalog().entries
        for row in step_type_detail(entry.name).params
    }


def _targets() -> dict[str, str]:
    """Each covered parameter and the name of its card."""
    return {
        target: card.name for card in load_help_cards() for target in card.applies_to
    }


def test_every_target_is_a_parameter_of_a_step_type() -> None:
    """A row leaves out an unwired field, so a target that is a row is wired."""
    rows = _rows()
    unknown = {
        target: card for target, card in _targets().items() if target not in rows
    }
    assert not unknown, f"no step type has these parameters: {unknown}"


def test_a_card_named_as_a_parameter_covers_it() -> None:
    rows = _rows()
    elsewhere = [
        card.name
        for card in load_help_cards()
        if card.name in rows and card.name not in card.applies_to
    ]
    assert not elsewhere, f"named as a parameter that they do not cover: {elsewhere}"


def test_no_step_type_name_has_a_dot() -> None:
    dotted = [entry.name for entry in editor_catalog().entries if "." in entry.name]
    assert not dotted, f"a dot would make these read as card names: {dotted}"


def test_each_covered_parameter_keeps_the_default_its_card_was_written_for() -> None:
    targets = _targets()
    assert set(_COVERED_DEFAULTS) == set(targets)
    changed: list[str] = []
    for card in read_help_cards().cards:
        for parameter in card.parameters:
            recorded = _COVERED_DEFAULTS[parameter.name]
            if parameter.default != recorded:
                changed.append(
                    f"{parameter.name}: {recorded!r} is now {parameter.default!r}. "
                    f"Reread the card {card.name}."
                )
    assert not changed, "\n".join(changed)


@pytest.mark.parametrize(
    "name",
    ["wavelet.f_max", "individual-wavelet.f_max", "pair-wavelet.f_max"],
)
def test_a_card_is_read_by_its_name_or_a_parameter(name: str) -> None:
    (card,) = read_help_cards(name).cards

    assert card.name == "wavelet.f_max"
    assert [(p.name, p.unit) for p in card.parameters] == [
        ("individual-wavelet.f_max", "Hz"),
        ("pair-wavelet.f_max", "Hz"),
    ]


def test_a_step_type_has_all_its_cards() -> None:
    names = [card.name for card in read_help_cards("ffgroups").cards]

    assert names == ["ffgroups.distance_cutoff", "ffgroups.min_event_duration"]


def test_a_parameter_without_a_unit_has_an_empty_one() -> None:
    (card,) = read_help_cards("nn-delta-bins.binmax").cards

    assert [p.unit for p in card.parameters] == [""]


def test_the_unit_and_default_are_the_schemas() -> None:
    schema = describe_step_type("ffgroups").params_schema
    assert schema is not None
    properties = schema["properties"]
    assert isinstance(properties, dict)
    declared = properties["distance_cutoff"]
    assert isinstance(declared, dict)

    (card,) = read_help_cards("ffgroups.distance_cutoff").cards

    (parameter,) = card.parameters
    assert parameter.unit == declared.get("x-mosaic-unit", "")
    assert parameter.default == 50
    assert not parameter.required


def test_the_grouping_distance_is_in_the_unit_of_the_tracks() -> None:
    (card,) = read_help_cards("ffgroups.distance_cutoff").cards
    schema = describe_step_type("ffgroups").params_schema
    assert schema is not None
    properties = schema["properties"]
    assert isinstance(properties, dict)
    declared = properties["distance_cutoff"]
    assert isinstance(declared, dict)

    assert [p.unit for p in card.parameters] == [""]
    assert "in position units" in str(declared["description"])


def test_a_parameter_that_must_be_set_is_marked_required() -> None:
    (card,) = read_help_cards("extract-templates.n_templates").cards

    assert [p.required for p in card.parameters] == [True]


def test_no_name_reads_every_card() -> None:
    cards = read_help_cards().cards

    assert [card.name for card in cards] == [card.name for card in load_help_cards()]
    assert len(cards) == 20


def _unknown(name: str) -> tuple[str, Mapping[str, JsonValue]]:
    """The message and detail of the failure to read *name*."""
    with pytest.raises(ClassifiedError) as raised:
        _ = read_help_cards(name)
    error = raised.value
    assert error.error_kind == "not_found"
    detail = error.error_detail()
    assert detail is not None
    return str(error), detail


@pytest.mark.parametrize("name", ["f_max", "wavelet.fmax"])
def test_an_unknown_name_suggests_the_card(name: str) -> None:
    message, detail = _unknown(name)

    assert "wavelet.f_max" in message
    assert detail["name"] == name
    assert detail["cards"] == [card.name for card in load_help_cards()]


def test_a_step_type_without_a_card_is_named_as_that() -> None:
    message, _ = _unknown("heading")

    assert "the step type 'heading' has no help card" in message


def test_a_name_close_to_no_card_says_so() -> None:
    message, _ = _unknown("zzzzzz")

    assert "no card's name is close to it" in message
    assert "mosaic features help" not in message, "the MCP server shares it"


@pytest.mark.parametrize(
    ("name", "suggested"), [("ffgroup", "ffgroups"), ("fmax", "wavelet.f_max")]
)
def test_a_mistyped_step_type_or_parameter_is_suggested(
    name: str, suggested: str
) -> None:
    message, _ = _unknown(name)

    assert f"Did you mean {suggested}" in message


_SAMPLE_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "$defs": {
        "Inner": {
            "properties": {
                "needed": {"type": "integer"},
                "extra": {"type": "integer", "default": 1},
                "hidden": {"type": "integer", "x-mosaic-unwired": "not read"},
                "deeper": {"$ref": "#/$defs/Deep"},
            },
            "required": ["needed"],
        },
        "Deep": {
            "properties": {"bottom": {"$ref": "#/$defs/Deep"}},
            "required": ["bottom"],
        },
    },
    "properties": {
        "nested": {"$ref": "#/$defs/Inner"},
        "maybe": {"anyOf": [{"$ref": "#/$defs/Inner"}, {"type": "null"}]},
        "source": {"$ref": "#/$defs/Inner"},
        "unused": {"$ref": "#/$defs/Inner", "x-mosaic-unwired": "not read"},
        "many": {"type": "array", "items": {"$ref": "#/$defs/Inner"}},
    },
    "required": ["nested"],
}
_SAMPLE_REFERENCES: Final[Mapping[str, ReferenceKind]] = {"source": "result"}


def test_the_sample_schema_gives_the_stated_paths_and_required_values() -> None:
    assert MAX_PARAM_DEPTH == 3
    expected = [
        ("nested", True),
        ("nested.needed", True),
        ("nested.extra", False),
        ("nested.deeper", False),
        ("nested.deeper.bottom", True),
        ("maybe", False),
        ("maybe.needed", True),
        ("maybe.extra", False),
        ("maybe.deeper", False),
        ("maybe.deeper.bottom", True),
        ("source", False),
        ("many", False),
    ]

    fields = param_fields(_SAMPLE_SCHEMA, _SAMPLE_REFERENCES)
    rows = param_rows(_SAMPLE_SCHEMA, _SAMPLE_REFERENCES)

    assert [(field.path, field.required) for field in fields] == expected
    assert [(row.path, row.required) for row in rows] == expected


def test_param_fields_lists_the_rows_of_every_step_type() -> None:
    for entry in editor_catalog().entries:
        schema = entry.params_schema
        if schema is None:
            continue
        fields = param_fields(schema, entry.reference_fields)
        rows = param_rows(schema, entry.reference_fields)
        assert [(f.path, f.required) for f in fields] == [
            (r.path, r.required) for r in rows
        ], entry.name
