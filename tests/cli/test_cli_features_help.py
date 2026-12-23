"""``mosaic features help``: the parameter help cards on the command line."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.help_cards import load_help_cards
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.pipeline.graph import read_help_cards
from tests.helpers import invoke_json, invoke_ok

_NAMES = ["wavelet.f_max", "individual-wavelet.f_max", "ffgroups"]

_HEADINGS = [
    "What it does",
    "How to choose",
    "Starting point",
    "How to check",
    "Common mistake",
    "Sources",
]


def _sections(out: str) -> dict[str, str]:
    """The text under each heading of one printed card, its whitespace collapsed."""
    parts = re.split(rf"^({'|'.join(_HEADINGS)})$", out, flags=re.M)
    assert parts[1::2] == _HEADINGS
    return {
        heading: _collapsed(text)
        for heading, text in zip(parts[1::2], parts[2::2], strict=True)
    }


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def test_a_card_prints_its_parameters_sections_and_sources() -> None:
    out = invoke_ok(["features", "help", "wavelet.f_max"]).stdout
    (card,) = [card for card in load_help_cards() if card.name == "wavelet.f_max"]
    start = card.starting_point
    sources = [
        f"- {source.citation} {source.where}. doi:{source.doi}"
        for source in card.sources
    ]

    assert out.startswith("wavelet.f_max\n")
    assert "individual-wavelet.f_max: Hz, default 5.0" in out
    expected = {
        "What it does": card.does,
        "How to choose": card.how_to_choose,
        "Starting point": f"{start.value} {start.reason} Basis: a source.",
        "How to check": card.how_to_check,
        "Common mistake": card.common_mistake,
        "Sources": " ".join(sources),
    }
    assert _sections(out) == {
        heading: _collapsed(text) for heading, text in expected.items()
    }


def test_no_line_of_a_card_is_wider_than_a_terminal() -> None:
    """A word that is longer than a line, such as an address, stands alone."""
    wide = [
        line
        for card in load_help_cards()
        for line in invoke_ok(["features", "help", card.name]).stdout.splitlines()
        if len(line) > 80 and " " in line.strip()
    ]

    assert not wide


def test_a_required_parameter_and_a_starting_point_are_stated() -> None:
    out = invoke_ok(["features", "help", "extract-templates.n_templates"]).stdout

    assert "extract-templates.n_templates: required" in out
    assert "Basis: a starting point to check, not a published recommendation." in out


def test_a_card_without_sources_says_so() -> None:
    out = invoke_ok(["features", "help", "nn-delta-bins.binmax"]).stdout

    assert "nn-delta-bins.binmax: default 14" in out
    assert "Basis: a starting point to check, not a published recommendation." in out
    assert out.rstrip().endswith("Sources\nNone.")


@pytest.mark.parametrize(
    ("name", "cards"),
    [
        ("individual-wavelet.f_max", ["wavelet.f_max"]),
        ("ffgroups", ["ffgroups.distance_cutoff", "ffgroups.min_event_duration"]),
    ],
)
def test_a_parameter_or_step_type_prints_its_cards(name: str, cards: list[str]) -> None:
    lines = invoke_ok(["features", "help", name]).stdout.splitlines()

    assert [line for line in lines if line in cards] == cards


def test_no_name_lists_every_card_with_its_parameters() -> None:
    lines = invoke_ok(["features", "help"]).stdout.splitlines()

    assert lines[0] == "card\tparameters"
    assert len(lines) == 21
    row = "wavelet.f_max\tindividual-wavelet.f_max, pair-wavelet.f_max"
    assert row in lines


@pytest.mark.parametrize("name", [None, *_NAMES])
def test_json_prints_the_read_as_one_document(name: str | None) -> None:
    args = ["features", "help", *([] if name is None else [name]), "--json"]

    payload = invoke_json(args)

    assert payload == read_help_cards(name).model_dump(mode="json")


def test_an_unknown_name_fails_on_stderr() -> None:
    result = CliRunner().invoke(app, ["features", "help", "f_max"])

    assert result.exit_code == 1, result.output
    assert result.stdout == ""
    assert "wavelet.f_max" in result.stderr


def test_an_unknown_name_prints_its_envelope_under_json() -> None:
    result = CliRunner().invoke(app, ["features", "help", "f_max", "--json"])

    assert result.exit_code == 1, result.output
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "not_found"
    assert envelope.message in result.stderr


@pytest.mark.parametrize(
    ("name", "suggested"), [("ffgroup", "ffgroups"), ("fmax", "wavelet.f_max")]
)
def test_a_mistyped_step_type_or_parameter_is_suggested(
    name: str, suggested: str
) -> None:
    result = CliRunner().invoke(app, ["features", "help", name])

    assert result.exit_code == 1, result.output
    assert f"Did you mean {suggested}" in result.stderr
    assert "lists all cards" not in result.stderr


@pytest.mark.parametrize("as_json", [False, True])
def test_a_name_close_to_nothing_points_to_the_list(as_json: bool) -> None:
    args = ["features", "help", "zzzzzz", *(["--json"] if as_json else [])]

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1, result.output
    assert result.stderr.rstrip().endswith("`mosaic features help` lists all cards.")
    if as_json:
        envelope = ErrorEnvelope.model_validate_json(result.stdout)
        assert envelope.message in result.stderr
        assert envelope.message.endswith("lists all cards.")


_DESCRIBED_COLUMNS = ["path", "name", "type", "default", "constraints", "description"]


@pytest.mark.parametrize(
    ("step_type", "columns"),
    [
        ("ffgroups", [*_DESCRIBED_COLUMNS[:-1], "help_card", "description"]),
        ("heading", _DESCRIBED_COLUMNS),
    ],
)
def test_a_params_table_has_a_help_card_column_where_a_param_has_one(
    step_type: str, columns: list[str]
) -> None:
    lines = invoke_ok(["features", "describe", step_type]).stdout.splitlines()

    (header,) = [line for line in lines if line.startswith("path\t")]

    assert header.split("\t") == columns
