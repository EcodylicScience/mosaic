"""The generated reference pages: license notes and parameter tables.

A feature whose prerequisite is a `RestrictedUse` lists the license note in the
catalog. The reference renders a feature's docstring summary alone, so the license
note of a restricted feature is rendered under its heading from the catalog.

The help card page shows each card of :mod:`mosaic.core.help_cards` with the unit
and default of its parameters, its basis and its sources as links.

A parameter table gains a "Name" column where a field of that table has a label,
and a focus line above it where its model has a focus list. A nested model's
table and the top-level one are decided apart.
"""

from __future__ import annotations

import importlib.util
import json
import re
from types import ModuleType
from typing import Annotated, ClassVar

import pytest

from mosaic.core.help_cards import load_help_cards
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.graph import describe_step_type, read_help_cards
from mosaic.core.pipeline.graph.parameter_help import CardHelp
from tests.helpers import REPO_ROOT

GENERATOR = REPO_ROOT / "scripts" / "gen_docs_reference.py"
FEATURES_PAGE = REPO_ROOT / "docs" / "reference" / "features.md"
HELP_PAGE = REPO_ROOT / "docs" / "reference" / "help-cards.md"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_docs_reference", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _section(page: str, slug: str) -> str:
    """The text under the `### slug` heading, up to the next feature heading."""
    pattern = rf"^### `{re.escape(slug)}`\n(.*?)(?=^### |^## |\Z)"
    match = re.search(pattern, page, re.S | re.M)
    assert match is not None, f"{slug} has no heading"
    return match.group(1)


def _restricted_features() -> dict[str, str]:
    notes: dict[str, str] = _load_generator().feature_license_notes()
    return notes


def test_kpms_is_among_the_restricted_features() -> None:
    assert "kpms" in _restricted_features()


@pytest.mark.parametrize("source", ["rendered", "committed"])
def test_each_restricted_feature_shows_its_license_note_under_its_heading(
    source: str,
) -> None:
    """The rendered page and the committed page both carry the note."""
    page = (
        _load_generator().render_features()
        if source == "rendered"
        else FEATURES_PAGE.read_text(encoding="utf-8")
    )
    for slug, note in _restricted_features().items():
        section = _section(page, slug)
        assert '!!! warning "License restriction"' in section, slug
        assert note in " ".join(section.split()), slug


class _Labeled(Params):
    window: Annotated[
        int, Declared("The window length.", descriptive_name="Window length")
    ] = 3
    gain: Annotated[float, Declared("The gain.")] = 1.0


class _Unlabeled(Params):
    window: Annotated[int, Declared("The window length.")] = 3


class _PlainInsideLabeled(Params):
    inner: Annotated[
        _Unlabeled, Declared("The smoothing.", descriptive_name="Smoothing")
    ] = _Unlabeled()


class _LabeledInsidePlain(Params):
    inner: Annotated[_Labeled, Declared("The smoothing.")] = _Labeled()


class _Focused(_Labeled):
    focus_parameters: ClassVar[tuple[str, ...]] = ("gain", "window")


class _FocusedInside(Params):
    inner: Annotated[_Focused, Declared("The smoothing.")] = _Focused()


class _Piped(Params):
    window: Annotated[
        int, Declared("The window length.", descriptive_name="Left | right")
    ] = 3


PLAIN_HEADER = "| Parameter | Type | Default | Constraints | Description |"
LABELED_HEADER = "| Parameter | Name | Type | Default | Constraints | Description |"
FOCUS_LINE = "Focus parameters: `gain`, `window`."


def _params_table(model: type[Params], noun: str = "Parameter") -> list[str]:
    lines: list[str] = _load_generator().params_table(
        model.model_json_schema(), noun=noun
    )
    return lines


def _headers(lines: list[str]) -> list[str]:
    """The header row of each table, in order, with its indentation."""
    return [
        lines[index - 1]
        for index, line in enumerate(lines)
        if line.lstrip().startswith("| --- |")
    ]


@pytest.mark.parametrize("noun", ["Parameter", "Field"])
def test_a_table_with_a_label_has_a_name_column_after_the_first(noun: str) -> None:
    """An unlabeled field of a labeled table has an empty cell."""
    assert _params_table(_Labeled, noun=noun) == [
        f"| {noun} | Name | Type | Default | Constraints | Description |",
        "| --- | --- | --- | --- | --- | --- |",
        "| `window` | Window length | `integer` | `3` |  | The window length. |",
        "| `gain` |  | `number` | `1.0` |  | The gain. |",
        "",
    ]


def test_a_table_without_a_label_has_no_name_column() -> None:
    assert _params_table(_Unlabeled) == [
        PLAIN_HEADER,
        "| --- | --- | --- | --- | --- |",
        "| `window` | `integer` | `3` |  | The window length. |",
        "",
    ]


@pytest.mark.parametrize(
    ("model", "headers"),
    [
        (_PlainInsideLabeled, [LABELED_HEADER, f"    {PLAIN_HEADER}"]),
        (_LabeledInsidePlain, [PLAIN_HEADER, f"    {LABELED_HEADER}"]),
    ],
)
def test_a_nested_table_decides_its_name_column_for_itself(
    model: type[Params], headers: list[str]
) -> None:
    assert _headers(_params_table(model)) == headers


def test_a_focus_list_is_named_in_order_above_its_table() -> None:
    assert _params_table(_Focused)[:3] == [FOCUS_LINE, "", LABELED_HEADER]


def test_a_nested_focus_list_stands_inside_its_block_above_its_table() -> None:
    lines = _params_table(_FocusedInside)
    assert lines[0] == PLAIN_HEADER
    block = lines.index('??? note "`_Focused`"')
    assert lines[block + 1 : block + 5] == [
        "",
        f"    {FOCUS_LINE}",
        "",
        f"    {LABELED_HEADER}",
    ]


def test_a_pipe_in_a_label_is_escaped() -> None:
    assert _params_table(_Piped)[2] == (
        "| `window` | Left \\| right | `integer` | `3` |  | The window length. |"
    )


def _help_page() -> str:
    page: str = _load_generator().render_help_cards()
    return page


def _card_sections(page: str) -> dict[str, str]:
    """The text under each ``## `name` `` heading of the help card page."""
    parts = re.split(r"^## `([^`]+)`$", page, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_the_help_page_has_a_heading_per_card() -> None:
    names = [card.name for card in load_help_cards()]

    assert list(_card_sections(_help_page())) == names


def test_each_covered_parameter_is_listed_with_its_unit_and_default() -> None:
    sections = _card_sections(_help_page())
    for card in load_help_cards():
        for target in card.applies_to:
            step_type, _, field = target.partition(".")
            schema = describe_step_type(step_type).params_schema
            assert schema is not None
            properties = schema["properties"]
            assert isinstance(properties, dict)
            declared = properties[field]
            assert isinstance(declared, dict)
            required = schema.get("required")
            value = (
                "required"
                if isinstance(required, list) and field in required
                else f"default `{json.dumps(declared.get('default'))}`"
            )
            unit = str(declared.get("x-mosaic-unit", ""))
            line = f"- `{target}`: {', '.join(filter(None, [unit, value]))}\n"
            assert line in sections[card.name]


def test_every_section_of_a_card_is_on_the_page() -> None:
    sections = _card_sections(_help_page())
    for card in load_help_cards():
        section = sections[card.name]
        start = card.starting_point
        texts = [
            card.does,
            card.how_to_choose,
            start.value,
            start.reason,
            card.how_to_check,
            card.common_mistake,
            *(source.citation for source in card.sources),
            *(source.where for source in card.sources),
        ]
        missing = [text for text in texts if text not in section]
        assert not missing, (card.name, missing)


def test_each_basis_is_stated_in_its_own_words() -> None:
    sections = _card_sections(_help_page())
    words = {
        "source": "Basis: a source.",
        "starting_point": (
            "Basis: a starting point to check, not a published recommendation."
        ),
    }
    bases = {card.starting_point.basis for card in load_help_cards()}
    assert bases == set(words)
    for card in load_help_cards():
        assert words[card.starting_point.basis] in sections[card.name], card.name


def test_a_source_links_to_its_doi_url_or_file() -> None:
    (card,) = read_help_cards("wavelet.f_max").cards
    places: list[dict[str, str]] = [
        {"doi": "10.1000/abc"},
        {"url": "https://example.org/a.html"},
        {"path": "docs/dataset.md"},
    ]
    sources = [
        {"citation": "A work.", "where": "Section 1", **place} for place in places
    ]
    three = CardHelp.model_validate({**card.model_dump(), "sources": sources})

    text = "\n".join(_load_generator().help_card_section(three))

    assert "[doi:10.1000/abc](https://doi.org/10.1000/abc)" in text
    assert "[https://example.org/a.html](https://example.org/a.html)" in text
    assert (
        "[docs/dataset.md]"
        "(https://github.com/EcodylicScience/mosaic/blob/main/docs/dataset.md)"
    ) in text


def test_a_card_without_sources_says_so_on_the_page() -> None:
    section = _card_sections(_help_page())["nn-delta-bins.binmax"]

    assert section.rstrip().endswith("**Sources.** None.")


def test_the_help_page_says_how_to_read_it() -> None:
    page = _help_page()
    introduction = page.split("\n## ", 1)[0]

    assert "src/mosaic/core/help_cards/" in page.split("-->", 1)[0]
    assert "`mosaic features help <name>`" in introduction
    assert "advice with a check" in introduction
    assert "shows use only" in introduction


def test_the_committed_help_page_is_the_rendered_one() -> None:
    assert HELP_PAGE.read_text(encoding="utf-8") == _help_page()


def test_the_index_lists_the_help_page() -> None:
    index: str = _load_generator().render_index()

    assert "| [Help cards](help-cards.md) |" in index
    assert "six pages" in index
