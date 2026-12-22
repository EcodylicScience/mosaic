"""The generated reference pages: license notes and parameter tables.

A feature whose prerequisite is a `RestrictedUse` lists the license note in the
catalog. The reference renders a feature's docstring summary alone, so the license
note of a restricted feature is rendered under its heading from the catalog.

A parameter table gains a "Name" column where a field of that table has a label,
and a focus line above it where its model has a focus list. A nested model's
table and the top-level one are decided apart.
"""

from __future__ import annotations

import importlib.util
import re
from types import ModuleType
from typing import Annotated, ClassVar

import pytest

from mosaic.core.params import Declared, Params
from tests.helpers import REPO_ROOT

GENERATOR = REPO_ROOT / "scripts" / "gen_docs_reference.py"
FEATURES_PAGE = REPO_ROOT / "docs" / "reference" / "features.md"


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
