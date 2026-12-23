"""The parameter help cards: their model, their loader and the shipped files."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import ValidationError

from mosaic.core.help_cards import HelpCard, load_help_cards
from tests.helpers import REPO_ROOT, SOURCE_ROOT

_CARD_DIRECTORY: Final = SOURCE_ROOT / "core" / "help_cards"

_DOI_SOURCE: Final = {
    "citation": "A citation.",
    "doi": "10.1234/abc.5",
    "where": "Methods.",
}


def _card(**changes: object) -> dict[str, object]:
    """A valid card as its file holds it, with *changes* applied."""
    card: dict[str, object] = {
        "applies_to": ["step.param"],
        "does": "Does a thing.",
        "how_to_choose": "Choose it.",
        "starting_point": {
            "basis": "starting_point",
            "value": "1.",
            "reason": "A reason.",
        },
        "how_to_check": "Check it.",
        "common_mistake": "A mistake.",
        "sources": [],
    }
    card.update(changes)
    return card


def _write(directory: Path, filename: str, card: object) -> None:
    (directory / filename).write_text(yaml.safe_dump(card), encoding="utf-8")


def _load_one(directory: Path, card: object) -> HelpCard:
    _write(directory, "step.param.yaml", card)
    (loaded,) = load_help_cards(directory)
    return loaded


def _refused(directory: Path, card: object, match: str) -> None:
    with pytest.raises(ValueError, match=match) as raised:
        _load_one(directory, card)
    assert "step.param.yaml" in str(raised.value)


def test_a_card_is_named_by_its_file(tmp_path: Path) -> None:
    card = _load_one(tmp_path, _card())

    assert card.name == "step.param"
    assert card.applies_to == ("step.param",)
    assert card.sources == ()


def test_cards_are_sorted_by_name(tmp_path: Path) -> None:
    for name in ("b.two", "a.one", "c.three"):
        _write(tmp_path, f"{name}.yaml", _card(applies_to=[name]))

    names = [card.name for card in load_help_cards(tmp_path)]

    assert names == ["a.one", "b.two", "c.three"]


def test_a_directory_is_read_once(tmp_path: Path) -> None:
    _write(tmp_path, "step.param.yaml", _card())

    assert load_help_cards(tmp_path) is load_help_cards(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"unit": "px"},
        {
            "starting_point": {
                "basis": "starting_point",
                "value": "1.",
                "reason": "A reason.",
                "unit": "px",
            }
        },
        {"sources": [{**_DOI_SOURCE, "unit": "px"}]},
    ],
    ids=["card", "starting_point", "source"],
)
def test_an_unknown_key_is_refused(tmp_path: Path, changes: dict[str, object]) -> None:
    _refused(tmp_path, _card(**changes), "unit: Extra inputs")


@pytest.mark.parametrize(
    "changes",
    [
        {"does": ""},
        {"how_to_choose": "  "},
        {"how_to_check": ""},
        {"common_mistake": ""},
        {"applies_to": [""]},
        {"starting_point": {"basis": "starting_point", "value": "", "reason": "R."}},
        {"starting_point": {"basis": "starting_point", "value": "1.", "reason": ""}},
        {"sources": [{**_DOI_SOURCE, "citation": ""}]},
        {"sources": [{**_DOI_SOURCE, "where": ""}]},
    ],
)
def test_an_empty_text_is_refused(tmp_path: Path, changes: dict[str, object]) -> None:
    _refused(tmp_path, _card(**changes), "at least 1 character")


def test_an_empty_applies_to_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path, _card(applies_to=[]), "applies_to: ")


def test_a_repeated_target_is_refused(tmp_path: Path) -> None:
    card = _card(applies_to=["step.param", "step.param"])

    _refused(tmp_path, card, "more than once")


def test_a_loaded_card_is_frozen(tmp_path: Path) -> None:
    card = _load_one(tmp_path, _card(sources=[_DOI_SOURCE]))

    for model, field in (
        (card, "does"),
        (card.starting_point, "value"),
        (card.sources[0], "where"),
    ):
        with pytest.raises(ValidationError, match="frozen"):
            setattr(model, field, "other")


def test_a_source_basis_without_a_source_is_refused(tmp_path: Path) -> None:
    starting_point = {"basis": "source", "value": "1.", "reason": "A reason."}

    _refused(tmp_path, _card(starting_point=starting_point), "at least one source")


def test_a_source_basis_with_a_source_is_accepted(tmp_path: Path) -> None:
    starting_point = {"basis": "source", "value": "1.", "reason": "A reason."}
    card = _card(starting_point=starting_point, sources=[_DOI_SOURCE])

    assert _load_one(tmp_path, card).starting_point.basis == "source"


def test_an_unknown_basis_is_refused(tmp_path: Path) -> None:
    starting_point = {"basis": "guess", "value": "1.", "reason": "A reason."}

    _refused(tmp_path, _card(starting_point=starting_point), "starting_point.basis: ")


@pytest.mark.parametrize(
    "location",
    [
        {"doi": "10.1234/abc.5"},
        {"doi": "10.123456789/x"},
        {"url": "https://example.org/page"},
        {"url": "https://keypoint-moseq.readthedocs.io/en/latest/FAQs.html"},
        {"path": "README.md"},
    ],
)
def test_a_public_source_is_accepted(tmp_path: Path, location: dict[str, str]) -> None:
    source = {"citation": "A citation.", "where": "Methods.", **location}

    (loaded,) = _load_one(tmp_path, _card(sources=[source])).sources

    assert loaded.model_dump(exclude_none=True) == source


@pytest.mark.parametrize(
    "location",
    [
        {},
        {"doi": "10.1234/abc", "url": "https://example.org"},
        {"url": "https://example.org", "path": "README.md"},
    ],
    ids=["none", "doi and url", "url and path"],
)
def test_a_source_has_exactly_one_location(
    tmp_path: Path, location: dict[str, str]
) -> None:
    source = {"citation": "A citation.", "where": "Methods.", **location}

    _refused(tmp_path, _card(sources=[source]), "exactly one of doi, url and path")


@pytest.mark.parametrize("missing", ["citation", "where"])
def test_a_source_states_its_citation_and_place(tmp_path: Path, missing: str) -> None:
    source = {key: value for key, value in _DOI_SOURCE.items() if key != missing}

    _refused(tmp_path, _card(sources=[source]), f"sources.0.{missing}: ")


@pytest.mark.parametrize(
    "doi",
    [
        "10.123/abc",
        "10.1234567890/abc",
        "10.1234/",
        "11.1234/abc",
        "doi:10.1234/abc",
        "https://doi.org/10.1234/abc",
        "10.1234/a b",
    ],
)
def test_a_malformed_doi_is_refused(tmp_path: Path, doi: str) -> None:
    source = {"citation": "A citation.", "where": "Methods.", "doi": doi}

    _refused(tmp_path, _card(sources=[source]), "sources.0.doi: ")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org",
        "ftp://example.org",
        "example.org",
        "https://",
        "https://localhost/page",
        "https://intranet/page",
        "https://127.0.0.1/page",
        "https://10.0.0.8/page",
        "https://[::1]/page",
        "https://server.local/page",
        "https://wiki.internal/page",
        "https://user:secret@example.org/page",
        "https://example.org/a page",
        "https://exa_mple..org/x",
    ],
)
def test_a_url_that_is_not_public_https_is_refused(tmp_path: Path, url: str) -> None:
    source = {"citation": "A citation.", "where": "Methods.", "url": url}

    _refused(tmp_path, _card(sources=[source]), "sources.0.url: ")


@pytest.mark.parametrize(
    "path",
    ["/etc/hosts", "../other/README.md", "docs/../../secret", "~/notes.txt", "C:\\x"],
)
def test_a_path_that_leaves_the_repository_is_refused(
    tmp_path: Path, path: str
) -> None:
    source = {"citation": "A citation.", "where": "Methods.", "path": path}

    _refused(tmp_path, _card(sources=[source]), "sources.0.path: ")


def test_a_file_that_is_not_utf_8_is_refused(tmp_path: Path) -> None:
    text = yaml.safe_dump(_card(does="Gr\u00f6\u00dfe."), allow_unicode=True)
    (tmp_path / "step.param.yaml").write_bytes(text.encode("latin-1"))

    with pytest.raises(ValueError, match=r"step\.param\.yaml"):
        load_help_cards(tmp_path)


def test_a_file_name_without_a_dot_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "param.yaml", _card())

    with pytest.raises(ValueError, match=r"param\.yaml: a card's name"):
        load_help_cards(tmp_path)


def test_a_file_that_sets_the_name_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path, _card(name="other.name"), "the file sets name")


@pytest.mark.parametrize("text", ["- a list\n", "", "does: [unclosed\n"])
def test_a_file_that_holds_no_card_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / "step.param.yaml").write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"step\.param\.yaml"):
        load_help_cards(tmp_path)


def test_two_cards_for_one_parameter_are_refused(tmp_path: Path) -> None:
    _write(tmp_path, "a.first.yaml", _card(applies_to=["step.param"]))
    _write(tmp_path, "b.second.yaml", _card(applies_to=["x.y", "step.param"]))

    with pytest.raises(ValueError, match=r"step\.param") as raised:
        load_help_cards(tmp_path)

    message = str(raised.value)
    assert "a.first.yaml" in message
    assert "b.second.yaml" in message


def _missing_source_paths(cards: Iterable[HelpCard]) -> list[str]:
    """Each source path of *cards* that names nothing in the repository."""
    return [
        f"{card.name}: {source.path}"
        for card in cards
        for source in card.sources
        if source.path is not None and not (REPO_ROOT / source.path).exists()
    ]


def test_every_shipped_card_loads() -> None:
    files = sorted(path.stem for path in _CARD_DIRECTORY.glob("*.yaml"))

    assert files
    assert [card.name for card in load_help_cards()] == files


def test_every_shipped_source_path_exists() -> None:
    assert _missing_source_paths(load_help_cards()) == []


def test_the_source_path_check_finds_a_missing_file(tmp_path: Path) -> None:
    sources = [
        {"citation": "A citation.", "where": "Top.", "path": "README.md"},
        {"citation": "A citation.", "where": "Top.", "path": "no-such-file.txt"},
    ]
    card = _load_one(tmp_path, _card(sources=sources))

    assert _missing_source_paths([card]) == ["step.param: no-such-file.txt"]


_PRIVATE_REFERENCES: Final = (
    re.compile(r"\bmosaic-(?!(?:behavior|media)(?![\w-]))\w[\w-]*", re.IGNORECASE),
    re.compile(
        r"github(?:usercontent)?\.com[/:]EcodylicScience/(?!mosaic(?![\w-]))[\w.-]+",
        re.IGNORECASE,
    ),
    re.compile(r"[\w-]+\.json\b", re.IGNORECASE),
)
"""Text that sends a reader where the public cannot follow. The check lists the
public names, because a list of the private ones would publish them."""


def _private_references(text: str) -> list[str]:
    return [
        match.group(0)
        for pattern in _PRIVATE_REFERENCES
        for match in pattern.finditer(text)
    ]


def test_no_shipped_card_names_a_private_source() -> None:
    found = {
        path.name: references
        for path in _CARD_DIRECTORY.glob("*.yaml")
        if (references := _private_references(path.read_text(encoding="utf-8")))
    }

    assert found == {}


@pytest.mark.parametrize(
    "text",
    [
        "See mosaic-example.",
        "Mosaic-example does this.",
        "mosaic-behavior-example",
        "https://github.com/EcodylicScience/mosaic-example",
        "git@github.com:EcodylicScience/example.git",
        "https://raw.githubusercontent.com/EcodylicScience/example/main/a.txt",
        "Recorded in example-recipe.json.",
    ],
)
def test_the_private_reference_check_finds(text: str) -> None:
    assert _private_references(text)


@pytest.mark.parametrize(
    "text",
    [
        "Install mosaic-behavior and mosaic-media.",
        "Mosaic's example recipes",
        "https://github.com/EcodylicScience/mosaic",
        "https://github.com/EcodylicScience/mosaic.git",
        "JSON is a format.",
    ],
)
def test_the_private_reference_check_passes_public_text(text: str) -> None:
    assert _private_references(text) == []
