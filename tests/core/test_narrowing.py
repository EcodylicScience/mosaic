"""``value_at`` reads a nested key of a parsed document, or ``None``."""

from __future__ import annotations

from mosaic.core.narrowing import value_at

_DOCUMENT: object = {"a": {"b": {"c": 3, "none": None}}, "list": [1, 2]}


def test_a_path_reaches_the_value_under_its_keys() -> None:
    assert value_at(_DOCUMENT, "a", "b", "c") == 3


def test_an_empty_path_returns_the_document() -> None:
    assert value_at(_DOCUMENT) is _DOCUMENT


def test_a_missing_key_gives_none() -> None:
    assert value_at(_DOCUMENT, "a", "x", "c") is None


def test_a_step_through_a_value_that_is_not_a_mapping_gives_none() -> None:
    assert value_at(_DOCUMENT, "list", "b") is None
    assert value_at(_DOCUMENT, "a", "b", "c", "d") is None
    assert value_at(None, "a") is None


def test_a_stored_none_is_returned_as_none() -> None:
    assert value_at(_DOCUMENT, "a", "b", "none") is None
