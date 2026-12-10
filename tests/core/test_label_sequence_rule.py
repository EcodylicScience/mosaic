"""A label format names its sequences by a rule of the stem, as a track format does."""

from __future__ import annotations

from collections.abc import Iterator
from typing import override

import pytest

from mosaic.core.label_converter import (
    LABEL_CONVERTERS,
    LabelConverter,
    ensure_label_converters_registered,
    label_sequence_from_stem,
    registered_label_formats,
)


@pytest.fixture(autouse=True)
def registered_labels() -> Iterator[None]:
    ensure_label_converters_registered()
    yield


class _Plain(LabelConverter):
    src_format = "twice_named"
    label_kind = "behavior"


class _Trimmed(LabelConverter):
    src_format = "twice_named"
    label_kind = "id_tags"

    @classmethod
    @override
    def sequence_from_stem(cls, stem: str) -> str:
        return stem.removesuffix("_x")


def test_the_base_rule_names_a_sequence_by_its_stem() -> None:
    assert LabelConverter.sequence_from_stem("clip.pkg") == "clip.pkg"


def test_a_slp_package_names_its_sequence_without_pkg() -> None:
    rule = label_sequence_from_stem("sleap_slp_events")

    assert rule("clip.pkg") == "clip"
    assert rule("clip") == "clip"


def test_every_other_built_in_format_names_a_sequence_by_its_stem() -> None:
    others = registered_label_formats() - {"sleap_slp_events"}
    assert others

    for src_format in sorted(others):
        assert label_sequence_from_stem(src_format)("clip.pkg") == "clip.pkg", (
            src_format
        )


def test_classes_of_one_format_that_disagree_are_refused_naming_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(LABEL_CONVERTERS, ("twice_named", "behavior"), _Plain)
    monkeypatch.setitem(LABEL_CONVERTERS, ("twice_named", "id_tags"), _Trimmed)

    with pytest.raises(ValueError, match="twice_named") as caught:
        _ = label_sequence_from_stem("twice_named")

    assert "_Plain" in str(caught.value)
    assert "_Trimmed" in str(caught.value)


def test_classes_of_one_format_that_agree_give_their_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Other(_Plain):
        label_kind = "id_tags"

    monkeypatch.setitem(LABEL_CONVERTERS, ("twice_named", "behavior"), _Plain)
    monkeypatch.setitem(LABEL_CONVERTERS, ("twice_named", "id_tags"), _Other)

    assert label_sequence_from_stem("twice_named")("a_x") == "a_x"


def test_an_unknown_format_is_refused_as_validate_label_format_refuses_it() -> None:
    with pytest.raises(ValueError, match="No label converter registered"):
        _ = label_sequence_from_stem("typo_format")
