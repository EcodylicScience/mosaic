"""The shared check of an override dictionary against the paths an op writes."""

from __future__ import annotations

import pytest

from mosaic.tracking.common.override_keys import (
    OverrideCollision,
    colliding_overrides,
    hydra_config_path,
    refuse_colliding_overrides,
)

_WRITTEN = {"a.b.c": "set c instead", "a.d": "the op fixes it"}


def test_a_key_naming_a_written_path_collides() -> None:
    assert colliding_overrides({"a.d": 1}, _WRITTEN) == [
        OverrideCollision("a.d", "a.d", "a.d", "the op fixes it")
    ]


def test_a_key_naming_a_section_that_holds_a_written_path_collides() -> None:
    assert colliding_overrides({"a": {"b": 1}}, _WRITTEN) == [
        OverrideCollision("a", "a", "a.b.c", "set c instead")
    ]
    assert [c.key for c in colliding_overrides({"a.b": 1}, _WRITTEN)] == ["a.b"]


@pytest.mark.parametrize("key", ["a.b.x", "a.e", "z", "a.b.cc", "ab"])
def test_a_key_beside_a_written_path_does_not_collide(key: str) -> None:
    assert colliding_overrides({key: 1}, _WRITTEN) == []


def test_the_path_of_a_key_is_compared() -> None:
    def strip_plus(key: str) -> str:
        return key.removeprefix("+")

    found = colliding_overrides({"+a.d": 1}, _WRITTEN, path_of=strip_plus)

    assert [c.key for c in found] == ["+a.d"]


@pytest.mark.parametrize(
    ("key", "path"),
    [
        ("a.d", "a.d"),
        ("+a.d", "a.d"),
        ("++a.d", "a.d"),
        ("~a.d", "a.d"),
    ],
)
def test_a_hydra_mark_is_not_part_of_the_config_path(key: str, path: str) -> None:
    assert hydra_config_path(key) == path


def test_the_refusal_names_the_param_the_key_and_what_to_do() -> None:
    collisions = colliding_overrides({"a.d": 1, "a": 2}, _WRITTEN)

    with pytest.raises(ValueError, match=r"my_overrides may not set a\.d") as caught:
        refuse_colliding_overrides("my_overrides", collisions)

    text = str(caught.value)
    assert "the op fixes it" in text
    assert "a.b.c" in text
    assert "set c instead" in text


def test_no_collision_is_no_refusal() -> None:
    refuse_colliding_overrides("my_overrides", [])
