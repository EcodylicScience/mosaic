"""The keypoint selection that the converters of keypoint sources share."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from mosaic.core.track_library.keypoint_selection import (
    Keypoints,
    repeated,
    select_keypoints,
)

NODES = ["nose", "neck", "tail"]


class _Holder(BaseModel):
    keypoints: Keypoints = None


def test_unset_keypoints_write_every_node_in_order() -> None:
    assert select_keypoints(NODES, None, {}) == (NODES, [0, 1, 2])


def test_a_list_selects_by_name_in_its_own_order() -> None:
    names, indices = select_keypoints(NODES, ["tail", "nose"], {})
    assert names == ["tail", "nose"]
    assert indices == [2, 0]


def test_a_missing_name_has_no_index() -> None:
    names, indices = select_keypoints(NODES, ["nose", "wing"], {})
    assert names == ["nose", "wing"]
    assert indices == [0, None]


def test_aliases_rename_before_the_selection() -> None:
    names, indices = select_keypoints(NODES, ["head", "tail"], {"nose": "head"})
    assert names == ["head", "tail"]
    assert indices == [0, 2]


def test_aliases_apply_when_keypoints_are_unset() -> None:
    names, indices = select_keypoints(NODES, None, {"nose": "head"})
    assert names == ["head", "neck", "tail"]
    assert indices == [0, 1, 2]


def test_two_nodes_renamed_to_one_name_are_refused() -> None:
    with pytest.raises(ValueError, match=r"more than one node the name \['x'\]"):
        select_keypoints(NODES, None, {"nose": "x", "neck": "x"})


def test_repeated_names_are_sorted() -> None:
    assert repeated(["b", "a", "b", "c", "a"]) == ["a", "b"]
    assert repeated(["a", "b"]) == []


def test_an_empty_keypoints_list_is_refused_by_the_field_type() -> None:
    with pytest.raises(ValidationError):
        _Holder(keypoints=[])
    assert _Holder(keypoints=None).keypoints is None
    assert _Holder(keypoints=["a"]).keypoints == ["a"]
