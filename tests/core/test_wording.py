"""The phrases that mosaic's messages share."""

from __future__ import annotations

import pytest

from mosaic.core.wording import and_listed, counted


@pytest.mark.parametrize(
    ("count", "phrase"),
    [(0, "0 keypoints"), (1, "1 keypoint"), (2, "2 keypoints")],
)
def test_a_count_is_singular_only_at_one(count: int, phrase: str) -> None:
    assert counted(count, "keypoint") == phrase


@pytest.mark.parametrize(
    ("items", "phrase"),
    [
        ([], ""),
        (["a"], "a"),
        (["a", "b"], "a and b"),
        (["a", "b", "c"], "a, b and c"),
        (["a", "b", "c", "d"], "a, b, c and d"),
    ],
)
def test_a_list_reads_as_prose(items: list[str], phrase: str) -> None:
    assert and_listed(items) == phrase
