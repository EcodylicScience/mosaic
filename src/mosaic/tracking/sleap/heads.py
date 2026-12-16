"""The SLEAP model heads that form a top-down model, and how a refusal names one."""

from __future__ import annotations

from typing import Final

__all__ = ["CENTROID_HEAD", "INSTANCE_HEADS", "TOP_DOWN_HEADS", "head_named"]

CENTROID_HEAD: Final = "centroid"
"""The head of the first model of a top-down pair, which finds each animal."""

INSTANCE_HEADS: Final = frozenset({"centered_instance", "multi_class_topdown"})
"""The heads of the second model of a top-down pair, which follows a centroid."""

TOP_DOWN_HEADS: Final = INSTANCE_HEADS | {CENTROID_HEAD}
"""The heads that are one half of a top-down model."""


def head_named(head: str) -> str:
    """Return how a refusal names a SLEAP model of *head*, ``""`` for no head."""
    return f"a {head} model" if head else "a model whose config names no head"
