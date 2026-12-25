"""The id of a recipe step that a plan expands per camera: ``<step>@<camera>``."""

from __future__ import annotations

from typing import Final

__all__ = ["EXPANSION_SEPARATOR", "expanded_step_id", "split_step_id"]

EXPANSION_SEPARATOR: Final = "@"
"""What separates a recipe step's id from a camera in an expanded id."""


def expanded_step_id(step_id: str, camera: str) -> str:
    """Return the id of the recipe step *step_id* expanded for *camera*."""
    return f"{step_id}{EXPANSION_SEPARATOR}{camera}"


def split_step_id(step_id: str) -> tuple[str, str]:
    """Split the id of a planned step into its recipe step and its camera.

    The split is at the first ``@``: the id of a planned recipe step holds none,
    because validation refuses it, while a camera's name may hold one.

    An id recorded before that refusal may itself hold ``@``. A reader of
    recorded ids therefore asks the plan's expansions and does not split.

    Args:
        step_id: The id of a planned step.

    Returns:
        The recipe step's id and the camera, ``""`` for an id with no separator.
    """
    step, _, camera = step_id.partition(EXPANSION_SEPARATOR)
    return step, camera
