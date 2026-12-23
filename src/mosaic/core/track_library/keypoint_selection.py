"""The keypoint selection that the converters of keypoint sources share.

A converter of a source that names its keypoints (a SLEAP skeleton, an ndx-pose
skeleton, the series of an NWB position container) offers the same two params:
``keypoints`` selects and orders the written keypoints by name, and ``aliases``
renames the source's names first. :func:`select_keypoints` applies both.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Final

from pydantic import AfterValidator, Field

from mosaic.core.params import Declared

__all__ = [
    "Aliases",
    "KEYPOINTS_DESCRIPTION",
    "Keypoints",
    "repeated",
    "select_keypoints",
]

KEYPOINTS_DESCRIPTION: Final = (
    "The keypoints to write, by name and in this order, as the columns poseX0, "
    "poseY0, poseX1 and so on. A name that the file lacks is written as NaN. "
    "Unset writes every keypoint of the file in its order. Only a set list is "
    "recorded with the variant."
)

ALIASES_DESCRIPTION: Final = (
    "Renames a keypoint, from its name in the file to its name here, before "
    "keypoints selects by name."
)


def repeated(names: Sequence[str]) -> list[str]:
    """Return the names that occur more than once in *names*, sorted."""
    return sorted({name for name in names if names.count(name) > 1})


def _distinct(names: list[str] | None) -> list[str] | None:
    """Return *names*, refusing a name that the list holds more than once."""
    if names is not None:
        twice = repeated(names)
        if twice:
            msg = f"keypoints names {twice} more than once"
            raise ValueError(msg)
    return names


Keypoints = Annotated[
    list[str] | None,
    Field(min_length=1),
    AfterValidator(_distinct),
    Declared(
        KEYPOINTS_DESCRIPTION, keypoint="name", descriptive_name="Keypoints to use"
    ),
]
"""The ``keypoints`` param: a non-empty list of distinct names, or ``None`` for all."""

Aliases = Annotated[
    dict[str, str],
    Declared(ALIASES_DESCRIPTION, descriptive_name="New names for keypoints"),
]
"""The ``aliases`` param: renames from a name in the file to its name here."""


def select_keypoints(
    node_names: Sequence[str],
    keypoints: Sequence[str] | None,
    aliases: dict[str, str],
) -> tuple[list[str], list[int | None]]:
    """The names of the written keypoints, and each one's position in *node_names*.

    The names in *node_names* are renamed by *aliases* first. A name in
    *keypoints* that no node has gets ``None``.

    Args:
        node_names: The source's keypoint names, in its order.
        keypoints: The names to write in order, or ``None`` for every node.
        aliases: Renames from a name in *node_names* to its name here.

    Raises:
        ValueError: *aliases* give two nodes one name.
    """
    renamed = [aliases.get(name, name) for name in node_names]
    twice = repeated(renamed)
    if twice:
        msg = f"the aliases give more than one node the name {twice}"
        raise ValueError(msg)
    if keypoints is None:
        return renamed, list(range(len(renamed)))
    indices = [renamed.index(name) if name in renamed else None for name in keypoints]
    return list(keypoints), indices
