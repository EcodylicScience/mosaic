"""The sets of synchronized cameras that the media sources declare."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mosaic.core.manifest import MediaScanSource


def declared_camera_sets(
    sources: Iterable[MediaScanSource],
) -> tuple[frozenset[str], ...]:
    """Return the distinct camera sets that *sources* declare.

    Args:
        sources: The media sources of a dataset.

    Returns:
        Each declared set of serials once, in the order of its first
        declaration.
    """
    return tuple(
        dict.fromkeys(
            frozenset(serials) for source in sources for serials in source.camera_sets
        )
    )
