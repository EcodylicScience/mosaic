"""The sets of synchronized cameras that the media sources declare.

An imgstore without a sync uuid does not say which other stores were recorded
with it. A declared set says it: the stores of its serials that share a base name
are the cameras of one recording.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .store_division import store_base_name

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


def camera_set_of(
    camera_serial: str, sync_uuid: str, camera_sets: Iterable[frozenset[str]]
) -> frozenset[str]:
    """Return the declared set that groups a store.

    Args:
        camera_serial: The store's camera serial, ``""`` without one.
        sync_uuid: The store's sync uuid, ``""`` without one.
        camera_sets: The declared sets, in which a serial occurs once.

    Returns:
        The set that holds the serial. It is empty for a serial of no set, and
        for a store with a sync uuid, which names the store's recording itself.
    """
    if sync_uuid:
        return frozenset()
    for serials in camera_sets:
        if camera_serial in serials:
            return serials
    return frozenset()


def store_sequence_name(
    dirname: str,
    camera_serial: str,
    sync_uuid: str,
    camera_sets: Iterable[frozenset[str]],
) -> str:
    """Return the name that a store shares with the other cameras of its recording.

    Args:
        dirname: The name of the store's directory.
        camera_serial: The store's camera serial, ``""`` without one.
        sync_uuid: The store's sync uuid, ``""`` without one.
        camera_sets: The declared sets.

    Returns:
        The directory name without its ``.<camera_serial>`` suffix for a store
        with a sync uuid or of a declared set. Any other store is a recording of
        its own and keeps the whole name, so ``rec.A`` and ``rec.B`` stay apart.
    """
    if sync_uuid or camera_set_of(camera_serial, sync_uuid, camera_sets):
        return store_base_name(dirname, camera_serial)
    return dirname
