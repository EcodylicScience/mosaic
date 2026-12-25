"""The names that the cameras of a nameless entry are scoped by.

The media index holds such an entry under no group and no sequence
(:func:`~.helpers.is_nameless_entry`), and a media scope labels each of its
cameras by the stem of the camera's first file. A run's scope names the key of
the index, which covers every camera under it.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from typing import TYPE_CHECKING

from .entry import Entry
from .helpers import is_nameless_entry

if TYPE_CHECKING:
    from .dataset import Dataset

__all__ = ["nameless_labels", "split_nameless"]


def nameless_labels(ds: Dataset) -> dict[Entry, set[Entry]]:
    """Return the labels of the cameras of each nameless entry.

    Args:
        ds: The dataset. Never written to.

    Returns:
        The ``(group, sequence)`` label of each camera, by the key that the media
        index holds the entry under. No camera is routed. Empty without a media
        index.
    """
    try:
        cameras = ds.media_scope(None).cameras
    except FileNotFoundError:
        return {}
    labels: dict[Entry, set[Entry]] = {}
    for camera in cameras:
        if is_nameless_entry(*camera.entry):
            labels.setdefault(camera.entry, set()).add((camera.group, camera.sequence))
    return labels


def split_nameless(
    labels: Mapping[Entry, Set[Entry]], selected: Set[Entry]
) -> tuple[frozenset[Entry], frozenset[Entry]]:
    """Return the keys of *labels* that *selected* names whole, and those in part.

    Args:
        labels: The labels of each nameless entry (:func:`nameless_labels`).
        selected: Entries, each camera of a nameless entry named by its label.

    Returns:
        The keys of which *selected* holds every label, and the keys of which it
        holds some and not all. A key with no label in *selected* is in neither.
    """
    whole = frozenset(key for key, named in labels.items() if named <= selected)
    some = frozenset(key for key, named in labels.items() if named & selected)
    return whole, some - whole
