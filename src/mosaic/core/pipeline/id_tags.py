"""The reader of the per-id label format ``id_tags_v1``.

``Dataset.save_id_labels`` writes one array per tag field, each as long as ``ids``,
and each key of its ``metadata`` argument as a one-element array named
``meta__<key>``. :func:`read_id_tags` is the one reader of that layout: the dataset's
``load_id_labels`` and the ``id-tag-columns`` feature both call it, so the two cannot
disagree on what a file holds.
"""

from __future__ import annotations

import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np

from mosaic.core.pipeline._utils import coerce_np

__all__ = ["IdTagsFile", "IdTagsUnreadable", "read_id_tags"]

METADATA_PREFIX: Final = "meta__"
"""The prefix of an array that holds sequence metadata rather than a per-id tag."""

IDS_KEY: Final = "ids"
"""The array that names the ids of the file, in the order of every tag array."""


class IdTagsUnreadable(ValueError):
    """An id-tags file that cannot be read.

    The message names the file.
    """


@dataclass(frozen=True)
class IdTagsFile:
    """What one id-tags file holds.

    Attributes:
        tags: Each id's tags, ``{id: {field: value}}``. An id is a Python scalar,
            and a value keeps the Python type that was stored.
        metadata: The sequence metadata, ``{key: value}`` without the
            ``meta__`` prefix.
    """

    tags: dict[object, dict[str, object]] = field(
        default_factory=dict[object, dict[str, object]]
    )
    metadata: dict[str, object] = field(default_factory=dict[str, object])


def read_id_tags(path: Path) -> IdTagsFile:
    """Read the tags and the sequence metadata of one id-tags file.

    A tag array that is as long as ``ids`` gives each id its own element. Any other
    length gives every id the array's first element.

    Args:
        path: An ``.npz`` written by ``Dataset.save_id_labels``.

    Returns:
        The per-id tags and the metadata.

    Raises:
        IdTagsUnreadable: The file cannot be opened or parsed, or has no ``ids``
            array.
    """
    try:
        with path.open("rb") as handle, np.load(handle, allow_pickle=True) as archive:
            ids = archive[IDS_KEY]
            metadata: dict[str, object] = {}
            fields: dict[str, np.ndarray] = {}
            for key in archive.files:
                if key == IDS_KEY:
                    continue
                if key.startswith(METADATA_PREFIX):
                    metadata[key[len(METADATA_PREFIX) :]] = coerce_np(archive[key][0])
                else:
                    fields[key] = archive[key]
    except (
        OSError,
        ValueError,
        KeyError,
        EOFError,
        zipfile.BadZipFile,
        pickle.UnpicklingError,
    ) as error:
        message = f"cannot read the id tags of {path}: {error}"
        raise IdTagsUnreadable(message) from error
    tags: dict[object, dict[str, object]] = {}
    for position, raw_id in enumerate(ids):
        tags[coerce_np(raw_id)] = {
            name: coerce_np(
                values[position] if values.shape[0] == ids.shape[0] else values[0]
            )
            for name, values in fields.items()
        }
    return IdTagsFile(tags=tags, metadata=metadata)
