"""The content of the authored labels a feature reads, as a term of its identity.

An authored label row records no ``run_id``: no recipe produced it, so the variant
that :func:`~mosaic.core.pipeline.labels_source.resolve_labels_source` collects names
nothing, and an edit of the file would leave the identifier of every feature that
reads it in place. :func:`authored_labels_digest` answers for those rows instead,
with a digest of what their files hold.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from mosaic.core.pipeline._utils import coerce_np, hash_params
from mosaic.core.pipeline.file_digest import file_digest

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["authored_labels_digest", "labels_file_digest"]

_ABSENT_FILE: Final = ""
"""The digest of a row whose file is gone, so that its removal moves the identity."""


def labels_file_digest(path: Path) -> str:
    """A digest of what the label file at *path* holds.

    An ``.npz`` is digested over the name, dtype, shape and values of each of its
    arrays, so rewriting the same arrays gives the same digest although the archive
    stamps the time it was written into its bytes. A value of an object array is
    digested by its type and its text, so shared string objects, which a pickle
    records by reference, do not change the digest. Any other file, and an
    ``.npz`` that is not an archive, is digested by its bytes with
    :func:`~mosaic.core.pipeline.file_digest.file_digest`.

    Raises:
        OSError: The file cannot be read.
    """
    if path.suffix != ".npz" or not zipfile.is_zipfile(path):
        return file_digest(path)
    digest = hashlib.blake2b(digest_size=8)
    with path.open("rb") as handle, np.load(handle, allow_pickle=True) as archive:
        for name in sorted(archive.files):
            values = archive[name]
            digest.update(json.dumps([name, str(values.dtype), values.shape]).encode())
            if values.dtype == object:
                for value in values.ravel().tolist():
                    stored = coerce_np(value)
                    digest.update(f"{type(stored).__name__}:{stored!r};".encode())
            else:
                digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def authored_labels_digest(ds: Dataset, kind: str, rows: pd.DataFrame) -> str | None:
    """One digest over the authored rows among the selected *rows* of a labels *kind*.

    The digest covers the sorted ``(kind, group, sequence, file digest)`` of each row
    that records no ``run_id``, each file measured off disk. A row whose file is gone
    contributes an empty file digest.

    Args:
        ds: The dataset that resolves each row's path.
        kind: The labels kind the rows belong to.
        rows: The rows a feature reads, as
            :func:`~mosaic.core.pipeline.labels_index.select_label_variant_rows`
            returns them.

    Returns:
        The digest, or ``None`` when no selected row is authored.
    """
    members: list[tuple[str, str, str, str]] = []
    for _, row in rows.iterrows():
        if str(row["run_id"]):
            continue
        raw_path = str(row.get("abs_path", "")).strip()
        path = ds.resolve_path(raw_path) if raw_path else None
        content = (
            labels_file_digest(path)
            if path is not None and path.exists()
            else _ABSENT_FILE
        )
        members.append((kind, str(row["group"]), str(row["sequence"]), content))
    if not members:
        return None
    return hash_params(sorted(members))
