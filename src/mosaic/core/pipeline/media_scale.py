"""The scale an entry's media records, and the cell that a run records of reading it.

A calibration is recorded per video with
:meth:`~mosaic.core.dataset.Dataset.set_media_calibration`. A feature that reads it
for an entry reads the one of the camera that a tracker reads, which is what
:func:`entry_media_scales` returns. That scale enters no run id and no composition
of ``media_raw``, which other features consume without reading it. A run that read
it records :func:`media_scale_cell` of each entry in ``consumed_media_scale``, and
the cache check and the drift scan compare that cell with the scale the media
records now.

A blank cell means the row read no media scale: an explicit scale, or a feature that
reads none. Only a non-blank cell is compared by a reader that does not know the
feature, so such a row is never drifted by a recalibration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.core.pipeline.consumed_camera import consumed_cameras, first_cameras
from mosaic.core.pipeline.entry_cameras import resolve_entry_media

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry

__all__ = [
    "MEDIA_SCALE_UNRECORDED",
    "entry_media_scale_cells",
    "entry_media_scales",
    "media_scale_cell",
]

MEDIA_SCALE_UNRECORDED = "cm_per_pixel=unrecorded"
"""The cell of an entry whose media records no usable scale now.

It is not blank, so it differs from every cell a run recorded of a scale it read, and
from a row that recorded none.
"""


def media_scale_cell(scale: float | None) -> str:
    """The ``consumed_media_scale`` cell of an entry that reads *scale*.

    Args:
        scale: Centimeters per pixel, or ``None`` when the entry records none.

    Returns:
        ``cm_per_pixel=<scale>`` spelled with ``repr``, as the media index spells it,
        or :data:`MEDIA_SCALE_UNRECORDED`.
    """
    return MEDIA_SCALE_UNRECORDED if scale is None else f"cm_per_pixel={scale!r}"


def entry_media_scales(
    ds: Dataset, entries: Sequence[Entry]
) -> dict[Entry, float | ValueError | None]:
    """The scale each entry's media records, read from the camera a tracker reads.

    One resolution of the cameras and one read of the media index serve every entry.
    An entry whose media does not resolve has no camera, and ``None`` reads every
    camera's scale, which must then agree.

    Args:
        ds: The dataset.
        entries: The ``(group, sequence)`` entries to read. No entries read nothing
            from the media index.

    Returns:
        Per entry its ``cm_per_pixel``, ``None`` when it records none, or the
        ``ValueError`` that its record raised: a camera with two scales, or cameras
        that disagree.
    """
    if not entries:
        return {}
    consumed = first_cameras(
        consumed_cameras(
            "media-scale", resolve_entry_media(ds, list(entries)), report_skipped=False
        )
    )
    rows = ds.read_media_index()
    scales: dict[Entry, float | ValueError | None] = {}
    for entry in entries:
        media = consumed.get(entry)
        camera = None if media is None or isinstance(media, Exception) else media.camera
        try:
            scales[entry] = ds.media_calibration(*entry, camera=camera, rows=rows)
        except ValueError as error:
            scales[entry] = error
    return scales


def entry_media_scale_cells(ds: Dataset, entries: Sequence[Entry]) -> dict[Entry, str]:
    """The ``consumed_media_scale`` cell each entry would record now.

    An entry whose scale cannot be read is :data:`MEDIA_SCALE_UNRECORDED`: a run that
    computes it raises the error that says why.

    Args:
        ds: The dataset.
        entries: The ``(group, sequence)`` entries to read.
    """
    return {
        entry: media_scale_cell(None if isinstance(scale, ValueError) else scale)
        for entry, scale in entry_media_scales(ds, entries).items()
    }
