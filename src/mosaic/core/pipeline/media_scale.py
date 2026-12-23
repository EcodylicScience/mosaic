"""The scale an entry's media records, and the cell that a run records of reading it.

A calibration is recorded per video with
:meth:`~mosaic.core.dataset.Dataset.set_media_calibration`. A feature that reads it
for an entry reads the one of the camera of the entry's tracks, direct or behind a
feature input (``DriftReads.input_cameras``), which is what
:func:`entry_media_scales` returns. A named camera that the media index does not list is
read as recording no scale. An entry with no one named camera otherwise reads every
camera's scale, and cameras that disagree are refused.
:func:`scale_cameras` builds that question from the recorded cells, so a run and
the drift scan ask it the same way. That scale enters no run id and no composition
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

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry

__all__ = [
    "CameraScalesDisagree",
    "MEDIA_SCALE_UNRECORDED",
    "entry_media_scale_cells",
    "entry_media_scales",
    "media_scale_cell",
    "scale_cameras",
]

MEDIA_SCALE_UNRECORDED = "cm_per_pixel=unrecorded"
"""The cell of an entry whose media records no usable scale now.

It is not blank, so it differs from every cell a run recorded of a scale it read, and
from a row that recorded none.
"""


class CameraScalesDisagree(ValueError):
    """The cameras of one entry record different scales, and no camera was named.

    Attributes:
        cameras: The entry's cameras, sorted.
    """

    def __init__(self, message: str, cameras: Iterable[str]) -> None:
        super().__init__(message)
        self.cameras: list[str] = sorted(cameras)


def media_scale_cell(scale: float | None) -> str:
    """The ``consumed_media_scale`` cell of an entry that reads *scale*.

    Args:
        scale: Centimeters per pixel, or ``None`` when the entry records none.

    Returns:
        ``cm_per_pixel=<scale>`` spelled with ``repr``, as the media index spells it,
        or :data:`MEDIA_SCALE_UNRECORDED`.
    """
    return MEDIA_SCALE_UNRECORDED if scale is None else f"cm_per_pixel={scale!r}"


def scale_cameras(
    entries: Iterable[Entry], tracks_cameras: Mapping[Entry, str]
) -> dict[Entry, str | None]:
    """The camera whose scale each of *entries* reads, given their tracks cameras.

    Args:
        entries: The ``(group, sequence)`` entries that are read.
        tracks_cameras: The camera of the tracks behind each entry, ``""`` for a
            blank cell.

    Returns:
        Per entry that camera, or ``None`` for a blank cell and for an entry the
        map does not hold.
    """
    return {entry: tracks_cameras.get(entry) or None for entry in entries}


def entry_media_scales(
    ds: Dataset, cameras: Mapping[Entry, str | None]
) -> dict[Entry, float | ValueError | None]:
    """The scale each entry's media records for its camera.

    One read of the media index serves every entry.

    Args:
        ds: The dataset.
        cameras: Each ``(group, sequence)`` entry to read, with the camera whose
            rows to read, or ``None`` to read every camera's scale, which must
            then agree (:func:`scale_cameras`). No entries read nothing from the
            media index.

    Returns:
        Per entry its ``cm_per_pixel``, ``None`` when it records none, as for a
        camera that the media index does not list, or the ``ValueError`` that its
        record raised: a camera with two scales, or cameras that disagree.
    """
    if not cameras:
        return {}
    rows = ds.read_media_index()
    scales: dict[Entry, float | ValueError | None] = {}
    for entry, camera in cameras.items():
        try:
            scales[entry] = ds.media_calibration(*entry, camera=camera, rows=rows)
        except ValueError as error:
            scales[entry] = error
    return scales


def entry_media_scale_cells(
    ds: Dataset, cameras: Mapping[Entry, str | None]
) -> dict[Entry, str]:
    """The ``consumed_media_scale`` cell each entry would record now.

    An entry whose scale cannot be read is :data:`MEDIA_SCALE_UNRECORDED`: a run that
    computes it raises the error that says why.

    Args:
        ds: The dataset.
        cameras: The entries and their cameras, as :func:`entry_media_scales`
            takes them.
    """
    return {
        entry: media_scale_cell(None if isinstance(scale, ValueError) else scale)
        for entry, scale in entry_media_scales(ds, cameras).items()
    }
