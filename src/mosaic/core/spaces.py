"""The spaces a track table's spatial columns are measured in.

This leaf imports only the standard library. A reader of a declared space, such
as a definition's sidecar, or of what a tracks row records of its schema, avoids
loading pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeIs

__all__ = ["TRACK_SPACES", "TableSchema", "TrackSpace", "is_track_space"]

type TrackSpace = Literal["image_px", "plane_cm", "world_m", "body_lengths"]
"""What a table's spatial columns are measured in, and against what.

- ``"image_px"``: video pixels of the view the producer read. ``mosaic_v1`` and
  everything extending it use it. A coordinate is drawn as it stands only in this
  space: an overlay or a crop places it on the frame directly.
- ``"plane_cm"``: centimeters in the image plane, for archived tables whose
  pixel factor cannot be recovered (``mosaic_cm_v1``, ``trex_v1``). Nothing draws
  it, though a planar feature computes in it.
- ``"world_m"``: meters in a calibrated world frame, right-handed with +Z up,
  for a multi-view or fused producer (``mosaic_world_v1``). It has three axes and
  reaches a video only through a projection with the recording's calibration.
- ``"body_lengths"``: positions divided by one body length per sequence, the output
  of ``scale-to-bl`` in ``convert`` mode. No schema family declares it. A feature
  run records it as the space of its output (``_output_track_space`` in
  ``params.json``), and only a feature that declares it, or every space, accepts
  it. It is named for the unit and is not the ``body-length`` feature.

A schema family declares its space. The columns cannot identify it: a centimeter
table and a pixel table both have ``X`` and ``Y`` columns, and each reads as a
plausible number.
"""

TRACK_SPACES: Final[tuple[TrackSpace, ...]] = (
    "image_px",
    "plane_cm",
    "world_m",
    "body_lengths",
)
"""Every :data:`TrackSpace`, in a stable order for messages and iteration."""


def is_track_space(value: object) -> TypeIs[TrackSpace]:
    """Whether *value* is one of :data:`TRACK_SPACES`."""
    return isinstance(value, str) and value in TRACK_SPACES


@dataclass(frozen=True, slots=True)
class TableSchema:
    """The schema that one tracks table records.

    Attributes:
        name: The ``std_format`` cell, ``""`` for a row written before that column.
        base: The ``std_format_base`` cell, the nearest built-in schema that the
            schema builds on, ``""`` when none is recorded.
        space: The ``std_format_space`` cell, ``""`` when none is recorded. Text,
            so that a space which only a later release knows is copied.
    """

    name: str
    base: str = ""
    space: str = ""
