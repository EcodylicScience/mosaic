"""The clocks root: one index row per camera or linked-data stream of an entry.

``clocks/index.csv`` has one :class:`ClockRow` per
``(group, sequence, camera, stream)``. A row names its per-frame payload in
``abs_path``, and the cell is blank for a closed-form clock, which has none.
:func:`read_clock_rows` reads the rows without taking the lock or writing.

The row is not an :class:`~mosaic.core.pipeline.index_csv.IndexRowBase`, which
refuses a blank path. The root therefore registers no reconcilable index: no
pass drops a row for the file it names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.pipeline.index_csv import (
    IndexCSV,
    SchemaRowBase,
    family_index,
    index_records,
    project_to_schema,
)
from mosaic.core.pipeline.index_commit import overlaid_index, read_index_frame
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.verified_view import index_present

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "CLOCKS_ROOT",
    "ClockRow",
    "clock_index",
    "clock_index_path",
    "read_clock_rows",
]

CLOCKS_ROOT: Final = "clocks"
"""The root key, which the default manifest also uses as the directory name."""

_NUMBER_COLUMNS: Final = (
    "offset_s",
    "rate_hz",
    "frame_number_offset",
    "period_s",
    "residual_s",
)
"""The number columns that may be unset, stored as text."""


def _optional_number(cell: str) -> float | None:
    """Return the number in *cell*, ``None`` for a blank cell.

    Raises:
        ValueError: The cell is neither blank nor a number.
    """
    return float(cell) if cell else None


@dataclass(frozen=True, slots=True)
class ClockRow(SchemaRowBase):
    """The clock of one camera or linked-data stream of an entry.

    An unset number is a blank cell, so the number columns that may be unset hold
    text: the number's own, or ``""``.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        camera: The camera, ``""`` for a camera without a name. For a stream,
            the camera it belongs to.
        stream: The linked-data stream, ``""`` for a camera.
        kind: How the frames are timed, a
            :data:`~mosaic.core.session_clock.ClockKind`.
        provenance: A :data:`~mosaic.core.session_clock.ClockProvenance`.
        clock_id: The device clock that the source times are on.
        offset_s: The declared seconds added to the source time.
        rate_hz: The frame rate of a rate clock.
        frame_number_offset: The declared count subtracted from the counter.
        anchors: The anchor table's path, ``""`` when the clock uses none.
        period_s: The seconds between two frames, or between two counts.
        n_frames: The number of recorded frames.
        n_gaps: The number of holes in the recording.
        max_gap_s: The longest session time across a hole, 0 without one.
        residual_s: The fit residual of an estimated clock.
        abs_path: The per-frame payload, ``""`` for a closed-form clock.
        digest: The digest of the payload's bytes, ``""`` without a payload.
        source: What the row was built from, as JSON.
        builder_version: The version of the rules that built the row.

    Raises:
        ValueError: A number column holds text that is not a number.
    """

    group: str
    sequence: str
    camera: str
    stream: str
    kind: str
    provenance: str
    clock_id: str
    offset_s: str
    rate_hz: str
    frame_number_offset: str
    anchors: str
    period_s: str
    n_frames: int
    n_gaps: int
    max_gap_s: float
    residual_s: str
    abs_path: str
    digest: str
    source: str
    builder_version: str

    def __post_init__(self) -> None:
        for column in _NUMBER_COLUMNS:
            _ = _optional_number(getattr(self, column))


_COLUMNS: Final = tuple(field.name for field in fields(ClockRow))


CLOCK_FAMILY = register_row_family(
    ClockRow,
    dedup_keys=["group", "sequence", "camera", "stream"],
    adopt=partial(project_to_schema, columns=_COLUMNS),
    per_entry=False,
    per_camera=False,
)


def clock_index_path(ds: Dataset) -> Path:
    """Return the clocks index, which may not exist yet."""
    return ds.get_root(CLOCKS_ROOT) / "index.csv"


def clock_index(path: Path) -> IndexCSV[ClockRow]:
    """Open the clocks index at *path*."""
    return family_index(path, CLOCK_FAMILY)


def _row_of(path: Path, record: Mapping[str, str]) -> ClockRow:
    """Return the row that *record*, a row of the index at *path*, holds.

    Raises:
        ValueError: A number cell does not hold its column's number.
    """

    def number[V](column: str, parse: Callable[[str], V]) -> V:
        try:
            return parse(record[column])
        except ValueError as exc:
            stream = f", stream {record['stream']!r}" if record["stream"] else ""
            msg = (
                f"{path}: the row of group {record['group']!r}, sequence "
                f"{record['sequence']!r}, camera {record['camera']!r}{stream} "
                f"cannot be read: {column} holds {record[column]!r}. Remove the "
                "index and run `mosaic clocks build`."
            )
            raise ValueError(msg) from exc

    for column in _NUMBER_COLUMNS:
        _ = number(column, _optional_number)
    return ClockRow(
        group=record["group"],
        sequence=record["sequence"],
        camera=record["camera"],
        stream=record["stream"],
        kind=record["kind"],
        provenance=record["provenance"],
        clock_id=record["clock_id"],
        offset_s=record["offset_s"],
        rate_hz=record["rate_hz"],
        frame_number_offset=record["frame_number_offset"],
        anchors=record["anchors"],
        period_s=record["period_s"],
        n_frames=number("n_frames", int),
        n_gaps=number("n_gaps", int),
        max_gap_s=number("max_gap_s", float),
        residual_s=record["residual_s"],
        abs_path=record["abs_path"],
        digest=record["digest"],
        source=record["source"],
        builder_version=record["builder_version"],
    )


def read_clock_rows(ds: Dataset) -> list[ClockRow]:
    """Return the rows of *ds*'s clocks index, none for an absent root or index.

    Reads without the lock and writes nothing. One damaged number cell fails the
    read of the whole index.

    Raises:
        ValueError: A number cell does not hold its column's number. The message
            names the index, the row, the column and the cell's text.
    """
    if not ds.has_root(CLOCKS_ROOT):
        return []
    path = clock_index_path(ds)
    if not index_present(path):
        return []
    # The cells as text: a typed read widens a whole-number column that holds a
    # fraction, and the error would then name an intact row.
    cells = overlaid_index(path)
    if cells is None:
        cells = read_index_frame(path)
    return [_row_of(path, record) for record in index_records(cells)]
