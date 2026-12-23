"""Entries whose output a row records by digest, and the writers that fence them.

A row of :class:`FencedRow` names the file or the directory an entry's output lives
in and the digest of what it held. :func:`attempt` writes an attempt that rowed
entries as a worker leaves one, :func:`take_over_token` puts a takeover token in an
output's claim directory, which fences the entry for the commit, and :class:`Changing`
and :class:`Fresh` change an output while a wait on a stepped clock runs.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.file_digest import handle_digest
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.markers import new_inflight
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.rows_file import Append, row_cells
from tests.helpers.batch_attempts import (
    WrittenAttempt,
    entry_end_line,
    entry_start_line,
    run_id_line,
    write_attempt,
)
from tests.helpers.commits import BATCH, execution_id
from tests.helpers.shared_fs import SteppedClock

__all__ = [
    "INDEX",
    "S1",
    "S2",
    "Changing",
    "Entry",
    "FencedRow",
    "Fresh",
    "attempt",
    "bytes_digest",
    "fenced_append",
    "key_of",
    "output_path",
    "put",
    "put_directory",
    "row_of",
    "take_over_token",
]

INDEX: Final = "fenced/index.csv"

type Entry = tuple[str, str]

S1: Final[Entry] = ("g", "s1")
S2: Final[Entry] = ("g", "s2")


@dataclass(frozen=True, slots=True)
class FencedRow(RunIndexRowBase):
    """A row of an entry whose output is a file or a directory."""

    group: str = ""
    sequence: str = ""
    output_digest: str = ""
    note: str = ""


_ = register_row_family(
    FencedRow,
    dedup_keys=["run_id", "group", "sequence"],
    per_entry=True,
    per_camera=False,
    output_column="abs_path",
)


def key_of(entry: Entry) -> str:
    return f"{entry[0]}__{entry[1]}"


def bytes_digest(content: bytes) -> str:
    """The digest a row records for a file that holds *content*."""
    return handle_digest(io.BytesIO(content))


def output_path(ds: Dataset, entry: Entry) -> Path:
    return ds.base_dir / "out" / f"{key_of(entry)}.bin"


def put(ds: Dataset, entry: Entry, content: bytes) -> Path:
    """Write the file output of *entry*, replacing what it holds."""
    path = output_path(ds, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def put_directory(ds: Dataset, entry: Entry, files: Mapping[str, bytes]) -> Path:
    """Write the directory output of *entry*."""
    directory = ds.base_dir / "out" / key_of(entry)
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_bytes(content)
    return directory


def row_of(
    entry: Entry, digest: str, *, run_id: str = "r", name: str | None = None
) -> FencedRow:
    stored = f"out/{name or key_of(entry)}" + ("" if name else ".bin")
    return FencedRow(
        abs_path=Path(stored),
        run_id=run_id,
        group=entry[0],
        sequence=entry[1],
        output_digest=digest,
    )


def fenced_append(
    rows: Sequence[RunIndexRowBase],
    *,
    index: str = INDEX,
    family: str = "FencedRow",
    started_at: str | None = None,
) -> Append:
    cells = row_cells(list(rows))
    if started_at is not None:
        cells = [{**row, "started_at": started_at} for row in cells]
    return Append(index=index, family=family, cells=tuple(cells))


def attempt(
    ds: Dataset,
    number: int,
    rows: Sequence[RunIndexRowBase],
    *,
    entries: Sequence[Entry] = (S1,),
    generation: int = -1,
    batch: str = BATCH,
    index: str = INDEX,
    family: str = "FencedRow",
    started_at: str | None = None,
) -> WrittenAttempt:
    """Write attempt *number*, which rowed *entries* and recorded *rows*."""
    lines: list[Mapping[str, object]] = [
        run_id_line("r", rows_in=[(index, "r")], generation=generation)
    ]
    for entry in entries:
        lines.append(entry_start_line(key_of(entry)))
        lines.append(entry_end_line(key_of(entry), rowed=True))
    return write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        [fenced_append(rows, index=index, family=family, started_at=started_at)]
        if rows
        else [],
        extra_lines=lines,
    )


def take_over_token(
    directory: Path, creator: str, *, content: str | None = None
) -> Path:
    """A takeover token in *directory* that the attempt *creator* created."""
    marker = new_inflight(
        execution_id=creator, host="worker-host", pid=4242, phase=None, idle_seconds=0
    )
    path = directory / f".mosaic-inflight.taken-{execution_id(900)}.abcdef123456"
    path.write_text(marker.model_dump_json() if content is None else content)
    return path


class Changing(SteppedClock):
    """A clock that runs each action of *steps* once its sleeps carry it past its time."""

    def __init__(self, steps: Sequence[tuple[float, Callable[[], None]]]) -> None:
        super().__init__()
        self.steps = list(steps)

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        while self.steps and self.now >= self.steps[0][0]:
            _, action = self.steps.pop(0)
            action()


class Fresh(SteppedClock):
    """A clock that runs *action* once its sleeps carry it to *at* seconds."""

    def __init__(self, at: float, action: Callable[[], None]) -> None:
        super().__init__()
        self.at = at
        self.action = action
        self.done = False

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        if not self.done and self.now >= self.at:
            self.done = True
            self.action()
