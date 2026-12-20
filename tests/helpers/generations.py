"""Builders for the tests of the generation fence: indexes, records and commits.

An index here is a CSV with one ``key`` column. :func:`commit_over` runs
:func:`~mosaic.core.pipeline.generations.commit_generation` with a stepped clock,
:func:`link_record` creates another writer's record, and :func:`records_of` reads
the records of an index back as the JSON the fence wrote.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import pandas as pd

from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.generations import (
    AppliedRange,
    GenerationBuild,
    GenerationRecord,
    NO_SIDECAR_RULES,
    GenerationWriter,
    SidecarRule,
    SidecarRules,
    commit_generation,
    generation_directory,
    sidecars_over,
)
from mosaic.core.pipeline.index_commit import Accepted, read_index_frame
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.row_families import (
    PendingFinish,
    apply_records,
    register_row_family,
)
from mosaic.core.pipeline.rows_file import (
    Append,
    FeatureParams,
    IndexMutation,
    RowsWriter,
    csv_text,
    list_field,
    parse_rows_file,
    row_cells,
    rows_file_path,
)
from mosaic.core.pipeline.verified_view import process_view
from mosaic.core.pipeline.visibility import OS_VIEW, SharedView
from mosaic.runlog import is_record
from tests.helpers.shared_fs import SteppedClock

__all__ = [
    "ASKED_RULES",
    "INDEX_NAME",
    "WRITER",
    "Appending",
    "AddingCells",
    "Killed",
    "KeyRow",
    "age_records",
    "asked_bytes",
    "commit_over",
    "accepted_rows",
    "foreign_write",
    "frame_of",
    "index_text",
    "key_append",
    "key_row_frame",
    "link_record",
    "params_record",
    "record_numbers",
    "records_of",
    "regress_cells",
    "replace_file",
    "rows_build",
    "track_index",
    "wall_clock_of",
    "write_rows_file",
]

WRITER: Final = GenerationWriter(execution_id="01EXECUTION", process="01PROCESS")
INDEX_NAME: Final = "features/speed/index.csv"
AGED_AT: Final = "2026-01-01T00:00:00Z"
"""The time of a record that retention counts as expired."""


def frame_of(*keys: str) -> pd.DataFrame:
    """A frame with a ``key`` column holding *keys*."""
    return pd.DataFrame({"key": list(keys)})


def index_text(*keys: str) -> bytes:
    """The bytes of an index file holding *keys*."""
    return csv_text(frame_of(*keys)).encode("utf-8")


class Appending:
    """A ``build`` that appends keys to the base and counts its calls."""

    def __init__(
        self,
        *keys: str,
        applied: tuple[AppliedRange, ...] = (),
        sidecars: Mapping[str, bytes] | None = None,
        pending_finishes: tuple[PendingFinish, ...] = (),
    ) -> None:
        self.keys = keys
        self.applied = applied
        self.sidecars = sidecars
        self.pending_finishes = pending_finishes
        self.bases: list[pd.DataFrame] = []

    def __call__(self, base: pd.DataFrame) -> GenerationBuild[int]:
        self.bases.append(base)
        frame = pd.concat([base, frame_of(*self.keys)], ignore_index=True)
        return GenerationBuild(
            frame,
            len(self.bases),
            applied=self.applied,
            sidecars=self.sidecars,
            pending_finishes=self.pending_finishes,
        )


def _real_now() -> datetime:
    return datetime.now(UTC)


def wall_clock_of(clock: SteppedClock) -> Callable[[], datetime]:
    """The wall clock that runs ahead of the real one by the seconds *clock* slept."""
    return lambda: datetime.now(UTC) + timedelta(seconds=clock.now)


def commit_over[V](
    view: SharedView,
    base_dir: Path,
    index: Path,
    build: Callable[[pd.DataFrame], GenerationBuild[V]],
    clock: SteppedClock,
    *,
    writer: GenerationWriter = WRITER,
    rules: SidecarRules | None = None,
    wall_clock: Callable[[], datetime] | None = None,
) -> V:
    """Commit one generation of *index* on the stepped *clock*.

    The wall clock that dates a record's age is the real one unless *wall_clock*
    is given, so a record the test just wrote is young.
    """
    return commit_generation(
        view,
        base_dir,
        index,
        build,
        writer,
        clock=clock,
        sleep=clock.sleep,
        rules=NO_SIDECAR_RULES if rules is None else rules,
        wall_clock=_real_now if wall_clock is None else wall_clock,
    )


def track_index(base_dir: Path, index: Path) -> None:
    """Make *index* tracked with a generation that leaves its rows as they are."""
    _ = commit_over(
        OS_VIEW,
        base_dir,
        index,
        lambda base: GenerationBuild(base.copy(), None),
        SteppedClock(),
    )


def records_of(base_dir: Path, index: Path) -> list[dict[str, object]]:
    """The records of *index* as JSON, in number order."""
    directory = generation_directory(base_dir, index)
    if not directory.is_dir():
        return []
    names = sorted(
        (path for path in directory.iterdir() if path.name.endswith(".json")),
        key=lambda path: int(path.stem),
    )
    return [json.loads(path.read_text(encoding="utf-8")) for path in names]


def record_numbers(base_dir: Path, index: Path) -> list[int]:
    """The generation numbers of the records of *index*, in order."""
    return [int(str(record["generation"])) for record in records_of(base_dir, index)]


def age_records(base_dir: Path, index: Path, *numbers: int, at: str = AGED_AT) -> None:
    """Rewrite the ``at`` of each record of *index* numbered *numbers* to *at*."""
    directory = generation_directory(base_dir, index)
    for number in numbers:
        path = directory / f"{number}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["at"] = at
        staged = directory / f".aged-{number}.tmp"
        _ = staged.write_text(json.dumps(record), encoding="utf-8")
        staged.replace(path)


def link_record(
    base_dir: Path,
    index: Path,
    number: int,
    *,
    base: str,
    digest: str,
    token: str = "another-token",
    writer: GenerationWriter | None = None,
    applied: tuple[AppliedRange, ...] = (),
    sidecars: Mapping[str, str] | None = None,
    at: str = "2026-12-10T14:03:11Z",
) -> None:
    """Create ``<number>.json`` as another writer's complete record."""
    directory = generation_directory(base_dir, index)
    directory.mkdir(parents=True, exist_ok=True)
    record = GenerationRecord(
        generation=number,
        index=index.relative_to(base_dir).as_posix(),
        base=base,
        digest=digest,
        size=0,
        writer=writer or GenerationWriter(execution_id="other", process="other"),
        token=token,
        applied=applied,
        sidecars=sidecars or {},
        pending_finishes=(),
        at=at,
    )
    staged = directory / f".other-{number}.tmp"
    _ = staged.write_bytes(record.to_json())
    os.link(staged, directory / f"{number}.json")
    staged.unlink()


def replace_file(path: Path, data: bytes) -> None:
    """Replace *path* with *data* by rename, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(".replacement.tmp")
    _ = staged.write_bytes(data)
    staged.replace(path)


@dataclass(frozen=True, slots=True)
class AddingCells:
    """A ``build`` that appends the rows of *cells* to the base."""

    cells: Sequence[Mapping[str, str]]

    def __call__(self, base: pd.DataFrame) -> GenerationBuild[None]:
        added = pd.DataFrame(list(self.cells), dtype=str)
        return GenerationBuild(pd.concat([base, added], ignore_index=True), None)


def regress_cells(
    base_dir: Path,
    index: Path,
    older: Sequence[Mapping[str, str]],
    newer: Sequence[Mapping[str, str]],
) -> None:
    """Commit *older* and then *newer* to *index*, verify both, and put *older* back.

    The process's verified view then holds the rows of both while the file holds
    only *older*, as after a stalled writer's late rename.
    """
    commit_over(OS_VIEW, base_dir, index, AddingCells(older), SteppedClock())
    first = index.read_bytes()
    commit_over(OS_VIEW, base_dir, index, AddingCells(newer), SteppedClock())
    _ = process_view().verify(index, generation=record_numbers(base_dir, index)[-1])
    replace_file(index, first)


@dataclass(frozen=True, slots=True)
class KeyRow(RunIndexRowBase):
    """A row of the index the repair tests write: a run and a key."""

    key: str = ""


_ = register_row_family(KeyRow, dedup_keys=["key"], per_entry=False, per_camera=False)


class Killed(BaseException):
    """A writer that died at one operation."""


def key_append(index: str, *keys: str, run_id: str = "r") -> Append:
    """An append of one :class:`KeyRow` per key to *index*."""
    cells = row_cells(
        [KeyRow(abs_path=Path("a.parquet"), run_id=run_id, key=key) for key in keys]
    )
    return Append(index=index, family="KeyRow", cells=tuple(cells))


def key_row_frame(key: str) -> pd.DataFrame:
    """The rows of a :class:`KeyRow` of *key*, as the cells an index file holds."""
    return pd.DataFrame(
        row_cells([KeyRow(abs_path=Path("a.parquet"), run_id="r", key=key)])
    )


def foreign_write(index: Path, keep: list[str], added: pd.DataFrame) -> bytes:
    """Replace *index* with its rows of *keep* and *added*, as the code of main would.

    The code of ``main`` reads an index, adds its rows and writes it back without a
    generation record, so rows another writer appended since its read are dropped.
    """
    held = read_index_frame(index)
    stale = held[held["key"].isin(keep)]
    data = csv_text(pd.concat([stale, added], ignore_index=True)).encode("utf-8")
    atomic_write(index, lambda temporary: temporary.write_bytes(data))
    return data


def accepted_rows(accepted: Accepted | None) -> int | None:
    """The rows that an ``accept_current`` restored, ``None`` when it accepted nothing."""
    return None if accepted is None else accepted.restored


def params_record(index: str, run_id: str, *asked: str) -> FeatureParams:
    """A feature ``params.json`` record asking for *asked*."""
    return FeatureParams(index, run_id, {"asked": list(asked), "last": asked[-1]})


def asked_bytes(*asked: str, last: str | None = None) -> bytes:
    """The bytes of a ``params.json`` that asked for *asked*."""
    document = {"asked": sorted(asked), "last": asked[-1] if last is None else last}
    return json.dumps(document, sort_keys=True).encode("ascii")


def _asked_path(mutation: IndexMutation) -> str:
    assert isinstance(mutation, FeatureParams)
    return f"{mutation.index.rsplit('/', 1)[0]}/{mutation.run_id}/params.json"


def _texts(value: object) -> set[str]:
    if value is None:
        return set()
    return {
        item for item in list_field({"asked": value}, "asked") if isinstance(item, str)
    }


def _asked_merge(current: bytes | None, mutations: Sequence[IndexMutation]) -> bytes:
    document: dict[str, object] = {}
    if current is not None:
        loaded: object = json.loads(current)
        assert is_record(loaded)
        document = dict(loaded)
    asked = _texts(document.get("asked"))
    for mutation in mutations:
        assert isinstance(mutation, FeatureParams)
        asked |= _texts(mutation.document["asked"])
        document["last"] = mutation.document["last"]
    document["asked"] = sorted(asked)
    return json.dumps(document, sort_keys=True).encode("ascii")


ASKED_RULES: Final[SidecarRules] = {
    FeatureParams: SidecarRule(path_of=_asked_path, merge=_asked_merge)
}
"""Feature ``params.json`` as a test merges it: ``asked`` a union, ``last`` the last."""


def write_rows_file(
    base_dir: Path, name: str, mutations: Sequence[IndexMutation], *, end: bool = True
) -> str:
    """Write a rows file of one record per mutation and return its path from the root.

    Args:
        base_dir: The dataset root.
        name: Names the attempt and the process.
        mutations: The records, numbered from 1.
        end: Whether the process ended, which writes the trailer.
    """
    path = rows_file_path(base_dir, "batch", f"E{name}", f"P{name}")
    writer = RowsWriter(
        path,
        batch="batch",
        execution_id=f"E{name}",
        process=f"P{name}",
        host="host",
        boot_id="linux:test",
        pid=1,
        mosaic_version="0",
        acknowledge=lambda count: None,
    )
    for mutation in mutations:
        _ = writer.append([mutation])
    if end:
        writer.end()
    writer.close()
    return path.relative_to(base_dir).as_posix()


def rows_build(
    base_dir: Path,
    file: str,
    first: int,
    last: int,
    index: str,
    *,
    rules: SidecarRules | None = None,
) -> Callable[[pd.DataFrame], GenerationBuild[None]]:
    """A ``build`` that applies records *first* to *last* of a rows file to *index*.

    The sidecars are those the *rules* name, merged over the files as they are.
    """
    read = parse_rows_file((base_dir / file).read_bytes())
    chosen = [
        record.mutation
        for record in read.records
        if first <= record.seq <= last
        and getattr(record.mutation, "index", None) == index
    ]

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        frame = apply_records(base, chosen)
        sidecars = sidecars_over(base_dir, chosen, rules or NO_SIDECAR_RULES)
        return GenerationBuild(
            frame, None, applied=(AppliedRange(file, first, last),), sidecars=sidecars
        )

    return build
