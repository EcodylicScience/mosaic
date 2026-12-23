"""The entries a batch owes: one record, written once beside the batch's rows files.

``.mosaic/rows/<batch>/expected-entries.json`` holds

.. code-block:: json

    {"expected_format": 1, "batch": "01MA1BAE", "written_by": "mosaic-queue 0.8.0",
     "at": "2026-12-17T07:29:16Z",
     "tasks": {"0": [["g", "s1"], ["g", "s2"]], "1": [["g", "s3"]]}}

``tasks`` maps a task, as a rows file's header names it, to its entries. A batch
without tasks has the one key ``""``. An entry is ``[group, sequence]``, or
``[group, sequence, camera]`` where the writer knows the cameras. ``"tasks": null``
marks a producer that writes one row per run.

The record is created once, as a generation record is: a complete temporary file is
linked to the name. A reader never finds a partial record, and a second writer
loses the link. It reads what the winner wrote. It returns when the winner holds the
same entries and raises :class:`ExpectedEntriesDiffer` when it holds others. A writer
that adopts takes whatever it finds. The record is never rewritten, and it goes with
its batch directory.

The name is not a rows file (``.jsonl``). The commit's listings do not see it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TypeIs

from mosaic.core.entry import CameraEntry, Entry
from mosaic.runlog import is_record

from .generations import link_new
from .rows_file import check_batch_name
from .visibility import (
    OS_VIEW,
    Observation,
    SharedView,
    read_visible,
    wait_until,
    directory_changes_allowed,
)

__all__ = [
    "ExpectedEntries",
    "ExpectedEntriesDiffer",
    "read_expected_entries",
    "write_expected_entries",
]

_EXPECTED_FORMAT: Final = 1
_NAME: Final = "expected-entries.json"
_FILE_MODE: Final = 0o666
_DIRECTORY_MODE: Final = 0o777
_ENTRY_WIDTHS: Final = (2, 3)
_SHOWN: Final = 5

type _Judged = Entry | CameraEntry


class ExpectedEntriesDiffer(RuntimeError):
    """A batch already holds a record of other entries than the writer's."""


@dataclass(frozen=True, slots=True)
class ExpectedEntries:
    """The record of a batch's expected entries.

    Attributes:
        batch: The batch.
        written_by: The writer, such as ``mosaic-queue 0.8.0``.
        at: When the record was written, ``YYYY-MM-DDTHH:MM:SSZ``.
        tasks: The entries of each task, sorted and without repeats, by the task's
            name. ``None`` for a producer that writes one row per run.
    """

    batch: str
    written_by: str
    at: str
    tasks: Mapping[str, Sequence[_Judged]] | None

    @property
    def entries(self) -> frozenset[_Judged]:
        """Every entry the batch owes, whichever task owed it."""
        if self.tasks is None:
            return frozenset()
        return frozenset(entry for entries in self.tasks.values() for entry in entries)


def _path(base_dir: Path, batch: str) -> Path:
    check_batch_name(batch)
    return base_dir / ".mosaic" / "rows" / batch / _NAME


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _entry(raw: Sequence[object], where: str) -> _Judged:
    """The entry *raw* names: a group, which may be empty, a sequence and any camera."""
    parts = [part for part in raw if isinstance(part, str)]
    named = parts[1:]
    if len(parts) != len(raw) or len(parts) not in _ENTRY_WIDTHS or not all(named):
        msg = (
            f"{where}: an entry is [group, sequence] or [group, sequence, camera] "
            f"of text, with a sequence and a camera that are not empty, not "
            f"{list(raw)!r}"
        )
        raise ValueError(msg)
    if len(parts) == 2:
        return (parts[0], parts[1])
    return (parts[0], parts[1], parts[2])


def _sorted(tasks: Mapping[str, Iterable[_Judged]]) -> dict[str, tuple[_Judged, ...]]:
    """*tasks* by sorted task name, each task's entries sorted and without repeats."""
    return {
        task: tuple(sorted(set(entries))) for task, entries in sorted(tasks.items())
    }


def _checked(
    tasks: Mapping[str, Sequence[Sequence[str]]] | None, where: str
) -> dict[str, tuple[_Judged, ...]] | None:
    if tasks is None:
        return None
    return _sorted(
        {
            task: [_entry(entry, where) for entry in entries]
            for task, entries in tasks.items()
        }
    )


def _document(record: ExpectedEntries) -> bytes:
    tasks = (
        None
        if record.tasks is None
        else {
            task: [list(entry) for entry in entries]
            for task, entries in record.tasks.items()
        }
    )
    payload = {
        "expected_format": _EXPECTED_FORMAT,
        "batch": record.batch,
        "written_by": record.written_by,
        "at": record.at,
        "tasks": tasks,
    }
    return (json.dumps(payload) + "\n").encode("ascii")


def _parse(data: bytes, batch: str, path: Path) -> ExpectedEntries:
    """The record in *data*.

    Raises:
        ValueError: *data* is no expected-entries record of *batch*.
    """
    refusal = f"{path} is not an expected-entries record of batch {batch}"
    try:
        raw: object = json.loads(data)
    except ValueError:
        raise ValueError(f"{refusal}: it is not JSON") from None
    if not is_record(raw):
        raise ValueError(refusal)
    written_by = raw.get("written_by")
    at = raw.get("at")
    if (
        raw.get("expected_format") != _EXPECTED_FORMAT
        or raw.get("batch") != batch
        or not isinstance(written_by, str)
        or not isinstance(at, str)
        or "tasks" not in raw
    ):
        raise ValueError(refusal)
    tasks = raw["tasks"]
    if tasks is None:
        return ExpectedEntries(batch, written_by, at, None)
    if not is_record(tasks):
        raise ValueError(refusal)
    parsed: dict[str, list[_Judged]] = {}
    for task, entries in tasks.items():
        if not _is_list(entries):
            raise ValueError(refusal)
        parsed[task] = []
        for entry in entries:
            if not _is_list(entry):
                raise ValueError(refusal)
            parsed[task].append(_entry(entry, path.as_posix()))
    return ExpectedEntries(batch, written_by, at, _sorted(parsed))


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_expected_entries(
    base_dir: Path, batch: str, *, view: SharedView = OS_VIEW
) -> ExpectedEntries | None:
    """Read the record of *batch*, ``None`` while this host does not see one.

    Reads only.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        view: The file operations of this host's view of the mount.

    Returns:
        The record, or ``None`` when the batch has none or this host cannot see it.

    Raises:
        ValueError: *batch* is no batch name, or the file is no expected-entries
            record of it.
    """
    path = _path(base_dir, batch)
    view.refresh_directory(path.parent)
    try:
        data = read_visible(view, path)
    except FileNotFoundError:
        return None
    return _parse(data, batch, path)


def _found_after_exists(
    base_dir: Path, batch: str, view: SharedView
) -> ExpectedEntries:
    """The record whose name another writer took, once this host reads it."""

    def look() -> Observation[ExpectedEntries | None]:
        found = read_expected_entries(base_dir, batch, view=view)
        return Observation(found, found is not None)

    path = _path(base_dir, batch)
    with directory_changes_allowed(base_dir):
        seen = wait_until(
            look,
            what=f"the expected entries of batch {batch}",
            progress=None,
            directories=[path.parent],
            view=view,
        )
    if seen.value is None:
        msg = (
            f"{path} exists but this host could not read it within the visibility limit"
        )
        raise FileNotFoundError(msg)
    return seen.value


def _difference(
    found: Mapping[str, Sequence[_Judged]] | None,
    wanted: Mapping[str, Sequence[_Judged]] | None,
) -> str:
    if found is None or wanted is None:
        return (
            "one holds no entries (a producer of one row per run) and the other "
            "names entries"
        )
    held = {(task, entry) for task, entries in found.items() for entry in entries}
    asked = {(task, entry) for task, entries in wanted.items() for entry in entries}
    only_held = sorted(held - asked)[:_SHOWN]
    only_asked = sorted(asked - held)[:_SHOWN]
    return f"only in the record: {only_held}; only in this write: {only_asked}"


def write_expected_entries(
    base_dir: Path,
    batch: str,
    tasks: Mapping[str, Sequence[Sequence[str]]] | None,
    *,
    written_by: str,
    adopt: bool = False,
    view: SharedView = OS_VIEW,
) -> ExpectedEntries:
    """Record the entries *batch* owes, once, and return the record in force.

    The record is created with an exclusive create. A writer that finds the name
    taken reads the record and returns it when it names the same entries, whatever
    their order, and raises :class:`ExpectedEntriesDiffer` otherwise. The record is
    never rewritten.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        tasks: The entries of each task, as ``[group, sequence]`` or
            ``[group, sequence, camera]``, by the task's name (``""`` for a batch
            without tasks), or ``None`` for a producer that writes one row per run.
        written_by: The writer, such as ``mosaic-queue 0.8.0``.
        adopt: Take whatever record is found, without comparing it with *tasks*. An
            attempt of a batch of one adopts the record it finds.
        view: The file operations of this host's view of the mount.

    Returns:
        The record in force: the one written, or the one found.

    Raises:
        ExpectedEntriesDiffer: The batch holds a record of other entries, and
            *adopt* is false.
        ValueError: *batch* is no batch name, an entry is no entry, or the record
            found does not parse.
    """
    path = _path(base_dir, batch)
    wanted = _checked(tasks, path.as_posix())
    found = read_expected_entries(base_dir, batch, view=view)
    if found is None:
        record = ExpectedEntries(batch, written_by, _now(), wanted)
        path.parent.mkdir(mode=_DIRECTORY_MODE, parents=True, exist_ok=True)
        if link_new(
            view,
            path,
            _document(record),
            mode=_FILE_MODE,
            what="the expected-entries record",
            consequence="A batch cannot record the entries it owes there",
        ):
            return record
        found = _found_after_exists(base_dir, batch, view)
    if adopt or found.tasks == wanted:
        return found
    msg = (
        f"batch {batch} already holds expected entries that differ from these "
        f"({_difference(found.tasks, wanted)})"
    )
    raise ExpectedEntriesDiffer(msg)
