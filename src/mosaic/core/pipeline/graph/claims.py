"""Failure records as files under ``<dataset>/.mosaic/claims``.

The implementation a bare compute node has: no Redis, no service, nothing to
deploy. A queue may put the same records somewhere faster, behind the same
protocol -- but this one has to exist, because a graph driven by a shell script
or a job array is the path that must work with nothing else running.

**A fact is a file, created once and never rewritten.** A count of failures and
a set of exclusions commute, so each failure and each exclusion is a file of its
own, and the record a caller asks for is derived from the files in a folder. Two
writers, on one host or two, then never share a file, and none can lose another's
fact the way two read-modify-write cycles over one file can. A failure of one
thing is ``<record file name without .json>.facts/<execution_id>.<n>.json``, and an
exclusion is ``exclusions/<request_id>/<step_id>.<execution_id>.json``, with
``.<n>`` before the suffix from the second file of one attempt and step on.

**A file is created, never replaced.** The primitive is the exclusive create of
:func:`~mosaic.core.pipeline.markers.create_exclusive`, which mosaic already uses
to make one run root exclusive: of two writers that pick one name, one succeeds
and the other takes the next number. A reader finds a name absent or whole.

**Only a clear and a move take files away, and each takes what it listed.** A
clear lists the folder, then removes those files and leaves the folder. A failure
created after the listing is not in it, so it survives the clear and counts once
more. A move takes the records of a run to the id the run was renamed to
(:func:`move_failure_records`) and removes the folders that it emptied.

**Reads are tolerant, take no lock and write nothing.** A file that cannot be
parsed counts for nothing, because a record gates a *retry* rather than an
artifact: an undercount costs at most a repeated attempt or a wait, where an
overcount would quarantine an entry, and the cost of raising is a branch that
cannot run because a bookkeeping file went bad. A listing that lags on another
host undercounts the same way. The single files of earlier releases are read
beside the new ones and are never rewritten or removed by a read.

**One file per addressable thing, and the address is percent-encoded.** An entry
name may hold any character a filesystem does not want, so it goes through
``to_safe_name`` like every other name mosaic turns into a path. A storage name
whose encoded form is longer than one path component is abbreviated with a
digest.
"""

from __future__ import annotations

import contextlib
import datetime
import errno
import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import BaseModel, ValidationError

from mosaic.core.entry import make_entry_key, to_safe_name
from mosaic.runlog import ERROR_MESSAGE_LIMIT

from ..markers import create_exclusive
from ..storage_names import path_component
from ..visibility import OS_VIEW
from .failures import (
    QUARANTINE_AFTER,
    EntryFailureKey,
    ExclusionFact,
    Exclusions,
    FailureFact,
    FailureRecord,
    StepFailureKey,
    backoff_until,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator

    from mosaic.core.entry import Entry

__all__ = [
    "FileFailureStore",
    "claims_root",
    "entry_fact_directory",
    "entry_record_path",
    "exclusion_directory",
    "exclusions_path",
    "move_failure_records",
    "step_fact_directory",
    "step_record_path",
]

_ENTRIES_DIR: Final = "entries"
_STEPS_DIR: Final = "steps"
_REQUESTS_DIR: Final = "requests"
_EXCLUSIONS_FILE: Final = "exclusions.json"
_EXCLUSION_FACTS_DIR: Final = "exclusions"
_FACT_SUFFIX: Final = ".json"
_RECORD_SUFFIX: Final = ".json"
_FACTS_SUFFIX: Final = ".facts"
_UNATTRIBUTED: Final = "unattributed"
"""The file-name stem of a fact written with no execution id.

A blank stem would give a hidden name, which a listing or a sync tool may skip.
"""


def claims_root(base_dir: Path | str) -> Path:
    """``<base_dir>/.mosaic/claims`` -- what has been tried, and what was decided.

    Beside ``.mosaic/runs`` and ``.mosaic/pipelines`` rather than inside either: a
    run-log describes one attempt and a request describes one submission, while
    these outlive both.
    """
    return Path(base_dir) / ".mosaic" / "claims"


def entry_record_path(base_dir: Path | str, key: EntryFailureKey) -> Path:
    """The path of one entity's failure record for one run.

    The file is named by the entry key, the stem that the run's output files use.
    """
    storage_name, run_id, group, sequence = key
    folder = _run_entries_folder(base_dir, storage_name, run_id)
    return folder / f"{make_entry_key(group, sequence)}{_RECORD_SUFFIX}"


def _run_entries_folder(base_dir: Path | str, storage_name: str, run_id: str) -> Path:
    """The folder holding the records of the entities of one run."""
    return (
        claims_root(base_dir)
        / _ENTRIES_DIR
        / path_component(storage_name)
        / to_safe_name(run_id)
    )


def step_record_path(base_dir: Path | str, key: StepFailureKey) -> Path:
    """Where one run's whole-step failure record sits."""
    storage_name, run_id = key
    return (
        claims_root(base_dir)
        / _STEPS_DIR
        / path_component(storage_name)
        / f"{to_safe_name(run_id)}.json"
    )


def exclusions_path(base_dir: Path | str, request_id: str) -> Path:
    """Where one request's exclusion decisions sit."""
    return (
        claims_root(base_dir)
        / _REQUESTS_DIR
        / to_safe_name(request_id)
        / _EXCLUSIONS_FILE
    )


def _facts_folder(record_path: Path) -> Path:
    """The folder of the failure files of the record whose single file is *record_path*.

    The record's file name with its ``.json`` replaced by ``.facts``, cut by
    string. Every single file ends in ``.json`` and every folder in ``.facts``, so
    no folder is the path of any record's file, whatever the name: a blank run id
    gives ``.json`` beside ``.facts``, and the entry ``a.json`` gives
    ``a.json.json`` beside ``a.json.facts``. Two names differ in their folders as
    they differ in their files.
    """
    stem = record_path.name.removesuffix(_RECORD_SUFFIX)
    return record_path.with_name(f"{stem}{_FACTS_SUFFIX}")


def entry_fact_directory(base_dir: Path | str, key: EntryFailureKey) -> Path:
    """The folder holding one file per failure of one entity of one run."""
    return _facts_folder(entry_record_path(base_dir, key))


def step_fact_directory(base_dir: Path | str, key: StepFailureKey) -> Path:
    """The folder holding one file per whole-step failure of one run."""
    return _facts_folder(step_record_path(base_dir, key))


def exclusion_directory(base_dir: Path | str, request_id: str) -> Path:
    """The folder holding one file per exclusion that one request recorded."""
    return claims_root(base_dir) / _EXCLUSION_FACTS_DIR / to_safe_name(request_id)


class FileFailureStore:
    """A :class:`~mosaic.core.pipeline.graph.failures.FailureStore` on the dataset."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir: Path = Path(base_dir)

    # -- reads -------------------------------------------------------------

    def entry_record(self, key: EntryFailureKey) -> FailureRecord:
        """This entity's record, or a fresh one where nothing has failed."""
        return _record_of(
            entry_fact_directory(self.base_dir, key),
            entry_record_path(self.base_dir, key),
        )

    def step_record(self, key: StepFailureKey) -> FailureRecord:
        """This step's record, or a fresh one where nothing has failed."""
        return _record_of(
            step_fact_directory(self.base_dir, key),
            step_record_path(self.base_dir, key),
        )

    def quarantined_entries(
        self, storage_name: str, run_id: str, candidates: Iterable[Entry]
    ) -> frozenset[Entry]:
        """Which of *candidates* have stopped being attempted at all.

        Asked per candidate rather than by listing the directory, because the
        answer is wanted for a known entry set and a listing would also return
        entries this run was not asked about.
        """
        return frozenset(
            (group, sequence)
            for group, sequence in candidates
            if self.entry_record((storage_name, run_id, group, sequence)).quarantined
        )

    def waiting_entries(
        self,
        storage_name: str,
        run_id: str,
        candidates: Iterable[Entry],
        *,
        now: datetime.datetime | None = None,
    ) -> frozenset[Entry]:
        """Which of *candidates* have failed recently and are not due yet.

        Quarantined entries are **not** here. They are not waiting for anything,
        and a caller that treated the two alike would offer a decision about an
        entry that needs only a few more seconds.
        """
        waiting: set[Entry] = set()
        for group, sequence in candidates:
            record = self.entry_record((storage_name, run_id, group, sequence))
            if not record.quarantined and not record.ready(now=now):
                waiting.add((group, sequence))
        return frozenset(waiting)

    def exclusions(self, request_id: str) -> Exclusions:
        """What this request has decided to proceed without.

        The union of the single file of an earlier release and every exclusion
        file of the request, whichever attempt and step wrote it.
        """
        gathered: dict[str, set[Entry]] = {}
        held = _load(exclusions_path(self.base_dir, request_id), Exclusions)
        for step_id, entries in held.by_step.items():
            gathered.setdefault(step_id, set()).update(entries)
        directory = exclusion_directory(self.base_dir, request_id)
        for name in sorted(_listed_names(directory)):
            fact = _load_optional(directory / name, ExclusionFact)
            if fact is not None:
                gathered.setdefault(fact.step_id, set()).update(fact.entries)
        return Exclusions(
            request_id=request_id,
            by_step={step_id: sorted(found) for step_id, found in gathered.items()},
        )

    # -- writes ------------------------------------------------------------

    def note_entry_failure(
        self, key: EntryFailureKey, *, error: str, execution_id: str = ""
    ) -> FailureRecord:
        """Count one entity failure and return the record it produced."""
        directory = entry_fact_directory(self.base_dir, key)
        _write_failure(directory, error=error, execution_id=execution_id)
        return _record_of(directory, entry_record_path(self.base_dir, key))

    def note_step_failure(
        self, key: StepFailureKey, *, error: str, execution_id: str = ""
    ) -> FailureRecord:
        """Count one step failure and return the record it produced."""
        directory = step_fact_directory(self.base_dir, key)
        _write_failure(directory, error=error, execution_id=execution_id)
        return _record_of(directory, step_record_path(self.base_dir, key))

    def clear_entry(self, key: EntryFailureKey) -> None:
        """Forget an entity's failures. Call when it succeeds.

        Removes the files it lists and no other: a failure recorded while the
        clear runs survives it.
        """
        _clear(
            entry_fact_directory(self.base_dir, key),
            entry_record_path(self.base_dir, key),
        )

    def clear_step(self, key: StepFailureKey) -> None:
        """Forget a step's failures. Call when it succeeds."""
        _clear(
            step_fact_directory(self.base_dir, key),
            step_record_path(self.base_dir, key),
        )

    def exclude(
        self,
        request_id: str,
        step_id: str,
        entries: Iterable[Entry],
        *,
        execution_id: str = "",
    ) -> None:
        """Record that this request proceeds without *entries*.

        Additive: a second exclusion for one step joins the first rather than
        replacing it. The two are separate decisions about separate entries, and
        losing the earlier one would silently re-admit something already ruled
        out. Each call writes a file of its own, so a process of the same attempt
        that excludes again, after a resume, adds a file and rewrites none.
        """
        wanted = sorted({(str(group), str(sequence)) for group, sequence in entries})
        if not wanted:
            return
        stem = f"{to_safe_name(step_id)}.{_attempt_stem(execution_id)}"
        names = itertools.chain(
            [f"{stem}{_FACT_SUFFIX}"],
            (f"{stem}.{number}{_FACT_SUFFIX}" for number in itertools.count(1)),
        )
        fact = ExclusionFact(step_id=step_id, entries=wanted, execution_id=execution_id)
        _write_fact(
            exclusion_directory(self.base_dir, request_id),
            names,
            fact.model_dump_json(indent=2),
        )


def move_failure_records(
    base_dir: Path | str, storage: str, old_run_id: str, new_run_id: str
) -> None:
    """Move the failure records of one run of *storage* to another run id.

    The record of the step and the record of each entry move. A fact file moves
    by one rename, under its own name or, where that is taken, under the next
    free number of its stem, so the failures under both ids add up. Of two single
    files of an earlier release the one with more attempts stays, and on a tie
    the one under *new_run_id*: adding them would count the old one twice where a
    stop fell between the write and the removal. Folders left empty are removed.
    Exclusions belong to requests and do not move.

    A call that stopped part of the way is finished by calling again, and each
    failure then counts once. A run without records changes nothing.

    Raises:
        OSError: A record could not be listed, read, moved or removed. The
            records that had not moved are still under *old_run_id*.
    """
    if to_safe_name(old_run_id) == to_safe_name(new_run_id):
        return
    old_step = step_record_path(base_dir, (storage, old_run_id))
    new_step = step_record_path(base_dir, (storage, new_run_id))
    _move_single_file(old_step, new_step)
    _move_facts(_facts_folder(old_step), _facts_folder(new_step))
    old_entries = _run_entries_folder(base_dir, storage, old_run_id)
    new_entries = _run_entries_folder(base_dir, storage, new_run_id)
    for name in _names_in(old_entries):
        if name.endswith(_RECORD_SUFFIX):
            _move_single_file(old_entries / name, new_entries / name)
        elif name.endswith(_FACTS_SUFFIX):
            _move_facts(old_entries / name, new_entries / name)
    _remove_if_empty(old_entries)


def _names_in(directory: Path) -> list[str]:
    """Every name in *directory*, sorted, and none for a folder that is absent.

    Unlike :func:`_listed_names` it raises where the folder cannot be listed: a
    move that took such a folder for an empty one would lose its records, or
    rename over a file that it did not see.
    """
    try:
        return sorted(path.name for path in directory.iterdir())
    except FileNotFoundError:
        return []


def _is_present(path: Path) -> bool:
    """Whether *path* exists, raising where that cannot be told."""
    try:
        _ = path.stat()
    except FileNotFoundError:
        return False
    return True


def _attempts_in(path: Path) -> int:
    """The attempts of the single file at *path*, zero where it is not whole."""
    content = path.read_bytes()
    try:
        return FailureRecord.model_validate_json(content).attempts
    except ValidationError:
        return 0


def _move_single_file(source: Path, target: Path) -> None:
    """Move the single file at *source* to *target*, keeping the greater count."""
    if not _is_present(source):
        return
    with _unless_gone(source):
        if _is_present(target) and _attempts_in(source) <= _attempts_in(target):
            source.unlink()
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = source.replace(target)


@contextlib.contextmanager
def _unless_gone(source: Path) -> Generator[None]:
    """Take a listed file at *source* that has gone as already handled.

    A step clears its records after it has released the dataset lock, so a file
    that a move listed can be removed before the move reaches it. A
    ``FileNotFoundError`` is raised only while *source* is still present.
    """
    try:
        yield
    except FileNotFoundError:
        if _is_present(source):
            raise


def _move_facts(source: Path, target: Path) -> None:
    """Move the fact files of the folder *source* into the folder *target*."""
    names = [name for name in _names_in(source) if name.endswith(_FACT_SUFFIX)]
    taken = set(_names_in(target)) if names else set[str]()
    for name in names:
        free = _free_name(name, taken)
        if free is None:
            continue
        target.mkdir(parents=True, exist_ok=True)
        with _unless_gone(source / name):
            _ = (source / name).rename(target / free)
            taken.add(free)
    _remove_if_empty(source)


def _free_name(name: str, taken: set[str]) -> str | None:
    """The name a fact file called *name* takes among *taken*, or ``None``."""
    if name not in taken:
        return name
    if _fact_number(name) is None:
        return None
    stem = name.removesuffix(_FACT_SUFFIX).rpartition(".")[0]
    return next(found for found in _numbered_names(stem) if found not in taken)


def _remove_if_empty(folder: Path) -> None:
    """Remove *folder* where it is empty. One that is absent or holds files stays."""
    try:
        folder.rmdir()
    except FileNotFoundError:
        return
    except OSError as error:
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def _attempt_stem(execution_id: str) -> str:
    """The part of a fact's file name that names its attempt."""
    return to_safe_name(execution_id) or _UNATTRIBUTED


def _listed_names(directory: Path) -> frozenset[str]:
    """The names of the fact files in *directory*, none for a folder that is absent."""
    try:
        return frozenset(
            path.name
            for path in directory.iterdir()
            if path.name.endswith(_FACT_SUFFIX)
        )
    except OSError:
        return frozenset()


def _fact_number(name: str) -> int | None:
    """The number in ``<stem>.<n>.json``, or ``None`` for any other name."""
    _, dot, tail = name.removesuffix(_FACT_SUFFIX).rpartition(".")
    return int(tail) if dot and tail.isascii() and tail.isdecimal() else None


def _write_failure(directory: Path, *, error: str, execution_id: str) -> None:
    """Create the file of one failure under the first number that is free."""
    fact = FailureFact(
        error=error[:ERROR_MESSAGE_LIMIT],
        failed_at=datetime.datetime.now(datetime.timezone.utc),
        execution_id=execution_id,
    )
    names = _numbered_names(_attempt_stem(execution_id))
    _write_fact(directory, names, fact.model_dump_json(indent=2))


def _numbered_names(stem: str) -> Iterator[str]:
    """``<stem>.<n>.json`` for each number from 1 on."""
    return (f"{stem}.{number}{_FACT_SUFFIX}" for number in itertools.count(1))


def _write_fact(directory: Path, names: Iterator[str], text: str) -> None:
    """Create *text* under the first of *names* that is free, and never replace a file.

    The listing only skips the names it shows. The exclusive create decides, so
    a listing that lags, or a writer that took a name after the listing, moves
    this one to the next name.
    """
    taken = _listed_names(directory)
    for name in names:
        if name not in taken and _create(directory / name, text):
            return


def _create(path: Path, text: str) -> bool:
    """Create *path* holding *text* and make its folder durable, or say it exists."""
    try:
        created = create_exclusive(path, text)
    except FileNotFoundError:
        # A move removed the folder between its creation and that of the file.
        created = create_exclusive(path, text)
    if created:
        # Best effort: a platform that cannot sync a folder keeps the file.
        with contextlib.suppress(OSError):
            OS_VIEW.fsync_directory(path.parent)
    return created


def _clear(directory: Path, single_file: Path) -> None:
    """Remove the files listed in *directory* and the single file of an earlier release.

    The listing comes first and the removal follows it, so a file created in
    between is not removed. The folder stays: removing it would race a writer that
    has made it and not yet filled it.
    """
    for name in sorted(_listed_names(directory)):
        (directory / name).unlink(missing_ok=True)
    single_file.unlink(missing_ok=True)


def _record_of(directory: Path, single_file: Path) -> FailureRecord:
    """The record that the files of one thing give.

    The count is the number of whole fact files plus the count of the single file
    of an earlier release, and the wait follows from the latest fact: the one with
    the latest recorded time, then the greatest attempt and number. The file system's
    listing order and modification times decide nothing.
    """
    earlier = _load(single_file, FailureRecord)
    facts: list[tuple[datetime.datetime, str, int, FailureFact]] = []
    for name in _listed_names(directory):
        number = _fact_number(name)
        fact = _load_optional(directory / name, FailureFact)
        if number is None or fact is None:
            continue
        stem = name.removesuffix(_FACT_SUFFIX).rpartition(".")[0]
        facts.append((_utc(fact.failed_at), stem, number, fact))
    if not facts:
        return earlier
    failed_at, _, _, latest = max(facts, key=lambda found: found[:3])
    attempts = earlier.attempts + len(facts)
    return FailureRecord(
        attempts=attempts,
        last_error=latest.error,
        not_before=backoff_until(attempts, now=failed_at),
        last_execution_id=latest.execution_id,
        quarantined=attempts >= QUARANTINE_AFTER,
    )


def _utc(moment: datetime.datetime) -> datetime.datetime:
    """*moment*, read as UTC when it names no zone."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=datetime.timezone.utc)
    return moment


ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_optional(path: Path, model_cls: type[ModelT]) -> ModelT | None:
    """Read one file as *model_cls*, or ``None`` where it is absent or not whole."""
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    try:
        return model_cls.model_validate_json(text)
    except ValidationError:
        return None


def _load(path: Path, model_cls: type[ModelT]) -> ModelT:
    """Read one record, or the model's own defaults where nothing is readable.

    Defaults rather than ``None``: every caller wants "what do we know about this"
    and a thing nothing is known about is a thing that has never failed, which is
    exactly what the defaults say.
    """
    held = _load_optional(path, model_cls)
    return model_cls() if held is None else held
