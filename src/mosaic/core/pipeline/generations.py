"""The generation fence: one write-once record for every rewrite of an index.

Two writers that read an index at the same moment and each write it back keep only
the later write's rows. On a shared mount a writer can also read an older version
of a file that another host replaced. A *generation record* orders the rewrites.
``.mosaic/index-generations/<key>/<N>.json`` holds the digest of the index that
generation ``N`` wrote, the digest it started from, and what it applied. A record
is created by ``os.link``, which fails when the name exists, so one number is
created once whatever the hosts see of each other, and a writer whose base is not
the latest generation's result loses the link, observes again and builds again.

:func:`commit_generation` is the fence of one rewrite:

1. **Observe.** Take the highest record listed, raised to the highest number this
   writer has seen exist, and probe the next numbers by name. Read the index and
   digest it. The base is current when the digest equals the latest record's.
   Otherwise wait with backoff and observe again. An index whose open was refused
   with ``EINVAL`` has unknown content: the look ends there, and no commit takes the
   index for an empty one. Past the visibility limit
   (:func:`~mosaic.core.pipeline.visibility.visibility_limit_seconds`) the commit
   raises :class:`IndexGenerationStale` and writes nothing.
2. **Build.** Call the caller's ``build`` with the verified base and write the
   result to a temporary file beside the index.
3. **Fence.** Write the record to a temporary file and link it to the next number.
   A writer that loses the link removes its files, notes the number as seen, backs
   off and starts again, so ``build`` runs again over the newer base.
4. **Sidecars.** Write the files the record names.
5. **Publish.** Rename the temporary file over the index
   (:func:`~mosaic.core.pipeline.publish_temp.move_into_place`, which a sidecar and
   a repair use too).

Steps 1 to 5 run under :func:`~mosaic.core.pipeline.index_lock.index_lock`, which
the writer releases for every wait and every backoff.

An index with no record is *untracked*. Its first commit creates record 0, whose
base and digest are both the digest of the file as it is (an absent file digests as
an empty one), through the same link, and continues with generation 1.

A generation is *incomplete* when its record exists and the file still holds its
base, which a writer that died between the link and the rename leaves, or when the
file holds the record's digest and a sidecar the record names does not, and
*regressed* when the file holds an older generation's digest, which a late rename
leaves. A writer that sees either waits the visibility limit by its own boot clock
and, unless the file regressed, until the record's writer is no longer live. It then
repairs the index: it replays the record's ranges over the rows files they name,
writes each sidecar through the rule given for it, and publishes the file the
record's digest names. A repair checks that digest, writes nothing when it does not
reproduce, and creates no run folder that is absent. Only a writer repairs. A
reader waits, and refuses a file that stays regressed past the limit, naming
``mosaic runs commit --repair``. :func:`repair_generation`, the writer that verb
runs, writes no generation of its own and repairs a regressed file only once the
latest record's writer is not live either.

A refused rename can leave the index absent or empty beside a temporary file that
holds the latest record's bytes, the first rows of a new index included. A writer
publishes that file at once, under the lock it holds, and needs no wait and no verb,
unless its host's view of the folder is out of date.
It takes the file whose size and digest the record holds, whatever its name, and a
publish that fails leaves the file where it is.

A sidecar that a repair does not reproduce, such as a ``params.json`` edited by hand
or written by an older release, stops every writer of the index. The commit that
:func:`~mosaic.core.pipeline.index_commit.accept_current` makes records the digest of
the file as it is (``foreign``), so the sidecar matches its newest record again, and
a repair or replay that reaches that record leaves the file as it is.

A commit that publishes a generation then deletes the records older than 14 days,
except the latest two, and each rows file whose process ended and whose every line
an expired record of the index that line names covers. An expired record that names
a rows file that stays, whether a retained record of any index names it or it is
kept for another reason, is kept until that file can be deleted. A record that stays
below one that goes keeps the newest expired record with it, so a number that no
file has below an expired record is one that retention deleted. A rows file of a
shared-mode writer under ``.mosaic/rows/direct/`` goes once its process has ended,
by its trailer or by its host, boot and pid, and no retained record names it. A line
there that no record names is a superseded copy and does not keep the file.

:func:`verified_index_read` reads an index for a reader. It returns the rows of the
index at a generation no older than the one asked for, and checks the sidecars the
caller names against the records. It raises :class:`IndexGenerationStale` after the
visibility limit and writes nothing.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import secrets
import sys
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import pandas as pd

from mosaic.runlog import (
    LIVENESS_INTERVAL_SECONDS,
    is_record,
    parse_instant,
    read_run_records,
    run_log_dir,
)

from .index_lock import index_lock, mount_description
from .markers import ATOMIC_TEMP_PREFIX, ATOMIC_TEMP_SUFFIX
from .process_liveness import attempt_liveness, last_process_liveness
from .publish_temp import move_into_place
from .row_families import (
    LeftOut,
    PendingFinish,
    apply_records_finishing,
    decide_finishes,
)
from .rows_file import (
    DIRECT_BATCH,
    IndexMutation,
    Replace,
    RowsFileCorrupt,
    RowsHeader,
    changes_rows,
    count_field,
    csv_text,
    index_frame_from_bytes,
    list_field,
    may_hold_trailer,
    mutation_index,
    object_field,
    optional_entries_field,
    parse_rows_file,
    read_rows_header,
    strings_field,
    text_field,
)
from .storage_names import path_component
from .visibility import (
    Observation,
    OpenRefused,
    SharedView,
    read_visible,
    refused_open_cause,
    resolved_path,
    stat_visible,
    visibility_limit_seconds,
    wait_until,
    directory_changes_allowed,
)

__all__ = [
    "AppliedRange",
    "GenerationBuild",
    "GenerationHistory",
    "GenerationLedger",
    "GenerationRecord",
    "GenerationWriter",
    "IndexFenceUnsupported",
    "IndexGenerationStale",
    "NO_SIDECAR_RULES",
    "SidecarRule",
    "SidecarRules",
    "boot_seconds",
    "RecordRows",
    "commit_generation",
    "content_digest",
    "generation_directory",
    "index_is_foreign",
    "sidecars_differ",
    "is_tracked",
    "link_new",
    "merged_sidecars",
    "named_rows_files",
    "parse_generation_record",
    "record_number",
    "remove_empty_index",
    "repair_generation",
    "retained_generations",
    "sidecars_over",
    "tracked_dataset_dir",
    "EPISODES_PER_DAMAGE",
    "RETENTION_DAYS",
    "UnverifiedLook",
    "VerifiedFrame",
    "ShownGeneration",
    "ShownSidecar",
    "latest_record_size",
    "listed_generation",
    "record_present",
    "shown_generation",
    "shown_sidecar",
    "unmatched_index_error",
    "verified_index_look",
    "verified_index_read",
    "verified_index_snapshot",
]

RENEWAL_SECONDS: Final = 600.0
"""How old an observation may be, by the boot clock, when the writer links."""

RETENTION_DAYS: Final = 14
"""How long a record stays, unless it is one of the latest two of its index."""

EPISODES_PER_DAMAGE: Final = 5
"""How often one damaged state may restart the wait, however it came back."""

_LOGGER: Final = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def retention_cutoff(now: datetime) -> datetime:
    """The instant before which a record counts as expired when the time is *now*."""
    return now - timedelta(days=RETENTION_DAYS)


_UNSUPPORTED_LINK: Final = frozenset({errno.EPERM, errno.EOPNOTSUPP})
_RECORD: Final = "a generation record"
_RECORD_CONSEQUENCE: Final = "Several hosts cannot write an index there at once"


class IndexGenerationStale(RuntimeError):
    """An index never matched a generation record within the visibility limit.

    The file's digest equals no record, or the latest record is not readable, or the
    writer kept losing the link to a number that other writers took. Nothing was
    written.

    Attributes:
        regressed: Whether the file held an older generation than the latest
            record's at the last look: the latest record's base, or an older
            record's digest. ``mosaic runs commit --repair`` publishes the latest
            generation over such a file.
        path: The file a read waited on, an index or a sidecar, or ``None`` for an
            error that no single read raised.
        digest: The digest of the bytes the file held at the last look, or ``None``
            when the look did not read them.
        command: The ``mosaic runs commit`` command that takes the index up, as the
            message names it, or ``None`` for an error that names none.
    """

    def __init__(
        self,
        message: str,
        *,
        regressed: bool = False,
        path: Path | None = None,
        digest: str | None = None,
        command: str | None = None,
    ) -> None:
        super().__init__(message)
        self.regressed = regressed
        self.path = path
        self.digest = digest
        self.command = command


class IndexFenceUnsupported(RuntimeError):
    """A mount refuses the hard links that a write-once record is made with."""


@dataclass(frozen=True, slots=True)
class AppliedRange:
    """A range of one rows file that a generation applied.

    Attributes:
        file: The rows file, relative to the dataset root.
        first: The first sequence number applied.
        last: The last sequence number applied.
    """

    file: str
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class SidecarRule:
    """How one kind of rows-file record names and rebuilds a sidecar.

    A generation records the digest of each sidecar it wrote, and its rows file
    holds the records the sidecar was made from. A writer that repairs or replays
    the generation rebuilds each sidecar from them.

    Attributes:
        path_of: The sidecar a record changes, relative to the dataset root.
        merge: The bytes of the sidecar after the records are merged over its
            current bytes, ``None`` for a sidecar that does not exist. Merging a
            record again over its own result changes nothing.
    """

    path_of: Callable[[IndexMutation], str]
    merge: Callable[[bytes | None, Sequence[IndexMutation]], bytes]


type SidecarRules = Mapping[type[IndexMutation], SidecarRule]

NO_SIDECAR_RULES: Final[SidecarRules] = MappingProxyType({})
"""The rules of a writer whose generations name no sidecar."""


def merged_sidecars(
    records: Sequence[IndexMutation],
    rules: SidecarRules,
    read: Callable[[str], bytes | None],
) -> dict[str, bytes]:
    """The content of each sidecar that *records* change, merged over what *read* finds.

    The records that a rule names are grouped by the sidecar they change, in the order
    given, and each group is merged through its rule over the current bytes of the
    file. A record that no rule names changes no sidecar.

    Args:
        records: The records of one generation, in order.
        rules: How each kind of record names and merges its sidecar.
        read: The current bytes of a sidecar by its path from the dataset root,
            ``None`` for a file that does not exist.

    Returns:
        The new content of each sidecar, by path from the dataset root.
    """
    grouped: dict[str, tuple[SidecarRule, list[IndexMutation]]] = {}
    for record in records:
        rule = rules.get(type(record))
        if rule is None:
            continue
        name = rule.path_of(record)
        grouped.setdefault(name, (rule, []))[1].append(record)
    return {
        name: rule.merge(read(name), group)
        for name, (rule, group) in sorted(grouped.items())
    }


def sidecars_over(
    base_dir: Path, records: Sequence[IndexMutation], rules: SidecarRules
) -> dict[str, bytes]:
    """:func:`merged_sidecars` over the files under *base_dir*, read as they are.

    A name that is absolute is read where it is. A file that does not exist reads as
    absent.

    Args:
        base_dir: The dataset root that the records name their sidecars from.
        records: The records of one generation, in order.
        rules: How each kind of record names and merges its sidecar.
    """

    def read(name: str) -> bytes | None:
        try:
            return (base_dir / name).read_bytes()
        except FileNotFoundError:
            return None

    return merged_sidecars(records, rules, read)


@dataclass(frozen=True, slots=True)
class GenerationWriter:
    """Who writes a generation.

    Attributes:
        execution_id: The attempt that writes, or ``""`` for a writer outside any.
        process: The process.
    """

    execution_id: str
    process: str


@dataclass(frozen=True, slots=True)
class GenerationBuild[V]:
    """What a ``build`` callback gives :func:`commit_generation`.

    Attributes:
        frame: The rows to write, or ``None`` to leave the index as it is. With no
            ``sidecars`` nothing is recorded either. With some, the generation is
            *sidecar-only*: its ``base`` equals its ``digest``, the index file is not
            written (an absent one stays absent), and only the sidecars are.
        value: What :func:`commit_generation` returns to the caller.
        applied: The rows-file ranges that turn the base into ``frame``.
        sidecars: The files the generation writes beside the index, by path
            relative to the dataset root, with their content.
        taken: The digest of each file beside the index that the generation
            records as the file is, by path relative to the dataset root. The
            generation does not write these files. It is the way a commit that
            accepts a file edited outside the fence names it.
        pending_finishes: The run finishes the generation leaves for later. A build
            that leaves it ``None`` has decided none: the fence carries the finishes
            of the latest record over the rows the build wrote
            (:func:`~mosaic.core.pipeline.row_families.decide_finishes`), so a writer
            that knows nothing of finishes keeps those of the commits before it.
        left_out: The entries the generation did not row, or removed from the index,
            because their key another entry shares, which the record keeps for a later
            report.
        mutations: The records that turn the base into ``frame``, for a writer
            whose changes are in no rows file yet. The commit hands them to its
            ``record_rows`` once the base is settled, and the range it returns
            follows ``applied`` in the record.
    """

    frame: pd.DataFrame | None
    value: V
    applied: Sequence[AppliedRange] = ()
    sidecars: Mapping[str, bytes] | None = None
    pending_finishes: Sequence[PendingFinish] | None = None
    left_out: Sequence[LeftOut] = ()
    mutations: Sequence[IndexMutation] = ()
    taken: Mapping[str, str] | None = None


type RecordRows = Callable[[Sequence[IndexMutation]], AppliedRange]
"""Writes records to a rows file, makes them durable and names the range they took."""


@dataclass(frozen=True, slots=True)
class GenerationRecord:
    """The content of ``<N>.json``.

    Attributes:
        generation: The number ``N``.
        index: The index path relative to the dataset root.
        base: The digest of the index the writer read.
        digest: The digest of the bytes the writer renames into place.
        size: The size of those bytes.
        writer: The attempt and process that wrote the generation.
        token: A random value of this write, which tells a writer its own record
            from another's.
        applied: The rows-file ranges that turn the base into the result.
        sidecars: The digest of each file written beside the index.
        pending_finishes: The run finishes left for a later writer.
        at: The time of the write, ``YYYY-MM-DDTHH:MM:SSZ``.
        foreign: Whether the record accepts files that a writer outside the
            fence wrote. Its ``base`` is the index's digest as found, which may be
            no record's, and each sidecar it names holds the digest of the file as
            found, not of a merge of records.
        left_out: The entries its rows left out, or removed from the index, because
            their key another entry shares.
    """

    generation: int
    index: str
    base: str
    digest: str
    size: int
    writer: GenerationWriter
    token: str
    applied: tuple[AppliedRange, ...]
    sidecars: Mapping[str, str]
    pending_finishes: tuple[PendingFinish, ...]
    at: str
    foreign: bool = False
    left_out: tuple[LeftOut, ...] = ()

    @property
    def adopted_sidecars(self) -> frozenset[str]:
        """The sidecars whose digest this record took from the file as it found it."""
        return frozenset(self.sidecars) if self.foreign else frozenset()

    def to_json(self) -> bytes:
        """The bytes of the record file."""
        document: dict[str, object] = {
            "generation": self.generation,
            "index": self.index,
            "base": self.base,
            "digest": self.digest,
            "size": self.size,
            "writer": {
                "execution_id": self.writer.execution_id,
                "process": self.writer.process,
                "token": self.token,
            },
            "applied": [
                {"file": item.file, "from": item.first, "to": item.last}
                for item in self.applied
            ],
            "sidecars": dict(self.sidecars),
            "pending_finishes": [
                {
                    "run_id": item.run_id,
                    "entries": None
                    if item.entries is None
                    else [list(entry) for entry in item.entries],
                    "at": item.at,
                }
                for item in self.pending_finishes
            ],
            "at": self.at,
        }
        if self.foreign:
            document["foreign"] = True
        if self.left_out:
            document["left_out"] = [
                {"run_id": item.run_id, "entry": list(item.entry)}
                for item in self.left_out
            ]
        return json.dumps(document, separators=(",", ":")).encode("ascii") + b"\n"


@dataclass(frozen=True, slots=True)
class GenerationHistory:
    """The rows files that the records of one index up to a generation applied.

    Attributes:
        latest: The newest generation the history reads to, -1 for an index with
            no record.
        applied: The generation that applied each rows file, by the file's path
            from the dataset root. A file that two records name keeps the first.
        complete: Whether every record from the oldest the directory lists to
            *latest* read, a number that no file has below a record older than the
            retention cutoff excepted, as retention deleted it. A history that is
            not complete may lack a file that an unread record applied.
        pending_finishes: The run finishes the newest record leaves for a later
            writer, empty for an index with no record and for a history that is not
            complete.
        left_out: The entries that the record of each generation left out of its
            rows, by generation number.
    """

    latest: int
    applied: Mapping[str, int]
    complete: bool
    pending_finishes: tuple[PendingFinish, ...] = ()
    left_out: Mapping[int, tuple[LeftOut, ...]] = field(
        default_factory=dict[int, tuple[LeftOut, ...]]
    )


def content_digest(data: bytes) -> str:
    """The digest of *data* as a record holds it, ``sha256:<hex>``."""
    import hashlib

    return "sha256:" + hashlib.sha256(data).hexdigest()


def boot_seconds() -> float:
    """Seconds on this host's boot clock, which runs through a suspend.

    Where the platform has no boot clock, ``CLOCK_MONOTONIC`` stands in, which
    counts through a suspend on macOS.
    """
    if sys.platform == "linux":
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def generation_directory(base_dir: Path, index: Path) -> Path:
    """The directory of the generation records of *index*.

    ``<base_dir>/.mosaic/index-generations/<key>``, where ``<key>`` is the index
    path relative to *base_dir*, percent-encoded as one path component and
    abbreviated by digest when it does not fit in one.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    try:
        relative = index.relative_to(base_dir)
    except ValueError:
        msg = f"the index {index} is outside the dataset {base_dir}"
        raise ValueError(msg) from None
    return (
        base_dir / ".mosaic" / "index-generations" / path_component(relative.as_posix())
    )


def record_number(name: str) -> int | None:
    """The number ``N`` of a record file name ``<N>.json``, or ``None``."""
    stem, suffix = os.path.splitext(name)
    if suffix != ".json" or not stem.isascii() or not stem.isdigit():
        return None
    if stem != str(int(stem)):
        return None
    return int(stem)


def is_tracked(view: SharedView, base_dir: Path, index: Path) -> bool:
    """Whether the generation directory of *index* lists a record.

    The directory is refreshed first, so a record another host created is listed.
    """
    directory = generation_directory(base_dir, index)
    view.refresh_directory(directory)
    try:
        names = view.list_directory(directory)
    except FileNotFoundError:
        return False
    return any(record_number(name) is not None for name in names)


def tracked_dataset_dir(
    view: SharedView, index: Path, dataset_dir: Path | None
) -> Path | None:
    """The dataset root whose generation records cover *index*, or ``None``.

    With *dataset_dir* the answer is that directory when it holds records of the
    index. Without it, or when *index* is not under it, the nearest ancestor of
    *index* with a generation directory for it is the root, so a writer that does
    not know its dataset reaches the fence of a tracked index all the same.
    """
    if dataset_dir is not None and index.is_relative_to(dataset_dir):
        return dataset_dir if is_tracked(view, dataset_dir, index) else None
    for ancestor in index.parents:
        try:
            _ = view.stat(ancestor / ".mosaic" / "index-generations")
        except (FileNotFoundError, NotADirectoryError):
            continue
        if is_tracked(view, ancestor, index):
            return ancestor
    return None


def latest_record_size(
    view: SharedView, base_dir: Path, index: Path
) -> tuple[int, int | None]:
    """The latest record of *index*: its number, and the size of the file it records.

    The number is -1 when no record is listed, and the size ``None`` when the record
    does not read on this host.
    """
    observer = _Observer(view, base_dir, index)
    view.refresh_directory(observer.directory)
    number = observer.latest_record()
    record = observer.read_record(number) if number >= 0 else None
    return number, None if record is None else record.size


def remove_empty_index(path: Path) -> None:
    """Remove *path* when it is the zero-byte file that taking its lock created."""
    try:
        if path.stat().st_size == 0:
            path.unlink()
    except FileNotFoundError:
        pass


def parse_generation_record(data: bytes) -> GenerationRecord | None:
    """The record in *data*, or ``None`` when it is empty, cut short or not a record."""
    try:
        parsed: object = json.loads(data)
    except ValueError:
        return None
    if not is_record(parsed):
        return None
    try:
        writer = object_field(parsed, "writer")
        applied: list[AppliedRange] = []
        for item in list_field(parsed, "applied"):
            if not is_record(item):
                return None
            applied.append(
                AppliedRange(
                    text_field(item, "file"),
                    count_field(item, "from"),
                    count_field(item, "to"),
                )
            )
        finishes: list[PendingFinish] = []
        for item in list_field(parsed, "pending_finishes"):
            if not is_record(item):
                return None
            finishes.append(
                PendingFinish(
                    text_field(item, "run_id"),
                    optional_entries_field(item, "entries"),
                    text_field(item, "at"),
                )
            )
        left_out: list[LeftOut] = []
        if "left_out" in parsed:
            for item in list_field(parsed, "left_out"):
                if not is_record(item):
                    return None
                names = list_field(item, "entry")
                if not all(isinstance(name, str) for name in names):
                    return None
                left_out.append(
                    LeftOut(
                        text_field(item, "run_id"),
                        tuple(name for name in names if isinstance(name, str)),
                    )
                )
        return GenerationRecord(
            generation=count_field(parsed, "generation"),
            index=text_field(parsed, "index"),
            base=text_field(parsed, "base"),
            digest=text_field(parsed, "digest"),
            size=count_field(parsed, "size"),
            writer=GenerationWriter(
                text_field(writer, "execution_id"), text_field(writer, "process")
            ),
            token=text_field(writer, "token"),
            applied=tuple(applied),
            sidecars=strings_field(parsed, "sidecars"),
            pending_finishes=tuple(finishes),
            at=text_field(parsed, "at"),
            foreign=parsed.get("foreign") is True,
            left_out=tuple(left_out),
        )
    except RowsFileCorrupt:
        return None


@dataclass(frozen=True, slots=True)
class _Observed:
    """A look at the index and the latest record that match each other.

    ``record`` is ``None`` for an untracked index, whose ``latest`` is -1.
    """

    latest: int
    record: GenerationRecord | None
    data: bytes
    digest: str
    at: float


@dataclass(frozen=True, slots=True)
class _Behind:
    """The index does not match the latest record, or the record does not read."""

    digest: str
    latest: int
    readable: bool
    data: bytes = b""


@dataclass(frozen=True, slots=True)
class _Refused:
    """The open of the index or of a sidecar was refused, so its content is not known.

    No commit takes the look as a base, and no repair or accepting commit judges it.

    Attributes:
        latest: The newest generation seen.
        sidecar: The sidecar whose open was refused, or ``None`` when the open of the
            index was. In a look of :meth:`_Observer.observe` the index beside it holds
            the digest of the latest record.
    """

    latest: int
    sidecar: str | None = None


@dataclass(frozen=True, slots=True)
class _Lifetimes:
    """The records of one index that retention may delete and those it keeps."""

    expired: tuple[GenerationRecord, ...]
    retained: tuple[GenerationRecord, ...]


type _Kind = Literal["incomplete", "regressed", "sidecars"]
type _Restored = Literal["restored", "stale", "none"]


@dataclass(frozen=True, slots=True)
class _Damaged:
    """The index or a sidecar lags the latest record, in a way a writer can repair.

    ``incomplete`` is a file that holds the latest record's base, ``regressed`` one
    that holds the digest of an older record, and ``sidecars`` a file that holds the
    latest record's digest beside sidecars that do not match theirs. ``matched`` is
    the older record whose digest the file holds, when there is one.
    """

    kind: _Kind
    latest: int
    record: GenerationRecord
    matched: GenerationRecord | None
    data: bytes
    digest: str
    sidecars: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Lost:
    """Another writer took *number*."""

    number: int


@dataclass(frozen=True, slots=True)
class _Pending:
    """The record at *number* exists and does not read yet."""

    number: int


@dataclass(frozen=True, slots=True)
class _Committed[V]:
    value: V


type _Look[V] = _Committed[V] | _Behind | _Damaged | _Refused | _Lost | _Pending


@dataclass(frozen=True, slots=True)
class VerifiedFrame:
    """The rows of an index that a verified read returned, and what vouched for them.

    Attributes:
        frame: The rows as text cells.
        generation: The generation of the record whose digest the file held, -1 for
            an index with no record.
        digest: The digest of the bytes read.
    """

    frame: pd.DataFrame
    generation: int
    digest: str


@dataclass(frozen=True, slots=True)
class ShownGeneration:
    """The newest listed record whose digest a file shows.

    Attributes:
        latest: The newest generation this host lists, -1 when it lists none.
        record: The newest record, at or below *latest*, whose digest the file shows,
            or ``None`` when it shows none.
    """

    latest: int
    record: GenerationRecord | None


@dataclass(frozen=True, slots=True)
class ShownSidecar:
    """A sidecar and the newest retained record that names it.

    Attributes:
        name: The sidecar's path from the dataset root.
        record: The newest retained record that names it, ``None`` when none does.
        data: The bytes of the file, ``None`` when it is gone or its folder is not
            visible on this host, or when its open was refused.
        folder_visible: Whether this host sees the sidecar's folder. A run root that
            a cleanup removed, or that this host does not see yet, has none.
        refused: Whether the open of the file was refused, so that its content is not
            known.
    """

    name: str
    record: GenerationRecord | None
    data: bytes | None
    folder_visible: bool = True
    refused: bool = False

    @property
    def agrees(self) -> bool:
        """Whether the file is as the record says, or no record can say."""
        record = self.record
        if record is None or not self.folder_visible:
            return True
        return self.data is not None and (
            content_digest(self.data) == record.sidecars[self.name]
        )

    def refusal(self, base_dir: Path, index: Path) -> IndexGenerationStale:
        """The error for a sidecar of *index* that does not agree with its record.

        It names the record's generation and, as the index refusals do, the commit
        that records the file's current digest. For a file whose open was refused it
        names neither.

        Raises:
            ValueError: *index* is outside *base_dir*, or no record names the sidecar.
        """
        record = self.record
        if record is None:
            msg = f"no record names the sidecar {self.name}"
            raise ValueError(msg)
        relative = index.relative_to(base_dir).as_posix()
        behind = _SidecarBehind(self.name, record.generation, refused=self.refused)
        digest = None if self.data is None else content_digest(self.data)
        return _stale(behind, index, relative, digest, path=base_dir / self.name)


@dataclass(frozen=True, slots=True)
class _TooOld:
    """The newest record visible is older than the generation asked for."""

    latest: int
    wanted: int


@dataclass(frozen=True, slots=True)
class _SidecarBehind:
    """A sidecar does not match the newest record that names it.

    ``refused`` says that its open was refused, so its content is not known.
    """

    name: str
    number: int
    refused: bool = False


type _Reading = VerifiedFrame | _Behind | _Damaged | _Refused | _TooOld | _SidecarBehind


@dataclass(slots=True)
class _Linked[V]:
    """A generation whose link reported that the name exists, awaiting its reader."""

    number: int
    record: GenerationRecord
    index_temporary: Path | None
    record_temporary: Path
    sidecars: Mapping[str, bytes]
    value: V
    taken: bool = False
    """Whether this writer renames nothing any more: its temporary file is gone, which
    another writer published as a rule, or later generations exist."""


class _NotYetVisible(Exception):
    """The rows a replay needs are not all readable on this host yet."""


class _SidecarRefused(Exception):
    """The open of the sidecar *name* was refused, so its content is not known."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name: str = name


def _write_synced(path: Path, data: bytes, *, mode: int = 0o644) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "wb") as handle:
        _ = handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _link_exclusive(
    view: SharedView, source: Path, target: Path, *, what: str, consequence: str
) -> None:
    """Link *source* to *target*, an exclusive create.

    Args:
        view: The file operations of this host's view of the mount.
        source: The complete file to link.
        target: The name to create.
        what: What the link creates, as the refusal's message names it.
        consequence: What a mount that refuses hard links stops, as the refusal's
            message gives it.

    Raises:
        FileExistsError: *target* exists.
        IndexFenceUnsupported: The mount refuses hard links.
    """
    try:
        view.link(source, target)
    except FileExistsError:
        raise
    except OSError as error:
        if error.errno in _UNSUPPORTED_LINK:
            directory = target.parent.resolve()
            code = errno.errorcode.get(error.errno or 0, str(error.errno))
            msg = (
                f"the filesystem holding {directory}"
                f"{mount_description(directory)} refuses hard links ({code}), "
                f"which {what} is created with. {consequence}: use a mount that "
                "supports hard links."
            )
            raise IndexFenceUnsupported(msg) from None
        raise


def link_new(
    view: SharedView,
    path: Path,
    data: bytes,
    *,
    mode: int,
    what: str,
    consequence: str,
) -> bool:
    """Create *path* holding *data*, once, through a complete temporary file.

    The temporary file is written whole and made durable before it is linked to the
    name. The name never shows a partial file and exactly one creator wins. The
    directory of *path* exists. A writer whose file must outlive the link, as an
    index rewrite's does until it publishes, links it itself.

    Args:
        view: The file operations of this host's view of the mount.
        path: The name to create.
        data: The content.
        mode: The mode the temporary file is created with, which the process's
            umask reduces.
        what: What the link creates, as the refusal's message names it.
        consequence: What a mount that refuses hard links stops, as the refusal's
            message gives it.

    Returns:
        ``True`` when this call created *path*, ``False`` when the name was taken.

    Raises:
        IndexFenceUnsupported: The mount refuses hard links.
    """
    staged = path.parent / (
        f"{ATOMIC_TEMP_PREFIX}{path.stem}-{secrets.token_hex(8)}{ATOMIC_TEMP_SUFFIX}"
    )
    _write_synced(staged, data, mode=mode)
    try:
        try:
            _link_exclusive(view, staged, path, what=what, consequence=consequence)
        except FileExistsError:
            return False
        view.fsync_directory(path.parent)
        return True
    finally:
        _remove(staged)


def _remove(path: Path) -> None:
    path.unlink(missing_ok=True)


def _covers(ranges: Sequence[tuple[int, int]], number: int) -> bool:
    return any(first <= number <= last for first, last in ranges)


def _decided(applied: AppliedRange) -> tuple[int, int]:
    """The records of a rows file that a generation's naming of it decided.

    An empty range names a file whose records the generation did not apply from the
    file itself. The commit decided every record of the file for the index, and kept
    what it applied in a rows file of its own, so the file's records are all covered.
    """
    if applied.first > applied.last:
        return (0, sys.maxsize)
    return (applied.first, applied.last)


class _Observer:
    """The looks at an index and its records that a writer and a reader share."""

    def __init__(self, view: SharedView, base_dir: Path, index: Path) -> None:
        self.view = view
        self.base_dir = base_dir
        self.index = index
        self.directory = generation_directory(base_dir, index)
        self.relative = index.relative_to(base_dir).as_posix()
        self.seen = -1
        self.lowest = 0
        self._records: MutableMapping[int, GenerationRecord] = {}

    def latest_record(self) -> int:
        """The newest record number this host lists, -1 when it lists none.

        Records the lowest number listed, and probes the number after the newest by
        path, so a record that a lagging listing misses still counts.
        """
        try:
            names = self.view.list_directory(self.directory)
        except FileNotFoundError:
            names = ()
        listed = sorted(
            number for name in names if (number := record_number(name)) is not None
        )
        self.lowest = listed[0] if listed else 0
        # A mapping shared with other threads: take a snapshot of the numbers, and
        # let a record that another thread already removed be gone.
        for number in tuple(self._records):
            if number < self.lowest:
                _ = self._records.pop(number, None)
        latest = max(listed[-1] if listed else -1, self.seen)
        while self.exists(latest + 1):
            latest += 1
        self.seen = latest
        return latest

    def observe(
        self, *, check_sidecars: bool, clock: Callable[[], float]
    ) -> _Observed | _Behind | _Damaged | _Refused:
        """Step 1: the latest record, the file's digest, and how they relate.

        Args:
            check_sidecars: Whether a sidecar that the latest record names and
                that does not match makes the look damaged. A writer checks each
                sidecar of the latest record once; a reader checks the sidecars
                it reads on its own.
            clock: The boot clock, which stamps the look.
        """
        latest = self.latest_record()
        try:
            data = read_visible(self.view, self.index)
        except OpenRefused:
            return _Refused(latest)
        except FileNotFoundError:
            data = b""
        digest = content_digest(data)
        at = clock()
        if latest < 0:
            return _Observed(-1, None, data, digest, at)
        record = self.read_record(latest)
        if record is None:
            return _Behind(digest, latest, readable=False)
        if digest == record.digest:
            if check_sidecars:
                unwritten = self._unwritten_sidecars(record)
                if isinstance(unwritten, _Refused):
                    return unwritten
                if unwritten:
                    return _Damaged(
                        "sidecars", latest, record, None, data, digest, unwritten
                    )
            return _Observed(latest, record, data, digest, at)
        if digest == record.base:
            matched = self._older_match(latest - 1, digest)
            return _Damaged("incomplete", latest, record, matched, data, digest, ())
        older = self._older_match(latest - 1, digest)
        if older is not None:
            return _Damaged("regressed", latest, record, older, data, digest, ())
        return _Behind(digest, latest, readable=True, data=data)

    def exists(self, number: int) -> bool:
        """Whether record *number* exists, by a lookup of its path."""
        try:
            _ = stat_visible(self.view, self.directory / f"{number}.json")
        except FileNotFoundError:
            return False
        return True

    def read_record(self, number: int) -> GenerationRecord | None:
        """Record *number*, or ``None`` while it is absent, empty or cut short.

        A record is written once, so a record that read is kept.
        """
        known = self._records.get(number)
        if known is not None:
            return known
        try:
            data = read_visible(self.view, self.directory / f"{number}.json")
        except FileNotFoundError:
            return None
        record = parse_generation_record(data)
        if record is not None:
            self._records[number] = record
        return record

    def keep_records_in(self, records: MutableMapping[int, GenerationRecord]) -> None:
        """Read and keep the records in *records*, which other looks share."""
        self._records = records

    def newest_with_digest(self, latest: int, digest: str) -> GenerationRecord | None:
        """The newest record numbered *latest* or less whose digest is *digest*."""
        return self._older_match(latest, digest)

    def _older_match(self, below: int, digest: str) -> GenerationRecord | None:
        """The newest record numbered *below* or less whose digest is *digest*."""
        for number in range(below, self.lowest - 1, -1):
            record = self.read_record(number)
            if record is not None and record.digest == digest:
                return record
        return None

    def mutations_of(self, record: GenerationRecord) -> list[IndexMutation]:
        """The records of *record*'s ranges that change this index, in file order.

        Raises:
            _NotYetVisible: A range is not completely readable on this host.
        """
        found: list[IndexMutation] = []
        for applied in record.applied:
            path = self.base_dir / applied.file
            self.view.refresh_directory(path.parent)
            try:
                data = self.view.read_bytes(path)
            except FileNotFoundError:
                raise _NotYetVisible from None
            read = parse_rows_file(data)
            by_number = {item.seq: item.mutation for item in read.records_before_gap}
            for number in range(applied.first, applied.last + 1):
                mutation = by_number.get(number)
                if mutation is None:
                    raise _NotYetVisible
                if mutation_index(mutation) == record.index:
                    found.append(mutation)
        return found

    def folder_visible(self, folder: Path) -> bool:
        """Whether this host sees *folder*, a run root that may be removed or new."""
        try:
            _ = self.view.stat(folder)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def sidecar_differences(
        self, latest: int
    ) -> dict[str, tuple[GenerationRecord, bytes | None]]:
        """The sidecars that differ from the newest retained record naming them.

        One read of each. A sidecar of a folder this host does not see is left out,
        as :meth:`_unwritten_sidecars` leaves it. The bytes are ``None`` for a file
        that is gone from a folder that exists.

        Raises:
            _SidecarRefused: The open of a sidecar was refused.
        """
        newest: dict[str, GenerationRecord] = {}
        for number in range(latest, self.lowest - 1, -1):
            record = self.read_record(number)
            if record is not None:
                for name in record.sidecars:
                    _ = newest.setdefault(name, record)
        found: dict[str, tuple[GenerationRecord, bytes | None]] = {}
        for name in sorted(newest):
            path = self.base_dir / name
            if not self.folder_visible(path.parent):
                continue
            record = newest[name]
            data = self.sidecar_bytes(name)
            if data is None or content_digest(data) != record.sidecars[name]:
                found[name] = (record, data)
        return found

    def refused(self, last: _Refused) -> IndexGenerationStale:
        """The error for a wait that ended while an open was refused."""
        path = None if last.sidecar is None else self.base_dir / last.sidecar
        return _stale(last, self.index, self.relative, path=path)

    def sidecar_bytes(self, name: str) -> bytes | None:
        """The bytes of the sidecar *name*, ``None`` for a file that is gone.

        Raises:
            _SidecarRefused: The open of the file was refused.
        """
        try:
            return read_visible(self.view, self.base_dir / name)
        except OpenRefused:
            raise _SidecarRefused(name) from None
        except FileNotFoundError:
            return None

    def shown_sidecar(self, name: str, latest: int) -> ShownSidecar:
        """The sidecar *name* and the newest record numbered *latest* or less naming it."""
        for number in range(latest, self.lowest - 1, -1):
            record = self.read_record(number)
            if record is None or name not in record.sidecars:
                continue
            path = self.base_dir / name
            if not self.folder_visible(path.parent):
                return ShownSidecar(name, record, None, folder_visible=False)
            try:
                data = read_visible(self.view, path)
            except OpenRefused:
                return ShownSidecar(name, record, None, refused=True)
            except FileNotFoundError:
                return ShownSidecar(name, record, None)
            return ShownSidecar(name, record, data)
        return ShownSidecar(name, None, None)

    def _unwritten_sidecars(
        self, record: GenerationRecord
    ) -> tuple[str, ...] | _Refused:
        """The sidecars of *record* whose bytes do not match, one read of each.

        A sidecar that does not exist in a folder that does not exist is skipped:
        a cleanup or a relocation removed or moved its run root outside the fence,
        or this host does not see the folder yet, and waiting could not change it.

        Returns:
            The names, or a refused look when the open of a sidecar was refused, which
            does not tell whether the file matches.
        """
        found: list[str] = []
        for name, expected in sorted(record.sidecars.items()):
            path = self.base_dir / name
            try:
                data = read_visible(self.view, path)
            except OpenRefused:
                return _Refused(record.generation, name)
            except FileNotFoundError:
                if self.folder_visible(path.parent):
                    found.append(name)
                continue
            if content_digest(data) != expected:
                found.append(name)
        return tuple(found)


class GenerationLedger:
    """The records of one index, read once and kept, for a writer that asks what was applied.

    A record is written once, so a ledger keeps each that it read. A commit asks
    for the history at the generation its fence just observed, again after every
    lost link.
    """

    def __init__(
        self,
        view: SharedView,
        base_dir: Path,
        index: Path,
        *,
        wall_clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._observer = _Observer(view, base_dir, index)
        self._wall_clock = wall_clock

    def history(self, latest: int) -> GenerationHistory:
        """The rows files that the records numbered up to *latest* applied.

        A run of numbers that no file has, below a record older than the retention
        cutoff, is records that retention deleted: a record is created after the
        one below it, so each was older than the record above and cannot be one that
        this host does not see yet. Retention deleted it once every rows file it
        named was gone, so the history lacks nothing by it, and the run is skipped
        without a read per number. A run below a younger record is read number by
        number, and leaves the history incomplete at the first that does not read.

        Args:
            latest: The newest generation to read, -1 for an index with no record.
        """
        observer = self._observer
        observer.view.refresh_directory(observer.directory)
        try:
            names = observer.view.list_directory(observer.directory)
        except FileNotFoundError:
            names = ()
        listed = sorted(
            number
            for name in names
            if (number := record_number(name)) is not None and number <= latest
        )
        applied: dict[str, int] = {}
        finishes: tuple[PendingFinish, ...] = ()
        left_out: dict[int, tuple[LeftOut, ...]] = {}
        if latest >= 0 and not listed:
            return GenerationHistory(latest, applied, complete=False)
        cutoff = retention_cutoff(self._wall_clock())

        def take(number: int, record: GenerationRecord) -> None:
            nonlocal finishes
            for item in record.applied:
                _ = applied.setdefault(item.file, number)
            finishes = record.pending_finishes
            if record.left_out:
                left_out[number] = record.left_out

        previous = listed[0] - 1 if listed else latest
        for above in (*listed, None):
            gap = range(previous + 1, latest + 1 if above is None else above)
            if gap and (above is None or not self._expired(above, cutoff)):
                for number in gap:
                    missing = observer.read_record(number)
                    if missing is None:
                        return GenerationHistory(latest, applied, complete=False)
                    take(number, missing)
            if above is None:
                break
            record = observer.read_record(above)
            if record is None:
                return GenerationHistory(latest, applied, complete=False)
            take(above, record)
            previous = above
        return GenerationHistory(
            latest,
            applied,
            complete=True,
            pending_finishes=finishes,
            left_out=left_out,
        )

    def _expired(self, number: int, cutoff: datetime) -> bool:
        """Whether record *number* reads and is older than *cutoff*."""
        record = self._observer.read_record(number)
        written = None if record is None else parse_instant(record.at)
        return written is not None and written < cutoff


def _describe(last: object, index: Path, command: str) -> str:
    """The cause of a wait that ran out of its limit at the look *last*.

    *command* is the remedy :func:`_remedy_command` gives for the look.
    """
    match last:
        case _Refused(sidecar=None):
            detail = refused_open_cause("the file")
        case _Refused(sidecar=str() as name):
            detail = refused_open_cause(f"the sidecar {name}")
        case _SidecarBehind(name=name, refused=True):
            detail = refused_open_cause(f"the sidecar {name}")
        case _Behind(digest=digest, latest=latest, readable=True, data=data):
            held = "is absent or empty" if not data else f"has the digest {digest}"
            detail = (
                f"the file {held}, which no generation record has, and the "
                f"latest record is {latest}. A writer outside the generation "
                "fence may have written it: a writer of an older release, a "
                "hand edit, or a call the generation records do not cover. "
                "Every commit to the index stops until a person runs "
                f"`{command}`, "
                "which restores the rows the retained records appended"
            )
        case _Behind(digest=digest, latest=latest):
            detail = (
                f"its content digest is {digest} and the latest generation "
                f"record, {latest}.json, could not be read"
            )
        case _Pending(number=number):
            detail = (
                f"the record {number}.json, which another writer created, "
                "could not be read"
            )
        case _Damaged(kind="incomplete", latest=latest):
            detail = (
                f"generation {latest} was recorded for it and its rename over "
                "the index has not reached this host. A writer that stopped before "
                "its rename, or a client's stale cache, leaves it so, and "
                f"`{command}` publishes generation {latest} once its writer is not "
                "live"
            )
        case _Damaged(kind="regressed", latest=latest, matched=matched):
            held = (
                "an earlier generation" if matched is None else str(matched.generation)
            )
            detail = (
                f"it holds generation {held} while {latest} is the latest. A late "
                "rename or a client's stale cache leaves it so, and "
                f"`{command}` publishes generation {latest} once its writer is not "
                "live"
            )
        case _Damaged(sidecars=names, latest=latest):
            detail = (
                f"the sidecar {', '.join(names)} does not match the digest that "
                f"generation {latest} records"
            )
        case _TooOld(latest=latest, wanted=wanted):
            detail = (
                f"the newest generation record visible is {latest}, older than "
                f"the generation {wanted} that was asked for"
            )
        case _SidecarBehind(name=name, number=number):
            detail = (
                f"the sidecar {name} does not match the digest that generation "
                f"{number} records. A hand edit, or a writer of an older release, "
                f"leaves it so, and `{command}` records its current digest"
            )
        case _:
            detail = "other writers kept taking the next generation number"
    msg = (
        f"the index {index} did not match a generation record within "
        f"the visibility limit: {detail}. Nothing was written."
    )
    return msg


def _remedy_command(relative: str, *, regressed: bool) -> str:
    """The command that takes up the index at *relative*, as a refusal names it.

    ``--repair`` publishes the latest generation over a regressed file, and
    ``--accept-current`` records any other file as it is.
    """
    flag = "--repair" if regressed else "--accept-current"
    return f"mosaic runs commit -m dataset.yaml {flag} {relative}"


def _stale(
    last: object,
    index: Path,
    relative: str,
    digest: str | None = None,
    *,
    path: Path | None = None,
) -> IndexGenerationStale:
    """The error of a wait that ran out of its limit at the look *last*.

    A file that holds an older generation than the latest record's, whether a late
    rename put it back or the latest rename never reached it, is a regression: the
    repair verb publishes the latest generation over either. *digest* is the digest
    the file held, when *last* does not carry it, and *path* the file waited on, the
    index when ``None``. An index or a sidecar that could not be opened has no
    digest, and no command takes it up.
    """
    regressed = isinstance(last, _Damaged) and last.kind != "sidecars"
    if isinstance(last, (_Behind, _Damaged)):
        digest = last.digest
    command = _remedy_command(relative, regressed=regressed)
    refused = isinstance(last, _Refused) or (
        isinstance(last, _SidecarBehind) and last.refused
    )
    return IndexGenerationStale(
        _describe(last, index, command),
        regressed=regressed,
        path=index if path is None else path,
        digest=None if refused else digest,
        command=None if refused else command,
    )


@dataclass(frozen=True, slots=True)
class _TakenUp:
    """What an accepting commit does with the sidecars that differ from their records.

    ``taken`` holds the digest of each file recorded as it is, ``rebuilt`` the
    content of each file rebuilt from the records, which the generation writes, and
    ``restored`` the files put back that a record already names, which only need
    writing.
    """

    taken: Mapping[str, str]
    rebuilt: Mapping[str, bytes]
    restored: Mapping[str, bytes]

    @property
    def names(self) -> tuple[str, ...]:
        """Every sidecar the commit took up, by path from the dataset root."""
        return tuple(sorted({*self.taken, *self.rebuilt, *self.restored}))


def _reached(
    seen: _Observed | _Behind | _Damaged | _Refused, record: GenerationRecord
) -> bool:
    """Whether the index holds the generation of *record* or one built over it."""
    if isinstance(seen, _Refused):
        # Beside a refused sidecar the index itself matches the latest record.
        return seen.sidecar is not None
    if isinstance(seen, _Observed) or seen.digest == record.digest:
        return True
    if not isinstance(seen, _Damaged):
        return False
    # Over a differing sidecar the index itself matches the latest record.
    return seen.kind == "sidecars" or (
        seen.matched is not None and seen.matched.generation >= record.generation
    )


def _chosen_for(
    name: str,
    chain: Sequence[tuple[GenerationRecord, list[IndexMutation]]],
    rules: SidecarRules,
) -> tuple[SidecarRule | None, list[IndexMutation]]:
    """The rule of the sidecar *name* and the records of *chain* that change it.

    A record that adopted the file as it found it ends the history before it: the
    records of the generations that came earlier were merged into a file that was
    then replaced, so only those after it merge over the file that is there.
    """
    rule: SidecarRule | None = None
    chosen: list[IndexMutation] = []
    for record, mutations in chain:
        if name in record.adopted_sidecars:
            chosen = []
            continue
        for mutation in mutations:
            candidate = rules.get(type(mutation))
            if candidate is not None and candidate.path_of(mutation) == name:
                rule = rule or candidate
                chosen.append(mutation)
    return rule, chosen


class _Fence[V](_Observer):
    """One commit: the looks of :func:`wait_until` and the state they share."""

    def __init__(
        self,
        view: SharedView,
        base_dir: Path,
        index: Path,
        build: Callable[[pd.DataFrame], GenerationBuild[V]],
        writer: GenerationWriter,
        clock: Callable[[], float],
        rules: SidecarRules,
        wall_clock: Callable[[], datetime],
        record_rows: RecordRows | None,
        on_foreign: Callable[
            [pd.DataFrame, tuple[PendingFinish, ...]], GenerationBuild[V]
        ]
        | None,
        on_base: Callable[[int], None] | None,
        on_sidecars: Callable[[], V] | None,
        on_adopted: Callable[[tuple[str, ...]], None] | None,
        *,
        regression_waits_writer: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(view, base_dir, index)
        self.sleep = sleep
        self.regression_waits_writer = regression_waits_writer
        self.repaired = False
        self.build = build
        self.on_base = on_base
        self.on_sidecars = on_sidecars
        self.on_adopted = on_adopted
        self.record_rows = record_rows
        self.on_foreign = on_foreign
        self.writer = writer
        self.clock = clock
        self.rules = rules
        self.wall_clock = wall_clock
        self.linked: _Linked[V] | None = None
        self.since: tuple[tuple[object, ...], float] | None = None
        self.episodes = 0
        self.restarts: dict[tuple[object, ...], int] = {}
        self.repair_wait_extended = False

    def progress(self) -> int:
        """The newest record seen, and each new damaged state this commit met.

        A commit that finds the index damaged waits the whole limit from that
        look before it repairs, so the limit of the wait restarts there. A
        repair that cannot read the rows or a sidecar yet gets one more limit, and
        a damage that came back :data:`EPISODES_PER_DAMAGE` times restarts it no more.
        """
        return self.seen + self.episodes

    def look(self) -> Observation[_Look[V]]:
        """One pass of steps 1 to 5 under the lock, or the read of a pending link.

        Taking the lock opens the index too, and a refusal there is a refused look. An
        error under the lock is raised, because the pass may have committed by then.
        """
        locked = False
        absent = not self.index.exists()
        try:
            with index_lock(self.index, fenced=True):
                locked = True
                try:
                    if self.linked is not None and not self.linked.taken:
                        return self._read_winner(self.linked)
                    return self._pass()
                except _SidecarRefused as refused:
                    return Observation(_Refused(self.seen, refused.name), False)
                finally:
                    if absent:
                        remove_empty_index(self.index)
        except OSError as error:
            if (
                locked
                or error.errno != errno.EINVAL
                or error.filename is None
                or resolved_path(Path(error.filename)) != resolved_path(self.index)
            ):
                raise
            self.since = None
            return Observation(_Refused(self.seen), False)

    def discard(self) -> None:
        """Remove the files of a link that is still pending."""
        if self.linked is not None:
            self._drop(self.linked)

    def _drop(self, linked: _Linked[V]) -> None:
        if linked.index_temporary is not None:
            _remove(linked.index_temporary)
        _remove(linked.record_temporary)
        self.linked = None

    def _pass(self, *, looked_again: bool = False) -> Observation[_Look[V]]:
        accepting = self.on_foreign is not None
        seen = self.observe(check_sidecars=not accepting, clock=self.clock)
        # A generation whose file another writer took is this writer's own, so nothing
        # is built again: it waits, and repairs, as the next writer would.
        taken = self.linked
        if taken is not None and _reached(seen, taken.record):
            self._finish(taken)
            return Observation(_Committed(taken.value), True)
        if isinstance(seen, _Refused):
            self.since = None
            return Observation(seen, False)
        restored = self._restore_kept(seen)
        if restored == "restored":
            return self._pass(looked_again=looked_again)
        if restored == "stale" and not isinstance(seen, _Observed):
            return self._after_stale_view(seen, looked_again=looked_again)
        if isinstance(seen, _Damaged):
            return self._damaged(seen)
        self.since = None
        if isinstance(seen, _Behind):
            if taken is not None:
                return Observation(seen, False)
            accepted = self._accepted(seen)
            if accepted is None or self.on_foreign is None:
                return Observation(seen, False)
            if not accepted.data and (looked_again or not self._still_shown(seen)):
                return self._after_stale_view(seen, looked_again=looked_again)
            self._announce(accepted.latest)
            built = self.on_foreign(
                index_frame_from_bytes(accepted.data),
                accepted.record.pending_finishes if accepted.record else (),
            )
            taking = self._take_up(accepted.latest)
            if taking.taken or taking.rebuilt:
                built = replace(
                    built,
                    sidecars={**(built.sidecars or {}), **taking.rebuilt},
                    taken={**(built.taken or {}), **taking.taken},
                )
            return self._write(accepted, built, foreign=True)
        if seen.record is not None:
            self._announce(seen.latest)
            if accepting and self.on_sidecars is not None:
                taking = self._take_up(seen.latest)
                if taking.taken or taking.rebuilt:
                    built = GenerationBuild(
                        None,
                        self.on_sidecars(),
                        sidecars=taking.rebuilt,
                        taken=taking.taken,
                    )
                    return self._write(seen, built, foreign=True)
                if taking.restored:
                    return Observation(_Committed(self.on_sidecars()), True)
            return self._write(seen, self.build(index_frame_from_bytes(seen.data)))
        self._announce(seen.latest)
        built = self.build(index_frame_from_bytes(seen.data))
        if built.frame is None and not built.sidecars:
            return Observation(_Committed(built.value), True)
        made = self._record_zero(seen)
        if isinstance(made, Observation):
            return made
        return self._write(made, built)

    def _after_stale_view(
        self, seen: _Behind | _Damaged, *, looked_again: bool
    ) -> Observation[_Look[V]]:
        """Look once more when the view that gave *seen* proved out of date.

        This look may be the last of the wait, and another writer may have published
        the index since *seen*: a refusal that reports *seen* would then be false. A
        second stale view in one look reports its state as it is, because a host may
        go on listing a file that is gone. The second look follows at once, over the
        view that just proved out of date, so it never accepts an empty index.
        """
        if looked_again:
            return Observation(seen, False)
        self.view.refresh_directory(self.directory)
        self.view.refresh_directory(self.index.parent)
        return self._pass(looked_again=True)

    def _restore_kept(self, seen: _Observed | _Behind | _Damaged) -> _Restored:
        """Publish a kept temporary file over an index that is absent or empty.

        A rename that a mount refused, or a writer killed during it, can remove the
        index and leave the temporary file that holds the latest record's bytes
        (:func:`~mosaic.core.pipeline.publish_temp.move_into_place`). The caller
        holds the index lock, under which a writer renames. The file is the only
        copy, so a publish that fails for any reason keeps it.

        Returns:
            ``"restored"`` when a file was published, and the caller looks again.
            ``"stale"`` when this host's view of the folder is out of date: it lists
            a file that is gone, or a fresh look shows another state. The index may
            then hold rows that *seen* does not show, so the caller does not take
            *seen* as a base. ``"none"`` when there is nothing to restore.
        """
        if isinstance(seen, _Behind) and seen.readable:
            record = self.read_record(seen.latest)
        elif isinstance(seen, _Damaged) and seen.kind in ("incomplete", "regressed"):
            record = seen.record
        else:
            return "none"
        if seen.data or record is None or record.size == 0:
            return "none"
        kept, listed_gone = self._kept_temporary(record)
        if kept is None:
            # A damaged index that a fresh look confirms can be repaired, though a host
            # may go on listing the name. An unexplained one may only be accepted.
            if not listed_gone:
                return "none"
            confirmed = isinstance(seen, _Damaged) and self._still_shown(seen)
            return "none" if confirmed else "stale"
        if not self._still_shown(seen):
            return "stale"
        try:
            self._move_into_place(kept, self.index, target_lost=True)
        except FileNotFoundError:
            return "stale"
        self.view.fsync_directory(self.index.parent)
        _LOGGER.warning("restored %s from %s, which a writer kept", self.index, kept)
        self.since = None
        self.repaired = True
        return "restored"

    def _kept_temporary(self, record: GenerationRecord) -> tuple[Path | None, bool]:
        """The temporary file beside the index that holds the bytes of *record*.

        The second value says whether a listed temporary file was gone when read.
        """
        prefix = f"{ATOMIC_TEMP_PREFIX}{self.index.stem}-"
        listed_gone = False
        for name in self.view.list_directory(self.index.parent):
            if not (name.startswith(prefix) and name.endswith(ATOMIC_TEMP_SUFFIX)):
                continue
            candidate = self.index.parent / name
            try:
                if self.view.stat(candidate).size != record.size:
                    continue
                data = self.view.read_bytes(candidate)
            except FileNotFoundError:
                listed_gone = True
                continue
            if content_digest(data) == record.digest:
                return candidate, listed_gone
        return None, listed_gone

    def _still_shown(self, seen: _Behind | _Damaged) -> bool:
        """Whether a look over refreshed directories shows the state of *seen*.

        A wait for the index lock can follow the refresh of a look, and another
        writer can publish the index during it.
        """
        self.view.refresh_directory(self.directory)
        self.view.refresh_directory(self.index.parent)
        again = self.observe(check_sidecars=False, clock=self.clock)
        return (
            not isinstance(again, (_Observed, _Refused))
            and again.latest == seen.latest
            and again.digest == seen.digest
        )

    def _move_into_place(
        self, temporary: Path, final: Path, *, target_lost: bool = False
    ) -> None:
        """:func:`~mosaic.core.pipeline.publish_temp.move_into_place` through the view."""
        move_into_place(
            temporary,
            final,
            rename=self.view.rename,
            clock=self.clock,
            sleep=self.sleep,
            target_lost=target_lost,
        )

    def _announce(self, latest: int) -> None:
        """Tell the caller which generation the next call of ``build`` reads from."""
        if self.on_base is not None:
            self.on_base(latest)

    def _accepted(self, seen: _Behind) -> _Observed | None:
        """The foreign file as the base of a generation that accepts it.

        Only a commit that was asked to accept a file written outside the fence
        takes it, and only when the latest record reads.
        """
        if self.on_foreign is None or not seen.readable or seen.latest < 0:
            return None
        record = self.read_record(seen.latest)
        if record is None:
            return None
        return _Observed(seen.latest, record, seen.data, seen.digest, self.clock())

    def _take_up(self, latest: int) -> _TakenUp:
        """Decide each sidecar an accepting commit takes up, and put back the gone ones.

        A sidecar that differs from the newest record naming it is left to a repair
        when merging that record's own changes over the file gives the recorded
        digest back. A record that took the file up as it found it and a file that
        is gone are put back when the retained records before that record give the
        recorded digest. Otherwise a file that exists is taken as it is, and one
        that is gone is rebuilt from the retained records that name it, merged in
        record order. The files put back are written here, the others are
        returned for the generation to record.

        Raises:
            IndexGenerationStale: A rows file that a record names is not readable, or
                a sidecar is gone and the retained records cannot rebuild it.
            _SidecarRefused: The open of a sidecar was refused. Nothing was written.
        """
        taken: dict[str, str] = {}
        rebuilt: dict[str, bytes] = {}
        restored: dict[str, bytes] = {}
        for name, (record, current) in self.sidecar_differences(latest).items():
            decided = self._take_up_one(name, record, current, latest)
            if decided is None:
                continue
            how, body = decided
            if how == "taken":
                taken[name] = content_digest(body)
            elif how == "rebuilt":
                rebuilt[name] = body
            else:
                restored[name] = body
        for name, body in restored.items():
            _ = self._write_sidecar(name, body)
        found = _TakenUp(taken, rebuilt, restored)
        if self.on_adopted is not None:
            self.on_adopted(found.names)
        return found

    def _take_up_one(
        self,
        name: str,
        record: GenerationRecord,
        current: bytes | None,
        latest: int,
    ) -> tuple[Literal["taken", "rebuilt", "restored"], bytes] | None:
        """How an accepting commit takes up *name*, ``None`` to leave it to a repair."""
        try:
            if name in record.adopted_sidecars:
                if current is None:
                    again = self._readopted(name, record)
                    if again is not None:
                        return "restored", again
            else:
                rule, own = _chosen_for(
                    name, [(record, self.mutations_of(record))], self.rules
                )
                if (
                    rule is not None
                    and own
                    and content_digest(rule.merge(current, own))
                    == record.sidecars[name]
                ):
                    return None
            if current is not None:
                return "taken", current
            chain = self._retained_chain(latest + 1)
        except _NotYetVisible:
            msg = (
                f"a rows file that a record of {self.index} names is not readable, "
                f"so the sidecar {name} cannot be taken up. Nothing was written."
            )
            raise IndexGenerationStale(msg) from None
        rule, chosen = _chosen_for(name, chain, self.rules)
        if rule is None or not chosen:
            msg = (
                f"the sidecar {name} of {self.index} is gone and no retained record "
                "can rebuild it. Restore the file, then accept it again. Nothing was "
                "written."
            )
            raise IndexGenerationStale(msg)
        return "rebuilt", rule.merge(None, chosen)

    def _retained_chain(
        self, below: int
    ) -> list[tuple[GenerationRecord, list[IndexMutation]]]:
        """The retained records numbered under *below* with the changes of this index.

        Retention deletes a record only when every rows file it names is gone or
        deletable, so a record that is still listed has its rows files.

        Raises:
            _NotYetVisible: A rows file is not completely readable on this host.
        """
        return [
            (kept, self.mutations_of(kept))
            for number in range(self.lowest, below)
            if (kept := self.read_record(number)) is not None
        ]

    def _readopted(self, name: str, record: GenerationRecord) -> bytes | None:
        """The file that *record* took up, rebuilt from the records before it.

        A commit that rebuilds a gone sidecar records the digest of the rebuilt file
        and may die before it writes it. The same merge, over the retained records
        before *record* from the newest generation that took the file up earlier,
        gives the file back when its digest is the recorded one.

        Raises:
            _NotYetVisible: A rows file is not completely readable on this host.
        """
        rule, chosen = _chosen_for(
            name, self._retained_chain(record.generation), self.rules
        )
        if rule is None or not chosen:
            return None
        body = rule.merge(None, chosen)
        return body if content_digest(body) == record.sidecars[name] else None

    def _damaged(self, seen: _Damaged) -> Observation[_Look[V]]:
        """Wait on a damaged index, and repair it once a writer may.

        A writer repairs after it has seen the same damage for the visibility
        limit by its own boot clock, and, unless the file holds an older
        generation, when the record's writer is not live. A replay of an older
        generation has no writer to wait for: whoever renamed it late is done. A
        fence made with ``regression_waits_writer`` waits for it there too. No fence
        waits for itself: over its own record it has no file left to rename.
        """
        now = self.clock()
        signature = (seen.kind, seen.latest, seen.digest, seen.sidecars)
        if self.since is None or self.since[0] != signature:
            self.since = (signature, now)
            met = self.restarts.get(signature, 0)
            self.restarts[signature] = met + 1
            if met < EPISODES_PER_DAMAGE:
                self.episodes += 1
        if now - self.since[1] < visibility_limit_seconds():
            return Observation(seen, False)
        waits_writer = seen.kind != "regressed" or self.regression_waits_writer
        if self.linked is not None and seen.record.token == self.linked.record.token:
            # This writer's own file is gone, so it renames nothing any more.
            waits_writer = False
        if waits_writer and self._writer_is_live(seen.record):
            return Observation(seen, False)
        waiting: _Damaged | _Refused = seen
        try:
            repaired = self._repair(seen)
        except _SidecarRefused as refused:
            # The damage stays known, so the next look tries the repair again.
            waiting = _Refused(seen.latest, refused.name)
            repaired = False
        if not repaired:
            if not self.repair_wait_extended:
                self.repair_wait_extended = True
                self.episodes += 1
            return Observation(waiting, False)
        self.repaired = True
        self.since = None
        return self._pass()

    def _writer_is_live(self, record: GenerationRecord) -> bool:
        """Whether the writer of *record* may still be publishing it.

        The writer is not live when
        :func:`~mosaic.core.pipeline.process_liveness.last_process_liveness` reads
        its run-log ``ended`` or ``dead``, and live when it reads ``alive``, the
        rule that every reader of a process follows. A writer whose run-log reads
        ``unknown``, holds no ``started`` or does not exist is judged by the age of
        its record: live while it is no older than two
        :data:`~mosaic.runlog.LIVENESS_INTERVAL_SECONDS`. The same attempt in
        another process is not live: an attempt resumed under its own execution id
        writes its run-log again, so the run-log cannot tell the resumed process
        from the one that died.
        """
        mine = self.writer
        execution_id = record.writer.execution_id
        if (
            mine.execution_id
            and execution_id == mine.execution_id
            and record.writer.process != mine.process
        ):
            return False
        now = self.wall_clock()
        verdict = (
            last_process_liveness(
                execution_id,
                read_run_records(run_log_dir(self.base_dir), execution_id),
                now=now,
            )
            if execution_id
            else None
        )
        if verdict is not None and verdict != "unknown":
            return verdict == "alive"
        written = parse_instant(record.at)
        limit = timedelta(seconds=2 * LIVENESS_INTERVAL_SECONDS)
        return written is not None and now - written <= limit

    def _repair(self, seen: _Damaged) -> bool:
        """Replay the records the damage needs, check them and write the result.

        Returns:
            ``False`` when the rows of a record are not readable on this host yet.

        Raises:
            IndexGenerationStale: The replay does not give the digest that the
                latest record holds, or a sidecar cannot be rebuilt to its
                recorded digest.
            _SidecarRefused: The open of a sidecar was refused. Nothing was written.
        """
        first = 0 if seen.matched is None else seen.matched.generation + 1
        numbers = (
            range(first, seen.latest + 1)
            if seen.kind == "regressed"
            else range(seen.latest, seen.latest + 1)
        )
        chain: list[tuple[GenerationRecord, list[IndexMutation]]] = []
        for number in numbers:
            record = self.read_record(number)
            if record is None:
                return False
            try:
                chain.append((record, self.mutations_of(record)))
            except _NotYetVisible:
                return False
        replayed = None if seen.kind == "sidecars" else self._replayed(seen, chain)
        try:
            rebuilt = self._rebuilt_sidecars(seen, chain)
        except _NotYetVisible:
            return False
        for name, body in rebuilt:
            _ = self._write_sidecar(name, body)
        if replayed is not None:
            self._publish_index(replayed)
        return True

    def _replayed(
        self,
        seen: _Damaged,
        chain: Sequence[tuple[GenerationRecord, list[IndexMutation]]],
    ) -> bytes:
        """The bytes of the index after each record of *chain* is applied in order.

        A record that holds a whole-file result is applied only over the bytes its
        generation names as its base.
        """
        frame = index_frame_from_bytes(seen.data)
        current = seen.data
        before = self.read_record(chain[0][0].generation - 1) if chain else None
        pending = () if before is None else before.pending_finishes
        for record, mutations in chain:
            changed = [m for m in mutations if changes_rows(m)]
            if not changed:
                pending = record.pending_finishes
                continue
            if any(isinstance(m, Replace) for m in changed):
                if content_digest(current) != record.base:
                    msg = (
                        f"record {record.generation} of {self.index} holds a whole "
                        f"file computed over {record.base}, and the file here is "
                        f"{content_digest(current)}. Nothing was written."
                    )
                    raise IndexGenerationStale(msg)
            try:
                finished = apply_records_finishing(frame, changed, pending)
            except TypeError as error:
                raise IndexGenerationStale(
                    f"the index {self.index} cannot be replayed: {error}"
                ) from None
            frame = finished.frame
            pending = record.pending_finishes
            current = csv_text(frame).encode("utf-8")
        data = csv_text(frame).encode("utf-8")
        if content_digest(data) != seen.record.digest:
            msg = (
                f"replaying record {seen.record.generation} of {self.index} does "
                f"not reproduce the digest the record holds: it gives "
                f"{content_digest(data)}, the record {seen.record.digest}. "
                "Nothing was written."
            )
            raise IndexGenerationStale(msg)
        return data

    def _rebuilt_sidecars(
        self,
        seen: _Damaged,
        chain: Sequence[tuple[GenerationRecord, list[IndexMutation]]],
    ) -> list[tuple[str, bytes]]:
        """The sidecars to write, each merged over its current bytes and verified.

        Each sidecar is rebuilt from the records of *chain* that name it and
        checked against the digest of the newest of them. A sidecar whose folder
        this host does not see is skipped. The newest record of a sidecar may have
        taken the file up: the file is then left as it is when it matches, and
        rebuilt from the retained records before that record when the digest it
        holds is theirs.

        Raises:
            _NotYetVisible: A rows file that the rebuild reads is not readable yet.
            _SidecarRefused: The open of a sidecar was refused.
        """
        newest: dict[str, GenerationRecord] = {}
        for record, _ in chain:
            for name in record.sidecars:
                newest[name] = record
        if seen.kind == "sidecars":
            newest = {name: newest[name] for name in seen.sidecars}
        rebuilt: list[tuple[str, bytes]] = []
        for name in sorted(newest):
            path = self.base_dir / name
            if not self.folder_visible(path.parent):
                continue
            current = self.sidecar_bytes(name)
            if name in newest[name].adopted_sidecars:
                if (
                    current is not None
                    and content_digest(current) == newest[name].sidecars[name]
                ):
                    continue
                if current is not None:
                    raise self._unreproduced(
                        name,
                        f"the sidecar {name} differs from the digest that generation "
                        f"{newest[name].generation} of {self.index} took up",
                    )
                again = self._readopted(name, newest[name])
                if again is None:
                    raise self._unreproduced(
                        name,
                        f"the sidecar {name} is gone, and the retained records "
                        f"before generation {newest[name].generation} of "
                        f"{self.index} do not rebuild what it took up. Restore the "
                        f"file by putting a params.json at {name}, then accept it",
                    )
                rebuilt.append((name, again))
                continue
            rule, chosen = _chosen_for(name, chain, self.rules)
            if rule is None:
                raise self._unreproduced(
                    name,
                    f"the sidecar {name} of {self.index} cannot be rebuilt: no rule "
                    "of this writer and no record in the rows files of generation "
                    f"{newest[name].generation} names it",
                )
            merged = rule.merge(current, chosen)
            if content_digest(merged) != newest[name].sidecars[name]:
                raise self._unreproduced(
                    name,
                    f"merging the records over {name} does not give the digest "
                    f"that generation {newest[name].generation} of {self.index} "
                    "holds",
                )
            rebuilt.append((name, merged))
        return rebuilt

    def _unreproduced(self, name: str, detail: str) -> IndexGenerationStale:
        """The refusal of a writer whose repair cannot give *name* its recorded digest."""
        command = _remedy_command(self.relative, regressed=False)
        return IndexGenerationStale(
            f"{detail}. Nothing was written. A hand edit, or a writer of an older "
            f"release, leaves {name} so, and `{command}` records its current digest",
            command=command,
        )

    def _write_sidecar(self, name: str, body: bytes) -> bool:
        """Write the sidecar *name* through the view, replacing it in one step.

        A commit or a repair never creates the folder, which a cleanup may have
        removed: it returns ``False`` for a folder that is gone.
        """
        path = self.base_dir / name
        temporary = path.parent / (
            f"{ATOMIC_TEMP_PREFIX}{path.stem}-{secrets.token_hex(8)}{ATOMIC_TEMP_SUFFIX}"
        )
        try:
            _write_synced(temporary, body)
        except FileNotFoundError:
            _remove(temporary)
            return False
        except BaseException:
            _remove(temporary)
            raise
        try:
            self._move_into_place(temporary, path)
        except FileNotFoundError:
            return False
        return True

    def _publish_index(self, data: bytes) -> None:
        """Rename *data* over the index and sync its directory."""
        temporary = self.index.parent / (
            f"{ATOMIC_TEMP_PREFIX}{self.index.stem}-repair-{secrets.token_hex(8)}"
            f"{ATOMIC_TEMP_SUFFIX}"
        )
        try:
            _write_synced(temporary, data)
        except BaseException:
            _remove(temporary)
            raise
        self._move_into_place(temporary, self.index)
        self.view.fsync_directory(self.index.parent)

    def _record_zero(self, seen: _Observed) -> _Observed | Observation[_Look[V]]:
        """Create record 0 over the file as it is, or report that another did.

        Returns:
            The look with record 0 as its latest record, or a lost link.
        """
        token = secrets.token_hex(16)
        record = GenerationRecord(
            generation=0,
            index=self.relative,
            base=seen.digest,
            digest=seen.digest,
            size=len(seen.data),
            writer=self.writer,
            token=token,
            applied=(),
            sidecars={},
            pending_finishes=(),
            at=_now(),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        if not link_new(
            self.view,
            self.directory / "0.json",
            record.to_json(),
            mode=0o644,
            what=_RECORD,
            consequence=_RECORD_CONSEQUENCE,
        ):
            found = self.read_record(0)
            self.seen = max(self.seen, 0)
            if found is None or found.token != token:
                return Observation(_Lost(0), False)
        self.seen = max(self.seen, 0)
        return _Observed(0, record, seen.data, seen.digest, seen.at)

    def _link(self, source: Path, number: int) -> None:
        """Link *source* to ``<number>.json``, an exclusive create.

        Raises:
            FileExistsError: The number is taken.
            IndexFenceUnsupported: The mount refuses hard links.
        """
        _link_exclusive(
            self.view,
            source,
            self.directory / f"{number}.json",
            what=_RECORD,
            consequence=_RECORD_CONSEQUENCE,
        )

    def _write(
        self, seen: _Observed, built: GenerationBuild[V], *, foreign: bool = False
    ) -> Observation[_Look[V]]:
        """Steps 2 and 3, and steps 4 and 5 when the link is this writer's.

        The records of ``built.mutations`` reach their rows file before the record
        is made, so a record that names them can be replayed whenever it exists.
        """
        sidecars = dict(built.sidecars or {})
        taken = dict(built.taken or {})
        if built.frame is None and not sidecars and not taken:
            return Observation(_Committed(built.value), True)
        finishes = built.pending_finishes
        kept = seen.record.pending_finishes if seen.record is not None else ()
        if built.frame is None:
            data = seen.data
            finishes = kept if finishes is None else finishes
        else:
            frame = built.frame
            if finishes is None:
                finishes = kept
                if kept:
                    carried = decide_finishes(
                        index_frame_from_bytes(seen.data), frame, built.mutations, kept
                    )
                    frame, finishes = carried.frame, carried.pending
            data = csv_text(frame).encode("utf-8")
        applied = tuple(built.applied)
        if built.mutations:
            if self.record_rows is None:
                msg = (
                    "a build returned records and the commit has no rows file for them"
                )
                raise ValueError(msg)
            applied = (*applied, self.record_rows(built.mutations))
        token = secrets.token_hex(16)
        number = seen.latest + 1
        record = GenerationRecord(
            generation=number,
            index=self.relative,
            base=seen.digest,
            digest=content_digest(data),
            size=len(data),
            writer=self.writer,
            token=token,
            applied=applied,
            sidecars={
                **{name: content_digest(body) for name, body in sidecars.items()},
                **taken,
            },
            pending_finishes=tuple(finishes),
            at=_now(),
            foreign=foreign,
            left_out=tuple(built.left_out),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        linked = _Linked(
            number=number,
            record=record,
            index_temporary=None
            if built.frame is None
            else self.index.parent
            / f"{ATOMIC_TEMP_PREFIX}{self.index.stem}-{token}{ATOMIC_TEMP_SUFFIX}",
            record_temporary=self.directory
            / f"{ATOMIC_TEMP_PREFIX}{number}-{token}{ATOMIC_TEMP_SUFFIX}",
            sidecars=sidecars,
            value=built.value,
        )
        try:
            if linked.index_temporary is not None:
                _write_synced(linked.index_temporary, data)
            _write_synced(linked.record_temporary, record.to_json())
            if self.clock() - seen.at > RENEWAL_SECONDS:
                again = self.observe(check_sidecars=False, clock=self.clock)
                if (
                    not isinstance(again, _Observed)
                    or again.latest != seen.latest
                    or again.digest != seen.digest
                ):
                    self._drop(linked)
                    return Observation(_Lost(self.seen), False)
            try:
                self._link(linked.record_temporary, number)
            except FileExistsError:
                self.seen = max(self.seen, number)
                self.linked = linked
                return self._read_winner(linked)
            self.seen = max(self.seen, number)
            _ = self._publish(linked)
            return Observation(_Committed(linked.value), True)
        except BaseException:
            self._drop(linked)
            raise

    def _read_winner(self, linked: _Linked[V]) -> Observation[_Look[V]]:
        """Read the record at the number this writer's link found taken."""
        try:
            found = self.read_record(linked.number)
            if found is None:
                return Observation(_Pending(linked.number), False)
            self.seen = max(self.seen, linked.number)
            if found.token != linked.record.token:
                self._drop(linked)
                return Observation(_Lost(linked.number), False)
            if not self._publish(linked, read_back=True):
                return self._pass()
            return Observation(_Committed(linked.value), True)
        except BaseException:
            self._drop(linked)
            raise

    def _publish(self, linked: _Linked[V], *, read_back: bool = False) -> bool:
        """Steps 4 and 5: the sidecars, the rename over the index, the directory.

        A writer that waited outside the lock for its record to read (*read_back*) can
        find its temporary file gone, because another writer published it over a lost
        index (:meth:`_restore_kept`), or find later generations. *linked* is then
        marked ``taken``, and :meth:`_pass` decides when this host shows the
        generation or a later one.

        Returns:
            Whether the generation is published and finished.
        """
        # A writer that read its record back may have waited outside the lock while
        # later generations were committed. They were built over this one, or accepted
        # the file in its place, and a rename now would put it back over them.
        latest = self.latest_record() if read_back else linked.number
        for name, body in sorted(linked.sidecars.items()):
            if latest > linked.number and self._named_after(
                name, linked.number, latest
            ):
                continue
            _ = self._write_sidecar(name, body)
        temporary = linked.index_temporary
        if temporary is not None and latest > linked.number:
            _remove(temporary)
            linked.index_temporary = None
            linked.taken = True
            return False
        if temporary is not None:
            # The move owns the file from here, and ``_drop`` must not remove one
            # that it keeps.
            linked.index_temporary = None
            try:
                self._move_into_place(temporary, self.index)
            except FileNotFoundError:
                if not read_back:
                    raise
                linked.taken = True
                return False
            self.view.fsync_directory(self.index.parent)
        self._finish(linked)
        return True

    def _finish(self, linked: _Linked[V]) -> None:
        """Drop the files of a published generation, and apply retention."""
        _remove(linked.record_temporary)
        self.linked = None
        try:
            self._retain()
        except OSError as error:
            _LOGGER.warning("retention of %s did not finish: %s", self.directory, error)

    def _named_after(self, name: str, number: int, latest: int) -> bool:
        """Whether a record numbered above *number* names the sidecar *name*."""
        record = self.shown_sidecar(name, latest).record
        return record is not None and record.generation > number

    def _retain(self) -> None:
        """Delete the records older than 14 days but the latest two, and their rows.

        An expired record goes when every rows file it names is deleted, or was
        already gone. A rows file that stays, whether a retained record names it or
        it is kept for another reason, keeps the records that name it, so a rows file
        that no record names holds rows that are not in the index. When a record stays
        below one that goes, the newest expired record stays too: a number missing
        below an expired record is one that retention deleted, and
        :meth:`GenerationLedger.history` reads it so.

        A rows file goes when its process ended, it reads without a gap, and every
        one of its records is covered by an expired record of the index that record
        changes. A record that names a file with an empty range covers all of the
        file's records for its index (:func:`_decided`). A rows file without a
        trailer is never deleted, because retention cannot tell an ended writer from
        one still appending. The exception is a file under ``.mosaic/rows/direct/``:
        it goes once its process ended, by its trailer or by
        :func:`~mosaic.core.pipeline.process_liveness.attempt_liveness` of the host,
        boot and pid in its header, and no retained record of an index it names
        lists it. A record of it that no generation names is a superseded
        copy, and a gap or a torn tail does not keep it.
        """
        try:
            names = self.view.list_directory(self.directory)
        except FileNotFoundError:
            return
        numbers = sorted(
            number for name in names if (number := record_number(name)) is not None
        )
        cutoff = retention_cutoff(self.wall_clock())
        expired: list[GenerationRecord] = []
        for number in numbers[:-2]:
            record = self.read_record(number)
            written = None if record is None else parse_instant(record.at)
            if record is None or written is None or written >= cutoff:
                break
            expired.append(record)
        if not expired:
            return
        histories: dict[str, _Lifetimes | None] = {}
        held: set[str] = set()
        for file in sorted({applied.file for r in expired for applied in r.applied}):
            if self._delete_rows_file(file, histories, cutoff) != "deleted":
                held.add(file)
        deletable: list[GenerationRecord] = []
        kept: list[GenerationRecord] = []
        for record in expired:
            names_held = any(applied.file in held for applied in record.applied)
            (kept if names_held else deletable).append(record)
        # The newest expired record stays above a kept one, so that a number
        # missing below it reads as deleted by retention and not as unseen.
        if kept and deletable and deletable[-1].generation > kept[-1].generation:
            _ = deletable.pop()
        for record in deletable:
            try:
                self.view.unlink(self.directory / f"{record.generation}.json")
            except FileNotFoundError:
                pass

    def _lifetimes(self, relative: str, cutoff: datetime) -> _Lifetimes | None:
        """The records of the index *relative* split into expired and retained.

        Returns:
            ``None`` when a record of the index does not read on this host.
        """
        directory = generation_directory(self.base_dir, self.base_dir / relative)
        self.view.refresh_directory(directory)
        try:
            names = self.view.list_directory(directory)
        except FileNotFoundError:
            return _Lifetimes((), ())
        records: list[GenerationRecord] = []
        for number in sorted(
            number for name in names if (number := record_number(name)) is not None
        ):
            if relative == self.relative:
                found = self.read_record(number)
            else:
                try:
                    found = parse_generation_record(
                        self.view.read_bytes(directory / f"{number}.json")
                    )
                except FileNotFoundError:
                    found = None
            if found is None:
                return None
            records.append(found)
        expired = 0
        for record in records[:-2]:
            written = parse_instant(record.at)
            if written is None or written >= cutoff:
                break
            expired += 1
        return _Lifetimes(tuple(records[:expired]), tuple(records[expired:]))

    def _delete_rows_file(
        self,
        file: str,
        histories: dict[str, _Lifetimes | None],
        cutoff: datetime,
    ) -> Literal["deleted", "kept", "wanted"]:
        """Delete the rows file *file* when no index still needs a record of it.

        Returns:
            ``"wanted"`` when a retained record of an index it names lists the file
            or a record of such an index does not read on this host, ``"kept"`` when
            the file stays for another reason, ``"deleted"`` when it is gone. A file
            without a trailer is ``"kept"``, unless it is a direct rows file whose
            process ended. The view reads a file whole, so the bytes are read, but a
            file that cannot be deleted is not parsed.
        """
        path = self.base_dir / file
        direct = path.parent == self.base_dir / ".mosaic" / "rows" / DIRECT_BATCH
        self.view.refresh_directory(path.parent)
        try:
            data = self.view.read_bytes(path)
        except FileNotFoundError:
            return "deleted"
        try:
            if not may_hold_trailer(data):
                if not direct:
                    return "kept"
                header = read_rows_header(data)
                if header is not None and not _direct_writer_ended(header):
                    return "kept"
            read = parse_rows_file(data)
        except RowsFileCorrupt:
            return "kept"
        if direct:
            if read.trailer is None and not _direct_writer_ended(read.header):
                return "kept"
        elif read.trailer is None or read.first_gap is not None or read.torn_tail:
            return "kept"
        lines = [(mutation_index(item.mutation), item.seq) for item in read.records]
        named = {relative for relative, _ in lines}
        if None in named and not direct:
            return "kept"
        covered: dict[str, list[tuple[int, int]]] = {}
        # This index first: its own records are already read, and a retained
        # record of this index that names the file settles it without reading
        # the record directory of another index.
        indexes = {relative for relative in named if relative is not None}
        for relative in [self.relative, *sorted(indexes - {self.relative})]:
            if relative not in histories:
                histories[relative] = self._lifetimes(relative, cutoff)
            history = histories[relative]
            if history is None:
                return "wanted"
            if any(
                applied.file == file for r in history.retained for applied in r.applied
            ):
                return "wanted"
            covered[relative] = [
                _decided(applied)
                for r in history.expired
                for applied in r.applied
                if applied.file == file
            ]
        if not direct and not all(
            relative is not None and _covers(covered[relative], seq)
            for relative, seq in lines
        ):
            return "kept"
        try:
            self.view.unlink(path)
        except FileNotFoundError:
            pass
        return "deleted"

    def stale(self, last: _Look[V]) -> IndexGenerationStale:
        """The error for a commit that ran out of its limit at the look *last*."""
        if isinstance(last, _Refused):
            return self.refused(last)
        return _stale(last, self.index, self.relative)


class _Reader(_Observer):
    """One verified read: the looks of :func:`wait_until` over an index."""

    def __init__(
        self,
        view: SharedView,
        base_dir: Path,
        index: Path,
        at_least: int | None,
        sidecars: Sequence[Path],
        clock: Callable[[], float],
    ) -> None:
        super().__init__(view, base_dir, index)
        self.at_least = at_least
        self.sidecars = tuple(
            path.relative_to(base_dir).as_posix() for path in sidecars
        )
        self.clock = clock
        self.digest: str | None = None

    def progress(self) -> int:
        return self.seen

    def look(self) -> Observation[_Reading]:
        seen = self.observe(check_sidecars=False, clock=self.clock)
        if isinstance(seen, _Refused):
            self.digest = None
            return Observation(seen, False)
        self.digest = seen.digest
        if isinstance(seen, _Behind):
            return Observation(seen, False)
        wanted = self.at_least
        if isinstance(seen, _Damaged):
            held = seen.matched
            if wanted is None or held is None or held.generation < wanted:
                return Observation(seen, False)
        else:
            need = 0 if wanted is None else wanted
            if seen.latest < need and not (seen.latest < 0 and need == 0):
                return Observation(_TooOld(seen.latest, need), False)
        for name in self.sidecars:
            behind = self._sidecar_behind(name, seen.latest)
            if behind is not None:
                return Observation(behind, False)
        generation = (
            seen.matched.generation
            if isinstance(seen, _Damaged) and seen.matched is not None
            else seen.latest
        )
        frame = index_frame_from_bytes(seen.data)
        return Observation(VerifiedFrame(frame, generation, seen.digest), True)

    def _sidecar_behind(self, name: str, latest: int) -> _SidecarBehind | None:
        """The check of a sidecar against the newest retained record that names it."""
        shown = self.shown_sidecar(name, latest)
        if shown.agrees or shown.record is None:
            return None
        return _SidecarBehind(name, shown.record.generation, refused=shown.refused)


def _now() -> str:
    return _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def commit_generation[V](
    view: SharedView,
    base_dir: Path,
    index: Path,
    build: Callable[[pd.DataFrame], GenerationBuild[V]],
    writer: GenerationWriter,
    *,
    rules: SidecarRules,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], datetime] = _utc_now,
    record_rows: RecordRows | None = None,
    on_foreign: Callable[[pd.DataFrame, tuple[PendingFinish, ...]], GenerationBuild[V]]
    | None = None,
    on_base: Callable[[int], None] | None = None,
    on_sidecars: Callable[[], V] | None = None,
    on_adopted: Callable[[tuple[str, ...]], None] | None = None,
) -> V:
    """Rewrite *index* as one generation and return what *build* returned.

    *build* is called with the base the latest record vouches for, under the
    index's lock, and again over the newer base after every lost link, so it is
    pure: it writes no file and has no other effect. It returns the new rows, or
    ``None`` to write nothing.

    A generation that another writer left incomplete is waited on, and repaired
    once this writer has seen it for the visibility limit and the record's writer
    is not live. The repair replays the record's ranges over its base, checks the
    digest and writes the sidecars that exist. A file that holds an older
    generation is replayed forward the same way. A repair never creates a
    sidecar's folder.

    A committing writer then deletes the records older than 14 days except the
    latest two, and the rows files whose every line an expired record of the index
    that line names covers. An expired record that names a rows file which a
    retained record of any index still names is kept until that file can be
    deleted.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        build: Maps the verified base to a :class:`GenerationBuild`.
        writer: The attempt and process the record names.
        rules: How the records of a rows file name and rebuild a sidecar, for a
            repair or a replay. A writer that names none passes
            :data:`NO_SIDECAR_RULES`, so a replay never skips a sidecar by
            default.
        clock: The boot clock, in seconds. An observation older than 600 s is made
            again before the link.
        sleep: The pause between looks, in seconds.
        wall_clock: The time that dates a record's age, for liveness and retention.
        record_rows: Writes the ``mutations`` of a :class:`GenerationBuild` to a
            rows file and names the range, after the last build and before the
            link. Required when a build returns mutations.
        on_foreign: Takes a file that matches no record as the base: it is called
            with the file's rows and the finishes the latest record keeps, in place
            of *build*, and its result is recorded
            as a generation that accepts the file. *build* still runs over a base
            that a record vouches for, so a file that turns out to match the
            records is not taken as foreign. Without it such a file stops the
            commit. A commit that has it also takes up each sidecar that differs
            from the newest record naming it and that a repair does not
            reproduce: the record gets the digest of the file as it is, and a file
            that is gone is rebuilt from the retained records.
        on_sidecars: Gives the value of a generation that takes up sidecars alone,
            over an index that matches its records, which *on_foreign* is then not
            called for. Without it such a commit writes nothing.
        on_adopted: Called, in an accepting commit, with the sidecars it takes up,
            each by its path from the dataset root, on every pass over the look.
        on_base: Called with the generation of the base, -1 for an untracked
            index, before every call of *build* or *on_foreign*. A caller that
            decides from the records what to apply reads them to that
            generation, so a rebuild after a lost link reads the newer ones.

    Returns:
        The ``value`` of the :class:`GenerationBuild` of the generation that won,
        or of the one that wrote nothing.

    Raises:
        IndexGenerationStale: The index matched no record, or a record did not
            read, or the link kept being lost, or the open of the index or of a
            sidecar was refused, within the visibility limit; or a repair or replay
            did not give the digest its record holds.
        IndexFenceUnsupported: The mount refuses hard links.
        ValueError: *index* is outside *base_dir*.
    """
    fence = _Fence(
        view,
        base_dir,
        index,
        build,
        writer,
        clock,
        rules,
        wall_clock,
        record_rows,
        on_foreign,
        on_base,
        on_sidecars,
        on_adopted,
        sleep=sleep,
    )
    return _settled(fence, view, clock, sleep)


def _settled[V](
    fence: _Fence[V],
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> V:
    """Run the looks of *fence* until one commits, and return its value.

    Raises:
        IndexGenerationStale: No look committed within the visibility limit.
    """
    try:
        with directory_changes_allowed(fence.base_dir):
            observed = wait_until(
                fence.look,
                what=f"a generation of {fence.index}",
                progress=fence.progress,
                directories=(fence.directory, fence.index.parent),
                view=view,
                clock=clock,
                sleep=sleep,
            )
    finally:
        fence.discard()
    last = observed.value
    if isinstance(last, _Committed):
        return last.value
    raise fence.stale(last)


def repair_generation(
    view: SharedView,
    base_dir: Path,
    index: Path,
    writer: GenerationWriter,
    *,
    rules: SidecarRules,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> bool:
    """Repair *index* under the fence, and create no generation of its own.

    The repair of :func:`commit_generation` with a build that changes nothing: a
    file that is incomplete, regressed or beside sidecars that lag the latest record
    is repaired once this writer has seen the same state for the visibility limit
    and the latest record's writer is not live, a regressed file included. A file
    that matches the latest record is left as it is at once.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        writer: The process that repairs.
        rules: How the records of a rows file name and rebuild a sidecar.
        clock: The boot clock, in seconds.
        sleep: The pause between looks, in seconds.
        wall_clock: The time that dates a record's age, for liveness.

    Returns:
        Whether this call published a repair.

    Raises:
        IndexGenerationStale: The file matched no record, a record did not read, the
            state stayed within the limit or its writer stayed live, the open of the
            index or of a sidecar was refused until the limit, or the replay did not
            give the digest its record holds. Its ``regressed`` is set when the file
            still held an older generation.
        IndexFenceUnsupported: The mount refuses hard links.
        ValueError: *index* is outside *base_dir*.
    """

    def unchanged(_base: pd.DataFrame) -> GenerationBuild[None]:
        return GenerationBuild(None, None)

    fence = _Fence(
        view,
        base_dir,
        index,
        unchanged,
        writer,
        clock,
        rules,
        wall_clock,
        None,
        None,
        None,
        None,
        None,
        regression_waits_writer=True,
        sleep=sleep,
    )
    _ = _settled(fence, view, clock, sleep)
    return fence.repaired


def _direct_writer_ended(header: RowsHeader | None) -> bool:
    """Whether the process that wrote a direct rows file is gone, by its header.

    The rule is :func:`~mosaic.core.pipeline.process_liveness.attempt_liveness` over
    the host, boot and pid the file recorded. A process of another host cannot be
    judged and reads as not ended.
    """
    if header is None:
        return False
    return (
        attempt_liveness(
            status="",
            host=header.host,
            pid=header.pid,
            started_at="",
            heartbeat_at="",
            boot_id=header.boot_id,
        )
        == "dead"
    )


def named_rows_files(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    wall_clock: Callable[[], datetime] = _utc_now,
) -> frozenset[str] | None:
    """The rows files that the retained records of *index* apply, as the commit reads them.

    The files are named from the dataset root, as :class:`AppliedRange` names them.
    Writes nothing and takes no lock.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index.
        wall_clock: The time that dates a record's age, as retention reads it.

    Returns:
        The files, empty for an index with no record. ``None`` when a record that
        the directory lists does not read on this host, or a number is missing
        below a record younger than 14 days, so the answer is not known.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    directory = generation_directory(base_dir, index)
    view.refresh_directory(directory)
    try:
        names = view.list_directory(directory)
    except FileNotFoundError:
        return frozenset()
    numbers = [number for name in names if (number := record_number(name)) is not None]
    if not numbers:
        return frozenset()
    ledger = GenerationLedger(view, base_dir, index, wall_clock=wall_clock)
    history = ledger.history(max(numbers))
    return frozenset(history.applied) if history.complete else None


def index_is_foreign(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Whether *index* holds bytes that no generation record vouches for.

    The first look that opens the file decides: the file matches no record, the
    latest record reads, and the file is not the base or an older result that a
    repair puts right. A file that is absent or empty counts when the record's
    digest is not the empty one. An index whose open is refused is looked at again
    within the visibility limit. Writes nothing.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        clock: The boot clock, in seconds.
        sleep: The pause between looks, in seconds.

    Raises:
        IndexGenerationStale: The open was refused until the visibility limit.
        ValueError: *index* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)

    def look() -> Observation[_Observed | _Behind | _Damaged | _Refused]:
        seen = observer.observe(check_sidecars=False, clock=clock)
        return Observation(seen, not isinstance(seen, _Refused))

    seen = wait_until(
        look,
        what=f"an open of {index}",
        progress=None,
        directories=(observer.directory, index.parent),
        view=view,
        clock=clock,
        sleep=sleep,
    ).value
    if isinstance(seen, _Refused):
        raise _stale(seen, index, observer.relative)
    return isinstance(seen, _Behind) and seen.readable and seen.latest >= 0


def sidecars_differ(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, ...]:
    """The sidecars of *index* that differ from the newest record that names them.

    The first look that opens each sidecar decides, over the retained records. A
    sidecar whose open is refused is looked at again within the visibility limit. A
    sidecar that a repair would put right is included, which ``accept_current`` leaves
    to the repair. Writes nothing.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        clock: The boot clock, in seconds.
        sleep: The pause between looks, in seconds.

    Raises:
        IndexGenerationStale: The open of a sidecar was refused until the visibility
            limit.
        ValueError: *index* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)

    def look() -> Observation[tuple[str, ...] | _Refused]:
        seen = observer.observe(check_sidecars=False, clock=clock)
        try:
            return Observation(tuple(observer.sidecar_differences(seen.latest)), True)
        except _SidecarRefused as refused:
            return Observation(_Refused(seen.latest, refused.name), False)

    found = wait_until(
        look,
        what=f"the sidecars of {index} to open",
        progress=None,
        directories=(observer.directory, index.parent),
        view=view,
        clock=clock,
        sleep=sleep,
    ).value
    if isinstance(found, _Refused):
        raise observer.refused(found)
    return found


def retained_generations(
    view: SharedView, base_dir: Path, index: Path
) -> list[list[IndexMutation]]:
    """The records of *index* that each retained generation applied, in order.

    Each retained record's ranges are read from their rows files, and the records
    that change this index are kept, in file order, one list for each generation. A
    decision that depends on what a generation applied together, such as a key
    collision, reads the lists and not the flat sequence.

    Raises:
        IndexGenerationStale: A record or a rows file it names does not read.
        ValueError: *index* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)
    view.refresh_directory(observer.directory)
    try:
        names = view.list_directory(observer.directory)
    except FileNotFoundError:
        return []
    found: list[list[IndexMutation]] = []
    for number in sorted(
        number for name in names if (number := record_number(name)) is not None
    ):
        record = observer.read_record(number)
        if record is None:
            msg = f"the record {number}.json of {index} does not read"
            raise IndexGenerationStale(msg)
        try:
            found.append(observer.mutations_of(record))
        except _NotYetVisible:
            msg = (
                f"a rows file that record {number} of {index} names is not "
                "readable. Nothing was written."
            )
            raise IndexGenerationStale(msg) from None
    return found


def verified_index_snapshot(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    at_least: int | None = None,
    sidecars: Sequence[Path] = (),
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> VerifiedFrame:
    """Read *index* once it matches a generation record, and write nothing.

    The read waits, with the backoff of :func:`commit_generation`, until the file
    holds the digest of a record numbered at least *at_least*, or of the latest
    record when *at_least* is ``None``. It never repairs, whoever the writer is.
    An index with no record is read as it is.

    Each of *sidecars* is checked against the newest retained record that names it
    and waited on the same way. A sidecar that no retained record names is read
    unchecked, and so is one whose folder this host does not see: its absence is
    for the caller's own read to report.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        at_least: The oldest generation that will do, or ``None`` for the latest.
        sidecars: The sidecars the caller will read, under *base_dir*.
        clock: The boot clock, in seconds.
        sleep: The pause between looks, in seconds.

    Returns:
        The rows of the index as text cells, with the generation of the record whose
        digest the file held and that digest.

    Raises:
        IndexGenerationStale: The index or a sidecar matched no acceptable record
            within the visibility limit.
        ValueError: *index* or a sidecar is outside *base_dir*.
    """
    reader = _Reader(view, base_dir, index, at_least, sidecars, clock)
    observed = wait_until(
        reader.look,
        what=f"a verified read of {index}",
        progress=reader.progress,
        directories=(reader.directory, index.parent),
        view=view,
        clock=clock,
        sleep=sleep,
    )
    last = observed.value
    if isinstance(last, VerifiedFrame):
        return last
    raise _stale(last, index, reader.relative, reader.digest)


@dataclass(frozen=True, slots=True)
class UnverifiedLook:
    """A look of :func:`verified_index_look` that found no acceptable record.

    Attributes:
        digest: The digest of the bytes the file held, or ``None`` when its open was
            refused.
        error: The refusal, for a wait that ends at this look past the visibility
            limit.
    """

    digest: str | None
    error: IndexGenerationStale


def verified_index_look(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    at_least: int | None = None,
    clock: Callable[[], float] = boot_seconds,
) -> Callable[[], Observation[VerifiedFrame | UnverifiedLook]]:
    """One look of :func:`verified_index_snapshot` at a time, for a caller's own wait.

    Each call looks once, with no wait and no refresh of a directory, and is done
    when the file holds the digest of a record numbered at least *at_least*, or of
    the latest record when *at_least* is ``None``. A caller that counts the wait
    itself refreshes :func:`generation_directory` and the index's directory before
    each look, and raises the look's ``error`` once its limit has passed. Writes
    nothing.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    reader = _Reader(view, base_dir, index, at_least, (), clock)

    def look() -> Observation[VerifiedFrame | UnverifiedLook]:
        seen = reader.look()
        last = seen.value
        if isinstance(last, VerifiedFrame):
            return Observation(last, True)
        digest = reader.digest
        return Observation(
            UnverifiedLook(digest, _stale(last, index, reader.relative, digest)),
            False,
        )

    return look


def verified_index_read(
    view: SharedView,
    base_dir: Path,
    index: Path,
    *,
    at_least: int | None = None,
    sidecars: Sequence[Path] = (),
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """The rows of *index* as :func:`verified_index_snapshot` reads them.

    Raises:
        IndexGenerationStale: The index or a sidecar matched no acceptable record
            within the visibility limit.
        ValueError: *index* or a sidecar is outside *base_dir*.
    """
    return verified_index_snapshot(
        view,
        base_dir,
        index,
        at_least=at_least,
        sidecars=sidecars,
        clock=clock,
        sleep=sleep,
    ).frame


def record_present(
    view: SharedView, base_dir: Path, index: Path, generation: int
) -> bool:
    """Whether the record *generation* of *index* exists, by a lookup of its path.

    A listing can lag behind a record, so this looks the record up by name.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    return _Observer(view, base_dir, index).exists(generation)


def listed_generation(view: SharedView, base_dir: Path, index: Path) -> int:
    """The newest generation of *index* that this host lists, -1 when it lists none.

    Nothing but the record names is read, never the index.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)
    view.refresh_directory(observer.directory)
    return observer.latest_record()


def shown_generation(
    view: SharedView,
    base_dir: Path,
    index: Path,
    digest: str,
    *,
    records: MutableMapping[int, GenerationRecord] | None = None,
) -> ShownGeneration:
    """The newest listed record whose digest is *digest*, and the newest one listed.

    One look, with no wait. A record that does not read yet is passed over.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        digest: The digest of the bytes the file holds.
        records: The records read so far, which this call adds to and takes the
            records below the oldest one listed out of. A record is written once, so
            a caller that looks again passes the same mapping.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)
    if records is not None:
        observer.keep_records_in(records)
    view.refresh_directory(observer.directory)
    latest = observer.latest_record()
    return ShownGeneration(latest, observer.newest_with_digest(latest, digest))


def shown_sidecar(
    view: SharedView,
    base_dir: Path,
    index: Path,
    sidecar: Path,
    *,
    records: MutableMapping[int, GenerationRecord] | None = None,
) -> ShownSidecar:
    """The newest listed record of *index* that names *sidecar*, and the file as it is.

    One look, with no wait. A sidecar that no listed record names comes back with no
    record, and so does one of an index that lists no record.

    Args:
        view: The file operations of this host's view of the mount.
        base_dir: The dataset root.
        index: The index file, under *base_dir*.
        sidecar: The sidecar, under *base_dir*.
        records: The records read so far, which this call adds to and takes the
            records below the oldest one listed out of. A record is written once, so
            a caller that looks again passes the same mapping.

    Raises:
        ValueError: *index* or *sidecar* is outside *base_dir*.
    """
    observer = _Observer(view, base_dir, index)
    if records is not None:
        observer.keep_records_in(records)
    view.refresh_directory(observer.directory)
    latest = observer.latest_record()
    relative = sidecar.relative_to(base_dir).as_posix()
    return observer.shown_sidecar(relative, latest)


def unmatched_index_error(
    base_dir: Path, index: Path, data: bytes | None, latest: int
) -> IndexGenerationStale:
    """The error for an index whose bytes *data* match no record, with *latest* the newest.

    It names ``mosaic runs commit --accept-current`` for the index. *data* is ``None``
    when the open of the index was refused, and the error then names no command.

    Raises:
        ValueError: *index* is outside *base_dir*.
    """
    relative = index.relative_to(base_dir).as_posix()
    if data is None:
        return _stale(_Refused(latest), index, relative)
    behind = _Behind(content_digest(data), latest, readable=True, data=data)
    return _stale(behind, index, relative)
