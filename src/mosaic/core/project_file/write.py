"""Writing a project file.

:func:`export_dataset` locks a dataset, plans its export and writes the file.
:func:`write_archive` writes ``PROJECT.json``, the ``dataset/`` members, the
``records/`` members and ``CONTENTS.json`` into one uncompressed PAX tar. It writes a
temporary file beside the target and publishes it only when every source is still as
it was planned, so the target is either absent or whole. On a file system without
hard links, a process killed while the file takes its name can leave an empty file
there, and the next export to that name is refused.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import sys
import tarfile
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Final

from mosaic.archive_members import plain_name_problem
from mosaic.byte_sizes import format_size
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import written_manifest_version
from mosaic.core.pipeline.commit import UncommittedRows, refuse_uncommitted_rows
from mosaic.core.pipeline.dataset_lock import exclusive_dataset_lock
from mosaic.core.project_file.documents import (
    CONTENTS_DIGEST_HEADER,
    DatasetIdentity,
    ExportRefusedError,
    MemberRecord,
    PlannedMember,
    ProjectContents,
    ProjectHeader,
    Report,
)
from mosaic.core.project_file.plan import (
    ExportPlan,
    plan_members,
    uncommitted_rows_message,
)
from mosaic.runlog import new_execution_id
from mosaic.version import installed_version

__all__ = [
    "BLOCK_SIZE",
    "ExportResult",
    "export_dataset",
    "member_info",
    "space_needed",
    "write_archive",
]

BLOCK_SIZE: Final = 1 << 20
"""The most bytes of a file that are held at once."""

_TAR_BLOCK: Final = 512

_HEADER_ALLOWANCE: Final = 2048

_SPARE: Final = 1 << 20

_NANOSECONDS: Final = 10**9


def space_needed(files: int, size: int) -> int:
    """The free bytes that *files* members of *size* bytes in all need.

    Args:
        files: The number of members.
        size: Their bytes, each rounded up to a tar block of 512 bytes.

    Returns:
        *size*, 2 KiB for the headers of each member and 1 MiB to spare.
    """
    return size + files * _HEADER_ALLOWANCE + _SPARE


@dataclass(frozen=True)
class ExportResult:
    """What an export wrote.

    Attributes:
        file: The project file.
        files: The number of members but ``PROJECT.json`` and ``CONTENTS.json``.
        bytes: Their size in all.
        report: The report that the file records.
    """

    file: Path
    files: int
    bytes: int
    report: Report


def member_info(name: str, size: int, mtime_ns: int) -> tarfile.TarInfo:
    """The header of a member: a regular file of mode ``0644`` without an owner.

    Args:
        name: The name in the file.
        size: The number of bytes.
        mtime_ns: The modification time, which a PAX record keeps to the
            nanosecond.

    Returns:
        The header.
    """
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    sign = "-" if mtime_ns < 0 else ""
    seconds, fraction = divmod(abs(mtime_ns), _NANOSECONDS)
    info.pax_headers = {"mtime": f"{sign}{seconds}.{fraction:09d}"}
    return info


def open_source(path: Path) -> BinaryIO:
    """Open a file that is copied into a project file."""
    return path.open("rb")


class _Digesting:
    """A stream whose bytes are digested as they are read."""

    def __init__(self, source: BinaryIO) -> None:
        self._source: BinaryIO = source
        self.digest = hashlib.sha256()

    def read(self, size: int = -1, /) -> bytes:
        """Read *size* bytes, fewer only where the stream ends.

        A raw stream may return less than it was asked for, and ``tarfile`` takes
        a short read for the end of the data.
        """
        pieces = [self._source.read(size)]
        count = len(pieces[0])
        while pieces[-1] and count < size:
            pieces.append(self._source.read(size - count))
            count += len(pieces[-1])
        data = b"".join(pieces)
        self.digest.update(data)
        return data


def _add(
    tar: tarfile.TarFile, name: str, size: int, mtime_ns: int, source: BinaryIO
) -> MemberRecord:
    """Write *size* bytes of *source* as the member *name*."""
    reader = _Digesting(source)
    tar.addfile(member_info(name, size, mtime_ns), reader)
    digest = reader.digest.hexdigest()
    return MemberRecord(name=name, size=size, sha256=digest, mtime_ns=mtime_ns)


def _changed(path: object) -> ExportRefusedError:
    message = f"{path} changed during the export"
    return ExportRefusedError("changed", message, [str(path)])


def _unreadable(path: Path) -> ExportRefusedError:
    message = f"{path} cannot be read"
    return ExportRefusedError("unreadable", message, [str(path)])


def _out_exists(out: Path) -> ExportRefusedError:
    message = f"{out} exists. Choose another name"
    return ExportRefusedError("out_exists", message, [str(out)])


def check_target(
    out: Path, base_dir: Path | None = None, *, sizes: Sequence[int] | None = None
) -> None:
    """Refuse an *out* that no project file can be written to.

    Args:
        out: The file to write.
        base_dir: The folder of the dataset that is exported, or ``None`` when
            no dataset is at hand.
        sizes: The size of each member that the file gets, or ``None`` when they
            are not known.

    Raises:
        ExportRefusedError: *out* exists, its folder does not, it lies inside
            *base_dir*, or members of *sizes* do not fit its folder.
    """
    if os.path.lexists(out):
        raise _out_exists(out)
    if not out.parent.is_dir():
        message = f"{out.parent} is not a folder. Create it first"
        raise ExportRefusedError("no_folder", message, [str(out.parent)])
    if base_dir is not None and out.parent.resolve().is_relative_to(base_dir):
        message = f"{out} lies inside the dataset. Choose a folder outside it"
        raise ExportRefusedError("out_inside_dataset", message, [str(out)])
    if sizes is None:
        return
    rounded = sum(-(-size // _TAR_BLOCK) * _TAR_BLOCK for size in sizes)
    needed = space_needed(len(sizes), rounded)
    free = shutil.disk_usage(out.parent).free
    if free < needed:
        message = (
            f"The export needs {format_size(needed)} and {out.parent} has "
            f"{format_size(free)} free"
        )
        raise ExportRefusedError("no_space", message, [str(out.parent)])


def report_stop(error: BaseException) -> None:
    """Say on stderr that a stop is cleaned up after, before the removal starts.

    Removing a large partial copy takes a while. A closed terminal is ignored, so
    that it does not stop the removal.
    """
    if isinstance(error, SystemExit | KeyboardInterrupt):
        with suppress(OSError, ValueError):
            print("Stopping. Removing what was written so far", file=sys.stderr)


def _check_unchanged(
    member: PlannedMember, status: os.stat_result | None = None
) -> None:
    """Refuse when the source of *member* is not as it was planned.

    Args:
        member: The planned member. One without a source passes.
        status: The status of the open source, or ``None`` to ask by path.
    """
    source = member.source
    if source is None:
        return
    if status is None:
        try:
            status = os.stat(source)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise _changed(source) from error
        except PermissionError as error:
            raise _unreadable(source) from error
    planned = (member.source_size, member.source_mtime_ns)
    if (status.st_size, status.st_mtime_ns) != planned:
        raise _changed(source)


def _add_member(
    tar: tarfile.TarFile, member: PlannedMember, now_ns: int
) -> MemberRecord:
    """Write one ``dataset/`` member, checking its source."""
    mtime_ns = now_ns if member.source is None else member.source_mtime_ns
    _check_unchanged(member)
    if member.content is not None:
        content = io.BytesIO(member.content)
        return _add(tar, member.name, member.size, mtime_ns, content)
    if member.source is None:
        msg = f"the planned member {member.name} has no source and no content"
        raise ValueError(msg)
    try:
        opened = open_source(member.source)
    except PermissionError as error:
        raise _unreadable(member.source) from error
    with opened as handle:
        _check_unchanged(member, os.fstat(handle.fileno()))
        try:
            record = _add(tar, member.name, member.size, mtime_ns, handle)
        except OSError:
            # A source that shrank ends early. Any other failure is raised as it is.
            _check_unchanged(member, os.fstat(handle.fileno()))
            raise
        _check_unchanged(member, os.fstat(handle.fileno()))
    return record


def _add_record(
    tar: tarfile.TarFile, name: str, size: int, now_ns: int, stream: BinaryIO
) -> MemberRecord:
    """Write one ``records/`` member from the start of *stream*."""
    _ = stream.seek(0)
    try:
        record = _add(tar, name, size, now_ns, stream)
    except OSError as error:
        # tarfile raises an OSError without a number when a stream ends early.
        if error.errno is None:
            raise _changed(name) from error
        raise
    if stream.seek(0, os.SEEK_END) != size:
        raise _changed(name)
    return record


def _check_names(members: Iterable[str], records: Iterable[str]) -> None:
    """Refuse a name that an import would not unpack beside the ones before it."""
    names = [
        *((name, "dataset/") for name in members),
        *((f"records/{name}", "records/") for name in records),
    ]
    files: set[str] = set()
    folders: set[str] = set()
    for name, top in names:
        parts = name.split("/")
        parents = {"/".join(parts[:end]) for end in range(1, len(parts))}
        problem = plain_name_problem(name)
        if not problem and not name.startswith(top):
            problem = f"it is not under {top}"
        if not problem and (name in files or name in folders or parents & files):
            problem = "another member has this name, or one is a folder of the other"
        if problem:
            message = f"{name!r} cannot be a name in a project file: {problem}"
            raise ExportRefusedError("unusable_name", message, [name])
        files.add(name)
        folders |= parents


def _check_plan(members: Sequence[PlannedMember]) -> None:
    """Refuse a plan whose members do not agree with themselves."""
    for member in members:
        written = member.source_size if member.content is None else len(member.content)
        if member.size != written:
            msg = f"the planned member {member.name} is not consistent"
            raise ValueError(msg)


def _move_without_links(temporary: Path, out: Path) -> None:
    """Move *temporary* to *out* on a file system without hard links.

    An empty file takes the name first, which fails when anything is there. When
    the move fails, that file is removed while it is still at *out* and empty. A
    removal that fails leaves it, and the failure of the move is raised.
    """
    placeholder: os.stat_result | None = None
    try:
        descriptor = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            placeholder = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, out)
    except BaseException as error:
        if placeholder is None:
            if isinstance(error, FileExistsError):
                raise _out_exists(out) from error
        else:
            with suppress(OSError):
                found = os.lstat(out)
                if os.path.samestat(found, placeholder) and found.st_size == 0:
                    out.unlink()
        raise


def _publish(temporary: Path, out: Path) -> None:
    """Give the finished *temporary* file the name *out*, which must be free."""
    try:
        os.link(temporary, out)
    except FileExistsError as error:
        # NFS reports this for a link that succeeded and whose first reply was lost.
        if not os.path.samestat(temporary.stat(), os.lstat(out)):
            raise _out_exists(out) from error
    except OSError:
        _move_without_links(temporary, out)
        return
    temporary.unlink()


def write_archive(
    out: Path,
    project: ProjectHeader,
    members: Sequence[PlannedMember],
    records: Mapping[str, BinaryIO],
    report: Report,
) -> ProjectHeader:
    """Write the project file *out*.

    Args:
        out: The file to write. It must not exist.
        project: ``PROJECT.json``. ``files`` and ``bytes`` are set from the members
            and the records.
        members: The ``dataset/`` members, in the order they are written.
        records: The ``records/`` members by their name below ``records/``. Each
            stream is seekable and is written from its start.
        report: The report that ``CONTENTS.json`` holds.

    Returns:
        ``PROJECT.json`` as written.

    Raises:
        ExportRefusedError: *out* exists, a name cannot be a member name, there is
            too little space, or a source changed. No file is left.
        ValueError: A record's stream is not seekable. No file is written.
    """
    check_target(out)
    _check_names((member.name for member in members), records)
    _check_plan(members)
    for name, stream in records.items():
        # A member's header records its size, which is read by seeking.
        if not stream.seekable():
            msg = f"the record {name!r} is not seekable. Its size cannot be read"
            raise ValueError(msg)
    streams = [
        (f"records/{name}", stream.seek(0, os.SEEK_END), stream)
        for name, stream in records.items()
    ]
    sizes = [*(member.size for member in members), *(size for _, size, _ in streams)]
    header = project.model_copy(update={"files": len(sizes), "bytes": sum(sizes)})

    check_target(out, sizes=sizes)

    now_ns = time.time_ns()
    temporary = out.with_name(f".{out.name}.{new_execution_id()}.tmp")
    handle = temporary.open("xb")
    try:
        with handle:
            with tarfile.TarFile(
                fileobj=handle,
                mode="w",
                format=tarfile.PAX_FORMAT,
                copybufsize=BLOCK_SIZE,
            ) as tar:
                data = header.model_dump_json().encode()
                first = io.BytesIO(data)
                listed = [_add(tar, "PROJECT.json", len(data), now_ns, first)]
                listed.extend(_add_member(tar, member, now_ns) for member in members)
                listed.extend(
                    _add_record(tar, name, size, now_ns, stream)
                    for name, size, stream in streams
                )
                contents = ProjectContents(members=tuple(listed), report=report)
                data = contents.model_dump_json().encode()
                info = member_info("CONTENTS.json", len(data), now_ns)
                digest = hashlib.sha256(data).hexdigest()
                info.pax_headers = {
                    **info.pax_headers,
                    CONTENTS_DIGEST_HEADER: digest,
                }
                tar.addfile(info, io.BytesIO(data))
            handle.flush()
            os.fsync(handle.fileno())
        for member in members:
            _check_unchanged(member)
        _publish(temporary, out)
    except BaseException as error:
        report_stop(error)
        temporary.unlink(missing_ok=True)
        raise
    return header


def export_dataset(
    ds: Dataset,
    out: Path,
    *,
    leave_out_missing: bool = False,
    records: Mapping[str, BinaryIO] | None = None,
) -> ExportResult:
    """Write the dataset *ds* to the project file *out*.

    The manifest is read from disk under the lock, so a change that *ds* does not
    hold is exported.

    The dataset lock is held exclusively from the plan to the written file, so a job
    that starts meanwhile is refused. The dataset is not changed.

    Args:
        ds: The dataset.
        out: The file to write, in a folder that exists and outside the dataset.
        leave_out_missing: Go on when a file from outside the dataset is missing,
            as for :func:`~mosaic.core.project_file.plan.plan_export`.
        records: Files of another program, by their name below ``records/``, each
            a seekable binary stream.
            :func:`~mosaic.core.project_file.read.import_dataset` unpacks them
            with ``records_to``.

    Returns:
        What was written.

    Raises:
        ExportRefusedError: The dataset or *out* cannot be exported as it is, or a
            source changed. No file is left.
        DatasetLockHeld: A job holds the dataset lock.
        IndexUnreadable: An index of the dataset does not parse.
        UncommittedRows: Rows of an attempt are not committed.
        ValueError: A record's stream is not seekable. No file is written.
    """
    result, _ = export_with_plan(
        ds, out, leave_out_missing=leave_out_missing, records=records
    )
    return result


def export_with_plan(
    ds: Dataset,
    out: Path,
    *,
    leave_out_missing: bool = False,
    records: Mapping[str, BinaryIO] | None = None,
) -> tuple[ExportResult, ExportPlan]:
    """:func:`export_dataset`, with the plan that the file was written from."""
    check_target(out, ds.base_dir)
    state = ds.base_dir / ".mosaic"
    # The lock lies in this folder, so the plan names what is closed without it.
    if state.is_dir() and not os.access(state, os.R_OK | os.X_OK):
        closed = plan_members(ds, leave_out_missing=leave_out_missing)
        for first in closed.refusals:
            raise ExportRefusedError(first.reason, first.message, first.paths)
    with exclusive_dataset_lock(ds.base_dir, purpose="export"):
        try:
            refuse_uncommitted_rows(ds.base_dir, manifest=ds.manifest_path)
        except UncommittedRows as pending:
            # The advice of the exception itself is for a reconcile.
            pending.args = (uncommitted_rows_message(pending),)
            raise
        except PermissionError as error:
            # The plan names what does not read.
            denied = error
        else:
            denied = None
        plan = plan_members(ds, leave_out_missing=leave_out_missing)
        if plan.refusals:
            first = plan.refusals[0]
            raise ExportRefusedError(first.reason, first.message, first.paths)
        if denied is not None:
            raise denied
        header = ProjectHeader(
            dataset=DatasetIdentity(
                name=plan.manifest.name, uuid=plan.manifest.uuid or ""
            ),
            mosaic_version=installed_version(),
            manifest_version=written_manifest_version(plan.manifest),
            exported_at=datetime.now(UTC).isoformat(),
            files=plan.files,
            bytes=plan.bytes,
        )
        written = write_archive(out, header, plan.members, records or {}, plan.report)
    result = ExportResult(
        file=out, files=written.files, bytes=written.bytes, report=plan.report
    )
    return result, plan
