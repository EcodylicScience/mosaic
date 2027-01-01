"""Unpacking a project file.

:func:`import_dataset` turns a project file into a dataset. :func:`unpack_archive` unpacks a file into a staging folder and checks it against its
``CONTENTS.json``. :func:`staged_import` owns the staging folder and renames what was
unpacked into place when its block ends without an error. Neither opens a member as
code.

Each header is looked at before ``tarfile`` parses it, because ``tarfile`` follows one
extended header into the next by recursion and reads sparse records without checking
them.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tarfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

import yaml
from pandas.errors import ParserError
from pydantic import BaseModel, JsonValue, ValidationError

from mosaic.archive_members import UnsafeMember, checked_member, windows_name_problem
from mosaic.byte_sizes import format_size
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import (
    MANAGED_BY_KEY,
    MANIFEST_VERSION,
    ManifestVersionError,
    migrate_to_current,
    parse_manifest,
    resolve_manifest_path,
    validate_root_inside,
    write_manifest,
)
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.definitions.store import DEFINITIONS_ROOT
from mosaic.core.pipeline.graph.status import request_summary
from mosaic.core.pipeline.graph.store import (
    RequestUnreadable,
    load_request,
    request_ids,
)
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.project_file.documents import (
    CONTENTS_DIGEST_HEADER,
    CONTENTS_VERSION,
    PROJECT_VERSION,
    ImportRefusedError,
    MemberRecord,
    ModelSummary,
    ProjectContents,
    ProjectHeader,
    Report,
)
from mosaic.core.project_file.write import (
    BLOCK_SIZE,
    report_stop,
    space_needed,
)
from mosaic.runlog import new_execution_id
from mosaic.user_paths import user_path

__all__ = [
    "ImportResult",
    "StagedImport",
    "Unpacked",
    "import_dataset",
    "requests_to_report",
    "roots_outside",
    "staged_import",
    "unpack_archive",
]

WINDOWS: Final = os.name == "nt"
"""Whether names are refused that Windows cannot hold."""

_HEADER_LIMIT: Final = 1 << 20

_MTIME: Final = re.compile(r"(-?)([0-9]{1,20})(?:\.([0-9]*))?")

_PAX_TYPES: Final = (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE)

_EXTENSION_TYPES: Final = (
    *_PAX_TYPES,
    tarfile.GNUTYPE_LONGNAME,
    tarfile.GNUTYPE_LONGLINK,
)
"""The types of a header that says more of the header after it."""

_SPARSE_RECORD: Final = re.compile(rb"(?:^|\n)[0-9]+ GNU\.sparse\.")

_NAME_ERRORS: Final = frozenset({errno.ENAMETOOLONG, errno.EILSEQ, errno.EINVAL})


@dataclass(frozen=True)
class Unpacked:
    """What a project file held.

    Attributes:
        project: ``PROJECT.json``.
        report: The report of the export.
        records: The names of the ``records/`` members, below ``records/``.
    """

    project: ProjectHeader
    report: Report
    records: tuple[str, ...]


@dataclass(frozen=True)
class StagedImport:
    """An unpacked and checked file before it is renamed into place.

    Attributes:
        dataset: The staging folder of the dataset.
        project: ``PROJECT.json``.
        report: The report of the export.
        records: The names of the ``records/`` members, below ``records/``.
    """

    dataset: Path
    project: ProjectHeader
    report: Report
    records: tuple[str, ...]


@dataclass(frozen=True)
class ImportResult:
    """The dataset that an import made.

    Attributes:
        manifest: The manifest of the dataset.
        project: ``PROJECT.json``.
        report: The report of the export.
        running_requests: The ids of the requests that still read as running.
        unreadable_requests: The ids of the requests whose file does not read, so
            that nothing is known of them.
        definitions: The files of the feature definitions, which are code to
            review before a run.
        models: The models, which are code to review before a run.
        records: The names of the ``records/`` members, below ``records/``.
        records_to: The folder of the records, or ``None`` when they stayed in the
            file.
    """

    manifest: Path
    project: ProjectHeader
    report: Report
    running_requests: tuple[str, ...]
    unreadable_requests: tuple[str, ...]
    definitions: tuple[str, ...]
    models: tuple[ModelSummary, ...]
    records: tuple[str, ...]
    records_to: Path | None


class _Versioned(BaseModel):
    """What every version of a document of the file has."""

    version: int


class _Preamble(_Versioned):
    """The keys of ``PROJECT.json`` that every version of the file has.

    The other keys are taken as they are, so that a newer version is found before
    anything that it changed is judged.
    """

    format: str
    manifest_version: JsonValue = 0
    mosaic_version: JsonValue = ""


def _cut_off(detail: str) -> ImportRefusedError:
    message = f"{detail}: the file is cut off"
    return ImportRefusedError("incomplete", message)


def _damaged(name: str) -> ImportRefusedError:
    message = f"{name!r} is not as it was written: the file is damaged"
    return ImportRefusedError("damaged", message, [name])


def _collision(name: str) -> ImportRefusedError:
    message = f"{name!r} is in the file twice, or is one name with another here"
    return ImportRefusedError("name_collision", message, [name])


def _newer(file: Path, mosaic_version: object) -> ImportRefusedError:
    message = f"{file} was written by mosaic {mosaic_version}. Update mosaic"
    return ImportRefusedError("newer", message, [str(file)])


def _out_exists(target: Path) -> ImportRefusedError:
    message = f"{target} exists. Choose another name"
    return ImportRefusedError("out_exists", message, [str(target)])


def _header_at(handle: IO[bytes]) -> tarfile.TarInfo | None:
    """The header at the position of *handle*, or ``None`` for a block that is none."""
    block = handle.read(tarfile.BLOCKSIZE)
    try:
        return tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
    except tarfile.HeaderError:
        return None


def _headers_are_plain(handle: IO[bytes], offset: int, file_size: int) -> bool:
    """Whether the headers at *offset* are ones that ``tarfile`` may parse.

    An export writes one extended header and then the header of the member. A chain
    of extended headers, one that is larger than the file and a sparse member are
    not plain. The position of *handle* is kept. ``tarfile`` reports a block that does not
    parse as a header.
    """
    if offset >= file_size:
        return True
    position = handle.tell()
    try:
        _ = handle.seek(offset)
        header = _header_at(handle)
        if header is None:
            return True
        if header.type not in _EXTENSION_TYPES:
            return header.type != tarfile.GNUTYPE_SPARSE
        if not 0 <= header.size <= file_size:
            return False
        blocks = -(-header.size // tarfile.BLOCKSIZE)
        data = handle.read(blocks * tarfile.BLOCKSIZE)
        if header.type in _PAX_TYPES and _SPARSE_RECORD.search(data):
            return False
        member = _header_at(handle)
        return member is None or member.type not in (
            *_EXTENSION_TYPES,
            tarfile.GNUTYPE_SPARSE,
        )
    finally:
        _ = handle.seek(position)


def _check_headers(handle: IO[bytes], offset: int, file_size: int) -> None:
    """Refuse the headers at *offset* unless ``tarfile`` may parse them."""
    if not _headers_are_plain(handle, offset, file_size):
        message = (
            f"the header at byte {offset} is not one that an export writes: "
            "the file is damaged"
        )
        raise ImportRefusedError("damaged", message)


def _stream(tar: tarfile.TarFile, member: tarfile.TarInfo) -> IO[bytes]:
    stream = tar.extractfile(member)
    if stream is None:
        raise _damaged(member.name)
    return stream


def _record(name: str, size: int, digest: str, mtime_ns: int) -> MemberRecord:
    """What a member that was read is, to compare with what ``CONTENTS.json`` lists."""
    return MemberRecord(name=name, size=size, sha256=digest, mtime_ns=mtime_ns)


def _read_project(
    tar: tarfile.TarFile, file: Path
) -> tuple[ProjectHeader, MemberRecord]:
    """``PROJECT.json``, the first member of *tar*, and its record."""
    refused = ImportRefusedError(
        "not_a_project_file", f"{file} is not a mosaic project file", [str(file)]
    )
    try:
        member = tar.next()
        if (
            member is None
            or member.name != "PROJECT.json"
            or not member.isreg()
            or member.size > _HEADER_LIMIT
        ):
            raise refused
        data = _stream(tar, member).read(member.size)
        preamble = _Preamble.model_validate_json(data)
    except (tarfile.TarError, ValidationError) as error:
        raise refused from error
    if preamble.format != "mosaic-project-file":
        raise refused
    manifest_version = preamble.manifest_version
    if preamble.version > PROJECT_VERSION or (
        isinstance(manifest_version, int) and manifest_version > MANIFEST_VERSION
    ):
        raise _newer(file, preamble.mosaic_version)
    try:
        project = ProjectHeader.model_validate_json(data, extra="ignore")
    except ValidationError as error:
        raise _damaged("PROJECT.json") from error
    digest = hashlib.sha256(data).hexdigest()
    record = _record(member.name, len(data), digest, _mtime_ns(member))
    return project, record


def _mtime_ns(member: tarfile.TarInfo) -> int:
    """The modification time of *member*, read from its text without floats."""
    match = _MTIME.fullmatch(member.pax_headers.get("mtime", ""))
    if match is None:
        raise _damaged(member.name)
    sign, seconds, fraction = match.group(1), match.group(2), match.group(3) or ""
    value = int(seconds) * 10**9 + int(fraction[:9].ljust(9, "0"))
    return -value if sign else value


class _Unpacker:
    """Takes the members after ``PROJECT.json`` in their order."""

    def __init__(
        self,
        tar: tarfile.TarFile,
        handle: IO[bytes],
        file: Path,
        file_size: int,
        staging: Path,
        records_staging: Path | None,
        project: ProjectHeader,
        project_record: MemberRecord,
    ) -> None:
        self._tar: tarfile.TarFile = tar
        self._handle: IO[bytes] = handle
        self._file: Path = file
        self._mosaic_version: str = project.mosaic_version
        self._file_size: int = file_size
        self._staging: Path = staging
        self._records_staging: Path | None = records_staging
        self._declared: int = project.bytes
        self._unpacked: int = 0
        self.seen: dict[str, MemberRecord] = {project_record.name: project_record}
        self._folders: set[Path] = set()
        for folder in (
            staging / "dataset",
            None if records_staging is None else records_staging / "records",
        ):
            if folder is not None:
                folder.mkdir()
                self._folders.add(folder)

    def contents(self) -> ProjectContents:
        """Unpack every member and return ``CONTENTS.json``, which ends the file."""
        while (member := self._next()) is not None:
            if member.name != "CONTENTS.json":
                self._take(member)
                continue
            if not member.isreg():
                raise _damaged(member.name)
            data = self._whole(member)
            self._check_version(data)
            late = self._next()
            if late is not None:
                message = f"{late.name!r} comes after CONTENTS.json"
                raise ImportRefusedError("incomplete", message, [late.name])
            self._check_end(member)
            digest = member.pax_headers.get(CONTENTS_DIGEST_HEADER)
            if digest != hashlib.sha256(data).hexdigest():
                raise _damaged(member.name)
            try:
                return ProjectContents.model_validate_json(data, extra="ignore")
            except ValidationError as error:
                raise _damaged(member.name) from error
        msg = "there is no CONTENTS.json"
        raise _cut_off(msg)

    def _check_version(self, data: bytes) -> None:
        """Refuse a ``CONTENTS.json`` of a newer version, before it is judged."""
        try:
            version = _Versioned.model_validate_json(data).version
        except ValidationError:
            return
        if version > CONTENTS_VERSION:
            raise _newer(self._file, self._mosaic_version)

    def _next(self) -> tarfile.TarInfo | None:
        """The next member, once its headers were looked at."""
        _check_headers(self._handle, self._tar.offset, self._file_size)
        return self._tar.next()

    def _whole(self, member: tarfile.TarInfo) -> bytes:
        """All the data of *member*, which is read at once.

        The header gives the size. It is compared with the file's size before that
        many bytes are asked for.
        """
        if member.size > self._file_size:
            raise _damaged(member.name)
        if member.offset_data + member.size > self._file_size:
            msg = f"{member.name!r} ends before its data"
            raise _cut_off(msg)
        return _stream(self._tar, member).read(member.size)

    def _check_end(self, last: tarfile.TarInfo) -> None:
        """Refuse anything but zeros after the data of *last*, the last member.

        ``tarfile`` stops without an error at a block that is no header.
        """
        _ = self._handle.seek(last.offset_data + -(-last.size // 512) * 512)
        while block := self._handle.read(BLOCK_SIZE):
            if block.count(0) != len(block):
                message = "there is data after the end of the archive"
                raise ImportRefusedError("incomplete", message)

    def _take(self, member: tarfile.TarInfo) -> None:
        """Check one member, unpack it where it goes and record its digest."""
        name = member.name
        if name == "PROJECT.json":
            raise _collision(name)
        top = name.partition("/")[0]
        if "/" not in name or top not in ("dataset", "records"):
            message = (
                f"the unsafe member {name!r}: it is not under dataset/ or records/"
            )
            raise ImportRefusedError("unsafe_member", message, [name])
        destination = self._records_staging if top == "records" else self._staging
        try:
            self._check_member(member, destination or self._staging, top)
            self._unpacked += member.size
            if self._unpacked > self._declared:
                message = f"{name!r} is more than PROJECT.json declares"
                raise ImportRefusedError("incomplete", message, [name])
            source = _stream(self._tar, member)
            mtime_ns = _mtime_ns(member)
            if destination is None:
                digest = _copy(source, None)
            else:
                digest = self._unpack(member, source, destination, mtime_ns)
        except (FileExistsError, NotADirectoryError) as error:
            raise _collision(name) from error
        except OSError as error:
            if error.errno not in _NAME_ERRORS:
                raise
            message = f"{name!r} cannot be unpacked here: {error.strerror}"
            raise ImportRefusedError("unusable_name", message, [name]) from error
        self.seen[name] = _record(name, member.size, digest, mtime_ns)

    def _check_member(
        self, member: tarfile.TarInfo, destination: Path, top: str
    ) -> None:
        """Refuse a member that must not be unpacked below *destination*."""
        name = member.name
        try:
            _ = checked_member(member, destination, top=top, links=False)
        except UnsafeMember as error:
            raise ImportRefusedError("unsafe_member", str(error), [name]) from error
        problem = windows_name_problem(name) if WINDOWS else ""
        if problem:
            message = f"{name!r} cannot be unpacked here: {problem}"
            raise ImportRefusedError("unusable_name", message, [name])
        if name in self.seen:
            raise _collision(name)

    def _unpack(
        self,
        member: tarfile.TarInfo,
        source: IO[bytes],
        destination: Path,
        mtime_ns: int,
    ) -> str:
        """Create the file of *member* below *destination* and return its digest."""
        name = member.name
        *parents, last = name.split("/")
        folder = destination
        for part in parents:
            folder = folder / part
            # A folder that this import did not make under this name is another
            # member's file, or a folder whose name is one with this one here.
            if folder not in self._folders:
                folder.mkdir()
                self._folders.add(folder)
        target = folder / last
        with target.open("xb") as handle:
            digest = _copy(source, handle)
        try:
            os.utime(target, ns=(mtime_ns, mtime_ns))
        except (OverflowError, ValueError) as error:
            raise _damaged(name) from error
        return digest


def _copy(source: IO[bytes], target: IO[bytes] | None) -> str:
    """Copy *source* to *target* in blocks and return the SHA-256 of its bytes."""
    digest = hashlib.sha256()
    while block := source.read(BLOCK_SIZE):
        digest.update(block)
        if target is not None:
            _ = target.write(block)
    return digest.hexdigest()


def _check_contents(contents: ProjectContents, seen: dict[str, MemberRecord]) -> None:
    """Refuse when the members of the file are not those that *contents* lists."""
    listed = {member.name: member for member in contents.members}
    if len(listed) != len(contents.members):
        raise _damaged("CONTENTS.json")
    missing = [name for name in listed if name not in seen]
    extra = [name for name in seen if name not in listed]
    if missing or extra:
        message = (
            f"the file is not complete: {len(missing)} members are missing and "
            f"{len(extra)} are not listed, the first of them {[*missing, *extra][0]!r}"
        )
        raise ImportRefusedError("incomplete", message, [*missing, *extra])
    for name, found in seen.items():
        if listed[name] != found:
            raise _damaged(name)


def unpack_archive(
    file: Path, staging: Path, *, records_staging: Path | None = None
) -> Unpacked:
    """Unpack *file* into *staging* and check it against its ``CONTENTS.json``.

    The dataset goes to ``<staging>/dataset``. With *records_staging*, the records go
    to ``<records_staging>/records``, and without it they are read and checked only.

    Args:
        file: The project file.
        staging: An empty folder.
        records_staging: An empty folder for the records, or ``None``.

    Returns:
        What the file held.

    Raises:
        ImportRefusedError: The file is not a project file, is newer than this
            mosaic, does not fit, holds a member that must not be unpacked, has a
            manifest with a root outside the dataset, is cut off or is not what it
            lists. The staging folders are left to the caller.
    """
    handle = file.open("rb")
    try:
        # Opening parses the headers of the first member.
        file_size = os.fstat(handle.fileno()).st_size
        _check_headers(handle, 0, file_size)
        tar = tarfile.open(fileobj=handle, mode="r:")
    except BaseException as error:
        handle.close()
        if not isinstance(error, tarfile.TarError):
            raise
        message = f"{file} is not a mosaic project file"
        raise ImportRefusedError("not_a_project_file", message, [str(file)]) from error
    with handle, tar:
        project, project_record = _read_project(tar, file)
        needed = space_needed(project.files, project.bytes + project.files * 511)
        free = shutil.disk_usage(staging).free
        if free < needed:
            message = (
                f"The import needs {format_size(needed)} and {staging.parent} has "
                f"{format_size(free)} free"
            )
            raise ImportRefusedError("no_space", message, [str(staging.parent)])
        unpacker = _Unpacker(
            tar,
            handle,
            file,
            file_size,
            staging,
            records_staging,
            project,
            project_record,
        )
        try:
            contents = unpacker.contents()
        except tarfile.TarError as error:
            raise _cut_off(str(error)) from error
    _check_contents(contents, unpacker.seen)
    _check_manifest(staging / "dataset", file, project.mosaic_version)
    records = tuple(
        name.removeprefix("records/")
        for name in unpacker.seen
        if name.startswith("records/")
    )
    return Unpacked(project=project, report=contents.report, records=records)


def roots_outside(folder: Path, roots: Mapping[str, str]) -> list[str]:
    """Each root of *roots* that lies outside the dataset folder *folder*.

    A root is read as later commands read it: a relative one against *folder*,
    with ``~`` expanded and every link followed. A relative root that steps above
    *folder* is outside too, also where it comes back by the name of *folder*,
    which the imported folder does not have.

    Returns:
        ``key: value`` for each, in the order of the keys.
    """
    found: list[str] = []
    for key, value in sorted(roots.items()):
        if not value:
            continue
        try:
            spelled = Path(os.path.normpath(user_path(value)))
            if spelled.parts[:1] == ("..",):
                found.append(f"{key}: {value}")
                continue
            _ = validate_root_inside(folder, value, key)
        except (OSError, ValueError, RuntimeError):
            found.append(f"{key}: {value}")
    return found


def _check_manifest(folder: Path, file: Path, mosaic_version: str) -> None:
    """Refuse the manifest of the unpacked *folder* when no command may use it.

    A manifest that does not read passes, and :func:`import_dataset` refuses it.
    """
    try:
        path = resolve_manifest_path(folder)
        manifest = migrate_to_current(parse_manifest(path), source=str(path))
    except ManifestVersionError as error:
        raise _newer(file, mosaic_version) from error
    except (OSError, ValueError, yaml.YAMLError):
        return
    outside = roots_outside(folder, manifest.roots)
    if outside:
        message = (
            f"the manifest of {file} has roots outside the dataset folder, which "
            "later commands would write to: " + ", ".join(outside)
        )
        raise ImportRefusedError("root_outside", message, outside)


def _rename_folder(source: Path, target: Path) -> None:
    """Rename the folder *source* to *target*, where nothing may be.

    Windows refuses a rename onto anything. Elsewhere a rename replaces an empty
    folder, so an empty folder of this import takes the name first.
    """
    if os.name == "nt":
        if os.path.lexists(target):
            raise _out_exists(target)
        os.rename(source, target)
        return
    try:
        target.mkdir()
    except FileExistsError as error:
        raise _out_exists(target) from error
    try:
        os.replace(source, target)
    except BaseException:
        with suppress(OSError):
            target.rmdir()
        raise


@contextmanager
def staged_import(
    file: Path, out: Path, *, records_to: Path | None = None
) -> Generator[StagedImport]:
    """Unpack *file* beside *out* and rename it into place after the block.

    The block gets the unpacked and checked dataset and may change it. When it ends
    without an error, the records are renamed to *records_to* and then the dataset
    to *out*. An error or an interrupt removes what this call made. Once the dataset
    is at *out*, it and the records stay.

    Args:
        file: The project file.
        out: The folder of the imported dataset. It must not exist.
        records_to: A new folder that the records of another program are unpacked
            into, or ``None`` to leave them in the file, as ``mosaic import`` does.
            The result lists their names either way.

    Yields:
        The unpacked dataset.

    Raises:
        ImportRefusedError: A target exists, or as :func:`unpack_archive` refuses.
        ValueError: *out* and *records_to* lie inside one another.
    """
    if records_to is not None:
        first, second = out.resolve(), records_to.resolve()
        if first.is_relative_to(second) or second.is_relative_to(first):
            msg = f"records_to {records_to} and the dataset {out} share a folder"
            raise ValueError(msg)
    for target in (out, records_to):
        if target is None:
            continue
        if os.path.lexists(target):
            raise _out_exists(target)
        if not target.parent.is_dir():
            message = f"{target.parent} is not a folder. Create it first"
            raise ImportRefusedError("no_folder", message, [str(target.parent)])

    execution_id = new_execution_id()
    staging = out.with_name(f".{out.name}.{execution_id}.tmp")
    records_staging = (
        None
        if records_to is None
        else records_to.with_name(f".{records_to.name}.{execution_id}.tmp")
    )
    # Every folder in this list was made here, and only these are ever removed.
    made: list[Path] = []
    unpacked = None
    try:
        for folder in (staging, records_staging):
            if folder is not None:
                folder.mkdir()
                made.append(folder)
        unpacked = unpack_archive(file, staging, records_staging=records_staging)
        yield StagedImport(
            dataset=staging / "dataset",
            project=unpacked.project,
            report=unpacked.report,
            records=unpacked.records,
        )
        if records_staging is not None and records_to is not None:
            _rename_folder(records_staging / "records", records_to)
            made.append(records_to)
        _rename_folder(staging / "dataset", out)
    except BaseException as error:
        report_stop(error)
        if os.path.lexists(staging / "dataset"):
            # An interrupt can arrive after the records are renamed and before
            # they are listed in made. Their staging folder is then gone.
            if (
                unpacked is not None
                and records_staging is not None
                and records_to is not None
                and records_to not in made
                and not os.path.lexists(records_staging / "records")
            ):
                made.append(records_to)
        # The dataset is in place once its staging folder is gone, and then the
        # records belong to it.
        elif records_to in made:
            made.remove(records_to)
        for folder in made:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    for folder in (staging, records_staging):
        if folder is not None:
            with suppress(OSError):
                folder.rmdir()


def _adopt_manifest(folder: Path) -> Path:
    """Remove ``managed_by`` from the manifest of *folder* and return its path."""
    try:
        path = resolve_manifest_path(folder)
        manifest = migrate_to_current(parse_manifest(path), source=str(path))
    except (OSError, ValueError, yaml.YAMLError) as error:
        message = f"the dataset in the file has no manifest that reads: {error}"
        raise ImportRefusedError("damaged", message) from error
    preserved = {
        key: value for key, value in manifest.preserved.items() if key != MANAGED_BY_KEY
    }
    write_manifest(path, manifest.model_copy(update={"preserved": preserved}))
    return path


def requests_to_report(base_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The requests of *base_dir* to know of, newest first.

    Returns:
        The ids of those that read as running, and the ids of those whose file does
        not read.
    """
    running: list[str] = []
    unreadable: list[str] = []
    for request_id in request_ids(base_dir):
        try:
            request = load_request(base_dir, request_id)
        except RequestUnreadable:
            unreadable.append(request_id)
            continue
        if request_summary(base_dir, request).verdict == "running":
            running.append(request_id)
    return tuple(running), tuple(unreadable)


def _definitions(ds: Dataset) -> tuple[str, ...]:
    """The Python files of the feature definitions of *ds*."""
    if not ds.has_root(DEFINITIONS_ROOT):
        return ()
    folder = ds.get_root(DEFINITIONS_ROOT)
    return tuple(
        sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.py"))
    )


def _models(ds: Dataset) -> tuple[ModelSummary, ...]:
    """The models of *ds*, by their index rows."""
    found: list[ModelSummary] = []
    for index in iter_dataset_indexes(ds):
        if index.root_key != "models" or not index.path.is_file():
            continue
        try:
            frame = read_index_frame(index.path)
        except (ParserError, UnicodeDecodeError) as error:
            member = index.path.relative_to(ds.base_dir, walk_up=True).as_posix()
            raise _damaged(f"dataset/{member}") from error
        for row in index_records(frame):
            trained_on = row.get("data_path", "") or row.get("data_yaml", "")
            summary = ModelSummary(
                kind=index.path.parent.name,
                run_id=row.get("run_id", ""),
                link="",
                trained_on=trained_on,
            )
            found.append(summary)
    return tuple(found)


def import_dataset(
    file: Path, out: Path, *, records_to: Path | None = None
) -> ImportResult:
    """Unpack the project file *file* into the new dataset folder *out*.

    The dataset keeps its ``uuid`` and loses ``managed_by``. Nothing of the file is
    run, and no model is loaded.

    Args:
        file: The project file.
        out: The folder of the dataset. It must not exist, and its parent must.
        records_to: The folder of the records, which must not exist, or ``None`` to
            leave them in the file.

    Returns:
        The imported dataset and what to know of it.

    Raises:
        ImportRefusedError: A target exists or has no parent folder, the file is
            not a project file, is newer than this mosaic, does not fit, has a
            root outside the dataset or is damaged. No folder is left.
    """
    with staged_import(file, out, records_to=records_to) as staged:
        manifest = _adopt_manifest(staged.dataset)
        # All is read before the rename: an error here leaves no dataset.
        ds = open_dataset(manifest, ensure_roots=False)
        running, unreadable = requests_to_report(ds.base_dir)
        definitions = _definitions(ds)
        models = _models(ds)
    return ImportResult(
        manifest=out / manifest.name,
        project=staged.project,
        report=staged.report,
        running_requests=running,
        unreadable_requests=unreadable,
        definitions=definitions,
        models=models,
        records=staged.records,
        records_to=records_to,
    )
