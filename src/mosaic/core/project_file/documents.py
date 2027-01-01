"""The documents that a project file records.

``PROJECT.json``, its first member, is a :class:`ProjectHeader`, and
``CONTENTS.json``, its last, is a :class:`ProjectContents`. A model refuses a key that
it does not declare. A reader that only shows a report passes ``extra="ignore"`` to
``model_validate_json``, and then reads a report with more keys than it knows.

A :class:`PlannedMember` is not recorded: it says what a member of the file is made of.
:class:`ExportRefusedError` and :class:`ImportRefusedError` say why no file or no
dataset was written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal

from pydantic import ConfigDict

from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.strict_model import StrictModel

__all__ = [
    "CONTENTS_DIGEST_HEADER",
    "CopiedIn",
    "LINK_TARGET",
    "DatasetIdentity",
    "ExportRefusal",
    "ExportRefusedError",
    "ImportRefusal",
    "ImportRefusedError",
    "IndexUnreadable",
    "KeptPath",
    "KeptReason",
    "LeftOut",
    "LeftOutReason",
    "LinkSummary",
    "MemberRecord",
    "ModelSummary",
    "PlannedMember",
    "CONTENTS_VERSION",
    "PROJECT_VERSION",
    "ProjectContents",
    "ProjectHeader",
    "Refused",
    "Report",
    "SPELLING_NOTE",
]

CONTENTS_DIGEST_HEADER: Final = "MOSAIC.sha256"
"""The PAX record of ``CONTENTS.json`` that holds the SHA-256 of its bytes."""

PROJECT_VERSION: Final = 1
"""The version of ``PROJECT.json`` that this mosaic writes and the newest it reads.

A reader refuses a newer one. Raise it for a change that an older reader would
misread. A key that an older reader can ignore needs no new version, and neither does
a new reason code: a reader takes one that it does not know as it is. A change to the
members themselves, such as their kinds, names, order or headers or how the digest is
stored, raises this version, because ``PROJECT.json`` is read first. ``version`` stays
an integer, and ``format`` never changes.
"""

CONTENTS_VERSION: Final = 1
"""The version of ``CONTENTS.json``, which covers only its own keys.

It is raised for the same kind of change as :data:`PROJECT_VERSION`, and its
``version`` stays an integer and its ``format`` never changes.
"""

LeftOutReason = Literal[
    "process_state",
    "dangling_link",
    "looping_link",
    "special_file",
    "missing",
    "unsafe_image_path",
    "training_data",
]
"""Why a path of the dataset is not in the file, as this mosaic writes it."""

SPELLING_NOTE: Final = "Label files spell one image"
"""How each note on an image that label files spell in two ways starts."""

KeptReason = Literal[
    "outside_provenance",
    "linked_source",
    "label_payload",
    "missing",
    "unparsed",
    "foreign_index",
]
"""Why a path in the file still names what it named in the original.

These are the codes that this mosaic writes.
``unparsed`` is a cell or a document that does not read, so no path of it could be
found. ``foreign_index`` is an index that another program wrote, which is copied as
it is.
"""


ExportRefusal = Literal[
    "links",
    "job_running",
    "dataset_locked",
    "uncommitted_rows",
    "raw_link",
    "outside_revision",
    "missing",
    "outside_files",
    "reserved_folder",
    "not_utf8",
    "unusable_name",
    "manifest_name",
    "out_inside_dataset",
    "out_exists",
    "no_folder",
    "no_space",
    "changed",
    "unreadable",
]
"""Why an export wrote no file."""

ImportRefusal = Literal[
    "not_a_project_file",
    "newer",
    "out_exists",
    "no_folder",
    "no_space",
    "unsafe_member",
    "unusable_name",
    "name_collision",
    "incomplete",
    "damaged",
    "root_outside",
]
"""Why an import wrote no dataset."""


class ExportRefusedError(ValueError):
    """An export that writes no file.

    Attributes:
        reason: Why, as a code.
        paths: The paths or member names that the message is about.
    """

    def __init__(
        self, reason: ExportRefusal, message: str, paths: Sequence[str] = ()
    ) -> None:
        super().__init__(message)
        self.reason: ExportRefusal = reason
        self.paths = tuple(paths)


class ImportRefusedError(ValueError):
    """An import that writes no dataset.

    Attributes:
        reason: Why, as a code.
        paths: The paths or member names that the message is about.
    """

    def __init__(
        self, reason: ImportRefusal, message: str, paths: Sequence[str] = ()
    ) -> None:
        super().__init__(message)
        self.reason: ImportRefusal = reason
        self.paths = tuple(paths)


class IndexUnreadable(ClassifiedError, ValueError):
    """An index of the dataset that does not parse, so that no export can be planned.

    No reason of :data:`ExportRefusal` fits it.

    Attributes:
        path: The index, relative to the dataset.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(self, path: str, detail: str) -> None:
        super().__init__(f"the index {path!r} does not read: {detail}")
        self.path = path


@dataclass(frozen=True)
class PlannedMember:
    """One ``dataset/`` member that an export writes.

    Attributes:
        name: The name in the file.
        size: The number of bytes that are written.
        source: The file that is copied, or that ``content`` was made from, or
            ``None`` for a file that an export adds.
        source_size: The size of ``source`` before it was read.
        source_mtime_ns: The modification time of ``source`` before it was read,
            which the member keeps.
        content: The bytes of a rewritten or new file, or ``None`` to copy
            ``source``.
    """

    name: str
    size: int
    source: Path | None
    source_size: int = 0
    source_mtime_ns: int = 0
    content: bytes | None = None


class _Document(StrictModel):
    """A part of a project file, which nothing changes once it is read."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)


class Refused(_Document):
    """One reason why a dataset cannot be exported, and every path it is about."""

    reason: ExportRefusal
    message: str
    paths: tuple[str, ...] = ()


class DatasetIdentity(_Document):
    """The dataset that the file holds."""

    name: str
    uuid: str


class ProjectHeader(_Document):
    """``PROJECT.json``: what an import checks before it unpacks.

    ``files`` and ``bytes`` count every member except ``PROJECT.json`` and
    ``CONTENTS.json``.
    """

    format: Literal["mosaic-project-file"] = "mosaic-project-file"
    version: int = PROJECT_VERSION
    dataset: DatasetIdentity
    mosaic_version: str
    manifest_version: int
    exported_at: str
    files: int
    bytes: int


class MemberRecord(_Document):
    """One member of the file, as ``CONTENTS.json`` lists it."""

    name: str
    size: int
    sha256: str
    mtime_ns: int


LINK_TARGET: Final = "link_target"
"""The ``kind`` of a :class:`CopiedIn` line for the target of a link in the dataset.

Such a line has no ``link``, because no other dataset is involved.
"""


class CopiedIn(_Document):
    """A file or folder from outside the dataset that the export copied in."""

    member: str
    source: str
    kind: str
    link: str = ""


class LeftOut(_Document):
    """A path that is not in the file, or a folder or a pattern that stands for several.

    ``count`` is the number of files that the line stands for. ``reason`` is a
    :data:`LeftOutReason`, or a code of a later mosaic in a file that it wrote.
    """

    path: str
    reason: str
    count: int = 1


class KeptPath(_Document):
    """A path that the export did not rewrite, and the file and field that hold it.

    ``reason`` is a :data:`KeptReason`, or a code of a later mosaic.
    """

    file: str
    field: str
    path: str
    reason: str


class LinkSummary(_Document):
    """What the file holds of one linked dataset."""

    id: str
    name: str
    uuid: str
    files: int
    bytes: int
    removed: bool


class ModelSummary(_Document):
    """A model of a linked dataset that the file holds."""

    kind: str
    run_id: str
    link: str
    trained_on: str


class Report(_Document):
    """What an export copied, left out and kept, for the person who imports."""

    copied_in: tuple[CopiedIn, ...] = ()
    left_out: tuple[LeftOut, ...] = ()
    kept_paths: tuple[KeptPath, ...] = ()
    links: tuple[LinkSummary, ...] = ()
    models: tuple[ModelSummary, ...] = ()
    notes: tuple[str, ...] = ()


class ProjectContents(_Document):
    """``CONTENTS.json``: every other member, and the report of the export."""

    format: Literal["mosaic-project-contents"] = "mosaic-project-contents"
    version: int = CONTENTS_VERSION
    members: tuple[MemberRecord, ...]
    report: Report
