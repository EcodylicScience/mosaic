"""The history of the run ids that reconcile renamed, and the reader of it.

``<base_dir>/.mosaic/reconcile/renames.json`` lists each finished rename of a run
or variant id, in the order the renames finished:

.. code-block:: json

    {
      "format": 1,
      "renames": [
        {
          "kind": "features",
          "storage": "speed-angvel__from__tracks",
          "old_run_id": "0.5-b0267fec27",
          "new_run_id": "0.5-f51f1a204f",
          "renamed_at": "2026-12-29T13:05:11.120000+00:00",
          "mosaic_version": "0.35.0"
        }
      ]
    }

``kind`` is ``features``, ``tracks`` or ``labels``, and ``storage`` is the feature
storage name, the label kind, or ``""`` for tracks. A feature run id does not hash
the feature's name, so two storages can hold one id. A dataset records its own
renames alone.

The file only grows. A writer adds a field without a new ``format``, so a reader
ignores a field it does not know and a write keeps it. A change that an older
reader would misread raises ``format``.

:func:`read_rename_history` reads the file, and :meth:`RenameHistory.current`
gives the id that a stored one has now.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.pipeline.visibility import OS_VIEW, SharedView
from mosaic.core.strict_model import located
from mosaic.version import installed_version

if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = ["RenameHistory", "RenameHistoryUnreadable", "read_rename_history"]

_FORMAT: Final = 1


class RenameHistoryUnreadable(ClassifiedError):
    """A rename history that exists and cannot be read as one.

    A file that the operating system refuses, one that does not parse, one of
    another format, and one with an entry that lacks a field.
    """

    error_kind: ClassVar[ErrorKind] = "unavailable"

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"The rename history {path} cannot be read: {reason}")
        self.path: Path = path
        self.reason: str = reason

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the file and why it cannot be read."""
        return {"path": str(self.path), "reason": self.reason}


class RenameEntry(BaseModel):
    """One finished rename of a run or variant id."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="ignore"
    )

    kind: str
    storage: str
    old_run_id: str
    new_run_id: str
    renamed_at: AwareDatetime
    mosaic_version: str


class _Document(BaseModel):
    """The fields of the history file that a reader needs."""

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="ignore")

    format: int
    renames: list[RenameEntry]


class _Stored(BaseModel):
    """The history file as it is stored, with the fields a reader ignores."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    format: int
    renames: list[object]


@dataclass(frozen=True, slots=True)
class RenameHistory:
    """The renames of one dataset.

    Attributes:
        entries: The renames, in the order they finished.
    """

    entries: tuple[RenameEntry, ...] = ()

    def current(
        self, kind: str, storage: str, run_id: str, *, since: datetime | None = None
    ) -> str:
        """Return the id that *run_id* has now.

        Each entry is followed in turn, so a chain of renames and a rename back
        are both followed.

        Args:
            kind: ``features``, ``tracks`` or ``labels``.
            storage: The feature storage name, the label kind, or ``""`` for
                tracks.
            run_id: The id as the caller stored it.
            since: When the caller stored the id. Earlier renames are skipped,
                because a run can be written again under an id that was renamed
                before. A time without a zone is read as UTC.

        Returns:
            The present id, or *run_id* when it was not renamed.
        """
        if since is not None and since.utcoffset() is None:
            since = since.replace(tzinfo=UTC)
        for entry in self.entries:
            if (
                entry.kind == kind
                and entry.storage == storage
                and entry.old_run_id == run_id
                and (since is None or entry.renamed_at >= since)
            ):
                run_id = entry.new_run_id
        return run_id


def rename_history_path(base_dir: Path) -> Path:
    """Return the history file of the dataset at *base_dir*."""
    return base_dir / ".mosaic" / "reconcile" / "renames.json"


def refresh_rename_history(base_dir: Path, *, view: SharedView = OS_VIEW) -> None:
    """Bring this host's view of the history's directories up to date.

    Args:
        base_dir: The dataset root.
        view: The file operations of this host's view of the mount.
    """
    reconcile = rename_history_path(base_dir).parent
    view.refresh_directory(reconcile.parent)
    view.refresh_directory(reconcile)


def _read(path: Path, view: SharedView) -> bytes | None:
    """The content of the history at *path*, or ``None`` when there is none."""
    try:
        return view.read_bytes(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RenameHistoryUnreadable(path, str(error)) from error


def _parse(path: Path, content: bytes) -> RenameHistory:
    """The history that *content*, read from *path*, holds."""
    try:
        document = _Document.model_validate_json(content)
    except ValidationError as error:
        raise RenameHistoryUnreadable(path, located(error)) from error
    if document.format != _FORMAT:
        reason = f"it has format {document.format}, and this reader knows {_FORMAT}"
        raise RenameHistoryUnreadable(path, reason)
    return RenameHistory(tuple(document.renames))


def read_rename_history(base_dir: Path) -> RenameHistory:
    """Return the rename history of the dataset at *base_dir*.

    Args:
        base_dir: The dataset root.

    Returns:
        The history, empty when the dataset has no history file.

    Raises:
        RenameHistoryUnreadable: The file exists and does not read as a history.
    """
    path = rename_history_path(base_dir)
    content = _read(path, OS_VIEW)
    return RenameHistory() if content is None else _parse(path, content)


def record_rename(
    base_dir: Path,
    *,
    kind: str,
    storage: str,
    old_run_id: str,
    new_run_id: str,
    view: SharedView = OS_VIEW,
) -> RenameHistory:
    """Add one finished rename to the history of the dataset at *base_dir*.

    The file is read again after a refresh of its directories and written whole,
    with every field it held. The caller holds the exclusive dataset lock.

    Args:
        base_dir: The dataset root.
        kind: ``features``, ``tracks`` or ``labels``.
        storage: The feature storage name, the label kind, or ``""`` for tracks.
        old_run_id: The id before the rename.
        new_run_id: The id after it.
        view: The file operations of this host's view of the mount.

    Returns:
        The history with the new entry.

    Raises:
        RenameHistoryUnreadable: The file exists and does not read as a history.
            It is left as it is.
    """
    path = rename_history_path(base_dir)
    refresh_rename_history(base_dir, view=view)
    content = _read(path, view)
    if content is None:
        history = RenameHistory()
        stored = _Stored(format=_FORMAT, renames=[])
    else:
        history = _parse(path, content)
        stored = _Stored.model_validate_json(content)
    entry = RenameEntry(
        kind=kind,
        storage=storage,
        old_run_id=old_run_id,
        new_run_id=new_run_id,
        renamed_at=datetime.now(UTC),
        mosaic_version=installed_version(),
    )
    written: dict[str, object] = entry.model_dump()
    written["renamed_at"] = entry.renamed_at.isoformat()
    stored.renames.append(written)
    text = stored.model_dump_json(indent=2)
    atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
    return RenameHistory((*history.entries, entry))
