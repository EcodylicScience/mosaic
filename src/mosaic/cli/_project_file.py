"""What ``mosaic export`` and ``mosaic import`` share.

Both turn a signal that stops them into an exit that runs the library's cleanup,
report a refusal as one shape, and print the sections of a report in one way.
"""

from __future__ import annotations

import contextlib
import signal
import sys
import threading
from collections.abc import Generator, Mapping, Sequence
from types import FrameType
from typing import TYPE_CHECKING, Final, NoReturn

import typer

from mosaic.byte_sizes import format_size
from mosaic.cli._io import emit_json, log

if TYPE_CHECKING:
    from mosaic.core.pipeline.error_envelope import ErrorEnvelope
    from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
    from mosaic.core.project_file.documents import (
        ExportRefusal,
        ExportRefusedError,
        ImportRefusal,
        ImportRefusedError,
        KeptReason,
        LeftOutReason,
        Report,
    )

SHOWN_LINES: Final = 20
"""The most lines of one section that the text output prints."""

REFUSAL_KINDS: Final[Mapping[ExportRefusal | ImportRefusal, ErrorKind]] = {
    "links": "unavailable",
    "raw_link": "unavailable",
    "outside_revision": "unavailable",
    "missing": "not_found",
    "outside_files": "unavailable",
    "reserved_folder": "conflict",
    "job_running": "conflict",
    "dataset_locked": "conflict",
    "uncommitted_rows": "conflict",
    "changed": "conflict",
    "unreadable": "unavailable",
    "root_outside": "invalid",
    "out_exists": "conflict",
    "out_inside_dataset": "invalid",
    "not_utf8": "conflict",
    "unusable_name": "conflict",
    "manifest_name": "conflict",
    "no_folder": "not_found",
    "no_space": "unavailable",
    "not_a_project_file": "invalid",
    "newer": "unavailable",
    "unsafe_member": "invalid",
    "name_collision": "invalid",
    "incomplete": "invalid",
    "damaged": "invalid",
}
"""The kind of failure that ``--json`` gives for each reason to refuse."""

REASON_PHRASES: Final[Mapping[LeftOutReason | KeptReason | ExportRefusal, str]] = {
    "process_state": "working state of runs",
    "dangling_link": "link to nothing",
    "looping_link": "link that loops",
    "special_file": "not a regular file",
    "missing": "missing",
    "unsafe_image_path": "unsafe image path",
    "training_data": "training data",
    "outside_provenance": "record of where data came from",
    "linked_source": "source of a linked dataset",
    "label_payload": "inside a label file",
    "unparsed": "could not be read",
    "foreign_index": "index of another program",
    "links": "Linked datasets",
    "job_running": "A pipeline is running",
    "dataset_locked": "The dataset is in use",
    "uncommitted_rows": "Uncommitted results",
    "raw_link": "Links among raw files",
    "outside_revision": "Labels outside the dataset",
    "outside_files": "Files outside the dataset",
    "reserved_folder": "Reserved folder names",
    "not_utf8": "Names that are not UTF-8",
    "unusable_name": "Unusable names",
    "manifest_name": "Manifest name",
    "out_inside_dataset": "Target inside the dataset",
    "out_exists": "Target exists",
    "no_folder": "Target folder is missing",
    "no_space": "Not enough space",
    "changed": "Changed during the export",
    "unreadable": "Cannot be read",
}
"""What the text output calls each reason. ``--json`` gives the reason itself."""


@contextlib.contextmanager
def exit_on_signals() -> Generator[None]:
    """Raise ``SystemExit`` on a signal that stops the block, so that cleanup runs.

    SIGINT, SIGTERM and SIGHUP exit with 128 plus their number. A signal that is
    ignored already stays ignored, as SIGHUP is under ``nohup`` and SIGINT in a
    background job of a script. After the first signal all the others are ignored,
    so that none stops the cleanup. The handlers that were there
    are set again after the block. Outside the main thread no handler can be set,
    and the block runs without one.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    stopping = [signal.SIGINT, signal.SIGTERM]
    if sys.platform != "win32":
        stopping.append(signal.SIGHUP)
    handled = [
        number for number in stopping if signal.getsignal(number) != signal.SIG_IGN
    ]

    def stop(number: int, _frame: FrameType | None) -> None:
        for each in handled:
            _ = signal.signal(each, signal.SIG_IGN)
        raise SystemExit(128 + number)

    previous = [(number, signal.getsignal(number)) for number in handled]
    try:
        for number in handled:
            _ = signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous:
            # None is a handler that was not set from Python and cannot be set again.
            if handler is not None:
                _ = signal.signal(number, handler)


def _fail(envelope: ErrorEnvelope, *, as_json: bool) -> NoReturn:
    """Print the message to stderr and, under ``--json``, the envelope. Exit 1."""
    log(envelope.message)
    if as_json:
        emit_json(envelope.model_dump(mode="json"))
    raise typer.Exit(code=1) from None


def fail_refused(
    error: ExportRefusedError | ImportRefusedError, *, as_json: bool
) -> NoReturn:
    """Report why nothing was written, and exit 1.

    The message goes to stderr. Under ``--json`` the error envelope is also the one
    JSON value on stdout, with the reason code and the paths.
    """
    from mosaic.core.pipeline.error_envelope import ErrorEnvelope

    envelope = ErrorEnvelope(
        kind=REFUSAL_KINDS[error.reason],
        reason=error.reason,
        message=str(error),
        detail={"paths": list(error.paths)},
    )
    _fail(envelope, as_json=as_json)


def fail_refused_as(
    error: ClassifiedError,
    reason: ExportRefusal,
    paths: Sequence[str],
    *,
    as_json: bool,
) -> NoReturn:
    """:func:`fail_refused` for a classified error that refuses for *reason*.

    The envelope keeps the detail that the error itself gives.
    """
    from mosaic.core.pipeline.error_envelope import error_envelope

    envelope = error_envelope(error)
    update = {
        "kind": REFUSAL_KINDS[reason],
        "reason": reason,
        "detail": {**(envelope.detail or {}), "paths": list(paths)},
    }
    _fail(envelope.model_copy(update=update), as_json=as_json)


def files_text(count: int) -> str:
    """*count* files, in words."""
    return f"{count} file" if count == 1 else f"{count} files"


def echo_section(
    title: str,
    lines: Sequence[str],
    *,
    files: int | None = None,
    size: int | None = None,
) -> None:
    """Print a counted section and its first lines, or nothing when it is empty.

    Args:
        title: What the lines are.
        lines: The lines of the section.
        files: The number of files that the lines stand for, or ``None`` when not
            known, where the number of lines is printed.
        size: The bytes that the lines stand for, or ``None`` when not known.
    """
    if not lines:
        return
    count = str(len(lines)) if files is None else files_text(files)
    total = "" if size is None else f", {format_size(size)}"
    typer.echo(f"{title}: {count}{total}")
    for line in lines[:SHOWN_LINES]:
        typer.echo(f"  {line}")
    if len(lines) > SHOWN_LINES:
        typer.echo(f"  and {len(lines) - SHOWN_LINES} more (--json lists all)")


def _phrase(reason: str) -> str:
    """What the text output calls *reason*, which a later mosaic may have added."""
    phrases: Mapping[str, str] = {**REASON_PHRASES}
    return phrases.get(reason, f"unknown reason {reason!r}")


def _grouped(notes: Sequence[str], spelling: str) -> list[str]:
    """*notes*, with one line for all that start with *spelling*.

    There is one per image, and a dataset can hold thousands.
    """
    spelled = [note for note in notes if note.startswith(spelling)]
    if len(spelled) < 2:
        return list(notes)
    line = (
        f"Label files spell {len(spelled)} images in more than one way, which "
        "differ by case or Unicode form. The project file holds each once, so a "
        "computer that tells the spellings apart does not find it under another "
        "one (--json lists each)"
    )
    return [*(note for note in notes if not note.startswith(spelling)), line]


def _copied_in_totals(
    report: Report, member_sizes: Mapping[str, int]
) -> tuple[int, int]:
    """The number and the bytes of the members that *report* says were copied in."""
    copied = {line.member for line in report.copied_in}
    found: list[int] = []
    for name, size in member_sizes.items():
        # The member, then each folder that holds it.
        path = name
        while path and path not in copied:
            path = path[: max(path.rfind("/"), 0)]
        if path:
            found.append(size)
    return len(found), sum(found)


def echo_report(report: Report, *, member_sizes: Mapping[str, int] | None) -> None:
    """Print each section of *report*.

    Args:
        report: The report of an export.
        member_sizes: The size of each ``dataset/`` member by its name, or ``None``
            when not known.
    """
    from mosaic.core.project_file.documents import LINK_TARGET, SPELLING_NOTE

    copied = [
        f"{line.member} from {line.source} "
        + ("(through a link)" if line.kind == LINK_TARGET else f"({line.kind})")
        for line in report.copied_in
    ]
    files, size = (
        (None, None)
        if member_sizes is None
        else _copied_in_totals(report, member_sizes)
    )
    echo_section("Copied in from outside the dataset", copied, files=files, size=size)
    left_out = [
        f"{line.path} ({_phrase(line.reason)}"
        + (")" if line.count == 1 else f", {files_text(line.count)})")
        for line in report.left_out
    ]
    echo_section("Left out", left_out, files=sum(x.count for x in report.left_out))
    kept = [
        f"{line.file} {line.field}: {line.path} ({_phrase(line.reason)})"
        for line in report.kept_paths
    ]
    echo_section("Paths kept as recorded", kept)
    links = [
        f"{link.id} {link.name}: {files_text(link.files)}, {format_size(link.bytes)}"
        + (" (link removed)" if link.removed else "")
        for link in report.links
    ]
    echo_section(
        "Linked datasets",
        links,
        size=sum(link.bytes for link in report.links),
    )
    models = [
        f"{model.kind} {model.run_id} of {model.link}, trained on {model.trained_on}"
        for model in report.models
    ]
    echo_section("Models of linked datasets", models)
    echo_section("Notes", _grouped(report.notes, SPELLING_NOTE))
