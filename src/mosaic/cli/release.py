"""``mosaic release``: free a run root whose claim outlived the run that took it.

A one-shot op (training, preparing, converting, scoring) claims its run root with
an exclusive create and never releases it: a holder whose run-log has gone
terminal reads as ``orphaned``, so a finished or cancelled execution frees the
directory by itself. That covers every ordinary ending, including the one
``mosaic cancel`` now records for a process that had already exited. A feature
fit is the other kind. It releases its claim in a ``finally``, and only a killed
fit leaves one behind, which this command frees like any other.

What the op's rule does not cover is a claim with **no terminal record to find**
and a holder that no process check can judge: an execution that ran untracked, or
whose run-log never reached the dataset, and whose marker names no process the
next attempt can check. That attempt waits out the marker's own expiry, which is
half an hour after the claim was last refreshed, and is refused with the
``run_root_held`` refusal until then. Deleting the marker by hand was the only way
out.

**This never overrides a live run.** A claim held by another host is refused,
because deciding it from here means guessing about a machine this process
cannot see, and a claim whose process is still running is refused unless the
caller says otherwise.

A claim file that exists and cannot be read or parsed names no execution, so no
``--execution-id`` selects it and it reads as held by a live run. Without
``--force`` the command lists such files and leaves them. With ``--force`` it
removes the run roots' claim files that cannot be read and the process claim of
the given execution id when that cannot be read.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.cli._context import load_dataset
from mosaic.cli._io import emit_json, fail, log

if TYPE_CHECKING:
    from mosaic.core.pipeline.markers import InflightMarker

_SKIPPED_ROOTS: frozenset[str] = frozenset({"media", "media_raw", "labels_raw"})
"""Directories a claim never sits under, pruned from the walk.

A run root is always a derived directory. The media roots are where a dataset's
bulk lives, and walking them to look for a marker that cannot be there is most
of what this command would otherwise cost.
"""


def release_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    execution_id: Annotated[
        str, typer.Option("--execution-id", help="Attempt ULID whose claim to release.")
    ],
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help=(
                "Release even though the claiming process is still running here, "
                "and remove claim files that cannot be read."
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON on stdout.")
    ] = False,
) -> None:
    """Release the run roots claimed by an attempt that is no longer running."""
    from mosaic.core.pipeline.markers import (
        INFLIGHT_MARKER_NAME,
        claim_unread,
        clear_inflight,
        process_claim_name,
        process_running,
        read_inflight,
    )
    from mosaic.runlog import run_log_dir

    ds = load_dataset(manifest)
    claims = _claims(ds.base_dir, read_inflight)
    held = [
        (root, marker) for root, marker in claims if marker.execution_id == execution_id
    ]
    unreadable = [
        (root, INFLIGHT_MARKER_NAME) for root, marker in claims if claim_unread(marker)
    ]
    runs = run_log_dir(ds.base_dir)
    process_claim = process_claim_name(execution_id)
    process_held = read_inflight(runs, claim_name=process_claim)
    if claim_unread(process_held):
        unreadable.append((runs, process_claim))
    if unreadable and not force:
        files = ", ".join(str(root / name) for root, name in unreadable)
        log(
            f"[mosaic] {len(unreadable)} claim file(s) cannot be read and are left "
            f"in place: {files}. --force removes them."
        )
        unreadable = []
    if not held and not unreadable:
        _emit(
            {"execution_id": execution_id, "released": []},
            as_json,
            f"[mosaic] no run root is claimed by {execution_id}.",
        )
        return

    here = socket.gethostname()
    for root, marker in held:
        if marker.host and marker.host != here:
            fail(
                f"{root.name} is claimed from host {marker.host!r}; releasing it "
                "from here would take a directory a run on that machine may "
                "still be writing."
            )
        if not force and process_running(marker.pid):
            fail(
                f"{root.name} is claimed by pid {marker.pid}, which is still "
                "running here. Cancel it first with 'mosaic cancel "
                f"--execution-id {execution_id}', or pass --force."
            )

    for root, _ in held:
        clear_inflight(root, execution_id=execution_id)
    for root, name in unreadable:
        clear_inflight(root, claim_name=name)

    released = [str(root) for root, _ in held]
    released += [
        str(root / name) if name == process_claim else str(root)
        for root, name in unreadable
    ]
    sentences: list[str] = []
    if held:
        sentences.append(f"released {len(held)} run root(s) claimed by {execution_id}")
    if unreadable:
        sentences.append(f"removed {len(unreadable)} claim file(s) that cannot be read")
    _emit(
        {"execution_id": execution_id, "released": released},
        as_json,
        f"[mosaic] {'; '.join(sentences)}.",
    )


def _claims(
    base_dir: Path, read: Callable[[Path], "InflightMarker | None"]
) -> list[tuple[Path, "InflightMarker"]]:
    """Every in-flight claim under *base_dir*, as ``(run root, marker)``."""
    from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME

    found: list[tuple[Path, InflightMarker]] = []
    for child in sorted(base_dir.iterdir()) if base_dir.is_dir() else []:
        if not child.is_dir() or child.name in _SKIPPED_ROOTS:
            continue
        for path in sorted(child.rglob(INFLIGHT_MARKER_NAME)):
            marker = read(path.parent)
            if marker is not None:
                found.append((path.parent, marker))
    return found


def _emit(payload: dict[str, object], as_json: bool, human: str) -> None:
    if as_json:
        emit_json(payload)
    else:
        log(human)
