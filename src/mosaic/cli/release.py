"""``mosaic release``: free the claims of an execution that is no longer running.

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

The same holds for a claim whose taker died between creating its takeover token
and removing the dead claim, which every later taker reads as live, and for the
process claim of a job that was killed while it released it. The command
frees the given execution's process claim (``.mosaic/runs/<id>.process``), the
export claims it holds under ``media/claims``, and its run roots. It leaves the
takeover tokens, which a taker with a stale view must still find, and need no
removal: a claim is taken with an exclusive create, which succeeds once the claim
file is gone.

**This never overrides a live run.** A claim held by another host is refused,
because deciding it from here means guessing about a machine this process
cannot see, and a claim whose process is still running is refused unless the
caller says otherwise.

A claim file that exists and cannot be read or parsed names no execution, so no
``--execution-id`` selects it and it reads as held by a live run. Without
``--force`` the command lists such files and leaves them. With ``--force`` it
removes the claim files under the run roots and under ``media/claims`` that
cannot be read, and the process claim of the given execution id when that cannot
be read.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from dataclasses import dataclass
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
        str,
        typer.Option("--execution-id", help="Attempt ULID whose claims to release."),
    ],
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help=(
                "Release even though the claiming process is still running here "
                "or ran in another container on this host, and remove claim "
                "files that cannot be read."
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON on stdout.")
    ] = False,
) -> None:
    """Release the claims of an attempt that is no longer running.

    Frees the run roots it claimed, the export claims it holds under media/claims
    and its process claim, each only when its holder is not running on another host.
    A claim from another container on this host is released only with --force.
    """
    from mosaic.core.pipeline.entry_claim import EXPORT_CLAIMS_DIRECTORY
    from mosaic.core.pipeline.markers import (
        claim_unread,
        clear_inflight,
        process_claim_name,
        process_running,
        read_inflight,
    )
    from mosaic.core.pipeline.process_liveness import is_local
    from mosaic.runlog import run_log_dir

    ds = load_dataset(manifest)
    claims = _claims(ds.base_dir, read_inflight, skip=_SKIPPED_ROOTS)
    claims += _claims(ds.get_root("media") / EXPORT_CLAIMS_DIRECTORY, read_inflight)
    runs = run_log_dir(ds.base_dir)
    process_claim = process_claim_name(execution_id)
    process_held = read_inflight(runs, claim_name=process_claim)
    if process_held is not None:
        claims.append(_Claim(runs, process_claim, process_held))
    held = [claim for claim in claims if claim.marker.execution_id == execution_id]
    unreadable = [claim for claim in claims if claim_unread(claim.marker)]
    if unreadable and not force:
        files = ", ".join(str(claim.path) for claim in unreadable)
        log(
            f"[mosaic] {len(unreadable)} claim file(s) cannot be read and are left "
            f"in place: {files}. --force removes them."
        )
        unreadable = []
    if not held and not unreadable:
        _emit(
            {"execution_id": execution_id, "released": []},
            as_json,
            f"[mosaic] nothing is claimed by {execution_id}.",
        )
        return

    here = socket.gethostname()
    for claim in held:
        marker = claim.marker
        if marker.host and marker.host != here:
            fail(
                f"{claim.label} is claimed from host {marker.host!r}; releasing it "
                "from here would take a directory a run on that machine may "
                "still be writing."
            )
        if not force and not is_local(marker.host, marker.pid_ns):
            fail(
                f"{claim.label} is claimed from another container on this host "
                f"(pid namespace {marker.pid_ns!r}); its pid {marker.pid} names "
                "nothing here, so this cannot tell whether that process runs. "
                "A restarted container gets a new namespace, so pass --force "
                "to release the claim once you know that process is gone."
            )
        if not force and process_running(marker.pid):
            fail(
                f"{claim.label} is claimed by pid {marker.pid}, which is still "
                "running here. Cancel it first with 'mosaic cancel "
                f"--execution-id {execution_id}', or pass --force."
            )

    for claim in held:
        clear_inflight(
            claim.directory, execution_id=execution_id, claim_name=claim.name
        )
    for claim in unreadable:
        clear_inflight(claim.directory, claim_name=claim.name)

    released = [claim.shown for claim in held + unreadable]
    sentences: list[str] = []
    if held:
        sentences.append(f"released {len(held)} claim(s) held by {execution_id}")
    if unreadable:
        sentences.append(f"removed {len(unreadable)} claim file(s) that cannot be read")
    _emit(
        {"execution_id": execution_id, "released": released},
        as_json,
        f"[mosaic] {'; '.join(sentences)}.",
    )


@dataclass(frozen=True, slots=True)
class _Claim:
    """One claim file, the directory that holds it and what it holds."""

    directory: Path
    name: str
    marker: InflightMarker

    @property
    def path(self) -> Path:
        return self.directory / self.name

    @property
    def in_claimed_directory(self) -> bool:
        """Whether this is the claimed directory's own marker, not a named claim file."""
        from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME

        return self.name == INFLIGHT_MARKER_NAME

    @property
    def label(self) -> str:
        """The claim named for a message: its directory, or its file under ``runs``."""
        return self.directory.name if self.in_claimed_directory else self.name

    @property
    def shown(self) -> str:
        """The claim as the result lists it: a claimed directory, or a claim file."""
        return str(self.directory if self.in_claimed_directory else self.path)


def _claims(
    base_dir: Path,
    read: Callable[[Path], "InflightMarker | None"],
    *,
    skip: frozenset[str] = frozenset(),
) -> list[_Claim]:
    """Every in-flight claim under *base_dir*, one directory down or deeper."""
    from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME

    found: list[_Claim] = []
    for child in sorted(base_dir.iterdir()) if base_dir.is_dir() else []:
        if not child.is_dir() or child.name in skip:
            continue
        for path in sorted(child.rglob(INFLIGHT_MARKER_NAME)):
            marker = read(path.parent)
            if marker is not None:
                found.append(_Claim(path.parent, INFLIGHT_MARKER_NAME, marker))
    return found


def _emit(payload: dict[str, object], as_json: bool, human: str) -> None:
    if as_json:
        emit_json(payload)
    else:
        log(human)
