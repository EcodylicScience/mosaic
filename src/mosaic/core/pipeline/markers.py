"""Completion and in-flight markers for a per-entry working directory.

A stage that writes its outputs into a per-entry directory needs to answer two
questions on re-entry: *did this work already finish*, and *is someone else
doing it right now*. Directory existence answers neither. TREx creates the
directory before the first subprocess starts, so a timeout, cancellation or
eviction leaves one behind that makes every later identical run a silent no-op
reporting success with zero individuals.

These markers answer both, per phase:

* ``<work_dir>/.mosaic-<phase>.json`` -- written only after the phase returns
  normally, and deleted immediately before the phase is re-run. So the marker
  is present exactly when that phase completed with the inputs it records.
* ``<work_dir>/.mosaic-inflight.json`` -- written on entry, cleared in a
  ``finally``. Names the execution that holds the directory.

Three properties are load-bearing.

**Writes are atomic; they are not the provenance-sidecar idiom.**
``params.json`` and ``run_params.json`` are non-atomic ``write_text`` calls
inside a swallowing ``except`` -- correct, because they record provenance and
gate nothing. A marker *gates reuse*, so a torn read is a bogus skip and a
silently-dropped write is hours of needless recompute. Every write here goes
through :func:`~mosaic.core.pipeline._utils.atomic_write`.

**"Complete" means the phase returned normally, not that its outputs are
non-empty.** A legitimate tracking run over a video with no detected
individuals writes zero output files; an outputs-must-be-non-empty rule would
re-run it forever.

**Liveness comes from the holder's process and run-log, and the expiry decides only
what they cannot.** :func:`~mosaic.core.pipeline.process_liveness.inflight_state`
reads a marker's host, pid, boot and claim time against the run-log of the
execution it names, with the rule that decides for every reader of an attempt
(:func:`~mosaic.core.pipeline.process_liveness.attempt_liveness`). It cannot live
here, because it reads this module. A marker is ``dead`` when its process is gone,
and the claim is then taken over through a token (:func:`take_over`).

The expiry is still needed for a claim that rule cannot judge: a holder on another
host whose run-log declares no interval, an untracked run (``track=False``, the
notebook path), a marker that predates ``boot_id``. The claim therefore carries its
own expiry, **refreshed by a timer while the entry is held, or as the phase
prints** (:func:`refresh_inflight`), and derived from the caller's *inactivity*
bound rather than a total-runtime one. A live multi-hour phase keeps its claim
fresh by either. For a claim that is judged by its expiry alone, a holder that dies
stops refreshing and the claim self-voids one idle window (plus grace) after its
last refresh.

A job also claims its execution id so that one process runs it at a time
(:func:`~mosaic.core.pipeline.job.job_context`). That claim is the same marker in
a file of its own, ``.mosaic/runs/<execution id>.process``
(:func:`process_claim_name`), and every function here that takes a ``claim_name``
works on it as on a directory's claim. Its lifetime is the liveness window, set
with ``ttl_seconds``.

**Storage constraint.** ``atomic_write`` is an ``os.replace`` and is atomic on
one filesystem. Two hosts writing one sync-service folder can therefore both
claim the same directory. These markers are safe for many writers on one
mount, or many machines one at a time, never both.

:class:`Phase` and :func:`phase_fields` carry the other sense of the word. They
mark nothing on disk: :class:`Phase` is ``Annotated`` metadata naming which
phases of a multi-phase op consume a parameter field, and it lives here because
it reuses the :data:`PhaseName` vocabulary the on-disk markers already own.
"""

from __future__ import annotations

import datetime
import errno
import functools
import hashlib
import os
import secrets
import socket
import stat
import time
from pathlib import Path
from typing import Final, Literal, TypeVar, final

from pydantic import BaseModel, ConfigDict, ValidationError

from mosaic.runlog import now_iso, parse_instant, pid_namespaces_agree

__all__ = [
    "ATOMIC_TEMP_PREFIX",
    "ATOMIC_TEMP_SUFFIX",
    "BOOT_TIME_TOLERANCE_SECONDS",
    "EXCHANGE_DIRECTORY",
    "INFLIGHT_GRACE_SECONDS",
    "INFLIGHT_MARKER_NAME",
    "INFLIGHT_MIN_TTL_SECONDS",
    "MARKER_SCHEMA_VERSION",
    "PROCESS_CLAIM_SUFFIX",
    "PROCESS_START_SLACK_SECONDS",
    "InflightMarker",
    "InflightState",
    "Phase",
    "PhaseMarker",
    "PhaseName",
    "boots_differ",
    "claim_unread",
    "clear_inflight",
    "clear_phase_marker",
    "clear_phase_markers",
    "create_exclusive",
    "current_boot_id",
    "current_pid_namespace",
    "inflight_expiry",
    "inflight_marker_path",
    "is_atomic_temp",
    "is_claim_file",
    "is_process_claim",
    "names_this_process",
    "new_inflight",
    "phase_fields",
    "phase_marker_path",
    "process_claim_name",
    "process_running",
    "process_running_since",
    "read_inflight",
    "read_phase_marker",
    "refresh_inflight",
    "release_unless_taken",
    "same_process",
    "take_over",
    "write_inflight",
    "write_phase_marker",
]

PhaseName = Literal["convert", "track", "infer", "rebuild"]
PHASE_NAMES: Final[tuple[PhaseName, ...]] = ("convert", "track", "infer", "rebuild")
"""Every gated phase any producer under ``_tracking`` can be in.

``infer`` runs model inference under that root. It is not a tracker phase and
shares nothing with the other two beyond this protocol -- which is the point:
the sweeper reads markers, not producers, so a fourth kind of output joins by
writing one rather than by teaching the sweeper about itself.

``rebuild`` is a copy of an input file that an external program rebuilt in
place, and it is complete when the copy has been published under its name.
"""


@final
class Phase:
    """Names which phases of a multi-phase op consume a parameter field.

    Goes in a tool-facing field's ``Annotated``, beside the field's ``Declared``
    and any pydantic ``Field``::

        cm_per_pixel: Annotated[float | None, Declared("..."), Phase("convert")]
        track_max_individuals: Annotated[
            int | None,
            Declared("the maximum number of simultaneous individuals to track"),
            Phase("convert", "track"),
        ]

    The first phase is a required positional parameter. A declaration that names
    no phase fails to type-check where it is written. A plain final class rather
    than a dataclass, because a dataclass cannot express varargs.

    Two markers naming the same phases are still two objects: instances compare
    by identity, and :func:`phase_fields` selects by ``isinstance`` and
    membership in :attr:`names` rather than by comparing markers.

    It declares no JSON Schema hook. :func:`phase_fields` reads it from
    ``FieldInfo.metadata`` to project a settings dictionary per phase, and a
    client groups a form by the layout it chooses instead of by an op's
    execution phases.

    Attributes:
        names: The phases that consume the field. Read-only.
    """

    __slots__ = ("_names",)

    def __init__(self, first: PhaseName, *rest: PhaseName) -> None:
        self._names: frozenset[PhaseName] = frozenset((first, *rest))

    @property
    def names(self) -> frozenset[PhaseName]:
        """The phases that consume the field."""
        return self._names

    def __repr__(self) -> str:
        named = ", ".join(repr(name) for name in sorted(self._names))
        return f"Phase({named})"


def phase_fields(model: type[BaseModel], phase: PhaseName) -> tuple[str, ...]:
    """Return the fields of *model* that *phase* consumes, in declaration order.

    Args:
        model: Parameter model to read.
        phase: Phase to select.

    Returns:
        Field names, in the order *model* declares them. A field that declares
        no :class:`Phase` is omitted.
    """
    return tuple(
        name
        for name, info in model.model_fields.items()
        if any(
            isinstance(marker, Phase) and phase in marker.names
            for marker in info.metadata
        )
    )


InflightState = Literal["free", "mine", "live", "dead", "expired", "orphaned"]

MARKER_SCHEMA_VERSION: Final = 1

# The prefix marks these files as mosaic's own: they sit among a tool's output
# (``*.pv``, ``*.settings``, ``data/*.npz``) and a future sweeper walks the
# directory generically, so ownership must be unambiguous.
MARKER_PREFIX: Final = ".mosaic-"
INFLIGHT_MARKER_NAME: Final = f"{MARKER_PREFIX}inflight.json"
_TAKEOVER_TOKEN_PREFIX: Final = f"{INFLIGHT_MARKER_NAME.removesuffix('.json')}.taken-"

EXCHANGE_DIRECTORY: Final = f"{MARKER_PREFIX}train"
"""Where one training run's attempts keep their exchange, inside the run root.

Dot-prefixed and ``.mosaic-`` named for the reason every other marker is: it sits
in a directory Ultralytics also writes into, and the prefix is what says at a
glance which files are mosaic's. It is a sibling of the ``train/`` subdirectory
the tool owns, never inside it.
"""

ATOMIC_TEMP_PREFIX: Final = "."
"""The start of the name of an atomic write's temporary file."""

ATOMIC_TEMP_SUFFIX: Final = ".tmp"
"""The end of the name of an atomic write's temporary file."""


def is_atomic_temp(name: str) -> bool:
    """Is *name* a temporary file of a write still in flight, or one a kill left?"""
    return name.startswith(ATOMIC_TEMP_PREFIX) and name.endswith(ATOMIC_TEMP_SUFFIX)


# Added to the caller's inactivity window to get the claim's expiry: silence up
# to the idle bound is normal (the phase refreshes its claim on output), so the
# claim must outlast one idle window. The grace covers process teardown and
# clock skew between hosts on a shared mount.
INFLIGHT_GRACE_SECONDS: Final = 900
# Floor, so a caller who passes a very short idle bound does not produce a claim
# that expires while its own successor phase is still setting up, before its
# first output line refreshes it.
INFLIGHT_MIN_TTL_SECONDS: Final = 1800

_CLAIM_READ_ATTEMPTS: Final = 5
"""How often a claim file's read is tried before the claim reads as unread.

A read of a file being replaced can fail for a moment on a network file system: one
failed with ``EINVAL`` on CIFS.
"""

_CLAIM_READ_RETRY_SECONDS: Final = 0.2
"""The pause between tries of a claim file's read, so the tries span under a second."""

_DIRECTORY_ATTEMPTS: Final = 5
"""How often an exclusive create makes its directory again after another removed it.

A claimed directory is removed by its last holder once it is empty
(:func:`~mosaic.core.pipeline.entry_claim.discard_if_empty`), so each try but the
first follows another holder's release.
"""

_DIRECTORY_RETRY_SECONDS: Final = 0.05
"""The pause between those tries, four at most, so they span 0.2 seconds."""

PROCESS_START_SLACK_SECONDS: Final = 2.0
"""How far a process's start time may lie after a stamp recorded once it began.

A process's start time is read from the kernel's clock, which on Linux is the
boot time plus clock ticks and drifts from the wall clock by up to a second.
"""


BOOT_TIME_TOLERANCE_SECONDS: Final = 120
"""How far two readings of one boot's start time may differ.

Off Linux a boot is named by its start time, which the system derives from the
wall clock and uptime, so a clock adjustment moves it.
"""


class PhaseMarker(BaseModel):
    """Proof that one phase of one entry completed, and on what.

    Attributes:
        schema_version: Marker format version.
        phase: Which phase completed.
        run_id: Run whose directory this is.
        params_hash: Digest of *this phase's* parameter subset. Today a run
            root already keys on every parameter, so this can only agree --
            it is recorded so a future cross-run conversion cache inherits a
            correct gate rather than bolting one on.
        execution_id: Attempt that completed the phase.
        completed_at: ISO-8601 UTC timestamp.
        source: Dataset-root-relative source the phase consumed. Empty means
            *unknown*, not *mismatched* -- a marker written by the one-time
            adoption of a directory that predates markers cannot know it.
        source_uid: Content identity of that source, when the media index
            carries one. Advisory: recorded, not yet compared.
        recorded_output: Dataset-root-relative primary output, when the phase
            has one whose location is not derivable from *work_dir*.
        backfilled: True when adopted from a pre-marker directory rather than
            written by a completing phase.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = MARKER_SCHEMA_VERSION
    phase: PhaseName
    run_id: str = ""
    params_hash: str = ""
    execution_id: str = ""
    completed_at: str = ""
    source: str = ""
    source_uid: str = ""
    recorded_output: str = ""
    backfilled: bool = False


class InflightMarker(BaseModel):
    """A claim on a working directory by one execution.

    Attributes:
        schema_version: Marker format version. It is ``0`` on the claim that
            :func:`read_inflight` returns for a claim file that exists and cannot
            be read, which names no execution, host or process.
        execution_id: Attempt holding the claim; the link into the run-log.
        host: Machine that wrote it, so a stale-claim message can name it.
        pid: Process that wrote it.
        phase: Phase in progress, when known.
        boot_id: The boot of the host that wrote it
            (:func:`current_boot_id`), ``""`` when unread or when the claim
            predates the field.
        pid_ns: The pid namespace of the process that wrote it
            (:func:`current_pid_namespace`), ``""`` when unread or when the claim
            predates the field. Two containers can share a host name and a boot,
            and a pid of one names nothing in the other. A claim without it matches
            any namespace.
        started_at: ISO-8601 UTC timestamp of the claim.
        expires_at: ISO-8601 UTC instant after which the claim is void. Written
            by whoever created it (see the module docstring).
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = MARKER_SCHEMA_VERSION
    execution_id: str = ""
    host: str = ""
    pid: int = 0
    phase: PhaseName | None = None
    boot_id: str = ""
    pid_ns: str = ""
    started_at: str = ""
    expires_at: str = ""


MarkerT = TypeVar("MarkerT", bound=BaseModel)


def _load(path: Path, model_cls: type[MarkerT]) -> MarkerT | None:
    """Read and validate a marker, or return None if it cannot be trusted.

    Every way a marker can be unreadable resolves to None, including a file
    that is not UTF-8 at all: ``read_text`` raises ``UnicodeDecodeError`` (a
    ``ValueError``, not an ``OSError``) for one, and a marker that crashes the
    run it was meant to make resumable is worse than one that is ignored.
    """
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    try:
        return model_cls.model_validate_json(text)
    except ValidationError:
        return None


def _store(path: Path, marker: BaseModel) -> None:
    # Imported in the call because its module loads pandas, and reading a marker
    # or a driver lease leaves pandas unloaded.
    from mosaic.core.pipeline._utils import atomic_write

    atomic_write(path, lambda tmp: tmp.write_text(marker.model_dump_json(indent=2)))


# --- Phase completion -----------------------------------------------------


def phase_marker_path(work_dir: Path, phase: PhaseName) -> Path:
    """Return the completion-marker path for *phase* within *work_dir*."""
    return work_dir / f"{MARKER_PREFIX}{phase}.json"


def read_phase_marker(work_dir: Path, phase: PhaseName) -> PhaseMarker | None:
    """Read *phase*'s completion marker, or None if absent or untrustworthy.

    A marker written by a **newer** schema reads as absent, so the phase
    recomputes. Refusing to reuse outputs whose completion contract this
    version does not understand is the conservative direction; the cost is one
    recompute, and the alternative is honouring a guarantee that may not mean
    what it says.
    """
    marker = _load(phase_marker_path(work_dir, phase), PhaseMarker)
    if marker is None or marker.schema_version > MARKER_SCHEMA_VERSION:
        return None
    if marker.phase != phase:
        return None
    return marker


def write_phase_marker(work_dir: Path, marker: PhaseMarker) -> None:
    """Write *marker*. Call only after the phase's outputs are on disk."""
    _store(phase_marker_path(work_dir, marker.phase), marker)


def clear_phase_marker(work_dir: Path, phase: PhaseName) -> None:
    """Remove *phase*'s marker. Call immediately before re-running the phase."""
    phase_marker_path(work_dir, phase).unlink(missing_ok=True)


def clear_phase_markers(work_dir: Path) -> None:
    """Remove every phase marker in *work_dir*."""
    for phase in PHASE_NAMES:
        clear_phase_marker(work_dir, phase)


# --- In-flight claims -----------------------------------------------------


PROCESS_CLAIM_SUFFIX: Final = ".process"
"""The end of the name of a process claim."""


def is_process_claim(name: str) -> bool:
    """Is *name* a process claim or a takeover token of one?"""
    token = f"{PROCESS_CLAIM_SUFFIX}.taken-"
    return name.endswith(PROCESS_CLAIM_SUFFIX) or token in name


def process_claim_name(execution_id: str) -> str:
    """Return the file name of the process claim of *execution_id*.

    It lies in the run-log directory, beside ``<execution id>.jsonl``, and holds an
    :class:`InflightMarker`. The functions below that take a ``claim_name`` read,
    write, take over and refresh it as they do a directory's claim.
    """
    return f"{execution_id}{PROCESS_CLAIM_SUFFIX}"


def inflight_marker_path(
    work_dir: Path, *, claim_name: str = INFLIGHT_MARKER_NAME
) -> Path:
    """Return the in-flight claim path within *work_dir*.

    *claim_name* names another claim file of the directory, as
    :func:`process_claim_name` does.
    """
    return work_dir / claim_name


def is_claim_file(name: str) -> bool:
    """Is *name* the claim marker or a takeover token of a claimed directory?

    A copy of a run root leaves them behind, and clearing a claimed directory keeps
    them: they describe the directory's claim and are no part of what it holds.
    """
    return name == INFLIGHT_MARKER_NAME or name.startswith(_TAKEOVER_TOKEN_PREFIX)


def read_inflight(
    work_dir: Path, *, claim_name: str = INFLIGHT_MARKER_NAME
) -> InflightMarker | None:
    """Read the in-flight claim, ``None`` if absent, or a claim that names no one.

    A claim file that exists but cannot be read or parsed is not absent: a taker
    would take the directory from a holder that is only out of sight. A read that
    fails, or text that does not parse, is tried again a few times within about a
    second, because a read of a file that is being replaced can fail for a moment
    on a network file system. A claim still unreadable reads as
    ``InflightMarker(schema_version=0)``, which :func:`claim_unread` recognizes. It
    names no execution, host or process, and
    :func:`~mosaic.core.pipeline.process_liveness.inflight_state` reads it ``live``.
    ``mosaic release --force`` removes such a file.

    Unlike :func:`read_phase_marker` this does **not** reject a newer schema
    version: the fields it needs are additive by contract, and treating a claim
    it does not fully understand as absent would steal a directory from a live
    run. Waiting out an expiry is the cheaper mistake.
    """
    path = inflight_marker_path(work_dir, claim_name=claim_name)
    for attempt in range(_CLAIM_READ_ATTEMPTS):
        if attempt:
            time.sleep(_CLAIM_READ_RETRY_SECONDS)
        try:
            text = path.read_text()
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (OSError, UnicodeDecodeError):
            continue
        try:
            return InflightMarker.model_validate_json(text)
        except ValidationError:
            continue
    return InflightMarker(schema_version=0)


def claim_unread(marker: InflightMarker | None) -> bool:
    """Is *marker* the claim :func:`read_inflight` returns for a file it cannot read?

    That claim names no execution, host or process. ``None``, an absent claim, is not
    unread.
    """
    return marker is not None and marker.schema_version == 0


def write_inflight(
    work_dir: Path, marker: InflightMarker, *, claim_name: str = INFLIGHT_MARKER_NAME
) -> None:
    """Write the in-flight claim for *work_dir*."""
    _store(inflight_marker_path(work_dir, claim_name=claim_name), marker)


def try_create_inflight(
    work_dir: Path, marker: InflightMarker, *, claim_name: str = INFLIGHT_MARKER_NAME
) -> bool:
    """Take the claim on *work_dir*, or ``False`` because someone else holds it.

    An exclusive create (:func:`create_exclusive`) rather than
    :func:`write_inflight`, whose ``os.replace`` cannot fail on an existing
    target: two executions reading a directory as free would both "claim" it,
    last writer winning. Single-mount only, the bound :mod:`index_lock`
    documents -- across a synced folder the marker's expiry and the run-log
    check in :func:`~mosaic.core.pipeline.process_liveness.inflight_state` remain
    the cross-machine guard.
    """
    return create_exclusive(
        inflight_marker_path(work_dir, claim_name=claim_name),
        marker.model_dump_json(indent=2),
    )


def create_exclusive(path: Path, text: str) -> bool:
    """Create *path* holding *text*, or return ``False`` because it exists.

    *text* is written to a temporary file beside *path*, which is then
    hard-linked to *path*. A reader therefore finds *path* absent or whole, never
    created and still empty. Of two processes creating one path, exactly one
    succeeds. It is exclusive on one mount, the bound that
    :mod:`~mosaic.core.pipeline.index_lock` documents. The parent directories
    are created first, and again when another process removes the empty directory
    before the temporary file is in it. From then on the directory is not empty
    and cannot be removed.

    When the link fails because of anything but *path* existing, as on a
    filesystem without hard links, *path* is created with ``O_CREAT | O_EXCL``
    and filled after, and a reader may find it empty in between.

    A link reported as failing on an existing *path* succeeded when the
    temporary file has two links. NFS reports that for a retransmitted link
    whose first reply was lost.
    """
    temp, fd = _open_temp_beside(path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            _ = handle.write(text)
        try:
            os.link(temp, path)
        except FileExistsError:
            return os.stat(temp).st_nlink == 2
        except OSError:
            return _create_then_fill(path, text)
    finally:
        temp.unlink(missing_ok=True)
    return True


def _open_temp_beside(path: Path) -> tuple[Path, int]:
    """Create a temporary file in *path*'s directory, making the directory first.

    Returns:
        The file and its open descriptor.

    Raises:
        OSError: The directory was removed on each of the tries, or the directory or
            the file could not be created for another reason, which is raised at once.
    """
    attempt = 1
    while True:
        temp = path.with_name(
            f"{ATOMIC_TEMP_PREFIX}{path.name}-{os.getpid()}-{secrets.token_hex(4)}{ATOMIC_TEMP_SUFFIX}"
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return temp, os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except OSError as exc:
            if attempt == _DIRECTORY_ATTEMPTS or not _directory_was_removed(exc):
                raise
        attempt += 1
        time.sleep(_DIRECTORY_RETRY_SECONDS)


def _directory_was_removed(exc: OSError) -> bool:
    """Did a create fail with *exc* because its directory was removed meanwhile?

    ``Path.mkdir(exist_ok=True)`` raises ``FileExistsError`` for a directory that is
    removed after its ``mkdir`` found it, as it does for a path that is no directory.
    The path tells the two apart: it is absent, or a directory again when another
    process made it since. NFS can report ``ESTALE`` for a directory that another
    host removed.
    """
    if exc.errno in (errno.ENOENT, errno.ESTALE):
        return True
    if not isinstance(exc, FileExistsError):
        return False
    found = Path(os.fsdecode(exc.filename))
    try:
        return stat.S_ISDIR(found.stat().st_mode)
    except FileNotFoundError:
        return not found.is_symlink()


def _create_then_fill(path: Path, text: str) -> bool:
    """Create *path* with ``O_CREAT | O_EXCL``, then write *text* to it.

    A file that could not be filled is removed again, because an empty claim or token
    would stand for a holder that never took anything.
    """
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            _ = handle.write(text)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True


_PROCESS_DIGEST_BYTES: Final = 6


def _process_digest(marker: InflightMarker) -> str:
    """Name the process that wrote *marker*: its host, pid, boot and claim time."""
    fields = (marker.host, str(marker.pid), marker.boot_id, marker.started_at)
    return hashlib.blake2b(
        "\0".join(fields).encode("utf-8"), digest_size=_PROCESS_DIGEST_BYTES
    ).hexdigest()


def _takeover_token_path(
    work_dir: Path, dead: InflightMarker, claim_name: str = INFLIGHT_MARKER_NAME
) -> Path:
    """Return the token that the takeover of *dead*'s claim must create.

    The name carries the execution id and the process digest. Processes of one
    execution id follow each other, so a name keyed by the id alone would leave
    a second death of that id untakeable. The token of a claim file that is named
    for its execution id (:func:`process_claim_name`) is that name and
    ``.taken-<process>``.
    """
    digest = _process_digest(dead)
    if claim_name == INFLIGHT_MARKER_NAME:
        return work_dir / f"{_TAKEOVER_TOKEN_PREFIX}{dead.execution_id}.{digest}"
    return work_dir / f"{claim_name}.taken-{digest}"


def _create_takeover_token(
    work_dir: Path, dead: InflightMarker, creator: InflightMarker, claim_name: str
) -> bool:
    return create_exclusive(
        _takeover_token_path(work_dir, dead, claim_name),
        creator.model_dump_json(indent=2),
    )


def take_over(
    work_dir: Path,
    dead: InflightMarker,
    me: InflightMarker,
    *,
    claim_name: str = INFLIGHT_MARKER_NAME,
) -> InflightState:
    """Replace *dead*'s claim on *work_dir* with *me*, if no other taker does.

    A takeover first creates ``.mosaic-inflight.taken-<execution id>.<process>``
    exclusively, where ``<process>`` is a digest of *dead*'s host, pid, boot and
    claim time. Only the token's creator removes the dead marker and creates its
    own claim, because a read of the marker can be stale and two takers that both
    unlink it would both win. A taker that finds the token reads the claim as
    ``live``.

    A creator whose own create of the claim loses reads the claim as ``live``. It
    removes its token only when the winning marker names *dead*'s process, which
    is the holder, read dead, resumed. Any other winner leaves the token, so that
    a taker with a stale view finds a token instead of creating one and unlinking
    the winner's claim.

    A token stays through a release, and sweep removes it with the directory,
    because a taker whose view is stale must find it. This function removes a
    token in the one case above. A token whose creator died before it took the
    claim keeps every later taker reading the claim as ``live``, whose recovery
    is ``mosaic release``.

    The holder of a process claim creates the same token to release it
    (:func:`release_unless_taken`), so a takeover and that release exclude each
    other.

    Args:
        work_dir: The claimed directory.
        dead: The claim read as held by a dead process.
        me: The claim to hold instead. Its host, pid, boot and execution id fill
            the token.
        claim_name: The claim file of *work_dir*, for a claim that is not the
            directory's own marker (:func:`process_claim_name`).

    Returns:
        ``mine`` when *me* holds the claim, ``live`` otherwise.
    """
    if not _create_takeover_token(work_dir, dead, me, claim_name):
        return "live"
    inflight_marker_path(work_dir, claim_name=claim_name).unlink(missing_ok=True)
    if try_create_inflight(work_dir, me, claim_name=claim_name):
        return "mine"
    winner = read_inflight(work_dir, claim_name=claim_name)
    if winner is not None and _process_digest(winner) == _process_digest(dead):
        _takeover_token_path(work_dir, dead, claim_name).unlink(missing_ok=True)
    return "live"


def release_unless_taken(work_dir: Path, held: InflightMarker, claim_name: str) -> bool:
    """Remove this process's claim *held*, unless another process took it over.

    A check before the delete is not enough, because a taker can replace the claim
    between the two. The release therefore creates the token that a takeover of
    *held* must create (:func:`take_over`). The create is exclusive, so one of the
    two proceeds: a taker that finds the token reads the claim as ``live`` until it
    is gone, and a release that finds it leaves the claim to its taker. It decides
    from no read, which can be stale on a network mount.

    The token stays, as a taker's does. A taker that still sees *held* after the
    release would otherwise create the token and unlink the claim of the next
    holder. It is removed when the claim could not be, so that a later taker can
    take the claim over. A process killed or interrupted between the token and the
    delete leaves both, which ``mosaic release`` frees. An interrupt does not delete
    again: it can arrive once the claim is gone, and the token does not keep another
    process from creating a new claim then.

    A commit reads a token in an entry's directory as a second writer of its
    output, so this is for a claim file that is not a directory's own marker.

    Args:
        work_dir: The directory that holds the claim.
        held: This process's claim, as read from the file.
        claim_name: The claim file in *work_dir* (:func:`process_claim_name`).

    Returns:
        ``True`` when the claim was removed, ``False`` when another process took it.

    Raises:
        OSError: The token could not be created or the claim could not be removed.
            The claim then stands and can be taken over once its holder is over.
    """
    if not _create_takeover_token(work_dir, held, held, claim_name):
        return False
    claim = inflight_marker_path(work_dir, claim_name=claim_name)
    try:
        claim.unlink(missing_ok=True)
    except OSError:
        _takeover_token_path(work_dir, held, claim_name).unlink(missing_ok=True)
        raise
    return True


def clear_inflight(
    work_dir: Path, *, execution_id: str = "", claim_name: str = INFLIGHT_MARKER_NAME
) -> None:
    """Release the claim on *work_dir*. Belongs in a ``finally``.

    *execution_id* makes the release ownership-checked. Without it the driver's
    unconditional ``finally`` unlinked whatever marker was present -- including a
    live peer's, on any path where this execution never claimed anything.
    """
    if execution_id:
        held = read_inflight(work_dir, claim_name=claim_name)
        if held is not None and held.execution_id != execution_id:
            return
    inflight_marker_path(work_dir, claim_name=claim_name).unlink(missing_ok=True)


def inflight_expiry(
    idle_seconds: float,
    now: datetime.datetime | None = None,
    *,
    ttl_seconds: float | None = None,
) -> str:
    """Return the ``expires_at`` for a claim refreshed every *idle_seconds*.

    *idle_seconds* is the caller's *inactivity* bound -- the longest the phase
    goes silent before it is declared hung and killed -- so a claim refreshed on
    output activity (:func:`refresh_inflight`) provably outlives any real gap
    between refreshes. The grace and the floor cover teardown, setup before the
    first output line, and modest clock skew.

    *ttl_seconds* sets the lifetime itself, without the grace and the floor, for a
    claim that a timer refreshes and that is judged by its expiry only until its
    holder writes a run-log, as the process claim is.
    """
    moment = now or datetime.datetime.now(datetime.timezone.utc)
    ttl = (
        max(idle_seconds + INFLIGHT_GRACE_SECONDS, INFLIGHT_MIN_TTL_SECONDS)
        if ttl_seconds is None
        else ttl_seconds
    )
    return (moment + datetime.timedelta(seconds=ttl)).isoformat()


def new_inflight(
    *,
    execution_id: str,
    host: str,
    pid: int,
    phase: PhaseName | None,
    idle_seconds: float,
) -> InflightMarker:
    """Build a claim tolerating *idle_seconds* of silence between refreshes."""
    return InflightMarker(
        execution_id=execution_id,
        host=host,
        pid=pid,
        phase=phase,
        boot_id=current_boot_id(),
        pid_ns=current_pid_namespace(),
        started_at=now_iso(),
        expires_at=inflight_expiry(idle_seconds),
    )


def same_process(held: InflightMarker, marker: InflightMarker) -> bool:
    """Do two claims name one process: its execution id, host, pid, boot and claim time?

    Processes of one execution id follow each other, as a resume, a commit's
    restart or a takeover of a process claim does, so the execution id alone does
    not say whose claim it is. Two claims that record different pid namespaces
    name two processes, however alike the rest of them is.
    """
    return (
        held.execution_id == marker.execution_id
        and _process_digest(held) == _process_digest(marker)
        and pid_namespaces_agree(held.pid_ns, marker.pid_ns)
    )


def names_this_process(marker: InflightMarker, execution_id: str) -> bool:
    """Does *marker* name this execution id and this process?

    The process is this host's, this pid, this boot and this pid namespace. A
    marker written before boots or namespaces were recorded names none, and the
    rest of it then decides, as does a reader that cannot read its namespace.
    """
    return (
        bool(execution_id)
        and marker.execution_id == execution_id
        and marker.host == socket.gethostname()
        and marker.pid == os.getpid()
        and marker.boot_id in ("", current_boot_id())
        and pid_namespaces_agree(marker.pid_ns, current_pid_namespace())
    )


def refresh_inflight(
    work_dir: Path,
    marker: InflightMarker,
    idle_seconds: float,
    *,
    now: datetime.datetime | None = None,
    claim_name: str = INFLIGHT_MARKER_NAME,
    ttl_seconds: float | None = None,
) -> InflightMarker | None:
    """Re-stamp *marker*'s expiry while its holder is still alive and holds the claim.

    Called on the activity signal (each line the tool prints) and by a timer, so a
    live multi-hour phase keeps its claim fresh; a holder that dies stops
    refreshing and the claim self-voids ``idle_seconds`` (plus grace) after its last
    refresh. Only ``expires_at`` moves: the identity fields and the phase stay as
    the claim on disk names them.

    The claim is compared by process (:func:`same_process`). One that names
    another process is left alone and reported as ``None``: another process of the
    same execution id took the directory over, and re-stamping would steal it back.

    An absent claim is restored by an exclusive create, never by the replace of
    :func:`write_inflight`, which could land between a taker's unlink and its
    create. It is not restored while a takeover token names *marker*'s process,
    since a taker then holds or held the directory. A claim that names *marker*'s
    process is not re-stamped while such a token exists either, and one that a
    takeover replaced during the re-stamp is removed again, so a holder that
    resumed mid-refresh never undoes a takeover. A claim that exists and cannot be
    read is left as it is, and *marker* stands.

    Args:
        work_dir: The directory that holds the claim.
        marker: This process's claim.
        idle_seconds: The inactivity bound that the new expiry derives from.
        now: The current instant, for tests.
        claim_name: The claim file in *work_dir*, for a claim that is not the
            directory's own marker (:func:`process_claim_name`).
        ttl_seconds: How long the re-stamped claim lasts, in place of the lifetime
            that *idle_seconds* gives (:func:`inflight_expiry`).

    Returns:
        The claim as it now stands, or ``None`` when the directory belongs to
        another process.
    """
    expires_at = inflight_expiry(idle_seconds, now, ttl_seconds=ttl_seconds)
    held = read_inflight(work_dir, claim_name=claim_name)
    if held is None:
        if _takeover_token_path(work_dir, marker, claim_name).exists():
            return None
        restored = marker.model_copy(update={"expires_at": expires_at})
        if try_create_inflight(work_dir, restored, claim_name=claim_name):
            return restored
        held = read_inflight(work_dir, claim_name=claim_name)
    if held is None or claim_unread(held):
        return marker
    if not same_process(held, marker):
        return None
    token = _takeover_token_path(work_dir, marker, claim_name)
    if token.exists():
        return None
    refreshed = held.model_copy(update={"expires_at": expires_at})
    write_inflight(work_dir, refreshed, claim_name=claim_name)
    if token.exists():
        _withdraw_claim_of(work_dir, marker, claim_name)
        return None
    return refreshed


def _withdraw_claim_of(work_dir: Path, marker: InflightMarker, claim_name: str) -> None:
    """Remove the claim of *work_dir* while it still names *marker*'s process.

    A taker replaced the claim between a refresh's read and its write, so the write
    put the holder's claim back. The taker's next refresh restores its own.
    """
    held = read_inflight(work_dir, claim_name=claim_name)
    if held is not None and not claim_unread(held) and same_process(held, marker):
        inflight_marker_path(work_dir, claim_name=claim_name).unlink(missing_ok=True)


def process_running(pid: int) -> bool:
    """Return whether *pid* is a live process on this host.

    ``signal 0`` performs the existence and permission checks and delivers no
    signal. A process owned by another user raises ``PermissionError`` and is
    live. A pid of 0 or below names no process. A zombie has exited and is not
    live: a child stays one until its parent waits for it, as a detached driver
    does in the moment before the waiter thread of
    :func:`~mosaic.core.pipeline.graph.run.start_detached_driver` reaps it, and for
    as long as a parent that never waits lives.
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    import psutil

    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True


def process_running_since(pid: int, started_by: str) -> bool:
    """Return whether *pid* is a live process on this host that began by *started_by*.

    A process that began later reuses the pid of one that ended, as after a
    reboot. :data:`PROCESS_START_SLACK_SECONDS` is allowed between the process
    clock and the wall clock.

    Args:
        pid: The process.
        started_by: An ISO-8601 instant recorded after the process began. A
            stamp that does not parse leaves :func:`process_running` alone to
            decide.
    """
    if not process_running(pid):
        return False
    deadline = parse_instant(started_by)
    if deadline is None:
        return True
    import psutil

    try:
        began = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True
    return began <= deadline.timestamp() + PROCESS_START_SLACK_SECONDS


@functools.cache
def current_boot_id() -> str:
    """Return a name for this host's current boot, ``""`` when none can be read.

    On Linux it is the kernel's random boot id, ``linux:<uuid>``. Elsewhere it is
    the boot's start time to the second, ``boot:<epoch seconds>``, which
    :func:`boots_differ` compares with :data:`BOOT_TIME_TOLERANCE_SECONDS`. A
    process records it in its run-log, so a reader on the same host can tell that
    the host rebooted since, and that the process is gone.
    """
    try:
        text = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii")
    except OSError:
        pass
    else:
        if text.strip():
            return f"linux:{text.strip()}"
    try:
        import psutil

        return f"boot:{int(psutil.boot_time())}"
    except Exception:
        return ""


def current_pid_namespace() -> str:
    """Return this process's pid namespace, ``""`` off Linux or when unreadable.

    Two containers can share a host name and a boot, and a pid recorded in one
    names nothing in the other, so a reader checks a pid only within its own
    namespace.
    """
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def boots_differ(recorded: str, current: str) -> bool:
    """Return whether two boot names (:func:`current_boot_id`) prove a reboot.

    Args:
        recorded: The boot that a run-log recorded.
        current: The boot of the host reading it.

    Returns:
        ``False`` when either name is empty or the two are of different kinds,
        because neither proves anything then. Two ``boot:`` names differ when
        their start times are more than :data:`BOOT_TIME_TOLERANCE_SECONDS`
        apart, and two other names when they are unequal.
    """
    if not recorded or not current:
        return False
    kind, _, value = recorded.partition(":")
    current_kind, _, current_value = current.partition(":")
    if kind != current_kind:
        return False
    if kind != "boot":
        return value != current_value
    try:
        gap = abs(int(value) - int(current_value))
    except ValueError:
        return False
    return gap > BOOT_TIME_TOLERANCE_SECONDS
