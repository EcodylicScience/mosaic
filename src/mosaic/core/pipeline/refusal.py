"""A refusal: a failure that names which of a closed set of reasons it is.

**A refusal is not a new terminal status.** It is an ordinary failure carrying a
reason: the exit code is :data:`REFUSED_EXIT_CODE`, the run-log status stays
``failed``, and the reason is recorded in ``error_json``. Adding a status would
mean adding a member to ``runlog.TERMINAL_STATUSES``, which three repositories
read and mosaic-api's sweeper reaps, the same reason ``partial`` was kept out of
it.

An error declares itself a refusal by subclassing :class:`Refusal`, from any
module. :func:`~mosaic.core.pipeline.job.job_context` then records the refusal's
``error_json`` for its attempt instead of a traceback, and ``mosaic run``,
``mosaic track`` and ``mosaic pipeline run`` exit with :data:`REFUSED_EXIT_CODE`.

A refusal is the ``refused`` kind of
:class:`~mosaic.core.pipeline.error_kind.ClassifiedError`, and the only one.

The module is a leaf. The run-log recorder and the pipeline graph both read it,
and it imports neither.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from .error_kind import ClassifiedError, ErrorKind

if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = [
    "REFUSED_EXIT_CODE",
    "Refusal",
    "RefusalReason",
    "StepRefused",
    "ToolUnavailable",
]

REFUSED_EXIT_CODE: Final = 65
"""The exit code of an attempt that a refusal ended.

A refusal usually comes before any work, but not always. A tracker refuses a
file's codec when it reaches that entry, so earlier entries of the same run may
already be published. An inference op refuses one before any entry runs.

Reserved so a driver can tell a refusal from a crash without parsing anything,
and chosen from the codes that ``terminal_status_for_exit`` maps to ``failed``:
not zero, not the cooperative-cancel code, not negative. The ledger row therefore
reads ``failed``, with the reason beside it in ``error_json``.
"""

type RefusalReason = Literal[
    "coverage_shortfall",
    "upstream_empty",
    "schema_family_mismatch",
    "variant_mismatch",
    "version_moved",
    "parent_unrecorded",
    "recipe_missing",
    "digest_mismatch",
    "recipe_refused",
    "recipe_invalid",
    "undecodable_codec",
    "gpu_card_not_leased",
    "variant_ambiguous",
    "pin_unknown_step",
    "pin_not_fitted",
    "pin_run_missing",
    "pin_run_unfinished",
    "apply_request_missing",
    "apply_request_unfinished",
    "apply_step_changed",
    "apply_tracks_changed",
    "tool_unavailable",
    "run_root_held",
    "subset_refused",
    "link_unreachable",
    "linked_fit_drifted",
    "rows_not_visible",
    "tasks_missing",
    "rows_uncommitted",
    "batch_committed",
    "parent_uncommitted",
    "execution_running",
    "expected_entries_differ",
    "expected_entries_missing",
    "index_unverified",
    "camera_required",
    "camera_absent",
    "camera_unknown",
    "calibration_mismatch",
    "clock_missing",
    "view_missing",
]
"""The reasons a :class:`Refusal` can name. A closed set on purpose.

It crosses two repository boundaries as the ``reason`` field of ``error_json``,
so a new member is a wire addition rather than a local choice, and a free-text
reason would be one nobody downstream can branch on.

Most are a pipeline step declining before it runs. ``recipe_refused`` is a step
whose own re-plan finds a problem that the dataset gained after submit, such as a
frame rate removed from under a time filter; its ``problems`` detail has the
shape that a refused submission lists. ``recipe_invalid`` is a request whose saved
recipe no longer validates, as when an upgrade tightened a feature's params after
the request was submitted: every step of the request meets it, and its ``problems``
detail has the same shape. ``undecodable_codec`` is a
tracker's or an inference op's refusal to hand its tool a file whose codec the
tool's environment does not decode, inside a step or in a run outside any
pipeline. A tracker raises it when it reaches that entry, and an inference op
before any entry runs. ``gpu_card_not_leased`` is a step that was leased one GPU
card and whose ``device`` names another, or several; a leased step sees one card,
which index ``0`` names. ``variant_ambiguous`` is a request whose feature step
reads the tracks with neither a ``tracks`` reference nor the request's
``tracks_run_id``, over a dataset where an entry holds two variants, or whose
feature step reads the labels of a kind with no variant in the request's
``labels_run_ids`` while an entry holds two labeled variants of it. The
``pin_`` reasons refuse a ``Request.pins`` entry: a key naming no feature step
of the recipe (``pin_unknown_step``), a step that does not fit over its scope
(``pin_not_fitted``), and a run its storage's index lacks
(``pin_run_missing``) or that has not finished (``pin_run_unfinished``). The
``apply_`` reasons refuse a ``Request.applies_request_id``: a named request the
dataset does not hold or that does not read (``apply_request_missing``), one
that has not finished (``apply_request_unfinished``), a locked step that differs
from the named request's recipe or that it lacks, or one over every camera of a
step whose cameras are not those that the named request recorded
(``apply_step_changed``), and a tracks variant other than the one the named request read
(``apply_tracks_changed``). ``tool_unavailable`` is a step whose worker lacks the
tool that the step runs: its ``tool`` detail names the tool, and its ``cause`` is
``license`` when the tool's license is not accepted there and ``environment``
when the tool is not installed or cannot be started. ``run_root_held`` is an op
whose run root another execution's live claim holds; the ``holder_`` detail
names that execution, its host and pid, and when its claim expires.
``subset_refused`` is a step that will not run a probe or a named subset of its
entries under an attempt of its own; its ``cause`` is ``scope_dependent`` for a
step whose run id covers its set of entries, so a subset would be another run,
``op_step`` for an op step, ``stand_in`` for a step the request binds or pins to a
run, which it serves rather than computes, ``unread`` for a step that no step which runs
reads, because every step below it is bound, and ``outside_target`` for a named
entry that is not among the step's entries. ``link_unreachable`` is an op that
needs the answer of a linked dataset that cannot be read: a training whose run
no reachable dataset finished while a link that provides models is offline. Its
``links`` detail lists each unreachable link by ``id`` and ``provides``. The
attempt may be retried once the link opens, and no training output was written for
it. ``linked_fit_drifted`` is a run of a fit that a linked dataset holds, whose
inputs have changed in the reading dataset; its detail names the ``link_id``,
counts the ``moved`` and ``dropped`` entries and lists the ``refitted`` fields.
Nothing is written under either dataset. ``rows_not_visible`` is the commit of a
batch whose attempts did not show everything their commit needs within the
visibility limit: its ``attempts`` detail names the attempts still pending. The
commit that applied the rest stands, and a commit placed again continues.
``tasks_missing`` is the commit of an array whose tasks the rows files name, when
some task had no attempt that ended on its own within the visibility limit: its
``tasks`` detail lists their indexes. The commit applied nothing, and the same
command run again, after the missing tasks were run under the batch, continues.
``rows_uncommitted`` is the commit that an attempt ran over its own rows at its end
and that failed: its ``cause`` detail names the error and its ``attempt`` detail the
attempt whose rows stayed in their rows file. The attempt itself ended as its
computation ended, and ``mosaic runs commit`` of the same batch and attempt commits
the rows. ``batch_committed`` is a commit of a batch whose commit already finished,
asked for an attempt, or for an array's tasks, whose rows file no generation record
names: its ``batch`` detail names the batch, its ``attempts`` detail the attempts and
its ``files`` detail their rows files. A finished commit is final and nothing was
written. The work of those attempts is run again under a new batch, and ``mosaic runs
commit --leave-out`` records their files as left out. ``parent_uncommitted`` is a step
that runs after a batch of attempts (``MOSAIC_AFTER_BATCHES``, ``mosaic run
--after-batch``) whose commit did not finish, whose generation of an index this host
does not see within the visibility limit, or whose renamed runs cannot be resolved.
Its ``batch`` detail names the batch and its ``state`` detail is ``pending``,
``failed``, ``given_up``, ``not_visible``, ``regressed`` or
``rename_history_unreadable``. ``not_visible`` and ``regressed`` carry the ``index``,
the ``generation`` and the ``digest`` the file held. ``regressed`` is an index that
held an older generation for the limit, which ``mosaic runs commit --repair INDEX``
publishes again. ``rename_history_unreadable`` is a commit that names runs of an index
whose ids ``mosaic reconcile`` renames, while the file that records the renames cannot
be read, and it carries the ``path`` of that file. The step computed nothing, and runs
again once the commit has finished, the index shows it and the file reads.
``execution_running`` is an attempt of an execution id whose process claim another live
process holds, after the attempt waited the liveness window for it: its ``execution_id``
detail names the id and its ``holder_host`` and ``holder_pid`` details the process. The
attempt wrote nothing, not even a run-log line, so the run-log of the id stays the live
process's. ``expected_entries_differ`` is a writer of a batch's definition (``mosaic
runs expect``) whose batch already holds a record of other entries: its ``batch`` detail
names the batch. The record stays as it was, and the writer's entries are not recorded.
``expected_entries_missing`` is the commit of a batch that owes a record of its expected
entries and holds none, which is every batch but one named for its only attempt: its
``batch`` detail names the batch. Nothing was applied, and the commit runs again once
``mosaic runs expect`` has written the record. ``index_unverified`` is a sizing verb
(``mosaic pipeline input-size`` or ``settle``) whose index or sidecar showed no
acceptable generation record within the visibility limit: its ``index`` detail names
the file from the dataset root, ``digest`` the digest of the bytes it held, ``state``
is ``unmatched`` or ``regressed``, and ``command`` is the
``mosaic runs commit --accept-current`` or ``--repair`` command that takes the file
up. ``digest`` and ``command`` are null for a file that could not be opened. The verb
wrote nothing. ``camera_required`` is an entry of several cameras that a
tracker or an ``infer-*`` op reads with no ``camera`` parameter set, and
``camera_absent`` an entry that lacks the camera the parameter names, where the run's
scope names the entry. A step that places coordinates on video refuses an entry of
several cameras with ``camera_unknown`` when no single camera is known for the
coordinates: none is recorded, or its inputs come from more than one. It refuses with
``camera_absent`` when the media index no longer lists the camera of the coordinates.
Each of the three is one entry's failure, not the run's: its ``group``, ``sequence``,
``cameras`` (sorted) and ``camera`` details name the entry, its cameras and, for
``camera_absent``, the camera that the entry lacks. ``camera`` is ``""`` for the
other two. ``clock_missing`` is an entry, or a camera of it, without a current
clock: none was built, or its media, first frame, declaration or payload changed
since, or other clock rules built it. It is also a camera that the entry does not
have, as after a rename, which no build adds, so the message says what to do
instead. It is one entry's failure, and its ``group``, ``sequence`` and ``camera``
details name the entry and the camera.

``calibration_mismatch`` is a camera calibration that does not fit what it is used
with: its image size differs from that of the media, or the cameras of one entry
come from more than one calibration. The ``detail`` of a size difference has
``group`` and ``sequence``, those of the recording, ``camera``,
``calibration_size`` and ``media_size``, each size as ``[width, height]``. That of
mixed calibrations has ``group`` and ``sequence``, those of the entry, and
``keys``, which maps each camera to the ``[group, sequence]`` that its calibration
is stored under.

``view_missing`` is an entry that lacks a table for a camera that the views of a
feature name (``CameraViews``). It is one entry's failure, not the run's.

Not every error that declines work is a :class:`Refusal`. The rest exit 1 and
name no reason: among them a tracker's refusal of an entry's media before its
tool runs, such as a missing join or a clip without an identity, and a model
reference that does not resolve (``ModelReferenceRefusedError``).
"""


class Refusal(ClassifiedError):
    """An error that is a refusal, and names which one.

    Subclassed by every error a caller should read as a refusal rather than a
    crash. A subclass keeps whatever other base its callers catch it by.

    Attributes:
        reason: Which refusal this is.
        step_id: The step that refused, or ``""`` when the refusal does not know
            it: raised outside a pipeline, or below the step that ran it.
        detail: The numbers or names that make the reason actionable. JSON, so
            the run-log records it unchanged.
    """

    error_kind: ClassVar[ErrorKind] = "refused"

    def __init__(
        self,
        message: str,
        *,
        reason: RefusalReason,
        step_id: str = "",
        detail: Mapping[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason: RefusalReason = reason
        self.step_id: str = step_id
        self.detail: dict[str, JsonValue] = dict(detail or {})

    def error_reason(self) -> str:
        """Return :attr:`reason`."""
        return self.reason

    def error_step(self) -> str | None:
        """Return :attr:`step_id`, or ``None`` when the refusal does not know it."""
        return self.step_id or None

    def error_detail(self) -> dict[str, JsonValue] | None:
        """Return a copy of :attr:`detail`, or ``None`` when it is empty."""
        return dict(self.detail) or None

    def error_json(self, step_id: str = "") -> str:
        """Return the refusal as the ``error_json`` blob that a ledger row records.

        Args:
            step_id: The step to name when the refusal does not name its own.

        Returns:
            ``reason``, ``step`` and ``message``, then the detail, as JSON text.
        """
        payload: dict[str, JsonValue] = {
            "reason": self.reason,
            "step": self.step_id or step_id,
            "message": str(self),
            **self.detail,
        }
        return json.dumps(payload)


class StepRefused(Refusal, RuntimeError):
    """A step declined to run, and said why.

    Always names its step, unlike a :class:`Refusal` raised below one.
    """

    def __init__(
        self,
        reason: RefusalReason,
        step_id: str,
        message: str,
        detail: dict[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(message, reason=reason, step_id=step_id, detail=detail)


class ToolUnavailable(Refusal):
    """The worker that runs a step lacks the tool the step needs.

    Attributes:
        tool: The tool by the name its feature declares.
        cause: ``license`` when the tool's license is not accepted here, else
            ``environment``.
    """

    def __init__(
        self, tool: str, cause: Literal["license", "environment"], message: str
    ) -> None:
        super().__init__(
            message,
            reason="tool_unavailable",
            detail={"tool": tool, "cause": cause},
        )
        self.tool: str = tool
        self.cause: Literal["license", "environment"] = cause
