"""What a source scan or a CSV import drops or cannot place, as findings.

A scan that finds nothing in a source is indistinguishable from a scan of an
empty source unless it says why. The import of sequence tags reports the rows of
its CSV that name no entry the same way. :class:`ScanFinding` names the source and the
problem. :class:`FindingLog` prints each finding on stderr as it is made and
keeps it, so ``mosaic scan --json`` and the MCP's ``manage_dataset`` return what
stderr alone would not carry to an agent.

Imports pydantic, :mod:`mosaic.core.strict_model` and the standard library only, so
the agent tool contract can declare a field over :class:`ScanFinding`. The kind is
spelled here once, because :mod:`mosaic.core.manifest` loads pandas.
"""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .strict_model import StrictModel

__all__ = [
    "MISSED_SAMPLE",
    "FindingKind",
    "FindingLog",
    "RawKind",
    "ScanFinding",
    "ScanProblem",
    "SourceAbsence",
    "absence_finding",
    "merged",
    "missing_path_finding",
    "source_absence",
]

MISSED_SAMPLE = 5
"""How many of a source's skipped paths a ``..._missed`` finding names."""

FindingKind = Literal["media", "tracks", "labels"]
"""The raw root a source feeds, as ``mosaic.core.manifest.SourceKind`` spells it."""

type RawKind = Literal["tracks", "labels"]
"""The kinds of source that feed a raw index, ``tracks_raw`` and ``labels_raw``."""

ScanProblem = Literal[
    "path_missing",
    "listed_file_missing",
    "listed_file_skipped",
    "group_pattern_unmatched",
    "group_path_pattern_unmatched",
    "group_pattern_missed",
    "sequence_path_pattern_unmatched",
    "sequence_path_pattern_missed",
    "row_unmatched",
    "identity_kept",
    "kept_with_outputs",
    "file_left_out",
    "camera_named",
    "camera_unnamed",
    "entry_pattern_missed",
    "entry_pattern_unmatched",
    "calibration_unmatched",
    "clock_failed",
    "file_moved",
    "entry_also_kept",
]
"""Why a source's files were dropped, kept or renamed, or a row names no entry.

``path_missing``: the source's directory does not exist, is a link to one that does
not, contains nothing while the index has rows of the source, or cannot be listed
(a source of listed files is there while one of them exists).
``listed_file_missing``: a file source lists a file that is not there.
``listed_file_skipped``: a file source lists a file that a rule skips, such as a
resource fork. ``group_pattern_missed``: the source declares a group pattern that
some of its files miss, and a missed file is skipped, not indexed.
``group_pattern_unmatched`` and ``group_path_pattern_unmatched``: the pattern
missed every file, so no file is indexed, and the source reports no
``group_pattern_missed``. ``sequence_path_pattern_missed``: the source declares a
sequence path pattern that some of its files miss, and a missed file is skipped,
not indexed. ``sequence_path_pattern_unmatched``: the pattern missed every file
and no file is indexed. The source reports no ``sequence_path_pattern_missed``,
and a group pattern is asked of no file. A group pattern is judged over the files
the sequence pattern named.
``row_unmatched``: a row of a CSV the dataset imports
names no entry.

The next five are about imgstores without a sync uuid, the media that joins them, and
the plain videos of a source with an ``entry_pattern``.
``identity_kept``: rows keep the entry and the camera that the index has, where a scan
with ``reassign=True`` would give another. A scan with ``reassign=True`` reports it for
videos that it added behind clips that come after them in natural order.
``kept_with_outputs``: a scan with ``reassign=True`` left rows as they were, because
outputs name their entry or camera, or could not be listed. ``file_left_out``: a new
file was not indexed, or an indexed one was not moved. A store without a camera keeps
its entry, and the two would be clips of one camera, or the other videos of the file's
entry are indexed elsewhere.
``camera_named``: a store that had no camera took one, its serial or the camera that a
scope states, because its entry has other media. The message says what becomes of
tracks that name no camera.
``camera_unnamed``: a store or a video without a camera is in an entry beside a named
camera, reported on each scan while that lasts.

``entry_pattern_missed``: the ``entry_pattern`` of a media source misses some of its
videos. A missed video is not indexed, and one that the index has keeps its row. The
message counts those, and names the ones that could not be read and keep their
measurement. ``entry_pattern_unmatched``: the pattern misses every video of the source,
which reports no ``entry_pattern_missed``. Its message counts and names the same.

``calibration_unmatched``: a camera of a stored camera calibration is not among
the media of its recording. A media scan compares them after it has written its
rows. The comparison leaves rows and files unchanged.
``clock_failed``: the media of an entry is indexed and its clocks are not built.

``file_moved``: a media scan dropped a row whose file is gone and indexed its
content at a new path, in the same entry and camera. The new row took the cells
that only the old one held, and the message names both paths. The row was one of
an absent source or of one that ``only`` left out, or its ``cm_per_pixel`` differs from the one the new row
keeps. Other moves are not noted. ``entry_also_kept``: a new labels file names the entry and the format of a
row of an absent source. A new tracks file of a format that merges several files
per sequence does so beside such a row whose file is gone. Both rows stay.
"""


class ScanFinding(StrictModel):
    """One thing a scan or a CSV import dropped, could not place, or left as it was.

    Attributes:
        kind: Which raw root the source feeds. A sequence tag import reports
            ``labels``.
        source: The source's id, or the CSV's file name for a sequence tag import.
            For ``clock_failed`` it can be a source that ``only`` left out, and it is
            ``""`` when the source of the entry is unknown.
        problem: What happened.
        message: The problem, for a person.
        path: The path it concerns, when it concerns one.
        pattern: The pattern it concerns, when it concerns one.
        line: The line of the file it concerns, counting the header as line 1,
            when it concerns one.
        count: How many files it concerns, when it counts them.
        sample: Up to ``MISSED_SAMPLE`` of those files' paths, in scan order.
    """

    kind: FindingKind
    source: str
    problem: ScanProblem
    message: str
    path: str | None = None
    pattern: str | None = None
    line: int | None = None
    count: int | None = None
    sample: tuple[str, ...] = ()


type AbsenceState = Literal["missing", "dangling", "empty", "unlistable"]


@dataclass(frozen=True, slots=True)
class SourceAbsence:
    """Why a source's path gives a scan nothing to replace its rows with.

    Attributes:
        path: The source's resolved path.
        state: ``missing``, ``dangling`` (a link to a path that does not exist),
            ``empty`` (a folder that contains nothing at all) or ``unlistable``.
        reason: The system's reason, for ``unlistable``.
    """

    path: Path
    state: AbsenceState
    reason: str = ""

    @property
    def description(self) -> str:
        """What the path is, to follow it in a sentence."""
        match self.state:
            case "missing":
                return "is missing"
            case "dangling":
                return "is a link to a path that does not exist"
            case "empty":
                return "is an empty folder"
            case "unlistable":
                return f"cannot be listed ({self.reason})"


def source_absence(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
    """Return why the source at *path* is absent, or ``None`` when it is there.

    A source is absent when its path does not exist, is a link to one that does
    not, is a folder that contains nothing at all, or cannot be listed. A share
    that is not mounted leaves one of these. A source of *listed* files whose
    folder cannot be listed is there while one of those files exists.
    """
    try:
        if not path.exists():
            return SourceAbsence(path, _missing_state(path))
        if not path.is_dir():
            return None
        with os.scandir(path) as entries:
            empty = next(entries, None) is None
    except OSError as error:
        if any(os.path.exists(path / entry) for entry in listed):
            return None
        return SourceAbsence(path, "unlistable", error.strerror or str(error))
    return SourceAbsence(path, "empty") if empty else None


def _missing_state(path: Path) -> AbsenceState:
    return "dangling" if path.is_symlink() else "missing"


def absence_finding(
    kind: FindingKind,
    source: str,
    absence: SourceAbsence,
    *,
    series: bool = False,
    pruned: bool = False,
) -> ScanFinding:
    """The finding for a source that is absent.

    *series* marks a label series source. No scan prunes the rows of a series, so
    its message names the removal of the source instead. *pruned* marks a scan
    with ``prune_unsourced``, which drops the rows of the source, except those of
    a series.
    """
    match absence.state:
        case "missing":
            what, until = "does not exist", "the path returns"
        case "dangling":
            what, until = absence.description, "the path returns"
        case "empty":
            what, until = absence.description, "the files return"
        case "unlistable":
            what, until = absence.description, "the folder can be listed"
    mounted = ". A share may not be mounted" if absence.state == "empty" else ""
    if series:
        remove = f"mosaic sources remove --kind {kind} --id {shlex.quote(source)}"
        dropped = (
            f". A label series is never pruned as unsourced: `{remove} --drop-rows` "
            "undeclares the source and drops them"
        )
        rows = f"Its indexed rows are kept until {until}{dropped}"
    elif pruned:
        rows = "A scan with --prune-unsourced drops its indexed rows"
    else:
        excepted, dropped_rows = "", "them"
        if kind == "media":
            excepted = (
                ", except the row of a file that a media scan finds at a new path "
                "(`file_moved`)"
            )
            dropped_rows = "the kept ones"
        rows = (
            f"Its indexed rows are kept until {until}{excepted}. "
            f"`mosaic scan --kind {kind} --prune-unsourced` "
            f"drops {dropped_rows}, with every other row of that kind that no present "
            "source claims"
        )
    return ScanFinding(
        kind=kind,
        source=source,
        problem="path_missing",
        message=f"{absence.path} {what}, so the source scans no files{mounted}. {rows}",
        path=str(absence.path),
    )


def missing_path_finding(
    kind: FindingKind, source: str, resolved: Path, *, series: bool = False
) -> ScanFinding | None:
    """The finding for a source whose path is *resolved*, or ``None`` when it exists.

    A link whose target is gone is missing: ``exists`` follows it. A folder that
    is empty or cannot be listed exists (see :func:`source_absence`). *series* is
    as for :func:`absence_finding`.
    """
    if resolved.exists():
        return None
    absence = SourceAbsence(resolved, _missing_state(resolved))
    return absence_finding(kind, source, absence, series=series)


@dataclass
class FindingLog:
    """The findings of one source's scan, printed on stderr as they are made.

    Attributes:
        kind: Which raw root the source feeds.
        source: The source's id, or ``""`` for a scan of no declared source.
        findings: What has been reported so far, in order.
    """

    kind: FindingKind
    source: str
    findings: list[ScanFinding] = field(default_factory=list[ScanFinding])

    def add(self, finding: ScanFinding) -> None:
        """Record *finding* and print it."""
        self.findings.append(finding)
        subject = (
            f"{finding.kind} source {finding.source!r}"
            if finding.source
            else f"{finding.kind} scan"
        )
        print(f"[WARN] {subject}: {finding.message}", file=sys.stderr)

    def report(
        self,
        problem: ScanProblem,
        message: str,
        *,
        path: Path | None = None,
        pattern: str | None = None,
        line: int | None = None,
        count: int | None = None,
        sample: Sequence[Path] = (),
    ) -> None:
        """Make a finding of this source's, and record and print it."""
        self.add(
            ScanFinding(
                kind=self.kind,
                source=self.source,
                problem=problem,
                message=message,
                path=None if path is None else str(path),
                pattern=pattern,
                line=line,
                count=count,
                sample=tuple(str(item) for item in sample),
            )
        )


def merged(logs: Sequence[FindingLog]) -> tuple[ScanFinding, ...]:
    """The findings of every log in *logs*, in order."""
    return tuple(finding for log in logs for finding in log.findings)
