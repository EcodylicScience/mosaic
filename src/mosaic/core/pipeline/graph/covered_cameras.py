"""Whether a replacement covers the entries of a stored run for the camera it is of.

The steps that a plan has for the cameras of one step write to one storage, and their
runs name the same entries. A run of one camera replaces nothing of another, so a run
is compared by ``(entry, camera)`` with what replaces it. The camera is that of the
tracks behind the rows: of a stored run as it recorded them
(:meth:`~mosaic.core.pipeline.index.DriftReads.run_cameras`), of a planned step as the
plan reads them (:class:`~.joined_cameras.JoinedCameras`). The rows of a step that reads
several cameras, and of the steps below it, are of every camera that its views name, on
either side.

An entry that has one camera is covered whatever either side records. Of an entry that
has several, tracks of unknown camera are covered by nothing, because which data the
replacement lacks cannot be told.

The module imports the standard library alone, as :mod:`~.cleanup` does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

from mosaic.core.entry import Entry

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

    from ..index import DriftReads, SuppliedCameras
    from .plan import Plan

__all__ = ["CoveredCameras", "Replacement"]


@dataclass(slots=True)
class Replacement:
    """What stands in one storage for the runs that it replaces.

    Attributes:
        steps: Each planned step of the storage, with its plan and its entries.
        runs: Each stored run that such a step expects, as ``(storage, run_id)``, with
            the entries of its rows.
    """

    steps: list[tuple[Plan, str, frozenset[Entry]]] = field(
        default_factory=list["tuple[Plan, str, frozenset[Entry]]"]
    )
    runs: list[tuple[tuple[str, str], frozenset[Entry]]] = field(
        default_factory=list[tuple[tuple[str, str], frozenset[Entry]]]
    )


class CoveredCameras:
    """The cameras behind the runs and the steps that one judging compares.

    Reads the indexes on first use and keeps what it read.

    Args:
        ds: The dataset. Never written to.
    """

    def __init__(self, ds: Dataset) -> None:
        from ..index import DriftReads

        self._ds: Dataset = ds
        self._reads: DriftReads = DriftReads(ds)
        self._supplied: dict[tuple[str, str], SuppliedCameras] = {}

    @cached_property
    def _filmed(self) -> Mapping[Entry, tuple[str, ...]]:
        """The cameras that the media index lists of each entry."""
        from ..entry_cameras import indexed_cameras

        return indexed_cameras(self._ds)

    @cached_property
    def _tracked(self) -> Mapping[Entry, set[str]]:
        """The cameras that the tracks of each entry name."""
        from ..tracks_index import tracks_rows

        frame = tracks_rows(self._ds)
        variants = () if frame.empty else frame["run_id"].astype(str).unique()
        return self._reads.tracks_camera_names(variants)

    def lacking(
        self, run: tuple[str, str], entries: Iterable[Entry], by: Replacement
    ) -> str:
        """Say what of stored *run* its replacement *by* lacks, ``""`` for nothing.

        Args:
            run: The ``(storage, run_id)`` of the run.
            entries: The entries of its rows or of its fit, each covered by *by* for
                some camera. One of a fit that the run holds no row of has an unknown
                camera.
            by: What replaces it.
        """
        from .cameras import cameras_as_text

        missing: dict[Entry, frozenset[str]] = {}
        for entry in entries:
            cameras = self._of_run(run, entry)
            covered = self._of_replacement(by, entry)
            if self._has_several(entry, cameras | covered):
                lacked = cameras & {""} or cameras - covered
                if lacked:
                    missing[entry] = lacked
        if not missing:
            return ""
        named = {entry: names for entry, names in missing.items() if "" not in names}
        listed = named or missing
        count = f"{len(listed)} {'entry' if len(listed) == 1 else 'entries'}"
        if named:
            return (
                f"{cameras_as_text(frozenset[str]().union(*named.values()))} of "
                f"{count}, which its replacement does not cover"
            )
        return (
            f"{count} of several cameras from tracks of unknown camera, which its "
            f"replacement may not cover"
        )

    def _has_several(self, entry: Entry, known: frozenset[str]) -> bool:
        """Whether *entry* has several cameras, of which *known* are some."""
        filmed = self._filmed.get(entry, ())
        named = known.union(filmed, self._tracked.get(entry, ())) - {""}
        return len(filmed) > 1 or len(named) > 1

    def _of_replacement(self, by: Replacement, entry: Entry) -> frozenset[str]:
        """The cameras that *by* covers *entry* for, with ``""`` or none for unknown."""
        found: set[str] = set()
        for plan, step_id, entries in by.steps:
            if entry in entries:
                found |= plan.row_cameras(step_id, entry)
        for run, entries in by.runs:
            if entry in entries:
                found |= self._of_run(run, entry)
        return frozenset(found)

    def _of_run(self, run: tuple[str, str], entry: Entry) -> frozenset[str]:
        """The cameras behind the row of stored *run*, a blank one where one is unknown."""
        if run not in self._supplied:
            self._supplied[run] = self._reads.run_cameras(*run)
        supplied = self._supplied[run]
        named = supplied.named.get(entry, set[str]())
        if named and entry not in supplied.unknown:
            return frozenset(named)
        return frozenset(named | {""})
