"""The check that no feature step joins rows of two cameras of one entry.

A feature step joins the rows of its ``inputs`` by frame. Two cameras of an entry
count their frames and coordinates apart, so such a join pairs values that belong to
neither. A row is of the camera of the tracks that it was computed from:

- of a ``tracks`` input, the camera of the variant that the step reads, or of the op
  step that is to write it;
- of a step in ``inputs``, the cameras of its own inputs;
- of a step that a request binds or pins, the cameras of the tracks that its stored run
  and the runs behind it recorded. A tracks input of such a run read one table per
  entry. Where the run recorded variants of several cameras, the camera is that of the
  table whose digest its row recorded, and unknown when no variant holds that table.

A reference in ``params``, such as a fitted model, joins no rows. Neither does an
``after``. Tracks that record no camera are joined with any. An op reads no feature run
by row, so only feature steps are checked.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Final

from mosaic.core.entry import Entry, entry_token
from mosaic.core.pipeline.index import DriftReads
from mosaic.core.wording import and_listed

from .cameras import UNNAMED_CAMERA_SAMPLE, CameraCandidates, cameras_as_text
from .model import FeatureStepSpec, OpStepSpec, Recipe, StepRef, params_step_refs
from .topo import topological_order
from .wire import Problem

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = ["JoinedCameras"]

_SOURCE_FIELD: Final = "source_tracks_run_id"
"""The params field naming the variant that an op makes another variant from."""


@dataclass(frozen=True)
class _Brought:
    """The cameras that one input brings of an entry.

    Attributes:
        where: The place of the input in the step.
        step_id: The feature step that the input names, ``""`` for the tracks.
        cameras: The cameras, empty when none is known.
    """

    where: str
    step_id: str
    cameras: frozenset[str]

    def as_text(self) -> str:
        subject = f"step {self.step_id!r} is" if self.step_id else "its tracks are"
        return f"{subject} of {cameras_as_text(self.cameras)}"


def _union(brought: Iterable[_Brought]) -> frozenset[str]:
    return frozenset(camera for each in brought for camera in each.cameras)


@dataclass(frozen=True)
class JoinedCameras:
    """The cameras behind the rows of each step of one plan.

    Attributes:
        ds: The dataset, whose stored runs are read.
        graph: The planned steps.
        candidates: The variants of each entry.
        variants: The tracks variant that each step reads or, for an op, writes.
            ``None`` is an unpinned read, or an identity that is not resolved. A
            step that has no one variant to read is left out.
        named: The camera that each step reading media names.
        unpinned: The op steps that read the tracks naming no variant.
        served: The storage and the run of each bound or pinned step.
        targets: The entries of each step.
    """

    ds: Dataset
    graph: Recipe
    candidates: CameraCandidates
    variants: Mapping[str, str | None]
    named: Mapping[str, str]
    unpinned: frozenset[str]
    served: Mapping[str, tuple[str, str]]
    targets: Mapping[str, frozenset[Entry]]
    _found: dict[tuple[str, Entry], frozenset[str]] = field(
        default_factory=dict[tuple[str, Entry], frozenset[str]], init=False, repr=False
    )
    _stored: dict[str, dict[Entry, set[str]]] = field(
        default_factory=dict[str, dict[Entry, set[str]]], init=False, repr=False
    )

    @cached_property
    def _reads(self) -> DriftReads:
        """The index reads that the bound and pinned steps share."""
        return DriftReads(self.ds)

    def problems(self, *, skip: frozenset[str]) -> list[Problem]:
        """Return a problem per step that joins rows of several cameras of an entry.

        A step that reads such a step has one too. The problem is at the first input
        that brings a second camera.

        Args:
            skip: The steps that are not executed, or have another problem of the
                cameras of their tracks.
        """
        found: list[Problem] = []
        for step in self._may_mix():
            if step.id in skip:
                continue
            mixed: dict[Entry, list[_Brought]] = {}
            for entry in sorted(self.targets[step.id]):
                brought = self._inputs(step, entry)
                if len(_union(brought)) > 1:
                    mixed[entry] = brought
            if mixed:
                found.append(self._problem(step, mixed))
        return found

    def _may_mix(self) -> list[FeatureStepSpec]:
        """The feature steps that join two inputs, or read a step or run that may have.

        Any other step has the camera of its one input.
        """
        found: dict[str, FeatureStepSpec] = {}
        for step in topological_order(self.graph):
            if isinstance(step, FeatureStepSpec) and (
                len(step.inputs) > 1
                or any(
                    isinstance(item, StepRef)
                    and (item.step in found or item.step in self.served)
                    for item in step.inputs
                )
            ):
                found[step.id] = step
        return list(found.values())

    def _inputs(self, step: FeatureStepSpec, entry: Entry) -> list[_Brought]:
        """What each input of *step* brings of *entry*."""
        brought: list[_Brought] = []
        for position, item in enumerate(step.inputs):
            where = f"inputs[{position}]"
            if not isinstance(item, StepRef):
                brought.append(_Brought(where, "", self._tracks(step, entry)))
            # Of the runs that a step stacks, one holds the entry.
            elif entry in self.targets[item.step]:
                brought.append(_Brought(where, item.step, self.of(item.step, entry)))
        return brought

    def of(self, step_id: str, entry: Entry) -> frozenset[str]:
        """The cameras behind the rows of *step_id* for *entry*, empty when unknown."""
        key = (step_id, entry)
        if key not in self._found:
            step = self.graph.step(step_id)
            if step_id in self.served:
                self._found[key] = frozenset(self.of_served(step_id).get(entry, ()))
            elif isinstance(step, FeatureStepSpec):
                self._found[key] = _union(self._inputs(step, entry))
            else:
                self._found[key] = self._written(step, entry)
        return self._found[key]

    def of_served(self, step_id: str) -> Mapping[Entry, set[str]]:
        """The known cameras of the tracks behind the run of a bound or pinned step.

        By entry of the rows of each run in the chain that read the tracks.
        """
        if step_id not in self._stored:
            self._stored[step_id] = self._reads.run_cameras(*self.served[step_id]).named
        return self._stored[step_id]

    def _tracks(self, step: FeatureStepSpec, entry: Entry) -> frozenset[str]:
        """The camera of the tracks that *step* reads of *entry*."""
        if step.tracks is not None:
            return self.of(step.tracks.step, entry)
        if step.id not in self.variants:
            return frozenset()
        return self._read(entry, self.variants[step.id])

    def _written(self, step: OpStepSpec, entry: Entry) -> frozenset[str]:
        """The camera of the tracks that *step* wrote or is to write of *entry*."""
        variant = self.variants.get(step.id)
        if variant and self.candidates.of(entry, variant):
            return self._read(entry, variant)
        if step.id in self.named:
            return frozenset({self.named[step.id]})
        source = params_step_refs(step.params).get(_SOURCE_FIELD)
        if source is not None:
            return self.of(source.step, entry)
        given = step.params.get(_SOURCE_FIELD)
        if isinstance(given, str):
            return self._read(entry, given)
        return self._read(entry, None) if step.id in self.unpinned else frozenset()

    def _read(self, entry: Entry, variant: str | None) -> frozenset[str]:
        """The camera of the table that a read naming *variant* takes of *entry*.

        A read that has a choice between two tables is refused, so it takes none.
        """
        read = self.candidates.of(entry, variant)
        return frozenset({read[0].camera} - {""}) if len(read) == 1 else frozenset()

    def _problem(
        self, step: FeatureStepSpec, mixed: Mapping[Entry, list[_Brought]]
    ) -> Problem:
        """The problem of *step*, whose inputs are *mixed* for the given entries."""
        shown = [
            f"{entry_token(*entry)}, "
            + and_listed([each.as_text() for each in brought if each.cameras])
            for entry, brought in list(mixed.items())[:UNNAMED_CAMERA_SAMPLE]
        ]
        more = len(mixed) - len(shown)
        others = f" The same holds for {more} more." if more else ""
        brought = next(iter(mixed.values()))
        cameras = frozenset[str]()
        second = brought[-1]
        for each in brought:
            cameras |= each.cameras
            if len(cameras) > 1:
                second = each
                break
        # A remedy names a step, and the tracks are of none.
        name = second.step_id or next(
            each.step_id for each in brought if each.cameras - second.cameras
        )
        return Problem(
            step.id,
            second.where,
            f"this step joins rows of several cameras of one entry. In "
            f"{'; in '.join(shown)}.{others} {self._remedy(step, second, name)}",
        )

    def _remedy(self, step: FeatureStepSpec, second: _Brought, name: str) -> str:
        """What gives *step* the rows of one camera, *second* bringing another.

        *name* is the step that *second* names, or the one that it is joined with.
        """
        if len(second.cameras) > 1:
            if name in self.served:
                return f"Give {name!r} a run over the tracks of one camera"
            return f"Correct step {name!r}, which joins them"
        if any(not isinstance(item, StepRef) for item in step.inputs):
            if step.tracks is not None:
                return (
                    f"Let this step and the steps that it joins, such as {name!r}, "
                    f'name one tracking step in "tracks"'
                )
            return (
                f'Give the step a reference "tracks": {{"step": <id>}} to the step '
                f"that tracks for {name!r}, or let {name!r} be planned per camera, "
                f"with no bind and no reference to the tracks of one camera"
            )
        return "Let the steps that it joins read the tracks of one camera"
