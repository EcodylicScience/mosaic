"""The cameras behind the rows of each step of a plan.

A feature step joins the rows of its ``inputs`` by frame. Two cameras of an entry
count their frames and coordinates apart, so such a join pairs values that belong to
neither. A views step, one whose params hold a
:class:`~mosaic.core.pipeline.types.views.CameraViews` field, is different: it pairs
the cameras on purpose and writes rows on one frame axis, which its ``apply_views``
chose. Three questions therefore have three answers.

Some views steps write their rows on the frames of one camera, which their feature
states (:func:`~mosaic.core.pipeline._views.frame_camera`) and their run records.
Such rows, and those below them, count as of that camera in the first two questions,
so two such inputs are judged: on one camera they join, on two they do not.

**Does a step join two cameras?** The rows of any other views step bring no camera to
this question, and neither do those of a step below one, so a step that reads them has
no problem of it.

**Are the rows on one frame axis?** The rows of any other views step, and of every
step below it, are on an axis of their own. A step that joins them with rows of a
known camera would pair two moments, so it has a problem. Two such inputs are not
judged.

**Which cameras does a run cover?** (:meth:`JoinedCameras.of`.) The rows of a views
step cover the cameras that its views name, by which a cleanup compares a superseded
run with its replacement (:mod:`~.covered_cameras`).

For the first two, any other row is of the camera of the tracks that it was computed
from:

- of a ``tracks`` input, the camera of the variant that the step reads, or of the op
  step that is to write it;
- of a step in ``inputs``, the cameras of its own inputs;
- of a step that a request binds or pins, the cameras of the tracks that its stored run
  and the runs behind it recorded. A tracks input of such a run read one table per
  entry. Where the run recorded variants of several cameras, the camera is that of the
  table whose digest its row recorded, and unknown when no variant holds that table.
  A path ends at a run that records its frame camera. The rows are on the axis of a
  views step where a run over views without that record is behind the data inputs, and
  where a stacked run lost the row and the inputs that could have supplied it differ
  on its frame axis.

A reference in ``params``, such as a fitted model, joins no rows. Neither does an
``after``. Tracks that record no camera are joined with any. An op reads no feature run
by row, so only feature steps are checked.

A definition's run reference is one exception to the first of these. It hands the
step another run's table of an entry, which the definition's code may look up by
frame. The frames of that table and of the step's inputs are compared, and where
they are of different cameras the plan states a caution
(:meth:`JoinedCameras.reference_cautions`). It is no problem, because a referred
table need not be keyed by frame. A ``model`` is applied, not looked up, and is
not compared.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.entry import Entry, entry_token
from mosaic.core.pipeline.index import DriftReads, SuppliedCameras
from mosaic.core.wording import and_listed

from .cameras import UNNAMED_CAMERA_SAMPLE, CameraCandidates, cameras_as_text
from .model import (
    FeatureStepSpec,
    OpStepSpec,
    Recipe,
    StepRef,
    params_step_refs,
    referenced_step_ids,
)
from .resolve import named_views, tracks_reference_field, views_params
from .topo import topological_order
from .wire import Problem

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "JoinedCameras",
    "ReferredTable",
    "ViewSource",
    "ViewedStep",
    "viewed_sources",
]


_OVER_VIEWS: Final = "views"
"""The mark of rows on the frame axis of a views step."""

type _Rows = frozenset[str] | Literal["views"]
"""The cameras that rows bring to a join, or :data:`_OVER_VIEWS`."""


@dataclass(frozen=True)
class ViewedStep:
    """A view that a planned step writes: the run or the variant of one camera."""

    step_id: str


type ViewSource = ViewedStep | str | tuple[str, str]
"""One view of a views step: a planned step, a tracks variant of a literal mapping,
or a stored run of one as ``(storage, run_id)``."""

type ReferredTable = ViewedStep | tuple[str, str]
"""The run whose table a params field names: a planned step, or a stored run as
``(storage, run_id)``."""


def viewed_sources(step: FeatureStepSpec) -> dict[str, ViewSource]:
    """What *step*, a step that reads several cameras, reads of each camera.

    A reference that lists the cameras names the step of each, and a literal
    mapping the variant or the run. A reference to every camera names none, and
    neither does a step without views. The field is found by its type
    (:func:`~.resolve.views_params`), because a literal mapping looks like any
    other mapping.
    """
    views: dict[str, ViewSource] = {}
    references = params_step_refs(step.params)
    for field_name, value in views_params("feature", step.feature, step.params).items():
        reference = references.get(field_name)
        if reference is None:
            views.update(named_views(value))
        elif isinstance(reference.cameras, list):
            named = zip(reference.cameras, referenced_step_ids(reference), strict=True)
            views.update({camera: ViewedStep(step_id) for camera, step_id in named})
    return views


@dataclass(frozen=True)
class _Brought:
    """What one input brings of an entry.

    Attributes:
        where: The place of the input in the step.
        step_id: The feature step that the input names, ``""`` for the tracks.
        rows: The cameras, empty when none is known, or the mark of a views step
            without a frame camera.
    """

    where: str
    step_id: str
    rows: _Rows

    @property
    def over_views(self) -> bool:
        return self.rows == _OVER_VIEWS

    @property
    def cameras(self) -> frozenset[str]:
        return frozenset() if self.rows == _OVER_VIEWS else self.rows

    def as_text(self) -> str:
        if self.over_views:
            return (
                f"the rows of step {self.step_id!r} are on the frame axis of a step "
                f"that reads several cameras"
            )
        subject = f"step {self.step_id!r} is" if self.step_id else "its tracks are"
        return f"{subject} of {cameras_as_text(self.cameras)}"


def _union(brought: Iterable[_Brought]) -> frozenset[str]:
    return frozenset(camera for each in brought for camera in each.cameras)


def _listed_entries(joined: Mapping[Entry, list[_Brought]]) -> str:
    """The first entries of *joined*, each with what its inputs bring, as sentences."""
    return _first_entries(
        {
            entry: and_listed(
                [each.as_text() for each in brought if each.cameras or each.over_views]
            )
            for entry, brought in joined.items()
        }
    )


def _first_entries(said: Mapping[Entry, str]) -> str:
    """The first entries of *said*, each with what is said of it, as sentences."""
    shown = [
        f"{entry_token(*entry)}, {sentence}"
        for entry, sentence in list(said.items())[:UNNAMED_CAMERA_SAMPLE]
    ]
    more = len(said) - len(shown)
    others = f" The same holds for {more} more." if more else ""
    return f"{'; in '.join(shown)}.{others}"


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
        served: The storage and the run of each bound or pinned step.
        targets: The entries of each step.
        views: Each planned views step, with what it reads of each camera. Empty
            for one whose views the plan could not resolve.
        frame_cameras: The camera of each planned views step whose feature states on
            which camera's frames its rows are.
    """

    ds: Dataset
    graph: Recipe
    candidates: CameraCandidates
    variants: Mapping[str, str | None]
    named: Mapping[str, str]
    served: Mapping[str, tuple[str, str]]
    targets: Mapping[str, frozenset[Entry]]
    views: Mapping[str, Mapping[str, ViewSource]]
    frame_cameras: Mapping[str, str]
    _found: dict[tuple[str, Entry], frozenset[str]] = field(
        default_factory=dict[tuple[str, Entry], frozenset[str]], init=False, repr=False
    )
    _brought: dict[tuple[str, Entry], _Rows] = field(
        default_factory=dict[tuple[str, Entry], _Rows], init=False, repr=False
    )
    _stored: dict[tuple[str, str], SuppliedCameras] = field(
        default_factory=dict[tuple[str, str], SuppliedCameras], init=False, repr=False
    )

    @cached_property
    def _reads(self) -> DriftReads:
        """The index reads that the bound and pinned steps share."""
        return DriftReads(self.ds)

    def problems(self, *, skip: frozenset[str]) -> list[Problem]:
        """Return a problem per step that joins rows of an entry that do not pair.

        Those of two cameras, and those of a views step with those of one camera. The
        steps below a step that joins two cameras have the problem too. The problem
        is at the first input that brings the second camera or the second frame axis.

        Args:
            skip: The steps that are not executed, or have another problem of the
                cameras of their tracks.
        """
        found: list[Problem] = []
        for step in self._may_mix():
            if step.id in skip:
                continue
            mixed: dict[Entry, list[_Brought]] = {}
            crossed: dict[Entry, list[_Brought]] = {}
            for entry in sorted(self.targets[step.id]):
                brought = self._inputs(step, entry)
                cameras = _union(brought)
                if len(cameras) > 1:
                    mixed[entry] = brought
                elif cameras and any(each.over_views for each in brought):
                    crossed[entry] = brought
            if mixed:
                found.append(self._problem(step, mixed))
            elif crossed:
                found.append(self._axis_problem(step, crossed))
        return found

    def reference_cautions(
        self,
        references: Mapping[str, Mapping[str, ReferredTable]],
        *,
        skip: frozenset[str],
    ) -> list[Problem]:
        """Return a caution per referred table on another camera's frames.

        An entry is judged where the rows of the step and the referred table are
        both on the frames of known cameras. There is one caution for each step
        and field, at ``params.<field>``, in the order of *references*.

        Args:
            references: Per step, the run whose table each of its params fields
                names.
            skip: The steps that are not executed, or have a problem.
        """
        found: list[Problem] = []
        for step_id, fields in references.items():
            if step_id in skip:
                continue
            for field_name, source in fields.items():
                apart: dict[Entry, tuple[frozenset[str], frozenset[str]]] = {}
                for entry in sorted(self.targets[step_id]):
                    own = self._brings(step_id, entry)
                    referred = self._referred(source, entry)
                    if own == _OVER_VIEWS or referred == _OVER_VIEWS:
                        continue
                    if len(own) == 1 and referred and referred != own:
                        apart[entry] = (referred, own)
                if apart:
                    found.append(
                        self._reference_caution(step_id, field_name, source, apart)
                    )
        return found

    def _referred(self, source: ReferredTable, entry: Entry) -> _Rows:
        """What the frames of the referred table of *entry* are of."""
        if not isinstance(source, ViewedStep):
            return self._of_run(source, entry)
        # A bound or pinned run answers for every entry that it holds.
        held = entry in self.targets[source.step_id]
        if source.step_id in self.served or held:
            return self._brings(source.step_id, entry)
        return frozenset()

    def _reference_caution(
        self,
        step_id: str,
        field_name: str,
        source: ReferredTable,
        apart: Mapping[Entry, tuple[frozenset[str], frozenset[str]]],
    ) -> Problem:
        """The caution of *field_name*, for the entries whose cameras are *apart*."""
        subject = (
            f"step {source.step_id!r}"
            if isinstance(source, ViewedStep)
            else f"the run of {source[0]!r} that {field_name!r} names"
        )
        listed = _first_entries(
            {
                entry: f"{subject} is of {cameras_as_text(referred)} and this step's "
                f"inputs are of {cameras_as_text(own)}"
                for entry, (referred, own) in apart.items()
            }
        )
        _, own = next(iter(apart.values()))
        return Problem(
            step_id,
            f"params.{field_name}",
            f"{field_name!r} names a table on the frames of another camera than "
            f"this step's inputs. In {listed} Two cameras count their frames apart, "
            f"so a row looked up by frame in that table is of another moment. Give "
            f"{field_name!r} a table on the frames of {cameras_as_text(own)}, or "
            f"give the step inputs on the frames of the table. A table that is not "
            f"looked up by frame needs no change",
        )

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

    def _sources(
        self, step: FeatureStepSpec, entry: Entry
    ) -> Iterator[tuple[str, str]]:
        """Each input of *step* that holds *entry*: its place and the step it names.

        The name is ``""`` for the tracks.
        """
        for position, item in enumerate(step.inputs):
            where = f"inputs[{position}]"
            if not isinstance(item, StepRef):
                yield where, ""
            # Of the runs that a step stacks, one holds the entry.
            elif entry in self.targets[item.step]:
                yield where, item.step

    def _inputs(self, step: FeatureStepSpec, entry: Entry) -> list[_Brought]:
        """What each input of *step* brings of *entry* to its join."""
        return [
            _Brought(
                where,
                name,
                self._brings(name, entry) if name else self._tracks(step, entry),
            )
            for where, name in self._sources(step, entry)
        ]

    def _brings(self, step_id: str, entry: Entry) -> _Rows:
        """What the rows of *step_id* for *entry* bring to a step that joins them."""
        key = (step_id, entry)
        if key not in self._brought:
            self._brought[key] = self._rows_of(step_id, entry)
        return self._brought[key]

    def _rows_of(self, step_id: str, entry: Entry) -> _Rows:
        if step_id in self.served:
            return self._of_run(self.served[step_id], entry)
        if step_id in self.frame_cameras:
            return frozenset({self.frame_cameras[step_id]})
        if step_id in self.views:
            return _OVER_VIEWS
        step = self.graph.step(step_id)
        if not isinstance(step, FeatureStepSpec):
            return self._written(step, entry)
        brought = self._inputs(step, entry)
        if any(each.over_views for each in brought):
            return _OVER_VIEWS
        return _union(brought)

    def _of_run(self, run: tuple[str, str], entry: Entry) -> _Rows:
        """What the rows of the stored *run* for *entry* bring."""
        supplied = self._supplied(run)
        if entry in supplied.over_views:
            return _OVER_VIEWS
        return frozenset(supplied.frame_cameras.get(entry, ()))

    def of(self, step_id: str, entry: Entry) -> frozenset[str]:
        """The cameras that the rows of *step_id* cover for *entry*, empty when unknown.

        Those of the tracks behind them, and for a views step and the steps below it
        those of every view.
        """
        key = (step_id, entry)
        if key not in self._found:
            self._found[key] = self._covered(step_id, entry)
        return self._found[key]

    def _covered(self, step_id: str, entry: Entry) -> frozenset[str]:
        if step_id in self.served:
            return frozenset(self.of_served(step_id).get(entry, ()))
        if step_id in self.views:
            found = frozenset[str]()
            for source in self.views[step_id].values():
                found |= self._viewed(source, entry)
            return found
        step = self.graph.step(step_id)
        if not isinstance(step, FeatureStepSpec):
            return self._written(step, entry)
        found = frozenset[str]()
        for _, name in self._sources(step, entry):
            found |= self.of(name, entry) if name else self._tracks(step, entry)
        return found

    def _viewed(self, source: ViewSource, entry: Entry) -> frozenset[str]:
        """The cameras that one view of a views step reads of *entry*."""
        if isinstance(source, ViewedStep):
            held = entry in self.targets[source.step_id]
            return self.of(source.step_id, entry) if held else frozenset()
        if isinstance(source, str):
            return self._read(entry, source)
        return frozenset(self._supplied(source).named.get(entry, ()))

    def of_served(self, step_id: str) -> Mapping[Entry, set[str]]:
        """The known cameras of the tracks behind the run of a bound or pinned step.

        By entry of the rows of each run in the chain that read the tracks, or that
        read several cameras.
        """
        return self._supplied(self.served[step_id]).named

    def _supplied(self, run: tuple[str, str]) -> SuppliedCameras:
        """What :meth:`~.index.DriftReads.run_cameras` says of *run*, read once."""
        if run not in self._stored:
            self._stored[run] = self._reads.run_cameras(*run)
        return self._stored[run]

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
        field_name = tracks_reference_field(step.kind)
        source = params_step_refs(step.params).get(field_name)
        if source is not None:
            return self.of(source.step, entry)
        given = step.params.get(field_name)
        return self._read(entry, given) if isinstance(given, str) else frozenset()

    def _read(self, entry: Entry, variant: str | None) -> frozenset[str]:
        """The camera of the table that a read naming *variant* takes of *entry*.

        A read that has a choice between two tables is refused, so it takes none.
        """
        read = self.candidates.of(entry, variant)
        return frozenset({read[0].camera} - {""}) if len(read) == 1 else frozenset()

    def _axis_problem(
        self, step: FeatureStepSpec, crossed: Mapping[Entry, list[_Brought]]
    ) -> Problem:
        """The problem of *step*, which joins two frame axes for the given entries."""
        brought = next(iter(crossed.values()))
        of_views = next(i for i, each in enumerate(brought) if each.over_views)
        of_camera = next(i for i, each in enumerate(brought) if each.cameras)
        return Problem(
            step.id,
            brought[max(of_views, of_camera)].where,
            f"this step joins rows on different frame axes. In "
            f"{_listed_entries(crossed)} The join would pair rows of different "
            f"moments by their frame number. Give the step that reads several "
            f"cameras every camera's rows, and read its output alone",
        )

    def _problem(
        self, step: FeatureStepSpec, mixed: Mapping[Entry, list[_Brought]]
    ) -> Problem:
        """The problem of *step*, whose inputs are *mixed* for the given entries."""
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
            f"{_listed_entries(mixed)} {self._remedy(step, second, name)}",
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
