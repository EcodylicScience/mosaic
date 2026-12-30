"""Which steps of a recipe a plan expands per camera, and over which entries.

An op step that reads media with no camera set reads one camera of an entry. Over an
entry of several cameras a plan therefore replaces the step by one copy per camera,
``<step>@<camera>``, and every step that reads such a step is replaced with it, camera
for camera. The step itself, called bare here, keeps the entries of one camera. A
feature step that reads the tracks and names no variant expands likewise where its
entries hold one variant per camera, all of one recipe, and each copy is pinned to the
variant of its camera (:func:`camera_variants`). A step whose ``CameraViews`` field names
a step with ``cameras`` reads those copies and does not expand: it runs once over all of
them, and a step that reads it entry by entry covers its entries
(:func:`view_entry_sources`). The recipe document does not change:
:class:`CameraExpansion` holds an in-memory recipe of the planned steps, whose
references name planned ids.

The cameras of an expansion come from the media index for a new plan
(:func:`camera_expansion`), and from the planned ids for a submitted request
(:func:`recorded_expansion`). :func:`expansion_targets` gives the entries of each
planned id. A scope that names cameras narrows a new plan and the entries of each id
to them, :func:`unlisted_camera_problems` reports a camera that no entry lists,
:func:`unread_camera_problems` a step whose own camera the scope leaves out,
:func:`unread_view_problems` a step whose views name one that it leaves out, and
:func:`tracks_camera_problems` a step that would read the tracks of another camera.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from mosaic.core.entry import Entry, entry_token
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.wording import and_listed

from ..error_kind import ClassifiedError
from ..inventory.scan import narrow_target
from ..media_input import MediaInputParams
from ..index_csv import index_records
from ..tracks_index import (
    TracksCameras,
    tracks_rows,
    unpinned_candidates,
    unpinned_read,
    variant_candidate_rows,
)
from .model import (
    OpStepSpec,
    ParamsStepRef,
    Recipe,
    StepRef,
    params_step_refs,
    referenced_step_ids,
    references_of,
)
from .resolve import op_class_for_kind, tracks_reference_field, views_params
from .step_ids import expanded_step_id, split_step_id
from .topo import topological_order
from .wire import Problem

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline.error_kind import ErrorKind
    from mosaic.core.scope import Scope

    from ..plan_reads import PlanReads
    from ..tracks_identity import TracksRecipe

    from .compatibility import DeclarationCatalog
    from .model import Request, Step

__all__ = [
    "CameraCandidates",
    "CameraExpansion",
    "CameraVariants",
    "Covered",
    "RecordedExpansionUnreadable",
    "TracksReading",
    "UnsettledVariant",
    "ViewEntries",
    "camera_expansion",
    "camera_variants",
    "cameras_as_text",
    "entries_to_track_again",
    "expand_cameras",
    "expansion_targets",
    "left_out_cameras",
    "leaving_entries_out",
    "media_steps",
    "named_cameras",
    "read_by_entry",
    "recipe_scope_remark",
    "recorded_expansion",
    "recorded_variants",
    "request_recipe",
    "tracks_camera_problems",
    "unknown_camera_in_scope",
    "unlisted_camera_problems",
    "unread_camera_problems",
    "unread_view_problems",
    "view_entry_sources",
    "view_references",
]

UNNAMED_CAMERA_SAMPLE: Final = 5
"""How many entries one problem about cameras names, counting the rest."""

type Covered = Callable[[str, frozenset[Entry]], frozenset[Entry]]
"""Returns the entries that the planned id covers of the given ones."""

_EVERY_CAMERA: Final[Mapping[Entry, frozenset[str]]] = MappingProxyType({})
"""The cameras named of each entry by a scope that names none."""


def _every_entry(_step_id: str, entries: frozenset[Entry]) -> frozenset[Entry]:
    return entries


class RecordedExpansionUnreadable(ClassifiedError, ValueError):
    """The planned ids or the camera targets of a request name no expansion.

    Attributes:
        request_id: The request read, or ``""`` when the raiser does not know it.
    """

    error_kind: ClassVar[ErrorKind] = "unavailable"

    def __init__(self, problem: str, *, request_id: str = "") -> None:
        request = f"request {request_id}" if request_id else "the request"
        super().__init__(
            f"the per-camera steps that {request} records do not read: {problem}. "
            f"Submit the recipe again"
        )
        self.request_id: str = request_id

    def error_reason(self) -> str:
        """Return ``request_unreadable``."""
        return "request_unreadable"

    def error_detail(self) -> dict[str, JsonValue] | None:
        """Return the request, or ``None`` when it is not known."""
        return {"request_id": self.request_id} if self.request_id else None


@dataclass(frozen=True)
class UnsettledVariant:
    """Why a step of an expansion has no one tracks variant to read.

    Attributes:
        because: The reason, with what to do about it.
        entry: An entry that the reason concerns, ``None`` for no one entry.
        variants: The variants that the step's entries hold, sorted.
        refused: Whether a plan that refuses is refused before its walk. If not, the
            plan has a problem of the step, unless every entry of it is left out.
    """

    because: str
    entry: Entry | None = None
    variants: tuple[str, ...] = ()
    refused: bool = True


@dataclass(frozen=True)
class CameraExpansion:
    """The steps that a plan of a recipe walks, with its per-camera steps.

    Attributes:
        recipe: The planned steps, in the order of the document, each step's
            expansions after it. A reference names a planned id. The document
            itself when no step expands.
        cameras: The cameras of each step of the document that expands, sorted.
        bare_kept: The expanded steps whose bare step is planned too.
        own_cameras: The expanded steps whose cameras are those of their own
            entries. Every other expanded step follows the steps it reads.
        pinned_variants: The tracks variant that a planned id reads, where its step
            names none and the tracks are of several cameras.
        unsettled: Each planned id of such a step that has no one variant to read.
        own_targets: The entries of a planned id of a step of *own_cameras*, where
            they are not those that list the camera: as a request recorded them, or
            those that hold the tracks of the camera.
        refused_views: Why each step with a ``cameras`` reference cannot run: the
            reference names a camera that the step it names does not expand over, or
            fewer than two, or the step would itself expand. Its identity is
            unresolved.
        problems: Each camera that one expanded step read by a step holds and
            another lacks, or that is not the one the step's params name, the
            entries of several cameras of which one has no name, and the problems
            of *refused_views*.
    """

    recipe: Recipe
    cameras: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict[str, tuple[str, ...]]
    )
    bare_kept: frozenset[str] = frozenset()
    own_cameras: frozenset[str] = frozenset()
    pinned_variants: Mapping[str, str] = field(default_factory=dict[str, str])
    unsettled: Mapping[str, UnsettledVariant] = field(
        default_factory=dict[str, UnsettledVariant]
    )
    own_targets: Mapping[str, frozenset[Entry]] = field(
        default_factory=dict[str, frozenset[Entry]]
    )
    refused_views: Mapping[str, str] = field(default_factory=dict[str, str])
    problems: tuple[Problem, ...] = ()

    def planned_ids(self, step_id: str) -> tuple[str, ...]:
        """Return the planned ids of the document's step *step_id*.

        The bare id when it is planned, then the expansions. A step that reads
        expanded steps with no camera in common can have none.
        """
        return _planned_ids(step_id, self.cameras, self.bare_kept)

    def origins(self) -> dict[str, tuple[str, str]]:
        """Return the step of the document and the camera of each expanded id.

        The camera of a bare step is ``""``.
        """
        found = {
            expanded_step_id(step_id, camera): (step_id, camera)
            for step_id, cameras in self.cameras.items()
            for camera in cameras
        }
        found.update({step_id: (step_id, "") for step_id in self.bare_kept})
        return found


@dataclass(frozen=True)
class TracksCandidate:
    """A tracks variant that an entry holds.

    Attributes:
        variant: The variant.
        camera: The camera that the entry's table was read at, ``""`` when unknown.
        recipe: What the variant was made with apart from the camera, where its own
            record names *camera*. ``None`` for every other variant, such as a
            conversion or a table made from another.
    """

    variant: str
    camera: str
    recipe: TracksRecipe | None


class CameraCandidates:
    """The tracks variants of each entry of one dataset, with their cameras.

    Reads the tracks index of *reads* on first use, and the record of a variant when
    an entry that holds it is asked for. The candidates of an entry are kept.
    """

    def __init__(self, ds: Dataset, reads: PlanReads) -> None:
        self._ds: Dataset = ds
        self._reads: PlanReads = reads
        self._cameras: TracksCameras = TracksCameras(ds)
        self._rows: dict[str | None, dict[Entry, list[dict[str, str]]]] = {}
        self._found: dict[tuple[str | None, Entry], tuple[TracksCandidate, ...]] = {}
        self._recipes: dict[str, TracksRecipe | None] = {}

    def entries(self) -> frozenset[Entry]:
        """Return the entries that hold a variant that an unpinned read may take."""
        return frozenset(self._rows_of(None))

    def has_choice(self, entries: Iterable[Entry]) -> bool:
        """Whether one of *entries* holds two variants that an unpinned read may take."""
        rows = self._rows_of(None)
        return any(len(rows.get(entry, ())) > 1 for entry in entries)

    def of(
        self, entry: Entry, variant: str | None = None
    ) -> tuple[TracksCandidate, ...]:
        """Return what a read of *entry* chooses from.

        Args:
            entry: The entry.
            variant: The variant that the read names, ``None`` for none
                (:func:`~mosaic.core.pipeline.tracks_index.unpinned_candidates`).
        """
        key = (variant, entry)
        if key not in self._found:
            self._found[key] = tuple(
                self._candidate(row) for row in self._rows_of(variant).get(entry, ())
            )
        return self._found[key]

    def _rows_of(self, variant: str | None) -> dict[Entry, list[dict[str, str]]]:
        """The rows that a read naming *variant* chooses from, by entry."""
        if variant not in self._rows:
            frame = self._reads.tracks_index()
            if variant is None:
                frame = unpinned_candidates(self._ds, frame, warn=False)
            found: dict[Entry, list[dict[str, str]]] = {}
            for row in index_records(variant_candidate_rows(frame, variant)):
                found.setdefault((row["group"], row["sequence"]), []).append(row)
            self._rows[variant] = found
        return self._rows[variant]

    def _candidate(self, row: dict[str, str]) -> TracksCandidate:
        variant, camera = row["run_id"], self._cameras.of(row)
        named = bool(camera) and self._cameras.recorded(variant) == camera
        return TracksCandidate(
            variant, camera, self._recipe(variant) if named else None
        )

    def _recipe(self, variant: str) -> TracksRecipe | None:
        """What *variant* was made with, apart from the camera, read once."""
        if variant not in self._recipes:
            self._recipes[variant] = self._cameras.recipe(variant)
        return self._recipes[variant]


@dataclass(frozen=True)
class CameraVariants:
    """The camera variants that a feature step reading the tracks expands over.

    Attributes:
        variants: The variant of each camera, ``None`` for one that the scope names
            and whose tracks no entry holds.
        targets: The entries of each camera.
        several: The entries of several cameras that the plan covers.
        single: The other entries that the plan covers.
    """

    variants: Mapping[str, str | None]
    targets: Mapping[str, frozenset[Entry]]
    several: frozenset[Entry]
    single: frozenset[Entry]


def camera_variants(
    candidates: CameraCandidates,
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    target: frozenset[Entry],
    judged: frozenset[Entry],
    cameras_named: Mapping[Entry, frozenset[str]] = _EVERY_CAMERA,
) -> CameraVariants | None:
    """Return the variants that a step naming no tracks variant expands over.

    ``None`` leaves the step as it is, and a read with a choice between two variants is
    refused. The step expands when an entry of several cameras holds two or more
    variants, and those of all such entries are one per camera and of one recipe. An
    unpinned read is over the whole index, so a plan whose own entries hold no choice
    is judged over the index, and keeps its entries. An entry of several cameras
    without tracks belongs to every camera. The cameras that the scope names do not
    enter the decision, and the expansion holds them alone.

    Args:
        candidates: The variants of each entry.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`).
        target: The entries that the plan covers before a step scope narrows a step.
        judged: The entries that decide, *target* among them.
        cameras_named: The cameras that the scope names of each entry.
    """
    several = {
        entry: candidates.of(entry)
        for entry in sorted(judged)
        if _has_several(entry, entry_cameras)
    }
    held: dict[str, str] = {}
    recipes: list[TracksRecipe] = []
    for found in several.values():
        for candidate in found:
            if candidate.recipe is None:
                return None
            if (
                held.setdefault(candidate.camera, candidate.variant)
                != candidate.variant
            ):
                return None
            if candidate.recipe not in recipes:
                recipes.append(candidate.recipe)
    if len(recipes) != 1 or all(len(found) < 2 for found in several.values()):
        return None

    targets: dict[str, set[Entry]] = {}
    for entry in sorted(target & several.keys()):
        found = several[entry]
        cameras = {candidate.camera for candidate in found} or held.keys()
        if entry in cameras_named:
            cameras = cameras_named[entry].intersection(entry_cameras[entry]) - {""}
        for camera in cameras:
            targets.setdefault(camera, set()).add(entry)
    return CameraVariants(
        variants={camera: held.get(camera) for camera in sorted(targets)},
        targets={camera: frozenset(entries) for camera, entries in targets.items()},
        several=target & several.keys(),
        single=target - several.keys(),
    )


def media_steps(recipe: Recipe, catalog: DeclarationCatalog) -> frozenset[str]:
    """Return the op steps that read an entry's media and name no camera."""
    return frozenset(
        step.id
        for step in _reading_media(recipe, catalog)
        if not step.params.get("camera")
    )


def expand_cameras(
    recipe: Recipe,
    cameras: Mapping[str, tuple[str, ...]],
    *,
    catalog: DeclarationCatalog,
    bare_kept: Collection[str],
    left_out: Collection[str] = (),
) -> CameraExpansion:
    """Expand the steps of *cameras*, and every step that reads one of them.

    A step that reads expanded steps through ``inputs``, ``tracks`` or its params
    expands over the cameras that all of them hold, and each copy reads the copies of
    its own camera. A camera that one of them lacks is a problem of the step and is
    not expanded. A step that reads media with the camera its params name expands over
    that camera alone, and any other camera of the steps it reads is a problem. A bare
    step keeps the camera that its params name. A step that only an ``after`` ties to
    an expanded step does not expand, and its ``after`` names every planned id of that
    step.

    A ``cameras`` reference expands nothing. It is written with the planned step of its
    first camera and the explicit list of its cameras, and the other cameras' steps
    join the step's ``after``, so each reference names a planned step. ``"all"`` is
    every camera of the step named. A step with such a reference is planned once. It is
    refused when the reference names fewer than two planned cameras, or one that is not
    planned, and when another of its references or the media that it reads would expand
    it.

    Args:
        recipe: The document.
        cameras: The cameras of each step that expands over those of its own entries.
        catalog: The declarations of the step types.
        bare_kept: The steps of *cameras* whose bare step is planned too. A step that
            reads expanded steps keeps its bare step when all of them do.
        left_out: The cameras that the scope leaves out (:func:`left_out_cameras`),
            which a problem of a ``cameras`` reference says.
    """
    views = {
        step.id: found for step in recipe.steps if (found := view_references(step))
    }
    if not cameras and not views:
        return CameraExpansion(recipe)
    media = media_steps(recipe, catalog)
    named = named_cameras(recipe, catalog)
    held: dict[str, tuple[str, ...]] = {}
    origins: dict[str, frozenset[str]] = {}
    # What a ``cameras`` problem says depends on which steps would expand over entries
    # of more cameras, and on the steps whose own camera limits each of them.
    expandable: set[str] = set()
    pinned_by: dict[str, frozenset[str]] = {}
    kept: set[str] = set()
    planned: dict[str, list[Step]] = {}
    problems: dict[str, list[Problem]] = {}
    refused: dict[str, str] = {}
    for step in topological_order(recipe):
        sources = _expanded_sources(step, held)
        read = _read_steps(step)
        # A step is limited by the steps that would expand it. Where none would, one
        # that expands over its own entries, through their media or their tracks, is
        # not limited, and any other by every step that it reads. A views step runs
        # once, whatever it reads.
        expanding = [name for name in read if name in expandable]
        own = step.id in media or step.id in cameras
        if step.id in views:
            pinned_by[step.id] = frozenset()
        else:
            if step.id in named:
                pinned_by[step.id] = frozenset({step.id})
            else:
                limiting = expanding or ([] if own else read)
                pinned_by[step.id] = frozenset[str]().union(
                    *(pinned_by[name] for name in limiting)
                )
            if own or expanding:
                expandable.add(step.id)
        after = [
            planned_id
            for name in step.after
            for planned_id in _planned_ids(name, held, kept)
        ]
        if step.id in views:
            if any(
                name in held and not _planned_ids(name, held, kept) for name in read
            ):
                # As each reader of a step with no planned id, it has none.
                held[step.id], origins[step.id] = (), frozenset()
                planned[step.id] = []
                continue
            copy, found = _planned_once(
                step,
                views[step.id],
                held=held,
                kept=kept,
                after=after,
                sources=sources,
                expands_media=step.id in cameras and step.id not in named,
                left_out=left_out,
                expandable=expandable,
                pinned_by=pinned_by,
            )
            planned[step.id] = [copy]
            if found:
                problems[step.id] = found
                refused[step.id] = found[0].message
            continue
        if step.id not in cameras and not sources:
            planned[step.id] = [
                step if after == step.after else _copy(step, step.id, {}, after)
            ]
            continue
        origins[step.id] = frozenset(
            origin for parent in sources for origin in origins[parent]
        ).union({step.id} if step.id in cameras else ())
        holders = {parent: held[parent] for parent in sources}
        if step.id in cameras:
            holders[step.id] = tuple(sorted(cameras[step.id]))
        if step.id in named:
            held[step.id], problems[step.id] = _one_camera(
                step.id, named[step.id], holders, origins
            )
        else:
            held[step.id], problems[step.id] = _shared_cameras(
                step.id, holders, sources
            )
        copies: list[Step] = []
        if kept.issuperset(sources) and (
            step.id not in cameras or step.id in bare_kept
        ):
            kept.add(step.id)
            copies.append(_copy(step, step.id, {}, after))
        for camera in held[step.id]:
            copies.append(
                _copy(
                    step,
                    expanded_step_id(step.id, camera),
                    {parent: expanded_step_id(parent, camera) for parent in sources},
                    after,
                    camera=camera if step.id in media else "",
                )
            )
        planned[step.id] = copies
    return CameraExpansion(
        recipe=Recipe(
            schema_version=recipe.schema_version,
            name=recipe.name,
            steps=[copy for step_id in recipe.ids for copy in planned[step_id]],
        ),
        cameras={step_id: held[step_id] for step_id in recipe.ids if step_id in held},
        bare_kept=frozenset(kept),
        own_cameras=frozenset(cameras).difference(views),
        refused_views=refused,
        problems=tuple(
            problem for step_id in recipe.ids for problem in problems.get(step_id, ())
        ),
    )


def _planned_once(
    step: Step,
    references: Mapping[str, ParamsStepRef],
    *,
    held: Mapping[str, tuple[str, ...]],
    kept: Collection[str],
    after: list[str],
    sources: Mapping[str, str],
    expands_media: bool,
    left_out: Collection[str],
    expandable: Collection[str],
    pinned_by: Mapping[str, frozenset[str]],
) -> tuple[Step, list[Problem]]:
    """A step with ``cameras`` *references* as planned, and why it cannot run.

    Args:
        step: The step of the document.
        references: Its params references that have ``cameras``, by field.
        held: The cameras of each expanded step above it.
        kept: The expanded steps whose bare step is planned.
        after: The planned ids that its ``after`` names.
        sources: The expanded steps that it reads another way, each with the place.
        expands_media: Whether it reads media and names no camera over entries of
            several.
        left_out: The cameras that the scope leaves out.
        expandable: The steps that would expand over entries of more cameras.
        pinned_by: The steps whose own camera limits each step.
    """
    runs_once = (
        f"step {step.id!r} reads several cameras of a step, so it runs once over all "
        f"cameras"
    )
    problems = [
        Problem(
            step.id,
            where,
            f"{runs_once}, and it reads step {parent!r} here, which runs once per "
            f"camera. Read a step that runs once",
        )
        for parent, where in sources.items()
    ]
    if expands_media:
        message = (
            f"{runs_once}, and it reads media without naming a camera, which runs it "
            f"once per camera. Set camera on the step"
        )
        problems.append(Problem(step.id, "params.camera", message))
    # A step that cannot run is still planned, and so reads planned steps alone.
    first = {name: _planned_ids(name, held, kept)[0] for name in sources}
    copy = _copy(step, step.id, first, after)
    params = dict(copy.params)
    ordered = list(after)
    for field_name, ref in references.items():
        planned = held.get(ref.step, ())
        named = sorted(planned) if ref.cameras == "all" else list(ref.cameras or ())
        message = _views_problem(
            ref.step,
            named,
            planned,
            left_out,
            expandable=ref.step in expandable,
            pinned_by=sorted(pinned_by[ref.step]),
        )
        if message:
            problems.append(Problem(step.id, f"params.{field_name}", message))
        value = step.params[field_name]
        if not isinstance(value, dict):
            continue
        present = [camera for camera in named if camera in planned]
        if not present:
            alone = {name: item for name, item in value.items() if name != "cameras"}
            params[field_name] = {
                **alone,
                "step": _planned_ids(ref.step, held, kept)[0],
            }
            continue
        ids = [expanded_step_id(ref.step, camera) for camera in present]
        listed: list[JsonValue] = list(present)
        params[field_name] = {**value, "step": ids[0], "cameras": listed}
        ordered.extend(name for name in ids[1:] if name not in ordered)
    return copy.model_copy(update={"params": params, "after": ordered}), problems


def _views_problem(
    step_id: str,
    named: Sequence[str],
    planned: Collection[str],
    left_out: Collection[str],
    *,
    expandable: bool,
    pinned_by: Sequence[str],
) -> str:
    """What is wrong with reading the cameras *named* of step *step_id*, or ``""``.

    *planned* are the cameras that the step expands over, and *left_out* those that the
    scope leaves out. *expandable* says whether entries of more cameras would expand
    the step, and *pinned_by* gives the steps whose own camera limits it. The remedy
    is chosen by these, so that following it does not end in another refusal of the
    same field.
    """
    unknown = [camera for camera in named if camera not in planned]
    if not unknown and len(named) >= 2:
        return ""
    if unknown:
        found = f"and this field names {cameras_as_text(unknown)} of it"
    else:
        found = "a view needs at least two cameras"
    runs_for = (
        f"step {step_id!r} runs for {cameras_as_text(planned)}"
        if planned
        else f"step {step_id!r} is planned once, for no camera of its own"
    )
    enough = len(planned) >= 2
    if pinned_by and not enough:
        remedy = f"Leave camera unset on {_steps(pinned_by)}"
        # Without a step that runs per camera, the entries may have one each.
        if not planned:
            remedy += ", and plan over entries of two or more cameras"
    elif not planned:
        remedy = "Name a step that runs once per camera"
        if expandable:
            remedy += ", or plan over entries of two or more cameras"
    elif unknown and set(left_out).issuperset(unknown):
        remedy = (
            f"The scope leaves out {cameras_as_text(unknown)}, so name it in the scope"
        )
        if enough:
            remedy += ", or name cameras that the step runs for"
    elif unknown and enough:
        remedy = 'Name cameras that it runs for, or write "all"'
    elif set(left_out).difference(planned):
        remedy = "The scope leaves out its other cameras, so name them in the scope"
    else:
        remedy = "Plan over entries of two or more cameras"
    if unknown:
        return f"{runs_for}, {found}. {remedy}"
    return f"{found}, and {runs_for}. {remedy}"


def left_out_cameras(
    cameras_named: Mapping[Entry, frozenset[str]],
    entry_cameras: Mapping[Entry, tuple[str, ...]],
) -> frozenset[str]:
    """The cameras that a scope naming *cameras_named* leaves out of an entry."""
    return frozenset(
        camera
        for entry, named in cameras_named.items()
        for camera in entry_cameras.get(entry, ())
        if camera and camera not in named
    )


def camera_expansion(
    recipe: Recipe,
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    catalog: DeclarationCatalog,
    target: frozenset[Entry],
    cameras_named: Mapping[Entry, frozenset[str]] = _EVERY_CAMERA,
    reading_tracks: Collection[str] = (),
    variants: CameraVariants | None = None,
    candidates: CameraCandidates | None = None,
    covered: Covered = _every_entry,
) -> CameraExpansion:
    """Return the expansion that a new plan of *recipe* over *target* has.

    Each step of :func:`media_steps` expands over the cameras of the entries of
    several cameras. Its bare step is planned when *target* holds an entry of one
    camera. An entry that the media index does not list counts as one. No step can name
    a camera whose name is blank, so an entry of several cameras with such a one is a
    problem of each of these steps, and its named cameras expand.

    Each step of *reading_tracks* expands over the cameras of *variants*, and its bare
    step is planned when these have an entry of one camera, whose variant it reads.

    Args:
        recipe: The document.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`).
        catalog: The declarations of the step types.
        target: The entries that the plan covers before a step scope narrows a step,
            with the entries to track again (:func:`entries_to_track_again`).
        cameras_named: The cameras that the scope names of each entry. A step
            expands over no other camera of such an entry. An entry not listed
            has each of its cameras.
        reading_tracks: The feature steps that read the tracks of a variant that
            nothing names.
        variants: What these steps expand over (:func:`camera_variants`).
        candidates: The variants of each entry, given with *variants*.
        covered: The entries that a step covers of those given, after a quarantine
            and the step scopes.
    """
    reading = media_steps(recipe, catalog)
    several = {entry for entry in target if _has_several(entry, entry_cameras)}
    # Empty where the scope names only cameras that no entry of several lists, which
    # ``unlisted_camera_problems`` reports.
    names = {
        camera
        for entry in several
        for camera in entry_cameras[entry]
        if _names(cameras_named, entry, camera)
    }
    own: dict[str, tuple[str, ...]] = {}
    kept: set[str] = set()
    if names:
        own = dict.fromkeys(reading, tuple(sorted(names - {""})))
        kept.update(reading if target - several else ())
    if variants is not None and variants.variants:
        own |= dict.fromkeys(reading_tracks, tuple(variants.variants))
        kept.update(reading_tracks if variants.single else ())
    expansion = expand_cameras(
        recipe,
        own,
        catalog=catalog,
        bare_kept=kept,
        left_out=left_out_cameras(cameras_named, entry_cameras),
    )
    if variants is not None and candidates is not None:
        expansion = _with_variants(
            expansion, reading_tracks, variants, candidates, covered
        )
    unnamed = sorted(
        entry
        for entry in several
        if "" in entry_cameras[entry] and _names(cameras_named, entry, "")
    )
    if not unnamed or not reading:
        return expansion
    message = _unnamed_camera_message(unnamed)
    blank = tuple(
        Problem(step_id, "params.camera", message)
        for step_id in recipe.ids
        if step_id in reading
    )
    return replace(expansion, problems=blank + expansion.problems)


def _with_variants(
    expansion: CameraExpansion,
    step_ids: Collection[str],
    variants: CameraVariants,
    candidates: CameraCandidates,
    covered: Covered,
) -> CameraExpansion:
    """*expansion* with each step of *step_ids* reading *variants*."""
    pinned: dict[str, str] = {}
    unsettled: dict[str, UnsettledVariant] = {}
    targets: dict[str, frozenset[Entry]] = {}
    for step_id in step_ids:
        if not variants.variants and variants.several:
            unsettled[step_id] = UnsettledVariant(
                "the scope names no camera of its entries whose tracks a step can read",
                refused=False,
            )
            continue
        if variants.single:
            bare = _shared_variant(
                candidates, sorted(covered(step_id, variants.single))
            )
            if isinstance(bare, str):
                pinned[step_id] = bare
            else:
                unsettled[step_id] = bare
        for camera, variant in variants.variants.items():
            planned_id = expanded_step_id(step_id, camera)
            targets[planned_id] = variants.targets[camera]
            if variant is not None:
                pinned[planned_id] = variant
                continue
            unsettled[planned_id] = UnsettledVariant(
                f"no entry holds tracks of camera {camera!r}, which the scope names",
                refused=False,
            )
    # A camera that a step it reads does not run for has no copy of the step.
    planned = frozenset(expansion.recipe.ids)
    return replace(
        expansion,
        pinned_variants={
            name: pinned[name] for name in sorted(planned & pinned.keys())
        },
        unsettled={
            name: unsettled[name] for name in sorted(planned & unsettled.keys())
        },
        own_targets={name: targets[name] for name in sorted(planned & targets.keys())},
    )


def recorded_expansion(
    recipe: Recipe,
    step_ids: Collection[str],
    *,
    catalog: DeclarationCatalog,
    camera_targets: Mapping[str, Iterable[Entry]],
    request_id: str = "",
) -> CameraExpansion:
    """Return the expansion that a submitted request recorded.

    Read from the planned ids alone, so a camera indexed after the submission adds no
    step and moves no entry. Ids without a camera record no expansion.

    Args:
        recipe: The document.
        step_ids: The planned ids that the request recorded.
        catalog: The declarations of the step types.
        camera_targets: The entries that the request recorded per planned id
            (``Request.camera_targets``).
        request_id: The request, which a refusal names.

    Raises:
        RecordedExpansionUnreadable: *step_ids* are not the planned ids of an
            expansion of *recipe*, or *camera_targets* lacks an id whose entries
            only the request records.
    """
    listed = frozenset(step_ids)
    recorded: dict[str, set[str]] = {}
    for planned_id in sorted(listed.difference(recipe.ids)):
        step_id, camera = split_step_id(planned_id)
        if not camera:
            continue
        if step_id not in recipe.ids:
            raise RecordedExpansionUnreadable(
                f"{planned_id!r} names no step of the recipe", request_id=request_id
            )
        recorded.setdefault(step_id, set()).add(camera)
    # A step that reads the variant of its entries of one camera, where no step is
    # planned per camera, has a key too.
    alone = {
        name: frozenset(entries)
        for name, entries in camera_targets.items()
        if name in listed.intersection(recipe.ids) and name not in recorded
    }
    if not recorded:
        return CameraExpansion(recipe, own_targets=alone)

    keyed = {split_step_id(planned_id)[0] for planned_id in camera_targets}
    media = media_steps(recipe, catalog)
    own = {
        step.id: tuple(sorted(recorded[step.id]))
        for step in recipe.steps
        if step.id in recorded
        and (
            step.id in media
            or step.id in keyed
            or not _expanded_sources(step, recorded)
        )
    }
    expansion = expand_cameras(recipe, own, catalog=catalog, bare_kept=listed)
    planned = frozenset(
        planned_id
        for step_id in recipe.ids
        for planned_id in expansion.planned_ids(step_id)
    )
    if planned != listed:
        differing = and_listed([repr(name) for name in sorted(planned ^ listed)])
        raise RecordedExpansionUnreadable(
            f"its step ids differ from those of the recipe's expansion in {differing}",
            request_id=request_id,
        )
    keys = [
        planned_id for step_id in own for planned_id in expansion.planned_ids(step_id)
    ]
    # A missing key is not an empty list. Read as every entry, it would compute the
    # entries of another camera.
    missing = [repr(name) for name in keys if name not in camera_targets]
    if missing:
        raise RecordedExpansionUnreadable(
            f"camera_targets lists no entries for {and_listed(missing)}",
            request_id=request_id,
        )
    return replace(
        expansion,
        own_targets=alone | {name: frozenset(camera_targets[name]) for name in keys},
    )


def request_recipe(
    recipe: Recipe, request: Request, *, catalog: DeclarationCatalog | None = None
) -> Recipe:
    """Return the steps that a submitted *request* runs, under their planned ids.

    A driver, a step and a status read them here to order the steps of the request and
    to find what a step reads. A plan takes the document itself.

    Args:
        recipe: The document that the request names.
        request: The request, with the ids that its submission recorded.
        catalog: The declarations of the step types, ``None`` for those of the scope
            in force. They are read only for a request with a step per camera.

    Returns:
        *recipe* itself when every recorded id is one of its steps.

    Raises:
        RecordedExpansionUnreadable: The recorded ids are not those of an expansion of
            *recipe* (:func:`recorded_expansion`).
    """
    if request.step_executions.keys() <= set(recipe.ids):
        return recipe
    if catalog is None:
        # Imported here, because the registries behind it are not needed above.
        from .resolve import declaration_catalog

        catalog = declaration_catalog()
    return recorded_expansion(
        recipe,
        request.step_executions,
        catalog=catalog,
        camera_targets=request.camera_targets,
        request_id=request.request_id,
    ).recipe


def recorded_variants(
    expansion: CameraExpansion,
    step_ids: Collection[str],
    candidates: CameraCandidates,
    *,
    scoped: Covered,
    left: frozenset[Entry],
) -> CameraExpansion:
    """Return a recorded *expansion* with the variants that its steps read.

    A request records no variant. The tracks give the ones that it was planned with,
    unless they changed, and an id that no longer has one variant is unsettled. A
    quarantine changes no variant: the entries that are left give it, and each recorded
    entry that holds tracks must hold it too.

    Args:
        expansion: The expansion of :func:`recorded_expansion`.
        step_ids: The feature steps of the document that read the tracks of a variant
            that nothing names.
        candidates: The variants of each entry.
        scoped: The entries that a planned id covers of those given, after the step
            scopes.
        left: The entries that the plan covers, less the quarantined ones.
    """
    pinned: dict[str, str] = {}
    unsettled: dict[str, UnsettledVariant] = {}
    for step_id in step_ids:
        read: dict[str, tuple[str, TracksCandidate]] = {}
        for planned_id, camera in {
            step_id: "",
            **{
                expanded_step_id(step_id, name): name
                for name in expansion.cameras.get(step_id, ())
            },
        }.items():
            if planned_id not in expansion.own_targets:
                continue
            asked = scoped(planned_id, expansion.own_targets[planned_id])
            if not asked:
                unsettled[planned_id] = _LEFT_OUT
                continue
            held = {
                entry: {
                    candidate.variant: candidate
                    for candidate in candidates.of(entry)
                    # A table of unknown camera can be of this one.
                    if not camera or candidate.camera in (camera, "")
                }
                for entry in sorted(asked)
            }
            remaining = [held[entry] for entry in sorted(asked & left)]
            choice = {name for found in remaining for name in found} or {
                name for found in held.values() for name in found
            }
            shared = [
                name
                for name in choice
                if name and all(name in found for found in held.values() if found)
            ]
            one = next(
                (
                    found[name]
                    for name in shared
                    for found in held.values()
                    if name in found
                ),
                None,
            )
            cameras = f"camera {camera!r}" if camera else "one camera"
            if len(choice) == 1 and one and (one.recipe is not None or not camera):
                if camera:
                    read[planned_id] = (cameras, one)
                else:
                    pinned[planned_id] = one.variant
                continue
            unsettled[planned_id] = _recorded_unsettled(
                cameras,
                min((entry for entry in held if held[entry]), default=min(asked)),
                {name for found in held.values() for name in found},
                refused=bool(remaining),
            )
        recipes = [candidate.recipe for _, candidate in read.values()]
        if any(recipe != recipes[0] for recipe in recipes):
            variants = {candidate.variant for _, candidate in read.values()}
            cameras = cameras_as_text([found.camera for _, found in read.values()])
            for planned_id in read:
                asked = scoped(planned_id, expansion.own_targets[planned_id])
                unsettled[planned_id] = _recorded_unsettled(
                    cameras, min(asked), variants, refused=bool(asked & left)
                )
        else:
            pinned |= {name: found.variant for name, (_, found) in read.items()}
    return replace(expansion, pinned_variants=pinned, unsettled=unsettled)


def _recorded_unsettled(
    cameras: str, entry: Entry, variants: Iterable[str], *, refused: bool
) -> UnsettledVariant:
    """Why the tracks of *cameras* no longer give the variant of a recorded step."""
    held = tuple(sorted(variants))
    now = _quoted(held) if held else "none"
    return UnsettledVariant(
        f"the request was planned over one tracks variant of one recipe per camera, "
        f"and its entries of {cameras} now hold {now}. Submit the recipe again",
        entry,
        held,
        refused=refused,
    )


_LEFT_OUT: Final = UnsettledVariant(
    "every one of its entries is left out", refused=False
)
"""The state of an id that covers no entry, which is no problem of the plan."""


def _shared_variant(
    candidates: CameraCandidates, entries: Sequence[Entry]
) -> str | UnsettledVariant:
    """The one variant that *entries*, each of one camera, hold, or why there is none.

    A table without a variant id cannot be named, so it is no such variant.
    """
    if not entries:
        return _LEFT_OUT
    held = {
        candidate.variant: entry
        for entry in reversed(entries)
        for candidate in candidates.of(entry)
    }
    variants = tuple(sorted(held))
    if len(variants) == 1 and variants[0]:
        return variants[0]
    if not variants:
        return UnsettledVariant(
            f"its entries of one camera, such as {entry_token(*entries[0])}, hold no "
            f"tracks. Track them, or narrow the plan to the entries that have tracks",
            refused=False,
        )
    return UnsettledVariant(
        f"its entries of one camera hold tracks of the variants {_quoted(variants)}, "
        f"and beside tracks of several cameras one variant is read for them. Give the "
        f"step a step scope with the entries of one variant, name the variant with "
        f"tracks_run_id (--tracks-run-id), or give the step a reference "
        f'"tracks": {{"step": <id>}}',
        held[variants[0]],
        variants,
    )


def expansion_targets(
    expansion: CameraExpansion,
    target: frozenset[Entry],
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    track_again: frozenset[Entry],
    cameras_named: Mapping[Entry, frozenset[str]] = _EVERY_CAMERA,
) -> dict[str, frozenset[Entry]]:
    """Return the entries of each planned id of *expansion*.

    A step that does not expand has *target*. Of a step that expands over the cameras
    of its own entries, ``<step>@<camera>`` has the entries of several cameras that
    list the camera, and the bare step the entries of one camera. An id of
    ``own_targets`` has those of them that are still asked for.
    Every other expanded step has the entries of the expanded steps that it reads.
    A step of :func:`view_entry_sources` has those of the steps named there.

    Args:
        expansion: The planned steps.
        target: The entries that the plan covers before a step scope narrows a step.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`).
        track_again: The entries of :func:`entries_to_track_again`, which an op step
            that expands over the cameras of its entries gains, and with it the steps
            that read it.
        cameras_named: The cameras that the scope names of each entry.
            ``<step>@<camera>`` leaves out an entry whose camera is not named.
    """
    origin = expansion.origins()
    viewed = view_entry_sources(expansion)
    found: dict[str, frozenset[Entry]] = {}
    for step in topological_order(expansion.recipe):
        if step.id not in origin:
            rule = viewed.get(step.id)
            if rule is None:
                found[step.id] = target
                continue
            first, *others = [found[name] for name in rule.steps]
            found[step.id] = (
                first.union(*others)
                if rule.take == "any"
                else first.intersection(*others)
            )
            continue
        step_id, camera = origin[step.id]
        if step_id not in expansion.own_cameras:
            found[step.id] = frozenset(
                entry
                for parent in _expanded_sources(step, origin)
                for entry in found[parent]
            )
            continue
        reach = target | track_again if isinstance(step, OpStepSpec) else target
        if step.id in expansion.own_targets:
            found[step.id] = expansion.own_targets[step.id] & reach
        elif camera:
            found[step.id] = frozenset(
                entry
                for entry in reach
                if _has_several(entry, entry_cameras)
                and camera in entry_cameras[entry]
                and _names(cameras_named, entry, camera)
            )
        else:
            found[step.id] = frozenset(
                entry for entry in reach if not _has_several(entry, entry_cameras)
            )
    return found


@dataclass(frozen=True)
class ViewEntries:
    """Where a step that is not expanded takes its entries from, for views.

    Attributes:
        steps: The planned steps.
        take: Whether an entry of ``"any"`` of them is one of the step, or an entry
            of ``"all"``.
    """

    steps: tuple[str, ...]
    take: Literal["any", "all"]


def view_entry_sources(expansion: CameraExpansion) -> dict[str, ViewEntries]:
    """The steps of *expansion* whose entries follow from a ``cameras`` reference.

    A step that reads several cameras takes the entries of any of their steps, so an
    entry that one of them lacks is asked for and fails in the run. A step that reads
    such a step entry by entry, through ``inputs``, ``tracks`` or the params field that
    names the tracks variant an op reads, takes the entries that all such parents have,
    at any depth. An expanded step follows the steps of its camera instead.
    """
    origin = expansion.origins()
    found: dict[str, ViewEntries] = {}
    for step in topological_order(expansion.recipe):
        if step.id in origin:
            continue
        views = tuple(
            dict.fromkeys(
                name
                for ref in params_step_refs(step.params).values()
                if isinstance(ref.cameras, list)
                for name in referenced_step_ids(ref)
            )
        )
        if views:
            found[step.id] = ViewEntries(views, "any")
        elif read := tuple(name for name in read_by_entry(step) if name in found):
            found[step.id] = ViewEntries(read, "all")
    return found


def read_by_entry(step: Step) -> list[str]:
    """The steps whose output *step* reads entry by entry, ``views`` aside."""
    if isinstance(step, OpStepSpec):
        ref = params_step_refs(step.params).get(tracks_reference_field(step.kind))
        return [] if ref is None else [ref.step]
    read = [item.step for item in step.inputs if isinstance(item, StepRef)]
    if step.tracks is not None:
        read.append(step.tracks.step)
    return read


def leaving_entries_out(
    step_id: str, subject: str, recipe_scoped: Collection[str]
) -> str:
    """How to leave some entries out of the views step *step_id*.

    *subject* names the step in the advice. A step of *recipe_scoped* has its scope
    from the recipe, which is changed there, since a step scope would replace it.
    """
    if step_id in recipe_scoped:
        return (
            f'change the "scope" of step {step_id!r} in the recipe so that it '
            f"selects none of these entries"
        )
    return f"give {subject} a step scope without these entries"


def recipe_scope_remark(step_ids: Iterable[str], recipe_scoped: Collection[str]) -> str:
    """Where to narrow the steps of *step_ids* that the recipe scopes, or ``""``.

    It follows advice that names several steps, some with a scope of the recipe,
    which a step scope would replace.
    """
    named = [repr(step_id) for step_id in step_ids if step_id in recipe_scoped]
    if not named:
        return ""
    return (
        f' The recipe scopes {and_listed(named)}. Narrow that "scope" in the recipe, '
        f"because a step scope replaces it."
    )


def unread_view_problems(
    recipe: Recipe,
    cameras_named: Mapping[Entry, frozenset[str]],
    targets: Mapping[str, frozenset[Entry]],
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    reported: Collection[tuple[str, str]],
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """Return one problem per views field whose camera the scope leaves out.

    Args:
        recipe: The planned steps (:attr:`CameraExpansion.recipe`).
        cameras_named: The cameras that the scope names of each entry.
        targets: The entries of each planned id to check, a step scope applied.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`).
        reported: The steps and places that already have a problem.
        recipe_scoped: The steps whose step scope came from the recipe.
    """
    problems: list[Problem] = []
    for step in recipe.steps:
        if step.id not in targets:
            continue
        kind, name = (
            ("op", step.kind)
            if isinstance(step, OpStepSpec)
            else ("feature", step.feature)
        )
        for field_name, value in views_params(kind, name, step.params).items():
            views = _view_cameras(value)
            shown: list[str] = []
            dropped: set[str] = set()
            for entry in sorted(targets[step.id]):
                missing = [
                    camera
                    for camera in views
                    if camera in entry_cameras.get(entry, ())
                    and not _names(cameras_named, entry, camera)
                ]
                if missing:
                    dropped.update(missing)
                    shown.append(f"{cameras_as_text(missing)} of {entry_token(*entry)}")
            where = f"params.{field_name}"
            if not shown or (step.id, where) in reported:
                continue
            if len(shown) > UNNAMED_CAMERA_SAMPLE:
                more = len(shown) - UNNAMED_CAMERA_SAMPLE
                shown = [*shown[:UNNAMED_CAMERA_SAMPLE], f"cameras of {more} more"]
            message = (
                f"step {step.id!r} reads each camera that its views name, and the "
                f"scope leaves out {and_listed(shown)}. Name "
                f"{cameras_as_text(dropped)} in the scope, drop "
                f"{'it' if len(dropped) == 1 else 'them'} from cameras, or "
                f"{leaving_entries_out(step.id, 'the step', recipe_scoped)}"
            )
            problems.append(Problem(step.id, where, message))
    return problems


def _view_cameras(value: JsonValue) -> list[str]:
    """The cameras that a views value names, a reference or a mapping."""
    if not is_str_mapping(value):
        return []
    if "step" not in value:
        return sorted(value)
    cameras = value.get("cameras")
    if not isinstance(cameras, list):
        return []
    return [camera for camera in cameras if isinstance(camera, str)]


def _read_steps(step: Step) -> list[str]:
    """The steps that *step* reads, ``after`` excluded."""
    return [
        name for name, where in references_of(step) if not where.startswith("after[")
    ]


def view_references(step: Step) -> dict[str, ParamsStepRef]:
    """The params references of *step* that name cameras, by field."""
    return {
        name: ref
        for name, ref in params_step_refs(step.params).items()
        if ref.cameras is not None
    }


def unlisted_camera_problems(
    cameras_named: Mapping[Entry, frozenset[str]],
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    nameless: Collection[Entry],
) -> list[Problem]:
    """Return one problem per entry of which the scope names an unlisted camera.

    Args:
        cameras_named: The cameras that the scope names of each entry.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`).
        nameless: The entries that the media index holds under no name, which
            *entry_cameras* leaves out.
    """
    problems: list[Problem] = []
    for entry, named in sorted(cameras_named.items()):
        listed = entry_cameras.get(entry, ())
        unlisted = sorted(named.difference(listed))
        if not unlisted:
            continue
        with_name = [camera for camera in listed if camera]
        remedy = "Name the entry without a camera"
        if entry in nameless:
            held = (
                "an entry that has no name in the media index, so its cameras "
                "cannot be named in a scope"
            )
        elif with_name:
            held = f"whose cameras in the media index are {_quoted(with_name)}"
            if "" in listed:
                held += " and one without a name"
            remedy = "Name a camera that the entry has, or name the entry without one"
        elif listed:
            held = "which has one camera without a name in the media index"
        else:
            held = "which has no camera in the media index"
        message = (
            f"the scope names {cameras_as_text(unlisted)} of {entry_token(*entry)}, "
            f"{held}. {remedy}"
        )
        problems.append(Problem("", "scope", message))
    return problems


def unread_camera_problems(
    recipe: Recipe,
    cameras_named: Mapping[Entry, frozenset[str]],
    targets: Mapping[str, frozenset[Entry]],
    entry_cameras: Mapping[Entry, tuple[str, ...]],
    *,
    catalog: DeclarationCatalog,
    reported: Collection[str],
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """Return one problem per step whose camera the scope leaves out of its entries.

    Such a step reads the camera that its params name, whatever the scope names.

    Args:
        recipe: The planned steps (:attr:`CameraExpansion.recipe`).
        cameras_named: The cameras that the scope names of each entry.
        targets: The entries of each planned id to check, a step scope applied.
        entry_cameras: The cameras of each entry
            (:func:`~mosaic.core.pipeline.entry_cameras.indexed_cameras`). The
            remedy names the camera in the scope only where each entry lists it.
        catalog: The declarations of the step types.
        reported: The steps of the document that already have a problem of their
            camera, which gain no second one.
        recipe_scoped: The recipe's steps whose scope came from the recipe.
    """
    problems: list[Problem] = []
    for planned_id, camera in named_cameras(recipe, catalog).items():
        if planned_id not in targets or split_step_id(planned_id)[0] in reported:
            continue
        left_out = sorted(
            entry
            for entry in targets[planned_id]
            if not _names(cameras_named, entry, camera)
        )
        if not left_out:
            continue
        shown: list[str] = []
        for entry in left_out[:UNNAMED_CAMERA_SAMPLE]:
            shown.append(
                f"{cameras_as_text(cameras_named[entry])} of {entry_token(*entry)}"
            )
        if more := len(left_out) - len(shown):
            shown.append(f"other cameras of {more} more")
        remedy = "Change the camera param of the step, or"
        if all(camera in entry_cameras.get(entry, ()) for entry in left_out):
            remedy = (
                f"Name camera {camera!r} in the scope, change the camera param of the "
                f"step, or"
            )
        message = (
            f"step {planned_id!r} reads camera {camera!r}, as its camera param "
            f"names, and the scope names {and_listed(shown)}. {remedy} "
            f"{leaving_entries_out(split_step_id(planned_id)[0], 'the step', recipe_scoped)}"
        )
        problems.append(Problem(planned_id, "params.camera", message))
    return problems


@dataclass(frozen=True)
class TracksReading:
    """The cameras that a step naming no tracks variant is to read.

    Attributes:
        step_id: The step.
        where: The place of the step's variant in the recipe.
        cameras: The cameras to read of each entry.
        variant: The variant that the step reads, ``None`` for the one that each
            entry holds.
        by_scope: Whether the scope names *cameras*. If not, they are of the steps
            that the step reads.
    """

    step_id: str
    where: str
    cameras: Mapping[Entry, frozenset[str]]
    variant: str | None = None
    by_scope: bool = True


def tracks_camera_problems(
    readings: Iterable[TracksReading],
    candidates: CameraCandidates,
    *,
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """Return one problem per step that would read the tracks of another camera.

    So would a step whose entry has tracks, and none of a camera to read. An entry
    that holds tracks of no known camera is read whatever camera is asked for, and one
    without tracks is not reported here. *recipe_scoped* are the recipe's steps whose
    scope came from the recipe.
    """
    problems: list[Problem] = []
    for reading in readings:
        found = [
            message
            for entry, cameras in sorted(reading.cameras.items())
            if (message := _other_camera(entry, cameras, reading.variant, candidates))
        ]
        if not found:
            continue
        shown = found[:UNNAMED_CAMERA_SAMPLE]
        if more := len(found) - len(shown):
            shown.append(f"cameras of {more} more")
        subject = "the scope names"
        remedy = (
            "Name a camera in the scope that has tracks, track the camera that it "
            "names, or "
            + leaving_entries_out(
                split_step_id(reading.step_id)[0], "the step", recipe_scoped
            )
        )
        if not reading.by_scope:
            subject = "the steps that this step reads are of"
            remedy = (
                "Track that camera, or give the step a reference "
                '"tracks": {"step": <id>} to the step that does'
            )
        problems.append(
            Problem(
                reading.step_id,
                reading.where,
                f"{subject} {and_listed(shown)}. {remedy}",
            )
        )
    return problems


def _other_camera(
    entry: Entry,
    cameras: frozenset[str],
    variant: str | None,
    candidates: CameraCandidates,
) -> str:
    """What keeps a read of *entry* from *cameras*, ``""`` when nothing does."""
    read = candidates.of(entry, variant)
    if any(not candidate.camera for candidate in read):
        return ""
    if len(read) == 1 and read[0].camera not in cameras:
        return (
            f"{cameras_as_text(cameras)} of {entry_token(*entry)}, where the step "
            f"would read variant {read[0].variant!r} of camera {read[0].camera!r}"
        )
    tracked = {candidate.camera for candidate in candidates.of(entry)}
    missing = cameras - tracked
    if not tracked or "" in tracked or not missing:
        return ""
    return (
        f"{cameras_as_text(missing)} of {entry_token(*entry)}, which has tracks of "
        f"{cameras_as_text(tracked)} alone"
    )


def unknown_camera_in_scope(
    ds: Dataset, tracks_run_id: str | None, narrowing: Scope | None
) -> dict[Entry, tuple[str, ...]]:
    """Return the entries of *narrowing* whose tracks an unpinned read leaves out.

    Each has the variants of its rows. Empty when *tracks_run_id* names a variant,
    since the read is then not unpinned.
    """
    if tracks_run_id is not None:
        return {}
    _, unread = unpinned_read(ds, tracks_rows(ds))
    kept = narrow_target(frozenset(unread), narrowing)
    return {entry: variants for entry, variants in unread.items() if entry in kept}


def entries_to_track_again(
    unknown_camera: Collection[Entry], *, quarantined: Iterable[Entry] = ()
) -> frozenset[Entry]:
    """Return the entries that a graph tracks again, one run per camera.

    Every tracks row of such an entry is of unknown camera. A plan reads its entries
    from the tracks index, and so leaves the entry out as soon as another entry has
    readable tracks.

    Args:
        unknown_camera: The entries of :func:`unknown_camera_in_scope`.
        quarantined: The entries that have left the target which the result joins.
            None for the entries that the plan intends.
    """
    return frozenset(unknown_camera) - frozenset(quarantined)


def _has_several(entry: Entry, entry_cameras: Mapping[Entry, tuple[str, ...]]) -> bool:
    """Whether *entry_cameras* lists two or more cameras of *entry*."""
    return len(entry_cameras.get(entry, ())) > 1


def _names(
    cameras_named: Mapping[Entry, frozenset[str]], entry: Entry, camera: str
) -> bool:
    """Whether a scope that names *cameras_named* names *camera* of *entry*."""
    return entry not in cameras_named or camera in cameras_named[entry]


def _reading_media(recipe: Recipe, catalog: DeclarationCatalog) -> list[OpStepSpec]:
    """The op steps of *recipe* that read an entry's media."""
    found: list[OpStepSpec] = []
    for step in recipe.steps:
        if not isinstance(step, OpStepSpec) or step.kind not in catalog:
            continue
        op_cls = op_class_for_kind(step.kind)
        if op_cls is not None and issubclass(op_cls.Params, MediaInputParams):
            found.append(step)
    return found


def named_cameras(recipe: Recipe, catalog: DeclarationCatalog) -> dict[str, str]:
    """The camera that each step reading media names in its params."""
    found: dict[str, str] = {}
    for step in _reading_media(recipe, catalog):
        camera = step.params.get("camera")
        if isinstance(camera, str) and camera:
            found[step.id] = camera
    return found


def _unnamed_camera_message(entries: Sequence[Entry]) -> str:
    """What is wrong with *entries*, each of several cameras with one of no name."""
    shown = [entry_token(*entry) for entry in entries[:UNNAMED_CAMERA_SAMPLE]]
    if more := len(entries) - len(shown):
        shown.append(f"{more} more")
    return (
        f"These entries have several cameras, and one of them has no name in the media "
        f"index: {and_listed(shown)}. No step can read a camera without a name. Give "
        f"it one with Dataset.write_media_index([MediaIndexScope(files=(...), "
        f"group=..., sequence=..., camera=...)]), whose files are those of "
        f"that camera. A scope without these entries also plans"
    )


def _planned_ids(
    step_id: str, cameras: Mapping[str, tuple[str, ...]], bare_kept: Collection[str]
) -> tuple[str, ...]:
    """The planned ids of *step_id*, the bare one first."""
    if step_id not in cameras:
        return (step_id,)
    bare = (step_id,) if step_id in bare_kept else ()
    return bare + tuple(expanded_step_id(step_id, name) for name in cameras[step_id])


def _expanded_sources(step: Step, expanded: Collection[str]) -> dict[str, str]:
    """The steps of *expanded* that *step* reads, each with the first site naming it.

    An ``after`` orders the step and reads nothing, and a ``cameras`` reference reads
    every camera in one run, so neither expands the step.
    """
    views = {f"params.{name}" for name in view_references(step)}
    sources: dict[str, str] = {}
    for parent, where in references_of(step):
        site = where.partition("[")[0]
        if site != "after" and where not in views and parent in expanded:
            _ = sources.setdefault(parent, site)
    return sources


def _shared_cameras(
    step_id: str,
    holders: Mapping[str, tuple[str, ...]],
    sources: Mapping[str, str],
) -> tuple[tuple[str, ...], list[Problem]]:
    """The cameras that all of *holders* have, and a problem per one that lacks one.

    *holders* are the expanded steps of *sources*, and *step_id* itself where it has
    cameras of its own.
    """
    shared: list[str] = []
    problems: list[Problem] = []
    for camera in sorted({name for names in holders.values() for name in names}):
        having = [name for name, names in holders.items() if camera in names]
        lacking = [name for name in holders if name not in having]
        if not lacking:
            shared.append(camera)
        for name in lacking:
            problems.append(
                Problem(
                    step_id,
                    sources[having[0] if name == step_id else name],
                    f"camera {camera!r} is one that step {having[0]!r} runs for and "
                    f"step {name!r} does not, so step {step_id!r} cannot run for it. "
                    f"Narrow the plan to entries whose cameras both steps cover",
                )
            )
    return tuple(shared), problems


def _one_camera(
    step_id: str,
    camera: str,
    holders: Mapping[str, tuple[str, ...]],
    origins: Mapping[str, frozenset[str]],
) -> tuple[tuple[str, ...], list[Problem]]:
    """*camera* where all of *holders* have it, and the problem of the step naming it.

    *holders* are the expanded steps that *step_id* reads, and *origins* the steps
    whose own cameras each of them follows, which are the ones that take a camera. A
    holder that lacks *camera* is the only problem reported: *camera* is then likely
    mistyped, and the other cameras are no fault of the steps that run for them.
    """
    lacking = [
        f"step {name!r} runs for {_quoted(names)}"
        for name, names in holders.items()
        if camera not in names
    ]
    if lacking:
        message = (
            f"step {step_id!r} names camera {camera!r}, which a step that it reads "
            f"does not run for: {and_listed(lacking)}"
        )
        return (), [Problem(step_id, "params.camera", message)]
    others = sorted({name for names in holders.values() for name in names} - {camera})
    if not others:
        return (camera,), []
    having = [name for name, names in holders.items() if len(names) > 1]
    sources = sorted({origin for name in having for origin in origins[name]})
    message = (
        f"step {step_id!r} names camera {camera!r}, and it reads "
        f"{_steps(having)}, which also {'runs' if len(having) == 1 else 'run'} for "
        f"{'camera' if len(others) == 1 else 'cameras'} {_quoted(others)}. Either "
        f"leave camera unset on step {step_id!r}, or set camera to {camera!r} on "
        f"{_steps(sources)}"
    )
    return (camera,), [Problem(step_id, "params.camera", message)]


def _quoted(names: Sequence[str]) -> str:
    """*names* quoted, as prose."""
    return and_listed([repr(name) for name in names])


def cameras_as_text(names: Collection[str]) -> str:
    """The cameras *names* as prose, with a blank one as a camera without a name."""
    with_name = sorted(name for name in names if name)
    shown: list[str] = []
    if with_name:
        noun = "camera" if len(with_name) == 1 else "cameras"
        shown.append(f"{noun} {_quoted(with_name)}")
    if "" in names:
        shown.append("a camera without a name")
    return and_listed(shown)


def _steps(step_ids: Sequence[str]) -> str:
    """*step_ids* quoted, led by ``step`` or ``steps``."""
    return f"{'step' if len(step_ids) == 1 else 'steps'} {_quoted(step_ids)}"


def _copy(
    step: Step,
    step_id: str,
    renamed: Mapping[str, str],
    after: list[str],
    *,
    camera: str = "",
) -> Step:
    """*step* as the planned step *step_id*, reading *renamed* in place of its parents.

    A *camera* is set as the step's ``camera`` param.
    """
    params = dict(step.params)
    for name, ref in params_step_refs(step.params).items():
        value = params[name]
        if ref.step in renamed and isinstance(value, dict):
            params[name] = {**value, "step": renamed[ref.step]}
    if camera:
        params["camera"] = camera
    if isinstance(step, OpStepSpec):
        return step.model_copy(update={"id": step_id, "params": params, "after": after})
    return step.model_copy(
        update={
            "id": step_id,
            "params": params,
            "after": after,
            "inputs": [
                _renamed(item, renamed) if isinstance(item, StepRef) else item
                for item in step.inputs
            ],
            "tracks": None if step.tracks is None else _renamed(step.tracks, renamed),
        }
    )


def _renamed(ref: StepRef, renamed: Mapping[str, str]) -> StepRef:
    """*ref* with the step it names replaced where *renamed* has it."""
    return ref.model_copy(update={"step": renamed.get(ref.step, ref.step)})
