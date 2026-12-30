"""What a recipe file is, and what a request beside it holds.

Two documents, kept apart on purpose.

The **recipe** is the pipeline and nothing else: which steps, with which params,
wired to which other steps. It is portable across datasets, so it never holds a
resolved ``run_id`` -- those are dataset state -- and it never holds a
submission's choices, so two people running the same analysis over different
subsets are running the same recipe. A step may name split roles or sequence tags
(:class:`RecipeScope`). Which entries those names select is each dataset's
answer, which a plan gives.

The **request** is one submission of one recipe against one dataset. It holds
what the recipe must not: which entries, whether a shortfall may proceed, who
asked, and the out-of-graph pins, each of which replaces a step with the run it
names, so the step is never executed. It is defined here rather than where it is
written because ``plan_pipeline`` takes ``request=`` and resolves each bound step
as its pinned run; writing the file and minting the execution ids into it belong
to the phase that executes.

**One place per fact.** Cross-step references live in the step body at the exact
site they will be substituted, so there is no separate ``edges`` array to drift
from the bodies -- :func:`~mosaic.core.pipeline.graph.topo.edges` is a derived
read-only view for a canvas. The one explicit list is ``after``, which is
ordering-only and corresponds to nothing in the payload.

**No pandas, no numpy, no feature registry.** Parsing a recipe has to be cheap
enough that a release gate and a status endpoint can do it on every tick, so this
module declares its own strict base rather than importing the one that lives
beside the loaders.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from typing import Annotated, ClassVar, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from mosaic.core.entry import Entry
from mosaic.core.filter_bounds import check_one_filter_per_boundary
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import SPLIT_ROLES, SplitRole
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.label_controls import LabelBehavior, LabelMask, LabelRemap
from mosaic.core.pipeline.label_series import LabelRevisionRef, refuse_other_tag_key
from mosaic.core.pipeline.summary_arguments import KeyValue
from mosaic.core.scope import Scope
from mosaic.core.strict_model import is_none
from mosaic.core.wording import and_listed

from .expand import expand_repeats
from .step_ids import expanded_step_id, held_ids, split_step_id, step_scope_of

__all__ = [
    "UnknownCameraWire",
    "BOUND_STATUS",
    "COMPLETE_STATUSES",
    "REQUEST_HOLD_FLOOR_HOURS",
    "BoundRef",
    "CleanupMode",
    "CleanupPolicy",
    "CleanupSpec",
    "CleanupTarget",
    "ComputedRun",
    "FeatureStepSpec",
    "GraphModel",
    "OpStepSpec",
    "Recipe",
    "Request",
    "RetirementKeeper",
    "RetirementSpec",
    "SCHEMA_VERSION",
    "Step",
    "StepRef",
    "StepRun",
    "StepStatus",
    "TRACKS_INPUT",
    "canonical_number",
    "canonical_params",
    "params_step_refs",
    "references_of",
    "refuse_pins_beside_apply",
    "referenced_step_ids",
    "data_parents",
]

SCHEMA_VERSION: Final = 1
"""The recipe format this module reads and writes.

A file declaring a *newer* version is refused rather than read under the wrong
rules, the same call ``core.manifest`` makes. There is no older version yet.
"""

TRACKS_INPUT: Final = "tracks"
"""The literal naming the dataset's standardized tracks as a feature input.

Deliberately not a ``StepRef``: ``tracks`` is a dataset root rather than a step,
and a graph may read it without any step having produced it.
"""


_EXACT_INTEGER_BOUND: Final = 2**53
"""Below this magnitude every integer is exactly a float, and back.

RFC 8785 writes a number by its value, so ``5.0`` and ``5`` are one number. A
float at or past the bound may not name the integer it prints as, so it is left
a float rather than turned into a different number.
"""


def canonical_number(value: JsonValue) -> JsonValue:
    """*value* with every whole-number float written as an integer.

    A step's ``params`` are free JSON, so ``5.0`` and ``5`` would otherwise stay
    two values and name two recipes. Which one a recipe holds depends on who
    wrote it: a hand-written file keeps ``5.0``, and a client that serializes
    through JavaScript sends ``5``. This follows the number rule of RFC 8785:
    a finite float with an integral value below 2**53 becomes that integer, and
    ``-0.0`` becomes ``0``. A ``bool`` is left as it is, NaN and the
    infinities are left as they are, and lists and mappings are walked.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if (
            math.isfinite(value)
            and value.is_integer()
            and abs(value) < _EXACT_INTEGER_BOUND
        ):
            return int(value)
        return value
    if isinstance(value, list):
        return [canonical_number(item) for item in value]
    if isinstance(value, dict):
        return {key: canonical_number(item) for key, item in value.items()}
    return value


def canonical_params(params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A step's *params* in the one form that a recipe holds them.

    Every whole-number float is written as an integer
    (:func:`canonical_number`), and the ``cameras`` list of a top-level step
    reference is sorted, since its order carries no meaning. Applied when a
    recipe is parsed, so the plan, the saved file, the digest and the step that
    runs all see one value.
    """
    return {
        key: _sorted_cameras(canonical_number(value)) for key, value in params.items()
    }


def _sorted_cameras(value: JsonValue) -> JsonValue:
    """*value*, with the ``cameras`` list of a step reference sorted.

    A list that holds anything but names is left for :class:`ParamsStepRef` to
    refuse, because sorting it can raise a ``TypeError`` before the validation.
    """
    if not isinstance(value, dict) or "step" not in value:
        return value
    cameras = value.get("cameras")
    if not isinstance(cameras, list):
        return value
    names = [camera for camera in cameras if isinstance(camera, str)]
    if len(names) != len(cameras):
        return value
    return {**value, "cameras": list[JsonValue](sorted(names))}


type StepParams = Annotated[dict[str, JsonValue], AfterValidator(canonical_params)]
"""A step's params, normalized as they are parsed."""


class GraphModel(BaseModel):
    """Strict base for every model in this package.

    ``extra="forbid"`` throughout, because a recipe is a document a human writes
    by hand and a typo silently ignored is a step that does not do what its
    author read.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")


class UnknownCameraWire(GraphModel):
    """An entry whose tracks a read that names no variant leaves out.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        tracks_variants: The variants of its rows of unknown camera.
    """

    group: str
    sequence: str
    tracks_variants: tuple[str, ...]


class StepRef(GraphModel):
    """A reference to another step in this graph, at the site it substitutes.

    ``pattern`` is meaningful only where the reference lands in a params field
    typed ``ArtifactSpec``, whose ``_derive_pattern`` defaults to ``*.parquet``
    and would otherwise resolve the wrong file out of a producer that writes more
    than one -- ``extract-templates`` being the documented case. Empty everywhere
    else, and validated against the target field's type by ``validate``.
    """

    step: str
    pattern: str = ""

    @model_validator(mode="after")
    def _step_is_named(self) -> Self:
        if not self.step.strip():
            raise ValueError("a step reference must name a step")
        return self


class ParamsStepRef(StepRef):
    """A step reference in a params field, which some fields may give more.

    ``remap``, ``mask`` and ``behavior`` are the controls of the labels source the
    reference becomes. They are meaningful only at a labels field. ``cameras``
    names the cameras of the step whose views a ``CameraViews`` field reads,
    ``"all"`` for every one, and is meaningful only there. ``validate`` refuses
    each anywhere else. A step's ``inputs`` and ``tracks`` are plain
    :class:`StepRef`, which accepts none of them.
    """

    remap: LabelRemap = None
    mask: LabelMask = None
    behavior: LabelBehavior = None
    cameras: Literal["all"] | list[str] | None = None

    @model_validator(mode="after")
    def _cameras_are_named_once(self) -> Self:
        if not isinstance(self.cameras, list):
            return self
        if not self.cameras:
            raise ValueError('cameras names no camera; list them, or write "all"')
        repeated = sorted(
            camera for camera, times in Counter(self.cameras).items() if times > 1
        )
        if repeated:
            msg = f"cameras names {and_listed(repeated)} more than once"
            raise ValueError(msg)
        return self


class StepRun(GraphModel):
    """The run arguments that reach a feature's identity, and only those.

    Typed rather than a free ``dict`` of run kwargs, because the distinction is
    load-bearing: ``compute_run_id`` covers the frame range, the overlap width
    and the declared merge, and covers nothing else a caller might put beside
    them. A throughput knob (worker counts, parallel mode) changes runtime rather
    than output, so it is a property of the machine a step lands on and not of
    the recipe; ``overwrite`` is refused outright, because it mutates content
    under a stable address and a concurrent downstream reader would get a mixed
    read its own ``run_id`` records nothing about.

    ``extra="forbid"`` is what turns each of those from a convention into a
    parse error.
    """

    filter_start_frame: int | None = None
    filter_end_frame: int | None = None
    filter_start_time: float | None = None
    filter_end_time: float | None = None
    overlap_frames: int = 0
    join: InputJoin | None = Field(default=None, exclude_if=is_none)
    """How the later inputs of a step of several inputs merge onto input 0.

    Left out of a dump while unset, so a recipe without it keeps its digest.
    """

    @model_validator(mode="after")
    def _one_filter_per_boundary(self) -> Self:
        """Each boundary is set as a frame or as a time, as a run reads it."""
        check_one_filter_per_boundary(
            self.filter_start_frame,
            self.filter_end_frame,
            self.filter_start_time,
            self.filter_end_time,
        )
        return self


def _written_tag_value(value: KeyValue) -> KeyValue:
    """*value* as a recipe writes it, a whole number as an integer."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"the tag value {value} is not a finite number")
    canonical = canonical_number(value)
    assert isinstance(canonical, (str, int, float))
    return canonical


class RecipeScope(GraphModel):
    """The entries a recipe step covers, by names that several datasets can share.

    Roles and the values of one tag join as OR. Several tags, and the two keys,
    join as AND. Each key is left out of a dump while unset, and a set one is
    written in one form, so two spellings of a scope name one recipe.

    Attributes:
        roles: Split roles, whose groups the dataset's manifest names.
        sequence_tags: The wanted values by sequence tag name, as
            ``tagged_scope`` takes them. An empty list names a ``label`` tag,
            which takes no value.
    """

    roles: list[SplitRole] | None = Field(
        default=None, min_length=1, exclude_if=is_none
    )
    sequence_tags: dict[str, list[KeyValue]] | None = Field(
        default=None, min_length=1, exclude_if=is_none
    )

    @field_validator("roles")
    @classmethod
    def _roles_in_their_order(
        cls, roles: list[SplitRole] | None
    ) -> list[SplitRole] | None:
        if roles is None:
            return None
        return [role for role in SPLIT_ROLES if role in roles]

    @field_validator("sequence_tags")
    @classmethod
    def _values_in_their_order(
        cls, tags: dict[str, list[KeyValue]] | None
    ) -> dict[str, list[KeyValue]] | None:
        """Each tag's values once, sorted by their JSON text.

        The text keeps ``1`` and ``true`` apart, which compare equal.
        """
        if tags is None:
            return None
        written: dict[str, list[KeyValue]] = {}
        for name, values in tags.items():
            if not name.strip():
                raise ValueError("a sequence tag must have a non-empty name")
            by_text = {
                json.dumps(found): found for found in map(_written_tag_value, values)
            }
            written[name] = [by_text[text] for text in sorted(by_text)]
        return written

    @model_validator(mode="after")
    def _names_something(self) -> Self:
        if self.roles is None and self.sequence_tags is None:
            raise ValueError("a scope names roles, sequence_tags, or both")
        return self


class _StepBase(GraphModel):
    """What every step carries, whatever it runs."""

    id: str
    after: list[str] = Field(default_factory=list)
    """Ordering-only edges: this step runs after those, with no data reference.

    ``transcode -> trex`` is the case -- the tracker's identity has no term for
    the media it read, so nothing in the payload records the dependency. No rule
    restricts where one may go. An edge enters no identity, so a step whose
    identity should cover what it reads takes a reference instead.
    """

    scope: RecipeScope | None = Field(default=None, exclude_if=is_none)
    """The split roles or sequence tags whose entries this step covers.

    Left out of a dump while unset, so a recipe without it keeps its digest.
    """

    @model_validator(mode="after")
    def _id_is_named(self) -> Self:
        if not self.id.strip():
            raise ValueError("a step must have a non-empty id")
        return self


class FeatureStepSpec(_StepBase):
    """One feature run: a slug, its inputs, its params, its run arguments."""

    type: Literal["feature"] = "feature"
    feature: str
    inputs: list[Literal["tracks"] | StepRef] = Field(
        default_factory=lambda: [TRACKS_INPUT]
    )
    tracks: StepRef | None = None
    """Which tracks variant to read, as the step that produces it.

    Substituted to ``--tracks-run-id <variant>``. The substitution target is the
    **tracks variant**, which is a different identifier from the producing op's
    run id; they coincide today only because the tracker variant payload is an
    unwrapped passthrough of the settings.
    """
    params: StepParams = Field(default_factory=dict)
    run: StepRun = Field(default_factory=StepRun)


class OpStepSpec(_StepBase):
    """One op run: a kind and its settings.

    A step names no entries. It may name split roles or sequence tags
    (``scope``). Which entries it covers is the plan's answer, not the recipe's,
    and it is given to the op as an argument. One recipe therefore runs over
    several datasets.
    """

    type: Literal["op"] = "op"
    kind: str
    params: StepParams = Field(default_factory=dict)


type Step = Annotated[FeatureStepSpec | OpStepSpec, Field(discriminator="type")]


class Recipe(GraphModel):
    """A pipeline as a file: steps and the references between them.

    Structural validation only -- unique ids and references that resolve.
    Whether a slug exists, whether its params validate, whether the graph is
    acyclic and whether two steps may be connected are semantic questions that
    need the registries, and they live in ``validate``.
    """

    schema_version: int = SCHEMA_VERSION
    name: str = ""
    steps: list[Step] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _expand_repeats(cls, data: object) -> object:
        """Expand each ``repeat`` item, so the recipe holds its steps in full.

        Every reader parses through here, so the canonical form, the digest and
        the saved file are those of the expanded steps (``expand.py``).
        """
        return expand_repeats(data)

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        if self.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"recipe schema_version {self.schema_version} is newer than this "
                f"mosaic understands ({SCHEMA_VERSION}); upgrade mosaic to read it"
            )
        known: set[str] = set()
        for step in self.steps:
            if step.id in known:
                raise ValueError(f"duplicate step id: {step.id!r}")
            known.add(step.id)
        for step in self.steps:
            for referenced, where in references_of(step):
                if referenced not in known:
                    raise ValueError(
                        f"step {step.id!r} references unknown step "
                        f"{referenced!r} at {where}. Declared: {sorted(known)}"
                    )
                if referenced == step.id:
                    raise ValueError(f"step {step.id!r} references itself at {where}")
        return self

    def step(self, step_id: str) -> Step:
        """The step with this id, or ``KeyError``."""
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(f"no step {step_id!r} in this recipe")

    @property
    def ids(self) -> tuple[str, ...]:
        """Every step id, in declaration order."""
        return tuple(step.id for step in self.steps)


def references_of(step: Step) -> list[tuple[str, str]]:
    """Every ``(referenced step id, where)`` one step names, ``after`` included.

    One walk, used by validation here and by the topology module, so a new
    reference site cannot be added to the model and forgotten by the ordering.
    """
    found: list[tuple[str, str]] = []
    if isinstance(step, FeatureStepSpec):
        for position, item in enumerate(step.inputs):
            if isinstance(item, StepRef):
                found.append((item.step, f"inputs[{position}]"))
        if step.tracks is not None:
            found.append((step.tracks.step, "tracks"))
    for field_name, ref in params_step_refs(step.params).items():
        found.append((ref.step, f"params.{field_name}"))
    for position, after in enumerate(step.after):
        found.append((after, f"after[{position}]"))
    return found


def params_step_refs(params: Mapping[str, JsonValue]) -> dict[str, ParamsStepRef]:
    """The top-level params fields holding a step reference.

    A params reference is a mapping carrying a ``step`` key, because ``params``
    is typed open -- an op passes arbitrary settings through to an external tool,
    and a feature's params are validated by its own model rather than by this
    one. Detecting the shape here means the recipe format needs no second
    declaration of which fields may be references, and no author-supplied label
    to mark one.

    **Top-level only**, matching ``resolve_references`` and
    ``Params.identity_dump()``. The dump asks a nested model for its own dump, and
    no reference is found below the top level. A reference buried inside a nested
    dict would be substituted by neither, so finding one here would promise
    something the resolver does not do.

    Raises:
        ValueError: A mapping carries ``step`` alongside a key ``ParamsStepRef``
            does not declare. Refused rather than ignored: it is a reference its
            author expected to be honoured.
    """
    found: dict[str, ParamsStepRef] = {}
    for name, value in params.items():
        if isinstance(value, dict) and "step" in value:
            try:
                found[name] = ParamsStepRef.model_validate(value)
            except Exception as exc:
                raise ValueError(
                    f"params.{name} looks like a step reference but is not a "
                    f"valid one: {exc}"
                ) from exc
    return found


def referenced_step_ids(ref: ParamsStepRef) -> tuple[str, ...]:
    """The steps that a params reference of a planned recipe names.

    A plan writes the reference of a ``CameraViews`` field with the step of its first
    camera and the explicit list of cameras, and it then names the step of each
    (:func:`~.cameras.expand_cameras`). Any other reference names its one step.
    """
    if not isinstance(ref.cameras, list):
        return (ref.step,)
    base = split_step_id(ref.step)[0]
    return tuple(expanded_step_id(base, camera) for camera in ref.cameras)


def data_parents(step: Step) -> tuple[str, ...]:
    """The steps whose identity reaches this one's, ``after`` excluded."""
    found: list[str] = []
    if isinstance(step, FeatureStepSpec):
        found.extend(item.step for item in step.inputs if isinstance(item, StepRef))
        if step.tracks is not None:
            found.append(step.tracks.step)
    for reference in params_step_refs(step.params).values():
        found.extend(referenced_step_ids(reference))
    return tuple(dict.fromkeys(found))


class BoundRef(GraphModel):
    """An artifact this graph did not produce, pinned by the submission.

    What makes "run t-SNE over the speed feature I computed last month"
    expressible: bind the speed step to that run. A bound step is the run it
    names and is never executed. Its ``run_id`` is the pinned one, its storage is
    ``feature``, which must be the step's own output storage, and the steps below
    it read that run. It lives on the request rather than in the recipe, so the
    recipe stays portable and free of resolved identifiers while the binding is
    recorded where it is auditable.

    **It pins only.** Params are never bound, or the digest would stop describing
    the work it names.
    """

    feature: str
    run_id: str


BOUND_STATUS: Final = "bound"
"""The status of a step that a submission binds to a run.

The step is the pinned run: it is never executed, so it computes nothing, and
the steps below it read that run. It counts as complete
(:data:`COMPLETE_STATUSES`). A plan word, never an inventory status.
"""

type StepStatus = Literal[
    "absent", "partial", "complete", "complete-but-drifted", "inconsistent", "bound"
]
"""What a planned step's artifact adds up to (an ``ArtifactStatus``), or
:data:`BOUND_STATUS`.

Spelled flat rather than as a union with ``ArtifactStatus``, which a JSON Schema
renders as an ``anyOf`` that the ``plan_recipe`` output schema has no room for. A
test asserts it is ``ARTIFACT_STATUSES`` and ``bound``. Defined here, where
:class:`BoundRef` is, because a status read and the MCP tool models declare
fields over it and load no pandas.
"""


COMPLETE_STATUSES: Final[frozenset[StepStatus]] = frozenset(
    {"complete", "complete-but-drifted", BOUND_STATUS}
)
"""The statuses that mean there is nothing left to compute.

``bound`` is a step that the submission binds to a run: it is that run, and is
never executed.

``complete-but-drifted`` is here deliberately: a drifted run is complete and
loadable, and superseded is not invalid. An op step in it is served, unless its op
names the tables whose sources changed (``Op.compares_written_tables``). A feature
step in it still recomputes the drifted entries inside its target
(``PlannedStep.drift_work``). Whether a step runs is
``PlannedStep.is_complete``.
"""


REQUEST_HOLD_FLOOR_HOURS: Final = 1.0
"""The fewest hours a request that has ended holds the runs it recorded or bound.

A cleanup holds them for ``max(min_age_hours, this)``, so a policy of
``min_age_hours: 0`` cannot remove the output of a request that just finished.
"""

type CleanupMode = Literal["none", "superseded"]
"""Whether a plan reports, and a submission removes, the superseded runs."""


class CleanupPolicy(GraphModel):
    """Which superseded feature runs a cleanup keeps by age and by recency.

    Fixed by whoever runs the cleanup: the operator of an MCP server, or the
    person running the CLI. It is never a tool argument.

    Attributes:
        keep_newest: How many superseded runs of each storage to keep, the
            newest by ``finished_at`` first.
        min_age_hours: The youngest a run may be and be removed, in hours.
    """

    keep_newest: int = Field(default=1, ge=0)
    min_age_hours: float = Field(default=24.0, ge=0)


class CleanupTarget(GraphModel):
    """One feature run a submission approved for removal."""

    storage: str
    run_id: str


class CleanupSpec(GraphModel):
    """The cleanup a request runs after its steps, as it was approved at submit.

    Attributes:
        mode: Which runs it removes.
        policy: The policy the plan was computed under.
        execution_id: The cleanup's attempt, whose run-log records each run it
            removed or kept.
        approved: The runs the reviewed plan found removable. The cleanup
            removes no other run, and keeps any of these that is no longer
            removable when it runs.
        fingerprint: The fingerprint of the plan the submission reviewed.
        retired: The digests of the saved recipes this submission retired: the
            runs their requests wrote were judged as candidates, wherever they
            sit. It applies to this submission alone. Left out of the request
            file when empty, because an older mosaic refuses a key it does not
            know.
    """

    mode: Literal["superseded"] = "superseded"
    policy: CleanupPolicy = Field(default_factory=lambda: CleanupPolicy())
    execution_id: str
    approved: list[CleanupTarget] = Field(default_factory=list)
    fingerprint: str = ""
    retired: list[str] = Field(default_factory=list)


def refuse_blank_tracks_variant(tracks_run_id: str | None) -> None:
    """Refuse a tracks variant that is set and names nothing.

    Args:
        tracks_run_id: The tracks variant a request or keeper names, or ``None``.

    Raises:
        ValueError: If *tracks_run_id* is blank.
    """
    if tracks_run_id is not None and not tracks_run_id.strip():
        raise ValueError(
            "tracks_run_id names no variant; leave it unset to read each "
            "entry's one variant"
        )


class RetirementKeeper(GraphModel):
    """A pipeline that stays when recipes are retired: its recipe, scope and sources.

    The runs its plan expects are never removed, and the runs of the storages it
    names are judged against what it expects there. The recipe travels as a
    document, because the pipeline's current version may be one no request has
    saved yet.

    ``tag_revision`` and ``tracks_run_id`` are left out of a dump when ``None``,
    and ``scoring_revisions`` while it is empty, so a retirement without them reads
    in an older mosaic and keeps the run id it had.

    Attributes:
        recipe: The recipe of the pipeline's current version.
        scope: The entries to plan it over. An unset one is all.
        tag_revision: The revision of the tag table that its steps reading it
            are planned against, as a submission records it. It names the key
            ``dataset``. ``None`` plans against the latest indexed revision.
        scoring_revisions: The revision of each scoring that its steps reading
            one without naming a revision are planned against, as a submission
            records it, by the scoring's key. A key left out plans against the
            latest indexed revision.
        tracks_run_id: The tracks variant that each feature step without a
            ``tracks`` reference reads, as a submission records it. ``None``
            reads each entry's one variant, and an entry of two variants leaves
            the step unresolved.
    """

    recipe: Recipe
    scope: Scope = Field(default_factory=Scope)
    tag_revision: LabelRevisionRef | None = None
    scoring_revisions: dict[str, int] = Field(default_factory=dict)
    tracks_run_id: str | None = None

    @model_validator(mode="after")
    def _tag_revision_names_the_dataset_table(self) -> Self:
        if self.tag_revision is not None:
            refuse_other_tag_key(self.tag_revision)
        return self

    @model_validator(mode="after")
    def _tracks_variant_is_named(self) -> Self:
        refuse_blank_tracks_variant(self.tracks_run_id)
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_sources(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        dumped: dict[str, object] = handler(self)
        if self.tag_revision is None:
            _ = dumped.pop("tag_revision", None)
        if not self.scoring_revisions:
            _ = dumped.pop("scoring_revisions", None)
        if self.tracks_run_id is None:
            _ = dumped.pop("tracks_run_id", None)
        return dumped


class RetirementSpec(GraphModel):
    """A retirement as it was approved, which its removal judges again.

    Attributes:
        retire: The digests of the retired recipes, in the current canonical
            form, without the digests the plan did not retire.
        keepers: The pipelines that stay.
        policy: The policy the plan was computed under.
        approved: The runs the reviewed plan found removable. The removal
            removes no other run, and keeps any of these that is no longer
            removable when it runs.
        planned_at: The instant the plan judged at. A request of a retired
            recipe created at or after it is not retired.
        fingerprint: The fingerprint of the reviewed plan.
    """

    retire: list[str] = Field(default_factory=list)
    keepers: list[RetirementKeeper] = Field(default_factory=list)
    policy: CleanupPolicy = Field(default_factory=lambda: CleanupPolicy())
    approved: list[CleanupTarget] = Field(default_factory=list)
    planned_at: str
    fingerprint: str = ""


class ComputedRun(GraphModel):
    """One run that a request's plan had left to compute when it was submitted.

    A submission records its runs beside its request file
    (:func:`~.store.save_computes`), and a later submission compares its own
    with them, whatever its recipe, to find a request that computes the same
    run.

    Attributes:
        step: The step of the request that computes it.
        storage: Where a feature run's outputs live, empty for an op.
        run_id: The run's identifier at submit.
        whole: Whether the step computes the run as one piece, whatever its
            entries: a feature that fits or names its run by its entries, or an
            op that takes no scope. Two requests computing such a run duplicate
            it over any entries. Two computing any other run duplicate it only
            over entries they share.
    """

    step: str
    storage: str
    run_id: str
    whole: bool = False


def refuse_pins_beside_apply(
    pins: Mapping[str, str] | None, applies_request_id: str | None
) -> None:
    """Refuse pins given beside an ``applies_request_id``.

    An apply derives its pins from the request it names, so a call names one
    source of pins. Empty pins are none.

    Raises:
        ValueError: *pins* holds a pin and *applies_request_id* is given.
    """
    if pins and applies_request_id is not None:
        raise ValueError(
            "pins and applies_request_id are both given; an apply derives its "
            "pins from the request it names"
        )


class Request(GraphModel):
    """One submission of one recipe against one dataset.

    Holds no ``run_id`` of its own beyond the explicit ``bind`` and ``pins``: the
    execution ids are *assigned* before anything runs, which is what makes this
    document complete at submit rather than filled in as work lands.

    ``step_executions`` is the load-bearing part. A step that re-resolved its
    input by *feature name* at its own start would fall through to the
    latest-run rule, which is wall clock -- so two requests on one dataset
    running the same feature with different params would cross-bind, the second
    step of one picking up the other's output because its index row landed a
    second later. Naming the parent's attempt removes the ambiguity: a step reads
    *its own parent's* run-log for the identity to pin.

    ``step_versions`` is why a request survives an upgrade. The recipe digest
    identifies the *recipe*; only this map identifies *what ran*, because a
    mosaic upgrade that bumps a producer's ``version`` moves every identifier
    below it. Resolved once at request start and read from here by a step
    re-planning itself, so one request cannot span two identity regimes with its
    early steps under the old versions and its later ones under the new.

    It covers **every** step rather than only the feature ones. An op's version
    is a visible segment of its run identifier rather than a hash term, so a bump
    there makes the step read as absent instead of as complete -- waste rather
    than corruption, but the same request spanning two regimes either way.
    """

    request_id: str
    recipe_digest: str
    owner: str = ""
    created_at: str = ""
    scope: Scope = Field(default_factory=Scope)
    """Narrow the graph to what this selector names. An unset one is all."""
    bind: dict[str, BoundRef] = Field(default_factory=dict)
    allow_partial: bool = False
    """Whether a coverage shortfall may proceed.

    The explicit gesture a refusal asks for, and it lives here so a worker reads
    it with no control plane. For a ``scope_dependent`` step it answers a
    scientific question rather than a maintenance one: a model fitted on 89
    sequences is a different model from one fitted on 90.
    """
    max_concurrent_steps: int | None = None
    step_executions: dict[str, str] = Field(default_factory=dict)
    """Which attempt each step is, assigned before anything runs."""
    step_versions: dict[str, str] = Field(default_factory=dict)
    """The version each step's producer declared when this request was made."""
    camera_targets: dict[str, list[Entry]] = Field(default_factory=dict)
    """The entries of each per-camera step at submission, by planned id, sorted.

    A step that expands over the cameras of its own entries has a key for each of its
    planned ids, its recipe id included when that is planned. So has a step that is
    not expanded and reads one tracks variant that the plan chose. The entries are those
    before ``step_scopes`` narrow the step, and an empty list names no entry. A later
    plan of the request keeps each entry under the id that covered it, whatever
    cameras the media index lists by then. Left out of the request file when empty,
    so a request without a per-camera step reads in an older mosaic.
    """
    submitted_entries: list[Entry] | None = None
    """The entries of the submission, before any step scope.

    Those that the plan covered, and those that a conversion step of the recipe had
    yet to convert. Sorted. A later plan of the request covers these entries, one
    that is still to be converted once it is. A video or an export added since stays
    out, whether or not a tracker or a conversion has run over it. An entry of a raw
    file that names no sequence is not known before it is converted, so every such
    entry that the recipe's formats give is covered too.
    Recorded for a recipe with a step that runs and writes tracks from videos. Such
    a request file is refused by an older mosaic. ``None`` for any other recipe, and
    left out of the request file then; a plan of a request without it reads the
    tracks index and the media index.
    """
    step_scopes: dict[str, Scope] = Field(default_factory=dict)
    """Narrow one step, keyed by step id; intersected with ``scope``.

    A key is a step of the recipe, for each camera that a plan expands it over and
    that no bind holds to a run, or ``<step>@<camera>``
    (:func:`~.step_ids.step_scope_of`).

    A train/test split is two step scopes over one request: the fitting steps
    narrowed to the training groups and the scoring step to the test groups.
    Left out of the request file when empty, so a request without one reads
    in an older mosaic.
    """

    selections: dict[str, str] = Field(default_factory=dict)
    """The saved selection each scope came from, for display.

    The key ``""`` is the request's ``scope`` and a step id is that step's entry of
    ``step_scopes``, as in ``{"": "day1", "fit": "train"}``. ``scope`` and
    ``step_scopes`` hold the resolved entries, so a selection deleted or replaced
    afterwards changes nothing the request ran over. Left out of the request file
    when empty, so a request made without a selection reads in an older mosaic.
    One made through a selection does not, because the model refuses a key it does
    not know.
    """

    tracks_run_id: str | None = None
    """The tracks variant that each feature step without a ``tracks`` reference reads.

    ``None`` leaves each entry's one variant to the step, which refuses an entry
    of two. Left out of the request file when ``None``, so a request without one
    reads in an older mosaic.
    """

    labels_run_ids: dict[str, str] = Field(default_factory=dict)
    """The labels variant that each feature step reading a label kind reads, by kind.

    A step whose params read the kind, and that names no variant through a labels
    reference, reads the variant named here, as ``mosaic run --feature`` does
    with ``--labels-run-id``. A kind left out leaves each entry's one variant to
    the step, which refuses an entry of two. Left out of the request file when
    empty, so a request without one reads in an older mosaic.
    """

    tag_revision: LabelRevisionRef | None = None
    """The revision of the tag table that each step reading it reads, or ``None``.

    It names the key ``dataset``. A reference without a ``revision``, and ``None``,
    mean the latest indexed revision, which a submission records when a step reads
    the table. Left out of the request file when ``None``, so a request without
    one reads in an older mosaic.
    """

    scoring_revisions: dict[str, int] = Field(default_factory=dict)
    """The revision of each scoring that the steps reading it without one read.

    Keyed by the scoring's key in the ``behavior`` series. A reference that names a
    ``revision`` reads it, and every other reference reads the revision recorded
    here, whichever revision is indexed later. A submission records the revision
    its plan read for each such key. A recorded revision selects within the
    reference's own ``origin_uuid``. Left out of the request file while empty, so a
    request without one reads in an older mosaic.
    """

    pins: dict[str, str] = Field(default_factory=dict)
    """The run each pinned step serves, keyed by step id.

    A pin names a finished run of a step that fits over its scope. The pinned
    step is not executed, reads complete over any scope, and the steps below
    it derive their identity from the run. Left out of the request file when empty, so a
    request without one reads in an older mosaic.
    """

    refit: list[str] = Field(default_factory=list)
    """The steps to fit again under their run ids, by step id, or by
    ``<step>@<camera>`` for one camera of a step that a plan expands. The step's id
    names each camera that no bind or pin holds to a run.

    A refit is the intent of one submission, and the recipe holds no such key. Each
    named step is a feature step that fits, neither bound nor pinned, and fits once
    under the execution id the request assigns it. Left out of the request file
    when empty, and a request without one then reads in an older mosaic.
    """

    definitions: dict[str, str] = Field(default_factory=dict)
    """The full digest that each bare ``def:<name>`` step was planned at, by name.

    Taken from the plan the request records, whose ``def:`` steps each name one
    version. A bare ``def:<name>`` resolves through it, and a version made current
    after submit changes none of the request's steps. A step naming a digest
    resolves to that digest. The request file omits the field when it is empty,
    and a request of built-ins only then reads in an older mosaic.
    """

    applies_request_id: str | None = None
    """The finished request whose fit this request applies, or ``None``.

    The request then records the pins, the tracks variant and the locked steps
    derived from it (:func:`~.apply.derive_applied_fit`), and a plan read from
    it takes them from here and does not read the named request again. Left
    out of the request file when ``None``, so a request without one reads in
    an older mosaic.
    """

    locked: list[str] = Field(default_factory=list)
    """The steps an apply keeps as the named request ran them, in topological order.

    Every step that fits and every step one reads. Empty for a request that
    applies nothing, and left out of the request file then.
    """

    cleanup: CleanupSpec | None = None
    """The superseded runs to remove after every step finished, or ``None``.

    Left out of the request file when ``None``, so a request without one reads
    in an older mosaic. One with it does not, which is why a managed dataset
    refuses it.
    """

    @model_validator(mode="after")
    def _step_scopes_name_steps_by_entry(self) -> Self:
        for step_id, narrowed in self.step_scopes.items():
            if not step_id.strip():
                raise ValueError("step_scopes holds a scope under an empty step id")
            if narrowed.addresses_cameras:
                raise ValueError(
                    f"step_scopes[{step_id!r}] names cameras. A step scope "
                    f"narrows the (group, sequence) entries a step covers."
                )
        return self

    @model_validator(mode="after")
    def _tracks_variant_is_named(self) -> Self:
        refuse_blank_tracks_variant(self.tracks_run_id)
        return self

    @model_validator(mode="after")
    def _labels_variants_are_named(self) -> Self:
        for kind, variant in self.labels_run_ids.items():
            if not kind.strip():
                raise ValueError("labels_run_ids names a variant under an empty kind")
            if not variant.strip():
                raise ValueError(
                    f"labels_run_ids[{kind!r}] names no variant; leave the kind out "
                    f"to read each entry's one variant"
                )
        return self

    @model_validator(mode="after")
    def _tag_revision_names_the_dataset_table(self) -> Self:
        if self.tag_revision is not None:
            refuse_other_tag_key(self.tag_revision)
        return self

    @model_validator(mode="after")
    def _applied_request_is_named(self) -> Self:
        if self.applies_request_id is not None and not self.applies_request_id.strip():
            raise ValueError(
                "applies_request_id names no request; leave it unset for a "
                "request that applies no fit"
            )
        return self

    @model_validator(mode="after")
    def _bind_targets_are_named(self) -> Self:
        for step_id, bound in self.bind.items():
            if not bound.feature.strip():
                raise ValueError(f"bind[{step_id!r}] names no feature")
            if not bound.run_id.strip():
                raise ValueError(
                    f"bind[{step_id!r}] names no run_id; a bind exists to pin one"
                )
        return self

    @model_validator(mode="after")
    def _pins_name_a_step_and_a_run(self) -> Self:
        for step_id, run_id in self.pins.items():
            if not step_id.strip():
                raise ValueError("pins holds a run under an empty step id")
            if not run_id.strip():
                raise ValueError(
                    f"pins[{step_id!r}] names no run_id; a pin exists to name one"
                )
            if step_id in self.bind:
                raise ValueError(
                    f"step {step_id!r} is both bound and pinned. A bind replaces "
                    f"the step's inputs and a pin keeps them; give it one of the two"
                )
        return self

    @model_validator(mode="after")
    def _refit_names_steps(self) -> Self:
        if any(not step_id.strip() for step_id in self.refit):
            raise ValueError("refit holds an empty step id")
        return self

    def step_scope(self, step_id: str) -> Scope | None:
        """The scope narrowing *step_id*, or ``None`` when only ``scope`` does.

        A per-camera step is narrowed by the scope of its recipe step too. A bound
        or pinned step takes no scope.
        """
        return step_scope_of(self.step_scopes, step_id, held=self.stand_ins)

    @property
    def stand_ins(self) -> frozenset[str]:
        """The steps that a run stands in for: bound (``bind``) or pinned (``pins``).

        Neither is executed, so a step below one reads that run and nothing above
        it. A walk over the graph's failures stops at them (``cut``).
        """
        return held_ids(self.bind, self.pins)

    def execution_of(self, step_id: str) -> str:
        """Which attempt *step_id* is, or ``KeyError``.

        Raised rather than returning ``""``, because an empty execution id would
        be read as "no attempt yet" by a caller pinning a parent -- and a step
        this request never assigned an id to is a malformed request, not a step
        that has not started.
        """
        try:
            return self.step_executions[step_id]
        except KeyError:
            raise KeyError(
                f"request {self.request_id!r} assigns no execution id to step "
                f"{step_id!r}. Assigned: {sorted(self.step_executions)}"
            ) from None
