"""The JSON a pipeline editor reads, as pydantic models.

One model per answer an editor asks for: the step types on offer
(:class:`EditorCatalog`, :class:`CatalogIndex` without the params schemas, and
:class:`StepTypeDetail` for one with its params as rows),
what is wrong with a recipe (:class:`ValidationReport`),
what may follow a step (:class:`AttachReport`), what may be inserted below a step
that has children (:class:`InsertReport`), what may be added as an input of a step
(:class:`InputCandidates`) and what a recipe would do to one dataset
(:class:`PlanWire`). The CLI's ``--json`` output and mosaic-api's responses are
these models dumped, and the two agree on every shape.

Models only. The functions that fill them live beside what they read:
:func:`~mosaic.core.pipeline.graph.resolve.editor_catalog`,
:func:`~mosaic.core.pipeline.graph.resolve.catalog_index`,
:func:`~mosaic.core.pipeline.graph.resolve.step_type_detail`,
:func:`~mosaic.core.pipeline.graph.validate.validation_report`,
:func:`~mosaic.core.pipeline.graph.validate.attach_candidates`,
:func:`~mosaic.core.pipeline.graph.validate.insert_candidates`,
:func:`~mosaic.core.pipeline.graph.validate.input_candidates` and
:func:`~mosaic.core.pipeline.graph.serialize.plan_wire`. Each of those modules
imports this one, and this module imports none of them, which keeps the import
graph acyclic.

The status reports that a poller reads are in
:mod:`~mosaic.core.pipeline.graph.status`. This module imports the op registry and
the inventory, which load pandas, cv2 and av, and a status read loads none of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Final, Literal

from pydantic import Field

from mosaic.core.json_value import JsonValue
from mosaic.core.scope import Scope
from mosaic.core.spaces import TrackSpace
from mosaic.core.strict_model import is_none

from ..column_contract import PairRead
from ..inventory.wire import CoverageWire, RefitWire
from ..ops import ScopeTakes
from ..feature_levels import EmitsLevel
from ..memory_need import MemoryBound
from .compatibility import Declaration, Reach
from .model import CleanupPolicy, GraphModel, StepStatus
from .status import RequestSummaryWire, RetirableRecipeWire

__all__ = [
    "RETIRED_SAMPLE",
    "SUPERSEDED_SAMPLE",
    "AttachReport",
    "Attachment",
    "CatalogEntry",
    "CatalogIndex",
    "CatalogIndexEntry",
    "ConditionalProvide",
    "CleanupPlanWire",
    "ColumnNames",
    "ColumnProvider",
    "ConditionalColumns",
    "CoverageShortWire",
    "DefinitionWire",
    "DepsIncompleteWire",
    "EditorCatalog",
    "HeldOnParentsWire",
    "IdentityUnresolvedWire",
    "InputCandidate",
    "InputCandidates",
    "InsertReport",
    "LastRunWire",
    "MemorySource",
    "NeedStatus",
    "NotRetiredRecipeWire",
    "ParallelWire",
    "ParamRow",
    "PlanFields",
    "PlanWire",
    "PlannedStepFields",
    "PlannedStepWire",
    "Problem",
    "ProvidedColumns",
    "ReasonWire",
    "ReferenceKind",
    "RetirementPlanWire",
    "StalledWire",
    "SupersededRunWire",
    "StepEstimateWire",
    "StepTypeDetail",
    "StillNeeded",
    "UnmetStatus",
    "ValidationReport",
    "WaitingOnResourceWire",
    "render_location",
]


@dataclass(frozen=True, slots=True)
class Problem:
    """One thing wrong with a recipe, at the place it is wrong.

    Attributes:
        step: The step id, or ``""`` for a fault of the graph as a whole.
        where: Which part of the step: ``feature``, ``kind``, ``inputs``,
            ``tracks``, ``params.templates``, ``steps``, or
            ``link_unreachable`` for a step whose output a link provides that
            cannot be opened.
        message: What is wrong, phrased so it reads on its own.
    """

    step: str
    where: str
    message: str

    def __str__(self) -> str:
        at = f"step {self.step!r} " if self.step else ""
        return f"{at}{self.where}: {self.message}"

    def as_json(self) -> dict[str, JsonValue]:
        """Return the problem as a JSON object of its three fields."""
        return {"step": self.step, "where": self.where, "message": self.message}


def render_location(location: Sequence[int | str]) -> str:
    """Render a pydantic error location as a path an editor can point at.

    Names are joined with ``.`` and indices render as ``[i]``, so
    ``("params", "keypoint_names", 0)`` reads ``params.keypoint_names[0]``.
    """
    rendered = ""
    for part in location:
        if isinstance(part, int):
            rendered += f"[{part}]"
        elif rendered:
            rendered += f".{part}"
        else:
            rendered = part
    return rendered


type ReferenceKind = Literal["result", "identifier", "labels", "views"]
"""What a params field accepts in place of a value: a run reference, or a bare id.

``result`` takes ``{"step": ...}`` substituted as ``{feature, run_id}``;
``identifier`` takes one substituted as the upstream's bare identifier, which is
how an op names a model and, in the field that its ``tracks_reference``
declares, a tracks variant. No feature has one. ``labels`` takes a
``convert-labels`` step, substituted as its label kind and pinning the labels
variant it writes. See ``params_reference_site``. ``views`` takes
``{"step": ..., "cameras": ...}``, substituted as a ``CameraViews`` mapping of
camera to that camera's tracks variant or run.
"""


class ColumnNames(GraphModel):
    """The columns one requirement or one output entry names, for given params.

    Attributes:
        label: The names as a message prints them.
        columns: Column names. A requirement is met by any one of them.
        prefixes: Prefixes of column families, met by any column they begin.
        params: The params fields whose values named them, empty for a name
            the feature declares itself.
        unknown: Whether a params value could not be read as column names.
        payload: Whether any numeric payload column meets it, a column that is
            neither an identity nor a bookkeeping column. ``columns`` and
            ``prefixes`` are then empty.
    """

    label: str
    columns: tuple[str, ...]
    prefixes: tuple[str, ...]
    params: tuple[str, ...]
    unknown: bool
    payload: bool


class ConditionalColumns(GraphModel):
    """Columns that an output contains only under a condition.

    Attributes:
        names: The columns.
        when_param: A params field that must be set, ``""`` for none.
        when_equals: The value that field must hold instead of being set,
            ``None`` when it need only be set.
        when_present: A column the merged input must contain, ``None`` for none.

    With no condition named, the data decides.
    """

    names: ColumnNames
    when_param: str
    when_equals: str | int | float | None
    when_present: ColumnNames | None


def _is_unset(value: object) -> bool:
    """Whether *value* is the empty form of its field: false, ``None`` or ``""``."""
    return value is None or value is False or value == ""


class ProvidedColumns(GraphModel):
    """The columns of a step type's output, under its default params.

    Attributes:
        passthrough: Whether it copies every column of its merged input.
        adds: The columns it always writes.
        conditional: The columns it writes under a condition.
        payload_families: Whether it writes a family of columns per payload
            column of its merged input, each name beginning with that column's.
        view_columns: Whether it writes the identity columns of its views and
            each other column of a view as ``<column>__<camera>``. A dump leaves
            it out when false.
    """

    passthrough: bool
    adds: tuple[ColumnNames, ...]
    conditional: tuple[ConditionalColumns, ...]
    payload_families: bool
    view_columns: bool = Field(default=False, exclude_if=_is_unset)


class DefinitionWire(GraphModel):
    """The feature definition behind a catalog entry.

    Attributes:
        name: The definition's name, without the ``def:`` prefix.
        digest: The full SHA-256 that names the version, ``None`` for a definition
            whose files cannot be read.
        defined_on: The UTC date the version was first defined, ``None`` for a
            definition whose files cannot be read.
    """

    name: str
    digest: str | None = None
    defined_on: date | None = None


class CatalogEntry(GraphModel):
    """One step type an editor may offer.

    Attributes:
        name: What a recipe writes to run it: a feature slug, an op kind, or
            ``tracks``.
        type: Which of the three it is.
        version: The version its producer declares, ``""`` for ``tracks``.
        category: Its feature or op category, for grouping.
        summary: The first line of its class docstring.
        keywords: The phrases a person may search for that its name and summary
            lack, as its class declares them. ``()`` for ``tracks`` and a
            feature definition. They are catalog metadata and enter no run id.
        declaration: What it produces and consumes, as validation reads it.
        params_schema: Its params model as JSON Schema, ``None`` for ``tracks``.
        reference_fields: The top-level params fields that accept a step
            reference, and how each substitutes. A JSON Schema cannot say this.
        ground_truth_fields: The ``labels`` fields of ``reference_fields`` that
            accept the ``GroundTruthLabelsSource`` form, which reads the converted
            ground-truth labels of a kind, sorted. Such a field may accept another
            form beside it.
        revision_fields: The fields of ``ground_truth_fields`` that read scoring
            revisions through the form ``GroundTruthLabelsSource(kind="behavior",
            revisions=[...])``: all of them for a class that declares ``behavior`` in
            ``consumed_roots``, none for any other. Sorted.
        needs_ground_truth: Whether it depends on ground-truth labels: a required
            field of ``ground_truth_fields`` accepts that form alone, or a params
            field takes labeled templates. An optional field does not make it
            dependent.
        requires: The columns it reads from its merged input, under its default
            params. ``None`` when undeclared, and validation then lists a step
            that runs it as unchecked.
        provides: The columns of its output, under its default params. ``None``
            when undeclared.
        unavailable: What this installation lacks to run it, naming what to
            install or set. ``None`` when it runs here. Validation reports the
            same sentence for a step that runs it, and an attach candidate is
            refused with it.
        license_note: The uses that a license of something it needs forbids,
            such as commercial or fee-for-service use. ``None`` when no
            prerequisite limits its use. Listed whether or not it runs here.
        definition: The feature definition the entry was derived from, ``None``
            for a built-in step type. A definition's entry names the version that
            its slug resolves to in the scope that listed it. A definition whose
            files cannot be read is listed with only its name and the reason in
            ``unavailable``.
    """

    name: str
    type: Literal["feature", "op", "tracks"]
    version: str
    category: str
    summary: str
    declaration: Declaration
    params_schema: dict[str, JsonValue] | None
    reference_fields: dict[str, ReferenceKind]
    requires: tuple[ColumnNames, ...] | None
    provides: ProvidedColumns | None
    unavailable: str | None
    license_note: str | None = None
    keywords: tuple[str, ...] = ()
    ground_truth_fields: tuple[str, ...] = ()
    revision_fields: tuple[str, ...] = ()
    needs_ground_truth: bool = False
    definition: DefinitionWire | None = None


class EditorCatalog(GraphModel):
    """Every step type a recipe may run on this installation.

    Attributes:
        schema_version: The recipe format this build reads.
        mosaic_version: The installed ``mosaic-behavior`` version, ``""`` when
            unknown.
        entries: One per step type, sorted by name.
    """

    schema_version: int
    mosaic_version: str
    entries: tuple[CatalogEntry, ...]


class CatalogIndexEntry(GraphModel):
    """One step type of the catalog, summarized without its params schema.

    Attributes:
        name: What a recipe writes to run it.
        type: A feature, an op, or ``tracks``.
        version: The version its producer declares, ``""`` for ``tracks``.
        category: Its feature or op category.
        summary: The first line of its class docstring.
        keywords: The phrases a person may search for that its name and summary
            lack, ``()`` when it declares none.
        lane: The queue its work is offered to, ``None`` for ``tracks``, which
            no job runs.
        track_spaces: The track spaces a feature computes in, sorted. When it
            declares none: every space for a feature whose Inputs take no tracks,
            the two 2D spaces otherwise. ``()`` for an op and for ``tracks``,
            which compute in no space. It is metadata and enters no run id.
        emits: The entity level of its rows as declared, ``as-input`` for one
            that keeps its input's level.
        requires: The label of each column requirement under its default
            params, ``None`` when undeclared.
        provides: The label of each column that its output always contains,
            ``None`` when undeclared.
        passthrough: Whether its output also contains every column of its
            merged input.
        payload_families: Whether its output contains a family of columns per
            payload column of its merged input.
        view_columns: Whether its output contains the identity columns of its
            views and each other column of a view as ``<column>__<camera>``. A
            dump leaves it out when false.
        unavailable: What this installation lacks to run it, ``None`` when it
            runs here.
        license_note: The uses that a license of something it needs forbids,
            ``None`` when unrestricted.
        parallelizable: Whether a run of it can compute several entries at once.
            A server's worker limit applies to a step of it, and to no other.
            ``convert-tracks`` and ``resample-tracks`` are, and no other op is,
            nor a feature that fits a model across every entry.
        definition: The feature definition the entry was derived from, ``None``
            for a built-in step type.
    """

    name: str
    type: Literal["feature", "op", "tracks"]
    version: str
    category: str
    summary: str
    lane: str | None
    emits: EmitsLevel
    requires: tuple[str, ...] | None
    provides: tuple[str, ...] | None
    passthrough: bool
    payload_families: bool
    view_columns: bool = Field(default=False, exclude_if=_is_unset)
    unavailable: str | None
    license_note: str | None
    parallelizable: bool = False
    definition: DefinitionWire | None = None
    keywords: tuple[str, ...] = ()
    track_spaces: tuple[TrackSpace, ...] = ()


def _is_empty(value: tuple[object, ...]) -> bool:
    """Whether *value* holds nothing."""
    return not value


class ParamRow(GraphModel):
    """One params field of a step type, as a table row.

    A dump leaves out ``descriptive_name``, ``required``, ``constructed``,
    ``constraints``, ``reference`` and ``help_card`` when they are false, empty or
    ``None``, so a row without one reads as that.

    Attributes:
        path: The field's name, dotted through the models that hold it:
            ``fit.perplexity``.
        descriptive_name: The label a person reads in place of the field's name,
            empty for a field without one.
        type: Its type, written out: ``integer | null``, ``list of string``, or
            the model a list or union of models holds.
        required: Whether a recipe must set it.
        constructed: Whether its default is built when the model is, so none
            can be printed. ``default`` is then ``None``.
        default: Its default value, ``None`` when required or constructed.
        constraints: Its bounds, as ``>= 1, < 10``.
        description: What it means, with its unit and, for a field that
            nothing reads, why.
        reference: ``result`` when the field takes a reference to another
            step's run, and ``views`` when it takes a reference to every camera
            of a step. The type shows either as a recipe writes it.
        help_card: The help card on choosing its value, empty when it has none.
    """

    path: str
    descriptive_name: str = Field(default="", exclude_if=_is_unset)
    type: str
    required: bool = Field(default=False, exclude_if=_is_unset)
    constructed: bool = Field(default=False, exclude_if=_is_unset)
    default: JsonValue = None
    constraints: str = Field(default="", exclude_if=_is_unset)
    description: str = ""
    reference: Literal["result", "views"] | None = Field(
        default=None, exclude_if=_is_unset
    )
    help_card: str = Field(default="", exclude_if=_is_unset)


class ConditionalProvide(GraphModel):
    """One column that a step type's output holds only under a condition.

    A dump leaves out the conditions that are unset. A column with neither is
    one that the data decides.

    Attributes:
        column: The label of the column, or of the columns.
        when_param: The params field that must be set, or hold *when_equals*.
        when_equals: The value that *when_param* must hold, ``None`` when any
            set value does.
        when_present: The label of the input column that must be present.
    """

    column: str
    when_param: str = Field(default="", exclude_if=_is_unset)
    when_equals: str | int | float | None = Field(default=None, exclude_if=_is_unset)
    when_present: str = Field(default="", exclude_if=_is_unset)


class StepTypeDetail(CatalogIndexEntry):
    """One step type in detail: its index row, what it consumes, and its params.

    A dump leaves out ``passthrough``, ``payload_families``, ``view_columns``,
    ``unavailable``, ``license_note`` and ``conditional_provides`` when they are
    false, ``None`` or empty, so a detail without one reads as that.

    Attributes:
        consumes: What a step of it reads: ``tracks``, ``features``, ``media``,
            or ``nothing`` for one that must take no input.
        resource_class: The resource class its work declares, which places it
            on a lane.
        scope_dependent: Whether its output depends on which entries it is
            run over, as a fit across a scope does. A step's params can narrow
            it to False.
        fits: Whether a run of it learns something from its inputs. Not the
            same as ``scope_dependent``: a fitter that names its run without
            the entries in scope fits, and a scoring step depends on scope and
            learns nothing. A step type whose runs differ by params reads
            ``True`` here and its run may fit nothing.
        follows_ids: Whether a step of it follows ``id`` across frames, and so
            needs ids that name one animal over time. ``False`` for a step type
            that reads each row alone.
        temporal_reach: The frames on each side that one output row depends on,
            at the default params: ``0`` for a feature that computes within a
            frame, ``unknown`` for a declared reach that no params bound, and
            ``undeclared`` for a feature that says nothing (not zero). A reach
            that depends on params, such as a window, reads as it does with none
            set. A classifier cross-validated by blocks needs ``cv_gap_frames`` at
            least the reach above it.
        temporal_reach_by_option: For a step type whose reach follows one choice,
            such as the network of a sequence classifier, the reach of each
            choice at its own defaults, by the choice's name. Empty otherwise.
        conditional_provides: The columns that its output holds only under a
            condition, beside those of ``provides``, under its default params.
            Columns that it only copies from its input are left out.
        params: One row per params field.
        params_schema: Its params model as JSON Schema without titles or class
            docstrings, given only when asked for. ``None`` otherwise.
    """

    passthrough: bool = Field(default=False, exclude_if=_is_unset)
    payload_families: bool = Field(default=False, exclude_if=_is_unset)
    unavailable: str | None = Field(default=None, exclude_if=_is_unset)
    license_note: str | None = Field(default=None, exclude_if=_is_unset)
    consumes: tuple[str, ...]
    resource_class: str
    scope_dependent: bool
    fits: bool = False
    follows_ids: bool = False
    temporal_reach: Reach = "undeclared"
    temporal_reach_by_option: dict[str, Reach] = {}
    conditional_provides: tuple[ConditionalProvide, ...] = Field(
        default=(), exclude_if=_is_empty
    )
    params: tuple[ParamRow, ...] = ()
    params_schema: dict[str, JsonValue] | None = None


class CatalogIndex(GraphModel):
    """Every step type of :class:`EditorCatalog`, one row each.

    Attributes:
        schema_version: The recipe format this build reads.
        mosaic_version: The installed ``mosaic-behavior`` version, ``""`` when
            unknown.
        entries: One per step type, sorted by name.
    """

    schema_version: int
    mosaic_version: str
    entries: tuple[CatalogIndexEntry, ...]


# ``Declaration.scope_takes`` is annotated with ``ScopeTakes``, which
# ``compatibility`` imports for type checking only so a declaration's readers do
# not load the op registry. This module loads it anyway and resolves the name for
# pydantic here.
_ = CatalogEntry.model_rebuild(_types_namespace={"ScopeTakes": ScopeTakes})


class ValidationReport(GraphModel):
    """Everything wrong with one recipe document.

    Attributes:
        valid: Whether its problems are empty. Cautions do not count.
        digest: Its ``recipe_digest`` when it parsed, else ``None``.
        problems: Every problem, in topological order after any structural ones.
        cautions: The findings validation could not confirm, in topological
            order: a column an input may lack, or a column from an undeclared
            step, which cannot be checked. A caution does not block a run.
        unchecked: The ids of the steps whose feature does not declare its
            column requirements, in topological order. Their inputs' columns are not
            checked, and they do not block a run.
    """

    valid: bool
    digest: str | None
    problems: tuple[Problem, ...]
    cautions: tuple[Problem, ...]
    unchecked: tuple[str, ...]


class Attachment(GraphModel):
    """Whether one step type may be added below a step, and the step to add.

    Attributes:
        allowed: Whether it may.
        reason: Why not, ``""`` when allowed.
        template: The new step complete except for its ``id``, wired to the step
            above it. ``None`` when refused.
    """

    allowed: bool
    reason: str
    template: dict[str, JsonValue] | None


class AttachReport(GraphModel):
    """What may be added below one step, or at the top of a recipe.

    Attributes:
        after: The step asked about, ``None`` for the top level.
        candidates: One attachment per step type, keyed by name.
    """

    after: str | None
    candidates: dict[str, Attachment]


class InsertReport(GraphModel):
    """What may be inserted between one step and the steps that read it first.

    Attributes:
        after: The step asked about, ``None`` for the dataset's tracks.
        children: The steps whose first input reads *after*, in topological
            order: a reference to it below a feature, the dataset's tracks at
            the top level, and ``tracks`` read from its variant below an op.
            Each reads the inserted step through its first input in place of
            *after*. A step that reads *after* through a later input only is
            not among them.
        candidates: One attachment per step type, keyed by name. Its template
            wires the new step below *after*, as an attachment does. A step
            type is refused when a child cannot read it, when a child's
            requirement would lack a column that the child's inputs now supply,
            or when a step further below would then be invalid.
    """

    after: str | None
    children: tuple[str, ...]
    candidates: dict[str, Attachment]


type UnmetStatus = Literal["possible", "unknown", "absent"]
"""How a step's merged input answers a requirement it does not guarantee.

``possible``: an input may contain it, depending on the data or on a condition the
recipe does not decide. ``unknown``: an input comes from an undeclared step.
``absent``: every input lacks it.
"""

type NeedStatus = Literal["guaranteed"] | UnmetStatus
"""How a step's merged input answers one requirement: ``guaranteed`` when an
input always contains it, else one of :data:`UnmetStatus`."""


class ColumnProvider(GraphModel):
    """An input that would contain a needed column: the tracks, or a feature's output.

    Attributes:
        feature: The feature's slug, or ``tracks`` for the dataset's tracks.
        when_param: A params field it must have set to write the column, ``""``
            when it always writes it.
        when_equals: The value that field must hold instead of being set,
            ``None`` when it need only be set.
        when_present: A column its input must contain for it to write the
            column, empty when none.
    """

    feature: str
    when_param: str
    when_equals: str | int | float | None
    when_present: tuple[str, ...]


class StillNeeded(GraphModel):
    """A column a step reads that its inputs do not guarantee.

    Attributes:
        need: The requirement, under the step's params.
        status: How the current inputs answer it.
        providers: The features whose output would contain it.
    """

    need: ColumnNames
    status: UnmetStatus
    providers: tuple[ColumnProvider, ...]


class InputCandidate(GraphModel):
    """Whether one earlier step, or the tracks, may be added as an input.

    Attributes:
        allowed: Whether it may be wired in beside the existing inputs.
        reason: Why not, ``""`` when allowed.
        input: The item to append to the step's ``inputs``: ``"tracks"`` or
            ``{"step": <id>}``.
        supplies: The columns its output is guaranteed to contain, sorted.
        may_supply: The columns its output may contain beyond those, sorted.
        supplies_unknown: Whether its output may also contain undeclared
            columns, because a step behind it declares none.
        meets: The labels of the step's unmet requirements that adding it would
            guarantee.
    """

    allowed: bool
    reason: str
    input: JsonValue
    supplies: tuple[str, ...]
    may_supply: tuple[str, ...]
    supplies_unknown: bool
    meets: tuple[str, ...]


class InputCandidates(GraphModel):
    """The inputs that may be added to one step, and the step's unmet requirements.

    A step still being wired reports its unmet requirements here, and is not
    refused for them, because the next input may supply them. Validation of the
    finished recipe reports an absent one as a problem.

    Attributes:
        step: The step asked about.
        still_needs: Its requirements that its current inputs do not guarantee,
            in declaration order.
        candidates: One per earlier step and for ``tracks``, keyed by step id or
            ``tracks``. The step itself, its descendants and its current inputs
            are left out.
    """

    step: str
    still_needs: tuple[StillNeeded, ...]
    candidates: dict[str, InputCandidate]


class DepsIncompleteWire(GraphModel):
    """Something this step reads does not hold everything this step wants."""

    kind: Literal["deps_incomplete"] = "deps_incomplete"
    blocking: tuple[str, ...]


class CoverageShortWire(GraphModel):
    """This step holds some of its scope and not the rest."""

    kind: Literal["coverage_short"] = "coverage_short"
    covered: int
    target: int
    missing_sample: tuple[tuple[str, str], ...]


class HeldOnParentsWire(GraphModel):
    """Its parents are running, or waiting to."""

    kind: Literal["held_on_parents"] = "held_on_parents"
    parents: tuple[str, ...]


class WaitingOnResourceWire(GraphModel):
    """Its lane's resource class is at capacity."""

    kind: Literal["waiting_on_resource"] = "waiting_on_resource"
    resource_class: str
    in_use: int
    capacity: int


class StalledWire(GraphModel):
    """Its last attempt succeeded and produced nothing new."""

    kind: Literal["stalled"] = "stalled"
    covered: int
    target: int
    missing_sample: tuple[tuple[str, str], ...]


class IdentityUnresolvedWire(GraphModel):
    """This step, or one above it, cannot say what it will be called yet."""

    kind: Literal["identity_unresolved"] = "identity_unresolved"
    step: str
    because: str


type ReasonWire = Annotated[
    DepsIncompleteWire
    | CoverageShortWire
    | HeldOnParentsWire
    | WaitingOnResourceWire
    | StalledWire
    | IdentityUnresolvedWire,
    Field(discriminator="kind"),
]
"""Why a step is not simply running, tagged by ``kind``. One per ``Reason``."""


SUPERSEDED_SAMPLE: Final = 50
"""The most superseded runs one step of a plan lists."""

RETIRED_SAMPLE: Final = 50
"""The most retired runs of storages no step names that a plan lists."""


class SupersededRunWire(GraphModel):
    """One run of a step's storage that the plan does not expect.

    Attributes:
        run_id: The run.
        storage: Its storage name under ``features/``.
        removable: Whether a cleanup may remove it.
        reason: ``superseded`` when removable, otherwise why it is kept, such as
            ``costly_fit``, ``read_by`` or ``young``.
        detail: What made the reason so, ``""`` when removable.
        bytes: The bytes its directory holds.
        entries: How many entries its index rows name.
        finished_at: When it finished, ``""`` for a run that did not.
        superseded_by: The run or runs the plan expects in its storage, ``""``
            for a retired run in a storage the plan does not name.
        retired: The digest of the retired recipe whose request wrote it,
            ``""`` for a run no retirement reached.
    """

    run_id: str
    storage: str
    removable: bool
    reason: str
    detail: str
    bytes: int
    entries: int
    finished_at: str
    superseded_by: str
    retired: str = ""


class CleanupPlanWire(GraphModel):
    """What a cleanup of a plan's superseded runs would remove and keep.

    Attributes:
        policy: The age and recency rules the runs were judged under.
        removable_runs: How many runs a cleanup may remove.
        removable_bytes: The bytes they hold.
        kept_runs: How many superseded runs are kept, each listed on its step
            with its reason.
        kept_bytes: The bytes they hold.
        retired: The digests of the recipes the plan retired.
        retired_runs: The retired runs in storages no step of the plan names,
            removable ones first, at most as many as the caller asked for. A
            retired run in a storage a step names is listed on that step. The
            totals above count both.
        retired_omitted: How many more retired runs there are than
            ``retired_runs`` lists.
    """

    policy: CleanupPolicy
    removable_runs: int
    removable_bytes: int
    kept_runs: int
    kept_bytes: int
    retired: tuple[str, ...] = ()
    retired_runs: tuple[SupersededRunWire, ...] = ()
    retired_omitted: int = 0


class NotRetiredRecipeWire(GraphModel):
    """A digest a retirement was given and did not retire.

    Attributes:
        digest: The digest as given.
        reason: ``recipe_unreadable`` for a digest that is malformed, names no
            saved recipe or names one that does not read; ``keeper_recipe`` for
            the recipe a pipeline that stays runs.
        message: Why, in a sentence.
    """

    digest: str
    reason: str
    message: str


class RetirementPlanWire(GraphModel):
    """What retiring recipes without a submission would remove and keep.

    Attributes:
        fingerprint: Names the plan, for a confirm to compare against.
        planned_at: The instant the plan judged at.
        policy: The age and recency rules the runs were judged under.
        retired: The digests retired, in the current canonical form.
        not_retired: The digests given and not retired, each with its reason.
        keepers: The digests of the recipes of the pipelines that stay.
        removable_runs: How many runs the retirement may remove.
        removable_bytes: The bytes they hold.
        kept_runs: How many of the runs the retired recipes' requests wrote are
            kept.
        kept_bytes: The bytes they hold.
        runs: Every run judged, removable or kept with its reason.
    """

    fingerprint: str
    planned_at: str
    policy: CleanupPolicy
    retired: tuple[str, ...] = ()
    not_retired: tuple[NotRetiredRecipeWire, ...] = ()
    keepers: tuple[str, ...] = ()
    removable_runs: int
    removable_bytes: int
    kept_runs: int
    kept_bytes: int
    runs: tuple[SupersededRunWire, ...] = ()


type MemorySource = Literal["calculated", "measured"]
"""Where the memory figure of an estimate comes from."""


class LastRunWire(GraphModel):
    """The earlier attempt that an estimate was taken from.

    A number is ``None`` when its run-log does not record it.

    Attributes:
        run_id: The run it computed.
        finished_at: When it finished, as an ISO time.
        same_params: Whether it ran with the params of the step.
        rows: The input rows it computed, or those its fit read, ``None`` when
            that is not known.
        wall_seconds: How long the attempt took.
        peak_rss_bytes: The peak memory of the attempt.
        workers: How many entries it computed at once.
        parallel_mode: ``thread`` or ``process``, ``""`` when not recorded.
        machine: The processor's model and count, ``""`` when neither is known.
    """

    run_id: str
    finished_at: str
    same_params: bool
    rows: int | None
    wall_seconds: float | None
    peak_rss_bytes: int | None
    workers: int | None
    parallel_mode: str
    machine: str


class StepEstimateWire(GraphModel):
    """What a step that still computes something is expected to cost.

    A number is ``None`` when it is unknown.

    Attributes:
        rows: The input rows of the entries still to compute, summed over files.
        memory_bytes: The memory figure.
        memory_source: Where the memory figure comes from, ``None`` without one.
        memory_bound: How a calculated figure relates to the need.
        memory_reason: Why there is no calculated figure, also beside a measured
            one.
        fit_seconds: The time of the last fit. ``None`` also when no fit is due.
        apply_seconds: The time for the entries still to compute.
        runtime_reason: Why a time is unknown, ``""`` when none is.
        last_run: The attempt that was measured.
    """

    rows: int | None
    memory_bytes: int | None
    memory_source: MemorySource | None
    memory_bound: MemoryBound | None
    memory_reason: str
    fit_seconds: float | None
    apply_seconds: float | None
    runtime_reason: str
    last_run: LastRunWire | None


class PlannedStepFields(GraphModel):
    """One step of a plan, less how it names a refit.

    :class:`PlannedStepWire` names it as a :class:`RefitWire`, and a page
    that carries one line per refit declares its own field.

    Attributes:
        step: The step's id in the recipe, or ``<step>@<camera>`` for one camera
            of a step that the plan expands per camera.
        type: Whether it runs a feature or an op.
        runs: The feature slug or op kind.
        run_id: What its run will be called, ``None`` when that cannot be said
            yet.
        status: What its coverage and consistency add up to, or ``bound`` for
            a step the submission binds to a run, which is never executed.
        finished: Whether its artifact records having finished.
        coverage: Which planned entries it already holds.
        asked: How many entries it would be asked to compute.
        drift: How many entries' recorded sources have moved under the run.
        lane: Which queue its work is offered to.
        parents: The steps it references, ``after`` included.
        storage_name: Where a feature step's outputs live.
        tracks_variant: What an op step's tables will be named by.
        model_run_id: What names a training step's model.
        reason: Why it is not simply running, or ``None``.
        labels_variant: What names a label conversion step's labels variant.
        step_scope: The scope narrowing this step, or ``None`` when only the
            request's scope does. ``coverage.target`` counts the entries left.
        superseded: The other runs of its storage, when the plan was asked for
            a cleanup: at most :data:`SUPERSEDED_SAMPLE`, removable ones first,
            on the first step of each storage.
        superseded_omitted: How many more there are than ``superseded`` lists.
        parallelizable: Whether the step can compute several entries at once.
        workers: How many entries the step would compute at once under the
            server's default settings, 1 for a step that is not parallelizable.
        pairs: The rows of a pair table that an aggregate step's ``sum`` or
            ``count`` reads, ``once`` or ``each_perspective``. ``None`` for any
            other step.
        unread: Whether no step that runs reads this one, because every step below
            it is bound to a run or is itself unread. It is not computed, so
            ``asked`` is 0 and its run is not among the runs the request computes.
        estimate: The rows, memory and time of the step, when the plan was asked
            for estimates and the step computes something. Left out otherwise.
    """

    step: str
    type: Literal["feature", "op"]
    runs: str
    run_id: str | None
    status: StepStatus
    finished: bool
    coverage: CoverageWire
    asked: int
    drift: int
    lane: str
    parents: tuple[str, ...]
    storage_name: str
    tracks_variant: str
    model_run_id: str
    reason: ReasonWire | None
    labels_variant: str = ""
    step_scope: Scope | None = None
    superseded: tuple[SupersededRunWire, ...] = ()
    superseded_omitted: int = 0
    parallelizable: bool = False
    workers: int = 1
    pairs: PairRead | None = None
    unread: bool = False
    estimate: StepEstimateWire | None = Field(default=None, exclude_if=is_none)


class PlannedStepWire(PlannedStepFields):
    """One step of a plan, as an editor renders it.

    Attributes:
        refit: What changed under the step's fit since it was fitted, ``None``
            while the inputs of its fit are unchanged.
        unreachable: For a feature step that reads tracks which are not stored,
            the entries it reads whose raw file cannot be reached.
        tracks_reads: The conversions that one entry costs in such a step, at
            least.
        converted_bytes: About what the tables of the largest entry that such a
            step converts take in memory together, 0 while none is measured.

    The last three are 0 for every other step, and a caution states them.
    """

    refit: RefitWire | None = None
    unreachable: int = 0
    tracks_reads: int = 0
    converted_bytes: int = 0


class ParallelWire(GraphModel):
    """What a submission may ask for in parallelism, and the machine it runs on.

    Attributes:
        default_workers: How many entries a parallelizable step computes at once
            when the submission names no count, at most ``cpus``.
        max_workers: The most a submission may ask for.
        allow_process_mode: Whether a submission may ask for ``process`` mode. A
            submission that names no mode receives ``thread``.
        min_free_memory_fraction: The share of the memory limit that applies that a
            run with several workers keeps available, 0 for no check.
        cpus: How many processors the server's process may use.
        memory_total_bytes: The memory limit that applies, 0 when unmeasured. In a
            container it is the cgroup's limit, and on a host with no limit it is the
            host's physical memory.
        memory_available_bytes: The memory left under that limit now, 0 when
            unmeasured. On a host with no limit it is the memory the host has
            available.
    """

    default_workers: int
    max_workers: int
    allow_process_mode: bool
    min_free_memory_fraction: float
    cpus: int
    memory_total_bytes: int
    memory_available_bytes: int


class PlanFields[StepT: PlannedStepFields](GraphModel):
    """What a recipe would do to one dataset, bounded in size, over steps of *StepT*.

    Attributes:
        recipe_digest: What names the recipe.
        fingerprint: The digest of this plan's resolution against the
            dataset, followed by ``.`` and the ids of the steps it reuses when
            there are any (``plan_fingerprint``). A submission given it as
            ``expect_plan`` raises ``PlanChanged`` unless ``plan_matches_fingerprint``
            accepts the plan resolved then: the digest is unchanged and each
            reused step is still complete.
        scope_size: How many entries the graph is planned over, those that an
            expanded step tracks again included.
        complete: Whether every step is already computed over its scope.
        steps: Every step, in topological order.
        problems: Why this dataset refuses the recipe, in topological order of
            their steps: a column that the tracks tables lack, and a step that
            follows ids over tracks without tracklets, each at ``inputs``.
            Empty when the plan may run.
        cautions: What the person submitting should know first: a plan over
            the whole dataset, or a step asked for more than
            ``LARGE_SCOPE_ENTRIES`` entries. A caution never refuses.
        open_requests: The requests a submission of this plan would meet: the
            ``running`` requests of any recipe that compute a run of the plan,
            as the submission's duplicate check finds them, and the
            ``orphaned`` requests of this recipe over an overlapping scope
            (:func:`~.request.plan_open_requests`). Each item's
            ``recipe_digest`` tells a request of this recipe from another's.
            Empty unless the caller looked them up. The fingerprint leaves them
            out.
        cleanup: The totals of the plan's superseded runs, when it was asked
            for a cleanup, ``None`` otherwise. Each step lists its storage's
            runs in ``superseded``.
        retirable: The saved recipes whose requests wrote runs, which
            ``retire`` takes by digest. Empty unless the caller asked for a
            cleanup and looked them up. The fingerprint leaves them out.
        retirable_omitted: How many more recipes there are than ``retirable``
            lists.
        parallel: The parallelism a submission may ask for, when the caller
            supplied the limits, ``None`` otherwise. The fingerprint leaves it
            out.
        locked_steps: The steps an apply keeps as the request it names ran
            them: every step that fits and every step one reads, in
            topological order. Each is the ``step`` of a planned step. An
            editor locks them. Empty for a plan that
            applies no fit.
    """

    recipe_digest: str
    fingerprint: str
    scope_size: int
    complete: bool
    steps: tuple[StepT, ...]
    problems: tuple[Problem, ...]
    cautions: tuple[Problem, ...] = ()
    open_requests: tuple[RequestSummaryWire, ...] = ()
    cleanup: CleanupPlanWire | None = None
    retirable: tuple[RetirableRecipeWire, ...] = ()
    retirable_omitted: int = 0
    parallel: ParallelWire | None = None
    locked_steps: tuple[str, ...] = ()


class PlanWire(PlanFields[PlannedStepWire]):
    """What a recipe would do to one dataset, bounded in size."""
