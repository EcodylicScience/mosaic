"""The tool outputs built from the editor wires, which load pandas on import.

:mod:`~mosaic.agent.mcp.spec` names these models by
:class:`~mosaic.agent.mcp.spec.ModelRef`, which keeps them out of its import
budget.
"""

from __future__ import annotations

from mosaic.core.pipeline.graph import (
    Attachment,
    CatalogIndexEntry,
    InputCandidate,
    PlanFields,
    PlannedStepFields,
    PlannedStepWire,
    StepTypeDetail,
    StillNeeded,
    ValidationReport,
)
from mosaic.core.pipeline.inventory import InventoryWire
from mosaic.core.strict_model import StrictModel

from .spec import CAMERA_SUMMARY_SAMPLE, StepTypeDetailLevel, SuggestMode

__all__ = [
    "InventoryPage",
    "PatchedRecipe",
    "PlanPage",
    "PlanPageStep",
    "StepSuggestions",
    "StepTypes",
    "inventory_page",
]


class InventoryPage(InventoryWire):
    """One page of a dataset's inventory, with each camera summary counted.

    Attributes:
        untracked_cameras_total: How many cameras ``untracked_cameras`` samples.
        cameras_unknown_total: How many entries ``cameras_unknown`` samples.
    """

    untracked_cameras_total: int
    cameras_unknown_total: int


def inventory_page(wire: InventoryWire, *, listing: bool) -> InventoryPage:
    """Return *wire* with each camera summary counted and cut to a sample.

    Args:
        wire: The inventory, its camera summaries whole.
        listing: Whether the call lists artifacts. A listing samples
            ``CAMERA_SUMMARY_SAMPLE`` entries of each summary, and a call for one
            artifact names none.
    """
    sample = CAMERA_SUMMARY_SAMPLE if listing else 0
    return InventoryPage(
        artifacts=wire.artifacts,
        unavailable_kinds=wire.unavailable_kinds,
        errors=wire.errors,
        total=wire.total,
        next_cursor=wire.next_cursor,
        untracked_cameras=wire.untracked_cameras[:sample],
        cameras_unknown=wire.cameras_unknown[:sample],
        untracked_cameras_total=len(wire.untracked_cameras),
        cameras_unknown_total=len(wire.cameras_unknown),
    )


class StepTypes(StrictModel):
    """Step types found by a search, or described by name.

    A search lists one page of step types by category, most relevant first,
    and a search without words lists them by name. Names return one index row
    or one detail per known name, in the order asked.

    Attributes:
        schema_version: The recipe format this installation reads.
        mosaic_version: The installed ``mosaic-behavior`` version.
        detail: How much each step type carries: ``summary`` its index row,
            ``fields`` its params table too, ``schema`` its params JSON Schema
            too.
        listing: From a search, each category's step types on this page, name
            to summary. A page whose summaries would exceed
            ``MAX_STEP_TYPE_LISTING_CHARS`` shortens them all, to names alone at
            the limit.
        entries: Under ``summary`` with names, the index rows.
        details: Under ``fields`` and ``schema``, the step types in detail. A
            detail names ``passthrough``, ``payload_families``, ``view_columns``,
            ``unavailable`` and ``license_note``, and a param row
            ``descriptive_name``, ``required``, ``constructed``, ``constraints``,
            ``reference`` and ``help_card``, only when they are set. One left out is
            false, empty or null.
        unknown: The names asked for that no step type has.
        total: How many step types the search matches, or the names described.
        next_cursor: The cursor of the next page, ``None`` on the last and for
            names.
        unmatched_words: The words of a search that occur in no step type's
            name, summary, keywords or category, among the step types the
            filters keep. When no kept step type matches every word, the list
            holds the kept step types that match some of them.
        hint: Set when none of a search's words occurs in any step type, filters
            aside: the route to a measure no step type computes, a feature
            definition.
    """

    schema_version: int
    mosaic_version: str
    detail: StepTypeDetailLevel
    listing: dict[str, dict[str, str]] = {}
    entries: tuple[CatalogIndexEntry, ...] = ()
    details: tuple[StepTypeDetail, ...] = ()
    unknown: tuple[str, ...] = ()
    total: int
    next_cursor: str | None
    unmatched_words: tuple[str, ...] = ()
    hint: str | None = None


class StepSuggestions(StrictModel):
    """What may be added to a recipe at one step, the allowed choices only.

    Attributes:
        mode: The question answered.
        step: The step asked about, ``None`` for the top of the recipe.
        steps: Under ``attach`` and ``insert``, each allowed step type by name,
            with the step to add.
        inputs: Under ``input``, each allowed input by step id or ``tracks``.
        children: Under ``insert``, the steps that would read the inserted step.
        still_needs: Under ``input``, the step's requirements that its inputs do
            not guarantee.
        refused: How many choices were refused.
    """

    mode: SuggestMode
    step: str | None
    steps: dict[str, Attachment]
    inputs: dict[str, InputCandidate]
    children: tuple[str, ...]
    still_needs: tuple[StillNeeded, ...]
    refused: int


class PlanPageStep(PlannedStepFields):
    """One step of a plan page, its refit named in one line.

    Attributes:
        refit: What changed under the step's fit since it was fitted, and the
            link that holds the fit when one does, ``None`` while the inputs of
            its fit are unchanged.
    """

    refit: str | None = None

    @classmethod
    def of(cls, step: PlannedStepWire) -> PlanPageStep:
        """Return *step* with its refit in the words of ``RefitWire.note``.

        The figures of the tracks that are not stored are left out. The plan's
        cautions state them.
        """
        return cls.model_validate(
            {
                **step.model_dump(
                    exclude={
                        "refit",
                        "unreachable",
                        "tracks_reads",
                        "converted_bytes",
                    }
                ),
                "refit": None if step.refit is None else step.refit.note(),
            }
        )


class PlanPage(PlanFields[PlanPageStep]):
    """A window of a plan's steps, or all of them when the call set no limit.

    Every page carries the whole plan's ``recipe_digest``, ``fingerprint``,
    ``scope_size`` and ``complete``, so a submission needs the fingerprint of
    any one page. The first page also carries the plan-level blocks
    (``problems``, ``cautions``, ``open_requests``, ``cleanup``, ``retirable``,
    ``retirable_omitted``, ``parallel`` and ``locked_steps``), and a later page
    leaves them empty.

    Attributes:
        steps_total: How many steps the whole plan has.
        next_cursor: The cursor of the next page, ``None`` on the last.
    """

    steps_total: int
    next_cursor: str | None


class PatchedRecipe(ValidationReport):
    """A patched recipe as it was saved, and its validation report.

    Its ``cautions`` are those the base recipe did not hold.

    Attributes:
        name: The recipe's name.
        steps_total: How many steps it has, ``repeat`` expanded.
        cautions_unchanged: How many cautions the base also held, which are
            not repeated.
    """

    name: str
    steps_total: int
    cautions_unchanged: int
