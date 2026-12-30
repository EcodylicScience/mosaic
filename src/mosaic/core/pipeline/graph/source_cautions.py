"""The words for what reading tracks that are not stored costs a plan.

A plan carries the figures (:mod:`~.source_reads`). The MCP tool ``plan_recipe``
has no field for them, so each step that has them gets a caution, and what to do
about them is said once for the plan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.byte_sizes import format_size
from mosaic.core.wording import and_listed

from ..converted_table import convert_command, other_version_remedy

from .wire import Problem

if TYPE_CHECKING:
    from .plan import Plan, PlannedStep
    from .source_reads import OutOfDate, SourceNotes

__all__ = ["conversions_line", "source_cautions"]

_WHERE = "tracks"


def source_cautions(plan: Plan) -> list[Problem]:
    """The cautions about the tracks of *plan* that are not stored.

    One for each step that reads them, one for the plan that says what to do, one
    for each variant whose converter is not installed or is installed in another
    version, and one for each step that would read entries which were converted
    from other files or media.
    """
    steps = [
        step
        for step in plan.steps
        if step.tracks_reads or step.unreachable or step.converted_bytes
    ]
    if not steps:
        return []
    cautions = [Problem(step.step_id, _WHERE, _step_sentences(step)) for step in steps]
    cautions.append(Problem("", _WHERE, _remedy_sentences(plan.source_notes)))
    cautions.extend(
        Problem(
            "",
            _WHERE,
            f"the converter {source_format!r} is not installed, and the tracks of "
            f"variant {variant} cannot be converted without it. Install the "
            "package that declares it before the steps that read them run",
        )
        for source_format, variant in plan.source_notes.missing_converters
    )
    manifest = plan.source_notes.manifest
    if manifest is None:
        return cautions
    for other in plan.source_notes.other_versions:
        command = convert_command(
            other.entries, other.source_format, other.params, manifest=manifest
        )
        cautions.append(
            Problem(
                "",
                _WHERE,
                f"the converter {other.source_format!r} is installed in version "
                f"{other.installed}, and variant {other.variant} was measured with "
                f"version {other.recorded}, so its tracks tables that are not "
                "stored cannot be read. "
                + other_version_remedy(command, other.installed, other.recorded),
            )
        )
    for stale in plan.source_notes.out_of_date:
        command = convert_command(
            stale.entries, stale.source_format, stale.params, manifest=manifest
        )
        cautions.append(Problem(stale.step_id, _WHERE, _out_of_date(stale, command)))
    return cautions


def _out_of_date(stale: OutOfDate, command: str) -> str:
    count = len(stale.entries)
    entries, their, they, them = (
        ("entry", "its", "it was", "it")
        if count == 1
        else ("entries", "their", "they were", "them")
    )
    return (
        f"{count} {entries} of this step cannot be read, because {their} raw files "
        f"or media changed since {they} converted (variant {stale.variant}). Run "
        f"{command} to convert {them} again"
    )


def conversions_line(plan: Plan) -> str:
    """The conversions of one entry over the whole of *plan*, ``""`` for none.

    The sum of the steps' ``tracks_reads``. A conversion step that keeps no table
    of an entry converts it once more, to measure it, which is named apart: it
    does so for an entry that has no current row.
    """
    steps = [step for step in plan.steps if step.tracks_reads]
    if not steps:
        return ""
    total = sum(step.tracks_reads for step in steps)
    ends = (
        " and that has the most neighbors in its recording"
        if any(step.neighbor_reads for step in steps)
        else ""
    )
    read_by, entry = (
        ("1 step that reads", "it reads")
        if len(steps) == 1
        else (f"{len(steps)} steps that read", "each of them reads")
    )
    measured = (
        ", and 1 more for an entry that the conversion measures first"
        if plan.source_notes.measuring
        else ""
    )
    return (
        f"tracks conversions per entry: at least {total}, summed over {read_by} "
        f"tracks which are not stored, for an entry that {entry}{ends}{measured}"
    )


def _step_sentences(step: PlannedStep) -> str:
    message = "this step reads tracks tables that are not stored"
    if step.tracks_reads:
        times = "once" if step.tracks_reads == 1 else f"{step.tracks_reads} times"
        entry = (
            "for the entry with the most neighbors in its recording"
            if step.neighbor_reads
            else "per entry"
        )
        message += (
            f", and each run of it converts their raw files again: at least {times} "
            f"{entry}"
        )
    if step.converted_bytes:
        message += (
            ". The largest entry, with one table per camera that the step reads, "
            f"takes about {format_size(step.converted_bytes)} in memory, and "
            "converting it needs more"
        )
        if step.neighbor_reads:
            message += ". The tables of its neighbors can come on top"
    else:
        message += ". Their size in memory is not known before they are converted"
    if step.unreachable == 1:
        message += ". 1 entry cannot be read now, because its raw file is not reachable"
    elif step.unreachable:
        message += (
            f". {step.unreachable} entries cannot be read now, because their raw "
            "files are not reachable"
        )
    return message


def _remedy_sentences(notes: SourceNotes) -> str:
    command = "`mosaic convert-tracks --store table`"
    params = "with the source format and params of the conversion that made them"
    if notes.conversion_steps:
        named = and_listed([repr(step) for step in notes.conversion_steps])
        noun = "step" if len(notes.conversion_steps) == 1 else "steps"
        remedy = f'set store: "table" on {noun} {named}'
        if notes.outside_recipe:
            remedy += f", and convert the other tables with {command}, {params}"
        else:
            remedy += f", or run {command} {params}"
    else:
        remedy = f"run {command} {params}"
    return (
        "tracks tables that are not stored are converted from their raw files each "
        "time a step reads them, so the raw files must stay reachable. To convert "
        f"them once and keep the tables, {remedy}"
    )
