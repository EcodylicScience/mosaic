"""Plain-text renderers for human (non-``--json``) output, printed to stdout."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import typer

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph import (
        ConditionalProvide,
        RecordedErrorWire,
        RunStatusWire,
        StepStatusWire,
        StepTypeDetail,
    )

DIGEST_PREFIX_LENGTH = 12
"""How many characters of a definition's digest a command prints."""


def render_kv(payload: Mapping[str, object]) -> None:
    """Print ``key: value`` lines to stdout."""
    for key, value in payload.items():
        typer.echo(f"{key}: {value}")


def render_table(rows: Sequence[Mapping[str, object]], columns: list[str]) -> None:
    """Print a tab-separated table (header + one row per dict) to stdout."""
    typer.echo("\t".join(columns))
    for row in rows:
        typer.echo("\t".join(str(row.get(col, "")) for col in columns))


def helpers_text(helpers: Mapping[str, str]) -> str:
    """``<helper>@<digest prefix>`` for each helper file, joined by commas."""
    return ", ".join(
        f"{name}@{sha256[:DIGEST_PREFIX_LENGTH]}" for name, sha256 in helpers.items()
    )


def render_json_block(payload: object) -> None:
    """Pretty-print a JSON block to stdout (used for schema/describe in human mode)."""
    typer.echo(json.dumps(payload, indent=2, default=str))


def recorded_error_text(error: RecordedErrorWire) -> str:
    """One line for a recorded failure: the refusal's reason, or the exception type."""
    if error.refusal is not None:
        return f"refused ({error.refusal.reason}): {error.message}"
    return f"{error.type}: {error.message}" if error.type else error.message


def excluded_entry_lines(report: RunStatusWire | StepStatusWire) -> list[str]:
    """One line for each entry *report* lists as left out, and one for the others."""
    lines = [
        f"excluded entry {entry.key}: left out after repeated failures at step "
        f"{entry.step}"
        for entry in report.excluded_entries
    ]
    if report.excluded_entries_has_more:
        hidden = report.entries_excluded - len(report.excluded_entries)
        lines.append(f"excluded entries not listed: {hidden}")
    return lines


_STEP_TYPE_HEADER = (
    "name",
    "type",
    "version",
    "category",
    "summary",
    "keywords",
    "track_spaces",
    "lane",
    "emits",
    "consumes",
    "resource_class",
    "scope_dependent",
    "fits",
    "temporal_reach",
    "temporal_reach_by_option",
    "parallelizable",
    "requires",
    "provides",
    "passthrough",
    "payload_families",
    "view_columns",
    "unavailable",
    "license_note",
)


def _conditional_phrase(entry: ConditionalProvide) -> str:
    """One conditional column with its conditions, as a person reads it."""
    conditions: list[str] = []
    if entry.when_param:
        holds = "set" if entry.when_equals is None else str(entry.when_equals)
        conditions.append(f"{entry.when_param} is {holds}")
    if entry.when_present:
        conditions.append(f"the input has {entry.when_present}")
    if not conditions:
        return entry.column
    return f"{entry.column} when {' and '.join(conditions)}"


def render_step_type_detail(
    detail: StepTypeDetail, *, helpers: Mapping[str, str] | None = None
) -> None:
    """Print a step type's facts, a table of its params, and any schema.

    *helpers* are the SHA-256 of each helper file of a definition, printed as a
    fact when there is any.

    A default reads ``required`` for a field a recipe must set and
    ``constructed`` for one whose default the model builds. The table has a
    ``name`` column when a param has a descriptive name.
    """
    facts: dict[str, object] = {}
    for key in _STEP_TYPE_HEADER:
        value: object = getattr(detail, key)
        if key == "temporal_reach_by_option" and not value:
            continue
        if isinstance(value, tuple):
            items = cast("tuple[object, ...]", value)
            value = ", ".join(str(item) for item in items)
        facts[key] = value
    if detail.conditional_provides:
        facts["conditional_provides"] = "; ".join(
            _conditional_phrase(entry) for entry in detail.conditional_provides
        )
    if helpers:
        facts["helpers"] = helpers_text(helpers)
    render_kv(facts)
    typer.echo("")
    if not detail.params:
        typer.echo("No params.")
    else:
        columns = ["path", "type", "default", "constraints", "description"]
        if any(row.descriptive_name for row in detail.params):
            columns.insert(1, "name")
        if any(row.help_card for row in detail.params):
            columns.insert(columns.index("description"), "help_card")
        render_table(
            [
                {
                    "path": row.path,
                    "name": row.descriptive_name,
                    "type": row.type,
                    "default": (
                        "required"
                        if row.required
                        else "constructed"
                        if row.constructed
                        else json.dumps(row.default)
                    ),
                    "constraints": row.constraints,
                    "help_card": row.help_card,
                    "description": row.description,
                }
                for row in detail.params
            ],
            columns,
        )
    if detail.params_schema is not None:
        typer.echo("")
        render_json_block(detail.params_schema)
