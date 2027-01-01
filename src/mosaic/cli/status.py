"""``mosaic status``: read one run attempt (and optionally its progress) from its run-log.

Read-only and import-light -- it never loads the feature/tracking stacks. The store
is the append-only JSONL run-log under ``<dataset_root>/.mosaic/runs/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from mosaic.cli._context import load_dataset, run_log_dir_for
from mosaic.cli._io import emit_json, fail
from mosaic.cli._render import (
    excluded_entry_lines,
    recorded_error_text,
    render_json_block,
    render_kv,
)

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph import RunStatusWire

_STRUCTURED_FIELDS: Final = frozenset(
    {
        "error",
        "failed_entries",
        "failed_entries_has_more",
        "excluded_entries",
        "excluded_entries_has_more",
        "time_irregular",
        "time_irregular_has_more",
        "views_unpaired",
        "views_unpaired_has_more",
        "labels_left_out",
        "labels_left_out_has_more",
        "progress",
    }
)
"""The report fields that the plain output prints on lines of their own."""


def status_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    execution_id: Annotated[
        str, typer.Option("--execution-id", help="Attempt ULID to look up.")
    ],
    progress: Annotated[
        bool, typer.Option("--progress", help="Attach the per-step progress stream.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the row as JSON on stdout.")
    ] = False,
) -> None:
    """Show the status of one run attempt by execution_id.

    Besides the run-log snapshot, the report gives the outcome, which is
    ``partial`` for a finished attempt that lost entries or was computed without
    them, the recorded error parsed, the first 20 failed entries and the first 20
    entries left out after repeated failures.
    """
    from mosaic.core.pipeline.graph import run_status_wire

    ds = load_dataset(manifest, read_only=True)
    if not run_log_dir_for(ds).exists():
        fail("No run-logs found (nothing has run yet).")
    report = run_status_wire(ds.base_dir, execution_id, progress=progress)
    if report is None:
        fail(f"No run found with execution_id={execution_id}.")
    if as_json:
        emit_json(report.model_dump(mode="json"))
    else:
        _render_run_status(report)


def _render_run_status(report: RunStatusWire) -> None:
    """Print *report* as ``key: value`` lines, its error and entries as text."""
    payload = report.model_dump(mode="json")
    render_kv({k: v for k, v in payload.items() if k not in _STRUCTURED_FIELDS})
    if report.error is not None:
        typer.echo(f"error: {recorded_error_text(report.error)}")
    for entry in report.failed_entries:
        if entry.error is not None:
            message = recorded_error_text(entry.error)
        else:
            message = entry.reason if entry.reason == "parents_dropped" else ""
        typer.echo(f"failed entry {entry.key}: {message}")
    if report.failed_entries_has_more:
        hidden = report.entries_failed - len(report.failed_entries)
        typer.echo(f"failed entries not listed: {hidden}")
    for line in excluded_entry_lines(report):
        typer.echo(line)
    for notice in report.time_irregular:
        typer.echo(f"uneven time {notice.key}: {notice.message}")
    if report.time_irregular_has_more:
        hidden = report.entries_time_irregular - len(report.time_irregular)
        typer.echo(f"uneven time entries not listed: {hidden}")
    for entry in report.views_unpaired:
        counts = "; ".join(
            f"{pair.camera_a}/{pair.camera_b} {pair.paired} paired, "
            f"{pair.unpaired_a} unpaired in {pair.camera_a}, "
            f"{pair.unpaired_b} unpaired in {pair.camera_b}"
            for pair in entry.pairs
        )
        typer.echo(f"unpaired frames {entry.key}: {counts}")
    if report.views_unpaired_has_more:
        hidden = report.entries_views_unpaired - len(report.views_unpaired)
        typer.echo(f"unpaired frames entries not listed: {hidden}")
    for left_out in report.labels_left_out:
        typer.echo(f"labels left out {left_out.key}: {left_out.message}")
    if report.labels_left_out_has_more:
        hidden = report.entries_labels_left_out - len(report.labels_left_out)
        typer.echo(f"labels left out entries not listed: {hidden}")
    if report.progress is not None:
        typer.echo("progress:")
        render_json_block(payload["progress"])
