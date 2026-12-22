"""``mosaic prune-exports``: delete the current store exports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from mosaic.cli._context import load_dataset
from mosaic.cli._io import (
    echo_group,
    emit_json,
    fail,
    fail_classified,
    stdout_to_stderr,
)


def prune_exports_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    apply: Annotated[
        bool,
        typer.Option(
            "--apply/--dry-run",
            help="Delete current store exports. Default is a dry-run report.",
        ),
    ] = False,
    min_age_hours: Annotated[
        float,
        typer.Option(
            "--min-age-hours",
            help=(
                "Never delete a file modified inside this window. This keeps a "
                "newly written export that a queued tracker run is about to "
                "read. An older export that a queued run reads is not protected."
            ),
        ),
    ] = 24.0,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON.")
    ] = False,
) -> None:
    """Delete the current store exports, the videos export-store made of imgstores.

    For a finished project: it reclaims the space of copies that prune-media
    keeps because they are current. The store's link and the export's index row
    go with each file, and export-store makes the export again when a tool needs
    it. An export is kept and listed when it holds a playback link, when its
    store is not indexed or not on disk, when it has no index row, or when it is
    linked under another export recipe. Joined exports are not covered. Run it
    when no queued job reads the exports. Dry-run by default.
    """
    from mosaic.core.media.prune import decline_text
    from mosaic.core.pipeline.error_kind import ClassifiedError

    ds = load_dataset(manifest, read_only=not apply)
    try:
        with stdout_to_stderr():
            report = ds.prune_exports(apply=apply, min_age_hours=min_age_hours)
    except ClassifiedError as error:
        fail_classified(error, as_json=as_json)
    except OSError as error:
        fail(f"prune-exports failed: {error}")

    if as_json:
        emit_json(report.payload())
        return

    if report.declined is not None:
        typer.echo(f"prune-exports: declined -- {decline_text(report.declined)}")
        return

    verb = "deleted" if report.applied else "would delete"
    typer.echo(
        f"prune-exports: {verb} {len(report.files_deleted)} file(s), "
        f"{report.bytes_reclaimed} byte(s), and "
        f"{report.rows_dropped} index row(s)."
    )
    # The recipe comes from the installed mosaic, so a shell on another version
    # than the worker's judges the worker's exports differently.
    for target, recipe in sorted(report.export_recipes.items()):
        typer.echo(f"  current export recipe, {target}: {recipe}")
    echo_group("file(s) to delete", [str(p) for p in report.files_deleted])
    echo_group("link(s) to clear", report.links_cleared)
    if report.held_for_age:
        typer.echo(
            f"{report.held_for_age} file(s) held back as newer than "
            f"{min_age_hours}h; re-run later or lower --min-age-hours."
        )
    for header, paths in (
        ("export(s) holding a playback link, kept", report.playback_linked),
        ("export(s) whose source is no longer indexed, kept", report.unsourced),
        ("export(s) whose store is not on disk, kept", report.source_missing),
        ("linked export(s) with no index row, kept", report.unrowed),
        ("linked export(s) under another export recipe, kept", report.other_recipe),
    ):
        echo_group(header, [str(path) for path in paths])
    for backup in report.backups:
        typer.echo(f"backup: {backup}")
