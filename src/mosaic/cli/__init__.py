"""The ``mosaic`` CLI: a thin Typer adapter over the library's Job Contract.

Bound to the ``mosaic`` console script via ``[project.scripts]`` in
``pyproject.toml`` (``mosaic = "mosaic.cli:app"``). This CLI is the executor's
unit of work (Layer 2 shells out to ``mosaic run --json``) and the future
MCP-stdio payload, so it is never throwaway. Command modules keep their heavy
mosaic imports lazy (inside the command bodies) so ``--help`` and the read-only
commands stay fast and import-light.
"""

from __future__ import annotations

import typer

from mosaic.cli.agent import agent_app
from mosaic.cli.arenas import arenas_app
from mosaic.cli.calibration import calibration_app
from mosaic.cli.cancel import cancel_command
from mosaic.cli.clocks import clocks_app
from mosaic.cli.release import release_command
from mosaic.cli.convert_labels import convert_labels_command
from mosaic.cli.convert_tracks import convert_tracks_command
from mosaic.cli.describe import describe_command
from mosaic.cli.examples import examples_app
from mosaic.cli.export import export_command
from mosaic.cli.features import features_app
from mosaic.cli.import_ import import_command
from mosaic.cli.init import init_command
from mosaic.cli.inventory import inventory_app
from mosaic.cli.links import links_app
from mosaic.cli.media import media_app
from mosaic.cli.models import models_app
from mosaic.cli.scan import scan_command
from mosaic.cli.sequence_tags import sequence_tags_app
from mosaic.cli.selection import selection_app
from mosaic.cli.sources import sources_app
from mosaic.cli.splits import splits_app
from mosaic.cli.tags import notes_app, tags_app
from mosaic.cli.pipeline import pipeline_app
from mosaic.cli.pipeline_retire import retire_command
from mosaic.cli.pipeline_score import score_command
from mosaic.cli.preview import preview_command
from mosaic.cli.prerequisites import prerequisites_command
from mosaic.cli.prune_exports import prune_exports_command
from mosaic.cli.prune_joined import prune_joined_command
from mosaic.cli.prune_media import prune_media_command
from mosaic.cli.reconcile import reconcile_command
from mosaic.cli.reindex import reindex_command
from mosaic.cli.measure_tracks import measure_tracks_command
from mosaic.cli.upgrade_tracks import upgrade_tracks_command
from mosaic.cli.sweep_tracking import sweep_tracking_command
from mosaic.cli.reprobe_media import reprobe_media_command
from mosaic.cli.run import run_command
from mosaic.cli.runs import runs_app
from mosaic.cli.sequences import sequences_command
from mosaic.cli.status import status_command
from mosaic.cli.summarize import summarize_command
from mosaic.cli.tracking import tracking_app
from mosaic.cli.track import track_command
from mosaic.cli.wait import wait_command
from mosaic.version import installed_version

app = typer.Typer(
    name="mosaic",
    help="Mosaic execution CLI: run features and tracking ops under the Job Contract.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_version_and_exit(value: bool) -> None:
    if value:
        typer.echo(installed_version())
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version_and_exit,
        is_eager=True,
        help="Print the installed mosaic version and exit.",
    ),
) -> None:
    """Root options of the mosaic CLI.

    Args:
        version: Print the installed version and exit before any subcommand runs.
    """


# Compute + observe (the critical path that unblocks the Layer-2 executor).
_ = app.command(name="run")(run_command)
_ = app.command(name="prerequisites")(prerequisites_command)
_ = app.command(name="status")(status_command)
app.add_typer(runs_app, name="runs")
_ = app.command(name="cancel")(cancel_command)
_ = app.command(name="wait")(wait_command)
_ = app.command(name="release")(release_command)
_ = app.command(name="track")(track_command)

# Discover.
app.add_typer(features_app, name="features")
app.add_typer(tracking_app, name="tracking")
app.add_typer(media_app, name="media")
_ = app.command(name="describe")(describe_command)
_ = app.command(name="sequences")(sequences_command)
_ = app.command(name="preview")(preview_command)
_ = app.command(name="summarize")(summarize_command)
app.add_typer(inventory_app, name="inventory")
app.add_typer(models_app, name="models")
_ = pipeline_app.command(name="score")(score_command)
_ = pipeline_app.command(name="retire")(retire_command)
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(agent_app, name="agent")
app.add_typer(examples_app, name="examples")

# Dataset prep.
_ = app.command(name="init")(init_command)
app.add_typer(sources_app, name="sources")
app.add_typer(selection_app, name="selection")
_ = app.command(name="scan")(scan_command)
app.add_typer(clocks_app, name="clocks")
app.add_typer(notes_app, name="notes")
app.add_typer(tags_app, name="tags")
app.add_typer(sequence_tags_app, name="sequence-tags")
app.add_typer(splits_app, name="splits")
app.add_typer(arenas_app, name="arenas")
app.add_typer(calibration_app, name="calibration")
app.add_typer(links_app, name="links")
_ = app.command(name="reindex")(reindex_command)
_ = app.command(name="reconcile")(reconcile_command)
_ = app.command(name="reprobe-media")(reprobe_media_command)
_ = app.command(name="prune-media")(prune_media_command)
_ = app.command(name="prune-exports")(prune_exports_command)
_ = app.command(name="prune-joined")(prune_joined_command)
_ = app.command(name="sweep-tracking")(sweep_tracking_command)
_ = app.command(name="measure-tracks")(measure_tracks_command)
_ = app.command(name="upgrade-tracks")(upgrade_tracks_command)
_ = app.command(name="convert-tracks")(convert_tracks_command)
_ = app.command(name="convert-labels")(convert_labels_command)

# Move or share a dataset.
_ = app.command(name="export")(export_command)
_ = app.command(name="import")(import_command)

__all__ = ["app"]
