"""``mosaic run``, ``mosaic pipeline settle`` and ``mosaic runs commit`` hold every row family before they read an index.

A child waits for its parents' commits before it plans, and the wait reads each index
a parent's commit fenced and finds its row family by the columns the index holds. The
families of tracking register when ``mosaic.tracking.register_ops`` runs, so a command
that reads or applies such an index calls it first, whichever arm it takes. Each test
runs the command in a fresh interpreter that imports only the command's own module, and
stops the command at the call that the families are needed by.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.helpers import make_dataset, run_child

FRAMES_FAMILY = "FramesIndexRow"

PROGRAM = """
import json
import sys

import typer
from typer.testing import CliRunner

from mosaic.cli.run import run_command
from mosaic.core.pipeline.row_families import registered_families


class Stopped(Exception):
    pass


held = []


def stop(*args, **kwargs):
    held.append(sorted(family.name for family in registered_families()))
    raise Stopped


{patch}

app = typer.Typer()
_ = app.command()(run_command)
CliRunner().invoke(app, {arguments})
print(json.dumps(held))
"""

COMMIT_PROGRAM = """
import json
import sys

import typer
from typer.testing import CliRunner

from mosaic.cli.runs import runs_app
from mosaic.core.pipeline import commit
from mosaic.core.pipeline.row_families import registered_families

held = []


def stop(*args, **kwargs):
    held.append(sorted(family.name for family in registered_families()))
    raise typer.Exit(1)


commit.commit_batch = stop
CliRunner().invoke(
    runs_app, ["commit", "-m", sys.argv[1], "--batch", "b", "--attempt", "a1"]
)
print(json.dumps(held))
"""

SETTLE_PROGRAM = """
import json
import sys
from types import SimpleNamespace

import typer
from typer.testing import CliRunner

from mosaic.cli.pipeline import settle_command
import mosaic.core.pipeline.graph as graph
import mosaic.core.pipeline.graph.settle as settling
from mosaic.core.pipeline.row_families import registered_families

held = []


def stop(*args, **kwargs):
    held.append(sorted(family.name for family in registered_families()))
    raise typer.Exit(1)


graph.load_request = lambda *args: object()
graph.load_recipe_for_request = lambda *args: SimpleNamespace(ids=("s",))
settling.settle_step = stop
app = typer.Typer()
_ = app.command()(settle_command)
CliRunner().invoke(app, ["--manifest", sys.argv[1], "--request", "r", "--step", "s"])
print(json.dumps(held))
"""


def held_by(program: str, tmp_path: Path, *, arguments: str, patch: str) -> list[str]:
    """The families a fresh interpreter holds when the command reaches its stop."""
    manifest = make_dataset(tmp_path).manifest_path
    code = program.format(patch=patch, arguments=arguments)
    completed = run_child([sys.executable, "-c", code, str(manifest)])
    assert completed.returncode == 0, completed.stderr
    reached: list[list[str]] = json.loads(completed.stdout.strip().splitlines()[-1])
    assert len(reached) == 1, completed.stderr
    return reached[0]


def test_a_feature_run_holds_the_tracking_families_when_it_waits_for_its_parents(
    tmp_path: Path,
) -> None:
    held = held_by(
        PROGRAM,
        tmp_path,
        arguments='["--manifest", sys.argv[1], "--feature", "speed-angvel"]',
        patch="import mosaic.core.pipeline.parent_commits as waits\n"
        "waits.await_parent_batches = stop",
    )

    assert FRAMES_FAMILY in held


def test_a_graph_step_holds_the_tracking_families_when_it_waits_for_its_parents(
    tmp_path: Path,
) -> None:
    held = held_by(
        PROGRAM,
        tmp_path,
        arguments='["--manifest", sys.argv[1], "--graph-request", "r", "--step", "s"]',
        patch="import mosaic.core.pipeline.graph as graph\n"
        "graph.load_request = lambda *args: object()\n"
        "graph.execute_step = stop",
    )

    assert FRAMES_FAMILY in held


def test_a_settle_holds_the_tracking_families_when_it_waits_for_its_parents(
    tmp_path: Path,
) -> None:
    manifest = make_dataset(tmp_path).manifest_path
    completed = run_child([sys.executable, "-c", SETTLE_PROGRAM, str(manifest)])
    assert completed.returncode == 0, completed.stderr
    reached: list[list[str]] = json.loads(completed.stdout.strip().splitlines()[-1])

    assert [FRAMES_FAMILY in names for names in reached] == [True]


def test_a_commit_holds_the_tracking_families_when_it_applies_the_rows(
    tmp_path: Path,
) -> None:
    manifest = make_dataset(tmp_path).manifest_path
    completed = run_child([sys.executable, "-c", COMMIT_PROGRAM, str(manifest)])
    assert completed.returncode == 0, completed.stderr
    reached: list[list[str]] = json.loads(completed.stdout.strip().splitlines()[-1])

    assert [FRAMES_FAMILY in names for names in reached] == [True]
