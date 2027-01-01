"""``mosaic import``: make a dataset of a project file."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.byte_sizes import format_size
from mosaic.cli._io import emit_json, fail, fail_classified, stdout_to_stderr
from mosaic.cli._project_file import (
    echo_report,
    echo_section,
    exit_on_signals,
    fail_refused,
    files_text,
)
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.project_file import ImportResult


def _unpacked_sizes(folder: Path) -> dict[str, int]:
    """The size of each file of the imported *folder*, by its member name."""
    return {
        f"dataset/{path.relative_to(folder).as_posix()}": path.stat().st_size
        for path in folder.rglob("*")
        if path.is_file()
    }


def _echo_import(result: ImportResult) -> None:
    folder = result.manifest.parent
    # Counted on disk: the header also counts the records that stay in the file.
    sizes = _unpacked_sizes(folder)
    typer.echo(
        f"Imported {result.project.dataset.name} into {folder}: "
        f"{files_text(len(sizes))}, {format_size(sum(sizes.values()))}."
    )
    typer.echo(f"Manifest: {result.manifest}")
    echo_report(result.report, member_sizes=sizes)
    if result.records_to is None:
        echo_section("Records left in the project file", result.records)
    echo_section("Definitions, code to review before a run", result.definitions)
    models = [f"{model.kind} {model.run_id}" for model in result.models]
    echo_section("Models, code to review before a run", models)
    echo_section("Requests that read as running", result.running_requests)
    if result.running_requests:
        typer.echo(
            "Nothing runs in this copy. Such a request can block new work here.\n"
            "Record it cancelled here, without signalling a process. The command "
            "refuses while the copied records are recent:"
        )
        manifest = str(result.manifest.absolute())
        for request_id in result.running_requests:
            command = ["mosaic", "cancel", "--manifest", manifest]
            command += ["--request", request_id, "--record-only"]
            typer.echo(f"  {shlex.join(command)}")
        typer.echo(
            "A plain 'mosaic cancel' of such a request can stop the original's job "
            "on the same computer."
        )
    echo_section("Requests that do not read", result.unreadable_requests)


def import_command(
    file: Annotated[Path, typer.Argument(help="The project file.")],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help=(
                "The folder of the new dataset. It must not exist, and its parent "
                "folder must."
            ),
        ),
    ],
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON.")
    ] = False,
) -> None:
    """Make a new dataset folder of a project file that ``mosaic export`` wrote.

    Nothing from the file is run. Review its feature definitions and models before a
    run, because a run runs their code.
    """
    with exit_on_signals():
        _import(user_path(file), user_path(out), as_json=as_json)


def _import(file: Path, out: Path, *, as_json: bool) -> None:
    import yaml
    from pydantic import TypeAdapter

    from mosaic.core.pipeline.error_kind import ClassifiedError
    from mosaic.core.project_file import ImportResult, import_dataset
    from mosaic.core.project_file.documents import ImportRefusedError

    try:
        with stdout_to_stderr():
            result = import_dataset(file, out)
    except ImportRefusedError as error:
        fail_refused(error, as_json=as_json)
    except ClassifiedError as error:
        fail_classified(error, as_json=as_json)
    except (OSError, ValueError, yaml.YAMLError) as error:
        fail(f"import failed: {error}")

    if as_json:
        emit_json(TypeAdapter(ImportResult).dump_python(result, mode="json"))
    else:
        _echo_import(result)
