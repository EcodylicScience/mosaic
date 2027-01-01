"""``mosaic export``: write a dataset to one project file."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.byte_sizes import format_size
from mosaic.cli._context import load_dataset
from mosaic.cli._io import (
    emit_json,
    fail,
    fail_classified,
    stdout_to_stderr,
)
from mosaic.cli._project_file import (
    echo_report,
    REASON_PHRASES,
    exit_on_signals,
    fail_refused,
    fail_refused_as,
    files_text,
)
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.project_file import ExportPlan
    from mosaic.core.project_file.documents import Refused


def _member_sizes(plan: ExportPlan) -> dict[str, int]:
    return {member.name: member.size for member in plan.members}


def _echo_plan(plan: ExportPlan, out: Path) -> None:
    typer.echo(
        f"An export to {out} writes {files_text(plan.files)}, "
        f"{format_size(plan.bytes)}."
    )
    echo_report(plan.report, member_sizes=_member_sizes(plan))
    _echo_refusals(plan.refusals)


def _with_target(plan: ExportPlan, out: Path, base_dir: Path) -> ExportPlan:
    """*plan* with the refusal of the target *out* among its refusals, if any."""
    from mosaic.core.project_file.documents import ExportRefusedError, Refused
    from mosaic.core.project_file.write import check_target

    try:
        check_target(out, base_dir, sizes=[member.size for member in plan.members])
    except ExportRefusedError as error:
        refused = Refused(reason=error.reason, message=str(error), paths=error.paths)
        return replace(plan, refusals=(*plan.refusals, refused))
    return plan


def _echo_refusals(refusals: Sequence[Refused]) -> None:
    """Print every reason why nothing can be written."""
    if not refusals:
        return
    typer.echo(f"Refused: {len(refusals)}")
    for refusal in refusals:
        text = f"{REASON_PHRASES[refusal.reason]}: {refusal.message}"
        for line in text.splitlines():
            typer.echo(f"  {line}")


def export_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help=(
                "The project file to write, in a folder that exists and lies outside "
                "the dataset. The file must not exist."
            ),
        ),
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help=(
                "Say what the export writes and why it cannot, and write no file. "
                "A dry run takes no lock, so only the export itself notices a job "
                "that holds the dataset lock."
            ),
        ),
    ] = False,
    leave_out_missing: Annotated[
        bool,
        typer.Option(
            "--leave-out-missing",
            help=(
                "Go on when a file from outside the dataset is missing or cannot "
                "be read. Its path stays as recorded, and the report lists it."
            ),
        ),
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON.")
    ] = False,
) -> None:
    """Write a dataset with all its files to one project file.

    ``mosaic import`` makes a dataset of the file on any computer. The dataset is
    not changed. A dry run exits 1 when the dataset cannot be exported. It does not
    see a job that holds the dataset lock, which the export itself refuses.
    """
    with exit_on_signals():
        _export(
            manifest,
            user_path(out),
            dry_run=dry_run,
            leave_out_missing=leave_out_missing,
            as_json=as_json,
        )


def _export(
    manifest: Path,
    out: Path,
    *,
    dry_run: bool,
    leave_out_missing: bool,
    as_json: bool,
) -> None:
    import yaml
    from pydantic import TypeAdapter

    from mosaic.core.pipeline.commit import UncommittedRows
    from mosaic.core.pipeline.dataset_lock import DatasetLockHeld
    from mosaic.core.pipeline.error_kind import ClassifiedError
    from mosaic.core.project_file import (
        ExportPlan,
        ExportResult,
        plan_export,
    )
    from mosaic.core.project_file.documents import ExportRefusedError
    from mosaic.core.project_file.write import export_with_plan

    ds = load_dataset(manifest, read_only=True)
    plan = None
    written = None
    try:
        with stdout_to_stderr():
            if dry_run:
                planned = plan_export(ds, leave_out_missing=leave_out_missing)
                plan = _with_target(planned, out, ds.base_dir)
            else:
                written = export_with_plan(ds, out, leave_out_missing=leave_out_missing)
    except ExportRefusedError as error:
        fail_refused(error, as_json=as_json)
    except UncommittedRows as error:
        batches = (*error.batches, *error.finished_batches)
        fail_refused_as(error, "uncommitted_rows", batches, as_json=as_json)
    except DatasetLockHeld as error:
        paths = [str(error.base_dir)]
        fail_refused_as(error, "dataset_locked", paths, as_json=as_json)
    except ClassifiedError as error:
        fail_classified(error, as_json=as_json)
    except (OSError, ValueError, yaml.YAMLError) as error:
        fail(f"export failed: {error}")

    if written is not None:
        result, exported = written
        if as_json:
            emit_json(TypeAdapter(ExportResult).dump_python(result, mode="json"))
            return
        typer.echo(
            f"Wrote {result.file}: {files_text(result.files)}, "
            f"{format_size(result.bytes)}."
        )
        echo_report(result.report, member_sizes=_member_sizes(exported))
    if plan is not None:
        if as_json:
            adapter = TypeAdapter(ExportPlan)
            emit_json(adapter.dump_python(plan, mode="json", exclude={"members"}))
        else:
            _echo_plan(plan, out)
        if plan.refusals:
            raise typer.Exit(code=1)
