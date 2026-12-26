"""``mosaic convert-tracks``: convert raw tracks (tracks_raw/) to standard parquet (tracks/)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Annotated, cast

import typer

from mosaic.cli._context import load_dataset
from mosaic.cli._io import (
    AdmissionMarginOption,
    MinFreeMemoryOption,
    ParallelModeOption,
    RunEntriesOption,
    RunGroupsOption,
    RunSequencesOption,
    WorkersOption,
    command_line_scope,
    emit_json,
    fail,
    fail_classified,
    failure_json,
    load_json_arg,
    parallel_settings,
    resolve_choices,
    stdout_to_stderr,
    with_command_line_scope,
)
from mosaic.core.pipeline.parallelism import effective_parallel

_SCOPE_FLAGS_REMEDY = (
    "--entries group:sequence (repeatable), or --groups / --sequences, which "
    "combine as a cross product. Omit them all to cover everything."
)
"""How to name a scope with this command's flags, appended to a scope refusal."""


def convert_tracks_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    params: Annotated[
        str | None,
        typer.Option("--params", help="Converter params as JSON, @file.json, or @-."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing output parquet files."),
    ] = False,
    merge_per_sequence: Annotated[
        bool | None,
        typer.Option(
            "--merge-per-sequence/--no-merge-per-sequence",
            help=(
                "Merge rows per (group, sequence). Default: each format's "
                "converter decides. --merge-per-sequence forces it for every "
                "format, --no-merge-per-sequence for none."
            ),
        ),
    ] = None,
    group_from: Annotated[
        str | None,
        typer.Option(
            "--group-from",
            help=(
                "'filename' | 'infile'. Default: filename, the group the "
                "source's --group-from gives each file, else the group inside the "
                "file, as convert-labels names the same file's labels. Any other "
                "value is refused."
            ),
        ),
    ] = None,
    source_format: Annotated[
        str | None,
        typer.Option(
            "--source-format",
            help="Convert only the raw rows of this format (e.g. 'calms21_npy').",
        ),
    ] = None,
    store: Annotated[
        str | None,
        typer.Option(
            "--store",
            help=(
                "'table' writes the converted tracks tables. 'source' writes none: "
                "each table is converted again from its raw files at each read, so "
                "they must stay reachable. resample-tracks, assign-arenas, "
                "assign-identities and label conversions that place events by time "
                "need a stored table. "
                "'source' keeps a table that is already stored and current (with "
                "--overwrite it does not), and refuses files that merge into one "
                "sequence and files that hold several sequences. Default: keep what "
                "each entry has, and store a new entry."
            ),
        ),
    ] = None,
    strict_schema: Annotated[
        bool,
        typer.Option(
            "--strict-schema/--no-strict-schema",
            help=(
                "Refuse a table that fails schema validation instead of warning "
                "and skipping its sequence. Off by default, which is the "
                "converter default."
            ),
        ),
    ] = False,
    groups: RunGroupsOption = None,
    sequences: RunSequencesOption = None,
    entries: RunEntriesOption = None,
    workers: WorkersOption = None,
    parallel_mode: ParallelModeOption = None,
    min_free_memory_fraction: MinFreeMemoryOption = 0.0,
    admission_margin: AdmissionMarginOption = 0.0,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the result as JSON.")
    ] = False,
) -> None:
    """Convert raw tracks into schema-valid parquet under tracks/.

    Converts every raw row, or with --entries, --groups or --sequences only the
    entries they name, read against the raw index. A name that the dataset does not
    hold is refused before anything is converted. A name that a file holding several
    sequences may hold is accepted until the file is read. If the file turns out not
    to hold it, the others are converted, the name is reported (under not_found with
    --json) and the command exits 1.
    """
    from mosaic.core._scope_names import (
        UnknownScopeNames,
        conversion_run_files,
        corrected_entries,
        names_not_found,
        refuse_unknown_names,
    )
    from mosaic.core.dataset import ConversionOutcome
    from mosaic.core.pipeline.convert_ops import ConvertTracksOp
    from mosaic.core.pipeline.ops import ScopeRefused
    from mosaic.core.pipeline.source_cells import asked_storage

    parallel = effective_parallel(
        parallel_settings(
            workers, parallel_mode, min_free_memory_fraction, admission_margin
        ),
        parallelizable=ConvertTracksOp.parallelizable,
    )
    ds = load_dataset(manifest)
    scope_choice = command_line_scope(
        entries,
        groups,
        sequences,
        None,
        subject="convert-tracks",
        scope_camera="refuses",
    )
    chosen = resolve_choices(ds, scope_choice, None, as_json=as_json)
    scope = chosen.scope
    params_value = load_json_arg(params)
    params_dict: dict[str, object] | None = None
    if params_value is not None:
        if not isinstance(params_value, dict):
            fail("--params must be a JSON object.")
        params_dict = cast("dict[str, object]", params_value)
    if strict_schema:
        # An explicit flag wins over the same key in --params, and is the surface a
        # caller should reach for: the key was only ever reachable through
        # `--params '{"strict_schema": true}'`, which reads like an obscure
        # converter setting rather than the refusal it is.
        params_dict = {**(params_dict or {}), "strict_schema": True}
    try:
        storage = asked_storage(store)
    except ValueError as error:
        fail(str(error))
    try:
        with stdout_to_stderr():
            pending = (
                None
                if scope.is_unset
                else conversion_run_files(ds, source_format, group_from)
            )
            if pending is not None:
                try:
                    refuse_unknown_names(
                        ds,
                        scope,
                        pending=pending,
                        assumed=corrected_entries(ds, source_format),
                        selection=chosen.selections.get("", ""),
                    )
                except UnknownScopeNames as error:
                    # Names that all exist and select no raw row are left to the
                    # conversion, which refuses that scope itself.
                    if error.missing:
                        raise
            check_names = partial(
                names_not_found,
                ds,
                scope,
                source_format=source_format,
                group_from=group_from,
                selection=chosen.selections.get("", ""),
            )
            try:
                outcome = ds.convert_all_tracks(
                    params=params_dict,
                    overwrite=overwrite,
                    merge_per_sequence=merge_per_sequence,
                    group_from=group_from,
                    store=storage,
                    source_format=source_format,
                    scope=None if scope.is_unset else scope,
                    parallel=parallel,
                )
            except ScopeRefused:
                # A scope of names that no file holds selects nothing, and is
                # reported as a run that converted nothing.
                unfound = check_names()
                if unfound is None:
                    raise
                outcome = ConversionOutcome(converted=0)
            else:
                unfound = check_names()
    except UnknownScopeNames as error:
        fail_classified(error, as_json=as_json)
    except ScopeRefused as refusal:
        message = with_command_line_scope(str(refusal), _SCOPE_FLAGS_REMEDY)
        fail_classified(refusal, as_json=as_json, message=message)
    except Exception as exc:  # noqa: BLE001 - surface conversion errors cleanly
        fail(f"convert-tracks failed: {exc}")
    if outcome.lost_everything or (unfound is not None and outcome.converted == 0):
        status = "failed"
    else:
        status = "ok" if outcome.ok and unfound is None else "partial"
    missing = {} if unfound is None else unfound.missing
    if as_json:
        # "ok" was emitted unconditionally, so a run in which every sequence
        # failed to convert exited 0 reporting success.
        emit_json(
            {
                "status": status,
                "converted": outcome.converted,
                "written": outcome.converted - outcome.current,
                "current": outcome.current,
                "failed": outcome.failed,
                "failed_entries": [
                    failure_json(failure) for failure in outcome.failures
                ],
                "variants": list(outcome.variants),
                "not_found": {
                    kind: missing.get(kind, [])
                    for kind in ("entries", "groups", "sequences")
                },
            }
        )
    else:
        converted = (
            f"Converted {outcome.converted} sequence(s): "
            f"{outcome.converted - outcome.current} written, "
            f"{outcome.current} current"
        )
        if outcome.ok and status != "failed":
            typer.echo(f"{converted}.")
        else:
            typer.echo(f"{converted}; {outcome.failed} failed.", err=status == "failed")
    if unfound is not None:
        typer.echo(str(unfound), err=True)
    if status == "failed" or unfound is not None:
        # Losing every entry is the AllEntriesFailed rule, and a name that was not
        # found is a part of the command not done: the exit status says so.
        raise typer.Exit(code=1)
