"""``mosaic scan``: refresh a dataset's indexes from the sources it declares.

Replaces ``mosaic index-media`` and ``mosaic index-tracks``, which each took the
directories to walk and the recipe to walk them with as arguments remembered
nowhere. Here the manifest holds both, so a bare ``mosaic scan`` rescans exactly
what the dataset says it draws from -- and it finally reaches labels, whose
indexer never had a command at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer

from mosaic.cli._context import load_dataset
from mosaic.cli._io import emit_json, fail, log, stdout_to_stderr

ScanKind = Literal["media", "tracks", "labels"]
ALL_KINDS: tuple[ScanKind, ...] = ("media", "tracks", "labels")


def _check_kinds(kinds: list[str] | None) -> tuple[ScanKind, ...]:
    if not kinds:
        return ALL_KINDS
    chosen: list[ScanKind] = []
    for kind in kinds:
        if kind == "media":
            chosen.append("media")
        elif kind == "tracks":
            chosen.append("tracks")
        elif kind == "labels":
            chosen.append("labels")
        else:
            fail(f"--kind must be media, tracks or labels, got {kind!r}")
    return tuple(chosen)


def scan_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    kind: Annotated[
        list[str] | None,
        typer.Option("--kind", help="Restrict to one kind (repeatable). Default: all."),
    ] = None,
    only: Annotated[
        list[str] | None,
        typer.Option(
            "--only",
            help="Restrict to these source ids (repeatable). The declaration is unchanged.",
        ),
    ] = None,
    reassign: Annotated[
        bool,
        typer.Option(
            "--reassign",
            help=(
                "Let the scan re-derive identity for rows a caller assigned, and "
                "probe every media file again. Indexed media also takes the entry "
                "and camera that an entry pattern, a camera set or the rule for a "
                "lone store gives it, except where outputs hold it. Off by default: "
                "a scan's identity is a guess and an assignment is not."
            ),
        ),
    ] = False,
    prune_unsourced: Annotated[
        bool,
        typer.Option(
            "--prune-unsourced",
            help=(
                "Also drop rows no scanned source claims. Off by default: those "
                "are usually an assignment or a reference to a file elsewhere. "
                "A label series keeps its rows. "
                "With --only, refused when a source left out shares a folder "
                "with one scanned. With --kind naming a kind that no source "
                "feeds any more, drops every row of that kind, and a scan of "
                "every kind leaves such a kind alone."
            ),
        ),
    ] = False,
    include_partial: Annotated[
        bool,
        typer.Option(
            "--include-partial",
            help=(
                "Write each divided recording's trailing sequence that is still "
                "recording. Off by default: it is held back until it closes."
            ),
        ),
    ] = False,
    checksum_workers: Annotated[
        int,
        typer.Option(
            "--checksum-workers",
            min=1,
            help=(
                "Threads that read tracks and labels files, and the files beside "
                "them, for their checksums. A scan of a large corpus on a slow "
                "share is faster with several. The rows are the same for any "
                "count, and the media scan ignores it."
            ),
        ),
    ] = 1,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit the written index paths and the divisions made as JSON.",
        ),
    ] = False,
) -> None:
    """Rescan every declared source and rewrite the indexes it feeds.

    A media source that divides its imgstore recordings writes one sequence per
    division. A sequence still recording is held back, and a division that
    cannot be written is refused. Both are listed on stderr, or under
    ``held_back`` and ``refused`` with ``--json``.

    A media scan builds the clocks of the entries of several cameras that it
    indexed or changed. An entry whose clocks cannot be built is a finding.
    ``--json`` lists what became of the clocks under ``clocks``. Without it one
    line counts the entries, and each note and unused clock declaration is a line
    on stderr.

    A source whose path is missing, a listed file that a rule skips and a group
    pattern that matches no file are warned of on stderr, and listed under
    ``findings`` with ``--json``, each naming its source. The rows of a source
    whose path is missing, whose folder contains nothing at all or cannot be
    listed stay in the index. An unmounted share leaves such a path. An empty
    folder is warned of only where the index has rows of the source.

    ``--prune-unsourced`` with ``--kind`` naming a kind that no source feeds any
    more (the last source was removed, or none was declared) drops every row of
    that kind's index, and ``--json`` lists the counts under ``pruned_rows``. A
    scan of every kind leaves such a kind alone.
    """
    from mosaic.core.media.division_wire import DivisionReportWire, division_report_wire
    from mosaic.core.pipeline.clock_wire import ClockBuildWire, clock_build_wire
    from mosaic.core.scan_findings import ScanFinding
    from mosaic.tracking import register_ops

    dataset = load_dataset(manifest)
    kinds = _check_kinds(kind)
    # A media scan that divides a store again lists the store's tracking outputs.
    register_ops()
    restrict = list(only or [])

    if restrict and len(kinds) > 1:
        wanted = set(restrict)
        matching: list[ScanKind] = [
            one
            for one in kinds
            if {source.id for source in dataset.scan_sources(one)} & wanted
        ]
        kinds = tuple(matching)
        if not kinds:
            fail(f"no declared source matches --only {restrict}")

    written: dict[str, str] = {}
    pruned: dict[str, int] = {}
    findings: list[ScanFinding] = []
    report = DivisionReportWire()
    clocks = ClockBuildWire()
    for one in kinds:
        # A kind that no source feeds has no scan to prune in, so naming it is
        # what asks for its rows to go. A scan of every kind leaves it alone.
        unfed = (
            prune_unsourced
            and bool(kind)
            and not restrict
            and not dataset.index_sources(one)
        )
        declared = bool(dataset.scan_sources(one))
        if not declared and not unfed:
            continue
        try:
            if declared:
                names = ", ".join(
                    source.id for source in dataset.scan_sources(one, only=restrict)
                )
                log(f"scanning {one}: sources {names}")
                with stdout_to_stderr():
                    if one == "media":
                        scanned = dataset.scan_media(
                            only=restrict,
                            reassign=reassign,
                            prune_unsourced=prune_unsourced,
                            include_partial=include_partial,
                        )
                        written[one] = str(scanned.path)
                        report = division_report_wire(scanned.divisions)
                        clocks = clock_build_wire(scanned.clocks)
                        findings.extend(scanned.findings)
                    else:
                        raw = (
                            dataset.scan_tracks(
                                only=restrict,
                                prune_unsourced=prune_unsourced,
                                checksum_workers=checksum_workers,
                            )
                            if one == "tracks"
                            else dataset.scan_labels(
                                only=restrict,
                                prune_unsourced=prune_unsourced,
                                checksum_workers=checksum_workers,
                            )
                        )
                        written[one] = str(raw.path)
                        findings.extend(raw.findings)
            if unfed:
                log(f"pruning {one}: no source feeds it")
                result = dataset.prune_unfed_index(one)
                written[one] = str(result.path)
                pruned[one] = result.dropped
        except KeyError as exc:
            fail(f"scan failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - surface scan failures cleanly
            fail(f"scan failed: {exc}")

    if not written:
        fail(
            "no scan sources are declared for the selected kinds. "
            "Declare one with 'mosaic sources add'."
        )

    if as_json:
        emit_json(
            {
                "indexes": written,
                "pruned_rows": pruned,
                "findings": [finding.model_dump(mode="json") for finding in findings],
                "clocks": clocks.model_dump(mode="json"),
                **report.model_dump(mode="json"),
            }
        )
        return
    for one, path in written.items():
        typer.echo(f"{one:<7} {path}")
    for one, dropped in pruned.items():
        typer.echo(f"pruned {dropped} {one} row(s): no source feeds the {one} index")
    if report.divisions:
        typer.echo(f"divided {len(report.divisions)} sequences")
    met = (
        clocks.built,
        clocks.unchanged,
        clocks.dropped,
        clocks.undeclared,
        clocks.failed,
    )
    if any(met):
        typer.echo(
            f"clocks: {len(clocks.built)} built, {len(clocks.unchanged)} unchanged, "
            f"{len(clocks.dropped)} dropped, {len(clocks.undeclared)} undeclared, "
            f"{len(clocks.failed)} failed"
        )
    for source_id in clocks.unused_declarations:
        typer.echo(
            f"unused clock declaration: the clock of media source {source_id!r} "
            "timed no camera of the entries whose clocks this scan looked at",
            err=True,
        )
    for note in clocks.notes:
        entry = f"{note.group}:{note.sequence}" if note.group else note.sequence
        typer.echo(f"clock note: {entry!r}: {note.message}", err=True)
    for label, spans in (("held back", report.held_back), ("refused", report.refused)):
        for span in spans:
            typer.echo(
                f"{label}: {span.group} ({span.reason}): {span.message}", err=True
            )
