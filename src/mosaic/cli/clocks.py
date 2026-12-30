"""``mosaic clocks``: build the clock of each camera and report how cameras pair.

``build`` is the step that ``mosaic scan`` takes for the entries it indexed.
``report`` reads the built clocks and writes nothing. The printers of a build's
JSON model are shared with ``mosaic scan``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, NamedTuple

import typer

from mosaic.cli._context import displayed_reads, load_dataset
from mosaic.cli._io import (
    emit_json,
    entries_scope,
    fail,
    fail_classified,
    log,
    resolve_choices,
    stdout_to_stderr,
)
from mosaic.cli.tags import ManifestOption

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.clock_report import ClockReport
    from mosaic.core.pipeline.clock_wire import ClockBuildWire

__all__ = ["clocks_app", "echo_clock_counts", "echo_clock_remarks"]

clocks_app = typer.Typer(
    name="clocks",
    help="Build the clock of each camera and report how cameras pair in time.",
    no_args_is_help=True,
    add_completion=False,
)

_EntryOption = Annotated[
    list[str] | None,
    typer.Option(
        "--entry",
        help=(
            "A group:sequence entry (repeatable), or a saved selection as @name, "
            "alone. Not with --group."
        ),
    ),
]
_GroupOption = Annotated[
    list[str] | None,
    typer.Option(
        "--group",
        help="Every indexed entry of a group (repeatable). Not with --entry.",
    ),
]


class _Selected(NamedTuple):
    """The entries that ``--entry`` or ``--group`` select.

    Attributes:
        entries: Every selected entry.
        named: The entries that were named one by one, none for groups.
        of_groups: Whether groups selected the entries, which are then named as
            the originals index writes them.
    """

    entries: set[Entry]
    named: set[Entry]
    of_groups: bool


def _selected(
    dataset: Dataset,
    entry: list[str] | None,
    group: list[str] | None,
    *,
    as_json: bool,
) -> _Selected | None:
    """Return the selected entries, ``None`` without a selector.

    A group that the media index lists no entry of leaves as a classified error.
    """
    choice = entries_scope(entry, group)
    if choice is None:
        return None
    scope = resolve_choices(dataset, choice, None, as_json=as_json).scope
    try:
        entries = dataset.resolve_scope(scope).entries
    except FileNotFoundError as error:
        fail(f"the groups cannot be listed: {error}")
    if scope.groups is not None:
        _refuse_groups_without_media(scope.groups, entries, as_json=as_json)
    return _Selected(entries, scope.entry_pairs or set(), scope.groups is not None)


def _refuse_groups_without_media(
    groups: Iterable[str], entries: set[Entry], *, as_json: bool
) -> None:
    """Refuse the *groups* that none of *entries* is of."""
    from mosaic.core._scope_names import UnknownScopeNames

    found = {group for group, _ in entries}
    missing = [group for group in dict.fromkeys(groups) if group not in found]
    if not missing:
        return
    named = ", ".join(repr(group) for group in missing)
    message = f"{len(missing)} of the groups have no entry in the media index: {named}."
    error = UnknownScopeNames(message, missing={"groups": missing})
    fail_classified(error, as_json=as_json)


def _label(group: str, sequence: str) -> str:
    return repr(f"{group}:{sequence}" if group else sequence)


def echo_clock_counts(clocks: ClockBuildWire) -> None:
    """Print the line that counts the entries of a build by what became of them."""
    typer.echo(
        f"clocks: {len(clocks.built)} built, {len(clocks.unchanged)} unchanged, "
        f"{len(clocks.dropped)} dropped, {len(clocks.undeclared)} undeclared, "
        f"{len(clocks.failed)} failed"
    )


def echo_clock_remarks(clocks: ClockBuildWire, *, run: str) -> None:
    """Print one line on stderr per unused declaration and per note of a build.

    Args:
        clocks: What the build did.
        run: What looked at the clocks, ``scan`` or ``build``.
    """
    for source_id in clocks.unused_declarations:
        log(
            f"unused clock declaration: the clock of media source {source_id!r} "
            f"timed no camera of the entries whose clocks this {run} looked at"
        )
    for note in clocks.notes:
        log(f"clock note: {_label(note.group, note.sequence)}: {note.message}")


@clocks_app.command("build")
def build_clocks(
    manifest: ManifestOption,
    entry: _EntryOption = None,
    group: _GroupOption = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Build the clocks of each entry of several cameras, or of the selected entries.

    Every selected entry is built again, one of a single camera included. It exits 1
    when an entry fails, and when an entry named with --entry has no camera with a
    clock source, after writing the others. A camera without a clock source is
    listed and does not otherwise change the exit code.
    """
    from mosaic.core.pipeline.clock_index import linked_clock_refusal
    from mosaic.core.pipeline.clock_wire import clock_build_wire
    from mosaic.core.pipeline.error_kind import ClassifiedError

    dataset = load_dataset(manifest)
    selected = _selected(dataset, entry, group, as_json=as_json)
    try:
        with stdout_to_stderr():
            report = dataset.build_clocks(
                None if selected is None else selected.entries
            )
    except (OSError, ValueError, RuntimeError, ClassifiedError) as exc:
        fail(f"clocks build failed: {exc}")
    clocks = clock_build_wire(report)

    if as_json:
        emit_json(clocks.model_dump(mode="json"))
    else:
        echo_clock_counts(clocks)
        for failure in clocks.failed:
            label = _label(failure.group, failure.sequence)
            log(f"clock failed: {label}: {failure.message}")
        for undeclared in clocks.undeclared:
            label = _label(undeclared.group, undeclared.sequence)
            for camera in undeclared.cameras:
                log(f"undeclared: {label}: camera {camera!r} has no clock source")
        echo_clock_remarks(clocks, run="build")

    named: set[Entry] = set() if selected is None else selected.named
    clocked = {*report.built, *report.unchanged, *report.failed}
    without_source = sorted(named - clocked)
    for found in without_source:
        try:
            linked = linked_clock_refusal(dataset, found)
        except (OSError, ValueError):
            # A linked index that cannot be read leaves the general line.
            linked = None
        if linked is not None:
            log(f"no clock: {linked}")
            continue
        log(
            f"no clock: {_label(*found)}: no camera of the entry has a clock source, "
            "or the media index lists no media for it. Declare a `clock` on the "
            "media source of its videos in dataset.yaml."
        )
    if report.failed or without_source:
        raise typer.Exit(code=1)


def _default_entries(dataset: Dataset) -> set[Entry]:
    """Every entry of several cameras, and each other entry that has a clock row."""
    from mosaic.core.pipeline.clock_index import read_clock_rows
    from mosaic.core.pipeline.entry_cameras import multi_camera_entries

    rowed = {
        (row.group, row.sequence) for row in read_clock_rows(dataset) if not row.stream
    }
    return rowed | multi_camera_entries(dataset).keys()


def _echo_report(report: ClockReport) -> None:
    """Print each entry of *report* with its cameras, pairs and notes."""
    if not report.entries:
        typer.echo("No entry has a clock to report.")
        return
    for entry in report.entries:
        typer.echo(_label(entry.group, entry.sequence))
        if entry.refusal is not None:
            typer.echo(f"  {entry.refusal.reason}: {entry.refusal.message}")
            continue
        for camera in entry.cameras:
            holes = "hole" if camera.n_gaps == 1 else "holes"
            line = (
                f"  camera {camera.camera!r}  {camera.kind}, {camera.provenance}, "
                f"clock_id {camera.clock_id}, period {camera.period_s:.6g} s, "
                f"{camera.n_frames} frames, {camera.n_gaps} {holes}"
            )
            if camera.n_gaps:
                line += f" (longest {camera.max_gap_s:.6g} s)"
            if camera.residual_s is not None:
                line += f", residual {camera.residual_s:.6g} s"
            if camera.last_counter is not None:
                line += f", last counter {camera.last_counter}"
            typer.echo(line)
        for name in entry.without_clock:
            typer.echo(
                f"  camera {name!r}  no clock source, or not built since it was "
                "declared"
            )
        for pair in entry.pairs:
            named = f"  pair {pair.camera_a!r} {pair.camera_b!r}"
            if pair.paired is None:
                typer.echo(f"{named}  not placed on one session time")
                continue
            line = (
                f"{named}  {pair.paired} paired, {pair.unpaired_a} and "
                f"{pair.unpaired_b} unpaired at {pair.tolerance_s:.6g} s"
            )
            if pair.median_offset_s is not None:
                line += (
                    f", offsets median {pair.median_offset_s:.6g} s, 99th percentile "
                    f"{pair.p99_offset_s:.6g} s"
                )
            if pair.drift is not None:
                line += f", drift {pair.drift.replace('_', ' ')}"
            typer.echo(line)
        for note in entry.notes:
            typer.echo(f"  note: {note}")


@clocks_app.command("report")
def report_clocks(
    manifest: ManifestOption,
    entry: _EntryOption = None,
    group: _GroupOption = None,
    tolerance_s: Annotated[
        float | None,
        typer.Option(
            "--tolerance-s",
            min=0.0,
            help=(
                "The largest offset in seconds at which two frames pair. Default: "
                "half the smaller period of the two cameras."
            ),
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """List each camera's clock and how each two cameras pair, writing nothing.

    Without a selector it lists every entry of several cameras, and each other entry
    that has a clock. An entry without a current clock is listed with the reason.
    """
    from mosaic.core.pipeline.clock_report import clock_report

    with displayed_reads():
        dataset = load_dataset(manifest, read_only=True)
        selected = _selected(dataset, entry, group, as_json=as_json)
        try:
            if selected is None:
                entries = _default_entries(dataset)
            elif selected.of_groups:
                # A scope labels a nameless entry by its file's stem, and the
                # clocks are kept under that name.
                cameras = dataset.media_scope(selected.entries).cameras
                entries = {(camera.group, camera.sequence) for camera in cameras}
            else:
                entries = selected.entries
            report = clock_report(dataset, entries, tolerance_s)
        except (OSError, ValueError) as exc:
            fail(f"clocks report failed: {exc}")
    if as_json:
        emit_json(report.model_dump(mode="json"))
        return
    _echo_report(report)
