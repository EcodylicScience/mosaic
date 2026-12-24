"""One dataset described in one read: its manifest, its counts, its schemas and frame rates.

:func:`dataset_summary` returns a :class:`DatasetSummary`. The CLI's
``mosaic describe --json`` is that model dumped.

A summary reads the manifest, the tracks index, the originals media index and
an inventory of three artifact kinds. Its recordings are named by
:mod:`mosaic.core.recording`. It writes nothing, takes no lock and
creates no root.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import Field


from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink, DatasetTag, SplitRole
from mosaic.core.media.facts_columns import read_link_cell
from mosaic.core.media.store_division import DivisionRule, RecordingIdentity
from mosaic.core.media.store_rate import positive_rate, store_rate_mismatch
from mosaic.core.pipeline.inventory import (
    ArtifactKind,
    DatasetInventory,
    existing_tracks_records,
    inventory,
    reportable_universe,
)
from mosaic.core.entry import Entry, entry_token
from mosaic.core.pipeline.arena_index import ArenaIndexError
from mosaic.core.pipeline.inventory.wire import (
    CamerasUnknownWire,
    cameras_unknown_wire,
)
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.labels_index import labels_rows, readable_label_kinds
from mosaic.core.pipeline.tracks_raw_index import read_tracks_raw_index
from mosaic.core.pipeline.tracks_index import (
    FrameExtents,
    frame_extents_of,
    select_variant_rows,
    unpinned_candidates,
    tracks_rows,
)
from mosaic.core.raw_report import RawReport, raw_report
from mosaic.core.recording import (
    OrderFacts,
    Recording,
    count_breaks,
    facts_from_frame_extents,
    recording_name,
    utc_text,
)
from mosaic.core.schema import LEGACY_SCHEMA
from mosaic.core.selections import (
    SelectionSummary,
    UnreadableSelection,
    list_selections,
    unreadable_selections,
)
from mosaic.core.strict_model import StrictModel

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset

__all__ = [
    "SUMMARY_KINDS",
    "ArenaLayoutSummary",
    "DatasetCounts",
    "DatasetSummary",
    "DividedRecordingSummary",
    "FrameRateCount",
    "RecordingDivisionSummary",
    "RecordingSummary",
    "SelectionSummary",
    "TrackSchemaCount",
    "UndividedRecordingSummary",
    "arena_layout_summaries",
    "dataset_next_steps",
    "raw_label_rows",
    "dataset_summary",
    "selection_summaries",
]

SUMMARY_KINDS: Final[tuple[ArtifactKind, ...]] = (
    "tracks-variant",
    "feature",
    "trained-model",
)
"""The artifact kinds whose records a summary counts."""


class DatasetCounts(StrictModel):
    """How much a dataset holds.

    Attributes:
        sequences: The ``(group, sequence)`` entries whose tracks table exists,
            across every tracks variant.
        recordings: The recordings of the entries that the media index or the
            tracks index names. The sequences of a continuous group are one
            divided recording, and every other entry is an undivided one.
        divided_recordings: The recordings among them that are divided.
        videos: The files of the originals media index, one per video file or
            imgstore store. The divisions of a store count as one.
        tracks_variants: The tracks variants in the tracks index. ``None`` when
            the inventory did not report the kind.
        feature_runs: The feature runs, one per storage directory and run id.
            ``None`` when the inventory did not report the kind.
        models: The trained models. ``None`` when the inventory did not report
            the kind, as an inventory read without the tracking contributors
            registered does not.
    """

    sequences: int
    recordings: int = 0
    divided_recordings: int = 0
    videos: int
    tracks_variants: int | None
    feature_runs: int | None
    models: int | None


class TrackSchemaCount(StrictModel):
    """One track schema and the number of tracks tables recorded under it.

    Attributes:
        name: The schema name. A row with no recorded schema counts as the
            legacy schema, ``trex_v1``.
        tables: The tracks index rows that record it. A row is counted only
            when its table exists on disk.
    """

    name: str
    tables: int


class FrameRateCount(StrictModel):
    """One frame rate and the number of indexed videos recorded at it.

    Attributes:
        fps: The frame rate, as the media index records it. Rates within the
            store tolerance of it count as it, and it is the lowest of them.
        videos: The media index rows that record it or a rate counted as it.
    """

    fps: float
    videos: int


class RecordingDivisionSummary(StrictModel):
    """The rule that divides a recording's stores, and the span of its divisions.

    Attributes:
        frames: The frames of a full division.
        chunksize: The frames per chunk of the recording's stores.
        identity: ``store`` when the recording is one store, ``camera`` when it
            is every store of one camera serial.
        camera_serial: The serial of the recording's camera, ``""`` when its
            stores record none.
        first_start_utc: When its first division starts, ISO 8601 UTC.
        last_start_utc: When its last division starts, ISO 8601 UTC.
        n_breaks: The boundaries between neighboring divisions whose frames do
            not continue: a gap, a store boundary or a missing division.
    """

    frames: int
    chunksize: int
    identity: RecordingIdentity
    camera_serial: str
    first_start_utc: str
    last_start_utc: str
    n_breaks: int


class DividedRecordingSummary(StrictModel):
    """One divided recording, with the first and last of its sequences.

    Attributes:
        name: The recording's name, its continuous group.
        kind: ``divided``.
        n_sequences: The sequences it holds.
        first_sequence: The entry token of its first sequence in recording
            order: by the first frames of their divisions or their tracks
            tables, then by a natural sort of their names. A member with two
            labeled tracks variants leaves a recording declared by hand in name
            order.
        last_sequence: The entry token of its last sequence in that order.
        division: The rule and the span of a recording whose sequences are the
            divisions of its stores, ``None`` for one declared by hand.
            Per-sequence facts are in the listing of its sequences.
    """

    name: str
    kind: Literal["divided"]
    n_sequences: int
    first_sequence: str
    last_sequence: str
    division: RecordingDivisionSummary | None = None


class UndividedRecordingSummary(StrictModel):
    """One undivided recording, whose one sequence is named by the recording.

    Attributes:
        name: The recording's name, its entry token: ``group:sequence``, or the
            bare sequence in the empty group.
        kind: ``undivided``.
    """

    name: str
    kind: Literal["undivided"]


RecordingSummary = Annotated[
    DividedRecordingSummary | UndividedRecordingSummary, Field(discriminator="kind")
]
"""One recording of a summary, told apart by its ``kind``."""


class ArenaLayoutSummary(StrictModel):
    """One declared arena layout.

    Attributes:
        recording: The name of the recording it is declared for.
        camera: The camera it applies to, ``""`` for every camera.
        arenas: Its arena names, in ordinal order.
        digest: The layout's digest, recorded on its index row.
        assignment_digest: The digest of the layout without its boundaries and
            regions of interest, which the assigned tracks record.
    """

    recording: str
    camera: str
    arenas: tuple[str, ...]
    digest: str
    assignment_digest: str


def arena_layout_summaries(ds: Dataset) -> tuple[ArenaLayoutSummary, ...]:
    """Return every declared arena layout, by recording and camera. Writes nothing.

    Raises:
        ArenaIndexError: If the arenas index cannot be read as declared.
    """
    return tuple(
        ArenaLayoutSummary(
            recording=recording_name(key.recording),
            camera=key.camera,
            arenas=declared.layout.names,
            digest=declared.digest,
            assignment_digest=declared.layout.assignment_digest(),
        )
        for key, declared in sorted(ds.arena_layouts().items())
    )


def selection_summaries(
    ds: Dataset,
) -> tuple[tuple[SelectionSummary, ...], tuple[UnreadableSelection, ...]]:
    """Return the saved selections of *ds*, and the files that hold none.

    Nothing is written.

    Returns:
        The readable selections, by name, and the files of the selections
        directory that cannot be read, by file name.
    """
    return (
        tuple(selection.summary() for selection in list_selections(ds)),
        tuple(unreadable_selections(ds)),
    )


class DatasetSummary(StrictModel):
    """What a dataset is and how much it holds.

    Attributes:
        manifest: The absolute path of the manifest file.
        name: The manifest's ``name``.
        uuid: The manifest's ``uuid``, ``None`` for a manifest without one.
        manifest_version: The format version of the file on disk, before any
            in-memory migration.
        version: The dataset's own version string.
        created_at: When the manifest was first written, ISO-8601 UTC.
        notes: The manifest's free text.
        tags: The typed dataset tags, in display order.
        links: The linked datasets, in lookup order.
        continuous_groups: The groups whose sequences divide one recording.
        splits: The role of each named group in a held-out protocol, ``train``,
            ``test`` or ``sealed``. Empty when the manifest declares none.
        recordings: The recordings of the entries that the media index or the
            tracks index names, by group and then by sequence. A divided one
            names its first and last sequences, and an undivided one is its
            one sequence.
        arena_layouts: The declared arena layouts, by recording and camera.
        managed_by: The manifest's top-level ``managed_by`` value, verbatim.
        api_managed: Whether ``managed_by`` names a managing service.
        counts: Sequences, videos and artifacts.
        cameras_unknown: Each multi-camera entry with tracks made before
            per-camera tracking, as the inventory lists it. ``counts.sequences``
            does not count an entry whose only tracks these are.
        track_schemas: The schemas of the tracks tables, by name.
        frame_rates: The frame rates of the indexed videos, ascending, one per
            file. Rows with a blank or non-positive rate are left out.
        selections: The saved selections, by name.
        inventory_errors: The inventory's read failures, one per kind, each
            prefixed with its kind, and one per selection file that cannot be
            read, prefixed ``selections``. That kind's count omits what failed.
        next_steps: What the dataset needs before a pipeline reads its tracks
            or labels, from its declared sources, its raw indexes and its
            converted tables (:func:`dataset_next_steps`). Empty when nothing
            is missing.
        raw_report: What the raw indexes, the tracks index and the run-logs
            record about the raw data (:func:`~mosaic.core.raw_report.raw_report`).
            ``None`` unless the summary was asked for it.
    """

    manifest: str
    name: str
    uuid: str | None
    manifest_version: int
    version: str
    created_at: str | None
    notes: str
    tags: tuple[DatasetTag, ...]
    links: tuple[DatasetLink, ...]
    continuous_groups: tuple[str, ...]
    recordings: tuple[RecordingSummary, ...] = ()
    arena_layouts: tuple[ArenaLayoutSummary, ...] = ()
    managed_by: JsonValue
    api_managed: bool
    splits: dict[str, SplitRole] = Field(default_factory=dict)
    selections: tuple[SelectionSummary, ...] = ()
    counts: DatasetCounts
    track_schemas: tuple[TrackSchemaCount, ...]
    frame_rates: tuple[FrameRateCount, ...]
    inventory_errors: tuple[str, ...]
    next_steps: tuple[str, ...] = ()
    raw_report: RawReport | None = None
    cameras_unknown: tuple[CamerasUnknownWire, ...] = ()


def dataset_summary(
    ds: Dataset, *, found: DatasetInventory | None = None, raw: bool = False
) -> DatasetSummary:
    """Describe *ds*: its manifest fields, counts, track schemas and frame rates.

    Args:
        ds: The dataset to describe. Never written to.
        found: An inventory of *ds* to count artifacts from, such as
            ``mosaic.tracking.dataset_inventory`` returns. ``None`` reads
            :data:`SUMMARY_KINDS` with the contributors already registered, so
            ``counts.models`` is ``None`` unless the tracking contributors are.
        raw: Whether to fill ``raw_report``, which reads the run-logs and lists
            the directories of the declared tracks and labels sources.

    Returns:
        The summary.
    """
    held = found if found is not None else inventory(ds, kinds=SUMMARY_KINDS)
    manifest = ds.manifest
    tracks_index = tracks_rows(ds)
    tracks = existing_tracks_records(ds, tracks_index)
    media_rows = _media_rows(ds)
    media = _media_files(media_rows)
    entries = ds.recording_entries()
    extents = _member_extents(ds, tracks_index, entries)
    divisions = ds.division_facts(entries)
    every_recording = ds.recordings(
        entries,
        order_facts={**facts_from_frame_extents(extents), **divisions},
    )
    rules = _division_rules(media_rows)
    try:
        layouts = arena_layout_summaries(ds)
        layout_errors: tuple[str, ...] = ()
    except ArenaIndexError as exc:
        layouts = ()
        layout_errors = (f"arenas: {exc}",)
    saved, unreadable = selection_summaries(ds)
    selection_errors = tuple(
        f"selections: the file {file.file} cannot be read: {file.reason}"
        for file in unreadable
    )
    return DatasetSummary(
        manifest=str(ds.manifest_path.absolute()),
        name=manifest.name,
        uuid=manifest.uuid,
        manifest_version=manifest.migrated_from
        if manifest.migrated_from is not None
        else manifest.manifest_version,
        version=manifest.version,
        created_at=manifest.created_at,
        notes=manifest.notes,
        tags=manifest.ordered_tags(),
        links=manifest.links,
        continuous_groups=ds.continuous_groups,
        recordings=tuple(
            _recording_summary(recording, divisions, rules)
            for recording in every_recording
        ),
        arena_layouts=layouts,
        selections=saved,
        splits=dict(sorted(manifest.splits.items())),
        managed_by=manifest.managed_by,
        api_managed=manifest.is_managed,
        counts=DatasetCounts(
            sequences=len(reportable_universe(ds)),
            recordings=len(every_recording),
            divided_recordings=sum(
                recording.kind == "divided" for recording in every_recording
            ),
            videos=len(media),
            tracks_variants=_count(held, "tracks-variant"),
            feature_runs=_count(held, "feature"),
            models=_count(held, "trained-model"),
        ),
        track_schemas=tuple(
            TrackSchemaCount(name=name, tables=tables)
            for name, tables in sorted(
                Counter(
                    record.get("std_format", "") or LEGACY_SCHEMA for record in tracks
                ).items()
            )
        ),
        frame_rates=_frame_rate_counts(
            fps
            for fps in (positive_rate(row.get("fps") or "") for row in media)
            if fps is not None
        ),
        inventory_errors=(*held.errors, *layout_errors, *selection_errors),
        next_steps=dataset_next_steps(ds, converted_tracks=len(tracks)),
        raw_report=raw_report(ds) if raw else None,
        cameras_unknown=cameras_unknown_wire(held.cameras_unknown),
    )


def _member_extents(
    ds: Dataset, tracks_index: pd.DataFrame, entries: Iterable[Entry]
) -> FrameExtents:
    """Return the tracks frame extents of the divided recordings' members.

    Each member's extent is read from *tracks_index* as ``build_manifest`` reads
    it without a pinned variant. A recording with a member of two labeled
    variants contributes no extent, because a summary chooses no variant and an
    overlapped run over it refuses.
    """
    divided = {group for group, _ in entries if ds.recording_kind(group) == "divided"}
    rows = tracks_index[tracks_index["group"].astype(str).isin(divided)]
    extents: FrameExtents = {}
    for _, members in rows.groupby(rows["group"].astype(str), sort=True):
        try:
            known = unpinned_candidates(ds, members, warn=False)
            resolved = select_variant_rows(known)
        except ValueError:
            continue
        extents.update(frame_extents_of(resolved))
    return extents


def _division_rules(
    rows: Iterable[dict[str, str]],
) -> dict[str, tuple[DivisionRule, str] | None]:
    """Return the rule and the camera serial of each group's division rows.

    A group maps to ``None`` when its division rows disagree on either or its
    rule cell does not read.
    """
    found: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        cell = read_link_cell(row, "division_rule")
        if cell:
            found.setdefault(read_link_cell(row, "group"), set()).add(
                (cell, read_link_cell(row, "camera_serial"))
            )
    rules: dict[str, tuple[DivisionRule, str] | None] = {}
    for group, cells in found.items():
        rules[group] = None
        if len(cells) == 1:
            ((cell, serial),) = cells
            try:
                rules[group] = (DivisionRule.from_cell(cell), serial)
            except ValueError:
                pass
    return rules


def _recording_summary(
    recording: Recording,
    divisions: Mapping[Entry, OrderFacts],
    rules: Mapping[str, tuple[DivisionRule, str] | None],
) -> RecordingSummary:
    """Return *recording*'s name and kind, with its first and last members when divided.

    A divided recording whose members are each a division of *divisions* under
    one rule of *rules* states that rule and the span of its divisions.
    """
    if recording.kind == "undivided":
        return UndividedRecordingSummary(name=recording.name, kind="undivided")
    return DividedRecordingSummary(
        name=recording.name,
        kind="divided",
        n_sequences=len(recording.members),
        first_sequence=entry_token(*recording.members[0]),
        last_sequence=entry_token(*recording.members[-1]),
        division=_division_summary(recording, divisions, rules.get(recording.name)),
    )


def _division_summary(
    recording: Recording,
    divisions: Mapping[Entry, OrderFacts],
    rule: tuple[DivisionRule, str] | None,
) -> RecordingDivisionSummary | None:
    """Return the rule and span of *recording*'s divisions.

    ``None`` unless every member is a division of *divisions* under one *rule*.
    """
    starts = [
        divisions[member].start_utc
        for member in recording.members
        if member in divisions
    ]
    if rule is None or len(starts) < len(recording.members):
        return None
    first, last = starts[0], starts[-1]
    if first is None or last is None:
        return None
    division_rule, serial = rule
    return RecordingDivisionSummary(
        frames=division_rule.frames,
        chunksize=division_rule.chunksize,
        identity=division_rule.identity,
        camera_serial=serial,
        first_start_utc=utc_text(first),
        last_start_utc=utc_text(last),
        n_breaks=count_breaks(recording.members, divisions),
    )


def _count(held: DatasetInventory, kind: ArtifactKind) -> int | None:
    """Return the records of *kind*, ``None`` when *held* did not report the kind."""
    if kind not in held.scope.kinds or kind in held.unavailable_kinds:
        return None
    return len(held.of_kind(kind))


def _media_rows(ds: Dataset) -> list[dict[str, str]]:
    """Return the originals media index rows, empty when the media root is undeclared."""
    if not ds.has_root(ds.resolve_media_root()):
        return []
    return ds.read_media_index()


def _media_files(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Return the first row of each file of *rows*, by its stored ``abs_path``.

    The divisions of one store are rows of one file. A row without a path is
    its own.
    """
    files: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        path = row.get("abs_path", "")
        if path and path in seen:
            continue
        seen.add(path)
        files.append(row)
    return files


def _frame_rate_counts(rates: Iterable[float]) -> tuple[FrameRateCount, ...]:
    """Count *rates* by rate, ascending, one count for rates within the store tolerance.

    A store's rate is measured from its timestamps. Two stores of one camera
    report rates a few parts per million apart. A rate joins the count of the
    lowest rate before it unless the two differ by more than
    :data:`~mosaic.core.media.store_rate.STORE_RATE_TOLERANCE`
    (:func:`~mosaic.core.media.store_rate.store_rate_mismatch`).
    """
    counts: list[FrameRateCount] = []
    for rate in sorted(rates):
        if counts and store_rate_mismatch([counts[-1].fps, rate]) is None:
            counts[-1] = FrameRateCount(
                fps=counts[-1].fps, videos=counts[-1].videos + 1
            )
        else:
            counts.append(FrameRateCount(fps=rate, videos=1))
    return tuple(counts)


def dataset_next_steps(
    ds: Dataset, *, converted_tracks: int | None = None
) -> tuple[str, ...]:
    """What *ds* needs before a pipeline reads its tracks or labels.

    A dataset that is scanned and not converted has no entries, and a plan over
    it covers none, so it reads as empty. Each step names what is missing:
    a tracks source to declare, sources to scan, raw files to convert.

    Args:
        ds: The dataset. Never written to.
        converted_tracks: The tracks tables that exist, when the caller has
            counted them.
    """
    if converted_tracks is None:
        converted_tracks = len(existing_tracks_records(ds, tracks_rows(ds)))
    steps: list[str] = []
    sources = ds.manifest.sources
    raw_tracks = _raw_rows(ds, "tracks_raw")
    declared = sources.media or sources.tracks or sources.labels
    if converted_tracks == 0:
        if not raw_tracks and not declared:
            steps.append(
                "declare a source of raw tracks files (mosaic sources add, or "
                "manage_dataset add_source), then scan it"
            )
        elif sources.tracks and not raw_tracks:
            steps.append(
                "scan the declared tracks sources (mosaic scan, or manage_dataset "
                "scan): the raw tracks index is empty"
            )
        elif raw_tracks:
            steps.append(
                f"convert the {raw_tracks} raw tracks files: begin a recipe with a "
                "convert-tracks step and read its output with tracks: {step: <id>}"
            )
    files = [source for source in sources.labels if source.series is None]
    series = [source.series for source in sources.labels if source.series is not None]
    raw_labels = _raw_rows(ds, "labels_raw")
    unscanned = (files and not raw_labels) or any(
        not _series_rows(ds, name) for name in series
    )
    if unscanned:
        steps.append(
            "scan the declared labels sources (mosaic scan, or manage_dataset "
            "scan): a raw labels index is empty"
        )
    if files and raw_labels:
        if not _has_converted_labels(ds):
            steps.append(
                f"convert the {raw_labels} raw labels files with a convert-labels "
                "step, and read them with labels: {step: <id>}"
            )
    return tuple(steps)


def raw_label_rows(ds: Dataset) -> int:
    """The raw labels index rows: the uploaded files' and every series'."""
    names = {source.series for source in ds.manifest.sources.labels if source.series}
    return _raw_rows(ds, "labels_raw") + sum(
        _series_rows(ds, name) for name in sorted(names)
    )


def _series_rows(ds: Dataset, series: str) -> int:
    """The rows of one label series' index, 0 when it is absent."""
    if not ds.has_root("labels_raw"):
        return 0
    return len(read_tracks_raw_index(series_index_path(ds, series)))


def _raw_rows(ds: Dataset, root: str) -> int:
    """The rows of a raw index, 0 when its root is undeclared or it is absent."""
    if not ds.has_root(root):
        return 0
    return len(read_tracks_raw_index(ds.get_root(root) / "index.csv"))


def _has_converted_labels(ds: Dataset) -> bool:
    """Whether any labels kind has a converted table in its index or a link's."""
    return any(len(labels_rows(ds, kind)) > 0 for kind in readable_label_kinds(ds))
