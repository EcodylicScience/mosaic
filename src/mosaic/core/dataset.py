# dataset.py
from __future__ import annotations

import datetime
import functools
import itertools
import json
import multiprocessing
import os
import re
import sys
import warnings
from collections import Counter
from collections.abc import Collection, Hashable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import AbstractContextManager, contextmanager, nullcontext
import dataclasses
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Concatenate,
    Dict,
    Final,
    Iterable,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    TypeGuard,
    cast,
    overload,
)


import numpy as np
import pandas as pd
from mosaic_media import (
    VIDEO_EXTENSIONS,
    MediaFacts,
    MediaProbeError,
)

from .group_policy import group_policy
from .helpers import (
    detect_label_format,
    is_nameless_entry,
    make_entry_key,
    parse_entry_key,
    place_label_payload,
    text_cell,
    to_safe_name,
)
from .label_intervals import refuse_segments_only
from .multi_label import refuse_multi_label
from .media.camera_sets import (
    NamedEntry,
    StoreNames,
    camera_set_of,
    declared_camera_sets,
    store_sequence_name,
)
from .media.drift import MeasurementOrigin, MediaDrift, classify_identity
from .media.facts_columns import (
    PATTERN_ASSIGNMENT_SOURCE,
    MEDIA_IDENTITY_COLUMNS,
    MEDIA_INDEX_COLUMNS as MEDIA_INDEX_COLUMNS,  # re-exported for API/tests
    AnalysisDerivativeMissingError,
    AssignmentSource,
    ProbeMetadata,
    derivative_path_for_target,
    displayed_size,
    media_row_entry,
    media_row_key,
    media_row_uuid,
    read_link_cell,
    row_division,
    row_facts_or_none,
    row_mapping,
    row_to_facts,
    series_facts_or_none,
)
from .media.moved_rows import Move, content_key, moved_notes, moved_rows
from .media.probe_row import probe_video_metadata, row_from_facts
from .media.scan_arrangement import (
    EntryHold,
    ListedOutputs,
    MediaArrangement,
    MediaNote,
    SharedCamera,
    arrange_media,
    arrange_scopes,
)
from .media.store_division import (
    DIVISION_ASSIGNMENT_SOURCE,
    CommittedDivision,
    DivisionPlan,
    DivisionRefused,
    DivisionRule,
    HeldBack,
    MediaRowKey,
    RefusedSpan,
    StoreWindow,
    held_back_of,
    refused_of,
    store_base_name,
)
from .media.store_rate import store_rate_mismatch
from .media.timeline import summed_frame_count
from .media.uniformity import UniformityVerdict, camera_uniformity
from .pipeline.verified_view import index_present, refused_opens
from .root_lookup import RootLookup
from .schema import (
    TrackSchemaError,
    TrackSchema,
    ensure_track_schema,
    registered_track_schemas,
    schema_space,
)
from .stored_paths import (
    lies_within,
    link_tree,
    manifest_file_path,
    normalize_path_map,
    path_map_from_environment,
    remap_single_path as _remap_single_path,
    resolve_stored_path,
    resolve_stored_paths,
    resolved_mounts,
    reverse_path_map,
    stored_form,
    tree_relative_cell,
)
from .track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    TrackConverter,
    TrackConvertParams,
    ensure_track_converters_registered,
    format_merges_per_sequence,
    get_track_converter,
    merge_on_column_union,
    track_converter_origin,
)
from .label_converter import (
    LabelConverter,
    LabelConvertParams,
    ClockedLabelConverter,
    LabelEntry,
    TrackClock,
    TracksPlacementRefused,
    get_label_converter,
    label_converter_origin,
    label_sequence_from_stem,
)
from .media.prune import (
    PruneReport,
    declined_report,
    prune_media as _prune_media,
)
from .media.reprobe import (
    ReprobeAbort,
    ReprobeReport,
    reprobe_media as _reprobe_media,
)
from .entry import (
    Entry,
    EntryKeyCollisionError,
    entry_key_collision,
    entry_token,
    validate_entry_name,
)
from .file_names import file_identity, folded_name
from .arenas import ArenaKey, ArenaLayout
from .recording import (
    OrderFacts,
    Recording,
    RecordingKey,
    RecordingKind,
    adjacent,
    order_members,
    recording_kind,
    recording_name,
    recording_name_collision,
    recording_of,
    recordings,
    sequence_frame,
)
from .dataset_discovery import enclosing_dataset
from .json_value import JsonValue
from .manifest import (
    UNUSABLE_LINK_ERRORS,
    AnyScanSource,
    DatasetLink,
    DatasetManifest,
    DatasetTag,
    LabelsScanSource,
    DIVISION_MANIFEST_VERSION,
    ManifestVersionError,
    MediaDivision,
    MediaLayout,
    MediaScanSource,
    RawScanSource,
    ScanSource,
    ScanSources,
    SOURCE_TRACKS_MANIFEST_VERSION,
    SourceKind,
    SplitRole,
    declared_manifest_version,
    default_roots,
    empty_root_template,
    legacy_tracking_roots,
    new_manifest,
    now_stamp,
    overlapping_sources,
    paths_nest,
    read_manifest,
    resolve_manifest_path,
    validate_root_inside,
    write_manifest,
)
from .scope import Scope, camera_scope_refusal
from .typed_attribute import TypedAttributeType, TypedAttributeValue
from .pipeline._utils import (
    ResolvedScope,
    now_iso as _now_iso,
)
from .pipeline.id_tags import read_id_tags
from .pipeline.input_join import InputJoin
from .pipeline.media_scale import CameraScalesDisagree
from .pipeline.entry_conversion import (
    ConversionBounds,
    convert_entry_table,
    placed_conversion,
    placed_hints,
)
from .pipeline.placement import FrameBound
from .pipeline.linked_rows import LINK_ID_COLUMN
from .pipeline.reserved_folders import ReservedFolders
from .pipeline.scan_claim import PathFilter, ScanClaim, Unclaimed
from .scan_findings import (
    MISSED_SAMPLE,
    FindingLog,
    RawKind,
    ScanFinding,
    ScanProblem,
    merged as merged_findings,
    SourceAbsence,
    absence_finding,
    source_absence,
)
from .pipeline.artifact_kinds import ArtifactKind, LinkedKind
from .pipeline.index_stamp import IndexStamp, file_stamp
from .pipeline.refusal import Refusal
from .pipeline.clock_index import (
    CLOCKS_ROOT,
    ClockRow,
    ClockCameraReading,
    clock_camera_reading,
    clock_index_path,
    missing_clock_columns,
    read_clock_rows,
    transcode_command,
)
from .pipeline.visibility import is_refused_open, refused_open_cause
from .pipeline.clock_build import (
    ClockBuildReport,
    ClockCamera,
    ClockFile,
    ClockMedia,
    build_entry_clocks,
    clock_media,
    drop_clock_rows,
    indexed_facts,
)
from .pipeline.entry_cameras import (
    entry_key_owners,
    multi_camera_entries,
    shared_key_error,
)
from .pipeline.atomic_temps import sweep_atomic_temps
from .pipeline.file_digest import file_digest, md5_digest
from .pipeline.entry_pool import (
    EntryFailure,
    EntryPool,
    OrderedResults,
    ResourceReporter,
    dataset_ref,
    worker_dataset,
)
from .pipeline.parallelism import ParallelSettings, default_max_workers
from .pipeline.process_pool import caller_guarded_process_pool
from .pipeline.staged_tables import (
    ReplacedTable,
    StagedTrackTable,
    TableCommitter,
    sweep_staged,
)
from .pipeline.models import MODEL_INDEX_PATH_COLUMNS
from .pipeline.media_frame import media_index_frame
from .pipeline.media_index import (
    MediaIndexScope as MediaIndexScope,  # re-exported for API/tests
    RowStat,
    StoreGroupingError,
    build_media_index_row,
    build_prior_order,
    media_raw_compositions,
    densify_video_order,
    frame_from_rows,
    load_media_index_frame,
    mtime_iso,
    read_media_index as _read_media_index,
    refuse_merged_store_recordings,
    unnamed_cameras_error,
)
from .pipeline.variant_sidecar import VariantSidecar
from .pipeline.tracks_identity import (
    convert_variant_payload,
    converted_format,
    converter_op,
    read_tracks_variant,
    tracks_run_id,
    tracks_variant_root,
    write_tracks_variant,
)
from .pipeline.labels_identity import (
    clocked_label_identity_params,
    label_convert_variant_payload,
    label_converter_op,
    labels_run_id,
    labels_variant_root,
    read_empty_label_sources,
    write_empty_label_sources,
    write_labels_variant,
)
from .pipeline.index_commit import (
    IndexBuild,
    attempt_mode_active,
    read_committed_index,
    read_index_frame,
    write_index_file,
)
from .pipeline.generations import IndexGenerationStale
from .pipeline.index_csv import index_records
from .pipeline.dataset_lock import shared_dataset_lock
from .pipeline.index_lock import (
    IndexLockUnsupported,
    index_lock,
    refuse_caching_mount,
)
from .pipeline.label_series import revision_of, series_spec
from .pipeline.label_series_index import (
    carried_series_digests,
    ensure_series_root,
    label_series_frame,
    read_label_series,
    LabelSeriesIndexRow,
    row_for_revision_file,
    series_index_path,
)
from .pipeline.sequence_index import (
    SEQUENCE_LABEL_COLUMNS,
    SequenceLabelRow,
    SourceRoot,
    amend_sequence_labels,
    media_compositions_for,
    read_sequence_labels,
    sequence_index_path,
    sequence_compositions_current,
    sequence_label_path,
    sequence_labels,
    write_sequence_compositions,
)
from .pipeline.dataset_indexes import (
    DatasetIndex,
    iter_dataset_indexes,
    label_kinds,
)
from .pipeline.arena_index import (
    DeclaredLayout,
    entry_arena_row,
    read_arena_index_rows,
    read_arena_layouts,
    read_declared_layout,
    write_arena_layouts,
)
from .pipeline.calibration_index import (
    CalibrationReport,
    StoredCalibration,
    read_calibrations,
    read_entry_calibration,
    store_calibration,
    unmatched_calibration_findings,
)
from .pipeline.entry_keys import (
    entries_kept_beside,
    entries_of_rows,
    index_entries,
    media_index_entries,
    root_index_entries,
)
from .pipeline.definitions.store import is_under_definitions_root
from .pipeline.preprocess_layout import media_variant_filter, media_variants_root
from .pipeline.promotion import correction_revision
from .pipeline.tracking_roots import (
    TRACKING_ROOT,
    TRACKING_ROOTS,
    is_under_tracking_root,
)
from .pipeline.converted_table import (
    ConversionPlan,
    ConvertedOnRead,
    RecordRefused,
    drop_rows_lines,
    recorded_params,
    source_refusal,
    stored_table_remedy,
)
from .pipeline.conversion_output import (
    STORE_TABLE_REMEDY,
    ConversionOutput,
    SourceConversionRefused,
    merge_refusal,
    several_sequences_refusal,
    measured_output,
    stored_output,
)
from .pipeline.source_cells import (
    TrackStorage,
    asked_storage,
    read_converter_params,
    read_source_companions,
)
from .pipeline.stored_table import StoredTable
from .pipeline.table_reference import TableReference
from .pipeline.tracks_index import (
    TRACKS_INDEX_PATH_COLUMNS,
    AmbiguousTracksVariant,
    CellBackfill,
    adopt_legacy_columns,
    backfill_frame_extents,
    backfill_pair_frames,
    backfill_table_digests,
    backfill_frames_read,
    backfill_known_tail_loss,
    is_source_row,
    source_row,
    backfill_media_frames,
    FrameAxisMismatch,
    FrameTailShortfall,
    TracksRowDraft,
    variant_candidate_rows,
    frame_axis_mismatches,
    frame_tail_shortfalls,
    resolve_raw_files,
    consumed_composition_for,
    consumed_compositions_for,
    legacy_view,
    located_row_table,
    media_drift,
    read_frame_extent,
    read_tracks_index,
    row_tables,
    rows_with_tables,
    rows_in_scope,
    select_variant_rows,
    tracks_index_path,
    tracks_rows,
    variant_entry_rows,
    UnknownCameraWarning,
    unknown_camera_message,
    unpinned_read,
    conversion_is_done,
    read_committed_tracks_index,
    storage_to_write,
    changed_rows,
)
from .pipeline.labels_index import (
    LABELS_INDEX_PATH_COLUMNS,
    LabelSourceState,
    RecordedLabelSource,
    label_entry_state,
    label_source_is_kept,
    decode_label_cell,
    encode_label_ids,
    recode_label_ids,
    encode_label_names,
    label_map_from_cells,
    labels_index_path,
    labels_rows,
    read_labels_index,
    recorded_label_sources,
    select_label_variant_rows,
    write_labels_row,
)
from .pipeline.tracks_raw_index import (
    CompanionRule,
    EntryNamedTwice,
    RawEntryNamedTwice,
    TracksRawIndexRow,
    TracksRawIndexScope,
    build_tracks_raw_row,
    companion_records,
    entries_named_twice,
    frame_from_rows as _tracks_frame_from_rows,
    group_for_path,
    iter_track_files,
    load_tracks_raw_index_frame,
    no_companions,
    read_tracks_raw_index as _read_tracks_raw_index,
    sequence_rule,
    SourceFileFilter,
    source_file_filter,
    source_label,
    TRACKS_RAW_FAMILY,
    labels_raw_compositions,
    tracks_raw_compositions,
    tracks_raw_index_frame,
    walked_files,
)
from mosaic.core.pipeline._utils import atomic_savez_digested
from .pipeline.raw_companions import (
    CompanionRecord,
    companions_cell,
    companions_of,
    refuse_malformed_companions,
)
from .pipeline.row_families import apply_raw_digests
from .pipeline.rows_file import RawDigests, frame_cells
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .pipeline.feature_run_removal import AfterCommit
    from .pipeline.job import CancelToken
    from .pipeline.progress import ProgressCallback
    from .pipeline.reconcile import ReconcileFinding, ReconcileReport
    from .media.prune import DeclineReason as TranscodeDeclineReason
    from .media.prune_exports import PruneExportsReport
    from .media.prune_joined import JoinedPruneReport
    from .cameras import CameraSystem
    from .media.pattern_rows import PatternRows
    from .pipeline.sweep import SweepClass, SweepReport


def _normalize_patterns(pats) -> tuple[str, ...]:
    if pats is None:
        return tuple()
    if isinstance(pats, str):
        return (pats,)
    try:
        return tuple(pats)
    except TypeError:
        return (str(pats),)


# Per-root, the path-bearing columns beyond ``abs_path``. One table rather than a
# special case per root, because both path passes read raw CSVs and have no row
# class to ask -- so a column missing from here silently stops being portable,
# which is what happened to the tracks index's ``source_abs_path`` until now.
#
# The tracker entries come from the tracking-root registry rather than being
# listed here: three hand-written tuples beside a table of three roots is the
# arrangement where adding a fourth tracker means remembering a second place,
# and the add-a-tracker recipe had a checklist item for exactly that.
#
# The ``models`` entry is a union across the two row types living under that
# root -- a trained model and a converted dataset -- because the lookup is by
# root key and both are ``models/<kind>/index.csv``. Naming a column a given
# index does not have is harmless: both passes intersect against the frame's
# real columns rather than creating what is missing.
_CORRECTION_COL: Final = "_correction_revision"
"""Groupby key naming which promoted revision a raw row is, 0 for an upload.

Derived per call rather than stored: it is a property of the filename promotion
chose, and a column in ``tracks_raw/index.csv`` would be a second place for it to
disagree from.
"""

INDEX_PATH_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "tracks": TRACKS_INDEX_PATH_COLUMNS,
    # ``labels`` belongs here for the same reason ``tracks`` does: its rows carry
    # a ``source_abs_path`` naming the upload they were converted from. Left out,
    # every portability pass walked the labels index and rewrote only
    # ``abs_path``, so a dataset moved between machines kept a labels row
    # pointing at the old one's filesystem -- and reported itself portable.
    "labels": LABELS_INDEX_PATH_COLUMNS,
    "models": MODEL_INDEX_PATH_COLUMNS,
    "clocks": ("anchors",),
    **{key: root.path_columns for key, root in TRACKING_ROOTS.items()},
}

# The track-converter registry moved to ``core.track_converter``. That is what
# closes the cycle noted at the foot of this file: a converter no longer imports
# ``dataset`` in order to register itself.
#
# ``register_track_converter`` is deliberately NOT re-exported here. It is now a
# class decorator rather than ``(src_format, fn)``, so a name that still
# resolved but meant something else would be worse than an ImportError --
# import it from ``mosaic.core.track_converter``.
#
# ``TRACK_SEQ_ENUM`` is gone too. It was a second dict keyed by the same
# src_format string and populated by the same modules, so it could register an
# enumerator for a format with no converter; enumeration is now a method on the
# converter class, behind its ``enumerable`` flag.


# The label-converter registry moved to ``mosaic.core.label_converter`` (imported
# at the top), the same relocation ``track_converter`` made and for the same
# reason: a converter importing ``dataset`` to register itself while ``dataset``
# imported the registry to dispatch was the cycle. The typed ``labels/<kind>/``
# schema lives on ``LabelsIndexRow`` in ``labels_index`` -- there is no
# ``LABEL_INDEX_COLUMNS`` list to keep in step with it any more.


def _unhashed(path: Path) -> str:
    """The digest of a scan phase that reads no file."""
    _ = path
    return ""


@dataclass(frozen=True)
class _RawScanPlan:
    """What a raw scan found, before anything is written.

    Attributes:
        kind: Which raw index the pass feeds.
        rows: One row per file the scan indexes, in file order.
            ``_plan_raw_rows`` leaves their digests blank, and ``_with_digests``
            fills them in before the commit.
        claim: What the pass replaces: the claim given, widened by the files the
            walk found and the ones it skipped.
        source: The id of the declared source scanned, or ``""`` for a scan of
            none.
        sequence_path_pattern: The pattern that named the rows' sequences, if any.
    """

    kind: RawKind
    rows: list[TracksRawIndexRow]
    claim: ScanClaim
    source: str
    sequence_path_pattern: str | None


@dataclass(frozen=True)
class _SourcePass:
    """One selected source of a scan: its findings and what it will write.

    Attributes:
        source: The declared source.
        log: Where the source's findings go.
        plan: The source's planned rows, or ``None`` for a label series, which
            writes an index of its own and is never planned.
        absence: What the scan found of the source's path at its start.
        series: What a label series source will write to the index of its series.
    """

    source: RawScanSource
    log: FindingLog
    plan: _RawScanPlan | None
    absence: SourceAbsence | None
    series: _SeriesPlan | None = None

    def without_files(self) -> _SourcePass:
        """This pass with nothing to write and nothing claimed."""
        plan, series = self.plan, self.series
        return replace(
            self,
            plan=None if plan is None else replace(plan, rows=[], claim=ScanClaim()),
            series=(
                None if series is None else replace(series, rows=[], claim=ScanClaim())
            ),
        )


@dataclass(frozen=True)
class _SeriesPlan:
    """The rows that one label series source writes, and what they replace."""

    series: str
    index_path: Path
    rows: list[LabelSeriesIndexRow]
    claim: ScanClaim


class _Absences:
    """What a scan found of each source's path, asked on first use and kept.

    :attr:`found` has the answer for each source id that was asked.
    """

    def __init__(self, ask: Callable[[ScanSource], SourceAbsence | None]) -> None:
        self._ask = ask
        self.found: dict[str, SourceAbsence | None] = {}

    def of(self, source: ScanSource) -> SourceAbsence | None:
        """The answer for *source*, asked now if it was never asked."""
        if source.id not in self.found:
            self.found[source.id] = self._ask(source)
        return self.found[source.id]

    def again(self, source: ScanSource) -> SourceAbsence | None:
        """Ask *source* once more, before what was read of it is written.

        A folder that is emptied after this question is not noticed.
        """
        self.found[source.id] = self._ask(source)
        return self.found[source.id]


@dataclass(frozen=True)
class _NotReserved:
    """Accepts a path that no folder which an export added holds.

    Attributes:
        reserved: The rule for the folder that is claimed.
        also: What else has to accept the path, or ``None`` for nothing more.
    """

    reserved: ReservedFolders
    also: PathFilter | None = None

    def accepts(self, resolved: Path) -> bool:
        """Whether *resolved* lies outside those folders and *also* accepts it."""
        if self.reserved.contains(resolved):
            return False
        return self.also is None or self.also.accepts(resolved)


def _claim_below(directory: Path, also: PathFilter | None = None) -> ScanClaim:
    """A claim over *directory*, less the folders below it that an export added."""
    reserved = ReservedFolders(directory.resolve())
    return ScanClaim.over_filtered(directory, _NotReserved(reserved, also))


def _claims_below(directories: Iterable[Path]) -> ScanClaim:
    """:func:`_claim_below` over each of *directories*, as one claim."""
    claim = ScanClaim()
    for directory in directories:
        claim = claim | _claim_below(directory)
    return claim


def _union_of_claims(plans: Iterable[_RawScanPlan]) -> ScanClaim:
    """What all of *plans* claim."""
    claim = ScanClaim()
    for plan in plans:
        claim = claim | plan.claim
    return claim


def _source_description(source: str, sequence_path_pattern: str | None) -> str:
    """How a refusal names a source and the pattern that named its sequences."""
    who = f"source {source!r}" if source else "no declared source"
    if sequence_path_pattern:
        return f"{who} with sequence_path_pattern {sequence_path_pattern!r}"
    return who


def _sampled(paths: Sequence[Path]) -> str:
    """The first ``MISSED_SAMPLE`` of *paths*, and how many more there are."""
    more = len(paths) - MISSED_SAMPLE
    listed = ", ".join(str(path) for path in paths[:MISSED_SAMPLE])
    return listed + (f" and {more} more" if more > 0 else "")


def _report_pattern_misses(
    log: FindingLog,
    missed: list[Path],
    *,
    total: int,
    name: str,
    pattern: str | None,
    where: str,
    hint: str,
    missed_problem: ScanProblem,
    unmatched_problem: ScanProblem,
    fate: str = "indexed",
    note: str = "",
) -> None:
    """Report one pattern's misses among *total* files: all of them, or some.

    *name* is the pattern's field, *where* what it was searched in and *hint* an
    addition to the message of a pattern that missed every file. *fate* is what a
    missed file is not, and *note* ends either message.
    """
    if len(missed) == total:
        log.report(
            unmatched_problem,
            f"{name} {pattern!r} matched none of the {total} {where}{hint}, "
            f"so no file is {fate}{note}",
            pattern=pattern,
        )
        return
    log.report(
        missed_problem,
        f"{name} {pattern!r} matched {total - len(missed)} of {total} {where}, "
        f"so {len(missed)} {'file is' if len(missed) == 1 else 'files are'} "
        f"not {fate}: {_sampled(missed)}{note}",
        pattern=pattern,
        count=len(missed),
        sample=missed[:MISSED_SAMPLE],
    )


def _require_checksum_workers(workers: int) -> None:
    """Refuse a worker count below one.

    Raises:
        ValueError: *workers* is below 1.
    """
    if workers < 1:
        msg = f"checksum_workers must be at least 1, got {workers}"
        raise ValueError(msg)


def _digests(
    paths: Iterable[Path], carried: Mapping[Path, str], *, workers: int
) -> dict[Path, str]:
    """The checksum of each distinct file of *paths*, by resolved path.

    A file with a carried digest keeps it. Every other file is read once, however
    many of *paths* name it. A file that is one row's source and another row's
    companion is hashed once. The files are taken in path order, through a
    thread pool of *workers* threads when *workers* is above one and inline
    otherwise. ``hashlib`` releases the GIL while it hashes a chunk. The reads
    overlap, and a read of a slow share waits instead of computing.

    The result is the same for any *workers*: each digest is a function of its
    file, and the dict is built in path order whatever order the reads end in.

    Args:
        paths: The files to checksum, in any order and with repeats.
        carried: Digests already known, by resolved path, as
            :meth:`Dataset._prior_digests` returns them.
        workers: The threads that read files. One reads in the calling thread.
    """
    distinct = sorted({path.resolve() for path in paths})
    known = {path: carried[path] for path in distinct if carried.get(path)}
    unread = [path for path in distinct if path not in known]
    if workers > 1 and len(unread) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            read = list(executor.map(md5_digest, unread))
    else:
        read = [md5_digest(path) for path in unread]
    computed = dict(zip(unread, read, strict=True))
    return {path: known.get(path) or computed[path] for path in distinct}


def _file_unmoved(path: Path, size: object, mtime: object) -> bool:
    """Whether the file at *path* still has the size and modification time recorded.

    Compared as text, the way the index spells them. A file that cannot be read has
    moved.
    """
    try:
        found = path.stat()
    except OSError:
        return False
    return str(size) == str(found.st_size) and str(mtime) == mtime_iso(found.st_mtime)


@dataclass(frozen=True, slots=True)
class _BlankDigests:
    """A raw row with a digest to fill, and the files its digests come from.

    Attributes:
        label: The row's label in the frame it comes from.
        stored: The row's stored path.
        variant: The tracks variant the row converts into.
        source: The resolved file the row names.
        size: The size the row records, as the index spells it.
        mtime: The modification time the row records.
        wants_source: Whether the row's own ``md5`` is blank.
        companions: Every companion the row records.
    """

    label: Hashable
    stored: str
    variant: str
    source: Path
    size: str
    mtime: str
    wants_source: bool
    companions: tuple[CompanionRecord, ...]

    def blank_companions(self) -> tuple[CompanionRecord, ...]:
        """The companions whose digest is blank."""
        return tuple(record for record in self.companions if not record.md5)

    def beside(self, record: CompanionRecord) -> Path:
        """The file that *record* names, beside the source."""
        return self.source.with_name(record.name)

    def unmoved_source(self) -> bool:
        """Whether the source still has the size and time its row records."""
        return _file_unmoved(self.source, self.size, self.mtime)

    def unmoved_companion(self, record: CompanionRecord) -> bool:
        """Whether a companion still has the size and time its record holds."""
        return _file_unmoved(self.beside(record), record.size_bytes, record.mtime_iso)


def _probe_outcomes(
    paths: Sequence[Path],
) -> dict[Path, ProbeMetadata | OSError | MediaProbeError]:
    """Probe each of *paths* as a plain video, the failures returned and not raised.

    A probe costs about 0.6 s of CPU for a video of 47,000 packets. ffprobe runs
    twice, and the parse of its packet rows and the content digest then run in
    Python under the interpreter lock for as long as ffprobe does. Threads therefore
    save about a tenth over one probe at a time, and processes scale to the
    processors. A probe holds one packet list and returns one row of cells, with no
    track table, so a worker costs the interpreter and the packets of one file.

    The probes run in as many worker processes as :func:`default_max_workers` allows
    (the physical cores, at most the toolkit's ceiling), and never more than there
    are files. A single file, or a single core, probes inline and starts no process.
    The result is in the order of *paths*, whatever order the workers finish in.
    Workers that end before they return leave their files to be probed inline
    after a warning. The usual cause is a calling script that starts its scan
    outside an ``if __name__ == "__main__":`` guard, and the warning names the
    guard as one cause among others, such as a worker the system stops for lack of
    memory.
    """
    outcomes: dict[Path, ProbeMetadata | OSError | MediaProbeError] = {}
    workers = min(default_max_workers(), len(paths))
    unprobed = list(paths)
    if workers > 1:
        unprobed = []
        with caller_guarded_process_pool(
            workers, multiprocessing.get_context("spawn")
        ) as pool:
            futures: dict[Path, Future[ProbeMetadata] | None] = {}
            for path in paths:
                try:
                    futures[path] = pool.submit(probe_video_metadata, path)
                except BrokenProcessPool:
                    futures[path] = None
            for path, future in futures.items():
                if future is None:
                    unprobed.append(path)
                    continue
                try:
                    outcomes[path] = future.result()
                except (OSError, MediaProbeError) as error:
                    outcomes[path] = error
                except BrokenProcessPool:
                    unprobed.append(path)
        if unprobed:
            guard = 'if __name__ == "__main__":'
            print(
                f"[WARN] the probe workers ended before they probed {len(unprobed)} "
                "media file(s), so those are probed in this process, one at a time. "
                "A worker ends early, for example, when the system stops it for "
                "lack of memory or when the calling script has no "
                f"`{guard}` guard: workers start as new processes that import "
                "the script again, and a script that scans media puts the call "
                "under that guard.",
                file=sys.stderr,
            )
    for path in unprobed:
        try:
            outcomes[path] = probe_video_metadata(path)
        except (OSError, MediaProbeError) as error:
            outcomes[path] = error
    return {path: outcomes[path] for path in paths}


def companion_rule_of(src_format: str) -> CompanionRule:
    """The rule that lists the companions of files of *src_format*.

    Tolerant like :func:`format_merges_per_sequence`: a format with no
    registered converter, which a scope of a test or an import may name, lists
    none.
    """
    ensure_track_converters_registered()
    converter_cls = TRACK_CONVERTERS.get(src_format)
    return no_companions if converter_cls is None else converter_cls().companion_files


def walk_media_source(ds: Dataset, source: MediaScanSource) -> _MediaWalk:
    """The files and imgstores that a scan of *source* takes, probing nothing.

    A listed file that is not there is left out.
    """
    base = ds.resolve_source_path(source)
    search = [base]
    if source.mode == "files":
        search = [base / entry for entry in source.files]
        search = [path for path in search if path.exists()]
    return _walk_media(ds, search, _media_extensions(source), source.recursive)


def _walk_media(
    ds: Dataset, search: Sequence[Path], exts: set[str], recursive: bool
) -> _MediaWalk:
    """Find the media files and imgstores under *search*, probing nothing.

    The discovery half of :meth:`Dataset._probe_dir_rows` and the walk of a
    media source's claim (:meth:`Dataset.source_claim`), so a scan and a removal
    agree on which files a source takes.

    A *search* item that is a file is a listed file of a file source: the
    extension filter does not apply to it, and a rule that skips it (a
    resource fork, a tracker's generated file, a file inside an imgstore, a
    media variant) is returned in ``skipped_listed``.
    """
    from .media.imgstore_io import is_imgstore

    # Skip this dataset's media variants. A recursive source rooted at the
    # media root otherwise indexes them as originals.
    is_media_variant = media_variant_filter(ds)

    # Discover imgstore directories first. A store is a directory (not a file
    # with an extension) that contains its own chunk video files -- so we
    # must (a) emit one entry per store and (b) exclude those internal chunks
    # from the plain file glob below.
    imgstore_dirs: set[Path] = set()
    store_paths: list[Path] = []
    # A listed file has no directory to walk, so the store that holds it is
    # found from its parents. Those stores are not entries of this scan.
    stores_around_listed: set[Path] = set()
    directory_is_store: dict[Path, bool] = {}
    for d in search:
        if not d.exists():
            continue
        if d.is_file():
            for parent in d.resolve().parents:
                if parent not in directory_is_store:
                    directory_is_store[parent] = is_imgstore(parent)
                if directory_is_store[parent]:
                    stores_around_listed.add(parent)
            continue
        reserved = ReservedFolders(d)
        candidates = [d, *(d.rglob("*") if recursive else d.glob("*"))]
        for cand in candidates:
            # The directory test runs first, because resolving a symlink loop
            # raises and a loop is never a directory.
            if (
                not cand.is_dir()
                or is_under_tracking_root(cand.parts)
                or is_under_definitions_root(cand.parts)
                or reserved.contains(cand)
                or is_media_variant(cand)
            ):
                continue
            if is_imgstore(cand):
                imgstore_dirs.add(cand.resolve())
                store_paths.append(cand)

    # Serial glob: collect (path, stat) probe_candidates only. Probing
    # (ffprobe and the parse of its packets, CPU bound) happens afterward in
    # worker processes (:func:`_probe_outcomes`).
    chunk_store_dirs = imgstore_dirs | stores_around_listed
    walk = _MediaWalk(imgstore_dirs=imgstore_dirs, store_paths=store_paths)
    for d in search:
        if not d.exists():
            walk.missing.append(d)
            continue
        # A file-mode source hands over its individual files rather than a
        # directory to walk. Globbing a file yields nothing, so it would
        # silently probe zero entries -- accept it as its own candidate. A
        # listed file is claimed whatever its suffix, so only the filters
        # that name a kind of file that is never source media apply to it.
        listed = d.is_file()
        it = [d] if listed else (d.rglob("*") if recursive else d.glob("*"))
        # A listed file has no name below itself, so no reserved folder holds it.
        reserved = ReservedFolders(d)
        for p in it:
            if reserved.contains(p) or not p.is_file():
                continue
            # Skip macOS resource forks (._* files)
            if p.name.startswith("._"):
                if listed:
                    walk.skipped_listed.append(p)
                continue
            # Never descend into `_tracking`. A tracker writes
            # debug frames and re-encoded clips into its working directory,
            # and this glob filters on extension alone -- so a generated
            # `.mp4` would be indexed as *source* media, giving a derived
            # file a `video_uuid` and a place in a sequence's composition.
            if is_under_tracking_root(p.parts):
                if listed:
                    walk.skipped_listed.append(p)
                else:
                    walk.tracking_skipped += 1
                continue
            # Definitions hold source and sidecars, never source media.
            if is_under_definitions_root(p.parts):
                if listed:
                    walk.skipped_listed.append(p)
                continue
            # Skip files that live inside an imgstore directory (its chunks).
            if chunk_store_dirs and any(
                sd in p.resolve().parents for sd in chunk_store_dirs
            ):
                if listed:
                    walk.skipped_listed.append(p)
                continue
            if not listed and p.suffix.lower() not in exts:
                continue
            # Skip this dataset's media variants. The extension filter above
            # has already excluded the index and claim files beside them, and
            # the count names only video files.
            if is_media_variant(p):
                if listed:
                    walk.skipped_listed.append(p)
                else:
                    walk.variants_skipped += 1
                continue
            try:
                st = p.stat()
            except OSError as e:
                walk.unreadable.append((p, e))
                continue
            walk.candidates.append((p, st))
    return walk


def _track_variant_id(
    converter: TrackConverter[TrackConvertParams],
    params: TrackConvertParams,
    correction: int,
) -> str:
    """The tracks variant one conversion recipe names, computed without I/O."""
    cls = type(converter)
    payload = convert_variant_payload(params.identity_dump(), correction)
    return tracks_run_id(converter_op(cls.src_format), cls.version, payload)


@dataclass(frozen=True, slots=True)
class TrackVariantRecord:
    """What a conversion's tracks variant records about itself, before it is written.

    A worker names the variant it converts under and hands this back on its
    :class:`TrackFileOutcome`. It writes nothing: the variant's record is an index
    write, and only the thread of the job that owns the index makes one
    (:meth:`Dataset.record_tracks_variant`).

    Attributes:
        run_id: The variant identity.
        op: The producer segment.
        version: The converter's declared version.
        params_identity: The hashed payload, persisted so the variant is explicable
            from disk.
        correction: The revision of the promoted correction that the variant
            converts, ``0`` for an upload.
    """

    run_id: str
    op: str
    version: str
    params_identity: Mapping[str, object]
    correction: int = 0


def track_variant_record(
    converter: TrackConverter[TrackConvertParams],
    params: TrackConvertParams,
    correction: int = 0,
) -> TrackVariantRecord:
    """The variant one conversion recipe names, with what it records, and no I/O.

    Params-only and scope-free, so one value names one recipe however many
    sequences it covers. *correction* names the revision when what is converted is
    a promoted correction, which makes it a variant of its own rather than more rows
    in the uncorrected one.
    """
    cls = type(converter)
    return TrackVariantRecord(
        run_id=_track_variant_id(converter, params, correction),
        op=converter_op(cls.src_format),
        version=cls.version,
        params_identity=params.identity_dump(),
        correction=correction,
    )


_RAW_ENTRY_COLUMNS: Final = ["group", "sequence", "src_format"]
"""The raw-index columns that name one entry of one format."""


def _conversion_entry_named_twice(
    src_format: str, found: EntryNamedTwice
) -> ValueError:
    """The error for an entry that two files of one format name at conversion.

    It names every file and says how to resolve it, because the format converts
    one file per entry and the conversion cannot choose between them.
    """
    files = ", ".join(str(file) for file in found.files)
    return ValueError(
        f"{src_format} files {files} all name the entry "
        f"{make_entry_key(*found.entry)!r}, and a conversion takes one file per "
        "entry. Remove the extra files from the raw index, or give each of them a "
        "sequence of its own, and convert again."
    )


def _converting_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The rows of *df* that convert: each upload and each entry's newest correction.

    A promoted correction and the upload it corrects are the same format for the
    same entry. Converted together they would write one table holding both
    readings of every frame, or one table that replaced the other, under one
    identifier. The revision (:func:`correction_revision` of the row's path)
    therefore separates them: it enters the variant identity, and each side
    converts into a variant of its own. Only the newest correction converts,
    because the series is append-only history, and converting every revision would
    mint a variant per revision forever, the older ones being already on disk under
    their own.

    ``convert_all_tracks`` takes its rows through here, once, so the per-file and
    the merging paths share the rule and its progress total counts the rows that
    convert. The group, sequence and format cells are trimmed to text here, because
    they key the grouping and name the merged table: an untrimmed cell would split
    one sequence's files into two groups.

    Returns:
        A copy of *df* less the superseded corrections, with each row's revision in
        ``_CORRECTION_COL``. The rows keep their order.
    """
    df = df.copy()
    for col in _RAW_ENTRY_COLUMNS:
        if col not in df.columns:
            df[col] = ""
        df[col] = [text_cell(value) for value in df[col]]
    df[_CORRECTION_COL] = [correction_revision(str(value)) for value in df["abs_path"]]
    newest = df.groupby(_RAW_ENTRY_COLUMNS)[_CORRECTION_COL].transform("max")
    return df[(df[_CORRECTION_COL] == 0) | (df[_CORRECTION_COL] == newest)]


class _EntryTracks:
    """Each entry's tracks clock for one label conversion, read from the index once.

    The first use reads the tracks index, selects the variant and asks for the
    division facts of its entries, so a conversion over many entries reads each of
    them once. A division's tracks are timed on its recording's clock, and its
    labels' seconds count from the division's start, so the times handed out are
    the tracks' ``time`` less the division's first frame on the recording's time
    axis: its row's ``time_offset``, or, when the row records none, the time of the
    track row on that first frame. The offset is 0 for any other entry.

    :attr:`variant` is the one tracks variant the labels are placed on:
    *tracks_run_id* when given, else the variant the entries the labels name
    resolve to, and ``None`` when the dataset has no tracks. An index that holds
    one variant names it without asking which entries the labels name, and one
    that holds several asks *entries*, which is read only then. An entry with no
    tracks in the variant has no clock: :meth:`has_tracks` says so, and the
    conversion reports it as lost instead of placing it at the converter's own
    rate beside entries on the tracks' frames. So is an entry whose only tracks
    name no camera, which an unpinned read leaves out (:meth:`unknown_camera`),
    whatever :attr:`variant` is.

    Args:
        dataset: The dataset whose tracks index is read.
        tracks_run_id: The variant to place the labels on, or ``None``.
        entries: The entries the labels name, read when the variant is chosen
            among several.

    Raises:
        TracksPlacementRefused: From :attr:`variant`, when the entries the labels
            name resolve to different variants or to none of several. From a call,
            when the entry's row is of storage ``source``, which has no stored
            table to read.
    """

    def __init__(
        self,
        dataset: Dataset,
        tracks_run_id: str | None,
        entries: Callable[[], Collection[Entry]] | None = None,
    ) -> None:
        self._dataset = dataset
        self._tracks_run_id = tracks_run_id
        self._entries = entries
        self._paths: dict[Entry, str] | None = None
        self._converted_on_read: dict[Entry, pd.Series] = {}
        self._variant: str | None = tracks_run_id
        self._facts: dict[Entry, OrderFacts] = {}
        self._left_out: dict[Entry, tuple[str, ...]] = {}

    @property
    def variant(self) -> str | None:
        """The tracks variant the labels are placed on, ``None`` without tracks."""
        if self._tracks_run_id is not None:
            return self._tracks_run_id
        self._read()
        return self._variant

    def has_tracks(self, group: str, sequence: str) -> bool:
        """Whether the entry has a table in the variant."""
        return (group, sequence) in self._read()

    def unknown_camera(self, group: str, sequence: str) -> tuple[str, ...]:
        """The variants of the entry's tracks when none of them is read.

        Empty for an entry that keeps a row, and under a named variant.
        """
        _ = self._read()
        return self._left_out.get((group, sequence), ())

    def _read(self) -> dict[Entry, str]:
        if self._paths is not None:
            return self._paths
        index = tracks_rows(self._dataset)
        if self._tracks_run_id is None:
            index, self._left_out = unpinned_read(self._dataset, index)
            if self._left_out:
                warnings.warn(
                    unknown_camera_message(self._left_out),
                    UnknownCameraWarning,
                    stacklevel=2,
                )
        candidates = variant_candidate_rows(index, self._tracks_run_id)
        rows = candidates
        if self._tracks_run_id is None:
            held = sorted({str(name) for name in candidates["run_id"]})
            if len(held) > 1:
                rows = self._rows_of_named_entries(candidates, held)
            self._variant = str(rows["run_id"].iloc[0]) if len(rows) else None
        self._paths = {
            (str(group), str(sequence)): str(path)
            for group, sequence, path in zip(
                rows["group"], rows["sequence"], rows["abs_path"], strict=True
            )
        }
        self._converted_on_read = {
            (str(row["group"]), str(row["sequence"])): row
            for _, row in rows.iterrows()
            if is_source_row(row)
        }
        self._facts = self._dataset.division_facts(self._paths)
        return self._paths

    def _rows_of_named_entries(
        self, candidates: pd.DataFrame, held: list[str]
    ) -> pd.DataFrame:
        """One row of each entry the labels name, all in one variant."""
        named = set(self._entries()) if self._entries is not None else set()
        mine = candidates[
            [
                (str(group), str(sequence)) in named
                for group, sequence in zip(
                    candidates["group"], candidates["sequence"], strict=True
                )
            ]
        ]
        try:
            chosen = select_variant_rows(mine, None)
        except AmbiguousTracksVariant as exc:
            raise TracksPlacementRefused(str(exc)) from exc
        used = sorted({str(name) for name in chosen["run_id"]})
        if len(used) > 1:
            msg = (
                "labels are placed on one tracks variant, and the entries they "
                f"name resolve to {len(used)}: {', '.join(used)}. Pass "
                "tracks_run_id to name the one to place them on."
            )
            raise TracksPlacementRefused(msg)
        if not used:
            # Entries whose tracks are all of unknown camera are lost one by one.
            if named and named <= self._left_out.keys():
                return chosen
            unread = {
                entry: variants
                for entry, variants in self._left_out.items()
                if entry in named
            }
            msg = (
                "none of the entries the labels name has tracks"
                f"{' that are read' if unread else ''}, and the dataset "
                f"holds {len(held)} tracks variants ({', '.join(held)}). Convert "
                "their tracks, or pass tracks_run_id to name the variant."
            )
            if unread:
                msg = f"{msg} {unknown_camera_message(unread)}"
            raise TracksPlacementRefused(msg)
        return chosen

    def __call__(
        self, group: str, sequence: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        path = self._read().get((group, sequence))
        if path is None:
            return None
        refused = self._converted_on_read.get((group, sequence))
        if refused is not None:
            msg = source_refusal(
                [source_row(self._dataset, refused)],
                "placing labels on the tracks' clock",
            )
            raise TracksPlacementRefused(msg)
        from .pipeline.writers import read_parquet_table_columns

        table = read_parquet_table_columns(
            self._dataset.resolve_path(path), ["frame", "time"]
        )
        frames = table["frame"].to_numpy(dtype=np.float64)
        times = table["time"].to_numpy(dtype=np.float64)
        return frames, times - self._offset((group, sequence), frames, times)

    def _offset(self, entry: Entry, frames: np.ndarray, times: np.ndarray) -> float:
        fact = self._facts.get(entry)
        if fact is None:
            return 0.0
        if fact.time_offset is not None:
            return float(fact.time_offset)
        if fact.first_frame is not None:
            at_start = times[frames == fact.first_frame]
            if at_start.size:
                return float(at_start[0])
        return 0.0


def _missing_tracks_error(entry: LabelEntry, variant: str) -> TracksPlacementRefused:
    """The error of an entry that has no tracks in *variant*."""
    msg = (
        f"the entry {entry_token(entry.group, entry.sequence)!r} has no tracks in "
        f"the variant {variant!r}, so its labels are not converted. Convert its "
        "tracks and convert the labels again."
    )
    return TracksPlacementRefused(msg)


def _lost_tracks_error(
    entry: LabelEntry, tracks: _EntryTracks
) -> TracksPlacementRefused | None:
    """Why the labels of *entry* cannot be placed, ``None`` when they can.

    An entry whose tracks are all of unknown camera is lost. So is an entry
    without tracks in the variant. A dataset without tracks places none.
    """
    if tracks.has_tracks(entry.group, entry.sequence):
        return None
    unread = tracks.unknown_camera(entry.group, entry.sequence)
    if unread:
        message = unknown_camera_message({(entry.group, entry.sequence): unread})
        return TracksPlacementRefused(message)
    if tracks.variant is None:
        return None
    return _missing_tracks_error(entry, tracks.variant)


def _report_missing_tracks(
    entry: LabelEntry,
    error: TracksPlacementRefused,
    on_failure: Callable[[str, BaseException], None] | None,
) -> None:
    """Hand *on_failure* the loss of an entry that has no tracks, as *error*."""
    if on_failure is None:
        return
    try:
        raise error
    except TracksPlacementRefused as raised:
        on_failure(make_entry_key(entry.group, entry.sequence), raised)


def _label_identity_params(
    converter: LabelConverter[LabelConvertParams],
    params: LabelConvertParams,
    tracks_variant: str | None,
) -> dict[str, object]:
    """The hashed params of a label conversion.

    A :class:`ClockedLabelConverter` places its labels on the frames of a tracks
    variant, so *tracks_variant* is part of what it produces
    (:func:`clocked_label_identity_params`). Any other converter's labels are
    the params alone, and *tracks_variant* is ignored.
    """
    if isinstance(converter, ClockedLabelConverter):
        return clocked_label_identity_params(params.identity_dump(), tracks_variant)
    return dict(params.identity_dump())


def _label_variant_id(
    converter: LabelConverter[LabelConvertParams],
    params: LabelConvertParams,
    label_kind: str,
    tracks_variant: str | None,
) -> str:
    """The labels variant one label conversion recipe names."""
    cls = type(converter)
    payload = label_convert_variant_payload(
        label_kind, _label_identity_params(converter, params, tracks_variant)
    )
    return labels_run_id(label_converter_op(cls.src_format), cls.version, payload)


def _refuse_shared_entry_key(
    sources: dict[str, Path],
    key: str,
    entry: str,
    source: Path,
    *,
    within_file: bool,
) -> None:
    """Record *source* as the file of entry *key*, refusing a key seen before.

    Args:
        sources: The file of each entry key converted so far, updated in place.
        key: The converted entry's key.
        entry: The entry's token, which the refusal names.
        source: The raw file the entry was converted from.
        within_file: Whether a second entry of one file is refused as well as one
            of another file.

    Raises:
        ValueError: *key* was already converted, from another file or, with
            *within_file*, from the same one. The refusal names both files.
    """
    first = sources.get(key)
    if first is None:
        sources[key] = source
        return
    if first == source and not within_file:
        return
    msg = (
        f"two converted entries are the entry {entry!r}, from {first} and from "
        f"{source}. Select one of the files, or give each entry its own group "
        "or sequence."
    )
    raise ValueError(msg)


def _shared_lock_when(
    held: bool, base_dir: Path, *, purpose: str
) -> AbstractContextManager[object]:
    """The shared dataset lock when *held*, and no lock otherwise.

    For a writer that is a dry run unless it applies: only an applied run
    writes what ``reconcile(apply=True)`` relocates, so only it is excluded.
    """
    return shared_dataset_lock(base_dir, purpose=purpose) if held else nullcontext()


def _under_shared_dataset_lock[**P, R](
    purpose: str,
) -> Callable[
    [Callable[Concatenate[Dataset, P], R]], Callable[Concatenate[Dataset, P], R]
]:
    """Run a public writer of variant directories under the shared dataset lock.

    A conversion outside a job writes variant directories and index rows that
    ``reconcile(apply=True)`` relocates. It holds the lock shared for the whole
    call, so a pass in progress refuses it before it writes and a pass started
    beside it refuses to start.
    """

    def decorate(
        method: Callable[Concatenate[Dataset, P], R],
    ) -> Callable[Concatenate[Dataset, P], R]:
        @functools.wraps(method)
        def locked(self: Dataset, *args: P.args, **kwargs: P.kwargs) -> R:
            with shared_dataset_lock(self.base_dir, purpose=purpose):
                return method(self, *args, **kwargs)

        return locked

    return decorate


def _foreign_clocks_index(index: DatasetIndex, cells: pd.DataFrame) -> bool:
    """Whether *cells*, read from the clocks root, are of an index mosaic did not write."""
    return index.root_key == CLOCKS_ROOT and bool(missing_clock_columns(cells))


def _rewrite_index_cells(
    idx_path: Path,
    build: Callable[[pd.DataFrame], IndexBuild[int]],
    *,
    dry_run: bool,
) -> int:
    """Run *build* over the index at *idx_path* and write what it changes.

    *build* returns the number of cells it changed as its value. A pass that
    changes nothing, and a dry run, take no lock, so they leave no sidecar beside
    an index they do not write. An absent index changes nothing.
    """
    if not index_present(idx_path):
        return 0
    changed = write_index_file(idx_path, build, dry_run=True)
    if changed == 0 or dry_run:
        return changed
    return write_index_file(idx_path, build)


def _dataset_base_dir(ds) -> Path:
    """
    Resolve the directory that holds dataset-level config (sibling to dataset manifest).

    The directory is absolute and resolved, so a manifest named relative to the
    working directory still anchors the root-relative form of an index path.
    """
    base = getattr(ds, "manifest_path", None)
    if base is not None:
        base = Path(base).resolve()
        base = base.parent if base.is_file() else base
    else:
        base = Path(ds.get_root("features")).parent.resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def _link_directory(base: Path, link_path: str) -> Path:
    """The directory a relative link names, taken lexically from *base*.

    A link names its dataset's directory or its manifest file, as
    :func:`~mosaic.core.manifest.resolve_manifest_path` reads it: a path that is
    not a directory names the manifest, and the directory is its parent. The
    path is normalized and not resolved, so a symlink on it stays visible.
    """
    target = Path(os.path.normpath(base / link_path))
    return target if target.is_dir() else target.parent


def _refuse_adopting_into(index_path: Path, base: pd.DataFrame | None = None) -> None:
    """Refuse to adopt raw rows into *index_path* when it already has a row.

    *base* is the rows a write of the index is handed. Without it the file is
    read.
    """
    has_rows = bool(_read_media_index(index_path)) if base is None else len(base) > 0
    if has_rows:
        msg = (
            f"{index_path} already has rows; raw rows are adopted only into a "
            "dataset that has none"
        )
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class _KeptRows:
    """The rows an index keeps after a drop, and the rows it removed."""

    rows: list[dict[str, object]]
    removed: list[dict[str, str]]


@dataclass(frozen=True, slots=True)
class DroppedImport:
    """The rows :meth:`Dataset.drop_raw_tracks` removed.

    Attributes:
        raw: The rows of ``tracks_raw/index.csv`` whose files lay under the
            directories.
        tracks: The rows of ``tracks/index.csv``, in every variant, whose source
            file lay under them.
    """

    raw: tuple[Mapping[str, str], ...]
    tracks: tuple[Mapping[str, str], ...]


def _adoption(
    index_path: Path, frame: pd.DataFrame
) -> Callable[[pd.DataFrame], IndexBuild[None]]:
    """A ``build`` that writes *frame* into *index_path*'s index if it has no row."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        _refuse_adopting_into(index_path, base)
        return IndexBuild(frame, None)

    return build


@dataclass(frozen=True, slots=True)
class _AdoptedCells:
    """How a dataset stores the cells of the files it adopts through a link.

    Attributes:
        dataset: The dataset that adopts.
        base: The directory that *dataset*'s relative cells are read from.
        target: The directory a relative link leads to, or ``None`` for an
            absolute link.
        tree: The directory that a cell may be stored relative to the dataset
            from, or ``None`` for an absolute link.
    """

    dataset: Dataset
    base: Path
    target: Path | None
    tree: Path | None

    @classmethod
    def under(cls, dataset: Dataset, link: DatasetLink) -> _AdoptedCells:
        """The form of *dataset*'s cells that name files in the dataset of *link*."""
        base = _dataset_base_dir(dataset)
        if user_path(link.path).is_absolute():
            return cls(dataset, base, None, None)
        target = _link_directory(base, link.path)
        return cls(dataset, base, target, link_tree(base, target))

    def stored(
        self, cell: str, resolved: Path, anchor: Path, lexical_anchor: Path | None
    ) -> str:
        """The cell that names *resolved*, a file that *cell* names from the source.

        Under a relative link, a file inside the link's tree that neither the
        link nor the file reaches through a symlink is stored relative to
        *anchor*. Every other file is stored absolute through
        :meth:`Dataset.recorded_form`.

        Args:
            cell: The source's cell.
            resolved: The file the source's cell names.
            anchor: The directory the dataset's cell is relative to.
            lexical_anchor: The directory that the source's cell is relative to,
                reached through the link without resolving it, or ``None`` when
                the source's directory does not lie inside it.
        """
        if self.target is not None and lexical_anchor is not None:
            lexical = Path(os.path.normpath(lexical_anchor / user_path(cell)))
            relative = tree_relative_cell(
                lexical, resolved, anchor, self.tree, self.target
            )
            if relative is not None:
                return relative
        return self.dataset.recorded_form(resolved)

    def raw_cell(self, source: Dataset, cell: str) -> str:
        """The cell that names the raw file *cell* names in *source*."""
        return self.stored(cell, source.resolve_path(cell), self.base, self.target)


def _unresolved_root_message(
    key: str, roots: Mapping[str, str], manifest_path: Path
) -> str:
    """Why ``get_root`` could not resolve *key*, and the verb that repairs it.

    Three faults used to share one sentence, and the sentence described the
    rarest: it called the root "not set in manifest" and then listed that same
    root among the "available" ones. A ``Dataset`` is built around a manifest
    *path* and starts from :func:`~mosaic.core.manifest.empty_root_template` --
    every declared key present, every value empty -- so the reader was sent to a
    manifest file that was correct, when what was missing was the load.

    So the state picks the sentence, and the key that failed never appears
    inside a list the reader will scan as "roots that work":

    - Nothing anywhere holds a value: the ``Dataset`` nobody loaded. Lists
      nothing, and names both ways a dataset comes to have roots.
    - Declared with an empty value: the manifest's own spelling of unset. Lists
      the roots that do hold a value.
    - Not declared: a misspelling, or a root this manifest predates. Lists the
      declared keys, which is where a near miss shows.

    The text carries no ``"`` and no newline. ``KeyError`` reprs its argument, so
    either one would be escaped back at the reader instead of read.
    """
    if not any(roots.values()):
        return (
            f"dataset root {key!r} cannot be resolved: this dataset declares "
            "no roots at all. Constructing a Dataset only points at a manifest "
            f"-- read {manifest_path} with open_dataset() or load() to pick up "
            "the roots it declares, or pass roots= to the constructor when the "
            "dataset is not on disk yet."
        )
    if key in roots:
        with_values = ", ".join(sorted(name for name, value in roots.items() if value))
        return (
            f"dataset root {key!r} is declared with an empty value, which reads "
            f"as unset. Roots that hold a value: {with_values}. Give it a path "
            "with set_root(), or test has_root() first where an unset root is a "
            "state the caller expects."
        )
    declared = ", ".join(sorted(roots))
    return (
        f"dataset root {key!r} is not declared by this manifest. Declared "
        f"roots: {declared}. Check the spelling against that list, or declare "
        "the root with set_root()."
    )


############# DATASET

_RAW_ROOT_FOR_KIND: Final[Mapping[str, str]] = {
    "media": "media_raw",
    "tracks": "tracks_raw",
    "labels": "labels_raw",
}
"""Which root a declared source of each kind feeds."""


# The manifest format -- the root table, its backfills, the
# inside-the-dataset rule and the legacy-layout query -- lives in
# ``core.manifest``, which knows nothing about ``Dataset``. They are
# re-exported here because every caller already imports them from this
# module, and because what a root *is* stays a property of the dataset that
# declares it.


def _tag_type_of(value: TypedAttributeValue) -> TypedAttributeType:
    """The tag type a value alone names, for a tag defined by its first value."""
    if value is None:
        return "label"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "text"
    msg = (
        f"a tag defined by its value takes a string, number, boolean or null, "
        f"not {value!r}; define it with mosaic tags define"
    )
    raise ValueError(msg)


def new_dataset_manifest(
    name: str,
    base_dir: str | Path,
    roots: Mapping[str, str | Path] = default_roots,
    version: str = "0.1.0",
    outfile: str | Path | None = None,
    *,
    notes: str = "",
    tags: Sequence[DatasetTag] = (),
    sources: ScanSources | None = None,
) -> Path:
    """Create a dataset manifest and the root directories it declares.

    Every root is normalized to a path relative to *base_dir*, which is the
    portable form, and created. A root resolving outside the dataset raises:
    that root's own ``index.csv`` would land outside too, and then the dataset
    stops being the thing you can copy, archive or sync. Storage elsewhere is
    reached by declaring a :class:`~mosaic.core.manifest.ScanSources` entry for
    it, whose files are indexed by absolute ``abs_path`` into an index that stays
    inside.

    Args:
        name: What the dataset is called.
        base_dir: The dataset directory. Created if absent.
        roots: Root declarations. Defaults to every root mosaic knows.
        version: The dataset's own version string.
        outfile: Where to write. Defaults to ``<base_dir>/dataset.yaml``; the
            suffix chooses YAML or JSON.
        notes: Free text for the dataset.
        tags: Typed attributes describing the dataset.
        sources: Declared scan recipes. Unlike roots, these may point anywhere.

    Returns:
        The path written.

    Raises:
        ValueError: If a root resolves outside *base_dir*.
    """
    base_dir = user_path(base_dir).resolve()
    normalized: dict[str, str] = {}
    for key, declared in roots.items():
        # The validator's return value is what gets joined, not `declared`: it is
        # the expanded spelling, and rebuilding from the raw one would put back
        # the `~` the validator just judged.
        checked = validate_root_inside(base_dir, declared, key)
        full = (base_dir / checked).resolve()
        full.mkdir(parents=True, exist_ok=True)
        normalized[key] = str(full.relative_to(base_dir))

    manifest = new_manifest(
        name,
        version=version,
        roots=normalized,
        notes=notes,
        tags=tags,
        sources=sources,
    )
    target = user_path(outfile) if outfile is not None else base_dir / "dataset.yaml"
    write_manifest(target, manifest)
    return target


def open_dataset(path: str | Path, *, ensure_roots: bool = True) -> Dataset:
    """Open the dataset at *path* -- ``Dataset(path).load()`` as one call.

    The constructor deliberately reads nothing: it takes a manifest *path*, so a
    caller can point at a dataset that does not exist yet and create it. That
    makes ``Dataset(path)`` alone a working expression yielding an object whose
    roots are all empty, and every accessor on it then fails against a manifest
    file that is perfectly correct. This is the front door for the far more
    common intent, and the counterpart to :func:`new_dataset_manifest`: that one
    creates a dataset, this one opens one.

    Args:
        path: The manifest file, or the directory holding it.
        ensure_roots: Create the declared root directories. Pass ``False`` on a
            read-only mount, or wherever opening a dataset must not write to it.

    Returns:
        The loaded dataset.

    Raises:
        FileNotFoundError: If no manifest is at *path*.
        ManifestVersionError: If the manifest is newer than this mosaic.
    """
    return Dataset(manifest_path=path).load(ensure_roots=ensure_roots)


def reopen_dataset(ds: Dataset) -> Dataset:
    """*ds* as its manifest on disk now says it is, for an export.

    An export plans from what is on disk, not from what *ds* holds. The pairs of
    :meth:`Dataset.remap_roots` are kept, and no directory is created.

    Returns:
        A new dataset, and *ds* is unchanged.
    """
    fresh = open_dataset(ds.manifest_path, ensure_roots=False)
    fresh.remap_roots({str(source): str(target) for source, target in ds._path_map})
    return fresh


# --------------------------
# Dataset manifest + manager
# --------------------------


def _check_camera_name(camera: str) -> None:
    """Raise ``ValueError`` unless *camera* can name a stored file."""
    if camera != camera.strip():
        message = f"camera may not be padded: {camera!r}"
        raise ValueError(message)
    _ = validate_entry_name(camera, "camera")


def _entry_mask(df: "pd.DataFrame", entries: Iterable[Entry]) -> "pd.Series":
    """Mask selecting the media-index rows whose entry is one of *entries*.

    Compares on the ``(group, sequence)`` pair alone, which keeps every camera
    and every clip of one entry. :meth:`Dataset.resolve_media_scope` narrows
    the index with it before grouping the surviving rows onto the camera axis.
    """
    wanted = {(str(group), str(sequence)) for group, sequence in entries}
    pairs = pd.MultiIndex.from_arrays([df["group"], df["sequence"]])
    return pd.Series(pairs.isin(wanted), index=df.index)


def _media_cell(row: "pd.Series", key: str) -> str:
    """Read a media-index cell of a ``Series`` row as a trimmed string.

    The ``Series``-shaped adapter over :func:`read_link_cell`, which owns the
    rule that empty, ``"nan"`` and a float NaN all mean absent. Kept as one
    delegation rather than a second implementation: two copies of that rule are
    free to drift, and a cell read as absent by one and real by the other is
    exactly how a link resolves to the wrong file.
    """
    return read_link_cell(row_mapping(row), key)


def _facts_or_stale_probe_error(
    drow: "pd.Series", group: str, sequence: str
) -> MediaFacts:
    """Reconstruct a derivative row's :class:`MediaFacts`, or raise on stale facts.

    A ``media_facts`` cell that no longer reconstructs raises ``TypeError`` from
    :func:`row_to_facts`; convert it to the
    :class:`~mosaic_media.MediaProbeError` callers catch, naming the entry and
    the remedy. The ``try`` wraps only the reconstruction call, so an unrelated
    ``TypeError`` is never masked.

    The cause is stated as a stored measurement rather than as the identity
    fields specifically. Reconstruction fails the same way whichever key is
    missing -- a measurement added upstream is as much a reason as an identity
    value -- so naming one of them would send an operator looking for the wrong
    thing on every other cause.
    """
    try:
        return row_to_facts(row_mapping(drow))
    except TypeError as exc:
        message = (
            f"entry {group}/{sequence} has a derivative row whose stored facts "
            "no longer reconstruct; re-probe the media index"
        )
        raise MediaProbeError(message) from exc


@dataclass(frozen=True)
class ProbedEntry:
    """One probed media file or imgstore, before identity is assigned.

    Produced by :meth:`Dataset._probe_dir_rows` and consumed by both
    :meth:`Dataset.index_media` (scan-and-derive) and
    :meth:`Dataset.write_media_index` (assignment-driven). ``camera_serial``
    and ``sync_uuid`` are store *facts* read from imgstore metadata (empty for a
    plain video). The caller derives the sequence identity and the camera axis
    from them, and the probe assigns no identity.

    ``origin`` says where ``probe`` came from. The media drift check reads it to
    tell a file whose bytes moved from a caller injecting a measurement of a
    different file. The field is last and has a default, which leaves the
    keyword arguments of the imgstore site unaffected.
    """

    path: Path
    stat: RowStat
    probe: ProbeMetadata
    media_type: str
    camera_serial: str = ""
    sync_uuid: str = ""
    origin: MeasurementOrigin = "probed"


class AmbiguousMediaMatchError(MediaProbeError):
    """A sequence with no index row of its own matched several entries.

    Raised by the last matching tier in :meth:`Dataset._match_media_rows` when the
    rows it matches belong to more than one ``(group, sequence)`` -- two groups
    holding a sequence of the same name, asked for without a group. Returning
    either would bind the request to one group's media on no evidence, and
    returning both would concatenate unrelated recordings into one timeline.

    A subclass of :class:`~mosaic_media.MediaProbeError` so a caller resolving
    many entries -- a migration reporting faults per entry rather than aborting --
    can vent it per entry and keep going, alongside the transcode and measurement
    faults that resolution already raises as that type.
    """


@dataclass(frozen=True)
class UnplacedSequence:
    """Why a sequence of a divided recording has no first frame on its frame axis."""

    reason: str


@dataclass(frozen=True)
class ResolvedMedia:
    """Resolved media file paths for one (group, sequence), plus stored facts.

    ``paths`` are ordered by ``video_order`` (one element for a single-file
    sequence). ``facts`` is a parallel list of
    :class:`~mosaic_media.MediaFacts`, one per path, that readers inject instead
    of re-probing. ``windows`` is parallel to them too: the chunks of a store
    that a division row reads, and ``None`` for a file read whole. A reader
    opens each path on its window, and :attr:`row_keys` finds each path's row.

    ``placement`` is ``None`` for an undivided recording, and why the
    sequence cannot be placed when such a recording holds a division row of a
    store. For a sequence of a continuous group, whose tracks count ``frame``
    across the group, it is the sequence's first frame on the recording's
    frame axis, or why the sequence cannot be placed there. The media contains
    the frames of this sequence alone. A reader subtracts :attr:`first_frame` from a tracks frame
    (:meth:`sequence_frame`). A consumer that reads the media without a tracks
    frame does not ask for it, and resolves a sequence that cannot be placed.
    """

    paths: list[Path]
    facts: list[MediaFacts]
    windows: list[StoreWindow | None]
    placement: int | UnplacedSequence | None = None
    time_offset: float | None = None
    """The sequence's first frame on its recording's time axis, in seconds.

    A division continues the division before it at that division's rate, and
    takes it from the store clock after a gap or a store boundary
    (:meth:`Dataset.division_facts`). ``None`` for every other sequence, whose
    first frame over its rate is the offset.
    """

    def __post_init__(self) -> None:
        """Refuse windows that are not parallel to the paths."""
        if len(self.windows) != len(self.paths):
            message = (
                f"{len(self.windows)} windows for {len(self.paths)} media paths; "
                "they are parallel"
            )
            raise ValueError(message)

    @property
    def row_keys(self) -> list[MediaRowKey]:
        """The media index key of each path's row, parallel to :attr:`paths`.

        :meth:`Dataset.media_rows_of` takes them.
        """
        return [
            MediaRowKey.of(str(path), window)
            for path, window in zip(self.paths, self.windows, strict=True)
        ]

    @property
    def first_frame(self) -> int:
        """The sequence's first frame on its recording's frame axis, 0 when undivided.

        Raises:
            MediaProbeError: If the sequence cannot be placed on the axis.
        """
        if isinstance(self.placement, UnplacedSequence):
            raise MediaProbeError(self.placement.reason)
        return 0 if self.placement is None else self.placement

    @property
    def frame_count(self) -> int | None:
        """The frames of every clip, summed, or ``None`` when a clip's count is unknown.

        The length of one camera's media, which a caller may check a frame index
        against: ``extract-frames`` refuses a listed or excluded index at or past
        it, camera by camera. ``None`` means the length is unmeasured, and the
        extraction refuses such indices until ``mosaic reprobe-media --apply``
        has counted the clips.
        """
        return summed_frame_count(clip.frame_count for clip in self.facts)

    def sequence_frame(self, frame: int) -> int:
        """Return the media frame that recording frame *frame* is.

        A frame past the end of an undivided recording's media is returned
        unchanged, and a reader stops at the end of the file. In a divided
        recording that frame belongs to a later sequence.

        Raises:
            FrameOutsideSequenceError: If the sequence's media does not contain
                *frame*.
            MediaProbeError: If the sequence cannot be placed on its
                recording's frame axis.
        """
        return sequence_frame(
            frame,
            first_frame=self.first_frame,
            frame_count=None if self.placement is None else self.frame_count,
        )


@dataclass(frozen=True)
class ResolvedScopeEntry:
    """One resolved ``(group, sequence, camera)`` entry from a scoped enumeration.

    ``camera`` is the within-sequence camera axis (``""`` for single-camera
    media); a multi-camera recording yields one entry per camera, each with its
    own ``resolved`` media, so a consumer never concatenates two cameras into
    one timeline. A dataclass (not a tuple) so later phases can add per-entry
    fields (calibration, session clock) without re-breaking every consumer.
    """

    group: str
    sequence: str
    camera: str
    resolved: ResolvedMedia


@dataclass(frozen=True)
class ScopeCamera:
    """One camera of a media scope, before its media is routed.

    Attributes:
        group: The entry's group.
        sequence: The sequence that a media scope reports, the first file's stem
            for a nameless entry.
        camera: The camera, ``""`` for single-camera media.
        entry: The ``(group, sequence)`` pair as indexed, which a run's scope
            names.
    """

    group: str
    sequence: str
    camera: str
    entry: Entry


@dataclass(frozen=True)
class MediaScope:
    """The cameras of a media scope, each routed on request.

    A reader of one camera of an entry chooses it from :attr:`cameras` and routes
    that one, so another camera whose media cannot be routed does not fail it.

    Attributes:
        cameras: The cameras, in ``(group, sequence, camera)`` order.
        route: Return one of :attr:`cameras` with its media. It raises the
            ``MediaProbeError`` that :meth:`Dataset.resolve_media_scope` records
            for the camera's entry.
    """

    cameras: tuple[ScopeCamera, ...]
    route: Callable[[ScopeCamera], ResolvedScopeEntry]


@dataclass(frozen=True)
class _ScopedMediaRows:
    """One scoped ``(group, sequence, camera)`` of the originals index, unrouted.

    ``group`` and ``sequence`` are the entry's cells as indexed.
    ``sequence_label`` is the sequence a media scope reports, which differs from
    ``sequence`` only for a nameless entry. ``rows`` are this camera's index
    rows, ``video_order``-sorted.
    """

    group: str
    sequence: str
    sequence_label: str
    camera: str
    rows: pd.DataFrame

    @property
    def entry(self) -> Entry:
        """The ``(group, sequence)`` pair as indexed."""
        return (self.group, self.sequence)


def _from_formats(producer: str, formats: Collection[str]) -> bool:
    """Whether a table of *producer* is one a conversion from *formats* answers for.

    An unlabelled table names no producer and no format, so it counts for any.
    """
    return not producer or converted_format(producer) in formats


def _file_is_gone(path: Path) -> bool:
    """True only where the system says that there is nothing at *path*."""
    try:
        _ = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def _one_value(values: Collection[str] | None) -> str:
    """Return the one value of *values*, ``""`` for none or several."""
    if values is None or len(values) != 1:
        return ""
    return next(iter(values))


def _row_window(row: pd.Series) -> StoreWindow | None:
    """Return the chunks of a store that a media index row reads, ``None`` when whole.

    Raises:
        MediaProbeError: If the row's chunk cells do not read.
    """
    try:
        return media_row_key(row_mapping(row)).window
    except ValueError as exc:
        raise MediaProbeError(str(exc)) from exc


def _recording_divided(
    group: str, group_rows: pd.DataFrame
) -> dict[str, OrderFacts] | UnplacedSequence:
    """Return what the division rows of the recording *group* record, by sequence.

    *group_rows* are every originals row of the recording, each read once. A
    recording whose rows are all division rows is divided, and one with no
    division row is not.

    A division's ``time_offset`` continues the division before it when its
    frames do (:func:`~mosaic.core.recording.adjacent`): that division's offset
    plus its frames at its row's rate, so time steps across the boundary as it
    does inside a division. Without a gap since the recording's first division,
    and at one rate, it is ``first_frame / fps``. After a gap, a store boundary
    or a division missing from the index, the offset is taken from the store
    clock: the division's start less the start of the recording's first
    division, plus that division's first frame at its rate.

    Returns:
        The facts of each division, nothing for an undivided recording, or why
        no sequence of the recording can be placed: it mixes division rows with
        other rows.

    Raises:
        MediaProbeError: If a row's division cells do not read.
    """
    try:
        read = [
            (row_division(row_mapping(row)), _row_rate(row))
            for _, row in group_rows.iterrows()
        ]
    except ValueError as exc:
        raise MediaProbeError(str(exc)) from exc
    divisions = [(division, rate) for division, rate in read if division is not None]
    if not divisions:
        return {}
    if len(divisions) < len(read):
        reason = (
            f"the recording {group!r} holds {len(divisions)} division rows "
            f"of a store and {len(read) - len(divisions)} other rows. A recording "
            "is the divisions of its stores or the sequences of its files, and "
            "not both."
        )
        return UnplacedSequence(reason)
    ordered = sorted(divisions, key=lambda found: found[0].first_frame)
    origin, origin_rate = ordered[0]
    lead: float | None = 0.0
    if origin.first_frame:
        lead = origin.first_frame / origin_rate if origin_rate > 0 else None
    facts: dict[str, OrderFacts] = {}
    previous: tuple[OrderFacts, float] | None = None
    for division, rate in ordered:
        placed = OrderFacts(
            first_frame=division.first_frame,
            start_utc=division.start_utc,
            frame_count=division.frame_count,
            follows_gap=division.follows_gap,
        )
        offset = _continued_offset(previous, placed)
        if offset is None and lead is not None:
            offset = (division.start_utc - origin.start_utc).total_seconds() + lead
        placed = dataclasses.replace(placed, time_offset=offset)
        facts[division.sequence] = placed
        previous = (placed, rate)
    return facts


def _continued_offset(
    previous: tuple[OrderFacts, float] | None, division: OrderFacts
) -> float | None:
    """Return *division*'s time offset continuing *previous* at its rate.

    *previous* is the division before it on the frame axis, with its row's
    rate. ``None`` when *division* does not continue its frames, or the
    previous offset or rate is unknown.
    """
    if previous is None:
        return None
    before, rate = previous
    if (
        before.time_offset is None
        or before.frame_count is None
        or rate <= 0
        or not adjacent(before, division)
    ):
        return None
    return before.time_offset + before.frame_count / rate


def _row_rate(row: pd.Series) -> float:
    """The ``fps`` cell of a media index row, ``0.0`` when it does not read."""
    try:
        rate = float(row.get("fps", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return rate if np.isfinite(rate) else 0.0


def _undeclared_division(group: str, matched: pd.DataFrame) -> UnplacedSequence | None:
    """Return why a division of an undeclared recording has no frame axis.

    *matched* are the sequence's own rows in the recording *group*, which the
    manifest does not declare continuous. Such a recording has no frame axis, so
    a division row among them is not placed at frame 0.

    Returns:
        Why the sequence cannot be placed, or ``None`` when no row is a division
        row.

    Raises:
        MediaProbeError: If a row's division cells do not read.
    """
    try:
        divisions = [row_division(row_mapping(row)) for _, row in matched.iterrows()]
    except ValueError as exc:
        raise MediaProbeError(str(exc)) from exc
    if all(division is None for division in divisions):
        return None
    reason = (
        f"the recording {group!r} holds division rows of a store but is not "
        "declared continuous, so its sequences have no frame axis. "
        "Dataset.set_continuous_groups declares it."
    )
    return UnplacedSequence(reason)


def _division_placement(
    group: str,
    divided: Mapping[str, OrderFacts] | UnplacedSequence,
    matched: pd.DataFrame,
) -> int | UnplacedSequence | None:
    """Return a sequence's first frame from its division row, ``None`` when undivided.

    A divided store's rows record each division's ``first_frame`` on the
    recording's frame axis. *divided* is :func:`_recording_divided` of the
    recording *group*, and *matched* are the sequence's own rows. ``None``
    means that the recording holds no division row, and its sequences are
    placed by their media frames (:class:`_MemberPlacement`).

    Returns:
        The first frame, ``None``, or why the sequence cannot be placed: the
        recording mixes division rows with other rows, or the sequence has more
        than one division row.

    Raises:
        MediaProbeError: If a row's division cells do not read.
    """
    if isinstance(divided, UnplacedSequence):
        return divided
    if not divided:
        return None
    try:
        own = [row_division(row_mapping(row)) for _, row in matched.iterrows()]
    except ValueError as exc:
        raise MediaProbeError(str(exc)) from exc
    divisions = [division for division in own if division is not None]
    if len(divisions) != 1:
        reason = (
            f"a sequence of the recording {group!r} has {len(divisions)} division "
            "rows, and a division is one row"
        )
        return UnplacedSequence(reason)
    return divisions[0].first_frame


class _MemberPlacement:
    """Places the sequences of one divided recording, for one camera, on its frame axis.

    The members are :meth:`Dataset.recording_members` of the recording, in member
    order without order facts: a natural sort on their names, as for a
    recording that no tracks run is pinned for. A member's clips are routed the
    first time a later member is placed.
    """

    def __init__(
        self,
        group: str,
        camera: str,
        members: Sequence[str],
        rows: pd.DataFrame,
        tracks: pd.DataFrame,
        route: Callable[[str, pd.DataFrame], ResolvedMedia],
    ) -> None:
        """Hold *group*'s *members*, its originals *rows* and its *tracks* index rows.

        *rows* only route a member's clips. *route* resolves a member's
        ``video_order``-sorted rows, as :meth:`Dataset.resolve_media` routes them.
        """
        self._group = group
        self._camera = camera
        self._rows = rows[rows["camera"] == camera]
        self._tracks = tracks
        self._route = route
        self._members = tuple(members)
        self._clips: dict[str, tuple[MediaFacts, ...] | str | None] = {}
        self._untranscoded: set[str] = set()
        self._extents: dict[str, dict[str, tuple[int, int]]] | None = None

    def place(self, sequence: str, own: Sequence[MediaFacts]) -> int | UnplacedSequence:
        """Return *sequence*'s first frame, the media frames of the members before it.

        *own* are the facts of *sequence*'s clips. Time on the recording's axis
        is counted from frames at one rate. The clips of the members before
        *sequence* and *own* must share a rate within the store tolerance
        (:func:`~mosaic.core.media.store_rate.store_rate_mismatch`). A tracks
        variant that numbers the members' frames in another order than their
        names leaves *sequence* unplaced.

        Returns:
            The first frame, or why *sequence* cannot be placed: a member before
            it lacks media, has a clip of unknown frame count or unreadable
            clips, or the clips differ in frame rate.
        """
        disorder = self._frame_order_disagreement(sequence)
        if disorder is not None:
            return UnplacedSequence(disorder)
        earlier = self._earlier(sequence)
        total = 0
        rates: list[float] = []
        for member in earlier:
            clips = self._member_clips(member)
            if clips is None:
                why = "lacks media" + (
                    f" of camera {self._camera!r}" if self._camera else ""
                )
                return UnplacedSequence(self._unplaced(sequence, member, why))
            if isinstance(clips, str):
                return UnplacedSequence(self._unplaced(sequence, member, clips))
            frames = summed_frame_count(clip.frame_count for clip in clips)
            if frames is None:
                why = "has a clip whose frame count is unknown"
                return UnplacedSequence(self._unplaced(sequence, member, why))
            total += frames
            rates.extend(float(clip.fps) for clip in clips)
        if not earlier:
            return 0
        own_rates = [float(clip.fps) for clip in own]
        if store_rate_mismatch([*rates, *own_rates]) is not None:
            return UnplacedSequence(self._mixed_rates(sequence, rates, own_rates))
        return total

    def opening(self, sequence: str) -> int | UnplacedSequence | None:
        """Return 0 when *sequence* starts the recording, read without its media.

        *sequence* starts the recording when no member sorts before it, and
        need not be a member. A tracks variant that numbers the frames of
        another member before it leaves it unplaced, as :meth:`place` does.

        Returns:
            0, why a tracks variant leaves *sequence* unplaced, or ``None``
            when a member sorts before it.
        """
        if self._earlier(sequence):
            return None
        disorder = self._frame_order_disagreement(sequence)
        return 0 if disorder is None else UnplacedSequence(disorder)

    def _earlier(self, sequence: str) -> tuple[str, ...]:
        """Return the members before *sequence* in member order."""
        named = {(self._group, member) for member in (*self._members, sequence)}
        order = tuple(member for _, member in order_members(named, {}))
        return order[: order.index(sequence)]

    def _member_clips(self, member: str) -> tuple[MediaFacts, ...] | str | None:
        """Return the routed facts of *member*'s clips, why they cannot be read, or ``None``.

        ``None`` means that the member lacks media of this camera.
        """
        if member not in self._clips:
            rows = self._rows[self._rows["sequence"] == member]
            if rows.empty:
                self._clips[member] = None
            else:
                sorted_rows = rows.sort_values("video_order", kind="stable")
                try:
                    self._clips[member] = tuple(self._route(member, sorted_rows).facts)
                except MediaProbeError as error:
                    self._clips[member] = f"has clips that cannot be read ({error})"
                    if isinstance(error, AnalysisDerivativeMissingError):
                        self._untranscoded.add(member)
        return self._clips[member]

    def _frame_order_disagreement(self, sequence: str) -> str | None:
        """Say why a tracks variant's frame order of the members places *sequence* apart.

        A variant counts when it records disjoint frame extents for *sequence* and
        at least one other member. ``None`` when every such variant numbers the
        members before *sequence* as their names order them.
        """
        place = {member: index for index, member in enumerate(self._members)}
        for run_id, extents in self._variant_extents().items():
            if sequence not in extents or len(extents) < 2:
                continue
            by_frame = sorted(extents, key=lambda member: extents[member])
            spans = [extents[member] for member in by_frame]
            if any(left[1] >= right[0] for left, right in itertools.pairwise(spans)):
                continue
            by_name = sorted(extents, key=place.__getitem__)
            before_by_frame = set(by_frame[: by_frame.index(sequence)])
            if before_by_frame == set(by_name[: by_name.index(sequence)]):
                continue
            return (
                f"({self._group!r}, {sequence!r}) cannot be placed on the frame "
                f"axis of the divided recording {self._group!r}. Its sequences "
                f"are placed in the order of their names ({', '.join(by_name)}), "
                f"and the tracks variant {str(run_id)!r} numbers their frames in "
                f"the order {', '.join(by_frame)}. Rename the sequences so that "
                "their names sort in recording order."
            )
        return None

    def _variant_extents(self) -> dict[str, dict[str, tuple[int, int]]]:
        """Return each tracks variant's recorded frame extent of each member, read once."""
        if self._extents is None:
            members = set(self._members)
            self._extents = {
                str(run_id): {
                    str(row["sequence"]): extent
                    for _, row in rows.iterrows()
                    if str(row["sequence"]) in members
                    and (extent := read_frame_extent(row)) is not None
                }
                for run_id, rows in self._tracks.groupby("run_id", sort=True)
            }
        return self._extents

    def _mixed_rates(
        self, sequence: str, earlier: Sequence[float], own: Sequence[float]
    ) -> str:
        """Say why *sequence* cannot be placed: its clips and the earlier ones differ in rate."""
        rates = sorted({*earlier, *own})
        listed = ", ".join(f"{rate:g}" for rate in rates)
        if store_rate_mismatch(own) is not None:
            subject = f"the clips of ({self._group!r}, {sequence!r}) differ"
        else:
            subject = (
                f"({self._group!r}, {sequence!r}) and the sequences before it in "
                f"the divided recording {self._group!r} differ"
            )
        return (
            f"{subject} in frame rate ({listed} fps), and a frame's time on the "
            "recording's axis needs one rate."
        )

    def _unplaced(self, sequence: str, earlier: str, why: str) -> str:
        """Say why *sequence* cannot be placed: the member *earlier* before it *why*."""
        # A transcode is named by *why*, and it is the only step to take.
        advice = (
            ""
            if earlier in self._untranscoded
            else " Index that sequence's media, or remove it from the group."
        )
        return (
            f"({self._group!r}, {sequence!r}) starts after the frames of the "
            f"sequences before it in the divided recording {self._group!r}, and "
            f"the sequence {earlier!r} before it {why}.{advice}"
        )


@dataclass(frozen=True)
class MediaIndexDisagreement:
    """A scoped file whose stored video_uuid differs from the injected one.

    The file on disk is no longer the file the injected facts describe. Reported
    rather than raised: by the time write_media_index runs, the file is already
    in place and the write must complete. The caller logs it and leaves a
    re-probe as the operator's repair.
    """

    basename: str
    prior_uuid: str
    injected_uuid: str


@dataclass(frozen=True)
class MediaIndexResult:
    """The written index path, plus what the write noticed about its own inputs.

    ``disagreements`` are stale overrides: a caller injected a measurement of a
    different file than the row described. ``drift`` is a file whose bytes
    moved under a stable path, found because the write re-probed it and still
    held what the row recorded. The two are kept apart because they
    call for different responses: one is an ordinary re-upload, the other is a
    source changing outside the system.

    Both are reported and neither aborts. By the time this runs the file is
    already in place, and refusing the write would leave the index describing a
    file that no longer exists, a strictly worse state. ``run_feature`` blocks a
    *derivation* from a changed source.
    """

    index_path: Path
    disagreements: list[MediaIndexDisagreement]
    drift: list[MediaDrift] = field(default_factory=list)
    divisions: tuple[DivisionPlan, ...] = ()
    """The plan of each recording that a division scope divided."""

    @property
    def held_back(self) -> tuple[HeldBack, ...]:
        """The trailing sequences that :attr:`divisions` hold back, each with its reason."""
        return held_back_of(self.divisions)

    @property
    def refused(self) -> tuple[RefusedSpan, ...]:
        """The divisions and stores that :attr:`divisions` refuse, each with its reason."""
        return refused_of(self.divisions)


@dataclass(frozen=True)
class SourceRemoval:
    """The rows a removal of one declared source counts and may drop.

    A row is the source's when :attr:`claim` covers its file and :attr:`spared`,
    what the kind's other declared sources claim, does not. Built by
    :meth:`Dataset.source_removal`, which walks the sources, so a caller that
    counts and then drops builds it once.

    Attributes:
        kind: The source's kind.
        declared: The kind's declared sources when it was built. A removal built
            from other declarations is built again.
        source: The source removed.
        claim: What the source claims (:meth:`Dataset.source_claim`).
        spared: What the kind's other declared sources claim.
        series: The label series the source claims, whose rows are in that
            series' own index, or ``None``.
    """

    kind: SourceKind
    declared: tuple[AnyScanSource, ...]
    source: AnyScanSource
    claim: ScanClaim
    spared: ScanClaim
    series: str | None


@dataclass(frozen=True)
class RawScanResult:
    """The raw index a tracks or labels scan wrote, and what it dropped.

    Attributes:
        path: The index written.
        findings: What the scan dropped or could not place, such as a source
            whose path is missing, a listed file that a rule skips, or a group
            pattern that matches no file.
    """

    path: Path
    findings: tuple[ScanFinding, ...] = ()


@dataclass(frozen=True)
class MediaScanResult:
    """The media index a scan wrote, and the recordings it divided.

    Attributes:
        path: The index written.
        divisions: The plan of each recording that a dividing source divided.
        findings: What the scan dropped or could not place, such as a source
            whose path is missing.
        clocks: What the scan did with the clocks of the entries that it indexed
            or changed.
    """

    path: Path
    divisions: tuple[DivisionPlan, ...] = ()
    findings: tuple[ScanFinding, ...] = ()
    clocks: ClockBuildReport = field(default_factory=ClockBuildReport)

    @property
    def held_back(self) -> tuple[HeldBack, ...]:
        """The trailing sequences that :attr:`divisions` hold back, each with its reason."""
        return held_back_of(self.divisions)

    @property
    def refused(self) -> tuple[RefusedSpan, ...]:
        """The divisions and stores that :attr:`divisions` refuse, each with its reason."""
        return refused_of(self.divisions)


def _holds_two_cameras(rows: Iterable[Mapping[str, str]]) -> bool:
    """Whether the media *rows* name two cameras of one entry.

    A nameless entry is named by its file, as
    :meth:`Dataset._scoped_media_rows` labels it.
    """
    cameras: dict[Entry, str] = {}
    for row in rows:
        group, sequence = row.get("group", ""), row.get("sequence", "")
        if is_nameless_entry(group, sequence):
            sequence = Path(row.get("abs_path", "")).stem
        camera = row.get("camera", "")
        if cameras.setdefault((group, sequence), camera) != camera:
            return True
    return False


def _report_clock_failures(
    report: ClockBuildReport,
    blocks: Sequence[_ScopedMediaRows],
    sources: Mapping[str, str],
    logs: Sequence[FindingLog],
) -> None:
    """Add one ``clock_failed`` finding per entry that *report* lists as failed.

    A failure that no source claims is that of the first scanned source that found
    a file of the entry, and of no source where none did.

    Args:
        report: What the scan did with the clocks.
        blocks: The media rows of the index, by entry and camera.
        sources: The id of the source that found each file, by stored path.
        logs: The findings of each scanned source, in declared order.
    """
    by_source = {log.source: log for log in logs}
    paths: dict[Entry, list[object]] = {}
    for block in blocks:
        named = (block.group, block.sequence_label)
        paths.setdefault(named, []).extend(block.rows["abs_path"])
    for entry, failure in sorted(report.failed.items()):
        source = failure.source
        if source is None:
            found = {sources.get(str(path)) for path in paths.get(entry, ())}
            source = next((name for name in by_source if name in found), "")
        group, sequence = entry
        named = f"{group}:{sequence}" if group else sequence
        by_source.get(source, logs[0]).add(
            ScanFinding(
                kind="media",
                source=source,
                problem="clock_failed",
                message=f"the clocks of {named!r} were not built. {failure.message}",
            )
        )


@dataclass(frozen=True)
class _CommittedDivisionRow:
    """One division row of the media index, read for a write that divides.

    Attributes:
        path: The store's resolved path.
        camera_serial: The row's ``camera_serial``.
        division: The division, its rule and its recording.
    """

    path: Path
    camera_serial: str
    division: CommittedDivision


def _media_extensions(source: MediaScanSource) -> set[str]:
    """The lowercase, dotted file suffixes a media *source* takes."""
    return {
        e.lower() if e.startswith(".") else f".{e.lower()}" for e in source.extensions
    }


@dataclass(frozen=True)
class _ScannedMedia:
    """The rows that one source's scan derived, and the recordings it divided.

    Attributes:
        rows: The derived rows.
        divided: The recordings that the source divided.
        names: The two names of each store without a sync uuid, by its row's key.
    """

    rows: list[dict[str, object]]
    divided: _DividedRows
    names: Mapping[MediaRowKey, StoreNames]


@dataclass(frozen=True, slots=True)
class PrunedIndex:
    """What :meth:`Dataset.prune_unfed_index` dropped.

    Attributes:
        path: The index the rows left.
        dropped: How many rows it dropped.
    """

    path: Path
    dropped: int


@dataclass(slots=True)
class _MediaWalk:
    """What a walk of a media source's search paths finds, with nothing probed.

    Attributes:
        imgstore_dirs: The resolved imgstore directories found.
        candidates: Each plain video the scan would probe, with its stat.
        missing: The search paths that do not exist.
        unreadable: The files whose stat failed, with the error.
        tracking_skipped: Generated files under the tracking root, not counted
            for a listed file.
        variants_skipped: Media variant files skipped.
        skipped_listed: The listed files a rule skipped.
        store_paths: The paths at which the walk found the imgstore directories,
            a linked one at its link.
    """

    imgstore_dirs: set[Path]
    store_paths: list[Path] = field(default_factory=list)
    candidates: list[tuple[Path, os.stat_result]] = field(default_factory=list)
    missing: list[Path] = field(default_factory=list)
    unreadable: list[tuple[Path, OSError]] = field(default_factory=list)
    tracking_skipped: int = 0
    variants_skipped: int = 0
    skipped_listed: list[Path] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _MediaMerge:
    """The media rows a scan or an assignment writes, as rows and as a frame.

    Attributes:
        rows: The merged rows, in file order.
        frame: The rows as a frame.
        undivided: Each recording whose stores the write indexes whole, with why.
        notes: The rows that the write left as they were, left out or named.
        shared: The stores that could not have the camera of other media.
    """

    rows: list[dict[str, object]]
    frame: pd.DataFrame
    undivided: list[tuple[str, str]]
    notes: tuple[MediaNote, ...] = ()
    shared: tuple[SharedCamera, ...] = ()


@dataclass(frozen=True)
class _DividedRows:
    """The rows of the recordings a write divides.

    Attributes:
        rows: The division rows to write.
        plans: The plan of each recording.
        paths: The resolved paths of the stores divided, whose committed rows
            the division rows replace.
        redivided: Each recording divided again, with why, which the write
            reports once its rows replace the earlier divisions.
        display_names: The wall-clock label of each division, by entry.
    """

    rows: list[dict[str, object]] = dataclasses.field(default_factory=list)
    plans: tuple[DivisionPlan, ...] = ()
    paths: frozenset[Path] = frozenset()
    redivided: tuple[tuple[str, str], ...] = ()
    display_names: Mapping[Entry, str] = dataclasses.field(
        default_factory=dict[Entry, str]
    )

    @property
    def recordings(self) -> list[str]:
        """The names of the recordings that have a division to write."""
        return [plan.recording for plan in self.plans if plan.divisions]


@dataclass(frozen=True, slots=True)
class ConversionFailure:
    """One raw file, sequence or entry that a conversion did not convert.

    Attributes:
        key: What the failure is recorded under: the key of the entry it belongs
            to, or the raw file's path when it reached none.
        error: The error text.
        entry: The ``(group, sequence)`` entry the failure belongs to, when the
            conversion had reached one. A file that failed before it named an entry
            has none.
        source: The raw file that failed, when the failure is of one.
    """

    key: str
    error: str
    entry: Entry | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True)
class ConversionOutcome:
    """What one ``convert_all_tracks`` call actually did.

    ``convert_all_tracks`` used to return ``None`` and print its warnings, so a
    caller -- the CLI included -- could not tell a run that converted everything
    from one that converted nothing, and reported ``{"status": "ok"}`` either way.
    """

    converted: int
    """The entries whose tables the call wrote or found current. An entry that
    failed is not among them."""
    failures: tuple[ConversionFailure, ...] = ()
    """The raw files, merged sequences, and sequences of a file that holds
    several, that failed, in the order of the raw index."""
    variants: tuple[str, ...] = ()
    """The tracks variants this call minted, sorted. One per converter and
    correction revision it reached, whether its tables were written or skipped
    as current."""
    current: int = 0
    """The entries counted in ``converted`` that the call found current and did
    not write a table for under any variant. ``converted - current`` is the count
    written."""

    @property
    def failed(self) -> int:
        """The count of *failures*."""
        return len(self.failures)

    @property
    def ok(self) -> bool:
        """Did every sequence the run attempted convert?"""
        return not self.failures

    @property
    def lost_everything(self) -> bool:
        """Did the run attempt work, and convert none of it?

        The case the ``AllEntriesFailed`` rule names. A run with nothing to
        convert is not one.
        """
        return self.failed > 0 and self.converted == 0


def _frames_read_and_note(
    converter: TrackConverter[TrackConvertParams], path: Path
) -> tuple[int | None, str]:
    """The frame count a converter reads from a source file, and the note it needs.

    The count is provenance, so a file the hook cannot read gives ``None`` and
    a line for standard error, never a failure of the conversion.

    Returns:
        The count and an empty note, or ``None`` and the line that says why the
        count was not recorded.
    """
    counted = converter.try_frames_read(path)
    if isinstance(counted, Exception):
        return None, f"[WARN] frames_read of {path} not recorded: {counted}"
    return counted, ""


@dataclass(slots=True)
class TrackFileOutcome:
    """What converting one raw file, or one sequence's files, produced.

    A worker fills it and the process that owns the index reads it. It holds the
    entries and the rows that a file produced before a failure, which an exception
    cannot carry.

    Attributes:
        path: The table written, or the index for a file that expands to several.
        variant: The tracks variant minted for the file.
        variant_record: What that variant records, for the process that owns the
            index to write (:meth:`Dataset.record_tracks_variant`). A worker writes
            no index record, so it names the variant and returns this.
        covered: The ``(group, sequence)`` entries the file names, written or
            skipped as already current.
        current: The entries of *covered* that were skipped as already current.
        tables: The tables written under staging names, with the index rows that
            describe them. The process that owns the index publishes them.
        failure: Why the file failed, when it did.
        warning: The line that reports the failure on standard error.
        notes: The lines a conversion that succeeded reports on standard error,
            such as a source frame count that could not be read.
        entry_failures: The sequences of a file that holds several that failed,
            each with the ``(group, sequence)`` it belongs to, in file order. The
            file's other sequences converted. A file that fails as a whole has
            *failure* instead.
    """

    path: Path | None = None
    variant: str = ""
    variant_record: TrackVariantRecord | None = None
    covered: list[tuple[str, str]] = field(default_factory=list)
    current: list[tuple[str, str]] = field(default_factory=list)
    tables: list[StagedTrackTable] = field(default_factory=list)
    failure: EntryFailure | None = None
    warning: str = ""
    notes: list[str] = field(default_factory=list)
    entry_failures: list[tuple[tuple[str, str], EntryFailure]] = field(
        default_factory=list
    )

    @property
    def failed_entry(self) -> tuple[str, str] | None:
        """The entry that *failure* belongs to, when the file had reached one.

        A conversion adds an entry to *covered* before it converts it, so the last
        entry is the one that failed. A file that fails before it names an entry
        has none.
        """
        if self.failure is None or not self.covered:
            return None
        return self.covered[-1]


_CLIP_FRAME_TOLERANCE: Final = 2
"""The frames past its clips' recorded count a standalone table may hold, per clip."""


@dataclass(frozen=True, slots=True)
class _MediaExtent:
    """What the original clips of an entry record of their frames and size.

    Read from the media index, with no video opened.

    Attributes:
        frames: The frame bound of a standalone entry's table: the clips'
            recorded frames summed, with two frames of tolerance for each clip.
            ``None`` when a clip records no frame count. An entry of several
            cameras takes the camera whose bound is the largest.
        width: The largest displayed width among the clips, ``None`` when a clip
            records no size.
        height: The largest displayed height among the clips, ``None`` when a
            clip records no size.
    """

    frames: FrameBound | None
    width: int | None
    height: int | None


def _camera_bound(clips: Sequence[MediaFacts | None]) -> FrameBound | None:
    """The frame bound of one camera's clips, ``None`` when a clip has no count."""
    frames = summed_frame_count(
        0 if clip is None else clip.frame_count for clip in clips
    )
    if frames is None:
        return None
    return FrameBound(frames, _CLIP_FRAME_TOLERANCE * len(clips))


def _media_extent(rows: pd.DataFrame) -> _MediaExtent:
    """The extent of the clips that the media index rows *rows* of one entry list."""
    cameras: dict[str, list[MediaFacts | None]] = {}
    for _, row in rows.iterrows():
        cameras.setdefault(text_cell(row.get("camera", "")), []).append(
            series_facts_or_none(row)
        )
    bounds = [_camera_bound(clips) for clips in cameras.values()]
    found = [bound for bound in bounds if bound is not None]
    frames = (
        max(found, key=lambda bound: bound.limit)
        if found and len(found) == len(bounds)
        else None
    )
    sizes = [
        None if clip is None else displayed_size(clip)
        for clips in cameras.values()
        for clip in clips
    ]
    known = [size for size in sizes if size is not None and min(size) > 0]
    if not known or len(known) != len(sizes):
        return _MediaExtent(frames, None, None)
    return _MediaExtent(
        frames, max(width for width, _ in known), max(height for _, height in known)
    )


@dataclass(frozen=True, slots=True)
class ConversionFacts:
    """What a conversion run reads once about the tables its variants already hold.

    A table that exists is skipped only if a row describes it and the sources it
    records still hold what they held (``Dataset._conversion_is_current``). Asking
    that of the index for each entry makes a rerun quadratic in the entries, so the
    process that owns the run reads the rows of its variants once and hands each
    call the facts of the entries it covers.

    Attributes:
        variants: The tracks variants the facts cover. A call that works under
            another reads the index itself.
        recorded: For each ``(group, sequence)`` that has a row under a variant,
            the composition the row of each variant records. An entry with no row
            is absent.
        current: The composition the raw source of each entry holds now. It names
            the entries that have a row, and every entry of the raw index when the
            run composed them.
        tables: For each entry of *recorded*, the table that the row of each
            variant names, or ``None`` when that file is absent, as
            :func:`~mosaic.core.pipeline.tracks_index.row_table` answers.
            The row may be a linked dataset's, and its table then lies there.
        extents: For each entry whose indexed media the run read, what its original
            clips record of their frames and size. An entry that the run did not
            read, or that has no indexed media, is absent and is not bounded.
        media: For each entry of *extents* whose media composition is known, that
            composition as the run read it, before any rate or bound. A table
            records it as the media it was timed against. An entry without a
            known composition is absent, and its table records none.
        drifted: For each entry of *recorded* whose media moved since a table was
            written, the variants whose table it is
            (:func:`~mosaic.core.pipeline.tracks_index.media_drift`). A table
            that a measured rate timed and whose row records no media is one. The
            entry is not current under those variants.
        changed: For each entry of *recorded*, the variants whose row the raw
            index says was made from a file that has changed
            (:func:`~mosaic.core.pipeline.tracks_index.changed_rows`). The entry
            is not current under those variants.
        store: The storage that the run asks for its tables, ``None`` to keep
            what the row of each entry says.
        replaceable: For each entry of *recorded*, the variants whose own row
            names a stored table and records the digest of its bytes, with the
            row's path cell and that digest. A conversion that keeps no table
            removes that file. A linked row is not among them.
        listed_extents: As *extents*, for the entries that only a listed file
            names and that are measured. It bounds a conversion that keeps no
            table and no other (:meth:`for_storage`).
        listed_media: As *media*, for the entries of *listed_extents*.
    """

    variants: frozenset[str]
    recorded: Mapping[tuple[str, str], Mapping[str, str]]
    current: Mapping[tuple[str, str], str]
    tables: Mapping[tuple[str, str], Mapping[str, TableReference | None]]
    extents: Mapping[tuple[str, str], _MediaExtent]
    media: Mapping[tuple[str, str], str]
    drifted: Mapping[tuple[str, str], frozenset[str]]
    changed: Mapping[tuple[str, str], frozenset[str]]
    store: TrackStorage | None = None
    replaceable: Mapping[tuple[str, str], Mapping[str, tuple[str, str]]] = (
        dataclasses.field(default_factory=dict)
    )
    listed_extents: Mapping[tuple[str, str], _MediaExtent] = dataclasses.field(
        default_factory=dict
    )
    listed_media: Mapping[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )

    def for_storage(self, storage: TrackStorage) -> ConversionFacts:
        """The facts that a conversion which writes *storage* is judged against.

        A table that is not kept is checked against the media that a read of its
        row finds. A stored table is checked against what the run read for the
        entries that the raw index names.
        """
        if storage != "source":
            return self
        return dataclasses.replace(
            self,
            extents={**self.extents, **self.listed_extents},
            media={**self.media, **self.listed_media},
        )

    def located_table(
        self, variant: str, group: str, sequence: str
    ) -> TableReference | None:
        """The table of an entry in *variant*, ``None`` without a row or a file.

        Answers as :func:`~mosaic.core.pipeline.tracks_index.located_row_table`
        does for a variant that the facts cover.
        """
        return self.tables.get((group, sequence), {}).get(variant)

    def is_current(self, variant: str, group: str, sequence: str) -> bool:
        """Whether the table of an entry was made from what its source holds now.

        Answers as ``Dataset._conversion_is_current`` does for a variant that the
        facts cover.
        """
        recorded = self.recorded.get((group, sequence), {}).get(variant)
        if recorded is None:
            return False
        if variant in self.drifted.get((group, sequence), frozenset()):
            return False
        if variant in self.changed.get((group, sequence), frozenset()):
            return False
        current = self.current.get((group, sequence), "")
        if not current:
            return True
        return not recorded or recorded == current

    def restricted_to(self, entries: Collection[tuple[str, str]]) -> ConversionFacts:
        """The facts of *entries* alone, which is what one call needs."""
        return dataclasses.replace(
            self,
            recorded={
                entry: self.recorded[entry]
                for entry in entries
                if entry in self.recorded
            },
            current={
                entry: self.current[entry] for entry in entries if entry in self.current
            },
            tables={
                entry: self.tables[entry] for entry in entries if entry in self.tables
            },
            extents={
                entry: self.extents[entry] for entry in entries if entry in self.extents
            },
            media={
                entry: self.media[entry] for entry in entries if entry in self.media
            },
            drifted={
                entry: self.drifted[entry] for entry in entries if entry in self.drifted
            },
            changed={
                entry: self.changed[entry] for entry in entries if entry in self.changed
            },
            replaceable={
                entry: self.replaceable[entry]
                for entry in entries
                if entry in self.replaceable
            },
            listed_extents={
                entry: self.listed_extents[entry]
                for entry in entries
                if entry in self.listed_extents
            },
            listed_media={
                entry: self.listed_media[entry]
                for entry in entries
                if entry in self.listed_media
            },
        )


@dataclass(frozen=True, slots=True)
class TrackConversionSources:
    """What the raw index says a ``convert-tracks`` of one format will produce.

    Attributes:
        entries: The ``(group, sequence)`` entries that the raw rows name. A row
            that names a sequence yields one entry, and a format that merges per
            sequence yields one entry for the rows of a sequence.
        files: The raw files that name no sequence, which the converter expands
            into entries of its own that only reading the file can list.
        file_groups: Each of *files*, mapped to the group its raw row names,
            ``""`` when blank.
        file_digests: Each of *files*, mapped to the digest its raw row records,
            ``""`` when blank.
    """

    entries: frozenset[tuple[str, str]]
    files: tuple[Path, ...]
    file_groups: Mapping[Path, str] = field(default_factory=dict)
    file_digests: Mapping[Path, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrackMergeJob:
    """One sequence whose per-individual files merge into one table.

    Attributes:
        group: The group the files were scanned under.
        sequence: The sequence they share.
        src_format: The converter's ``src_format``.
        correction: The promoted correction revision, 0 for an upload.
        division: What the entry's division row records, when it has one.
        rows: The raw index rows of the sequence's files.
    """

    group: str
    sequence: str
    src_format: str
    correction: int
    division: OrderFacts | None
    rows: pd.DataFrame


@dataclass(frozen=True, slots=True)
class _TrackWork:
    """One call a conversion hands the pool, and what a failure of it names."""

    size: int
    """How many raw files the call covers, for progress."""
    path: str
    fn: Callable[..., TrackFileOutcome]
    args: tuple[object, ...]


def _convert_track_file_in_worker(
    ref: Dataset | str,
    raw_row: pd.Series,
    params: dict[str, object],
    overwrite: bool,
    facts: ConversionFacts,
    scope: Scope | None,
    execution_id: str | None,
) -> TrackFileOutcome:
    return worker_dataset(ref).convert_track_file(
        raw_row, params, overwrite, facts, scope, execution_id=execution_id
    )


def _convert_track_merge_in_worker(
    ref: Dataset | str,
    job: TrackMergeJob,
    params: dict[str, object] | None,
    overwrite: bool,
    facts: ConversionFacts,
    execution_id: str | None,
) -> TrackFileOutcome:
    return worker_dataset(ref).convert_track_merge(
        job, params, overwrite, facts, execution_id=execution_id
    )


def raw_row_cells(row: pd.Series) -> tuple[str, str]:
    """The ``(group, sequence)`` that a raw index row names, a blank cell as ``""``.

    The one reading of those two cells, as text. An entry a conversion writes
    from the row alone, a file that names one sequence or the files of a merged
    one, is filed under exactly these. A row with a blank sequence names no entry:
    its file holds several, which the converter lists.
    """
    return text_cell(row.get("group", "")), text_cell(row.get("sequence", ""))


def _file_failure(
    entry: Entry | None, source: Path | str, error: Exception
) -> EntryFailure:
    """Capture *error* of the raw file *source* under the label of the entry it names.

    A failure of a file that names one entry is that entry's, and an entry is
    accounted for by the label of its error alone. A file that names no single
    entry fails under its path. Call it from the ``except`` block that caught
    *error*.

    Args:
        entry: The ``(group, sequence)`` the file names, ``None`` when it names none.
        source: The raw file.
        error: The exception caught.
    """
    if entry is None:
        return EntryFailure.capture(str(source), error)
    error.add_note(f"raw file: {source}")
    return EntryFailure.capture(make_entry_key(*entry), error)


def _unnamed_files(raw_rows: pd.DataFrame) -> set[str]:
    """The stored paths of the rows of *raw_rows* that name no sequence."""
    return {
        str(row.get("abs_path"))
        for _, row in raw_rows.iterrows()
        if not raw_row_cells(row)[1]
    }


_REPLACED_TABLES_STAY: Final = (
    "No later conversion removes them by itself. To remove them, convert their "
    'entries twice: with store "table", then with store "source" and overwrite '
    "(mosaic convert-tracks: `--store table`, then `--store source --overwrite`)."
)
"""What a line about replaced tables that stay says of removing them."""


def _symlink_names(directory: Path) -> frozenset[str] | None:
    """The folded names of the symlinks in *directory*, ``None`` if it has no list."""
    try:
        with os.scandir(directory) as entries:
            return frozenset(
                folded_name(entry.name) for entry in entries if entry.is_symlink()
            )
    except (FileNotFoundError, NotADirectoryError):
        return frozenset()
    except OSError:
        return None


def _tracks_row_cells(rows: Iterable[Mapping[str, str]]) -> Iterator[str]:
    """Yield the path cells of the table and appearance table of each tracks row.

    A ``source`` row names neither. A file where its table would be belongs to a
    conversion whose rows are not committed yet.
    """
    for row in rows:
        if is_source_row(row):
            continue
        yield row["abs_path"]
        if appearance := text_cell(row.get("appearance_abs_path")):
            yield appearance


class _ListedSequence(NamedTuple):
    """One sequence of a raw file that holds several, as its converter lists it.

    Attributes:
        infile_group: The group the file records for the sequence, ``""`` when
            it records none.
        group: The group the entry is filed under, by the ``group_from`` policy.
        sequence: The sequence.
    """

    infile_group: str
    group: str
    sequence: str

    @property
    def entry(self) -> Entry:
        """The ``(group, sequence)`` entry the sequence converts into."""
        return (self.group, self.sequence)


def _listed_sequences(
    converter: TrackConverter[Any],
    path: Path,
    group_cell: str,
    group_from: str | None,
    scope: Scope | None,
) -> list[_ListedSequence]:
    """The sequences of the raw file at *path* that a conversion under *scope* reads.

    The one listing that converting such a file and stating its entries both use.
    The entries a batch owes are the entries the conversion produces.

    Args:
        converter: The converter of the file's format, which enumerates it.
        path: The raw file.
        group_cell: The group of the file's raw row, ``""`` when blank.
        group_from: The ``group_from`` policy that files each sequence.
        scope: Leaves out the sequences it does not select. ``None`` keeps all.

    Raises:
        ValueError: The converter lists no sequence of the file.
    """
    pairs = converter.enumerate_sequences(path)
    if not pairs:
        raise ValueError(f"No (group, sequence) pairs enumerated for {path}")
    fixed_group = _file_entry_group(group_cell, group_from)
    selected = None if scope is None else scope.selecting()
    found: list[_ListedSequence] = []
    for group, sequence in pairs:
        infile_group = group or ""
        filed_under = infile_group if fixed_group is None else fixed_group
        if selected is not None and not selected((filed_under, sequence)):
            continue
        found.append(_ListedSequence(infile_group, filed_under, sequence))
    return found


def _file_entry_group(group_cell: str, group_from: str | None) -> str | None:
    """The group that every entry of a file naming no sequence is filed under.

    The raw row's own group when the policy takes the group from the file name and
    the row has one, and ``None`` when the groups the file records decide, which
    only reading the file lists.

    Args:
        group_cell: The raw row's group, ``""`` when blank.
        group_from: ``filename`` or ``infile``. ``None`` is the default.

    Raises:
        ValueError: *group_from* is not ``infile``, ``filename`` or ``None``.
    """
    policy = group_policy(group_from)
    if policy == "filename" and group_cell:
        return group_cell
    return None


def unnamed_file_selected(
    scope: Scope | None, src_format: str, group_cell: str, group_from: str | None
) -> bool:
    """Whether a conversion under *scope* reads a raw file that names no sequence.

    A file whose converter lists its sequences is filed under the group
    :func:`_file_entry_group` gives, so a scope that selects no entry of
    that group selects no entry of the file, and the conversion leaves it
    unread. A scope that names sequences alone, a file whose groups only
    reading it lists, a converter that does not list sequences and a format
    with no converter leave the file in.

    Args:
        scope: The conversion's scope, ``None`` for none.
        src_format: The raw row's format.
        group_cell: The raw row's group, ``""`` when blank.
        group_from: The conversion's group policy.

    Raises:
        ValueError: A file reaches the group policy and *group_from* is not
            ``infile``, ``filename`` or ``None``.
    """
    if scope is None or scope.is_unset:
        return True
    try:
        enumerable = get_track_converter(src_format).enumerable
    except ValueError:
        # A format with no converter fails its own file when it is converted.
        return True
    if not enumerable:
        return True
    group = _file_entry_group(group_cell, group_from)
    if group is None:
        return True
    pairs = scope.entry_pairs
    if pairs is not None:
        return any(entry_group == group for entry_group, _ in pairs)
    return scope.groups is None or group in scope.groups


@dataclass(frozen=True, slots=True)
class LabelConversionOutcome:
    """What one ``convert_all_labels`` call did.

    Attributes:
        variant: The labels variant the call minted and wrote into.
        written: Label files written by this call, those of entries converted
            again included.
        skipped: Label files kept because the index records them as converted
            from the source's current content, or from a source that cannot be
            compared because it or the row has no checksum.
        reconverted: The written files that replaced a file converted from a
            source that has changed since: another file, or the same file with
            another checksum.
        unchecked: The kept files whose source could not be compared with the
            one they were converted from, because the row names no source or
            either has no checksum.
        failures: The entries whose labels were not written, because a
            converter of second-based events has no tracks for them in the
            variant it places labels on. A direct conversion writes them once
            their tracks exist. A pipeline resubmit runs the step only when some
            raw file has no row of the variant that records the file's current
            checksum, and a run then converts every lost entry.
    """

    variant: str
    written: int
    skipped: int
    failures: tuple[ConversionFailure, ...] = ()
    reconverted: int = 0
    unchecked: int = 0

    @property
    def failed_entries(self) -> tuple[Entry, ...]:
        """The entries of *failures*."""
        return tuple(failure.entry for failure in self.failures if failure.entry)

    @property
    def ok(self) -> bool:
        """Did every entry the call attempted convert?"""
        return not self.failures

    @property
    def lost_everything(self) -> bool:
        """Did the call attempt entries, and write or keep none of them?"""
        return bool(self.failures) and self.written + self.skipped == 0


@dataclass(frozen=True, slots=True)
class MediaRows:
    """An originals media index, with the position of each listed row.

    Attributes:
        frame: The index as :meth:`Dataset.read_media_rows` read it.
        positions: The position in :attr:`frame` of each listed row, by its key:
            the resolved path of its file, or of its analysis derivative, and
            the chunks of a division row.
    """

    frame: pd.DataFrame
    positions: Mapping[MediaRowKey, int]

    def rows_of(
        self, keys: Iterable[MediaRowKey]
    ) -> dict[MediaRowKey, dict[str, object]]:
        """Return the row of each of *keys* that the index lists.

        Each row is a new ``{column: cell}`` mapping. A key that the index does
        not list is left out.
        """
        return {
            key: row_mapping(self.frame.iloc[self.positions[key]])
            for key in set(keys)
            if key in self.positions
        }


type _MediaRowsKey = tuple[IndexStamp, Path, tuple[tuple[Path, Path], ...]]
"""The originals index, the media root and the path map that rows were read under."""

type _RateMediaKey = tuple[IndexStamp, IndexStamp | None]
"""The originals index and, when reads route to derivatives, the derivative index."""

type _RateMedia = tuple[pd.DataFrame, bool, pd.DataFrame | None]
"""The originals index, whether reads route to derivatives, and the derivative index."""


class LinkMismatchError(ValueError):
    """A link resolves to a dataset other than the one it was made to.

    The link records the linked manifest's ``uuid``. A different ``uuid`` at the
    linked path means another dataset now sits there, and reading through it
    would hand back data, such as a model's weights, under a name they do not
    own.
    """


class LinkUnreachableError(Refusal):
    """A linked dataset that cannot be read decides what the caller would do.

    Raised where reading the dataset alone would answer "no" for data the link
    may hold, and acting on that answer would compute again, or write beside,
    what the link already has. The ``links`` key of :attr:`detail` lists each
    unreachable link as ``{"id": ..., "provides": [...]}``.

    Args:
        message: What could not be decided, and why.
        links: The unreachable links.
    """

    def __init__(self, message: str, *, links: Sequence[DatasetLink]) -> None:
        listed: list[JsonValue] = [
            {"id": link.id, "provides": list(link.provides)} for link in links
        ]
        super().__init__(message, reason="link_unreachable", detail={"links": listed})


@dataclass(frozen=True, slots=True)
class LinkedDataset:
    """One dataset of a lookup order: the reading dataset, or one a link opened.

    Attributes:
        link: The link that opened :attr:`dataset`, or ``None`` for the reading
            dataset itself.
        dataset: The dataset whose own data the lookup reads.
    """

    link: DatasetLink | None
    dataset: Dataset

    @property
    def link_id(self) -> str:
        """The link's id, or ``""`` for the reading dataset itself."""
        return "" if self.link is None else self.link.id


def _series_of(source: ScanSource) -> str | None:
    """The label series *source* claims, or ``None`` for every other source."""
    return source.series if isinstance(source, LabelsScanSource) else None


SHARED_SAMPLE: Final = 5
"""How many shared files a :class:`SourcesShareFiles` message names."""


class SourcesShareFiles(ValueError):
    """Two declared sources of one kind both take a file.

    Each file would be indexed by two recipes, so which one identifies it would
    depend on declaration order. Raised when a source is declared and when a
    scan finds such a file, before the scan writes any index.

    Attributes:
        kind: The sources' kind.
        left: The source declared first.
        right: The source declared second.
        files: The resolved paths both take, sorted.
    """

    def __init__(
        self, kind: SourceKind, left: str, right: str, files: Sequence[Path]
    ) -> None:
        self.kind: SourceKind = kind
        self.left = left
        self.right = right
        self.files = tuple(files)
        count = len(self.files)
        named = ", ".join(str(path) for path in self.files[:SHARED_SAMPLE])
        more = f", and {count - SHARED_SAMPLE} more" if count > SHARED_SAMPLE else ""
        super().__init__(
            f"{kind} sources {left!r} and {right!r} both take "
            f"{count} file{'' if count == 1 else 's'}, which makes it ambiguous "
            f"which recipe identifies them: {named}{more}. Narrow the patterns "
            "of one source, or add exclude_patterns, so the two take no file in "
            "common."
        )


def _walks_its_files(source: AnyScanSource) -> TypeGuard[RawScanSource]:
    """Whether *source* is a tracks or labels directory source without ``series``."""
    return (
        isinstance(source, RawScanSource)
        and source.mode != "files"
        and _series_of(source) is None
    )


def shared_source_files(
    ds: Dataset, sources: Sequence[AnyScanSource]
) -> dict[tuple[str, str], list[Path]]:
    """The files that both sources of each pair over one tree take.

    A pair is two tracks or labels directory sources without ``series``, in the
    order of *sources*, whose paths are equal or one contains the other, and
    whose shared tree, the inner path, exists. Each source of a pair is walked
    once, by the walk its scan makes
    (:func:`~mosaic.core.pipeline.tracks_raw_index.walked_files`), and a file
    is shared when both walks reach its resolved path. A file symlink is
    therefore judged by its target: a link one source takes and a target, or
    another link to it, that the other takes are one shared file, since both
    scans would index that target.

    Args:
        ds: The dataset that resolves the sources' paths.
        sources: Sources of one kind.

    Returns:
        A key ``(left id, right id)`` for every pair, holding the shared
        resolved paths, sorted, and empty when the two share none. A pair of
        other sources, or over a tree that does not exist, has no key: a walk
        cannot tell their files apart.
    """
    walkable = [
        (source, ds.resolve_source_path(source))
        for source in sources
        if _walks_its_files(source)
    ]
    walks: dict[str, frozenset[Path]] = {}

    def walk(source: RawScanSource, base: Path) -> frozenset[Path]:
        if source.id not in walks:
            walks[source.id] = walked_files(
                base,
                source.patterns,
                recursive=source.recursive,
                exclude_patterns=source.exclude_patterns,
            )
        return walks[source.id]

    shared: dict[tuple[str, str], list[Path]] = {}
    for index, (left, left_path) in enumerate(walkable):
        for right, right_path in walkable[index + 1 :]:
            if not paths_nest(left_path, right_path):
                continue
            inner = max(left_path, right_path, key=lambda path: len(path.parts))
            if not inner.is_dir():
                continue
            shared[(left.id, right.id)] = sorted(
                walk(left, left_path) & walk(right, right_path)
            )
    return shared


_TRACKING_OUTPUT_KINDS: Final[tuple[ArtifactKind, ...]] = (
    "tracker-run",
    "frame-run",
    "frame-predictions",
    "frame-selection",
)
"""The output kinds that ``mosaic.tracking.register_ops`` registers, keyed by entry.

The prediction scores, prepared datasets and trained models that it also
registers are keyed by run, and a label series by revision, so their records
name no entry to list. Each is built from the frames of a frame run, or from the
predictions over them, which are listed for their entries while they exist.
"""

_OUTPUT_KINDS: Final[tuple[ArtifactKind, ...]] = (
    "tracks-variant",
    "labels-variant",
    "feature",
    "media-variant",
    *_TRACKING_OUTPUT_KINDS,
)
"""The artifact kinds that :meth:`Dataset.entry_outputs` lists."""

_TRACKING_OUTPUT_ROOTS: Final = ("frames", "frame_predictions", "selections", "models")
"""The roots besides ``TRACKING_ROOTS`` whose files only tracking code lists."""


def _named_by_pattern(rows: Iterable[Mapping[str, object]]) -> bool:
    """Whether an entry pattern named any of the media *rows*."""
    return any(
        read_link_cell(row, "assignment_source") == PATTERN_ASSIGNMENT_SOURCE
        for row in rows
    )


def _refuse_assigned_store(rows: Iterable[Mapping[str, object]]) -> None:
    """Refuse a scan's division of a store whose identity a caller assigned.

    Raises:
        DivisionRefused: ``assigned_store``, naming the store and its entry.
    """
    for row in rows:
        if read_link_cell(row, "assignment_source") != "assigned":
            continue
        entry = entry_token(
            read_link_cell(row, "group"), read_link_cell(row, "sequence")
        )
        message = (
            f"the store {read_link_cell(row, 'abs_path')!r} is indexed as {entry!r} "
            "by Dataset.write_media_index, which owns its identity. Divide it "
            "there with a division MediaIndexScope, or scan with reassign=True."
        )
        raise DivisionRefused("assigned_store", message)


def _recorded_first_frame(division: OrderFacts | None) -> int | None:
    """The first frame that a conversion records its table as numbered from.

    The frame :func:`placed_hints` moved the table by, so only a division has
    one. Every other conversion keeps the frame numbers of its source and records
    none.
    """
    return None if division is None else division.first_frame


def _continuous_groups_with(
    manifest: DatasetManifest, names: Sequence[str]
) -> tuple[str, ...]:
    """Return *manifest*'s continuous groups with *names* added.

    Raises:
        ValueError: If the manifest refuses the groups.
    """
    groups = tuple(dict.fromkeys([*manifest.continuous_groups, *names]))
    _check_manifest(manifest.model_copy(update={"continuous_groups": groups}))
    return groups


def _prepare_divided_manifest(manifest: DatasetManifest, names: Sequence[str]) -> None:
    """Raise *manifest* to version 4 once it accepts *names* as continuous groups.

    In place, and a higher version is kept. An index of division rows is written
    only under a manifest of version 4 or above, which code older than divisions
    refuses to open, because it would read each division row as its whole store.

    Raises:
        ValueError: If the manifest refuses the groups.
    """
    _ = _continuous_groups_with(manifest, names)
    _raise_to_division_version(manifest)


def _declare_divided_groups(manifest: DatasetManifest, names: Sequence[str]) -> None:
    """Add *names* to *manifest*'s continuous groups, at version 4 or above.

    In place.

    Raises:
        ValueError: If the manifest refuses the groups.
    """
    manifest.continuous_groups = _continuous_groups_with(manifest, names)
    _raise_to_division_version(manifest)


def _raise_to_division_version(manifest: DatasetManifest) -> None:
    """Raise *manifest* to version 4, keeping a higher one. In place."""
    manifest.manifest_version = max(
        manifest.manifest_version, DIVISION_MANIFEST_VERSION
    )


def _withdraw_continuous_groups(
    manifest: DatasetManifest, names: Collection[str]
) -> None:
    """Remove *names* from *manifest*'s continuous groups. In place."""
    manifest.continuous_groups = tuple(
        group for group in manifest.continuous_groups if group not in names
    )


def _division_groups(rows: Iterable[Mapping[str, object]]) -> set[str]:
    """Return the groups that hold a division row among *rows*."""
    return {
        read_link_cell(row, "group")
        for row in rows
        if media_row_key(row).window is not None
    }


def _report_redivisions(redivided: Iterable[tuple[str, str]]) -> None:
    """Report on stderr each recording divided again, with why."""
    for recording, why in redivided:
        print(
            f"[divide] the recording {recording!r} is divided again, because "
            f"{why}. Its entries have no outputs, and its earlier divisions "
            "are replaced.",
            file=sys.stderr,
        )


def _check_manifest(manifest: DatasetManifest) -> None:
    """Validate *manifest* whole, after a ``model_copy`` that ran no validators.

    Re-parsed from a dump, which is what runs every validator. That round trip is
    safe for a manifest holding file sources because a source's dump leaves out
    the knobs it never declared -- see
    :meth:`~mosaic.core.manifest.ScanSource._omit_what_was_never_declared`. Before
    it did, this re-parse made every file source look as though it had declared a
    walk, and the dataset refused every manifest edit from then on.
    """
    _ = DatasetManifest.model_validate(manifest.model_dump())


class Dataset:
    """A mosaic dataset: a manifest, the roots it declares, and the work over them.

    Constructed around a manifest *path*, not around loaded content -- ``load()``
    is a separate step, so a caller can point at a dataset that does not exist
    yet and create it.

    The manifest's own fields are reached through properties rather than copied
    onto this object, so there is one representation of what the file says.
    ``roots`` and ``meta`` hand back the live mappings, because callers across
    the toolkit mutate them in place and a copy would silently discard the edit.

    Attributes:
        opened_as_link: Whether another dataset's :meth:`lookup_order` opened
            this one through a link, or its :meth:`open_enclosing` opened it as
            the owner of a path. Such a dataset answers its own
            :meth:`lookup_order` with itself alone, so a lookup reads a linked
            dataset's own data and never follows that dataset's links.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        name: str = "unnamed",
        version: str = "0.1",
        roots: Mapping[str, str] | None = None,
        meta: Mapping[str, JsonValue] | None = None,
        manifest: DatasetManifest | None = None,
    ) -> None:
        """Build a dataset around *manifest_path*.

        Args:
            manifest_path: The manifest file, or the directory holding it.
            name: Dataset name, when constructing without loading.
            version: Dataset version, when constructing without loading.
            roots: Root declarations. Defaults to one empty value per known
                root, which reads as "declared nothing yet" -- ``get_root``
                treats an empty root as unset.
            meta: Structured metadata, when constructing without loading.
            manifest: A manifest to adopt wholesale. Overrides the other fields.
        """
        self.manifest_path: Path = user_path(manifest_path)
        if manifest is not None:
            self.manifest: DatasetManifest = manifest
        else:
            self.manifest = DatasetManifest(
                name=name,
                version=version,
                roots=dict(roots) if roots is not None else empty_root_template(),
                meta=dict(meta) if meta is not None else {},
            )
        self._path_map: list[tuple[Path, Path]] = []
        self._reverse_path_map: list[tuple[Path, Path]] = []
        self.opened_as_link: bool = False
        self._linked: dict[
            LinkedKind | None,
            tuple[tuple[DatasetLink, ...], tuple[LinkedDataset, ...]],
        ] = {}
        self._unreachable: dict[LinkedKind | None, tuple[DatasetLink, ...]] = {}
        self._warned_unreachable: set[str] = set()
        # The links found broken while :meth:`_broken_links_offline` is open, by id,
        # each with its error. ``None`` outside it, where opening one raises.
        self._broken_links: dict[str, Exception] | None = None
        # The ids of those that a message of the running report already names.
        self._listed_links: set[str] = set()
        self._media_rows: dict[str, tuple[_MediaRowsKey, MediaRows]] = {}
        self._rate_media: tuple[_RateMediaKey, _RateMedia] | None = None

    def __repr__(self) -> str:
        return f"Dataset(manifest_path={self.manifest_path!r}, name={self.name!r})"

    # ---- Manifest fields ----

    @property
    def name(self) -> str:
        """What the dataset is called."""
        return self.manifest.name

    @name.setter
    def name(self, value: str) -> None:
        self.manifest.name = value

    @property
    def version(self) -> str:
        """The dataset's own version string, for whoever curates it."""
        return self.manifest.version

    @version.setter
    def version(self, value: str) -> None:
        self.manifest.version = value

    @property
    def uuid(self) -> str | None:
        """Minted once at creation and never rewritten."""
        return self.manifest.uuid

    @property
    def created_at(self) -> str | None:
        """When the manifest was first written, ISO-8601 UTC."""
        return self.manifest.created_at

    @property
    def roots(self) -> dict[str, str]:
        """The declared roots, live.

        Mutating the returned mapping edits the manifest, which is deliberate:
        callers across the toolkit assign into ``ds.roots[key]`` directly, and
        handing back a copy would swallow the edit rather than report it.
        Persisting the change is still :meth:`save`'s job.
        """
        return self.manifest.roots

    @roots.setter
    def roots(self, value: dict[str, str]) -> None:
        self.manifest.roots = value

    @property
    def meta(self) -> dict[str, JsonValue]:
        """Structured per-subsystem metadata, live. See :attr:`roots`."""
        return self.manifest.meta

    @meta.setter
    def meta(self, value: dict[str, JsonValue]) -> None:
        self.manifest.meta = value

    def meta_section(self, key: str) -> dict[str, JsonValue]:
        """The nested mapping ``meta[key]``, creating it if absent.

        ``meta`` is deliberately open-ended, so a value read out of it is
        anything JSON can hold. The two shapes mosaic actually stores there are a
        nested section and a number, and these two accessors are where that gets
        checked -- once, rather than at each of the call sites that would
        otherwise index into an unknown.

        A key holding something that is *not* a mapping is replaced by an empty
        one. The alternative is raising deep inside a converter over a manifest
        somebody hand-edited, which helps nobody: the section is metadata about
        derived files, and the converter is about to rewrite it anyway.
        """
        section = self.meta.get(key)
        if not isinstance(section, dict):
            section = {}
            self.meta[key] = section
        return section

    @overload
    def meta_float(self, key: str) -> float | None: ...

    @overload
    def meta_float(self, key: str, default: float) -> float: ...

    def meta_float(self, key: str, default: float | None = None) -> float | None:
        """``meta[key]`` as a number, or *default* when it is absent or is not one.

        Overloaded so a caller supplying a fallback gets a ``float`` rather than
        an optional one, and does not have to re-handle a ``None`` it already
        ruled out.

        ``bool`` is excluded: ``isinstance(True, int)`` is true, and a stray
        ``fps_default: true`` becoming 1.0 frames per second is worse than
        falling back to the default.
        """
        value = self.meta.get(key)
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)):
            return float(value)
        return default

    @property
    def sources(self) -> ScanSources:
        """The declared scan sources. Change them through the scan-source methods."""
        return self.manifest.sources

    # ---- Notes and typed tags ----

    @property
    def notes(self) -> str:
        """Free text that travels with the dataset."""
        return self.manifest.notes

    def set_notes(self, text: str, *, save: bool = True) -> None:
        """Replace the dataset's notes.

        Raises:
            ValueError: If *text* is longer than the manifest allows. Long prose
                belongs in a file the dataset references, not in the manifest
                every reader parses.
        """
        self._adopt_manifest({"notes": text})
        if save:
            self.save()

    @property
    def tags(self) -> tuple[DatasetTag, ...]:
        """The dataset's typed tags, ordered as they are written.

        These describe the *dataset*. The per-sequence tags that group sequences
        for analysis are a different thing, owned by mosaic-api.
        """
        return self.manifest.ordered_tags()

    def tag(self, name: str) -> DatasetTag | None:
        """The tag called *name*, matched case-insensitively, or ``None``."""
        return self.manifest.tag(name)

    def has_tag(self, name: str) -> bool:
        """Whether *name* is attached. The question a ``label`` tag answers."""
        return self.manifest.tag(name) is not None

    def tag_value(self, name: str) -> TypedAttributeValue:
        """The value of tag *name*, or ``None`` if it is absent or is a label."""
        found = self.manifest.tag(name)
        return None if found is None else found.value

    @property
    def continuous_groups(self) -> tuple[str, ...]:
        """Groups whose sequences are time divisions of one recording."""
        return self.manifest.continuous_groups

    def is_continuous_group(self, group: str) -> bool:
        """Whether *group*'s sequences divide one recording. See the manifest."""
        return self.manifest.is_continuous_group(group)

    def recording_kind(self, group: str) -> RecordingKind:
        """Return whether an entry of *group* belongs to a divided recording."""
        return recording_kind(self.manifest.continuous_groups, group)

    def recording_of(self, group: str, sequence: str) -> RecordingKey:
        """Return the key of the recording that ``(group, sequence)`` belongs to.

        ``(group, "")`` for a sequence of a continuous group, and the entry's
        own pair otherwise. See :mod:`mosaic.core.recording`.
        """
        return recording_of(self.manifest.continuous_groups, group, sequence)

    def entry_key_collision(
        self, written: Iterable[Entry], existing: Iterable[Entry]
    ) -> str | None:
        """Return why a new entry of *written* cannot be indexed beside *existing*.

        A new entry may not share its key with another entry
        (:func:`~mosaic.core.entry.entry_key_collision`), and an undivided one may
        not take the name of a continuous group
        (:func:`~mosaic.core.recording.recording_name_collision`). An entry of
        *existing* is not new.

        Returns:
            The reason, or ``None`` when every new entry may be written.
        """
        held = set(existing)
        batch = list(written)
        return entry_key_collision(batch, held) or recording_name_collision(
            self.manifest.continuous_groups, batch, held
        )

    def refuse_entry_key_collision(
        self, written: Iterable[Entry], existing: Iterable[Entry]
    ) -> None:
        """Refuse the collision that :meth:`entry_key_collision` reports.

        Raises:
            EntryKeyCollisionError: Naming the new entry and what it collides with.
        """
        reason = self.entry_key_collision(written, existing)
        if reason is not None:
            raise EntryKeyCollisionError(reason)

    def recordings(
        self,
        entries: Iterable[Entry] | None = None,
        *,
        order_facts: Mapping[Entry, OrderFacts] | None = None,
    ) -> tuple[Recording, ...]:
        """Return every recording that *entries* make up, sorted by key.

        Args:
            entries: The entries to group. ``None`` reads the media index and the
                tracks index and takes every entry either names.
            order_facts: What places each member in its recording. ``None``
                orders members by a natural sort on their names. The tracks
                frame extents of a pinned run order a hand-declared group:
                ``facts_from_frame_extents(read_frame_extents(ds, run_id))``.
        """
        universe = self.recording_entries() if entries is None else entries
        return recordings(self.manifest.continuous_groups, universe, order_facts)

    def recording_members(
        self,
        key: RecordingKey,
        entries: Iterable[Entry] | None = None,
        *,
        order_facts: Mapping[Entry, OrderFacts] | None = None,
    ) -> tuple[Entry, ...]:
        """Return the members of the recording that *key* names, in recording order.

        An undivided recording has its one entry. A divided one has every entry
        of its group among *entries*, ordered as :meth:`recordings` orders them.
        A key that names no recording has no members: ``(G, "")`` for an
        undeclared group, or ``(G, "s")`` for a declared one.

        Args:
            key: The recording.
            entries: The entries to find a divided recording's members among.
                ``None`` reads the media index and the tracks index and takes
                every entry either names.
            order_facts: What places each member in its recording, as for
                :meth:`recordings`.
        """
        if self.recording_kind(key.group) == "undivided":
            return ((key.group, key.sequence),) if key.sequence else ()
        if key.sequence:
            return ()
        universe = self.recording_entries() if entries is None else entries
        group_entries = (entry for entry in universe if entry[0] == key.group)
        return order_members(group_entries, order_facts or {})

    def recording_entries(self) -> set[Entry]:
        """Return every entry that the media index or the tracks index names.

        These are the entries that :meth:`recordings` groups, a media-only entry
        among them. Media entries are named as media resolution names them.
        """
        universe = root_index_entries(self, "tracks")
        # Named as media resolution names them, once the index contains a row.
        if media_index_entries(self):
            universe |= self.media_entries()
        return universe

    def recording_named(self, name: str) -> RecordingKey:
        """Return the key of the recording that :meth:`recordings` names *name*.

        A divided recording is named by its continuous group, and an undivided
        one by its entry token, ``group:sequence`` or the bare sequence.

        Raises:
            ValueError: If no recording of the media or tracks index has the name.
        """
        for found in self.recordings():
            if found.name == name:
                return found.key
        message = (
            f"no recording of the media or tracks index is named {name!r}. "
            "'mosaic describe --json' lists them."
        )
        raise ValueError(message)

    def set_arena_layout(
        self,
        layout: ArenaLayout,
        *,
        group: str,
        sequence: str = "",
        camera: str = "",
    ) -> Path:
        """Declare *layout* as the arenas of a recording, replacing its layout.

        A divided recording is named by its continuous group with an empty
        *sequence*, and an undivided one by its entry. The layout applies to
        *camera*, or to every camera when it is ``""``. It is
        :meth:`set_arena_layouts` with one key.

        Args:
            layout: The arenas.
            group: The recording's group.
            sequence: The undivided recording's sequence, ``""`` for a divided
                recording.
            camera: The camera whose pixels the layout names, ``""`` for every
                camera.

        Returns:
            The layout's file.

        Raises:
            ValueError: If the key names no recording of the media or tracks
                index, is a divided recording's sequence (reserved for a
                per-sequence override), or holds a name that cannot be one
                path component.
            ArenaIndexError: If another key's layout has the key's file name.
        """
        (path,) = self.set_arena_layouts(layout, [ArenaKey(group, sequence, camera)])
        return path

    def set_arena_layouts(
        self, layout: ArenaLayout, keys: Sequence[ArenaKey]
    ) -> tuple[Path, ...]:
        """Declare *layout* under each of *keys*, replacing the layout each had.

        Each key is as in :meth:`set_arena_layout`. Every key is checked before
        a file or an index row is written, so a refused batch writes nothing.
        The arenas index is written under one hold of its lock, and each layout
        file under the lock of that file.

        Args:
            layout: The arenas, one copy of which is written for each key.
            keys: The keys to declare it under, none named twice.

        Returns:
            Each key's layout file, in the order of *keys*.

        Raises:
            ValueError: If *keys* is empty or names a key twice, or a key
                names no recording of the media or tracks index, is a divided
                recording's sequence (reserved for a per-sequence override),
                or holds a name that cannot be one path component.
            ArenaIndexError: If another key's layout, in the index or in
                *keys*, has a key's file name.
        """
        if not keys:
            message = "name at least one key to declare the layout under."
            raise ValueError(message)
        repeated = sorted({key for key in keys if keys.count(key) > 1})
        if repeated:
            message = f"the keys {repeated} are named twice."
            raise ValueError(message)
        recordings = {self.recording_of(*entry) for entry in self.recording_entries()}
        for key in keys:
            self._check_arena_key(key, recordings)
        return write_arena_layouts(self, keys, layout)

    def _check_arena_key(self, key: ArenaKey, recordings: set[RecordingKey]) -> None:
        """Raise ``ValueError`` unless *key* names a recording among *recordings*."""
        _check_camera_name(key.camera)
        if key.sequence and self.recording_kind(key.group) == "divided":
            message = (
                f"({key.group!r}, {key.sequence!r}) is a sequence of the divided "
                f"recording {key.group!r}. A layout is declared once per recording: "
                "set it with an empty sequence."
            )
            raise ValueError(message)
        self._check_recording_key(key.recording, recordings)

    def _check_recording_key(
        self, key: RecordingKey, known: Collection[RecordingKey]
    ) -> None:
        """Raise ``ValueError`` unless *key* is one of *known*.

        A key without a sequence names a continuous recording.
        """
        for value, column in ((key.group, "group"), (key.sequence, "sequence")):
            _ = validate_entry_name(value, column)
        if not key.sequence and self.recording_kind(key.group) != "divided":
            message = (
                f"group {key.group!r} is not a continuous group, so it names no "
                "divided recording. Name an undivided recording by its "
                "sequence too."
            )
            raise ValueError(message)
        if key not in known:
            message = (
                f"no entry of the media or tracks index belongs to the recording "
                f"{recording_name(key)!r}. Index its media first."
            )
            raise ValueError(message)

    def arena_layouts(self) -> dict[ArenaKey, DeclaredLayout]:
        """Return every declared arena layout by its key. Writes nothing.

        Raises:
            ArenaIndexError: If the arenas index declares a key twice, or a
                layout's file disagrees with its recorded digest.
        """
        return read_arena_layouts(self)

    def arena_layout(
        self, group: str, sequence: str, camera: str = ""
    ) -> DeclaredLayout | None:
        """Return the arena layout of one entry and camera, ``None`` without one.

        The entry's own key is tried, then its recording's, under *camera* and
        then under camera ``""`` (:func:`~mosaic.core.arenas.layout_lookup_order`).
        A row keyed by a group that is not continuous names no recording and is
        skipped. Writes nothing.

        Args:
            group: The entry's group.
            sequence: The entry's sequence.
            camera: The camera whose pixels are looked up.

        Raises:
            ArenaIndexError: If the arenas index declares a key twice, or the
                file of the row found disagrees with its recorded digest.
        """
        rows = read_arena_index_rows(self)
        row = entry_arena_row(self, (group, sequence), {camera}, rows)
        return None if row is None else read_declared_layout(self, row)

    def set_calibration(
        self,
        system: CameraSystem,
        recordings: Iterable[RecordingKey],
        *,
        dry_run: bool = False,
    ) -> tuple[CalibrationReport, ...]:
        """Store the camera calibration *system* under each of *recordings*.

        This is the calibration of a camera rig, its intrinsics and poses, not
        the centimeters per pixel of :meth:`set_media_calibration`. Each
        recording takes one file per camera. It replaces the calibration that
        the recording had, and a camera that the new system lacks is removed.

        A recording is named by its key: a continuous group with an empty
        sequence, an undivided entry, or a sequence of a continuous recording,
        whose calibration that sequence then uses instead of the recording's.
        Each camera takes the image size of its videos, which the calibration
        file must match when it states one. Every check runs, over all
        recordings, before the first write.

        Args:
            system: The cameras in ``mosaic_world_v1``, with the names that they
                have in the media index.
            recordings: The recordings, none named twice.
            dry_run: Check and report, and write nothing.

        Returns:
            One report per recording, in the order of *recordings*.

        Raises:
            ValueError: No recording or one twice, a system that is not in
                ``mosaic_world_v1``, a moving camera, an unusable camera name,
                a key that names no indexed recording or sequence, a camera
                that the recording's media lack, or videos without one measured
                size per camera.
            CalibrationMismatch: A camera's image size differs from that of its
                videos.
            CameraIndexError: Two keys have one file name, or another root has
                the directory of the ``cameras`` root.
        """
        keys = tuple(recordings)
        for camera in system.cameras:
            _check_camera_name(camera)
        entries = self.recording_entries()
        # An entry of a continuous group is a key too, beside its recording's.
        known = {self.recording_of(*entry) for entry in entries}
        known.update(RecordingKey(*entry) for entry in entries)
        for key in keys:
            self._check_recording_key(key, known)
        return store_calibration(self, system, keys, dry_run=dry_run)

    def calibration(self, group: str, sequence: str) -> CameraSystem | None:
        """Return the calibrated cameras of one entry, ``None`` without one.

        The cameras are those stored under the entry, and those stored under its
        continuous recording that the entry's media have. An entry without media
        rows and without a calibration of its own takes all of the recording's.
        Writes nothing.

        Args:
            group: The entry's group.
            sequence: The entry's sequence.

        Returns:
            The cameras in ``mosaic_world_v1`` with their record.

        Raises:
            CameraIndexError: A file is missing, unreadable or differs from its
                row, or the stored rig is incomplete: set the calibration again,
                unless the message says that the system refused to open the file.
                Also raised while another root has the directory of the
                ``cameras`` root, whose calibrations are then unknown.
            CalibrationMismatch: The cameras belong to more than one rig.
        """
        return read_entry_calibration(self, group, sequence)

    def calibrations(self) -> tuple[StoredCalibration, ...]:
        """Return every stored camera calibration by key and camera. Writes nothing.

        Raises:
            CameraIndexError: A file is missing, unreadable or differs from its
                row, or another root has the directory of the ``cameras`` root.
        """
        return read_calibrations(self)

    def _indexed_entries(self) -> set[Entry]:
        """Return every entry of the media, tracks_raw, tracks and labels indexes."""
        return (
            media_index_entries(self)
            | root_index_entries(self, "tracks_raw")
            | self._tracks_and_labels_entries()
        )

    def _tracks_and_labels_entries(self) -> set[Entry]:
        """Return every entry of the tracks and labels indexes."""
        found = root_index_entries(self, "tracks")
        for kind in label_kinds(self):
            found |= index_entries(labels_index_path(self, kind))
        return found

    def _entries_beside_media_write(
        self,
        written: set[Entry],
        committed: Iterable[Mapping[str, object]],
        preserved: Iterable[Mapping[str, object]],
    ) -> set[Entry]:
        """Return the entries whose keys a replacing media write must not reuse."""
        return entries_kept_beside(
            written,
            committed,
            preserved,
            held_elsewhere=self._indexed_entries_beside_media(),
        )

    def _entries_beside_tracks_raw_write(
        self,
        written: set[Entry],
        committed: Iterable[Mapping[str, object]],
        preserved: Iterable[Mapping[str, object]],
    ) -> set[Entry]:
        """Return the entries whose keys a replacing tracks_raw write must not reuse."""
        media = media_index_entries(self)
        held_elsewhere = media | self._tracks_and_labels_entries()
        return media | entries_kept_beside(
            written, committed, preserved, held_elsewhere=held_elsewhere
        )

    def measure_frame_extents(self, *, dry_run: bool = False) -> "pd.DataFrame":
        """Record the frame extent of every tracks row that lacks one.

        A dataset converted before the extent was recorded reads blank, and an
        ``overlap_frames`` run refuses a continuous group with a blank extent. Run
        this once to make such a dataset eligible.
        Returns the rows filled, with their measured values.
        """
        return backfill_frame_extents(self, dry_run=dry_run)

    def measure_pair_frames(self, *, dry_run: bool = False) -> "pd.DataFrame":
        """Record the pair frames and ids per frame of every tracks row that lacks them.

        Reads the ``frame`` and ``id`` columns of each such table. A table with no
        ``id`` column records ``none`` and is not opened again.
        Returns the rows filled, with their measured values. See
        :func:`backfill_pair_frames`.
        """
        return backfill_pair_frames(self, dry_run=dry_run)

    def measure_table_digests(self, *, dry_run: bool = False) -> "pd.DataFrame":
        """Record the digest of the values of every tracks table whose row lacks one.

        **Decodes every column of each such table**, so it takes longer than the
        other measurements. A row that holds a digest is left as it is. Returns
        the rows filled, with their digests. See :func:`backfill_table_digests`.
        """
        return backfill_table_digests(self, dry_run=dry_run)

    def measure_media_frames(self, *, dry_run: bool = False) -> "CellBackfill":
        """Rewrite every row's count of frames the tool should have read.

        The media side of the comparison that :meth:`frame_axis_mismatches`
        makes, for tables already on disk. A tracker re-bridges such a table
        without re-tracking (a republish) only while its output is kept. A row
        is rewritten by the rule its producer records it by: a count where the
        run read the whole entry, and a blank where it read less on purpose or no
        media at all. A row whose run cannot be established keeps its value,
        which the result reports in ``not_established``. So does a tracker row in
        a process that has not called ``mosaic.tracking.register_ops``, which the
        result reports in ``unregistered``. See :func:`backfill_media_frames`.
        """
        return backfill_media_frames(self, dry_run=dry_run)

    def measure_frames_read(self, *, dry_run: bool = False) -> "CellBackfill":
        """Rewrite every row's count of frames the tool read.

        The tool's side of the comparison that :meth:`frame_axis_mismatches`
        makes, from what each run left on disk (:func:`backfill_frames_read`). A
        conversion's count is read from its source by its converter, so its cell
        is filled when blank and rewritten when the source now holds another
        count. A converter that records none has its cell cleared. A
        row whose run left nothing that tells keeps its value, and so does a
        conversion whose source is missing. So does a tracker row in a process
        that has not called ``mosaic.tracking.register_ops``, which the result
        reports in ``unregistered``.
        """
        return backfill_frames_read(self, dry_run=dry_run)

    def measure_known_tail_loss(self, *, dry_run: bool = False) -> "CellBackfill":
        """Rewrite every row's known loss at the end of the file its tool read.

        A shortfall within it counts as a known tail loss rather than a mismatch
        (:func:`backfill_known_tail_loss`). A row keeps its value when its file
        cannot be found or its header read, or its media has changed since the
        run. So does a tracker row in a process that has not called
        ``mosaic.tracking.register_ops``, which the result reports in
        ``unregistered``.
        """
        return backfill_known_tail_loss(self, dry_run=dry_run)

    def frame_axis_mismatches(
        self, run_id: str | None = None
    ) -> "tuple[FrameAxisMismatch, ...]":
        """Tracks tables whose tool's frame count differs from their media's.

        A shortfall within a known tail loss is left out
        (:meth:`frame_tail_shortfalls`).

        One record per disagreeing table, naming its variant as well as its
        entry, from what the index already records -- a table measured on
        neither side is absent rather than reported as agreeing. See
        :func:`~mosaic.core.pipeline.tracks_index.frame_axis_mismatches`.
        """
        return frame_axis_mismatches(self, run_id)

    def frame_tail_shortfalls(
        self, run_id: str | None = None
    ) -> "tuple[FrameTailShortfall, ...]":
        """Tracks tables whose tool read short by no more than its producer declares.

        The shortfalls that :meth:`frame_axis_mismatches` leaves out, as a known
        loss at the end of a file. See
        :func:`~mosaic.core.pipeline.tracks_index.frame_tail_shortfalls`.
        """
        return frame_tail_shortfalls(self, run_id)

    def set_continuous_groups(
        self, groups: Iterable[str], *, save: bool = True
    ) -> None:
        """Declare which groups are each one recording divided into sequences.

        The list replaces the declared one. Each name must already be the group
        of an indexed entry. A manifest declaring a name refused here still
        loads.

        A recording whose store the media index divides stays declared: its
        division rows place its sequences.

        Raises:
            ValueError: If a name is empty or repeated, contains ``__`` or
                ``:``, is the name of a sequence in the empty group, or is the
                group of no entry in the media, tracks_raw, tracks or labels
                indexes, or if the list leaves out a recording whose store the
                media index divides.
        """
        named = tuple(str(group) for group in groups)
        seen: set[str] = set()
        for name in named:
            if not name:
                msg = (
                    "continuous_groups names the empty group. A continuous group "
                    "names the recording that its sequences divide."
                )
                raise ValueError(msg)
            if name in seen:
                msg = f"continuous_groups lists {name!r} more than once."
                raise ValueError(msg)
            seen.add(name)
        indexed = self._indexed_entries()
        groups_held = {group for group, _ in indexed}
        empty_group_keys = {
            to_safe_name(sequence) for group, sequence in indexed if not group
        }
        for name in named:
            for separator in ("__", ":"):
                if separator in name:
                    msg = (
                        f"continuous group {name!r} contains {separator!r}, which "
                        "joins a group to a sequence in an entry key or token. "
                        "Rename the group."
                    )
                    raise ValueError(msg)
            if to_safe_name(name) in empty_group_keys:
                msg = (
                    f"continuous group {name!r} has the name of the empty-group "
                    f"sequence {name!r}, and the two recordings would share one "
                    "name. Rename one of them."
                )
                raise ValueError(msg)
            if name not in groups_held:
                msg = (
                    f"continuous group {name!r} is the group of no entry in the "
                    "media, tracks_raw, tracks or labels indexes. Index its "
                    "sequences first."
                )
                raise ValueError(msg)
        dropped = sorted(self._divided_groups() - set(named))
        if dropped:
            msg = (
                f"continuous_groups leaves out {dropped}, whose stores the media "
                "index divides. Their division rows place their sequences on "
                "one frame axis."
            )
            raise ValueError(msg)
        self._declare_continuous_groups(named, save=save)

    def _divided_groups(self) -> set[str]:
        """The groups of the originals index's division rows."""
        return _division_groups(self.read_media_index())

    def _declare_continuous_groups(
        self, groups: tuple[str, ...], *, save: bool = True
    ) -> None:
        """Record *groups* as the continuous groups under the manifest rules alone.

        Raises:
            ValueError: If a name is empty or repeated.
        """
        self._adopt_manifest({"continuous_groups": groups})
        if save:
            self.save()

    @property
    def splits(self) -> dict[str, SplitRole]:
        """The role of each named group in a held-out protocol, as a copy.

        See :mod:`mosaic.core.splits` for reading one group's role.
        """
        return dict(self.manifest.splits)

    def set_splits(self, role: SplitRole, groups: Iterable[str]) -> None:
        """Give each of *groups* the role *role*, replacing any role it had.

        The manifest is re-read and written under its lock, so two operators
        changing roles at once both land.

        Raises:
            ValueError: If *role* is not ``train``, ``test`` or ``sealed``, or a
                group name is empty. The manifest is left as it was.
        """
        named = [str(group) for group in groups]

        def assign(manifest: DatasetManifest) -> None:
            merged: dict[str, SplitRole] = {
                **manifest.splits,
                **dict.fromkeys(named, role),
            }
            _check_manifest(manifest.model_copy(update={"splits": merged}))
            manifest.splits = merged

        self.mutate_manifest(assign)

    def remove_splits(self, groups: Iterable[str]) -> list[str]:
        """Drop the role of each of *groups*. Returns the groups that had one.

        Takes the same lock as :meth:`set_splits`. A group with no role is
        skipped rather than refused, so removing twice is the same as once.
        """
        named = [str(group) for group in groups]
        removed: list[str] = []

        def drop(manifest: DatasetManifest) -> None:
            removed.clear()
            kept = dict(manifest.splits)
            for group in named:
                if kept.pop(group, None) is not None:
                    removed.append(group)
            manifest.splits = kept

        self.mutate_manifest(drop)
        return removed

    def define_tag(self, tag: DatasetTag, *, save: bool = True) -> None:
        """Declare *tag*, replacing any existing one of the same name.

        Redefining re-validates the value against the new constraints and raises
        if it no longer fits. That is the whole of what mosaic-api's narrowing
        machinery does, one row wide: here there is exactly one holder, so there
        are no other assignments for a constraint change to invalidate.
        """
        others = [
            existing
            for existing in self.manifest.tags
            if existing.name.casefold() != tag.name.casefold()
        ]
        self._adopt_manifest({"tags": (*others, tag)})
        if save:
            self.save()

    def set_tag_value(
        self, name: str, value: TypedAttributeValue, *, save: bool = True
    ) -> None:
        """Set the value of an already-defined tag, keeping its declared type.

        Raises:
            KeyError: If no tag of that name is defined. Defining and valuing are
                separate because a value alone cannot say what type it is, and
                guessing one would let ``"12"`` and ``12`` mean different things
                on different days.
            ValueError: If *value* does not satisfy the tag's constraints.
        """
        found = self.manifest.tag(name)
        if found is None:
            declared = sorted(existing.name for existing in self.manifest.tags)
            msg = f"no tag named {name!r}; defined: {declared or 'none'}"
            raise KeyError(msg)
        # Rebuilt rather than copied with an update: ``model_copy`` does not run
        # validators, so an off-vocabulary value would only be caught later by
        # the whole-manifest check, which reports it by list position instead of
        # by name.
        replacement = DatasetTag(
            name=found.name,
            type=found.type,
            type_constraints=dict(found.type_constraints),
            value=value,
            description=found.description,
            display_order=found.display_order,
        )
        self.define_tag(replacement, save=save)

    def remove_tag(self, name: str, *, save: bool = True) -> bool:
        """Drop the tag called *name*. Returns whether one was there."""
        remaining = [
            existing
            for existing in self.manifest.tags
            if existing.name.casefold() != name.casefold()
        ]
        if len(remaining) == len(self.manifest.tags):
            return False
        self.manifest = self.manifest.model_copy(update={"tags": tuple(remaining)})
        if save:
            self.save()
        return True

    def _adopt_manifest(self, update: Mapping[str, object]) -> None:
        """Replace the fields named in *update* once the manifest they make is valid.

        A refused manifest is not held. A later :meth:`save` therefore cannot
        write it.

        Raises:
            ValueError: If the manifest with *update* applied fails validation.
        """
        candidate = self.manifest.model_copy(update=dict(update))
        _check_manifest(candidate)
        self.manifest = candidate

    def mutate_manifest(self, change: Callable[[DatasetManifest], None]) -> None:
        """Re-read the manifest, apply *change*, and write it back under a lock.

        The read-modify-write seam, for anything editing a manifest another
        process may also be editing -- mosaic-api setting notes while a CLI
        declares a source, say. :meth:`save` writes the file whole and
        atomically, so without the lock the loser of a race is not a merged file
        but a silently discarded one.

        *change* is handed the freshly read manifest and mutates it in place.
        Whatever this dataset held is replaced by the result, so the in-memory
        copy and the file agree afterwards.

        Raises:
            IndexLockUnsupported: The manifest is on a CIFS mount whose client
                caches. The refusal comes before the dataset lock, so nothing is
                created.
        """
        refuse_caching_mount(self.manifest_path.parent)
        with shared_dataset_lock(
            self.base_dir, purpose=f"write of {self.manifest_path.name}"
        ):
            with index_lock(self.manifest_path):
                current = (
                    read_manifest(self.manifest_path)
                    if self.manifest_path.exists()
                    else self.manifest
                )
                change(current)
                self.manifest = current
                self._ensure_roots()
                write_manifest(self.manifest_path, current)

    def declare_source_tracks(self) -> None:
        """Raise the manifest to the version of tracks without a stored table.

        That is ``SOURCE_TRACKS_MANIFEST_VERSION``, which older code refuses to
        open. It is called before a conversion leaves a table unstored, and
        again by a conversion that finds such rows, because a :meth:`save` in
        another process can lose a raise. A file that declares the version
        already is not written, so several processes may call this, on a caching
        mount too.

        Raises:
            IndexLockUnsupported: The version has to be raised, and the manifest
                is on a mount that refuses the write, such as a CIFS mount whose
                client caches.
            ManifestVersionError: If the manifest is newer than this mosaic.
        """
        declared = declared_manifest_version(self.manifest_path)
        if declared is not None and declared >= SOURCE_TRACKS_MANIFEST_VERSION:
            return

        def raise_version(manifest: DatasetManifest) -> None:
            manifest.manifest_version = max(
                manifest.manifest_version, SOURCE_TRACKS_MANIFEST_VERSION
            )

        try:
            self.mutate_manifest(raise_version)
        except IndexLockUnsupported as exc:
            msg = (
                f"{exc} The manifest has to be at version "
                f"{SOURCE_TRACKS_MANIFEST_VERSION} before a table is left "
                "unstored. Convert once from another mount, which raises it."
            )
            raise IndexLockUnsupported(msg) from exc

    # ---- Linked datasets ----

    @property
    def links(self) -> tuple[DatasetLink, ...]:
        """The datasets whose derived data this one may read, in lookup order."""
        return self.manifest.links

    def add_link(self, link: DatasetLink, *, save: bool = True) -> DatasetLink:
        """Declare *link* and persist the manifest. Returns the link as stored.

        The target is opened once, here, so a link that names nothing fails at
        the gesture that made it and not at the first read that needs it. A link
        declared without a ``uuid`` records the target's, so that the linked
        dataset moving and a different dataset taking its place are told apart
        from then on.

        Args:
            link: The link to declare.
            save: Write the manifest. Pass ``False`` to batch several changes.

        Raises:
            ValueError: If the id is taken, the link points at this dataset by
                path or by ``uuid``, or another link already records the
                target's ``uuid``.
            FileNotFoundError: If no manifest is at the linked path.
            LinkMismatchError: If *link* names a ``uuid`` the target does not
                carry.
        """
        if any(existing.id == link.id for existing in self.manifest.links):
            msg = f"a link named {link.id!r} is already declared"
            raise ValueError(msg)
        target = self._open_link(link)
        target_uuid = link.uuid or (target.uuid or "")
        if target.manifest_path.resolve() == self.manifest_path.resolve() or (
            target_uuid and target_uuid == self.uuid
        ):
            msg = (
                f"link {link.id!r} points at this dataset; a dataset cannot link itself"
            )
            raise ValueError(msg)
        for existing in self.manifest.links:
            if target_uuid and existing.uuid == target_uuid:
                msg = (
                    f"dataset {target_uuid} is already linked as {existing.id!r}; "
                    f"a second link ({link.id!r}) would repeat every lookup"
                )
                raise ValueError(msg)
        stored = link.model_copy(
            update={
                "uuid": target_uuid,
                "added_at": link.added_at or now_stamp(),
            }
        )
        self._adopt_manifest({"links": (*self.manifest.links, stored)})
        if save:
            self.save()
        return stored

    def remove_link(self, link_id: str, *, save: bool = True) -> bool:
        """Drop the link called *link_id*. Returns whether one was there.

        Nothing on disk changes. A run that named a model by run identifier
        keeps the identifier; it stops resolving here until a link, or a copy of
        the model in this dataset's own ``models/``, provides it again.
        """
        remaining = tuple(
            existing for existing in self.manifest.links if existing.id != link_id
        )
        if len(remaining) == len(self.manifest.links):
            return False
        self.manifest = self.manifest.model_copy(update={"links": remaining})
        if save:
            self.save()
        return True

    def lookup_order(
        self, kind: LinkedKind | None = None, *, fresh: bool = False
    ) -> tuple[LinkedDataset, ...]:
        """This dataset, then each reachable linked dataset in declaration order.

        One level deep: a dataset opened here through a link answers its own
        :meth:`lookup_order` with itself alone, so a lookup reads only datasets
        this manifest names and ends after one pass over them. Two datasets that
        link each other each read the other's own data.

        With *kind*, a link that does not provide it is dropped before it is
        opened. Without one, every link is opened.

        A link that raises any ``OSError`` on opening is skipped, the tolerance a
        source on an unmounted share gets, because a dataset must stay usable
        while a linked dataset is offline. A warning names it on stderr once
        while it stays away; once it opens again, a later outage warns again.
        :meth:`unreachable_links` returns the links the last call skipped. A
        reachable target carrying the wrong ``uuid`` is not tolerated: that is a
        different dataset, not an absent one.

        The opened set is kept for the next call only when every link opened, so
        a linked dataset that was offline is looked for again and found once it
        is back. A *fresh* lookup opens every link again and replaces the kept
        set, for a caller that must know a link is reachable now rather than when
        it was last opened.

        Args:
            kind: The kind of derived data looked up, or ``None`` for every
                link.
            fresh: Whether to open the links again instead of answering from
                the kept set.

        Returns:
            The reading dataset first, with ``link`` ``None``, then one entry per
            reachable link.

        Raises:
            LinkMismatchError: If a link's recorded ``uuid`` disagrees with the
                dataset found at its path.
        """
        itself = LinkedDataset(link=None, dataset=self)
        if self.opened_as_link:
            return (itself,)
        links = tuple(
            link
            for link in self.manifest.links
            if kind is None or kind in link.provides
        )
        cached = self._linked.get(kind)
        if not fresh and cached is not None and cached[0] == links:
            return cached[1]
        opened: list[LinkedDataset] = [itself]
        skipped: list[DatasetLink] = []
        for link in links:
            try:
                target = self._open_link(link)
                if self._broken_links is not None:
                    self._refuse_rootless(link, target)
            except OSError:
                skipped.append(link)
                self._warn_unreachable(link)
                continue
            except UNUSABLE_LINK_ERRORS as exc:
                if self._broken_links is None:
                    raise
                skipped.append(link)
                self._broken_links[link.id] = exc
                continue
            self._warned_unreachable.discard(link.id)
            opened.append(LinkedDataset(link=link, dataset=target))
        found = tuple(opened)
        self._unreachable[kind] = tuple(skipped)
        if skipped:
            _ = self._linked.pop(kind, None)
        else:
            self._linked[kind] = (links, found)
        return found

    def _refuse_rootless(self, link: DatasetLink, target: Dataset) -> None:
        """Refuse a *target* whose manifest declares no root, as an empty one does.

        A manifest may lack single roots, and a link provides every kind unless it
        names fewer, so one root is enough.

        Raises:
            ValueError: If no root of *target* is set.
        """
        if not any(target.roots.values()):
            msg = (
                f"the manifest at {target.manifest_path} declares no root, so it "
                f"holds none of the {', '.join(link.provides)} that the link provides"
            )
            raise ValueError(msg)

    @contextmanager
    def _broken_links_offline(self) -> Iterator[dict[str, Exception]]:
        """Count a link whose manifest cannot be used as an unreachable one.

        For ``reconcile``, which lists such a link and goes on. A lookup made
        while this is open skips the link instead of raising.

        Yields:
            The error of each link skipped this way so far, by link id.
        """
        broken: dict[str, Exception] = {}
        self._broken_links = broken
        self._listed_links.clear()
        # A link opened before was not checked for what counts as broken here.
        self._linked.clear()
        try:
            yield broken
        finally:
            self._broken_links = None

    def broken_links(self) -> Mapping[str, Exception]:
        """The error of each link that a lookup skipped as broken, by link id.

        Empty unless a ``reconcile`` is running.
        """
        return self._broken_links or {}

    def note_listed_link(self, link_id: str) -> None:
        """Record that a message of the running report names the link *link_id*."""
        self._listed_links.add(link_id)

    def unreachable_links(
        self, kind: LinkedKind | None = None
    ) -> tuple[DatasetLink, ...]:
        """The links that the last :meth:`lookup_order` of *kind* skipped.

        Args:
            kind: The kind the lookup was made for, or ``None`` for the lookup
                over every link.

        Returns:
            The links skipped as unreachable, in declaration order. Empty before
            a lookup of *kind* runs, and for a dataset with ``opened_as_link``
            set, which opens no link.
        """
        return self._unreachable.get(kind, ())

    def fresh_unreachable_links(self, kind: LinkedKind) -> tuple[DatasetLink, ...]:
        """The links providing *kind* that a lookup made now cannot open.

        The links are opened again rather than taken from an earlier lookup,
        because a link that opened for an earlier read may be offline by now.
        The lookup it makes is the one :meth:`unreachable_links` reports from.

        Args:
            kind: The kind whose links are opened.

        Returns:
            The links skipped as unreachable, in declaration order.
        """
        _ = self.lookup_order(kind, fresh=True)
        return self.unreachable_links(kind)

    def refuse_while_unreachable(
        self,
        kind: LinkedKind,
        offline: Sequence[DatasetLink],
        question: str,
        consequence: str,
    ) -> None:
        """Refuse to answer *question* while a link in *offline* may hold the answer.

        Args:
            kind: The kind of data the links in *offline* provide.
            offline: The unreachable links that provide *kind*.
            question: What cannot be decided, completing ``Cannot tell``.
            consequence: A sentence saying what answering "no" would cause.

        Raises:
            LinkUnreachableError: *offline* names a link.
        """
        if not offline:
            return
        names = ", ".join(
            f"{link.id!r} at {self.resolve_link_path(link)}" for link in offline
        )
        msg = (
            f"Cannot tell {question}: {names} provides {kind} and is not "
            f"reachable. {consequence} Try again once it is reachable."
        )
        raise LinkUnreachableError(msg, links=offline)

    def _warn_unreachable(self, link: DatasetLink) -> None:
        """Name *link* on stderr as unreachable, once while it stays away."""
        if link.id in self._warned_unreachable:
            return
        self._warned_unreachable.add(link.id)
        print(
            f"[links] {link.id!r} is not reachable at "
            f"{self.resolve_link_path(link)}; its {', '.join(link.provides)} are "
            "read from this dataset alone until it is.",
            file=sys.stderr,
        )

    def _open_link(self, link: DatasetLink) -> Dataset:
        """Open the dataset *link* names, checking it is the one the link recorded.

        The opened dataset is marked :attr:`opened_as_link`, so its own lookups
        stay within it.

        Raises:
            OSError: If the linked dataset cannot be read, such as a missing
                manifest or a dead mount.
            LinkMismatchError: If it is not the dataset the link recorded.
        """
        where = self.resolve_link_path(link)
        target = Dataset(manifest_path=resolve_manifest_path(where)).load(
            ensure_roots=False
        )
        target.opened_as_link = True
        if link.uuid and target.uuid and link.uuid != target.uuid:
            msg = (
                f"link {link.id!r} was linked to dataset {link.uuid}, but "
                f"{where} holds dataset {target.uuid} ({target.name!r}). If the "
                "linked dataset moved, repoint the link at where it is now; if "
                "this is the intended dataset, remove the link and add it again."
            )
            raise LinkMismatchError(msg)
        return target

    def link_mismatches(self) -> tuple[tuple[DatasetLink, LinkMismatchError], ...]:
        """Each link whose path holds a dataset other than the one it recorded.

        Every link is opened. One that raises ``OSError`` is unreachable, not
        mismatched, and is left out. A link that opens clears its id from the
        record of links named unreachable, so a later outage is named again.

        Returns:
            Each mismatched link with the error :meth:`lookup_order` raises for
            it, in declaration order. Empty for a dataset with
            :attr:`opened_as_link` set, which opens no link.
        """
        if self.opened_as_link:
            return ()
        mismatches: list[tuple[DatasetLink, LinkMismatchError]] = []
        for link in self.manifest.links:
            try:
                _ = self._open_link(link)
            except OSError:
                continue
            except LinkMismatchError as exc:
                mismatches.append((link, exc))
            else:
                self._warned_unreachable.discard(link.id)
        return tuple(mismatches)

    def without_links(self, link_ids: Collection[str]) -> Dataset:
        """A reader of this dataset whose lookups skip the links in *link_ids*.

        The reader reads the same tree through the same path map, and shares
        this dataset's record of the links it has named as unreachable, so a
        link that stays away is named once however many readers look for it. It
        is for reads: saving it would drop those links from the manifest.

        Args:
            link_ids: The ids of the links to skip.

        Returns:
            A new dataset over this one's manifest, less those links.
        """
        reader = Dataset(
            manifest_path=self.manifest_path,
            manifest=self.manifest.model_copy(
                update={
                    "links": tuple(
                        link for link in self.manifest.links if link.id not in link_ids
                    )
                }
            ),
        )
        reader._path_map = list(self._path_map)
        reader._reverse_path_map = list(self._reverse_path_map)
        reader.opened_as_link = self.opened_as_link
        reader._warned_unreachable = self._warned_unreachable
        reader._broken_links = self._broken_links
        return reader

    def open_enclosing(self, paths: Iterable[Path]) -> dict[Path, Dataset | None]:
        """The dataset whose manifest is nearest around each of *paths*.

        Each manifest found by :func:`~mosaic.core.dataset_discovery.enclosing_dataset`
        is opened once, with ``ensure_roots=False``, and marked
        :attr:`opened_as_link`, so its own lookups stay within it. This
        dataset's own manifest answers with this dataset. The owner found by a
        path is not a link: its ``uuid`` is not checked and no ``provides``
        applies.

        Args:
            paths: Files or directories, which need not exist.

        Returns:
            Each of *paths* mapped to its enclosing dataset, or to ``None`` when
            no manifest is around it or the nearest one does not read.
        """
        own = self.manifest_path.resolve()
        opened: dict[Path, Dataset | None] = {own: self}
        found: dict[Path, Dataset | None] = {}
        for path in paths:
            discovered = enclosing_dataset(path)
            if discovered is None:
                found[path] = None
                continue
            manifest = Path(discovered.manifest).resolve()
            if manifest not in opened:
                opened[manifest] = (
                    None
                    if discovered.error is not None
                    else self._open_enclosing_manifest(manifest)
                )
            found[path] = opened[manifest]
        return found

    @staticmethod
    def _open_enclosing_manifest(manifest: Path) -> Dataset | None:
        """The dataset of *manifest*, or ``None`` when it does not read."""
        try:
            target = Dataset(manifest_path=manifest).load(ensure_roots=False)
        except (OSError, ValueError, ManifestVersionError):
            return None
        target.opened_as_link = True
        return target

    def adopt_raw_rows(
        self,
        source: Dataset,
        *,
        entries: Collection[tuple[str, str]] | None = None,
    ) -> dict[str, int]:
        """Write this dataset's raw index rows to name *source*'s raw files.

        Establishes a new dataset's raw state from a dataset it links. The rows of
        *source*'s ``media_raw``, ``tracks_raw`` and ``labels_raw`` indexes are written
        into this dataset's, each index atomically under the dataset lock held shared
        and the index's own lock, and followed by that root's ``sequences.csv`` with the
        compositions that the adopted rows compose. A sequence of which only some rows
        are adopted takes the composition of those rows. The derivative rows of
        *source*'s ``media/index.csv`` that an adopted ``analysis_derivative_path`` or
        ``playback_derivative_path`` cell names follow, so an analysis read finds the
        derivative's facts here, and then the dataset-level ``sequences.csv`` with
        *source*'s labels. Label series stay a linked kind and are not written.

        Each cell names *source*'s file in the form of this dataset's link to
        it. Under a relative link, a file inside the directory that the link's
        ``..`` steps lead to is stored relative to the cell's anchor (the base
        directory for an ``abs_path``, the ``media`` root for a derivative link
        cell) when neither the link's target nor the file is reached through a
        symlink, so datasets that move together keep resolving. Every other
        cell, and every cell under an absolute link, stores the absolute
        resolved path, under the source prefix of the ``MOSAIC_PATH_MAP`` pair
        whose destination it lies under, which a path map repairs after the
        source moves.

        Args:
            source: The dataset whose raw rows are adopted.
            entries: The ``(group, sequence)`` keys to adopt, or ``None`` for
                every row. The compositions, labels and derivative rows written
                are those of the adopted sequences.

        Returns:
            The rows written per index: ``media_raw``, ``tracks_raw``,
            ``labels_raw`` and ``media``.

        Raises:
            ValueError: If *source* has this dataset's ``uuid``, no link of this
                dataset records *source*'s ``uuid``, either dataset's media root
                is not ``media_raw``, or one of the indexes written already has
                a row. Nothing is written then.
            ValueError: If a ``companions`` cell of *source*'s adopted rows does
                not parse. Nothing is written then.
        """
        from mosaic.core.media.prune import LINK_COLUMNS

        link = self._link_to_adopt_from(source)
        self._require_raw_media_roots(source)
        indexes = {
            root: self.get_root(root) / "index.csv"
            for root in ("media_raw", "tracks_raw", "labels_raw", "media")
        }
        for path in indexes.values():
            _refuse_adopting_into(path)

        wanted = None if entries is None else set(entries)

        def adopted(row: Mapping[str, object]) -> bool:
            entry = (str(row.get("group", "")), str(row.get("sequence", "")))
            return wanted is None or entry in wanted

        source_media = source.get_root("media")
        form = _AdoptedCells.under(self, link)
        media_anchor = self.get_root("media").resolve()
        lexical_media: Path | None = None
        if form.target is not None:
            try:
                media = source_media.resolve().relative_to(_dataset_base_dir(source))
            except ValueError:
                media = None
            if media is not None:
                lexical_media = form.target / media

        live: set[Path] = set()
        media_rows: list[dict[str, object]] = []
        for record in _read_media_index(source.get_root("media_raw") / "index.csv"):
            if not adopted(record):
                continue
            row: dict[str, object] = dict(record)
            row["abs_path"] = form.raw_cell(source, record["abs_path"])
            for column in LINK_COLUMNS:
                cell = read_link_cell(record, column)
                if cell:
                    derivative = source.resolve_path(cell, source_media)
                    live.add(derivative.resolve())
                    row[column] = form.stored(
                        cell, derivative, media_anchor, lexical_media
                    )
            media_rows.append(row)
        raw_rows: dict[SourceRoot, list[dict[str, object]]] = {
            root: self._adopted_raw_rows(source, root, form, adopted)
            for root in ("tracks_raw", "labels_raw")
        }
        derivative_rows: list[dict[str, object]] = []
        for record in _read_media_index(source_media / "index.csv"):
            if not record.get("abs_path"):
                continue
            resolved = source.resolve_path(record["abs_path"])
            if resolved.resolve() in live:
                derivative_rows.append(
                    {
                        **record,
                        "abs_path": form.stored(
                            record["abs_path"], resolved, form.base, form.target
                        ),
                    }
                )

        for rows in raw_rows.values():
            refuse_malformed_companions(rows)
        if media_rows:
            write_index_file(
                indexes["media_raw"],
                _adoption(
                    indexes["media_raw"], media_index_frame(frame_from_rows(media_rows))
                ),
                dataset_dir=self.base_dir,
            )
            self._write_media_compositions(media_rows)
        for root, rows in raw_rows.items():
            if not rows:
                continue
            write_index_file(
                indexes[root],
                _adoption(
                    indexes[root], tracks_raw_index_frame(_tracks_frame_from_rows(rows))
                ),
                dataset_dir=self.base_dir,
            )
            if root == "tracks_raw":
                self._write_tracks_raw_compositions(rows)
            else:
                self._write_labels_raw_compositions(rows)
        if derivative_rows:
            write_index_file(
                indexes["media"],
                _adoption(
                    indexes["media"],
                    media_index_frame(frame_from_rows(derivative_rows)),
                ),
                dataset_dir=self.base_dir,
            )
        self._adopt_sequence_labels(source, adopted)
        return {
            "media_raw": len(media_rows),
            "tracks_raw": len(raw_rows["tracks_raw"]),
            "labels_raw": len(raw_rows["labels_raw"]),
            "media": len(derivative_rows),
        }

    def adopt_tracks_raw_rows(
        self,
        source: Dataset,
        *,
        entries: Collection[tuple[str, str]],
        src_format: str,
    ) -> int:
        """Append *source*'s raw track rows of some entries and one format to the index.

        Adopts again the rows that :meth:`drop_claimed_rows` removed from a dataset
        that :meth:`adopt_raw_rows` established, or adopts the rows of more entries
        into a dataset whose ``tracks_raw`` index already holds rows. The rows take
        the stored form that :meth:`adopt_raw_rows` writes, and are appended to the
        index in one write, under the dataset lock held shared and the index's own
        lock. ``tracks_raw/sequences.csv`` is then written with what the rows of
        the index compose, the adopted ones and the others. No media or labels row is
        written, and no ``media_raw`` root is needed.

        A row of another format is not adopted, and neither is a promoted
        correction's row (:func:`~mosaic.core.pipeline.promotion.correction_revision`
        above 0). A correction is this dataset's own work, and an index that
        holds one beside the rows it adopts is not blocked by it.

        Args:
            source: The dataset whose raw rows are adopted.
            entries: The ``(group, sequence)`` keys to adopt.
            src_format: The source format of the rows to adopt.

        Returns:
            The rows written.

        Raises:
            ValueError: If *source* has this dataset's ``uuid``, no link of this
                dataset records *source*'s ``uuid``, or a file of an adopted row
                is already in the index. Nothing is written then.
            ValueError: If a ``companions`` cell of *source*'s adopted rows or of
                a row the index holds does not parse. Nothing is written then.
        """
        link = self._link_to_adopt_from(source)
        form = _AdoptedCells.under(self, link)
        wanted = set(entries)

        def adopted(row: Mapping[str, str]) -> bool:
            return (
                (row.get("group", ""), row.get("sequence", "")) in wanted
                and row.get("src_format", "") == src_format
                and correction_revision(row.get("abs_path", "")) == 0
            )

        rows = self._adopted_raw_rows(source, "tracks_raw", form, adopted)
        refuse_malformed_companions(rows)
        if not rows:
            return 0
        claim = ScanClaim.over_files(
            self.resolved_stored_path(str(row["abs_path"])) for row in rows
        )
        _ = self._refuse_indexed_files(self.read_tracks_raw_index(), claim)

        def build(base: pd.DataFrame) -> IndexBuild[list[dict[str, object]]]:
            held = self._refuse_indexed_files(index_records(base), claim)
            merged = [*held, *rows]
            refuse_malformed_companions(merged)
            return IndexBuild(
                tracks_raw_index_frame(_tracks_frame_from_rows(merged)), held
            )

        held = write_index_file(
            self.get_root("tracks_raw") / "index.csv",
            build,
            dataset_dir=self.base_dir,
        )
        self._write_tracks_raw_compositions([*held, *rows])
        return len(rows)

    def _refuse_indexed_files(
        self, rows: Sequence[dict[str, str]], claim: ScanClaim
    ) -> list[dict[str, object]]:
        """The index *rows*, refusing when one holds a file that *claim* names.

        The first call, over rows read before any lock is taken, keeps a refusal
        from touching the dataset. The second, over the rows read under the lock,
        decides.

        Returns:
            Copies of *rows*.

        Raises:
            ValueError: If a row of *rows* names a file of *claim*.
        """
        held, indexed = self._split_claimed(rows, claim)
        if indexed:
            files = sorted(row["abs_path"] for row in indexed)
            msg = (
                f"the files {files} of the rows to adopt are already in the "
                "tracks_raw index; nothing is written"
            )
            raise ValueError(msg)
        return held

    def _link_to_adopt_from(self, source: Dataset) -> DatasetLink:
        """This dataset's link to *source*, refusing a source rows cannot come from.

        Raises:
            ValueError: If *source* has this dataset's ``uuid`` or no link records
                *source*'s ``uuid``.
        """
        if source.uuid == self.uuid:
            msg = (
                f"dataset {source.uuid} has this dataset's uuid; a dataset "
                "cannot adopt its own raw rows"
            )
            raise ValueError(msg)
        link = next(
            (link for link in self.links if source.uuid and link.uuid == source.uuid),
            None,
        )
        if link is None:
            msg = (
                f"no link of this dataset records dataset {source.uuid} "
                f"({source.name!r}); declare a link to it before adopting its "
                "raw rows"
            )
            raise ValueError(msg)
        return link

    def _require_raw_media_roots(self, source: Dataset) -> None:
        """Refuse a pair of datasets that does not keep originals in ``media_raw``.

        Raises:
            ValueError: If either dataset's media root is not ``media_raw``.
        """
        for dataset in (source, self):
            if dataset.resolve_media_root() != "media_raw":
                msg = (
                    f"dataset {dataset.name!r} keeps its originals under 'media' "
                    "beside its derivatives, with no 'media_raw' index of "
                    "originals to adopt"
                )
                raise ValueError(msg)

    def _adopted_raw_rows(
        self,
        source: Dataset,
        root: SourceRoot,
        form: _AdoptedCells,
        adopted: Callable[[Mapping[str, str]], bool],
    ) -> list[dict[str, object]]:
        """The rows of *source*'s *root* index that *adopted* accepts, in this form."""
        return [
            {**record, "abs_path": form.raw_cell(source, record["abs_path"])}
            for record in _read_tracks_raw_index(source.get_root(root) / "index.csv")
            if adopted(record)
        ]

    def _adopt_sequence_labels(
        self, source: Dataset, adopted: Callable[[Mapping[str, object]], bool]
    ) -> None:
        """Record *source*'s label of each sequence that *adopted* accepts."""
        labels = read_sequence_labels(source)
        rows = {
            (row.group, row.sequence): row
            for row in (
                SequenceLabelRow(
                    **{column: str(cells[column]) for column in SEQUENCE_LABEL_COLUMNS}
                )
                for cells in labels.to_dict("records")
            )
            if adopted({"group": row.group, "sequence": row.sequence})
        }
        amend_sequence_labels(
            self, sorted(rows), lambda row: rows[(row.group, row.sequence)]
        )

    # ---- Declared scan sources ----

    def scan_sources(
        self, kind: SourceKind, *, only: Sequence[str] = ()
    ) -> tuple[AnyScanSource, ...]:
        """The declared sources feeding *kind*, or just those *only* names.

        Args:
            kind: Which raw root's sources to return.
            only: Source ids to restrict to. Empty means all of them.

        Returns:
            The selected sources, in declaration order.

        Raises:
            KeyError: If *only* names an id this kind does not declare.
        """
        return self.manifest.sources.select(kind, only)

    def add_scan_source(self, source: AnyScanSource, *, save: bool = True) -> None:
        """Declare *source* and persist the manifest.

        **Not validated inside the dataset**, unlike :meth:`set_root`. A source
        exists to name storage elsewhere; its files are recorded by absolute
        ``abs_path`` into an index that stays inside, which is the arrangement
        that replaced an outside root. Its directory is never created either --
        a scan discovers whether it is there.

        Two tracks or labels directory sources without ``series`` whose paths
        are equal or nested are refused only for a file both take
        (:func:`shared_source_files`), when their shared tree exists. Other
        sources whose paths nest are refused by their paths
        (:func:`~mosaic.core.manifest.overlapping_sources`). A source inside a
        folder that an export added overlaps no directory source above it.

        Args:
            source: The source to declare. Its ``kind`` picks the list.
            save: Write the manifest. Pass ``False`` to batch several changes.

        Raises:
            SourcesShareFiles: If the source and a declared one both take a file.
            ValueError: If the id is already taken for this kind, or the source
                would claim files another source of the same kind already claims.
        """
        kind: SourceKind = source.kind
        existing = list(self.manifest.sources.of_kind(kind))
        if any(candidate.id == source.id for candidate in existing):
            msg = f"a {kind} source named {source.id!r} is already declared"
            raise ValueError(msg)
        stamped = source.model_copy(update={"added_at": source.added_at or now_stamp()})
        proposed = [*existing, stamped]
        where = self._resolve_declared_path(stamped.path)
        shared = shared_source_files(
            self,
            [
                candidate
                for candidate in proposed
                if paths_nest(self._resolve_declared_path(candidate.path), where)
            ],
        )

        def walk(left: AnyScanSource, right: AnyScanSource) -> bool | None:
            # Two such sources the candidate is not one of were accepted when
            # declared, also while their tree is unmounted, and a scan checks
            # the files they have since.
            if stamped.id not in (left.id, right.id):
                return (
                    False
                    if _walks_its_files(left) and _walks_its_files(right)
                    else None
                )
            files = shared.get((left.id, right.id))
            return None if files is None else bool(files)

        overlap = overlapping_sources(
            proposed,
            self._resolve_declared_path,
            walk=walk,
            left_alone=lambda outer, inner: ReservedFolders(outer).contains(inner),
        )
        if overlap is not None:
            left, right = overlap
            if shared.get(overlap):
                raise SourcesShareFiles(kind, left, right, shared[overlap])
            msg = (
                f"{kind} sources {left!r} and {right!r} would claim the same "
                "files, which makes it ambiguous which recipe identifies them. "
                "Narrow one of the paths, or list files explicitly so the two "
                "claims are disjoint."
            )
            raise ValueError(msg)
        self.manifest.sources = self.manifest.sources.with_kind(kind, proposed)
        if save:
            self.save()

    def source_removal(self, kind: SourceKind, source_id: str) -> SourceRemoval:
        """What removing the declared source *source_id* would count and drop.

        The source's own claim, less what the kind's other declared sources
        claim, so a file two sources reach, such as a symlink target both hold,
        stays with the other. Building it walks the media, tracks and labels sources.

        Raises:
            KeyError: If *kind* declares no source with that id.
        """
        declared = tuple(self.manifest.sources.of_kind(kind))
        match = next((s for s in declared if s.id == source_id), None)
        if match is None:
            listed = sorted(s.id for s in declared)
            msg = f"no {kind} source named {source_id!r}; declared: {listed or 'none'}"
            raise KeyError(msg)
        return SourceRemoval(
            kind=kind,
            declared=declared,
            source=match,
            claim=self.source_claim(match),
            spared=self._other_sources_claim(kind, match, {}),
            series=_series_of(match),
        )

    def remove_scan_source(
        self,
        kind: SourceKind,
        source_id: str,
        *,
        save: bool = True,
        removal: SourceRemoval | None = None,
    ) -> int:
        """Undeclare a source. Returns how many index rows it was claiming.

        The rows stay. Undeclaring is a statement about future scans; dropping
        rows would delete composition membership and move downstream identity
        hashes, which is a repair worth asking for explicitly
        (:meth:`drop_claimed_rows`). A full scan with ``prune_unsourced`` drops
        them as rows no source claims, and so does a scan of a tracks or labels
        source over their folder, which claims what no other source does.

        A row counts when the source claims its file and no other declared source
        of *kind* does (:meth:`source_removal`).

        Args:
            kind: The source's kind.
            source_id: The source to undeclare.
            save: Whether to write the manifest.
            removal: The :meth:`source_removal` of this source, when the caller
                has built it. One built for other declarations is built again.

        Raises:
            KeyError: If *kind* declares no source with that id.
        """
        existing = tuple(self.manifest.sources.of_kind(kind))
        if (
            removal is None
            or removal.kind != kind
            or removal.source.id != source_id
            or removal.declared != existing
        ):
            removal = self.source_removal(kind, source_id)
        orphaned = self._rows_claimed_by(
            kind, removal.claim, series=removal.series, spared=removal.spared
        )
        remaining = [s for s in existing if s.id != source_id]
        self.manifest.sources = self.manifest.sources.with_kind(kind, remaining)
        if save:
            self.save()
        return orphaned

    def declare_scan_source(self, source: AnyScanSource) -> None:
        """Declare *source* in the manifest on disk, under the manifest's lock.

        :meth:`add_scan_source` applied to the manifest as it reads under the
        lock (:meth:`mutate_manifest`), so a writer in another process loses
        nothing. The writer that an agent's tools call.

        Raises:
            ValueError: As :meth:`add_scan_source` raises.
        """
        self._edit_manifest_locked(lambda: self.add_scan_source(source, save=False))

    def undeclare_scan_source(self, kind: SourceKind, source_id: str) -> int:
        """Undeclare a source under the manifest's lock, as :meth:`declare_scan_source`.

        Returns:
            How many index rows the source was claiming. They stay, as
            :meth:`remove_scan_source` keeps them.

        Raises:
            KeyError: If *kind* declares no source with that id.
        """
        # The walks happen before the lock. Under it the manifest is read again,
        # and a removal built from other declarations is built again there.
        try:
            removal = self.source_removal(kind, source_id)
        except KeyError:
            removal = None
        return self._edit_manifest_locked(
            lambda: self.remove_scan_source(
                kind, source_id, save=False, removal=removal
            )
        )

    def update_tags(
        self,
        values: Mapping[str, TypedAttributeValue],
        *,
        remove: Sequence[str] = (),
    ) -> None:
        """Set and remove dataset tags under the manifest's lock.

        A value for a defined tag is checked against its type, as
        :meth:`set_tag_value` checks it. A value for a tag not defined defines
        one, typed by the value: ``None`` a ``label``, a boolean ``bool``, an
        integer ``int``, a number ``float`` and a string ``text``.

        Raises:
            KeyError: *remove* names a tag that is not defined.
            ValueError: A value does not fit its tag.
        """

        def edit() -> None:
            for name, value in values.items():
                if self.manifest.tag(name) is None:
                    tag = DatasetTag(name=name, type=_tag_type_of(value), value=value)
                    self.define_tag(tag, save=False)
                else:
                    self.set_tag_value(name, value, save=False)
            for name in remove:
                if not self.remove_tag(name, save=False):
                    declared = sorted(tag.name for tag in self.manifest.tags)
                    msg = f"no tag named {name!r}; defined: {declared or 'none'}"
                    raise KeyError(msg)

        self._edit_manifest_locked(edit)

    def _edit_manifest_locked[T](self, edit: Callable[[], T]) -> T:
        """Run *edit*, which changes ``self.manifest`` without saving, under the lock.

        *edit* sees the manifest as it reads under the lock, and its result is
        written. An edit that replaced the manifest object (``model_copy``)
        is copied onto the one :meth:`mutate_manifest` writes.
        """
        found: list[T] = []

        def change(current: DatasetManifest) -> None:
            self.manifest = current
            found.append(edit())
            edited = self.manifest
            if edited is not current:
                for name in type(current).model_fields:
                    setattr(current, name, getattr(edited, name))

        self.mutate_manifest(change)
        return found[0]

    def add_source_files(
        self, kind: SourceKind, source_id: str, files: Sequence[str]
    ) -> int:
        """Add *files* to a file-mode source. Returns how many were new.

        The durable form of an import that selects some of a folder's contents:
        a second selection extends the source that already describes that folder
        rather than minting one per gesture.

        Raises:
            KeyError: If no such source is declared.
            ValueError: If the source is a directory source, which claims its
                files by glob and has no list to extend.
        """
        return self._edit_source_files(kind, source_id, files, adding=True)

    def remove_source_files(
        self, kind: SourceKind, source_id: str, files: Sequence[str]
    ) -> int:
        """Drop *files* from a file-mode source. Returns how many were removed.

        **Their index rows go too**, unlike :meth:`remove_scan_source`, which
        keeps them. The difference is how specific the gesture is: undeclaring a
        whole source says nothing about which of its rows are still wanted, while
        naming individual files is the un-import of exactly those. Leaving them
        behind would make the index describe files the dataset no longer claims
        from anywhere, with nothing left to rescan and clean them up.
        """
        removed = self._edit_source_files(kind, source_id, files, adding=False)
        if removed:
            source = next(
                s for s in self.manifest.sources.of_kind(kind) if s.id == source_id
            )
            base = self.resolve_source_path(source)
            self.drop_claimed_rows(
                kind,
                ScanClaim.over_files(base / entry for entry in files),
                series=_series_of(source),
            )
        return removed

    def drop_claimed_rows(
        self,
        kind: SourceKind,
        claim: ScanClaim,
        *,
        series: str | None = None,
        spared: ScanClaim | None = None,
    ) -> int:
        """Remove every row of *kind*'s index inside *claim*. Returns the count.

        Public because ``mosaic sources remove --drop-rows`` is the gesture that
        wants it: undeclaring keeps rows by default, and this is the opt-in.

        *series* names the label series the source claimed. Its rows are in that
        series' index, and dropping them touches no composition, because a series
        row never entered one. A row whose file *spared* claims stays.

        The rows of a link deleted before its source was removed are claimed by
        no walk and no declared path, so they stay. When no source of the kind
        is left, ``mosaic scan --kind <kind> --prune-unsourced`` drops them with
        every other row of the kind (:meth:`prune_unfed_index`).
        """
        return self._drop_rows(kind, claim, series=series, spared=spared)

    def _drop_rows(
        self,
        kind: SourceKind,
        claim: ScanClaim | None,
        *,
        series: str | None,
        spared: ScanClaim | None,
    ) -> int:
        """Remove *kind*'s rows inside *claim*, or every row when *claim* is ``None``."""
        if series is not None:
            index_path = series_index_path(self, series)
            if not index_present(index_path):
                return 0

            def drop_revisions(base: pd.DataFrame) -> IndexBuild[int]:
                remaining, removed = self._split_claimed(
                    index_records(base), claim, spared
                )
                if not removed:
                    return IndexBuild(None, 0)
                return IndexBuild(label_series_frame(remaining), len(removed))

            return write_index_file(
                index_path, drop_revisions, dataset_dir=self.base_dir
            )
        if kind == "media":
            index_path = self.get_root(self.resolve_media_root()) / "index.csv"

            def drop_media(base: pd.DataFrame) -> IndexBuild[_KeptRows | None]:
                kept, removed = self._split_claimed(index_records(base), claim, spared)
                if not removed:
                    return IndexBuild(None, None)
                return IndexBuild(
                    media_index_frame(frame_from_rows(kept)), _KeptRows(kept, removed)
                )

            kept_media = write_index_file(
                index_path, drop_media, dataset_dir=self.base_dir
            )
            if kept_media is None:
                return 0
            self._write_media_compositions(kept_media.rows)
            return len(kept_media.removed)

        kept_raw = self._remove_claimed_raw_rows(kind, claim, spared)
        if kind == "labels":
            if not kept_raw.removed:
                return 0
            self._write_labels_raw_compositions(kept_raw.rows)
        else:
            self._write_tracks_raw_compositions(kept_raw.rows, if_changed=True)
        return len(kept_raw.removed)

    def _remove_claimed_raw_rows(
        self, kind: RawKind, claim: ScanClaim | None, spared: ScanClaim | None = None
    ) -> _KeptRows:
        """Remove *kind*'s raw rows inside *claim* and outside *spared*, in one write.

        A *claim* of ``None`` removes every row.

        Writes nothing when no row is claimed.

        Returns:
            The rows the index keeps and the rows it removed.
        """
        index_path = self.get_root(_RAW_ROOT_FOR_KIND[kind]) / "index.csv"

        def drop_raw(base: pd.DataFrame) -> IndexBuild[_KeptRows]:
            kept, removed = self._split_claimed(index_records(base), claim, spared)
            if not removed:
                return IndexBuild(None, _KeptRows(kept, []))
            refuse_malformed_companions(kept)
            return IndexBuild(
                tracks_raw_index_frame(_tracks_frame_from_rows(kept)),
                _KeptRows(kept, removed),
            )

        return write_index_file(index_path, drop_raw, dataset_dir=self.base_dir)

    def _edit_source_files(
        self, kind: SourceKind, source_id: str, files: Sequence[str], *, adding: bool
    ) -> int:
        existing = list(self.manifest.sources.of_kind(kind))
        match = next((s for s in existing if s.id == source_id), None)
        if match is None:
            declared = sorted(s.id for s in existing)
            msg = (
                f"no {kind} source named {source_id!r}; declared: {declared or 'none'}"
            )
            raise KeyError(msg)
        if match.mode != "files":
            msg = (
                f"{kind} source {source_id!r} is a directory source: it claims "
                "whatever its globs match, so there is no file list to edit"
            )
            raise ValueError(msg)
        current = list(match.files)
        if adding:
            additions = [entry for entry in files if entry not in current]
            updated = [*current, *additions]
            changed = len(additions)
        else:
            removals = {entry for entry in files if entry in current}
            updated = [entry for entry in current if entry not in removals]
            changed = len(removals)
        if not changed:
            return 0
        replacement = match.model_copy(update={"files": tuple(updated)})
        self.manifest.sources = self.manifest.sources.with_kind(
            kind, [replacement if s.id == source_id else s for s in existing]
        )
        self.save()
        return changed

    def scan_media(
        self,
        *,
        only: Sequence[str] = (),
        reassign: bool = False,
        prune_unsourced: bool = False,
        index_filename: str = "index.csv",
        include_partial: bool = False,
    ) -> MediaScanResult:
        """Rescan every declared media source and rewrite ``media_raw/index.csv``.

        Each source is scanned with its own recipe -- its extensions, its layout,
        its match mode -- so one dataset can draw from a NAS folder of ``.mp4``
        under one layout and an explicit import selection under another. The
        replace scope is the union of what those sources claim, so a row under
        none of them survives untouched. The exception is a file that moved from
        a source that is absent or that *only* leaves out: its old row is dropped
        (``file_moved``). A file that moved, from such a source or within and
        between the scanned ones, keeps its
        ``cm_per_pixel``, its assigned identity and its place in the clip order
        (:func:`~mosaic.core.media.moved_rows.moved_rows`).

        The originals index, never the derivative one: the destination is
        :meth:`resolve_media_root`, which is ``media_raw`` for any dataset that
        declares it and ``media`` only on one predating the split. Transcode
        derivatives are written to ``media/index.csv`` by the transcode op and
        are never touched here.

        A source with a ``division`` divides each imgstore recording it finds
        into sequences of whole chunks, as a division ``MediaIndexScope`` does
        (:meth:`write_media_index`), and declares each recording continuous. A
        rescan measures each store again, keeps its divisions, and adds the
        divisions that closed since. A store whose identity a caller assigned is
        refused unless *reassign* is set. A source without a division that finds
        a divided store indexes it whole, as does *reassign* over the divisions a
        scope assigned. That divides its recording again, which is refused while
        the entries of the replaced divisions have outputs, and the recording
        then leaves ``continuous_groups``.

        A camera calibration does not keep a camera at its name. Once the rows are
        written, the scan compares each stored calibration with the cameras of its
        recording and returns a ``calibration_unmatched`` finding for a camera that
        left. :meth:`index_media` and :meth:`write_media_index` print it.

        A plain video that kept its resolved path, size and mtime since the index
        recorded it keeps that row's measurement. Every other plain video is
        probed, in worker processes. *reassign* probes every file.

        A store without a sync uuid whose serial no set declares has no camera while
        it is the only camera of its entry. It keeps the entry and the camera that
        the index has, unless other media joins its entry, which names it by its
        serial. *reassign* applies the rule again, except to a store whose entry or
        camera has outputs. Each such row is among the findings (``ScanProblem``).

        A source with an ``entry_pattern`` names the entry and the camera of a plain
        video from its path below the source. Every video is named before one is
        probed, and a refused name writes nothing. An indexed video keeps its entry
        and camera, and a new one stays out while another video of its entry is
        indexed elsewhere. *reassign* moves the videos of an entry together, except
        where outputs keep one of them. New clips follow the indexed ones, in the
        order of the sources and the natural order of their paths. A video that the
        pattern misses is not indexed. One that the index has keeps its row, which
        *prune_unsourced* does not drop. *reassign* drops it when a scan derived it,
        it has no ``cm_per_pixel``, its entry has no outputs and the pattern matches
        another video. Outputs also keep a video that a pattern named when its source
        has no pattern any more. Without outputs *reassign* derives it as any other.

        After the write the scan builds the clocks (:meth:`build_clocks`, stale
        ones only) of the entries of two or more cameras that it indexed or
        changed, and of every listed entry, touched or not, with a clock of a
        camera that the media index no longer lists. Such an entry is built again
        or keeps all its former clocks, which a reader refuses. The scan drops
        the clocks of an entry without any media row. An entry whose clocks
        cannot be built is a ``clock_failed`` finding, and the media stays
        indexed. A scan into another *index_filename* builds and drops no clock,
        as does a scan of a dataset without a ``clocks`` root.

        Args:
            only: Restrict to these source ids. The declaration is not changed.
            reassign: Let the scan re-derive identity for rows a caller assigned and
                for indexed stores, and probe every media file again.
            prune_unsourced: Also drop rows no scanned source claims. Off by
                default: those rows are usually an assignment or an external
                reference, not garbage.
            index_filename: Output filename within the media root.
            include_partial: Write each divided recording's trailing sequence
                that is still recording, which is otherwise held back.

        Returns:
            The index path written, the plan of each recording divided, and what
            became of the clocks.

        Raises:
            KeyError: If *only* names a source that is not declared.
            ValueError: If no media source is declared at all, or if an
                ``entry_pattern`` gives a video a name that an entry cannot have.
                Nothing is probed or written.
            ValueError: If *prune_unsourced* and a source that was there at the
                start is absent before the write. Nothing is written.
            DivisionRefused: If a dividing source's store cannot be divided.
                Nothing is written.
        """
        selected = self.scan_sources("media", only=only)
        if not selected:
            msg = (
                "no media scan sources are declared, so there is nothing to "
                "rescan. Declare one with add_scan_source(), or call "
                "index_media(search_dirs=...) for a one-off pass."
            )
            raise ValueError(msg)

        from .media.camera_findings import media_findings

        claim = ScanClaim()
        claims: dict[str, ScanClaim] = {}
        absences = _Absences(self._source_absence)
        rows: list[dict[str, object]] = []
        names: dict[MediaRowKey, StoreNames] = {}
        sources: dict[str, str] = {}
        plans: list[DivisionPlan] = []
        redivided: list[tuple[str, str]] = []
        display_names: dict[Entry, str] = {}
        committed = _read_media_index(
            self.get_root(self.resolve_media_root()) / index_filename
        )
        logs: list[FindingLog] = []
        searches: list[tuple[MediaScanSource, FindingLog, list[str | Path]]] = []
        present: list[MediaScanSource] = []
        for source in selected:
            if not isinstance(source, MediaScanSource):
                continue
            absence = absences.of(source)
            log = FindingLog("media", source.id)
            logs.append(log)
            if absence is not None:
                self._report_absence(
                    log, source, absence, lambda: committed, pruned=prune_unsourced
                )
                continue
            present.append(source)
            try:
                owned = self._scan_claim(source, absence)
                search = self._search_paths(source, log)
            except OSError:
                if not self._went_away(source, log, absences):
                    raise
                continue
            claims[source.id] = owned
            searches.append((source, log, search))
        logs_of = {source.id: log for source, log, _ in searches}
        walks, pattern = self._name_media(
            [(source, search) for source, _, search in searches],
            committed,
            reassign=reassign,
            went_away=lambda source: self._went_away(
                source, logs_of[source.id], absences
            ),
        )
        if pattern is not None:
            sources.update(pattern.files.sources())
        found: list[tuple[MediaScanSource, FindingLog, _ScannedMedia]] = []
        for source, log, search in searches:
            if absences.found[source.id] is not None:
                continue
            try:
                scanned = self._scan_media_dirs(
                    search,
                    source,
                    committed=committed,
                    include_partial=include_partial,
                    reassign=reassign,
                    log=log,
                    walk=walks.get(source.id),
                    pattern=pattern,
                )
            except OSError:
                if not self._went_away(source, log, absences):
                    raise
                continue
            found.append((source, log, scanned))
        # A share can go away while its files are walked and probed, and what was
        # measured of them can then be wrong. Every source that was present is
        # asked again, and one that is absent by now gives the write nothing.
        gone = {
            source.id
            for source, log, _ in searches
            if absences.found[source.id] is not None
            or self._went_away(source, log, absences)
        }
        if prune_unsourced:
            self._refuse_prune_of_gone_sources("media", present, absences)
        for source_id in gone:
            del claims[source_id]
        if pattern is not None and gone:
            pattern = pattern.without_sources(gone)
        for source, _, scanned in found:
            if source.id in gone:
                continue
            rows.extend(scanned.rows)
            for key, both in scanned.names.items():
                names.setdefault(key, both)
            for row in scanned.rows:
                sources.setdefault(read_link_cell(row, "abs_path"), source.id)
            plans.extend(scanned.divided.plans)
            redivided.extend(scanned.divided.redivided)
            display_names.update(scanned.divided.display_names)
            claim = claim | claims[source.id]
            claim = claim | ScanClaim.over_files(scanned.divided.paths)
        divided = _DividedRows(
            plans=tuple(plans),
            redivided=tuple(redivided),
            display_names=display_names,
        )
        # One dedupe across every source, not one per source: two sources may
        # legitimately reach the same file through different paths, and the first
        # recipe that named it wins, deterministically in declaration order.
        path, notes = self._write_scanned_media(
            self._dedupe_scope_rows(rows),
            names=names,
            claim=claim,
            index_filename=index_filename,
            reassign=reassign,
            prune_unsourced=prune_unsourced,
            divided=divided,
            pattern=pattern,
            unscanned_claim=functools.partial(
                self._unscanned_media_claim,
                [
                    source
                    for source in self.scan_sources("media")
                    if isinstance(source, MediaScanSource) and source.id not in claims
                ],
                {},
            ),
        )
        by_source = {log.source: log for log in logs}
        if pattern is not None:
            self._report_entry_pattern_misses(
                pattern, pattern.unread(rows), _read_media_index(path), by_source
            )
        for finding in media_findings(notes, sources, self.resolve_path):
            by_source.get(finding.source, logs[0]).add(finding)
        self._label_divided_recordings(divided)
        for finding in unmatched_calibration_findings(self):
            logs[0].add(finding)
        clocks = ClockBuildReport()
        if index_filename == "index.csv" and self.has_root(CLOCKS_ROOT):
            after = _read_media_index(path)
            unread = ""
            try:
                # Before the media index is read again, as the build requires.
                former = read_clock_rows(self)
            except ValueError as error:
                unread = str(error)
            except IndexGenerationStale as error:
                # It names the file and the remedy. The media index is written.
                unread = str(error).removesuffix(" Nothing was written.")
            except OSError as error:
                cause = (
                    refused_open_cause("the file")
                    if is_refused_open(error)
                    else error.strerror or str(error)
                )
                unread = f"{clock_index_path(self)}: it cannot be read: {cause}."
            if unread:
                # The media is indexed, and the other kinds are still scanned.
                logs[0].add(
                    ScanFinding(
                        kind="media",
                        source="",
                        problem="clock_failed",
                        message=unread,
                    )
                )
            else:
                clocks = self._build_scanned_clocks(
                    former, committed, after, rows, claims, absences.found
                )
            if clocks.failed:
                blocks = self._scoped_media_blocks()
                _report_clock_failures(clocks, blocks, sources, logs)
        return MediaScanResult(
            path=path,
            divisions=divided.plans,
            findings=merged_findings(logs),
            clocks=clocks,
        )

    def _unscanned_media_claim(
        self,
        sources: Sequence[MediaScanSource],
        walked: dict[str, ScanClaim],
    ) -> ScanClaim:
        """What the *sources* that a scan does not search cover for a moved file.

        A present source covers its directory or its listed files, without a
        walk, which cannot find a file that is gone. An absent one covers what it
        claims (:meth:`source_claim`), which *walked* keeps by id. Each source is
        asked on each call, so the answer before the write is a new one. A source
        that a file error leaves unchecked covers nothing.
        """
        claim = ScanClaim()
        for source in sources:
            try:
                if self._source_absence(source) is not None:
                    if source.id not in walked:
                        walked[source.id] = self.source_claim(source)
                    covered = walked[source.id]
                elif source.mode == "files":
                    covered = self.source_claim(source)
                else:
                    base = self.resolve_source_path(source)
                    covered = _claim_below(base)
            except OSError:
                continue
            claim = claim | covered
        return claim

    def _scoped_media_blocks(self) -> list[_ScopedMediaRows]:
        """One block of the originals index per entry and camera."""
        return self._scoped_media_rows(self._load_media_index(), None)

    def _build_scanned_clocks(
        self,
        rows: Sequence[ClockRow],
        before: Sequence[Mapping[str, str]],
        after: Sequence[Mapping[str, str]],
        scanned: Sequence[Mapping[str, object]],
        claims: Mapping[str, ScanClaim],
        absences: Mapping[str, SourceAbsence | None],
    ) -> ClockBuildReport:
        """Build and drop the clocks that a media scan calls for.

        An entry that the scan touched is built where it has two or more cameras.
        Every entry that the media index lists and that has a clock row of an
        unlisted camera is built too, touched or not, because its other rows were
        computed with that camera. Only an entry without any media row loses its
        rows without a build.

        The clock rows are read before the media index, and only a row of that read
        is dropped, so that the clocks a concurrent scan builds stay.

        Args:
            rows: The rows of the clocks index, read before the media index.
            before: The media rows before the scan.
            after: The media rows that the scan left.
            scanned: The rows of the files that the scan found.
            claims: The claim of each source that the scan searched.
            absences: What the scan found of the path of each source that it asked.
        """
        former = [row for row in rows if not row.stream]
        if not former and not _holds_two_cameras(after):
            return ClockBuildReport()
        found = {read_link_cell(row, "abs_path") for row in scanned}
        held = {tuple(sorted(row.items())) for row in before}
        left = {tuple(sorted(row.items())) for row in after}
        touched = entries_of_rows(
            [
                *(row for row in before if tuple(sorted(row.items())) not in left),
                *(
                    row
                    for row in after
                    if row.get("abs_path", "") in found
                    or tuple(sorted(row.items())) not in held
                ),
            ]
        )
        listed: dict[Entry, set[str]] = {}
        targets: set[Entry] = set()
        for block in self._scoped_media_blocks():
            named = (block.group, block.sequence_label)
            listed.setdefault(named, set()).add(block.camera)
            if block.entry in touched:
                targets.add(named)
        wanted = {entry for entry in targets if len(listed[entry]) > 1}
        wanted.update(
            (row.group, row.sequence)
            for row in former
            if (row.group, row.sequence) in listed
            and row.camera not in listed[row.group, row.sequence]
        )
        report = self._build_clocks(
            wanted, only_stale=True, claims=claims, absences=absences
        )
        gone = drop_clock_rows(
            self, [row for row in former if (row.group, row.sequence) not in listed]
        )
        return replace(report, dropped=tuple(sorted({*report.dropped, *gone})))

    def scan_tracks(
        self,
        *,
        only: Sequence[str] = (),
        prune_unsourced: bool = False,
        index_filename: str = "index.csv",
        checksum_workers: int = 1,
    ) -> RawScanResult:
        """Rescan every declared tracks source and rewrite ``tracks_raw/index.csv``.

        Each source carries its own ``src_format``, patterns and grouping rule,
        so one dataset can hold TREx output beside CalMS21 arrays. Scanning them
        one at a time through :meth:`index_tracks_raw` could not: each write
        replaced the one before it.

        Named for the source *kind* it scans, not the root it writes: the kind is
        ``tracks`` (:data:`~mosaic.core.manifest.SourceKind`, the same word the
        manifest and ``mosaic scan --kind`` use) and the root it feeds is
        ``tracks_raw``, joined by ``_RAW_ROOT_FOR_KIND``. A ``_raw`` suffix marks
        a name only where two indexes would otherwise answer to one -- which is
        why the readers carry it (:meth:`read_tracks_raw_index` beside
        ``read_tracks_index``) and the scanners do not. Nothing scans the
        converted tables under ``tracks/``; they are computed, not found.

        Returns:
            The index written, and what the scan dropped: a source whose path is
            missing, a listed file that a rule skips, and a group pattern that
            matched no file. A source whose path is missing, or whose folder is
            empty or cannot be listed, keeps its rows. A file that moved from it
            to another source is refused (:class:`RawEntryNamedTwice`). Of a
            format that merges several files per sequence both rows stay, and
            the entry is an ``entry_also_kept`` finding.

        *checksum_workers* is the threads that read files for their checksums,
        sources and companions together. A throughput setting: it is in no manifest
        field and no identifier, and the rows and digests equal those of one worker.

        Raises:
            ValueError: *checksum_workers* is below 1.
            RawEntryNamedTwice: Two files of a format that does not merge several
                files into one sequence name one entry. Nothing is written.
        """
        return self._scan_raw_sources(
            "tracks",
            only=only,
            prune_unsourced=prune_unsourced,
            index_filename=index_filename,
            checksum_workers=checksum_workers,
        )

    def scan_labels(
        self,
        *,
        only: Sequence[str] = (),
        prune_unsourced: bool = False,
        index_filename: str = "index.csv",
        checksum_workers: int = 1,
    ) -> RawScanResult:
        """Rescan every declared labels source and rewrite ``labels_raw/index.csv``.

        Named for the ``labels`` source kind rather than the ``labels_raw`` root,
        for the reason given on :meth:`scan_tracks`, and takes the same
        *checksum_workers*. A new file whose entry and format a row of an absent
        source has too keeps both rows and is an ``entry_also_kept`` finding.
        """
        return self._scan_raw_sources(
            "labels",
            only=only,
            prune_unsourced=prune_unsourced,
            index_filename=index_filename,
            checksum_workers=checksum_workers,
        )

    def _scan_raw_sources(
        self,
        kind: RawKind,
        *,
        only: Sequence[str],
        prune_unsourced: bool,
        index_filename: str,
        checksum_workers: int,
    ) -> RawScanResult:
        """Drive the raw scan for *kind*: plan every source, check, then commit each.

        Each source is a separate pass with its own recipe. A pass replaces only
        what its claim covers, so a later source's write preserves an earlier
        source's rows.

        Every selected source is planned (:meth:`_plan_raw_rows`) before the first
        pass writes. For tracks, the rows of all the plans and the committed rows
        no plan replaces are checked together. A refusal that concerns a later
        source therefore leaves the earlier sources' indexes as they were. A
        versioned label series is written when its turn comes, after that check.

        Raises:
            ValueError: If *checksum_workers* is below 1.
            KeyError: If *only* names a source that is not declared.
            ValueError: If no source of this kind is declared.
            SourcesShareFiles: If a selected source and a declared source of
                *kind* over one folder both take a file. Nothing is written.
            ValueError: If *prune_unsourced* restricts the scan to *only* and a
                source it leaves out shares a folder with a source it scans.
                Nothing is written.
            ValueError: If a source's format has no registered converter, a
                sequence path pattern is refused, or a capture names nothing, and
                if *prune_unsourced* and a source that was there at the start is
                gone before the writes. Nothing of *kind* is written.
            OSError: If a file cannot be read and its source is still there.
                Nothing is written.
            RawEntryNamedTwice: If two files of one tracks format name one entry.
                Nothing is written.
        """
        _require_checksum_workers(checksum_workers)
        selected = self.scan_sources(kind, only=only)
        if not selected:
            msg = (
                f"no {kind} scan sources are declared, so there is nothing to "
                f"rescan. Declare one with add_scan_source()."
            )
            raise ValueError(msg)
        self._refuse_shared_files(kind, selected)
        if prune_unsourced:
            self._refuse_restricted_prune(kind, selected)
        index_path = self.get_root(_RAW_ROOT_FOR_KIND[kind]) / index_filename

        def rows_of(source: RawScanSource) -> Iterable[Mapping[str, object]]:
            """The rows of the index that a scan of *source* writes."""
            if isinstance(source, LabelsScanSource) and source.series is not None:
                return index_records(read_label_series(self, source.series))
            return _read_tracks_raw_index(index_path)

        logs: list[FindingLog] = []
        absences = _Absences(self._source_absence)
        claimed: dict[str, ScanClaim] = {}
        passes: list[_SourcePass] = []
        for source in selected:
            if not isinstance(source, RawScanSource):
                continue
            log = FindingLog(kind, source.id)
            logs.append(log)
            absence = absences.of(source)
            if absence is not None:
                self._report_absence(
                    log,
                    source,
                    absence,
                    functools.partial(rows_of, source),
                    pruned=prune_unsourced,
                )
            if isinstance(source, LabelsScanSource) and source.series is not None:
                # A versioned series has its own index and its own rule: one row
                # per revision, never a per-sequence composition. It is also
                # never pruned as unsourced, because the rows a dataset wrote
                # for its own saves sit under no source at all.
                series = self._plan_label_series(source, log, absences)
                passes.append(_SourcePass(source, log, None, absence, series=series))
                continue
            others = Unclaimed(
                functools.partial(self._other_sources_claim, kind, source, claimed),
                functools.partial(
                    self._absent_source_claims, kind, source, claimed, absences
                ),
            )
            try:
                plan = self._plan_raw_rows(
                    kind=kind,
                    search_dirs=(
                        [] if absence is not None else self._search_paths(source, log)
                    ),
                    patterns=list(source.patterns),
                    src_format=source.src_format,
                    recursive=source.recursive,
                    multi_sequences_per_file=source.multi_sequences_per_file,
                    group_from=source.group_from,
                    group_pattern=source.group_pattern,
                    group_path_pattern=source.group_path_pattern,
                    group_path_root=self.resolve_source_path(source),
                    sequence_path_pattern=source.sequence_path_pattern,
                    exclude_patterns=list(source.exclude_patterns),
                    claim=self._rescan_claim(source, others, absence),
                    findings=log,
                    other_sources=others.claim,
                )
            except OSError:
                if absence is not None or not self._went_away(source, log, absences):
                    raise
                plan = _RawScanPlan(
                    kind=kind,
                    rows=[],
                    claim=ScanClaim(),
                    source=source.id,
                    sequence_path_pattern=source.sequence_path_pattern,
                )
            passes.append(_SourcePass(source, log, plan, absence))

        def refuse_entries_named_twice() -> None:
            if kind != "tracks":
                return
            plans = [step.plan for step in passes if step.plan is not None]
            self._refuse_planned_entries_named_twice(
                plans,
                index_path,
                _union_of_claims(plans),
                prune_unsourced=prune_unsourced,
                absences=absences,
            )

        # Refused before a file is read, so that a retry costs no checksum.
        refuse_entries_named_twice()
        # Every file is read before the first write, so that the sources are
        # asked again after it and before anything of theirs is written.
        for position, step in enumerate(passes):
            if step.plan is None or absences.found[step.source.id] is not None:
                continue
            try:
                rows = self._with_digests(
                    step.plan.rows,
                    index_path,
                    compute_md5=step.source.md5,
                    checksum_workers=checksum_workers,
                )
            except OSError:
                if not self._went_away(step.source, step.log, absences):
                    raise
            else:
                passes[position] = replace(step, plan=replace(step.plan, rows=rows))
        # A share can go away after its files were read, and what was read of
        # them can then be wrong. A source that was present and is absent by now
        # gives the writes nothing.
        for position, step in enumerate(passes):
            if step.absence is None and (
                absences.found[step.source.id] is not None
                or self._went_away(step.source, step.log, absences)
            ):
                passes[position] = step.without_files()
        if prune_unsourced:
            self._refuse_prune_of_gone_sources(
                kind,
                [step.source for step in passes if step.absence is None],
                absences,
            )
        refuse_entries_named_twice()
        plans = [step.plan for step in passes if step.plan is not None]
        self._read_claims_before_the_lock(plans, index_path)
        scan_claim = _union_of_claims(plans)
        # What the index had, to say which files the scan adds to it.
        had = [] if prune_unsourced else _read_tracks_raw_index(index_path)
        written = index_path
        position = 0
        for step in passes:
            if step.plan is None:
                if step.series is not None:
                    written = self._commit_label_series(step.series)
                continue
            position += 1
            written = self._commit_raw_rows(
                step.plan,
                index_filename=index_filename,
                # Only the first pass may prune: a later one would see the
                # earlier sources' rows as unclaimed and delete what this same
                # scan had just written. Counted over the per-sequence sources
                # alone, so a series source declared first does not use it up.
                prune_unsourced=prune_unsourced and position == 1,
                scan_claim=scan_claim,
                absences=absences,
            )
        if had:
            self._report_entries_also_kept(
                kind, passes, had, scan_claim, claimed, absences
            )
        return RawScanResult(path=written, findings=merged_findings(logs))

    def _report_entries_also_kept(
        self,
        kind: SourceKind,
        passes: Sequence[_SourcePass],
        had: Sequence[Mapping[str, object]],
        replaced: ScanClaim,
        claimed: dict[str, ScanClaim],
        absences: _Absences,
    ) -> None:
        """Report the new files of *kind* whose entry an absent source's row has too.

        Both rows stay. *had* are the rows of the index before the writes,
        *replaced* is what the passes replace, and *claimed* is as for
        :meth:`_other_sources_claim`.

        Of tracks, only a format that merges several files is reported, and only
        beside a row whose file is gone, which its conversion fails on. Two files
        of any other tracks format were refused before the writes.
        """

        def resolved(row: Mapping[str, object]) -> Path:
            return self.resolve_path(read_link_cell(row, "abs_path")).resolve()

        known = {resolved(row) for row in had}
        kept: dict[tuple[Entry, str], list[Path]] = {}
        for row in had:
            src_format = read_link_cell(row, "src_format")
            if not read_link_cell(row, "sequence") or self._row_claimed(row, replaced):
                continue
            if kind == "tracks" and not (
                format_merges_per_sequence(src_format) and _file_is_gone(resolved(row))
            ):
                continue
            entry = media_row_entry(row), src_format
            kept.setdefault(entry, []).append(resolved(row))
        for step in passes:
            if step.plan is None:
                continue
            doubled: list[tuple[Entry, Path, Path]] = []
            for row in step.plan.rows:
                entry = media_row_entry(row), read_link_cell(row, "src_format")
                path = resolved(row)
                if path in known:
                    continue
                for old in kept.get(entry, []):
                    try:
                        absent = self._absent_source_claims(
                            kind, step.source, claimed, absences, old
                        )
                    except OSError:
                        continue
                    if absent:
                        doubled.append((entry[0], path, old))
                        break
            if not doubled:
                continue
            (group, sequence), path, old = doubled[0]
            message = (
                f"{len(doubled)} new file(s) give an entry that has {kind} of an "
                f"absent source a second file: {path} and {old} are both "
                f"({group!r}, {sequence!r}). Both rows are in the index, as a file "
                f"that moved leaves them. `mosaic scan --kind {kind} "
                "--prune-unsourced` drops the kept ones, with every other row of "
                "that kind that no present source claims"
            )
            step.log.report(
                "entry_also_kept",
                message,
                count=len(doubled),
                sample=[new for _, new, _ in doubled[:MISSED_SAMPLE]],
            )

    def _read_claims_before_the_lock(
        self, plans: Sequence[_RawScanPlan], index_path: Path
    ) -> None:
        """Build what a merge of *plans* would otherwise build under the index lock.

        The claim of a directory source walks the other sources of its kind the
        first time a committed row asks for them, so every row is asked about
        here.
        """
        paths = [
            self.resolved_stored_path(str(row["abs_path"]))
            for row in _read_tracks_raw_index(index_path)
        ]
        for plan in plans:
            for path in paths:
                _ = plan.claim.claims(path)

    def _refuse_shared_files(
        self, kind: SourceKind, selected: Sequence[AnyScanSource]
    ) -> None:
        """Refuse a scan of *selected* when a file is taken by two sources.

        Checks each pair of the kind's declared sources over one folder that
        holds a selected source (:func:`shared_source_files`), so a restricted
        scan is refused as a full one is.

        Raises:
            SourcesShareFiles: For the first such pair that shares a file.
        """
        scanned = {source.id for source in selected}
        paths = [self._resolve_declared_path(source.path) for source in selected]
        near = [
            source
            for source in self.scan_sources(kind)
            if source.id in scanned
            or any(
                paths_nest(self._resolve_declared_path(source.path), path)
                for path in paths
            )
        ]
        for (left, right), files in shared_source_files(self, near).items():
            if files and scanned & {left, right}:
                raise SourcesShareFiles(kind, left, right, files)

    def _refuse_restricted_prune(
        self, kind: SourceKind, selected: Sequence[AnyScanSource]
    ) -> None:
        """Refuse a pruning scan of *selected* that leaves out a source beside one.

        A prune drops every row that no scanned source claims. A declared source
        over one folder with a scanned source, equal or nested, owns rows the scan
        does not walk, and the prune would drop them as rows of no source.

        Raises:
            ValueError: Naming the unscanned source and the scanned one it shares
                a folder with.
        """
        scanned = {source.id for source in selected}
        for left in self.scan_sources(kind):
            if left.id in scanned:
                continue
            where = self._resolve_declared_path(left.path)
            for right in selected:
                if paths_nest(where, self._resolve_declared_path(right.path)):
                    msg = (
                        f"pruning unsourced rows on a restricted scan would drop "
                        f"the rows of {kind} source {left.id!r}, which shares a "
                        f"folder with {right.id!r} and is not scanned: they would "
                        f"read as claimed by no source. Scan both sources, or "
                        "scan every source."
                    )
                    raise ValueError(msg)

    def _other_sources_claim(
        self, kind: SourceKind, source: ScanSource, claimed: dict[str, ScanClaim]
    ) -> ScanClaim:
        """What the dataset's declared sources of *kind* other than *source* claim.

        Each source's :meth:`source_claim`, also for a source whose path is
        missing, so its rows are spared while its share is unmounted. A scan
        leaves these paths to their sources, and a removal does not drop them.

        *claimed* keeps each source's claim by id, so the passes of one scan walk
        each other source once at most.
        """
        claim = ScanClaim()
        for other in self.scan_sources(kind):
            if other.id != source.id:
                if other.id not in claimed:
                    claimed[other.id] = self.source_claim(other)
                claim = claim | claimed[other.id]
        return claim

    def _absent_source_claims(
        self,
        kind: RawKind,
        source: ScanSource,
        claimed: dict[str, ScanClaim],
        absences: _Absences,
        path: Path,
    ) -> bool:
        """Whether a *kind* source other than *source*, absent now, claims *path*.

        Such a source's files cannot be seen, so a row below its folder is not
        one of a removed file. *claimed* is as for :meth:`_other_sources_claim`.
        """
        for other in self.raw_index_sources(kind):
            if other.id == source.id or absences.of(other) is None:
                continue
            if other.id not in claimed:
                claimed[other.id] = self.source_claim(other)
            if claimed[other.id].claims(path):
                return True
        return False

    def _rescan_claim(
        self,
        source: RawScanSource,
        others: Unclaimed,
        absence: SourceAbsence | None,
    ) -> ScanClaim:
        """What a scan of the tracks or labels *source* replaces before its walk.

        A directory source claims its whole subtree less what *others* claims, so a
        rescan after its patterns narrowed drops the rows of the files it no longer
        takes, while another source over the same folder keeps its rows. A row whose
        file is gone is claimed without building *others*, unless an absent source
        claims it, so a removed file leaves without walking the other present
        sources. The indexer adds the targets of its own
        walk. A file source claims its listed files, and an absent source claims
        nothing (:meth:`_scan_claim`).
        """
        if source.mode == "files" or absence is not None:
            return self._scan_claim(source, absence)
        return _claim_below(self.resolve_source_path(source), others)

    def _name_media(
        self,
        searches: Sequence[tuple[MediaScanSource, Sequence[str | Path]]],
        committed: Sequence[Mapping[str, object]],
        *,
        reassign: bool,
        went_away: Callable[[MediaScanSource], bool],
    ) -> tuple[dict[str, _MediaWalk], PatternRows | None]:
        """Name the plain videos of a scan that has an ``entry_pattern``, unprobed.

        Every source is walked and every video named before one is probed. The walk
        of each source that is returned has the videos that the source's own scan
        probes or takes the measurement of.

        A walk that fails with a file error asks *went_away*, and a source that did
        is left out. The error of any other source is raised.

        Returns:
            The walk of each source by its id, and the rule for the rows. A scan
            without an ``entry_pattern`` walks nothing here and has no rule.
        """
        if all(source.entry_pattern is None for source, _ in searches):
            return {}, None
        # At module level this import changes the order in which the inventory package
        # loads. An MCP server that imports it from two threads can then deadlock.
        from .media.pattern_rows import PatternRows, SourceFiles, settle_files

        found: list[tuple[_MediaWalk, SourceFiles]] = []
        for source, search in searches:
            try:
                walk = _walk_media(
                    self,
                    [user_path(item) for item in search],
                    _media_extensions(source),
                    source.recursive,
                )
            except OSError:
                if not went_away(source):
                    raise
                continue
            files = SourceFiles(
                source=source.id,
                pattern=source.entry_pattern,
                path_root=self.resolve_source_path(source),
                paths=tuple(path for path, _ in walk.candidates),
            )
            found.append((walk, files))
        pattern = PatternRows.before_probe(
            settle_files([files for _, files in found], self.relative_to_root),
            committed,
            reassign=reassign,
            stored_key=self._stored_row_key,
        )
        walks: dict[str, _MediaWalk] = {}
        for walk, files in found:
            chosen = pattern.files.to_scan(files, pattern.probed)
            walks[files.source] = dataclasses.replace(
                walk, candidates=[item for item in walk.candidates if item[0] in chosen]
            )
        return walks, pattern

    def _report_entry_pattern_misses(
        self,
        pattern: PatternRows,
        unread: Collection[str],
        written: Sequence[Mapping[str, object]],
        logs: Mapping[str, FindingLog],
    ) -> None:
        """Report what each ``entry_pattern`` misses, over the rows *written*.

        *unread* has the resolved paths of the files whose probe failed.
        """
        for misses in pattern.files.misses:
            if not misses.missed:
                continue
            kept = pattern.rows_kept(misses, written)
            note = ""
            if kept:
                keeps = "keeps" if len(kept) == 1 else "keep"
                note = f". {len(kept)} of them {keeps} the row that the index has"
            old = [path for key, path in kept.items() if key in unread]
            if old:
                keeps = "keeps" if len(old) == 1 else "keep"
                note += (
                    f". Of these, {len(old)} could not be read and {keeps} the "
                    f"measurement that the index has: {_sampled(old)}"
                )
            _report_pattern_misses(
                logs[misses.source],
                list(misses.missed.values()),
                total=misses.total,
                name="entry_pattern",
                pattern=misses.pattern,
                where=f"video paths below {misses.path_root}",
                hint="",
                missed_problem="entry_pattern_missed",
                unmatched_problem="entry_pattern_unmatched",
                fate="named by it",
                note=note,
            )

    def _search_paths(self, source: ScanSource, log: FindingLog) -> list[str | Path]:
        """What to walk for a *source* that is not absent.

        That is its directory, or each listed file. A file-mode source hands the
        walker its individual files. The media prober and the raw-track walk both
        accept a file in place of a directory, which is what lets one scan path
        serve both modes rather than branching all the way down. A listed file
        that has gone is reported to *log*.
        """
        if source.mode == "files":
            return list(self._source_files(source, log))
        return [self.resolve_source_path(source)]

    def _source_files(self, source: ScanSource, log: FindingLog) -> list[Path]:
        """The listed files of a file-mode source that are actually on disk.

        A listed file that has gone is reported to *log* and skipped: its row
        leaves the index because the file did, while the declaration stays,
        because a share being unmounted is not a decision to un-import. A caller
        asks for no listed file of an absent source, so that the scan reports
        the path once rather than each file.
        """
        base = self.resolve_source_path(source)
        present: list[Path] = []
        for entry in source.files:
            candidate = base / entry
            if candidate.exists():
                present.append(candidate)
            else:
                log.report(
                    "listed_file_missing",
                    f"{candidate} is listed but missing; its row will leave the index",
                    path=candidate,
                )
        return present

    def _rows_claimed_by(
        self,
        kind: SourceKind,
        claim: ScanClaim,
        *,
        series: str | None = None,
        spared: ScanClaim | None = None,
    ) -> int:
        """How many rows of *kind*'s index fall inside *claim* and outside *spared*.

        *series* names the label series a source claimed, whose rows live in that
        series' own index rather than in ``labels_raw/index.csv``.
        """
        if series is not None:
            frame = read_label_series(self, series)
            return sum(
                1
                for row in index_records(frame)
                if self._row_claimed(row, claim, spared)
            )
        try:
            rows = (
                self.read_media_index()
                if kind == "media"
                else _read_tracks_raw_index(
                    self.get_root(_RAW_ROOT_FOR_KIND[kind]) / "index.csv"
                )
            )
        except KeyError:
            return 0
        return sum(1 for row in rows if self._row_claimed(row, claim, spared))

    # ---- Load and save ----

    def load(self, ensure_roots: bool = True) -> Dataset:
        """Read the manifest at :attr:`manifest_path` into this dataset.

        **Reading never writes.** A manifest older than the current format is
        migrated in memory and stays as it is on disk until something saves, so a
        read-only mount works and looking at a legacy dataset does not rewrite
        it.

        The path map of ``MOSAIC_PATH_MAP`` applies to every dataset opened here,
        so a process that mounts the storage elsewhere reads what the manifest and
        the indexes recorded.

        Args:
            ensure_roots: Create the declared root directories. Sources are never
                created, whatever this says -- a source names storage that may be
                unmounted, and a scan is what discovers whether it is there.

        Returns:
            This dataset, so the call chains off the constructor.

        Raises:
            FileNotFoundError: If no manifest is at *manifest_path*.
            ManifestVersionError: If the manifest is newer than this mosaic.
            PathMapError: If ``MOSAIC_PATH_MAP`` is set to a value that is not a
                prefix map.
        """
        resolved = resolve_manifest_path(self.manifest_path)
        self.manifest_path = resolved
        self.manifest = read_manifest(resolved)
        self._path_map = path_map_from_environment()
        self._reverse_path_map = resolved_mounts(reverse_path_map(self._path_map))
        if ensure_roots:
            self._ensure_roots()
        return self

    def save(self) -> None:
        """Write the manifest back, atomically.

        Rewrites the whole file, so it goes out through ``atomic_write``: a
        reader must never see half a manifest, and an interrupted write must not
        leave a dataset without one at all.

        Unknown top-level keys read from disk are written back unchanged. That is
        what lets a field this version stopped modeling survive a load-and-save
        round trip rather than being annihilated by it.

        A file at ``SOURCE_TRACKS_MANIFEST_VERSION`` or above keeps its version,
        also when this object was opened before it was raised. The version is
        read without the manifest lock, which refuses every write on a caching
        mount, so a raise made between the read and the write is lost. The next
        :meth:`declare_source_tracks` raises it again.

        Raises:
            ManifestVersionError: If the file is newer than this mosaic writes.
            OSError: If the file is there and cannot be read.
        """
        declared = declared_manifest_version(self.manifest_path)
        if declared is not None and declared >= SOURCE_TRACKS_MANIFEST_VERSION:
            self.manifest.manifest_version = max(
                self.manifest.manifest_version, declared
            )
        self._ensure_roots()
        write_manifest(self.manifest_path, self.manifest)

    # ---- Helpers ----
    @property
    def base_dir(self) -> Path:
        """Directory holding the dataset manifest (``dataset.yaml``'s parent).

        The dataset-level anchor for config and internal state. Used to locate the
        Job-Contract run-logs (``<base_dir>/.mosaic/runs/``) and to resolve
        root-relative ``abs_path`` values.
        """
        return _dataset_base_dir(self)

    def get_root(self, key: str) -> Path:
        """Return the absolute path for a named dataset root.

        An absolute root is returned as written when it exists, else through the
        path map (``MOSAIC_PATH_MAP``, :meth:`remap_roots`).

        Args:
            key: Root name (e.g. ``"media"``, ``"tracks"``, ``"features"``).

        Returns:
            Absolute path to the root directory.

        Raises:
            KeyError: If *key* does not resolve to a root. The message
                distinguishes the three ways that happens -- undeclared,
                declared with an empty value, and a ``Dataset`` whose roots are
                empty throughout because nothing has read the manifest yet --
                and names the repair for each.
        """
        if key not in self.roots or not self.roots[key]:
            msg = _unresolved_root_message(key, self.roots, self.manifest_path)
            raise KeyError(msg)
        p = user_path(self.roots[key])
        if not p.is_absolute():
            return (_dataset_base_dir(self) / p).resolve()
        return self.resolve_path(p)

    def has_root(self, key: str) -> bool:
        """Return True if *key* is a set (non-empty) root."""
        return key in self.roots and bool(self.roots[key])

    def _root_lookup(self) -> RootLookup:
        """Return the function that finds a root of this dataset by its key.

        It returns ``None`` for a root the dataset does not declare. A converter is
        handed it in place of the dataset.
        """
        return lambda key: self.get_root(key) if self.has_root(key) else None

    def resolve_media_root(self) -> str:
        """Return the root key that holds actual video files.

        Prefers ``media_raw`` (original uploads) when set, falls back to
        ``media`` for backward compatibility with older datasets.
        """
        if self.has_root("media_raw"):
            return "media_raw"
        return "media"

    def set_root(self, key: str, path: str | Path) -> None:
        """Set a named dataset root and create the directory if needed.

        **A root must resolve inside the dataset.** An outside root puts that
        root's ``index.csv`` outside the dataset too. The dataset then stops
        being the thing you can copy, archive or sync.

        Absolute *is* allowed, so long as it lands inside -- the rule is about
        where a root is, not how it is spelled, and the portability pass
        relativizes an inside-absolute root on its next run.

        **What this does not pin is ``abs_path``, and that is deliberate.** An
        individual file may be referenced by absolute path from an index that
        lives inside the dataset -- which is how a second dataset references a
        video living inside a first one without copying it, and what the future
        import gesture will use. Open item O2 resolved to that arrangement rather
        than to shared membership, so the separation is load-bearing: pinning
        ``abs_path`` too would remove the mechanism, not tighten it.

        Validated here rather than on read, the same boundary rule that applies
        to entry names: a dataset that already holds an outside root keeps
        resolving, and looking at a legacy dataset does not raise. The sweeper
        refuses to act on one and declines instead of deleting.

        Args:
            key: Root name (e.g. ``"media_raw"``, ``"tracks"``).
            path: Directory path (absolute or relative to dataset root).

        Raises:
            ValueError: If *path* resolves outside the dataset directory.
        """
        self.roots[key] = str(validate_root_inside(self.base_dir, path, key))
        self._ensure_roots()

    def _ensure_roots(self) -> None:
        # Expanded, not refused: a `~` root cannot be written any more, but a
        # dataset that already holds one must keep loading. Validated on write,
        # tolerated on read -- the same rule an outside root already follows.
        # The directory is the one `get_root` names, so a path map sends a pod
        # to the mount and never creates a directory under the recorded prefix.
        for key, recorded in self.roots.items():
            if recorded:
                self.get_root(key).mkdir(parents=True, exist_ok=True)

    def ensure_roots(self) -> None:
        """Public wrapper so callers can trigger directory creation after mutations."""
        self._ensure_roots()

    def remap_roots(self, path_map: Mapping[str, str]) -> None:
        """Add ``{source_prefix: dest_prefix}`` pairs to this dataset's path map.

        The pairs join the map that ``MOSAIC_PATH_MAP`` gave at load, and a pair
        for a source the map already holds replaces it. :meth:`get_root`,
        :meth:`resolve_path` and the declared source and link paths then resolve
        through the longest matching prefix. The manifest keeps the roots as
        recorded, so a :meth:`save` writes what the machine that wrote it reads.
        A pair for a source the environment maps also stops the cells under that
        source's destination from being written back under the source.
        """
        if not path_map:
            return
        normalized = normalize_path_map(path_map)
        if not normalized:
            return
        merged = dict(self._path_map)
        merged.update(normalized)
        moved = {source for source, _ in normalized}
        self._reverse_path_map = [
            (destination, source)
            for destination, source in self._reverse_path_map
            if source not in moved
        ]
        self._path_map = normalize_path_map(
            {str(source): str(destination) for source, destination in merged.items()}
        )

    def remap_path(self, path: str | Path) -> Path:
        """Remap a single path using the dataset's path_map.

        Applies the longest-matching prefix replacement from the map that
        ``MOSAIC_PATH_MAP`` gave at ``load()``, merged with the pairs of
        :meth:`remap_roots`. Returns the path unchanged if no prefix matches.

        Args:
            path: Path to remap.

        Returns:
            Remapped path, or the original if no mapping applies.
        """
        p = user_path(path)
        if not self._path_map:
            return p
        new_value = _remap_single_path(p, self._path_map)
        return new_value if new_value is not None else p

    def resolve_path(self, stored_path: str | Path, anchor: Path | None = None) -> Path:
        """Resolve a stored path (absolute or relative) to an absolute path.

        Relative paths are resolved against *anchor* (default: dataset root).
        Absolute paths that exist are returned as-is; absolute paths that don't
        exist are tried through this dataset's ``path_map``. With no map an
        absolute path is returned as-is, without a stat.
        """
        p = user_path(stored_path)
        # _dataset_base_dir() creates the directory it returns, so the default
        # anchor is resolved only when a relative path actually needs one; the
        # resolver never reads the anchor for an absolute path.
        base = anchor
        if base is None:
            base = p if p.is_absolute() else _dataset_base_dir(self)
        return resolve_stored_path(p, base, path_map=self._path_map)

    def resolve_paths(self, stored_paths: Iterable[str | Path]) -> list[Path]:
        """Resolve each of *stored_paths* as :meth:`resolve_path` does.

        For a list of thousands of paths: the dataset root and each directory are
        resolved once instead of once per path.
        """
        return resolve_stored_paths(
            stored_paths, lambda: _dataset_base_dir(self), path_map=self._path_map
        )

    def _relative_to_root(self, abs_path: Path) -> str:
        """Convert an absolute path to relative-to-dataset-root for storage.

        Internal paths (inside dataset tree) become relative strings. External
        paths (outside dataset tree) remain absolute, under the source prefix of
        the ``MOSAIC_PATH_MAP`` pair whose destination they lie under.
        """
        resolved = abs_path.resolve()
        stored = stored_form(resolved, _dataset_base_dir(self))
        if stored != str(resolved):
            return stored
        return self.recorded_form(resolved)

    def recorded_form(self, path: Path) -> str:
        """*path* in the form an index records it, under the recorded prefix.

        The environment's pairs declare one storage at two mount points, and an
        index keeps the form of the machine that wrote it. A path under a
        destination prefix is returned under its source prefix. Each destination
        matches as given and resolved, so a mount reached through a symlink
        still matches the path that the symlink leads to. A pair that
        :meth:`remap_roots` added is not reversed.

        Args:
            path: An absolute path.

        Returns:
            *path* under the source prefix of the longest mount it lies under,
            or as it is when it lies under none.
        """
        recorded = _remap_single_path(path, self._reverse_path_map)
        return str(path if recorded is None else recorded)

    def relative_to_root(self, path: str | Path) -> str:
        """Public: dataset-root-relative storage form of *path* (abs stays abs).

        Preferred at cross-module index-writer call sites so stored ``abs_path``
        values are portable across machines / synced datasets. The reader side
        (:meth:`resolve_path`) reverses it. An external path (outside the dataset
        tree) is returned absolute, and under the source prefix of the
        ``MOSAIC_PATH_MAP`` pair whose destination it lies under, so an index
        written in a pod keeps the form that the submitting machine reads. A pair
        that :meth:`remap_roots` added says the files moved and is not reversed.
        """
        return self._relative_to_root(user_path(path))

    def rewrite_index_paths(
        self, path_map: Mapping[str, str], dry_run: bool = False
    ) -> dict[str, int]:
        """
        Permanently rewrite abs_path in all index CSV files on disk.

        A clocks index that mosaic did not write is left as it is.

        Args:
            path_map: {old_prefix: new_prefix} mapping
            dry_run: If True, report what would change without writing

        Returns:
            Dict of {index_path: num_paths_changed}
        """
        normalized = normalize_path_map(path_map)
        if not normalized:
            return {}

        def rewrite_index(index: DatasetIndex) -> int:
            """Remap ``abs_path``, plus the index's other columns holding a path.

            Most index rows carry exactly one path. The rows that carry a
            second one (the tracker's source video, its ``.pv``) name it here
            rather than in the row class, because this is a raw CSV pass with
            no row type to consult.
            """

            def build(base: pd.DataFrame) -> IndexBuild[int]:
                named = ("abs_path", *index.path_columns)
                columns = [c for c in named if c in base.columns]
                if not columns or _foreign_clocks_index(index, base):
                    return IndexBuild(None, 0)
                df = base.copy()
                changed = 0
                for col in columns:
                    new_paths = []
                    for p in df[col]:
                        if not str(p):
                            new_paths.append(p)
                            continue
                        remapped = _remap_single_path(user_path(str(p)), normalized)
                        if remapped is not None and str(remapped) != p:
                            new_paths.append(str(remapped))
                            changed += 1
                        else:
                            new_paths.append(p)
                    df[col] = new_paths
                return IndexBuild(df if changed > 0 else None, changed)

            return _rewrite_index_cells(index.path, build, dry_run=dry_run)

        # Which files are indexes is one question, answered in one place
        # (``dataset_indexes``). This pass and ``make_portable`` both read it,
        # so a new tracker root is portable in both passes or in neither.
        results: dict[str, int] = {}
        for index in iter_dataset_indexes(self, INDEX_PATH_COLUMNS):
            count = rewrite_index(index)
            if count > 0:
                results[str(index.path)] = count

        return results

    def make_portable(self, dry_run: bool = False) -> dict[str, int]:
        """Convert all internal absolute paths to relative (to dataset root).

        Only needed for datasets created before relative-path support.
        Idempotent — safe to call multiple times. Already-relative paths
        are left unchanged. A clocks index that mosaic did not write is left as it
        is.

        Args:
            dry_run: If True, report what would change without writing.

        Returns:
            Dict of ``{file_path: num_paths_changed}``.
        """
        root = _dataset_base_dir(self)
        results: dict[str, int] = {}

        def _make_rel(abs_str: str) -> tuple[str, bool]:
            """Try to make *abs_str* relative to dataset root.
            Returns (new_str, changed)."""
            p = Path(abs_str)
            if not p.is_absolute():
                return abs_str, False  # already relative
            try:
                rel = str(p.resolve().relative_to(root))
                return rel, rel != abs_str
            except ValueError:
                return abs_str, False  # external — keep absolute

        # --- 8a. Roots in dataset.yaml ---
        roots_changed = 0
        new_roots = {}
        for k, v in self.roots.items():
            if not v:
                new_roots[k] = v
                continue
            new_val, changed = _make_rel(v)
            new_roots[k] = new_val
            if changed:
                roots_changed += 1
        if roots_changed > 0:
            if not dry_run:
                self.roots = new_roots
                self.save()
            results["dataset.yaml (roots)"] = roots_changed

        # --- 8b. Index CSVs: convert abs_path column ---
        def _convert_index(index: DatasetIndex) -> int:
            """Convert abs_path and the index's other path columns to relative."""

            def build(base: pd.DataFrame) -> IndexBuild[int]:
                if _foreign_clocks_index(index, base):
                    return IndexBuild(None, 0)
                df = base.copy()
                total_changed = 0
                for col in ("abs_path", *index.path_columns):
                    if col not in df.columns:
                        continue
                    new_vals = []
                    for val in df[col]:
                        if not str(val):
                            new_vals.append(val)
                            continue
                        new_val, changed = _make_rel(str(val))
                        new_vals.append(new_val)
                        if changed:
                            total_changed += 1
                    df[col] = new_vals
                return IndexBuild(df if total_changed > 0 else None, total_changed)

            return _rewrite_index_cells(index.path, build, dry_run=dry_run)

        # One enumeration, shared with ``rewrite_index_paths``. No pass visits
        # ``labels`` and ``features`` in bespoke blocks, appends each tracker
        # root separately, or omits the inference roots.
        for index in iter_dataset_indexes(self, INDEX_PATH_COLUMNS):
            count = _convert_index(index)
            if count > 0:
                results[str(index.path)] = count

        # --- 8c. run_info.json files (frame extraction manifests) ---
        # Not an index, so it is not in the enumeration above: a run manifest is
        # a JSON blob a frame-extraction run wrote, and the shared walk is about
        # ``index.csv`` files.
        if self.has_root("frames"):
            frp = self.get_root("frames")
            if frp.exists():
                for ri_path in frp.rglob("run_info.json"):
                    try:
                        data = json.loads(ri_path.read_text())
                    except Exception:
                        continue
                    changed = 0
                    # output_dir -> relative to dataset root
                    if "output_dir" in data:
                        new_val, did_change = _make_rel(data["output_dir"])
                        if did_change:
                            data["output_dir"] = new_val
                            changed += 1
                    # video_path -> relative to dataset root
                    if "video_path" in data:
                        new_val, did_change = _make_rel(data["video_path"])
                        if did_change:
                            data["video_path"] = new_val
                            changed += 1
                    # files[].path -> relative to run_info.json
                    for f in data.get("files", []):
                        if "path" in f:
                            recorded = str(f["path"])
                            relative = manifest_file_path(recorded)
                            if relative != recorded:
                                f["path"] = relative
                                changed += 1
                    if changed > 0:
                        if not dry_run:
                            ri_path.write_text(json.dumps(data, indent=2, default=str))
                        results[str(ri_path)] = changed

        return results

    @staticmethod
    def _read_index_frame_or_none(path: Path) -> pd.DataFrame | None:
        """An index CSV as a frame, or ``None`` when it holds no header at all.

        The raw-CSV counterpart of the "absent is empty" rule the typed indexes
        follow. A truncated write, an interrupted scan, or a sync that landed the
        inode without the bytes leaves a present file saying nothing; reading it
        raised ``EmptyDataError`` out of the whole-dataset hygiene passes, so one
        such file stopped ``reindex`` and ``make_portable`` over every other root
        with a message that named no path.

        Every cell is read as its text, an empty cell as ``""``. A pass that
        rewrites one column then writes every other cell back as it was read:
        a ``follows_gap`` of ``false`` stays ``false``, and a blank cell beside a
        ``chunk_first`` of ``0`` leaves it ``0`` rather than ``0.0``.
        """
        frame = read_index_frame(path)
        return None if frame.columns.empty else frame

    def _located_table(
        self, run_id: str, entry: Entry, facts: ConversionFacts | None = None
    ) -> TableReference | None:
        """The table that variant *run_id* holds for *entry*, here or through a link.

        A table a linked dataset holds counts as this dataset's, so a conversion
        skips an entry its source already converted and writes no own row or
        table for it. *facts* answer for the variants they cover, as in
        ``_conversion_is_current``; without them the merged rows are read for
        this entry alone.
        """
        if facts is not None and run_id in facts.variants:
            return facts.located_table(run_id, *entry)
        return located_row_table(self, run_id, entry)

    def _conversion_storage(
        self,
        variant: str,
        entry: Entry,
        *,
        overwrite: bool,
        store: TrackStorage | None,
        facts: ConversionFacts | None,
    ) -> tuple[TableReference | None, TrackStorage]:
        """Whether a conversion of *entry* has anything to do, and where its table goes.

        Returns:
            The table that is kept, ``None`` for an entry that is converted, and
            the storage that a conversion of the entry writes.
        """
        located = (
            None
            if overwrite and store is not None
            else self._located_table(variant, entry, facts)
        )
        storage = storage_to_write(located, store)
        if (
            not overwrite
            and located is not None
            and conversion_is_done(
                located,
                store,
                current=self._conversion_is_current(variant, *entry, facts),
            )
        ):
            return located, storage
        return None, storage

    def _replaced_table(
        self,
        storage: TrackStorage,
        facts: ConversionFacts | None,
        variant: str,
        entry: Entry,
        out_path: Path,
        notes: list[str],
    ) -> ReplacedTable | None:
        """The stored file that a row of *storage* for *entry* will replace.

        Called before the entry is converted, so that a table published while it
        converts is another file than the one noted. The file of the replaced
        row is noted only when it is, by device and inode, the file at
        *out_path*, where the conversion would write. A row of a copied dataset
        can name the original's file by an absolute path, and that file is not
        this dataset's to remove.

        Returns:
            The note, or ``None`` when a table is stored, no own row of a stored
            table records the digest of its bytes, there is no file, the row
            names another file, or a file cannot be examined. The last two add a
            line to *notes* that says why the file stays.
        """
        if storage != "source" or facts is None:
            return None
        recorded = facts.replaceable.get(entry, {}).get(variant)
        if recorded is None:
            return None
        cell, output_digest = recorded
        try:
            path = self.resolve_path(cell)
            identity = file_identity(path)
            if identity is None:
                return None
            if identity != file_identity(out_path):
                notes.append(
                    f"[WARN] kept the stored table {path}: the row names it, and "
                    f"the conversion would write {out_path}, which is another file"
                )
                return None
            stamp = file_stamp(out_path)
        except OSError as error:
            notes.append(
                f"[WARN] kept the stored table of {entry_token(*entry)!r}, which "
                f"cannot be examined: {error}"
            )
            return None
        if stamp is None:
            return None
        return ReplacedTable(out_path, variant, entry, stamp, output_digest)

    def _converted_output(
        self,
        storage: TrackStorage,
        converter: TrackConverter[TrackConvertParams],
        params: TrackConvertParams,
        hints: EntryHints,
        *,
        raw_row: pd.Series,
        src_path: Path,
        entry: Entry,
        source: str,
        bounds: Callable[[], ConversionBounds],
        out_path: Path,
        execution_id: str | None,
    ) -> ConversionOutput:
        """Convert the raw file of one entry into the table that *storage* keeps."""
        source_md5 = text_cell(raw_row.get("md5", ""))

        def convert(of_hints: EntryHints) -> pd.DataFrame:
            input_path = converter.input_file(
                src_path, params, source_md5, self._root_lookup()
            )
            return convert_entry_table(
                converter,
                input_path,
                params,
                of_hints,
                entry=entry,
                source=source,
                bounds=bounds,
            )

        if storage == "source":
            return measured_output(
                convert,
                hints,
                source=src_path,
                converter=converter,
                params=params,
                raw_row={str(name): cell for name, cell in raw_row.items()},
                entry=entry,
            )
        return stored_output(convert(hints), out_path, execution_id)

    @staticmethod
    def _consumed_composition(
        facts: ConversionFacts | None,
        entry: tuple[str, str],
        rows: Iterable[Mapping[str, object]],
    ) -> str:
        """The composition that a table of *entry* records as its raw source.

        The composition the *facts* hold for the entry, which the run composed from
        the digests it filled. Without it, the composition of *rows*, the raw rows of
        the entry that the call was handed: a row whose digest or companion digest
        is blank leaves it empty.
        """
        if facts is not None and entry in facts.current:
            return facts.current[entry]
        cells = [
            {str(column): text_cell(cell) for column, cell in row.items()}
            for row in rows
        ]
        found = tracks_raw_compositions(cells).get(entry)
        return "" if found is None else found.digest

    def _conversion_is_current(
        self,
        run_id: str,
        group: str,
        sequence: str,
        facts: ConversionFacts | None = None,
    ) -> bool:
        """Whether an existing table was made from what its sources hold *now*.

        The existence of the output says only that *this recipe* has *a* table for
        this entry; it says nothing about which bytes went into it. A scan updates
        ``tracks_raw/index.csv`` and the per-sequence composition, and without this
        the conversion that follows skips on existence alone -- leaving a table,
        and an index row claiming a composition, that disagree with the files they
        name, under a command that reported success.

        **A table that no row describes is not current**: it is what a run killed
        between writing the table and its row leaves, and skipping it would leave it
        out of the index for good. The conversion makes it again and writes the row.

        Answers **True when it cannot tell** whether a described table is stale, so
        the recorded composition is used as evidence of staleness and never as
        evidence of currency: a row whose composition is blank, or whose raw rows
        compose none because a member has no digest, keeps skipping rather than
        recomputing every entry on every call. What the raw rows compose is read
        from ``tracks_raw/index.csv`` through the verified view, so a
        ``sequences.csv`` that is stale or absent changes no answer.

        **A row that the raw index says was made from a file that has changed is
        not current** (:func:`~mosaic.core.pipeline.tracks_index.changed_rows`):
        a row that keeps no table, and a stored one beside such a row of the same
        file. A row without a composition shows it no other way.

        **A table whose entry's media moved is not current**: a re-probe changes the
        rate that timed it and the bounds that it was checked against, so the
        entry is made again, and its row then records the media. So is a table
        timed at a measured rate whose row records no media
        (:func:`~mosaic.core.pipeline.tracks_index.media_drift`).

        *facts*, read once by the run that makes the call, answer for the variants
        they cover. Without them the index and the source compositions, composed
        from the raw index, are read for this entry alone.
        """
        if facts is not None and run_id in facts.variants:
            return facts.is_current(run_id, group, sequence)
        index = tracks_rows(self)
        rows = index[
            (index["run_id"] == run_id)
            & (index["group"] == group)
            & (index["sequence"] == sequence)
        ]
        if rows.empty:
            return False
        if media_drift(self, rows):
            return False
        of_variant = index[index["run_id"] == run_id]
        if (of_variant["storage"] != "").any():
            latest = {
                (record["group"], record["sequence"]): record
                for record in index_records(of_variant)
            }
            changed = changed_rows(self, list(latest.values()), self._raw_track_rows())
            if any(
                (record["group"], record["sequence"]) == (group, sequence)
                for record in changed
            ):
                return False
        current = consumed_composition_for(self, group, sequence, ("tracks_raw",))
        if not current:
            return True
        recorded = text_cell(rows.iloc[-1].get("consumed_composition", ""))
        return not recorded or recorded == current

    def _warn_superseded_entries(
        self,
        covered: set[tuple[str, str]],
        formats: Collection[str],
        raw_rows: pd.DataFrame,
        *,
        unread: Collection[str],
        left_out: Collection[str],
    ) -> None:
        """Say when the index holds entries no current raw source claims.

        A converter that changes how it spells an entry writes rows under the new
        names without touching the old ones, so both resolve and every feature
        runs over each sequence twice. That is the visible consequence of
        ``calms21_npy`` 0.2, which stopped spelling its ids as slash paths.

        A raw row that names its sequence claims that entry, whether or not its
        file converted. The entries of a file that names none are known only from
        its listing. So nothing is named while such a file of this call failed
        (*unread*, the paths as the raw index stores them): any abandoned entry
        could be one of its own. Likewise, no unlabelled table is named while
        this call left such a file out (*left_out*), because an unlabelled table
        records no format.

        *covered* is every entry this conversion reached -- written, or skipped
        because it was already current -- collected as the branches walked them
        rather than predicted, since an enumerable format expands one file into
        many sequences that its raw row does not name. Anything indexed, not in
        it and named by no row of *raw_rows* is a spelling no source produces any
        more. Only the entries of tables that a conversion from one of *formats*
        wrote are compared, because a call converting one format reaches no entry
        of another and says nothing about them.

        The previous test was "an entry this call did not rewrite", which named
        **every** entry on a cached re-run: a conversion that correctly writes
        nothing has rewritten nothing. It then printed a deletion remedy for
        tables that were perfectly good.

        Reported rather than repaired: deleting tables this call did not write is
        exactly the rename M1's migration rule forbids. The command of each
        variant names its abandoned entries alone, and deletes no file: an entry
        whose raw file was removed is among them, and its table may be wanted.
        """
        claimed = covered | {
            (group, sequence)
            for group, sequence in (
                raw_row_cells(row) for _, row in raw_rows.iterrows()
            )
            if sequence
        }
        abandoned: dict[str, list[dict[str, str]]] = {}
        for row in index_records(read_tracks_index(self)):
            producer = row["producer"]
            if (
                (row["group"], row["sequence"]) not in claimed
                and _from_formats(producer, formats)
                and (producer or not left_out)
            ):
                abandoned.setdefault(row["run_id"], []).append(row)
        gone = sorted(
            {
                (row["group"], row["sequence"])
                for rows in abandoned.values()
                for row in rows
            }
        )
        if not gone:
            return
        if unread:
            files = sorted(str(self.resolve_path(path)) for path in unread)
            listing = ", ".join(files[:5])
            more = f" and {len(files) - 5} more" if len(files) > 5 else ""
            print(
                "[convert_all_tracks] Entries in tracks/index.csv that no raw "
                "source claims are not reported, because these files could not "
                f"be read: {listing}{more}.",
                file=sys.stderr,
            )
            return
        if not covered:
            return
        listing = ", ".join(f"({g!r}, {s!r})" for g, s in gone[:5])
        more = f" and {len(gone) - 5} more" if len(gone) > 5 else ""
        commands = "".join(
            "\n    "
            + "; ".join(
                drop_rows_lines(
                    self.manifest_path,
                    variant,
                    repr(sorted((row["group"], row["sequence"]) for row in rows)),
                )
            )
            for variant, rows in sorted(abandoned.items())
        )
        stored = any(
            not is_source_row(row) for rows in abandoned.values() for row in rows
        )
        removed = (
            "An entry whose raw file was removed is listed as well: leave it out "
            "of the command to keep "
        )
        if stored:
            removed += "it, because its table cannot be made again without that file."
            tables = (
                "\n  The tables stay on disk, and delete_files=True removes them too."
            )
        else:
            removed += "its row, which cannot be read without that file."
            tables = ""
        print(
            f"[convert_all_tracks] {len(gone)} entr"
            f"{'y' if len(gone) == 1 else 'ies'} in tracks/index.csv "
            f"{'is' if len(gone) == 1 else 'are'} claimed by no current raw "
            f"source: {listing}{more}.\n"
            "  Their rows stay, and they stay entries of the dataset, until you "
            "drop them. A converter that changed how it spells an entry leaves "
            f"its old spelling so. {removed} To drop the rows, run in "
            f"Python:{commands}{tables}",
            file=sys.stderr,
        )

    def drop_entries(
        self,
        *,
        scope: Scope,
        delete_files: bool = False,
        run_id: Optional[str] = None,
    ) -> int:
        """Remove ``(group, sequence)`` rows from the standardized-tracks index.

        The cleanup half of a rename. When a converter changes how it spells an
        entry -- as ``calms21_npy`` did at version 0.2 -- a re-conversion writes
        rows under the new names while the old ones stay, pointing at parquets
        that also stay. Both then resolve, and every feature runs over each
        sequence twice.

        Nothing removes them automatically: conversion deleting tables it did not
        write is exactly the rename this milestone's migration rule forbids. So
        the conversion warns, naming what it superseded, and this is the one call
        that acts on it.

        Args:
            scope: Which entries to drop, as
                :class:`~mosaic.core.scope.Scope`. Required, and it must name
                entries. This call deletes index rows, and an omitted selector
                would mean every row of the index. A camera-addressed selector
                narrows to the ``(group, sequence)`` pairs it names, since a
                tracks row is keyed without a camera.
            delete_files: Also unlink each row's parquet and its appearance
                table, after the rows are dropped. A file that a remaining row
                of the index names stays, and so does one outside the tracks
                root. A row of storage ``source`` has none.
                Off by default -- an orphaned table is recoverable, a deleted
                one is not.
            run_id: Drop only this variant's rows for those entries. ``None``,
                the default, drops every variant -- which is what a rename
                cleanup wants, and what this did when an entry could only have
                one row. Name one to retire a single recipe and keep the rest,
                which is also how an entry stops being ambiguous.

        Returns:
            How many index rows were dropped.

        Raises:
            ValueError: *scope* names groups or sequences instead of entries.
        """
        if scope.groups is not None or scope.sequences is not None:
            raise ValueError(
                f"drop_entries deletes the rows it is given and does not "
                f"enumerate an index to find them, and {scope!r} names groups "
                f"or sequences. Resolve them with Dataset.resolve_scope first "
                f"and pass Scope(entries=[...])."
            )
        wanted = scope.entry_pairs or set()
        if not wanted:
            return 0
        dropped = self._drop_tracks_rows(
            lambda row: (
                (row["group"], row["sequence"]) in wanted
                and (run_id is None or row["run_id"] == run_id)
            )
        )
        if delete_files:
            self._unlink_tracks_tables(dropped)
        return len(dropped)

    def drop_raw_tracks(self, directories: Iterable[Path]) -> DroppedImport:
        """Remove an import's raw rows and every table converted from its files.

        An import's files lie in the directories it was written to. The raw rows
        under them go first, then the rows of ``tracks/index.csv`` whose
        ``source_abs_path`` lies under them, in every variant, and then those
        rows' tables and appearance tables. A table of the same entry converted
        from other files stays, and so does a variant derived from a removed
        table, which no longer names its raw source.

        The raw rows go first, so a conversion that writes its rows after that
        write finds no raw row to keep them for. Two writes happen one after the
        other and never nested. A call stopped between them, or before the
        projection is rewritten, leaves rows whose raw rows are gone or a stale
        projection, and the next call over the same directories removes them with
        their tables and rewrites the projection, so the call is idempotent. A call
        that finds nothing to remove and a current projection writes nothing.

        Args:
            directories: The directories of the import's files. A relative path
                is read from the dataset's directory, as a stored path is.

        Returns:
            The rows removed from each index.

        Raises:
            DirectIndexWriteRefused: An attempt is recording this process's writes.
        """
        claim = ScanClaim.over_directories(self.resolve_path(d) for d in directories)
        kept = self._remove_claimed_raw_rows("tracks", claim)
        dropped = self._drop_tracks_rows(
            lambda row: self._row_claimed(row, claim, column="source_abs_path")
        )
        self._write_tracks_raw_compositions(kept.rows, if_changed=True)
        self._unlink_tracks_tables(dropped)
        return DroppedImport(raw=tuple(kept.removed), tracks=tuple(dropped))

    def _drop_tracks_rows(
        self, selected: Callable[[Mapping[str, str]], bool]
    ) -> list[dict[str, str]]:
        """Remove the rows of ``tracks/index.csv`` that *selected* names, in one write.

        Returns:
            The removed rows. Nothing is written when no row is selected or the
            index is absent.
        """
        path = tracks_index_path(self)
        if not path.exists():
            return []

        def drop(base: pd.DataFrame) -> IndexBuild[list[dict[str, str]]]:
            frame = adopt_legacy_columns(base)
            rows = index_records(frame)
            gone = [selected(row) for row in rows]
            if not any(gone):
                return IndexBuild(None, [])
            return IndexBuild(
                frame[[not removed for removed in gone]],
                [row for row, removed in zip(rows, gone, strict=True) if removed],
            )

        return write_index_file(path, drop, dataset_dir=self.base_dir)

    def _unlink_tracks_tables(self, rows: Iterable[Mapping[str, str]]) -> None:
        """Unlink the table and appearance table of each of *rows*, dropped rows.

        A file that a remaining row of the index names stays. It is compared by
        device and inode, because two spellings of a path are one file on a file
        system that ignores letter case or Unicode normalization, and so are a
        symlink or a hard link and the file. A remaining row that cannot be
        examined keeps the files that it may name: those of its file name, and
        those that a hard link gives a second name. A line on standard error
        names each of them. A symlink of another name that cannot be examined
        keeps nothing. Not recognized is a row that reaches a file under another
        name in neither of these ways, as through a mount of that one file or a
        Windows short name.

        A file also stays when it cannot be examined itself, and when it resolves
        to a place outside this dataset's tracks root, which holds the appearance
        tables too: a row of a copied dataset can name the original's file by an
        absolute path. A line on standard error says so. The index is read only
        when there is a file to delete.
        """
        doomed: dict[Path, os.stat_result] = {}
        base = self.base_dir
        for cell in _tracks_row_cells(rows):
            path = self._placed_file(base, cell)
            try:
                path = self.resolve_path(cell)
                doomed[path] = path.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as error:
                print(
                    f"[WARN] kept {path} of the dropped rows, which cannot be "
                    f"examined: {error}",
                    file=sys.stderr,
                )
        if not doomed:
            return
        held = self._files_of_remaining_rows(doomed)
        root = self.get_root("tracks").resolve()
        outside = 0
        for path in doomed:
            if path in held:
                continue
            if lies_within(path.resolve(), (root,)):
                path.unlink(missing_ok=True)
            else:
                outside += 1
        if outside:
            print(
                f"[WARN] kept {outside} file(s) of the dropped rows: they lie "
                f"outside {root}, the tracks root of this dataset, so they may "
                "belong to another one",
                file=sys.stderr,
            )

    def _files_of_remaining_rows(
        self, doomed: Mapping[Path, os.stat_result]
    ) -> set[Path]:
        """The files of *doomed* that a row of the tracks index names or may name.

        A remaining row is examined only where its file can be one of *doomed*:
        it has the file name of one, in any letter case and normalization, or it
        is a symlink, which each directory is listed once to find, or a file of
        *doomed* has a second name by a hard link, which any row can then spell.

        Prints a line for each file that is kept for a row that cannot be
        examined.
        """
        by_name: dict[str, set[Path]] = {}
        by_identity: dict[tuple[int, int], set[Path]] = {}
        hard_linked: set[Path] = set()
        for path, status in doomed.items():
            for name in (path.name, path.resolve().name):
                by_name.setdefault(folded_name(name), set()).add(path)
            by_identity.setdefault((status.st_dev, status.st_ino), set()).add(path)
            if status.st_nlink > 1:
                hard_linked.add(path)

        held: set[Path] = set()
        unexamined: dict[Path, tuple[Path, OSError]] = {}
        symlinks: dict[Path, frozenset[str] | None] = {}
        remaining = index_records(read_tracks_index(self))
        base = self.base_dir
        for cell in _tracks_row_cells(remaining):
            path = self._placed_file(base, cell)
            name = folded_name(path.name)
            if not hard_linked and name not in by_name:
                if path.parent not in symlinks:
                    symlinks[path.parent] = _symlink_names(path.parent)
                links = symlinks[path.parent]
                if links is not None and name not in links:
                    continue
            try:
                identity = file_identity(path)
            except OSError as error:
                for kept in by_name.get(name, set()) | hard_linked:
                    unexamined.setdefault(kept, (path, error))
                continue
            if identity is not None:
                held |= by_identity.get(identity, set())
        for kept, (path, error) in unexamined.items():
            if kept not in held:
                print(
                    f"[WARN] kept {kept} of the dropped rows: a remaining row "
                    f"names {path}, which cannot be examined and may be the same "
                    f"file: {error}",
                    file=sys.stderr,
                )
        return held | unexamined.keys()

    def _placed_file(self, base: Path, cell: str) -> Path:
        """Where *cell* places a file, without following a symlink of its path.

        A relative cell lies under *base*, the dataset's folder.

        A share that refuses examination does not stop it, so an absolute cell
        there is taken under the dataset's path map where a pair matches it.
        """
        path = user_path(cell)
        if not path.is_absolute():
            return base / path
        try:
            return self.resolve_path(path)
        except OSError:
            return self.remap_path(path)

    def _on_replaced_tables(
        self, replaced: list[ReplacedTable], after_commit: AfterCommit | None
    ) -> Callable[[Sequence[ReplacedTable]], None]:
        """What a committer does with the stored tables that its rows replaced.

        They are collected in *replaced*, for one removal at the end. Outside
        attempt mode the run that succeeds removes them itself, and a run that
        ends early leaves them. In attempt mode the rows are not committed yet:
        the removal of all that *replaced* then holds is handed to *after_commit*
        as one step, and without it the files stay.
        """

        def on_replaced(found: Sequence[ReplacedTable]) -> None:
            if not replaced and after_commit is not None and attempt_mode_active():
                remove = functools.partial(self._remove_replaced_tables, replaced)
                after_commit("replaced tracks tables", remove)
            replaced.extend(found)

        return on_replaced

    def _remove_replaced_tables(self, replaced: Sequence[ReplacedTable]) -> None:
        """Remove the files of *replaced* that nothing says are still wanted.

        Every file stays while the dataset has uncommitted rows
        (:func:`~mosaic.core.pipeline.commit.refuse_uncommitted_rows`), because a
        commit of them can row a table at the path of one. Otherwise a file is
        removed only when all of this holds: the committed row of its entry says
        ``source``; no row of the index names it, compared by device and inode as
        :meth:`_unlink_tracks_tables` does; the digest of its bytes is the one
        that the replaced row recorded, so it is not a table that another writer
        published before the conversion started; and it is still the file that
        was noted, by inode, size and modification time. Anything that cannot be
        examined or read keeps the file, and a line on standard error says so.
        """
        from .pipeline.commit import UncommittedRows, refuse_uncommitted_rows

        kept = f"[WARN] kept {len(replaced)} replaced tracks table(s)"
        try:
            refuse_uncommitted_rows(self.base_dir)
        except UncommittedRows as pending:
            batches = ", ".join((*pending.batches, *pending.finished_batches))
            print(
                f"{kept}, since these batches hold rows that are not committed: "
                f"{batches}. The files do no harm. {_REPLACED_TABLES_STAY}",
                file=sys.stderr,
            )
            return
        except Exception as error:
            print(
                f"{kept}, since the uncommitted rows cannot be listed: {error}",
                file=sys.stderr,
            )
            return
        try:
            rows = index_records(read_committed_tracks_index(self))
            held = {file_identity(path) for path in self._tracks_row_files(rows)}
            converted_on_read = {
                (row["run_id"], row["group"], row["sequence"])
                for row in rows
                if is_source_row(row)
            }
        except (OSError, ValueError, IndexGenerationStale) as error:
            print(
                f"{kept}, since the tracks index cannot be examined: {error}",
                file=sys.stderr,
            )
            return
        for table in replaced:
            if (table.variant, *table.entry) not in converted_on_read:
                continue
            try:
                identity = file_identity(table.path)
                if identity is None or identity in held:
                    continue
                if file_digest(table.path) != table.output_digest:
                    continue
                # Asked last, so that a file published while the digest was read
                # is not removed for the bytes of the one before it.
                if file_stamp(table.path) == table.stamp:
                    table.path.unlink(missing_ok=True)
            except OSError as error:
                print(
                    f"[WARN] kept the replaced tracks table {table.path}: {error}",
                    file=sys.stderr,
                )

    def _tracks_row_files(self, rows: Iterable[Mapping[str, str]]) -> Iterator[Path]:
        """Yield the table and the appearance table that each tracks row names."""
        for cell in _tracks_row_cells(rows):
            yield self.resolve_path(cell)

    def reindex_features(
        self,
        feature: str | None = None,
        *,
        dry_run: bool = True,
    ) -> dict[str, int]:
        """Reconcile feature index CSVs with the parquet files on disk.

        Drops index rows whose ``abs_path`` no longer resolves to an existing
        file (e.g. outputs deleted by hand), leaving every still-present entry
        intact. Paths are resolved with :meth:`resolve_path`, so rows that are
        merely *relocated* (a moved or synced dataset) are **kept**, not pruned
        -- for those, use :meth:`make_portable` / :meth:`rewrite_index_paths`.
        Never deletes parquet files; touches the ``index.csv`` files only. The
        ``index.csv`` is the source of truth for what-ran, so this fully
        reconciles state (there is no separate store to keep in sync). An index
        that an unfinished reconcile move names keeps every row, as in
        :meth:`reindex`.

        Args:
            feature: Restrict to a single feature storage name. If None, every
                feature under ``features/`` is reconciled.
            dry_run: If True (default), report what would be dropped without
                writing. Set False to actually rewrite the indexes.

        Returns:
            ``{index_csv_path: num_rows_dropped}`` for every index with drops.
        """
        from .pipeline.dataset_indexes import feature_storages
        from .pipeline.index import feature_index, feature_index_path

        # Guarded before the named branch, not only the listing one:
        # ``feature_storages`` answers an unset root with ``[]``, but
        # ``feature_index_path`` would raise ``KeyError`` from ``get_root``.
        if not self.roots.get("features"):
            return {}

        names = [feature] if feature is not None else feature_storages(self)

        results: dict[str, int] = {}
        moving = self._indexes_mid_move()
        for name in names:
            idx_path = feature_index_path(self, name)
            if not idx_path.exists() or self._kept_for_move(idx_path, moving):
                continue
            dropped = feature_index(idx_path).prune_missing(
                self.resolve_path, dry_run=dry_run
            )
            if len(dropped) == 0:
                continue
            results[str(idx_path)] = len(dropped)

        return results

    def reindex(
        self, root: str | None = None, *, dry_run: bool = True
    ) -> dict[str, int]:
        """Reconcile every index in the dataset against the files on disk.

        Root-agnostic. Drops index rows whose ``abs_path``
        no longer resolves to an existing file and leaves every still-present row
        intact -- the same rule :meth:`reindex_features` applies to ``features/``
        alone, over every root that has an ``IndexCSV`` behind it: ``tracks``, and
        each tracker and inference root under ``_tracking``.

        **A tracks row of storage** ``source`` **is kept**: it records no file.

        **Relocated is not missing.** Paths resolve through :meth:`resolve_path`,
        so a moved or synced dataset keeps its rows; for those,
        :meth:`make_portable` is the pass that wants running. Never deletes
        anything but rows.

        **Why the ``_tracking`` roots matter here.** No other reindex, prune or
        portability pass reaches them. A tracker working directory removed by
        hand would leave a row naming it forever. This pass also repairs what
        the tracker sweeper leaves: the sweeper drops only the rows *it*
        invalidates, and everything deleted by hand is this pass's to repair.

        **An unfinished move keeps its index.** A reconcile move that was cut off
        leaves rows that name the directory it moved, and the next
        ``reconcile --apply`` remaps them. Until then the index keeps every row,
        and the skip is printed to standard error.

        **The run rows of a variant of unknown camera.** For a tracker variant that
        names no camera, on entries of several cameras, they may tell ``reconcile``
        which camera it read. Dropping them is said on standard error.

        Args:
            root: Restrict to one root key. If None, every registered root is
                reconciled.
            dry_run: If True (default), report what would be dropped without
                writing.

        Returns:
            ``{index_csv_path: num_rows_dropped}`` for every index with drops.
        """
        return self._reindex(root, dry_run=dry_run)

    def _reindex(
        self,
        root: str | None = None,
        *,
        dry_run: bool,
        moved: Collection[str] | None = None,
    ) -> dict[str, int]:
        """The body of :meth:`reindex`, which a reconcile pass runs with *moved*.

        Args:
            root: As in :meth:`reindex`.
            dry_run: As in :meth:`reindex`.
            moved: The tracks variants that the calling reconcile pass moved. Such a
                pass keeps the run rows of every other variant of unknown camera, so
                that the next one decides from the same records.

        Returns:
            As in :meth:`reindex`.
        """
        from .pipeline.dataset_indexes import iter_dataset_indexes, reconcilable_index
        from .pipeline.tracking_roots import TRACKING_ROOTS

        results: dict[str, int] = {}
        moving = self._indexes_mid_move()
        # Read before the loop drops rows of the tracks index.
        undecided = self._variants_of_unknown_camera()
        held = undecided.difference(moved) if moved is not None else frozenset[str]()
        for index in iter_dataset_indexes(self):
            if root is not None and index.root_key != root:
                continue
            factory = reconcilable_index(index.root_key)
            if factory is None or not index.path.exists():
                continue
            if self._kept_for_move(index.path, moving):
                continue
            opened = factory(index.path)
            keep: frozenset[str] = frozenset()
            spec = TRACKING_ROOTS.get(index.root_key)
            if undecided and spec is not None and spec.retention == "tracker":
                keep = held
                missing = opened.prune_missing(self.resolve_path, dry_run=True)
                evidence = (
                    undecided & {str(run_id) for run_id in missing["run_id"]}
                    if len(missing)
                    else frozenset[str]()
                )
                if kept := sorted(evidence & held):
                    print(
                        f"[reindex] kept the run rows of {', '.join(kept)} in "
                        f"{index.path}: they may tell which camera each variant "
                        "read, and the next reconcile decides from them.",
                        file=sys.stderr,
                    )
                self._warn_camera_records("reindex", evidence - held, dry_run=dry_run)
            dropped = opened.prune_missing(
                self.resolve_path, keep_runs=keep, dry_run=dry_run
            )
            if len(dropped) > 0:
                results[str(index.path)] = len(dropped)
        return results

    def _variants_of_unknown_camera(self) -> frozenset[str]:
        """The own tracks variants whose camera only the records of their run may tell.

        A media index that cannot be read leaves every variant one.
        """
        from .pipeline.inventory.cameras import undecided_variants

        if not self.has_root("tracks") or not index_present(tracks_index_path(self)):
            return frozenset()
        try:
            return undecided_variants(self)
        except (OSError, ValueError, KeyError):
            return frozenset(str(value) for value in read_tracks_index(self)["run_id"])

    def _warn_camera_records(
        self, command: str, variants: Collection[str], *, dry_run: bool
    ) -> None:
        """Say on standard error that *command* removes the records of a camera."""
        if not variants:
            return
        verb = "would remove" if dry_run else "removes"
        print(
            f"[{command}] {verb} the run records of {', '.join(sorted(variants))}, "
            "which may tell the camera that each variant read. Run `mosaic reconcile "
            "--apply` first, and track again per camera what it reports for that. A "
            "variant that it reports as ok is sure to keep its id only while the "
            "records exist.",
            file=sys.stderr,
        )

    def _indexes_mid_move(self) -> set[Path]:
        """The indexes that an unfinished reconcile move names, resolved."""
        from .pipeline.reconcile_moves import pending_moves

        return {
            self.resolve_path(record.index_path).resolve()
            for record in pending_moves(self.base_dir)
            if record.index_path and not record.finished
        }

    def _kept_for_move(self, index_path: Path, moving: set[Path]) -> bool:
        """Whether *index_path* keeps every row for a move, said on standard error."""
        if index_path.resolve() not in moving:
            return False
        print(
            f"[reindex] kept every row of {index_path}: a reconcile move over it "
            "is unfinished. Run `mosaic reconcile --apply`, then reindex.",
            file=sys.stderr,
        )
        return True

    def reconcile(
        self,
        *,
        apply: bool = False,
        only: tuple[str, ...] = (),
        stop_on_error: bool = False,
    ) -> ReconcileReport:
        """Recompute every artifact's identifier and re-address what moved.

        The forward pass over the identity machinery: for each feature, track and
        label run, recompute its ``run_id`` from the *current* code, compare it
        against the recorded one, and -- where the recorded provenance confirms the
        inputs did not change -- re-address the artifact under its new identifier
        rather than recomputing it. A run whose inputs cannot be confirmed unchanged
        is reported and left, to be recomputed by an ordinary run; the current
        version is never stamped onto history that cannot be verified. Reconcile
        removes no run directory and no output file.

        A tracker or ``infer-*`` variant that names no camera, on entries of several
        cameras, is moved to the id of a run naming the camera that it read, with the
        working root of its run. One that no single camera explains keeps its address
        and is reported ``identity_shift_recompute``, and the features over it stay
        current. The pass over the working roots is registered by
        ``mosaic.tracking.register_ops()``. Without that call each such variant is an
        error, and none moves.

        Where ``reindex`` reconciles the index against the *disk* (dropping rows
        for missing files), this reconciles the on-disk identifiers against the
        *code*. It is the pass to run after a hashing-scheme change: it reads the
        ``.identity_scheme`` marker each run was minted under, so it is idempotent
        and resumable, and a re-run over an already-migrated dataset reports every
        re-addressed run ``ok``. A run left for recompute is reported by every later
        pass until it is removed or recomputed under its recorded identifier.

        Args:
            apply: If False (default), report what would change without touching
                anything. If True, refresh stale markers and perform every
                confirmed re-address (a directory move plus an index rewrite, with
                the index backed up first).
            only: Restrict to these artifact kinds (e.g. ``("features",)``). Empty
                means every registered kind.
            stop_on_error: Under ``apply``, raise at the first error a reconciler
                would record, before any later change, instead of recording it and
                going on. A dry run ignores it and collects every error.

        Returns:
            A :class:`~mosaic.core.pipeline.reconcile.ReconcileReport` classifying
            every artifact and recording what ``apply`` did.

        Raises:
            DatasetLockHeld: ``apply`` was asked while a run, or another pass,
                holds the dataset lock. Nothing was changed. An apply holds the
                lock exclusive for the whole pass and a run holds it shared.
            UncommittedRows: ``apply`` was asked while a rows file under
                ``.mosaic/rows/`` belongs to an attempt that no generation record
                names. Nothing was changed. The error names each batch and the
                ``mosaic runs commit`` command that commits it.
            RenameHistoryUnreadable: ``apply`` was asked while the history of
                renamed ids, ``.mosaic/reconcile/renames.json``, does not read.
                Nothing was changed. A dry run lists the same problem in
                ``errors``.
            ReconcileStopped: ``stop_on_error`` met an error. It names the
                findings applied before it.
        """
        from .pipeline.commit import refuse_uncommitted_rows
        from .pipeline.dataset_lock import exclusive_dataset_lock
        from .pipeline.rename_history import (
            read_rename_history,
            refresh_rename_history,
        )
        from .pipeline.visibility import directory_changes_allowed

        if not apply:
            with self._broken_links_offline():
                return self._reconcile_pass(only, stop_on_error, apply=False)
        # An applying pass writes the dataset, so its verified reads may change
        # its directories.
        with (
            exclusive_dataset_lock(self.base_dir, purpose="reconcile --apply"),
            directory_changes_allowed(self.base_dir),
        ):
            refuse_uncommitted_rows(self.base_dir)
            # A move adds to the history, so one that does not read is refused
            # before anything moves.
            refresh_rename_history(self.base_dir)
            _ = read_rename_history(self.base_dir)
            with self._broken_links_offline():
                return self._reconcile_pass(only, stop_on_error, apply=True)

    def _reconcile_pass(
        self,
        only: tuple[str, ...],
        stop_on_error: bool,
        *,
        apply: bool,
    ) -> ReconcileReport:
        """The body of :meth:`reconcile`, under the dataset lock when it applies."""
        import dataclasses

        from .pipeline.definitions.scope import definition_scope
        from .pipeline.reconcile import (
            ReconcileStopped,
            applied_findings,
            identity_reconcilers,
            run_reconcile,
        )
        from .pipeline.rename_history import (
            RenameHistoryUnreadable,
            read_rename_history,
        )

        # identity_reconcilers imports the built-in reconciler modules for their
        # registration side effect, the same seam FEATURES/OPS use. A feature
        # definition's run is rebuilt from its sidecar, importing no source.
        with definition_scope(self, load=False):
            reconcilers = identity_reconcilers(self, only)
            try:
                report = run_reconcile(
                    reconcilers, apply=apply, stop_on_error=stop_on_error
                )
            except ReconcileStopped as stopped:
                self._warn_of_moves(stopped.applied, applied=apply)
                raise
        self._warn_of_moves(report.findings, applied=apply)
        if not apply:
            # An apply has refused such a history already.
            try:
                _ = read_rename_history(self.base_dir)
            except RenameHistoryUnreadable as exc:
                report = dataclasses.replace(report, errors=(*report.errors, str(exc)))

        # Every link is opened, so that an absent one is named, and a broken one
        # that nothing above asked for is listed too.
        _ = self.lookup_order(fresh=True)
        unopened = [
            f"link {link_id!r} does not open, and counts as offline: {exc}"
            for link_id, exc in self.broken_links().items()
            if link_id not in self._listed_links
        ]
        if unopened:
            if apply and stop_on_error:
                raise ReconcileStopped(
                    "; ".join(unopened), applied_findings(report.findings)
                )
            report = dataclasses.replace(report, errors=(*report.errors, *unopened))
        if only:
            return report
        # Compose the cheap index-hygiene passes so one command brings a dataset
        # fully current. Only on a full run -- a narrowed ``only`` is asking about
        # one artifact kind, not the whole tree. The heavier media/tracking passes
        # (``reprobe-media``, ``prune-media``, ``sweep-tracking``) stay separate
        # commands: they probe or delete, and have their own reports and abort
        # semantics.
        # ``reindex`` deletes a row whose file it cannot resolve, and a dataset
        # copied from another machine holds rows naming that machine's absolute
        # paths -- present files, unresolvable cells. Pruning those would destroy
        # the index this pass exists to bring forward, and neither pass here can
        # repair them: ``make_portable`` relativizes against *this* root, which a
        # foreign prefix does not sit under. Only ``rewrite_index_paths``, with a
        # prefix map the caller supplies, can. So skip the pruning and say so.
        # A cell that cannot be read leaves it unknown whether its row may be
        # dropped, so no row is, and the report still says what moved.
        stale: set[str] = set()
        unreadable = ""
        try:
            stale = self._foreign_path_indexes()
        except ValueError as exc:
            unreadable = f"dangling rows were not dropped: {exc}"
            if apply and stop_on_error:
                raise ReconcileStopped(
                    unreadable, applied_findings(report.findings)
                ) from exc
        errors = (*report.errors, unreadable) if unreadable else report.errors
        pruned: dict[str, int] = {}
        if stale:
            listing = ", ".join(sorted(stale)[:3])
            more = f" and {len(stale) - 3} more" if len(stale) > 3 else ""
            print(
                f"[reconcile] skipped dropping dangling rows: {len(stale)} index"
                f"{'' if len(stale) == 1 else 'es'} hold paths from another "
                f"machine ({listing}{more}).\n"
                "  Those rows name files that exist here under different paths, "
                "and pruning them would\n  delete the index rather than repair "
                "it. Repair them first, then re-run:\n"
                "    ds.rewrite_index_paths({'<their prefix>': '<this dataset>'})"
                "; ds.make_portable()",
                file=sys.stderr,
            )
        elif not unreadable:
            moved = {
                finding.old_address
                for finding in report.findings
                if finding.key == "tracks"
                and finding.verdict == "identity_shift_relocatable"
            }
            pruned = self._reindex(dry_run=not apply, moved=moved)
        repathed = self.make_portable(dry_run=not apply)
        return dataclasses.replace(
            report, errors=errors, pruned=pruned, repathed=repathed
        )

    def _warn_of_moves(
        self, findings: Iterable[ReconcileFinding], *, applied: bool
    ) -> None:
        """Say on standard error what keeps the old id of a variant that moves.

        The scoring revisions that link it, and the tables made from it.
        """
        from .pipeline.reconcile_derived import derived_variant_notes
        from .pipeline.reconcile_scorings import scoring_link_notes

        moves = {
            finding.old_address: finding.new_address
            for finding in findings
            if finding.key == "tracks"
            and finding.verdict == "identity_shift_relocatable"
        }
        for note in (
            *scoring_link_notes(self, moves, applied=applied),
            *derived_variant_notes(self, moves, applied=applied),
        ):
            print(f"[reconcile] {note}", file=sys.stderr)

    def _foreign_path_indexes(self) -> set[str]:
        """Indexes holding an absolute path that resolves to nothing here.

        The signature of a dataset copied or synced from another machine. Such a
        cell is not a dangling row -- the file is usually present, under this
        dataset, at a path the cell does not name -- so it must not be pruned.

        Only an index that :func:`reconcilable_index` has an opener for is read,
        because only those are pruned. The raw indexes of a dataset that adopted
        a linked dataset's rows hold absolute cells that name that dataset's
        files, which do not exist here while it is offline or after it removed
        them, and no rewrite repairs them.

        A ``source`` row of the tracks index is passed over whole. No file lies at
        its ``abs_path``, and its raw source may be on a share that is offline.

        Raises:
            ValueError: If a ``storage`` cell of the tracks index does not parse.
                The message names the index.
        """
        from .pipeline.dataset_indexes import reconcilable_index

        stale: set[str] = set()
        for index in iter_dataset_indexes(self, INDEX_PATH_COLUMNS):
            if reconcilable_index(index.root_key) is None or not index_present(
                index.path
            ):
                continue
            frame = self._read_index_frame_or_none(index.path)
            if frame is None:
                continue
            if index.root_key == "tracks":
                try:
                    stored = [not is_source_row(row) for _, row in frame.iterrows()]
                except ValueError as exc:
                    msg = f"{index.path}: {exc}"
                    raise ValueError(msg) from exc
                frame = frame.loc[pd.Series(stored, index=frame.index, dtype=bool)]
            for column in ("abs_path", *index.path_columns):
                if column not in frame.columns:
                    continue
                for cell in frame[column]:
                    text = "" if pd.isna(cell) else str(cell)
                    if text and Path(text).is_absolute() and not Path(text).exists():
                        stale.add(str(index.path))
                        break
        return stale

    def list_groups(self) -> list[str]:
        """The group names of the tracks rows, sorted. Empty when there are none.

        The rows are :func:`tracks_rows`: ``tracks/index.csv`` and the tracks
        indexes of the datasets this one links. Absent and empty answer alike:
        both mean "this dataset has no standardized tracks", and answering them
        differently is what left six readers of this file with four different
        policies. A caller that wants to tell a human to convert first checks
        for an empty result -- that check is the same for both spellings.
        """
        return sorted({str(g) for g in tracks_rows(self)["group"]})

    def list_entries(self, group: str | None = None) -> list[Entry]:
        """The ``(group, sequence)`` entries of the tracks rows, sorted.

        Read from :func:`tracks_rows`, as :meth:`list_groups` reads them.
        Optionally within one group. Empty when there are none; see
        :meth:`list_groups` on why absent is not an error.
        """
        df = tracks_rows(self)
        if group is not None:
            df = df[df["group"] == group]
        return sorted(
            {(str(g), str(s)) for g, s in zip(df["group"], df["sequence"], strict=True)}
        )

    def list_sequences(self, group: str | None = None) -> list[str]:
        """The sequence names in ``tracks/index.csv``, optionally within one group.

        A name that two groups share is listed once. Empty when there are none;
        see :meth:`list_groups` on why absent is not an error.
        """
        return sorted({sequence for _, sequence in self.list_entries(group)})

    def get_sequence_metadata(
        self,
        level_names: list[str] | None = None,
        separator: str = "__",
    ) -> pd.DataFrame:
        """
        Return a DataFrame with all sequences and optionally parsed hierarchy columns.

        This method provides a way to view the full dataset structure and filter
        by arbitrary hierarchy levels, supporting datasets with different organizational
        structures (2, 3, 4+ levels).

        Note:
            Hierarchy parsing reads structure out of the ``__``-delimited group/sequence
            names. This is *legacy convenience* for datasets that encode factors in
            names. The canonical, redefinable way to group/categorize sequences is
            tags (owned by mosaic-api); a tag-resolved subset is run via
            ``run_feature(scope=Scope(entries=[(group, sequence), ...]))``.

        Args:
            level_names: Names for hierarchy levels. If provided, parses the full path
                (group + sequence) into columns with these names.
                E.g., ["individual", "speed", "loop"] for a 3-level hierarchy.
            separator: The separator used in compound names.

        Returns:
            DataFrame with columns:
            - group, sequence: Original values from index
            - group_safe, sequence_safe: URL-encoded versions
            - abs_path: The row's table path. A row whose table is not stored
              (``storage`` is ``source``) has no file there
            - Additional columns from index (n_rows, etc.)
            - link_id: The link a row is read through, ``""`` for an own row
            - If level_names provided: one column per level name

        Examples:
            >>> # Basic usage - get all sequences
            >>> meta = ds.get_sequence_metadata()
            >>> meta[['group', 'sequence']].head()

            >>> # Parse into hierarchy levels
            >>> meta = ds.get_sequence_metadata(level_names=["individual", "speed", "loop"])
            >>> meta.groupby("speed")["sequence"].count()

            >>> # 4-level hierarchy for continuous recordings
            >>> meta = ds.get_sequence_metadata(
            ...     level_names=["experiment", "arena", "day", "hour"]
            ... )
        """
        from .helpers import parse_hierarchy

        # legacy_view re-derives the safe-name columns this method's docstring
        # promises. They are no longer stored -- they were a cache of a pure
        # function of group/sequence, recomputed on every write anyway.
        df = legacy_view(tracks_rows(self))

        # The label beside the token, never instead of it. Every other column
        # here is keyed on group/sequence and a caller filters with them, so
        # replacing them would break the thing this method is for; a
        # display_name column is additive and lets a listing show both.
        #
        # parse_hierarchy still reads the **token**. validate_entry_name's error
        # text steers users to encode a sequence's hierarchy there with "__",
        # and a factor parsed out of a freely-relabelled string would change
        # meaning the moment someone renamed a sequence for readability.
        labels = self.display_names()
        df["display_name"] = [
            labels.get((str(group), str(sequence)), str(sequence))
            for group, sequence in zip(df["group"], df["sequence"])
        ]

        if level_names:
            # Parse each row into hierarchy levels
            parsed_rows = []
            for _, row in df.iterrows():
                parsed = parse_hierarchy(
                    row["group"], row["sequence"], level_names, separator
                )
                parsed_rows.append(parsed)

            # Add parsed columns to DataFrame
            parsed_df = pd.DataFrame(parsed_rows)
            df = pd.concat([df, parsed_df], axis=1)

        return df

    def query_sequences(
        self,
        group_contains: str | None = None,
        group_startswith: str | None = None,
        group_endswith: str | None = None,
        sequence_contains: str | None = None,
        sequence_startswith: str | None = None,
        sequence_endswith: str | None = None,
    ) -> list[tuple[str, str]]:
        """
        Return (group, sequence) pairs matching the specified criteria.

        Provides flexible filtering for hierarchical datasets where group and/or
        sequence names encode multiple factors.

        Note:
            This is *legacy convenience* based on substring/prefix matching of the
            ``__``-delimited names. The canonical, redefinable grouping of sequences
            is tags (owned by mosaic-api). The returned ``(group, sequence)`` pairs
            can be passed straight to ``run_feature(scope=Scope(entries=...))`` to
            run a feature over exactly that subset.

        Args:
            group_contains: Filter groups containing this substring
            group_startswith: Filter groups starting with this prefix
            group_endswith: Filter groups ending with this suffix
            sequence_contains: Filter sequences containing this substring
            sequence_startswith: Filter sequences starting with this prefix
            sequence_endswith: Filter sequences ending with this suffix

        Returns:
            List of (group, sequence) pairs matching all criteria

        Examples:
            >>> # Get all sequences for individual_01
            >>> pairs = ds.query_sequences(group_startswith="individual_01")

            >>> # Get all speed_3 recordings across all individuals
            >>> pairs = ds.query_sequences(sequence_startswith="speed_3")

            >>> # Get all loop_1 recordings at speed_3
            >>> pairs = ds.query_sequences(
            ...     sequence_contains="speed_3",
            ...     sequence_endswith="loop_1"
            ... )
        """
        df = tracks_rows(self)

        mask = pd.Series([True] * len(df))

        if group_contains is not None:
            mask &= df["group"].str.contains(group_contains, na=False)
        if group_startswith is not None:
            mask &= df["group"].str.startswith(group_startswith, na=False)
        if group_endswith is not None:
            mask &= df["group"].str.endswith(group_endswith, na=False)
        if sequence_contains is not None:
            mask &= df["sequence"].str.contains(sequence_contains, na=False)
        if sequence_startswith is not None:
            mask &= df["sequence"].str.startswith(sequence_startswith, na=False)
        if sequence_endswith is not None:
            mask &= df["sequence"].str.endswith(sequence_endswith, na=False)

        filtered = df[mask]
        return list(zip(filtered["group"], filtered["sequence"]))

    # ----------------------------
    # Media indexing (no symlinks)
    # ----------------------------
    def _probe_dir_rows(
        self,
        search_dirs: Iterable[str | Path],
        exts: set[str],
        recursive: bool,
        facts_by_name: Mapping[str, MediaFacts] | None = None,
        cached_facts_by_key: Mapping[MediaRowKey, MediaFacts] | None = None,
        log: FindingLog | None = None,
        walked: set[Path] | None = None,
        walk: _MediaWalk | None = None,
    ) -> list[ProbedEntry]:
        """Probe the media files + imgstores under *search_dirs* (identity-free).

        Returns one :class:`ProbedEntry` per entry -- plain video files first
        (deterministically ordered by resolved path), then one entry per
        imgstore directory (sorted). An imgstore entry carries its Motif
        ``camera_serial`` and ``sync_uuid``
        (= ``synchronizationuuid``) read from store metadata; a plain video
        carries neither. Identity assignment (group/sequence) is left to the
        caller. Shared by :meth:`index_media` (scan-and-derive) and
        :meth:`write_media_index` (assignment-driven scope re-probe).

        *facts_by_name* maps a plain video's basename to an already-measured
        :class:`~mosaic_media.MediaFacts` -- a caller's own measurement, which
        always wins; a file present in it has its row built from those facts and
        is never probed. *cached_facts_by_key* maps the key of a prior undivided
        row, by its resolved path, to the row's measurement, reused only for a
        file with no injected facts;
        the caller admits an entry only when the file's size and mtime still
        match what that row recorded. Everything else is probed, in worker
        processes (:func:`_probe_outcomes`). The precedence is injection, then
        cache, then probe.

        A *search_dirs* item that is a file is a listed file of a file source:
        the extension filter does not apply to it, and a rule that skips it (a
        resource fork, a tracker's generated file, a file inside an imgstore, a
        media variant) is reported to *log* as ``listed_file_skipped``.

        *walked* receives the path of every file and imgstore the walk found,
        including one that yields no entry because it cannot be read or does
        not decode.

        *walk* is a walk of *search_dirs* that was made before, whose files alone
        are probed.
        """
        facts_map = facts_by_name or {}
        cache = cached_facts_by_key or {}
        from .media.imgstore_io import (
            imgstore_probe,
            imgstore_store_identity,
            store_stat,
        )

        if walk is None:
            walk = _walk_media(
                self, [user_path(d) for d in search_dirs], exts, recursive
            )
        for missing in walk.missing:
            print(f"[WARN] search dir missing: {missing}", file=sys.stderr)
        for unreadable, error in walk.unreadable:
            print(f"[WARN] skip {unreadable}: {error}", file=sys.stderr)
        imgstore_dirs = walk.imgstore_dirs
        probe_candidates = walk.candidates
        tracking_skipped = walk.tracking_skipped
        variants_skipped = walk.variants_skipped
        skipped_listed = walk.skipped_listed
        if walked is not None:
            walked.update(path for path, _ in probe_candidates)
            walked.update(path for path, _ in walk.unreadable)
            walked.update(imgstore_dirs)

        for listed_path in skipped_listed:
            message = (
                f"{listed_path} is listed but skipped (a resource fork, a "
                "tracker's generated file, a media variant or a file inside "
                "an imgstore), so it is not indexed"
            )
            if log is None:
                print(f"[WARN] {message}", file=sys.stderr)
            else:
                log.report("listed_file_skipped", message, path=listed_path)

        if tracking_skipped:
            print(
                f"[INFO] skipped {tracking_skipped} generated file(s) under "
                f"{TRACKING_ROOT}/ -- tracker output is not source media",
                file=sys.stderr,
            )
        if variants_skipped:
            print(
                f"[INFO] skipped {variants_skipped} media variant file(s) under "
                f"{media_variants_root(self)}, which are not source media",
                file=sys.stderr,
            )

        # Probe deterministically by resolved path so the order of the returned
        # entries never depends on the order the workers finish in. Only files
        # with no injected or cached facts are probed; the others build their row
        # inline.
        probe_candidates.sort(key=lambda item: str(item[0].resolve()))
        results: list[ProbedEntry] = []
        outcomes = _probe_outcomes(
            [
                p
                for p, _st in probe_candidates
                if p.name not in facts_map
                and MediaRowKey.of(str(p.resolve()), None) not in cache
            ]
        )
        for p, st in probe_candidates:
            injected = facts_map.get(p.name)
            if injected is not None:
                results.append(
                    ProbedEntry(
                        p, st, row_from_facts(injected), "video", origin="injected"
                    )
                )
                continue
            cached = cache.get(MediaRowKey.of(str(p.resolve()), None))
            if cached is not None:
                results.append(
                    ProbedEntry(p, st, row_from_facts(cached), "video", origin="cached")
                )
                continue
            probe = outcomes[p]
            if isinstance(probe, (OSError, MediaProbeError)):
                print(f"[WARN] skip {p}: {probe}", file=sys.stderr)
                continue
            results.append(ProbedEntry(p, st, probe, "video", origin="probed"))

        # One entry per imgstore directory (one camera of a recording). The
        # Motif camera_serial / synchronizationuuid ride along as store facts;
        # index_media groups the cameras of one recording into one sequence.
        for store_dir in sorted(imgstore_dirs):
            try:
                store_st = store_stat(store_dir)
                probe = imgstore_probe(store_dir)
            except OSError as e:
                print(f"[WARN] skip imgstore {store_dir}: {e}", file=sys.stderr)
                continue
            except Exception as e:
                print(
                    f"[WARN] failed to probe imgstore {store_dir}: {e}",
                    file=sys.stderr,
                )
                continue
            identity = imgstore_store_identity(store_dir)
            results.append(
                ProbedEntry(
                    store_dir,
                    store_st,
                    probe,
                    "imgstore",
                    camera_serial=identity.camera_serial,
                    sync_uuid=(
                        identity.sync_uuid
                        if identity.synchronization.lower() != "none"
                        else ""
                    ),
                )
            )

        return results

    def index_media(
        self,
        search_dirs: Iterable[str | Path],
        extensions: Tuple[str, ...] = (".mp4", ".avi"),
        index_filename: str = "index.csv",
        recursive: bool = True,
        sequence_match_mode: str = "exact",
        media_layout: MediaLayout | str = "stem",
        *,
        claim: ScanClaim | None = None,
        reassign: bool = False,
        prune_unsourced: bool = False,
    ) -> Path:
        """
        Scan search_dirs for media files with given extensions and write ``media_raw/index.csv``.

        The one-off counterpart to :meth:`scan_media`, for directories the
        manifest does not declare as sources. Both write the **originals** index:
        :meth:`resolve_media_root`, which answers ``media_raw`` for any dataset
        declaring that root and ``media`` only on one predating the split.
        Transcode derivatives live in a second index, ``media/index.csv``, and
        nothing here writes it.

        - No symlinks created; absolute paths recorded.
        - A plain video that kept its resolved path, size and mtime since the
          index recorded it keeps that row's measurement, and every other one is
          probed in worker processes. *reassign* probes every file.
        - **Replaces what the scan claims and preserves everything else.** A row
          under none of the scanned directories survives: an assignment-written
          row for a sequence this pass was not given, and a row whose
          ``abs_path`` points outside the dataset -- the mechanism one dataset
          uses to reference another's video without copying it.
        - imgstore directories (Motif / Loopbio) are discovered natively: each
          store becomes one entry (``media_type="imgstore"``). The cameras of one
          synchronized recording (a shared Motif ``synchronizationuuid``) collapse
          into a single sequence with one ``camera`` row per store; each store's
          internal chunk files are excluded from the plain file glob. A scan
          refuses, with :class:`StoreGroupingError`, a synchronized recording
          whose stores have different base names, a synchronized recording of
          two or more stores that include one without a ``camera_serial``, and
          stores of different recordings that derive one ``(group, sequence)``,
          such as two cameras' stores both named by their start time. The last
          two compare the stores of this scan with those the index keeps under
          each entry the scan writes. Each
          unsynchronized store is a recording of its own here, whatever its
          ``camera_serial``, unless a media source of the dataset declares its
          serial in ``camera_sets``. The stores of one declared set that share a
          base name collapse into one sequence as the synchronized ones do, with
          a blank ``sync_uuid``. Two stores of one serial, or stores of two sets,
          are still refused. Stores that the index already has in one entry,
          each under its own camera, are not refused.
        - An unsynchronized store of no declared set has its full directory name and
          ``camera`` ``""`` while it is the only camera of its entry, and its serial
          beside other media. It keeps the entry and the camera that the index has
          on a scan without *reassign*, unless other media joins its entry. A store
          at ``""`` then takes its serial, except where outputs without a camera
          hold it, and a file without a camera is then left out. What was kept, left
          out or named is printed.
        - A plain video that the ``entry_pattern`` of a media source named keeps its
          entry and camera without *reassign*, and is printed when this scan would
          name it otherwise. No pattern is searched here.
        - Columns: name, group, sequence, group_safe, sequence_safe, camera,
          sync_uuid, camera_serial, abs_path, size_bytes, mtime_iso, width,
          height, fps, codec, media_type, frame_count, analysis_transcode,
          stream_transcode, analysis_derivative_path, playback_derivative_path,
          source_path, media_facts, video_order. ``camera`` is the
          within-sequence camera axis (``""`` for single-camera media),
          ``sync_uuid`` the recording id that groups a recording's cameras, and
          ``camera_serial`` the serial an imgstore's metadata records (``""``
          for a plain video). ``media_facts`` is the full
          injectable MediaFacts serialized as JSON; the other new columns
          duplicate a few of its fields (plus the verdict) for untyped pandas
          readers and routing.

        Args:
            search_dirs: Directories to scan for media files.
            extensions: File extensions to include.
            index_filename: Output CSV filename within media root.
            recursive: Whether to search subdirectories.
            sequence_match_mode: How to match video filenames to known sequences from
                tracks/index.csv.
                - "exact" (default): video stem must exactly match a sequence name.
                - "prefix": video stem is matched to the longest sequence name that
                  is a prefix of the stem. This handles split recordings where files
                  are named like ``session01_001.mp4``, ``session01_002.mp4`` mapping
                  to sequence ``session01``.
        """
        if media_layout not in ("stem", "per_sequence"):
            raise ValueError(
                f"media_layout must be 'stem' or 'per_sequence', got {media_layout!r}"
            )
        if sequence_match_mode not in {"exact", "prefix"}:
            raise ValueError(
                f"sequence_match_mode must be 'exact' or 'prefix', got '{sequence_match_mode}'"
            )

        # The recipe this ad-hoc pass runs under, as the same object a declared
        # source would be -- so the walk has one code path whether its knobs came
        # from the manifest or from these arguments. Built through
        # ``model_validate`` because ``media_layout`` and ``sequence_match_mode``
        # arrive as open strings for backwards compatibility, and the model is
        # what narrows them to their closed sets.
        recipe = MediaScanSource.model_validate(
            {
                "id": "ad-hoc",
                "path": ".",
                "extensions": tuple(
                    e if e.startswith(".") else f".{e}" for e in extensions
                ),
                "recursive": recursive,
                "layout": media_layout,
                "match_mode": sequence_match_mode,
            }
        )
        # Materialized once. `search_dirs` is an Iterable, and this used to be
        # consumed twice -- a list here and a generator in the claim below -- so
        # a generator argument produced an empty claim, and the write silently
        # became an append instead of the replace it reports.
        search = [user_path(d) for d in search_dirs]
        from .media.camera_findings import media_findings

        log = FindingLog("media", "")
        scanned = self._scan_media_dirs(
            search,
            recipe,
            committed=_read_media_index(
                self.get_root(self.resolve_media_root()) / index_filename
            ),
            reassign=reassign,
            log=log,
        )
        if claim is None:
            claim = _claims_below(search)
        path, notes = self._write_scanned_media(
            scanned.rows,
            names=scanned.names,
            claim=claim,
            index_filename=index_filename,
            reassign=reassign,
            prune_unsourced=prune_unsourced,
        )
        for finding in media_findings(notes, {}, self.resolve_path):
            log.add(finding)
        for finding in unmatched_calibration_findings(self):
            log.add(finding)
        return path

    def _scan_media_dirs(
        self,
        search_dirs: Sequence[str | Path],
        source: MediaScanSource,
        *,
        committed: Sequence[Mapping[str, object]] = (),
        include_partial: bool = False,
        reassign: bool = False,
        log: FindingLog,
        walk: _MediaWalk | None = None,
        pattern: PatternRows | None = None,
    ) -> _ScannedMedia:
        """Probe *search_dirs* into media index rows, using *source*'s recipe.

        The identity half of a media scan: walk, probe, and decide each row's
        ``(group, sequence)``. Split from the write so a pass over several
        declared sources can accumulate rows under several different recipes and
        commit them together -- writing the index once per source would make each
        source's write replace the one before it.

        A source with a ``division`` divides the stores it finds
        (:meth:`_divided_rows`) against the *committed* rows of the index.

        *walk* and *pattern* are those of :meth:`_name_media`. A video that a pattern
        names has its names, and the row of a missed one has none until
        :meth:`_write_scanned_media` gives it those of its committed row.
        """
        exts = _media_extensions(source)
        recursive = source.recursive
        media_layout = source.layout
        sequence_match_mode = source.match_mode
        seq_key_map = self._build_media_sequence_keymap()

        # Probe the new or changed files + every imgstore under the search dirs
        # (identity-free), then derive each row's (group, sequence) from the
        # track keymap here. Plain videos key off their stem; imgstore stores are
        # grouped by sync_uuid so the cameras of one recording share a sequence
        # (see _imgstore_rows).
        rows: list[dict[str, object]] = []
        imgstore_entries: list[ProbedEntry] = []
        # A rescan probes a file only when it is new or its size or mtime moved:
        # the unchanged files keep the measurement their committed row holds.
        # ``reassign`` asks for every row to be measured again.
        claim = ScanClaim.over_directories(user_path(d) for d in search_dirs)
        if walk is not None:
            # A link to a video outside the source is not under its directory.
            claim = claim | ScanClaim.over_files(path for path, _ in walk.candidates)
        cached = {} if reassign else self._cached_media_facts(committed, claim)
        for entry in self._probe_dir_rows(
            search_dirs, exts, recursive, cached_facts_by_key=cached, log=log, walk=walk
        ):
            if entry.media_type == "imgstore":
                imgstore_entries.append(entry)
                continue
            if pattern is not None and source.entry_pattern is not None:
                rows.append(self._pattern_row(entry, pattern.cells_of(entry.path)))
                continue
            meta = self._match_media_sequence(
                seq_key_map, entry.path.stem, mode=sequence_match_mode
            )
            # Where identity comes from when no track table names this file.
            #
            # ``per_sequence`` reads it from the *directory*, the declared layout
            # ``<media_raw>/<entry key>/*.mp4``, one level named by
            # ``make_entry_key``. That is the layout the control plane writes,
            # and without this read a multi-clip sequence would be derived as one
            # sequence per file.
            #
            # ``stem`` stays the default, which grandfathers the flat layout
            # rather than migrating it. ``sequence_match_mode="prefix"`` exists
            # to serve split recordings under that layout, and a default flip
            # would silently re-identify every dataset that relies on it.
            if media_layout == "per_sequence":
                fallback_group, fallback_seq = parse_entry_key(entry.path.parent.name)
                fallback_safe = to_safe_name(fallback_seq)
                if meta is None and fallback_group:
                    meta = {
                        "group": fallback_group,
                        "sequence": fallback_seq,
                        "group_safe": to_safe_name(fallback_group),
                        "sequence_safe": fallback_safe,
                    }
            else:
                # When no track match, use the stem as sequence so each entry is
                # its own sequence (not all lumped together under an empty key).
                fallback_seq = entry.path.stem
                fallback_safe = to_safe_name(entry.path.stem)
            rows.append(
                build_media_index_row(
                    path=entry.path,
                    stat=entry.stat,
                    to_store_path=self.relative_to_root,
                    group=meta.get("group", "") if meta else "",
                    sequence=meta.get("sequence", fallback_seq)
                    if meta
                    else fallback_seq,
                    group_safe=meta.get("group_safe", "") if meta else "",
                    sequence_safe=meta.get("sequence_safe", fallback_safe)
                    if meta
                    else fallback_safe,
                    probe=entry.probe,
                    media_type=entry.media_type,
                    assignment_source="scan-keymap" if meta else "scan-stem",
                )
            )
        divided = _DividedRows()
        names: dict[MediaRowKey, StoreNames] = {}
        if source.division is None:
            store_rows, names = self._imgstore_rows(
                imgstore_entries, seq_key_map, sequence_match_mode
            )
            rows.extend(store_rows)
        elif imgstore_entries:
            divided = self._divided_rows(
                [
                    (stores, source.division)
                    for stores in self._recordings_to_divide(
                        imgstore_entries,
                        source.division,
                        self._committed_divisions(committed),
                    )
                ],
                include_partial=include_partial,
                committed=committed,
                assignment_source=DIVISION_ASSIGNMENT_SOURCE,
                reassign=reassign,
            )
            rows.extend(divided.rows)

        # De-duplicate by row key: the stored path, and a division's chunks.
        seen: set[MediaRowKey] = set()
        dedup: list[dict[str, object]] = []
        for r in rows:
            k = media_row_key(r)
            if k in seen:
                continue
            seen.add(k)
            dedup.append(r)

        return _ScannedMedia(rows=dedup, divided=divided, names=names)

    def _pattern_row(
        self, entry: ProbedEntry, identity: Mapping[str, str]
    ) -> dict[str, object]:
        """The row of one video of a pattern source, unnamed without an *identity*."""
        row = build_media_index_row(
            path=entry.path,
            stat=entry.stat,
            to_store_path=self.relative_to_root,
            group="",
            sequence="",
            group_safe="",
            sequence_safe="",
            probe=entry.probe,
            media_type=entry.media_type,
        )
        row.update(identity)
        return row

    def _write_scanned_media(
        self,
        dedup: list[dict[str, object]],
        *,
        names: Mapping[MediaRowKey, StoreNames],
        claim: ScanClaim,
        index_filename: str = "index.csv",
        reassign: bool = False,
        prune_unsourced: bool = False,
        divided: _DividedRows | None = None,
        pattern: PatternRows | None = None,
        unscanned_claim: Callable[[], ScanClaim] | None = None,
    ) -> tuple[Path, tuple[MediaNote, ...]]:
        """Commit scanned media rows, replacing only what *claim* covers.

        The write half of a media scan, shared by the ad-hoc search-dir pass and
        the declared-source pass so the preserve rule cannot be right in one and
        wrong in the other. The manifest is raised for *divided*'s recordings
        once the write's refusals pass (:meth:`_prepare_divided_manifest`).

        *names* are the names of the scanned stores, from which
        :func:`~mosaic.core.media.scan_arrangement.arrange_media` chooses the entry
        and the camera of each. The outputs that it asks for are listed before the
        lock. A row that needs others under it stays as it is.

        *pattern* decides the rows of the plain videos of a pattern scan first. A
        committed row of such a video that the scan writes none for, because the
        pattern misses the video or the video was left out, stays as it stands,
        although *claim* covers it and with *prune_unsourced* too. A reassigning
        scan without a pattern takes the rule too, for the rows that a removed
        pattern named.

        A row whose file does not exist and that a new row replaces
        (:func:`~mosaic.core.media.moved_rows.moved_rows`) hands that row its
        place in the clip order and the cells that only it holds. That covers the
        rows that the write drops, and the kept rows that *unscanned_claim*, what
        the sources that the scan does not search cover, covers, which are
        dropped for it.

        Returns:
            The index, and what the scan reports of the rows it kept, named or
            replaced.
        """
        media_root = self.get_root(self.resolve_media_root())
        out_csv = media_root / index_filename
        # Scanning and probing above is the expensive, read-only phase and is
        # deliberately unlocked; from here it is in-memory work plus one terminal
        # ``atomic_write``. Not a requirement of ``index_lock`` any more -- the
        # lock is on a sidecar the rename never touches -- but of throughput: the
        # lock's timeout is tuned for a CSV rewrite, and holding it across
        # ffprobe would serialize every uploader on I/O that is not the write.
        #
        # **This is a replace over what the scan claims, not over the file.** A
        # row the scan does not claim survives: rows written by an assignment
        # scope this scan was not given, and rows whose ``abs_path`` points
        # outside the dataset entirely -- the mechanism that lets one dataset
        # reference another's video without copying it. Replacing the whole file
        # deleted both, so scanning dir A and then dir B kept only B.
        #
        # ``prior_order`` is read, not discarded. Passing an empty prior map made
        # every row an unknown-order prior, which sorts by *name* -- so scanning
        # a corpus whose order came from an arranged write silently permuted it,
        # and the media composition hash computed from that order moved with no
        # content change. The lookup key is (group, sequence, path) and a
        # rescan re-derives the same (group, sequence) for the same file, so the
        # keys match. They miss legitimately when the tracks keymap changed
        # between scans and a file's sequence name moved with it: the prior order
        # genuinely no longer describes that sequence, and falling back to name
        # is correct there.
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        touched = {
            (str(row.get("group", "")), str(row.get("sequence", "")))
            for row in dedup
            if pattern is None or pattern.path_of(row) not in pattern.files.missed
        }
        # What the walk found, added to where it looked. See walked_claim: a
        # symlinked source stores each row under the target path, which the
        # directory claim does not cover, so without this the scan preserves its
        # own rows and appends a duplicate set on every pass.
        claim = claim | self.walked_claim(dedup)
        camera_sets = self._camera_sets()

        def arrange_without(
            committed: Sequence[Mapping[str, object]],
            listed: ListedOutputs,
            unclaimed: Sequence[Mapping[str, object]],
            dropped: Sequence[Mapping[str, object]],
            carried: Sequence[Mapping[str, object]] = (),
        ) -> MediaArrangement:
            gone = {id(row) for row in dropped}
            preserved: list[dict[str, object]] = (
                []
                if prune_unsourced
                else [dict(row) for row in unclaimed if id(row) not in gone]
            )
            # The steps below edit rows in place, so each call starts from copies.
            fresh = [dict(row) for row in dedup]
            kept_names: list[MediaNote] = []
            if not reassign:
                kept_names = self._keep_assigned_identity(
                    fresh
                    if pattern is None
                    else [row for row in fresh if not pattern.path_of(row)],
                    committed,
                )
                fresh = self._keep_assigned_divisions(fresh, committed)

            def arranged(
                fresh: Sequence[dict[str, object]],
                preserved: Sequence[dict[str, object]],
            ) -> MediaArrangement:
                return arrange_media(
                    fresh,
                    preserved,
                    committed,
                    names,
                    reassign=reassign,
                    listed=listed,
                    stored_key=self._stored_row_key,
                )

            rule = pattern
            if rule is None and reassign and _named_by_pattern(committed):
                # Imported here for the reason that _name_media gives.
                from .media.pattern_rows import PatternRows

                rule = PatternRows.without_pattern(self._stored_row_key)
            result = (
                arranged(fresh, preserved)
                if rule is None
                else rule.arrange(
                    fresh, preserved, committed, listed, arranged, carried=carried
                )
            )
            result.notes.extend(kept_names)
            result.entries.update(note.entry for note in kept_names)
            return result

        def arrange(
            committed: Sequence[Mapping[str, object]], listed: ListedOutputs
        ) -> tuple[MediaArrangement, list[Move], list[Mapping[str, object]], set[int]]:
            unclaimed = [row for row in committed if not self._row_claimed(row, claim)]
            known = self._stored_paths(committed)
            moved, kept_rows = self._rows_that_can_have_moved(
                committed,
                dedup,
                known,
                claim=claim,
                unscanned_claim=unscanned_claim,
                pruned=prune_unsourced,
            )
            # A new row can be named otherwise beside an old one, so it is
            # arranged without the rows that it replaces.
            carried: list[Mapping[str, object]] = []
            while True:
                result = arrange_without(
                    committed, listed, unclaimed, moved, carried=carried
                )
                if not moved:
                    return result, [], [], kept_rows
                moves = moved_rows(
                    moved,
                    self._rows_at_new_paths(result.fresh, known),
                    assigned=not reassign,
                )
                if len(moves) != len(moved):
                    moved, carried = [move.old for move in moves], []
                    continue
                # A moved file keeps its place in the clip order: the path that
                # replaces the old one is given its order.
                places: list[Mapping[str, object]] = [
                    {**move.old, "abs_path": move.new["abs_path"]} for move in moves
                ]
                if carried or not reassign:
                    return result, moves, places, kept_rows
                # Arranged once more, to note these as clips their entries had.
                carried = places

        listed = self._listed_outputs(
            lambda listed: arrange(_read_media_index(out_csv), listed)[0]
        )

        def merge(base: pd.DataFrame) -> IndexBuild[_MediaMerge]:
            committed = index_records(base)
            arranged, moves, carried, kept_rows = arrange(committed, listed)
            prior_order = build_prior_order(
                [*committed, *carried], resolve=self._media_file_path
            )
            fresh, preserved = arranged.fresh, arranged.preserved
            in_order = touched | arranged.entries
            # Unconditional, and deliberately outside the ``reassign`` guard: a
            # calibration is not identity. ``reassign`` says the scan may
            # re-derive which sequence a file belongs to, which no more licenses
            # discarding how many centimetres its pixels are than it licenses
            # discarding the file.
            self._keep_calibration(fresh, committed)
            replaced = moved_notes(moves, assigned=not reassign, reported=kept_rows)
            refuse_merged_store_recordings(
                fresh,
                beside=preserved,
                camera_sets=camera_sets,
                committed=committed,
                resolve=self._media_file_path,
            )
            self._carry_forward_derivative_links(fresh, committed)
            # Checked on the entries the rows are written under: a filename's
            # guess that an assigned identity replaced above writes nothing.
            written = entries_of_rows(fresh)
            self.refuse_entry_key_collision(
                written, self._entries_beside_media_write(written, committed, preserved)
            )
            undivided = self._undivided_recordings(committed, fresh)
            merged: list[dict[str, object]] = [*preserved, *fresh]
            # Densified over the sequences this scan touched, not over the whole
            # file: ``densify_video_order`` renumbers every row it is handed, so
            # passing all of them re-numbers untouched sequences and moves their
            # composition hashes for no reason.
            in_scope = [
                row
                for row in merged
                if (str(row.get("group", "")), str(row.get("sequence", ""))) in in_order
            ]
            densify_video_order(
                in_scope,
                session_positions=(
                    {}
                    if pattern is None
                    else pattern.session_positions(fresh, prior_order)
                ),
                prior_order=prior_order,
                resolve=self._media_file_path,
            )
            frame = frame_from_rows(merged)
            return IndexBuild(
                media_index_frame(frame),
                _MediaMerge(merged, frame, undivided, (*arranged.notes, *replaced)),
            )

        written_media = self._write_media_rows(out_csv, merge, divided)
        merged = written_media.rows
        df_out = written_media.frame
        _report_redivisions(written_media.undivided)
        # ``merged``, not ``dedup``: ``write_sequence_compositions`` *replaces*
        # the per-sequence index, so projecting only the scanned rows would
        # delete the composition row of every sequence this pass preserved.
        self._write_media_compositions(merged)

        multi_count = 0
        if not df_out.empty:
            # Count temporal-chunk multiplicity per camera; two cameras of one
            # recording are one sequence with two rows, not a multi-video chunked
            # sequence, so they must not be conflated here.
            seq_counts = df_out.groupby(["group", "sequence", "camera"]).size()
            multi_count = int((seq_counts > 1).sum())
        print(
            f"[index_media] Wrote {len(df_out)} entries -> {out_csv}"
            + (f" ({multi_count} multi-video sequences)" if multi_count else "")
        )
        return out_csv, written_media.notes

    def _listed_outputs(
        self, arrange: Callable[[ListedOutputs], MediaArrangement]
    ) -> ListedOutputs:
        """List the outputs that *arrange* asks for, until it asks for no more.

        Entries come first, because a store that changes its entry can ask for a
        camera there. An arrangement that asks for nothing lists nothing. Only
        this dataset's outputs count: a linked dataset's cannot be removed here.
        """
        from .media.camera_outputs import camera_outputs

        listed = ListedOutputs()
        while True:
            found = arrange(listed)
            if found.unlisted_entries:
                listed.entries.update(self._entry_holds(found.unlisted_entries))
            elif found.unlisted_cameras:
                listed.cameras.update(camera_outputs(self, found.unlisted_cameras))
            else:
                return listed

    def _entry_holds(self, entries: Collection[Entry]) -> dict[Entry, EntryHold]:
        """The outputs that keep a store in each of *entries*, or why none is known."""
        try:
            outputs = self.entry_outputs(entries, linked=False)
        except DivisionRefused as error:
            if error.reason != "tracking_unregistered":
                raise
            return {entry: EntryHold(why=str(error)) for entry in entries}
        return {entry: EntryHold(tuple(outputs[entry])) for entry in entries}

    def _camera_sets(self) -> tuple[frozenset[str], ...]:
        """The camera sets that any media source of the dataset declares."""
        return declared_camera_sets(self.manifest.sources.media)

    def _refuse_unsynced_cameras(
        self, scope: MediaIndexScope, entries: Sequence[ProbedEntry]
    ) -> None:
        """Refuse a scope that would join independent cameras into one sequence.

        Unsynchronized imgstores under one scope become clips of one sequence,
        which is right for one camera's stores. Stores of distinct non-empty
        ``camera_serial`` values record separate recordings, unless one declared
        camera set holds all of the serials.

        Raises:
            StoreGroupingError: Naming the scope's entry and the serials.
        """
        serials = {
            entry.camera_serial
            for entry in entries
            if entry.media_type == "imgstore"
            and not entry.sync_uuid
            and entry.camera_serial
        }
        if len(serials) < 2:
            return
        if any(serials <= camera_set for camera_set in self._camera_sets()):
            return
        message = (
            f"the scope for ({scope.group!r}, {scope.sequence!r}) holds "
            f"unsynchronized imgstores of cameras {sorted(serials)}, which are "
            "separate recordings. Give each camera's stores a scope of their "
            "own. If the cameras record together, declare their serials as one "
            "set in camera_sets of a media source."
        )
        raise StoreGroupingError(message)

    def _imgstore_rows(
        self,
        entries: list[ProbedEntry],
        seq_key_map: dict[str, list[dict[str, str]]],
        sequence_match_mode: str,
    ) -> tuple[list[dict[str, object]], dict[MediaRowKey, StoreNames]]:
        """Build media-index rows for imgstore stores, grouping cameras.

        Stores sharing a non-empty ``sync_uuid`` are one recording -> one
        sequence with a ``camera`` row per store, the camera named by the store's
        ``camera_serial``. The sequence name is each store's base name
        (:func:`~mosaic.core.media.camera_sets.store_sequence_name`),
        matched once against the track keymap so a keymap hit assigns every
        camera the same ``(group, sequence)``. An unsynced store is named alone,
        and the stores of a declared camera set share an entry because they
        share the base name. Its row here has its serial as its camera, and
        :func:`~mosaic.core.media.scan_arrangement.arrange_media` gives it the
        entry and the camera that it is written with, from the names returned.
        Emission is deterministic: groups and their member stores sort by
        ``(sync_uuid, camera_serial, path)``.
        Two recordings that derive one entry, and a store without a serial that
        joins the cameras of its recording kept in the index, are refused by
        the caller after assigned identity is restored
        (:func:`refuse_merged_store_recordings`).

        Returns:
            The rows, and the two names of each store without a sync uuid by its
            row's key.

        Raises:
            StoreGroupingError: If the stores of one synchronized recording
                reduce to different base names, or two or more of them include
                a store with an empty ``camera_serial``.
        """
        camera_sets = self._camera_sets()
        groups: dict[str, list[ProbedEntry]] = {}
        for entry in entries:
            # An unsynced store keys on its own path so distinct stores never
            # merge; the "\x00" prefix keeps such keys disjoint from any uuid.
            key = entry.sync_uuid or f"\x00{entry.path}"
            groups.setdefault(key, []).append(entry)

        def named(base: str) -> NamedEntry:
            meta = self._match_media_sequence(
                seq_key_map, base, mode=sequence_match_mode
            )
            if meta is None:
                return NamedEntry(base, "", base, "", to_safe_name(base))
            return NamedEntry(
                base,
                meta.get("group", ""),
                meta.get("sequence", base),
                meta.get("group_safe", ""),
                meta.get("sequence_safe", to_safe_name(base)),
            )

        rows: list[dict[str, object]] = []
        names: dict[MediaRowKey, StoreNames] = {}
        for _key, members in sorted(groups.items()):
            members = sorted(
                members, key=lambda e: (e.sync_uuid, e.camera_serial, str(e.path))
            )
            synced = bool(members[0].sync_uuid)
            if synced and len(members) > 1:
                unnamed = [str(e.path) for e in members if not e.camera_serial]
                if unnamed:
                    raise unnamed_cameras_error(members[0].sync_uuid, unnamed)
            bases = {
                store_sequence_name(
                    e.path.name, e.camera_serial, e.sync_uuid, camera_sets
                )
                for e in members
            }
            if len(bases) > 1:
                message = (
                    f"imgstore recording {members[0].sync_uuid!r} has cameras "
                    f"with divergent base names {sorted(bases)}. Name each store "
                    "<recording>.<camera_serial>."
                )
                raise StoreGroupingError(message)
            derived = named(bases.pop())
            for entry in members:
                row = build_media_index_row(
                    path=entry.path,
                    stat=entry.stat,
                    to_store_path=self.relative_to_root,
                    group=derived.group,
                    sequence=derived.sequence,
                    group_safe=derived.group_safe,
                    sequence_safe=derived.sequence_safe,
                    camera=entry.camera_serial,
                    sync_uuid=entry.sync_uuid,
                    camera_serial=entry.camera_serial,
                    probe=entry.probe,
                    media_type=entry.media_type,
                    # A store's identity is its directory name (minus the
                    # camera serial) whether or not the keymap matched, so
                    # both outcomes are the same kind of derivation and get
                    # one value -- unlike a plain video, where a keymap hit
                    # and a stem fallback are genuinely different claims.
                    assignment_source="scan-imgstore-sync",
                )
                rows.append(row)
                if entry.sync_uuid:
                    continue
                full = entry.path.name
                names[media_row_key(row)] = StoreNames(
                    full=named(full),
                    bare=named(store_base_name(full, entry.camera_serial)),
                    in_set=any(entry.camera_serial in item for item in camera_sets),
                )
        return rows, names

    def _store_row(
        self, entry: ProbedEntry, assignment_source: AssignmentSource
    ) -> dict[str, object]:
        """The undivided media index row of a probed store, before its identity."""
        return build_media_index_row(
            path=entry.path,
            stat=entry.stat,
            to_store_path=self.relative_to_root,
            group="",
            sequence="",
            group_safe="",
            sequence_safe="",
            camera=entry.camera_serial,
            sync_uuid=entry.sync_uuid,
            camera_serial=entry.camera_serial,
            probe=entry.probe,
            media_type="imgstore",
            assignment_source=assignment_source,
        )

    def _committed_divisions(
        self, committed: Sequence[Mapping[str, object]]
    ) -> list[_CommittedDivisionRow]:
        """The division rows of *committed*, each with its store's resolved path.

        Raises:
            ValueError: If a row's division cells do not read.
        """
        found: list[_CommittedDivisionRow] = []
        for row in committed:
            division = row_division(row)
            key = self._stored_row_key(row)
            if division is None or key is None:
                continue
            found.append(
                _CommittedDivisionRow(
                    path=Path(key.abs_path),
                    camera_serial=read_link_cell(row, "camera_serial"),
                    division=CommittedDivision(
                        row=division,
                        rule=DivisionRule.from_cell(
                            read_link_cell(row, "division_rule")
                        ),
                        recording=read_link_cell(row, "group"),
                    ),
                )
            )
        return found

    def _row_on_paths(self, row: Mapping[str, object], paths: Collection[Path]) -> bool:
        """Whether *row* indexes one of the resolved store *paths*."""
        key = self._stored_row_key(row)
        return key is not None and Path(key.abs_path) in paths

    def _recordings_to_divide(
        self,
        stores: Sequence[ProbedEntry],
        division: MediaDivision,
        committed: Sequence[_CommittedDivisionRow],
    ) -> list[list[ProbedEntry]]:
        """Group probed stores into the recordings that *division* makes of them.

        By store, each store is a recording. By camera, a recording is every
        store of one camera serial, with the stores of the serial that the
        index divides by camera already and that still exist. A store without
        a serial is a recording alone, which the planner refuses by camera.
        """
        if division.identity == "store":
            return [[store] for store in stores]
        by_serial: dict[str, list[ProbedEntry]] = {}
        alone: list[list[ProbedEntry]] = []
        for store in stores:
            if store.camera_serial:
                by_serial.setdefault(store.camera_serial, []).append(store)
            else:
                alone.append([store])
        for serial, members in by_serial.items():
            known = {member.path.resolve() for member in members}
            earlier = sorted(
                {
                    committed_row.path
                    for committed_row in committed
                    if committed_row.camera_serial == serial
                    and committed_row.division.rule.identity == "camera"
                    and committed_row.path not in known
                    and committed_row.path.is_dir()
                }
            )
            for path in earlier:
                members.extend(
                    found
                    for found in self._probe_dir_rows([path], set(), recursive=False)
                    if found.media_type == "imgstore"
                )
        return [by_serial[serial] for serial in sorted(by_serial)] + alone

    def _divided_rows(
        self,
        recordings: Sequence[tuple[Sequence[ProbedEntry], MediaDivision]],
        *,
        include_partial: bool,
        committed: Sequence[Mapping[str, object]],
        assignment_source: AssignmentSource,
        reassign: bool = False,
    ) -> _DividedRows:
        """Divide each recording of *recordings* into its media index rows.

        Every refusal is raised before a row is returned, so a write divides
        all of its recordings or none.

        Args:
            recordings: Each recording's probed stores and its declared division.
            include_partial: Whether to write each recording's trailing sequence
                that is still recording.
            committed: The media index rows before the write.
            assignment_source: ``"assigned"`` for a division scope, which the
                rows keep. A scan writes ``scan-imgstore-division`` rows.
            reassign: Whether a scan may divide a store whose identity a caller
                assigned.

        Raises:
            DivisionRefused: As
                :func:`~mosaic.core.media.division_index.plan_recording` raises
                it, or for a store a caller assigned, a name that another
                recording has, a recording that holds other rows, or a
                re-division of a recording whose entries have outputs.
            MediaProbeError: If a store does not open.
        """
        from .media.division_index import (
            PlannedRecording,
            StoreToDivide,
            plan_recording,
            recording_rows,
        )

        divisions = self._committed_divisions(committed)
        camera_sets = self._camera_sets()
        planned: list[tuple[PlannedRecording, list[StoreToDivide]]] = []
        redivided: list[tuple[str, str]] = []
        for stores, division in recordings:
            to_divide = [
                StoreToDivide(
                    path=store.path.resolve(),
                    store_row=self._store_row(store, assignment_source),
                    sync_uuid=store.sync_uuid,
                    camera_set=camera_set_of(
                        store.camera_serial, store.sync_uuid, camera_sets
                    ),
                )
                for store in stores
            ]
            paths = {store.path for store in to_divide}
            own = [row for row in committed if self._row_on_paths(row, paths)]
            if assignment_source != "assigned" and not reassign:
                _refuse_assigned_store(own)
            frozen = [
                dataclasses.replace(
                    found.division,
                    row=dataclasses.replace(
                        found.division.row, abs_path=self.relative_to_root(found.path)
                    ),
                )
                for found in divisions
                if found.path in paths
            ]
            result = plan_recording(
                to_divide,
                frames=division.frames,
                identity=division.identity,
                name=division.name,
                include_partial=include_partial,
                committed=frozen,
            )
            recording = result.plan.recording
            if result.redivision is not None:
                self._refuse_redivision_with_outputs(
                    recording, result.redivision, entries_of_rows(own)
                )
                redivided.append((recording, result.redivision))
            whole = [row for row in own if row_division(row) is None]
            if whole:
                whole_paths = sorted({read_link_cell(row, "abs_path") for row in whole})
                why = f"the stores {whole_paths} are indexed whole"
                self._refuse_redivision_with_outputs(
                    recording, why, entries_of_rows(whole)
                )
                redivided.append((recording, why))
            planned.append((result, to_divide))

        divided = frozenset(
            store.path for _, divided_stores in planned for store in divided_stores
        )
        plans = tuple(result.plan for result, _ in planned)
        self._refuse_taken_recording_names(plans, committed, divided)
        rows: list[dict[str, object]] = []
        for result, divided_stores in planned:
            rows.extend(recording_rows(result, divided_stores))
        for row in rows:
            row["assignment_source"] = (
                "assigned"
                if assignment_source == "assigned"
                else DIVISION_ASSIGNMENT_SOURCE
            )
        return _DividedRows(
            rows=rows,
            plans=plans,
            paths=divided,
            redivided=tuple(redivided),
            display_names={
                (result.plan.recording, sequence): name
                for result, _ in planned
                for sequence, name in result.display_names().items()
            },
        )

    def _refuse_redivision_with_outputs(
        self, recording: str, why: str, entries: Iterable[Entry]
    ) -> None:
        """Refuse to divide *recording* again while *entries* have outputs.

        Raises:
            DivisionRefused: Naming each entry's outputs.
        """
        outputs = self.entry_outputs(entries)
        held = {entry: found for entry, found in outputs.items() if found}
        if not held:
            return
        listed = "; ".join(
            f"{entry_token(*entry)}: {', '.join(found)}"
            for entry, found in sorted(held.items())
        )
        message = (
            f"the recording {recording!r} would be divided again, because {why}, "
            f"and the entries it replaces have outputs ({listed}). Remove them "
            "first, or keep the recording's division."
        )
        raise DivisionRefused("redivision_with_outputs", message)

    def _refuse_taken_recording_names(
        self,
        plans: Sequence[DivisionPlan],
        committed: Sequence[Mapping[str, object]],
        divided: Collection[Path],
    ) -> None:
        """Refuse a recording name that another recording or entry has.

        A name is taken by another recording of the write, by the rows of a
        store other than the divided ones, and by an empty-group sequence of
        that name. A continuous group whose sequences are not divisions of the
        divided stores is a recording declared by hand.

        Raises:
            DivisionRefused: ``recording_name_taken`` or ``mixed_recording``.
        """
        seen: set[str] = set()
        for plan in plans:
            if plan.recording in seen:
                message = (
                    f"two recordings of this write are named {plan.recording!r}. "
                    "Give one of them another name."
                )
                raise DivisionRefused("recording_name_taken", message)
            seen.add(plan.recording)
        elsewhere = [row for row in committed if not self._row_on_paths(row, divided)]
        own = entries_of_rows(
            row for row in committed if self._row_on_paths(row, divided)
        ) | {
            (plan.recording, division.row.sequence)
            for plan in plans
            for division in plan.divisions
        }
        indexed = self._indexed_entries_beside_media()
        named = entries_of_rows(elsewhere) | indexed
        for plan in plans:
            name = plan.recording
            stores = sorted(
                read_link_cell(row, "abs_path")
                for row in elsewhere
                if read_link_cell(row, "group") == name
                and row_division(row) is not None
            )
            members = sorted(
                {
                    sequence
                    for group, sequence in entries_of_rows(
                        row for row in elsewhere if row_division(row) is None
                    )
                    | indexed
                    if group == name and (group, sequence) not in own
                }
            )
            if members and not stores and self.recording_kind(name) == "divided":
                message = (
                    f"the continuous group {name!r} holds the sequences {members}, "
                    "which are not divisions of its store. A recording is the "
                    "divisions of its stores or sequences declared by hand, and "
                    "not both."
                )
                raise DivisionRefused("mixed_recording", message)
            taken = (
                f"the recording of the stores {sorted(set(stores))}"
                if stores
                else f"the group of {members}"
                if members
                else "an empty-group sequence"
                if ("", name) in named
                else None
            )
            if taken is not None:
                message = (
                    f"the recording name {name!r} is {taken} already. Give the "
                    "division a name of its own."
                )
                raise DivisionRefused("recording_name_taken", message)

    def _indexed_entries_beside_media(self) -> set[Entry]:
        """Every entry of the tracks_raw, tracks and labels indexes."""
        return (
            root_index_entries(self, "tracks_raw") | self._tracks_and_labels_entries()
        )

    def _write_media_rows(
        self,
        index_path: Path,
        merge: Callable[[pd.DataFrame], IndexBuild[_MediaMerge]],
        divided: _DividedRows | None,
    ) -> _MediaMerge:
        """Write the media index through *merge*, the manifest agreeing with its rows.

        An index of division rows is written only under a version-4 manifest, and
        the continuous groups of a recording follow its division rows. Neither
        belongs in *merge*, which runs again over other rows when the index
        changed under it. A first pass over the rows as they are makes every
        refusal of *merge* it can before the manifest is touched.

        A recording that no division row remains for is withdrawn before its rows
        go, so a write that stops after the withdrawal leaves a recording a
        rerun withdraws again, and one that stops after the rows would leave a
        group no rerun finds. Once the write ends, whether it returned or
        raised, the groups of every recording the write touched are set again
        from the index as it then is. Whichever writer finishes last therefore
        leaves the groups matching the division rows, whatever the plan it
        started from, and a write its own decision refuses restores them. A
        write refused because a reconcile holds the dataset lock leaves the
        withdrawal in place; rerunning the write repairs it.

        Raises:
            ValueError: If the manifest refuses the recordings as continuous
                groups. Nothing is written.
            IndexLockUnsupported: If the write touches a recording's groups and
                the dataset is on a mount whose client caches. The first manifest
                update refuses, before any row or file is written, in attempt
                mode as in shared mode.
        """
        planned = write_index_file(index_path, merge, dry_run=True)
        if divided is not None:
            self._prepare_divided_manifest(divided)
        self._withdraw_undivided(planned.undivided, planned.rows)
        touched = {recording for recording, _ in planned.undivided}
        if divided is not None:
            touched.update(divided.recordings)
        written = False
        try:
            result = write_index_file(index_path, merge, dataset_dir=self.base_dir)
            written = True
            return result
        finally:
            self._follow_division_rows(index_path, sorted(touched), committed=written)

    def _follow_division_rows(
        self, index_path: Path, recordings: Sequence[str], *, committed: bool
    ) -> None:
        """Declare each of *recordings* continuous when its index divides it.

        *index_path* is the media index. A recording it holds no division row of
        is withdrawn. The index is read inside the manifest's lock, so the last
        of several writers to finish leaves the groups matching the rows. The
        manifest version is not lowered.

        Args:
            index_path: The media index.
            recordings: The recordings the write touched.
            committed: Whether the write returned. The index is then read as a
                generation record vouches for it, so the read finds the rows of
                the write. After a write that raised the index is read as the
                file holds it, so a write that ended because a generation never
                became visible does not wait a second visibility limit here.

        Raises:
            ValueError: If the manifest refuses a recording as a continuous group.
        """
        if not recordings:
            return

        def follow(manifest: DatasetManifest) -> None:
            rows = (
                index_records(read_committed_index(index_path))
                if committed
                else _read_media_index(index_path)
            )
            indexed = _division_groups(rows)
            _withdraw_continuous_groups(
                manifest, [name for name in recordings if name not in indexed]
            )
            held = [name for name in recordings if name in indexed]
            if held:
                _declare_divided_groups(manifest, held)

        self.mutate_manifest(follow)

    def _prepare_divided_manifest(self, divided: _DividedRows) -> None:
        """Raise the manifest to 4 before *divided*'s rows are written.

        Called once the write's refusals pass, so a write refused beforehand
        leaves the manifest as it was. The groups that
        :meth:`_follow_division_rows` declares after the write are checked here,
        so the declaration does not refuse once the rows are written.

        Raises:
            ValueError: If the manifest refuses the recordings as continuous
                groups. Nothing is written.
        """
        names = divided.recordings
        if names:
            self.mutate_manifest(
                lambda manifest: _prepare_divided_manifest(manifest, names)
            )

    def _label_divided_recordings(self, divided: _DividedRows) -> None:
        """Label each division of *divided* written, and report each re-division.

        Each division without a sequence label is labeled by its wall-clock
        start. A later write labels the divisions written before it. Each
        recording divided again is reported on stderr, with why.
        """
        self._label_divisions(divided.display_names)
        _report_redivisions(divided.redivided)

    def _undivided_recordings(
        self,
        committed: Sequence[Mapping[str, object]],
        written: Sequence[Mapping[str, object]],
    ) -> list[tuple[str, str]]:
        """Return each recording whose stores *written* indexes whole, with why.

        Indexing a divided store whole divides its recording again. It is
        refused while an entry of a division row that it replaces has outputs.

        Raises:
            DivisionRefused: ``redivision_with_outputs``, and as
                :meth:`entry_outputs` raises it.
        """
        divisions = [row for row in committed if media_row_key(row).window is not None]
        if not divisions:
            return []
        whole = {
            key.abs_path
            for key in map(self._stored_row_key, written)
            if key is not None and key.window is None
        }
        replaced: dict[str, list[Mapping[str, object]]] = {}
        for row in divisions:
            key = self._stored_row_key(row)
            if key is not None and key.abs_path in whole:
                replaced.setdefault(read_link_cell(row, "group"), []).append(row)
        undivided: list[tuple[str, str]] = []
        for recording, rows in sorted(replaced.items()):
            stores = sorted({read_link_cell(row, "abs_path") for row in rows})
            why = f"the write indexes its stores {stores} whole"
            self._refuse_redivision_with_outputs(recording, why, entries_of_rows(rows))
            undivided.append((recording, why))
        return undivided

    def _withdraw_undivided(
        self,
        undivided: Sequence[tuple[str, str]],
        merged: Iterable[Mapping[str, object]],
    ) -> None:
        """Withdraw each recording of *undivided* that *merged* divides no store of.

        Called before *merged* is written, so the groups of
        :meth:`set_continuous_groups` and the division rows agree once the index
        is written.
        """
        divided = _division_groups(merged)
        names = [recording for recording, _ in undivided if recording not in divided]
        if names:
            self.mutate_manifest(
                lambda manifest: _withdraw_continuous_groups(manifest, names)
            )

    def _label_divisions(self, display_names: Mapping[Entry, str]) -> None:
        """Record each label of *display_names* for an entry without a label.

        An entry's other label cells, such as its promotion lineage, are kept.
        """

        def label(row: SequenceLabelRow) -> SequenceLabelRow | None:
            if row.display_name:
                return None
            name = display_names[row.group, row.sequence]
            return dataclasses.replace(row, display_name=name)

        amend_sequence_labels(self, sorted(display_names), label)

    def entry_outputs(
        self, entries: Iterable[Entry], *, linked: bool = True
    ) -> dict[Entry, list[str]]:
        """Return the outputs each of *entries* has, by artifact.

        An output is a tracks variant, a converted labels variant, a feature run
        or a media variant that covers or indexes the entry, and, when the
        tracking kinds are registered (``mosaic.tracking.register_ops``), a
        tracker run, a frame run, a frame-predictions run or a frame
        selection. Each output is named by its kind and identifiers. An entry
        without outputs maps to an empty list.

        Args:
            entries: The entries to look up.
            linked: Whether the outputs of linked datasets count too.

        Raises:
            DivisionRefused: ``tracking_unregistered``, when the tracking kinds
                are not registered and a root they own holds files.
        """
        from .pipeline.inventory import inventory
        from .pipeline.inventory.model import artifact_label

        wanted = sorted(set(entries))
        found: dict[Entry, list[str]] = {entry: [] for entry in wanted}
        if not wanted:
            return found
        own = (
            self
            if linked
            else self.without_links({link.id for link in self.manifest.links})
        )
        held = inventory(own, kinds=_OUTPUT_KINDS)
        unlisted = held.unavailable_kinds & frozenset(_TRACKING_OUTPUT_KINDS)
        if unlisted:
            occupied = self._tracking_roots_with_files()
            if occupied:
                message = (
                    f"the roots {occupied} hold tracking outputs that this process "
                    "cannot list. Call mosaic.tracking.register_ops() first."
                )
                raise DivisionRefused("tracking_unregistered", message)
        for record in held.records:
            covered = {
                (key[0], key[1])
                for key in record.rows | record.coverage.present
                if not isinstance(key, str)
            }
            label = artifact_label(record.ref)
            for entry in wanted:
                if entry in covered:
                    found[entry].append(label)
        return found

    def _tracking_roots_with_files(self) -> list[str]:
        """The tracking-owned roots that hold a file, by root key."""
        keys = [*TRACKING_ROOTS, *_TRACKING_OUTPUT_ROOTS]
        occupied: list[str] = []
        for key in keys:
            if not self.has_root(key):
                continue
            root = self.get_root(key)
            if root.is_dir() and any(path.is_file() for path in root.rglob("*")):
                occupied.append(key)
        return occupied

    def _divide_scopes(
        self,
        scopes: Sequence[MediaIndexScope],
        *,
        exts: set[str],
        recursive: bool,
        include_partial: bool,
        committed: Sequence[Mapping[str, object]],
    ) -> _DividedRows:
        """Divide the store that each division scope names (:meth:`_divided_rows`).

        Scopes that share a ``group`` and a division are one recording by
        camera, and a scope with an empty ``group`` derives its recording's
        name.

        Raises:
            ValueError: If a division scope names a sequence, or two names, or
                two scopes of one group declare different divisions.
            DivisionRefused: ``not_one_store`` for a directory that is not one
                store, and as :meth:`_divided_rows` raises it.
        """
        declared: dict[tuple[str, MediaDivision], list[ProbedEntry]] = {}
        for scope in scopes:
            division = scope.division
            # A scope with a division names a directory, never files.
            if division is None or scope.directory is None:
                continue
            if scope.sequence:
                msg = (
                    f"the division scope of {scope.directory} names the sequence "
                    f"{scope.sequence!r}. A division names its own sequences; "
                    "give sequence=''."
                )
                raise ValueError(msg)
            if scope.group and division.name and scope.group != division.name:
                msg = (
                    f"the division scope of {scope.directory} names the recording "
                    f"{scope.group!r} and its division names {division.name!r}"
                )
                raise ValueError(msg)
            name = scope.group or division.name
            found = self._probe_dir_rows([scope.directory], exts, recursive)
            store = scope.directory.resolve()
            if [entry.path.resolve() for entry in found] != [store] or (
                found[0].media_type != "imgstore"
            ):
                message = (
                    f"a division scope names one imgstore directory, and "
                    f"{scope.directory} holds {len(found)} media entries"
                    + ("" if found else ", or is not a store")
                )
                raise DivisionRefused("not_one_store", message)
            ruled = division.model_copy(update={"name": name})
            for (other, other_division), _ in declared.items():
                if name and other == name and other_division != ruled:
                    msg = (
                        f"the division scopes of the recording {name!r} declare "
                        "different divisions"
                    )
                    raise ValueError(msg)
            declared.setdefault((name or "", ruled), []).extend(found)
        committed_divisions = self._committed_divisions(committed)
        recordings = [
            (stores, division)
            for (_, division), entries in declared.items()
            for stores in self._recordings_to_divide(
                entries, division, committed_divisions
            )
        ]
        return self._divided_rows(
            recordings,
            include_partial=include_partial,
            committed=committed,
            assignment_source="assigned",
        )

    def _checked_scope_files(
        self,
        scopes: Sequence[MediaIndexScope],
        *,
        exts: set[str],
        recursive: bool,
    ) -> list[Path]:
        """The resolved files that *scopes* list, refused before anything is read.

        A scope directory's media is walked, without probing, only when some
        scope lists files, to find a file that both take.

        Raises:
            ValueError: As :meth:`write_media_index` raises it for its scopes.
        """
        from .media.imgstore_io import is_imgstore

        listed: dict[Path, MediaIndexScope] = {}
        for scope in scopes:
            if scope.directory is not None:
                if user_path(scope.directory).is_file():
                    message = (
                        f"the directory {scope.directory} of a media scope is "
                        "a file; list it in files"
                    )
                    raise ValueError(message)
                continue
            names: dict[str, Path] = {}
            for given in scope.files:
                path = user_path(given)
                if not path.exists():
                    message = f"the listed file {given} does not exist"
                    raise ValueError(message)
                if path.is_dir() and not is_imgstore(path):
                    message = f"{given} is listed but is not a media file or imgstore"
                    raise ValueError(message)
                resolved = path.resolve()
                if resolved in listed:
                    message = f"{given} is listed twice by the media scopes"
                    raise ValueError(message)
                listed[resolved] = scope
                if path.name in names:
                    message = (
                        f"{names[path.name]} and {path} of one scope share the "
                        f"basename {path.name!r}; give each folder a scope of its own"
                    )
                    raise ValueError(message)
                names[path.name] = path
        if not listed:
            return []
        for scope in scopes:
            if scope.directory is None:
                continue
            walk = _walk_media(self, [user_path(scope.directory)], exts, recursive)
            taken = [path for path, _ in walk.candidates]
            for path in [*taken, *walk.imgstore_dirs]:
                if path.resolve() in listed:
                    message = (
                        f"{path} is listed twice: by a file list and under the "
                        f"scope directory {scope.directory}"
                    )
                    raise ValueError(message)
        return list(listed)

    def _refuse_unusable_cameras(
        self,
        scopes: Sequence[MediaIndexScope],
        committed: Sequence[Mapping[str, object]],
        *,
        exts: set[str],
        recursive: bool,
    ) -> None:
        """Refuse a scope whose camera no op could name, before anything is probed.

        A camera that every file of the scope has in the index already is left, so a
        reorder of an index that holds one goes through. A division takes no camera.

        Raises:
            ValueError: If the camera is not usable as one path component.
        """
        for scope in scopes:
            if scope.camera is None or scope.division is not None:
                continue
            try:
                _ = validate_entry_name(scope.camera, "camera")
            except ValueError:
                files = [user_path(given) for given in scope.files]
                if scope.directory is not None:
                    walk = _walk_media(
                        self, [user_path(scope.directory)], exts, recursive
                    )
                    files = [path for path, _ in walk.candidates]
                    files.extend(walk.imgstore_dirs)
                indexed = {
                    self._media_file_path(read_link_cell(row, "abs_path"))
                    for row in committed
                    if read_link_cell(row, "camera") == scope.camera
                }
                if any(path.resolve() not in indexed for path in files):
                    raise

    def _media_file_path(self, stored: str) -> Path:
        """The resolved file that a media row's stored ``abs_path`` names."""
        return self.resolve_path(stored).resolve()

    def _kept_positions(
        self,
        positions: Mapping[tuple[str, str, str], int],
        kept: Iterable[Mapping[str, object]],
    ) -> dict[tuple[str, str, str], int]:
        """The *positions*, keyed ``(group, sequence, basename)``, on kept files.

        A position applies to the one file of its sequence among the *kept* rows
        that has its basename, and is dropped when none or several do. The
        result is keyed ``(group, sequence, path)``.
        """
        files: dict[tuple[str, str, str], set[Path]] = {}
        for row in kept if positions else ():
            path = self._media_file_path(str(row["abs_path"]))
            key = (str(row["group"]), str(row["sequence"]), path.name)
            files.setdefault(key, set()).add(path)
        found: dict[tuple[str, str, str], int] = {}
        for (group, sequence, name), position in positions.items():
            matches = files.get((group, sequence, name), set())
            if len(matches) == 1:
                (path,) = matches
                found[(group, sequence, str(path))] = position
        return found

    def write_media_index(
        self,
        scopes: Iterable[MediaIndexScope],
        *,
        extensions: Tuple[str, ...] = (".mp4", ".avi"),
        index_filename: str = "index.csv",
        recursive: bool = True,
        include_partial: bool = False,
    ) -> MediaIndexResult:
        """Project explicit sequence assignments into a valid media index.

        The assignment-driven counterpart to :meth:`index_media`: rather than
        deriving each file's (group, sequence) from the track keymap, the caller
        passes :class:`MediaIndexScope` objects, each with its media, the
        explicit identity, and this session's arranged order. A scope names a
        directory or lists files, and one call takes both kinds. Every file
        found under a scope directory, and every listed file, is given that
        scope's identity; a file with facts is not probed, and an unchanged one
        keeps the facts of its row. A listed file is taken whatever its
        extension, and one that does not decode is skipped with a warning.
        A file keeps the ``cm_per_pixel`` of its rows, as in a scan, also in
        another sequence and with other content.
        ``video_order`` is densified per (group, sequence, camera) as "existing
        videos first by prior order, then this session's videos by arranged
        position", **over the passed scopes' sequences only**. A name in
        ``order_by_name`` that no file of its scope has gives its position to
        the one kept file of that sequence with that basename. Every index row
        that is neither under a scope directory nor of a listed file (other
        sequences, external ``abs_path`` values) is preserved verbatim, order
        cell included; and the file is written atomically with root-relative
        ``abs_path`` for a file inside the dataset. This is the single entry
        point the API's upload finalize calls -- the API owns none of these
        semantics itself.

        Overlapping scope directories are caller error, as they are for
        :meth:`write_tracks_raw_index`: a file scanned by two directory scopes
        is written once, first occurrence winning, and the collision is reported
        to stderr. A file list is exact, so a listed file that another scope
        takes too is refused. The return carries the written index path and any
        :class:`MediaIndexDisagreement`s -- files whose stored uuid differed from
        the injected one, reported not raised.

        A plain video has the camera of its scope, ``""`` where the scope states
        none. The camera of an imgstore is chosen over every row of its entry, by
        the rule of a scan and by the cameras that the scopes state
        (:class:`MediaIndexScope`). The outputs that name a camera which the write
        would change are listed once, before the index lock. What the write named or
        left without a camera is printed.

        Unsynchronized imgstores under one scope join its sequence as clips when
        they share a ``camera_serial``. A scope holding unsynchronized stores of
        two or more distinct serials is refused before anything is written,
        unless one ``camera_sets`` item of a media source holds all of the
        serials. Each serial is then a camera of the sequence.

        A scope with a ``division`` divides its one store into sequences of
        whole chunks (:class:`MediaIndexScope`). Its rows replace every row of
        the store, the undivided one included, in the one index write, and the
        recording is then declared continuous. *include_partial* writes each
        recording's trailing sequence that is still recording, which is
        otherwise held back. The result's ``divisions``, ``held_back`` and
        ``refused`` report each recording's plan. A recording divided before
        keeps its divisions. A division with another rule or name divides the
        recording again, which is refused while its entries have outputs
        (:meth:`entry_outputs`), and the division of a store indexed whole is
        refused while that store's entries have outputs. A re-division without
        outputs is reported on stderr. A scope without a division over a divided
        store divides its recording again in the same way, and the recording
        then leaves ``continuous_groups``. Call ``mosaic.tracking.register_ops()``
        first, so that the tracking outputs are listed. The manifest is raised
        to version 4 before the index is written, and the recordings are
        declared continuous after it.

        Raises:
            ValueError: If a listed file does not exist or is a directory other
                than an imgstore, if two scopes take one listed file, if two
                files of one scope's list share a basename, if a scope's
                ``directory`` is a file, or if a scope's ``camera`` holds a ``/``,
                a backslash or a NUL and a file of it does not have that camera
                already. Nothing is probed or written.
            StoreGroupingError: If a scope holds unsynchronized imgstores of
                distinct non-empty ``camera_serial`` values that no declared
                camera set joins. If a file would become a clip of a store that
                outputs keep at the same camera, such as a file without a camera
                beside a store of camera ``""`` with a frame run. If an explicit
                camera would change a store that outputs keep, which the message
                lists. If the index changed during the write so that outputs were
                not listed. Nothing is written.
            DivisionRefused: If a division scope's store cannot be divided, each
                refusal with its ``reason``. Nothing is written.
        """
        from .media.camera_findings import (
            media_findings,
            refuse_scopes,
            shared_camera_message,
        )

        media_root = self.get_root(self.resolve_media_root())
        index_path = media_root / index_filename
        exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        scope_list = list(scopes)
        listed = self._checked_scope_files(scope_list, exts=exts, recursive=recursive)
        # What this write replaces: the rows under the scope directories and the
        # rows of the listed files.
        claim = _claims_below(
            scope.directory for scope in scope_list if scope.directory is not None
        ) | ScanClaim.over_files(listed)
        division_scopes = [scope for scope in scope_list if scope.division is not None]

        # --- Probe phase: expensive, read-only, and deliberately unlocked. ---
        #
        # Everything here either probes the filesystem or builds an advisory map,
        # and probing a large upload takes minutes. Holding the index lock across
        # it would blow index_lock's DEFAULT_TIMEOUT_S, which is tuned for a CSV
        # rewrite measured in milliseconds, so a concurrent writer would fail on
        # a healthy system. The authoritative read -- the rows to preserve and
        # the prior order they carry -- happens again inside the lock below.
        existing = _read_media_index(index_path)
        self._refuse_unusable_cameras(
            scope_list, existing, exts=exts, recursive=recursive
        )

        # The prior row for each scoped file, and -- when its file has not moved
        # -- the measurement that row already holds. Built in one pass, on one
        # key, because they answer two halves of the same question.
        #
        # Keyed on the **resolved path**, never the basename. Two sequences can
        # each hold a "video.mp4", and a basename key would serve one sequence's
        # measurement for the other's file. This replaces a basename-keyed uuid
        # map that degraded to reporting nothing on a collision: correct, but it
        # meant the case most in need of a comparison was the one case that got
        # none, twenty lines above a cache that was path-keyed for this reason.
        #
        # The cache is the WRITE path being cheap, and it is allowed to be. The
        # audit path -- reprobe-media -- re-probes unconditionally and is what
        # detects a file replaced in place on a share. Do not apply this shortcut
        # there: a cache that skips the probe skips the comparison that IS the
        # check. What escapes here is narrower than that sounds -- a replacement
        # preserving size *and* mtime exactly -- and is recorded in `drift.py`.
        prior_row_by_key: dict[MediaRowKey, dict[str, str]] = {}
        cached_facts_by_key: dict[MediaRowKey, MediaFacts] = {}
        for row in existing:
            if not self._row_claimed(row, claim):
                continue
            stored = read_link_cell(row, "abs_path")
            if not stored:
                continue
            resolved = self.resolve_path(stored).resolve()
            key = dataclasses.replace(media_row_key(row), abs_path=str(resolved))
            prior_row_by_key[key] = dict(row)
            facts = self._unchanged_row_facts(row, resolved)
            if facts is not None:
                cached_facts_by_key[key] = facts

        disagreements: list[MediaIndexDisagreement] = []
        drift: list[MediaDrift] = []

        # Probe each scope's media and assign its explicit identity; collect this
        # session's arranged positions keyed (group, sequence, path).
        divided = (
            self._divide_scopes(
                division_scopes,
                exts=exts,
                recursive=recursive,
                include_partial=include_partial,
                committed=existing,
            )
            if division_scopes
            else _DividedRows()
        )
        fresh: list[dict[str, object]] = []
        session_positions: dict[tuple[str, str, str], int] = {}
        # The camera that the scope of each row states.
        scope_cameras: dict[MediaRowKey, str | None] = {}
        # Arranged names that no file of their own scope has.
        unmatched_positions: dict[tuple[str, str, str], int] = {}
        for scope in scope_list:
            if scope.division is not None:
                continue
            group_safe = to_safe_name(scope.group) if scope.group else ""
            sequence_safe = to_safe_name(scope.sequence)
            walked: set[Path] = set()
            entries = self._probe_dir_rows(
                scope.files if scope.directory is None else [scope.directory],
                exts,
                recursive,
                scope.facts_by_name,
                cached_facts_by_key,
                walked=walked,
            )
            self._refuse_unsynced_cameras(scope, entries)
            for entry in entries:
                # The same inequality means two different things, and only
                # `entry.origin` tells them apart. Against an INJECTED
                # measurement it is a caller describing a different file than the
                # row did -- an ordinary re-upload, which is what
                # MediaIndexDisagreement has always reported. Against a PROBED
                # one it is the bytes having moved under a stable path, which is
                # drift. A CACHED measurement *is* the stored one, so comparing
                # it could only ever produce a false positive.
                prior = prior_row_by_key.get(
                    MediaRowKey.of(str(entry.path.resolve()), None)
                )
                if prior is not None and entry.origin != "cached":
                    change = classify_identity(prior, entry.probe)
                    if change in ("content_digest_changed", "video_uuid_changed"):
                        if entry.origin == "injected":
                            disagreements.append(
                                MediaIndexDisagreement(
                                    basename=entry.path.name,
                                    prior_uuid=media_row_uuid(prior),
                                    injected_uuid=str(
                                        entry.probe.get("video_uuid", "")
                                    ),
                                )
                            )
                        else:
                            drift.append(
                                MediaDrift(
                                    stored_path=read_link_cell(prior, "abs_path"),
                                    resolved_path=entry.path,
                                    change=change,
                                    recorded_uuid=media_row_uuid(prior),
                                    measured_uuid=str(
                                        entry.probe.get("video_uuid", "")
                                    ),
                                    recorded_digest=read_link_cell(
                                        prior, "content_digest"
                                    ),
                                    measured_digest=str(
                                        entry.probe.get("content_digest", "")
                                    ),
                                )
                            )
                built = build_media_index_row(
                    path=entry.path,
                    stat=entry.stat,
                    to_store_path=self.relative_to_root,
                    group=scope.group,
                    sequence=scope.sequence,
                    group_safe=group_safe,
                    sequence_safe=sequence_safe,
                    # The merge chooses the camera of a store.
                    camera=scope.camera or "",
                    sync_uuid=entry.sync_uuid,
                    camera_serial=entry.camera_serial,
                    probe=entry.probe,
                    media_type=entry.media_type,
                    assignment_source="assigned",
                )
                fresh.append(built)
                # The first of two scopes over one file is the one that is written.
                _ = scope_cameras.setdefault(media_row_key(built), scope.camera)
                # Through the stored form, so the key is the one the row's
                # abs_path gives at densification.
                path = self._media_file_path(self.relative_to_root(entry.path))
                # A caller names a link by its own name or by its target's.
                for name in (entry.path.name, path.name):
                    position = scope.order_by_name.get(name)
                    if position is not None:
                        key = (scope.group, scope.sequence, str(path))
                        session_positions[key] = position
                        break
            # A file that yields no entry still has its name, so that name
            # orders no kept file of the sequence.
            own_names = {
                name
                for given in (scope.files if scope.directory is None else walked)
                for name in (given.name, user_path(given).resolve().name)
            }
            for name, position in scope.order_by_name.items():
                if name not in own_names:
                    key = (scope.group, scope.sequence, name)
                    unmatched_positions[key] = position

        # Overlapping scope directories are caller error, and the sibling
        # write_tracks_raw_index already says so and dedupes on abs_path. Media
        # did not, so one file scanned by two scopes landed twice under two
        # sequence names -- which puts one video uid into two sequences' media
        # compositions, or twice into one.
        #
        # Fresh-vs-fresh only: the claim already guarantees preserved and
        # fresh are disjoint by resolved path, and a blanket dedup across both
        # would drop a legitimately duplicated external row. Reported rather than
        # silently collapsed, because nothing else tells the caller its scopes
        # overlap. Note this is not the same thing as two byte-identical files in
        # one sequence, which legitimately share one video_uuid and are two rows.
        scanned = self._dedupe_scope_rows(fresh)

        # --- Commit phase: cheap, and locked. ---
        #
        # Re-read authoritatively inside the lock rather than reusing the probe
        # phase's snapshot: another writer may have landed rows while this one
        # was probing, and they are exactly the rows this write must preserve.
        # Everything from here is in-memory work plus one terminal
        # ``atomic_write``. Not because ``index_lock`` requires it any more -- it
        # holds a sidecar no rename touches -- but because the probe phase above
        # is unbounded I/O and the lock's timeout is tuned for a CSV rewrite.
        index_path.parent.mkdir(parents=True, exist_ok=True)
        touched = {
            (scope.group, scope.sequence)
            for scope in scope_list
            if scope.division is None
        } | entries_of_rows(divided.rows)

        camera_sets = self._camera_sets()

        def arrange(
            committed: Sequence[Mapping[str, object]], listed: ListedOutputs
        ) -> MediaArrangement:
            return arrange_scopes(
                [*scanned, *divided.rows],
                [
                    dict(row)
                    for row in committed
                    if not self._row_claimed(row, claim)
                    and not self._row_on_paths(row, divided.paths)
                ],
                committed,
                scope_cameras,
                camera_sets=camera_sets,
                listed=listed,
                stored_key=self._stored_row_key,
            )

        listed_outputs = self._listed_outputs(
            lambda listed: arrange(_read_media_index(index_path), listed)
        )

        def merge(base: pd.DataFrame) -> IndexBuild[_MediaMerge]:
            committed = index_records(base)
            prior_order = build_prior_order(committed, resolve=self._media_file_path)
            arranged = arrange(committed, listed_outputs)
            refuse_scopes(arranged, self.resolve_path)
            # Both are copies, which the steps below edit in place.
            fresh, preserved = arranged.fresh, arranged.preserved
            # A scale is user knowledge of a file's pixels, which no assignment
            # or division measures again.
            self._keep_calibration(fresh, committed)
            written = entries_of_rows(fresh)
            self.refuse_entry_key_collision(
                written, self._entries_beside_media_write(written, committed, preserved)
            )
            undivided = self._undivided_recordings(committed, fresh)

            # Carry transcode derivative links onto the fresh rows (a re-finalize
            # of a transcoded sequence must not drop its routing links), merge
            # with the preserved rows, densify video_order, and write atomically.
            #
            # Densified over the sequences THIS write was given, not over the
            # whole file. ``densify_video_order`` renumbers every row it is
            # handed, and ``build_prior_order`` skips a blank ``video_order``
            # cell -- so an untouched sequence carrying blank cells was being
            # renumbered by name during someone else's upload, which contradicts
            # this method's own "preserved verbatim" contract and moves a media
            # composition hash for a sequence nobody named.
            #
            # The partition key is membership in *touched*, not
            # preserved-vs-fresh: a preserved row can belong to a touched
            # sequence when no scope claims its ``abs_path``,
            # and leaving it out would collide its order with the fresh rows.
            # ``densify_video_order`` mutates in place and its return is
            # discarded, so *merged* keeps its construction order and the file's
            # row order is unchanged.
            #
            # One behaviour change to know: a legacy index with gappy orders is
            # no longer globally re-densified as a side effect of an unrelated
            # write. That cleanup was doing damage; offering it deliberately is a
            # repair command, not a byproduct of an upload.
            self._carry_forward_derivative_links(fresh, committed)
            merged: list[dict[str, object]] = [*preserved, *fresh]
            in_scope = [
                row
                for row in merged
                if (str(row.get("group", "")), str(row.get("sequence", ""))) in touched
            ]
            densify_video_order(
                in_scope,
                session_positions=session_positions
                | self._kept_positions(unmatched_positions, preserved),
                prior_order=prior_order,
                resolve=self._media_file_path,
            )
            frame = frame_from_rows(merged)
            return IndexBuild(
                media_index_frame(frame),
                _MediaMerge(
                    merged,
                    frame,
                    undivided,
                    tuple(arranged.notes),
                    tuple(arranged.shared),
                ),
            )

        written_media = self._write_media_rows(index_path, merge, divided)
        merged = written_media.rows
        self._label_divided_recordings(divided)
        _report_redivisions(written_media.undivided)
        self._write_media_compositions(merged)
        for shared in written_media.shared:
            path = str(self.resolve_path(shared.stored))
            print(
                f"[write_media_index] {shared_camera_message(shared, path)}",
                file=sys.stderr,
            )
        for finding in (
            *media_findings(written_media.notes, {}, self.resolve_path),
            *unmatched_calibration_findings(self),
        ):
            print(f"[write_media_index] {finding.message}", file=sys.stderr)
        for moved in drift:
            print(
                f"[write_media_index] drift: {moved.stored_path} "
                f"({moved.change}) recorded={moved.recorded_uuid or '-'} "
                f"measured={moved.measured_uuid or '-'}",
                file=sys.stderr,
            )
        return MediaIndexResult(
            index_path=index_path,
            disagreements=disagreements,
            drift=drift,
            divisions=divided.plans,
        )

    def _write_media_compositions(self, rows: list[dict[str, object]]) -> None:
        """Project the media rows just committed into ``media_raw/sequences.csv``.

        Computed from the in-memory rows rather than by re-reading the file:
        cheaper, and it is exactly the state this process committed. The repair
        path recomputes from disk and both go through the same functions, so the
        two cannot diverge.

        Skipped when the media root resolves to ``media``, a legacy dataset
        with no ``media_raw`` where the index holds derivatives. A derivative is
        named by its source's identity and has no composition of its own. The
        index holds no row for it.

        Called after the index write and outside its lock. See
        :mod:`mosaic.core.pipeline.sequence_index` for why that order cannot be
        inverted.
        """
        if self.resolve_media_root() != "media_raw":
            return
        compositions = media_raw_compositions(rows)
        _ = write_sequence_compositions(self, "media_raw", compositions=compositions)

    def _write_tracks_raw_compositions(
        self,
        rows: Sequence[Mapping[str, object]],
        *,
        if_changed: bool = False,
    ) -> None:
        """Project the raw-track rows just committed into ``tracks_raw/sequences.csv``.

        Args:
            rows: The rows of ``tracks_raw/index.csv``.
            if_changed: Write only when the projection differs from what *rows*
                compose, so a call that finds it current writes nothing.
        """
        compositions = tracks_raw_compositions(rows)
        if if_changed and sequence_compositions_current(
            self, "tracks_raw", compositions
        ):
            return
        _ = write_sequence_compositions(self, "tracks_raw", compositions=compositions)

    def _write_labels_raw_compositions(self, rows: list[dict[str, object]]) -> None:
        """Project the raw-label rows just committed into ``labels_raw/sequences.csv``.

        The ``tracks_raw`` sibling, differing only in which composition function
        stamps the members: the raw-source index schema and its member grouping
        are shared, so both roots group their rows alike.
        """
        compositions = labels_raw_compositions(rows)
        _ = write_sequence_compositions(self, "labels_raw", compositions=compositions)

    def display_names(self) -> dict[tuple[str, str], str]:
        """Every recorded sequence label, keyed by its ``(group, sequence)`` token.

        One read for a listing, rather than one per row. Sequences with no
        recorded label are absent from the mapping, so a caller falls back to the
        token by ``.get(key, default)`` rather than by testing for emptiness.
        """
        frame = read_sequence_labels(self)
        return {
            (str(row["group"]), str(row["sequence"])): str(row["display_name"])
            for _, row in frame.iterrows()
            if str(row["display_name"])
        }

    def display_name(self, group: str, sequence: str) -> str:
        """What to call this sequence to a human: its label, or its token.

        The fallback is the whole design. A token is a perfectly good name until
        someone chooses a better one, so a dataset that has never recorded a
        label reads exactly as it did before labels existed -- and no caller
        needs to branch.
        """
        return self.display_names().get(
            (group, sequence), make_entry_key(group, sequence)
        )

    def set_display_name(
        self, group: str, sequence: str, name: str, *, display_group: str = ""
    ) -> None:
        """Record what to call *(group, sequence)*. Touches no file but this one.

        Relabelling is metadata and must not move a directory, rewrite an
        ``abs_path``, or change the token that every filename and every index
        join key is built from. Passing ``""`` clears the label and returns the
        sequence to being called by its token. The sequence's ``derived_from``
        lineage is kept.
        """
        entry = (
            validate_entry_name(group, "group"),
            validate_entry_name(sequence, "sequence"),
        )
        amend_sequence_labels(
            self,
            [entry],
            lambda row: dataclasses.replace(
                row, display_group=display_group, display_name=name
            ),
        )

    def rebuild_sequence_index(self, root: SourceRoot) -> Path | None:
        """Recompute *root*'s per-sequence index from that root's ``index.csv``.

        The repair entry point, for a projection left absent or stale by a crash
        between the two writes, or by a hand-edited index. Returns the written
        path, or ``None`` when the root is unset.

        It reads from disk where the writers project from the rows they just
        committed, and both go through the same composition functions -- so this
        is also the tests' oracle: what a writer wrote and what a rebuild
        produces must agree, and a divergence is a bug in one of them.
        """
        try:
            _ = self.get_root(root)
        except KeyError:
            return None
        if root == "media_raw":
            if self.resolve_media_root() != "media_raw":
                return None
            rows = [dict(row) for row in self.read_media_index()]
            self._write_media_compositions(rows)
        elif root == "labels_raw":
            index_path = self.get_root(root) / "index.csv"
            rows = [dict(row) for row in _read_tracks_raw_index(index_path)]
            self._write_labels_raw_compositions(rows)
        else:
            index_path = self.get_root(root) / "index.csv"
            rows = [dict(row) for row in _read_tracks_raw_index(index_path)]
            self._write_tracks_raw_compositions(rows)
        return sequence_index_path(self, root)

    def _prior_digests(self, index_path: Path) -> dict[Path, str]:
        """The digests of a prior row and its companions, reusable while their files hold.

        Keyed on the resolved absolute path and admitted only when the stored
        ``size_bytes`` and ``mtime_iso`` both still match the file on disk --
        the same shape, and for the same reason, as the media write path's facts
        cache. Without it, turning checksums on by default would re-hash every
        raw file under a scope directory on every re-finalize, which for a corpus
        on a slow share is the difference between a usable default and one
        everybody turns off.

        A companion's digest is keyed by the file beside the row's resolved file
        that the record names, and admitted by the same rule. A row whose
        ``companions`` cell does not parse contributes no companion: the scan
        refuses it under the lock if it keeps the row.

        A size-and-mtime match is **not** proof of identical content, and this
        is the write path, which is allowed to be cheap. The audit that catches a
        file replaced in place with the same size and timestamp is a separate
        unconditional re-hash, exactly as ``reprobe-media`` is for measurements;
        do not apply this shortcut there, because a cache that skips the read
        skips the comparison that IS the check.
        """

        digests: dict[Path, str] = {}
        for row in _read_tracks_raw_index(index_path):
            stored = str(row.get("abs_path", "") or "").strip()
            if not stored:
                continue
            resolved = self.resolve_path(stored).resolve()
            digest = str(row.get("md5", "") or "").strip()
            if digest and _file_unmoved(
                resolved, row.get("size_bytes", ""), row.get("mtime_iso", "")
            ):
                digests[resolved] = digest
            try:
                recorded = companions_of(row)
            except ValueError:
                continue
            for companion in recorded:
                beside = resolved.parent / companion.name
                if companion.md5 and _file_unmoved(
                    beside, companion.size_bytes, companion.mtime_iso
                ):
                    digests[beside.resolve()] = companion.md5
        return digests

    @staticmethod
    def _dedupe_scope_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
        """Keep one row per row key, first occurrence winning.

        The key is the stored ``abs_path`` and a division's chunks
        (:func:`~mosaic.core.media.facts_columns.media_row_key`), so the
        divisions of one store are each kept. Two :class:`MediaIndexScope`s over
        one directory each probe the same files and each stamp their own
        ``(group, sequence)``, so the same file lands twice under two
        identities. Reported to stderr rather than collapsed silently: the
        scopes come from a caller who believes they are disjoint, and nothing
        else would tell them otherwise.
        """
        seen: dict[MediaRowKey, dict[str, object]] = {}
        kept: list[dict[str, object]] = []
        for row in rows:
            stored = media_row_key(row)
            first = seen.get(stored)
            if first is not None:
                print(
                    f"[write_media_index] {stored.abs_path} is under two scopes "
                    f"({first.get('group', '')!r}, {first.get('sequence', '')!r}) "
                    f"and ({row.get('group', '')!r}, {row.get('sequence', '')!r}); "
                    f"keeping the first.",
                    file=sys.stderr,
                )
                continue
            seen[stored] = row
            kept.append(row)
        return kept

    def read_media_index(
        self, index_filename: str = "index.csv"
    ) -> list[dict[str, str]]:
        """Read the **originals** index as string-cell records (empty if absent).

        A dataset has two media indexes, and this reads one of them: the
        originals under :meth:`resolve_media_root` -- ``media_raw/index.csv``
        wherever that root is declared, ``media/index.csv`` only on a dataset
        predating the split. The other, ``media/index.csv`` holding one row per
        transcode derivative, is reached through :meth:`media_routing_context`.

        The bare name is deliberate: it cannot address the derivative index, so
        there is nothing here to disambiguate. What varies is which *root* holds
        the originals, which is why this resolves rather than naming one.
        """
        media_root = self.get_root(self.resolve_media_root())
        return _read_media_index(media_root / index_filename)

    def sweep_tracking(
        self,
        *,
        apply: bool,
        roots: Sequence[str] | None = None,
        retention_overrides: Mapping[str, float] | None = None,
        execution_id: str = "",
        now: "datetime.datetime | None" = None,
    ) -> "SweepReport":
        """Reclaim finished tracker intermediates under ``_tracking``.

        Dry-run unless *apply*. Walks ``<_tracking>/<tool>/<run_id>/<entry>/``,
        classifies each entry directory from its markers, its index row and its
        age, and removes only the classes the decision module authorizes -- rows
        first, then files, so a crash between them leaves rows naming absent
        files (which :meth:`reindex` repairs) rather than files nothing names.

        **The claim is the gate.** A directory a live execution holds is never a
        candidate, and neither is one this dataset's index does not yet name:
        several producers append their rows only after the whole batch, so
        mid-run most finished directories are unrowed and every one of them is
        work in progress.

        Three gates decline before anything is read, each returning a report with
        ``considered=False`` rather than raising. The third is the one that
        matters most: a dataset whose tracker root still points inside
        ``tracks_raw`` (an older layout) is refused outright, because
        deleting under it would delete user uploads.

        Root resolution and the writes live here; the decisions live in
        :mod:`~mosaic.core.pipeline.sweep`, which knows nothing about datasets.

        Args:
            apply: Perform the deletions. Default is a report.
            roots: Restrict to these tracker root keys.
            retention_overrides: Per retention class, in days.
            execution_id: The asking execution, so its own claims read as
                ``mine``. A sweeper normally passes none, which matches nothing.
            now: Override for the current instant, for tests.

        Returns:
            A :class:`~mosaic.core.pipeline.sweep.SweepReport`.
        """
        from typing import get_args

        from .pipeline.sweep import (
            DeclineReason,
            RetentionClass,
            SweepEntry,
            classify_entry,
            declined_sweep,
            deletable,
            retention_days,
            summarize,
        )
        from .pipeline.tracking_roots import TRACKING_ROOTS

        if not self.has_root(TRACKING_ROOT):
            return declined_sweep("no-tracking-root")
        if legacy_tracking_roots(self.roots):
            return declined_sweep("legacy-layout")

        base = self.base_dir.resolve()
        wanted = set(roots) if roots is not None else set(TRACKING_ROOTS)
        overrides: dict[RetentionClass, float] = {}
        # From the alias rather than a literal pair: a window nobody can set is
        # a window silently ignored, and adding a retention class must not be
        # the kind of change that needs this line remembered.
        classes: tuple[RetentionClass, ...] = get_args(RetentionClass)
        for name, days in (retention_overrides or {}).items():
            if name in classes:
                overrides[name] = days

        keys = sorted(wanted & set(TRACKING_ROOTS))
        conversion_keys = [
            key for key in keys if TRACKING_ROOTS[key].retention == "conversion"
        ]
        other_keys = [key for key in keys if key not in set(conversion_keys)]
        promoted_runs = self._promoted_from()

        decided: list[SweepEntry] = []

        def classify_root(key: str, pinned: frozenset[Path]) -> DeclineReason | None:
            if not self.has_root(key):
                return None
            root = self.get_root(key)
            if base not in root.resolve().parents and root.resolve() != base:
                return "root-outside-dataset"
            if not root.exists():
                return None
            rowed = self._rowed_entries(key)
            window = retention_days(key, overrides)
            for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for entry_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                    decided.append(
                        classify_entry(
                            entry_dir,
                            root_key=key,
                            run_id=run_dir.name,
                            entry=entry_dir.name,
                            run_log_base=self.base_dir,
                            execution_id=execution_id,
                            rowed=(run_dir.name, entry_dir.name) in rowed,
                            promoted=run_dir.name in promoted_runs,
                            max_age_days=window,
                            pinned=entry_dir.resolve() in pinned,
                            now=now,
                        )
                    )
            return None

        # Consumers first, then the conversions they pin. One pass either way:
        # a slot whose last reader is reclaimed in *this* run is reclaimed with
        # it, and one whose reader survives is refused.
        for key in other_keys:
            reason = classify_root(key, frozenset())
            if reason is not None:
                return declined_sweep(reason)
        if conversion_keys:
            going = {
                entry.path.resolve() for entry in decided if deletable(entry.verdict)
            }
            pinned_slots = self._pinned_conversions(going)
            for key in conversion_keys:
                reason = classify_root(key, pinned_slots)
                if reason is not None:
                    return declined_sweep(reason)

        report = summarize(decided, applied=apply)
        going_runs = {entry.run_id for entry in decided if deletable(entry.verdict)}
        if going_runs:
            self._warn_camera_records(
                "sweep-tracking",
                going_runs & self._variants_of_unknown_camera(),
                dry_run=not apply,
            )
        if not apply:
            return report
        return self._perform_sweep(report, deletable)

    def _pinned_conversions(self, going: set[Path]) -> frozenset[Path]:
        """Shared conversion slots a surviving tracker directory still reads.

        The pin is **derived from markers, never from an index row**, and the
        difference is the whole point. Several producers append their rows only
        after the whole batch, so mid-run a live tracking run has written its
        convert marker and no row at all. Keying this on the index would leave
        exactly that run's conversion looking unreferenced, and reclaim a `.pv`
        out from under a track phase that is reading it.

        *going* is what this sweep has already decided to remove, so a slot
        whose last reader is reclaimed in the same pass is not pinned by it --
        which is what makes the cascade single-pass rather than needing a second
        run to catch up.

        Walks every ``retention == "tracker"`` root **regardless of any root
        narrowing the caller asked for**: `--root trex-convert` must still read
        the tracker roots, or restricting the sweep to the cache would reclaim
        all of it.
        """
        from .pipeline.markers import read_phase_marker
        from .pipeline.tracking_roots import TRACKING_ROOTS

        pinned: set[Path] = set()
        for key, root_spec in sorted(TRACKING_ROOTS.items()):
            if root_spec.retention != "tracker" or not self.has_root(key):
                continue
            root = self.get_root(key)
            if not root.exists():
                continue
            for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                for entry_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                    if entry_dir.resolve() in going:
                        continue
                    marker = read_phase_marker(entry_dir, "convert")
                    if marker is None or not marker.recorded_output:
                        continue
                    pinned.add(
                        self.resolve_path(marker.recorded_output).parent.resolve()
                    )
        return frozenset(pinned)

    def _promoted_from(self) -> set[str]:
        """Producer runs a promoted correction has superseded.

        Promotion is the *primary* eviction signal and age the fallback, for a
        reason worth keeping: once a corrected track set is in ``tracks_raw``,
        the tracker output it was corrected from has served its purpose and its
        retention window is beside the point. The link is ``derived_from`` on
        the dataset-level ``sequences.csv``.

        An absent label file means nothing has been promoted, which is the
        ordinary state and not an error.
        """
        path = sequence_label_path(self)
        if not path.exists():
            return set()
        try:
            frame = sequence_labels(path).read()
        except (OSError, pd.errors.ParserError):
            return set()
        if "derived_from" not in frame.columns:
            return set()
        # One cell can name several: a sequence corrected twice supersedes both
        # producer runs, and the label row that records them is one per sequence.
        return {
            run
            for value in frame["derived_from"]
            for run in str(value).split(",")
            if run
        }

    def _rowed_entries(self, root_key: str) -> set[tuple[str, str]]:
        """``(run_id, entry key)`` pairs this root's index names.

        An unreadable or absent index yields the empty set, which classifies
        every directory as ``unrowed`` -- and unrowed is refused, so the failure
        direction of not being able to read the index is "delete nothing".
        """
        from .pipeline.dataset_indexes import reconcilable_index

        factory = reconcilable_index(root_key)
        index_path = self.get_root(root_key) / "index.csv"
        if factory is None or not index_present(index_path):
            return set()
        try:
            frame = pd.read_csv(index_path)
        except (OSError, pd.errors.ParserError):
            return set()
        if "run_id" not in frame.columns:
            return set()
        rowed: set[tuple[str, str]] = set()
        for _, row in frame.iterrows():
            run_id = str(row["run_id"])
            stored = str(row.get("abs_path", ""))
            rowed.add((run_id, Path(stored).name))
        return rowed

    def _perform_sweep(
        self,
        report: "SweepReport",
        is_deletable: Callable[["SweepClass"], bool],
    ) -> "SweepReport":
        """Drop the rows, then remove the directories, for the authorized set.

        Rows before files, the rule ``IndexCSV.drop_entries`` documents and
        ``delete_set`` already follows: a crash between the two leaves rows
        naming files that are gone, which :meth:`reindex` repairs, rather than
        files nothing names, which nothing finds.
        """
        import shutil
        from dataclasses import replace

        from .pipeline.dataset_indexes import reconcilable_index

        candidates = [e for e in report.entries if is_deletable(e.verdict)]
        by_root: dict[str, list[tuple[str, str]]] = {}
        for entry in candidates:
            by_root.setdefault(entry.root_key, []).append((entry.run_id, entry.entry))

        rows_dropped = 0
        for root_key, pairs in sorted(by_root.items()):
            factory = reconcilable_index(root_key)
            index_path = self.get_root(root_key) / "index.csv"
            if factory is None or not index_present(index_path):
                continue
            index = factory(index_path)
            for run_id, entry in pairs:
                # A working directory is named by the composite entry *key*,
                # ``make_entry_key(group, sequence)``, while ``drop_entries``
                # matches a ``(group, sequence)`` pair. Passing the key as a bare
                # sequence matched nothing whenever the group was non-empty, so
                # the sweep removed the directory and left its row behind --
                # exactly the state this method's "rows before files" ordering
                # exists to avoid. It agreed only for an empty group, where the
                # key *is* the sequence, which is every dataset the control plane
                # creates and so every dataset the tests covered.
                dropped = index.drop_entries(
                    scope=Scope(entries=[parse_entry_key(entry)]), run_id=run_id
                )
                rows_dropped += len(dropped)

        removed: list[Path] = []
        reclaimed = 0
        for entry in candidates:
            try:
                shutil.rmtree(entry.path)
            except OSError as exc:
                print(f"[sweep] could not remove {entry.path}: {exc}", file=sys.stderr)
                continue
            removed.append(entry.path)
            reclaimed += entry.bytes_on_disk

        return replace(
            report,
            removed=removed,
            rows_dropped=rows_dropped,
            bytes_reclaimed=reclaimed,
        )

    def sequence_uniformity(
        self,
        group: str,
        sequence: str,
        *,
        order_by_name: Mapping[str, int] | None = None,
        index_filename: str = "index.csv",
    ) -> dict[str, UniformityVerdict]:
        """Which of a sequence's cameras a reader would refuse, under a proposed order.

        The precheck of a reorder. *order_by_name* is the arrangement to test, mapping
        a clip's basename to its position exactly as :class:`MediaIndexScope`
        carries it; ``None`` tests the order the index already holds. Run it
        against the arrangement a caller is *about* to commit, because a reorder
        can move a marginal sequence between readable and unreadable with no
        artifact deleted and nothing else to notice.

        Returns one entry per camera **that has something to report** -- a
        mismatch a reader would raise on, or clips whose stored facts could not
        be rebuilt. An empty mapping means every camera agrees and every clip
        contributed a measurement, which are two different facts a caller should
        not have to separate itself (see :class:`UniformityVerdict`).

        A read, never a probe: the facts come out of the media index. Reported
        against the originals, which is what a rearrangement moves; a sequence a
        reader would open through analysis transcodes has those derived per
        video, so their uniformity follows the recipe rather than the order.
        """
        rows = [
            row
            for row in self.read_media_index(index_filename)
            if str(row.get("group", "")) == group
            and str(row.get("sequence", "")) == sequence
        ]
        by_camera: dict[str, list[Mapping[str, object]]] = {}
        for row in rows:
            by_camera.setdefault(str(row.get("camera", "") or ""), []).append(row)

        reported: dict[str, UniformityVerdict] = {}
        for camera, camera_rows in sorted(by_camera.items()):
            verdict = camera_uniformity(camera_rows, order_by_name=order_by_name)
            if verdict.mismatch is not None or not verdict.established:
                reported[camera] = verdict
        return reported

    def reprobe_media(
        self, *, apply: bool, skip_unreadable: bool = False
    ) -> ReprobeReport:
        """Re-probe the media this dataset's index already lists, in place.

        The counterpart to :meth:`index_media` for a media index that already
        exists and is authoritative: every file it lists is measured again and
        the fresh measurement written back into that row, minting the per-file
        identity columns and migrating an index written before a column existed
        to the current schema. The index owns group, sequence, order and paths;
        none of them is re-derived, and no row is added or removed.

        Dry-run unless *apply*; *skip_unreadable* leaves a row whose media is
        missing or unprobeable verbatim instead of aborting. An applied run holds
        the dataset lock shared from before the probe until the projection is
        rebuilt, so ``reconcile(apply=True)`` excludes it. A dry run takes no
        lock. The probe runs outside every index lock: each index is read again
        under its own lock, and the patches are applied to those rows, so a row
        that a scan, a transcode or a prune writes meanwhile is kept.

        Resolves the roots and hands plain paths to
        :func:`~mosaic.core.media.reprobe.reprobe_media`, which knows nothing
        about datasets, so root resolution has exactly one home.

        **Re-projects ``media_raw/sequences.csv`` after an applied run**, because
        ``video_uuid`` is a term of the media composition and this is the one
        command that rewrites it. Left out, the single pass whose purpose is
        correcting identity would leave every composition it invalidated on disk
        still claiming to be current, and ``run_feature`` compares exactly those
        values. The staleness would be invisible.

        Sequential, never nested: the index is written and released inside
        :func:`~mosaic.core.media.reprobe.reprobe_media`, and the projection
        follows. Writing the projection first would record a composition for an
        index state that had not committed.

        This does not make the audit path agree with the scan and write paths on
        caching, and must not be read as a step toward that. ``drift``'s module
        docstring keeps them apart deliberately -- *scan and write reuse the
        committed measurement of an unchanged file, audit re-probes
        unconditionally* -- and the audit's no-cache rule is the only thing that
        catches a replacement preserving size and mtime. What is added here is the projection refresh the audit owed, not a
        shared cache.

        Raises:
            DatasetLockHeld: *apply* and a pass holds the dataset lock exclusive.
        """
        index_filename = "index.csv"
        try:
            media_raw_root = self.get_root(self.resolve_media_root())
        except KeyError as error:
            message = f"the dataset manifest has no usable media root: {error}"
            raise ReprobeAbort(message) from error
        index_path = media_raw_root / index_filename
        # Derivatives get their own index only when the `media` root is a
        # distinct place from the originals root; a legacy media-only dataset
        # has one index and no derivative pass.
        # Compared resolved: get_root returns an absolute path but does not
        # normalize it, so a symlinked or ".."-containing root spelling would
        # make one file look like two indexes and be backed up and rewritten
        # twice in a single run.
        derivative_index_path: Path | None = None
        if self.has_root("media"):
            candidate = self.get_root("media") / index_filename
            if candidate.resolve() != index_path.resolve():
                derivative_index_path = candidate
        with _shared_lock_when(apply, self.base_dir, purpose="reprobe-media"):
            report = _reprobe_media(
                index_path,
                derivative_index_path=derivative_index_path,
                media_raw_root=media_raw_root,
                base_directory=_dataset_base_dir(self),
                apply=apply,
                skip_unreadable=skip_unreadable,
            )
            if report.applied:
                _ = self.rebuild_sequence_index("media_raw")
        return report

    def _transcode_prune_decline(self) -> "TranscodeDeclineReason | None":
        """Why the transcode kind directory cannot be pruned, or ``None`` when it can."""
        from mosaic.core.pipeline.transcode import TRANSCODE_KIND_DIRECTORY

        if not self.has_root("media"):
            return "no-media-root"
        # `resolve_media_root` answers "media_raw" the moment that root is set,
        # so both of the next two are needed: the first rejects a dataset that
        # never had one, the second a manifest that points both names at one
        # place. Compared resolved, as reprobe does -- an unnormalized ".." or a
        # symlink would make one file look like two indexes, and this function
        # writes two whole-file projections, originals then derivatives. Against
        # one path the second erases the first, entire, with no error. (It is no
        # longer a lock problem: `index_lock` holds a sidecar, so the two writes
        # under one re-entrant lock would be safe. It is that neither projection
        # describes the other's rows.)
        if self.resolve_media_root() != "media_raw":
            return "single-root"
        media_root = self.get_root("media")
        media_raw_root = self.get_root("media_raw")
        if media_root.resolve() == media_raw_root.resolve():
            return "one-index"
        transcode_root = (media_root / TRANSCODE_KIND_DIRECTORY).resolve()
        # Roots are free-form strings and `frames` defaults to `media/frames`, so
        # a manifest may legally nest one inside another. Nested under the kind
        # directory, originals or extracted frames would be walked as derivative
        # candidates.
        nested = [media_raw_root.resolve()]
        if self.has_root("frames"):
            nested.append(self.get_root("frames").resolve())
        if any(
            root == transcode_root or transcode_root in root.parents for root in nested
        ):
            return "nested-root"
        return None

    def prune_media(
        self,
        *,
        apply: bool,
        min_age_hours: float = 24.0,
        relink: bool = False,
        include_stray: bool = False,
    ) -> PruneReport:
        """Delete the transcode derivatives and store exports no forward link reaches.

        A retuned recipe writes a new derivative and overwrites the link cell,
        leaving the previous file and its row behind with nothing addressing
        them; this is what removes them. Deleting one costs a re-encode that was
        going to happen anyway -- the op's reuse gate needs the link as well as
        the file -- so *relink* is where the value is: it writes the cell for an
        unreferenced file a current recipe would reproduce, turning the next
        run's encode into a skip, and clears a cell whose file is gone. A store
        export under the default export recipe is current like a transcode. One
        under any other recipe is superseded when unlinked, and listed under a
        superseded recipe when linked.

        Dry-run unless *apply*. *min_age_hours* holds back anything modified
        inside the window, so a prune cannot race a running encode. An applied
        run holds the dataset lock shared from before it reads the indexes until
        its last file is deleted, so ``reconcile(apply=True)`` excludes it. A dry
        run takes no lock.

        Four gates decline before anything is read, each returning a report with
        ``considered=False`` rather than raising -- "would prune 0" on a dataset
        that can never hold a derivative reads as an invitation to pass
        ``--apply``, which is the wrong thing to tell someone.

        Root resolution lives here and the decisions live in
        :mod:`~mosaic.core.media.prune`, which knows nothing about datasets.

        Raises:
            DatasetLockHeld: *apply* and a pass holds the dataset lock exclusive.
        """
        from mosaic_media import CHROME_149
        from mosaic_media.transcode import ANALYSIS_ENCODING, PLAYBACK_ENCODING

        from mosaic.core.media.prune import TARGETS
        from mosaic.core.pipeline.store_export import (
            EXPORT_TARGET,
            StoreExportParams,
            export_recipe_hash,
        )
        from mosaic.core.pipeline.transcode import (
            TRANSCODE_KIND_DIRECTORY,
            TranscodeParams,
            transcode_recipe_hash,
        )
        from mosaic.media_probe_config import media_thresholds

        declined = self._transcode_prune_decline()
        if declined is not None:
            return declined_report(declined)
        media_root = self.get_root("media")
        media_raw_root = self.get_root("media_raw")
        transcode_root = (media_root / TRANSCODE_KIND_DIRECTORY).resolve()

        live_recipes = {
            target: transcode_recipe_hash(
                # These params state the recipe and nothing about coverage.
                # A run's entries are its scope, and `allow_hardware` is
                # HASH_EXCLUDE. What this builds is therefore the recipe every
                # current run of this target names its output after.
                TranscodeParams(target=target),
                ANALYSIS_ENCODING if target == "analysis" else PLAYBACK_ENCODING,
                CHROME_149,
                media_thresholds(),
            )
            for target in TARGETS
        }
        with _shared_lock_when(apply, self.base_dir, purpose="prune-media"):
            return _prune_media(
                media_raw_root / "index.csv",
                derivative_index_path=media_root / "index.csv",
                media_root=media_root,
                transcode_root=transcode_root,
                base_directory=_dataset_base_dir(self),
                live_recipes=live_recipes,
                # One hash is enough: the export recipe takes no per-store input.
                # An export made at a non-default `av1_crf` is therefore not
                # current.
                export_recipes={EXPORT_TARGET: export_recipe_hash(StoreExportParams())},
                apply=apply,
                min_age_hours=min_age_hours,
                relink=relink,
                include_stray=include_stray,
            )

    def prune_exports(
        self, *, apply: bool, min_age_hours: float = 24.0
    ) -> "PruneExportsReport":
        """Delete the current store exports, with their links and rows.

        :meth:`prune_media` keeps a current export. This reclaims its space, as
        for a finished project, and ``export-store`` makes it again when asked.
        An export that holds a playback link, one whose store is not indexed or
        not on disk, a linked one with no row and a linked one under another
        export recipe are listed and kept. See
        :mod:`~mosaic.core.media.prune_exports`.

        Dry-run unless *apply*. *min_age_hours* holds back anything modified
        inside the window. An applied run holds the dataset lock shared, as
        :meth:`prune_media` does. It declines where :meth:`prune_media` does.

        Raises:
            DatasetLockHeld: *apply* and a pass holds the dataset lock exclusive.
        """
        from mosaic.core.media.prune_exports import (
            declined_exports_report,
            prune_exports,
        )
        from mosaic.core.pipeline.store_export import (
            EXPORT_TARGET,
            StoreExportParams,
            export_recipe_hash,
        )
        from mosaic.core.pipeline.transcode import TRANSCODE_KIND_DIRECTORY

        declined = self._transcode_prune_decline()
        if declined is not None:
            return declined_exports_report(declined)
        media_root = self.get_root("media")
        base = _dataset_base_dir(self)
        with _shared_lock_when(apply, self.base_dir, purpose="prune-exports"):
            return prune_exports(
                self.get_root("media_raw") / "index.csv",
                derivative_index_path=media_root / "index.csv",
                media_root=media_root,
                transcode_root=(media_root / TRANSCODE_KIND_DIRECTORY).resolve(),
                base_directory=base,
                export_recipes={EXPORT_TARGET: export_recipe_hash(StoreExportParams())},
                source_path=lambda cell: self.resolve_path(cell, anchor=base),
                apply=apply,
                min_age_hours=min_age_hours,
            )

    def prune_joined_exports(
        self,
        *,
        apply: bool,
        min_age_hours: float = 24.0,
        include_stray: bool = False,
        now: "datetime.datetime | None" = None,
    ) -> "JoinedPruneReport":
        """Delete the joined exports an earlier version of ``export-joined`` made.

        A tracker reads a join only under a recipe the op writes today, so when
        the op's version moves, every join on disk is read by nothing and
        re-joining writes the current one beside it. This removes the old ones.
        A join of a clip set no entry resolves to, and a second current join of
        one clip set, are listed and kept. See
        :mod:`~mosaic.core.media.prune_joined`.

        Dry-run unless *apply*. *min_age_hours* holds back anything modified
        inside the window. *include_stray* also deletes the op's leftover working
        files once they are past it.

        Declines, with ``considered=False``, on a dataset with no media root and
        on one where another root resolves inside the joined kind directory.
        Unlike :meth:`prune_media` it runs on a single-root dataset, where
        ``media`` holds the originals and joins can still be written.
        """
        from .media.prune_joined import declined_joined_report, prune_joined
        from .pipeline.joined_export import (
            JOINED_KIND_DIRECTORY,
            current_joined_recipes,
        )

        if not self.has_root("media"):
            return declined_joined_report("no-media-root")
        joined_root = (self.get_root("media") / JOINED_KIND_DIRECTORY).resolve()
        # Roots are free-form strings, so a manifest may legally nest one inside
        # another. Nested under the kind directory, its files would be walked as
        # candidates for deletion.
        others = [self.get_root(key).resolve() for key in self.roots if key != "media"]
        if any(root == joined_root or joined_root in root.parents for root in others):
            return declined_joined_report("nested-root")

        clip_sets, unresolved = self._joined_clip_sets()
        return prune_joined(
            joined_root,
            clip_sets=clip_sets,
            current_recipes=current_joined_recipes(),
            apply=apply,
            min_age_hours=min_age_hours,
            include_stray=include_stray,
            unresolved=unresolved,
            now=now,
        )

    def _joined_clip_sets(self) -> tuple[dict[str, str], list[str]]:
        """Every clip set a join could hold today, mapped to its entry's label.

        Each single-camera entry's clips are routed as ``export-joined`` routes
        them through :meth:`resolve_media`. The digests then match the names that
        the op writes. One :meth:`resolve_media_scope` read routes them all, and
        places a divided recording's sequences once. A multi-camera entry is
        skipped, since the op cannot join one. An entry that fails to resolve
        is returned in the second list with its error. Its joins then read as
        unsourced and are kept. A failure here can only prevent a deletion.
        """
        from .pipeline.joined_export import joined_source_uid

        try:
            df = self._load_media_index()
        except FileNotFoundError:
            return {}, []
        single_camera = sorted(
            (str(group), str(sequence))
            for (group, sequence), rows in df.groupby(["group", "sequence"])
            if len({camera for camera in rows["camera"] if camera}) <= 1
        )
        failed: dict[Entry, MediaProbeError] = {}
        try:
            scope = self.resolve_media_scope(single_camera, errors=failed)
        except FileNotFoundError:
            return {}, []
        clip_sets: dict[str, str] = {}
        for media in scope:
            if len(media.resolved.facts) < 2:
                continue
            source_uid = joined_source_uid(list(media.resolved.facts))
            if source_uid:
                clip_sets[source_uid] = f"{media.group}/{media.sequence}"
        unresolved = [
            f"{group}/{sequence}: {failed[group, sequence]}"
            for group, sequence in sorted(failed)
        ]
        return clip_sets, unresolved

    def _keep_assigned_identity(
        self,
        fresh: list[dict[str, object]],
        committed: Sequence[Mapping[str, object]],
    ) -> list[MediaNote]:
        """Restore assigned identity onto freshly scanned rows. In place.

        A scan derives ``(group, sequence)`` from a filename stem, a directory
        name or a track keymap -- all guesses, and all recorded as such in
        ``assignment_source``. ``"assigned"`` means a caller said so through a
        :class:`MediaIndexScope`, which is the one cycle-free source of identity
        in the index.

        **A guess must not overwrite a fact.** Without this, declaring
        ``media_raw`` as a scan source would silently repartition every project
        the control plane manages and move every media composition digest with
        it. The measured cells -- size, mtime, probe, facts -- are still taken
        from this scan, because those genuinely are what the scan just observed.

        A row that an ``entry_pattern`` named keeps its identity too, when its source
        has no pattern any more or the scan declares none.

        Rows are matched by key: the resolved path and a division's chunks.

        Returns:
            A note of each row that a pattern named and that the scan would name
            otherwise.
        """
        assigned: dict[MediaRowKey, Mapping[str, object]] = {}
        for row in committed:
            if read_link_cell(row, "assignment_source") not in (
                "assigned",
                PATTERN_ASSIGNMENT_SOURCE,
            ):
                continue
            key = self._stored_row_key(row)
            if key is not None:
                assigned[key] = row
        notes: list[MediaNote] = []
        if not assigned:
            return notes
        for row in fresh:
            key = self._stored_row_key(row)
            prior = None if key is None else assigned.get(key)
            if prior is None:
                continue
            target, wanted = media_row_entry(row), read_link_cell(row, "camera")
            for column in MEDIA_IDENTITY_COLUMNS:
                if column in prior:
                    row[column] = prior[column]
            entry, camera = media_row_entry(row), str(row["camera"] or "")
            if read_link_cell(
                prior, "assignment_source"
            ) == PATTERN_ASSIGNMENT_SOURCE and (entry, camera) != (target, wanted):
                stored = read_link_cell(row, "abs_path")
                notes.append(
                    MediaNote(
                        "identity_kept",
                        stored,
                        stored,
                        entry,
                        camera=camera,
                        target=target,
                        wanted=wanted,
                        video="names",
                    )
                )
        return notes

    def _keep_assigned_divisions(
        self,
        fresh: Sequence[dict[str, object]],
        committed: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        """Keep the division rows a caller assigned to a store a scan indexes whole.

        A division scope's rows are an assigned identity, as the cells
        :meth:`_keep_assigned_identity` restores are. A scan whose source does
        not divide finds the store and proposes its undivided row, and the
        store's committed division rows are kept in its place.
        """
        assigned: dict[Path, list[dict[str, object]]] = {}
        for row in committed:
            key = self._stored_row_key(row)
            if (
                key is None
                or key.window is None
                or read_link_cell(row, "assignment_source") != "assigned"
            ):
                continue
            assigned.setdefault(Path(key.abs_path), []).append(dict(row))
        if not assigned:
            return list(fresh)
        kept: list[dict[str, object]] = []
        for row in fresh:
            key = self._stored_row_key(row)
            divisions = (
                None
                if key is None or key.window is not None
                else assigned.pop(Path(key.abs_path), None)
            )
            kept.extend([row] if divisions is None else divisions)
        return kept

    def set_media_calibration(
        self,
        cm_per_pixel: float | None,
        *,
        recording: str | None = None,
        camera: str | None = None,
        group: str | None = None,
        sequence: str | None = None,
        index_filename: str = "index.csv",
    ) -> int:
        """Record how many centimetres one pixel spans, per media row.

        The scale a physical unit is computed from. It lives here, on the video,
        because that is what it is a property of: the camera and the rig it was
        mounted on. A dataset that mixes rigs, zoom levels or cameras carries a
        different value per row and nothing has to be told twice; a tracks table
        derived from the video inherits the answer rather than restating it, and
        a reconversion does not lose it.

        Not applied to any table. Positions in ``tracks/`` are pixels, and
        converting them is a feature's job. This records the input that feature
        reads. A feature that leaves its own scale unset reads this one, and its
        rows record it: changing or clearing it makes the next run recompute that
        entry under the same run identifier, and the inventory reports the run
        drifted.

        Args:
            cm_per_pixel: Centimetres per pixel, or ``None`` to clear the value
                back to uncalibrated. Must be positive when given.
            recording: Restrict to the member rows of this recording, named as
                the dataset summary names it: a continuous group, or an
                undivided entry's token (``group:sequence``, or the sequence in
                the empty group). ``None`` means every recording.
            camera: Restrict to this camera. ``None`` means every camera.
            group: Restrict to this group. ``None`` means every group.
            sequence: Restrict to this sequence. ``None`` means every sequence.
            index_filename: Output filename within the media root.

        Returns:
            How many rows were updated.

        Raises:
            ValueError: If *cm_per_pixel* is not positive, or *recording* is
                given with *group* or *sequence*.
        """
        if cm_per_pixel is not None and not cm_per_pixel > 0.0:
            raise ValueError(
                f"cm_per_pixel={cm_per_pixel} is not a usable scale. Pass None to "
                "clear it back to uncalibrated."
            )
        if recording is not None and (group is not None or sequence is not None):
            message = (
                f"recording={recording!r} names the rows to calibrate, and so do "
                "group= and sequence=. Pass the recording alone."
            )
            raise ValueError(message)
        cell = "" if cm_per_pixel is None else repr(float(cm_per_pixel))

        out_csv = self.get_root(self.resolve_media_root()) / index_filename

        def calibrate(base: pd.DataFrame) -> IndexBuild[int]:
            updated = 0
            rows = [dict(row) for row in index_records(base)]
            for row in rows:
                row_group = read_link_cell(row, "group")
                row_sequence = read_link_cell(row, "sequence")
                if group is not None and row_group != group:
                    continue
                if sequence is not None and row_sequence != sequence:
                    continue
                if camera is not None and read_link_cell(row, "camera") != camera:
                    continue
                if recording is not None and recording != recording_name(
                    self.recording_of(row_group, row_sequence)
                ):
                    continue
                row["cm_per_pixel"] = cell
                updated += 1
            return IndexBuild(media_index_frame(frame_from_rows(rows)), updated)

        return write_index_file(out_csv, calibrate, dataset_dir=self.base_dir)

    def media_calibration(
        self,
        group: str,
        sequence: str,
        camera: str | None = None,
        *,
        rows: Sequence[Mapping[str, str]] | None = None,
    ) -> float | None:
        """The ``cm_per_pixel`` recorded for *(group, sequence)*, or ``None``.

        ``None`` means uncalibrated -- no row says -- which a caller needing a
        physical unit must treat as a refusal rather than as ``1.0``.

        Args:
            group: The sequence's group.
            sequence: The sequence.
            camera: The camera whose rows to read. ``None`` reads every camera,
                which must then record one scale.
            rows: The media index records, as :meth:`read_media_index` returns
                them. ``None`` reads the index. A caller that asks for many
                sequences passes them once.

        Raises:
            ValueError: If one camera's rows record two scales. One camera of one
                sequence has one scale.
            CameraScalesDisagree: If *camera* is ``None`` and the sequence's
                cameras record different scales. A ``ValueError``.
        """
        by_camera: dict[str, set[str]] = {}
        for row in self.read_media_index() if rows is None else rows:
            row_camera = read_link_cell(row, "camera")
            if (
                read_link_cell(row, "group") != group
                or read_link_cell(row, "sequence") != sequence
                or (camera is not None and row_camera != camera)
            ):
                continue
            values = by_camera.setdefault(row_camera, set())
            if text := read_link_cell(row, "cm_per_pixel"):
                values.add(text)
        for found, values in sorted(by_camera.items()):
            if len(values) > 1:
                shown = f"camera {found!r} of sequence" if found else "Sequence"
                message = (
                    f"{shown} ({group!r}, {sequence!r}) records {len(values)} "
                    f"different cm_per_pixel values ({sorted(values)}). One "
                    "camera of one sequence has one scale."
                )
                raise ValueError(message)
        scales = {next(iter(values), "") for values in by_camera.values()}
        if len(scales) > 1:
            message = (
                f"the cameras {sorted(by_camera)} of sequence ({group!r}, "
                f"{sequence!r}) record different cm_per_pixel values. Pass "
                "camera= to read one of them."
            )
            raise CameraScalesDisagree(message, by_camera)
        scale = next(iter(scales), "")
        return float(scale) if scale else None

    def _keep_calibration(
        self,
        fresh: list[dict[str, object]],
        committed: Sequence[Mapping[str, object]],
    ) -> int:
        """Carry a recorded ``cm_per_pixel`` onto the rows a write builds. In place.

        Separate from :meth:`_keep_assigned_identity`, and keyed on the value
        being present rather than on ``assignment_source``. The two answer
        different questions: that one protects a *fact* about which sequence a
        file belongs to from being overwritten by a *guess*, and only an
        assigned identity is a fact. A calibration has no guessed counterpart --
        no probe measures it, so no write ever proposes one -- and it is equally
        real whether the row's identity came from a caller or from a filename.

        A fresh row takes the calibration of the committed row with its key: its
        resolved path and its division's chunks. A fresh row without such a row
        takes the calibration of its file when every committed row of the file
        records one value, so a store divided after it was calibrated keeps its
        scale on each division, and a division row's scale reaches its store's
        undivided row. Failing that, a fresh row of a continuous group takes the
        calibration of its camera when every committed row of that recording and
        camera records one value. A recording that grows by a store or a
        sequence then keeps each camera's scale.

        Failing all of these, a fresh row takes the calibration of the committed
        rows of its entry, camera and ``video_uuid``, when those that record one
        agree. A copy of a file, and a file at a new path, then take the scale of
        that content.

        Returns:
            How many rows kept a calibration.
        """
        by_key: dict[MediaRowKey, str] = {}
        by_file: dict[str, set[str]] = {}
        by_camera: dict[tuple[str, str], set[str]] = {}
        by_content: dict[tuple[tuple[str, str], str, str], set[str]] = {}
        for row in committed:
            key = self._stored_row_key(row)
            if key is None:
                continue
            value = read_link_cell(row, "cm_per_pixel")
            if value:
                by_key[key] = value
                if (content := content_key(row)) is not None:
                    by_content.setdefault(content, set()).add(value)
            by_file.setdefault(key.abs_path, set()).add(value)
            recording_camera = self._continuous_camera(row)
            if recording_camera is not None:
                by_camera.setdefault(recording_camera, set()).add(value)
        if not by_key:
            return 0
        kept = 0
        for row in fresh:
            key = self._stored_row_key(row)
            if key is None:
                continue
            prior = by_key.get(key) or _one_value(by_file.get(key.abs_path))
            recording_camera = self._continuous_camera(row)
            if not prior and recording_camera is not None:
                prior = _one_value(by_camera.get(recording_camera))
            if not prior and (content := content_key(row)) is not None:
                prior = _one_value(by_content.get(content))
            if not prior:
                continue
            row["cm_per_pixel"] = prior
            kept += 1
        return kept

    def _continuous_camera(self, row: Mapping[str, object]) -> tuple[str, str] | None:
        """Return *row*'s divided recording and camera, ``None`` outside one."""
        group = read_link_cell(row, "group")
        if self.recording_kind(group) != "divided":
            return None
        return (group, read_link_cell(row, "camera"))

    def _stored_paths(self, rows: Iterable[Mapping[str, object]]) -> set[str]:
        """The resolved path of each row of *rows* that has one."""
        keys = (self._stored_row_key(row) for row in rows)
        return {key.abs_path for key in keys if key is not None}

    def _rows_at_new_paths(
        self, rows: Iterable[dict[str, object]], known: Collection[str]
    ) -> list[dict[str, object]]:
        """The rows of *rows* whose resolved path is not among *known*."""
        return [
            row
            for row in rows
            if (key := self._stored_row_key(row)) is not None
            and key.abs_path not in known
        ]

    def _rows_that_can_have_moved(
        self,
        committed: Sequence[Mapping[str, object]],
        scanned: Sequence[dict[str, object]],
        known: Collection[str],
        *,
        claim: ScanClaim,
        unscanned_claim: Callable[[], ScanClaim] | None,
        pruned: bool,
    ) -> tuple[list[Mapping[str, object]], set[int]]:
        """The rows of *committed* whose file a row of *scanned* can be.

        Their ``video_uuid`` is that of a scanned row at a path that is not among
        the *known* ones, their files do not exist, and the write drops them or
        a source that the scan does not search covers them. The write drops a row
        that *claim* covers and whose path no scanned row has, and with *pruned*
        every row that it does not cover. A file is asked for only where the
        content of its row matches, and the sources that the scan does not search
        only for a row whose file is gone.

        Returns:
            The rows, and the ``id`` of each that the scan would have kept, had
            its file not moved.
        """
        new = self._rows_at_new_paths(scanned, known)
        contents = {media_row_uuid(row) for row in new} - {""}
        found = [row for row in committed if media_row_uuid(row) in contents]
        if not found:
            return [], set()
        paths = self._stored_paths(scanned)
        unscanned: ScanClaim | None = None
        moved: list[Mapping[str, object]] = []
        kept_rows: set[int] = set()
        for row in found:
            claimed = self._row_claimed(row, claim)
            if claimed:
                key = self._stored_row_key(row)
                if key is None or key.abs_path in paths:
                    continue
            if not _file_is_gone(self.resolve_path(read_link_cell(row, "abs_path"))):
                continue
            if not claimed:
                if unscanned is None and unscanned_claim is not None:
                    unscanned = unscanned_claim()
                kept = unscanned is not None and self._row_claimed(row, unscanned)
                if kept:
                    kept_rows.add(id(row))
                elif not pruned:
                    continue
            moved.append(row)
        return moved, kept_rows

    def _stored_row_key(self, row: Mapping[str, object]) -> MediaRowKey | None:
        """Return *row*'s key with its stored path fully resolved, ``None`` without one."""
        key = media_row_key(row)
        if not key.abs_path:
            return None
        resolved = self.resolve_path(key.abs_path).resolve()
        return dataclasses.replace(key, abs_path=str(resolved))

    def _split_claimed(
        self,
        rows: Sequence[dict[str, str]],
        claim: ScanClaim | None,
        spared: ScanClaim | None = None,
    ) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
        """Split *rows* into those a drop keeps and those *claim* removes.

        A *claim* of ``None`` removes every row, one with no path included.

        Returns:
            The kept rows as copies, then the removed rows, each in order.
        """
        claimed = [
            claim is None or self._row_claimed(row, claim, spared) for row in rows
        ]
        kept = [dict(row) for row, gone in zip(rows, claimed, strict=True) if not gone]
        removed = [row for row, gone in zip(rows, claimed, strict=True) if gone]
        return kept, removed

    def _row_claimed(
        self,
        row: Mapping[str, object],
        claim: ScanClaim,
        spared: ScanClaim | None = None,
        *,
        column: str = "abs_path",
    ) -> bool:
        """True if *row*'s *column* path falls inside *claim* and outside *spared*.

        Resolve the stored path first (it may be root-relative), then ask the
        claim -- the resolver decoupling that keeps the check correct whether
        the path is stored relative or absolute.

        A row with no path in *column* is claimed by nobody, so it survives every
        scan. That is the conservative answer: a row a scan cannot locate is not
        a row a scan may delete.
        """
        abs_cell = str(row.get(column, "") or "").strip()
        if not abs_cell:
            return False
        resolved = self.resolve_path(abs_cell).resolve()
        if spared is not None and spared.claims(resolved):
            return False
        return claim.claims(resolved)

    def walked_claim(self, rows: Iterable[Mapping[str, object]]) -> ScanClaim:
        """The claim over the files a scan actually walked, by stored path.

        A source's declared claim covers *where it looked*; this covers *what it
        found*, and the two are not always the same set. A symlink inside a
        scanned directory is the case that separates them: the walk finds
        ``<dataset>/media_raw/<entry>/clip.mp4``, but the row records the
        symlink's target, because :meth:`_relative_to_root` resolves before
        testing containment and a target outside the dataset is stored absolute.
        The directory claim then does not cover the row the walk just produced.

        Left at that, a scan **disowns rows it created**: they are preserved as
        somebody else's, and the same files are appended again on the next pass.
        The index grows by a full copy per scan, silently, and the duplicates
        reach the tracker -- a joined TREx conversion is handed every clip twice,
        which doubles a session's frame count and repeats its footage mid-timeline
        with nothing raising.

        Unioning this in fixes that without touching the preserve rule that
        motivates it. A row an ordinary scan walked was already claimed by the
        directory, so nothing moves for it; a row **no** scan walked -- one an
        assignment scope wrote, or one referencing another dataset's video --
        appears in no walk and is still preserved. Deletion is the one case this
        cannot answer: a file removed from a symlinked source is neither walked
        nor under the directory claim, so its row survives until
        ``prune_unsourced``, and a removal of the source keeps it as well
        (:meth:`drop_claimed_rows`).

        A path that cannot be resolved is skipped rather than raised on.
        ``Path.resolve()`` is non-strict about a *missing* target and about an
        untraversable parent, and returns a symlink loop unchanged, but it
        rejects an embedded NUL with ``ValueError``. So building this claim
        could abort a whole scan over one bad cell. Skipping is not a shrug: a
        path this process cannot resolve is one no claim can cover, which is
        exactly the conservative answer :meth:`_row_claimed` already gives an
        empty cell. The row then falls through to being preserved, which is the safe
        direction -- the failure mode this whole method exists to remove is a
        duplicate, and the one it must never introduce is a deletion.

        Resolved here rather than left to :meth:`ScanClaim.over_files`, which
        resolves what it is given: the guard has to wrap the call that actually
        raises. It also makes this symmetric with :meth:`_row_claimed`, whose
        ``resolve_path(cell).resolve()`` is what these paths are compared against.
        """
        claimed: list[Path] = []
        for row in rows:
            cell = str(row.get("abs_path", "") or "").strip()
            if not cell:
                continue
            try:
                claimed.append(self.resolve_path(cell).resolve())
            except (OSError, RuntimeError, ValueError):
                continue
        return ScanClaim.over_files(claimed)

    @staticmethod
    def _unchanged_row_facts(
        row: Mapping[str, object], resolved: Path
    ) -> MediaFacts | None:
        """The measurement *row* holds, when its file *resolved* kept its size and mtime.

        ``None`` for a row with no stored measurement, a file that cannot be read
        and a file that changed. A file replaced with the same size and mtime
        passes; ``reprobe-media`` is the check that finds it.
        """
        facts = row_facts_or_none(row)
        if facts is None:
            return None
        try:
            stat_result = resolved.stat()
        except OSError:
            return None
        if str(row.get("size_bytes", "")) != str(stat_result.st_size):
            return None
        if read_link_cell(row, "mtime_iso") != mtime_iso(stat_result.st_mtime):
            return None
        return facts

    def _cached_media_facts(
        self, committed: Iterable[Mapping[str, object]], claim: ScanClaim
    ) -> dict[MediaRowKey, MediaFacts]:
        """The measurements of the committed rows under *claim* whose files are unchanged.

        Keyed on the resolved path, as :meth:`write_media_index` keys them, so a
        scan probes only a file that is new or whose size or mtime moved.
        """
        cached: dict[MediaRowKey, MediaFacts] = {}
        for row in committed:
            if not self._row_claimed(row, claim):
                continue
            resolved = self.resolve_path(read_link_cell(row, "abs_path")).resolve()
            facts = self._unchanged_row_facts(row, resolved)
            if facts is not None:
                key = dataclasses.replace(media_row_key(row), abs_path=str(resolved))
                cached[key] = facts
        return cached

    def _resolve_declared_path(self, path: str) -> Path:
        """A declared path as an absolute one, creating nothing and requiring nothing to exist."""
        declared = user_path(path)
        if declared.is_absolute():
            return self.resolve_path(declared)
        return self.base_dir / declared

    def resolve_source_path(self, source: ScanSource) -> Path:
        """Where a declared source's *path* actually is.

        Relative resolves against the dataset. Absolute is taken as written, or
        through the path map when it does not exist and a prefix of the map
        matches it. Nothing is created and nothing is required to exist: a
        source names storage that may be on an unmounted share, and finding out
        is a scan's job, not a load's.

        Note the deliberate asymmetry with :meth:`get_root`. A root is validated
        to lie inside the dataset, because that root holds an ``index.csv`` that
        has to travel with it. A source is expected to lie outside, because that
        is the whole reason it exists.
        """
        return self._resolve_declared_path(source.path)

    def resolve_link_path(self, link: DatasetLink) -> Path:
        """Where a link's dataset is, as an absolute path.

        Relative resolves against this dataset. Absolute is taken as written, or
        through the path map when it does not exist and a prefix of the map
        matches it, so a link written under another machine's prefix opens here.
        Nothing is opened and nothing is required to exist, so the path may name
        a dataset that is offline.
        """
        return self._resolve_declared_path(link.path)

    def source_claim(self, source: ScanSource) -> ScanClaim:
        """What *source* is responsible for, whether or not its path is there.

        A file source claims its listed files. A tracks source, and a labels
        source without ``series``, claim the paths below their directory that
        their patterns, ``recursive`` and ``exclude_patterns`` accept
        (:func:`~mosaic.core.pipeline.tracks_raw_index.source_file_filter`),
        and the resolved path of each file a walk of the source finds. The walk
        is what claims a symlink whose target has another name or lies outside
        the directory, since the filter judges the target by its own name and
        place. Two such sources over one folder then claim their own files. A
        media source claims its whole subtree and the resolved path of each file
        its walk finds, by the extensions, recursion and exclusions its scan
        applies, so a link to a video outside the subtree stays the source's.
        Building that claim walks the tree. A series source claims its whole
        subtree.

        This is what a removal of the source drops. A scan of it replaces more
        (:meth:`_rescan_claim`).
        """
        base = self.resolve_source_path(source)
        if source.mode == "files":
            return ScanClaim.over_files(base / entry for entry in source.files)
        if isinstance(source, MediaScanSource):
            return _claim_below(base) | self._media_walked_claim(source, base)
        if not isinstance(source, RawScanSource) or _series_of(source) is not None:
            return _claim_below(base)
        file_filter = source_file_filter(
            base,
            source.patterns,
            recursive=source.recursive,
            exclude_patterns=source.exclude_patterns,
        )
        return ScanClaim.over_filtered(base, file_filter) | ScanClaim(
            files=walked_files(
                base,
                source.patterns,
                recursive=source.recursive,
                exclude_patterns=source.exclude_patterns,
            )
        )

    def _media_walked_claim(self, source: MediaScanSource, base: Path) -> ScanClaim:
        """The files and stores a walk of *base* finds for *source*, by resolved path.

        The walk of a media scan without its probing (:func:`_walk_media`), so a
        link whose target lies outside *base*, or whose target a probe rejects,
        is claimed. An imgstore claims everything under it.
        """
        walk = _walk_media(self, [base], _media_extensions(source), source.recursive)
        return ScanClaim.over_files(
            path.resolve() for path, _stat in walk.candidates
        ) | ScanClaim.over_directories(walk.imgstore_dirs)

    def raw_index_sources(self, kind: RawKind) -> list[RawScanSource]:
        """The declared *kind* sources that feed its raw index, in declared order.

        A labels source with a ``series`` feeds a series index of its own and is
        left out.
        """
        return [
            source
            for source in self.scan_sources(kind)
            if isinstance(source, RawScanSource)
            and not (isinstance(source, LabelsScanSource) and source.series is not None)
        ]

    def index_sources(self, kind: SourceKind) -> list[AnyScanSource]:
        """The declared *kind* sources that feed its per-sequence index, in declared order.

        The media sources for ``media``; for ``tracks`` and ``labels`` the
        :meth:`raw_index_sources`, which leave out a label series source.
        """
        if kind == "media":
            return list(self.scan_sources("media"))
        return list(self.raw_index_sources(kind))

    def prune_unfed_index(self, kind: SourceKind) -> PrunedIndex:
        """Drop every row of *kind*'s per-sequence index, which no source feeds.

        The scan that drops the rows no source claims cannot run when its kind
        has no source left to scan, and every row is then claimed by none. A
        label series index is kept: it is a separate index, and every scan keeps
        its rows. Like :meth:`drop_claimed_rows`, this writes the index and its
        compositions and touches no file.

        Returns:
            The index path and how many rows were dropped.

        Raises:
            ValueError: If a declared source still feeds the index. Scan it with
                ``prune_unsourced`` instead.
        """
        feeding = self.index_sources(kind)
        if feeding:
            names = ", ".join(repr(source.id) for source in feeding)
            msg = (
                f"{kind} source(s) {names} still feed the {kind} index, so a scan "
                "with prune_unsourced drops the rows no source claims"
            )
            raise ValueError(msg)
        dropped = self._drop_rows(kind, None, series=None, spared=None)
        root = (
            self.resolve_media_root() if kind == "media" else _RAW_ROOT_FOR_KIND[kind]
        )
        return PrunedIndex(path=self.get_root(root) / "index.csv", dropped=dropped)

    def sources_claiming(self, kind: RawKind) -> Callable[[Path], list[str]]:
        """A lookup from a path to the ids of the *kind* sources whose claim covers it.

        The sources are those of :meth:`raw_index_sources`, in declared order, and
        each one's :meth:`source_claim` is built on the first lookup that needs it
        and kept, so a caller that never asks builds none. An ``OSError``, as an
        offline share raises, leaves a source unnamed, and the other sources are
        still named. A source whose claim cannot be built then claims nothing for
        every path, which includes a reachable source that holds a link into
        refused storage. A refusal when a claim is asked about one path means
        only that the source does not claim that path, and it is still named for
        its other files. The path is compared as given: resolve it first to
        follow links.
        """
        sources = self.raw_index_sources(kind)
        claims: dict[str, ScanClaim] = {}

        def claiming(path: Path) -> list[str]:
            found: list[str] = []
            for source in sources:
                if source.id not in claims:
                    try:
                        claims[source.id] = self.source_claim(source)
                    except OSError:
                        claims[source.id] = ScanClaim()
                try:
                    if claims[source.id].claims(path):
                        found.append(source.id)
                except OSError:
                    continue
            return found

        return claiming

    def scan_claim(self, source: ScanSource) -> ScanClaim:
        """What a scan of *source* may replace now: nothing while it is absent.

        An absent source (:func:`~mosaic.core.scan_findings.source_absence`) may
        name a share that is not mounted. A scan of it finds no file, and
        replacing what it claims would then delete every row it indexed. A claim
        over nothing leaves those rows. Removing the source's rows is
        :meth:`source_claim`'s, which a person asks for.
        """
        return self._scan_claim(source, self._source_absence(source))

    def _source_absence(self, source: ScanSource) -> SourceAbsence | None:
        """:func:`~mosaic.core.scan_findings.source_absence` of *source* now."""
        return source_absence(self.resolve_source_path(source), source.files)

    def _went_away(
        self, source: ScanSource, log: FindingLog, absences: _Absences
    ) -> bool:
        """Ask a *source* that was present again, and report it when it is absent.

        What the scan said of its listed files is taken back, because nothing of
        the source is written and its rows stay.
        """
        absence = absences.again(source)
        if absence is None:
            return False
        log.findings[:] = [
            one for one in log.findings if one.problem != "listed_file_missing"
        ]
        series = _series_of(source) is not None
        log.add(absence_finding(log.kind, source.id, absence, series=series))
        return True

    def _refuse_prune_of_gone_sources(
        self,
        kind: SourceKind,
        sources: Iterable[ScanSource],
        absences: _Absences,
    ) -> None:
        """Refuse a pruning scan in which a source went away since its start.

        A prune drops what no source claims, and an absent source claims nothing.

        Raises:
            ValueError: Naming each such source, its path and its state.
        """
        gone = [
            f"{kind} source {source.id!r}: {absence.path} {absence.description}"
            for source in sources
            if (absence := absences.found[source.id]) is not None
        ]
        if not gone:
            return
        msg = (
            f"{'; '.join(gone)} now, and was there when the scan began. A share "
            f"may have gone away. Nothing was written of the {kind} scan, which "
            "prunes unsourced rows. Scan again once it is back."
        )
        raise ValueError(msg)

    def _scan_claim(
        self, source: ScanSource, absence: SourceAbsence | None
    ) -> ScanClaim:
        """:meth:`scan_claim` of a source whose path was already asked."""
        if absence is not None:
            return ScanClaim()
        return self.source_claim(source)

    def _report_absence(
        self,
        log: FindingLog,
        source: ScanSource,
        absence: SourceAbsence,
        rows: Callable[[], Iterable[Mapping[str, object]]],
        *,
        pruned: bool,
    ) -> None:
        """Report a source that is absent at the start of a scan to *log*.

        A new source can be an empty folder, so an empty one is reported only
        where one of the index *rows* is claimed by the source
        (:meth:`source_claim`).
        """
        if absence.state == "empty":
            claim = self.source_claim(source)
            if not any(self._row_claimed(row, claim) for row in rows()):
                return
        series = _series_of(source) is not None
        log.add(
            absence_finding(log.kind, source.id, absence, series=series, pruned=pruned)
        )

    def _carry_forward_derivative_links(
        self, rows: list[dict[str, object]], prior: Sequence[Mapping[str, str]]
    ) -> None:
        """Preserve per-target derivative links across a media reindex.

        A reindex builds each row's columns anew -- which would reset the
        transcode-written ``analysis_derivative_path`` /
        ``playback_derivative_path`` links to empty. Those links record a
        transcode decision, not a measurement, so carry them forward: for each
        rebuilt row matching a row in the *prior* rows of the index, copy the two
        link cells over. A link whose derivative file no longer exists is dropped
        rather than carried as a dangling reference.

        A row is matched by ``video_uuid``, on both sides. There is no path
        fallback: the two-leaf key that stood in for one while a corpus was
        unminted is not unique -- ``rec1/cam0/video.mp4`` and
        ``rec2/cam0/video.mp4`` answer to the same key -- so carrying a link
        through it could attach one recording's derivative to another's row,
        routing analysis reads at a different video with no error. Re-probing an
        index is what makes every row carry an identity; a row carrying none
        carries no link either.
        """
        if not prior or not self.has_root("media"):
            return
        link_columns = ["analysis_derivative_path", "playback_derivative_path"]
        media_root = self.get_root("media")
        prior_links_by_uuid: dict[str, dict[str, str]] = {}
        for prior_row in prior:
            uuid = media_row_uuid(prior_row)
            if not uuid:
                continue
            carried: dict[str, str] = {}
            for column in link_columns:
                link = read_link_cell(prior_row, column)
                if link and (media_root / link).exists():
                    carried[column] = link
            if carried:
                prior_links_by_uuid[uuid] = carried
        if not prior_links_by_uuid:
            return
        for row in rows:
            uuid = media_row_uuid(row)
            if not uuid:
                continue
            links = prior_links_by_uuid.get(uuid)
            if not links:
                continue
            for column, link in links.items():
                row[column] = link

    def _match_media_rows(
        self,
        df: "pd.DataFrame",
        group: str,
        sequence: str,
        camera: str | None = None,
    ) -> "pd.DataFrame | None":
        """Return the media-index rows for (group, sequence), video_order-sorted.

        Matches on direct ``(group, sequence)``, then safe-name, then a
        case-insensitive comparison against each row's own ``sequence`` cell,
        which also accepts the request carrying a media extension the entry's
        own name lacks (``VIDEO_EXTENSIONS``, and no other suffix). That last
        tier reads identity cells like the two above it and never a row's
        filename, so an entry is matched whole -- every file of a multi-file
        recording -- and never through a file that happens to be named for a
        different sequence. A non-empty *group* narrows it to that group,
        case-insensitively; an empty *group* names no namespace and admits any
        group but a continuous one.
        With more than one entry still standing after that narrowing, the tier
        refuses rather than choosing. An empty *sequence* matches nothing there.

        When *camera* is given, the matched rows are further filtered to that
        camera (``""`` selects the blank-camera rows), and an empty result after
        that filter returns ``None``. Returns ``None`` when nothing matches.

        Raises:
            AmbiguousMediaMatchError: If the sequence-cell tier leaves rows of
                more than one ``(group, sequence)`` standing.
        """
        # Untyped so the pandas ``df[mask]`` (Series | DataFrame in the stubs)
        # widens by inference rather than tripping a declared-type mismatch, as
        # the rest of this module's index masking does.
        matched = None
        if "group" in df.columns and "sequence" in df.columns:
            df_match = df[
                (df["group"].fillna("") == str(group))
                & (df["sequence"].fillna("") == str(sequence))
            ]
            if not df_match.empty:
                matched = df_match

        if matched is None and {"group_safe", "sequence_safe"}.issubset(df.columns):
            safe_group = to_safe_name(group) if group else ""
            safe_sequence = to_safe_name(sequence)
            df_match = df[
                (df["group_safe"].fillna("") == safe_group)
                & (df["sequence_safe"].fillna("") == safe_sequence)
            ]
            if not df_match.empty:
                matched = df_match

        if matched is None:
            # Compared against the row's own ``sequence`` cell, never its
            # ``name``: a filename is not an identity -- entry "session1" may
            # hold "trial.mp4" -- so matching the file would answer for an
            # unrelated sequence, and would answer with the single chunk whose
            # name fits rather than the whole of a multi-file recording. What is
            # bridged here is the request differing from an entry's own name by
            # case or by a media extension, which is all the exact and
            # safe-name tiers above miss. Every comparison is a string equality,
            # so a request holding regex metacharacters is matched literally
            # rather than compiled as a pattern.
            wanted = sequence.casefold()
            if not wanted:
                # An empty sequence names no entry; left to compare it would
                # answer for every row that shares its emptiness.
                return None
            # Only a media extension is stripped, never whatever follows the
            # last dot: entry names carry dots routinely ("cam1.left",
            # "session.v2"), so stripping any suffix would let "trial.1" answer
            # with entry "trial"'s media -- the same wrong-entry fault one suffix
            # further in. VIDEO_EXTENSIONS is the set the probe itself reads, so
            # a raw elementary stream is bridged like any container; ".264" and
            # ".265" belong to it, and a request ending in one is read as such a
            # stream rather than as a numbered name. The suffix is sliced off
            # rather than taken as Path.stem, which would also discard leading
            # directories and let "sub/trial.mp4" answer with entry "trial".
            suffix = Path(wanted).suffix
            bare = wanted[: -len(suffix)] if suffix in VIDEO_EXTENSIONS else wanted
            row_sequences = [str(value).casefold() for value in df["sequence"]]
            candidates = df[
                pd.Series(
                    [value in (wanted, bare) for value in row_sequences],
                    index=df.index,
                )
            ]
            # A request naming a group keeps this tier inside it: what the
            # tier bridges are differences within an entry, never across two. An
            # empty group asks for no particular namespace and matches any but a
            # continuous group, whose sequences are named with their recording.
            # The comparison is case-insensitive like the one above. The tier
            # bridges case on both axes rather than only one.
            if not group:
                candidates = candidates[
                    pd.Series(
                        [
                            self.recording_kind(str(value)) == "undivided"
                            for value in candidates["group"].fillna("")
                        ],
                        index=candidates.index,
                    )
                ]
            else:
                wanted_group = str(group).casefold()
                candidates = candidates[
                    pd.Series(
                        [
                            str(value).casefold() == wanted_group
                            for value in candidates["group"]
                        ],
                        index=candidates.index,
                    )
                ]
            if candidates.empty:
                return None
            entries = {
                (str(row_group), str(row_sequence))
                for row_group, row_sequence in zip(
                    candidates["group"].fillna(""),
                    candidates["sequence"].fillna(""),
                )
            }
            if len(entries) > 1:
                spelled = ", ".join(
                    f"({entry_group!r}, {entry_sequence!r})"
                    for entry_group, entry_sequence in sorted(entries)
                )
                raise AmbiguousMediaMatchError(
                    f"({group!r}, {sequence!r}) has no media-index row of its "
                    f"own, and matches {len(entries)} entries {spelled}; give "
                    f"the pair a row of its own, or resolve one of those "
                    f"entries by its own (group, sequence)"
                )
            matched = candidates

        if camera is not None:
            matched = matched[matched["camera"].fillna("") == camera]
            if matched.empty:
                return None
        # Stable, so rows tied on video_order -- every row of an index that
        # predates the column, which reads back as all-zero -- keep the index's
        # order instead of pandas' default quicksort permuting them per run.
        return matched.sort_values("video_order", kind="stable")

    def _load_media_index(self, index_filename: str = "index.csv") -> "pd.DataFrame":
        """Read and normalize the originals media index for scoped resolution.

        Reads ``<resolve_media_root()>/<index_filename>`` and normalizes every
        non-numeric schema column (``MEDIA_INDEX_COLUMNS`` minus
        ``MEDIA_NUMERIC_COLUMNS``) so downstream masking and grouping are
        string-typed and NaN-free: each such column, when present, is filled to
        ``""`` and coerced to ``str``, and is created empty when absent (a
        legacy or hand-seeded CSV written before a column existed). Separately,
        ``video_order`` is coerced to an int column (created as ``0`` when
        absent). Shared by :meth:`match_media_rows` and
        :meth:`resolve_media_scope` so the read-and-normalize lives in one place.

        Raises:
            FileNotFoundError: If the index file does not exist.
        """
        media_key = self.resolve_media_root()
        idx_path = self.get_root(media_key) / index_filename
        if not index_present(idx_path):
            raise FileNotFoundError(
                f"{media_key}/{index_filename} not found; run index_media() first."
            )
        # The non-numeric schema columns are read as text, filled to "" and created
        # empty when absent, by the one loader of the media index. A sequence named
        # "0066" would otherwise be inferred as int64 and lose its padding, which
        # renames the entry for every caller of this method (frame extraction,
        # transcode, tracker scope). video_order is numeric and coerced here.
        df = load_media_index_frame(idx_path)
        df["video_order"] = (
            pd.to_numeric(df["video_order"], errors="coerce").fillna(0).astype(int)
        )
        return df

    def match_media_rows(
        self,
        group: str,
        sequence: str,
        camera: str | None = None,
        index_filename: str = "index.csv",
    ) -> "pd.DataFrame":
        """Return the originals-index rows for (group, sequence), video_order-sorted.

        Reads the originals index (:meth:`resolve_media_root`) and matches by
        direct ``(group, sequence)``, then safe-name, then the row's own
        ``sequence`` cell case-insensitively -- **without** applying
        transcode-verdict routing (unlike :meth:`resolve_media`). *camera*, when
        given, further restricts the match to one camera of a multi-camera
        recording. The transcode job needs the originals, not their derivatives.

        A sequence of a continuous group matches its own rows. With none, the
        refusal says that its recording's media is indexed per sequence.

        Raises:
            FileNotFoundError: If the index is missing/empty or no row matches.
            AmbiguousMediaMatchError: If the last tier leaves rows of more than
                one ``(group, sequence)`` standing.
        """
        df = self._load_media_index(index_filename)
        return self._matched_media_rows(df, group, sequence, camera)

    def _matched_media_rows(
        self,
        df: "pd.DataFrame",
        group: str,
        sequence: str,
        camera: str | None,
    ) -> "pd.DataFrame":
        """Return :meth:`match_media_rows`'s rows from the loaded index *df*.

        Raises:
            FileNotFoundError: If *df* is empty or no row matches.
            AmbiguousMediaMatchError: As :meth:`_match_media_rows` raises it.
        """
        if df.empty:
            raise FileNotFoundError("Media index is empty.")
        matched = self._match_media_rows(df, group, sequence, camera)
        if matched is None:
            message = f"No media file found matching sequence '{sequence}'."
            if self.recording_kind(group) == "divided":
                message += (
                    f" ({group!r}, {sequence!r}) is a sequence of the divided "
                    f"recording {group!r}, whose media is indexed per sequence: "
                    "index this sequence's media under the group."
                )
            raise FileNotFoundError(message)
        return matched

    def media_rows_of(
        self, keys: Iterable[MediaRowKey], index_filename: str = "index.csv"
    ) -> dict[MediaRowKey, dict[str, object]]:
        """Return the originals-index row of each of *keys* that the index lists.

        The rows are :meth:`read_media_rows`'s. The dataset keeps its last read
        of each index, and reads the index again when the index's
        :class:`~mosaic.core.pipeline.index_stamp.IndexStamp`, the media root or
        the path map changed. Looking up the entries one at a time therefore
        reads the index once. Rows read while the open of the index was refused are
        returned and not kept.

        Args:
            keys: The rows to look up, as :attr:`ResolvedMedia.row_keys` names
                them.
            index_filename: The originals index to read.

        Returns:
            The row of each listed key, as a ``{column: cell}`` mapping. A key
            that the index does not list is left out, and so is every key when
            the index does not exist.
        """
        wanted = set(keys)
        if not wanted:
            return {}
        index = self.get_root(self.resolve_media_root()) / index_filename
        # The stamp precedes the read. A write during the read then leaves the
        # stamp stale, and the next lookup reads the index again.
        stamp = IndexStamp.of(index)
        if not stamp.exists:
            return {}
        key = (stamp, self.get_root("media"), tuple(self._path_map))
        last = self._media_rows.get(index_filename)
        if last is not None and last[0] == key:
            return last[1].rows_of(wanted)
        try:
            with refused_opens() as refused:
                rows = self.read_media_rows(index_filename)
        except FileNotFoundError:
            return {}
        if not refused:
            self._media_rows[index_filename] = (key, rows)
        return rows.rows_of(wanted)

    def read_media_rows(self, index_filename: str = "index.csv") -> MediaRows:
        """Read the originals index, and find the row of each file that it lists.

        A row lists its file and its analysis derivative. A read opens the
        derivative of a row that requires an analysis transcode. A path is
        therefore found as :meth:`resolve_media_scope` returns it, however the
        caller names its entry. Several rows can list one file. The first row
        that records it as ``abs_path`` answers for it, and otherwise the first
        row linking it. Resolving each ``abs_path`` cell (:meth:`resolve_path`)
        costs a stat or a path resolution. A row is keyed by its resolved path
        and its division's chunks, so the divisions of one store are told apart.

        Args:
            index_filename: The originals index to read.

        Raises:
            FileNotFoundError: If the index does not exist.
            ValueError: If a row's chunk cells do not read
                (:func:`~mosaic.core.media.facts_columns.media_row_key`).
        """
        df = self._load_media_index(index_filename)
        media_root = self.get_root("media")
        own: dict[MediaRowKey, int] = {}
        derived: dict[MediaRowKey, int] = {}
        for position, (_, row) in enumerate(df.iterrows()):
            cells = row_mapping(row)
            _ = own.setdefault(self._resolved_row_key(cells), position)
            derivative = derivative_path_for_target(cells, "analysis", media_root)
            if derivative is not None:
                _ = derived.setdefault(MediaRowKey.of(str(derivative), None), position)
        return MediaRows(frame=df, positions={**derived, **own})

    def _resolved_row_key(self, row: Mapping[str, object]) -> MediaRowKey:
        """Return *row*'s key with its stored path resolved (:meth:`resolve_path`).

        Raises:
            ValueError: If the row's chunk cells do not read.
        """
        key = media_row_key(row)
        return dataclasses.replace(key, abs_path=str(self.resolve_path(key.abs_path)))

    def indexed_entries_of(
        self, keys: Iterable[MediaRowKey]
    ) -> dict[MediaRowKey, Entry]:
        """Return the indexed ``(group, sequence)`` of each of *keys* that a row lists.

        The pair is the entry's key in the media index, which a run's scope names.
        A media scope labels a nameless entry
        (:func:`~mosaic.core.helpers.is_nameless_entry`) by its first file's stem
        instead, and a scope does not resolve that label. Each key is looked up by
        :meth:`media_rows_of`, and a key that the index does not list is left out.
        """
        return {
            key: media_row_entry(row) for key, row in self.media_rows_of(keys).items()
        }

    def indexed_entry(self, key: MediaRowKey, named: Entry) -> Entry:
        """Return the indexed key of *key*'s entry, or *named* when unlisted.

        The key is :meth:`indexed_entries_of`'s. *named* is the entry as the caller
        names it.
        """
        return self.indexed_entries_of([key]).get(key, named)

    def _derivative_facts(
        self,
        group: str,
        sequence: str,
        derivative_path: Path,
        original_video_uuid: str,
        derivative_df: "pd.DataFrame | None",
    ) -> MediaFacts:
        """Look up an analysis derivative's stored facts in the ``media`` index.

        Two passes, exact file first. Pass 1 returns the row whose ``abs_path``
        resolves to *derivative_path* -- the unambiguous match, since that is the
        file the caller opens. Pass 2 is a fallback for a row that lacks a
        resolvable ``abs_path``: it matches on the source's ``video_uuid``,
        restricted to a row whose ``abs_path`` basename equals the requested
        derivative's, so a per-target sibling -- which shares its
        ``source_video_uuid`` -- can never cross into the wrong target's facts.
        An original carrying no uuid resolves through pass 1 or raises.

        **Nothing mosaic writes reaches pass 2.** A derivative row is minted
        only by ``_set_back_link``, whose ``abs_path`` and whose original's
        forward link are both derived from the transcode's ``output_path``, so
        the two reverse to one file and pass 1 always matches. The fallback
        covers an index edited outside mosaic, and is kept for that alone.

        Raises :class:`~mosaic_media.MediaProbeError` when the derivative file,
        its row, or its stored facts cannot be found.
        """
        if not derivative_path.exists():
            message = (
                f"entry {group}/{sequence} points at derivative "
                f"{derivative_path} which does not exist"
            )
            raise MediaProbeError(message)
        if derivative_df is None or derivative_df.empty:
            message = (
                f"entry {group}/{sequence} has a derivative but the media index "
                f"holds no derivative rows"
            )
            raise MediaProbeError(message)

        target_name = derivative_path.name

        # Pass 1: exact resolved-file match on abs_path.
        exact = self.derivative_row(derivative_path, derivative_df)
        if exact is not None:
            return _facts_or_stale_probe_error(exact, group, sequence)

        # Pass 2, uuid form: match the derivative row by the source's video_uuid,
        # keeping the basename guard so the analysis and playback siblings --
        # which share a source_video_uuid -- never cross into each other's facts.
        if original_video_uuid:
            for _, drow in derivative_df.iterrows():
                abs_cell = _media_cell(drow, "abs_path")
                if abs_cell and Path(abs_cell).name != target_name:
                    continue
                if _media_cell(drow, "source_video_uuid") == original_video_uuid:
                    return _facts_or_stale_probe_error(drow, group, sequence)

        message = (
            f"entry {group}/{sequence} derivative {derivative_path} has no "
            f"matching row with stored facts in the media index"
        )
        raise MediaProbeError(message)

    def derivative_row(
        self, derivative_path: Path, derivative_df: "pd.DataFrame | None"
    ) -> "pd.Series | None":
        """Return the ``media`` index row of the derivative at *derivative_path*.

        The row is the one whose ``abs_path`` resolves to *derivative_path*, the
        back-link that registration writes.

        Args:
            derivative_path: The derivative's file.
            derivative_df: The ``media`` index, as :meth:`media_routing_context`
                returns it.

        Returns:
            The row, or ``None`` when *derivative_df* is ``None`` or does not
            list that file.
        """
        if derivative_df is None:
            return None
        target = derivative_path.resolve()
        for _, drow in derivative_df.iterrows():
            abs_cell = _media_cell(drow, "abs_path")
            if abs_cell and self.resolve_path(abs_cell).resolve() == target:
                return drow
        return None

    def routes_derivatives(self) -> bool:
        """Return whether media reads route to derivatives under the ``media`` root.

        They do only beside a distinct ``media_raw`` root, which contains the
        originals. Without one, ``media/index.csv`` is the originals index, and a
        derivative's row written there is never routed to.
        """
        return self.resolve_media_root() == "media_raw"

    def media_routing_context(
        self, index_filename: str = "index.csv"
    ) -> tuple[bool, "pd.DataFrame | None"]:
        """Load the shared context for routing media-index rows by transcode verdict.

        Returns ``(route_derivatives, derivative_df)``:

        * ``route_derivatives`` is :meth:`routes_derivatives`.
        * ``derivative_df`` is the ``media`` index (one row per derivative) when
          it exists, else ``None``.

        Load once, then pass both to :meth:`route_media_row` for each row, so a
        batch of routings reads each index only once.
        """
        route_derivatives = self.routes_derivatives()
        derivative_df: pd.DataFrame | None = None
        if route_derivatives:
            derivative_idx = self.get_root("media") / index_filename
            if index_present(derivative_idx):
                derivative_df = load_media_index_frame(derivative_idx)
        return route_derivatives, derivative_df

    def route_media_row(
        self,
        group: str,
        sequence: str,
        row: "pd.Series",
        route_derivatives: bool,
        derivative_df: "pd.DataFrame | None",
    ) -> tuple[Path, MediaFacts]:
        """Route one media-index row to the file a per-frame read must open.

        mosaic's per-frame reads are analysis reads, so this routes on the
        ``analysis_transcode`` verdict and the ``analysis_derivative_path`` link:

        * a row marked ``analysis_transcode="required"`` resolves to its
          registered analysis derivative under the ``media`` root, carrying the
          derivative's stored facts;
        * a clean row resolves to the original file, carrying its stored facts.

        A ``required`` row is defective for analysis reads, so it must resolve to
        a clean derivative or fail. If it has no analysis derivative -- whether
        the link is missing or the dataset is legacy ``media``-only with no
        ``media_raw`` split (*route_derivatives* is ``False``) -- this raises
        :class:`~mosaic.core.media.facts_columns.AnalysisDerivativeMissingError`
        telling the caller to transcode first. A clean row whose stored
        measurement cannot be reconstructed raises its base class,
        :class:`~mosaic_media.MediaProbeError`, telling the caller to re-probe
        the media index instead. Transcoding and re-probing remedy distinct
        problems, and the two failures differ in type and in text. This method
        opens neither the defective original nor a file without a measurement
        to hand the reader.

        *route_derivatives* and *derivative_df* come from
        :meth:`media_routing_context`; load them once and reuse across a batch.
        """
        if _media_cell(row, "analysis_transcode") == "required":
            if route_derivatives:
                derivative_path = derivative_path_for_target(
                    row_mapping(row), "analysis", self.get_root("media")
                )
                if derivative_path is not None:
                    facts = self._derivative_facts(
                        group,
                        sequence,
                        derivative_path,
                        media_row_uuid(row_mapping(row)),
                        derivative_df,
                    )
                    return derivative_path, facts
            message = (
                f"entry {group}/{sequence} requires an analysis transcode but "
                f"has no analysis derivative; transcode it first"
            )
            raise AnalysisDerivativeMissingError(message)

        routed = self.resolve_path(row["abs_path"])
        facts = series_facts_or_none(row)
        if facts is None:
            message = (
                f"entry {group}/{sequence} file {routed} carries no reconstructable "
                f"measurement in the media index; run "
                f"'mosaic reprobe-media --apply' to re-probe it"
            )
            raise MediaProbeError(message)
        return routed, facts

    def resolve_media(
        self,
        group: str,
        sequence: str,
        camera: str | None = None,
        index_filename: str = "index.csv",
    ) -> ResolvedMedia:
        """Resolve media for (group, sequence), routing by transcode verdict.

        Reads the originals index (:meth:`resolve_media_root`), then routes each
        matched row: a row whose stored verdict marks
        ``analysis_transcode="required"`` resolves to its analysis derivative
        under the ``media`` root; a clean row resolves to the original file.
        Stored facts travel with each path (see :class:`ResolvedMedia`), so
        readers need not re-probe. Paths are ordered by ``video_order``; a
        single-file sequence yields one element.

        A multi-camera recording has more than one camera under one
        ``(group, sequence)``; concatenating them would fabricate a timeline, so
        *camera* must select one and a ``camera=None`` call over such a sequence
        raises rather than returning both. Single-camera and temporal-chunk
        sequences (every row ``camera=""``) resolve unchanged.

        A sequence of a continuous group resolves to its own media too. A
        division of a store is placed at the ``first_frame`` its row records,
        and reads its window of the store's chunks. A recording that mixes
        division rows with other rows cannot be placed, and neither can a
        division of a recording that the manifest does not declare continuous.
        Any other sequence's ``placement`` counts the media frames of the
        group's sequences before it, in member order: a natural sort on the
        names of the sequences that the media index or the tracks index names.
        A sequence that cannot be placed resolves, and
        :attr:`ResolvedMedia.first_frame` raises.

        Raises:
            FileNotFoundError: If the index is missing/empty or no row matches.
            MediaProbeError: If a row requires a transcode but has no derivative,
                a derivative's file/facts cannot be found, a matched row's
                stored measurement cannot be reconstructed, or *camera* is
                ``None`` while the sequence spans more than one camera.
            AmbiguousMediaMatchError: If the last matching tier leaves rows of
                more than one ``(group, sequence)`` standing.
        """
        df = self._load_media_index(index_filename)
        matched = self._matched_media_rows(df, group, sequence, camera)
        if camera is None:
            cameras = {c for c in matched["camera"].fillna("").astype(str) if c}
            if len(cameras) > 1:
                raise MediaProbeError(
                    f"sequence ({group!r}, {sequence!r}) spans {len(cameras)} "
                    f"cameras {sorted(cameras)}; pass camera= to select one"
                )
        route_derivatives, derivative_df = self.media_routing_context(index_filename)
        resolved = self._resolve_matched_rows(
            group, sequence, matched, route_derivatives, derivative_df
        )
        first = matched.iloc[0]
        entry_group, entry_sequence = str(first["group"]), str(first["sequence"])
        if self.recording_kind(entry_group) == "undivided":
            unplaced = _undeclared_division(entry_group, matched)
            if unplaced is None:
                return resolved
            return dataclasses.replace(resolved, placement=unplaced)
        divided = _recording_divided(entry_group, df[df["group"] == entry_group])
        placement = _division_placement(entry_group, divided, matched)
        if isinstance(placement, int) and not isinstance(divided, UnplacedSequence):
            facts = divided.get(entry_sequence)
            return dataclasses.replace(
                resolved,
                placement=placement,
                time_offset=None if facts is None else facts.time_offset,
            )
        if placement is None:
            members = self._member_placement(
                df,
                entry_group,
                str(first["camera"]),
                self._member_route(entry_group, (route_derivatives, derivative_df)),
            )
            placement = members.place(entry_sequence, resolved.facts)
        return dataclasses.replace(resolved, placement=placement)

    def measured_entry_fps(self, group: str, sequence: str) -> float | None:
        """Return the frame rate that the entry's indexed media measured, if one is known.

        The rate is the one the entry's clips share, within the store tolerance
        (:func:`~mosaic.core.media.store_rate.store_rate_mismatch`), and the
        first clip's when they differ by less than it. Cameras are read apart,
        and they must share a rate as clips do. Nothing is written.

        Returns:
            The rate, or ``None`` when the entry has no indexed media, a clip
            has no measured rate, the clips or cameras disagree, or the media
            cannot be resolved.
        """
        try:
            df, route_derivatives, derivative_df = self._rate_media_read()
            matched = self._matched_media_rows(df, group, sequence, None)
            rates: list[float] = []
            for _, rows in matched.groupby(matched["camera"].astype(str), sort=True):
                resolved = self._resolve_matched_rows(
                    group, sequence, rows, route_derivatives, derivative_df
                )
                rates.extend(float(clip.fps) for clip in resolved.facts)
        except (FileNotFoundError, KeyError, MediaProbeError):
            return None
        if not rates or min(rates) <= 0.0 or store_rate_mismatch(rates) is not None:
            return None
        return rates[0]

    def _rate_media_read(self) -> _RateMedia:
        """Return the media index and its routing context, read once per change.

        A conversion asks :meth:`measured_entry_fps` for each entry, so the dataset
        keeps its last read, and reads the indexes again when the stamp of either
        changed (:class:`~mosaic.core.pipeline.index_stamp.IndexStamp`). The stamps
        precede the read, so a write during it leaves the stamp stale and the next
        call reads again. A read during which the open of either index was refused is
        not kept. The caller does not modify the frames.

        Raises:
            FileNotFoundError: If the originals index does not exist.
            KeyError: If the dataset names no media root.
        """
        originals = self.get_root(self.resolve_media_root()) / "index.csv"
        derivatives = (
            self.get_root("media") / "index.csv" if self.routes_derivatives() else None
        )
        key = (
            IndexStamp.of(originals),
            None if derivatives is None else IndexStamp.of(derivatives),
        )
        if self._rate_media is not None and self._rate_media[0] == key:
            return self._rate_media[1]
        with refused_opens() as refused:
            df = self._load_media_index()
            route_derivatives, derivative_df = self.media_routing_context()
        read = (df, route_derivatives, derivative_df)
        if not refused:
            self._rate_media = (key, read)
        return read

    def _conversion_media(self, facts: ConversionFacts | None, entry: Entry) -> str:
        """The composition of *entry*'s media that a conversion records, or blank.

        What the media was when the conversion started, read before it reads the
        entry's rate or a bound, so that the row records the media the table was
        timed and bounded against. The *facts* of the run hold it, read once for the
        run. A call without facts reads it for this entry alone. Blank when the
        entry's media is not indexed or its composition cannot be established.
        """
        if facts is not None:
            return facts.media.get(entry, "")
        return media_compositions_for(self, [entry]).get(entry, "")

    def _conversion_fps(
        self, converter: TrackConverter[Any], entry: Entry
    ) -> float | None:
        """Return the measured rate to hand *converter* for *entry*.

        Only a converter of a file that records no rate takes it, which is one whose
        params declare ``fallback_fps`` (:class:`TimedTrackConvertParams`). A
        converter of a tool that times its own output keeps that timing on import.
        """
        if "fallback_fps" not in type(converter).Params.model_fields:
            return None
        return self.measured_entry_fps(*entry)

    def _member_route(
        self, group: str, routing: "tuple[bool, pd.DataFrame | None]"
    ) -> "Callable[[str, pd.DataFrame], ResolvedMedia]":
        """Return what routes the rows of a sequence of *group* as media reads do.

        *routing* is :meth:`media_routing_context`.
        """
        route_derivatives, derivative_df = routing

        def route(sequence: str, rows: pd.DataFrame) -> ResolvedMedia:
            return self._resolve_matched_rows(
                group, sequence, rows, route_derivatives, derivative_df
            )

        return route

    def _member_placement(
        self,
        df: "pd.DataFrame",
        group: str,
        camera: str,
        route: "Callable[[str, pd.DataFrame], ResolvedMedia]",
        tracks: "pd.DataFrame | None" = None,
    ) -> _MemberPlacement:
        """Return the placement of the divided recording *group*'s sequences, for *camera*.

        The sequences are :meth:`recording_members`, found among the rows of
        *df*, the originals index, and of the tracks index. *route* resolves a
        sequence's clips from its rows. *tracks* are the merged tracks rows, read
        when ``None``.
        """
        if tracks is None:
            tracks = (
                tracks_rows(self)
                if self.has_root("tracks")
                else pd.DataFrame(columns=["run_id", "group", "sequence"])
            )
        rows = df[df["group"] == group]
        # Named as recording_entries names them: media rows as media resolution
        # names them, tracks rows as their index's cells read.
        indexed = {(group, str(sequence)) for sequence in rows["sequence"]} | {
            (text_cell(row_group), text_cell(sequence))
            for row_group, sequence in zip(
                tracks["group"], tracks["sequence"], strict=True
            )
        }
        members = self.recording_members(RecordingKey(group, ""), indexed)
        return _MemberPlacement(
            group,
            camera,
            [sequence for _, sequence in members],
            rows,
            tracks[tracks["group"] == group],
            route,
        )

    def _resolve_matched_rows(
        self,
        group: str,
        sequence: str,
        matched: "pd.DataFrame",
        route_derivatives: bool,
        derivative_df: "pd.DataFrame | None",
    ) -> ResolvedMedia:
        """Route one entry's matched rows into a :class:`ResolvedMedia`.

        Shared body for :meth:`resolve_media` and :meth:`resolve_media_scope`:
        routes each row through :meth:`route_media_row`, so every routed row
        carries its stored measurement. *matched* must already be
        ``video_order``-sorted.
        """
        paths: list[Path] = []
        facts: list[MediaFacts] = []
        windows: list[StoreWindow | None] = []
        for _, row in matched.iterrows():
            routed_path, routed_facts = self.route_media_row(
                group, sequence, row, route_derivatives, derivative_df
            )
            paths.append(routed_path)
            facts.append(routed_facts)
            windows.append(_row_window(row))
        return ResolvedMedia(paths=paths, facts=facts, windows=windows)

    def resolve_scope(
        self,
        scope: Scope | None = None,
        index_filename: str = "index.csv",
    ) -> ResolvedScope:
        """Enumerate the entries *scope* names, against the originals index.

        A selector -- a command line, a request body, a recipe -- either names
        entries or names groups and sequences whose members only the index can
        list. ``groups=["A"]`` alone means every sequence in group A.

        The index is read only when *groups* or *sequences* is given. An
        explicit entry list needs no index, and a dataset that has none still
        resolves one. A camera-addressed selector resolves to its
        ``(group, sequence)`` pairs. The camera it named is recorded on
        ``ResolvedScope.selector``, and :meth:`resolve_media_scope` expands the
        camera axis for every resolved entry.

        Args:
            scope: What to cover. ``None`` and ``Scope()`` both mean every
                indexed entry, and both resolve to an empty entry set whose
                selector reports ``is_unset``.
            index_filename: The index to enumerate against.

        Returns:
            The resolved entries, beside the selector they were resolved from.

        Raises:
            FileNotFoundError: If *groups* or *sequences* is given and the
                originals index does not exist.
        """
        selector = scope if scope is not None else Scope()
        if selector.groups is None and selector.sequences is None:
            named = selector.entry_pairs or set()
            return ResolvedScope(entries=named, selector=selector)

        df = self._load_media_index(index_filename)
        mask = pd.Series(True, index=df.index)
        if selector.groups is not None:
            mask &= df["group"].isin({str(group) for group in selector.groups})
        if selector.sequences is not None:
            mask &= df["sequence"].isin(
                {str(sequence) for sequence in selector.sequences}
            )
        scoped = df[mask]
        enumerated = {
            (str(group), str(sequence))
            for group, sequence in zip(scoped["group"], scoped["sequence"], strict=True)
        }
        return ResolvedScope(entries=enumerated, selector=selector)

    def resolve_media_scope(
        self,
        entries: Iterable[Entry] | None,
        index_filename: str = "index.csv",
        *,
        errors: dict[Entry, MediaProbeError] | None = None,
        shared: dict[Entry, FileNotFoundError] | None = None,
    ) -> list[ResolvedScopeEntry]:
        """Enumerate the scoped ``(group, sequence, camera)`` entries with media.

        Reads the originals index once, restricts it to the rows whose
        ``(group, sequence)`` pair is in *entries* (``None`` keeps all), and
        returns one :class:`ResolvedScopeEntry` per distinct
        ``(group, sequence, camera)`` in deterministic order -- so the cameras of
        one recording become separate entries and are never concatenated into a
        single timeline. An explicit enumeration pins an arbitrary subset even
        when sequence names repeat across groups. :meth:`resolve_scope` is the
        first stage of the two, enumerating that list from a group or sequence
        selector. Each entry's :class:`ResolvedMedia` carries its
        ``video_order``-sorted paths and stored facts, routed by transcode
        verdict as :meth:`resolve_media` does, and its ``placement``
        as :meth:`resolve_media` places it. When an entry has an empty
        group and a sequence whose safe name is empty, the returned sequence
        label falls back to the first original file's stem.

        Args:
            entries: The ``(group, sequence)`` pairs to resolve, or ``None`` for
                every indexed entry.
            index_filename: The originals index to read.
            errors: When given, an entry whose media cannot be routed is
                recorded here under its ``(group, sequence)`` pair, mapped to the
                error that resolving it alone raises, and its cameras are not
                returned. The rest of the scope still resolves from the one
                read.
            shared: When given, as a consumer that writes by entry key gives it,
                an entry whose key an entry that sorts before it owns
                (:func:`~mosaic.core.pipeline.entry_cameras.entry_key_owners`) is
                recorded here under its ``(group, sequence)`` pair, mapped to
                the error that fails it, and its cameras are not returned.
                Ownership covers every indexed entry, whatever *entries* keeps
                and whether or not it can be routed.

        Raises:
            FileNotFoundError: If the originals index does not exist.
            MediaProbeError: If *errors* is not given and an entry requires a
                transcode but has no derivative, a derivative's file/facts
                cannot be found, or a matched row's stored measurement cannot
                be reconstructed.
        """
        scope = self.media_scope(entries, index_filename, shared=shared)
        resolved_entries: list[tuple[Entry, ResolvedScopeEntry]] = []
        failed: dict[Entry, MediaProbeError] = {}
        for camera in scope.cameras:
            if camera.entry in failed:
                continue
            try:
                resolved_entries.append((camera.entry, scope.route(camera)))
            except MediaProbeError as exc:
                if errors is None:
                    raise
                failed[camera.entry] = exc
        if errors is not None:
            errors.update(failed)
        return [media for entry, media in resolved_entries if entry not in failed]

    def media_scope(
        self,
        entries: Iterable[Entry] | None,
        index_filename: str = "index.csv",
        *,
        shared: dict[Entry, FileNotFoundError] | None = None,
    ) -> MediaScope:
        """Enumerate the scoped cameras, and route each one only when asked.

        Args:
            entries: The ``(group, sequence)`` pairs, or ``None`` for every
                indexed entry.
            index_filename: The originals index to read.
            shared: As :meth:`resolve_media_scope` takes it.

        Returns:
            The cameras of the scope, from one read of the index. Routing a
            camera of an entry that holds several raises an error that names the
            camera.

        Raises:
            FileNotFoundError: If the originals index does not exist.
        """
        df = self._load_media_index(index_filename)
        if shared is None:
            scoped = self._scoped_media_rows(df, entries)
        else:
            scoped = self._owned_media_rows(df, entries, shared)
        blocks = {
            ScopeCamera(
                block.group, block.sequence_label, block.camera, block.entry
            ): block
            for block in scoped
        }
        held = Counter(block.entry for block in scoped)

        route_derivatives, derivative_df = self.media_routing_context(index_filename)
        divided: dict[tuple[str, str], _MemberPlacement] = {}
        # One verdict per recording, so that placing its n sequences reads its
        # rows once rather than n times.
        verdicts: dict[
            str, dict[str, OrderFacts] | UnplacedSequence | MediaProbeError
        ] = {}

        def place(block: _ScopedMediaRows) -> ResolvedMedia:
            resolved = self._resolve_matched_rows(
                block.group,
                block.sequence,
                block.rows,
                route_derivatives,
                derivative_df,
            )
            if self.recording_kind(block.group) != "divided":
                unplaced = _undeclared_division(block.group, block.rows)
                if unplaced is None:
                    return resolved
                return dataclasses.replace(resolved, placement=unplaced)
            if block.group not in verdicts:
                try:
                    verdicts[block.group] = _recording_divided(
                        block.group, df[df["group"] == block.group]
                    )
                except MediaProbeError as exc:
                    verdicts[block.group] = exc
            verdict = verdicts[block.group]
            if isinstance(verdict, MediaProbeError):
                raise verdict
            placement = _division_placement(block.group, verdict, block.rows)
            time_offset: float | None = None
            if isinstance(placement, int) and not isinstance(verdict, UnplacedSequence):
                found = verdict.get(block.sequence)
                time_offset = None if found is None else found.time_offset
            if placement is None:
                member = (block.group, block.camera)
                if member not in divided:
                    routing = (route_derivatives, derivative_df)
                    divided[member] = self._member_placement(
                        df, *member, self._member_route(block.group, routing)
                    )
                placement = divided[member].place(block.sequence, resolved.facts)
            return dataclasses.replace(
                resolved, placement=placement, time_offset=time_offset
            )

        def route(camera: ScopeCamera) -> ResolvedScopeEntry:
            block = blocks[camera]
            try:
                resolved = place(block)
            except MediaProbeError as exc:
                if held[block.entry] == 1:
                    raise
                message = f"camera {block.camera or '<unnamed>'}: {exc}"
                raise type(exc)(message) from exc
            return ResolvedScopeEntry(
                block.group, block.sequence_label, block.camera, resolved
            )

        return MediaScope(tuple(blocks), route)

    def division_facts(self, entries: Iterable[Entry]) -> dict[Entry, OrderFacts]:
        """Return what the division row of each of *entries* records.

        An entry of a declared continuous group whose rows are all division
        rows of its stores has facts: its first frame, start, frames, whether it
        follows a gap, and its first frame on the recording's time axis. Every
        other entry is left out.

        Raises:
            MediaProbeError: If a division row's cells do not read.
        """
        wanted = {
            entry for entry in entries if self.recording_kind(entry[0]) == "divided"
        }
        if not wanted:
            return {}
        try:
            df = self._load_media_index()
        except FileNotFoundError:
            return {}
        found: dict[Entry, OrderFacts] = {}
        for group in sorted({group for group, _ in wanted}):
            facts = _recording_divided(group, df[df["group"] == group])
            if isinstance(facts, UnplacedSequence):
                continue
            for sequence, fact in facts.items():
                if (group, sequence) in wanted:
                    found[group, sequence] = fact
        return found

    def sequence_first_frames(
        self,
        entries: Collection[Entry],
        *,
        errors: dict[Entry, str] | None = None,
    ) -> dict[Entry, frozenset[int]]:
        """Return each entry's first frame on its recording's frame axis, one per camera.

        Each camera's first frame is :attr:`ResolvedMedia.first_frame` as
        :meth:`resolve_media_scope` places it. An entry without indexed media is
        left out, as is a camera whose media cannot be routed or placed.

        Args:
            entries: The ``(group, sequence)`` pairs to place.
            errors: When given, each entry with a camera that cannot be routed
                or placed is recorded here with the reason.
        """
        if not entries:
            return {}
        failed: dict[Entry, MediaProbeError] = {}
        try:
            scope = self.resolve_media_scope(sorted(entries), errors=failed)
        except FileNotFoundError:
            return {}
        found: dict[Entry, set[int]] = {}
        reasons = {entry: str(exc) for entry, exc in failed.items()}
        for item in scope:
            entry = (item.group, item.sequence)
            try:
                first_frame = item.resolved.first_frame
            except MediaProbeError as exc:
                reasons.setdefault(entry, str(exc))
                continue
            found.setdefault(entry, set()).add(first_frame)
        if errors is not None:
            errors.update(reasons)
        return {entry: frozenset(frames) for entry, frames in found.items()}

    def _sequence_starts(self, entries: Iterable[Entry]) -> dict[Entry, int | str]:
        """Return the first frame of each divided-recording entry, or why it has none.

        The first frame is the latest of :meth:`sequence_first_frames` over the
        entry's cameras. An entry that no member of its recording precedes is
        read without its media (:meth:`_opening_starts`). An undivided entry
        starts at frame 0 and is left out.
        """
        divided = {
            entry for entry in entries if self.recording_kind(entry[0]) == "divided"
        }
        errors: dict[Entry, str] = {}
        found = self.sequence_first_frames(divided, errors=errors)
        opened = self._opening_starts(
            {entry for entry in divided if entry in errors or entry not in found}
        )
        starts: dict[Entry, int | str] = {}
        for entry in divided:
            if entry in opened:
                starts[entry] = opened[entry]
            elif entry in errors:
                starts[entry] = errors[entry]
            elif entry in found:
                starts[entry] = max(found[entry])
            else:
                starts[entry] = "its media is not indexed"
        return starts

    def _opening_starts(self, entries: Collection[Entry]) -> dict[Entry, int | str]:
        """Return the first frame of each entry that no member of its recording precedes.

        Such an entry is at frame 0 of its divided recording
        (:meth:`_MemberPlacement.opening`). Its media need be neither indexed
        nor routable, unless a tracks variant orders it apart, which is
        returned as the reason. An entry that a member precedes is left out.
        """
        if not entries:
            return {}
        try:
            df = self._load_media_index()
        except FileNotFoundError:
            df = pd.DataFrame(columns=["group", "sequence", "camera"])
        routing = self.media_routing_context()
        placements = {
            group: self._member_placement(
                df, group, "", self._member_route(group, routing)
            )
            for group in {group for group, _ in entries}
        }
        starts: dict[Entry, int | str] = {}
        for group, sequence in entries:
            opening = placements[group].opening(sequence)
            if isinstance(opening, UnplacedSequence):
                starts[group, sequence] = opening.reason
            elif opening is not None:
                starts[group, sequence] = opening
        return starts

    def build_clocks(
        self, entries: Iterable[Entry] | None = None, *, only_stale: bool = False
    ) -> ClockBuildReport:
        """Build the clocks of *entries*, one row and at most one payload per camera.

        A camera's frames are timed by what its media source declares
        (:class:`~mosaic.core.manifest.MediaClock`), or by what its store's recorder
        names. An entry that fails loses its former clocks, unless one of its files,
        or a media source that may own them, cannot be read.

        Args:
            entries: The ``(group, sequence)`` pairs, or ``None`` for every entry of
                two or more cameras. An entry that left the media index loses its
                clocks.
            only_stale: Whether to leave an entry whose clocks are current.

        Returns:
            What the build did with each entry, a failure included.

        Raises:
            FileNotFoundError: If *entries* are given and the originals index does
                not exist.
            ValueError: If the clocks index cannot be used
                (:func:`~mosaic.core.pipeline.clock_index.read_clock_rows`).
            DirectIndexWriteRefused: If a batch attempt runs the build.
        """
        wanted = set(multi_camera_entries(self) if entries is None else entries)
        return self._build_clocks(
            wanted, only_stale=only_stale, claims=None, absences=None
        )

    def _build_clocks(
        self,
        wanted: set[Entry],
        *,
        only_stale: bool,
        claims: Mapping[str, ScanClaim] | None,
        absences: Mapping[str, SourceAbsence | None] | None,
    ) -> ClockBuildReport:
        """:meth:`build_clocks` of *wanted*, with what a scan knows of the sources."""
        if not wanted:
            return ClockBuildReport()
        df = self._load_media_index()
        shared: dict[Entry, FileNotFoundError] = {}
        blocks = self._owned_media_rows(df, None, shared)
        route_derivatives, derivative_df = self.media_routing_context()
        find = (
            functools.partial(self.derivative_row, derivative_df=derivative_df)
            if route_derivatives
            else None
        )
        media = functools.partial(self._clock_media, find=find)
        first_frame = self._clock_first_frames(df, media, None)
        cameras: dict[Entry, list[ClockCamera]] = {}
        listed: set[Entry] = set()
        for block in blocks:
            named = (block.group, block.sequence_label)
            if wanted.isdisjoint((block.entry, named)):
                continue
            listed |= {block.entry, named}
            cameras.setdefault(named, []).append(
                self._clock_camera(
                    block, media, functools.partial(first_frame, self, block)
                )
            )
        gone = wanted - listed
        refused = {entry: shared[entry] for entry in gone if entry in shared}
        for entry in gone - refused.keys():
            cameras[entry] = []
        return build_entry_clocks(
            self,
            cameras,
            only_stale=only_stale,
            refused=refused,
            claims=claims,
            absences=absences,
        )

    def _clock_camera(
        self,
        block: _ScopedMediaRows,
        media: Callable[[Mapping[str, object]], ClockMedia],
        first_frame: Callable[[], int],
    ) -> ClockCamera:
        """Return the camera of *block* as a clock reads it."""
        series = [row for _, row in block.rows.iterrows()]
        rows = tuple(row_mapping(row) for row in series)
        paths = tuple(self.resolve_path(str(row["abs_path"])) for row in series)

        def files() -> tuple[ClockFile, ...]:
            return tuple(
                ClockFile(path, row, _row_window(cells), media(row))
                for path, row, cells in zip(paths, rows, series, strict=True)
            )

        return ClockCamera(block.camera, rows, paths, files, first_frame)

    def _clock_media(
        self,
        row: Mapping[str, object],
        find: "Callable[[Path], pd.Series | None] | None",
    ) -> ClockMedia:
        """Return the counts and rates that a clock takes from the media row *row*.

        *find* gives the ``media`` index row of a derivative, ``None`` where the
        dataset routes no read to one. Only the indexes are read.

        Raises:
            MediaProbeError: If the row, or the row of its derivative, has no stored
                facts.
        """

        def derivative() -> MediaFacts | None:
            if find is None:
                return None
            path = derivative_path_for_target(row, "analysis", self.get_root("media"))
            if path is None:
                return None
            found = find(path)
            if found is None:
                message = f"the media index does not list the derivative {path}"
                raise MediaProbeError(message)
            return indexed_facts(row_mapping(found))

        return clock_media(row, derivative)

    def _clock_first_frames(
        self,
        df: "pd.DataFrame",
        media: Callable[[Mapping[str, object]], ClockMedia],
        tracks: "pd.DataFrame | None",
    ) -> "Callable[[Dataset, _ScopedMediaRows], int]":
        """Return what gives the first frame of one camera's rows of *df*.

        It is the first frame of :meth:`resolve_media`, found without a derivative
        of the media: a video that awaits its transcode counts with its own frames
        (:meth:`_clock_media`). The verdict and the placement of a recording are
        found once, the placement from *tracks*, the merged tracks rows, read when
        ``None``. Each call asks the dataset it is given whether the group is
        continuous. The function raises ``MediaProbeError`` where the rows cannot
        be placed.
        """
        divided: dict[str, dict[str, OrderFacts] | UnplacedSequence] = {}
        members: dict[tuple[str, str], _MemberPlacement] = {}

        def rated(rows: pd.DataFrame) -> list[MediaFacts]:
            return [media(row_mapping(row)).rated_facts() for _, row in rows.iterrows()]

        def route(sequence: str, rows: pd.DataFrame) -> ResolvedMedia:
            """The media of an earlier member, whose error names its transcode."""
            cells = [row_mapping(row) for _, row in rows.iterrows()]
            try:
                facts = rated(rows)
            except AnalysisDerivativeMissingError as error:
                entry = (str(cells[0]["group"]), sequence)
                message = f"{error}. Run `{transcode_command(self, entry)}` first"
                raise AnalysisDerivativeMissingError(message) from error
            return ResolvedMedia(
                paths=[self.resolve_path(str(row["abs_path"])) for row in cells],
                facts=facts,
                windows=[None] * len(cells),
            )

        def placement(
            reading: Dataset, block: _ScopedMediaRows
        ) -> int | UnplacedSequence:
            group = block.group
            if reading.recording_kind(group) != "divided":
                return _undeclared_division(group, block.rows) or 0
            if group not in divided:
                divided[group] = _recording_divided(group, df[df["group"] == group])
            recorded = _division_placement(group, divided[group], block.rows)
            if recorded is not None:
                return recorded
            member = (group, block.camera)
            if member not in members:
                members[member] = reading._member_placement(df, *member, route, tracks)
            # The caller of an entry's own rows names their transcode.
            return members[member].place(block.sequence, rated(block.rows))

        def first_frame(reading: Dataset, block: _ScopedMediaRows) -> int:
            placed = placement(reading, block)
            if isinstance(placed, UnplacedSequence):
                raise MediaProbeError(placed.reason)
            return placed

        return first_frame

    @clock_camera_reading
    def _clock_camera_reading(self) -> ClockCameraReading:
        """Read the originals and the derivative index once, for the clock readers.

        The result holds their rows by entry, and the placements of the continuous
        recordings while the tracks rows that it is given stay the same object.
        """
        try:
            df = self._load_media_index()
        except FileNotFoundError:
            return lambda _ds, _entry, _tracks: ()
        route_derivatives, derivative_df = self.media_routing_context()
        shared: dict[Entry, FileNotFoundError] = {}
        blocks: dict[Entry, list[_ScopedMediaRows]] = {}
        for block in self._owned_media_rows(df, None, shared):
            named = (block.group, block.sequence_label)
            blocks.setdefault(named, []).append(block)
        derivatives: dict[tuple[object, ...], dict[Path, pd.Series]] = {}

        def find(path: Path) -> "pd.Series | None":
            mapped = tuple(self._path_map)
            found = derivatives.get(mapped)
            if found is None:
                found = derivatives[mapped] = {}
                if derivative_df is not None:
                    for _, row in derivative_df.iterrows():
                        cell = _media_cell(row, "abs_path")
                        if cell:
                            target = self.resolve_path(cell).resolve()
                            _ = found.setdefault(target, row)
            return found.get(path.resolve())

        media = functools.partial(
            self._clock_media, find=find if route_derivatives else None
        )
        undivided = self._clock_first_frames(df, media, None)
        placements: list[
            tuple[pd.DataFrame, Callable[[Dataset, _ScopedMediaRows], int]]
        ] = []

        def cameras(
            ds: Dataset, entry: Entry, tracks: Callable[[], pd.DataFrame]
        ) -> tuple[ClockCamera, ...]:
            if entry not in blocks and entry in shared:
                raise shared[entry]

            def first_frame(block: _ScopedMediaRows) -> int:
                if ds.recording_kind(block.group) != "divided":
                    return undivided(ds, block)
                held = tracks()
                if not placements or placements[0][0] is not held:
                    placed = self._clock_first_frames(df, media, held)
                    placements[:] = [(held, placed)]
                return placements[0][1](ds, block)

            return tuple(
                ds._clock_camera(block, media, functools.partial(first_frame, block))
                for block in blocks.get(entry, ())
            )

        return cameras

    def media_entries(self) -> frozenset[Entry]:
        """Every ``(group, sequence)`` the originals index holds media for.

        Each entry is named as :meth:`resolve_media_scope` names it, and the
        cameras of one recording are one entry. Nothing is routed, so an entry
        whose media cannot be read yet is listed too, such as one that requires
        an analysis transcode that has not run. The read that routes the entry
        reports why it cannot.

        Raises:
            FileNotFoundError: If the originals index does not exist.
        """
        return frozenset(
            (block.group, block.sequence_label)
            for block in self._scoped_media_rows(self._load_media_index(), None)
        )

    def media_scope_names(self, entries: Iterable[Entry]) -> dict[Entry, Entry]:
        """Return the ``(group, sequence)`` that a media scope names each of *entries* by.

        Each key is an entry as indexed, and its value is the pair that
        :meth:`resolve_media_scope` reports for it. The two differ only for a
        nameless entry (:func:`~mosaic.core.helpers.is_nameless_entry`), which a
        scope labels by its first original file's stem. Nothing is routed, so
        the name of an entry whose media cannot be read is found too. An entry
        that the originals index does not list is left out.

        Raises:
            FileNotFoundError: If the originals index does not exist.
        """
        return {
            block.entry: (block.group, block.sequence_label)
            for block in self._scoped_media_rows(self._load_media_index(), entries)
        }

    def _scoped_media_rows(
        self, df: "pd.DataFrame", entries: Iterable[Entry] | None
    ) -> list[_ScopedMediaRows]:
        """Split the originals index into one block per ``(group, sequence, camera)``.

        The one enumeration behind :meth:`resolve_media_scope` and
        :meth:`media_entries`, so both name an entry alike: a nameless entry
        (:func:`~mosaic.core.helpers.is_nameless_entry`) is labeled by its first
        original file's stem. Blocks come in ``(group, sequence, camera)`` order,
        and nothing is routed.

        Args:
            df: The originals index, as :meth:`_load_media_index` reads it.
            entries: The ``(group, sequence)`` pairs to keep, or ``None`` for
                every indexed entry.
        """
        mask = pd.Series(True, index=df.index)
        if entries is not None:
            mask &= _entry_mask(df, entries)
        blocks: list[_ScopedMediaRows] = []
        for (group, sequence, camera), sub in df[mask].groupby(
            ["group", "sequence", "camera"]
        ):
            group, sequence, camera = str(group), str(sequence), str(camera)
            rows = sub.sort_values("video_order")
            label = sequence
            if is_nameless_entry(group, sequence):
                label = self.resolve_path(str(rows.iloc[0]["abs_path"])).stem
            blocks.append(_ScopedMediaRows(group, sequence, label, camera, rows))
        return blocks

    def _owned_media_rows(
        self,
        df: "pd.DataFrame",
        entries: Iterable[Entry] | None,
        shared: dict[Entry, FileNotFoundError],
    ) -> list[_ScopedMediaRows]:
        """Return the blocks of *entries* that own their entry key.

        Each other entry of *entries* is recorded in *shared*.
        """
        blocks = self._scoped_media_rows(df, None)
        keys = [make_entry_key(block.group, block.sequence_label) for block in blocks]
        owners = entry_key_owners(
            (block.entry, key) for block, key in zip(blocks, keys, strict=True)
        )
        wanted = None if entries is None else set(entries)
        owned: list[_ScopedMediaRows] = []
        for block, key in zip(blocks, keys, strict=True):
            if wanted is not None and block.entry not in wanted:
                continue
            if owners[key] == block.entry:
                owned.append(block)
            else:
                shared[block.entry] = shared_key_error(block.entry, key, owners[key])
        return owned

    def _build_media_sequence_keymap(self) -> dict[str, list[dict[str, str]]]:
        """
        Build a lookup of various sequence keys -> metadata for mapping media files to sequences.
        """
        df = legacy_view(tracks_rows(self))
        keymap: dict[str, list[dict[str, str]]] = {}
        for _, row in df.iterrows():
            group = str(row["group"])
            sequence = str(row["sequence"])
            if not sequence:
                continue
            # Derived, not read-with-fallback. The old `row.get("group_safe") or
            # ...` did not fire on a present-but-empty cell -- a NaN is truthy,
            # so it returned the NaN and the next `.lower()` raised
            # AttributeError. legacy_view derives both unconditionally.
            group_safe = str(row["group_safe"])
            sequence_safe = str(row["sequence_safe"])
            tail = Path(sequence).name
            tail_safe = to_safe_name(tail) if tail else ""
            keys = {
                sequence,
                sequence.lower(),
                sequence_safe,
                sequence_safe.lower(),
                tail,
                tail.lower(),
                tail_safe,
                tail_safe.lower(),
            }
            meta = {
                "group": group,
                "sequence": sequence,
                "group_safe": group_safe,
                "sequence_safe": sequence_safe,
            }
            for key in keys:
                if not key:
                    continue
                keymap.setdefault(key, []).append(meta)
        return keymap

    @staticmethod
    def _match_media_sequence(
        seq_key_map: dict[str, list[dict[str, str]]],
        stem: str,
        mode: str = "exact",
    ) -> Optional[dict[str, str]]:
        if not seq_key_map or not stem:
            return None
        candidates = [
            stem,
            stem.lower(),
            to_safe_name(stem),
            to_safe_name(stem).lower(),
        ]

        # Exact match: try each candidate key directly
        for key in candidates:
            hits = seq_key_map.get(key)
            if not hits:
                continue
            # An ambiguous key matches nothing. Several entries can register the
            # same key -- the keymap adds ``Path(sequence).name`` as a shorthand,
            # so `task1/train/m010` and `task1/test/m010` both register `m010`,
            # and a file named `m010.mp4` belongs to neither more than the other.
            # Taking hits[0] bound it to whichever sorted first, silently and
            # differently on a re-index. Refusing to guess leaves the file
            # unmatched, which is visible; guessing wrong is not.
            distinct = {(hit["group"], hit["sequence"]) for hit in hits}
            if len(distinct) > 1:
                print(
                    f"[media] {stem!r} matches {len(distinct)} track entries via "
                    f"{key!r}: {sorted(distinct)}. Leaving it unmatched -- rename "
                    "the media file to the full sequence name to disambiguate.",
                    file=sys.stderr,
                )
                return None
            return hits[0]

        if mode == "prefix":
            # Prefix match: find the longest known key that is a prefix
            # of any candidate form of the stem. Longest wins to avoid
            # ambiguity (e.g. "session01" vs "session01_special").
            stem_lc = stem.lower()
            stem_safe = to_safe_name(stem).lower()
            best_key: Optional[str] = None
            best_len = 0
            for key in seq_key_map:
                key_lc = key.lower()
                if len(key_lc) <= best_len:
                    continue
                if stem_lc.startswith(key_lc) or stem_safe.startswith(key_lc):
                    best_key = key
                    best_len = len(key_lc)
            if best_key is not None:
                return seq_key_map[best_key][0]

        return None

    def index_tracks_raw(
        self,
        search_dirs: Iterable[str | Path],
        patterns: Iterable[str] | str = ("*.npy", "*.h5", "*.csv"),
        src_format: str = "calms21_npy",
        index_filename: str = "index.csv",
        recursive: bool = True,
        multi_sequences_per_file: bool = False,
        group_from: Optional[str] = None,
        group_pattern: Optional[str] = None,
        group_from_path: Optional[Callable[[Path], str]] = None,
        exclude_patterns: Optional[Iterable[str]] = None,
        compute_md5: bool = True,
        *,
        claim: ScanClaim | None = None,
        prune_unsourced: bool = False,
        group_path_pattern: Optional[str] = None,
        group_path_root: Optional[Path] = None,
        sequence_path_pattern: Optional[str] = None,
        findings: FindingLog | None = None,
        other_sources: Callable[[], ScanClaim] | None = None,
        checksum_workers: int = 1,
    ) -> Path:
        """
        Scan for original tracking files and write tracks_raw/index.csv
        Columns: group, sequence, abs_path, src_format, size_bytes, mtime_iso, md5,
        companions

        ``companions`` records the files beside each source that its converter may
        read, with each one's size, modification time and checksum. A change to
        one marks the conversion stale. It is empty for a converter that lists none.

        Args:
            search_dirs: Directories to search for files
            patterns: Glob patterns to match files
            src_format: Source format identifier (e.g., "trex_npz", "calms21_npy"). Must
                name a registered converter: it is resolved here, both so that a
                typo fails with the known formats listed rather than writing an
                index nothing can convert, and because the converter is what says
                how a filename stem names its sequence.
            index_filename: Name of output index file
            recursive: Whether to search recursively
            multi_sequences_per_file: If True (e.g., CalMS files), set 'group' from
                group_from and leave 'sequence' blank
            group_from: For multi_sequences_per_file: 'filename' or 'parent'
            group_pattern: Regex pattern to extract group from sequence name. Must have
                a capturing group.
                Examples:
                    r'^(hex|OCI|OLE)_' -> extracts 'hex', 'OCI', or 'OLE' as group
                    r'^([A-Za-z]+)_'   -> extracts letters before first underscore
                    as group
                Applied AFTER sequence is determined (e.g., after stripping a TREx ID
                suffix like _id0).
                It searches the file stem, never the folders; a pattern that matches
                no file is reported.
            group_path_pattern: Regex searched in each file's path relative to
                *group_path_root*, with ``/`` separators. Its capture groups that match
                something, joined by ``__`` in order, are the group. It reaches folders,
                which ``group_pattern`` does not, and applies in both
                ``multi_sequences_per_file`` modes. A pattern that matches no file is
                reported. Mutually exclusive with ``group_pattern``, ``group_from`` and
                ``group_from_path``.
            group_path_root: The directory the path pattern's paths are relative to.
                Required with ``group_path_pattern``; a scan of a source passes the
                source's path.
            sequence_path_pattern: Regex searched in each file's path relative to
                *group_path_root*, with ``/`` separators, that names the file's sequence
                in place of the converter's rule for its stem. Its capture groups,
                joined by ``__`` in order, are the sequence. A file the pattern misses
                is reported and not indexed, and a match with a capture group that did
                not take part or is empty is refused. ``group_pattern`` then searches
                the sequence the path names. Refused beside
                ``multi_sequences_per_file``, without *group_path_root*, and beside a
                format whose converter merges several files into one sequence, because
                the stem rule of such a format names the sequence of several files.
            findings: Where to report what the scan drops or cannot place. Without one
                the findings are printed on stderr and not kept.
            group_from_path: Derive the group from the raw file's path, for a grouping
                that is a *rule* rather than a substring -- "day 1 is baseline, anything
                else is treatment", a lookup table, a parent directory two levels up.
                ``group_pattern`` can only lift text that is already there, and a
                dataset whose grouping needs a conditional was previously forced to
                patch ``index.csv`` after the fact, which conversion then could not see
                and the next re-index silently undid.

                Called once per discovered file with its :class:`~pathlib.Path`, and
                its return value is used verbatim (an entry name, so it may not
                contain ``/``, ``\\`` or NUL -- ``build_tracks_raw_row`` enforces
                that). Applies in both ``multi_sequences_per_file`` modes and
                supersedes ``group_from`` there. Must be **deterministic**: it feeds
                the entry key, so an unstable answer moves every downstream
                identifier. An exception it raises propagates -- a file the rule
                cannot classify is an error worth seeing, not a silent ``""``.

                Mutually exclusive with ``group_pattern``: two ways to spell one
                answer, silently picking one, is how the two drift apart.
            exclude_patterns: Glob patterns to exclude
            compute_md5: Checksum each source file. **Default True**, because the
                ``tracks_raw`` composition hash is over these checksums,
                so an off-by-default column leaves every sequence's composition
                unestablishable -- which is what it was for every dataset, since
                nothing in the toolkit ever passed True. A digest is carried forward
                from the existing row when the stored path, size and mtime all still
                match, so a re-index re-hashes only what changed. Pass False for a
                corpus too large or too slow to hash and accept an unestablished
                composition: an honest empty, not a wrong value.
            checksum_workers: Threads that read files for their checksums, sources and
                companions together. A throughput setting: it is in no manifest field
                and no identifier, and the rows and digests equal those of one worker.
                Raises ``ValueError`` below 1.
        """
        return self._index_raw(
            kind="tracks",
            search_dirs=search_dirs,
            patterns=patterns,
            src_format=src_format,
            index_filename=index_filename,
            recursive=recursive,
            multi_sequences_per_file=multi_sequences_per_file,
            group_from=group_from,
            group_pattern=group_pattern,
            group_from_path=group_from_path,
            exclude_patterns=exclude_patterns,
            compute_md5=compute_md5,
            claim=claim,
            prune_unsourced=prune_unsourced,
            group_path_pattern=group_path_pattern,
            group_path_root=group_path_root,
            sequence_path_pattern=sequence_path_pattern,
            findings=findings,
            other_sources=other_sources,
            checksum_workers=checksum_workers,
        )

    def _index_raw(
        self,
        *,
        kind: RawKind,
        search_dirs: Iterable[str | Path],
        patterns: Iterable[str] | str,
        src_format: str,
        index_filename: str = "index.csv",
        recursive: bool = True,
        multi_sequences_per_file: bool = False,
        group_from: Optional[str] = None,
        group_pattern: Optional[str] = None,
        group_from_path: Optional[Callable[[Path], str]] = None,
        exclude_patterns: Optional[Iterable[str]] = None,
        compute_md5: bool = True,
        claim: ScanClaim | None = None,
        prune_unsourced: bool = False,
        group_path_pattern: Optional[str] = None,
        group_path_root: Optional[Path] = None,
        sequence_path_pattern: Optional[str] = None,
        findings: FindingLog | None = None,
        other_sources: Callable[[], ScanClaim] | None = None,
        checksum_workers: int = 1,
    ) -> Path:
        """Scan a source root and write its ``<root>/index.csv`` + composition.

        The body shared by :meth:`index_tracks_raw` and :meth:`index_labels_raw`.
        A raw source file has the same columns whichever root it lands in, and
        the scan, row build and md5 carry-forward are identity-free. Only *kind*
        distinguishes a tracks source from a label source: the root the rows are
        written to, the registry that checks *src_format*, and the rule that names
        a file's sequence and lists the files beside it (:meth:`_plan_raw_rows`).

        *other_sources* returns what the dataset's other sources of this kind
        claim. A skipped file whose target one of them claims leaves that source's
        row alone. It is called only when the scan skips a file, because building
        those claims walks the other sources. A scan passes the claim its *claim*
        filters its folder by, so the two agree.

        *checksum_workers* is the threads that read files for their checksums, a
        throughput setting: it enters no manifest field and no identifier, and
        the rows and digests equal those of one worker. The scan plans its rows
        (:meth:`_plan_raw_rows`), checksums them (:meth:`_with_digests`) and
        writes them (:meth:`_commit_raw_rows`).

        Raises:
            ValueError: *checksum_workers* is below 1.
        """
        _require_checksum_workers(checksum_workers)
        plan = self._plan_raw_rows(
            kind=kind,
            search_dirs=search_dirs,
            patterns=patterns,
            src_format=src_format,
            recursive=recursive,
            multi_sequences_per_file=multi_sequences_per_file,
            group_from=group_from,
            group_pattern=group_pattern,
            group_from_path=group_from_path,
            exclude_patterns=exclude_patterns,
            claim=claim,
            group_path_pattern=group_path_pattern,
            group_path_root=group_path_root,
            sequence_path_pattern=sequence_path_pattern,
            findings=findings,
            other_sources=other_sources,
        )
        if kind == "tracks":
            self._refuse_planned_entries_named_twice(
                [plan],
                self.get_root("tracks_raw") / index_filename,
                plan.claim,
                prune_unsourced=prune_unsourced,
                absences=_Absences(self._source_absence),
            )
        rows = self._with_digests(
            plan.rows,
            self.get_root(_RAW_ROOT_FOR_KIND[kind]) / index_filename,
            compute_md5=compute_md5,
            checksum_workers=checksum_workers,
        )
        return self._commit_raw_rows(
            replace(plan, rows=rows),
            index_filename=index_filename,
            prune_unsourced=prune_unsourced,
        )

    def _plan_raw_rows(
        self,
        *,
        kind: RawKind,
        search_dirs: Iterable[str | Path],
        patterns: Iterable[str] | str,
        src_format: str,
        recursive: bool = True,
        multi_sequences_per_file: bool = False,
        group_from: Optional[str] = None,
        group_pattern: Optional[str] = None,
        group_from_path: Optional[Callable[[Path], str]] = None,
        exclude_patterns: Optional[Iterable[str]] = None,
        claim: ScanClaim | None = None,
        group_path_pattern: Optional[str] = None,
        group_path_root: Optional[Path] = None,
        sequence_path_pattern: Optional[str] = None,
        findings: FindingLog | None = None,
        other_sources: Callable[[], ScanClaim] | None = None,
    ) -> _RawScanPlan:
        """Walk a source and plan its rows, reading no file's content and writing nothing.

        Each row has its group, sequence, size, modification time and the
        companions its converter lists, each companion with its size and
        modification time. No row has a checksum. Files the sequence rule or the
        grouping rule misses are reported to *findings* and left out. The plan's
        claim is *claim*, or the claim over the searched directories, widened by
        the files the walk found and the ones it skipped, as the media scan
        widens its own.

        A single-source index and a declared-source scan both plan through here.
        *src_format* is resolved first, and strictly: a tracks format must name a
        registered track converter and a labels format a registered label
        converter (the registries differ, and the label one is not keyed the same
        way), so that a typo is refused with the known formats listed rather than
        writing an index nothing can convert. The converter, for tracks, says
        which files come several per sequence, what names the sequence within a
        stem and which files lie beside a source that it reads; a label file is
        one sequence, named by its stem, and no label converter reads a file
        beside its source.

        This method raises each refusal of one source's arguments or files, before
        any write. The refusal of two files that name one entry compares plans, and
        :meth:`_scan_raw_sources` and :meth:`_index_raw` raise it.

        Raises:
            ValueError: *src_format* names no registered converter,
                *sequence_path_pattern* is not a regular expression, has
                no capture group, is declared beside ``multi_sequences_per_file``
                or over a format whose converter merges several files per
                sequence, is declared without *group_path_root*, or matches a
                file with a capture group that names nothing. Nothing is
                written.
        """
        if kind == "tracks":
            converter = get_track_converter(src_format)
            sequence_from_stem = converter.sequence_from_stem
            companion_files = converter.companion_files
        else:
            sequence_from_stem = label_sequence_from_stem(src_format)
            companion_files = no_companions
        rows: list[TracksRawIndexRow] = []
        # Materialized once: `search_dirs` is an Iterable read both here and by
        # the claim below, so a generator argument left the claim empty.
        search = [user_path(d) for d in search_dirs]
        pat_list = _normalize_patterns(patterns)
        exc_list = _normalize_patterns(exclude_patterns)
        if group_pattern and group_from_path is not None:
            raise ValueError(
                "pass group_pattern or group_from_path, not both -- they are two "
                "spellings of one answer, and silently preferring one is how the "
                "two drift apart. A rule that needs the regex can call it itself."
            )
        if group_path_pattern and (group_pattern or group_from_path is not None):
            raise ValueError(
                "pass group_path_pattern or one of group_pattern and "
                "group_from_path, not both: they are spellings of one answer"
            )
        if group_path_pattern and group_from:
            raise ValueError(
                "pass group_path_pattern or group_from, not both: they are "
                "spellings of one answer"
            )
        if group_path_pattern and group_path_root is None:
            raise ValueError("group_path_pattern needs group_path_root")
        log = findings if findings is not None else FindingLog(kind, "")
        if sequence_path_pattern and multi_sequences_per_file:
            msg = (
                f"sequence_path_pattern {sequence_path_pattern!r} of "
                f"{source_label(log.source)} cannot be declared beside "
                "multi_sequences_per_file: a file of several sequences has no "
                "sequence to name from its path"
            )
            raise ValueError(msg)
        if (
            sequence_path_pattern
            and kind == "tracks"
            and format_merges_per_sequence(src_format)
        ):
            msg = (
                f"sequence_path_pattern {sequence_path_pattern!r} of "
                f"{source_label(log.source)} cannot name the sequences of "
                f"{src_format!r} files under "
                f"{', '.join(str(path) for path in search)}: "
                "its converter merges several files into one sequence, and the "
                "stem rule that names that sequence is not a function of one path"
            )
            raise ValueError(msg)
        group_re = re.compile(group_pattern) if group_pattern else None
        path_re = re.compile(group_path_pattern) if group_path_pattern else None
        path_root = None if group_path_root is None else user_path(group_path_root)
        name_sequence = sequence_rule(
            sequence_from_stem=sequence_from_stem,
            sequence_path_pattern=sequence_path_pattern,
            path_root=path_root,
            source=log.source,
        )
        skipped_listed: list[Path] = []
        files = iter_track_files(
            search,
            pat_list,
            recursive=recursive,
            exclude_patterns=exc_list,
            listed_skipped=skipped_listed,
        )
        for listed in skipped_listed:
            log.report(
                "listed_file_skipped",
                f"{listed} is listed but skipped (a resource fork, an excluded name, "
                "a tracker's generated file or a label series file), so it is not "
                "indexed",
                path=listed,
            )

        sequence_missed: list[Path] = []
        group_missed: list[Path] = []
        for p, st in files:
            # A multi-sequence file leaves the sequence blank: its group names it.
            seq = "" if multi_sequences_per_file else name_sequence(p)
            if seq is None:
                sequence_missed.append(p)
                continue
            grp = group_for_path(
                p,
                sequence_rule=name_sequence,
                multi_sequences_per_file=multi_sequences_per_file,
                group_from=group_from,
                group_re=group_re,
                path_re=path_re,
                path_root=path_root,
                group_from_path=group_from_path,
            )
            if grp is None:
                group_missed.append(p)
                continue
            rows.append(
                build_tracks_raw_row(
                    path=p,
                    stat=st,
                    to_store_path=self.relative_to_root,
                    group=grp,
                    sequence=seq,
                    src_format=src_format,
                    # What a conversion reads is the stored file, which a
                    # symlink's target is, and what lies beside that.
                    companions=companion_records(
                        p.resolve(), companion_files, _unhashed
                    ),
                )
            )

        missed = [*sequence_missed, *group_missed]
        if missed:
            self._report_missed_files(
                log,
                sequence_missed=sequence_missed,
                group_missed=group_missed,
                total=len(files),
                sequence_path_pattern=sequence_path_pattern,
                group_pattern=group_pattern,
                group_path_pattern=group_path_pattern,
                path_root=path_root,
            )

        # iter_track_files already deduped by resolved path and sorted. The walk
        # above is the read-only phase. _commit_raw_rows decides inside the one
        # locked write, which makes the rewrite safe against a concurrent one.
        #
        # **A replace over what the scan claims, not over the file**, the same
        # rule the media scan follows and for the same reasons. It lets one dataset
        # hold two source formats: scanning a trex directory and then a CalMS21 one
        # keeps the rows of both.
        if claim is None:
            claim = _claims_below(search)
        # The same widening the media scan applies, for the same reason: a
        # symlinked raw file records its target, which the directory claim does
        # not cover, and the scan would preserve the row it had just written.
        # A skipped file was walked too, and an earlier scan may have stored it
        # under its target, so its row is claimed the same way and dropped.
        # A target another source claims is that source's row to keep.
        spared = (
            other_sources() if missed and other_sources is not None else ScanClaim()
        )
        claim = claim | self.walked_claim(
            [
                *rows,
                *(
                    {"abs_path": self.relative_to_root(p)}
                    for p in missed
                    if not spared.claims(p.resolve())
                ),
            ]
        )
        return _RawScanPlan(
            kind=kind,
            rows=rows,
            claim=claim,
            source=log.source,
            sequence_path_pattern=sequence_path_pattern,
        )

    def _commit_raw_rows(
        self,
        plan: _RawScanPlan,
        *,
        index_filename: str,
        prune_unsourced: bool,
        scan_claim: ScanClaim | None = None,
        absences: _Absences | None = None,
    ) -> Path:
        """Merge the rows of *plan* under the lock and write.

        The rows come with their digests (:meth:`_with_digests`). The merge replaces
        what the plan's claim covers, parses every merged ``companions`` cell and,
        for tracks, refuses two files of one format that name one entry, then
        writes the index and the compositions. The check runs under the lock and
        covers a writer that landed after the plan's check.

        *scan_claim* is what the whole scan replaces, which is more than this
        pass's claim when the scan has later passes. A row of a later pass's
        claim is not kept, because that pass drops it. Such a row cannot make this
        write refuse. It defaults to the plan's claim.

        Raises:
            RawEntryNamedTwice: Two files of a tracks format that does not merge
                several files into one sequence name one entry. Nothing is
                written.
        """
        target_root = _RAW_ROOT_FOR_KIND[plan.kind]
        out_csv = self.get_root(target_root) / index_filename
        rows = plan.rows
        claim = plan.claim
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        def merge(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
            committed = index_records(base)
            preserved: list[dict[str, object]] = (
                []
                if prune_unsourced
                else [
                    dict(row) for row in committed if not self._row_claimed(row, claim)
                ]
            )
            written = entries_of_rows(rows)
            self.refuse_entry_key_collision(
                written,
                self._entries_beside_tracks_raw_write(written, committed, preserved),
            )
            if plan.kind == "tracks":
                replaced = claim if scan_claim is None else scan_claim
                self._refuse_entries_named_twice(
                    [plan],
                    [row for row in preserved if not self._row_claimed(row, replaced)],
                    absences or _Absences(self._source_absence),
                )
            # Preserved rows come back from the reader as plain mappings, while
            # this pass built typed rows; the frame builder takes either.
            merged: list[dict[str, object] | TracksRawIndexRow] = [*preserved, *rows]
            refuse_malformed_companions(merged)
            frame = _tracks_frame_from_rows(merged)
            return IndexBuild(tracks_raw_index_frame(frame), frame)

        df = write_index_file(out_csv, merge, dataset_dir=self.base_dir)
        # The merged rows, not the scanned ones: the composition writer replaces
        # the per-sequence index, so projecting only what this pass walked would
        # delete the composition row of every sequence it preserved.
        composition_writer: Callable[[list[dict[str, object]]], None] = (
            self._write_tracks_raw_compositions
            if plan.kind == "tracks"
            else self._write_labels_raw_compositions
        )
        composition_writer(df.to_dict("records"))
        print(f"[index_{target_root}] {len(df)} -> {out_csv}")
        return out_csv

    def _refuse_planned_entries_named_twice(
        self,
        plans: Sequence[_RawScanPlan],
        index_path: Path,
        replaced: ScanClaim,
        *,
        prune_unsourced: bool,
        absences: _Absences,
    ) -> None:
        """Refuse a duplicate entry among planned tracks rows, before any pass writes.

        The kept rows are the rows of the index at *index_path* that *replaced*,
        the union of the plans' claims, does not cover, and none under
        *prune_unsourced*, whose first pass keeps no such row. The read is
        advisory: each pass checks again under the lock.

        Raises:
            RawEntryNamedTwice: As :meth:`_refuse_entries_named_twice`.
        """
        kept = (
            []
            if prune_unsourced
            else [
                row
                for row in _read_tracks_raw_index(index_path)
                if not self._row_claimed(row, replaced)
            ]
        )
        self._refuse_entries_named_twice(plans, kept, absences)

    def _refuse_entries_named_twice(
        self,
        plans: Sequence[_RawScanPlan],
        kept: Sequence[Mapping[str, object]],
        absences: _Absences,
    ) -> None:
        """Refuse two files of one tracks format that name one entry.

        Checks the rows of *plans* and the *kept* rows beside them, each format on
        its own. A conversion takes one file of an entry and loses the other. The
        refusal comes before anything is written. A format whose converter
        merges several files per sequence is not checked
        (:func:`format_merges_per_sequence`), and neither is a row with no
        sequence.

        Raises:
            RawEntryNamedTwice: Naming the entry, both files, and for each file
                the source that scanned or claims it.
        """
        found = self._first_entry_named_twice(
            [*(row for plan in plans for row in plan.rows), *kept]
        )
        if found is not None:
            raise self._entry_named_twice(found, plans, absences)

    def _first_entry_named_twice(
        self, rows: Iterable[Mapping[str, object]]
    ) -> EntryNamedTwice | None:
        """The first entry that two files of one non-merging format of *rows* name.

        Each format is checked on its own, in format order, and a format whose
        converter merges several files per sequence is not checked
        (:func:`format_merges_per_sequence`).
        """
        found = self._entries_named_twice(rows, format_merges_per_sequence)
        return found[0][1] if found else None

    def _entries_named_twice(
        self,
        rows: Iterable[Mapping[str, object]],
        merges: Callable[[str], bool],
    ) -> list[tuple[str, EntryNamedTwice]]:
        """Every entry that two files of one non-merging format of *rows* name.

        Each format is checked on its own, in format order, and an entry of a
        format for which *merges* answers true is not checked, because the format
        takes several files per sequence.

        Returns:
            The ``(src_format, entry)`` pairs, ordered by format and entry.
        """
        by_format: dict[str, list[Mapping[str, object]]] = {}
        for row in rows:
            by_format.setdefault(text_cell(row.get("src_format")), []).append(row)
        return [
            (src_format, found)
            for src_format in sorted(by_format)
            for found in entries_named_twice(
                by_format[src_format],
                one_file_per_sequence=not merges(src_format),
                resolve=self.resolved_stored_path,
            )
        ]

    def _row_replaced(
        self,
        row: Mapping[str, object],
        walks: Sequence[SourceFileFilter],
        walked: set[Path],
    ) -> bool:
        """True if a write replaces the row, which names a file its walks cover.

        A file is covered when some *walks* filter accepts its resolved path, or
        when it is one of the *walked* files the write found, which a link
        inside a scope with another name reaches though no filter accepts its
        target's name. A row with no ``abs_path`` is replaced by no write, as in
        :meth:`_row_claimed`.
        """
        stored = str(row.get("abs_path", "") or "").strip()
        if not stored:
            return False
        resolved = self.resolved_stored_path(stored)
        return resolved in walked or any(walk.accepts(resolved) for walk in walks)

    def _refuse_assigned_entries_named_twice(
        self,
        fresh: Sequence[Mapping[str, object]],
        kept: Sequence[Mapping[str, object]],
    ) -> None:
        """Refuse two files of one tracks format that name an entry *fresh* assigns.

        Checks *fresh* and the *kept* rows of the entries *fresh* names, each
        format on its own, and no other entry: a pair of rows elsewhere in the
        index, which an older index or :meth:`adopt_raw_rows` can hold, does not
        refuse an unrelated write.

        Raises:
            RawEntryNamedTwice: Naming the entry and both files.
        """
        assigned = entries_of_rows(fresh)
        found = self._first_entry_named_twice(
            row for row in [*kept, *fresh] if entries_of_rows([row]) <= assigned
        )
        if found is None:
            return
        fresh_files = {self.resolved_stored_path(str(row["abs_path"])) for row in fresh}
        first, second = found.files[0], found.files[1]
        raise RawEntryNamedTwice(
            found.entry,
            (first, second),
            tuple(
                "this write" if file in fresh_files else "the index"
                for file in (first, second)
            ),
        )

    def resolved_stored_path(self, stored: str) -> Path:
        """The file a row's stored ``abs_path`` names, with links followed."""
        return self.resolve_path(stored).resolve()

    def _entry_named_twice(
        self,
        found: EntryNamedTwice,
        plans: Sequence[_RawScanPlan],
        absences: _Absences,
    ) -> RawEntryNamedTwice:
        """The refusal for *found*, naming the source of each of its first two files.

        A file a plan scanned names that plan's source. Any other file is a kept
        row, which names the declared tracks sources that claim it. Those are
        built only when a refusal fires. A row of an absent source is one that the
        scan of that source could not replace, and the message says how to drop it.
        *absences* has what the scan found of the sources it asked, and the
        others are asked here.
        """
        scanned: dict[Path, _RawScanPlan] = {}
        for plan in plans:
            for row in plan.rows:
                if (row["group"], row["sequence"]) == found.entry:
                    scanned.setdefault(self.resolved_stored_path(row["abs_path"]), plan)
        claiming = self.sources_claiming("tracks")
        declared = {source.id: source for source in self.raw_index_sources("tracks")}
        patterns = {
            source.id: source.sequence_path_pattern for source in declared.values()
        }

        def kept_remedy(file: Path) -> str:
            gone = [
                f"the path of source {one!r} {absence.description}"
                for one in claiming(file)
                if (absence := absences.of(declared[one])) is not None
            ]
            if not gone:
                return ""
            return (
                f"The row of {file} is kept, because {' and '.join(gone)}. A share "
                "may not be mounted: scan again once it is back. `mosaic scan "
                "--kind tracks --prune-unsourced` drops every row of that kind "
                "that no present source claims, this one included."
            )

        def describe(file: Path) -> str:
            plan = scanned.get(file)
            if plan is not None:
                return _source_description(plan.source, plan.sequence_path_pattern)
            claimants = claiming(file)
            if not claimants:
                return _source_description("", None)
            return " and ".join(
                _source_description(source, patterns.get(source))
                for source in claimants
            )

        first, second = found.files[0], found.files[1]
        remedies = (kept_remedy(first), kept_remedy(second))
        return RawEntryNamedTwice(
            found.entry,
            (first, second),
            (describe(first), describe(second)),
            remedy=" ".join(remedy for remedy in remedies if remedy),
        )

    def _with_digests(
        self,
        rows: Sequence[TracksRawIndexRow],
        out_csv: Path,
        *,
        compute_md5: bool,
        checksum_workers: int,
    ) -> list[TracksRawIndexRow]:
        """*rows* with the checksum of each source and each companion filled in.

        One :func:`_digests` call covers every source and companion and reads a
        file listed twice once. A digest comes from the index at *out_csv*
        while its file's size and mtime hold. That read is advisory and made
        before the lock, like the media probe phase's caches: a stale entry costs
        a re-hash, never a wrong digest, because every hit is re-validated
        against the file's current size and mtime. A companion is looked up by the
        resolved path of the file beside its source, as a carried digest is keyed.
        A companion that is a symlink takes its target's digest. Rows come back
        in the order given, unchanged when *compute_md5* is off.
        """
        if not compute_md5:
            return list(rows)
        sources = [self.resolve_path(row["abs_path"]).resolve() for row in rows]
        listed = [
            [source.with_name(record.name).resolve() for record in companions_of(row)]
            for source, row in zip(sources, rows, strict=True)
        ]
        digests = _digests(
            [*sources, *(path for paths in listed for path in paths)],
            self._prior_digests(out_csv),
            workers=checksum_workers,
        )
        hashed: list[TracksRawIndexRow] = []
        for row, source, companions in zip(rows, sources, listed, strict=True):
            digested = row.copy()
            digested["md5"] = digests[source]
            digested["companions"] = companions_cell(
                dataclasses.replace(record, md5=digests[path])
                for record, path in zip(companions_of(row), companions, strict=True)
            )
            hashed.append(digested)
        return hashed

    def _filled_raw_digests(
        self,
        rows: pd.DataFrame,
        params: dict[str, object] | None,
        *,
        checksum_workers: int = 1,
    ) -> tuple[pd.DataFrame, list[RawDigests]]:
        """*rows* with the digests of the files whose digest is blank, and the records.

        Hashes the source of each row whose ``md5`` is blank and each companion whose
        digest is blank, in one :func:`_digests` call that reads a file listed twice
        once. A file is hashed only while its size and modification time equal what
        its row records, and a digest is kept only if they still do after the read, so
        a file rewritten before or during its hash gets none. A row whose converter
        or params do not build is not hashed, because its conversion fails it. A row
        with every digest is not read again.

        The result holds each digest in its row and a :class:`RawDigests` record, in
        the order of the stored paths, for each row that got one. The record names
        the tracks variant the row converts into. *rows* is not changed.

        Args:
            rows: Raw index rows, typed or as text.
            params: The conversion's params, which name each row's variant.
            checksum_workers: Threads that read files.

        Returns:
            The rows with the digests set, and one record for each row filled.
        """
        index = str(self.get_root("tracks_raw") / "index.csv")
        variants: dict[tuple[str, int], str | None] = {}
        blanks: list[_BlankDigests] = []
        for label, cells in zip(rows.index, rows.to_dict("records"), strict=True):
            stored = text_cell(cells.get("abs_path"))
            src_format = text_cell(cells.get("src_format"))
            if not stored or not src_format:
                continue
            revision = correction_revision(stored)
            if (src_format, revision) not in variants:
                variants[src_format, revision] = self._row_variant(
                    src_format, params, revision
                )
            variant = variants[src_format, revision]
            if variant is None:
                continue
            try:
                companions = companions_of(cells)
            except ValueError:
                companions = ()
            wants_source = not text_cell(cells.get("md5"))
            if not wants_source and all(record.md5 for record in companions):
                continue
            blanks.append(
                _BlankDigests(
                    label=label,
                    stored=stored,
                    variant=variant,
                    source=self.resolved_stored_path(stored),
                    size=text_cell(cells.get("size_bytes")),
                    mtime=text_cell(cells.get("mtime_iso")),
                    wants_source=wants_source,
                    companions=companions,
                )
            )
        blanks.sort(key=lambda blank: blank.stored)
        to_read = [
            path
            for blank in blanks
            for path in (
                *(
                    [blank.source]
                    if blank.wants_source and blank.unmoved_source()
                    else []
                ),
                *(
                    blank.beside(record)
                    for record in blank.blank_companions()
                    if blank.unmoved_companion(record)
                ),
            )
        ]
        digests = _digests(to_read, {}, workers=checksum_workers) if to_read else {}
        filled = rows.copy()
        records: list[RawDigests] = []
        for blank in blanks:
            source_digest = (
                digests.get(blank.source, "")
                if blank.wants_source and blank.unmoved_source()
                else ""
            )
            hashed = tuple(
                dataclasses.replace(record, md5=digest)
                for record in blank.blank_companions()
                if blank.unmoved_companion(record)
                and (digest := digests.get(blank.beside(record).resolve(), ""))
            )
            if not source_digest and not hashed:
                continue
            try:
                size = int(blank.size)
            except ValueError:
                continue
            records.append(
                RawDigests(
                    index=index,
                    family=TRACKS_RAW_FAMILY.name,
                    run_id=blank.variant,
                    abs_path=blank.stored,
                    size_bytes=size,
                    mtime_iso=blank.mtime,
                    md5=source_digest,
                    companions=hashed,
                )
            )
            if source_digest:
                filled.at[blank.label, "md5"] = source_digest
            found = {record.name: record.md5 for record in hashed}
            if found and "companions" in filled.columns:
                filled.at[blank.label, "companions"] = companions_cell(
                    dataclasses.replace(
                        record, md5=record.md5 or found.get(record.name, "")
                    )
                    for record in blank.companions
                )
        return filled, records

    def _record_raw_digests(
        self, index_path: Path, records: Sequence[RawDigests]
    ) -> pd.DataFrame:
        """Write *records* into the raw index at *index_path* and give its rows.

        Outside an attempt the build applies the records under the index's lock over
        the rows it finds, and the projection ``tracks_raw/sequences.csv`` is
        rewritten from the rows that write returns. In attempt mode the records go to
        the rows file, the index and the projection are left, and the commit applies
        the records and rebuilds the projection. The rows returned are those the
        records give over what this process reads.
        """

        def apply(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
            applied = base
            for record in records:
                applied = apply_raw_digests(applied, record)
            if applied.equals(base):
                return IndexBuild(None, base)
            return IndexBuild(applied, applied, mutations=tuple(records))

        rows = write_index_file(index_path, apply, dataset_dir=self.base_dir)
        if not attempt_mode_active():
            self._write_tracks_raw_compositions(frame_cells(rows))
        return rows

    def _fill_raw_digests(
        self,
        rows: pd.DataFrame,
        params: dict[str, object] | None,
        index_rows: pd.DataFrame,
        *,
        checksum_workers: int = 1,
    ) -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
        """Fill the blank digests of *rows* and compose every entry of the raw index.

        The digests are recorded as :meth:`_record_raw_digests` does. The
        compositions are composed in memory from the raw index's rows with the
        digests applied, so a queued conversion, whose digests wait for the commit,
        and a direct one judge and record the same composition.

        Args:
            rows: The rows that convert.
            params: The conversion's params.
            index_rows: Every row of the raw index, as it was read.
            checksum_workers: Threads that read files.

        Returns:
            *rows* with the digests set, and each entry's composition digest, empty
            for an entry whose composition cannot be established.
        """
        filled, records = self._filled_raw_digests(
            rows, params, checksum_workers=checksum_workers
        )
        held = index_rows
        if records:
            held = self._record_raw_digests(
                self.get_root("tracks_raw") / "index.csv", records
            )
        compositions = tracks_raw_compositions(frame_cells(held))
        return filled, {entry: found.digest for entry, found in compositions.items()}

    @staticmethod
    def _report_missed_files(
        log: FindingLog,
        *,
        sequence_missed: list[Path],
        group_missed: list[Path],
        total: int,
        sequence_path_pattern: str | None,
        group_pattern: str | None,
        group_path_pattern: str | None,
        path_root: Path | None,
    ) -> None:
        """Report the files a scan skipped because a declared pattern missed them.

        The sequence path pattern is reported first, over all *total* files. The
        group pattern is judged over the files the sequence rule named. A file
        the sequence pattern missed is counted once, against that pattern. A
        pattern that missed every file it was asked about is reported as that, and
        only that: the source indexes no file, and each file listed would say the
        same.
        """
        if sequence_missed and sequence_path_pattern is not None:
            _report_pattern_misses(
                log,
                sequence_missed,
                total=total,
                name="sequence_path_pattern",
                pattern=sequence_path_pattern,
                where=f"file paths below {path_root}",
                hint="",
                missed_problem="sequence_path_pattern_missed",
                unmatched_problem="sequence_path_pattern_unmatched",
            )
        if not group_missed:
            return
        named = total - len(sequence_missed)
        if group_path_pattern is not None:
            _report_pattern_misses(
                log,
                group_missed,
                total=named,
                name="group_path_pattern",
                pattern=group_path_pattern,
                where=f"file paths below {path_root}",
                hint="",
                missed_problem="group_pattern_missed",
                unmatched_problem="group_path_pattern_unmatched",
            )
            return
        by_stem = sequence_path_pattern is None
        _report_pattern_misses(
            log,
            group_missed,
            total=named,
            name="group_pattern",
            pattern=group_pattern,
            where="file stems" if by_stem else "sequences",
            hint=(
                " (it searches the file stem, not the folders; "
                "group_path_pattern searches the path below the source)"
                if by_stem
                else ""
            ),
            missed_problem="group_pattern_missed",
            unmatched_problem="group_pattern_unmatched",
        )

    def index_label_series(
        self, source: LabelsScanSource, findings: FindingLog | None = None
    ) -> Path:
        """Index the revisions *source* claims into ``labels_raw/<series>/index.csv``.

        The series sibling of :meth:`index_labels_raw`, and deliberately not built
        on its body. That body derives a ``(group, sequence)`` per file and ends by
        rewriting the per-sequence composition; a revision has neither. A keypoint
        set spans sequences, and even a per-sequence series must stay out of the
        composition, because a composition that moved on every save would block
        every derivative each time an editor was closed.

        **A replace over what the source claims, and nothing else**, the rule every
        scan follows. Rows this dataset's own writer appended sit under no source
        and survive; a claimed revision that has gone leaves.

        Each revision is checked against the digest recorded when it was written.
        A file whose size and modification time have not moved since the last scan
        keeps the digest it had, so a rescan of many unchanged revisions reads
        none of them.

        A listed file that has gone is reported to *findings*, or on stderr when
        none is given.

        Raises:
            ValueError: *source* declares no series.
            LabelSeriesTamperedError: A claimed revision's bytes have changed.
        """
        log = findings if findings is not None else FindingLog("labels", source.id)
        absences = _Absences(self._source_absence)
        plan = self._plan_label_series(source, log, absences)
        if absences.found[source.id] is None and self._went_away(source, log, absences):
            plan = replace(plan, rows=[], claim=ScanClaim())
        return self._commit_label_series(plan)

    def _plan_label_series(
        self, source: LabelsScanSource, log: FindingLog, absences: _Absences
    ) -> _SeriesPlan:
        """The rows that *source* writes to the index of its series.

        A file error of a source that went away gives a plan of nothing.
        """
        absence = absences.of(source)
        try:
            return self._read_label_series(source, log, absence)
        except OSError:
            if absence is not None or not self._went_away(source, log, absences):
                raise
            return self._read_label_series(source, log, absences.found[source.id])

    def _read_label_series(
        self,
        source: LabelsScanSource,
        log: FindingLog,
        absence: SourceAbsence | None,
    ) -> _SeriesPlan:
        """:meth:`_plan_label_series` of a source whose path was already asked."""
        if source.series is None:
            msg = f"labels source {source.id!r} declares no series"
            raise ValueError(msg)
        spec = series_spec(source.series)
        index_path = series_index_path(self, spec.name)

        if absence is not None:
            payloads: list[Path] = []
        elif source.mode == "files":
            payloads = sorted(
                self._source_files(
                    source,
                    log,
                )
            )
        else:
            payloads = self.series_payloads(source)

        carried = carried_series_digests(self, spec.name)
        rows = [
            row_for_revision_file(
                self,
                path,
                series=spec.name,
                source_id=source.id,
                known_digest=carried.get(path.resolve(), ""),
            )
            for path in payloads
        ]
        return _SeriesPlan(
            spec.name, index_path, rows, self._scan_claim(source, absence)
        )

    def series_payloads(self, source: LabelsScanSource) -> list[Path]:
        """The revision payloads that a scan of the label series *source* takes.

        A directory source takes the payload of each ``rev<N>`` folder below it,
        and a ``files`` source each listed file that is there.

        Raises:
            ValueError: *source* declares no series.
        """
        if source.series is None:
            msg = f"labels source {source.id!r} declares no series"
            raise ValueError(msg)
        spec = series_spec(source.series)
        base = self.resolve_source_path(source)
        if source.mode == "files":
            listed = (base / entry for entry in source.files)
            return sorted(path for path in listed if path.exists())
        found = (
            base.rglob(spec.payload_filename)
            if source.recursive
            else base.glob(spec.payload_filename)
        )
        reserved = ReservedFolders(base)
        return sorted(
            path
            for path in found
            if not reserved.contains(path)
            and path.is_file()
            and revision_of(path.parent.name)
        )

    def _commit_label_series(self, plan: _SeriesPlan) -> Path:
        """Merge the rows of *plan* into the index of its series and write it."""
        ensure_series_root(plan.index_path.parent, series_spec(plan.series))

        def merge(base: pd.DataFrame) -> IndexBuild[list[dict[str, object]]]:
            committed = index_records(base)
            preserved = [
                row for row in committed if not self._row_claimed(row, plan.claim)
            ]
            merged: list[dict[str, object]] = [
                *[dict(row) for row in preserved],
                *[dataclasses.asdict(row) for row in plan.rows],
            ]
            return IndexBuild(label_series_frame(merged), merged)

        merged = write_index_file(plan.index_path, merge, dataset_dir=self.base_dir)
        print(f"[index_label_series:{plan.series}] {len(merged)} -> {plan.index_path}")
        return plan.index_path

    def index_labels_raw(
        self,
        search_dirs: Iterable[str | Path],
        patterns: Iterable[str] | str = ("*.csv", "*.npy", "*.pkl"),
        src_format: str = "boris_aggregated_csv",
        index_filename: str = "index.csv",
        recursive: bool = True,
        multi_sequences_per_file: bool = False,
        group_from: Optional[str] = None,
        group_pattern: Optional[str] = None,
        group_from_path: Optional[Callable[[Path], str]] = None,
        exclude_patterns: Optional[Iterable[str]] = None,
        compute_md5: bool = True,
        *,
        claim: ScanClaim | None = None,
        prune_unsourced: bool = False,
        group_path_pattern: Optional[str] = None,
        group_path_root: Optional[Path] = None,
        sequence_path_pattern: Optional[str] = None,
        findings: FindingLog | None = None,
        other_sources: Callable[[], ScanClaim] | None = None,
        checksum_workers: int = 1,
    ) -> Path:
        """Scan for raw label files and write ``labels_raw/index.csv``.

        The label sibling of :meth:`index_tracks_raw`, and the source side of
        converted labels. ``src_format`` must name a registered *label*
        converter (e.g. ``boris_aggregated_csv``), the column a later
        :meth:`convert_all_labels` filters on; it is checked here, because a
        format nothing claims writes an index whose rows that filter then skips
        in silence -- forever, and without ever saying which rows. Only the
        format half of the ``(src_format, label_kind)`` key is checked: the pair
        is what a conversion resolves, and which kind is wanted is not a question
        indexing a source has been asked.

        Files are indexed where they lie and never moved, so a format
        registered as both a track and a label
        converter -- ``calms21_npy`` -- can be indexed into both roots without
        copying; membership is by row, and the two compositions stay independent
        (see :class:`~mosaic.core.pipeline.composition.SourceMember`).

        ``compute_md5`` defaults True for the same reason it does on
        :meth:`index_tracks_raw`: the ``labels_raw`` composition is over these
        checksums, and an empty column leaves it unestablishable.

        ``group_from_path`` is the same seam it is there -- a grouping that is a
        rule rather than a substring -- and carries the same contract.

        ``sequence_path_pattern`` names a file's sequence from its path as it does
        there, in place of its stem.

        ``checksum_workers`` is the threads that read files for their checksums, a
        throughput setting in no manifest field and no identifier: the rows and
        digests equal those of one worker. It raises ``ValueError`` below 1.
        """
        return self._index_raw(
            kind="labels",
            search_dirs=search_dirs,
            patterns=patterns,
            src_format=src_format,
            index_filename=index_filename,
            recursive=recursive,
            multi_sequences_per_file=multi_sequences_per_file,
            group_from=group_from,
            group_pattern=group_pattern,
            group_from_path=group_from_path,
            exclude_patterns=exclude_patterns,
            compute_md5=compute_md5,
            claim=claim,
            prune_unsourced=prune_unsourced,
            group_path_pattern=group_path_pattern,
            group_path_root=group_path_root,
            sequence_path_pattern=sequence_path_pattern,
            findings=findings,
            other_sources=other_sources,
            checksum_workers=checksum_workers,
        )

    def write_tracks_raw_index(
        self,
        scopes: Iterable[TracksRawIndexScope],
        *,
        patterns: Iterable[str] | str = ("*.npy", "*.h5", "*.csv"),
        index_filename: str = "index.csv",
        recursive: bool = True,
        exclude_patterns: Optional[Iterable[str]] = None,
        compute_md5: bool = True,
    ) -> Path:
        """Project explicit raw-track assignments into a valid tracks_raw index.

        Named for the ``tracks_raw`` root it writes, not the ``tracks`` one: the
        converted tables have an index of their own, and a bare
        ``write_tracks_index`` would name the wrong file to anyone who did not
        already know which of the two this was.

        The assignment-driven counterpart to :meth:`index_tracks_raw` and the
        tracks sibling of :meth:`write_media_index`: rather than deriving each
        file's identity from its name, the caller passes one
        :class:`TracksRawIndexScope` per affected (group, sequence) -- its
        tracks_raw subdir and the explicit (group, sequence, src_format). Every
        file the call's walk reaches under a scope directory (it matches
        *patterns* and none of *exclude_patterns*, lies at any depth or only
        directly under the directory per *recursive*, and is outside ``_tracking``,
        ``feature_definitions`` and a label series) is (re)stat-ed and given that
        scope's identity (no ``_fishN`` strip -- the caller owns grouping). An
        existing row is replaced only when its resolved path lies in that set,
        whether or not its file still exists; every other row (other sequences,
        external ``abs_path`` values, and a file below a scope directory that the
        patterns, the excludes or *recursive* leave out) is preserved verbatim.
        The index is written atomically with root-relative ``abs_path``. Tracks
        are unordered, so there is no ``video_order`` densifier.

        Overlapping scope directories are caller error: a file scanned by two
        scopes is written once (first occurrence wins, via the merged dedup).
        Passing no scopes rewrites the index verbatim (idempotent). This is the
        single entry point a future API raw-track-import flow calls -- it owns
        none of these semantics itself.

        A row records the companions that its scope's format lists, as a scan of
        that format does. A sequence's composition then does not depend on which
        writer wrote it. A format with no registered converter lists none. A kept
        row whose ``companions`` cell does not parse refuses the write.

        A write that would leave two files of a format that does not merge files
        into a sequence naming one entry the call assigns, whether the second
        file comes from the call or from a kept row, is refused before anything
        is written. Rows of other entries are not checked.

        Raises:
            RawEntryNamedTwice: Two files of one non-merging format name one
                entry that the call assigns.
        """
        out_csv = self.get_root("tracks_raw") / index_filename
        scope_list = list(scopes)
        pat_list = _normalize_patterns(patterns)
        exc_list = _normalize_patterns(exclude_patterns)
        walks = [
            source_file_filter(
                scope.directory,
                pat_list,
                recursive=recursive,
                exclude_patterns=exc_list,
            )
            for scope in scope_list
        ]

        # --- Scan phase: expensive, read-only, unlocked. ---
        # Stat-ing (and, with compute_md5, hashing) every file under every scope
        # is the slow part, so the lock is taken below for the merge and write
        # only. The rows to preserve are re-read authoritatively there; this read
        # is advisory, and a stale entry costs a re-hash rather than a wrong
        # digest because every hit is re-validated against size and mtime.
        planned: list[TracksRawIndexRow] = []
        for scope in scope_list:
            companion_rule = companion_rule_of(scope.src_format)
            for path, st in iter_track_files(
                [scope.directory],
                pat_list,
                recursive=recursive,
                exclude_patterns=exc_list,
            ):
                planned.append(
                    build_tracks_raw_row(
                        path=path,
                        stat=st,
                        to_store_path=self.relative_to_root,
                        group=scope.group,
                        sequence=scope.sequence,
                        src_format=scope.src_format,
                        companions=companion_records(
                            path.resolve(), companion_rule, _unhashed
                        ),
                    )
                )
        fresh = self._with_digests(
            planned, out_csv, compute_md5=compute_md5, checksum_workers=1
        )

        # --- Commit phase: cheap, and locked. ---
        # Preserve every existing row no scope's walk covers. A filter judges the
        # resolved stored path, so the answer is the same whether abs_path is
        # stored root-relative or absolute, and a row whose file is gone is
        # replaced exactly when a walk would have taken the file. A row for a
        # file the walk just found is replaced too, whatever its name. Read
        # inside the lock: a writer that landed rows while this one scanned wrote
        # exactly the rows this one must preserve.
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        walked = {self.resolved_stored_path(row["abs_path"]) for row in fresh}

        def merge(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
            existing = index_records(base)
            preserved = [
                row for row in existing if not self._row_replaced(row, walks, walked)
            ]
            written = entries_of_rows(fresh)
            self.refuse_entry_key_collision(
                written,
                self._entries_beside_tracks_raw_write(written, existing, preserved),
            )
            self._refuse_assigned_entries_named_twice(fresh, preserved)
            # Merge preserved (string records) + fresh (typed rows). The two are
            # disjoint by resolved path, so the dedup only ever fires
            # fresh-vs-fresh across overlapping scopes (caller error).
            merged = [*preserved, *fresh]
            refuse_malformed_companions(merged)
            frame = _tracks_frame_from_rows(merged).drop_duplicates(subset=["abs_path"])
            return IndexBuild(tracks_raw_index_frame(frame), frame)

        frame = write_index_file(out_csv, merge, dataset_dir=self.base_dir)
        self._write_tracks_raw_compositions(frame.to_dict("records"))
        return out_csv

    def read_tracks_raw_index(
        self, index_filename: str = "index.csv"
    ) -> list[dict[str, str]]:
        """Read the raw-tracks index as string-cell records (empty list if absent).

        The ``tracks_raw`` root, not ``tracks`` -- see
        :meth:`write_tracks_raw_index` for why the name says so.
        """
        return _read_tracks_raw_index(self.get_root("tracks_raw") / index_filename)

    # ----------------------------
    # Convert one original -> standard (T-Rex-like)
    # ----------------------------
    @_under_shared_dataset_lock("convert-tracks")
    def convert_one_track(
        self,
        raw_row: pd.Series,
        params: dict[str, object] | None = None,
        overwrite: bool = False,
        covered: set[tuple[str, str]] | None = None,
        variants: set[str] | None = None,
    ) -> Path:
        """
        Convert a single raw track file (row from tracks_raw/index.csv) to a
        standardized parquet in whatever schema the converter declares.
        Returns path to standardized file, updates tracks/index.csv. Over a row
        whose table is not stored, the table is written and its row replaced.

        *covered* collects the ``(group, sequence)`` entries the file names, and
        *variants* the tracks variant it was converted under. A sequence of a file
        that holds several that fails raises its error after the file's other
        sequences are written, the first such error when several fail. A table whose
        raw row was removed while the file converted gets no row, and its
        ``RawRowRemoved`` error is raised.
        """
        outcome = TrackFileOutcome()
        lost: list[EntryFailure] = []
        raw_row = self._filled_raw_row(raw_row, params)
        try:
            self._convert_track_file_into(
                raw_row, params or {}, overwrite, outcome, store="table"
            )
        finally:
            for note in outcome.notes:
                print(note, file=sys.stderr)
            committer = TableCommitter(self, overwrite=overwrite)
            lost = [
                *self._commit_track_outcome(outcome, covered, variants, committer),
                *committer.flush(),
            ]
        if lost:
            raise lost[0].error
        if outcome.entry_failures:
            raise outcome.entry_failures[0][1].error
        assert outcome.path is not None
        return outcome.path

    def _filled_raw_row(
        self, raw_row: pd.Series, params: dict[str, object] | None
    ) -> pd.Series:
        """*raw_row* with the digests that its row of the raw index lacks.

        The digests are recorded in the raw index as a conversion of many rows
        records them. A row that the index does not hold is filled in the copy that is
        returned.
        """
        one = pd.DataFrame([raw_row.to_dict()])
        filled, records = self._filled_raw_digests(one, params)
        raw_index = self.get_root("tracks_raw") / "index.csv"
        if records and index_present(raw_index):
            _ = self._record_raw_digests(raw_index, records)
        return filled.iloc[0]

    def convert_track_file(
        self,
        raw_row: pd.Series,
        params: dict[str, object],
        overwrite: bool,
        facts: ConversionFacts | None = None,
        scope: Scope | None = None,
        execution_id: str | None = None,
    ) -> TrackFileOutcome:
        """Convert one raw file and return what it produced, writing no index row.

        The unit of work that :meth:`convert_all_tracks` hands a worker. The tables
        are written under staging names and come back with their row drafts, for
        the process that owns the index to publish. A file that fails comes back as the
        outcome's ``failure``, beside the entries and tables it produced before it
        failed. A sequence that fails in a file that holds several does not fail the
        file: the outcome's ``entry_failures`` records it and the file's other
        sequences convert. A schema refusal (``TrackSchemaError``) raises, because it
        is the answer the caller asked for. *scope*, when given, narrows a file that
        holds several sequences to those it selects. The tables are staged under
        names that carry *execution_id*, the attempt that publishes them, so that
        another attempt's sweep leaves them; a call outside an attempt names none.
        """
        outcome = TrackFileOutcome()
        try:
            self._convert_track_file_into(
                raw_row,
                params,
                overwrite,
                outcome,
                facts,
                scope,
                execution_id,
                store=None if facts is None else facts.store,
            )
        except TrackSchemaError:
            raise
        except Exception as exc:
            path = str(raw_row.get("abs_path"))
            group, sequence = raw_row_cells(raw_row)
            outcome.failure = _file_failure(
                outcome.covered[-1]
                if outcome.covered
                else (group, sequence)
                if sequence
                else None,
                path,
                exc,
            )
            outcome.warning = f"[WARN] convert failed for {path}: {exc}"
        return outcome

    def _commit_track_outcome(
        self,
        outcome: TrackFileOutcome,
        covered: set[tuple[str, str]] | None,
        variants: set[str] | None,
        committer: TableCommitter,
        current: set[tuple[str, str]] | None = None,
        written: set[tuple[str, str]] | None = None,
    ) -> list[EntryFailure]:
        """Record *outcome*'s variant, add its tables to *committer*, and fill the sets.

        The variant is written here because a worker only names it
        (:attr:`TrackFileOutcome.variant_record`). *current* collects the entries
        the file skipped as already current, and *written* those it wrote a table
        for.

        The caller flushes the committer when it has added the last outcome.

        Returns:
            The failures of the tables that were gone when a batch was published.
        """
        if outcome.variant_record is not None:
            self.record_tracks_variant(outcome.variant_record)
        if covered is not None:
            covered.update(outcome.covered)
        if current is not None:
            current.update(outcome.current)
        if written is not None:
            written.update(
                (str(staged.row.group), str(staged.row.sequence))
                for staged in outcome.tables
            )
        if variants is not None and outcome.variant:
            variants.add(outcome.variant)
        return committer.add(outcome.tables)

    def _convert_track_file_into(
        self,
        raw_row: pd.Series,
        params: dict[str, object],
        overwrite: bool,
        outcome: TrackFileOutcome,
        facts: ConversionFacts | None = None,
        scope: Scope | None = None,
        execution_id: str | None = None,
        *,
        store: TrackStorage | None,
    ) -> None:
        """Convert one raw file, filling *outcome* as it goes.

        *store* is the storage asked for the tables, ``None`` to keep what the row
        of each entry says.

        The entries, the variant and the row drafts are in *outcome* when this
        raises. A caller keeps what the file had produced before the failure.
        A sequence of a file that expands to several that fails, other than by a
        ``TrackSchemaError``, is recorded in ``outcome.entry_failures`` and the loop
        goes on to the next. A ``TrackSchemaError``, a failure of
        ``enumerate_sequences`` and a failure of a file that names its sequence
        raise. *scope*, when given, leaves out the sequences of such a file that it
        does not select: they are neither converted nor covered.
        """
        policy = group_policy(params.get("group_from"))
        src_format = str(raw_row["src_format"])
        src_path = self.resolve_path(raw_row["abs_path"])

        converter = get_track_converter(src_format)
        conv_params = self._converter_params(converter, params, src_format)
        # Asked of the converter rather than of the manifest. A dataset-level
        # ``standard_format`` was the wrong altitude: one dataset legitimately
        # holds tables from several converters, and only the converter knows
        # what shape it emits. It also let the name the table was *validated*
        # against differ from the one its index row *recorded*.
        std_fmt = converter.output_schema
        # Minted and recorded once per recipe, not per entry, and carried onto
        # every row this call writes. Also names the directory the tables live in
        # and described in its params.json, so a variant is explicable from disk.
        record = track_variant_record(
            converter,
            conv_params,
            correction=correction_revision(str(raw_row["abs_path"])),
        )
        variant = record.run_id
        outcome.variant = variant
        outcome.variant_record = record
        producer = converter_op(src_format)

        # Where to place standardized file: one directory per tracks variant,
        # holding <group>__<seq>.parquet. Two recipes for one sequence no longer
        # collide, which is what the exists()/overwrite skips below used to hide.
        variant_root = tracks_variant_root(self.get_root("tracks"), variant)

        # Both identities read once, here, and used by every branch below. The
        # row comes off a bare pandas ``Series``, so a blank cell is a float NaN
        # and each ``str()`` of it would mint the word "nan" -- once into a
        # filename, once into an index row, and the two need not even agree.
        group_value, seq_value = raw_row_cells(raw_row)
        source_md5 = text_cell(raw_row.get("md5", ""))

        # If sequence missing/blank and the format can hold several, expand this
        # file into multiple per-sequence outputs
        if (not seq_value) and converter.enumerable:
            # The file's frame count, asked when the first table is staged and
            # shared by every sequence after it.
            frames_asked = False
            file_frames_read: int | None = None
            for listed in _listed_sequences(
                converter, src_path, group_value, policy, scope
            ):
                canon_seq = listed.sequence
                canon_group_infile = listed.infile_group
                out_group_canon = listed.group
                outcome.covered.append((out_group_canon, canon_seq))
                # The output path: make_entry_key does the safe-name encoding.
                entry_key = make_entry_key(out_group_canon, canon_seq)
                try:
                    out_path = variant_root / f"{entry_key}.parquet"
                    out_path.parent.mkdir(parents=True, exist_ok=True)

                    # Respect overwrite flag when a table already exists, here or
                    # in a linked dataset, unless the sources moved under it (see
                    # ``_conversion_is_current``).
                    done, storage = self._conversion_storage(
                        variant,
                        (out_group_canon, canon_seq),
                        overwrite=overwrite,
                        store=store,
                        facts=facts,
                    )
                    if done is not None:
                        outcome.current.append((out_group_canon, canon_seq))
                        continue

                    replaced = self._replaced_table(
                        storage,
                        facts,
                        variant,
                        (out_group_canon, canon_seq),
                        out_path,
                        outcome.notes,
                    )
                    # The media the table is timed and bounded against, read before
                    # the rate or a bound.
                    judged = None if facts is None else facts.for_storage(storage)
                    media = self._conversion_media(judged, (out_group_canon, canon_seq))
                    # Which entry to produce. It is passed beside the params and not
                    # merged into them. The sequence name cannot reach a digest.
                    division = self.division_facts([(out_group_canon, canon_seq)]).get(
                        (out_group_canon, canon_seq)
                    )
                    hints = placed_hints(
                        EntryHints(
                            group=canon_group_infile,
                            sequence=canon_seq,
                            fps=self._conversion_fps(
                                converter, (out_group_canon, canon_seq)
                            ),
                        ),
                        division,
                    )
                    output = self._converted_output(
                        storage,
                        converter,
                        conv_params,
                        hints,
                        raw_row=raw_row,
                        src_path=src_path,
                        entry=(out_group_canon, canon_seq),
                        source=f"{src_path}::{canon_seq}",
                        bounds=functools.partial(
                            self._conversion_bounds,
                            (out_group_canon, canon_seq),
                            division,
                            std_fmt,
                            judged,
                        ),
                        out_path=out_path,
                        execution_id=execution_id,
                    )
                    if not frames_asked:
                        file_frames_read, note = _frames_read_and_note(
                            converter, src_path
                        )
                        frames_asked = True
                        if note:
                            outcome.notes.append(note)

                    # The file-level grouping hint the old row kept as 'collection'
                    # is not recorded: it had no reader anywhere, and it stays
                    # recoverable from tracks_raw/index.csv through source_abs_path.
                    outcome.tables.append(
                        StagedTrackTable(
                            staged=output.staged,
                            replaced=replaced,
                            row=TracksRowDraft(
                                run_id=variant,
                                group=out_group_canon,
                                sequence=canon_seq,
                                out_path=out_path,
                                producer=producer,
                                std_format=std_fmt,
                                n_rows=output.n_rows,
                                source=src_path,
                                source_md5=source_md5,
                                consumed_source_roots=("tracks_raw",),
                                carries_tracklets=converter.tracklets(conv_params),
                                camera="",
                                table_digest=output.table_digest,
                                output_digest=output.output_digest,
                                measured=output.measured,
                                converter_origin=track_converter_origin(src_format),
                                frames_read=file_frames_read,
                                records_media=bool(media),
                                media_composition=media or None,
                                first_frame=_recorded_first_frame(division),
                                consumed_composition=self._consumed_composition(
                                    facts,
                                    (out_group_canon, canon_seq),
                                    [raw_row.to_dict()],
                                ),
                            ),
                        )
                    )
                except TrackSchemaError:
                    raise
                except Exception as exc:
                    # One sequence failing leaves the file's others to convert.
                    # It staged nothing and publishes nothing.
                    outcome.entry_failures.append(
                        (
                            (out_group_canon, canon_seq),
                            EntryFailure.capture(entry_key, exc),
                        )
                    )

            outcome.path = self.get_root("tracks") / "index.csv"
            return

        # Normal single-sequence path (default). The safe names are not
        # computed here any more: make_entry_key derives them for the filename,
        # and the index stores the raw identity plus nothing derivable from it.
        outcome.covered.append((group_value, seq_value))
        rel_name = f"{make_entry_key(group_value, seq_value)}.parquet"
        out_path = variant_root / rel_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        done, storage = self._conversion_storage(
            variant,
            (group_value, seq_value),
            overwrite=overwrite,
            store=store,
            facts=facts,
        )
        if done is not None:
            outcome.current.append((group_value, seq_value))
            outcome.path = done.path
            return

        replaced = self._replaced_table(
            storage,
            facts,
            variant,
            (group_value, seq_value),
            out_path,
            outcome.notes,
        )
        # The media the table is timed and bounded against, read before the rate
        # or a bound.
        judged = None if facts is None else facts.for_storage(storage)
        media = self._conversion_media(judged, (group_value, seq_value))
        # Which entry to produce. The hints always win: the caller knows the
        # authoritative entry. (The old dict merged them with ``setdefault``
        # here and with direct assignment in the branch above, so a
        # user-supplied ``params["group"]`` won in one path and lost in the
        # other -- one of the reasons entry identity does not belong in params.)
        division = self.division_facts([(group_value, seq_value)]).get(
            (group_value, seq_value)
        )
        hints = placed_hints(
            EntryHints(
                group=group_value,
                sequence=seq_value,
                fps=self._conversion_fps(converter, (group_value, seq_value)),
            ),
            division,
        )
        output = self._converted_output(
            storage,
            converter,
            conv_params,
            hints,
            raw_row=raw_row,
            src_path=src_path,
            entry=(group_value, seq_value),
            source=str(src_path),
            bounds=functools.partial(
                self._conversion_bounds,
                (group_value, seq_value),
                division,
                std_fmt,
                judged,
            ),
            out_path=out_path,
            execution_id=execution_id,
        )
        frames_read, note = _frames_read_and_note(converter, src_path)
        if note:
            outcome.notes.append(note)

        # The same two values the filename above was built from. Reading the row
        # a second time here is what let the table and its index row disagree:
        # a blank group reached one as "" and the other as "nan".
        outcome.tables.append(
            StagedTrackTable(
                staged=output.staged,
                replaced=replaced,
                row=TracksRowDraft(
                    run_id=variant,
                    group=group_value,
                    sequence=seq_value,
                    out_path=out_path,
                    producer=producer,
                    std_format=std_fmt,
                    n_rows=output.n_rows,
                    source=src_path,
                    source_md5=source_md5,
                    consumed_source_roots=("tracks_raw",),
                    carries_tracklets=converter.tracklets(conv_params),
                    camera="",
                    table_digest=output.table_digest,
                    output_digest=output.output_digest,
                    measured=output.measured,
                    converter_origin=track_converter_origin(src_format),
                    frames_read=frames_read,
                    records_media=bool(media),
                    media_composition=media or None,
                    first_frame=_recorded_first_frame(division),
                    consumed_composition=self._consumed_composition(
                        facts, (group_value, seq_value), [raw_row.to_dict()]
                    ),
                ),
            )
        )
        outcome.path = out_path

    def list_converters(self) -> Dict[str, type[TrackConverter[TrackConvertParams]]]:
        """Return registered raw->standard track converters."""
        ensure_track_converters_registered()
        return dict(TRACK_CONVERTERS)

    def record_tracks_variant(self, record: TrackVariantRecord) -> None:
        """Write the record of a tracks variant beside the tables it names.

        Recorded in ``tracks/<run_id>/params.json``, with the revision of the
        promoted correction that the variant converts when it is one. Idempotent, so
        a variant is described once however many sequences it covers. The write is an
        index write: call it from the thread of the job that owns the index, never
        from a pool worker.
        """
        _ = write_tracks_variant(
            self.get_root("tracks"),
            record.run_id,
            record.op,
            record.version,
            record.params_identity,
            correction=record.correction,
        )

    def track_conversion_variant(
        self,
        source_format: str,
        params: Mapping[str, object] | None = None,
        *,
        correction: int = 0,
    ) -> str:
        """Name the tracks variant a conversion of *source_format* would write.

        The identity :meth:`convert_all_tracks` mints for one format, computed
        without writing anything, so a planner can name the variant before the
        conversion runs.

        Args:
            source_format: The registered track converter's ``src_format``.
            params: Converter overrides, as :meth:`convert_all_tracks` takes
                them. ``fallback_fps`` is the dataset's ``fps_default``.
            correction: The promoted correction revision, ``0`` for an upload.

        Returns:
            The tracks variant identifier.

        Raises:
            ValueError: *source_format* names no registered converter.
        """
        converter = get_track_converter(source_format)
        conv_params = self._converter_params(
            converter, dict(params or {}), source_format
        )
        return _track_variant_id(converter, conv_params, correction)

    def _converter_params(
        self,
        converter: TrackConverter[Any],
        overrides: Optional[Mapping[str, Any]],
        src_format: str = "",
    ) -> TrackConvertParams:
        """Build a converter's typed params from user overrides.

        Two resolutions happen here, both *before* the values can be hashed,
        which is the same rule that holds for upstream references:

        - ``fallback_fps`` is the dataset's ``fps_default``, for a converter that
          declares it, so the value recorded in identity is the one the dataset
          gave. The entry's measured media rate is not a param
          (:meth:`measured_entry_fps`), and an explicit ``fps`` outranks both.
        - Entry identity (``group`` / ``sequence``) and the caller-side
          ``group_from`` policy are dropped: they travel as ``EntryHints`` or
          are resolved by the caller, and neither belongs in a recipe.

        Unknown keys raise rather than being ignored, because ``Params`` forbids
        extras. On a single-format dataset that is what you want -- silently
        dropping ``neck_idx`` produced a wrong heading. On a mixed-format one,
        pass ``params_by_format`` so each converter sees only its own keys.
        """
        merged = dict(overrides or {})
        if src_format and isinstance(merged.get("params_by_format"), dict):
            by_format: dict = merged.pop("params_by_format")
            merged = {**merged, **dict(by_format.get(src_format, {}))}
        else:
            merged.pop("params_by_format", None)
        for dropped in ("group", "sequence", "group_from"):
            merged.pop(dropped, None)

        params_cls = type(converter).Params
        if "fallback_fps" in params_cls.model_fields and "fallback_fps" not in merged:
            fps_default = self.meta_float("fps_default")
            if fps_default is not None:
                merged["fallback_fps"] = float(fps_default)
        # The old dict spelled the same thing two ways; accept the legacy key
        # rather than silently ignoring it, then let the model reject anything
        # genuinely unrecognized.
        if "fps_default" in merged:
            merged.setdefault("fps", float(merged["fps_default"]))
            merged.pop("fps_default")
        return params_cls.from_overrides(merged)

    def list_schemas(self) -> Dict[str, TrackSchema]:
        """Return registered track schemas."""
        return registered_track_schemas()

    # ----------------------------
    # Bulk convert
    # ----------------------------
    @_under_shared_dataset_lock("convert-tracks")
    def convert_all_tracks(
        self,
        params: Optional[dict[str, object]] = None,
        overwrite: bool = False,
        merge_per_sequence: Optional[bool] = None,
        group_from: Optional[str] = None,
        *,
        store: TrackStorage | None = None,
        source_format: str | None = None,
        scope: Scope | None = None,
        progress: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
        on_failure: Callable[[str, BaseException], None] | None = None,
        parallel: ParallelSettings | None = None,
        on_resources: ResourceReporter | None = None,
        execution_id: str | None = None,
        on_entry_rowed: Callable[[str], None] | None = None,
        on_expected: Callable[[Sequence[Entry], Mapping[str, Sequence[Entry]]], None]
        | None = None,
        after_commit: AfterCommit | None = None,
    ) -> ConversionOutcome:
        """
        Convert all raw track files (from tracks_raw/index.csv) to standard T-Rex-like parquet files.

        An entry whose table is not stored is measured in a scratch file, and its
        row alone is written. Such a table is converted again from the raw files at
        each read, so they must stay reachable. ``resample-tracks``,
        ``assign-arenas``, ``assign-identities`` and label conversions that place
        events by time need a stored one.

        A format whose files come several per sequence -- TRex writes one .npz per
        individual -- declares ``merges_per_sequence`` on its converter, and those
        files are concatenated on the union of their columns into one parquet per
        (group, sequence). Every other format gets one table per file. The
        declaration is the converter's, so a format added later does not need this
        method edited, and a mixed-format index merges what merges without the
        rest turning it off.

        Args:
            params: Extra parameters to pass to converters. ``params_by_format`` maps a
                format to the overrides of that format alone, and reaches every
                format, whether or not it merges per sequence.
            overwrite: If True, overwrite existing output files.
            merge_per_sequence: If None (the default), ask each format's converter:
                merge the groups whose format declares ``merges_per_sequence`` and
                convert the rest one file at a time. If True, merge every group whatever
                its converter declares -- the merge reads nothing about the format, so
                this is how a dataset whose files happen to come several per sequence
                says so without the converter claiming it everywhere. If False, merge
                nothing. A group with a blank sequence is never merged: it names no
                entry to merge into, and its file holds several sequences instead.
            group_from: Controls which *group* ends up in the standardized output &
                index:
                - 'filename' (default): use the raw file-level group from
                  tracks_raw/index.csv (e.g., 'calms21_task1_test') where the scan
                  recorded one, and the group from inside the source file otherwise. The
                  scan records one only when the source declares a grouping rule.
                - 'infile' : use the group from inside the source file (e.g.,
                  'annotator-id_0').
                Any other value is refused. If None, defaults to 'filename', as label
                conversion does, so one file feeding both roots names each entry
                alike.
            store: Whether the tables are written. ``"table"`` writes them.
                ``"source"`` writes none and keeps a table that is already stored
                and current. It refuses files that merge into one sequence and a
                file that holds several sequences, with a
                :class:`~mosaic.core.pipeline.conversion_output.SourceConversionRefused`.
                None keeps what the row of each entry says, and stores a new
                entry. With ``overwrite`` every entry is made again in that
                storage. Any other value is refused.
            source_format: Convert only the raw rows of this ``src_format``. None
                converts every row. A format with no row raises ``ValueError``.
            scope: Convert only the entries it selects, read against the raw sources
                and not the media index: its ``groups`` and ``sequences`` name the
                entries the raw files hold. A row that names its sequence converts
                when the scope selects it, and a file that names none converts the
                sequences of it that the scope selects. None converts every entry,
                and a scope that selects no entry of the raw sources raises
                :class:`~mosaic.core.pipeline.ops.ScopeRefused`, a ``ValueError``.
                A camera-addressed scope raises it too.
            progress: Called as ``progress(done, total)`` with the raw rows handled so
                far.
            cancel_check: Called before each raw row or merged sequence. It stops the
                conversion by raising.
            on_failure: Called as ``on_failure(key, exc)`` from inside the ``except``
                block that caught the failure, where a caller can record the traceback.
                *key* is the path of each raw file that failed and the entry key of each
                sequence that failed in a file that holds several, and of each entry
                that two files of a format that converts one file per entry name.
                That entry converts neither file, and the other entries convert.
            parallel: How many raw files, or merged sequences, are converted at once.
                None converts them in turn. A worker writes the tables, and this process
                writes the index rows, reports each failure and the progress, and runs
                *cancel_check*, all in the order of the raw index, so the tables, the
                index and the outcome do not depend on the worker count.
            on_resources: Where the workers and the memory they used are recorded.
            execution_id: The attempt that runs the conversion. Its workers stage
                their tables under names that carry it, and the sweep at the start
                leaves the staged tables of another attempt that is still running.
                A conversion outside an attempt names none, and its sweep removes
                every staged table that no attempt owns.
            on_entry_rowed: Called with the entry key of each table as it is handed
                to the committer that writes its row, in the order of the raw index.
            on_expected: Called once, as ``on_expected(entries, corrections)``, before
                any table is written. *entries* are the sorted entries the raw rows
                name, those of a file that names no sequence listed by its
                converter, as its conversion lists them. A file whose listing
                fails names none, and fails under its path. *corrections* maps the
                variant of each promoted correction to the sorted entries that
                correction covers.
            after_commit: Registers a step to run once the attempt's own commit
                ends ``finished``
                (:meth:`~mosaic.core.pipeline.job.JobContext.after_commit`). In
                attempt mode a conversion that keeps no table over a stored one
                removes the old file in such a step, and without it the file
                stays.
        """
        from mosaic.core.pipeline.ops import ScopeRefused

        if refusal := camera_scope_refusal("convert-tracks", scope, "refuses"):
            raise ScopeRefused(refusal)
        raw_idx = self.get_root("tracks_raw") / "index.csv"
        if not index_present(raw_idx):
            raise FileNotFoundError(
                "tracks_raw/index.csv not found; run index_tracks_raw first."
            )
        try:
            # Through the typed reader, not a bare read: a blank ``group`` cell
            # has to arrive as "" rather than as the float NaN whose ``str()``
            # is the word "nan", which is truthy and would reach a filename.
            raw_rows = load_tracks_raw_index_frame(raw_idx)
        except pd.errors.EmptyDataError:
            raise ValueError(
                f"tracks_raw/index.csv is empty or malformed: {raw_idx}\n"
                "This usually means index_tracks_raw() found no matching files.\n"
                "Check your search_dirs and patterns parameters."
            )
        df = raw_rows
        if source_format is not None:
            df = df[[text_cell(fmt) == source_format for fmt in df["src_format"]]]
            if df.empty:
                msg = (
                    f"No rows in tracks_raw/index.csv with src_format="
                    f"{source_format!r}. Scan the dataset's track sources first."
                )
                raise ValueError(msg)

        group_from = group_policy(group_from)
        store = asked_storage(store)

        df = _converting_rows(df)
        if scope is not None:
            # A row with a blank sequence holds several. The conversion reads it
            # when *scope* can select an entry of its group, and keeps the
            # entries *scope* selects.
            selected = scope.selecting()
            df = df[
                [
                    selected((group, sequence))
                    if sequence
                    else unnamed_file_selected(scope, text_cell(fmt), group, group_from)
                    for group, sequence, fmt in zip(
                        df["group"], df["sequence"], df["src_format"], strict=True
                    )
                ]
            ]
        total = int(len(df))
        handled = 0
        stated, corrections = self._stated_track_entries(df, params, group_from, scope)

        def advance(count: int) -> None:
            nonlocal handled
            handled += count
            if progress is not None:
                progress(handled, total)

        # Which formats merge per (group, sequence), asked of each converter
        # rather than of the index as a whole.
        #
        # The old default was "every row in the index is trex_npz", so one row of
        # any other format turned merging off for the trex ones too -- and the
        # per-individual files it then converted one at a time all named the same
        # (group, sequence) output, so the first landed and the rest were skipped
        # as already written.
        # A blank src_format names no converter, so it is not a format that could
        # merge. Dropped here rather than left to fall out of `dropna`, which no
        # longer sees it now that the reader spells a blank cell "".
        present: set[str] = {
            name
            for name in (text_cell(fmt) for fmt in df["src_format"].unique())
            if name
        }
        merging: set[str]
        if merge_per_sequence is None:
            merging = {fmt for fmt in present if format_merges_per_sequence(fmt)}
        elif merge_per_sequence:
            merging = present
        else:
            merging = set()

        # Sequences that raised, so the return value can say so. A refusal under
        # ``strict_schema`` never lands here: it propagates, because it is the
        # answer the caller asked for rather than a mishap to survive.
        failures: list[ConversionFailure] = []

        # Every entry the raw sources name, filled as the conversions finish. What
        # is indexed but absent from this is an old spelling -- see
        # ``_warn_superseded_entries``.
        covered: set[tuple[str, str]] = set()
        current: set[tuple[str, str]] = set()
        written: set[tuple[str, str]] = set()
        minted: set[str] = set()
        # The keys of the covered entries that did not convert, so that the count
        # of converted entries leaves them out while ``covered`` keeps naming them.
        unconverted: set[str] = set()
        # The raw files that converted, or were found done, without a failure of
        # the whole file.
        read: set[str] = set()

        # A format that takes one file per entry cannot convert two files of one
        # entry: the first would convert and the second read as current. The
        # entry fails whole, naming every file, and the other entries convert.
        refusals = self._entries_named_twice(
            df.to_dict("records"), lambda src_format: src_format in merging
        )
        if refusals:
            refused = {(*found.entry, src_format) for src_format, found in refusals}
            keep = [
                (group, sequence, src_format) not in refused or revision != 0
                for group, sequence, src_format, revision in zip(
                    df["group"],
                    df["sequence"],
                    df["src_format"],
                    df[_CORRECTION_COL],
                    strict=True,
                )
            ]
            advance(len(df) - sum(keep))
            df = df[keep]
        for src_format, found in refusals:
            refusal = _conversion_entry_named_twice(src_format, found)
            key = make_entry_key(*found.entry)
            print(f"[WARN] convert failed for entry {key}: {refusal}", file=sys.stderr)
            failures.append(
                ConversionFailure(key=key, error=str(refusal), entry=found.entry)
            )
            covered.add(found.entry)
            unconverted.add(key)
            if on_failure is not None:
                try:
                    raise refusal
                except ValueError as raised:
                    on_failure(key, raised)

        settings = parallel or ParallelSettings()
        works: dict[int, _TrackWork] = {}
        replaced: list[ReplacedTable] = []
        committer = TableCommitter(
            self,
            overwrite=overwrite,
            on_entry_rowed=on_entry_rowed,
            on_expected=None
            if on_expected is None
            else lambda entries: on_expected(entries, corrections),
            on_replaced=self._on_replaced_tables(replaced, after_commit),
        )
        # The rows that convert get the digests they lack, and every entry's
        # composition is composed from the rows with them. Currency is judged and
        # each table's source recorded against that composition, which the
        # projection file holds only after the commit of a queued conversion.
        # A request for no table that no read could make is refused from the
        # params and the listings alone, before the raw index gets a digest.
        if store == "source":
            self._refuse_request_for_no_table(df, merging, group_from, scope)
        df, compositions = self._fill_raw_digests(
            df, params, raw_rows, checksum_workers=settings.workers
        )
        # Files that a run killed before this one left staged are no table of any
        # row, and a worker of this run stages under names of its own. The same
        # goes for the temporary files of a write that a kill cut short.
        variant_ids = self._conversion_variant_ids(df, params)
        for variant_id in variant_ids:
            variant_root = tracks_variant_root(self.get_root("tracks"), variant_id)
            _ = sweep_staged(variant_root, self.base_dir, execution_id)
            _ = sweep_atomic_temps(variant_root, self.base_dir, execution_id)
        named = {
            (text_cell(group), text_cell(sequence))
            for group, sequence in zip(df["group"], df["sequence"], strict=True)
        }
        # A file that names no sequence holds entries its converter names, so
        # every entry the media index lists is read for it, beside the named ones.
        facts = self.conversion_facts(
            variant_ids,
            compositions,
            bounded_entries={entry for entry in named if entry[1]},
            bounded_listed=any(not sequence for _, sequence in named),
            store=store,
        )
        # Before the pool starts, so that a refusal leaves no row and no table,
        # and so that a manifest that older code refuses is in place before the
        # first row that older code would misread.
        measures, unlisted, found_in_files = self._check_source_storage(
            df, merging, params, group_from, overwrite, facts, scope
        )
        if measures or any(
            isinstance(table, ConvertedOnRead) and not table.link
            for of_entry in facts.tables.values()
            for table in of_entry.values()
        ):
            self.declare_source_tracks()
        facts = self._with_media_of(facts, found_in_files)
        df = df.drop(index=[label for label, _, _, _ in unlisted])
        for _, entry, path, failure in unlisted:
            print(f"[WARN] convert failed for {path}: {failure.error}", file=sys.stderr)
            failures.append(
                ConversionFailure(
                    key=failure.key,
                    error=str(failure.error),
                    entry=entry,
                    source=str(self.resolve_path(path)),
                )
            )
            covered.add(entry)
            unconverted.add(make_entry_key(*entry))
            if on_failure is not None:
                failure.record(on_failure)
            advance(1)

        def report_lost(lost: EntryFailure) -> None:
            """Report a table that was gone when it was published, as a failure."""
            print(f"[WARN] {lost.error}", file=sys.stderr)
            failures.append(ConversionFailure(key=lost.key, error=str(lost.error)))
            unconverted.add(lost.key)
            if on_failure is not None:
                lost.record(on_failure)

        def emit(item: tuple[_TrackWork, TrackFileOutcome | Exception]) -> None:
            work, result = item
            if isinstance(result, Exception):
                # A refusal under ``strict_schema``, or a failure that no file's
                # own handler took: the run ends here, after every file before it.
                raise result
            for lost in self._commit_track_outcome(
                result, covered, minted, committer, current, written
            ):
                report_lost(lost)
            for note in result.notes:
                print(note, file=sys.stderr)
            for entry, failure in result.entry_failures:
                print(
                    f"[WARN] convert failed for {work.path}, entry "
                    f"{failure.key}: {failure.error}",
                    file=sys.stderr,
                )
                failures.append(
                    ConversionFailure(
                        key=failure.key,
                        error=str(failure.error),
                        entry=entry,
                        source=str(self.resolve_path(work.path)),
                    )
                )
                unconverted.add(make_entry_key(*entry))
                if on_failure is not None:
                    failure.record(on_failure)
            if result.failure is None:
                read.add(work.path)
            else:
                print(result.warning, file=sys.stderr)
                failures.append(
                    ConversionFailure(
                        key=result.failure.key,
                        error=str(result.failure.error),
                        entry=result.failed_entry,
                        source=str(self.resolve_path(work.path)),
                    )
                )
                if result.failed_entry is not None:
                    unconverted.add(make_entry_key(*result.failed_entry))
                if on_failure is not None:
                    result.failure.record(on_failure)
            advance(work.size)

        ordered = OrderedResults[tuple[_TrackWork, TrackFileOutcome | Exception]](emit)

        def on_result(index: int, result: TrackFileOutcome) -> None:
            ordered.put(index, (works.pop(index), result))

        def on_error(index: int, exc: Exception) -> None:
            ordered.put(index, (works.pop(index), exc))

        pool = EntryPool[int, TrackFileOutcome].for_settings(
            settings,
            on_result=on_result,
            on_error=on_error,
            on_resources=on_resources,
            cancel_check=cancel_check,
        )
        ref = dataset_ref(self, settings.mode)
        committer.expect(stated)
        try:
            for index, work in enumerate(
                self._track_conversion_work(
                    df,
                    merging,
                    params,
                    group_from,
                    overwrite,
                    ref,
                    facts,
                    scope,
                    execution_id,
                )
            ):
                if cancel_check is not None:
                    cancel_check()
                works[index] = work
                pool.submit(index, work.fn, *work.args)
            pool.finish()
            for lost in committer.flush():
                report_lost(lost)
        except BaseException:
            # A table a worker finished is published with its row.
            pool.settle()
            for _, result in ordered.held():
                if not isinstance(result, Exception):
                    for lost in self._commit_track_outcome(
                        result, covered, minted, committer, current, written
                    ):
                        report_lost(lost)
            for lost in committer.flush():
                report_lost(lost)
            if replaced and not attempt_mode_active():
                print(
                    f"[WARN] kept {len(replaced)} replaced tracks table(s), since "
                    f"the conversion ended early. {_REPLACED_TABLES_STAY}",
                    file=sys.stderr,
                )
            raise
        finally:
            pool.close()

        # Once, after the last flush. A run that ended early removes nothing.
        if replaced and not attempt_mode_active():
            self._remove_replaced_tables(replaced)

        if scope is None:
            self._warn_superseded_entries(
                covered,
                present,
                raw_rows,
                unread=_unnamed_files(df) - read,
                left_out=_unnamed_files(raw_rows) - _unnamed_files(df),
            )
        elif not covered and not failures:
            of_format = "" if source_format is None else f" of format {source_format}"
            from mosaic.core.pipeline.ops import ScopeRefused

            msg = (
                f"The scope names no entry{of_format} in tracks_raw/index.csv: "
                f"{scope.model_dump(exclude_none=True)}."
            )
            raise ScopeRefused(msg)
        outcome = ConversionOutcome(
            converted=sum(
                1 for entry in covered if make_entry_key(*entry) not in unconverted
            ),
            failures=tuple(failures),
            variants=tuple(sorted(minted)),
            current=sum(
                1
                for entry in current - written
                if entry in covered and make_entry_key(*entry) not in unconverted
            ),
        )
        if failures and merging:
            names = ", ".join(sorted(failure.key for failure in failures))
            print(
                f"[convert-tracks] converted {outcome.converted} sequence(s); "
                f"{outcome.failed} failed: {names}",
                file=sys.stderr,
            )
        return outcome

    def _refuse_request_for_no_table(
        self,
        df: pd.DataFrame,
        merging: set[str],
        group_from: str,
        scope: Scope | None,
    ) -> None:
        """Refuse converting the rows of *df* with no table where no read could.

        A merge is refused whatever the rows of the index say, and so is a raw
        file of an enumerable format that lists several sequences. A file that
        cannot be listed is left to its own conversion.

        Raises:
            SourceConversionRefused: If either is so.
        """
        merged = [
            (text_cell(fmt), raw_row_cells(row))
            for (_, row), fmt in zip(df.iterrows(), df["src_format"], strict=True)
            if text_cell(fmt) in merging
        ]
        if merged:
            raise SourceConversionRefused(
                merge_refusal(
                    (fmt for fmt, _ in merged),
                    (entry for _, entry in merged if entry[1]),
                )
            )
        selected = None if scope is None else scope.selecting()
        several: dict[Path, list[Entry]] = {}
        for _, row in df.iterrows():
            converter_format = text_cell(row["src_format"])
            group, sequence = raw_row_cells(row)
            try:
                converter = get_track_converter(converter_format)
                if not converter.enumerable:
                    continue
                path = self.resolve_path(row["abs_path"])
                listed = _listed_sequences(converter, path, group, group_from, None)
            except Exception:
                # Converting the file reports the failure.
                continue
            entries = (
                [(group, sequence)]
                if sequence
                else [
                    each.entry
                    for each in listed
                    if selected is None or selected(each.entry)
                ]
            )
            if len(listed) > 1 and entries:
                several.setdefault(path, []).extend(entries)
        if several:
            raise SourceConversionRefused(
                several_sequences_refusal(
                    several, (entry for found in several.values() for entry in found)
                )
            )

    def _check_source_storage(
        self,
        df: pd.DataFrame,
        merging: set[str],
        params: dict[str, object] | None,
        group_from: str,
        overwrite: bool,
        facts: ConversionFacts,
        scope: Scope | None,
    ) -> tuple[bool, list[tuple[Hashable, Entry, str, EntryFailure]], set[Entry]]:
        """What the conversion of *df* would keep no table for, before it runs.

        A raw file of an enumerable format is listed when an entry of it would be
        measured, and every one when no table is asked for. With no storage asked
        for, an entry is measured only over a row that keeps no table and is not
        done, so a variant without such a row lists nothing. A table that is
        converted when it is read is made from a file of one sequence, without a
        merge. A request for no table is refused for both before this
        (:meth:`_refuse_request_for_no_table`).

        Returns:
            Whether an entry would be measured; the rows that cannot be, because
            their file cannot be listed, each with its label in *df*, its entry,
            its raw path as stored and the failure; and the entries that would be
            measured from rows that name no sequence, which only this names.

        Raises:
            SourceConversionRefused: If a file of which an entry would be
                measured holds several sequences, or an entry that would be
                measured is merged from several files.
        """
        asked = facts.store == "source"
        measures = False
        unlisted: list[tuple[Hashable, Entry, str, EntryFailure]] = []
        several: dict[Path, list[Entry]] = {}
        merged: list[tuple[str, Entry]] = []
        unnamed: set[Entry] = set()
        if facts.store == "table":
            return measures, unlisted, unnamed

        def measured(variant: str, entry: Entry) -> bool:
            done, storage = self._conversion_storage(
                variant, entry, overwrite=overwrite, store=facts.store, facts=facts
            )
            return done is None and storage == "source"

        # The variants of which a row that keeps no table is not done.
        remaining = {
            variant
            for entry, of_entry in facts.tables.items()
            for variant, table in of_entry.items()
            if isinstance(table, ConvertedOnRead) and measured(variant, entry)
        }
        if not asked and not remaining:
            return measures, unlisted, unnamed

        for label, row in df.iterrows():
            src_format = text_cell(row["src_format"])
            group, sequence = raw_row_cells(row)
            variant = self._row_variant(src_format, params, int(row[_CORRECTION_COL]))
            if variant is None or not (asked or variant in remaining):
                continue
            if src_format in merging and sequence:
                if measured(variant, (group, sequence)):
                    merged.append((src_format, (group, sequence)))
                continue
            converter = get_track_converter(src_format)
            if not converter.enumerable:
                if measured(variant, (group, sequence)):
                    measures = True
                    if not sequence:
                        unnamed.add((group, sequence))
                continue
            if sequence and not asked and not measured(variant, (group, sequence)):
                continue
            path = str(row["abs_path"])
            try:
                listed = _listed_sequences(
                    converter, self.resolve_path(path), group, group_from, None
                )
            except Exception as error:
                # A file that names no sequence fails under its path when it is
                # converted, and an entry that is done does not fail.
                if sequence and measured(variant, (group, sequence)):
                    entry = (group, sequence)
                    failure = _file_failure(entry, path, error)
                    unlisted.append((label, entry, path, failure))
                continue
            if sequence:
                entries = [(group, sequence)]
            else:
                selected = None if scope is None else scope.selecting()
                entries = [
                    each.entry
                    for each in listed
                    if selected is None or selected(each.entry)
                ]
            found = [measured(variant, entry) for entry in entries]
            if len(listed) > 1 and any(found):
                several.setdefault(self.resolve_path(path), []).extend(
                    entry
                    for entry, wanted in zip(entries, found, strict=True)
                    if wanted
                )
            elif any(found):
                measures = True
                if not sequence:
                    unnamed.update(
                        entry
                        for entry, wanted in zip(entries, found, strict=True)
                        if wanted
                    )
        if merged:
            raise SourceConversionRefused(
                merge_refusal(
                    (fmt for fmt, _ in merged), (entry for _, entry in merged)
                )
            )
        if several:
            raise SourceConversionRefused(
                several_sequences_refusal(
                    several, (entry for found in several.values() for entry in found)
                )
            )
        return measures, unlisted, unnamed

    def _with_media_of(
        self, facts: ConversionFacts, entries: set[Entry]
    ) -> ConversionFacts:
        """*facts* with the media of those *entries* that they hold none for.

        A table that is not kept is checked against the media that a read of its
        row finds (:meth:`_media_extents`). The facts looked up the entries that
        the raw index names, and not those that only a listed file names.
        """
        wanted = sorted(entries - facts.extents.keys())
        if not wanted:
            return facts
        extents = self._media_extents(wanted)
        media = media_compositions_for(self, extents)
        return dataclasses.replace(
            facts,
            listed_extents=extents,
            listed_media={entry: found for entry, found in media.items() if found},
        )

    def _stated_track_entries(
        self,
        df: pd.DataFrame,
        params: dict[str, object] | None,
        group_from: str,
        scope: Scope | None,
    ) -> tuple[set[Entry], dict[str, list[Entry]]]:
        """The entries that converting the raw rows of *df* produces, before it runs.

        A row that names its sequence names its entry. A file that names none and
        whose converter enumerates sequences is listed by the listing its
        conversion uses (:func:`_listed_sequences`). The two cannot differ. A
        file whose listing fails, and a row of another kind that names no
        sequence, name no entry.

        Returns:
            Every entry, and for the variant of each promoted correction the sorted
            entries that correction covers.
        """
        stated: set[Entry] = set()
        corrections: dict[str, set[Entry]] = {}
        for _, row in df.iterrows():
            group, sequence = raw_row_cells(row)
            found: list[Entry] = []
            if sequence:
                found.append((group, sequence))
            else:
                src_format = text_cell(row["src_format"])
                try:
                    converter = get_track_converter(src_format)
                    if converter.enumerable:
                        listed = _listed_sequences(
                            converter,
                            self.resolve_path(row["abs_path"]),
                            group,
                            group_from,
                            scope,
                        )
                        found.extend(each.entry for each in listed)
                except Exception:
                    # Converting the file reports the failure under its path.
                    continue
            stated.update(found)
            revision = int(row[_CORRECTION_COL])
            if revision:
                variant = self._row_variant(
                    text_cell(row["src_format"]), params, revision
                )
                if variant is not None:
                    corrections.setdefault(variant, set()).update(found)
        return stated, {
            variant: sorted(entries) for variant, entries in corrections.items()
        }

    def conversion_facts(
        self,
        variant_ids: set[str],
        compositions: Mapping[tuple[str, str], str] | None = None,
        bounded_entries: Iterable[tuple[str, str]] = (),
        bounded_listed: bool = True,
        store: TrackStorage | None = None,
    ) -> ConversionFacts:
        """Read, once, what the tracks index and the raw sources say of *variant_ids*.

        The facts that ``_located_table`` and ``_conversion_is_current`` would
        otherwise read for each entry: the table each row of the variants names,
        the composition it records, and what the raw source of each such entry
        holds now. The rows are those of :func:`tracks_rows`, linked ones
        included.

        *compositions* is what the raw source of each entry holds now, as a
        conversion composed it from the digests it filled. It stands for every
        entry it names. Without it the facts compose what ``tracks_raw/index.csv``
        holds, read through the verified view, for the entries that have a row,
        which is all a caller that fills no digest can know.

        In a variant with a row that keeps no table, rows are also compared with
        ``tracks_raw/index.csv``, which holds by then the digests that a
        conversion filled
        (:func:`~mosaic.core.pipeline.tracks_index.changed_rows`).

        *bounded_entries* are entries whose indexed media the facts read, for the
        bounds of their tables (:meth:`_media_extents`), and *bounded_listed* adds
        every entry that the media index lists under its own group and sequence.
        A file that names no sequence needs them, since its converter names the
        entries. The media composition of each entry read is read here too, once,
        so that a table records the media it was timed and bounded against
        whatever a re-probe changes while the run converts.

        *store* is the storage that the run asks for. Only a run that asks for
        ``source`` can replace a stored table with a row that keeps none, so the
        files that it could replace are read for that run alone.
        """
        index = tracks_rows(self)
        recorded: dict[tuple[str, str], dict[str, str]] = {}
        tables: dict[tuple[str, str], dict[str, TableReference | None]] = {}
        held = rows_with_tables(
            index.loc[index["run_id"].isin(variant_ids)],
            "run_id",
            "group",
            "sequence",
            "consumed_composition",
            "producer",
            "storage",
            "source_abs_path",
            "source_md5",
            "source_companions",
            "output_digest",
        )
        records = index_records(held)
        latest: dict[tuple[str, str, str], dict[str, str]] = {}
        for record, table in zip(records, row_tables(self, records), strict=True):
            latest[record["run_id"], record["group"], record["sequence"]] = record
            entry = (record["group"], record["sequence"])
            run_id = record["run_id"]
            # A later row of an entry replaces an earlier one, as the last row
            # of the entry answered before.
            recorded.setdefault(entry, {})[run_id] = text_cell(
                record["consumed_composition"]
            )
            tables.setdefault(entry, {})[run_id] = table if table.is_file() else None
        replaceable: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
        for record in latest.values() if store == "source" else ():
            own = not record[LINK_ID_COLUMN]
            if own and not is_source_row(record) and record["output_digest"]:
                entry = (record["group"], record["sequence"])
                replaceable.setdefault(entry, {})[record["run_id"]] = (
                    record["abs_path"],
                    record["output_digest"],
                )
        entries = sorted(recorded)
        if compositions is None:
            cells = consumed_compositions_for(
                self, [(entry, ("tracks_raw",)) for entry in entries]
            )
            current = dict(zip(entries, cells, strict=True))
        else:
            current = dict(compositions)
        extents = self._media_extents(bounded_entries, listed=bounded_listed)
        raw_rows = (
            self._raw_track_rows()
            if any(record["storage"] for record in latest.values())
            else None
        )
        changed: dict[tuple[str, str], set[str]] = {}
        for record in changed_rows(self, list(latest.values()), raw_rows):
            entry = (record["group"], record["sequence"])
            changed.setdefault(entry, set()).add(record["run_id"])
        drifted: dict[tuple[str, str], set[str]] = {}
        for variant in sorted(variant_ids):
            for entry in media_drift(self, index[index["run_id"] == variant]):
                drifted.setdefault(entry, set()).add(variant)
        return ConversionFacts(
            variants=frozenset(variant_ids),
            recorded=recorded,
            current=current,
            tables=tables,
            extents=extents,
            media={
                entry: composition
                for entry, composition in media_compositions_for(self, extents).items()
                if composition
            },
            drifted={entry: frozenset(found) for entry, found in drifted.items()},
            changed={entry: frozenset(found) for entry, found in changed.items()},
            replaceable=replaceable,
            store=store,
        )

    def _media_extents(
        self, entries: Iterable[tuple[str, str]], *, listed: bool = False
    ) -> dict[tuple[str, str], _MediaExtent]:
        """Read, from the media index alone, what the clips of *entries* record.

        The index is read once and no video is opened. An entry is found as
        :meth:`match_media_rows` finds it. One without indexed media, or whose
        match is ambiguous, is left out, and so is every entry when the dataset
        has no media index.

        Args:
            entries: The entries to read.
            listed: Also read every entry that the index lists under its own
                group and sequence.
        """
        try:
            df = self._load_media_index()
        except (FileNotFoundError, KeyError):
            return {}
        exact = {
            (str(group), str(sequence)): rows
            for (group, sequence), rows in df.groupby(["group", "sequence"])
        }
        wanted = sorted({*entries, *(exact if listed else ())})
        found: dict[tuple[str, str], _MediaExtent] = {}
        for entry in wanted:
            rows = exact.get(entry)
            if rows is None:
                try:
                    rows = self._matched_media_rows(df, entry[0], entry[1], None)
                except (FileNotFoundError, MediaProbeError):
                    continue
            found[entry] = _media_extent(rows)
        return found

    def _conversion_bounds(
        self,
        entry: tuple[str, str],
        division: OrderFacts | None,
        schema: str,
        facts: ConversionFacts | None,
    ) -> ConversionBounds:
        """The bounds that a converted table of *entry* must lie within.

        A division keeps its division record's frame count with no tolerance. A
        member of a continuous group without division facts has no frame bound,
        and a standalone entry has its clips' recorded frames with their
        tolerance. The body center is bounded for every entry whose *schema* is in
        image pixels. The media comes from *facts* when the run read it, and from
        the media index otherwise.
        """
        extent = (
            self._media_extents([entry]).get(entry)
            if facts is None
            else facts.extents.get(entry)
        )
        return self._bounds_of(entry, division, schema, extent)

    def _bounds_of(
        self,
        entry: tuple[str, str],
        division: OrderFacts | None,
        schema: str,
        extent: _MediaExtent | None,
    ) -> ConversionBounds:
        """The bounds of :meth:`_conversion_bounds` over the *extent* of the media."""
        if division is not None:
            frames = (
                None
                if division.frame_count is None
                else FrameBound(division.frame_count, division=True)
            )
        elif self.recording_kind(entry[0]) == "divided" or extent is None:
            frames = None
        else:
            frames = extent.frames
        if extent is None or schema_space(schema) != "image_px":
            return ConversionBounds(frames)
        return ConversionBounds(frames, extent.width, extent.height)

    def _raw_track_rows(self) -> pd.DataFrame | None:
        """The rows of ``tracks_raw/index.csv``, ``None`` when it holds none to read."""
        if not self.has_root("tracks_raw"):
            return None
        raw_idx = self.get_root("tracks_raw") / "index.csv"
        if not index_present(raw_idx):
            return None
        try:
            return load_tracks_raw_index_frame(raw_idx)
        except pd.errors.EmptyDataError:
            return None

    def track_conversion_rows(self, source_format: str) -> list[pd.Series]:
        """The raw tracks rows that a conversion of *source_format* reads.

        A promoted correction converts into a variant of its own and is left out.
        """
        rows = self._raw_track_rows()
        if rows is None:
            return []
        return [
            row
            for _, row in rows.iterrows()
            if text_cell(row["src_format"]) == source_format
            and not correction_revision(str(row["abs_path"]))
        ]

    def track_conversion_sources(self, source_format: str) -> TrackConversionSources:
        """Name what converting the raw rows of *source_format* produces.

        Reads ``tracks_raw/index.csv`` alone and no raw file. A row that names a
        sequence yields its entry (:func:`raw_row_cells`), and a row that names
        none is listed as a file. A promoted correction converts into a variant
        of its own and is left out. A dataset with no raw index, or no row of the
        format, names nothing.
        """
        entries: set[tuple[str, str]] = set()
        cells: list[str] = []
        groups: list[str] = []
        digests: list[str] = []
        for row in self.track_conversion_rows(source_format):
            group, sequence = raw_row_cells(row)
            if sequence:
                entries.add((group, sequence))
            else:
                cells.append(str(row["abs_path"]))
                groups.append(group)
                digests.append(text_cell(row.get("md5", "")))
        files = resolve_raw_files(self, cells)
        file_groups = dict(zip(files, groups, strict=True))
        file_digests = dict(zip(files, digests, strict=True))
        return TrackConversionSources(
            frozenset(entries), tuple(files), file_groups, file_digests
        )

    def nameable_entries(self) -> set[Entry]:
        """Return every entry that a tag or a saved selection may name.

        The entries of the tracks index and of the media index
        (:meth:`recording_entries`), and the entries that the raw tracks index
        names before any conversion: a row with a sequence, whatever its format.
        A raw row and a converted entry of one key are one entry. A promoted
        correction names none, and a file that names no sequence adds none until
        it is converted (:meth:`unnamed_raw_track_files` lists those).

        The inventory, the plan and execution keep reading the converted entries
        alone (``entry_universe``), so a nameable entry may have no tracks table.
        """
        entries = self.recording_entries()
        rows = self._raw_track_rows()
        if rows is None:
            return entries
        for _, row in rows.iterrows():
            if correction_revision(str(row["abs_path"])):
                continue
            group, sequence = raw_row_cells(row)
            if sequence:
                entries.add((group, sequence))
        return entries

    def unnamed_raw_track_files(self) -> tuple[Path, ...]:
        """Return the scanned raw tracks files whose rows name no sequence, sorted.

        Their entries are listed by the converter once it reads them, so no tag or
        selection can name one before the conversion. A promoted correction is
        left out.
        """
        rows = self._raw_track_rows()
        if rows is None:
            return ()
        cells = [
            str(row["abs_path"])
            for _, row in rows.iterrows()
            if not correction_revision(str(row["abs_path"]))
            and not raw_row_cells(row)[1]
        ]
        return tuple(sorted(resolve_raw_files(self, cells)))

    def unnamed_raw_files_note(self, shown: int = 3) -> str:
        """Say that scanned files name no sequence yet and must be converted first.

        The sentence that a refusal of an entry appends, so that a user who
        scanned a file holding several sequences learns why none of its entries
        can be named. Empty when every scanned file names its sequence.

        Args:
            shown: How many files to name before ``and N more``.
        """
        files = self.unnamed_raw_track_files()
        if not files:
            return ""
        listed = ", ".join(file.name for file in files[:shown])
        left = len(files) - shown
        more = f" and {left} more" if left > 0 else ""
        many = len(files) != 1
        return (
            f"{len(files)} scanned tracks file{'s' if many else ''} ({listed}{more}) "
            f"name{'' if many else 's'} no sequence before conversion. Convert "
            f"{'them' if many else 'it'} first, and name the entries then"
        )

    def _conversion_variant_ids(
        self,
        df: pd.DataFrame,
        params: dict[str, object] | None,
    ) -> set[str]:
        """The tracks variants that converting the raw rows of *df* writes into.

        Named without writing anything, so that the staged files of an earlier run
        can be removed before a worker stages one. A row whose converter or params
        do not build names none, and fails when its file is converted.
        """
        corrections = {
            (text_cell(fmt), correction_revision(str(path)))
            for fmt, path in zip(df["src_format"], df["abs_path"])
        }
        pairs = {(fmt, 0) for fmt, _ in corrections} | corrections
        ids: set[str] = set()
        for fmt, correction in pairs:
            variant = self._row_variant(fmt, params, correction)
            if variant is not None:
                ids.add(variant)
        return ids

    def _row_variant(
        self, src_format: str, params: dict[str, object] | None, correction: int
    ) -> str | None:
        """The tracks variant that converting a raw row of *src_format* writes into.

        ``None`` when the row's converter or params do not build: the conversion
        fails that row, and it names no variant.
        """
        if not src_format:
            return None
        try:
            converter = get_track_converter(src_format)
            named = self._converter_params(converter, params, src_format)
            return _track_variant_id(converter, named, correction)
        except Exception:
            return None

    def _track_conversion_work(
        self,
        df: pd.DataFrame,
        merging: set[str],
        params: dict[str, object] | None,
        group_from: str,
        overwrite: bool,
        ref: Dataset | str,
        facts: ConversionFacts,
        scope: Scope | None,
        execution_id: str | None,
    ) -> Iterator[_TrackWork]:
        """Yield the calls that convert the raw rows of *df*, in the order they run.

        *df* holds the rows that convert (:func:`_converting_rows`). One call per
        raw file, except that the files of a format that merges per sequence are one
        call per ``(group, sequence)``. A generator, so that the planning of a
        sequence happens as the pool takes it. Each call carries the *facts* of the
        entry its raw row names, or all of them for a row that names no sequence,
        which a converter expands into entries of its own.
        """

        def file_work(row: pd.Series) -> _TrackWork:
            call_params = dict(params) if params else {}
            call_params["group_from"] = group_from
            group, sequence = raw_row_cells(row)
            return _TrackWork(
                size=1,
                path=str(row.get("abs_path")),
                fn=_convert_track_file_in_worker,
                args=(
                    ref,
                    row,
                    call_params,
                    overwrite,
                    facts if not sequence else facts.restricted_to([(group, sequence)]),
                    scope,
                    execution_id,
                ),
            )

        if not merging:
            # Nothing in this index merges: one table per raw file.
            for _, row in df.iterrows():
                yield file_work(row)
            return

        # The schema is *not* read here. This loop groups by ``src_format``, so
        # one call can span converters, and a single value chosen up front would
        # label one converter's tables with another's schema. It is read from
        # each group's own converter, beside the variant it mints.

        # Merge per (group, sequence, src_format, revision): a correction and its
        # upload are two groups.
        groupby_cols = [*_RAW_ENTRY_COLUMNS, _CORRECTION_COL]
        # Read once for every entry a merge may write, under either group cell.
        divisions = self.division_facts(
            {(text_cell(g), text_cell(q)) for g, q in zip(df["group"], df["sequence"])}
        )

        for keys, group_df in df.groupby(groupby_cols):
            group, sequence, src_format, correction = keys

            # Nothing to merge here: either this format's files come one per
            # sequence, or these rows name no sequence to merge them into -- a
            # blank sequence means the file holds several, which is
            # convert_one_track's expansion rather than this loop's concat.
            if src_format not in merging or not sequence:
                for _, row in group_df.iterrows():
                    yield file_work(row)
                continue

            job = TrackMergeJob(
                group=group,
                sequence=sequence,
                src_format=src_format,
                correction=int(correction),
                division=divisions.get((text_cell(group), text_cell(sequence))),
                rows=group_df,
            )
            yield _TrackWork(
                size=int(len(group_df)),
                path=str(self.resolve_path(group_df.iloc[0]["abs_path"])),
                fn=_convert_track_merge_in_worker,
                args=(
                    ref,
                    job,
                    params,
                    overwrite,
                    facts.restricted_to([(text_cell(group), text_cell(sequence))]),
                    execution_id,
                ),
            )

    def convert_track_merge(
        self,
        job: TrackMergeJob,
        params: dict[str, object] | None,
        overwrite: bool,
        facts: ConversionFacts | None = None,
        execution_id: str | None = None,
    ) -> TrackFileOutcome:
        """Merge one sequence's files into one table, writing no index row.

        The merging unit of work that :meth:`convert_all_tracks` hands a worker,
        returning what :meth:`convert_track_file` returns. The files are
        concatenated on the union of their columns. A file that fails to convert,
        or files that cannot be merged, skip the sequence and come back as the
        outcome's ``failure``.
        """
        outcome = TrackFileOutcome()
        group, sequence, src_format = job.group, job.sequence, job.src_format
        group_df = job.rows
        first_row = group_df.iloc[0]

        # Determine output path early so we can honor overwrite=False without
        # re-loading and merging every NPZ. The variant has to be minted first,
        # because it names the directory the path is in -- so the skip below is
        # asking "does *this recipe* already have this table", where before it
        # asked the weaker "does any recipe". Naming it is cheap and writes
        # nothing, and `convert_one_track` already names it above both of its
        # skips. The caller that owns the index writes the variant's record.
        converter = get_track_converter(src_format)
        conv_params = self._converter_params(converter, params, src_format)
        record = track_variant_record(converter, conv_params, correction=job.correction)
        variant = record.run_id
        outcome.variant = variant
        outcome.variant_record = record

        outcome.covered.append((text_cell(group), text_cell(sequence)))
        variant_root = tracks_variant_root(self.get_root("tracks"), variant)
        out_path = variant_root / f"{make_entry_key(group, sequence)}.parquet"
        outcome.path = out_path
        entry = (text_cell(group), text_cell(sequence))
        done, storage = self._conversion_storage(
            variant,
            entry,
            overwrite=overwrite,
            store=None if facts is None else facts.store,
            facts=facts,
        )
        if done is not None:
            outcome.current.append(entry)
            outcome.path = done.path
            return outcome
        if storage == "source":
            # A read converts one raw file without the merge, whose columns are
            # sorted, so it would not give this table.
            refusal = (
                f"entry {entry_token(*entry)!r} merges the files of its sequence, "
                "and a table that is converted when it is read is made from one "
                f"file without a merge. {STORE_TABLE_REMEDY}"
            )
            try:
                raise SourceConversionRefused(refusal)
            except SourceConversionRefused as error:
                outcome.failure = _file_failure(
                    entry, self.resolve_path(first_row["abs_path"]), error
                )
                outcome.warning = f"[WARN] convert failed: {error}"
            return outcome

        media = self._conversion_media(facts, entry)
        hints = placed_hints(
            EntryHints(
                group=text_cell(group),
                sequence=text_cell(sequence),
                fps=self._conversion_fps(
                    converter, (text_cell(group), text_cell(sequence))
                ),
            ),
            job.division,
        )

        dfs: list[pd.DataFrame] = []
        for _, row in group_df.iterrows():
            src_path = self.resolve_path(row["abs_path"])
            try:
                input_path = converter.input_file(
                    src_path,
                    conv_params,
                    text_cell(row.get("md5", "")),
                    self._root_lookup(),
                )
                df_std = converter.convert(input_path, conv_params, hints)
            except TrackSchemaError:
                # The caller asked for strict validation, so this is an answer
                # rather than a mishap. Warning and skipping would report
                # success over a dataset quietly missing this sequence.
                raise
            except Exception as e:
                outcome.failure = _file_failure(
                    (text_cell(group), text_cell(sequence)), src_path, e
                )
                outcome.warning = (
                    f"[WARN] convert failed for {src_path}: {e}; "
                    f"skipping sequence ({group}, {sequence})"
                )
                return outcome
            dfs.append(df_std)

        merged_entry = (text_cell(group), text_cell(sequence))
        try:
            merged_df = placed_conversion(
                merge_on_column_union(
                    dfs, source=f"entry {entry_token(*merged_entry)!r}"
                ),
                hints,
                merged_entry,
                f"{group}/{sequence} (merged)",
                self._conversion_bounds(
                    merged_entry, job.division, converter.output_schema, facts
                ),
            )
        except ValueError as e:
            outcome.failure = _file_failure(
                merged_entry, self.resolve_path(first_row["abs_path"]), e
            )
            outcome.warning = f"[WARN] convert failed for ({group}, {sequence}): {e}"
            return outcome
        _, _schema_report = ensure_track_schema(
            merged_df,
            converter.output_schema,
            strict=conv_params.strict_schema,
            source=f"{group}/{sequence} (merged)",
        )

        output = stored_output(merged_df, out_path, execution_id)
        first_source = self.resolve_path(first_row["abs_path"])
        frames_read, note = _frames_read_and_note(converter, first_source)
        if note:
            outcome.notes.append(note)

        # source_abs_path names only the first of the N per-id files merged
        # here; the full set stays recoverable from tracks_raw/index.csv by
        # (group, sequence, src_format).
        outcome.tables.append(
            StagedTrackTable(
                staged=output.staged,
                row=TracksRowDraft(
                    run_id=variant,
                    group=group,
                    sequence=sequence,
                    out_path=out_path,
                    producer=converter_op(src_format),
                    std_format=converter.output_schema,
                    n_rows=output.n_rows,
                    source=first_source,
                    source_md5=text_cell(first_row.get("md5", "")),
                    consumed_source_roots=("tracks_raw",),
                    carries_tracklets=converter.tracklets(conv_params),
                    camera="",
                    table_digest=output.table_digest,
                    output_digest=output.output_digest,
                    converter_origin=track_converter_origin(src_format),
                    frames_read=frames_read,
                    records_media=bool(media),
                    media_composition=media or None,
                    first_frame=_recorded_first_frame(job.division),
                    consumed_composition=self._consumed_composition(
                        facts, entry, group_df.to_dict("records")
                    ),
                ),
            )
        )
        return outcome

    # ----------------------------
    # Labels: conversion + indexing
    # ----------------------------
    @_under_shared_dataset_lock("convert-labels")
    def convert_all_labels(
        self,
        kind: str = "behavior",
        overwrite: bool = False,
        params: Optional[dict[str, object]] = None,
        source_format: Optional[str] = None,
        *,
        progress: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
        tracks_run_id: str | None = None,
        on_failure: Callable[[str, BaseException], None] | None = None,
        on_entry_rowed: Callable[[str], None] | None = None,
        on_expected: Callable[[Sequence[Entry]], None] | None = None,
        **kwargs: object,
    ) -> LabelConversionOutcome:
        """
        Convert labels from raw files using registered label converters.

        This method now uses a plugin architecture via the label_library.
        Converters are automatically registered for different source formats.

        Args:
            kind: Type of labels to convert (e.g., "behavior", "id_tags")
            overwrite: Whether to overwrite existing label files. Without it, a file is
                kept when the index holds its row and the row names the source file
                the entry is converted from now, with the checksum the raw index
                records for it. A file whose source changed, or that has no row, is
                converted again. A source with no checksum on either side cannot be
                compared: its file is kept, and the call prints how many were.
            params: Configuration parameters passed to converter
            source_format: Source format identifier (e.g., "calms21_npy", "boris_csv")
                Must match a registered converter's src_format
            progress: Called as ``progress(done, total)`` with the raw files handled so
                far.
            cancel_check: Called before each raw file. It stops the conversion by
                raising.
            tracks_run_id: The tracks variant that a converter of second-based events
                places its labels on, reading each entry's clock from it. The labels
                variant names it, so labels on the resampled tracks are another variant
                than labels on the converted ones. Unset uses the variant the entries
                the labels name resolve to, ``None`` in the identity when the dataset
                has no tracks, and refuses entries that resolve to different variants.
                An entry with no tracks in the variant is not converted: it is a failed
                entry of the outcome. A direct conversion writes it once its tracks
                exist. A pipeline resubmit runs the step only when some raw file has no
                entry with a kept label file, and a run that happens then converts every
                lost entry.
            on_failure: Called as ``on_failure(entry_key, error)`` for each entry that
                is not converted for want of tracks, from inside the handler of the
                error.
            on_entry_rowed: Called with the entry key of each entry whose label file is
                written, before its row is.
            on_expected: Called once, with the sorted entries the raw files hold,
                those kept as current and those that fail for want of tracks
                included, after every file is converted and before the first label
                file is written.
            **kwargs: Passed to converter (e.g., group_from, fps, etc.)

        Returns:
            The variant written into, and how many label files were written,
            converted again after their source changed, and kept.

        Raises:
            ValueError: If no converter is registered for (source_format, kind), the
                converter params do not build, no labels_raw row of the format is
                selected, two raw files convert to one entry, or, for a converter
                that refuses shared entry keys, two converted entries share an entry
                key.
            TracksPlacementRefused: If a converter of second-based events has no one
                tracks variant to place its labels on, or an entry's row of that
                variant records a conversion whose table is not stored.
            FileNotFoundError: If labels_raw/index.csv is missing
            IndexLockUnsupported: If the dataset is on a mount whose client
                caches, before any file is converted. The conversion ends by
                writing the manifest, which that mount refuses.

        Examples:
            Convert CalMS21 labels:
            >>> dataset.convert_all_labels(
            ...     kind="behavior",
            ...     source_format="calms21_npy",
            ...     group_from="filename"
            ... )

            Convert Boris labels (once implemented):
            >>> dataset.convert_all_labels(
            ...     kind="behavior",
            ...     source_format="boris_csv",
            ...     fps=30.0
            ... )
        """
        refuse_caching_mount(self.manifest_path.parent)
        params = params or {}
        kind = str(kind or "").lower()
        src_format = str(source_format or params.get("source_format", "calms21_npy"))

        # A missing pair is a caller error -- a typo, or a converter module
        # nothing imported -- and the resolver says so with the registered pairs
        # listed. Asked here rather than checked against the registry first: a
        # membership test read the registry before anything had filled it, and
        # then reported that no format exists.
        converter = get_label_converter(src_format, kind)
        overrides = {**params, **kwargs}
        conv_params = self._label_converter_params(
            converter, overrides, src_format=src_format
        )
        df_raw = self.label_rows_to_convert(kind, src_format, overrides)
        if df_raw.empty:
            message = f"No rows in labels_raw/index.csv with src_format='{src_format}'"
            if not self._label_raw_rows(src_format).empty:
                message += (
                    " that the converter selects with the params "
                    f"{conv_params.identity_dump()}"
                )
            raise ValueError(f"{message}.")

        # Mint the label variant once -- params-only and scope-free, so one value
        # names one recipe across every sequence it covers -- and place its .npz
        # files under labels/<kind>/<run_id>/. A re-conversion with different
        # params mints a new variant beside the old rather than overwriting it.
        # A converter of timed events places them on one tracks variant, and the
        # variant names it, so the tracks are resolved before the label variant.
        tracks = (
            _EntryTracks(
                self,
                tracks_run_id,
                lambda: self._label_entries(converter, conv_params, df_raw),
            )
            if isinstance(converter, ClockedLabelConverter)
            else None
        )
        tracks_variant = None if tracks is None else tracks.variant
        variant = _label_variant_id(converter, conv_params, kind, tracks_variant)
        kind_root = self.get_root("labels") / kind
        variant_root = labels_variant_root(kind_root, variant)
        producer = label_converter_op(src_format)
        payload_format = converter.payload_format(conv_params)

        # Every entry is converted and placed before the variant is recorded and
        # the first file is written, so a refused entry leaves no part of the
        # variant on disk.
        converted: list[tuple[LabelEntry, Path, Path, str]] = []
        sources: dict[str, Path] = {}
        skipped = 0
        unchecked = 0
        changed: set[Entry] = set()
        lost: list[ConversionFailure] = []
        # The files parsed this run by stored path, and those that held no entry.
        # A file with no entry leaves no row, so the variant records it.
        parsed: set[str] = set()
        empty: dict[str, str] = {}
        produced: set[Entry] = set()
        total = int(len(df_raw))
        # A file counts as converted only when the index holds its row: a write
        # that stopped between the file and its row leaves a file to convert again.
        # The row also names the source the file was converted from.
        indexed = {} if overwrite else self._indexed_label_sources(kind, variant)
        # The raw file being converted, which the check of each of its entries reads.
        src_path = Path()
        source_resolved = Path()
        source_md5 = ""

        def source_state(group: str, sequence: str) -> LabelSourceState:
            return label_entry_state(
                variant_root, indexed, (group, sequence), source_resolved, source_md5
            )

        def is_kept(group: str, sequence: str) -> bool:
            return label_source_is_kept(source_state(group, sequence))

        # A converter of second-based events maps them to the frames of each
        # entry's tracks, which :class:`_EntryTracks` reads on demand.
        clock = (
            TrackClock(
                tracks,
                # A kept file's labels are discarded, so its tracks are not read.
                skip=is_kept,
            )
            if tracks is not None
            else None
        )
        for done, (_, raw_row) in enumerate(df_raw.iterrows(), start=1):
            if cancel_check is not None:
                cancel_check()
            src_path = self.resolve_path(raw_row["abs_path"])
            source_resolved = src_path.resolve()
            source_md5 = str(raw_row.get("md5", "") or "")
            input_path = converter.input_file(
                src_path, conv_params, source_md5, self._root_lookup()
            )
            entries = (
                converter.convert(input_path, conv_params, raw_row, clock=clock)
                if isinstance(converter, ClockedLabelConverter)
                else converter.convert(input_path, conv_params, raw_row)
            )
            stored_source = self.relative_to_root(src_path)
            parsed.add(stored_source)
            empty[stored_source] = source_md5
            for entry in entries:
                _ = empty.pop(stored_source, None)
                produced.add((entry.group, entry.sequence))
                key = make_entry_key(entry.group, entry.sequence)
                # One row records one source, so an entry that two files produce
                # would be rewritten from each in turn.
                _refuse_shared_entry_key(
                    sources,
                    key,
                    entry_token(entry.group, entry.sequence),
                    src_path,
                    within_file=converter.refuses_shared_entry_keys,
                )
                out_path = variant_root / f"{key}.npz"
                state = source_state(entry.group, entry.sequence)
                if label_source_is_kept(state):
                    skipped += 1
                    unchecked += state == "unchecked"
                    continue
                if state == "changed":
                    changed.add((entry.group, entry.sequence))
                error = None if tracks is None else _lost_tracks_error(entry, tracks)
                if error is not None:
                    lost.append(
                        ConversionFailure(
                            key=make_entry_key(entry.group, entry.sequence),
                            error=str(error),
                            entry=(entry.group, entry.sequence),
                        )
                    )
                    _report_missing_tracks(entry, error, on_failure)
                    continue
                converted.append((entry, out_path, src_path, source_md5))
            if progress is not None:
                progress(done, total)

        if (
            converter.data_named_kinds
            and converter.found_kinds
            and converter.produced_kind not in converter.found_kinds
            and not self._indexed_label_sources(kind, variant)
        ):
            # The files name kinds of their own and none is this one. A variant
            # that already holds rows keeps the file as one that converts to
            # nothing, like any other file without an entry.
            held = ", ".join(sorted(converter.found_kinds))
            msg = (
                f"No sequence of the {total} {src_format} files converts to the "
                f"kind {kind!r}. The files hold the kinds: {held}."
            )
            raise ValueError(msg)

        # Only a dense payload depends on where its sequence starts.
        starts = self._sequence_starts(
            [
                (entry.group, entry.sequence)
                for entry, *_ in converted
                if detect_label_format(dict(entry.payload)) == "dense"
            ]
        )
        divisions = self.division_facts(
            {(entry.group, entry.sequence) for entry, *_ in converted}
        )
        pending: list[tuple[LabelEntry, Mapping[str, object], Path, Path, str]] = []
        for entry, out_path, src_path, source_md5 in converted:
            # A division's events are numbered from its first frame and move to
            # it, unless the converter numbers them on the tracks table's axis.
            # Every other entry's stay where the converter numbered them.
            division = divisions.get((entry.group, entry.sequence))
            on_tracks = (
                clock is not None and (entry.group, entry.sequence) in clock.used
            )
            payload = place_label_payload(
                entry.payload,
                first_frame=0
                if converter.frames_on_tracks_axis
                or on_tracks
                or division is None
                or division.first_frame is None
                else division.first_frame,
                sequence_start=starts.get((entry.group, entry.sequence), 0),
                entry=entry_token(entry.group, entry.sequence),
            )
            pending.append((entry, payload, out_path, src_path, source_md5))

        _ = self._labels_variant(
            converter,
            conv_params,
            label_kind=kind,
            tracks_variant=tracks_variant,
        )
        variant_root.mkdir(parents=True, exist_ok=True)
        if on_expected is not None:
            on_expected(sorted(produced))
        for entry, payload, out_path, src_path, source_md5 in pending:
            written_digest = atomic_savez_digested(out_path, **dict(payload))
            if on_entry_rowed is not None:
                on_entry_rowed(make_entry_key(entry.group, entry.sequence))
            write_labels_row(
                self,
                run_id=variant,
                group=entry.group,
                sequence=entry.sequence,
                out_path=out_path,
                producer=producer,
                label_kind=kind,
                label_format=payload_format,
                n_frames=entry.n_frames,
                label_ids=encode_label_ids(entry.label_ids),
                label_names=encode_label_names(entry.label_names),
                source=src_path,
                source_md5=source_md5,
                output_digest=written_digest,
                converter_origin=label_converter_origin(converter),
                # Frames read off the entry's tracks are made from them as well.
                consumed_source_roots=(
                    ("labels_raw", "tracks_raw")
                    if clock is not None and (entry.group, entry.sequence) in clock.used
                    else ("labels_raw",)
                ),
            )
        written = len(pending)
        self._record_empty_label_sources(variant_root, parsed, empty)
        reconverted = sum(
            (entry.group, entry.sequence) in changed for entry, *_ in pending
        )
        if lost and written + skipped == 0:
            # Nothing was written, and a manifest entry for a variant with no
            # file would send every reader to an empty directory.
            return LabelConversionOutcome(
                variant=variant,
                written=0,
                skipped=0,
                failures=tuple(lost),
            )

        registration: dict[str, JsonValue] = {
            "run_id": variant,
            "label_format": payload_format,
            "updated_at": _now_iso(),
        }
        # A converter's metadata is JSON by contract, and the manifest writes it.
        registration.update(cast("dict[str, JsonValue]", converter.get_metadata()))

        def register(manifest: DatasetManifest) -> None:
            section = manifest.meta.get("labels")
            if not isinstance(section, dict):
                section = {}
                manifest.meta["labels"] = section
            section[kind] = registration

        # The write IS the registration. These NPZ files have no other record
        # than ``meta['labels'][kind]``, so a write that quietly did not happen
        # reports success and leaves a conversion nothing can find. It goes
        # through ``mutate_manifest`` because a pipeline step converting labels
        # races every other writer of the manifest.
        try:
            self.mutate_manifest(register)
        except OSError as exc:
            msg = (
                f"converted {written} sequences for label kind {kind!r}, but "
                f"could not record them in {self.manifest_path}: {exc}. The "
                "files are on disk and nothing indexes them; fix the manifest "
                "and re-run the conversion."
            )
            raise RuntimeError(msg) from exc

        print(
            f"[convert_all_labels] kind={kind} wrote {written - reconverted} new "
            f"sequences, converted {reconverted} again because their source "
            f"changed, and kept {skipped} as current, as variant {variant} using "
            f"{src_format} (overwrite={overwrite})."
        )
        if unchecked:
            noun = "entry" if unchecked == 1 else "entries"
            print(
                f"[convert_all_labels] {unchecked} {noun} could not be checked "
                "against the source they were converted from, which has no "
                "checksum; --overwrite converts them again."
            )
        return LabelConversionOutcome(
            variant=variant,
            written=written,
            skipped=skipped,
            failures=tuple(lost),
            reconverted=reconverted,
            unchecked=unchecked,
        )

    def _record_empty_label_sources(
        self, variant_root: Path, parsed: set[str], empty: Mapping[str, str]
    ) -> None:
        """Record which label files held no entry, among those a conversion parsed.

        Args:
            variant_root: The labels variant's directory.
            parsed: The stored paths of every file the conversion parsed.
            empty: The stored paths of those that held no entry, with checksums.
        """
        recorded = read_empty_label_sources(variant_root)
        current = {
            source: md5 for source, md5 in recorded.items() if source not in parsed
        }
        current.update(empty)
        if current != recorded:
            write_empty_label_sources(variant_root, current)

    def _indexed_label_sources(
        self, kind: str, variant: str
    ) -> dict[Entry, RecordedLabelSource]:
        """The source file and checksum that each row of *variant* records.

        Args:
            kind: The label kind.
            variant: The labels variant.

        Returns:
            What :func:`recorded_label_sources` returns for the rows of
            *variant* in the *kind* index.
        """
        rows = read_labels_index(self, kind)
        return recorded_label_sources(self, rows[rows["run_id"] == variant])

    def _label_entries(
        self,
        converter: LabelConverter[LabelConvertParams],
        params: LabelConvertParams,
        rows: pd.DataFrame,
    ) -> set[Entry]:
        """The entries that the label files of *rows* name.

        Each file is converted without a tracks clock, which names its entries and
        reads nothing of the tracks. Asked when an index holds several tracks
        variants, to find the one the entries the labels name resolve to.
        """
        return {
            entry
            for _, _, entries in self._label_file_entries(converter, params, rows)
            for entry in entries
        }

    def _label_file_entries(
        self,
        converter: LabelConverter[LabelConvertParams],
        params: LabelConvertParams,
        rows: pd.DataFrame,
        *,
        skip_unreadable: bool = False,
    ) -> Iterator[tuple[Path, str, set[Entry]]]:
        """Each label file of *rows*, with its checksum and the entries it names.

        With *skip_unreadable*, a file whose read fails is left out, as one that
        names no entry. A converter raises what its reader does, so every
        exception but ``MemoryError`` counts as a failed read.
        """
        if not isinstance(converter, ClockedLabelConverter):
            return
        for _, raw_row in rows.iterrows():
            try:
                src_path = self.resolve_path(raw_row["abs_path"])
                md5 = str(raw_row.get("md5", "") or "")
                input_path = converter.input_file(
                    src_path, params, md5, self._root_lookup()
                )
                entries = converter.convert(input_path, params, raw_row)
            except MemoryError:
                raise
            except Exception:
                if skip_unreadable:
                    continue
                raise
            yield src_path, md5, {(entry.group, entry.sequence) for entry in entries}

    def label_named_entries(
        self,
        kind: str,
        source_format: str,
        params: Mapping[str, object] | None = None,
    ) -> set[Entry]:
        """The entries that the label files of a conversion name.

        The rows are those of :meth:`label_rows_to_convert`. Each file of a
        converter of second-based events is read without a tracks clock, which
        names its entries and reads nothing of the tracks. Another converter
        names none. Nothing is written.

        Args:
            kind: The label kind, such as ``"behavior"``.
            source_format: The registered label converter's ``src_format``.
            params: Converter overrides, as :meth:`convert_all_labels` takes
                them.

        Raises:
            FileNotFoundError: ``labels_raw/index.csv`` is absent.
            ValueError: No converter is registered for the pair, the params do
                not build, or the index lacks its ``src_format`` column.
        """
        label_kind = str(kind or "").lower()
        converter = get_label_converter(source_format, label_kind)
        conv_params = self._label_converter_params(
            converter, dict(params or {}), src_format=source_format
        )
        rows = self.label_rows_to_convert(label_kind, source_format, params)
        return self._label_entries(converter, conv_params, rows)

    def label_entries_to_convert(
        self,
        kind: str,
        source_format: str,
        params: Mapping[str, object] | None,
        variant: str,
    ) -> tuple[frozenset[Entry], frozenset[Entry]]:
        """The entries that the label files name, and those a conversion converts.

        A conversion into *variant* converts an entry that some file naming it
        does not find kept (:func:`label_entry_state`), and keeps the others
        without reading their tracks. Reads each file once, as
        :meth:`label_named_entries` does, and writes nothing. ``overwrite`` is
        not considered. A file that cannot be read names no entry here, and the
        conversion reports it.

        Args:
            kind: The label kind, such as ``"behavior"``.
            source_format: The registered label converter's ``src_format``.
            params: Converter overrides, as :meth:`convert_all_labels` takes
                them.
            variant: The labels variant converted into, ``""`` when it is not
                known, which keeps no entry.

        Raises:
            FileNotFoundError: As :meth:`label_named_entries`.
            ValueError: As :meth:`label_named_entries`.
        """
        label_kind = str(kind or "").lower()
        converter = get_label_converter(source_format, label_kind)
        conv_params = self._label_converter_params(
            converter, dict(params or {}), src_format=source_format
        )
        rows = self.label_rows_to_convert(label_kind, source_format, params)
        indexed: dict[Entry, RecordedLabelSource] = {}
        variant_root = self.get_root("labels") / label_kind
        if variant:
            indexed = self._indexed_label_sources(label_kind, variant)
            variant_root = labels_variant_root(variant_root, variant)
        named: set[Entry] = set()
        converted: set[Entry] = set()
        for path, md5, entries in self._label_file_entries(
            converter, conv_params, rows, skip_unreadable=True
        ):
            source = path.resolve()
            named |= entries
            converted |= {
                entry
                for entry in entries
                if not label_source_is_kept(
                    label_entry_state(variant_root, indexed, entry, source, md5)
                )
            }
        return frozenset(named), frozenset(converted)

    def label_rows_to_convert(
        self,
        kind: str,
        source_format: str,
        params: Mapping[str, object] | None = None,
    ) -> pd.DataFrame:
        """The ``labels_raw/index.csv`` rows that a conversion would convert.

        The rows of *source_format* that the converter selects under *params*,
        read without writing anything, so a planner can check a selection before
        the conversion runs.

        Args:
            kind: The label kind, such as ``"behavior"``.
            source_format: The registered label converter's ``src_format``.
            params: Converter overrides, as :meth:`convert_all_labels` takes
                them.

        Returns:
            The selected rows, every cell a string, empty when none is selected.

        Raises:
            FileNotFoundError: ``labels_raw/index.csv`` is absent.
            ValueError: No converter is registered for the pair, the params do
                not build, or the index lacks its ``src_format`` column.
        """
        label_kind = str(kind or "").lower()
        converter = get_label_converter(source_format, label_kind)
        conv_params = self._label_converter_params(
            converter, dict(params or {}), src_format=source_format
        )
        rows = self._label_raw_rows(source_format)
        selected = [
            converter.selects(
                {str(key): value for key, value in record.items()}, conv_params
            )
            for record in rows.to_dict(orient="records")
        ]
        return rows[pd.Series(selected, index=rows.index, dtype=bool)]

    def _label_raw_rows(self, source_format: str) -> pd.DataFrame:
        """The ``labels_raw/index.csv`` rows of *source_format*, every cell a string."""
        # The source side is labels_raw, not tracks_raw: a label file is a label
        # source even when the same physical file is also a track source.
        raw_idx = self.get_root("labels_raw") / "index.csv"
        if not index_present(raw_idx):
            raise FileNotFoundError(
                "labels_raw/index.csv not found; run index_labels_raw first."
            )
        # The view reads every cell as text, so an empty group cell stays "" rather
        # than becoming a float NaN that stringifies to "nan" and reaches an entry key.
        df_raw = read_index_frame(raw_idx)
        if "src_format" not in df_raw.columns:
            raise ValueError("labels_raw/index.csv missing 'src_format' column.")
        return df_raw[df_raw["src_format"].astype(str) == str(source_format)]

    def _labels_variant(
        self,
        converter: LabelConverter[LabelConvertParams],
        params: LabelConvertParams,
        *,
        label_kind: str,
        tracks_variant: str | None = None,
        observed: Optional[dict] = None,
    ) -> str:
        """Mint this label conversion's variant identity and record it.

        The label sibling of :func:`track_variant_record` and
        :meth:`record_tracks_variant`, which name and record a tracks variant in
        two steps. Params-only and scope-free, so one value names one recipe
        however many sequences it covers, recorded in
        ``labels/<kind>/<run_id>/params.json``. The ``kind`` term in the
        payload domain-separates two kinds that share a ``src_format``.
        """
        cls = type(converter)
        identity = _label_identity_params(converter, params, tracks_variant)
        run_id = _label_variant_id(converter, params, label_kind, tracks_variant)
        _ = write_labels_variant(
            self.get_root("labels") / label_kind,
            run_id,
            label_converter_op(cls.src_format),
            cls.version,
            label_kind,
            identity,
            observed,
        )
        return run_id

    def label_conversion_variant(
        self,
        kind: str,
        source_format: str,
        params: Mapping[str, object] | None = None,
        *,
        tracks_run_id: str | None = None,
    ) -> str:
        """Name the labels variant a conversion of *source_format* would write.

        The identity :meth:`convert_all_labels` mints, computed without writing
        anything, so a planner can name the variant before the conversion runs.
        A converter of second-based events names the tracks variant its labels
        are placed on, which is *tracks_run_id* or else read from the tracks
        index, as the conversion reads it.

        Args:
            kind: The label kind, such as ``"behavior"``.
            source_format: The registered label converter's ``src_format``.
            params: Converter overrides, as :meth:`convert_all_labels` takes
                them.
            tracks_run_id: The tracks variant that a converter of second-based
                events places its labels on.

        Returns:
            The labels variant identifier.

        Raises:
            ValueError: No converter is registered for the pair.
            TracksPlacementRefused: The entries' tracks are not one variant.
        """
        label_kind = str(kind or "").lower()
        converter = get_label_converter(source_format, label_kind)
        conv_params = self._label_converter_params(
            converter, dict(params or {}), src_format=source_format
        )
        tracks_variant = (
            _EntryTracks(
                self,
                tracks_run_id,
                lambda: self.label_named_entries(label_kind, source_format, params),
            ).variant
            if isinstance(converter, ClockedLabelConverter)
            else None
        )
        return _label_variant_id(converter, conv_params, label_kind, tracks_variant)

    def _label_converter_params(
        self,
        converter: LabelConverter[LabelConvertParams],
        overrides: Optional[Mapping[str, Any]],
        src_format: str = "",
    ) -> LabelConvertParams:
        """Build a label converter's typed params from user overrides.

        The label sibling of :meth:`_converter_params`, with one difference:
        ``group_from`` is a real ``LabelConvertParams`` field the converter reads
        (label converters legitimately choose which group string to assign), so it
        is *kept* here rather than dropped -- it is excluded from identity by being
        ``HASH_EXCLUDE`` on the model, not by being removed before hashing. Only
        the entry identity (``group`` / ``sequence``) is dropped, as it travels on
        the raw row, never in a recipe. ``fps`` falls back to the dataset's
        ``fps_default`` before it can be hashed, and ``params_by_format`` selects a
        converter's own keys on a mixed-format dataset.
        """
        merged = dict(overrides or {})
        if src_format and isinstance(merged.get("params_by_format"), dict):
            by_format: dict = merged.pop("params_by_format")
            merged = {**merged, **dict(by_format.get(src_format, {}))}
        else:
            merged.pop("params_by_format", None)
        for dropped in ("group", "sequence", "source_format"):
            merged.pop(dropped, None)

        params_cls = type(converter).Params
        if "fps" in params_cls.model_fields and "fps" not in merged:
            fps_default = self.meta_float("fps_default")
            if fps_default is not None:
                merged["fps"] = float(fps_default)
        if "fps_default" in merged:
            merged.setdefault("fps", float(merged["fps_default"]))
            merged.pop("fps_default")
        return params_cls.from_overrides(merged)

    @_under_shared_dataset_lock("convert-labels")
    def convert_labels_custom(
        self,
        converter_fn: Callable[..., list[dict[str, Any]] | None],
        kind: str = "behavior",
        label_format: str = "individual_pair_v1",
        overwrite: bool = False,
        **kwargs: object,
    ) -> int:
        """
        Convert labels using a custom converter function.

        This method provides flexibility for one-off datasets with unique label
        structures that don't fit the standard converter pattern. The Dataset
        handles all index.csv bookkeeping while you provide the conversion logic.

        Args:
            converter_fn: A function that performs the actual label conversion. Must
                have signature:

                    converter_fn(dataset, labels_root, existing_pairs, overwrite, **kwargs) -> list[dict]

                Where:
                - dataset: This Dataset instance (for accessing paths, metadata, etc.)
                - labels_root: Path to output directory (e.g., dataset/labels/behavior/)
                - existing_pairs: set of (group, sequence) tuples already converted
                - overwrite: bool, whether to overwrite existing files
                - **kwargs: Any additional arguments passed to convert_labels_custom

                Returns:
                - list[dict]: Index rows for each converted sequence. Each dict should
                  have:
                    - 'kind': str, label kind (e.g., "behavior")
                    - 'label_format': str, format name (e.g., "individual_pair_v1")
                    - 'group': str, group name
                    - 'sequence': str, sequence name
                    - 'group_safe': str, filesystem-safe group name
                    - 'sequence_safe': str, filesystem-safe sequence name
                    - 'abs_path': str, absolute path to output NPZ file
                    - 'n_frames': int, number of unique frames with labels
                    - 'n_events': int, total number of label events
                    - 'label_ids': str, the label IDs as a JSON list or comma-separated
                      (e.g., "[0, 1, 2]" or "0,1,2")
                    - 'label_names': str, the label names as a JSON list or
                      comma-separated (e.g., '["none", "troph", "other"]'). Write a name
                      that holds a comma as a JSON list.
                    - (optional) additional metadata columns
            kind: Type of labels being converted (e.g., "behavior", "id_tags")
            label_format: Format name for metadata. Should match what's saved in NPZ
                files.
            overwrite: Whether to overwrite existing label files
            **kwargs: Additional arguments passed to converter_fn

        Returns:
            Number of sequences converted

        Examples:
            >>> def my_converter(dataset, labels_root, existing_pairs, overwrite, **kwargs):
            ...     '''Custom converter for my unique dataset.'''
            ...     boris_path = kwargs['boris_path']
            ...     metadata_path = kwargs['metadata_path']
            ...     fps = kwargs.get('fps', 50.0)
            ...
            ...     # ... your conversion logic here ...
            ...     # Save NPZ files to labels_root
            ...     # Return list of index row dicts
            ...
            ...     return index_rows
            >>>
            >>> n_converted = dataset.convert_labels_custom(
            ...     converter_fn=my_converter,
            ...     kind="behavior",
            ...     boris_path=Path("/path/to/boris.tsv"),
            ...     metadata_path=Path("/path/to/metadata.json"),
            ...     fps=50.0,
            ... )

        NPZ File Format (individual_pair_v1)
        ------------------------------------
        The converter should save NPZ files with these keys:
        - 'group': str, group name
        - 'sequence': str, sequence name
        - 'label_format': str, "individual_pair_v1"
        - 'frames': int32 array, shape (n_events,), frame indices
        - 'labels': int32 array, shape (n_events,), label IDs
        - 'individual_ids': int32 array, shape (n_events, 2), [id1, id2] per event
          - For individual behaviors: [subject_id, -1]
          - For pair behaviors: [id1, id2] (symmetric: store both directions)
          - For scene-level: [-1, -1]
        - 'label_ids': int32 array, all label IDs (e.g., [0, 1, 2])
        - 'label_names': object array, label names (e.g., ["none", "troph", "other"])
        - 'background_id': int, the label ID a frame without an event means
          (e.g., 0 for "none"), or -1 when every label is a behavior and such a
          frame is unlabeled. A file without it makes every reader guess, and
          warn (``LegacyLabelFileWarning``).
        - 'fps': float, frames per second
        - (optional) additional metadata

        See Also:
            convert_all_labels: For standard converters registered in label_library
            load_labels: Load converted labels
        """
        kind = str(kind or "behavior").lower()

        # An escape hatch for one-off datasets: the custom function still writes
        # its .npz files into labels/<kind>/ and returns index-row dicts. It is
        # *authored*, not scored -- its arbitrary Python has no recipe we could
        # honestly hash -- so the rows carry an empty run_id (unlabelled, the same
        # state a hand-authored id_tags row is in) and no consumed source root. A
        # later registered conversion of the same kind supersedes them by the
        # resolver's labelled-beats-unlabelled rule.
        labels_root = self.get_root("labels") / kind
        labels_root.mkdir(parents=True, exist_ok=True)

        existing = read_labels_index(self, kind)
        existing_pairs: set[tuple[str, str]] = {
            (str(row["group"]), str(row["sequence"])) for _, row in existing.iterrows()
        }

        new_rows = converter_fn(
            dataset=self,
            labels_root=labels_root,
            existing_pairs=existing_pairs,
            overwrite=overwrite,
            **kwargs,
        )

        for row in new_rows or []:
            abs_path = row.get("abs_path")
            if not abs_path:
                continue
            write_labels_row(
                self,
                run_id="",
                group=row.get("group", ""),
                sequence=row.get("sequence", ""),
                out_path=self.resolve_path(abs_path),
                producer="authored",
                label_kind=kind,
                label_format=str(row.get("label_format", label_format)),
                n_frames=int(row.get("n_frames", 0) or 0),
                label_ids=recode_label_ids(row.get("label_ids", "")),
                label_names=encode_label_names(
                    decode_label_cell(row.get("label_names", ""))
                ),
            )

        if new_rows:
            labels_meta = self.meta_section("labels")
            labels_meta[kind] = {
                "run_id": "",
                "label_format": label_format,
                "updated_at": _now_iso(),
            }
            # As in convert_all_labels: the save is what makes the written
            # files findable, so a failure has to be heard rather than passed.
            try:
                self.save()
            except OSError as exc:
                msg = (
                    f"wrote {len(new_rows)} sequences for label kind {kind!r}, "
                    f"but could not record them in {self.manifest_path}: {exc}. "
                    "The files are on disk and nothing indexes them; fix the "
                    "manifest and re-run the conversion."
                )
                raise RuntimeError(msg) from exc

        print(
            f"[convert_labels_custom] kind={kind} wrote {len(new_rows or [])} "
            f"sequences (authored, overwrite={overwrite})."
        )
        return len(new_rows or [])

    def save_id_labels[K](
        self,
        kind: str,
        group: str,
        sequence: str,
        per_id_labels: Mapping[K, Mapping[str, object] | None],
        metadata: Optional[Mapping[str, object]] = None,
        overwrite: bool = False,
    ) -> Path:
        """
        Persist per-(sequence, id) tags under labels/<kind>.

        per_id_labels: {id_value -> {"field": value, ...}}
        """
        if not per_id_labels:
            raise ValueError("per_id_labels must contain at least one entry.")
        labels_root = self.get_root("labels") / kind
        labels_root.mkdir(parents=True, exist_ok=True)

        fname = f"{make_entry_key(group, sequence)}.npz"
        out_path = labels_root / fname
        if out_path.exists() and not overwrite:
            raise FileExistsError(
                f"ID labels already exist for ({group},{sequence}); set overwrite=True to replace."
            )

        id_keys = sorted(per_id_labels.keys(), key=lambda v: str(v))
        ids_array = np.asarray(id_keys, dtype=object)
        field_names = sorted(
            {name for tags in per_id_labels.values() for name in (tags or {}).keys()}
        )

        payload: dict[str, np.ndarray] = {"ids": ids_array}
        for field_name in field_names:
            values = []
            for key in id_keys:
                tags = per_id_labels.get(key) or {}
                values.append(tags.get(field_name))
            payload[field_name] = np.asarray(values, dtype=object)

        if metadata:
            for meta_key, meta_val in metadata.items():
                payload[f"meta__{meta_key}"] = np.asarray([meta_val], dtype=object)

        written_digest = atomic_savez_digested(out_path, **payload)

        # Authored in place from an external table that is in no raw index -- the
        # third label provenance: an empty run_id and no consumed
        # source root, neither scored nor derived, laid out flat rather than under
        # a variant directory because there is no recipe to name.
        write_labels_row(
            self,
            run_id="",
            group=group,
            sequence=sequence,
            out_path=out_path,
            producer="authored",
            label_kind=kind,
            label_format="id_tags_v1",
            n_frames=len(id_keys),
            label_ids=encode_label_ids(id_keys),
            label_names=encode_label_names(field_names),
            output_digest=written_digest,
        )
        return out_path

    @_under_shared_dataset_lock("convert-id-tags")
    def convert_id_tags_from_csv(
        self,
        csv_path: str | Path,
        csv_type: str = "focal",
        all_ids: Optional[Sequence[object]] = None,
        overwrite: bool = False,
        # Type-specific options:
        focal_id_column: str = "focal_id",
        id_column: str = "id",
        category_column: str = "category",
        field_columns: Optional[list[str]] = None,
    ) -> list[Path]:
        """
        Convert a CSV file to id_tags labels.

        This method supports different CSV formats for per-individual metadata:

        Supported csv_type values
        -------------------------
        "focal"
            One focal ID per sequence. CSV columns: group, sequence, focal_id.
            Creates boolean 'focal' field for all IDs (True for focal, False otherwise).
            Requires `all_ids` parameter to populate non-focal IDs.

        "category"
            Per-ID category labels. CSV columns: group, sequence, id, category.
            Creates 'category' field with the value from CSV.
            IDs not in CSV are skipped (or use all_ids to include them with None).

        "multi"
            Per-ID multiple fields. CSV columns: group, sequence, id, field1, field2...
            Creates one field per column specified in `field_columns`.

        Args:
            csv_path: Path to input CSV file
            csv_type: One of "focal", "category", "multi"
            all_ids: List of all valid IDs. Required for csv_type="focal" to populate
                non-focal IDs. For other types, auto-detected from CSV if not provided.
            overwrite: Whether to overwrite existing id_tags files
            focal_id_column: Column name for focal ID (csv_type="focal")
            id_column: Column name for individual ID (csv_type="category" or "multi")
            category_column: Column name for category value (csv_type="category")
            field_columns: List of column names to use as fields (csv_type="multi")

        Returns:
            Paths to created npz files

        Examples:
            # Focal labels (one focal individual per sequence)
            >>> dataset.convert_id_tags_from_csv(
            ...     csv_path="focal_ids.csv",
            ...     csv_type="focal",
            ...     all_ids=list(range(8)),
            ...     overwrite=True,
            ... )

            # Category labels (e.g., strain per individual)
            >>> dataset.convert_id_tags_from_csv(
            ...     csv_path="strain_labels.csv",
            ...     csv_type="category",
            ...     category_column="strain",
            ... )

            # Multiple fields per individual
            >>> dataset.convert_id_tags_from_csv(
            ...     csv_path="individual_metadata.csv",
            ...     csv_type="multi",
            ...     field_columns=["strain", "treatment", "sex"],
            ... )
        """
        csv_path = user_path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        # Only the two identity columns are pinned as text. They name a file, so
        # a sequence "001" must not read back as the integer 1 and then name an
        # entry no tracks table has. The rest stay inferred on purpose: ``id``
        # keys the .npz that a tracks table's integer ``id`` column is looked up
        # in, and a blank ``focal_id`` has to stay NaN to be skipped rather than
        # become "" and reach ``int()``.
        df = pd.read_csv(csv_path, dtype={"group": str, "sequence": str})

        # Validate required columns
        if "group" not in df.columns or "sequence" not in df.columns:
            raise ValueError("CSV must have 'group' and 'sequence' columns")

        # Settled once, for all three branches below. These two key the groupby
        # the branches use and name the file it writes, and a blank cell is a
        # float NaN even under a pinned dtype. Left raw, ``groupby`` drops every
        # blank-group row before the loop body runs -- silently, and ``group`` is
        # empty on every dataset the control plane creates, so that is the common
        # case rather than an edge.
        for column in ("group", "sequence"):
            df[column] = [text_cell(value) for value in df[column]]
        unnamed = [int(i) + 2 for i in df.index[df["sequence"] == ""]]
        if unnamed:
            raise ValueError(
                f"{csv_path}: no sequence named on line(s) "
                f"{', '.join(str(line) for line in unnamed)}. A row naming no "
                "sequence names no entry, and would write a file with no name."
            )

        created: list[Path] = []

        if csv_type == "focal":
            # Focal type: one focal ID per sequence, boolean field for all IDs
            if all_ids is None:
                raise ValueError("all_ids is required for csv_type='focal'")
            if focal_id_column not in df.columns:
                raise ValueError(
                    f"CSV must have '{focal_id_column}' column for csv_type='focal'"
                )

            for _, row in df.iterrows():
                group = str(row["group"])
                seq = str(row["sequence"])
                focal_id = row[focal_id_column]

                # Convert focal_id to same type as all_ids elements for comparison
                if pd.notna(focal_id):
                    # Try to match type with all_ids
                    if all_ids and isinstance(all_ids[0], int):
                        focal_id = int(focal_id)

                per_id_labels = {
                    id_val: {"focal": (id_val == focal_id)} for id_val in all_ids
                }

                path = self.save_id_labels(
                    kind="id_tags",
                    group=group,
                    sequence=seq,
                    per_id_labels=per_id_labels,
                    overwrite=overwrite,
                )
                created.append(path)

        elif csv_type == "category":
            # Category type: per-ID category value
            if id_column not in df.columns:
                raise ValueError(
                    f"CSV must have '{id_column}' column for csv_type='category'"
                )
            if category_column not in df.columns:
                raise ValueError(
                    f"CSV must have '{category_column}' column for csv_type='category'"
                )

            # Group by (group, sequence), both already settled above
            for (group, seq), group_df in df.groupby(["group", "sequence"]):
                group = str(group)
                seq = str(seq)

                per_id_labels = {}
                for _, row in group_df.iterrows():
                    id_val = row[id_column]
                    if isinstance(id_val, float) and id_val.is_integer():
                        id_val = int(id_val)
                    cat_val = row[category_column]
                    per_id_labels[id_val] = {category_column: cat_val}

                # Add missing IDs with None if all_ids provided
                if all_ids is not None:
                    for id_val in all_ids:
                        if id_val not in per_id_labels:
                            per_id_labels[id_val] = {category_column: None}

                path = self.save_id_labels(
                    kind="id_tags",
                    group=group,
                    sequence=seq,
                    per_id_labels=per_id_labels,
                    overwrite=overwrite,
                )
                created.append(path)

        elif csv_type == "multi":
            # Multi type: multiple fields per ID
            if id_column not in df.columns:
                raise ValueError(
                    f"CSV must have '{id_column}' column for csv_type='multi'"
                )
            if field_columns is None:
                # Auto-detect: all columns except group, sequence, id
                field_columns = [
                    c for c in df.columns if c not in ["group", "sequence", id_column]
                ]
            if not field_columns:
                raise ValueError("No field columns found for csv_type='multi'")

            # Group by (group, sequence), both already settled above
            for (group, seq), group_df in df.groupby(["group", "sequence"]):
                group = str(group)
                seq = str(seq)

                per_id_labels = {}
                for _, row in group_df.iterrows():
                    id_val = row[id_column]
                    if isinstance(id_val, float) and id_val.is_integer():
                        id_val = int(id_val)
                    per_id_labels[id_val] = {col: row[col] for col in field_columns}

                # Add missing IDs with None values if all_ids provided
                if all_ids is not None:
                    for id_val in all_ids:
                        if id_val not in per_id_labels:
                            per_id_labels[id_val] = {col: None for col in field_columns}

                path = self.save_id_labels(
                    kind="id_tags",
                    group=group,
                    sequence=seq,
                    per_id_labels=per_id_labels,
                    overwrite=overwrite,
                )
                created.append(path)

        else:
            raise ValueError(
                f"Unknown csv_type: '{csv_type}'. Must be 'focal', 'category', or 'multi'."
            )

        print(f"Created {len(created)} id_tags files from {csv_path.name}")
        return created

    def load_id_labels(
        self,
        kind: str = "id_tags",
        *,
        scope: Scope | None = None,
        labels_run_id: Optional[str] = None,
    ) -> dict[tuple[str, str], dict[str, object]]:
        """Load per-id labels of *kind*, for the entries *scope* names.

        Args:
            kind: Which labels root to read.
            scope: What to cover, as :class:`~mosaic.core.scope.Scope`.
                ``None``, the default, covers every entry the labels index
                names. A camera-addressed selector narrows to the
                ``(group, sequence)`` pairs it names, since a labels row is
                keyed without a camera.
            labels_run_id: Which label variant to read, or ``None`` for
                whichever variant each entry has in the nearest dataset that
                holds a row of it.

        Returns:
            ``{(group, sequence): {"labels": {id: {field: value}},
            "sequence_safe": str, "path": str, "metadata": dict}}``.

        Raises:
            FileNotFoundError: No labels of *kind* exist.
            IdTagsUnreadable: A labels file cannot be read.
        """
        selector = scope if scope is not None else Scope()
        df = select_label_variant_rows(labels_rows(self, kind), labels_run_id)
        if df.empty:
            raise FileNotFoundError(
                f"No labels of kind='{kind}' found; author or convert them first."
            )
        if selector.groups is not None:
            wanted_groups = {str(group) for group in selector.groups}
            df = df[df["group"].astype(str).isin(wanted_groups)]
        if selector.sequences is not None:
            wanted_sequences = {str(sequence) for sequence in selector.sequences}
            df = df[df["sequence"].astype(str).isin(wanted_sequences)]
        wanted_entries = selector.entry_pairs
        if wanted_entries is not None:
            keyed = list(
                zip(df["group"].astype(str), df["sequence"].astype(str), strict=True)
            )
            df = df[[pair in wanted_entries for pair in keyed]]
        result: dict[tuple[str, str], dict] = {}
        for _, row in df.iterrows():
            group = str(row.get("group", "") or "")
            sequence = str(row.get("sequence", "") or "")
            safe_seq = to_safe_name(sequence)
            abs_path = str(row.get("abs_path", "")).strip()
            if not abs_path:
                continue
            path = self.resolve_path(abs_path)
            if not path.exists():
                continue
            id_tags = read_id_tags(path)
            result[(group, sequence)] = {
                "group": group,
                "sequence": sequence,
                "sequence_safe": safe_seq,
                "path": str(path),
                "labels": id_tags.tags,
                "metadata": id_tags.metadata,
            }
        return result

    def load_labels(
        self,
        group: str,
        sequence: str,
        kind: str = "behavior",
        labels_run_id: Optional[str] = None,
    ) -> dict[str, NDArray[np.generic]]:
        """
        Load behavior labels for a specific (group, sequence).

        Returns dict with keys:
        - frames: np.ndarray of frame indices
        - labels: np.ndarray of behavior IDs
        - individual_ids: np.ndarray of shape (n_events, 2) if individual_pair_v1 format
        - label_ids: np.ndarray of all possible label IDs
        - label_names: np.ndarray of label names
        - label_format: str indicating format version
        - group, sequence, sequence_key: metadata

        A ``segments_v1`` or ``multi_label_v1`` file holds the arrays of its own
        format in place of ``frames`` and ``labels``.

        Which variant is read follows :func:`select_label_variant_rows`: pass
        ``labels_run_id`` to name one. Otherwise each entry takes the variant of
        the nearest dataset that holds a row of it, even an unlabelled row over a
        linked labelled one. Within that dataset a labelled variant supersedes an
        unlabelled row, and two genuine recipes raise rather than silently taking
        the first.
        """
        return self._label_file(group, sequence, kind, labels_run_id)[1]

    def _label_file(
        self,
        group: str,
        sequence: str,
        kind: str,
        labels_run_id: Optional[str],
    ) -> tuple[Path, dict[str, NDArray[np.generic]]]:
        """The resolved label file of ``(group, sequence)`` and its arrays.

        :meth:`load_labels` documents which variant is read. A reader that
        refuses a format names the file from the path.

        Raises:
            ValueError: No labels of the entry, or the row records no path.
            FileNotFoundError: The file is gone.
        """
        df = select_label_variant_rows(labels_rows(self, kind), labels_run_id)
        df = df[
            (df["group"].astype(str) == group)
            & (df["sequence"].astype(str) == sequence)
        ]

        if len(df) == 0:
            raise ValueError(
                f"No labels found for group='{group}', sequence='{sequence}', kind='{kind}'"
            )

        row = df.iloc[0]
        abs_path = str(row.get("abs_path", "")).strip()
        if not abs_path:
            raise ValueError(f"No abs_path in index for ({group}, {sequence})")

        path = self.resolve_path(abs_path)
        if not path.exists():
            raise FileNotFoundError(f"Label file not found: {path}")

        with np.load(path, allow_pickle=True) as npz:
            data = {key: npz[key] for key in npz.files}

        return path, data

    def get_label_map(
        self, kind: str = "behavior", labels_run_id: Optional[str] = None
    ) -> dict[int, str]:
        """
        Get the label map {id: name} for a label kind.

        Reads the vocabulary off the resolved variant's first row, resolved as
        :meth:`load_labels` resolves it.
        """
        df = select_label_variant_rows(labels_rows(self, kind), labels_run_id)
        if df.empty:
            raise FileNotFoundError(
                f"No labels of kind='{kind}' found; convert or author them first."
            )
        row = df.iloc[0]

        ids_str = str(row.get("label_ids", "")).strip()
        names_str = str(row.get("label_names", "")).strip()
        if not ids_str or not names_str:
            raise ValueError(f"No label_ids/label_names in index for kind='{kind}'")

        try:
            return label_map_from_cells(ids_str, names_str)
        except ValueError as error:
            raise ValueError(f"{error} (kind='{kind}')") from error

    def get_labels_for_individual(
        self,
        group: str,
        sequence: str,
        individual_id: int,
        kind: str = "behavior",
        frame_range: Optional[tuple[int, int]] = None,
    ) -> dict:
        """
        Get all label events for a specific individual.

        Args:
            group: Group name
            sequence: Sequence name
            individual_id: Individual ID to filter by
            kind: Label kind (default "behavior")
            frame_range: (start_frame, end_frame) to filter events

        Returns:
            Dictionary with keys:
            - frames: np.ndarray of frame indices
            - labels: np.ndarray of behavior IDs
            - individual_ids: np.ndarray of shape (n_events, 2)

        Raises:
            SegmentsOnlyLabels: The file is ``segments_v1``.
            MultiLabelRefused: The file is ``multi_label_v1``.
        """
        path, data = self._label_file(group, sequence, kind, None)
        label_format = str(data.get("label_format", ""))
        refuse_segments_only(label_format, path, "Dataset.get_labels_for_individual")
        refuse_multi_label(label_format, path, "Dataset.get_labels_for_individual")

        # Check format
        if "individual_ids" not in data:
            # Old format: backward compatibility
            # Return all frames assuming labels apply to this individual
            result = {
                "frames": data["frames"],
                "labels": data["labels"],
                "individual_ids": None,
            }
            if frame_range:
                start, end = frame_range
                mask = (data["frames"] >= start) & (data["frames"] <= end)
                result["frames"] = data["frames"][mask]
                result["labels"] = data["labels"][mask]
            return result

        # New format: filter by individual_id
        ids = data["individual_ids"]
        mask = (ids[:, 0] == individual_id) | (ids[:, 1] == individual_id)

        if frame_range:
            start, end = frame_range
            mask &= (data["frames"] >= start) & (data["frames"] <= end)

        return {
            "frames": data["frames"][mask],
            "labels": data["labels"][mask],
            "individual_ids": ids[mask],
        }

    def get_labels_at_frame(
        self,
        group: str,
        sequence: str,
        frame: int,
        kind: str = "behavior",
        individual_id: Optional[int] = None,
    ) -> dict:
        """
        Get all labels at a specific frame.

        Args:
            group: Group name
            sequence: Sequence name
            frame: Frame index
            kind: Label kind (default "behavior")
            individual_id: Filter by individual ID if provided

        Returns:
            Dictionary with keys:
            - frames: np.ndarray of frame indices (should all equal frame)
            - labels: np.ndarray of behavior IDs
            - individual_ids: np.ndarray or None

        Raises:
            SegmentsOnlyLabels: The file is ``segments_v1``.
            MultiLabelRefused: The file is ``multi_label_v1``.
        """
        path, data = self._label_file(group, sequence, kind, None)
        label_format = str(data.get("label_format", ""))
        refuse_segments_only(label_format, path, "Dataset.get_labels_at_frame")
        refuse_multi_label(label_format, path, "Dataset.get_labels_at_frame")

        mask = data["frames"] == frame

        if individual_id is not None and "individual_ids" in data:
            ids = data["individual_ids"]
            mask &= (ids[:, 0] == individual_id) | (ids[:, 1] == individual_id)

        result = {
            "frames": data["frames"][mask],
            "labels": data["labels"][mask],
        }

        if "individual_ids" in data:
            result["individual_ids"] = data["individual_ids"][mask]
        else:
            result["individual_ids"] = None

        return result

    # ----------------------------
    # Tables that are converted when they are read
    # ----------------------------
    def prepared_tables(self, tables: Iterable[TableReference]) -> list[TableReference]:
        """Return *tables*, each one that is converted when read able to be opened.

        A :class:`~mosaic.core.pipeline.converted_table.ConvertedOnRead` gets the
        plan of its conversion: what its row and the variant's ``params.json``
        record, the input file of its raw file, and the media that the table is
        timed and bounded against. The media facts are read once for all of them.
        Call it for the entries that are read, their neighbors and their series
        members, before they are opened.

        Nothing is raised. Why an entry cannot be read is kept in its plan, and
        ``opened()`` raises it. A stored table is returned as it is, and without a
        table to prepare no file is read. No raw file is converted and nothing is
        written.

        Args:
            tables: The references, as
                :func:`~mosaic.core.pipeline.tracks_index.row_tables` of the rows
                of this dataset gives them.

        Returns:
            The references in the order of *tables*.
        """
        references = list(tables)
        on_read = [table for table in references if isinstance(table, ConvertedOnRead)]
        if not on_read:
            return references
        plans = iter(self._conversion_plans(on_read))
        return [
            dataclasses.replace(table, plan=next(plans))
            if isinstance(table, ConvertedOnRead)
            else table
            for table in references
        ]

    def _conversion_plans(
        self, tables: Sequence[ConvertedOnRead]
    ) -> list[ConversionPlan]:
        """The plan of each of *tables*, a failure to make one as its ``problem``."""
        unmade = "the tracks index or the dataset's media facts cannot be read"
        try:
            rows = tracks_rows(self)
            rows = rows[rows["run_id"].isin({table.variant for table in tables})]
            records = {
                (record["run_id"], record["group"], record["sequence"]): record
                for record in index_records(rows)
            }
            wanted = {(table.variant, table.entry) for table in tables}
            read = [
                (
                    str(run_id),
                    (str(group), str(sequence)),
                )
                in wanted
                for run_id, group, sequence in zip(
                    rows["run_id"], rows["group"], rows["sequence"], strict=True
                )
            ]
            entries = sorted({table.entry for table in tables})
            divisions = self.division_facts(entries)
            extents = self._media_extents(entries)
            tracks_root = self.get_root("tracks")
            drifted = {
                (str(variant), entry)
                for variant, of_variant in rows[read].groupby("run_id")
                for entry in media_drift(self, of_variant)
            }
        except MemoryError:
            raise
        except Exception as error:
            cause = f"{unmade}: {type(error).__name__}: {error}"
            return [
                ConversionPlan(
                    "",
                    "",
                    self.manifest_path,
                    problem=cause,
                    remedy="Repair it and read again.",
                )
                for _ in tables
            ]
        # Once per variant. A read that raises is not kept, so it fails the plans
        # of its own variant alone.
        sidecar_of = functools.cache(
            lambda variant: read_tracks_variant(tracks_root, variant)
        )
        plans: list[ConversionPlan] = []
        for table in tables:
            record = records.get((table.variant, *table.entry))
            try:
                plan = self._conversion_plan(
                    table,
                    record,
                    sidecar_of,
                    divisions.get(table.entry),
                    extents.get(table.entry),
                    drifted=(table.variant, table.entry) in drifted,
                )
            except MemoryError:
                raise
            except Exception as error:
                plan = ConversionPlan(
                    "",
                    "",
                    self.manifest_path,
                    problem=f"{type(error).__name__}: {error}",
                    remedy="Repair the cause and read again.",
                )
            plans.append(plan)
        return plans

    def _conversion_plan(
        self,
        table: ConvertedOnRead,
        record: Mapping[str, str] | None,
        sidecar_of: Callable[[str], VariantSidecar | None],
        division: OrderFacts | None,
        extent: _MediaExtent | None,
        *,
        drifted: bool,
    ) -> ConversionPlan:
        """The plan of *table* from its row *record* and the media of its entry.

        A problem that is known after the variant's params were read is kept
        beside them, because the command that a refusal names holds them.
        """
        if record is None or record["table_digest"] != table.table_digest:
            return ConversionPlan(
                "",
                "",
                self.manifest_path,
                problem="the row changed in the tracks index since it was found",
                remedy="Read the entry again.",
            )
        src_format = converted_format(record["producer"])
        if src_format is None:
            return ConversionPlan(
                "",
                "",
                self.manifest_path,
                problem=f"the row records no converter: {record['producer']!r}",
            )
        if table.link:
            return ConversionPlan(
                src_format,
                "",
                self.manifest_path,
                problem=(
                    f"the row is of the linked dataset {table.link!r}, and a table "
                    "that is converted when it is read is not read through a link"
                ),
                remedy=stored_table_remedy([source_row(self, record)]),
            )
        sidecar = sidecar_of(table.variant)
        version = "" if sidecar is None else sidecar.version
        try:
            converter, params = recorded_params(
                table.variant,
                src_format,
                sidecar,
                read_converter_params(record["converter_params"]),
                entry=table.entry,
                manifest=self.manifest_path,
            )
        except RecordRefused as error:
            return ConversionPlan(
                src_format,
                version,
                self.manifest_path,
                problem=error.cause,
                remedy=error.remedy,
            )
        except ValueError as error:
            return ConversionPlan(
                src_format,
                version,
                self.manifest_path,
                problem=str(error),
                record_unusable=True,
            )
        plan = ConversionPlan(
            src_format,
            version,
            self.manifest_path,
            params_json=params.model_dump_json(),
            source_md5=record["source_md5"],
            recorded_source=record["source_abs_path"],
        )
        if drifted:
            return dataclasses.replace(
                plan,
                problem=(
                    "the media of the entry changed since the table was measured, "
                    "which times and bounds it"
                ),
            )
        try:
            entry = table.entry
            hints = placed_hints(
                EntryHints(
                    group=entry[0],
                    sequence=entry[1],
                    fps=self._conversion_fps(converter, entry),
                ),
                division,
            )
            return dataclasses.replace(
                plan,
                companions=read_source_companions(record["source_companions"]),
                input_file=converter.input_file(
                    table.source, params, plan.source_md5, self._root_lookup()
                ),
                hints=hints,
                bounds=self._bounds_of(
                    entry, division, converter.output_schema, extent
                ),
            )
        except MemoryError:
            raise
        except Exception as error:
            return dataclasses.replace(
                plan,
                problem=(
                    f"the conversion of {table.source} cannot be prepared: "
                    f"{type(error).__name__}: {error}"
                ),
            )

    # ----------------------------
    # Load tracks (by group/sequence)
    # ----------------------------
    def load_tracks(
        self,
        group: str,
        sequence: str,
        prefer: str = "standard",
        auto_convert: bool = True,
        convert_params: dict[str, object] | None = None,
        run_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load an entry's tracks table, converting its raw file when it has none.

        A row whose table is converted when it is read is converted into a scratch
        file, which is removed again. Nothing in the dataset is written.

        Args:
            group: The entry's group.
            sequence: The entry's sequence.
            prefer: Only ``"standard"`` is implemented.
            auto_convert: Convert the raw file of an entry without tracks. Applies
                only while *run_id* is ``None``.
            convert_params: The converter's params for that conversion.
            run_id: The tracks variant to read, ``""`` for the tables without one.
                A named variant is read and never converted. ``None`` resolves the
                entry as a feature run does: a table without a variant loses to one
                with a variant, and two variants raise.

        Raises:
            AmbiguousTracksVariant: The entry has two variants and *run_id* is
                ``None``.
            FileNotFoundError: The index does not hold exactly one row of the entry
                in the variant *run_id*, the entry has no tracks and cannot be
                converted, or *run_id* is ``None`` and the camera of every table of
                the entry is unknown.
            SourceReadFailed: The entry's table is converted when it is read, and
                the conversion is refused or fails.
        """
        # Try standardized index first. Through the typed reader and the shared
        # variant selector, not a bare read_csv: the old spelling matched on
        # ``len(hit) == 1`` and so, the moment an entry carried two variants,
        # fell through to *re-converting* rather than reading the table it had.
        hit = variant_entry_rows(self, run_id, (group, sequence))
        if len(hit) == 1:
            (table,) = self.prepared_tables(row_tables(self, index_records(hit)))
            with table.opened() as path:
                return pd.read_parquet(path)

        if run_id is not None:
            raise self._unread_variant_error((group, sequence), run_id)

        if prefer != "standard":
            raise FileNotFoundError(
                f"No non-standard loader implemented for prefer='{prefer}'"
            )

        # Fallback: find in raw index and convert
        raw_idx = self.get_root("tracks_raw") / "index.csv"
        if not index_present(raw_idx):
            raise FileNotFoundError(
                "tracks_raw/index.csv not found; run index_tracks_raw first."
            )
        # Through the typed reader for the same reason convert_all_tracks is:
        # the mask below tolerated a NaN group, but the row it selects is handed
        # straight to convert_one_track, which would spell it "nan".
        df_raw = load_tracks_raw_index_frame(raw_idx)
        hit = df_raw[(df_raw["group"] == group) & (df_raw["sequence"] == sequence)]
        if len(hit) == 0:
            raise FileNotFoundError(
                f"No raw track for ({group}, {sequence}) found in tracks_raw/index.csv"
            )
        if not auto_convert:
            raise FileNotFoundError(
                f"Standardized track missing for ({group},{sequence}) and auto_convert=False"
            )

        std_path = self.convert_one_track(hit.iloc[0], params=convert_params or {})
        with StoredTable(std_path).opened() as path:
            return pd.read_parquet(path)

    def _unread_variant_error(self, entry: Entry, run_id: str) -> FileNotFoundError:
        """The error of a read of *entry* in a variant without one row for it."""
        rows = rows_in_scope(tracks_rows(self), [entry])
        held = sorted({text_cell(cell) for cell in rows["run_id"]})
        if run_id in held:
            msg = (
                f"the entry {entry_token(*entry)!r} has several rows in the tracks "
                f"index for the variant {run_id!r}, so none is read. Convert the "
                "entry again with overwrite=True and name the variant that it writes."
            )
            return FileNotFoundError(msg)
        has = ", ".join(repr(variant) for variant in held) or "none"
        msg = (
            f"the entry {entry_token(*entry)!r} has no tracks in the variant "
            f"{run_id!r}. Its variants: {has}. Name one of them, or convert or "
            "track the entry first."
        )
        return FileNotFoundError(msg)

    # --- Pipeline delegation methods ---

    def run_feature(
        self,
        feature: Any,
        overwrite: bool = False,
        parallel_workers: int | None = None,
        parallel_mode: str | None = "thread",
        overlap_frames: int = 0,
        filter_start_frame: int | None = None,
        filter_end_frame: int | None = None,
        filter_start_time: float | None = None,
        filter_end_time: float | None = None,
        check_output: bool = False,
        *,
        scope: Scope | None = None,
        tracks_run_id: str | None = None,
        labels_run_id: str | None = None,
        refit: bool = False,
        join: InputJoin | None = None,
        execution_id: str | None = None,
        owner: str = "",
        track: bool = True,
        progress_callback: "ProgressCallback | None" = None,
        cancel_token: "CancelToken | None" = None,
    ) -> Any:
        """Execute a feature extraction pipeline over the dataset.

        Runs the feature's ``fit()`` (if needed) and ``apply()`` phases over
        the chosen scope.  Input routing is determined by ``feature.inputs``:
        tracks (default), a single upstream feature result, or a multi-input set.

        Args:
            feature: Feature instance implementing the Feature protocol.
            scope: What to cover, as :class:`~mosaic.core.scope.Scope`.
                ``None``, the default, covers every entry the inputs resolve.
                ``Scope(entries=[...])`` names an arbitrary subset, unambiguous
                where sequence names repeat across groups.
                ``Scope(groups=[...], sequences=[...])`` narrows by name,
                combining as a cross product. A camera-addressed selector is
                refused with
                :class:`~mosaic.core.pipeline.ops.ScopeRefused`.
            tracks_run_id: Which tracks variant the ``"tracks"`` input
                resolves to. ``None`` lets each entry resolve to whichever
                variant it has; name one when a sequence carries two recipes and
                resolution declines to choose.
            overwrite: Re-run even if outputs exist for this run_id.
            parallel_workers: When >1 and the feature declares itself
                parallelizable, run the apply phase in parallel.
            parallel_mode: ``'thread'`` (default) or ``'process'`` execution
                backend when *parallel_workers* > 1.
            overlap_frames: Frames of context from the sequences on either side,
                for a feature computing across frames. Trimmed back off the
                output. Neighbors exist only inside a continuous group, whose
                sequences are time divisions of one recording on one frame axis.
                Any other entry reads only its own frames, and the run notes how
                many did on stderr. A feature that has not declared
                ``accepts_overlap`` is refused. Mutually exclusive with
                frame/time filters.
                See :func:`~mosaic.core.pipeline.run.run_feature`.
            filter_start_frame: Only include frames >= this value.
            filter_end_frame: Only include frames < this value.
            filter_start_time: Only include rows whose ``time`` is >= this
                many seconds.
            filter_end_time: Only include rows whose ``time`` is < this many
                seconds.
            check_output: A feature's own ``check_output`` validator always
                runs on a cached output before it is skipped, and an entry that
                fails it is recomputed. When True, each cached output is also
                read in full. When False (default), a cache hit otherwise
                requires the parquet to exist and the feature's validator, if
                it has one, to accept it.
            refit: Fit the run again under its run id, whatever its fit
                record says. See :func:`~mosaic.core.pipeline.run.run_feature`.
            join: How the later inputs of a step of several inputs merge onto
                the rows of input 0, ``None`` for the undeclared merge. See
                :func:`~mosaic.core.pipeline.run.run_feature`.
            execution_id: Reuse an externally minted ULID attempt id.
            owner: Free-form attribution recorded on the attempt's run-log.
            track: Record this attempt (status/progress/heartbeat) into an
                append-only JSONL run-log under ``<dataset_root>/.mosaic/runs/``
                (default). Set False to run without a trace.
            progress_callback: Optional progress backend (per-entry / per-epoch).
            cancel_token: Optional cooperative cancellation signal.

        Returns:
            A ``Result`` with ``feature`` and ``run_id`` (plus attempt-only
            ``execution_id``/``cache_hit``).  Pass directly to ``Inputs()`` to
            chain features.

        Example:
            ```python
            from mosaic.behavior.feature_library import SpeedAngvel, Inputs

            speed = SpeedAngvel()
            result = ds.run_feature(speed)

            # Chain into a downstream feature
            downstream = SomeFeature(Inputs((result,)))
            ds.run_feature(downstream)
            ```
        """
        from .pipeline.run import run_feature

        return run_feature(
            self,
            feature,
            scope=scope,
            overwrite=overwrite,
            parallel_workers=parallel_workers,
            parallel_mode=parallel_mode,
            overlap_frames=overlap_frames,
            filter_start_frame=filter_start_frame,
            filter_end_frame=filter_end_frame,
            filter_start_time=filter_start_time,
            filter_end_time=filter_end_time,
            check_output=check_output,
            tracks_run_id=tracks_run_id,
            labels_run_id=labels_run_id,
            refit=refit,
            join=join,
            execution_id=execution_id,
            owner=owner,
            track=track,
            progress_callback=progress_callback,
            cancel_token=cancel_token,
        )


# The hand-written ``_ensure_labels_index`` / ``_append_labels_index`` are gone:
# ``labels/<kind>/index.csv`` is now the typed ``LabelsIndexRow`` index, written
# only through ``write_labels_rows`` (which ``write_labels_row`` calls with one
# row) and read only through ``read_labels_index``.
