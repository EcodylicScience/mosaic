from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import sys
import tempfile
import threading
import time
import warnings
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from functools import cache, partial
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import ClassVar, Final, Literal, TYPE_CHECKING, get_args

import numpy as np
import pandas as pd
from pydantic import BaseModel

from mosaic.runlog import (
    EntryMeasure,
    NoRowReason,
    ProbeRecord,
    ResourceReport,
    labels_left_out_sentence,
)
from mosaic.version import installed_version
from mosaic.core._uncovered_labels import (
    LabeledFrames,
    UncoveredRows,
    UncoveredRowsWarning,
    collect_uncovered_rows,
    covered_by_entry,
    uncovered_rows_message,
)
from mosaic.core.annotations.tag_columns import tag_column
from mosaic.core.filter_bounds import TimeWindow, check_one_filter_per_boundary
from mosaic.core.helpers import UNLABELED, make_entry_key
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.scope import Scope, camera_scope_refusal, empty_selector_refusal
from mosaic.core.stored_paths import stored_form
from mosaic.core.typed_attribute import TypedAttributeType, TypedAttributeValue
from mosaic.core.wording import and_listed

from ._views import (
    ViewMissing,
    empty_view_tables,
    frame_camera,
    missing_view_causes,
    reads_no_entries,
    views_of,
    views_refusals,
)
from ._utils import (
    FeatureMeta,
    ResolvedScope,
    hash_params,
    json_ready,
)
from .admission import (
    EntriesInFlight,
    PeakSample,
    RowCostEstimate,
    WorkerBase,
    WorkerBases,
    admission_budget,
    grown_over_bases,
    larger_peak,
)
from .arena_guard import entry_arena_count, indexed_arena_rows
from .atomic_temps import sweep_atomic_temps
from .storage_names import derive_storage_name, feature_slug_of
from .cache_disposition import cached_entry_disposition
from .composition import blank_tracks_parts
from .column_contract import (
    ParamIs,
    check_input_columns,
    declared_provides,
    empty_output_condition,
    writes_no_rows,
)
from .converted_table import SourceReadFailed
from .definitions.fit_run import (
    ReferenceRead,
    missing_reference_file,
    param_runs_cell,
    read_run_references,
    refuse_missing_reference_files,
    refuse_rows_behind_offline_links,
    refuse_reference_without_inputs,
    refuse_unpinned_model,
    refuse_unpinned_reference,
    refuse_unusable_fit_run,
    refuse_unusable_reference_runs,
)
from .definitions.loader import (
    applied_definition,
    definition_ref_of,
    definition_run_references,
)
from .definitions.store import (
    DEFINITIONS_PACKAGE,
    DEFINITIONS_ROOT,
    DefinitionModelRefused,
    is_definition_slug,
)
from .entry_claim import INFLIGHT_REFRESH_SECONDS, held_run_root, renew_run_root_claim
from .error_kind import ClassifiedError, ErrorKind
from .file_digest import output_digest_or_blank
from .identity_scheme import (
    FEATURE_IDENTITY_SCHEME,
    read_identity_scheme,
    summary_join_pending,
    write_identity_scheme,
)
from .index import (
    OWN_STATE_PART,
    DriftReads,
    EntryCells,
    FeatureIndexRow,
    FitDrift,
    FitReference,
    RecordedTracksReads,
    feature_index,
    feature_index_path,
    feature_rows,
    feature_run_file,
    feature_run_root,
    feature_run_roots,
    feature_run_rows,
    current_entry_cells,
    has_feature_index,
    latest_feature_run_root,
    fit_drift,
    fit_state_cell,
    fit_state_root,
    missing_outputs_error,
    recorded_consumption,
    recorded_tracks_reads,
    refit_summary,
    resolve_artifact_file,
)
from .arena_index import entry_compositions
from .commit import commit_own_attempt
from .index_commit import IndexBuild, attempt_mode_active, write_index_file
from .input_join import InputJoin
from .input_size import (
    NO_COVARIATES,
    EntryCovariates,
    by_rows,
    entry_input_size,
    manifest_input_sizes,
    step_tracks_variants,
    tracks_covariates,
)
from .inventory.params import (
    BehaviorReadRecord,
    RunParams,
    TagReadRecord,
    TracksVariantWalk,
    linked_run_params,
    read_linked_run_params,
    read_run_params,
)
from .loading import (
    EMPTY_INPUT_REFUSALS,
    CROSS_JOIN_FEATURES,
    UNMATCHED_SAMPLE,
    EntryRowsMissing,
    JoinRefused,
    MultiInputAlignmentError,
    UnmatchedRows,
    entry_bounds_filters,
    entry_summary_join,
    expands_individuals,
    input_projection,
    join_refusal,
    load_entry_data,
    named_pair_filter,
    stacks_inputs,
    labels_for_rows,
    nn_pair_filter,
    resolve_sequence_identity,
)
from .manifest import (
    reads_as_holding_no_entry,
    FileSpecs,
    FilterFactory,
    Manifest,
    ManifestEntry,
    OverlapUnsupported,
    build_manifest,
    entries_read,
    iter_manifest,
    print_progress,
    skip_rows_missing,
    tracks_variants_for,
    unrun_feature_input,
    verify_overlap_supported,
)
from .op_identity import parse_op_run_id
from . import series_cell
from .series_cell import SeriesEnd
from .series_context import (
    SeriesLoad,
    SeriesSideLoad,
    MemberRows,
    StreamEvent,
    StreamFailure,
    StreamPart,
    StreamedEmpty,
    reads_recording_series,
    series_overlap_refusal,
)
from .series_layout import SeriesLayout, SeriesSide, series_sides
from .fit_scope import (
    FIT_SCOPE_NAME,
    FitReferenceInput,
    CannotFitAgain,
    FitEntryInputs,
    LinkedFitDrifted,
    derive_fit_scope,
    fit_inputs_digest,
    fit_references,
    fitted_by,
    list_run_root,
    read_fit_scope,
    read_fit_state_digest,
    records_fit_inputs,
    remove_saved_state,
    reported_fit_entries,
    saved_state_digest,
    saved_state_paths,
    write_fit_scope,
)
from .labels_source import (
    ResolvedLabelsSource,
    behavior_cells,
    behavior_cells_now,
    behavior_payload_entries,
    behavior_records,
    is_labels_source,
    labeled_frames,
    reads_revisions,
    resolve_labels_source,
    resolve_run_labels,
)
from .resolve import resolution_payload, resolve_references
from .rows_file import FeatureParams
from .run_errors import list_names
from .run_tables import RunTablesMissing, check_run_tables, remove_run_tables
from .sequence_index import SourceRoot, encode_entry_composition
from .track_space import (
    feature_track_spaces,
    recorded_output_space,
    refuse_unsupported_track_space,
    warn_of_unknown_spaces,
)
from .behavior_reads import BEHAVIOR_ROOT
from .clock_index import CLOCKS_ROOT
from .tag_reads import (
    TAGS_ROOT,
    ResolvedTagTable,
    TagCompositionRead,
    feature_tag_read,
    tag_compositions,
)
from .converted_table import ConvertedOnRead
from .stored_table import StoredTable
from .tracks_identity import converted_format
from .media_scale import (
    MEDIA_SCALE_UNRECORDED,
    entry_media_scale_cells,
    scale_cameras,
)
from .tracks_index import (
    tracklets_by_entry,
    tracklets_by_view_entry,
    tracks_compositions,
    UnknownCameraWarning,
    unknown_camera_message,
)
from .types.data_config import META_COLS
from .ops import IdentityDeferred, ScopeRefused
from .types.results import is_reference
from .types.feature import (
    BindsRunRoot,
    ReadsSeriesContext,
    SeriesContext,
    ReadsEntryVideo,
    ReadsMediaScale,
    ReadsTags,
    ResumesFits,
    SetsTracklets,
    SetsTracksCameras,
)
from mosaic.core.entry import Entry, parse_entry_key
from .types import (
    ArtifactSpec,
    ClosesResources,
    DefinitionModel,
    DependencyLookup,
    Feature,
    InputStream,
    Inputs,
    LabelsSource,
    NNResult,
    Result,
    ResultColumn,
    TrackInput,
    TracksColumn,
)
from .types.inputs import InputsLike
from .types.views import CameraViews
from .label_series import LabelRevisionRef
from .job import CancelToken, JobContext, job_context, report_empty_loads
from .entry_pool import EntryFailure, EntryPool, dataset_ref
from .entry_task import (
    EntryLoad,
    EntryReport,
    EntryTask,
    NeighborLoad,
    Overlap,
    PairFilter,
    probe_series_context,
    run_entry,
    run_entry_in_process,
    run_streamed_entry,
    stream_recording_part,
)
from .memory_watch import (
    MemorySample,
    MemoryWatch,
    process_nonreclaimable_bytes,
    process_rss_bytes,
)
from .pacing import PacedCollector, Pacer
from .parallelism import (
    EntryOverMemoryLimit,
    ParallelMode,
    process_capable,
    valid_admission_margin,
)
from .param_runs import RunReference, param_runs_moved
from .params_facts import params_equal_defaults, params_identity_digest
from .parquet_reader import (
    FooterRecord,
    ParquetFooterMemo,
    ParquetUnreadable,
    memoized_footers,
    output_n_rows,
)
from .process_pool import caller_guarded_process_pool, ignore_stop_signals
from .progress import ProgressCallback
from .refusal import ToolUnavailable
from .writers import default_check_output

if TYPE_CHECKING:
    from .inventory.params import InputSource
    from mosaic.core.dataset import Dataset

    from .plan_reads import PlanReads
    from .table_reference import TableReference


def build_output_path(group: str, sequence: str, run_root: Path) -> Path:
    """Build the parquet output path for a (group, sequence) entry."""
    return run_root / f"{make_entry_key(group, sequence)}.parquet"


def build_feature_meta(group: str, sequence: str, run_root: Path) -> FeatureMeta:
    """Build FeatureMeta for a (group, sequence) pair."""
    return FeatureMeta(
        group=group,
        sequence=sequence,
        out_path=build_output_path(group, sequence, run_root),
    )


def owes_no_row(
    reads: DriftReads,
    feature: Feature,
    resolved: ResolvedScope,
    run_root: Path,
    entry: Entry,
) -> bool:
    """Whether *entry* owes a run of *feature* no row and no output.

    It owes none when *run_root* holds no output of it and each input of the run
    holds no rows of it, as far as is known.
    """
    sources: list[InputSource] = list(resolved.feature_inputs)
    if "tracks" in feature.inputs.root:
        sources.append("tracks")
    return not build_output_path(
        *entry, run_root
    ).exists() and reads.inputs_hold_no_rows(
        sources,
        set(resolved.tracks_variants),
        entry,
        stacked=stacks_inputs(feature),
    )


def passes_output_check(feature: Feature, meta: FeatureMeta, root: Path) -> bool:
    """Whether *feature*'s own validator accepts the cached output of *meta*.

    A feature without a callable ``check_output`` accepts every output. A
    validator that raises must not abort the run, so a raise prints one line to
    standard error and counts as a failed check.

    Args:
        feature: The feature, built or not, whose validator is asked.
        meta: The entry and its output parquet.
        root: The run root that holds the output.

    Returns:
        ``False`` when the validator returns a falsy value or raises.
    """
    validator = getattr(feature, "check_output", None)
    if not callable(validator):
        return True
    try:
        return bool(validator(meta, root))
    except Exception as exc:
        print(
            f"[feature:{feature.name}] check_output raised for "
            f"({meta.group},{meta.sequence}): {exc}",
            file=sys.stderr,
        )
        return False


def entries_failing_output_check(
    ds: Dataset,
    feature: Feature,
    storage: str,
    run_id: str,
    entries: Iterable[Entry],
) -> frozenset[Entry]:
    """The *entries* whose cached output fails *feature*'s own validator.

    Each entry is checked against the first root of the run, the dataset's own
    first and then a linked dataset's, that holds its parquet. An entry with no
    parquet in any root is skipped, since coverage already counts it missing.

    Args:
        ds: The dataset whose run roots are read.
        feature: The feature, built or not, whose validator is asked.
        storage: The feature's storage directory name.
        run_id: The run whose outputs are checked.
        entries: The ``(group, sequence)`` entries to check.

    Returns:
        The failing entries. Empty for a feature with no callable
        ``check_output``.
    """
    if not callable(getattr(feature, "check_output", None)):
        return frozenset()
    roots = feature_run_roots(ds, storage, run_id)
    failing: set[Entry] = set()
    for group, sequence in entries:
        for root in roots:
            meta = build_feature_meta(group, sequence, root)
            if meta.out_path.exists():
                if not passes_output_check(feature, meta, root):
                    failing.add((group, sequence))
                break
    return frozenset(failing)


# --- Dependency resolution ---


def _build_result_lookup(
    ds: Dataset, feature_name: str, run_id: str | None
) -> DependencyLookup:
    """Build a (group, sequence) -> Path lookup for an upstream feature's run.

    Reads the upstream feature's index and resolves each entry's parquet path.
    Shared by the params-field and ``feature.inputs`` dependency-resolution
    paths in :func:`_resolve_dependencies`.

    A reference with ``run_id is None`` reaches the fallback below only when
    :func:`~mosaic.core.pipeline.resolve.resolve_references` found no run to pin,
    because the feature it names has not run. The lookup then raises
    :class:`~mosaic.core.pipeline.manifest.UnrunFeatureInput`, a
    ``FileNotFoundError``, for a missing index, which
    :func:`_resolve_dependencies` lets pass for a field the feature declares in
    ``optional_results``. Any other reference is pinned before the identifier is
    computed, so the fallback never reads a run the identifier does not name.
    """
    if not has_feature_index(ds, feature_name):
        raise unrun_feature_input(ds, feature_name)
    if run_id is None:
        run_id, _ = latest_feature_run_root(ds, feature_name)
    index_df = feature_run_rows(ds, feature_name, run_id, filter_ext=".parquet")
    lookup: DependencyLookup = {}
    missing: list[Path] = []
    for _, row in index_df.iterrows():
        group = str(row.get("group", ""))
        sequence = str(row.get("sequence", ""))
        abs_path = str(row.get("abs_path", ""))
        if not abs_path:
            continue
        # Resolve via the dataset (handles relative/relocated paths); check
        # existence here rather than trusting the raw stored string.
        resolved = ds.resolve_path(abs_path)
        if not resolved.exists():
            missing.append(resolved)
            continue
        lookup[(group, sequence)] = resolved
    if missing and not lookup:
        # Every resolved output is missing: dataset moved / non-portable paths.
        raise missing_outputs_error(feature_name, run_id, missing, len(index_df))
    if missing:
        print(
            f"[deps] feature {feature_name!r} run {run_id!r}: {len(missing)} of "
            f"{len(index_df)} output(s) missing; skipping.",
            file=sys.stderr,
        )
    return lookup


def _optional_results(feature: Feature) -> frozenset[str]:
    """The ``Result`` params fields *feature* can do without.

    Declared by the feature as ``optional_results``. Such a field that names no
    run and whose feature has none to name gets no lookup instead of failing the
    run. A field that names a run is required to resolve.
    """
    names: frozenset[str] = getattr(type(feature), "optional_results", frozenset())
    return names


def _optional_labels(feature: Feature) -> frozenset[str]:
    """The labels fields of *feature* that it can do without.

    Declared by the feature as ``optional_labels``. Such a field whose source
    resolves to no file gets no lookup instead of failing the run, and the
    feature reads the field's absence. A feature that draws ground truth, as the
    overlay does, renders without it where a dataset holds none.
    """
    names: frozenset[str] = getattr(type(feature), "optional_labels", frozenset())
    return names


def _current_fit_states(ds: Dataset, feature: Feature) -> dict[str, str]:
    """The fit-state digest of each pinned fit *feature* reads, by its field.

    Each is read from the root that
    :func:`~mosaic.core.pipeline.index.fit_state_root` resolves, the root the
    run loads that fit's state from.

    Returns:
        Each field of :func:`~.fit_scope.fit_references` mapped to its digest,
        ``""`` for a fit that no root holds or that records no digest.

    Raises:
        FitStateUnreadable: A fit's ``fit_scope.json`` cannot be read.
        AmbiguousArtifactFile: A pattern matches more than one file of a root.
    """
    states: dict[str, str] = {}
    for reference in fit_references(feature.params):
        root = fit_state_root(ds, reference)
        states[reference.field] = "" if root is None else read_fit_state_digest(root)
    return states


def _tag_composition_read(
    feature: Feature, table: ResolvedTagTable
) -> TagCompositionRead | None:
    """What the ``tags`` cells of a run of *feature* are digested over.

    Returns:
        The sequence tags *feature* reads, over the revision *table* is, or
        ``None`` for a feature that reads no tags.
    """
    if not isinstance(feature, ReadsTags):
        return None
    return TagCompositionRead(
        sequence_tags=feature.tag_read().sequence_tags, revision=table.ref
    )


def _add_root_compositions(
    scope: ResolvedScope, root: str, digests: Mapping[Entry, str]
) -> None:
    """Set each entry's composition under *root* in *scope*, keeping its other roots."""
    scope.compositions = {
        **scope.compositions,
        **{
            entry: {**scope.compositions.get(entry, {}), root: digest}
            for entry, digest in digests.items()
        },
    }


def _record_tag_read(
    feature: Feature, scope: ResolvedScope, table: ResolvedTagTable
) -> TagReadRecord | None:
    """Add each entry's digest of its named tag values to *scope*, under ``tags``.

    The digest is built from the table the run resolved. The run, its rows and
    its fit record agree on the revision they read, and the table is read once.

    Returns:
        The record of the revision *table* is, for ``params.json``, or ``None``
        for a *feature* that reads no tags.
    """
    read = _tag_composition_read(feature, table)
    if read is None:
        return None
    _add_root_compositions(
        scope, TAGS_ROOT, tag_compositions(table.table, read, scope.entries)
    )
    return TagReadRecord(
        sequence_tags=list(read.sequence_tags),
        origin_uuid=table.origin_uuid,
        revision=table.revision,
    )


def _record_behavior_read(
    scope: ResolvedScope, resolved: Mapping[str, ResolvedLabelsSource]
) -> tuple[BehaviorReadRecord, ...]:
    """Add each entry's digest of what the run read of its revisions, under ``behavior``.

    The digest is built from the resolutions that the run's identity came from, so
    the run, its rows and its fit record agree on the revisions they read and no
    revision is read again. A run that reads no revision records no composition.

    Args:
        scope: The run's resolved scope, whose compositions gain the cells.
        resolved: The resolution of each labels field of the feature.

    Returns:
        What the run read of each revision, for ``params.json``, empty for a run
        that read none.
    """
    records = behavior_records(resolved.values())
    if not records:
        return ()
    _add_root_compositions(
        scope, BEHAVIOR_ROOT, behavior_cells(resolved.values(), scope.entries)
    )
    return records


def _report_labels_left_out(
    ctx: JobContext, labels: Mapping[str, ResolvedLabelsSource]
) -> None:
    """Record each entry's losses from the revisions the run reads, once for the attempt.

    The counts come from the resolutions the run's identity came from, so they cover
    the events the run reads and nothing else. One ``labels_left_out`` event goes to
    the run-log for each entry that loses an event or a frame, whether the entry is
    computed or served from cache. The opener and the readers record nothing, so an
    entry that a feature opens several times has one event. The entry still runs on
    the labels that remain, and the run is not partial.

    Args:
        ctx: The attempt's context, whose started event precedes the call.
        labels: The resolution of each labels field of the feature.

    Raises:
        ValueError: A source's revisions hold no sequence of the run's entries, or it
            reads events and none of them maps to a linked object of the run's tracks
            variant, or its losses cannot be counted because the tracks variant is
            not known or a payload is not written.
    """
    counted = [source for source in labels.values() if source.reads]
    for source in counted:
        source.refuse_empty_lookup()
        source.refuse_unlinked_events()
    for source in counted:
        for entry, loss in sorted(source.losses.items()):
            if not loss.any_lost:
                continue
            key, revision = source.revision_of(entry)
            ctx.labels_left_out(
                make_entry_key(*entry),
                revision_key=key,
                revision=revision,
                unlinked_events=loss.unlinked_events,
                self_partner_events=loss.self_partner_events,
                overlap_frames=loss.overlap_frames,
            )


def _fit_input_record(
    ds: Dataset,
    feature: Feature,
    resolved: ResolvedScope,
    run_params_now: RunParams | None,
    tags: ResolvedTagTable | None,
    labels: Mapping[str, ResolvedLabelsSource],
) -> tuple[FitEntryInputs, ...] | None:
    """The cells of each entry a fit about to run reads, taken now.

    Called after ``load_state`` asked for a fit and before ``fit``. A fit
    pinned to its training set reads the entries it reports
    (:func:`~.fit_scope.reported_fit_entries`), a scope-dependent run its
    resolved scope, and any other fit that reads tags every entry the tag table
    holds and every entry the run resolved. An edit of a tagged entry and a
    first tag on an entry fitted without one each make it due a refit. An entry
    with no tags records the digest of no values. A fit that reads tags records,
    for each entry, the digest of the revision the run read, built from *tags*
    through :func:`tag_compositions`. A pinned revision and an unpinned one
    are recorded alike, an entry outside the run's scope has its digest, and the
    table is not read again. A fit that reads no tags records no entry: it fits
    from the fits it pins, whose states the record's ``via`` carries. An entry
    the run's inputs no longer hold is left out.

    A fit that reads a behavior revision records the cell the run built from its
    resolution, for each entry it records, and a scope-free one records each entry
    of the resolved scope and each sequence of every payload it read. A revision
    written since is not read again, so an edit after the fit moves the cells.

    Args:
        ds: The dataset the run belongs to.
        feature: The feature about to fit, after the ``load_state`` that asked
            for the fit.
        resolved: The scope the run resolved.
        run_params_now: The run's ``params.json`` document as this invocation
            built it, ``None`` when it could not be built.
        tags: The tag table the run resolved, ``None`` for a run that reads none.
        labels: The resolution of each labels field of *feature*.

    Returns:
        The cells of each entry, sorted by group and sequence, or ``None`` when
        there is no document to build them from.
    """
    if run_params_now is None:
        return None
    read = None if tags is None else _tag_composition_read(feature, tags)
    reads_revisions = bool(behavior_records(labels.values()))
    reported = reported_fit_entries(feature)
    if reported is not None:
        entries = reported
    elif feature.scope_dependent:
        entries = tuple(sorted(resolved.entries))
    elif (tags is not None and read is not None) or reads_revisions:
        named: set[Entry] = set(resolved.entries)
        if tags is not None and read is not None:
            named |= {(item.group, item.sequence) for item in tags.table.sequences}
        named |= behavior_payload_entries(labels.values())
        entries = tuple(sorted(named))
    else:
        entries = ()
    cells, held = current_entry_cells(
        DriftReads(ds),
        run_params_now,
        entries,
        tag_cells=None
        if tags is None or read is None
        else tag_compositions(tags.table, read, entries),
        behavior_cells=behavior_cells(labels.values(), entries)
        if reads_revisions
        else None,
    )
    return tuple(
        FitEntryInputs(group=group, sequence=sequence, cells=cells[(group, sequence)])
        for group, sequence in entries
        if (group, sequence) in held
    )


def _fit_reference_record(
    references: Mapping[str, ReferenceRead],
    reported: Sequence[Entry] | None,
    resolved: ResolvedScope,
) -> tuple[FitReferenceInput, ...] | None:
    """What a fit about to run reads of the runs that its params name, by entry.

    The entries are those that a fit pinned to its training set reports, and
    otherwise the resolved scope. The cells are those of the reads that the fit
    is handed.

    Returns:
        The entries sorted by group and sequence, or ``None`` for a run that
        names no other run.
    """
    if not references:
        return None
    entries = sorted(resolved.entries) if reported is None else reported
    return tuple(
        FitReferenceInput(
            group, sequence, param_runs_cell(references, (group, sequence))
        )
        for group, sequence in entries
    )


def input_manifest(
    ds: Dataset,
    feature: Feature,
    selector: Scope,
    *,
    tracks_run_id: str | None,
    join: InputJoin | None = None,
) -> tuple[Manifest, ResolvedScope]:
    """The manifest of *feature*'s inputs over *selector*.

    Built from the run's inputs, tracks variant, stacking, declared merge, declared
    roots and projection. The run builds it over the invocation's selector, and a fit
    pinned to its training set fitted again over the entries its load reports,
    whatever the invocation asks for. An entry the inputs do not hold is left
    out; under a declared merge an entry input 0 holds is kept, and its load
    refuses it when a later input lacks it. A selector naming no entry resolves
    none.

    Args:
        ds: The dataset the run belongs to.
        feature: The feature about to run.
        selector: The entries to build the manifest over.
        tracks_run_id: The tracks variant the run reads.
        join: The step's declared merge, ``None`` for the undeclared one.

    Returns:
        The manifest and the scope it resolved, both empty for a feature
        without inputs or views. A feature over views is resolved over each
        camera's variant or run.
    """
    if reads_no_entries(feature):
        return {}, ResolvedScope(selector=selector)
    return build_manifest(
        ds,
        feature.inputs,
        selector,
        tracks_run_id=tracks_run_id,
        stack=stacks_inputs(feature),
        consumed_roots=feature.consumed_roots,
        projection=input_projection(feature),
        join=join,
        series=reads_recording_series(feature),
        views=views_of(feature),
    )


def _resolve_dependencies(
    ds: Dataset,
    feature: Feature,
    labels: Mapping[str, ResolvedLabelsSource],
    tags: ResolvedTagTable | None = None,
    *,
    entries: Iterable[Entry],
    references: Mapping[str, ReferenceRead],
) -> tuple[dict[str, Path], dict[str, DependencyLookup]]:
    """Resolve upstream dependencies from params fields and feature inputs.

    Returns (artifact_paths, dependency_lookups) where:
    - artifact_paths maps field name to resolved file/directory Path
    - dependency_lookups maps field name (or ``_input_<i>`` for Results
      referenced via ``feature.inputs``) to a :data:`DependencyLookup`, which maps
      each ``(group, sequence)`` to a ``Path``, or to a ``RevisionLabels`` for a
      labels source that reads a behavior revision

    *labels* holds the resolution of each labels field of *feature*, by field. A
    field's lookup is the one its resolution answers, the read of the index that
    the run's identity terms came from.

    *entries* are the entries the run covers. A feature that reads the tag table
    also gets the ``"_tags"`` lookup, which maps each of them to the file of
    *tags*. The table is the revision the caller resolved for the run's identity,
    so this reads no series index and cannot meet a revision written since.

    *references* holds what :func:`~.definitions.fit_run.read_run_references`
    read of each run that a definition names. Its field gets the paths of that
    read, also when there are none.

    Each pinned fit of :func:`~.fit_scope.fit_references` resolves through
    :func:`~mosaic.core.pipeline.index.fit_state_root`: a ``DefinitionModel`` to
    the root of its fit's saved state, an ``ArtifactSpec`` to the file its
    pattern names in that root. The state a run loads and the digest it records
    then come from one root. An unpinned ``ArtifactSpec`` resolves to the file
    its pattern names in the latest run of its feature.

    Raises:
        IdentityDeferred: *feature* reads the tag table and *tags* is ``None``.
        ValueError: *tags* has no file to read, or a ``DefinitionModel`` names
            no run.
    """
    from .index import latest_feature_run_root as _latest_feature_run_root

    params = feature.params
    artifact_paths: dict[str, Path] = {}
    dependency_lookups: dict[str, DependencyLookup] = {}

    pinned_fits = fit_references(params)
    for reference in pinned_fits:
        root = fit_state_root(ds, reference)
        if root is None:
            continue
        path = (
            root
            if reference.pattern is None
            else resolve_artifact_file(
                reference.field, reference.feature, root, reference.pattern
            )
        )
        if path is not None:
            artifact_paths[reference.field] = path
    pinned_fields = {reference.field for reference in pinned_fits}

    for field_name, read in references.items():
        dependency_lookups[field_name] = dict(read.paths)

    for field_name in type(params).model_fields:
        if field_name in pinned_fields or field_name in references:
            continue
        value = getattr(params, field_name)

        match value:
            case NNResult():
                # Pair filter -- resolved separately by named_pair_filter
                continue

            case DefinitionModel(feature=str(feature_name), run_id=None) if (
                feature_name
            ):
                # resolve_references refuses an unpinned model first. Pinning it
                # here would guess among the fits and applies of one storage.
                msg = (
                    f"Field {field_name!r} names no run of {feature_name!r}. A "
                    f"model is applied from one fit, named by its run id."
                )
                raise ValueError(msg)

            case DefinitionModel():
                # Resolved through fit_state_root above when pinned.
                continue

            case ArtifactSpec(feature=str(feature_name), pattern=str(pattern)):
                if not feature_name:
                    continue
                # An unpinned spec. resolve_references pins every spec before
                # the identifier is computed, and this branch serves a caller
                # skipping it. See _build_result_lookup for why it survives.
                _, dep_root = _latest_feature_run_root(ds, feature_name)
                resolved_file = resolve_artifact_file(
                    field_name, feature_name, dep_root, pattern
                )
                if resolved_file is not None:
                    artifact_paths[field_name] = resolved_file

            case Result(feature=str(feature_name), run_id=_run_id):
                if not feature_name:
                    continue
                if feature_name == "nearest-neighbor":
                    msg = (
                        f"Field '{field_name}' references the nearest-neighbor "
                        f"feature but is typed as Result, not NNResult"
                    )
                    raise TypeError(msg)
                try:
                    dependency_lookups[field_name] = _build_result_lookup(
                        ds, feature_name, _run_id
                    )
                except (FileNotFoundError, ValueError):
                    # A field the feature can do without, left unpinned because
                    # the feature it names has not run: no lookup, and the
                    # feature reads the field's absence.
                    if _run_id is None and field_name in _optional_results(feature):
                        continue
                    raise

            case LabelsSource(kind=str(kind)):
                if not kind:
                    continue
                lookup = labels[field_name].lookup
                if not lookup and field_name in _optional_labels(feature):
                    continue
                if not lookup:
                    msg = (
                        f"Labels lookup is empty for kind={kind!r}, "
                        f"required by field '{field_name}'"
                    )
                    raise FileNotFoundError(msg)
                dependency_lookups[field_name] = lookup

            case _:
                pass

    # Also resolve dependencies referenced via feature.inputs (typed Result
    # items), not just params fields. A feature reads an input's lookup by its
    # ``_input_<position>`` key. Every input here has already resolved in
    # build_manifest, which refuses one naming no stored run.
    for idx, result in enumerate(feature.inputs.feature_inputs):
        try:
            lookup = _build_result_lookup(ds, result.feature, result.run_id)
        except FileNotFoundError:
            if result.run_id is None or not reads_as_holding_no_entry(
                ds, result.feature, result.run_id
            ):
                raise
            continue
        if lookup:  # an empty lookup adds no key
            dependency_lookups[f"_input_{idx}"] = lookup

    if isinstance(feature, ReadsTags):
        if tags is None:
            raise IdentityDeferred(
                feature.name,
                "the tag table has not been resolved for this run, so there is no "
                "revision of the tags series to read",
            )
        if tags.path is None:
            msg = "a tag table that has not been written has no file to read"
            raise ValueError(msg)
        dependency_lookups["_tags"] = {entry: tags.path for entry in entries}

    return artifact_paths, dependency_lookups


# --- Resource release ---


def _close_feature(feature: Feature) -> None:
    """Call ``close()`` on *feature* when it declares :class:`ClosesResources`.

    ``run_feature`` calls this for the run's own instance, and
    :func:`_rebuilt_feature` and :func:`_built_feature` for a worker's, each from a
    ``finally`` or an ``except`` around their work on the instance. A ``close()``
    that raises is reported on standard error and does not replace the exception
    or the result of that work.
    """
    if isinstance(feature, ClosesResources):
        try:
            feature.close()
        except Exception as exc:
            print(f"[feature:{feature.name}] close() raised: {exc}", file=sys.stderr)


# --- Process worker ---


def _hand_tracks_cameras(feature: object, cameras: Mapping[Entry, str]) -> None:
    """Call ``set_tracks_cameras`` with a copy of *cameras* when *feature* has it."""
    if isinstance(feature, SetsTracksCameras):
        feature.set_tracks_cameras(dict(cameras))


def _hand_tracklets(feature: object, tracklets: Mapping[Entry, bool | None]) -> None:
    """Call ``set_tracklets`` with a copy of *tracklets* when *feature* declares it."""
    if isinstance(feature, SetsTracklets):
        feature.set_tracklets(dict(tracklets))


@dataclass(frozen=True)
class FeatureBuild:
    """What a process worker builds the run's feature from.

    It crosses to each worker once, in the pickled process object of the worker's
    spawn, as the arguments of :func:`start_feature_worker`.

    Attributes:
        module_name: The module that defines the feature's class.
        class_name: The class's name in that module.
        inputs_dump: The feature's inputs, as ``model_dump`` gives them.
        params_dump: The feature's params, as ``model_dump`` gives them.
        run_root: The run root that ``load_state`` reads the fitted state from.
        artifact_paths: The paths of the artifacts ``load_state`` is handed.
        dependency_lookups: The lookups ``load_state`` is handed.
        manifest_path: The dataset's manifest, from which a feature that declares
            ``bind_dataset`` is bound and a feature definition's module is found.
            ``None`` binds nothing.
        tracklets: Each entry's ``carries_tracklets`` answer, handed to a feature
            that declares ``set_tracklets``. ``None`` hands it an empty map.
        tracks_cameras: The camera of the tracks behind each entry, handed to a
            feature that declares ``set_tracks_cameras``.
    """

    module_name: str
    class_name: str
    inputs_dump: dict[str, object]
    params_dump: dict[str, object]
    run_root: str
    artifact_paths: dict[str, str]
    dependency_lookups: dict[str, DependencyLookup]
    manifest_path: str | None
    tracklets: Mapping[Entry, bool | None] | None
    tracks_cameras: Mapping[Entry, str]

    @classmethod
    def of(
        cls,
        feature: Feature,
        *,
        state_root: Path,
        artifact_paths: Mapping[str, Path],
        dependency_lookups: Mapping[str, DependencyLookup],
        manifest_path: Path | None,
        tracklets: Mapping[Entry, bool | None] | None,
        tracks_cameras: Mapping[Entry, str],
    ) -> FeatureBuild:
        """The build of the run's *feature*, its state loaded from *state_root*."""
        return cls(
            module_name=feature.__module__,
            class_name=type(feature).__name__,
            inputs_dump=feature.inputs.model_dump(),
            params_dump=feature.params.model_dump(),
            run_root=str(state_root),
            artifact_paths={name: str(path) for name, path in artifact_paths.items()},
            dependency_lookups=dict(dependency_lookups),
            manifest_path=None if manifest_path is None else str(manifest_path),
            tracklets=tracklets,
            tracks_cameras=dict(tracks_cameras),
        )


def _built_feature(build: FeatureBuild) -> Feature:
    """Build the run's feature in a worker process, with its state loaded.

    If the feature declares ``bind_dataset`` (e.g. InteractionCropPipeline,
    EgocentricCropPipeline, FeralFeature), reconstruct the Dataset from its
    manifest in this worker and bind it. Without this, features that read
    media via ``self._ds.resolve_media(...)`` crash with
    ``'NoneType' object has no attribute 'resolve_media'`` because the
    main-process bind at ``run_feature`` doesn't propagate across process
    workers. Features without ``bind_dataset`` are unaffected.

    A feature that declares ``set_tracklets`` is handed the build's tracklets,
    the map ``run_feature`` built once for the run, before ``load_state``.
    ``None`` hands it an empty map. One that declares ``set_tracks_cameras``
    is handed the build's tracks cameras then too.

    A fitting definition given a model is narrowed to an apply, as the run's own
    instance is.

    A feature definition's module lives in the dataset, not on the import path.
    For a module under ``mosaic_definitions.`` the worker first opens the
    manifest at the build's ``manifest_path``, which creates nothing, and
    registers the dataset's definitions directory with the definition finder.
    The import then runs the loader's checks as every load does. The class
    therefore has the same ``name`` and ``__mosaic_definition__`` as the one the
    run built.

    Raises:
        Exception: Whatever the import, the validation of the inputs, the
            construction, ``bind_dataset``, ``set_tracklets`` or ``load_state``
            raises. The instance built is closed first, because ``bind_dataset``
            and ``load_state`` may each acquire the resource that ``close()``
            releases.
    """
    from mosaic.core.pipeline.definitions.loader import narrow_to_apply

    if build.manifest_path is not None and build.module_name.startswith(
        f"{DEFINITIONS_PACKAGE}."
    ):
        from mosaic.core.dataset import open_dataset
        from mosaic.core.pipeline.definitions.loader import register_definitions_root

        register_definitions_root(
            open_dataset(build.manifest_path, ensure_roots=False).get_root(
                DEFINITIONS_ROOT
            )
        )
    mod = importlib.import_module(build.module_name)
    cls = getattr(mod, build.class_name)
    # An empty list is what a feature over views takes. The base class refuses
    # it, so the feature's own class reads it.
    inputs_type = Inputs if build.inputs_dump else cls.Inputs
    inputs_obj = inputs_type.model_validate(build.inputs_dump)
    feature = cls(inputs_obj, build.params_dump)
    narrow_to_apply(feature)
    try:
        if build.manifest_path is not None and hasattr(feature, "bind_dataset"):
            from mosaic.core.dataset import open_dataset

            feature.bind_dataset(open_dataset(build.manifest_path, ensure_roots=False))
        _hand_tracklets(feature, build.tracklets if build.tracklets is not None else {})
        _hand_tracks_cameras(feature, build.tracks_cameras)
        feature.load_state(
            Path(build.run_root),
            {name: Path(path) for name, path in build.artifact_paths.items()},
            build.dependency_lookups,
        )
    except BaseException:
        _close_feature(feature)
        raise
    return feature


@contextmanager
def _rebuilt_feature(build: FeatureBuild) -> Generator[Feature]:
    """Build the run's feature in a worker process as for apply, and close it after.

    The build is :func:`_built_feature`'s. Only this use refers to the instance, so
    it is closed on exit.
    """
    feature = _built_feature(build)
    try:
        yield feature
    finally:
        _close_feature(feature)


class FeatureWorker:
    """A process worker's feature, built at its first task and applied to every task.

    The first task builds the feature from the build arguments
    (:func:`_built_feature`), and the instance then serves every later task of
    the pool's life, as the run's own instance serves every entry in thread
    mode. A build that raises keeps no instance and fails that task as its
    entry's error. The next task builds again, so a transient read error in
    ``load_state`` costs one entry, and a build that always fails fails every
    entry.
    """

    def __init__(self, build: FeatureBuild) -> None:
        self._build = build
        self._feature: Feature | None = None

    def run(self, task: EntryTask) -> EntryReport | EntryFailure:
        """Compute *task*'s entry with the feature, built first when none is held.

        The worker reads the entry's input itself, writes the entry's output
        (:func:`~mosaic.core.pipeline.entry_task.run_entry_in_process`), and reads
        its memory measure after the write. Its base is read after the build and
        before the load.

        Returns:
            The report of the output written or of a load of no rows, with the
            worker's own memory and, when this task built the feature, the build's
            seconds, or the failure of the load (an input failure), the trim or
            the write (an output failure, an ``OSError`` above all).

        Raises:
            Exception: The entry's error: a failed build, missing pair rows, a
                missing input column, an arena-blind input that spans arenas,
                whatever ``apply`` raises, or a trim or an Arrow conversion that
                refuses the entry's data.
        """
        feature = self._feature
        build_seconds = 0.0
        if feature is None:
            started = time.monotonic()
            feature = _built_feature(self._build)
            build_seconds = time.monotonic() - started
            self._feature = feature
        outcome = run_entry_in_process(feature, task)
        if isinstance(outcome, EntryFailure):
            return outcome
        return replace(outcome, build_seconds=build_seconds)


_feature_worker: FeatureWorker | None = None
"""The feature worker of this process, set by :func:`start_feature_worker`."""


def start_feature_worker(build: FeatureBuild) -> None:
    """Make this process's :class:`FeatureWorker` from *build*, as a pool's initializer.

    It builds nothing: an initializer that raises breaks the pool, and a build
    that fails is its task's error instead.

    It first makes SIGTERM and SIGINT do nothing in the worker
    (:func:`~mosaic.core.pipeline.process_pool.ignore_stop_signals`), so a stop
    signal to the process group lets the worker finish the entry it holds and
    leaves the end of the run to the run's own process: its cancel handler cancels
    the run, which records the outputs in flight and ends ``cancelled``, and
    without one SIGINT raises ``KeyboardInterrupt`` there. The worker stays in the
    group, so a SIGKILL of the group still ends it, and it ends with the run's
    process (:func:`~mosaic.core.pipeline.process_pool.caller_guarded_process_pool`).
    A second SIGTERM or SIGINT to a run's process with the cancel handler kills its
    workers (:func:`~mosaic.core.pipeline.job.install_signal_handler`).
    """
    global _feature_worker
    ignore_stop_signals()
    _feature_worker = FeatureWorker(build)


def process_entry_worker(task: EntryTask) -> EntryReport | EntryFailure:
    """Compute *task* in a worker process with the process's :class:`FeatureWorker`.

    Raises:
        RuntimeError: This process was not started by :func:`start_feature_worker`.
        Exception: The entry's error, as :meth:`FeatureWorker.run` gives it.
    """
    worker = _feature_worker
    if worker is None:
        msg = "a process worker computes an entry only after start_feature_worker"
        raise RuntimeError(msg)
    return worker.run(task)


def process_worker_base(build: FeatureBuild) -> WorkerBase:
    """Build the feature in a worker process as for apply, and return the worker's memory.

    Nothing is applied. The figures are what one process worker holds before it reads
    an entry's input: an interpreter, the feature's imports and its loaded state.

    Returns:
        The worker's resident memory in bytes, 0 where it cannot be measured, and
        its anonymous and shared memory, ``None`` where ``/proc`` does not give it.
    """
    with _rebuilt_feature(build):
        return WorkerBase(
            rss_bytes=process_rss_bytes(),
            nonreclaimable_bytes=process_nonreclaimable_bytes(),
        )


# --- Filter factory ---


def _make_filter_factory(
    ds: Dataset,
    manifest: Manifest,
    pair_filter_spec: NNResult | None,
    frame_start: int | None,
    frame_end: int | None,
    time_window: TimeWindow = TimeWindow(),
) -> FilterFactory | None:
    """Build a filter factory for iter_manifest.

    The factory takes the key of an entry of *manifest* or of one of its
    neighbors, which can lie outside the run's scope.

    Returns None when no filtering is needed (no pair filter, no frame range, no
    time window).
    """
    has_frame_filter = frame_start is not None or frame_end is not None
    if pair_filter_spec is None and not has_frame_filter and not time_window.is_set:
        return None

    entry_map = entries_read(manifest) if pair_filter_spec is not None else {}

    def factory(entry_key: str) -> list[Callable[[pd.DataFrame], pd.DataFrame]]:
        filters: list[Callable[[pd.DataFrame], pd.DataFrame]] = []
        if pair_filter_spec is not None:
            group, sequence = resolve_sequence_identity(entry_key, entry_map)
            nn_filter = nn_pair_filter(ds, group, sequence, pair_filter_spec)
            if nn_filter is not None:
                filters.append(nn_filter)
        filters.extend(
            entry_bounds_filters(entry_key, frame_start, frame_end, time_window)
        )
        return filters

    return factory


def _in_recording_order(manifest: Manifest, layout: SeriesLayout) -> Manifest:
    """Return *manifest* with its entries in the order of *layout*'s recordings.

    A recording's entries come together, in recording order. Recordings follow
    the layout's key order.

    Raises:
        ValueError: If an entry of *manifest* is no member of *layout*.
    """
    by_entry = {(entry.group, entry.sequence): key for key, entry in manifest.items()}
    ordered = {
        by_entry[member.entry]: manifest[by_entry[member.entry]]
        for recording in layout.recordings
        for member in recording.members
        if member.entry in by_entry
    }
    if len(ordered) != len(manifest):
        lost = sorted(set(manifest) - set(ordered))
        msg = f"the series layout holds no member for the entries {lost}"
        raise ValueError(msg)
    return ordered


def fit_input_stream(
    feature: Feature,
    manifest: Manifest,
    filter_factory: FilterFactory | None,
    cross_join: bool,
    widens_individuals: bool,
    join: InputJoin | None = None,
    layout: SeriesLayout | None = None,
) -> InputStream:
    """The frames ``feature.fit`` reads: the ones its ``apply`` reads, checked alike.

    A fit reads the frames that apply reads, and an entry lacking a declared
    column fails the fit with the message apply's check gives. ``run_feature`` and
    ``mosaic pipeline verify`` (:mod:`~mosaic.core.pipeline.verify`) build the
    stream here, so a verification fits on what the run fitted on. An entry
    without pair rows to widen onto, or one that the step's declared merge *join*
    refuses, is skipped, and apply reports it.

    With a *layout* (a run that reads its series across a recording) the stream
    yields the entries in recording order, recording by recording and member by
    member, and ``InputStream.parts`` names each entry's recording part. Without
    one the stream keeps the manifest's order and ``parts`` is empty.
    """
    if layout is not None:
        manifest = _in_recording_order(manifest, layout)
        parts = {
            key: layout.part_of((entry.group, entry.sequence))
            for key, entry in manifest.items()
        }
    else:
        parts = {}

    def input_factory() -> Iterator[tuple[str, pd.DataFrame]]:
        for entry_key, frame in iter_manifest(
            manifest,
            filter_factory=filter_factory,
            cross_join=cross_join,
            expands_individuals=widens_individuals,
            on_rows_missing=skip_rows_missing,
            join=join,
        ):
            check_input_columns(
                feature,
                frame.columns,
                numeric=frame.select_dtypes(include="number").columns,
            )
            yield entry_key, frame

    return InputStream(input_factory, n_entries=len(manifest), parts=parts)


# --- Main entry point ---


class MissingScopeDeclaration(AttributeError):
    """A feature reached identity computation without declaring ``scope_dependent``.

    Subclasses ``AttributeError`` because that is what the bare attribute read
    below used to raise, so any caller already handling it keeps working -- but
    it names the feature, which a bare ``AttributeError: 'EgocentricCrop' object
    has no attribute 'scope_dependent'`` does only by accident of the repr.

    A ``ClassVar`` default on the protocol would not solve it. A default would
    let the next feature ship with no declaration at all and inherit ``False``
    without an error, the wrong answer for any feature that fits from its
    stream. Each feature owes the declaration, and its absence is an error.
    """


class MissingConsumedRootsDeclaration(AttributeError):
    """A feature reached identity computation without declaring ``consumed_roots``.

    The same argument as :class:`MissingScopeDeclaration`, one field over. A
    default of ``()`` would let the next feature that opens video ship
    undeclared and claim to read no root. The per-entry delete set reads this
    declaration, and an empty one is a stale crop nothing deletes.
    """


class MissingOverlapDeclaration(AttributeError):
    """A feature was asked to run with overlap without declaring ``accepts_overlap``.

    The same argument as :class:`MissingScopeDeclaration`, one field over, and
    raised only when ``overlap_frames > 0`` -- the question does not arise
    otherwise, and making every feature answer it before it can be run at all
    would be a migration with no safety in it.
    """


def require_overlap_capable(feature: Feature, overlap_frames: int) -> None:
    """Refuse a feature that has not declared it can be handed several entries.

    With overlap, ``apply`` receives rows from the neighboring entries as well
    as its own, so ``group`` and ``sequence`` are no longer constant down the
    frame -- which the loader's ``ALIGN_COLS`` documents as an invariant, and
    which a good half of the library relies on without saying so. A feature that
    reads its identity from row 0 stamps its neighbor's name onto every output
    row; one that opens media for that identity reads the wrong video.

    Only the feature knows, so the feature declares it, and an undeclared one is
    an error rather than a default.
    """
    if not hasattr(feature, "accepts_overlap"):
        name = getattr(feature, "name", type(feature).__name__)
        raise MissingOverlapDeclaration(
            f"feature {name!r} ({type(feature).__name__}) declares no "
            f"'accepts_overlap', so whether it can be handed a frame spanning "
            f"several sequences is unknown. Declare it: True if apply() reads "
            f"nothing from the frame that is only true of one entry -- no "
            f"df[...].iloc[0] identity, no media opened for it -- False otherwise."
        )
    if not feature.accepts_overlap:
        name = getattr(feature, "name", type(feature).__name__)
        msg = (
            f"overlap_frames={overlap_frames} but feature {name!r} declares "
            f"accepts_overlap = False, so it must be given one sequence at a "
            f"time. Run it with overlap_frames=0."
        )
        raise OverlapUnsupported(msg)


class AllEntriesFailed(RuntimeError):
    """Every entity the run attempted raised, so the run is a failure.

    A run that loses *some* entities is partial: the work it did is durable and
    worth keeping, and the caller learns what is missing from
    ``Result.failed_entries``. A run that loses *all* of them produced nothing,
    and reporting that as finished is the defect this closes -- the CLI exits 0
    and mosaic-queue maps exit 0 to a ``finished`` ledger row.

    Guarded on having had work to do. An empty scope is a legitimate outcome
    (a narrowed selector, a global feature with no pipeline inputs), and
    ``all([])`` would otherwise turn every one of those into a failure.
    """


class InputWritesNoColumns(ClassifiedError, ValueError):
    """The run reads per entry a run whose tables are empty.

    Such a run writes only a sample (``Provides.is_empty``), or its feature's
    ``empty_output_when`` holds for the params it recorded. The loader drops each
    empty table, and the run is refused before it fits.

    Attributes:
        feature: The name of the feature that was to run.
        storage: The storage name of the run that is read.
        producer: The slug of the feature behind it.
        field: The params field that names the run, ``None`` for an input.
        condition: The condition that the recorded params meet, ``None`` for an
            empty declared output.
        run_id: The run that is read.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"

    def __init__(
        self,
        feature: str,
        storage: str,
        producer: str,
        *,
        field: str | None = None,
        condition: ParamIs | None = None,
        run_id: str | None = None,
    ) -> None:
        self.feature: str = feature
        self.storage: str = storage
        self.producer: str = producer
        self.field: str | None = field
        self.condition: ParamIs | None = condition
        self.run_id: str | None = run_id
        where = "its inputs" if field is None else field
        lead = f"{feature} cannot read {storage!r} through {where}. "
        if condition is not None:
            reason = _unwritten_run_reason(storage, producer, condition, run_id)
        elif field is None:
            reason = (
                f"{producer} writes only its sample and an empty table for each "
                f"entry. Read the inputs of that {producer} run, and its sample "
                "through a params field"
            )
        else:
            reason = (
                f"{producer} writes only its sample and an empty table for each "
                "entry. Name a run that writes rows"
            )
        super().__init__(lead + reason)


def _unwritten_run_reason(
    storage: str, producer: str, condition: ParamIs, run_id: str | None
) -> str:
    """Why the run *run_id* holds no rows, and what to run instead.

    A fitted ``global-tsne`` can also be mapped by a second run, which takes
    ``perplexity`` and ``mapping`` from its own params. The unmapped run's id
    holds no ``mapping``, so there is none to repeat.
    """
    value = (
        "false" if condition.negated and condition.equals is None else "as it was set"
    )
    reason = (
        f"Run {run_id} of {producer} was made with {condition.field} {value}, so "
        "its table for each entry is empty. "
    )
    if producer != "global-tsne":
        return f"{reason}Change {condition.field} and read the new run"
    model = json.dumps({"feature": storage, "run_id": run_id})
    return (
        f"{reason}Run {producer} with {condition.field} true, or with model {model}, "
        f"the perplexity of run {run_id} and the mapping settings meant for the new "
        "run, and read the new run. A run given a model takes neither perplexity nor "
        "mapping from the fit"
    )


def _refuse_reads_of_empty_tables(ds: Dataset, feature: Feature) -> None:
    """Refuse a run of *feature* that reads per entry a run without rows.

    Each input is read per entry, and so is each params field that holds a
    ``Result`` and each run of a ``CameraViews`` field. An ``ArtifactSpec`` and a
    ``DefinitionModel`` read a file of the run root instead.

    Raises:
        InputWritesNoColumns: Such a run writes no rows.
    """
    for result in feature.inputs.feature_inputs:
        _refuse_empty_tables(ds, feature.name, result, None)
    params = feature.params
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if isinstance(value, CameraViews):
            for camera, view in value.ordered():
                if isinstance(view, Result):
                    _refuse_empty_tables(
                        ds, feature.name, view, f"{field_name}[{camera}]"
                    )
            continue
        if not is_reference(value) or not value.feature:
            continue
        if isinstance(value, ArtifactSpec | DefinitionModel):
            continue
        _refuse_empty_tables(ds, feature.name, value, field_name)


def _refuse_empty_tables(
    ds: Dataset, reader: str, result: Result[str], field_name: str | None
) -> None:
    """Refuse *reader* when the run that *result* names wrote no rows.

    The condition of the producer's ``empty_output_when`` is read off the params
    that the run recorded. A run without readable params is accepted.

    Raises:
        InputWritesNoColumns: The producer declares ``Provides.is_empty``, or its
            condition holds for the recorded params.
    """
    from .graph.resolve import feature_class_for_slug

    producer = feature_slug_of(result.feature)
    cls = feature_class_for_slug(producer_version(ds, result, producer))
    if cls is None:
        return
    condition = empty_output_condition(cls)
    values: dict[str, JsonValue] = {}
    if condition is not None and result.run_id is not None:
        recorded = read_linked_run_params(ds, result.feature, result.run_id).params
        if recorded is not None:
            values = JSON_OBJECT.validate_python(recorded.params)
    if not writes_no_rows(cls, values):
        return
    provides = declared_provides(cls)
    static = provides is not None and provides.is_empty
    raise InputWritesNoColumns(
        reader,
        result.feature,
        producer,
        field=field_name,
        condition=None if static else condition,
        run_id=result.run_id,
    )


def producer_version(ds: Dataset, result: Result[str], producer: str) -> str:
    """The slug of the version of *producer* that wrote the run *result* pins.

    A definition's run records its version, and every other run is named by
    *producer*, as is an unpinned *result* or a run that records none.
    """
    if result.run_id is None or not is_definition_slug(producer):
        return producer
    params = read_linked_run_params(ds, result.feature, result.run_id)
    recorded = None if params.params is None else params.params.definition
    return producer if recorded is None else recorded.slug


def encode_consumed_roots(roots: Iterable[str]) -> str:
    """Encode a feature's declared source roots into one index cell.

    Sorted and deduplicated, so one set of roots has one spelling however the
    feature listed them -- the same reason ``encode_source_roots`` sorts on the
    tracks row, and the same reason identity payloads sort their collections.
    """
    return ",".join(sorted({root for root in roots if root}))


def entry_composition(
    feature: Feature, scope: ResolvedScope, entry: tuple[str, str]
) -> str:
    """What this entry was made of, under the roots *feature* declares.

    Recorded on the index row, never hashed for a per-frame feature -- see
    ``FeatureIndexRow``. One root is the whole of today's reality (two features
    declare ``media_raw``, forty declare nothing), so the common answers are a
    bare digest and ``""``; several roots join as ``root=digest`` pairs so the
    cell stays readable and says which value came from where.

    Empty means "nothing recorded", which covers a feature that declares no root
    and a root that has recorded no composition for this entry. Both mean the
    same thing to a reader: draw no conclusion.

    The encoding lives in :func:`encode_entry_composition` rather than here,
    because the tracks row writes the same cell and two spellings of one answer
    would be two answers to the delete set's walk.
    """
    roots = sorted({root for root in feature.consumed_roots if root})
    recorded = {root: scope.composition_of(entry, root) for root in roots}
    return encode_entry_composition(recorded, roots)


def neighbor_compositions(
    manifest: Manifest, tracks_compositions_by_entry: Mapping[tuple[str, str], str]
) -> dict[tuple[str, str], str]:
    """Per entry of *manifest*, the neighbors an overlapped run reads for it.

    Each entry's cell names the entry key of the sequence before it and after
    it, each with its tracks composition from *tracks_compositions_by_entry*,
    or ``null`` for a side with no neighbor
    (:func:`~.series_cell.encode_overlap`). The cell is always filled, and a
    row written without it recomputes once.
    """
    by_key = {
        make_entry_key(group, sequence): composition
        for (group, sequence), composition in tracks_compositions_by_entry.items()
    }
    return {
        (entry.group, entry.sequence): series_cell.encode_overlap(
            entry.prev_entry_key, entry.next_entry_key, by_key
        )
        for entry in manifest.values()
    }


def _disposition_reason(
    recorded: str, current: str, moved: str = "its source moved"
) -> str:
    """Why a cached entry was refused, in the words a user can act on.

    Args:
        recorded: The cell the entry's row recorded.
        current: The cell as it reads now.
        moved: What to say when both are known and differ.
    """
    if recorded and current:
        return moved
    if recorded:
        return "the composition it was built from is no longer recorded"
    return "nothing records what it was built from"


def _model_state_reason(recorded: str, current: str) -> str:
    """Why a cached entry was refused for the fit-state cell of its fits.

    Args:
        recorded: The cell the entry's row recorded.
        current: The cell of the digests the fits record now.
    """
    if recorded and current:
        return "a fit it reads was fitted again"
    if recorded:
        return "a fit it reads no longer records a fit-state digest"
    return "nothing records which fits it read"


def _media_scale_reason(recorded: str, current: str) -> str:
    """Why a cached entry was refused for the media scale it read.

    Args:
        recorded: The cell the entry's row recorded.
        current: The cell of the scale the media records now.
    """
    if recorded and current == MEDIA_SCALE_UNRECORDED:
        return "the media no longer records the scale it read"
    if recorded and current:
        return "the media scale it read was recalibrated"
    return "nothing records which media scale it read"


def _param_runs_reason(recorded: str) -> str:
    """Why a cached entry was refused for the tables of the runs its params name.

    Args:
        recorded: The ``consumed_param_runs`` cell the entry's row recorded.
    """
    if recorded:
        return "a run named in its params was computed again"
    return "nothing records which table of a run named in its params it read"


def _model_state_blind_warning(
    feature_name: str, blank: Sequence[FitReference], count: int
) -> str:
    """What to say when served entries read fits that record no digest.

    Args:
        feature_name: The feature whose entries were served.
        blank: The fit references whose current digest is blank.
        count: The number of entries served.
    """
    named = ", ".join(
        f"{reference.field} ({reference.feature} {reference.run_id})"
        for reference in blank
    )
    return (
        f"[feature:{feature_name}] {count} entries read fits that record no "
        f"fit-state digest ({named}): a fit written again under its run id goes "
        "undetected. Remove each run and fit it again to record one"
    )


_SUMMARY_JOIN_REASON: Final = "the summary keys its inputs join on changed"
"""Why a cached entry whose summary-join cell moved is recomputed."""


def _scan_kind(root: str) -> str:
    """The ``mosaic scan --kind`` word for a source root.

    Roots carry ``_raw`` and kinds are bare, and ``SourceRoot`` is closed over
    exactly ``media_raw`` / ``tracks_raw`` / ``labels_raw``, so the suffix is the
    whole of the difference. Derived rather than tabulated because the table
    joining the two already exists once, as ``_RAW_ROOT_FOR_KIND`` in ``dataset``,
    which this layer cannot import.
    """
    return root.removesuffix("_raw")


def _blind_roots_warning(feature_name: str, roots: Sequence[str], count: int) -> str:
    """What to say when a root a feature declares has recorded no composition.

    Named per root, because the repair is per root: ``<root>/sequences.csv`` is
    written by a scan of the sources feeding that root, and a scan reads only
    *declared* sources -- so a dataset assembled by ``index_media`` alone needs
    ``mosaic sources add`` first, which is why the repair is a pointer to the verb
    rather than a command line to paste.
    """
    named = ", ".join(roots)
    # Space-joined, not comma-joined: ``--kind`` is a repeatable typer option, so
    # two roots are two flags. A comma would render a line that reads like a
    # command and is not one, which is worse than naming no command at all.
    kinds = " ".join([f"--kind {_scan_kind(root)}" for root in roots])
    return (
        f"[feature:{feature_name}] served {count} cached entry(ies) whose "
        f"{named} composition is unrecorded, so a change under {named} would go "
        f"unnoticed. Write it with `mosaic scan {kinds}` over the sources feeding "
        f"{named}; the run after that recomputes once, then serves from cache."
    )


def _no_context_note(feature_name: str, overlap_frames: int, count: int) -> str:
    """What to say when an overlapped run reads entries outside a continuous group.

    Those entries have no neighbors and read only their own frames. A note
    instead of a refusal lets one overlapped step run over a dataset that mixes
    divided and undivided recordings.
    """
    counted = (
        "1 entry outside a continuous group reads"
        if count == 1
        else f"{count} entries outside a continuous group read"
    )
    return (
        f"[feature:{feature_name}] overlap_frames={overlap_frames}: {counted} "
        f"no context from neighboring sequences. Declare the groups whose "
        f"sequences are time divisions of one recording with "
        f"ds.set_continuous_groups([...])."
    )


def _variant_producer(variant: str) -> str:
    """Which producer minted a tracks variant, for the repair that reaches it.

    An identifier that does not parse -- a pre-version ``trex-<digest>`` still on
    disk under migration M1 -- is reported under its own text rather than guessed
    into a conversion, because the conversion repair is the one that would be
    wrong.
    """
    parsed = parse_op_run_id(variant)
    return parsed.kind if parsed is not None else variant


def _blind_tracks_warning(
    feature_name: str, variants: Sequence[str], count: int
) -> str:
    """What to say when the tracks tables record no source composition.

    The repair depends on what *wrote* the table, so the variant identifiers
    decide it: their kind is ``convert-<fmt>`` for a conversion and the tool's own
    name for a tracker or inference bridge.

    A converted table takes the cell from ``tracks_raw``
    (``convert_all_tracks`` passes exactly that root), so a scan followed by a
    re-conversion records it. A **bridged** table takes it from the roots its
    *inputs* fell under -- the video, the tool output, the weights -- of which
    only ``media_raw`` is a source root, so one tracked over a transcode
    derivative or over media held outside the dataset records nothing that any
    command can backfill.

    Naming the conversion pair for a bridged table would name two commands that
    cannot reach the cell, the second of which walks ``tracks_raw`` -- where a
    ``_tracking/``-bridged entry has no row at all, so it would convert nothing,
    or worse mint a second variant for an entry that already has one.
    """
    kinds = sorted({_variant_producer(variant) for variant in variants})
    converted = [kind for kind in kinds if converted_format(kind) is not None]
    bridged = [kind for kind in kinds if converted_format(kind) is None]
    parts = [
        f"[feature:{feature_name}] served {count} cached entry(ies) whose tracks "
        f"tables record no source composition, so a change under the tracks "
        f"sources would go unnoticed."
    ]
    if converted:
        parts.append(
            " A converted table takes that cell from `tracks_raw`, so "
            "`mosaic scan --kind tracks` and then `mosaic convert-tracks "
            "--overwrite` records it."
        )
    if bridged:
        named = ", ".join(bridged)
        parts.append(
            f" A table from {named} takes it from the roots its inputs fell "
            f"under, so `mosaic scan --kind media` and a re-run of that producer "
            f"records it -- and one run over media outside `media_raw`, such as a "
            f"transcode derivative, has nothing to record."
        )
    return "".join(parts)


def _upstreams_over_variants(
    ds: Dataset, feature_inputs: Sequence[tuple[str, str]]
) -> tuple[tuple[str, str], ...]:
    """The feature inputs that read a named tracks variant at any depth.

    Walked through each upstream run's ``params.json`` by
    :class:`~.inventory.params.TracksVariantWalk`. An input over the unlabelled
    variant, or one whose walk meets an absent or unreadable file, is left out:
    no repair reaches the tracks tables it read.

    Args:
        ds: The dataset holding the upstream runs.
        feature_inputs: The ``(storage, run_id)`` of each feature input.
    """
    walk = TracksVariantWalk(ds, read_params=linked_run_params(ds))
    return tuple(
        (storage, run_id)
        for storage, run_id in dict.fromkeys(feature_inputs)
        if run_id and walk(storage, run_id)
    )


def _blind_upstream_tracks_warning(
    feature_name: str, upstreams: Sequence[tuple[str, str]], count: int
) -> str:
    """What to say when the upstream rows of a feature input record no tracks cell.

    *upstreams* are the feature inputs whose part of the entry's tracks cell is
    blank, however many of its other parts are known.

    The repair is upstream: the tracks tables an upstream run read have to record
    a composition first (that run's own warning names how), and the upstream run
    then runs again, so its rows carry the cell to this run.
    """
    named = ", ".join(f"{storage} run {run_id}" for storage, run_id in upstreams)
    return (
        f"[feature:{feature_name}] served {count} cached entry(ies) whose "
        f"tracks tables record no source composition, read through {named}, so "
        f"a change under the tracks sources would go unnoticed. Once those "
        f"tracks tables record one, run the upstream run again; the run of this "
        f"feature after that recomputes once, then serves from cache."
    )


def _hashed_roots(feature: Feature) -> list[str]:
    """The declared roots whose compositions :func:`_scope_term` hashes, sorted."""
    unhashed = (TAGS_ROOT, BEHAVIOR_ROOT, CLOCKS_ROOT)
    return sorted({root for root in feature.consumed_roots if root} - set(unhashed))


def _scope_term(feature: Feature, scope: ResolvedScope) -> list[list[object]]:
    """The ``_scope_entries`` term: a sorted list of ``(group, sequence[, comp])``.

    **The third element is omitted, never empty**, and that is the whole
    mechanism. ``json.dumps(sort_keys=True)`` digests ``["", "a"]`` differently
    from ``["", "a", []]``, so a two-element entry is byte-identical to what
    ``sorted(scope.entries)`` produced before this term existed -- which is what
    keeps every identifier still on a dataset that has recorded no compositions,
    and what makes the golden diff for this change *zero moved lines*. Same
    omit-an-absent-term rule ``_tracks`` and ``tracks_identity``'s ``upstream``
    already state.

    A **list**, never a set of bare digests: two sequences sharing one
    composition are still two entries, and a set would collapse them, so
    cardinality and distinctness would not survive the hash.

    The third element is itself a sorted list of ``[root, digest]`` pairs rather
    than one combined digest, so ``params.json`` and the golden corpus stay
    readable and no second minter is introduced with a second scheme to keep
    honest. Every feature that exists today declares at most one root.

    Mixed entries within one scope are correct, not a wart: a sequence whose
    composition is recorded and one whose is not are genuinely different states,
    and a fit over both must move when the first changes and must not move
    because the second is unknown.

    **The ``tags``, ``behavior`` and ``clocks`` roots are left out.** A tag value,
    what a run reads of a behavior revision, and an entry's camera clocks are compared
    per entry on the cache check, as a source root's composition is. An edit recomputes
    the entries it touches, and a fit that read it is fitted again. Hashing any of them
    here would give every edit a new run id and leave no run to recompute. A
    scope-dependent reader's ``behavior`` term already covers its entry parts, so
    hashing the root as well would count them twice.
    """
    roots = _hashed_roots(feature)
    term: list[list[object]] = []
    for group, sequence in sorted(scope.entries):
        pairs = [
            [root, digest]
            for root in roots
            if (digest := scope.composition_of((group, sequence), root))
        ]
        term.append([group, sequence, pairs] if pairs else [group, sequence])
    return term


def identity_terms(params: Params, inputs: InputsLike | BaseModel) -> dict[str, object]:
    """The ``_params`` and ``_inputs`` terms that open a run's identity payload.

    The one place these two terms are built. ``compute_run_id`` extends them with
    the run's scope, frame range and window; a caller comparing two identities
    on params and inputs alone uses them as returned.

    Args:
        params: The feature's params; only their identity fields are dumped.
        inputs: The feature's inputs model.

    Returns:
        The payload fragment keyed ``_params`` and ``_inputs``.
    """
    return {"_params": params.identity_dump(), "_inputs": inputs.model_dump()}


def compute_run_id(
    feature: Feature,
    frame_start: int | None,
    frame_end: int | None,
    scope: ResolvedScope,
    *,
    overlap_frames: int = 0,
    time_window: TimeWindow = TimeWindow(),
    join: InputJoin | None = None,
    without_value_terms: bool = False,
) -> tuple[str, str]:
    """Compute the content-addressed ``(run_id, params_hash)`` for a run.

    Pure and side-effect-free -- it does *not* execute anything -- so callers
    (e.g. an API dedup check) can learn the ``run_id`` a submission *would*
    produce and consult the feature's ``index.csv`` before spawning any work.

    ``identity_dump()`` drops ``HASH_EXCLUDE``-marked params (throughput knobs
    like ``infer_batch_size``) so retuning them doesn't bust the cache.

    ``_tracks`` names the tracks recipes behind the tables a run reads, and is
    **added only when there are any** -- the same omit-an-absent-term rule that
    lets ``_scope_entries`` exist for scope-dependent features without disturbing
    the rest, since ``json.dumps(sort_keys=True)`` digests an absent key
    differently from an empty one. Rows written before tracks carried an identity
    have an empty ``run_id`` and contribute nothing, so every dataset converted
    before Stage 3 keeps the identifiers it already has.

    It is a term of its own rather than a substitution inside ``_inputs`` because
    ``_inputs`` is also the wire form: ``run_feature`` ships
    ``feature.inputs.model_dump()`` to a process worker that rebuilds it with
    ``Inputs.model_validate``, where anything but the bare ``"tracks"`` literal
    fails validation. ``_labels`` is the same story: a ``GroundTruthLabelsSource``
    resolves to a dataset-wide root under a selector, exactly as ``"tracks"`` does,
    so pinning its resolved value into ``_inputs`` would move a scope-free
    consumer's identifier whenever a sequence was added -- it is a
    ``ResolvedScope`` term instead.

    ``_overlap_frames`` is the width of the context from neighboring entries an
    overlapped run read, and it belongs in the digest because it changes the
    *output*: with context, a windowed feature's rows near a sequence boundary
    carry different numbers at the same ``(frame, id)`` keys -- same rows, same
    schema, different values, which is the shape of difference nothing downstream
    can notice. It is the only ``run_feature`` argument outside the frame range
    that does this; ``overwrite``, the parallelism knobs and the attempt identity
    all leave the bytes alone.

    It follows the omit-when-absent rule rather than ``_frame_range``'s
    unconditional one, because ``_frame_range`` has been in the payload since
    scheme 1 and had no identifiers to preserve. ``json.dumps(sort_keys=True)``
    digests an absent key differently from a zero one, so omitting it at 0
    reproduces every identifier on every dataset in existence, byte for byte, and
    the golden corpus proves that rather than this docstring asserting it.

    ``_time_range`` is the window of ``time`` a run read, in seconds. It is a term
    of its own and not a conversion to frames, because a time window filters rows
    on the ``time`` column and never reads a frame rate. It follows the
    omit-when-absent rule: a run with no window digests as it always has.

    ``_join`` is the step's declared merge (:class:`~.input_join.InputJoin`), as its
    ``identity_dump()``, under the same omit-when-absent rule. A declared merge
    keeps rows the undeclared one drops and refuses others, so it writes other
    rows from the same inputs. A step that declares none digests as it always has.

    ``_labels_content`` is the digests of the authored label files a run read, one
    for each labels source that selects any, sorted, under the same omit-when-absent
    rule. An authored row records no variant, so ``_labels`` names nothing for it.
    The digest covers the sorted ``(kind, group, sequence, file digest)`` of each
    authored row, and it is recorded in ``params.json`` under ``_scope``.

    ``_label_revisions`` is the label series revisions a run read, as the sorted
    ``[key, digest]`` pairs of ``scope.label_revisions``, under the same
    omit-when-absent rule. The digest of a tag read covers the definitions of the
    named tags, each name and its type. An edit of a tag value or elsewhere in
    the revision leaves the identifier unchanged, and a value is compared per entry
    on the cache check. The origin, the revision number and the payload digest are
    recorded in ``params.json`` and are not hashed.

    ``_definition`` is the SHA-256 that names the version of a feature definition,
    over its source and helper files, beside ``_tracks`` and under the same
    omit-when-absent rule. A built-in digests as it always has. It is added when the
    feature's class declares ``__mosaic_definition__``, a loaded definition and the
    class declared from its sidecar alike, which therefore give one run id. An edit
    of any of those files changes the digest. The run therefore misses the cache of
    an earlier version, whether or not its author bumped ``version``. The name is not
    hashed, because the storage name holds it.

    ``without_value_terms`` leaves the params' ``value_terms`` out of
    ``_params``, which gives the identifier that a run had before the values
    changed. Only ``mosaic reconcile`` asks for it.

    Raises:
        MissingScopeDeclaration: if *feature* declares no ``scope_dependent``.
    """
    if not hasattr(feature, "scope_dependent"):
        name = getattr(feature, "name", type(feature).__name__)
        raise MissingScopeDeclaration(
            f"feature {name!r} ({type(feature).__name__}) declares no "
            f"'scope_dependent', so its identity cannot be computed. Declare it: "
            f"True if fit() derives anything from the set of sequences in scope, "
            f"False if each entry is computed from itself alone."
        )
    if not hasattr(feature, "consumed_roots"):
        name = getattr(feature, "name", type(feature).__name__)
        raise MissingConsumedRootsDeclaration(
            f"feature {name!r} ({type(feature).__name__}) declares no "
            f"'consumed_roots', so what it reads outside its inputs is unknown. "
            f"Declare it: the source roots this feature opens directly -- "
            f"('media_raw',) if it reads video, () for a feature that only reads "
            f"the tables its inputs hand it, which is almost all of them."
        )
    terms = identity_terms(feature.params, feature.inputs)
    if without_value_terms:
        terms["_params"] = {
            key: value
            for key, value in feature.params.identity_dump().items()
            if key not in feature.params.value_terms
        }
    hashable: dict[str, object] = {
        **terms,
        "_frame_range": [frame_start, frame_end],
    }
    if feature.scope_dependent:
        hashable["_scope_entries"] = _scope_term(feature, scope)
    if scope.tracks_variants:
        # Sorted here as well as in the resolver. Which recipes a run read is a
        # *set*, and `_ready` preserves list order on purpose, so hashing the
        # tuple as given would make two spellings of one answer two identifiers
        # for any caller that built a ResolvedScope by hand.
        hashable["_tracks"] = sorted(scope.tracks_variants)
    if scope.labels_variants:
        # The label analog of `_tracks`: which label recipes produced
        # the labels a run read. Same omit-when-absent rule, so a feature that
        # reads no labels -- almost all of them -- digests exactly as before and
        # the golden corpus moves only for the labels-consuming features.
        hashable["_labels"] = sorted(scope.labels_variants)
    if scope.labels_content:
        # The content of the authored label files a run read. An authored row has
        # no variant for `_labels` to name, so this is the only term that moves
        # when its file is edited. Same omit-when-absent rule.
        hashable["_labels_content"] = sorted(scope.labels_content)
    if scope.label_revisions:
        # The label series revisions a run read, as the sorted ``[key, digest]``
        # pairs. The origin, the revision number and the payload digest are
        # recorded and left out. A revision written for something the run does
        # not read, or by another dataset, keeps the identifier.
        hashable["_label_revisions"] = sorted(
            [term.key, term.digest] for term in scope.label_revisions
        )
    if overlap_frames:
        hashable["_overlap_frames"] = int(overlap_frames)
    if time_window.is_set:
        hashable["_time_range"] = [
            None if bound is None else float(bound) for bound in time_window
        ]
    if join is not None:
        hashable["_join"] = join.identity_dump()
    definition = definition_ref_of(type(feature))
    if definition is not None:
        hashable["_definition"] = definition.digest
    params_hash = hash_params(hashable)
    return f"{feature.version}-{params_hash}", params_hash


def resolve_feature_identity(
    ds: Dataset,
    feature: Feature,
    *,
    scope: Scope,
    tracks_run_id: str | None = None,
    labels_run_id: str | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    overlap_frames: int = 0,
    time_window: TimeWindow = TimeWindow(),
    join: InputJoin | None = None,
    tag_revision: LabelRevisionRef | None = None,
    tag_payload: bytes | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    scoring_payloads: Mapping[str, bytes] | None = None,
    reads: PlanReads | None = None,
    labels_read: dict[str, ResolvedLabelsSource] | None = None,
) -> tuple[str, ResolvedScope]:
    """What a run of *feature* over *scope* will be called, without running it.

    **The one place a predicted identity is built**, and both predictors call it:
    the graph planner walking a recipe, and the live ``Pipeline`` previewing its
    steps. Two implementations is the shape of mistake that reports a cache hit
    over another run's outputs, and the copy that gets forgotten is always the
    one a user meets first -- the notebooks are the documented reference.

    It mirrors ``_run_feature_impl`` term for term. The one place the two differ
    is the point of the function. Execution resolves its scope from a manifest,
    which is what is *there*. Prediction is handed the entries a run **will**
    see. Building a manifest to predict reports an empty scope whenever the
    upstream index does not exist yet, and a cold ``scope_dependent`` step then
    predicted an identifier naming a directory that nothing would ever write.

    Args:
        ds: The dataset, for the variants and compositions the terms read.
        feature: The constructed feature, with its references already pinned --
            call ``resolve_references`` first, exactly as execution does. A
            fitting definition given a ``model`` is narrowed to an apply in
            place.
        scope: The entries this run will cover, named as
            :class:`~mosaic.core.scope.Scope`. Required, and it must name
            entries. Prediction does not read an index, and it runs before the
            index a ``groups`` or ``sequences`` selector would be enumerated
            against is guaranteed to exist. A scope-free feature ignores it,
            which is most of them.
        tracks_run_id: Which tracks variant the ``"tracks"`` input resolves to,
            or ``None`` for whichever variant each entry has.
        labels_run_id: The same, for a labels-consuming feature's params.
        frame_start: The resolved first frame, or ``None``.
        frame_end: The resolved last frame, or ``None``.
        overlap_frames: The width of the context read from neighboring entries,
            which changes the output near a sequence boundary and so enters the
            identity.
        time_window: The window of ``time`` in seconds, which enters the identity
            as written.
        join: The step's declared merge, which enters the identity as its dump.
        tag_revision: The revision of the tag table that a feature reading it
            reads, or ``None`` for the latest indexed one. Ignored by a feature
            that reads no tags.
        tag_payload: A tag table that has not been written, read in place of the
            latest revision when *tag_revision* names none.
        scoring_revisions: The revision to read for each scoring key that a labels
            source names without a ``revision``, or ``None`` for the latest indexed
            one. Ignored by a feature whose sources read no revision.
        scoring_payloads: The events of each such key that has not been written,
            by key, read in place of the latest revision when *scoring_revisions*
            names none for it.
        reads: The compositions and tracks variants that the other steps of a
            plan read too, or ``None`` to read them for this call.
        labels_read: Takes the labels sources that the identity was resolved from,
            by params field, for a caller that measures the drift of the run over
            the revisions they read. ``None`` for any other caller.

    Returns:
        The ``run_id`` and the ``ResolvedScope`` it was computed from, so a
        caller that needs to explain the answer has the terms rather than
        only the digest.

    Raises:
        ValueError: *scope* names groups or sequences instead of entries, or a
            feature reading the tag table is refused by the table it resolves.
        IdentityDeferred: A feature reads the tag table and no revision is
            indexed, or a labels source names a scoring revision that is not
            indexed, or the tracks variants of a scope-dependent reader of
            revisions are not known yet.
        RevisionsSourceRefused: A labels source with ``revisions`` is refused,
            among other reasons because several datasets indexed a key it names
            and the reference names no ``origin_uuid``.
        LabelSeriesTamperedError: A revision a source reads changed after it was
            indexed.
    """
    from mosaic.core.pipeline.definitions.loader import narrow_to_apply

    narrow_to_apply(feature)
    if scope.groups is not None or scope.sequences is not None:
        raise ValueError(
            f"resolve_feature_identity is handed the entries a run will cover "
            f"and does not read an index to enumerate them. {scope!r} names "
            f"groups or sequences instead. Enumerate them against the dataset "
            f"first and pass Scope(entries=[...])."
        )
    wanted = scope.entry_pairs or set()
    if reads_no_entries(feature):
        # A feature reading nothing resolves no scope at all, which is what
        # execution gives it -- and handing it the graph's entries would move a
        # scope-dependent identifier for a run that never looks at them.
        resolved = ResolvedScope(selector=scope)
    else:
        reads_tracks = any(item == "tracks" for item in feature.inputs.root)
        # Hashed only for a scope-dependent feature (`_scope_term`), so another
        # feature's identity reads no arenas index, and no identity reads the
        # clocks.
        compositions = entry_compositions(
            ds,
            wanted,
            _hashed_roots(feature) if feature.scope_dependent else (),
            recorded=None if reads is None else reads.compositions(),
        )
        # Set only by a ``tracks`` input, which is the rule the manifest
        # applies: a feature reading another feature's output inherits no
        # variant, because its upstream already hashed the one it read. A
        # pinned variant is taken as given, so an edge from a producer that
        # has not run yet still resolves.
        variants: tuple[str, ...] = ()
        views = views_of(feature)
        if views is not None:
            variants = tuple(
                sorted({view for _, view in views.ordered() if isinstance(view, str)})
            )
        elif reads_tracks and tracks_run_id:
            variants = (tracks_run_id,)
        elif reads_tracks:
            variants = (
                tracks_variants_for(ds, None)
                if reads is None
                else reads.tracks_variants()
            )
        resolved = ResolvedScope(
            entries=wanted,
            selector=scope,
            tracks_variants=variants,
            # From the source roots and the arena layouts, which exist before any
            # of this runs, so the term is exact rather than predicted.
            compositions=compositions,
        )
    labels = resolve_run_labels(
        ds,
        feature,
        resolved,
        labels_run_id=labels_run_id,
        scoring_revisions=scoring_revisions,
        scoring_payloads=scoring_payloads,
    )
    if labels_read is not None:
        labels_read.update(labels)
    tags = feature_tag_read(ds, feature, tag_revision, tag_payload)
    if tags is not None:
        resolved.label_revisions = (*resolved.label_revisions, tags[1])
    run_id, _ = compute_run_id(
        feature,
        frame_start,
        frame_end,
        resolved,
        overlap_frames=overlap_frames,
        time_window=time_window,
        join=join,
    )
    return run_id, resolved


IDX_FLUSH_SECONDS: Final = 2.0
"""The least time between one write of the pending index rows and the next.

The index lags the filesystem by the rows finished in this time, and that
direction is deliberate: a parquet is renamed into place before its row is even
queued, so a kill leaves outputs with no row rather than rows with no output. A
file check resumes correctly from that; an index check would recompute.

**Not a row at a time.** Every append re-reads the whole CSV, re-masks it per new
row and rewrites it under the lock, so flushing per row is superlinear -- measured
on this schema, 2000 entries costs 4.2s batched and 33.6s per-row, and the gap
widens with the run. It is worse under contention, because the lock is held
across each read-modify-write.

Bounding the lag in seconds rather than entries makes it a property of the clock
instead of a property of how fast the feature happens to be: a slow feature that
produces one entry a minute leaves no output unrecorded for longer than this. It
moves no identifier and changes no output -- only when rows land.
"""

IDX_FLUSH_COST_FACTOR: Final = 4.0
"""How many times the cost of a write the next one waits.

A write grows with the index, so a count or a fixed time between writes still
makes a long run quadratic. Waiting a multiple of the last write keeps the writes
to a fifth of the run however many entries the index holds.
"""

_FIT_IDLE_SECONDS: Final = 4 * INFLIGHT_REFRESH_SECONDS
"""How long a fit's claim on its run root survives without a refresh.

A timer re-stamps the claim every refresh interval, so four missed ticks mean the
holder stopped. The marker adds its grace and floor on top, so a killed holder's
root frees by expiry within about half an hour, or at once when its run-log
records its end.
"""


def build_run_params_payload(
    feature: Feature,
    frame_start: int | None,
    frame_end: int | None,
    scope: ResolvedScope,
    feature_resolutions: list[dict[str, str | None]],
    *,
    overlap_frames: int = 0,
    time_window: TimeWindow = TimeWindow(),
    join: InputJoin | None = None,
    execution_id: str = "",
    mosaic_version: str = "",
    asked: Iterable[tuple[str, str]] | None = None,
    asked_all: bool = False,
    tag_read: TagReadRecord | None = None,
    behavior_reads: Sequence[BehaviorReadRecord] = (),
    output_track_space: str | None = None,
    states_output_space: bool = True,
) -> dict[str, object]:
    """The ``params.json`` save payload -- provenance, deliberately not the digest.

    The single site that builds the ``{_params, _inputs, _frame_range, _scope,
    _resolved}`` document, so no caller reconstructs it: ``run_feature`` writes it,
    and ``Dataset.reconcile`` reuses it to restamp a re-addressed run's provenance
    with the upstream ids it now resolves to. Deliberately ``json_ready``, not
    ``identity_dump`` -- it keeps HASH_EXCLUDE fields and is never hashed.

    ``_scope`` is an apply scope, not the fit scope, and it is written
    unconditionally. Its ``entries`` and ``compositions`` are this invocation's,
    so for a scope-free feature they are "whichever ran last". Its ``asked`` and
    ``asked_all`` accumulate across invocations: ``asked`` is the union of every
    invocation's entries, *asked*, or this invocation's entries when *asked* is
    ``None``, and ``asked_all`` records that an invocation of a scope-free run
    asked for every entry. The inventory measures a feature run against these
    two keys (``feature_run_target``). ``fit_scope.json`` answers "what was this
    state trained on", and for a scope-free fitter it takes that from the fit
    records of its pinned artifacts rather than from any invocation's scope. The
    values are load-bearing, not garnish -- two runs both marked one scheme can
    differ because one ran before a ``sequences.csv`` existed and one after,
    honest only if the values are written down. Compositions are recorded for
    *every* root, so a drift check and a blast walk can explain a run without
    re-deriving it.

    ``_scope.tag_read`` is written for a run that reads tags only: the sequence tags
    it named and the origin and number of the revision it read (*tag_read*). A
    status read compares the run's recorded ``tags`` cells with the latest revision
    of that origin.

    ``_scope.behavior_reads`` is written for a run that reads behavior revisions
    only: what the run read of each (*behavior_reads*). A status read rebuilds the
    run's ``behavior`` cells from it, over the latest revision of each origin.

    ``_resolved`` is which concrete upstream each reference pinned to. The digest
    already covers these (they were pinned before it was computed), so this is the
    readable copy, feeding the reverse-dependency walk. *feature_resolutions* is the
    feature-to-feature and params half (from ``resolution_payload``); the tracks and
    labels variants are appended here from the scope -- they ride in ``_resolved``
    rather than ``_inputs``, which must stay the literal the process worker
    revalidates, and match what the digest's ``_tracks``/``_labels`` terms cover.

    ``_scope.stacks_inputs`` records whether the run read its inputs as one
    stack (:func:`~.loading.stacks_inputs`), which tells a drift check whether an
    entry is the run's when every input holds it or when any does.

    ``_overlap_frames`` is written **unconditionally**, where the digest omits it
    at zero -- the same split ``_frame_range`` already shows. This is the readable
    record, so it states the value; the digest is where the omission buys
    identifier stability. It is not garnish: ``mosaic reconcile`` replays a run's
    identity from this document alone, so a run computed with overlap whose params
    file said nothing about it would recompute to a digest differing from its own
    directory name, be classified unresolvable, and block everything downstream of
    it.

    ``_time_range`` is the window of ``time`` in seconds, written unconditionally
    for the reason ``_overlap_frames`` is: ``mosaic reconcile`` replays a run's
    identity from this document alone. A document without it reads as an open
    window.

    ``_join`` is the step's declared merge as its ``identity_dump()``, ``null`` for
    an undeclared step, and it is written unconditionally for the reason
    ``_overlap_frames`` is: ``mosaic reconcile`` replays a run's identity from this
    document alone, and a declared run whose record said nothing of its merge would
    replay to the identifier of the undeclared one.

    ``_definition`` is written for a feature definition only, as its ``name`` and
    full source ``digest``. A reader finds the version that wrote the run from it,
    and the digest is the term ``compute_run_id`` hashes.

    ``_run_references`` is written for a definition that names other runs in its
    params, as each reference's ``field``, ``feature`` and ``run_id`` sorted by
    field. A status read finds the rows to compare from it, without the
    feature's class. It is provenance and enters no hash.

    ``_output_track_space`` is the track space of the run's output when it differs
    from the space of the tracks the run read (*output_track_space*, written as
    given: ``reconcile`` carries a space a later release names), and ``null`` when
    it does not. It is written for every run, so a document without the key
    dates to before the record and a reader that must not guess can tell it from a
    run that keeps its input's space. It is provenance and enters no hash.
    *states_output_space* ``False`` leaves the key out: ``reconcile`` restamps a
    document it did not write and must not claim the record for one that predates it.

    ``_output_frame_camera`` is written for a run over views whose feature states
    on which camera's frames its rows are (:func:`~._views.frame_camera`). It is
    read from *feature*, so ``reconcile`` keeps it, and it enters no hash.

    ``_execution_id`` and ``_mosaic_version`` are what make an artifact on disk
    joinable back to the attempt that produced it. Without them this document is
    strictly present-tense -- it says what a run *is*, never when, by whom, or
    under which toolkit -- and the run-log holding the answer
    (``.mosaic/runs/<execution_id>.jsonl``) is reachable from the artifact by no
    path at all. Both are provenance and neither is hashed, so adding them moves
    no identifier.

    Both arrive as arguments rather than being read here, because the answer
    differs by caller and only the caller knows it. ``run_feature`` is an attempt
    and passes its own; ``reconcile`` is *not* one -- it re-addresses an artifact
    somebody else produced -- so it passes the values it read off the old
    document. Reading the installed version here instead would have a re-address
    under a newer toolkit quietly restamp every artifact as produced by it, which
    is the one thing these fields exist to be able to deny. Empty means
    *unknown*, as it does for every other unestablishable cell here: a run
    predating these keys, or a source tree with nothing installed.
    """
    resolved: list[dict[str, str | None]] = [
        *feature_resolutions,
        *(
            {"where": "inputs[tracks]", "feature": "tracks", "run_id": variant}
            for variant in scope.tracks_variants
        ),
        *(
            {"where": "inputs[labels]", "feature": "labels", "run_id": variant}
            for variant in scope.labels_variants
        ),
    ]
    series_revisions: list[dict[str, str | int | None]] = [
        {
            "where": f"series[{term.series}]",
            "feature": "",
            "run_id": None,
            "series": term.series,
            "key": term.key,
            "origin_uuid": term.origin_uuid,
            "revision": term.revision,
            "digest": term.digest,
            "payload_digest": term.payload_digest,
        }
        for term in scope.label_revisions
    ]
    payload: dict[str, object] = {
        "_params": json_ready(feature.params),
        "_inputs": feature.inputs.model_dump(),
        "_frame_range": [frame_start, frame_end],
        "_overlap_frames": int(overlap_frames),
        "_time_range": list(time_window),
        "_join": None if join is None else join.identity_dump(),
        "_execution_id": execution_id,
        "_mosaic_version": mosaic_version,
        "_scope": {
            "scope_dependent": feature.scope_dependent,
            "consumed_roots": sorted({r for r in feature.consumed_roots if r}),
            "entries": [list(entry) for entry in sorted(scope.entries)],
            "asked": [
                list(entry)
                for entry in sorted(scope.entries if asked is None else set(asked))
            ],
            "asked_all": asked_all,
            "stacks_inputs": stacks_inputs(feature),
            "compositions": {
                make_entry_key(group, sequence): dict(sorted(per_root.items()))
                for (group, sequence), per_root in sorted(scope.compositions.items())
            },
            **({} if tag_read is None else {"tag_read": tag_read.model_dump()}),
            **(
                {"behavior_reads": [record.model_dump() for record in behavior_reads]}
                if behavior_reads
                else {}
            ),
            **(
                {"labels_content": sorted(scope.labels_content)}
                if scope.labels_content
                else {}
            ),
        },
        "_resolved": [*resolved, *series_revisions],
        "_fit_references": [
            {
                "field": reference.field,
                "feature": reference.feature,
                "run_id": reference.run_id,
                "pattern": reference.pattern,
            }
            for reference in fit_references(feature.params)
        ],
    }
    if states_output_space:
        payload["_output_track_space"] = output_track_space
    camera = frame_camera(feature)
    if camera is not None:
        payload["_output_frame_camera"] = camera
    definition = definition_ref_of(type(feature))
    if definition is not None:
        payload["_definition"] = {
            "name": definition.name,
            "digest": definition.digest,
        }
    run_references = [
        asdict(RunReference(name, reference.feature, str(reference.run_id)))
        for name, reference in sorted(definition_run_references(feature).items())
    ]
    if run_references:
        payload["_run_references"] = run_references
    return payload


def _prior_run_params(ds: Dataset, storage: str, run_id: str) -> RunParams | None:
    """The recorded ``params.json`` of a run, read from the first root that holds one.

    A copy's first invocation of a run that a linked dataset holds reads the
    linked document, so the asked scope it records keeps the linked run's.

    Returns:
        The document, or ``None`` when no root holds a readable one.
    """
    path = feature_run_file(ds, storage, run_id, "params.json")
    return None if path is None else read_run_params(path.parent).params


def _load_run_state(
    feature: Feature,
    ds: Dataset,
    storage: str,
    run_id: str,
    artifact_paths: dict[str, Path],
    dependency_lookups: dict[str, DependencyLookup],
) -> tuple[Path, str | None] | None:
    """Load a run's fit state from the first of its roots that holds one.

    Each root of :func:`~mosaic.core.pipeline.index.feature_run_roots` is offered
    to ``feature.load_state`` in lookup order, the dataset's own first. The
    root's fit record is read before the offer: the digest returned is then
    that of the state loaded, also when a peer fits the run again meanwhile.

    A state loaded for a feature whose fit records its inputs
    (:func:`~.fit_scope.records_fit_inputs`), from a root whose record holds
    none or which holds no record, is served, and the run prints one line
    saying that a change to its inputs goes undetected until it is fitted
    again.

    A root that holds ``fit_scope.json`` holds a fit of this run, and its
    declared run tables are checked once its load returned ``True``. A root
    without one is not: its state came from a given model, and an apply run
    writes no tables.

    Returns:
        The root whose load returned ``True`` and the ``state_digest`` of its
        ``fit_scope.json``, ``None`` for a root without one. ``None`` when no
        load returned ``True``.

    Raises:
        FitStateUnreadable: The record of a root offered cannot be read.
        RunTablesMissing: The root that loaded holds ``fit_scope.json`` and
            lacks a table the feature declares.
    """
    for root in feature_run_roots(ds, storage, run_id):
        record = read_fit_scope(root, strict=True)
        if feature.load_state(root, artifact_paths, dependency_lookups):
            if (root / FIT_SCOPE_NAME).is_file():
                check_run_tables(feature, root, run_id)
            if records_fit_inputs(feature) and (
                record is None or record.inputs is None
            ):
                print(
                    f"[feature:{feature.name}] run {run_id} records no inputs of its "
                    "fit, so a change to them goes undetected: run the step with "
                    "--refit to fit it again and record them",
                    file=sys.stderr,
                )
            return root, None if record is None else record.state_digest
    return None


def bind_fit_root(
    feature: Feature, run_root: Path, *, inputs_digest: str | None = None
) -> None:
    """Hand *feature* the root its fit writes into, when it declares the hook.

    The run and a verification each call it before ``fit``, once their
    ``load_state`` returned ``False``.

    Args:
        feature: The feature about to fit.
        run_root: The root its fit writes into.
        inputs_digest: The digest of the inputs the fit reads, handed to a
            feature that declares ``bind_fit_inputs``, or ``None`` when it
            could not be built.
    """
    if isinstance(feature, BindsRunRoot):
        feature.bind_run_root(run_root)
    if inputs_digest is not None and isinstance(feature, ResumesFits):
        feature.bind_fit_inputs(inputs_digest)


def _check_fit_inputs(
    ds: Dataset,
    feature: Feature,
    storage: str,
    run_id: str,
    states_now: Mapping[str, str],
    labels: Mapping[str, ResolvedLabelsSource],
    *,
    announce: bool = True,
) -> FitDrift | None:
    """Compare the inputs the run's fit recorded with what the dataset holds now.

    Runs before the run root is made and writes nothing under any dataset when
    it refuses, and again under the claim of a fit. A feature for which
    :func:`~.fit_scope.records_fit_inputs` is false and that names no other run
    in its params returns without a read. A definition that fits without
    declaring it is therefore fitted again after a referred table changed.

    Args:
        ds: The dataset the run belongs to.
        feature: The feature about to run.
        storage: The run's feature storage.
        run_id: The run.
        states_now: The fit-state digest of each fit the run reads, by field,
            as :func:`_current_fit_states` reads it.
        labels: The labels sources that the run resolved, by field. A fit over
            another revision than they read has drifted, whichever is the latest.
        announce: Whether a drifted fit prints the line that says it is fitted
            again.

    Returns:
        The drift of the run's fit, or ``None`` when no dataset holds its
        record or the run records no fit inputs.

    Raises:
        FitStateUnreadable: The run's ``fit_scope.json`` cannot be read.
        LinkUnreachableError: The fit drifted, a fit it reads reads as blank,
            and a link that provides features is unreachable and may hold it.
        LinkedFitDrifted: The fit drifted and a linked dataset holds it.
    """
    if not records_fit_inputs(feature) and not definition_run_references(feature):
        return None
    reads = DriftReads(ds, strict=True)
    drift = fit_drift(
        ds,
        storage,
        run_id,
        _prior_run_params(ds, storage, run_id),
        reads,
        behavior_now=behavior_cells_now(labels.values()),
    )
    if drift is None or not drift.drifted:
        return drift
    record = reads.fit_record(storage, run_id)
    if record is not None and any(
        not states_now.get(read.field) for read in record.via
    ):
        ds.refuse_while_unreachable(
            "features",
            ds.fresh_unreachable_links("features"),
            f"whether the fits that run {run_id} of {feature.name} reads have changed",
            "Fitting it again now would read none of what the link holds.",
        )
    if drift.link_id:
        raise LinkedFitDrifted(
            feature=feature.name,
            run_id=run_id,
            drift=drift,
            declare_fits=not records_fit_inputs(feature),
        )
    if announce:
        print(
            f"[feature:{feature.name}] fitting run {run_id} again, since the inputs "
            f"its fit read changed: {refit_summary(drift)}",
            file=sys.stderr,
        )
    return drift


class _RefitScratch:
    """The empty directory a fit run again offers its feature's ``load_state``.

    Made on the first call to :meth:`path`, outside the dataset, and removed by
    :meth:`cleanup`, which ``run_feature`` calls after it closes the feature.
    """

    def __init__(self) -> None:
        self._directory: tempfile.TemporaryDirectory[str] | None = None

    def path(self) -> Path:
        """The directory, made on the first call."""
        if self._directory is None:
            self._directory = tempfile.TemporaryDirectory(prefix="mosaic-refit-")
        return Path(self._directory.name)

    def cleanup(self) -> None:
        """Remove the directory and what was written into it, if it was made."""
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


def _load_nothing_from(
    feature: Feature,
    scratch: Path,
    run_id: str,
    artifact_paths: dict[str, Path],
    dependency_lookups: dict[str, DependencyLookup],
) -> None:
    """Offer ``load_state`` the empty *scratch*, as a first fit's own root is.

    The load prepares what ``fit`` reads, and finds no state to return.

    Raises:
        CannotFitAgain: The load found a state in the empty directory. The
            feature reads its state from elsewhere (``loads_elsewhere``).
    """
    if feature.load_state(scratch, artifact_paths, dependency_lookups):
        raise CannotFitAgain(
            feature=feature.name, run_id=run_id, cause="loads_elsewhere"
        )


def _refuse_writes_into(feature: Feature, scratch: Path, run_id: str) -> None:
    """Refuse a fit that wrote into the directory its ``load_state`` was offered.

    Raises:
        CannotFitAgain: *scratch* is not empty (``wrote_outside_run_root``),
            naming each path written.
    """
    written = tuple(
        sorted(path.relative_to(scratch).as_posix() for path in scratch.rglob("*"))
    )
    if written:
        raise CannotFitAgain(
            feature=feature.name,
            run_id=run_id,
            cause="wrote_outside_run_root",
            files=written,
        )


def _refuse_unusable_references(
    ds: Dataset, feature: Feature, storage_feature_name: str
) -> None:
    """Refuse a definition's unusable run references and its unusable ``model``.

    Checks each run reference, then the ``model``. Runs before the references are
    pinned and before the run root exists. A refused run leaves the features
    root unwritten. A built-in feature returns without a read.

    Raises:
        DefinitionInvalid: A run reference is set on a step that takes no inputs.
        DefinitionReferenceMissing: A run reference has no run id, or names a run
            that no dataset holds or that wrote no output.
        DefinitionModelMissing: The model names no run, a run no dataset holds, or
            a fit that has not saved its state.
        DefinitionModelRefused: The model names another storage, an apply or a
            fit of another version.
        LinkUnreachableError: A link that provides features is unreachable and
            may hold the run or the fit named.
    """
    refuse_reference_without_inputs(feature)
    refuse_unpinned_reference(ds, feature)
    refuse_unusable_reference_runs(ds, feature)
    applied = applied_definition(feature)
    if applied is None:
        return
    model, definition = applied
    if model.run_id is None:
        refuse_unpinned_model(ds, feature)
        return
    refuse_unusable_fit_run(
        ds,
        model,
        name=definition.name,
        digest=definition.digest,
        storage=storage_feature_name,
    )


def _refuse_an_unloaded_model(feature: Feature) -> None:
    """Refuse an apply of a fit whose state ``load_state`` did not load.

    Called when no root of the run loaded a state. A definition given a model
    applies it and fits nothing, and is refused. Any other feature returns, and
    fits.

    Raises:
        DefinitionModelRefused: *feature* applies a fit (``not_loaded``).
    """
    applied = applied_definition(feature)
    if applied is None:
        return
    model, definition = applied
    name = definition.name
    raise DefinitionModelRefused(
        name,
        model.feature,
        model.run_id,
        "not_loaded",
        f"def:{name}'s load_state returned False for the model of run "
        f"{model.run_id}. A step given a model applies it and fits nothing: load "
        "the state from artifact_paths['model']",
    )


def _serve_linked_entries(
    ds: Dataset,
    storage: str,
    run_id: str,
    missing: Mapping[str, Entry],
    serves: Callable[[FeatureMeta, Path], bool],
) -> set[str]:
    """The entries of *missing* that a linked dataset's row of the same run serves.

    A linked row serves its entry when its file exists and *serves* accepts it,
    the checks an own cached output passes. Nothing is written.

    Args:
        ds: The reading dataset.
        storage: The feature's storage directory name.
        run_id: The run whose linked rows are read.
        missing: The entries the own run root lacks an output of, by entry key.
        serves: Whether a cached output, given as its feature meta and the run
            root that holds it, may be served.

    Returns:
        The entry keys served.
    """
    if len(ds.lookup_order("features")) < 2:
        return set()
    rows = feature_rows(ds, storage, run_id=run_id)
    linked = rows[rows["link_id"] != ""]
    outputs = {
        (str(group), str(sequence)): ds.resolve_path(str(cell))
        for group, sequence, cell in zip(
            linked["group"], linked["sequence"], linked["abs_path"], strict=True
        )
    }
    served: set[str] = set()
    for entry_key, entry in missing.items():
        output = outputs.get(entry)
        if output is None or not output.is_file():
            continue
        meta = FeatureMeta(group=entry[0], sequence=entry[1], out_path=output)
        if serves(meta, output.parent):
            served.add(entry_key)
    return served


def _warn_unknown_camera(scope: ResolvedScope) -> str:
    """Warn of the entries that *scope* lost to an unknown camera, and say why.

    Returns:
        The warning's message, ``""`` when the scope lost none.
    """
    if not scope.unknown_camera:
        return ""
    message = unknown_camera_message(scope.unknown_camera)
    warnings.warn(message, UnknownCameraWarning, stacklevel=3)
    return message


def _state_expected_entries(
    ctx: JobContext,
    ds: Dataset,
    storage: str,
    run_id: str,
    entries: Sequence[Entry] | None,
    left_out: Iterable[Entry],
) -> None:
    """State the entries a run owes, and end the ones that owe no row of their own.

    A batch of one records *entries*; a split batch's definer wrote its record
    already, and the run adopts it. A run in a batch declares the feature's index
    and run as the pair its entries are judged in. An entry of *left_out* has no
    input row. It ends at once with that reason. A run outside a batch states
    nothing and writes no event.

    Args:
        ctx: The attempt.
        ds: The dataset.
        storage: The feature's storage directory name.
        run_id: The run, which the attempt has named.
        entries: Every entry the scope resolved, those of *left_out* included, or
            ``None`` for a feature without inputs, which writes one row per run
            and judges no entry.
        left_out: The entries the inputs' intersection left out of the run.
    """
    ctx.state_entries(entries, [(feature_index_path(ds, storage), run_id)])
    if not ctx.rows_batch or entries is None:
        return
    for entry in sorted(left_out):
        ctx.entry_ended(0, ctx.total, make_entry_key(*entry), None, no_row="no_input")


def _asked_by_now(
    previous: RunParams | None,
    feature: Feature,
    scope: ResolvedScope,
    *,
    asks_every_entry: bool,
) -> tuple[set[tuple[str, str]], bool]:
    """Return the ``(asked, asked_all)`` pair to record after this invocation.

    *asked* adds this invocation's entries to the ones the previous document
    recorded. ``asked_all`` is set once any invocation of a scope-free run asks
    for every entry. A scope-dependent run does not set it. Its scope is hashed
    into its id, and an unscoped invocation over more entries makes another run.

    Args:
        previous: The run's recorded ``params.json``, ``None`` before the first
            invocation or when it could not be read.
        feature: The feature being run.
        scope: This invocation's resolved scope.
        asks_every_entry: Whether this invocation asks for every entry.
    """
    asked = set(scope.entries)
    asked_all = asks_every_entry
    if previous is not None:
        asked |= previous.asked_scope()
        asked_all = asked_all or previous.scope.asked_all
    return asked, asked_all and not feature.scope_dependent


@dataclass(frozen=True)
class ApplyPhase:
    """The entries of one phase of a run's apply, and how that phase runs them.

    Attributes:
        entries: The entries the phase computes. A phase of a run computes every
            entry it names that the run's inputs resolve, and no other phase names
            one of them.
        workers: How many entries the phase computes at once.
        mode: Whether those entries run in threads or in worker processes.
        admission_margin: The gate's margin for the phase, 0 for no gate.
        measure_worker_base: Whether to measure one process worker's own memory
            once the run has ended without one, as the last phase has it.
    """

    entries: tuple[Entry, ...]
    workers: int
    mode: ParallelMode
    admission_margin: float
    measure_worker_base: bool


@dataclass(frozen=True)
class _ApplySettings:
    """How a phase of apply runs its entries.

    Attributes:
        workers: How many entries are computed at once.
        mode: Whether those entries run in threads or in worker processes.
        admission_margin: The gate's margin, 0 for no gate.
        min_free_memory_fraction: The floor of free memory that holds an entry back.
        measure_worker_base: Whether to measure one process worker's own memory
            once the phase has ended without one.
    """

    workers: int
    mode: ParallelMode
    admission_margin: float
    min_free_memory_fraction: float
    measure_worker_base: bool

    @property
    def entry_mode(self) -> ParallelMode:
        """The mode an entry runs in: a worker process only where there are several."""
        return "process" if self.mode == "process" and self.workers > 1 else "thread"

    def runs_like(self, other: _ApplySettings) -> bool:
        """Whether *other* runs its entries in the same way.

        Entries one at a time in threads are one way to run, whatever mode was
        asked. Two phases that run alike read the same in a run-log, so a reader
        that takes each mode's last report would lose the earlier phase's figures.
        """
        return (
            self.workers,
            self.entry_mode,
            self.admission_margin,
            self.min_free_memory_fraction,
            self.measure_worker_base,
        ) == (
            other.workers,
            other.entry_mode,
            other.admission_margin,
            other.min_free_memory_fraction,
            other.measure_worker_base,
        )


def _asks_for_processes(mode: str | None) -> bool:
    """Whether *mode* names process mode, in any case."""
    return (mode or "thread").lower() == "process"


def _apply_settings(
    feature: Feature,
    *,
    workers: int | None,
    mode: str | None,
    admission_margin: float,
    min_free_memory_fraction: float,
    measure_worker_base: bool,
) -> _ApplySettings:
    """Return the settings a phase runs with, from what was asked of it.

    Several workers need a parallelizable feature, and the gate is for several
    workers. A feature that is not :func:`process_capable` runs its workers in
    threads when processes are asked.
    """
    count = workers if workers is not None and workers > 1 else 1
    if count > 1 and not feature.parallelizable:
        count = 1
    resolved: ParallelMode = (
        "process"
        if _asks_for_processes(mode) and process_capable(feature)
        else "thread"
    )
    return _ApplySettings(
        workers=count,
        mode=resolved,
        admission_margin=admission_margin if count > 1 else 0.0,
        min_free_memory_fraction=min_free_memory_fraction,
        measure_worker_base=measure_worker_base,
    )


def _asked_processes(
    workers: int | None, mode: str | None, phases: Sequence[ApplyPhase] | None
) -> bool:
    """Whether a run asks for several workers in processes, in a phase or overall."""
    if phases is None:
        return workers is not None and workers > 1 and _asks_for_processes(mode)
    return any(phase.workers > 1 and phase.mode == "process" for phase in phases)


def _phased_manifest(
    feature: Feature,
    phases: Sequence[ApplyPhase],
    manifest: Manifest,
    entry_map: dict[str, tuple[str, str]],
    *,
    min_free_memory_fraction: float,
) -> list[tuple[_ApplySettings, Manifest]]:
    """Split *manifest* between *phases*, each with the settings it runs under.

    A phase left with no entry is dropped, and phases that run alike in turn
    are one phase over their entries together. A manifest with no entries is one
    empty phase under the first phase's settings.

    Raises:
        ValueError: A phase is invalid, an entry is named by two phases, or an
            entry of the manifest is named by none.
    """
    if not phases:
        raise ValueError("phases is empty; give at least one phase")
    owner: dict[Entry, int] = {}
    for index, phase in enumerate(phases):
        if not valid_admission_margin(phase.admission_margin):
            msg = (
                "admission_margin must be 0 (off) or from 1 to 4, "
                f"not {phase.admission_margin}"
            )
            raise ValueError(msg)
        for entry in phase.entries:
            if owner.setdefault(entry, index) != index:
                msg = f"entry {entry} is in more than one phase"
                raise ValueError(msg)
    parts: list[Manifest] = [{} for _ in phases]
    for key, value in manifest.items():
        entry = resolve_sequence_identity(key, entry_map)
        if entry not in owner:
            msg = f"entry {entry} is in no phase"
            raise ValueError(msg)
        parts[owner[entry]][key] = value
    settings = [
        _apply_settings(
            feature,
            workers=phase.workers,
            mode=phase.mode,
            admission_margin=phase.admission_margin,
            min_free_memory_fraction=min_free_memory_fraction,
            measure_worker_base=phase.measure_worker_base,
        )
        for phase in phases
    ]
    chosen = [
        (phase_settings, part)
        for phase_settings, part in zip(settings, parts, strict=True)
        if part
    ]
    if not chosen:
        return [(settings[0], {})]
    merged: list[tuple[_ApplySettings, Manifest]] = [chosen[0]]
    for phase_settings, part in chosen[1:]:
        last_settings, last_part = merged[-1]
        if phase_settings.runs_like(last_settings):
            merged[-1] = (last_settings, {**last_part, **part})
        else:
            merged.append((phase_settings, part))
    return merged


class ApplySpan:
    """The time from the first entry of a phase loading to its last output written.

    Apply threads report from several threads in any order, so the start keeps
    the earliest time reported and the end the latest, both under one lock. Times
    are readings of the monotonic clock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started: float | None = None
        self._ended: float | None = None

    def begin(self, at: float) -> None:
        """Move the start back to *at* when that is earlier."""
        with self._lock:
            if self._started is None or at < self._started:
                self._started = at

    def end(self, at: float) -> None:
        """Move the end forward to *at* when that is later."""
        with self._lock:
            if self._ended is None or at > self._ended:
                self._ended = at

    def seconds(self) -> float:
        """The span from start to end, 0 before both are reported."""
        with self._lock:
            if self._started is None or self._ended is None:
                return 0.0
            return max(0.0, self._ended - self._started)


@dataclass(frozen=True, slots=True)
class _StreamPlan:
    """One recording part that the run streams: its members, context and a template load.

    Attributes:
        part: The part's members and the entries to compute.
        context: The context the feature declared for the part.
        load: The load of one entry of the part, which the members are loaded
            like.
        preloaded: The table of the entry that answered the probe, which the
            stream takes in place of reading it again.
    """

    part: StreamPart[NeighborLoad]
    context: SeriesContext
    load: EntryLoad
    preloaded: Mapping[str, MemberRows]


def _footer_path(table: TableReference) -> Path | None:
    """The file whose footer a memo holds for *table*, ``None`` for none.

    The footer of a table that is converted when it is read comes from its row,
    and a file at its path is not its table.
    """
    match table:
        case StoredTable():
            return table.path
        case ConvertedOnRead():
            return None


@dataclass(frozen=True, slots=True)
class EntryLoader:
    """Builds the loads of a run's entries, their neighbors and their series members.

    The run and ``mosaic pipeline verify`` both read an entry's input through a load
    that this builds, so a verification reads what the run read.

    Attributes:
        manifest: The entries to load, by entry key.
        resolved: The scope that resolved the manifest, which names each series
            member's files.
        entry_map: Each entry key's group and sequence, as *resolved* gives them.
            Read from the scope once, since each read builds the mapping.
        dataset: What :func:`~mosaic.core.pipeline.entry_pool.dataset_ref` gave for
            the mode in which the loads run.
        pair_filter_spec: The nearest-neighbor run of a pair-filtered feature,
            ``None`` for none.
        widens_individuals: Whether an entry's load widens individual inputs onto
            the pair rows of input 0.
        overlap_frames: The frames of context read from each neighboring entry,
            ``None`` without overlap.
        frame_start: The first frame kept, ``None`` for no lower bound.
        frame_end: The frame after the last kept, ``None`` for no upper bound.
        time_window: The window of ``time`` kept.
        join: The step's declared merge, ``None`` for the undeclared one.
        footers: The footer memo whose records go with each load.
        views: The cameras of a feature over views, in sorted order, ``None`` for
            any other feature.
        views_over_runs: Whether each view is a feature run.
        empty_tables: By entry key, the frames of no rows that go with its load
            (:func:`~mosaic.core.pipeline._views.empty_view_tables`).
        view_causes: By entry key, why each camera that the entry lacks has no
            table (:func:`~mosaic.core.pipeline._views.missing_view_causes`).
    """

    manifest: Manifest
    resolved: ResolvedScope
    entry_map: dict[str, tuple[str, str]]
    dataset: Dataset | str
    pair_filter_spec: NNResult | None
    widens_individuals: bool
    overlap_frames: int | None
    frame_start: int | None
    frame_end: int | None
    time_window: TimeWindow
    join: InputJoin | None
    footers: ParquetFooterMemo
    views: tuple[str, ...] | None = None
    views_over_runs: bool = False
    empty_tables: Mapping[str, Mapping[str, pd.DataFrame | None]] = field(
        default_factory=dict[str, Mapping[str, pd.DataFrame | None]]
    )
    view_causes: Mapping[str, Mapping[str, str]] = field(
        default_factory=dict[str, Mapping[str, str]]
    )

    def pair_filter(self, group: str, sequence: str) -> PairFilter | None:
        """The nearest-neighbor filter a task builds for the entry, ``None`` for none."""
        if self.pair_filter_spec is None:
            return None
        return PairFilter(
            dataset=self.dataset,
            spec=self.pair_filter_spec,
            group=group,
            sequence=sequence,
        )

    def _neighbor_load(
        self, neighbor: Entry | None, file_specs: FileSpecs | None
    ) -> NeighborLoad | None:
        """The load of a neighboring entry's input, ``None`` for no such entry."""
        if neighbor is None or file_specs is None:
            return None
        return NeighborLoad(
            file_specs=tuple(file_specs),
            pair_filter=self.pair_filter(*neighbor),
        )

    def _overlap_of(self, entry: ManifestEntry) -> Overlap | None:
        """The neighboring entries the entry's task reads, ``None`` without overlap."""
        if self.overlap_frames is None:
            return None
        return Overlap(
            frames=self.overlap_frames,
            previous=self._neighbor_load(entry.prev_entry, entry.prev_file_specs),
            following=self._neighbor_load(entry.next_entry, entry.next_file_specs),
        )

    def _footers_of(
        self, entry: ManifestEntry, overlap: Overlap | None
    ) -> tuple[FooterRecord, ...]:
        """The footers the run parsed of the entry's inputs and, where the load reads them, its neighbors'.

        The load reads a neighboring entry's footers when it projects columns
        or widens individual inputs onto pair rows. They are parsed here, in
        the run's process and under its memo, so that a neighboring entry's
        footer is parsed once, whatever the entry that reads it. A file whose
        footer cannot be read is left to the task's load, which fails with the
        error of the read.
        """
        paths = [_footer_path(table) for table, _ in entry.file_specs]
        if overlap is not None and (
            entry.projection is not None or self.widens_individuals
        ):
            for neighbor in (overlap.previous, overlap.following):
                if neighbor is None:
                    continue
                for table, _ in neighbor.file_specs:
                    if (path := _footer_path(table)) is None:
                        continue
                    with suppress(ParquetUnreadable):
                        _ = table.footer()
                    paths.append(path)
        return self.footers.records(path for path in paths if path is not None)

    def entry_load(
        self, entry_key: str, series: SeriesLoad[NeighborLoad] | None = None
    ) -> EntryLoad:
        """The load of the entry *entry_key*, as the run hands it to a worker."""
        group, sequence = resolve_sequence_identity(entry_key, self.entry_map)
        entry = self.manifest[entry_key]
        overlap = self._overlap_of(entry)
        return EntryLoad(
            entry_key=entry_key,
            file_specs=tuple(entry.file_specs),
            projection=entry.projection,
            expands_individuals=self.widens_individuals,
            pair_filter=self.pair_filter(group, sequence),
            overlap=overlap,
            frame_start=self.frame_start,
            frame_end=self.frame_end,
            time_window=self.time_window,
            footers=self._footers_of(entry, overlap),
            join=self.join,
            missing_inputs=entry.missing_inputs,
            series=series,
            views=self.views,
            views_over_runs=self.views_over_runs,
            empty_tables=self.empty_tables.get(entry_key, {}),
            view_causes=self.view_causes.get(entry_key, {}),
        )

    def member_load(self, member: Entry) -> NeighborLoad:
        """The load of *member* of a recording, read around an entry.

        Raises:
            TypeError: If a file of *member* is no table reference.
        """
        files = self.resolved.series_files[member]
        file_specs: FileSpecs = []
        for table, spec in files.file_specs:
            match table:
                case StoredTable() | ConvertedOnRead():
                    file_specs.append((table, spec))
                case _:
                    msg = (
                        f"a file of member {member!r} is a {type(table).__name__} "
                        "and no table reference"
                    )
                    raise TypeError(msg)
        return NeighborLoad(
            file_specs=tuple(file_specs),
            pair_filter=self.pair_filter(*member),
            entry_key=make_entry_key(*member),
            missing_inputs=files.missing_inputs,
        )

    def _side_load(self, side: SeriesSide) -> SeriesSideLoad[NeighborLoad]:
        return SeriesSideLoad(
            tuple(self.member_load(member) for member in side.members), side.end
        )

    def series_load(
        self, layout: SeriesLayout, entry: Entry
    ) -> SeriesLoad[NeighborLoad]:
        """The members the width walk of *entry* reads on each side."""
        before, after = series_sides(layout, entry)
        return SeriesLoad(self._side_load(before), self._side_load(after))

    def stream_part(
        self, layout: SeriesLayout, entry: Entry, compute: frozenset[str]
    ) -> StreamPart[NeighborLoad]:
        """The members of the recording part that holds *entry*, and its ends."""
        members = next(
            (
                part.members
                for part in layout.recording_of(entry).parts
                if any(member.entry == entry for member in part.members)
            ),
            (layout.member(entry),),
        )
        absent = {
            make_entry_key(*member.entry): SeriesEnd(
                "absent",
                make_entry_key(*member.entry),
                member.cases.index("absent"),
            )
            for member in members
            if "absent" in member.cases
        }
        return StreamPart(
            name=layout.part_of(entry),
            members=tuple(
                NeighborLoad(
                    file_specs=(),
                    pair_filter=None,
                    entry_key=make_entry_key(*member.entry),
                )
                if make_entry_key(*member.entry) in absent
                else self.member_load(member.entry)
                for member in members
            ),
            absent=absent,
            compute=compute,
            before=series_sides(layout, members[0].entry)[0].end,
            after=series_sides(layout, members[-1].entry)[1].end,
        )


def entries_by_part(
    layout: SeriesLayout, by_entry: Mapping[Entry, str]
) -> dict[str, list[Entry]]:
    """The entries of *by_entry* in each recording part, in recording order."""
    by_part: dict[str, list[Entry]] = {}
    for recording in layout.recordings:
        for member in recording.members:
            if member.entry in by_entry:
                by_part.setdefault(layout.part_of(member.entry), []).append(
                    member.entry
                )
    return by_part


@dataclass(frozen=True, slots=True)
class PartProbe:
    """What asking a recording part's entries for their context came to.

    Attributes:
        context: The context the first entry that answered declared, ``None``
            when none answered or the feature declares none.
        template: The load of the entry that answered, which the part's members
            are loaded like. ``None`` when none answered.
        answered: The key of the entry that answered, blank for none.
        rows: The table that entry's probe read and the rows its merge left out.
    """

    context: SeriesContext | None
    template: EntryLoad | None
    answered: str
    rows: MemberRows

    def streaming(self) -> tuple[SeriesContext, EntryLoad] | None:
        """The context and template load of a part that reads until a break.

        ``None`` for a part whose entries take the width walk, each asking for its
        own context again.
        """
        if self.context is None or self.template is None:
            return None
        return (self.context, self.template) if self.context.until_break else None


def probe_part(
    feature: Feature,
    loader: EntryLoader,
    entries_of_part: Sequence[Entry],
    by_entry: Mapping[Entry, str],
) -> PartProbe:
    """Ask the entries of one recording part, in order, for the feature's context.

    The entries are loaded until one answers, so that an entry of no rows or one
    that cannot be read leaves the choice to the next. The part's entries then take
    the width walk, each asking for its own context again, or the part is streamed
    at once.
    """
    for entry in entries_of_part:
        load = loader.entry_load(by_entry[entry])
        probe = probe_series_context(feature, load)
        if probe.answered:
            return PartProbe(
                probe.context, load, by_entry[entry], (probe.rows, probe.unmatched)
            )
    return PartProbe(None, None, "", (None, ()))


@dataclass
class _PhaseState:
    """What one phase of apply has measured and holds, beside the run's other figures.

    The sampling thread reads it through :attr:`_RunCost.phase`, and the apply
    threads update it, one assignment at a time.

    Attributes:
        settings: How the phase runs its entries.
        in_flight: The entries in flight, and what each cost.
        estimate: The memory an input row in flight has cost.
        worker_bases: What a process worker holds before it applies an entry.
        peak_sample: The largest sample taken with an entry in flight.
        apply_span: From the phase's first entry loading to its latest output
            written.
        closed: Whether the phase's pool has written its final report, after
            which the run publishes no further report for the phase.
    """

    settings: _ApplySettings
    in_flight: EntriesInFlight
    estimate: RowCostEstimate
    worker_bases: WorkerBases = field(default_factory=WorkerBases)
    peak_sample: PeakSample | None = None
    apply_span: ApplySpan = field(default_factory=lambda: ApplySpan())
    _peak_lock: threading.Lock = field(default_factory=threading.Lock)
    closed: bool = False

    def apply_wall_seconds(self) -> float:
        """From the phase's first flight start to its last output written, else 0."""
        return self.apply_span.seconds()

    def consider_peak(
        self,
        bytes_: int,
        *,
        entries: int,
        rows: int,
        pair_frames: int,
        pair_frames_bound: bool,
        live_workers: int,
    ) -> None:
        """Replace the peak sample with this one when it is larger and has entries.

        Samples arrive from the sampling thread and from apply threads, so the
        compare and the assignment happen under one lock.
        """
        with self._peak_lock:
            self.peak_sample = larger_peak(
                self.peak_sample,
                bytes_=bytes_,
                entries=entries,
                rows=rows,
                pair_frames=pair_frames,
                pair_frames_bound=pair_frames_bound,
                live_workers=live_workers,
            )


def _new_phase_state(
    settings: _ApplySettings, watch: MemoryWatch, *, parent_base: int | None = None
) -> _PhaseState:
    """Return the state of a phase that has measured nothing.

    Args:
        settings: How the phase runs its entries.
        watch: The attempt's watch, whose CPU the entries in flight stamp.
        parent_base: The run's own memory in the run's measure, once the base
            sample has measured it, else ``None``.
    """
    estimate = RowCostEstimate()
    if parent_base is not None:
        estimate.parent_base(parent_base)
    return _PhaseState(
        settings=settings,
        in_flight=EntriesInFlight(cpu_seconds=watch.cpu_seconds),
        estimate=estimate,
    )


@dataclass(frozen=True)
class _PhaseOutcome:
    """What a phase of apply decided about its entries.

    Attributes:
        cache_hit: Whether every entry was served from a valid output on disk.
        computed: How many entries the phase set out to compute, those refused
            before their input was read among them.
    """

    cache_hit: bool
    computed: int


@dataclass(frozen=True, slots=True)
class _CachedOutput:
    """The cells a cached output carries forward when the run serves it.

    Attributes:
        n_rows: The output's row count, read from its footer.
        composition: The declared-root composition its row recorded.
        tracks_composition: The tracks composition its row recorded.
        input_composition: The upstream roots' composition its row recorded.
        neighbors: The neighbors its row recorded.
        model_state: The fit-state cell its row recorded.
        summary_join: The summary-join cell its row recorded.
        media_scale: The media-scale cell its row recorded.
        param_runs: The cell of the referred tables its row recorded.
    """

    n_rows: int
    composition: str
    tracks_composition: str
    input_composition: str
    neighbors: str
    model_state: str
    summary_join: str
    media_scale: str
    param_runs: str


@dataclass
class _RunCost:
    """What a feature run has measured of its fit and its entries, beside the watch.

    The sampling thread reads it to write a report, and the run's thread and its
    apply threads update it, one assignment at a time. The figures of the entries
    in the running phase are in ``phase``.

    The run fixes its measure at the base sample: the non-reclaimable figure where
    that sample measured it (``nonreclaimable``), else tree RSS. Every figure the
    estimate and the gate take afterwards is in that measure.
    """

    phase: _PhaseState
    fitting: bool = False
    fit_seconds: float = 0.0
    fit_peak_rss_bytes: int = 0
    fit_entries: int = 0
    fit_input_rows: int = 0
    high_water_after_fit: int | None = None
    base_rss_bytes: int = 0
    base_nonreclaimable_bytes: int = 0
    parent_base_bytes: int | None = None
    nonreclaimable: bool = False
    peak_rss_bytes: int = 0
    admission_waits: int = 0
    entries_with_rows_written: int = 0
    last_report: ResourceReport | None = None

    def end_fit(self, watch: MemoryWatch, seconds: float) -> None:
        """Freeze the fit's figures, its high-water mark counted once it has risen."""
        self.fit_seconds = seconds
        self.fit_peak_rss_bytes = max(
            watch.peak_rss_bytes, watch.high_water_mark_since()
        )
        self.high_water_after_fit = watch.high_water_mark()
        self.fitting = False

    def figure_of(self, sample: MemorySample) -> int | None:
        """Return *sample*'s memory in the run's measure.

        ``None`` for a sample of a non-reclaimable run that could not measure the
        figure. A caller leaves that sample out rather than read it as 0.
        """
        if self.nonreclaimable:
            return sample.nonreclaimable_bytes
        return sample.tree_rss_bytes

    def reported_peak(self, peak: int) -> int:
        """Return the largest resident memory reported so far, *peak* included.

        A phase that does not count the process's high-water mark reports a lower
        figure than one that does, and the attempt's peak never falls below what
        an earlier report gave.
        """
        self.peak_rss_bytes = max(self.peak_rss_bytes, peak)
        return self.peak_rss_bytes


def _report_worker_base(
    ctx: JobContext,
    watch: MemoryWatch,
    cost: _RunCost,
    feature: Feature,
    build: FeatureBuild,
) -> None:
    """Measure one process worker's own memory, and report it beside the frozen figures.

    One worker is spawned as process mode spawns them, and runs
    :func:`process_worker_base`, which builds *feature* from *build* and so loads its
    state from the run root the run loaded it from. Its CPU, time and memory enter no
    other figure, because the report repeats the last one written. Nothing is spawned
    when the limit has less available than the run's own base, which a worker at least
    matches, and a worker that fails to start reports nothing.
    """
    frozen = cost.last_report
    limit = watch.limit
    if frozen is None or limit is None or limit.available_bytes < frozen.base_rss_bytes:
        return
    try:
        with caller_guarded_process_pool(1, mp.get_context("spawn")) as pool:
            measured = pool.submit(process_worker_base, build).result()
    except Exception as exc:
        print(
            f"[feature:{feature.name}] could not measure a process worker: {exc}",
            file=sys.stderr,
        )
        return
    if measured.rss_bytes > 0:
        ctx.resources(
            replace(
                frozen,
                worker_base_rss_bytes=measured.rss_bytes,
                worker_base_nonreclaimable_bytes=measured.nonreclaimable_bytes or 0,
            )
        )


def run_feature(
    ds: Dataset,
    feature: Feature,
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
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    asks_every_entry: bool | None = None,
    min_free_memory_fraction: float = 0.0,
    measure_worker_base: bool = False,
    admission_margin: float = 0.0,
    probe: ProbeRecord | None = None,
    phases: Sequence[ApplyPhase] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    refit: bool = False,
    join: InputJoin | None = None,
) -> Result:
    """Apply a Feature over a chosen scope (default: whole dataset).

    Input routing is determined by ``feature.inputs``: tracks (default),
    a single upstream feature, or a multi-input set. Within a run each parquet's
    footer is read once until the file changes.

    Args:
        feature: The feature object implementing the Feature protocol.  Its ``inputs``
            attribute controls where data is read from.
        scope: What to cover, as :class:`~mosaic.core.scope.Scope` -- the selector the
            command line, a recipe and every op already take. ``None``, the default,
            covers every entry the inputs resolve. ``Scope(entries=[...])`` names an
            arbitrary subset, unambiguous where sequence names repeat across groups.
            ``Scope(groups=[...], sequences=[...])`` narrows by name, combining as a
            cross product. A camera-addressed selector is refused, since a
            feature's output is keyed by ``(group, sequence)``.
        tracks_run_id: Which tracks *variant* the ``"tracks"`` input resolves to.
            ``None``, the default, lets each entry resolve to whichever variant it has
            -- which is every dataset except one holding two genuinely different recipes
            for the same sequence, where resolution refuses rather than guesses and this
            is the way to answer it. ``""`` names the unlabelled tables written before
            tracks carried an identity.
        overwrite: Overwrite existing outputs for this run_id.
        parallel_workers: When >1 and the feature declares itself parallelizable, run
            the apply phase in parallel. Defaults to sequential execution.
        parallel_mode: Execution backend when parallel_workers > 1. 'thread' (default)
            uses ThreadPoolExecutor; 'process' uses ProcessPoolExecutor, which spawns an
            interpreter per worker and pickles each entry's table to it, and so uses
            much more memory than threads. A worker that dies raises
            :class:`~mosaic.core.pipeline.parallelism.WorkerProcessDied`, and the
            entries already written are kept.
        min_free_memory_fraction: With several workers, the share of the memory limit
            that applies, a container's or else the host's, that must stay available.
            While it is lower the run waits for its in-flight entries before it starts
            another, and raises
            :class:`~mosaic.core.pipeline.parallelism.MemoryFloorReached` when it is
            still lower with none in flight. 0 turns the check off. The check runs
            before each entry's table is loaded.
        admission_margin: With several workers, the factor on an entry's predicted
            memory before it is admitted beside the entries in flight; 0 turns the gate
            off, otherwise from 1 to 4. The prediction comes from what the run's own
            entries cost per input row, so the first entry runs alone, and entries start
            largest first. An entry starts beside others only when its prediction fits
            what the run may grow to: the memory available under the limit plus the
            run's own, less the floor. Otherwise it waits for the entries in flight and
            starts alone. The prediction and the run's own memory are the memory the
            kernel cannot reclaim where the run measures it, else the process tree's
            resident memory. An entry whose prediction without the margin exceeds the
            limit less the floor raises
            :class:`~mosaic.core.pipeline.parallelism.EntryOverMemoryLimit`, and the
            entries already written are kept. The margin changes neither the run id nor
            the outputs.
        measure_worker_base: After the last entry, start one process worker that
            rebuilds the feature and loads its state without applying anything, and
            record its resident memory as ``worker_base_rss_bytes`` in one more
            ``resources`` event, which repeats the run's other figures. Only for a
            feature that may run in process workers, and skipped when the memory limit
            has less available than the run's own base. A process-mode run records the
            figure from its workers instead.
        probe: Marks the attempt as a probe or a named subset of a pipeline step: the
            record is written as the run-log's ``probe`` event right after
            ``started``. ``None``, the default, writes none.
        phases: Applies the entries in phases, each with its own workers, mode, gate and
            worker-base measure, which replace *parallel_workers*, *parallel_mode*,
            *admission_margin* and *measure_worker_base*. *min_free_memory_fraction*
            applies to every phase. The phases are one attempt: one ``started``, one
            run id, one fit, a total of every phase's entries and one final
            ``entries_written``. Every entry the run's inputs resolve is in exactly
            one phase, and an entry a phase names that they do not resolve is left
            out. A phase that is left with no entry is skipped, and consecutive
            phases that run alike (the same workers, the same way of running them,
            the same gate and floor, as one entry at a time in threads is whatever
            mode was asked) are one phase. Each phase has its own state: it writes
            its own levels, peak sample, per-row estimate and worker bases in its own
            final ``resources`` event, and a reader that takes each mode's last event
            reads the phase of that mode. The fit, the memory and CPU of the process
            tree and the admission waits span the attempt, and the peak resident
            memory never falls below an earlier report's. ``apply_wall_seconds`` is the
            phase's own, from its first entry's flight start to its last output written.
            A later phase runs after the earlier phase's pool has closed. An entry lost
            in any phase is in ``Result.failed_entries``, :class:`AllEntriesFailed` is
            raised only when every entry the run computed was lost, and an exception
            from a phase ends the attempt there, with the earlier phases' final events
            kept. ``None``, the default, is one phase over every entry.
        tag_revision: For a feature that reads the tag table, the revision to read,
            naming the key ``dataset``. ``None``, and a reference without a revision,
            read the latest indexed revision, resolved once before the run id is
            computed. A feature that reads no tags ignores it.
        scoring_revisions: For a labels source that reads scoring revisions, the
            revision to read for each key a reference names without a ``revision``,
            by key. A key left out reads the latest indexed revision, resolved once
            before the run id is computed. A feature whose sources read no revision
            ignores it.
        refit: Fit the run again under its run id, whatever its fit record says, and
            compute every entry the invocation asks for from the new fit. No record
            is read before the fit. An unreadable record, or a fit a linked dataset
            holds, is therefore fitted again into this dataset's own run root.
            A fit pinned to its training set is fitted over its training entries,
            whatever the scope. A run whose own record already names
            *execution_id* loads that fit instead. The attempts of one request
            therefore fit once. A feature that applies a model ignores it. Unlike
            *overwrite*, which recomputes the entries from the stored fit, it
            enters neither the run id nor ``params.json``.
        join: How the later inputs of a step of several inputs merge onto the rows
            of input 0 (:class:`~mosaic.core.pipeline.input_join.InputJoin`).
            ``None``, the default, is the undeclared merge, which keeps the rows
            that every input covers. A declaration keeps every row of input 0 and
            every entry of input 0, refuses a later input that repeats a key, and
            enters the run id and ``params.json``. An entry that it refuses, or
            that a later input does not hold, fails alone. It has no meaning for a
            step of one input, for a feature that stacks its inputs and for one
            that joins them on the frame alone, which raise ``ValueError``.
        overlap_frames: Load this many frames of context from the sequences on either
            side, so a feature computing across frames -- a rolling window, a backward
            difference, a wavelet -- has real data where it would otherwise have an
            edge. The context is trimmed back off the output, so the run writes exactly
            the rows it would have without it, with better numbers near the boundaries.

            Frames, not rows: the window is a neighboring entry's last (or first) N
            frame *numbers*, however many individuals each holds.

            Neighbors exist only inside a **continuous group**, one whose sequences
            are time divisions of a single recording, numbered on one frame axis. An
            entry outside one reads only its own frames, and the run prints one note
            to stderr counting such entries. A continuous group whose sequences
            restart their numbering is refused, because they are not one axis and
            splicing them produces plausible, wrong numbers. The feature must also
            declare ``accepts_overlap``. Mutually exclusive with frame/time filters.
        filter_start_frame: If set, only include frames >= this value.
        filter_end_frame: If set, only include frames < this value.
        filter_start_time: If set, only include rows whose ``time`` is >= this many
            seconds.
        filter_end_time: If set, only include rows whose ``time`` is < this many
            seconds.
        check_output: A feature's own validator,
            ``check_output(self, meta, run_root) -> bool`` (e.g. one that verifies
            side-car media), always runs on each candidate cache hit, and an entry that
            fails it is recomputed. When True, each candidate is also read in full
            before it is skipped (``pq.read_table``), which costs roughly an input-load
            per entry, so leave it off for routine runs. No effect when overwrite=True
            or when state is not cached.
        execution_id: Reuse an externally minted ULID attempt id (how a Layer-2
            subprocess inherits its identity); otherwise a fresh one is generated.
        owner: Free-form attribution recorded on the attempt's run-log.
        track: Record this attempt (status/progress/heartbeat) into an append-only
            JSONL run-log under ``<dataset_root>/.mosaic/runs/``. Set False to run
            without leaving any attempt record.
        progress_callback: Receives per-entry (and, for trainers, per-epoch) progress.
            Defaults to the JSONL run-log keyed by ``execution_id`` when tracking is on.
        cancel_token: Cooperative cancellation, polled between entries. The default
            token is inert.
        asks_every_entry: Whether this invocation asks for every entry of the dataset,
            whatever *scope* names. A scope-free run asked once for every entry reads
            ``partial`` in the inventory when the dataset gains an entry it lacks.
            ``None``, the default, reads the answer from *scope*: an unset selector asks
            for every entry. A recipe step passes the entries it computes as *scope* and
            passes ``True`` here when neither its request nor its step scope narrowed
            it.

    Returns:
        Carries ``feature`` and ``run_id`` (the content id), plus ``execution_id``,
        ``cache_hit``, ``failed_entries`` and ``entries_written`` (excluded from
        serialization, so they never perturb a downstream feature's ``run_id``).

    Raises:
        ScopeRefused: *scope* names a camera. Raised before the attempt opens.
    """
    from mosaic.core.pipeline.definitions.loader import narrow_to_apply
    from mosaic.core.pipeline.definitions.scope import definition_scope

    if refusal := camera_scope_refusal(feature.name, scope, "refuses"):
        raise ScopeRefused(refusal)
    # An instance built by calling its class holds the fit flags its class
    # declares, and one given a model applies it and fits nothing.
    narrow_to_apply(feature)
    # The run skips loading a definition because the feature is already built. It
    # reads the sidecar of a ``def.`` producer of its inputs.
    with definition_scope(ds, load=False):
        storage_feature_name = derive_storage_name(
            feature.name, feature.inputs.storage_suffix()
        )
        with job_context(
            ds,
            kind="feature",
            target=storage_feature_name,
            execution_id=execution_id,
            owner=owner,
            track=track,
            progress_callback=progress_callback,
            cancel_token=cancel_token,
            commit_own=commit_own_attempt,
        ) as ctx:
            scratch = _RefitScratch()
            try:
                if probe is not None and ctx.run_log is not None:
                    probe.write(ctx.run_log)
                footers = ParquetFooterMemo()
                with memoized_footers(footers):
                    return _run_feature_impl(
                        ds,
                        feature,
                        ctx,
                        storage_feature_name,
                        scratch,
                        footers=footers,
                        scope=scope,
                        tracks_run_id=tracks_run_id,
                        labels_run_id=labels_run_id,
                        overwrite=overwrite,
                        parallel_workers=parallel_workers,
                        parallel_mode=parallel_mode,
                        overlap_frames=overlap_frames,
                        filter_start_frame=filter_start_frame,
                        filter_end_frame=filter_end_frame,
                        filter_start_time=filter_start_time,
                        filter_end_time=filter_end_time,
                        check_output=check_output,
                        asks_every_entry=asks_every_entry,
                        min_free_memory_fraction=min_free_memory_fraction,
                        measure_worker_base=measure_worker_base,
                        admission_margin=admission_margin,
                        phases=phases,
                        tag_revision=tag_revision,
                        scoring_revisions=scoring_revisions,
                        refit=refit,
                        join=join,
                    )
            finally:
                try:
                    _close_feature(feature)
                finally:
                    scratch.cleanup()


def _feature_distribution(feature: Feature) -> str:
    """The installed package that supplied *feature*, as its rows record it."""
    from mosaic.behavior.feature_library.registry import feature_distribution

    return feature_distribution(type(feature))


def _run_feature_impl(
    ds: Dataset,
    feature: Feature,
    ctx: JobContext,
    storage_feature_name: str,
    scratch: _RefitScratch,
    *,
    footers: ParquetFooterMemo,
    scope: Scope | None = None,
    tracks_run_id: str | None = None,
    labels_run_id: str | None = None,
    overwrite: bool = False,
    parallel_workers: int | None = None,
    parallel_mode: str | None = "thread",
    overlap_frames: int = 0,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
    check_output: bool = False,
    asks_every_entry: bool | None = None,
    min_free_memory_fraction: float = 0.0,
    measure_worker_base: bool = False,
    admission_margin: float = 0.0,
    phases: Sequence[ApplyPhase] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    refit: bool = False,
    join: InputJoin | None = None,
) -> Result:
    """Body of :func:`run_feature`, executed inside a :func:`job_context`.

    ``ctx`` owns the attempt lifecycle (status/progress/cancel via its append-only
    JSONL run-log). What-ran and cache state live in ``index.csv`` + the parquet
    outputs on disk, the permanent source of truth. A fit run again, for
    changed inputs or on request (*refit*), offers ``load_state`` the empty
    directory of *scratch*. *footers* is the footer memo the run entered, whose
    records of an entry's inputs go with each entry its worker loads. *join* is the
    step's declared merge, which reaches every load of the run and its identity.
    """
    # The frame-only-merge escape, for the one feature that declares it.
    cross_join = feature.name in CROSS_JOIN_FEATURES
    # A declaration is refused where it has no meaning, before anything is resolved.
    if join is not None:
        refusal = join_refusal(
            len(feature.inputs.root),
            stacks=stacks_inputs(feature),
            cross_join=cross_join,
        )
        if refusal:
            raise ValueError(refusal)
    # Made inside the attempt, as the refusal above, so it is recorded there.
    refused = views_refusals(
        feature,
        tracks_run_id=tracks_run_id,
        overlap_frames=overlap_frames,
        filter_start_frame=filter_start_frame,
        filter_end_frame=filter_end_frame,
        filter_start_time=filter_start_time,
        filter_end_time=filter_end_time,
    )
    if refused:
        raise ValueError(refused[0][1])
    views = views_of(feature)
    # A feature that reads a feature run for each camera, as opposed to a tracks
    # variant for each.
    views_over_runs = views is not None and all(
        isinstance(view, Result) for _, view in views.ordered()
    )
    # A feature that reads its series across a recording reads the members the
    # recording's rule names, which overlap would read a second time.
    reads_series = reads_recording_series(feature)
    if reads_series and overlap_frames > 0:
        raise ValueError(series_overlap_refusal(feature.name, overlap_frames))
    # Individual inputs widened onto the pair rows of input 0.
    widens_individuals = expands_individuals(feature)
    # Frame range and time window, which exclude overlap
    check_one_filter_per_boundary(
        filter_start_frame, filter_end_frame, filter_start_time, filter_end_time
    )
    frame_start, frame_end = filter_start_frame, filter_end_frame
    time_window = TimeWindow(filter_start_time, filter_end_time)
    has_frame_filter = (
        frame_start is not None or frame_end is not None or time_window.is_set
    )
    if has_frame_filter and overlap_frames > 0:
        raise ValueError("Frame/time filters and overlap_frames are mutually exclusive")
    if not 0.0 <= min_free_memory_fraction < 1.0:
        msg = f"min_free_memory_fraction must be in [0, 1), not {min_free_memory_fraction}"
        raise ValueError(msg)
    if not valid_admission_margin(admission_margin):
        msg = f"admission_margin must be 0 (off) or from 1 to 4, not {admission_margin}"
        raise ValueError(msg)

    # The selector as the caller named it. An unset one covers every entry the
    # inputs resolve, the same answer an absent narrowing has always given here.
    selector = scope if scope is not None else Scope()

    # An explicitly empty selector is refused. A refit builds its own selector
    # over its training entries and is not checked here. An op answers this
    # question instead of refusing it, through ``check_scope_takes``, which reads
    # the selector rather than the resolution.
    refusal = empty_selector_refusal(selector)
    if refusal:
        raise ValueError(refusal)

    # A definition's references are checked before any root of the run is written.
    _refuse_unusable_references(ds, feature, storage_feature_name)

    # Pin every unpinned upstream *before* anything hashes or reads it. An
    # unpinned reference used to be resolved after the digest, into a local that
    # was discarded, so a run that consumed the latest `extract-templates` and a
    # run that consumed a later one shared one identifier and one directory.
    # Resolution reads the filesystem; compute_run_id below stays pure.
    resolutions = resolve_references(ds, feature)
    # The fit-state digest of each pinned fit, read before anything of the run
    # is written. An unreadable digest then refuses the run with its root
    # unmade.
    # Rows record them with the run's own digest, and a cached row that
    # recorded others is recomputed.
    fit_states_now = _current_fit_states(ds, feature)
    _refuse_reads_of_empty_tables(ds, feature)

    manifest, resolved = input_manifest(
        ds, feature, selector, tracks_run_id=tracks_run_id, join=join
    )

    # A feature that can read across a recording but reads each entry alone gives
    # a divided recording a result that depends on its cuts.
    if (
        isinstance(feature, ReadsSeriesContext)
        and not reads_series
        and any(entry.continuous for entry in manifest.values())
    ):
        print(
            f"[feature:{feature.name}] series 'entry': a divided recording was cut "
            "into entries, and each is computed alone, so the result depends on "
            "where the recording was cut. Set series to 'recording' to read each "
            "individual's series across the recording.",
            file=sys.stderr,
        )

    # Built once: the property rebuilds the map on each access, and the run asks
    # for it once for each entry.
    entry_map = resolved.entry_map

    # How each phase of the apply runs its entries. A phased run is refused here,
    # before anything is recorded, when the phases do not split the manifest.
    phase_plan: list[tuple[_ApplySettings, Manifest]] = (
        [
            (
                _apply_settings(
                    feature,
                    workers=parallel_workers,
                    mode=parallel_mode,
                    admission_margin=admission_margin,
                    min_free_memory_fraction=min_free_memory_fraction,
                    measure_worker_base=measure_worker_base,
                ),
                manifest,
            )
        ]
        if phases is None
        else _phased_manifest(
            feature,
            phases,
            manifest,
            entry_map,
            min_free_memory_fraction=min_free_memory_fraction,
        )
    )

    # A planar feature handed a world-frame table would compute on two of its
    # three axes and report success, so the space is checked before anything is
    # hashed or read.
    refuse_unsupported_track_space(
        feature_track_spaces(feature), feature.name, resolved.track_spaces
    )
    # A schema that is not registered and records no space is read as it was,
    # which is worth saying once where the feature judges spaces.
    warn_of_unknown_spaces(ds, feature, resolved)
    # What a feature reading this run's output is shown, computed here because the
    # document that records it is built before anything runs.
    output_space = recorded_output_space(feature, resolved.track_spaces)

    # Overlap is refused up front, over the whole manifest, rather than as the
    # iteration reaches each entry: a run that cannot do what was asked should
    # fail before it writes half its outputs. Both halves are checked here --
    # whether the feature can be handed a frame spanning several entries, and
    # whether each continuous group forms the single axis that makes the
    # neighbors meaningful. Entries outside a continuous group read no context.
    if overlap_frames > 0:
        require_overlap_capable(feature, overlap_frames)
        verify_overlap_supported(manifest, overlap_frames)
        without_context = sum(not entry.continuous for entry in manifest.values())
        if without_context:
            print(
                _no_context_note(feature.name, overlap_frames, without_context),
                file=sys.stderr,
            )

    # Labels are a params dependency, not a manifest input, so they are resolved
    # here rather than inside build_manifest -- and *before* compute_run_id, so a
    # run over different label content gets a different identifier.
    # The resolutions are handed to _resolve_dependencies below, so the variant
    # the identity is built from is the variant the fit actually reads, from one
    # read of the index.
    labels = resolve_run_labels(
        ds,
        feature,
        resolved,
        labels_run_id=labels_run_id,
        scoring_revisions=scoring_revisions,
    )

    # The tag table a feature reads is resolved once, here, and the same revision
    # feeds the identifier and the lookup handed to the feature below, so an
    # import between the two cannot make the output disagree with the run id.
    tags = feature_tag_read(ds, feature, tag_revision)
    tag_record: TagReadRecord | None = None
    if tags is not None:
        resolved.label_revisions = (*resolved.label_revisions, tags[1])
        tag_record = _record_tag_read(feature, resolved, tags[0])
    behavior_record = _record_behavior_read(resolved, labels)

    # Run ID: content hash of params+inputs+frames (+scope). Attempt-level
    # identity (execution_id, progress, cancel) is deliberately NOT part of it.
    run_id, params_hash = compute_run_id(
        feature,
        frame_start,
        frame_end,
        resolved,
        overlap_frames=overlap_frames,
        time_window=time_window,
        join=join,
    )
    ctx.set_run_id(run_id)
    ctx.set_total(len(manifest))
    # Beside the identity rather than at the end: which tables this run read is
    # exactly what is wanted from an attempt that was killed halfway, and a fact
    # written at the end is one such an attempt never records. A global feature's
    # ResolvedScope is empty and honestly records none.
    ctx.tracks_variant(resolved.tracks_variants)
    # The entries that the run loses, counted in full and named for the first few.
    if resolved.entries_left_out:
        ctx.entries_unmatched(
            len(resolved.entries_left_out),
            [
                (make_entry_key(group, sequence), positions)
                for (group, sequence), positions in list(
                    resolved.entries_left_out.items()
                )[:UNMATCHED_SAMPLE]
            ],
            message=_warn_unknown_camera(resolved),
        )

    # What a batch's commit judges, stated before any entry runs: every entry the
    # scope resolved, those the inputs' intersection left out among them.
    _state_expected_entries(
        ctx,
        ds,
        storage_feature_name,
        run_id,
        None
        if reads_no_entries(feature) and not manifest
        else sorted(
            {
                *(resolve_sequence_identity(key, entry_map) for key in manifest),
                *resolved.entries_left_out,
            }
        ),
        resolved.entries_left_out,
    )

    # The losses of each entry from the revisions the run reads, after the attempt's
    # start and before the run root is made or any entry runs.
    _report_labels_left_out(ctx, labels)
    # The rows that the fit and the entries read outside the frames of their label
    # files, said once after the entries.
    uncovered = UncoveredRows(labeled_frames(labels))
    # An entry's task takes the label files of that entry alone: a process worker
    # is sent what its task holds.
    entry_covered = covered_by_entry(uncovered.covered)

    # The tables that a definition's references name, read once, before the run
    # root is made. A refusal here writes nothing.
    reads_before = DriftReads(ds)
    references = read_run_references(
        ds,
        feature,
        [resolve_sequence_identity(key, entry_map) for key in manifest],
        lambda entry: owes_no_row(
            reads_before,
            feature,
            resolved,
            feature_run_root(ds, storage_feature_name, run_id),
            entry,
        ),
    )

    # The inputs the fit recorded, compared before the run root is made, and a
    # refusal writes nothing. A fit whose inputs changed is fitted again. A refit
    # asked for reads no record, which fits again an unreadable one or a drifted
    # fit that a link holds, and a feature that applies a model ignores it.
    asked_refit = refit and records_fit_inputs(feature)
    drift = (
        None
        if asked_refit
        else _check_fit_inputs(
            ds, feature, storage_feature_name, run_id, fit_states_now, labels
        )
    )
    fit_again = asked_refit or (drift is not None and drift.drifted)

    # Run root + params.json
    run_root = feature_run_root(ds, storage_feature_name, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    # A worker killed in a write left its temporary file here, and a peer of the
    # same run may be writing its own.
    _ = sweep_atomic_temps(run_root, ds.base_dir, ctx.execution_id)
    dataset_base = ds.base_dir.resolve()
    resolved_run_root = run_root.resolve()

    def stored_output(output: Path) -> Path:
        """The index cell of *output*, a file directly in the run root."""
        return Path(stored_form(resolved_run_root / output.name, dataset_base))

    params_path = run_root / "params.json"
    # The marker of a run root that held a run before this invocation. ``None`` for
    # a new one, which takes the current marker.
    held_scheme = read_identity_scheme(run_root) if params_path.exists() else None
    # The document as built here, which the record of a fit reads its cells
    # from. ``None`` when building it failed.
    run_params_now: RunParams | None = None
    try:
        asked, asked_all = _asked_by_now(
            _prior_run_params(ds, storage_feature_name, run_id),
            feature,
            resolved,
            asks_every_entry=(
                resolved.selector.is_unset
                if asks_every_entry is None
                else asks_every_entry
            ),
        )
        # Built by the one payload site (build_run_params_payload). The
        # identity payload follows the same single-site rule. The document is
        # provenance and is not hashed.
        save_payload = build_run_params_payload(
            feature,
            frame_start,
            frame_end,
            resolved,
            resolution_payload(resolutions),
            overlap_frames=overlap_frames,
            time_window=time_window,
            join=join,
            execution_id=ctx.execution_id,
            mosaic_version=installed_version(),
            asked=asked,
            asked_all=asked_all,
            tag_read=tag_record,
            behavior_reads=behavior_record,
            output_track_space=output_space,
        )
        run_params_now = RunParams.model_validate(save_payload)
        # One write of the feature's index that changes no row. Under the index's
        # lock, or in a generation for a tracked index, the document is merged
        # with the file as it is, so invocations of one run keep each other's
        # asked scope, and the index is neither created nor rewritten.
        index_path = feature_index_path(ds, storage_feature_name)
        write_index_file(
            index_path,
            lambda _base: IndexBuild(
                None,
                None,
                mutations=[
                    FeatureParams(
                        index=index_path.as_posix(),
                        run_id=run_id,
                        document=save_payload,
                    )
                ],
            ),
            dataset_dir=ds.base_dir,
        )
    except Exception as exc:
        # A run whose output is in another space than its input's must say so: a
        # reader of the run would otherwise take its positions for its input's.
        if output_space is not None:
            raise RuntimeError(
                f"[feature:{feature.name}] failed to record that its output is in "
                f"track space {output_space!r} in params.json: {exc}"
            ) from exc
        print(
            f"[feature:{feature.name}] failed to save params.json: {exc}",
            file=sys.stderr,
        )

    # The identity-scheme marker. Written atomically and NOT best-effort: it is
    # what makes a half-migrated dataset detectable, so a silently skipped write
    # is a wrong answer rather than a cosmetic loss. run_id carries the
    # *feature's* version, never the version of the hashing contract, and
    # retrofitting this onto identifiers already on disk needs provenance that
    # does not exist -- so it has to be written from the start.
    #
    # It enters no hash and no path. Folding it into compute_run_id would make
    # the marker itself move every identifier, so the detector would cause the
    # event it exists to detect.
    #
    # A run root that held a run and whose marker `mosaic reconcile` would still
    # select for summary-join marks keeps that marker. An invocation covers some
    # of the run's entries, and raising the marker would leave the others merged
    # under the earlier rule with no mark and no note. Reconcile raises it after
    # it writes the marks.
    from .graph.columns import may_share_summary_key

    reads_summary_keys = may_share_summary_key(feature)
    if held_scheme is None or not (
        reads_summary_keys
        and summary_join_pending(held_scheme, len(feature.inputs.root))
    ):
        write_identity_scheme(run_root, FEATURE_IDENTITY_SCHEME)

    # Index CSV setup -- the permanent record of what-ran (run_id, version,
    # params_hash, started_at per entry); complemented by params.json in run_root.
    idx = feature_index(feature_index_path(ds, storage_feature_name))
    idx.ensure()

    # Bind dataset (for features that need media paths, etc.)
    if hasattr(feature, "bind_dataset"):
        feature.bind_dataset(ds)

    # And the scope, for a feature that re-reads tracks itself rather than only
    # consuming the manifest the engine built. The three media features do:
    # `overlay` and the two crop features call back into `play_video` /
    # `load_tracks`, which resolve a variant of their own. Without this the
    # variant this run was built from never reaches them, so `select_variant_rows`
    # sees an entry carrying two recipes and refuses -- which is the ordinary
    # state of any dataset where a tracker has run beside a conversion, and made
    # `run_feature(..., tracks_run_id=...)` silently ineffective for exactly the
    # features whose whole job is to draw the result.
    if hasattr(feature, "set_scope"):
        feature.set_scope(resolved)

    # Read once here, before any apply, so thread workers share one fixed map and
    # process workers are handed the same one. Empty when the run reads no tracks.
    # An overlapped entry's table holds its neighbors' rows too, and a neighbor can
    # be outside the scope.
    tracklets: dict[Entry, bool | None] = {}
    if isinstance(feature, SetsTracklets):
        read_entries = set(resolved.entries)
        if overlap_frames > 0:
            read_entries.update(
                neighbor
                for entry in manifest.values()
                for neighbor in (entry.prev_entry, entry.next_entry)
                if neighbor is not None
            )
        if "tracks" in feature.inputs.root:
            tracklets = tracklets_by_entry(
                ds, tracks_run_id, read_entries, variants=resolved.tracks_variants
            )
        elif views is not None:
            # The variants of its cameras, none for views over feature runs.
            tracklets = tracklets_by_view_entry(
                ds, resolved.tracks_variants, read_entries
            )
    _hand_tracklets(feature, tracklets)

    # The camera of the tracks behind each entry, for a run whose feature reads a
    # media scale or the entry's video. Any other run reads no upstream record for it.
    reads_media_scale = isinstance(
        feature, ReadsMediaScale
    ) and feature.reads_media_scale(resolved)
    cameras_behind: dict[Entry, str] = {}
    if reads_media_scale or isinstance(feature, ReadsEntryVideo):
        camera_reads = DriftReads(ds)
        if views is not None and not views_over_runs:
            # Each entry is made from the table of every view that holds it.
            direct = {
                entry: camera_reads.variant_cameras(resolved.tracks_variants, entry)
                for entry in resolved.entries
            }
        else:
            direct = {
                entry: {camera} if camera else set[str]()
                for entry, camera in resolved.tracks_cameras.items()
            }
        input_cameras = camera_reads.input_camera_reads(direct, resolved.feature_inputs)
        cameras_behind = input_cameras.read
        if isinstance(feature, ReadsEntryVideo):
            feature.set_mixed_cameras(input_cameras.mixed)
    _hand_tracks_cameras(feature, cameras_behind)

    # Resolve dependencies
    artifact_paths, dependency_lookups = _resolve_dependencies(
        ds,
        feature,
        labels,
        tags[0] if tags is not None else None,
        entries=resolved.entries,
        references=references,
    )

    # Resolve pair filter
    pair_filter_spec = named_pair_filter(feature.params)

    # Load state, from the own run root or a linked one. The root that loaded is
    # the one each process worker loads again. A fit run again loads nothing.
    loaded = (
        None
        if fit_again
        else _load_run_state(
            feature,
            ds,
            storage_feature_name,
            run_id,
            artifact_paths,
            dependency_lookups,
        )
    )
    state_ready = loaded is not None
    if not state_ready:
        _refuse_an_unloaded_model(feature)
        if views is not None:
            # The class's `fits` does not say this for a feature that omits it or
            # sets it on the instance, and `fit_input_stream` would hand the fit
            # the camera tables merged column by column.
            msg = (
                f"{feature.name}'s load_state returned False, so the run would fit "
                f"it, and a feature over several cameras fits no model. Return True "
                f"from load_state."
            )
            raise ValueError(msg)

    # Build filter factory (shared by fit and apply phases)
    filter_factory = _make_filter_factory(
        ds, manifest, pair_filter_spec, frame_start, frame_end, time_window
    )

    # Wire the Job Contract into the feature: trainers (FERAL/kpms/...) that
    # expose a ``progress_callback``/``cancel_token`` attribute get epoch-level
    # progress and cooperative cancel routed to this attempt.
    if hasattr(feature, "progress_callback"):
        setattr(feature, "progress_callback", ctx.progress)
    if hasattr(feature, "cancel_token"):
        setattr(feature, "cancel_token", ctx.cancel_token)

    asked_workers = (
        parallel_workers
        if phases is None
        else max((phase.workers for phase in phases), default=1)
    )
    if asked_workers is not None and asked_workers > 1 and not feature.parallelizable:
        print(
            f"[feature:{feature.name}] parallel_workers requested but feature is not parallelizable; running sequentially.",
            file=sys.stderr,
        )
    capable = process_capable(feature)
    if (
        feature.parallelizable
        and not capable
        and _asked_processes(parallel_workers, parallel_mode, phases)
    ):
        print(
            f"[feature:{feature.name}] parallel_mode process requested but feature cannot run in worker processes; running in threads.",
            file=sys.stderr,
        )

    # Measuring. One watch, one estimate and one sampling thread span the fit and
    # the apply, so a fit is measured and an attempt killed mid-fit leaves its memory
    # in the run-log. Every exit of this span stops the sampler and writes the
    # final report.
    watch = MemoryWatch()
    # What each computed entry's work scales with, filled from the tracks index once
    # before the first entry loads, so the read is in no entry's flight.
    covariates_by_key: dict[str, EntryCovariates] = {}

    def covariates_of(key: str) -> EntryCovariates:
        return covariates_by_key.get(key, NO_COVARIATES)

    # The columns of each tracks variant of the views that a computed entry has
    # an empty table in, read once for the attempt.
    variant_frames: dict[str, pd.DataFrame | None] = {}

    cost = _RunCost(phase=_new_phase_state(phase_plan[0][0], watch))
    # Held while a report is written and while a phase's pool is closed, so no report
    # follows a phase's final one.
    publishing = threading.RLock()

    def _resource_report(phase: _PhaseState) -> ResourceReport:
        settings = phase.settings
        limit = watch.limit
        fit_peak = watch.peak_rss_bytes if cost.fitting else cost.fit_peak_rss_bytes
        peak = max(watch.peak_rss_bytes, fit_peak)
        if settings.mode == "thread" or settings.workers == 1:
            # One process: its high-water mark counts once it rises past the fit.
            peak = max(peak, watch.high_water_mark_since(cost.high_water_after_fit))
        peak = cost.reported_peak(peak)
        per_row = phase.estimate.bytes_per_row
        peak_sample = phase.peak_sample
        return ResourceReport(
            workers=settings.workers,
            parallel_mode=settings.mode if settings.workers > 1 else "",
            peak_rss_bytes=peak,
            min_available_bytes=watch.min_available_bytes,
            total_memory_bytes=watch.total_bytes,
            feature=feature.name,
            feature_version=feature.version,
            process_capable=capable,
            cpu_seconds=watch.cpu_seconds(),
            wall_seconds=watch.wall_seconds(),
            memory_limit_bytes=0 if limit is None else limit.limit_bytes,
            memory_limit_source="" if limit is None else limit.source,
            limit_peak_bytes=watch.limit_peak_bytes,
            base_rss_bytes=cost.base_rss_bytes,
            fit_seconds=cost.fit_seconds,
            fit_peak_rss_bytes=fit_peak,
            peak_bytes_per_row=0 if per_row is None else per_row,
            fit_entries=cost.fit_entries,
            fit_input_rows=cost.fit_input_rows,
            worker_base_rss_bytes=phase.worker_bases.rss_bytes,
            worker_base_nonreclaimable_bytes=phase.worker_bases.nonreclaimable_bytes,
            apply_wall_seconds=phase.apply_wall_seconds(),
            admission_margin=settings.admission_margin,
            admission_waits=cost.admission_waits,
            nonreclaimable_bytes=watch.nonreclaimable_bytes,
            peak_nonreclaimable_bytes=watch.peak_nonreclaimable_bytes,
            base_nonreclaimable_bytes=cost.base_nonreclaimable_bytes,
            peak_grown_bytes=grown_over_bases(
                peak_sample,
                base_bytes=cost.base_nonreclaimable_bytes,
                worker_base_bytes=phase.worker_bases.nonreclaimable_bytes,
            ),
            peak_in_flight_entries=0 if peak_sample is None else peak_sample.entries,
            peak_in_flight_rows=0 if peak_sample is None else peak_sample.rows,
            peak_in_flight_pair_frames=(
                0 if peak_sample is None else peak_sample.pair_frames
            ),
            peak_in_flight_pair_frames_bound=(
                peak_sample is not None and peak_sample.pair_frames_bound
            ),
            params_digest=params_identity_digest(feature.params),
            params_default=params_equal_defaults(feature.params),
            emits=feature.emits,
            in_flight_levels=phase.in_flight.levels(),
        )

    def _publish_resources() -> None:
        with publishing:
            phase = cost.phase
            if phase.closed:
                return
            report = _resource_report(phase)
            cost.last_report = report
            ctx.resources(report)

    def _close_phase(
        phase: _PhaseState,
        pool: EntryPool[FeatureMeta, EntryReport | EntryFailure],
    ) -> None:
        """Close the phase's pool, which writes its final report, and report nothing after it.

        A report the sampling thread holds when the pool closes is written before
        the final one or not at all.
        """
        with publishing:
            pool.close()
            phase.closed = True

    def _pool_report(_measured: ResourceReport) -> None:
        """Replace the pool's own report with the run's, which adds the cost."""
        _publish_resources()

    def _report_resources(*, final: bool = False) -> None:
        """Record the workers, the memory and the cost measured so far on the run-log.

        Throttled to the sampler's interval unless *final*. The final report is
        written on every exit from the measured span, a failure included, because
        the reader of a failed step needs the memory it reached.
        """
        measured = watch.sample() is not None if final else watch.sample_if_due()
        if measured:
            _publish_resources()

    def _observe(sample: MemorySample | None) -> None:
        """Feed one measurement of the tree to the estimate, beside the rows in flight.

        In process mode the fixed part counts the worker processes alive in the
        sample, because the pool starts one only when no worker is idle.

        The figure is the run's measure. A sample of a non-reclaimable run that
        could not measure it is left out, so it is never read as 0 held.
        Non-reclaimable samples also raise the largest sample of each entry in
        flight and may replace the run's peak sample.
        """
        if sample is None:
            return
        figure = cost.figure_of(sample)
        if figure is None:
            return
        phase = cost.phase
        workers = sample.spawned_workers if phase.settings.mode == "process" else 0
        entries, rows, pair_frames, pair_frames_bound = phase.in_flight.totals(
            sampled_from=sample.started_at
        )
        phase.estimate.observe(figure, rows, workers)
        if cost.nonreclaimable:
            phase.in_flight.observe_memory(figure, sampled_from=sample.started_at)
            phase.consider_peak(
                figure,
                entries=entries,
                rows=rows,
                pair_frames=pair_frames,
                pair_frames_bound=pair_frames_bound,
                live_workers=workers,
            )

    def _on_sample(sample: MemorySample) -> None:
        _observe(sample)
        _report_resources()

    watch.begin()
    watch.start_sampling(_on_sample)
    try:
        # Fit phase (if not state_ready). Two executions of one identity share this
        # run root, so the fit holds it: a second execution arriving mid-fit is
        # refused, and the state is loaded again under the claim, so a save a peer
        # finished since the first load is used rather than fitted again. The claim
        # is released before apply, which runs concurrently across scopes. A fit
        # run again checks its inputs again under the claim: a record a peer wrote
        # meanwhile no longer drifts, and its state is loaded. A refit asked for
        # loads the fit when the record names this attempt. A retry under the
        # execution id of a request's step therefore fits once.
        if not state_ready:
            ctx.check_cancel()
            kind = f"feature:{feature.name}"
            fitted = False
            with held_run_root(
                ds, ctx.execution_id, run_root, kind, _FIT_IDLE_SECONDS, doing="fitting"
            ) as marker:
                if asked_refit:
                    fit_again = not fitted_by(run_root, ctx.execution_id)
                elif fit_again:
                    drift = _check_fit_inputs(
                        ds,
                        feature,
                        storage_feature_name,
                        run_id,
                        fit_states_now,
                        labels,
                        announce=False,
                    )
                    fit_again = drift is not None and drift.drifted
                if fit_again:
                    _load_nothing_from(
                        feature,
                        scratch.path(),
                        run_id,
                        artifact_paths,
                        dependency_lookups,
                    )
                    loaded = None
                else:
                    loaded = _load_run_state(
                        feature,
                        ds,
                        storage_feature_name,
                        run_id,
                        artifact_paths,
                        dependency_lookups,
                    )
                state_ready = loaded is not None
                if not state_ready:
                    fit_inputs = _fit_input_record(
                        ds,
                        feature,
                        resolved,
                        run_params_now,
                        None if tags is None else tags[0],
                        labels,
                    )
                    reference_inputs = _fit_reference_record(
                        references, reported_fit_entries(feature), resolved
                    )
                    # A fit pinned to its training set fitted again streams the
                    # entries its load reports, whatever the invocation asks for.
                    # Any other fit streams the invocation's manifest.
                    fit_manifest, fit_filters = manifest, filter_factory
                    fit_resolved = resolved
                    training = reported_fit_entries(feature) if fit_again else None
                    if training is not None:
                        fit_manifest, fit_resolved = input_manifest(
                            ds,
                            feature,
                            Scope(entries=list(training)),
                            tracks_run_id=tracks_run_id,
                            join=join,
                        )
                        fit_filters = _make_filter_factory(
                            ds,
                            fit_manifest,
                            pair_filter_spec,
                            frame_start,
                            frame_end,
                            time_window,
                        )
                    if references:
                        # A fit streams its manifest and records its entries,
                        # which for a pinned fit need not be the same ones.
                        needed = list(
                            dict.fromkeys(
                                [
                                    *(
                                        resolve_sequence_identity(
                                            key, fit_resolved.entry_map
                                        )
                                        for key in fit_manifest
                                    ),
                                    *(
                                        (item.group, item.sequence)
                                        for item in reference_inputs or ()
                                    ),
                                ]
                            )
                        )
                        owes = partial(
                            owes_no_row, reads_before, feature, fit_resolved, run_root
                        )
                        refuse_rows_behind_offline_links(ds, references, needed, owes)
                        refuse_missing_reference_files(references, needed, owes)
                    # Bound after the refusals, so a feature that resumes a fit is
                    # handed no digest for a fit that does not run.
                    bind_fit_root(
                        feature,
                        run_root,
                        inputs_digest=None
                        if fit_inputs is None
                        else fit_inputs_digest(
                            fit_inputs, fit_states_now, reference_inputs or ()
                        ),
                    )
                    fit_detail = f"{len(fit_manifest)} entries"
                    if fit_again and drift is not None:
                        fit_detail += (
                            ", fitted again since the inputs its fit read changed: "
                            f"{refit_summary(drift)}"
                        )
                    ctx.phase("fit", fit_detail)
                    # The stream the fit is offered. A fitter that fits from pinned
                    # artifacts ignores it, and these figures still describe it.
                    cost.fit_entries = len(fit_manifest)
                    cost.fit_input_rows = sum(
                        size.rows
                        for size in manifest_input_sizes(fit_manifest).values()
                    )
                    _observe(watch.sample())
                    cost.fitting = True
                    before_fit = list_run_root(run_root)
                    fit_started = time.monotonic()
                    try:
                        with collect_uncovered_rows(uncovered.covered) as noted:
                            feature.fit(
                                fit_input_stream(
                                    feature,
                                    fit_manifest,
                                    fit_filters,
                                    cross_join,
                                    widens_individuals,
                                    join,
                                    fit_resolved.series_layout,
                                )
                            )
                        uncovered.add(noted.counts)
                    finally:
                        _observe(watch.sample())
                        cost.end_fit(watch, time.monotonic() - fit_started)
                    if fit_again:
                        _refuse_writes_into(feature, scratch.path(), run_id)
                    _ = renew_run_root_claim(run_root, marker, kind, _FIT_IDLE_SECONDS)
                    before_save = list_run_root(run_root)
                    with collect_uncovered_rows(uncovered.covered) as noted:
                        feature.save_state(run_root)
                    uncovered.add(noted.counts)
                    after_save = list_run_root(run_root)
                    state_digest = saved_state_digest(run_root, before_save, after_save)
                    # A fit without a table it declares leaves nothing a later
                    # run could load: its saved files go, so the next run fits
                    # again and meets the same refusal until the table is written.
                    # A fit again runs into a root that holds the earlier fit's
                    # tables, so it must have written or rewritten each declared
                    # one, and a refusal removes the earlier ones too.
                    try:
                        check_run_tables(
                            feature,
                            run_root,
                            run_id,
                            written=saved_state_paths(before_fit, after_save)
                            if fit_again
                            else None,
                        )
                    except RunTablesMissing:
                        remove_saved_state(run_root, before_save, after_save)
                        remove_run_tables(feature, run_root)
                        raise
                    loaded = (run_root, state_digest)
                    # Written here rather than beside params.json because only this
                    # branch means a fit actually ran: params.json is written on every
                    # invocation, before load_state, so its `_scope` is the scope of
                    # whichever run came last. A params-level fitter -- scope-free, so
                    # every apply scope shares one run root -- fits from its pinned
                    # artifacts, not from this invocation's scope, so its record is
                    # derived from theirs. It also records the digest of the files
                    # save_state wrote, which a step reading this fit compares,
                    # the cells of the entries the fit read, the state of each
                    # fit it read and the attempt that fitted.
                    fit_scope = derive_fit_scope(
                        ds,
                        feature,
                        resolved,
                        artifact_paths,
                        states=fit_states_now,
                        inputs=fit_inputs,
                        execution_id=ctx.execution_id,
                    )
                    write_fit_scope(
                        run_root,
                        replace(
                            fit_scope,
                            state_digest=state_digest,
                            reference_inputs=reference_inputs,
                        ),
                    )
                    fitted = True
            if fitted:
                ctx.phase("apply")
        # The run root a process worker loads the feature's state from.
        worker_state_root = run_root if loaded is None else loaded[0]

        # What every process worker, and the worker-base probe, builds the feature
        # from: made once, at the first use, since nothing it holds changes between
        # phases and a run without process workers needs none.
        @cache
        def worker_build() -> FeatureBuild:
            return FeatureBuild.of(
                feature,
                state_root=worker_state_root,
                artifact_paths=artifact_paths,
                dependency_lookups=dependency_lookups,
                manifest_path=ds.manifest_path,
                tracklets=tracklets,
                tracks_cameras=cameras_behind,
            )

        # The cell each row records: the digest of each fit the run read, and
        # of the state it applies when its root holds a fit record.
        own_state = None if loaded is None else loaded[1]
        model_state_now = fit_state_cell(
            fit_states_now
            if own_state is None
            else {**fit_states_now, OWN_STATE_PART: own_state}
        )

        # The summary keys each entry's merge joins, read from the footers of its
        # input files. A step whose inputs cannot both hold a summary key joins
        # none, and reads no footer.
        input_files = {
            (entry.group, entry.sequence): entry.file_specs
            for entry in manifest.values()
        }
        summary_cells: dict[Entry, str] = {}

        def summary_join_now(entry: Entry) -> str:
            """The cell of *entry*, read once from its inputs' footers."""
            if not reads_summary_keys:
                return ""
            cell = summary_cells.get(entry)
            if cell is None:
                cell = entry_summary_join(
                    input_files.get(entry, []),
                    cross_join=cross_join,
                    expands_individuals=widens_individuals,
                    join=join,
                )
                summary_cells[entry] = cell
            return cell

        # The media scale each entry reads, for a run whose feature reads one, read
        # once for every entry of the run. Any other run records a blank cell.
        scale_cells: dict[Entry, str] = {}
        if reads_media_scale:
            scale_cells = entry_media_scale_cells(
                ds, scale_cameras(input_files, cameras_behind)
            )

        def media_scale_now(entry: Entry) -> str:
            """The cell of *entry*: the media scale it reads now, blank if none."""
            if not reads_media_scale:
                return ""
            cell = scale_cells.get(entry)
            if cell is None:
                cameras = scale_cameras([entry], cameras_behind)
                cell = entry_media_scale_cells(ds, cameras)[entry]
                scale_cells[entry] = cell
            return cell

        # The run's own memory before the first entry loads: the interpreter, the
        # imports and the feature's state.
        base = watch.sample()
        if base is not None:
            cost.base_rss_bytes = base.tree_rss_bytes
            base_figure = base.nonreclaimable_bytes
            cost.nonreclaimable = base_figure is not None
            cost.base_nonreclaimable_bytes = base_figure or 0
            cost.parent_base_bytes = cost.figure_of(base) or 0
            cost.phase.estimate.parent_base(cost.parent_base_bytes)

        # Apply phase — index rows are flushed periodically for interrupt recovery
        _pending_idx_rows: list[FeatureIndexRow] = []
        distribution = _feature_distribution(feature)
        # Entries served from a linked dataset's output, which no own file holds.
        served_linked: set[Entry] = set()
        _total_written = 0
        index_pacer = Pacer(
            interval=IDX_FLUSH_SECONDS, cost_factor=IDX_FLUSH_COST_FACTOR
        )

        def _flush_idx() -> None:
            nonlocal _total_written
            if _pending_idx_rows:
                rows = list(_pending_idx_rows)
                index_pacer.timed(lambda: idx.append(rows))
                _total_written += len(rows)
                _pending_idx_rows.clear()

        def _flush_noting(
            flush: Literal["first", "second"], raised: BaseException
        ) -> None:
            """Flush the rows, and attach a failure to *raised* as a note naming *flush*."""
            try:
                _flush_idx()
            except Exception as flush_error:
                raised.add_note(
                    f"The {flush} flush on the way out did not record the index rows "
                    f"of the outputs written: {type(flush_error).__name__}: "
                    f"{flush_error}"
                )

        def _apply_entries(entries: Manifest, state: _PhaseState) -> _PhaseOutcome:
            """Apply the feature to *entries* and record each one's index row.

            Entries with a valid output on disk are recorded without loading
            their input. The rest are computed through a pool built from the
            settings of *state*, and their measures go to *state*. Each
            computed entry's task loads its input, the neighboring entries'
            inputs under overlap included, unless the feature is the cross join
            and the run loads it, and writes its output, and the run records the
            row from the task's report. A load of no rows leaves
            the entry without a row. Each process worker builds the feature
            from ``worker_build()``. Rows are flushed periodically. When the
            apply stops early they are flushed, the entries in flight are
            waited for and their outputs recorded, and they are flushed again.
            The pool is closed on every exit after it is built, which writes
            the phase's final report.
            """
            settings = state.settings
            # The growth each process worker measured of the entry it applied, held
            # until the entry's row is recorded. A worker that could not read its figure
            # holds None, so its entry is not given the parent's sample, which counts
            # every worker.
            worker_growth: dict[str, int | None] = {}
            # The seconds a process worker spent building the feature before the
            # entry it applied, held until the entry's row is recorded. Only an
            # entry whose task built the feature has one.
            worker_builds: dict[str, float] = {}

            def _report_done(
                key: str,
                measure: EntryMeasure | None,
                *,
                rowed: bool,
                no_row: NoRowReason | None = None,
            ) -> None:
                """Report *key* done and refresh the liveness heartbeat.

                *rowed* is whether the run owes an index row for the entry, and
                *no_row* why it owes none.
                """
                done = _total_written + len(_pending_idx_rows)
                ctx.entry_ended(
                    done, ctx.total, key, measure, rowed=rowed, no_row=no_row
                )
                ctx.heartbeat(done)

            def _end_without_rows(key: str) -> None:
                """End the entry *key*, whose load gave no rows.

                It owes no row, which a batch's commit accepts. An entry that
                already ended as an error ends once.
                """
                without_rows.add(key)
                if ctx.rows_batch and key not in ctx.failed_keys:
                    _report_done(key, None, rowed=False, no_row="no_input")

            def _record_served(entry: Entry) -> None:
                """Count *entry* done, served by a linked output that writes no row."""
                nonlocal _total_written
                _total_written += 1
                _report_done(make_entry_key(*entry), None, rowed=False, no_row="linked")

            def _record_row(row: FeatureIndexRow) -> None:
                _pending_idx_rows.append(row)
                # Per-entry choke point of the own rows (fires on cache-hit, inline, and
                # parallel-drain paths). A computed entry leaves the in-flight record
                # here with its cost. A cache hit was never in it and carries no cost.
                key = make_entry_key(row.group, row.sequence)
                span = state.in_flight.leave(key, written=True)
                measure: EntryMeasure | None = None
                if span is not None:
                    written = time.monotonic()
                    state.apply_span.end(written)
                    if span.rows > 0:
                        cost.entries_with_rows_written += 1
                    grown = (
                        worker_growth.pop(key)
                        if key in worker_growth
                        else span.grown_bytes(base_bytes=cost.base_nonreclaimable_bytes)
                    )
                    covariates = covariates_of(key)
                    measure = EntryMeasure(
                        wall_seconds=written - span.load_started,
                        apply_seconds=span.apply_seconds,
                        input_rows=span.rows,
                        in_flight=span.most_in_flight,
                        cpu_seconds=max(0.0, watch.cpu_seconds() - span.cpu_at_load),
                        mode=settings.entry_mode,
                        peak_grown_bytes=grown,
                        ids_per_frame=covariates.ids_per_frame,
                        pair_frames=covariates.pair_frames,
                        pair_frames_bound=True
                        if covariates.pair_frames_bound
                        else None,
                        frames=covariates.frames,
                        keypoints=covariates.keypoints,
                        fps=covariates.fps,
                        build_seconds=worker_builds.pop(key, None),
                    )
                _report_done(key, measure, rowed=True)
                if index_pacer.due():
                    _flush_idx()

            # --- Cache-hit pre-pass --------------------------------------------------
            # When state is cached and we are not overwriting, resolve which entries
            # already have valid outputs WITHOUT loading their input parquet (the apply
            # loop would otherwise deserialize each input only to discard it). Validated
            # hits are recorded immediately; their keys are excluded from the compute
            # manifest so iter_manifest never loads them.
            # NOTE: ``check_output`` here is the run_feature *parameter* (a bool); the
            # feature's optional validator is the *attribute* feature.check_output,
            # which :func:`passes_output_check` runs whatever the parameter says.
            # What each entry recorded consuming, before this run touches the index. A
            # skipped entry carries its own value forward; re-deriving it here would
            # assert that an output not recomputed was built from whatever is true now,
            # and `drifted_entries` compares exactly this cell -- so the evidence of a
            # source having moved would erase itself on the first ordinary re-run.
            prior_compositions: dict[tuple[str, str], str] = (
                {
                    entry: digest
                    for entry, (_roots, digest) in recorded_consumption(
                        ds, storage_feature_name, run_id
                    ).items()
                }
                if feature.consumed_roots
                else {}
            )
            # The same question for tracks, which no feature declares as a root: the tracks
            # row records what its table was converted from, so the comparison is two index
            # reads rather than a new digest. A run with a feature input or over views
            # has one cell for each input, joined in input order by the manifest.
            prior_tracks = recorded_tracks_reads(ds, storage_feature_name, run_id)
            tracks_now_by_entry = (
                resolved.input_tracks_compositions
                if resolved.input_tracks_compositions is not None
                else tracks_compositions(ds, resolved.tracks_variants)
            )
            # An overlapped entry also read its neighbors, and their keys and tracks
            # compositions are compared the same way. The run id leaves them out.
            # Declaring a group, adding a sequence to it or converting a neighbor again
            # recomputes the entries whose neighbors changed.
            neighbors_now_by_entry = (
                neighbor_compositions(manifest, tracks_now_by_entry)
                if overlap_frames > 0
                else {}
            )
            # What each feature input's upstream recorded of its declared roots, its own
            # and those it inherited, so an entry recomputes after its upstream entry
            # recomputes for a moved root. An upstream declaring no root records nothing,
            # which is absence and not blindness, so this channel never warns.
            inputs_now_by_entry: Mapping[Entry, str] = (
                resolved.input_root_compositions
                if resolved.input_root_compositions is not None
                else {}
            )
            # A run reading tracks only through feature inputs is blind where an
            # upstream run read a named variant whose tables record no composition.
            upstreams_over_variants = _upstreams_over_variants(
                ds, resolved.feature_inputs
            )

            skip_keys: set[str] = set()
            # Entries whose provenance neither side can establish. Collected rather than
            # reported per entry: on a dataset with no projection this is every entry,
            # and one line naming the repair is worth more than two hundred naming the
            # symptom.
            #
            # One set per channel, because the two are blind independently and their
            # repairs differ. A channel the run does not read is not blind, it is absent,
            # and counting it as blind is how one set reported the wrong thing twice over:
            # `disposition` is unconditionally `undetectable` for a feature declaring no
            # source root -- forty-four of forty-seven, and the declaration `consumed_roots`
            # documents as correct -- so every such run announced an unverifiable source
            # while the tracks channel it actually reads was recorded and compared; and a
            # genuinely unrecorded tracks channel under a declared root that *was* recorded
            # was served in silence.
            roots_blind: set[tuple[str, str]] = set()
            # The tracks channel is judged per input: the entries whose part of the
            # direct `tracks` input, or of a view over a variant, is blank, and per
            # feature input or view over a run the entries whose part of it is.
            tracks_blind: set[tuple[str, str]] = set()
            upstream_blind: dict[tuple[str, str], set[tuple[str, str]]] = {}
            # Entries served while a fit they read records no digest.
            model_blind: set[tuple[str, str]] = set()
            blank_fits = [
                reference
                for reference in fit_references(feature.params)
                if not fit_states_now[reference.field]
            ]
            # Only a source root can be blind. An entry without an arena layout or a
            # clock is a known state, and one that gains either recomputes once.
            blind_capable = sorted(
                {
                    root
                    for root in feature.consumed_roots
                    if root in get_args(SourceRoot)
                }
            )
            # An arena-blind feature is refused on an entry spanning arenas, so the
            # index rows, which hold each layout's arena count, are read once when the
            # feature is one. Declaring a layout changes no tracks composition, and only
            # an entry's input shows whether it spans the arenas of its layout, so an
            # entry whose layout names several is never served from the cache.
            relates: object = getattr(feature, "relates", "none")
            blind_arena_rows = (
                indexed_arena_rows(ds) if relates == "arena-blind" else None
            )

            drift_reads = DriftReads(ds)

            def _neighbors_refusal(
                recorded: str, entry: Entry, overlap_now: str
            ) -> str | None:
                """Why the neighbors cell of a cached entry refuses it, if so.

                A run that reads its series across a recording compares the
                members its cell names with the recording now, read once for
                the run. Any other run compares its overlap cell.
                """
                if resolved.series_layout is None:
                    return series_cell.recompute_reason(
                        recorded, entry, series=None, overlap=overlap_now
                    )
                if run_params_now is None:
                    return "the members it read cannot be compared"
                return series_cell.recompute_reason(
                    recorded,
                    entry,
                    series=drift_reads.series_now(run_params_now),
                    overlap="",
                )

            def _servable(meta: FeatureMeta, root: Path) -> _CachedOutput | None:
                """The cells a cached output under *root* carries, if it may be served.

                ``None`` when the output fails the feature's validator or, with
                ``check_output``, the full parquet read, its footer cannot be
                read, or a channel's disposition is to recompute. A served
                entry's blind channels are noted.
                """
                group, sequence = meta.group, meta.sequence
                if check_output and not default_check_output(meta, root):
                    return None  # corrupt/incomplete -> fall through to recompute
                if not passes_output_check(feature, meta, root):
                    return None
                # Reading the footer can fail on a truncated/half-written parquet
                # (e.g. an OOM-killed prior run). Recompute rather than crash.
                try:
                    n_rows = output_n_rows(meta.out_path)
                except Exception as exc:
                    print(
                        f"[feature:{feature.name}] unreadable cached output for "
                        f"({group},{sequence}): {exc}; recomputing.",
                        file=sys.stderr,
                    )
                    return None
                entry = (group, sequence)
                recorded = prior_compositions.get(entry)
                was_made_from = recorded if recorded is not None else ""
                now_made_of = entry_composition(feature, resolved, entry)
                recorded_reads = prior_tracks.get(entry, RecordedTracksReads())
                tracks_was = recorded_reads.composition
                tracks_now = tracks_now_by_entry.get(entry, "")
                neighbors_was = recorded_reads.neighbors
                neighbors_now = neighbors_now_by_entry.get(entry, "")
                inputs_was = recorded_reads.inputs
                inputs_now = inputs_now_by_entry.get(entry, "")
                model_state_was = recorded_reads.model_state
                model_disposition = cached_entry_disposition(
                    model_state_was, model_state_now
                )
                summary_was = recorded_reads.summary_join
                summary_disposition = cached_entry_disposition(
                    summary_was, summary_join_now(entry)
                )
                scale_was = recorded_reads.media_scale
                scale_now = media_scale_now(entry)
                param_runs_was = recorded_reads.param_runs
                disposition = cached_entry_disposition(was_made_from, now_made_of)
                tracks_disposition = cached_entry_disposition(tracks_was, tracks_now)
                refusal: str | None = None
                if disposition == "recompute":
                    refusal = _disposition_reason(was_made_from, now_made_of)
                elif tracks_disposition == "recompute":
                    refusal = _disposition_reason(tracks_was, tracks_now)
                elif cached_entry_disposition(inputs_was, inputs_now) == "recompute":
                    refusal = _disposition_reason(
                        inputs_was, inputs_now, moved="its upstream's source moved"
                    )
                elif (
                    neighbors_refusal := _neighbors_refusal(
                        neighbors_was, entry, neighbors_now
                    )
                ) is not None:
                    refusal = neighbors_refusal
                elif model_disposition == "recompute":
                    refusal = _model_state_reason(model_state_was, model_state_now)
                elif param_runs_moved(
                    param_runs_was, param_runs_cell(references, entry)
                ):
                    refusal = _param_runs_reason(param_runs_was)
                elif summary_disposition == "recompute":
                    refusal = _SUMMARY_JOIN_REASON
                elif cached_entry_disposition(scale_was, scale_now) == "recompute":
                    refusal = _media_scale_reason(scale_was, scale_now)
                if refusal is None and blind_arena_rows is not None:
                    arena_count = entry_arena_count(
                        ds, group, sequence, blind_arena_rows
                    )
                    if arena_count >= 2:
                        refusal = (
                            f"its recording has a layout of {arena_count} arenas, "
                            "and only its input shows whether it spans them"
                        )
                if refusal is not None:
                    # Serving this would be the wrong answer this milestone exists to
                    # prevent, and recording it would restamp the only cell that says
                    # so. Costly, loud, and never destructive.
                    print(
                        f"[feature:{feature.name}] cannot serve cached output for "
                        f"({group},{sequence}): {refusal}; recomputing.",
                        file=sys.stderr,
                    )
                    return None
                if blind_capable and disposition == "undetectable":
                    roots_blind.add(entry)
                if resolved.input_tracks_parts:
                    for source in blank_tracks_parts(
                        resolved.input_tracks_parts, entry
                    ):
                        if source is None:
                            if resolved.tracks_variants:
                                tracks_blind.add(entry)
                        elif source in upstreams_over_variants:
                            upstream_blind.setdefault(source, set()).add(entry)
                elif tracks_disposition == "undetectable" and resolved.tracks_variants:
                    tracks_blind.add(entry)
                if blank_fits:
                    model_blind.add(entry)
                return _CachedOutput(
                    n_rows=n_rows,
                    composition=was_made_from,
                    tracks_composition=tracks_was,
                    input_composition=inputs_was,
                    neighbors=neighbors_was,
                    model_state=model_state_was,
                    summary_join=summary_was,
                    media_scale=scale_was,
                    param_runs=param_runs_was,
                )

            if state_ready and not overwrite:
                # Entries the own run root holds no output of, which a linked
                # dataset's row of the same run may serve.
                missing: dict[str, Entry] = {}
                for entry_key in entries:
                    group, sequence = resolve_sequence_identity(entry_key, entry_map)
                    meta = build_feature_meta(group, sequence, run_root)
                    if not meta.out_path.exists():
                        missing[entry_key] = (group, sequence)
                        continue
                    cached = _servable(meta, run_root)
                    if cached is None:
                        continue
                    _record_row(
                        FeatureIndexRow(
                            run_id=run_id,
                            feature=storage_feature_name,
                            version=feature.version,
                            group=meta.group,
                            sequence=meta.sequence,
                            abs_path=stored_output(meta.out_path),
                            consumed_roots=encode_consumed_roots(
                                feature.consumed_roots
                            ),
                            # Carried, never re-derived. An entry with no prior row is an
                            # output nothing describes, so its provenance is unknown and
                            # says so, rather than claiming the present.
                            consumed_composition=cached.composition,
                            consumed_tracks_composition=cached.tracks_composition,
                            consumed_input_composition=cached.input_composition,
                            consumed_neighbors=cached.neighbors,
                            consumed_model_state=cached.model_state,
                            consumed_summary_join=cached.summary_join,
                            consumed_media_scale=cached.media_scale,
                            consumed_param_runs=cached.param_runs,
                            n_rows=cached.n_rows,
                            params_hash=params_hash,
                            identity_scheme=FEATURE_IDENTITY_SCHEME,
                            # Carried with the rest of the row when the prior row
                            # recorded one, so a file replaced since stays detectable.
                            # An output no row describes, or one whose row records no
                            # digest, is measured as it stands.
                            feature_distribution=prior_tracks.get(
                                (meta.group, meta.sequence), RecordedTracksReads()
                            ).distribution,
                            output_digest=(
                                prior_tracks.get(
                                    (meta.group, meta.sequence), RecordedTracksReads()
                                ).output_digest
                                or output_digest_or_blank(meta.out_path)
                            ),
                        )
                    )
                    skip_keys.add(entry_key)
                if missing:
                    # A linked output is served where it is and writes no own row.
                    linked = _serve_linked_entries(
                        ds,
                        storage_feature_name,
                        run_id,
                        missing,
                        lambda meta, root: _servable(meta, root) is not None,
                    )
                    skip_keys |= linked
                    for key, entry in missing.items():
                        if key in linked:
                            served_linked.add(entry)
                            _record_served(entry)

            # No guard beyond emptiness: each set is populated only where its channel
            # exists, so a non-empty one is already the whole condition.
            if roots_blind:
                print(
                    _blind_roots_warning(feature.name, blind_capable, len(roots_blind)),
                    file=sys.stderr,
                )
            # A run with feature inputs names the upstream runs, whose tracks tables are
            # the ones to repair; a variant it reads directly is named beside them.
            if tracks_blind and resolved.tracks_variants:
                print(
                    _blind_tracks_warning(
                        feature.name, resolved.tracks_variants, len(tracks_blind)
                    ),
                    file=sys.stderr,
                )
            if upstream_blind:
                print(
                    _blind_upstream_tracks_warning(
                        feature.name,
                        [
                            source
                            for source in upstreams_over_variants
                            if source in upstream_blind
                        ],
                        len(set().union(*upstream_blind.values())),
                    ),
                    file=sys.stderr,
                )
            if model_blind:
                print(
                    _model_state_blind_warning(
                        feature.name, blank_fits, len(model_blind)
                    ),
                    file=sys.stderr,
                )

            compute_manifest = (
                {k: v for k, v in entries.items() if k not in skip_keys}
                if skip_keys
                else entries
            )
            # An entry whose referred file is gone fails before any of its input is
            # read. It still counts as attempted.
            attempted = len(compute_manifest)
            refused: dict[str, FileNotFoundError] = {}
            for key in compute_manifest:
                entry = resolve_sequence_identity(key, entry_map)
                error = missing_reference_file(references, entry)
                if error is not None and not _settled(entry):
                    refused[key] = error
            if refused:
                compute_manifest = {
                    k: v for k, v in compute_manifest.items() if k not in refused
                }
            # Each entry's input rows, read from its footers once.
            input_rows: dict[str, int] = {}

            def _rows_of(entry_key: str) -> int:
                if entry_key not in input_rows:
                    input_rows[entry_key] = entry_input_size(
                        compute_manifest[entry_key]
                    ).rows
                return input_rows[entry_key]

            if settings.admission_margin > 0.0:
                # Largest first: the entry that runs alone and teaches the estimate is
                # the largest, and the entries paired last are the smallest. Only the
                # apply order changes: each entry writes its own file, and the fit
                # reads ``manifest``.
                key_of = {
                    resolve_sequence_identity(key, resolved.entry_map): key
                    for key in compute_manifest
                }
                ordered = by_rows(
                    {entry: _rows_of(key) for entry, key in key_of.items()}
                )
                compute_manifest = {
                    key_of[entry]: compute_manifest[key_of[entry]] for entry in ordered
                }

            # Only the entries to compute are read: a cached entry has no flight.
            # A views run reads none, since an entry has one tracks row per camera.
            if compute_manifest and views is None:
                read_covariates = tracks_covariates(
                    ds,
                    [resolve_sequence_identity(k, entry_map) for k in compute_manifest],
                    tracks_run_id=tracks_run_id,
                    variants=step_tracks_variants(ds, resolved),
                )
                covariates_by_key.update(
                    {
                        make_entry_key(group, sequence): covariates
                        for (group, sequence), covariates in read_covariates.items()
                    }
                )

            # A full cache hit: state needed no fit, and every manifest entry was
            # already valid on disk or owes the run nothing. Surfaced on Result (does
            # not alter the run's flow).
            cache_hit = (
                state_ready
                and not overwrite
                and len(skip_keys) > 0
                and all(
                    _settled(resolve_sequence_identity(key, entry_map))
                    for key in entries
                    if key not in skip_keys
                )
            )
            apply_overlap: int | None = overlap_frames if overlap_frames > 0 else None

            def _entry_failed(group: str, sequence: str, exc: Exception) -> None:
                """Record that one entity's ``apply`` raised, unless the run was cancelled.

                Shared by the inline and parallel-drain paths deliberately. They used to
                hold two copies of a bare ``print``, which is how one of them could be
                repaired and the other left reporting success.

                ``ctx.entry_failed_unless_cancelled`` decides between a lost entity and
                a cancel. A cancel can kill a tool that an entry's ``apply`` drives, and
                ``apply`` then raises the tool's error. While the attempt's cancel token
                is set, that call raises :class:`~mosaic.core.pipeline.job.Cancelled`
                instead of recording a failure. The line on standard error is printed
                only after that call records the entity as lost, for a human who runs
                the CLI directly. A queued run keeps the run-log record alone, because
                the queue discards the child's standard error.

                The entry leaves the in-flight record first, whatever follows.
                """
                _ = state.in_flight.leave(make_entry_key(group, sequence))
                ctx.entry_failed_unless_cancelled(make_entry_key(group, sequence), exc)
                # A missing view is no member of EMPTY_INPUT_REFUSALS, which a
                # series reads for its members.
                if isinstance(exc, (*EMPTY_INPUT_REFUSALS, ViewMissing)):
                    without_rows.add(make_entry_key(group, sequence))
                print(
                    f"[feature:{feature.name}] apply failed for ({group},{sequence}): {exc}",
                    file=sys.stderr,
                )
                # A tool this machine lacks fails every entry the same way, so it is the
                # run's refusal and not one entity's loss.
                if isinstance(exc, ToolUnavailable):
                    raise exc

            # One switch for every process-mode branch below: the dispatch, the
            # pool's ``on_computed`` and the recording of a result.
            in_processes = settings.entry_mode == "process"
            # What a task of this phase is handed to open the dataset with, for its
            # neighbor lookup.
            pair_filter_dataset = dataset_ref(ds, settings.entry_mode)
            # The garbage collection of the run's own process, which computes the
            # entries in serial and thread mode. A process worker keeps its own.
            collector = PacedCollector()
            # The moment each process-mode entry's outcome was set, from which its
            # apply's end is read back.
            outcome_set: dict[str, float] = {}

            # The cells of each member that a series walk named, read from the indexes
            # once per member and run.
            member_cells: dict[str, EntryCells] = {}

            def _member_cells(
                reach: series_cell.SeriesReach,
            ) -> Mapping[str, EntryCells]:
                """The cells each member of *reach* records, built once per member."""
                named = {
                    key
                    for side in (reach.prev, reach.next)
                    for key in (
                        *side.members,
                        *(() if side.end.member is None else (side.end.member,)),
                    )
                }
                wanted = [
                    parse_entry_key(key) for key in sorted(named - set(member_cells))
                ]
                if wanted and run_params_now is not None:
                    built, _ = current_entry_cells(drift_reads, run_params_now, wanted)
                    member_cells.update(
                        {
                            make_entry_key(*entry): cells
                            for entry, cells in built.items()
                        }
                    )
                return member_cells

            def _record_result(
                meta: FeatureMeta, outcome: EntryReport | EntryFailure
            ) -> None:
                if isinstance(outcome, EntryFailure):
                    outcome.reraise()
                key = make_entry_key(meta.group, meta.sequence)
                # The rows the entry's merge left out are recorded whether or not
                # the entry wrote an output.
                for record in outcome.unmatched:
                    ctx.rows_unmatched(key, record)
                if outcome.without_state:
                    print(
                        f"[feature:{feature.name}] {key}: {outcome.without_state} "
                        "rows have no state",
                        file=sys.stderr,
                    )
                if not outcome.written:
                    # A load of no rows: the entry leaves the in-flight record
                    # without a row, and its merge's drops are the only thing
                    # recorded.
                    _ = state.in_flight.leave(key)
                    _ = outcome_set.pop(key, None)
                    _end_without_rows(key)
                    return
                if in_processes:
                    # The worker reports the seconds from the end of its apply to
                    # its return, the write included, so the apply ended that long
                    # before the outcome was set.
                    set_at = outcome_set.pop(key, None)
                    state.in_flight.applied(
                        key,
                        (time.monotonic() if set_at is None else set_at)
                        - outcome.seconds_after_apply,
                    )
                    worker = outcome.worker
                    # An entry whose worker gave no figure holds None, so it is not
                    # given the parent's sample, which counts every worker.
                    worker_growth[key] = (
                        worker.grown_bytes
                        if worker is not None and cost.nonreclaimable
                        else None
                    )
                    if outcome.build_seconds > 0:
                        worker_builds[key] = outcome.build_seconds
                    if worker is not None:
                        worker_base = state.worker_bases.learn(
                            worker, nonreclaimable=cost.nonreclaimable
                        )
                        if worker_base is not None:
                            state.estimate.worker_base(worker_base)
                        # The worker's peak sees what no sample between two of its
                        # entries did.
                        state.estimate.observe_worker(
                            worker,
                            state.in_flight.rows_of(key),
                            nonreclaimable=cost.nonreclaimable,
                        )
                    # A process worker's entry ends here as far as the run sees it.
                    _observe(watch.sample())
                for notice in outcome.notices:
                    ctx.time_irregular(key, notice)
                if outcome.pair_counts:
                    ctx.views_unpaired(key, outcome.pair_counts)
                uncovered.add(outcome.uncovered)
                _record_row(
                    FeatureIndexRow(
                        run_id=run_id,
                        feature=storage_feature_name,
                        version=feature.version,
                        group=meta.group,
                        sequence=meta.sequence,
                        abs_path=stored_output(meta.out_path),
                        consumed_roots=encode_consumed_roots(feature.consumed_roots),
                        consumed_composition=entry_composition(
                            feature, resolved, (meta.group, meta.sequence)
                        ),
                        consumed_tracks_composition=tracks_now_by_entry.get(
                            (meta.group, meta.sequence), ""
                        ),
                        consumed_input_composition=inputs_now_by_entry.get(
                            (meta.group, meta.sequence), ""
                        ),
                        consumed_neighbors=(
                            neighbors_now_by_entry.get((meta.group, meta.sequence), "")
                            if outcome.reach is None
                            else series_cell.encode(
                                outcome.reach, _member_cells(outcome.reach)
                            )
                        ),
                        consumed_model_state=model_state_now,
                        consumed_summary_join=summary_join_now(
                            (meta.group, meta.sequence)
                        ),
                        consumed_media_scale=media_scale_now(
                            (meta.group, meta.sequence)
                        ),
                        consumed_param_runs=param_runs_cell(
                            references, (meta.group, meta.sequence)
                        ),
                        n_rows=outcome.rows,
                        params_hash=params_hash,
                        identity_scheme=FEATURE_IDENTITY_SCHEME,
                        output_digest=outcome.output_digest,
                        feature_distribution=distribution,
                    )
                )
                if not in_processes:
                    _ = collector.finished(outcome.input_bytes + outcome.output_bytes)

            def _record_failure(meta: FeatureMeta, exc: Exception) -> None:
                _entry_failed(meta.group, meta.sequence, exc)

            def _dispatched(meta: FeatureMeta) -> None:
                state.in_flight.dispatched(
                    make_entry_key(meta.group, meta.sequence), time.monotonic()
                )

            def _outcome_was_set(meta: FeatureMeta) -> None:
                # The pool calls this from the future's done callback and again
                # where it hands the outcome back, and the first moment is kept. A
                # done callback that runs late can insert the key again after
                # ``_record_result`` popped it, which is harmless: each key is
                # dispatched once per phase, and the dict belongs to the phase.
                _ = outcome_set.setdefault(
                    make_entry_key(meta.group, meta.sequence), time.monotonic()
                )

            # An entry whose task loads it is checked for a cancel, waits for a free
            # worker, is held back by the admission gate and then the memory floor,
            # enters the in-flight record and is dispatched, so the parent holds no
            # table while it waits and at most ``workers`` entries are in flight. An
            # entry the run loads itself is held back by the gate and the floor and
            # enters the record before its load (``_before_load``), and waits for a
            # free worker after it. Either way no input is loaded while memory is
            # under the floor, and the floor does not end a run on the memory a
            # loaded table takes. Each call writes its entry's output and returns a
            # report, from which ``_record_result`` records the row.
            # Each process worker receives the build once, as its initializer's
            # argument, and builds the feature at its first task.
            active: EntryPool[FeatureMeta, EntryReport | EntryFailure] = EntryPool(
                workers=settings.workers,
                mode=settings.mode,
                on_result=_record_result,
                on_error=_record_failure,
                min_free_memory_fraction=settings.min_free_memory_fraction,
                on_resources=_pool_report,
                watch=watch,
                floor_at_submit=False,
                on_dispatch=_dispatched,
                on_computed=_outcome_was_set if in_processes else None,
                cancel_check=ctx.check_cancel,
                hand_back_on_break=True,
                initializer=start_feature_worker if in_processes else None,
                initargs=(worker_build(),) if in_processes else (),
            )

            # The key that the last load started and that has not reached _process_entry.
            # An entry iter_manifest skips without a table never does, so the next load,
            # or the end of the loop, lowers it.
            unhanded: list[str] = []

            def _lower_unhanded() -> None:
                while unhanded:
                    key = unhanded.pop()
                    _ = state.in_flight.leave(key)
                    _end_without_rows(key)

            def _hold_back() -> None:
                """Wait for one entry in flight, counted as a wait of the gate."""
                active.drain_one()
                cost.admission_waits += 1

            def _workers_after(sample: MemorySample) -> int:
                """The process workers alive once one more entry is dispatched, 0 in threads.

                The pool keeps a worker it started, and starts one when none is idle.
                """
                if settings.mode != "process":
                    return 0
                return min(
                    settings.workers, max(sample.spawned_workers, active.in_flight + 1)
                )

            def _admit(key: str, rows: int) -> None:
                """Hold the entry *key* back until its predicted memory fits beside the rest.

                Until an entry with input rows has been written and the estimate has
                formed, the entry starts alone, so the first entry ends before another
                starts and a sample taken partway through it admits nothing. Then the
                entry starts beside the entries in flight while the prediction fits the
                budget, and alone otherwise. Alone, an entry whose prediction without
                the margin exceeds the limit less the floor raises, whatever is
                available now, which the floor answers next.

                A sample that measured nothing, or a non-reclaimable run's sample
                without the figure, holds the entry back like a wait for an entry in
                flight, so the budget never takes an unmeasured figure as 0 held.
                """
                if (
                    state.estimate.bytes_per_row is None
                    or cost.entries_with_rows_written == 0
                ):
                    while active.in_flight:
                        _hold_back()
                else:
                    while active.in_flight:
                        sample = watch.sample()
                        held = None if sample is None else cost.figure_of(sample)
                        if sample is None or held is None:
                            _hold_back()
                            continue
                        budget = admission_budget(
                            available_bytes=sample.limit.available_bytes,
                            held_bytes=held,
                            limit_bytes=sample.limit.limit_bytes,
                            floor=settings.min_free_memory_fraction,
                        )
                        predicted = state.estimate.predicted_peak(
                            state.in_flight.rows(),
                            rows,
                            _workers_after(sample),
                            settings.admission_margin,
                        )
                        if predicted <= budget:
                            return
                        _hold_back()
                if state.estimate.bytes_per_row is None:
                    return
                sample = watch.sample()
                if sample is None:
                    return
                alone = state.estimate.predicted_peak(
                    0, rows, _workers_after(sample), 1.0
                )
                usable = sample.limit.limit_bytes * (
                    1.0 - settings.min_free_memory_fraction
                )
                if alone > usable:
                    _report_resources(final=True)
                    raise EntryOverMemoryLimit(
                        key,
                        predicted_bytes=alone,
                        limit_bytes=sample.limit.limit_bytes,
                        source=sample.limit.source,
                        parallel_mode=settings.mode,
                    )

            def _hold_for_memory(key: str, rows: int) -> None:
                """Hold the entry *key* of *rows* input rows back while memory asks.

                With several workers the gate runs when a margin is set, and then the
                floor.
                """
                if active.workers > 1:
                    if settings.admission_margin > 0.0:
                        _admit(key, rows)
                    active.wait_for_memory()

            def _enter(key: str, rows: int) -> None:
                """Count the entry *key* of *rows* input rows in flight from now."""
                started = time.monotonic()
                state.apply_span.begin(started)
                covariates = covariates_of(key)
                state.in_flight.enter(
                    key,
                    rows,
                    pair_frames=covariates.pair_frames,
                    pair_frames_bound=covariates.pair_frames_bound,
                    started=started,
                    cpu=watch.cpu_seconds(),
                )

            def _admit_and_enter(entry_key: str) -> tuple[str, str, str]:
                """Hold the entry *entry_key* back while memory asks, then enter it.

                Returns:
                    The entry's group, sequence and key.
                """
                group, sequence = resolve_sequence_identity(entry_key, entry_map)
                key = make_entry_key(group, sequence)
                rows = _rows_of(entry_key)
                _hold_for_memory(key, rows)
                # The hold waits for in-flight entries, and a cancel may arrive
                # during it.
                ctx.check_cancel()
                _enter(key, rows)
                return group, sequence, key

            def _before_load(entry_key: str) -> None:
                """Admit a cross-join entry the run loads, then count it in flight from its load.

                The gate and the floor run before the table is loaded, so a table is
                never loaded while memory is under the floor. The wait for a free
                worker comes after the load, so loading the next table overlaps the
                entries computing.
                """
                _lower_unhanded()
                _, _, key = _admit_and_enter(entry_key)
                unhanded.append(key)

            def _after_apply(key: str) -> Callable[[], None]:
                """What an entry computed in this process does once its apply returns.

                It stamps the end of the entry's apply and measures the tree while
                the output is alive, before the task writes it.
                """

                def after_apply() -> None:
                    state.in_flight.applied(key, time.monotonic())
                    _observe(watch.sample())

                return after_apply

            def _rows_missing(entry_key: str, exc: EntryRowsMissing) -> None:
                """Record an entry whose input lacks the rows its merge needs as an entry error.

                Only an entry that the run loads itself, the cross join's, reaches
                here. The task raises it for every other entry, a widening,
                pair-filtered or overlapped one included, and the pool records it.
                """
                group, sequence = resolve_sequence_identity(entry_key, entry_map)
                _entry_failed(group, sequence, exc)

            def _source_failed(entry_key: str, exc: SourceReadFailed) -> None:
                """Record an entry whose table cannot be converted as an entry error.

                Only an entry that the run loads itself, the cross join's, reaches
                here, as for :func:`_rows_missing`.
                """
                group, sequence = resolve_sequence_identity(entry_key, entry_map)
                _entry_failed(group, sequence, exc)

            def _rows_unmatched(
                entry_key: str, records: tuple[UnmatchedRows, ...]
            ) -> None:
                """Record the rows that the merge of a cross-join entry left out.

                Only an entry that the run loads itself reaches here. A task reports
                the rows of every other entry in its :class:`EntryReport`.
                """
                for record in records:
                    ctx.rows_unmatched(entry_key, record)

            def _arena_count(group: str, sequence: str) -> int | None:
                """The arenas of the entry's recording, for an arena-blind feature."""
                if blind_arena_rows is None:
                    return None
                return entry_arena_count(ds, group, sequence, blind_arena_rows)

            def _submit(task: EntryTask) -> None:
                """Dispatch *task* to the pool, in a worker process or in this one.

                The task checks the entry's merged frame against the feature's
                declared columns, and refuses an arena-blind input that spans
                arenas. Each fails the entry with one message, before apply reads
                anything. Cache hits are resolved up-front in the pre-pass, so every
                task needs (re)computation.
                """
                if in_processes:
                    active.submit(task.meta, process_entry_worker, task)
                else:
                    active.submit(
                        task.meta, run_entry, feature, task, _after_apply(task.key)
                    )

            def _submit_entry(
                group: str, sequence: str, source: pd.DataFrame | EntryLoad
            ) -> None:
                """Dispatch the entry of *group* and *sequence* with its *source*."""
                _submit(
                    EntryTask(
                        meta=build_feature_meta(group, sequence, run_root),
                        source=source,
                        arena_count=_arena_count(group, sequence),
                        covered=entry_covered.get(make_entry_key(group, sequence), {}),
                    )
                )

            def _process_entry(entry_key: str, df: pd.DataFrame) -> None:
                """Dispatch the cross-join entry *entry_key*, whose table the run loaded."""
                unhanded.clear()
                # Cooperative cancel checkpoint. Completed entries are already
                # durable.
                ctx.check_cancel()
                group, sequence = resolve_sequence_identity(entry_key, entry_map)
                _submit_entry(group, sequence, df)

            # Over views of variants, a camera whose tracks table has no rows is
            # handed an empty table with the columns of its variant. Only an
            # entry to compute that holds every camera's table asks for one.
            empty_tables = (
                empty_view_tables(
                    ds,
                    views,
                    {
                        key: resolve_sequence_identity(key, entry_map)
                        for key, entry in compute_manifest.items()
                        if not entry.missing_inputs
                    },
                    variant_frames,
                )
                if views is not None and not views_over_runs and compute_manifest
                else {}
            )
            view_causes = (
                missing_view_causes(
                    ds,
                    views,
                    {
                        key: (
                            resolve_sequence_identity(key, entry_map),
                            entry.missing_inputs,
                        )
                        for key, entry in compute_manifest.items()
                    },
                    empty_tables,
                )
                if views is not None and compute_manifest
                else {}
            )
            loader = EntryLoader(
                manifest=compute_manifest,
                resolved=resolved,
                entry_map=entry_map,
                dataset=pair_filter_dataset,
                pair_filter_spec=pair_filter_spec,
                widens_individuals=widens_individuals,
                overlap_frames=apply_overlap,
                frame_start=frame_start,
                frame_end=frame_end,
                time_window=time_window,
                join=join,
                footers=footers,
                views=None
                if views is None
                else tuple(camera for camera, _ in views.ordered()),
                views_over_runs=views_over_runs,
                empty_tables=empty_tables,
                view_causes=view_causes,
            )

            # The walk each entry of a series run takes: the members its width walk
            # reads, or, for the entries of a part whose context reads until a break,
            # the stream of that part.
            series_loads: dict[str, SeriesLoad[NeighborLoad]] = {}
            streamed_keys: set[str] = set()
            streamed_entries = 0

            def _choose_walks(layout: SeriesLayout) -> None:
                """Choose the walk of each recording part that holds an entry to compute.

                The part's entries take the width walk, each asking for its own
                context again, or the part is streamed at once, which holds the table
                its probe read for that part alone.
                """
                by_entry = {
                    resolve_sequence_identity(key, entry_map): key
                    for key in compute_manifest
                }
                for entries_of_part in entries_by_part(layout, by_entry).values():
                    probe = probe_part(feature, loader, entries_of_part, by_entry)
                    keys = [by_entry[entry] for entry in entries_of_part]
                    streamed = probe.streaming()
                    if streamed is None:
                        for entry, key in zip(entries_of_part, keys, strict=True):
                            series_loads[key] = loader.series_load(layout, entry)
                        continue
                    context, template = streamed
                    streamed_keys.update(keys)
                    _stream_plan(
                        _StreamPlan(
                            loader.stream_part(
                                layout, entries_of_part[0], frozenset(keys)
                            ),
                            context,
                            template,
                            {probe.answered: probe.rows},
                        )
                    )

            def _record_streamed(event: StreamEvent) -> None:
                """Write or fail the entry that a stream gave up."""
                group, sequence = resolve_sequence_identity(event.key, entry_map)
                if isinstance(event, StreamFailure):
                    for record in event.unmatched:
                        ctx.rows_unmatched(event.key, record)
                    _entry_failed(group, sequence, event.error)
                    return
                meta = build_feature_meta(group, sequence, run_root)
                if isinstance(event, StreamedEmpty):
                    outcome: EntryReport | EntryFailure = EntryReport(
                        written=False,
                        rows=0,
                        output_bytes=0,
                        input_bytes=0,
                        notices=(),
                        seconds_after_apply=0.0,
                        unmatched=event.unmatched,
                    )
                else:
                    try:
                        outcome = run_streamed_entry(feature, meta, event)
                    except Exception as exc:
                        _entry_failed(group, sequence, exc)
                        return
                _record_result(meta, outcome)

            def _stream_plan(plan: _StreamPlan) -> None:
                """Stream one recording part whose context reads until a break."""
                nonlocal streamed_entries
                for event in stream_recording_part(
                    feature,
                    plan.part,
                    plan.context,
                    plan.load,
                    preloaded=plan.preloaded,
                    arena_counts=lambda key: _arena_count(
                        *resolve_sequence_identity(key, entry_map)
                    ),
                    check_cancel=ctx.check_cancel,
                    note=lambda sentence: print(
                        f"[feature:{feature.name}] {sentence}", file=sys.stderr
                    ),
                ):
                    _record_streamed(event)
                    streamed_entries += 1
                    print_progress(
                        storage_feature_name, streamed_entries, len(compute_manifest)
                    )

            def _dispatch_load(index: int, entry_key: str) -> None:
                """Dispatch the entry *entry_key*, whose task loads its input.

                The task reads the entry's input and, under overlap, its neighboring
                entries'. The footers that the run parsed go with the load, keyed by
                the paths as the load spells them. An entry of a part that the run
                cannot read yet fails here, and the others read their members in the
                task.
                """
                # Cooperative cancel checkpoints, before the wait for a worker and
                # after the wait and the memory hold, which ``_admit_and_enter``
                # checks, so that a cancel that arrives during either dispatches
                # nothing more. Completed entries are already durable.
                ctx.check_cancel()
                active.wait_for_worker()
                group, sequence, _ = _admit_and_enter(entry_key)
                load = loader.entry_load(entry_key, series_loads.get(entry_key))
                _submit_entry(group, sequence, load)
                print_progress(storage_feature_name, index + 1, len(compute_manifest))

            # Iterate manifest entries. A cooperative cancel (raised before each
            # dispatch) stops dispatch; completed entries stay recorded in index.csv
            # + on disk, so a later identical run resumes from the entries whose
            # output parquet is already present (the cache-hit pre-pass above).
            try:
                for key, error in refused.items():
                    _entry_failed(*resolve_sequence_identity(key, entry_map), error)
                # The cross join is the one shape the run loads in its own process
                # and hands to the task as a table. Every other entry's task loads
                # its own input, a widening or pair-filtered one included, and under
                # overlap its neighboring entries' inputs.
                if not cross_join:
                    if resolved.series_layout is not None:
                        _choose_walks(resolved.series_layout)
                    for index, entry_key in enumerate(compute_manifest):
                        if entry_key not in streamed_keys:
                            _dispatch_load(index, entry_key)
                else:
                    for entry_key, df in iter_manifest(
                        compute_manifest,
                        filter_factory=filter_factory,
                        progress_label=storage_feature_name,
                        cross_join=cross_join,
                        on_rows_missing=_rows_missing,
                        on_source_failed=_source_failed,
                        on_unmatched=_rows_unmatched,
                        before_load=_before_load,
                    ):
                        _process_entry(entry_key, df)
                _lower_unhanded()

                active.finish()
                # Process workers finish their entries on a stop signal, so a cancel
                # that arrives once every entry is dispatched is seen only here. The
                # run then ends cancelled, with every row recorded, in every mode.
                ctx.check_cancel()
            except BaseException as stopped:
                # Every exit flushes the rows of the outputs already written, waits for
                # the entries in flight, records the outputs they write, and flushes
                # again. A run that stops after writing 40 of 100 entries has 40 durable
                # on disk, and "how far did it get" is the question an operator
                # resubmits on. An entry in flight finishes its call whether or not the
                # run waits, so the run waits and records it: a call that returns has
                # written its output, which gets its row, and a call that raises is not
                # recorded, because the run's failure is the exception that ended it. A
                # failed flush and a settle that raised are each a note on that
                # exception, which is the one raised, and so is the count of the errors
                # raised while recording the outputs in flight, which the settle
                # dropped. A second interrupt during the settle abandons it and is
                # raised instead, with the first exception as its context. The
                # process workers, which ignore the stop signals, are killed before
                # the second flush, so that the run's process can exit once it ends.
                # Thread workers cannot be killed and finish their calls. A cancel
                # that the check after the drain raises takes this path with nothing
                # in flight.
                _flush_noting("first", stopped)
                abandoned: BaseException | None = None
                try:
                    if active.in_flight:
                        print(
                            f"[feature:{feature.name}] stopping; the run waits for the "
                            f"entries in flight ({active.in_flight})",
                            file=sys.stderr,
                        )
                    dropped = active.settle(results_only=True)
                    if dropped:
                        first = dropped[0]
                        stopped.add_note(
                            f"{len(dropped)} of the outputs of the entries in flight "
                            f"raised while being recorded, the first: "
                            f"{type(first).__name__}: {first}"
                        )
                except Exception as settle_error:
                    stopped.add_note(
                        f"The settle of the entries in flight failed: "
                        f"{type(settle_error).__name__}: {settle_error}"
                    )
                except BaseException as interrupt:
                    abandoned = interrupt
                    active.kill_workers()
                _flush_noting("second", stopped if abandoned is None else abandoned)
                # Recorded after the last flush, the last moment the count is true.
                ctx.entries_written(_total_written)
                if abandoned is not None:
                    raise abandoned
                raise
            finally:
                _close_phase(state, active)

            return _PhaseOutcome(cache_hit=cache_hit, computed=attempted)

        # The entry keys that wrote nothing because an input holds no rows for them.
        without_rows: set[str] = set()
        # An entry whose inputs all hold no rows owes the run no row and no output.
        # Asked of the inputs the run resolved, not of its ``params.json``, which an
        # attempt in a batch has recorded and not yet written.
        reads = DriftReads(ds)

        def _settled(entry: Entry) -> bool:
            return owes_no_row(reads, feature, resolved, run_root, entry)

        applied: list[_PhaseOutcome] = []
        for index, (phase_settings, phase_entries) in enumerate(phase_plan):
            if index:
                # The earlier phase has closed its pool and written its final report.
                cost.phase = _new_phase_state(
                    phase_settings, watch, parent_base=cost.parent_base_bytes
                )
            applied.append(_apply_entries(phase_entries, cost.phase))
        # Decided once for the attempt: every phase served every entry it held from
        # a valid output on disk.
        if all(outcome.cache_hit for outcome in applied):
            ctx.cache_hit()
    finally:
        # Every exit stops the sampler. A phase closes its own pool, which holds its
        # workers' memory while it runs and records the memory the run reached, so a
        # run that ended before its phase had a pool records it here.
        watch.stop_sampling()
        if not cost.phase.closed:
            _report_resources(final=True)

    # Global marker (for empty-input features).
    #
    # ``reads_no_entries`` is load-bearing, not belt-and-braces. An empty
    # manifest has two very different causes: a global feature that declares no
    # pipeline inputs and legitimately writes one artifact for the whole run, and
    # a *per-frame* feature whose inputs resolved to nothing -- an empty tracks
    # index, a scope narrowing that intersected to nothing, a selector matching no
    # variant. On ``not manifest`` alone the second case gets a ``__global__`` row
    # and, since ``all([])`` is True below, a finished marker: a run that computed
    # nothing, recorded as having completed something. That is reached from
    # ``Pipeline.run`` and ``.clean``, not only ``.status``, so it is a deletion
    # hazard rather than a display defect. It is the same discriminator
    # ``run_feature`` already uses to decide whether to build a manifest at all.
    if (
        _total_written == 0
        and not _pending_idx_rows
        and not manifest
        and reads_no_entries(feature)
    ):
        _pending_idx_rows.append(
            FeatureIndexRow(
                run_id=run_id,
                feature=storage_feature_name,
                version=feature.version,
                group="",
                sequence="__global__",
                abs_path=Path(stored_form(resolved_run_root, dataset_base)),
                n_rows=0,
                params_hash=params_hash,
                identity_scheme=FEATURE_IDENTITY_SCHEME,
                feature_distribution=distribution,
            )
        )

    # Finalize — flush any remaining rows
    _flush_idx()
    # After the last flush, so the count is final, and before the all-failed raise
    # below, so a run that lost every entity it attempted still records the entries
    # an earlier attempt had already left on disk.
    ctx.entries_written(_total_written)
    # After the outputs are recorded, so a worker that takes the pod down leaves
    # them counted. A run that lost every entry it computed has nothing to size.
    # An entry whose load gave no rows, and did not fail, had nothing to compute. One
    # that still holds the output of an earlier attempt is not lost, and counts.
    nothing_to_compute = {
        key
        for key in without_rows - set(ctx.failed_keys)
        if not reads.holds_output(
            storage_feature_name, run_id, resolve_sequence_identity(key, entry_map)
        )
    }
    computed = sum(outcome.computed for outcome in applied) - len(nothing_to_compute)
    every_entry_failed = bool(computed) and len(ctx.failed_keys) == computed
    if (
        cost.phase.settings.measure_worker_base
        and capable
        and cost.phase.worker_bases.rss_bytes == 0
        and not every_entry_failed
    ):
        _report_worker_base(
            ctx,
            watch,
            cost,
            feature,
            worker_build(),
        )
    # Mark the run finished only when every manifest entry's output parquet is on
    # disk. The filesystem is the source of truth (same disk check the Pipeline
    # cache gate uses): under concurrency the last finisher sees all files and
    # marks it once; a run that skipped an entry still owned by a live (or
    # crashed-within-window) peer sees a missing file and stays unfinished, so it
    # is resumable rather than falsely finished. Empty manifest / global-marker
    # runs have no entries → all([]) is True → finished, as before. A per-frame
    # feature that resolved to nothing now writes no row above, so this marks
    # nothing: ``mark_finished`` is a no-op when no row carries the run_id.
    all_entries = {
        resolve_sequence_identity(entry_key, entry_map) for entry_key in manifest
    }
    empty = {resolve_sequence_identity(key, entry_map) for key in without_rows}
    # A settled entry owes nothing, so the run finishes without it. One that a
    # filter emptied still does.
    settled = {entry for entry in empty if _settled(entry)}
    if attempt_mode_active():
        # An attempt that records its rows decides nothing from the disk it sees:
        # its entries may be completed by another attempt of the batch, and the
        # commit stamps the run once the index holds a row for each entry named.
        # Only a run of one row for the whole run names none, and finishes every
        # row of the run. A shard that owes no entry, because its scope resolved to
        # nothing or a linked dataset served all of it, finishes nothing: a finish
        # of the whole run would stamp the rows of the other attempts.
        owed = sorted(all_entries - served_linked - settled)
        idx.mark_finished(
            run_id, entries=None if reads_no_entries(feature) and not manifest else owed
        )
    elif all(
        (group, sequence) in served_linked
        or (group, sequence) in settled
        or build_output_path(group, sequence, run_root).exists()
        for group, sequence in all_entries
    ):
        idx.mark_finished(run_id)
    failed_entries = tuple(ctx.failed_keys)
    # Before the raise below: a run that computed nothing may still have nothing to
    # fail for, when every entry it lost keeps an earlier result.
    all_kept = report_empty_loads(
        run_id, tuple(sorted(empty)), failed_entries, every_entry_failed
    )
    if every_entry_failed and not all_kept:
        msg = (
            f"[feature:{storage_feature_name}] every one of "
            f"{len(failed_entries)} attempted entries failed, so run_id={run_id} "
            f"produced nothing: {', '.join(failed_entries)}. The per-entry errors "
            f"are in this attempt's run-log."
        )
        raise AllEntriesFailed(msg)
    print(f"[feature:{storage_feature_name}] completed run_id={run_id} -> {run_root}")
    if uncovered.counts:
        warnings.warn(
            uncovered_rows_message(f"[feature:{feature.name}]", uncovered.counts),
            UncoveredRowsWarning,
            stacklevel=3,
        )
    return Result(
        feature=storage_feature_name,
        run_id=run_id,
        execution_id=ctx.execution_id,
        cache_hit=all(outcome.cache_hit for outcome in applied),
        failed_entries=failed_entries,
        entries_written=_total_written,
    )


# --- load_values ---


ValueSource = ResultColumn | TracksColumn | LabelsSource


def _source_column_name(source: ValueSource) -> str:
    """Derive output column name for a source."""
    if isinstance(source, (TracksColumn, ResultColumn)):
        return source.column
    return f"labels-{source.kind}"


def _deduplicate_column_names(names: Sequence[str]) -> tuple[str, ...]:
    """Allocate distinct payload names, preserving identity and literal names."""
    reserved = set(names) | META_COLS
    used = set(META_COLS)
    next_suffix: dict[str, int] = {}
    output: list[str] = []
    for name in names:
        candidate = name
        if name in used:
            suffix = next_suffix.get(name, 1)
            while f"{name}-{suffix}" in reserved:
                suffix += 1
            candidate = f"{name}-{suffix}"
            next_suffix[name] = suffix + 1
        used.add(candidate)
        output.append(candidate)
    return tuple(output)


@dataclass(frozen=True)
class ValueSelection:
    """Requested output columns and their positions in the entry's joined inputs."""

    sources: tuple[ValueSource, ...]
    names: tuple[str, ...]
    inputs: Inputs[TrackInput | Result]
    positions: dict[int, int]

    @classmethod
    def from_sources(
        cls, sources: Iterable[ValueSource], *, first_is_base: bool = False
    ) -> ValueSelection:
        """Assign each distinct tracks or result table its declared input position.

        The tracks table is input 0 and the results follow in the order of
        *sources*. With *first_is_base* the tracks table takes its place in that
        order too, so input 0 is the table of the first tracks or result source.
        """
        columns = tuple(sources)
        inputs: list[TrackInput | Result] = []
        tracks_position: int | None = None
        if not first_is_base and any(isinstance(s, TracksColumn) for s in columns):
            tracks_position = 0
            inputs.append("tracks")
        results: dict[tuple[str, str | None], int] = {}
        positions: dict[int, int] = {}
        for i, source in enumerate(columns):
            if isinstance(source, TracksColumn):
                if tracks_position is None:
                    tracks_position = len(inputs)
                    inputs.append("tracks")
                positions[i] = tracks_position
            elif isinstance(source, ResultColumn):
                key = (source.feature, source.run_id)
                if key not in results:
                    results[key] = len(inputs)
                    inputs.append(Result(feature=source.feature, run_id=source.run_id))
                positions[i] = results[key]
        if not inputs:
            msg = "load_values requires at least one TracksColumn or ResultColumn"
            raise ValueError(msg)
        return cls(
            columns,
            _deduplicate_column_names([_source_column_name(s) for s in columns]),
            Inputs(tuple(inputs)),
            positions,
        )

    def read_entry(
        self,
        group: str,
        sequence: str,
        files: FileSpecs,
        *,
        filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]] = (),
        labels: Mapping[int, DependencyLookup] | None = None,
        read_frame: Callable[[int, TableReference], pd.DataFrame] | None = None,
        keep_first: bool = False,
        unmatched: list[UnmatchedRows] | None = None,
    ) -> pd.DataFrame | None:
        """Join one entry and project the selected columns from their owning inputs.

        *labels* holds the lookup of each labels source, by the source's position
        among the labels sources of the selection. *keep_first* keeps every row of
        input 0, with null where another input has no match. *unmatched* collects
        the rows without a match, as :func:`load_entry_data` does.
        """
        locations: dict[tuple[int, str], str] = {}
        frame = load_entry_data(
            files,
            filters,
            keep_first=keep_first,
            unmatched=unmatched,
            source_columns=locations,
            read_frame=read_frame,
        )
        if frame is None:
            return None
        values: dict[str, object] = {
            key: frame[key].values for key in META_COLS if key in frame.columns
        }
        # A row that input 0 alone has takes no name from the other inputs.
        if keep_first or "group" not in values:
            values["group"] = [group] * len(frame)
        if keep_first or "sequence" not in values:
            values["sequence"] = [sequence] * len(frame)
        label_position = 0
        for i, (source, name) in enumerate(zip(self.sources, self.names, strict=True)):
            if isinstance(source, (TracksColumn, ResultColumn)):
                merged = locations.get((self.positions[i], source.column))
                if merged is not None:
                    values[name] = frame[merged].values
            else:
                lookup = labels.get(label_position) if labels is not None else None
                label_position += 1
                path = lookup.get((group, sequence)) if lookup is not None else None
                if path is None:
                    values[name] = np.full(len(frame), UNLABELED, dtype=np.int64)
                elif "frame" not in frame.columns:
                    msg = (
                        f"labels for {make_entry_key(group, sequence)!r} align to "
                        f"rows by frame, and its rows have no 'frame' column"
                    )
                    raise ValueError(msg)
                else:
                    values[name] = labels_for_rows(path, frame, source)
        return pd.DataFrame(values)


def _note_skipped_entry(entry_key: str, exc: EntryRowsMissing) -> None:
    """Say on standard error that ``load_values`` leaves the entry *entry_key* out."""
    print(f"[load_values] skipping {entry_key!r}: {exc}", file=sys.stderr)


class LabelsLeftOutWarning(UserWarning):
    """An entry reads a behavior revision without some of its events or frames.

    :func:`load_values` issues one for each entry that loses labels, as a run records
    a ``labels_left_out`` event, so a notebook can filter them apart from other
    warnings.
    """


class RowsUnmatchedWarning(UserWarning):
    """:func:`load_values` leaves out rows of an input that match no other row.

    One call issues at most one. It names each side of a join that lost rows,
    with their count and the number of entries, so a notebook can filter it apart
    from other warnings.
    """


def _input_label(source: TrackInput | Result) -> str:
    """How a message of ``load_values`` names one of its input tables."""
    if isinstance(source, Result):
        return (
            f"{source.feature} ({source.run_id})" if source.run_id else source.feature
        )
    return source


def _warn_rows_unmatched(
    inputs: Sequence[TrackInput | Result],
    records: Sequence[UnmatchedRows],
    *,
    keep_first: bool,
    filtered: bool,
) -> None:
    """Issue one :class:`RowsUnmatchedWarning` for the rows that *records* count.

    An entry has at most one record for each input position, so the records of a
    side are its entries. Under *keep_first* the rows of the merged side are
    kept, and only those of the later inputs are named.
    """
    labels = [_input_label(source) for source in inputs]
    lost: dict[tuple[str, str], tuple[int, int]] = {}
    for record in sorted(records, key=lambda one: one.position):
        before = and_listed(labels[: record.position])
        incoming = labels[record.position]
        sides = [(incoming, before, record.incoming_unmatched)]
        if not keep_first:
            sides.insert(0, (before, incoming, record.merged_unmatched))
        for side, other, count in sides:
            if count:
                rows, entries = lost.get((side, other), (0, 0))
                lost[side, other] = (rows + count, entries + 1)
    if not lost:
        return
    clauses = "; ".join(
        f"{rows} {'row' if rows == 1 else 'rows'} of {side} in {entries} "
        f"{'entry' if entries == 1 else 'entries'} without a match in {other}"
        for (side, other), (rows, entries) in lost.items()
    )
    message = f"load_values left out rows: {clauses}."
    if filtered:
        message += " The counts include rows that the filters of the call remove."
    if not keep_first:
        message += " keep='first' keeps every row of the first source's table."
    warnings.warn(message, RowsUnmatchedWarning, stacklevel=3)


@dataclass(frozen=True, slots=True)
class _TagColumns:
    """The sequence tags that ``load_values`` adds as columns.

    Attributes:
        types: The type of each named tag, in the order named.
        values: The sequence tags of each entry of the tag table.
    """

    types: Mapping[str, TypedAttributeType]
    values: Mapping[Entry, Mapping[str, TypedAttributeValue]]

    def add_to(self, frame: pd.DataFrame, entry: Entry) -> None:
        """Add a column for each tag to *frame*, the rows of *entry*."""
        held = self.values.get(entry, {})
        for name, type_ in self.types.items():
            frame[name] = tag_column(type_, name, held, frame.index)


def _resolve_tag_columns(
    ds: Dataset,
    tags: Sequence[str],
    taken: Collection[str],
    tag_revision: int | None,
    tag_table: ResolvedTagTable | None,
) -> _TagColumns:
    """The tags that ``load_values`` adds, checked against the tag table.

    Without *tags* no table is read. *taken* holds the other columns of the answer.

    Raises:
        ValueError: As :func:`load_values` states for its tags.
    """
    if tag_table is not None and tag_revision is not None:
        msg = (
            "tag_table is the table to read the tags from, so it takes no "
            "tag_revision: the revision is the table's."
        )
        raise ValueError(msg)
    if not tags:
        return _TagColumns({}, {})
    if isinstance(tags, str):
        msg = f"load_values: tags is a list of names; pass tags=[{tags!r}]"
        raise ValueError(msg)
    repeated = sorted({name for name in tags if list(tags).count(name) > 1})
    if repeated:
        msg = f"load_values: tags names {list_names(repeated)} more than once"
        raise ValueError(msg)
    clashing = [name for name in tags if name in taken]
    if clashing:
        msg = (
            f"load_values: the tags {list_names(clashing)} have the name of a column "
            "of the answer. Rename the tag to read it beside these sources"
        )
        raise ValueError(msg)
    if tag_table is None:
        from mosaic.core.annotations.sequence_tags import read_sequence_tag_table

        tag_table = read_sequence_tag_table(ds, tag_revision, kind="load_values")
    if tag_table is None:
        msg = (
            f"load_values: {list_names(tags)}: the dataset has no sequence tags. "
            "Import them with `mosaic sequence-tags import`"
        )
        raise ValueError(msg)
    definitions = tag_table.table.definitions
    defined = {one.name: one.type for one in definitions.sequence}
    individual = {one.name for one in definitions.individual}
    unknown = [name for name in tags if name not in defined]
    individuals = [name for name in unknown if name in individual]
    if individuals:
        msg = (
            f"load_values: {list_names(individuals)} is an individual tag, and tags "
            "takes sequence tags. Copy it into a column with id-tag-columns and "
            "read that run"
        )
        raise ValueError(msg)
    if unknown:
        msg = (
            f"load_values: {list_names(unknown)} is not a sequence tag of the "
            f"dataset. The sequence tags are: {list_names(sorted(defined))}"
        )
        raise ValueError(msg)
    return _TagColumns(
        {name: defined[name] for name in tags},
        {(one.group, one.sequence): one.tags for one in tag_table.table.sequences},
    )


def _warn_labels_left_out(resolved: ResolvedLabelsSource) -> None:
    """Issue one :class:`LabelsLeftOutWarning` for each entry that loses labels."""
    for entry, loss in sorted(resolved.losses.items()):
        if not loss.any_lost:
            continue
        key, revision = resolved.revision_of(entry)
        sentence = labels_left_out_sentence(
            key,
            revision,
            loss.unlinked_events,
            loss.self_partner_events,
            loss.overlap_frames,
        )
        warnings.warn(
            f"load_values: {make_entry_key(*entry)}: {sentence}",
            LabelsLeftOutWarning,
            stacklevel=3,
        )


def load_values(
    ds: Dataset,
    sources: Iterable[ValueSource],
    *,
    scope: Scope | None = None,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
    pair_filter: NNResult | None = None,
    tracks_run_id: str | None = None,
    labels_run_id: str | None = None,
    tags: Sequence[str] = (),
    tag_revision: int | None = None,
    tag_table: ResolvedTagTable | None = None,
    keep: Literal["matching", "first"] = "matching",
) -> pd.DataFrame:
    """Load and align value columns from tracks, features, and labels.

    Sources can reference tracks columns, feature output columns, or
    ground-truth labels. All are aligned by frame/id via a single
    manifest pass.

    ``keep`` chooses the rows. ``"matching"`` keeps a row that every input has.
    ``"first"`` keeps every row of the table of the first tracks or result source
    in ``sources`` and joins the other tables onto those rows in order. A value
    that another table lacks is null, so an integer or boolean column of another
    table becomes nullable (``Int64``, ``boolean``). A key that the first table
    lacks, such as ``arena``, comes from the first table that has it for the row,
    and a row without one is matched on its other keys where they name one row.
    A labels source never chooses rows. Rows of the other tables that match none are left
    out either way, and so is an entry that a table lacks or has no row for.

    Rows that a join leaves out are counted in one :class:`RowsUnmatchedWarning`
    per call, before the frame, time and pair filters. A table without frames or
    individuals, joined by its entry alone, is not counted. Rows that ``"first"``
    keeps with null values are not left out and are not named.

    Each sequence tag in ``tags`` becomes a column after the values, with the
    entry's value on every row, typed as ``sequence-tag-columns`` writes it: a
    ``label`` is false where unassigned, and any other unassigned value is null.
    ``tag_revision`` names the revision of the tag table to read, the latest when
    ``None``, and ``tag_table`` gives a table in its place, as
    :func:`~mosaic.core.pipeline.tag_reads.resolve_tag_table` returns it.

    ``scope`` is the selector every other entry point takes, as
    :class:`~mosaic.core.scope.Scope`. ``None``, the default, covers every entry
    the sources resolve.

    ``tracks_run_id`` names the variant of a ``TracksColumn``'s tables and the
    variant whose links a labels source with ``revisions`` reads, and is consulted
    when either is among the sources. A ``TracksColumn`` puts the ``"tracks"``
    literal into the synthetic inputs below, and without the keyword a notebook
    reading a column from a dataset holding two recipes for one sequence would meet
    the resolver's refusal with no keyword able to answer it. ``labels_run_id`` is
    the same argument for the labels index, which this function accepted no answer
    for at all.

    A source with ``revisions`` reads the ``behavior`` series. Each reference reads
    its own ``revision``, else the latest indexed one, and the reading is per frame
    unless the source sets ``behavior``. Its links are those of one tracks variant,
    taken from the variants that the ``TracksColumn`` and each ``ResultColumn``'s
    run read. ``tracks_run_id`` picks it, and is refused outside a known set and
    taken as given for an unknown one. Without it a set of one variant is taken, and
    two, none or an unknown set is refused.

    A labels column holds one label per row, aligned by the row's frame and its
    own individuals (:func:`~mosaic.core.pipeline.loading.labels_for_rows`): a
    pair row takes the label of its own direction. ``-1``
    (:data:`~mosaic.core.helpers.UNLABELED`) marks a row no label event covers,
    and every row of an entry with no label file. ``pair_filter`` selects the
    rows first, and the labels then align to each row that survives it.

    An entry in which one input holds no rows while another loaded rows
    (:class:`~mosaic.core.pipeline.loading.EntryRowsMissing`) is left out of
    the result with a note on standard error, as an entry with a missing output
    is, so no entry's rows lack a column that the others carry.

    An entry that reads a revision without some of its events or frames
    (:func:`~mosaic.core.revision_labels.entry_losses`) has one
    :class:`LabelsLeftOutWarning`, which names the entry, the revision's key and
    number and the counts. The entry still reads the labels that remain.

    Raises:
        ValueError: An entry has a label file but its rows have no ``frame``
            column to align it by; a source with ``revisions`` is refused as
            :func:`~mosaic.core.pipeline.labels_source.resolve_labels_source` states,
            the sources read no single tracks variant and ``tracks_run_id`` does
            not name one, or no event of a revisions source maps to the tracks
            variant, because none of them is linked in it; ``keep`` is neither
            value; a name in ``tags`` is repeated, is no sequence tag of the
            dataset, is an individual tag or is the name of another column of the
            answer; or both ``tag_table`` and ``tag_revision`` are given.
        SequenceTagRevisionNotFound: ``tag_revision`` is not indexed.
        SequenceTagTableUnavailable: The tag table cannot be read, as
            :func:`~mosaic.core.annotations.sequence_tags.read_sequence_tag_table`
            states.
        MultiInputAlignmentError: Two tables cannot be joined, such as an
            individual table and one of pairs. Under ``"first"`` also a table that
            has several rows for one row of the first.
    """
    if keep not in ("matching", "first"):
        msg = f"load_values: keep is 'matching' or 'first', not {keep!r}"
        raise ValueError(msg)
    keep_first = keep == "first"
    columns = tuple(sources)
    if not columns:
        return pd.DataFrame()
    selection = ValueSelection.from_sources(columns, first_is_base=keep_first)
    tag_columns = _resolve_tag_columns(
        ds, tags, META_COLS.union(selection.names), tag_revision, tag_table
    )
    selector = scope if scope is not None else Scope()
    manifest, resolved_scope = build_manifest(
        ds, selection.inputs, selector, tracks_run_id=tracks_run_id
    )
    _ = _warn_unknown_camera(resolved_scope)

    check_one_filter_per_boundary(
        filter_start_frame, filter_end_frame, filter_start_time, filter_end_time
    )
    filter_factory = _make_filter_factory(
        ds,
        manifest,
        pair_filter,
        filter_start_frame,
        filter_end_frame,
        TimeWindow(filter_start_time, filter_end_time),
    )

    labels: dict[int, DependencyLookup] = {}
    covered: dict[Path, LabeledFrames] = {}
    label_sources = [s for s in selection.sources if is_labels_source(s)]
    for position, source in enumerate(label_sources):
        if reads_revisions(source):
            resolved = resolve_labels_source(
                ds,
                None,
                f"label source {position}",
                source,
                scope=resolved_scope,
                upstream_runs=resolved_scope.feature_inputs,
                pinned_tracks_variant=tracks_run_id or None,
            )
            resolved.refuse_unlinked_events()
            _warn_labels_left_out(resolved)
        else:
            resolved = resolve_labels_source(
                ds,
                None,
                f"label source {position}",
                source,
                labels_run_id=labels_run_id,
            )
        labels[position] = resolved.lookup
        covered.update(labeled_frames({resolved.field: resolved}))

    frames: list[pd.DataFrame] = []
    unmatched: list[UnmatchedRows] = []
    uncovered = UncoveredRows(covered)
    for key, entry in manifest.items():
        entry_unmatched: list[UnmatchedRows] = []
        try:
            with collect_uncovered_rows(covered) as noted:
                frame = selection.read_entry(
                    entry.group,
                    entry.sequence,
                    entry.file_specs,
                    filters=filter_factory(key) if filter_factory is not None else (),
                    labels=labels,
                    keep_first=keep_first,
                    unmatched=entry_unmatched,
                )
            uncovered.add(noted.counts)
        except JoinRefused as exc:
            # A repeated key is a refusal of the call, not an entry without rows.
            msg = f"load_values: {key!r}: {exc}"
            raise MultiInputAlignmentError(msg) from exc
        except EntryRowsMissing as exc:
            _note_skipped_entry(key, exc)
            continue
        unmatched.extend(entry_unmatched)
        if frame is not None:
            tag_columns.add_to(frame, (entry.group, entry.sequence))
            frames.append(frame)
    _warn_rows_unmatched(
        selection.inputs.root,
        unmatched,
        keep_first=keep_first,
        filtered=filter_factory is not None,
    )
    if uncovered.counts:
        warnings.warn(
            uncovered_rows_message("load_values", uncovered.counts),
            UncoveredRowsWarning,
            stacklevel=2,
        )
    if not frames:
        return pd.DataFrame(
            columns=[*sorted(META_COLS), *selection.names, *tag_columns.types]
        )
    return pd.concat(frames, ignore_index=True)
