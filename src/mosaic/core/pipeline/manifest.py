"""Unified manifest builder for all input types."""

from __future__ import annotations

import sys
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, overload

import pandas as pd

from ...core.helpers import make_entry_key, text_cell
from ...core.recording import (
    facts_from_frame_extents,
)
from ...core.schema import (
    LEGACY_SCHEMA,
    TableSchema,
    TrackSchemaRecordError,
    get_track_schema,
    table_family,
    table_spaces,
    uninstalled_schema_remedy,
)
from ...core.spaces import TrackSpace
from ...core.scope import Scope
from ...core.entry import Entry, entry_token
from .arena_index import entry_compositions
from .composition import input_part, join_input_cells
from .storage_names import feature_slug_of
from ._utils import InputTracksPart, ResolvedScope
from .index import (
    DriftReads,
    feature_rows,
    feature_run_rows,
    has_feature_index,
    missing_outputs_error,
    readable_feature_storages,
)
from .index_csv import filter_index_rows, index_records
from .converted_table import ConvertedOnRead, SourceReadFailed
from .stored_table import StoredTable
from .table_reference import TableReference
from .series_layout import (
    SeriesInput,
    SeriesLayout,
    SeriesMemberFiles,
    SeriesUpstreamUnrecorded,
    recording_neighbors,
    series_layout,
)
from .input_join import InputJoin
from .loading import (
    ColumnProjection,
    CoreSelector,
    EntryRowsMissing,
    UnmatchedRows,
    core_selector,
    load_entry_data,
    load_neighbor,
    with_neighbors,
)
from .track_universe import (
    carries_z,
    current_run_id,
    is_track_shaped,
    run_is_track_shaped,
)
from .tracks_index import (
    recorded_schema,
    FrameExtents,
    frame_extents_of,
    TracksCameras,
    prefer_known_rows,
    read_variant_rows,
    select_variant_rows,
    tracks_compositions,
    row_tables,
    select_view_rows,
    tracks_index_path,
    tracks_rows,
    unpinned_candidates,
    unpinned_read,
    variant_candidate_rows,
)
from .types import (
    COLUMNS,
    InputsLike,
    LoadSpec,
    ParquetLoadSpec,
    Result,
)
from .types.views import CameraViews
from .pacing import PacedCollector
from .parquet_reader import release_arrow_memory

if TYPE_CHECKING:
    from .inventory.params import InputSource
    from mosaic.core.dataset import Dataset


FileSpecs = list[tuple[TableReference, LoadSpec]]

# What to do about a pinned upstream run the index does not hold. "raise" is
# for resolving inputs a run will read; "empty" is for predicting an identifier,
# where naming a run that does not exist yet is the ordinary case.
MissingRunPolicy = Literal["raise", "empty"]

FilterFactory = Callable[[str], Iterable[Callable[[pd.DataFrame], pd.DataFrame]]]


@dataclass(slots=True)
class ManifestEntry:
    """One entry's inputs, its neighbors, and what overlap needs to judge them.

    The extents and ``continuous`` are carried rather than looked up so
    :func:`iter_manifest` can gate and slice without a ``Dataset`` -- it is handed
    a manifest and nothing else, and reaching back for the index per entry would
    put a read inside the iteration.

    ``prev_entry`` and ``next_entry`` name the neighbors as ``(group, sequence)``.
    A neighbor can be outside the run's scope, whose ``entry_map`` then cannot
    resolve its key.
    """

    file_specs: FileSpecs = field(default_factory=list)
    prev_file_specs: FileSpecs | None = None
    prev_entry_key: str | None = None
    prev_entry: Entry | None = None
    next_file_specs: FileSpecs | None = None
    next_entry_key: str | None = None
    next_entry: Entry | None = None
    entry_key: str = ""
    group: str = ""
    sequence: str = ""
    continuous: bool = False
    core_extent: tuple[int, int] | None = None
    prev_extent: tuple[int, int] | None = None
    next_extent: tuple[int, int] | None = None
    projection: ColumnProjection | None = None
    missing_inputs: tuple[int, ...] = ()
    """Under a declared merge, the positions of the later inputs that hold no
    file for the entry, and over views the positions of the cameras that hold
    none. Empty without either."""


Manifest = dict[str, ManifestEntry]


def entries_read(manifest: Manifest) -> dict[str, Entry]:
    """Return the group and sequence of each key that a run over *manifest* reads.

    The keys are those of its entries and of their neighbors. A neighbor can lie
    outside the scope, whose ``entry_map`` then lacks it.
    """
    found: dict[str, Entry] = {}
    for key, entry in manifest.items():
        found[key] = (entry.group, entry.sequence)
        for neighbor in (entry.prev_entry, entry.next_entry):
            if neighbor is not None:
                found[make_entry_key(*neighbor)] = neighbor
    return found


@dataclass(frozen=True, slots=True)
class ResolvedInput:
    """What one input of a feature resolved to.

    Both resolvers return this rather than a bare tuple. They are unpacked into
    the same four names by one dispatch loop, so a positional 4-tuple beside a
    5-tuple would put the new field in a different slot depending on which branch
    ran -- exactly the kind of difference that reads correctly and is not.

    Attributes:
        entries: The (group, sequence) pairs surviving the scope narrowing.
        path_map: Those entries' files.
        full_order: Every resolvable entry, sorted -- the ordering prev/next
            adjacency is computed from, which is why it ignores the narrowing.
        path_map_all: Every resolvable entry's file, likewise unnarrowed.
        tracks_variants: Which tracks recipes produced them. Only ever non-empty
            for the tracks resolver; a feature input's own identity is already
            pinned in ``Inputs`` by ``resolve_references``.
        tracks_schemas: What each entry in ``entries`` records of its schema,
            for the tracks resolver only. What ``ResolvedScope.tracks_schemas``
            and ``ResolvedScope.table_schemas`` are narrowed from.
        tracks_cameras: The camera each of those rows records, for the tracks
            resolver only. What ``ResolvedScope.tracks_cameras`` is narrowed
            from.
        unknown_camera: Each entry of the selector that an unpinned read of the
            tracks leaves without a row, with the variants of its rows
            (:func:`~.tracks_index.unpinned_read`), for the tracks resolver only.
        tracks_compositions: Per entry, each upstream row's
            ``consumed_tracks_composition``, for the feature resolver only.
            Covers every resolvable entry, so a neighbor outside the scope
            has one too.
        root_compositions: Per entry, this input's part of the downstream's
            ``consumed_input_composition`` (:func:`input_part` of each
            upstream row's ``consumed_composition``,
            ``consumed_input_composition``, ``consumed_model_state``,
            ``consumed_summary_join``, ``consumed_media_scale`` and
            ``consumed_param_runs``), for the feature resolver only.
        run_id: The upstream run a feature input resolved to, ``""`` for the
            tracks resolver and for a run that is not there.
        tables_missing: The tables of the selector's entries that have an index
            row and no file, sorted. An entry with another table on disk is not
            among them.
    """

    entries: set[tuple[str, str]]
    path_map: dict[tuple[str, str], tuple[TableReference, LoadSpec]]
    full_order: list[tuple[str, str]]
    path_map_all: dict[tuple[str, str], tuple[TableReference, LoadSpec]]
    tracks_variants: tuple[str, ...] = ()
    tracks_schemas: dict[tuple[str, str], TableSchema] = field(
        default_factory=dict[tuple[str, str], TableSchema]
    )
    tracks_cameras: Mapping[Entry, str] = field(default_factory=dict[Entry, str])
    unknown_camera: Mapping[Entry, tuple[str, ...]] = field(
        default_factory=dict[Entry, tuple[str, ...]]
    )
    tracks_compositions: Mapping[tuple[str, str], str] = field(
        default_factory=dict[tuple[str, str], str]
    )
    root_compositions: Mapping[Entry, str] = field(default_factory=dict[Entry, str])
    run_id: str = ""
    tables_missing: tuple[Path, ...] = ()


class UnrunFeatureInput(FileNotFoundError):
    """A feature input or reference names no stored run.

    An input names a storage directory under ``features/``, and a feature that
    reads inputs stores under ``<slug>__from__<inputs>``. Its bare slug, a
    misspelling, or a feature that has not run here names no directory with an
    index. A ``FileNotFoundError``, so a caller that lets a missing upstream
    pass, such as an optional params reference, still catches it.
    """


class RunHoldsNoRows(FileNotFoundError):
    """A feature input names a run that ran and holds no row and no output.

    A filter that leaves no entry leaves such a run, as do a run that lost every
    entry and one that has not written yet. A ``FileNotFoundError``, as the input
    has nothing to read.
    """

    def __init__(self, storage: str, run_id: str, asked: Sequence[Entry]) -> None:
        self.asked: tuple[Entry, ...] = tuple(asked)
        named = ", ".join(entry_token(*entry) for entry in self.asked[:_NAMED])
        more = len(self.asked) - _NAMED
        entries = f" for {named}" if named else ""
        entries += f" and {more} more" if more > 0 else ""
        super().__init__(
            f"run {run_id} of {storage} holds no row{entries}: it computed no "
            "output, so there is nothing to read"
        )


_NAMED: Final = 5
"""The most entries that :class:`RunHoldsNoRows` names."""


def run_without_rows(ds: Dataset, storage: str, run_id: str) -> RunHoldsNoRows | None:
    """The refusal to read the run, when it ran and holds nothing to read.

    It ran when it recorded its ``params.json``, and holds nothing when the index
    has no row of it and no root an output of an entry it was asked for. ``None``
    for any other run: one that was never run or was deleted, one whose index
    lost rows that its outputs outlive, and one that holds no row because every
    entry it was asked for is settled, which reads as holding no entry.
    """
    reads = DriftReads(ds)
    params = reads.upstream_params(storage, run_id)
    if params is None or not feature_rows(ds, storage, run_id=run_id).empty:
        return None
    asked = sorted(params.asked_scope())
    if any(reads.holds_output(storage, run_id, entry) for entry in asked):
        return None
    if reads.wrote_no_row_by_rule(storage, run_id):
        return None
    return RunHoldsNoRows(storage, run_id, asked)


_reported_without_rows: ContextVar[frozenset[tuple[str, str]]] = ContextVar(
    "reported_without_rows", default=frozenset()
)
"""The ``(storage, run_id)`` of the runs that :func:`runs_without_rows` names."""


@contextmanager
def runs_without_rows(runs: Iterable[tuple[str, str]]) -> Generator[None]:
    """Read each of *runs* as holding no entry in the block.

    For a caller whose own attempts of them reported that every entry had no rows.
    """
    token = _reported_without_rows.set(frozenset(runs))
    try:
        yield
    finally:
        _reported_without_rows.reset(token)


def reads_as_holding_no_entry(ds: Dataset, storage: str, run_id: str) -> bool:
    """Is a run without a row one that an input reads as holding no entry?"""
    return (storage, run_id) in _reported_without_rows.get() or DriftReads(
        ds
    ).wrote_no_row_by_rule(storage, run_id)


def unrun_feature_input(ds: Dataset, name: str) -> UnrunFeatureInput:
    """The refusal of an input *name* that names no stored run.

    Args:
        ds: The dataset whose ``features/`` root, and those of its links, were
            searched.
        name: The input's feature name as written.

    Returns:
        The error, naming *name* and the stored directories whose slug is *name*.
    """
    if not name:
        return UnrunFeatureInput(
            "A feature input has an empty name. An input names a storage "
            "directory under features/: pass the Result a run returned, or "
            "'<slug>__from__<inputs>' for a feature that reads inputs."
        )
    matches = [
        storage
        for storage in readable_feature_storages(ds)
        if feature_slug_of(storage) == name
    ]
    if matches:
        found = f" Stored runs of {name!r}: {', '.join(matches)}."
    else:
        found = f" No stored directory has the slug {name!r}."
    return UnrunFeatureInput(
        f"Feature input {name!r} names no stored run. An input names a storage "
        "directory under features/, '<slug>__from__<inputs>' for a feature that "
        f"reads inputs; pass the Result a run returned or the full name.{found}"
    )


def _ensure_track_shaped(
    feature_name: str,
    path_map_all: dict[tuple[str, str], tuple[TableReference, LoadSpec]],
) -> None:
    """Enforce the track-input contract for a ``Result`` feeding a track feature.

    A feature declaring ``TrackInputs`` consumes a *track-shaped* table, so a
    ``Result`` input must come from a **track-producing** feature -- one that
    passes the track frame through (keeping ``X``/``Y``), e.g. ``trajectory-smooth``
    or ``track-subsample``. Derived features (``speed-angvel``, ``nearest-neighbor``,
    ``pair-*``) join back only ``COLUMNS.meta_set()`` and drop ``X``/``Y``, so their
    output is a valid ``Result`` but not a valid track input.

    The check is truth-based -- it peeks the resolved output's parquet schema for
    the position columns -- so it needs no producer registry (``core`` must not
    import ``behavior``) and self-maintains as new track producers are added. It is
    a no-op when nothing resolved (empty upstream -> empty manifest, as before).

    The predicate itself lives in ``track_universe.is_track_shaped``, because
    ``run_is_track_shaped`` asks the same question in boolean form. Two spellings of
    "what is a track" would eventually disagree, and the way they would show it is
    a table the selector offers and this then rejects.
    """
    if not path_map_all:
        return
    path = next(iter(path_map_all.values()))[0].path
    if not path.exists():
        return
    if not is_track_shaped(path):
        raise ValueError(
            f"Feature {feature_name!r} does not produce a track-shaped table "
            f"(needs {sorted({COLUMNS.x_col, COLUMNS.y_col})}); it cannot be used "
            f"as a track input. A track input must be raw 'tracks' or the Result "
            f"of a track-producing feature (trajectory-smooth, track-subsample, "
            f"movement-smooth, movement-filter-interpolate)."
        )


def _track_result_is_world(
    path_map_all: dict[tuple[str, str], tuple[TableReference, LoadSpec]],
) -> bool:
    """Whether a track-shaped ``Result`` input is a world-frame table.

    Peeks one output, as ``_ensure_track_shaped`` does: one run of one producer
    wrote every file, so they agree on their columns.
    """
    if not path_map_all:
        return False
    return carries_z(next(iter(path_map_all.values()))[0].path)


def _upstream_spaces(
    ds: Dataset, storage: str, input_result: ResolvedInput
) -> frozenset[TrackSpace]:
    """The spaces of the tracks behind a track-shaped ``Result`` input."""
    # Imported here, because track_space imports this module.
    from .track_space import upstream_track_spaces

    return upstream_track_spaces(
        ds, storage, input_result.run_id, frozenset(input_result.entries), {}
    )


def _leaf_run_of(ds: Dataset, feature_name: str) -> str:
    """Which run of *feature_name* an unpinned reference reads.

    Delegates: this used to hold its own three rules -- leaf when the runs were
    track-shaped, recorded time otherwise, and recorded time again when a cycle left
    no leaf -- while ``resolve`` used a fourth and claimed they agreed. One function
    now answers, and it needs neither a materialised nor a track-shaped run because
    the edges come from ``params.json``.
    """
    return current_run_id(ds, feature_name)


def build_manifest(
    ds: Dataset,
    inputs: InputsLike,
    scope: Scope | None = None,
    *,
    tracks_run_id: str | None = None,
    on_missing_run: MissingRunPolicy = "raise",
    stack: bool = False,
    consumed_roots: Collection[str] = (),
    projection: ColumnProjection | None = None,
    join: InputJoin | None = None,
    series: bool = False,
    views: CameraViews | None = None,
) -> tuple[Manifest, ResolvedScope]:
    """Build unified manifest for all input types.

    Returns the manifest (entry_key -> ManifestEntry) and the resolved
    ``ResolvedScope`` (entries present in ALL inputs after intersection, in ANY
    input under *stack*, or in input 0 under *join*), recording the selector it
    came from.

    *join* is the step's declared merge, which keeps every row of input 0 and so
    every entry of input 0 (narrowed by the selector). Each entry records, in
    ``ManifestEntry.missing_inputs``, the later inputs that hold no file for it,
    and its load refuses it. A neighbor gives context only when every input holds
    it, because the files of a neighbor that a later input lacks would sit at the
    wrong positions of the merge. Each input's ``input_tracks_parts`` keep that
    input's own entries, and the joined cells of ``input_tracks_compositions`` and
    ``input_root_compositions`` cover the entries of input 0. A declaration has no
    meaning for a step that stacks (:func:`~.loading.join_refusal`), so *join* is
    ignored where *stack* is given.

    Without *join* and without *stack*, ``ResolvedScope.entries_left_out`` names
    each entry that the intersection leaves out of a run whose selector is set,
    with the inputs that lack it. Under every reading and every selector it also
    names each selected entry that the run loses because the ``"tracks"`` input
    leaves out its rows of unknown camera, which
    ``ResolvedScope.unknown_camera`` names with their variants. Nothing warns
    here: the run that reads the entries does.

    *stack* is the reading of a feature that declares ``stacks_inputs``: its
    inputs are runs over disjoint parts of the data, and the entries are their
    **union**, each entry carrying the one file that holds it. An entry that two
    inputs both hold is refused with :class:`StackedEntryOverlap`, because
    reading it from either would silently drop the other and reading both would
    count it twice. A single input is unchanged by it.

    *scope* is applied to every input and the results are intersected.
    ``Scope(groups=..., sequences=...)`` keeps an entry whose group and whose
    sequence are both named, combining as a cross product.
    ``Scope(entries=...)`` keeps the pairs it lists, which an arbitrary subset
    needs -- a tag-resolved selection, or a sequence name that repeats across
    groups and a bare ``sequences`` filter cannot separate. ``None``, the
    default, keeps every entry each input resolves.

    The selector narrows each input against its **own** index rather than
    against one enumeration shared between them. Resolving ``groups`` to entries
    up front would need one index naming every entry, and a dataset whose tracks
    predate its media index does not have one.

    ``tracks_run_id`` selects which tracks *variant* the ``"tracks"`` input
    resolves to. ``None``, the default, means **every row** -- see
    :func:`_resolve_tracks` for why that is not "the latest run".

    When any input is a feature, ``ResolvedScope.input_tracks_compositions``
    holds per entry the inputs' tracks compositions joined with ``+`` in input
    order, and ``ResolvedScope.input_root_compositions`` their declared-root
    and fit-state parts joined the same way (:func:`join_input_cells`).
    ``ResolvedScope.feature_inputs`` names each feature input's storage and run.
    A run whose only input is ``tracks`` leaves both cells ``None``.

    The views count as inputs, in sorted camera order. Over variants and over
    runs, ``input_tracks_compositions`` joins one cell per camera. Over runs
    ``input_root_compositions`` and ``feature_inputs`` hold the runs as for
    feature inputs, and over variants the first is ``None`` and the second
    empty.

    ``on_missing_run`` is forwarded to both resolvers; leave it at ``"raise"``
    unless you are predicting an identifier rather than resolving inputs to read.
    Under ``"raise"`` a feature input that names no stored run, such as the bare
    slug of a feature that stores under ``<slug>__from__<inputs>``, raises
    :class:`UnrunFeatureInput`. Under ``"empty"`` it resolves to no entries.

    Both are keyword-only, so a positional argument cannot land in the wrong one.

    *series* is the reading of a feature that reads each series across a
    recording (:func:`~.series_context.reads_recording_series`). It fills
    ``ResolvedScope.series_layout`` with the recording layout of the run's inputs
    (:func:`~.series_layout.series_layout`), reading each feature input's upstream
    asked scope once, and ``ResolvedScope.series_files`` with each member's files
    and, under *join*, its ``missing_inputs``. Without it neither is filled and
    nothing else changes.

    *consumed_roots* are the roots the feature declares. When they hold
    ``arenas``, each entry's layout digest (:func:`arenas_compositions`) joins
    ``ResolvedScope.compositions``, and when they hold ``clocks``, its clock digest
    (:func:`~.clock_index.clocks_compositions`). It otherwise holds the source roots
    only.

    *projection* selects the columns each entry's tables are read for
    (:func:`~mosaic.core.pipeline.loading.input_projection`), and ``None``
    reads every column.

    *views* are the cameras that a feature without inputs reads, and each is
    resolved as an input is, in sorted camera order: a tracks variant, or a
    feature run. The entries are their **union**, and an entry lists its tables
    in camera order and the positions of the cameras that lack it in
    ``ManifestEntry.missing_inputs``. ``ResolvedScope.tracks_variants`` holds
    every view's variant, also one that resolved no table.
    ``input_track_spaces`` has one item per camera, ``table_schemas`` and
    ``tracks_schemas`` hold the entries whose tables record one equal schema,
    and ``tracks_cameras`` none, since each entry is made from several cameras.
    No neighbor and no series layout is computed. A variant's row that names
    another camera than its key, or none, is refused
    (:func:`~.tracks_index.select_view_rows`), and so are tables of mixed schema
    families. A view over a run is refused for an entry of the run whose tracks
    are not of the view's camera alone
    (:meth:`~.index.DriftReads.run_cameras`).

    A table that is converted when it is read is prepared for each file of the
    manifest and of the series members
    (:meth:`~mosaic.core.dataset.Dataset.prepared_tables`). One that cannot be
    read fails when it is loaded, not here.
    """
    selector = scope if scope is not None else Scope()
    if stack:
        join = None
    per_input_entries: list[set[tuple[str, str]]] = []
    per_input_paths: list[dict[tuple[str, str], tuple[TableReference, LoadSpec]]] = []
    per_input_paths_all: list[
        dict[tuple[str, str], tuple[TableReference, LoadSpec]]
    ] = []
    first_full_order: list[tuple[str, str]] = []
    stacked_full_order: set[tuple[str, str]] = set()

    variants: tuple[str, ...] = ()
    tracks_schemas: dict[tuple[str, str], TableSchema] = {}
    tracks_cameras: Mapping[Entry, str] = {}
    unread: dict[Entry, tuple[str, ...]] = {}
    result_spaces: set[TrackSpace] = set()
    # ``None`` marks the tracks input, whose spaces are read from the schemas of
    # the entries that survive the intersection.
    per_input_spaces: list[frozenset[TrackSpace] | None] = []
    upstream_runs: list[tuple[str, str | None]] = []
    feature_inputs: list[tuple[str, str]] = []
    # ``None`` marks the tracks input, whose compositions are read once the
    # variants are known and only when a feature input needs them joined. The
    # view of a camera over a variant reads that variant's here.
    per_input_tracks: list[Mapping[tuple[str, str], str] | None] = []
    per_input_sources: list[tuple[str, str] | None] = []
    tables_missing: list[Path] = []
    # A tracks input's declared-root part is blank.
    per_input_roots: list[Mapping[Entry, str]] = []
    view_schemas: list[Mapping[Entry, TableSchema]] = []
    # What each position reads, an input or the view of one camera, with the
    # tracks variant that a read of the tracks takes.
    sources_read: list[tuple[str | Result[str], str | None]] = (
        [(item, tracks_run_id) for item in inputs.root]
        if views is None
        else [
            ("tracks", view) if isinstance(view, str) else (view, None)
            for _, view in views.ordered()
        ]
    )
    for i, (item, variant) in enumerate(sources_read):
        if isinstance(item, str):
            input_result = _resolve_tracks(ds, variant, selector, on_missing_run)
            variants = input_result.tracks_variants
            tracks_schemas = input_result.tracks_schemas
            tracks_cameras = input_result.tracks_cameras
            unread.update(input_result.unknown_camera)
            if views is None:
                per_input_spaces.append(None)
            else:
                view_schemas.append(input_result.tracks_schemas)
                spaces = table_spaces(input_result.tracks_schemas.values())
                result_spaces |= spaces
                per_input_spaces.append(spaces)
            per_input_tracks.append(
                None
                if views is None or variant is None
                else tracks_compositions(ds, (variant,))
            )
            per_input_sources.append(None)
            per_input_roots.append({})
        else:
            input_result = _resolve_feature(
                ds,
                item.feature,
                item.run_id,
                selector,
                on_missing_run,
            )
            input_spaces: set[TrackSpace] = set()
            # A view may name a run that writes no tracks, which has no space.
            track_input = (
                getattr(type(inputs), "_track_input", False)
                if views is None
                else run_is_track_shaped(ds, item.feature, input_result.run_id)
            )
            if track_input:
                if views is None:
                    _ensure_track_shaped(item.feature, input_result.path_map_all)
                if _track_result_is_world(input_result.path_map_all):
                    input_spaces.add("world_m")
                input_spaces |= _upstream_spaces(ds, item.feature, input_result)
            result_spaces |= input_spaces
            per_input_spaces.append(frozenset(input_spaces))
            upstream_runs.append((item.feature, item.run_id))
            feature_inputs.append((item.feature, input_result.run_id))
            per_input_tracks.append(input_result.tracks_compositions)
            per_input_sources.append((item.feature, input_result.run_id))
            per_input_roots.append(input_result.root_compositions)
        tables_missing.extend(input_result.tables_missing)
        per_input_entries.append(input_result.entries)
        per_input_paths.append(input_result.path_map)
        per_input_paths_all.append(input_result.path_map_all)
        if i == 0:
            first_full_order = input_result.full_order
        stacked_full_order.update(input_result.full_order)

    shared_schemas: dict[Entry, TableSchema] = {}
    if views is not None:
        variants = tuple(
            sorted({view for _, view in views.ordered() if isinstance(view, str)})
        )
        if variants:
            _refuse_other_camera(ds, views, selector)
        else:
            cameras = [camera for camera, _ in views.ordered()]
            refusal = _other_camera_of_runs(
                ds, cameras, per_input_entries, feature_inputs
            )
            if refusal is not None:
                raise ValueError(refusal)
        tracks_cameras = {}
        _refuse_mixed_schemas(
            item for schemas in view_schemas for item in schemas.items()
        )

    # Read for the identity and the record, and for no input: an entry that
    # every input holds no rows of has nothing to load, and stays in the scope.
    rowless = _rowless_entries(
        ds, per_input_entries, per_input_sources, variants, selector, stack=stack
    )

    shared_entries: set[tuple[str, str]] = set()
    if views is not None:
        shared_entries = set[Entry]().union(*per_input_entries)
    elif stack:
        _refuse_stacked_overlap(per_input_entries)
        shared_entries = {entry for entries in per_input_entries for entry in entries}
        first_full_order = sorted(stacked_full_order)
    elif join is not None and per_input_entries:
        shared_entries = set(per_input_entries[0])
    elif per_input_entries:
        # Intersect entries across all inputs
        shared_entries = per_input_entries[0].intersection(*per_input_entries[1:])
    shared_entries |= rowless
    # A stack keeps the union and a declaration input 0's entries, so only the
    # intersection leaves entries out.
    entries_left_out = (
        {}
        if join is not None or selector.is_unset
        else _left_out_of(per_input_entries, shared_entries)
    )
    unknown_camera = {
        entry: variants
        for entry, variants in unread.items()
        if entry not in shared_entries
    }
    if unknown_camera:
        lost = {
            entry: tuple(
                position
                for position, entries in enumerate(per_input_entries)
                if entry not in entries
            )
            for entry in unknown_camera
        }
        entries_left_out = dict(sorted({**entries_left_out, **lost}.items()))

    # Per-entry, and therefore read *after* the narrowing -- the opposite of
    # tracks_variants above, which is a property of the dataset under the
    # selector. Reading every source root rather than only the ones this feature
    # declares keeps the resolver ignorant of features: what is *hashed* is
    # decided at the one payload site, and what is merely *recorded* on the index
    # row wants the others.
    if views is None:
        shared_schemas = {
            entry: schema
            for entry, schema in tracks_schemas.items()
            if entry in shared_entries
        }
    else:
        recorded: dict[Entry, set[TableSchema]] = {}
        for schemas in view_schemas:
            for entry, schema in schemas.items():
                recorded.setdefault(entry, set()).add(schema)
        shared_schemas = {
            entry: next(iter(found))
            for entry, found in recorded.items()
            if len(found) == 1
        }
    compositions = entry_compositions(ds, shared_entries, consumed_roots)
    # A run over views joins its cameras' cells also over variants, so that a
    # cell says which camera held which table.
    joins_tracks = bool(upstream_runs) or views is not None
    tracks_parts = (
        tuple(
            InputTracksPart(
                source=source,
                entries=entries,
                cells=tracks_compositions(ds, variants) if cells is None else cells,
            )
            for source, entries, cells in zip(
                per_input_sources, per_input_entries, per_input_tracks, strict=True
            )
        )
        if joins_tracks
        else ()
    )
    joined_cells_over = (
        set(per_input_paths_all[0])
        if join is not None and per_input_paths_all
        else None
    )
    resolved = ResolvedScope(
        entries=shared_entries,
        # What was asked for, beside what it resolved to. An empty resolution
        # under an unset selector and one under a named group are different
        # states, and the entry set alone does not distinguish them.
        selector=selector,
        tracks_variants=variants,
        compositions=compositions,
        tracks_schemas={entry: schema.name for entry, schema in shared_schemas.items()},
        table_schemas=shared_schemas,
        tracks_cameras={
            entry: camera
            for entry, camera in tracks_cameras.items()
            if entry in shared_entries
        },
        track_spaces=frozenset(result_spaces) | table_spaces(shared_schemas.values()),
        input_track_spaces=tuple(
            table_spaces(shared_schemas.values()) if spaces is None else spaces
            for spaces in per_input_spaces
        ),
        input_tracks_compositions=(
            _joined_cells([part.cells for part in tracks_parts], joined_cells_over)
            if joins_tracks
            else None
        ),
        input_tracks_parts=tracks_parts,
        input_root_compositions=(
            _joined_cells(per_input_roots, joined_cells_over) if upstream_runs else None
        ),
        feature_inputs=tuple(feature_inputs),
        entries_left_out=entries_left_out,
        unknown_camera=unknown_camera,
        tables_missing=tuple(tables_missing),
    )

    # Neighbors are the adjacent members of a divided recording
    # (`mosaic.core.recording`). An undivided recording, whatever its group, has
    # one member and no prev/next, and adjacency does not cross from one
    # recording into another.
    #
    # Members come from the first input's universe, before the scope narrows it,
    # and are ordered by their recorded first frame, then by a natural sort on
    # their names. The resolvers above skip a sequence whose parquet is missing.
    # A name order alone would then make `seg3` and `seg5` adjacent across the
    # hole.
    #
    # A division of a store is placed by its media row, and its neighbor is the
    # division whose frames it continues (`adjacent`). A gap, a store boundary,
    # or a division that is refused or missing leaves the division before it
    # without a next neighbor.
    # A run that reads its series across a recording reads the tracks rows of
    # every input's continuous groups once, for the extents here and for the
    # members of the layout below.
    series = series and views is None
    member_rows = (
        None
        if views is not None
        else continuous_rows(
            ds,
            stacked_full_order if series else first_full_order,
            tracks_run_id,
            variants,
            upstream_runs,
        )
    )
    frame_extents = {} if member_rows is None else frame_extents_of(member_rows)
    neighbors = (
        {}
        if views is not None
        else neighbors_of_order(ds, first_full_order, frame_extents)
    )

    manifest: Manifest = {}
    for group, sequence in sorted(shared_entries):
        key = make_entry_key(group, sequence)
        specs: FileSpecs = []
        missing_inputs: list[int] = []
        # A rowless entry has no table to load, so it loads none.
        maps = [] if (group, sequence) in rowless else per_input_paths
        for position, path_map in enumerate(maps):
            if (group, sequence) in path_map:
                specs.append(path_map[(group, sequence)])
            else:
                missing_inputs.append(position)

        continuous = (group, sequence) in neighbors
        prev_entry, next_entry = neighbors.get((group, sequence), (None, None))

        prev_key, prev_specs = _neighbor_specs(
            prev_entry, per_input_paths_all, every_input=join is not None
        )
        next_key, next_specs = _neighbor_specs(
            next_entry, per_input_paths_all, every_input=join is not None
        )

        manifest[key] = ManifestEntry(
            file_specs=specs,
            prev_file_specs=prev_specs,
            prev_entry_key=prev_key,
            prev_entry=prev_entry,
            next_file_specs=next_specs,
            next_entry_key=next_key,
            next_entry=next_entry,
            entry_key=key,
            group=group,
            sequence=sequence,
            continuous=continuous,
            core_extent=frame_extents.get((group, sequence)),
            prev_extent=None if prev_entry is None else frame_extents.get(prev_entry),
            next_extent=None if next_entry is None else frame_extents.get(next_entry),
            projection=projection,
            missing_inputs=tuple(missing_inputs)
            if join is not None or views is not None
            else (),
        )

    if series:
        resolved.series_layout, resolved.series_files = _series_resolution(
            ds,
            member_rows,
            per_input_sources,
            per_input_paths_all,
            stacked_full_order,
            shared_entries,
            join_declared=join is not None,
        )

    _prepare_tables(ds, manifest, resolved)
    return manifest, resolved


def _prepare_tables(ds: Dataset, manifest: Manifest, resolved: ResolvedScope) -> None:
    """Prepare the tables of *manifest* and *resolved* that are converted when read.

    The entries, their neighbors and the series members share one read of the
    media facts, and a manifest of stored tables reads nothing.
    """
    tables: list[object] = [
        table
        for entry in manifest.values()
        for specs in (entry.file_specs, entry.prev_file_specs, entry.next_file_specs)
        if specs is not None
        for table, _ in specs
    ]
    tables.extend(
        table
        for member in resolved.series_files.values()
        for table, _ in member.file_specs
    )
    on_read = list(
        dict.fromkeys(table for table in tables if isinstance(table, ConvertedOnRead))
    )
    if not on_read:
        return
    prepared: dict[object, TableReference] = dict(
        zip(on_read, ds.prepared_tables(on_read), strict=True)
    )

    def with_plans(specs: FileSpecs) -> FileSpecs:
        return [(prepared.get(table, table), load_spec) for table, load_spec in specs]

    for entry in manifest.values():
        entry.file_specs = with_plans(entry.file_specs)
        if entry.prev_file_specs is not None:
            entry.prev_file_specs = with_plans(entry.prev_file_specs)
        if entry.next_file_specs is not None:
            entry.next_file_specs = with_plans(entry.next_file_specs)
    resolved.series_files = {
        key: replace(
            member,
            file_specs=tuple(
                (prepared.get(table, table), load_spec)
                for table, load_spec in member.file_specs
            ),
        )
        for key, member in resolved.series_files.items()
    }


def view_camera_refusal(ds: Dataset, views: CameraViews, selector: Scope) -> str | None:
    """Why a run over *views* refuses the camera of one of them, ``None`` when none.

    The refusal that :func:`build_manifest` raises for a run over *selector*, for a
    caller that names it before any run. A variant or a run that does not hold an
    entry of *selector* says nothing about that entry.

    Raises:
        FileNotFoundError: As :func:`_resolve_feature`, for a run whose output
            files are all gone.
    """
    if any(isinstance(view, str) for _, view in views.ordered()):
        try:
            _refuse_other_camera(ds, views, selector)
        except ValueError as error:
            return str(error)
        return None
    cameras: list[str] = []
    entries_per_view: list[Set[Entry]] = []
    runs: list[tuple[str, str]] = []
    for camera, view in views.ordered():
        if isinstance(view, str) or view.run_id is None:
            return None
        resolved = _resolve_feature(ds, view.feature, view.run_id, selector, "empty")
        cameras.append(camera)
        entries_per_view.append(resolved.entries)
        runs.append((view.feature, view.run_id))
    return _other_camera_of_runs(ds, cameras, entries_per_view, runs)


def _other_camera_of_runs(
    ds: Dataset,
    cameras: Sequence[str],
    entries_per_view: Sequence[Set[Entry]],
    runs: Sequence[tuple[str, str]],
) -> str | None:
    """Why a view over a run did not read the tracks of its camera alone.

    The tracks behind a run are followed through its data inputs
    (:meth:`~.index.DriftReads.run_cameras`), so the cameras that a fit it read
    was made from do not count.

    Args:
        ds: The dataset.
        cameras: The camera of each view, in camera order.
        entries_per_view: In camera order, the entries in scope that each run holds.
        runs: In camera order, each view's ``(storage, run_id)``.

    Returns:
        The refusal of the first run that read another camera, several cameras or a
        camera that nothing names for one of its entries, ``None`` when none did.
    """
    reads = DriftReads(ds)
    for camera, entries, (storage, run_id) in zip(
        cameras, entries_per_view, runs, strict=True
    ):
        supplied = reads.run_cameras(storage, run_id)
        for entry in sorted(entries):
            found = supplied.named.get(entry, set[str]())
            if found == {camera} and entry not in supplied.unknown:
                continue
            remedy = f"Name a run over the tracks of camera {camera!r} alone"
            if len(found) > 1:
                read = "mixed cameras"
            elif found and entry not in supplied.unknown:
                read = f"camera {next(iter(found))!r}"
            else:
                read = "unknown camera"
                remedy = _unknown_camera_remedy(camera, supplied.lost.get(entry))
            token = entry_token(*entry)
            return (
                f"view {camera!r} names run {run_id!r} of {storage!r}, which read "
                f"{read} for entry {token!r}, not camera {camera!r}. {remedy}"
            )
    return None


def _unknown_camera_remedy(camera: str, lost: tuple[str, str] | None) -> str:
    """What to do about a view over a run that read a camera nothing names.

    Such a run may have been made over the tracks of its camera alone: an input of
    it can be gone since, or its record can lack what is checked here.

    Args:
        camera: The camera of the view.
        lost: A run behind the view's run that is without a row of the entry, as
            ``(storage, run_id)``, ``None`` when no such run is known.
    """
    other = f"or name another run over camera {camera!r}"
    if lost is None:
        return (
            f"An input of the run may be gone, or its record may be older than what "
            f"is checked here. Run that input or this run again, {other}"
        )
    storage, run_id = lost
    return (
        f"Run {run_id!r} of {storage!r}, which was read for it, holds no row of the "
        f"entry. Run that input or this run again, {other}"
    )


def _refuse_other_camera(ds: Dataset, views: CameraViews, selector: Scope) -> None:
    """Refuse a variant of *views* whose rows in scope are not of its camera.

    A blank ``camera`` cell is filled from the row's source first.

    Raises:
        ValueError: As :func:`~.tracks_index.select_view_rows`.
    """
    rows = tracks_rows(ds)
    selected = _entry_selected(selector)
    rows = rows.loc[
        [
            selected((group, sequence))
            for group, sequence in zip(rows["group"], rows["sequence"], strict=True)
        ]
    ]
    reader = TracksCameras(ds)
    cameras = [reader.of(row) for row in index_records(rows)]
    _ = select_view_rows(rows.assign(camera=cameras), views)


def _left_out_of(
    per_input_entries: Sequence[Set[Entry]], shared_entries: Set[Entry]
) -> dict[Entry, tuple[int, ...]]:
    """Each entry of the union of *per_input_entries* outside *shared_entries*.

    Args:
        per_input_entries: The entries each input resolves under the scope, by
            declared position.
        shared_entries: The intersection that the run keeps.

    Returns:
        The left-out entries in sorted order, each with the positions of the
        inputs that lack it.
    """
    union = {entry for entries in per_input_entries for entry in entries}
    return {
        entry: tuple(
            position
            for position, entries in enumerate(per_input_entries)
            if entry not in entries
        )
        for entry in sorted(union - shared_entries)
    }


def _joined_cells(
    per_input: Sequence[Mapping[Entry, str]], over: Set[Entry] | None
) -> dict[Entry, str]:
    """The inputs' parts joined per entry, over the entries in *over* when it is given.

    Args:
        per_input: Each input's parts by entry, in declared input order.
        over: The entries to join, ``None`` for every entry that any input names.
    """
    if over is None:
        return join_input_cells(per_input)
    return join_input_cells(
        [
            {entry: cell for entry, cell in cells.items() if entry in over}
            for cells in per_input
        ]
    )


class StackedEntryOverlap(ValueError):
    """Two inputs of a stacking step both hold one entry."""


def _refuse_stacked_overlap(per_input_entries: list[set[tuple[str, str]]]) -> None:
    """Raise :class:`StackedEntryOverlap` when an entry is in more than one input.

    Args:
        per_input_entries: The entries each input resolves under the scope, by
            declared position.
    """
    held_by: dict[tuple[str, str], list[int]] = {}
    for position, entries in enumerate(per_input_entries):
        for entry in entries:
            held_by.setdefault(entry, []).append(position)
    repeated = sorted(entry for entry, held in held_by.items() if len(held) > 1)
    if not repeated:
        return
    shown = ", ".join(
        f"({group!r}, {sequence!r}) in inputs "
        + " and ".join(str(position) for position in held_by[(group, sequence)])
        for group, sequence in repeated[:3]
    )
    more = f" and {len(repeated) - 3} more" if len(repeated) > 3 else ""
    msg = (
        f"inputs that stack must hold disjoint entries, and {len(repeated)} "
        f"entries appear in more than one input: {shown}{more}. Scoring an "
        "entry twice would count it twice. Narrow the step's scope or give each "
        "input its own entries."
    )
    raise StackedEntryOverlap(msg)


def entries_by_variant(
    ds: Dataset, variants: Collection[str], entries: Collection[Entry]
) -> dict[str, list[Entry]]:
    """Return *entries* by the variant of *variants* that a run over them reads.

    For a run that records the variants it read and not which entry it read from
    each. The variants are named, so a row of unknown camera is read where no other
    row of its entry replaces it (:func:`prefer_known_rows`). An entry that none of
    the variants has a row of, here or through a link, is left out.

    Raises:
        AmbiguousTracksVariant: Two of the variants have a row of an entry.
    """
    asked = set(entries)
    rows = tracks_rows(ds)
    rows = rows.loc[
        [
            run_id in variants and (group, sequence) in asked
            for run_id, group, sequence in zip(
                rows["run_id"], rows["group"], rows["sequence"], strict=True
            )
        ]
    ]
    rows = select_variant_rows(prefer_known_rows(ds, rows))
    found: dict[str, list[Entry]] = {}
    for run_id, group, sequence in zip(
        rows["run_id"], rows["group"], rows["sequence"], strict=True
    ):
        found.setdefault(str(run_id), []).append((str(group), str(sequence)))
    return found


def continuous_rows(
    ds: Dataset,
    universe: Iterable[tuple[str, str]],
    tracks_run_id: str | None,
    tracks_variants: Iterable[str],
    upstream_runs: Iterable[tuple[str, str | None]],
) -> pd.DataFrame | None:
    """Return the tracks rows of the continuous-group members of *universe*.

    Only a continuous group's members have neighbors, and only their rows are
    read. Two variants of another entry do not refuse the read. A pinned
    *tracks_run_id* names the variant. Otherwise each member resolves among the
    variants that the inputs read: *tracks_variants* from a ``tracks`` input,
    and the variants each feature run of *upstream_runs* read, from its
    ``params.json``. A run whose variants are unknown leaves every variant in
    play.

    Returns:
        One row per member, or ``None`` when *universe* holds no continuous
        group's entry.

    Raises:
        ValueError: If a member has two labeled variants and neither the pin
            nor the inputs choose between them.
    """
    groups = {group for group, _ in universe if ds.recording_kind(group) == "divided"}
    if not groups:
        return None
    if tracks_run_id is not None:
        return read_variant_rows(ds, tracks_run_id, groups=groups)
    read = tracks_variants_read(ds, tracks_variants, upstream_runs)
    return read_variant_rows(ds, None, groups=groups, variants=read)


def neighbors_of_order(
    ds: Dataset, full_order: Iterable[Entry], frame_extents: FrameExtents
) -> dict[Entry, tuple[Entry | None, Entry | None]]:
    """Return the entries before and after each member of *full_order*.

    The one rule of ``overlap_frames`` neighbors, which :func:`build_manifest`
    and the drift reader both read: the recordings of *full_order* through the
    dataset's recording rule, ordered by the division facts and *frame_extents*
    (:func:`~.series_layout.recording_neighbors`).

    Args:
        ds: The dataset, which says which groups are continuous.
        full_order: The entries of the first input before any scope narrows
            them, or of every input for a stacked run.
        frame_extents: The recorded extent of each continuous member.
    """
    order = list(full_order)
    order_facts = {
        **facts_from_frame_extents(frame_extents),
        **ds.division_facts(order),
    }
    return recording_neighbors(
        ds.recordings(order, order_facts=order_facts), order_facts
    )


def series_layout_over(
    ds: Dataset,
    continuous: pd.DataFrame | None,
    entries: Iterable[Entry],
    inputs: Sequence[SeriesInput | None],
) -> SeriesLayout:
    """Lay out the recordings of *entries* and of the tracks rows *continuous*.

    The members of a divided recording are the entries that the tracks index
    holds for its group under the variants the inputs read (*continuous*), and
    the entries the inputs hold, so the first input's universe does not decide
    them (:func:`~.series_layout.series_layout`).

    Args:
        ds: The dataset, which says which groups are continuous.
        continuous: The tracks rows of the continuous groups of *entries*
            (:func:`continuous_rows`), ``None`` when it names none.
        entries: The entries every input holds.
        inputs: Per input in declared order, its upstream run's entries and
            asked scope, ``None`` for a ``tracks`` input.
    """
    members = set(entries)
    extents: FrameExtents = {}
    if continuous is not None:
        extents = frame_extents_of(continuous)
        members.update(
            (str(group), str(sequence))
            for group, sequence in zip(
                continuous["group"], continuous["sequence"], strict=True
            )
        )
    order_facts = {**facts_from_frame_extents(extents), **ds.division_facts(members)}
    return series_layout(
        ds.recordings(members, order_facts=order_facts), order_facts, inputs
    )


@dataclass(frozen=True, slots=True)
class _UnrecordedUpstream:
    """An upstream run whose ``params.json`` could not be read."""

    position: int
    source: tuple[str, str]
    reason: str
    held: frozenset[Entry]


def _refuse_unrecorded_upstreams(
    ds: Dataset,
    layout: SeriesLayout,
    run_entries: Collection[Entry],
    unrecorded: Sequence[_UnrecordedUpstream],
) -> None:
    """Raise when an upstream run without readable params lacks a member of *layout*.

    Without ``params.json`` the run cannot say which members it was asked for,
    and every member it lacks would read as an edge and cut the series short
    without notice. An upstream that holds every member needs no answer, and
    only the members of a divided recording that holds an entry of the run count:
    an undivided entry and a recording outside the run's scope are read by no
    series. A recording counts whole, because its parts depend on the very edges
    that the missing scope leaves unknown.

    Args:
        ds: The dataset, which says which recordings are divided.
        layout: The layout resolved with those runs read as asked for nothing.
        run_entries: The entries the run computes.
        unrecorded: Each upstream whose params could not be read.

    Raises:
        SeriesUpstreamUnrecorded: Naming each such upstream, its reason and the
            members it lacks.
    """
    read = {layout.recording_of(entry).key for entry in run_entries if entry in layout}
    members = [
        member.entry
        for recording in layout.recordings
        if recording.key in read and ds.recording_kind(recording.key.group) == "divided"
        for member in recording.members
    ]
    problems: list[str] = []
    for upstream in unrecorded:
        lacking = [entry for entry in members if entry not in upstream.held]
        if not lacking:
            continue
        shown = ", ".join(make_entry_key(*entry) for entry in lacking[:3])
        more = f" and {len(lacking) - 3} more" if len(lacking) > 3 else ""
        problems.append(
            f"input {upstream.position}, {upstream.source[0]!r} run "
            f"{upstream.source[1]!r}: {upstream.reason}, so it "
            f"cannot say which members it was asked for, and it holds no file for "
            f"{len(lacking)} of the {len(members)} members: {shown}{more}"
        )
    if problems:
        msg = (
            "series: 'recording' needs each upstream run to record the entries it "
            "was asked for. " + "; ".join(problems) + ". Run the upstream step "
            'again so that it writes its params.json, or run this step under series: "entry".'
        )
        raise SeriesUpstreamUnrecorded(msg)


def _series_resolution(
    ds: Dataset,
    continuous: pd.DataFrame | None,
    sources: Sequence[tuple[str, str] | None],
    paths_all: Sequence[Mapping[Entry, tuple[TableReference, LoadSpec]]],
    universe: Iterable[Entry],
    run_entries: Collection[Entry],
    *,
    join_declared: bool,
) -> tuple[SeriesLayout, dict[Entry, SeriesMemberFiles[TableReference]]]:
    """Lay out the recordings that a run's inputs read, with each member's files.

    The members of a divided recording are the entries that the tracks index
    holds for its group under the variants the inputs read, so the first input's
    universe does not decide them. Each feature input's upstream run is read once
    for the entries it was asked for.

    Args:
        ds: The dataset whose run parameters to read.
        continuous: The tracks rows of the continuous groups of *universe*
            (:func:`continuous_rows`), ``None`` when it names none.
        sources: Per input, its upstream ``(storage, run_id)``, ``None`` for a
            ``tracks`` input.
        paths_all: Per input, the file of every entry it holds.
        universe: The entries whose recordings are laid out, which say which
            continuous groups are read.
        run_entries: The entries the run computes.
        join_declared: Whether the step declares its merge, which records each
            member's ``missing_inputs``.

    Returns:
        The layout and each member's files.

    Raises:
        SeriesUpstreamUnrecorded: If a feature input's upstream run has no
            readable ``params.json`` and lacks a member of the layout, so that
            the run cannot say whether it was asked for it.
    """
    from .inventory.params import read_linked_run_params

    inputs: list[SeriesInput | None] = []
    unrecorded: list[_UnrecordedUpstream] = []
    for position, (source, path_map_all) in enumerate(
        zip(sources, paths_all, strict=True)
    ):
        if source is None:
            inputs.append(None)
            continue
        read = read_linked_run_params(ds, *source) if source[1] else None
        params = None if read is None else read.params
        if read is not None and params is None:
            unrecorded.append(
                _UnrecordedUpstream(
                    position, source, read.finding, frozenset(path_map_all)
                )
            )
        inputs.append(SeriesInput.of_run(path_map_all, params))
    layout = series_layout_over(ds, continuous, universe, inputs)
    _refuse_unrecorded_upstreams(ds, layout, run_entries, unrecorded)
    files: dict[Entry, SeriesMemberFiles[TableReference]] = {}
    for recording in layout.recordings:
        for member in recording.members:
            held = [entry_map.get(member.entry) for entry_map in paths_all]
            files[member.entry] = SeriesMemberFiles(
                file_specs=tuple(spec for spec in held if spec is not None),
                missing_inputs=tuple(
                    position for position, spec in enumerate(held) if spec is None
                )
                if join_declared
                else (),
            )
    return layout, files


def tracks_variants_read(
    ds: Dataset,
    tracks_variants: Iterable[str],
    upstream_runs: Iterable[tuple[str, str | None]],
) -> set[str] | None:
    """Return the tracks variants that a step's inputs read, ``None`` if unknown.

    The union of *tracks_variants*, which a ``tracks`` input read, and the
    variants each feature run of *upstream_runs* read, from its ``params.json``.
    A run whose variants are unknown makes the answer unknown. An empty set
    names the unlabeled tables only.

    Args:
        ds: The dataset holding the upstream runs.
        tracks_variants: The variants a ``tracks`` input read.
        upstream_runs: The ``(storage, run_id)`` of each feature input. An
            unpinned ``run_id`` is the run :func:`_resolve_feature` reads.
    """
    read = set(tracks_variants)
    for storage, run_id in upstream_runs:
        upstream = upstream_tracks_variants(ds, storage, run_id)
        if upstream is None:
            return None
        read |= upstream
    return read


def upstream_tracks_variants(
    ds: Dataset, storage: str, run_id: str | None
) -> frozenset[str] | None:
    """Return the tracks variants a run of *storage* read, ``None`` if unknown.

    An unpinned *run_id* is the run :func:`_resolve_feature` reads. An empty set
    names the unlabeled tables, which a run records no variant for.
    """
    from .inventory.params import linked_run_params, run_tracks_variants

    if run_id is None:
        if not has_feature_index(ds, storage):
            return frozenset()
        run_id = _leaf_run_of(ds, storage)
    return run_tracks_variants(ds, storage, run_id, read_params=linked_run_params(ds))


def _neighbor_specs(
    neighbor: tuple[str, str] | None,
    per_input_paths_all: list[dict[tuple[str, str], tuple[TableReference, LoadSpec]]],
    *,
    every_input: bool,
) -> tuple[str | None, FileSpecs | None]:
    """A neighbor's entry key and the files of the inputs that hold it.

    Under *every_input*, a declared step, the files are given only when every
    input holds the neighbor: a merge reads its files by declared position, and
    the files of the inputs that hold it would sit at the wrong ones.
    """
    if neighbor is None:
        return None, None
    held = [neighbor in path_map_all for path_map_all in per_input_paths_all]
    if every_input and not all(held):
        return make_entry_key(neighbor[0], neighbor[1]), None
    collected: FileSpecs = [
        path_map_all[neighbor]
        for path_map_all in per_input_paths_all
        if neighbor in path_map_all
    ]
    return make_entry_key(neighbor[0], neighbor[1]), collected or None


class OverlapUnsupported(ValueError):
    """``overlap_frames > 0`` was asked of a continuous group that cannot support it.

    Raised when an entry of a continuous group, or a neighbor it reads, records
    no frame extent, or when two neighboring extents share frame numbers. Each
    case would otherwise measure the context window in rows or trim the output
    against a frame axis that several sequences share. It is a ``ValueError``
    because the request is wrong, not the state of the world.
    """


def _describe(entry: str, extent: tuple[int, int] | None) -> str:
    """One entry and its frame range, for a refusal a reader can act on."""
    if extent is None:
        return f"{entry} (frame range not recorded)"
    return f"{entry} (frames {extent[0]}-{extent[1]})"


def verify_overlap_supported(manifest: Manifest, overlap_frames: int) -> None:
    """Refuse *manifest* if its continuous groups cannot be read across a boundary.

    Checked once over the whole manifest before any entry is computed. A run
    that cannot do what was asked then fails before it writes half its outputs.

    An entry outside a continuous group has no neighbors (:func:`build_manifest`)
    and reads only its own frames. It is not checked. Every entry of a
    continuous group must pass two checks:

    - **It and each neighbor it reads record a frame extent.** Without one there
      is no way to know which neighbor comes first, or whether the axis is shared.
    - **The extents are disjoint and increase across each boundary.** Sequences
      that restart their numbering, which is what every mosaic converter writes,
      do not form one axis. Concatenating them hands ``apply`` three rows for
      frame 7, and every feature that sorts or groups by frame then interleaves
      or merges three recordings. No trim can repair numbers computed from that.

    The message of a failed check names both sequences and both ranges.

    Raises:
        OverlapUnsupported: An entry of a continuous group fails a check.
        RuntimeError: An entry outside a continuous group names a neighbor,
            which :func:`build_manifest` does not produce.
    """
    if overlap_frames <= 0:
        return
    for entry in manifest.values():
        if not entry.continuous:
            if entry.prev_entry_key is not None or entry.next_entry_key is not None:
                msg = (
                    f"{entry.entry_key} is outside a continuous group but names "
                    f"a neighbor ({entry.prev_entry_key!r} before, "
                    f"{entry.next_entry_key!r} after). The manifest is "
                    f"inconsistent."
                )
                raise RuntimeError(msg)
            continue
        if entry.core_extent is None:
            msg = (
                f"overlap_frames={overlap_frames} but {entry.entry_key} records "
                f"no frame range, so mosaic cannot tell which sequences neighbor "
                f"it in time. Re-run the conversion, or measure the existing "
                f"tables, so the tracks index records each entry's frame extent."
            )
            raise OverlapUnsupported(msg)
        core = entry.core_extent
        for side, key, extent in (
            ("precedes", entry.prev_entry_key, entry.prev_extent),
            ("follows", entry.next_entry_key, entry.next_extent),
        ):
            if key is None:
                continue
            if extent is None:
                msg = (
                    f"overlap_frames={overlap_frames} but {key}, which {side} "
                    f"{entry.entry_key}, records no frame range. Every sequence a "
                    f"continuous group reads across has to record one."
                )
                raise OverlapUnsupported(msg)
            before, after = (extent, core) if side == "precedes" else (core, extent)
            if before[1] >= after[0]:
                msg = (
                    f"overlap_frames={overlap_frames} needs one frame axis across "
                    f"group {entry.group!r}, but "
                    f"{_describe(entry.entry_key, core)} and "
                    f"{_describe(key, extent)} overlap. Sequences of a continuous "
                    f"group have to be numbered across the whole recording, not "
                    f"restarted at zero for each -- otherwise the same frame "
                    f"number names a different moment in each of them."
                )
                raise OverlapUnsupported(msg)


@dataclass(frozen=True, slots=True)
class _TracksTable:
    """One tracks-index row whose table exists."""

    entry: tuple[str, str]
    table: TableReference
    schema: TableSchema
    variant: str
    camera: str


def _tables_on_disk(
    ds: Dataset, df: pd.DataFrame
) -> tuple[list[_TracksTable], list[tuple[Entry, Path]]]:
    """Split the rows of *df* into the tables that exist and those without a file.

    The second list holds the entry and the path of each row that names no file.
    """
    tables: list[_TracksTable] = []
    missing: list[tuple[Entry, Path]] = []
    # The columns are read straight off the row rather than through ``.get``: the
    # reader projects onto the typed schema, so each is always present and an index
    # predating one carries "" rather than lacking it.
    rows = index_records(df)
    reader = TracksCameras(ds)
    cameras = [reader.of(row) for row in rows]
    for row, table, camera in zip(rows, row_tables(ds, rows), cameras, strict=True):
        if not table.exists():
            missing.append(((row["group"], row["sequence"]), table.path))
            continue
        tables.append(
            _TracksTable(
                entry=(row["group"], row["sequence"]),
                table=table,
                schema=recorded_schema(row),
                variant=row["run_id"],
                camera=camera,
            )
        )
    return tables, missing


def _rowless_entries(
    ds: Dataset,
    per_input_entries: Sequence[set[Entry]],
    per_input_sources: Sequence[tuple[str, str] | None],
    variants: Sequence[str],
    selector: Scope,
    *,
    stack: bool,
) -> set[Entry]:
    """The selected entries that every input holds no rows of, though one lacks them.

    A feature input writes nothing for an entry whose own inputs hold no rows, so
    the intersection of the inputs would drop it, and the run's scope and
    identifier with it. Such an entry is one that an upstream run was asked for
    and owes nothing (:meth:`~.index.DriftReads.owes_nothing`), while each other
    input holds zero rows of it too.

    Under *stack* each input answers for its own entries, so the entries here are
    those no input holds a table of, and that each input asked for one owes nothing.

    Args:
        ds: The dataset.
        per_input_entries: The selected entries each input holds, in input order.
        per_input_sources: The ``(storage, run_id)`` of each feature input, and
            ``None`` for ``tracks``.
        variants: The tracks variants a ``tracks`` input reads.
        selector: The run's scope.
        stack: Whether the inputs are runs over disjoint entries.
    """
    reads = DriftReads(ds)
    asked: set[Entry] = set()
    for source in per_input_sources:
        if source is None:
            continue
        params = reads.upstream_params(*source)
        if params is not None:
            asked |= params.asked_scope()
    if not asked:
        return set()
    held = set[Entry]().union(*per_input_entries)
    selected = _entry_selected(selector)
    sources: list[InputSource] = [
        "tracks" if source is None else source for source in per_input_sources
    ]
    return {
        entry
        for entry in asked | held
        if selected(entry)
        and (
            entry not in held
            if stack
            else not all(entry in entries for entries in per_input_entries)
        )
        and reads.inputs_hold_no_rows(sources, set(variants), entry, stacked=stack)
    }


def _entry_selected(selector: Scope) -> Callable[[tuple[str, str]], bool]:
    """Return a test of whether *selector* covers an entry.

    Each test is against ``None`` and never against emptiness. A selector that
    lists nothing names nothing, the rule every other narrowing follows, from
    ``IndexCSV.read`` to ``narrow_target``. The entry pairs are built once, not
    for each entry tested.
    """
    pairs = selector.entry_pairs

    def selected(entry: tuple[str, str]) -> bool:
        group, sequence = entry
        if selector.groups is not None and group not in selector.groups:
            return False
        if selector.sequences is not None and sequence not in selector.sequences:
            return False
        return pairs is None or entry in pairs

    return selected


def _resolve_tracks(
    ds: Dataset,
    run_id: str | None,
    scope: Scope | None = None,
    on_missing_run: MissingRunPolicy = "raise",
) -> ResolvedInput:
    """Resolve track entries and paths from the tracks rows of *ds* and its links.

    ``run_id`` names one tracks *variant*. It takes ``_resolve_feature``'s
    second-positional slot, and mirrors it -- with one deliberate difference:

    **``None`` means "whichever variant each entry has", not "the latest run".**
    For a feature, "latest" is well defined because one feature run covers the
    scope it was given. A tracks index is not like that: a mixed dataset carries
    different variants on different entries -- some converted, some tracked, some
    inferred -- so "latest" would silently collapse the universe to whichever
    recipe was written last, and would erase every adopted legacy row (whose
    ``run_id`` is honestly empty) the moment one new row appeared.

    That stays well defined once an entry can carry two rows because
    :func:`~mosaic.core.pipeline.tracks_index.select_variant_rows` decides per
    entry rather than per index: an unlabelled row loses to a labelled one, and
    two genuinely different recipes for one entry raise rather than guess. So
    ``None`` is legal on every dataset except the one where it has no answer.

    Unlike ``_resolve_feature`` this does not raise when *every* output resolves
    missing. An empty tracks manifest is a legitimate cold-start state that
    ``_read_track_universe``'s glob fallback and ``Dataset.load_tracks``'s
    auto-convert both depend on; it warns instead.

    **``tracks_variants`` is collected before the narrowing, not after.** It is
    the set of recipes behind every entry this dataset resolves, not behind the
    subset this call happens to want, and that distinction is what keeps it out
    of trouble: it feeds the feature identifier, and a scope-free feature must
    get one identifier for every scope. Were it scoped, ``run_feature(ds, f)``,
    ``run_feature(ds, f, scope=Scope(sequences=["a"]))`` and the same with
    ``["b"]`` would mint three identifiers for one computation on a mixed
    dataset, and ``Pipeline.clean``
    -- whose keep set is the identifiers it predicted -- would delete two of
    them. Rows whose ``run_id`` is empty contribute nothing, so a dataset that
    predates variants yields an empty tuple and hashes exactly as it always has.
    """
    selector = scope if scope is not None else Scope()
    rows = tracks_rows(ds)
    unread: dict[Entry, tuple[str, ...]] = {}
    if run_id is None:
        rows, unread = unpinned_read(ds, rows)
    df = select_variant_rows(rows, run_id)
    if run_id is not None and df.empty:
        if on_missing_run == "raise":
            msg = f"No tracks rows for run_id {run_id!r} in {tracks_index_path(ds)}"
            raise FileNotFoundError(msg)
        return ResolvedInput(set(), {}, [], {})

    # Build full (unscoped) path map and order.
    # One row per (group, sequence) is guaranteed by select_variant_rows, which
    # is where the choice between two variants of one entry is made -- or
    # refused. This loop therefore still cannot see two rows for one entry, and
    # the resolver keeps its single-answer shape whatever the index holds.
    path_map_all: dict[tuple[str, str], tuple[TableReference, LoadSpec]] = {}
    all_entries: list[tuple[str, str]] = []
    resolved_variants: set[str] = set()
    schema_by_entry: dict[tuple[str, str], TableSchema] = {}
    camera_by_entry: dict[tuple[str, str], str] = {}
    tables, missing = _tables_on_disk(ds, df)
    for table in tables:
        path_map_all[table.entry] = (table.table, ParquetLoadSpec())
        all_entries.append(table.entry)
        schema_by_entry[table.entry] = table.schema
        camera_by_entry[table.entry] = table.camera
        # Collected here, off the *unscoped* rows, and deliberately not below
        # in the narrowing loop -- see the note in the docstring.
        if table.variant:
            resolved_variants.add(table.variant)

    if missing and not all_entries:
        print(
            f"[manifest] all {len(missing)} tracks row(s) resolve to missing "
            f"files; first: {missing[0][1]}. A moved or synced dataset needs "
            "ds.make_portable() / ds.rewrite_index_paths().",
            file=sys.stderr,
        )

    # Sort by (group, sequence) for stable ordering
    full_order = sorted(set(all_entries))

    # Filter for scoped subset.
    scoped: set[tuple[str, str]] = set()
    path_map: dict[tuple[str, str], tuple[TableReference, LoadSpec]] = {}
    selected = _entry_selected(selector)
    for entry, spec in path_map_all.items():
        if selected(entry):
            scoped.add(entry)
            path_map[entry] = spec

    _refuse_mixed_schemas((entry, schema_by_entry[entry]) for entry in scoped)

    return ResolvedInput(
        scoped,
        path_map,
        full_order,
        path_map_all,
        tuple(sorted(resolved_variants)),
        {entry: schema_by_entry[entry] for entry in scoped},
        {entry: camera_by_entry[entry] for entry in scoped},
        {entry: variants for entry, variants in unread.items() if selected(entry)},
        tables_missing=tuple(
            sorted(
                path
                for entry, path in missing
                if selected(entry) and entry not in scoped
            )
        ),
    )


def tracks_variants_for(
    ds: Dataset, tracks_run_id: str | None = None
) -> tuple[str, ...]:
    """Which tracks recipes this dataset's tables answer to under *tracks_run_id*.

    The ``_tracks`` term of a run identifier, asked without building a manifest.
    A planner needs exactly this and nothing else a manifest carries: it is
    hashing what a run *would* read, and the paths it would read them from are
    not part of the answer.

    It goes through the resolver rather than reading the index itself, because
    which rows count is a rule with two halves that must not drift -- a variant
    is collected before the scope narrowing, and only from rows whose table
    exists. A second reader would eventually disagree with the first, and the way
    it would show is a hash that moved without the data moving.
    """
    return _resolve_tracks(ds, tracks_run_id, None, "empty").tracks_variants


def tracks_table_columns(
    ds: Dataset, tracks_run_id: str | None, scope: Scope
) -> dict[tuple[str, str], tuple[str, ...]]:
    """The column names of each tracks table that *scope* resolves to.

    Read from each parquet's footer and not its data. The resolver chooses the
    table of each entry, as it does for a run. An entry without a table is left
    out, and so is a table whose footer does not parse.

    Args:
        ds: The dataset whose tracks rows, with those of its links, to read.
        tracks_run_id: Which variant to resolve, or ``None`` for whichever each
            entry has. A variant without rows yet does not resolve a table.
        scope: The entries to read.
    """
    resolved = _resolve_tracks(ds, tracks_run_id, scope, "empty")
    found: dict[tuple[str, str], tuple[str, ...]] = {}
    for entry, (table, _) in sorted(resolved.path_map.items()):
        names = table.column_names()
        if names is not None:
            found[entry] = names
    return found


def tracks_table_schemas(
    ds: Dataset, tracks_run_id: str | None, scope: Scope
) -> dict[tuple[str, str], TableSchema]:
    """What each tracks table that *scope* resolves to records of its schema.

    The resolver chooses the table of each entry, as it does for a run and for
    :func:`tracks_table_columns`. An entry without a table on disk is left out.

    Args:
        ds: The dataset whose tracks rows, with those of its links, to read.
        tracks_run_id: Which variant to resolve, or ``None`` for whichever each
            entry has. A variant without rows yet resolves no table.
        scope: The entries to read.

    Raises:
        AmbiguousTracksVariant: *tracks_run_id* is ``None`` and an entry of
            *scope* holds two variants.
        ValueError: The tables are of mixed schema families.
    """
    resolved = _resolve_tracks(ds, tracks_run_id, scope, "empty")
    return dict(sorted(resolved.tracks_schemas.items()))


class MixedTrackSchemas(ValueError):
    """Tracks tables of incompatible schema families are read as one."""


def refuse_mixed_track_schemas(
    ds: Dataset,
    *,
    tracks_run_id: str | None = None,
    scope: Scope | None = None,
    view_variants: Sequence[str] = (),
) -> None:
    """Raise if this scope holds tracks tables of incompatible schemas.

    The same question ``build_manifest`` asks on its way to loading, asked on its
    own so a caller can refuse *before* doing work rather than partway through
    it. It reads rows through what the resolver reads them through, because a
    second rule would eventually disagree with the first about which rows count,
    and the disagreement would show as a run that loaded a mixture the check said
    was fine.

    **It asks about families and never chooses a variant.** Given no
    *tracks_run_id*, every candidate variant of an entry counts, so two families
    on one entry raise, whichever one a reader would have named. A caller whose
    reader has named its variant passes it and asks that variant alone.

    Args:
        ds: The dataset whose tracks rows, with those of its links, to read.
        tracks_run_id: Which variant to check, or ``None`` for every candidate of
            each entry.
        scope: What to check, or ``None`` for everything.
        view_variants: The variants of the views of a feature over several
            cameras, checked together in place of *tracks_run_id*.

    Raises:
        MixedTrackSchemas: Naming the families and a sample of the entries in
            each.
    """
    selector = scope if scope is not None else Scope()
    rows = tracks_rows(ds)
    if tracks_run_id is None and not view_variants:
        rows = unpinned_candidates(ds, rows, warn=False)
    tables = [
        table
        for run_id in view_variants or (tracks_run_id,)
        for table in _tables_on_disk(ds, variant_candidate_rows(rows, run_id))[0]
    ]
    selected = _entry_selected(selector)
    _refuse_mixed_schemas(
        (table.entry, table.schema) for table in tables if selected(table.entry)
    )


def _refuse_mixed_schemas(
    tables: Iterable[tuple[tuple[str, str], TableSchema]],
) -> None:
    """Refuse *tables*, ``(entry, recorded schema)`` pairs, of incompatible schemas.

    A table of a schema that is not registered takes the family of its recorded
    base (:func:`~mosaic.core.schema.table_family`), and a table whose record
    disagrees with its registered schema is refused.

    ``select_variant_rows`` refuses two variants for **one entry**, and blesses
    different entries carrying different variants -- which is right, because a
    mixed dataset of converted and tracked entries is ordinary. What it cannot
    see is that those variants may mean different *things*: a ``trex_v1`` table
    is centimetres with ``X`` at the head, a ``mosaic_v1`` table is pixels with
    ``X`` at the body centre. Reading both into one feature run silently
    compares the two, and every number that comes out is wrong by a factor
    nobody recorded.

    Scoped rather than dataset-wide on purpose. A migration converts entries a
    batch at a time, and refusing on the whole index would make the dataset
    unusable from the first reconverted entry until the last. What must not
    happen is one *run* spanning both, and that is exactly what this asks.

    The check is on the schema *family* -- the root of the ``extends`` chain --
    so ``mosaic_v1`` and ``trex_v2`` mix freely: a feature reading what
    ``mosaic_v1`` guarantees gets the same meaning from either.

    **An unrecorded schema is read as the legacy one, never as a family of its
    own.** Every row with an empty cell was written before the column existed,
    and the only schema that existed then was ``trex_v1`` -- so it *is* that,
    and pairing the two is not a mixture. Counting blank as its own family
    instead would fire on every dataset converted before this column, which is
    the trap ``select_variant_rows`` documents for an unlabelled ``run_id``:
    the ambiguity is with the historical default, not between two recipes. A
    blank beside a ``mosaic_v1`` row still refuses, which is the case that
    matters -- one is centimetres and the other pixels.
    """
    families: dict[str, set[tuple[str, str]]] = {}
    known: dict[TableSchema, str] = {}
    for entry, recorded in tables:
        if recorded not in known:
            try:
                known[recorded] = table_family(recorded)
            except TrackSchemaRecordError as exc:
                msg = f"Entry {make_entry_key(*entry)}: {exc}"
                raise MixedTrackSchemas(msg) from exc
        families.setdefault(known[recorded], set()).add(entry)
    if len(families) < 2:
        return

    def describe(family: str) -> str:
        entries = sorted(families[family])
        shown = ", ".join(make_entry_key(g, s) for g, s in entries[:3])
        more = f" (+{len(entries) - 3} more)" if len(entries) > 3 else ""
        name = family or "<unrecorded>"
        return f"  {name}: {shown}{more}"

    listing = "\n".join(describe(family) for family in sorted(families))
    remedies = "".join(
        f"\n{uninstalled_schema_remedy(family)}"
        for family in sorted(families)
        if get_track_schema(family) is None
    )
    raise MixedTrackSchemas(
        "This scope resolves tracks tables of incompatible schemas, which do not "
        "mean the same thing and must not be read together:\n"
        f"{listing}\n"
        f"A row with no recorded schema is read as {LEGACY_SCHEMA!r}, the only one "
        "there was before the column existed. Reconvert the odd entries out, or "
        "narrow the scope with a Scope naming groups, sequences or entries "
        f"until one run reads one schema.{remedies}"
    )


def _result_table(ds: Dataset, row: pd.Series) -> StoredTable:
    """The reference to the table that a feature index row names."""
    return StoredTable(ds.resolve_path(row["abs_path"]))


def _resolve_feature(
    ds: Dataset,
    feature_name: str,
    run_id: str | None,
    scope: Scope | None = None,
    on_missing_run: MissingRunPolicy = "raise",
) -> ResolvedInput:
    """Resolve feature result entries and paths from the feature index rows of *ds* and its links.

    Leaves ``tracks_variants`` empty: a feature input's identity is the upstream
    ``run_id``, which ``resolve_references`` has already pinned into ``Inputs``
    where the digest reads it.

    ``on_missing_run`` governs an input that names no stored run: an empty
    name, a name with no index, pinned or not, and a pinned run that the index
    does not hold. It is ``"raise"`` for execution -- consuming a run that is
    not there is a wrong answer, and an empty manifest would turn it into a
    silent no-op. A name with no index raises :class:`UnrunFeatureInput`. It is
    ``"empty"`` for the chain runner's prediction, which asks what a step's
    identifier *would* be and therefore names runs that do not exist yet: after
    any params change the upstream index holds only the previous run, which is
    an ordinary state rather than a failure.
    """
    selector = scope if scope is not None else Scope()
    if not feature_name or not has_feature_index(ds, feature_name):
        if run_id is not None and reads_as_holding_no_entry(ds, feature_name, run_id):
            return ResolvedInput(set(), {}, [], {}, run_id=run_id)
        if on_missing_run == "raise":
            if run_id is not None and (
                refusal := run_without_rows(ds, feature_name, run_id)
            ):
                raise refusal
            raise unrun_feature_input(ds, feature_name)
        return ResolvedInput(set(), {}, [], {})

    if run_id is None:
        # Unreachable from run_feature and from the chain runner: both call
        # resolve.resolve_references first, so `item.run_id` arrives concrete.
        # Kept for direct callers of the public `build_manifest`.
        #
        # **The leaf of the chain, not the newest run.** Sorting on the
        # `finished_at` / `started_at` strings is wall-clock ordering, and not
        # reproducible across a synced dataset: two machines that ran the same
        # work in a different order disagree about which table is current. The
        # leaf is a property of the data instead, and two leaves refuse rather
        # than tiebreak. A dataset with a single chain per feature is unaffected,
        # which is every dataset that has only ever run one recipe.
        run_id = _leaf_run_of(ds, feature_name)

    # Read full (unscoped) index for all entries. Resolve each stored path
    # through the dataset (relative -> root; remap for relocated absolutes) and
    # check existence there -- mirroring _resolve_tracks -- rather than trusting
    # the raw string via IndexCSV's naive validate_paths (which false-fails on a
    # moved/synced dataset whose index carries another machine's paths).
    try:
        df_all = feature_run_rows(ds, feature_name, run_id, filter_ext=".parquet")
    except FileNotFoundError:
        if reads_as_holding_no_entry(ds, feature_name, run_id):
            return ResolvedInput(set(), {}, [], {}, run_id=run_id)
        if on_missing_run == "raise":
            if refusal := run_without_rows(ds, feature_name, run_id):
                raise refusal
            raise
        # The scoped read below filters on the same run_id, so it would fail
        # identically; there is nothing left to resolve.
        return ResolvedInput(set(), {}, [], {})
    path_map_all: dict[tuple[str, str], tuple[TableReference, LoadSpec]] = {}
    all_entries: list[tuple[str, str]] = []
    missing_all: list[Path] = []
    tracks_read: dict[tuple[str, str], str] = {}
    roots_read: dict[Entry, str] = {}
    for _, row in df_all.iterrows():
        entry = (row["group"], row["sequence"])
        table = _result_table(ds, row)
        if not table.exists():
            missing_all.append(table.path)
            continue
        path_map_all[entry] = (table, ParquetLoadSpec())
        all_entries.append(entry)
        tracks_read[entry] = text_cell(row.get("consumed_tracks_composition"))
        roots_read[entry] = input_part(
            text_cell(row.get("consumed_composition")),
            text_cell(row.get("consumed_input_composition")),
            text_cell(row.get("consumed_model_state")),
            text_cell(row.get("consumed_summary_join")),
            text_cell(row.get("consumed_media_scale")),
            text_cell(row.get("consumed_param_runs")),
        )

    if missing_all and not all_entries:
        # Every output resolved missing: dataset moved / non-portable paths.
        # Fail loudly and actionably instead of computing over an empty scope.
        raise missing_outputs_error(feature_name, run_id, missing_all, len(df_all))
    if missing_all:
        # Partial: skip the missing entries. In a Pipeline the upstream step's
        # completeness check reports it not-cached and recomputes them.
        print(
            f"[manifest] feature {feature_name!r} run {run_id!r}: "
            f"{len(missing_all)} of {len(df_all)} output(s) missing; skipping "
            f"(will be recomputed upstream).",
            file=sys.stderr,
        )

    full_order = sorted(set(all_entries))

    # Read scoped subset (same resolve-then-skip policy).
    df = filter_index_rows(df_all, scope=selector)

    scoped: set[tuple[str, str]] = set()
    path_map: dict[tuple[str, str], tuple[TableReference, LoadSpec]] = {}
    absent: list[tuple[Entry, Path]] = []
    for _, row in df.iterrows():
        entry = (row["group"], row["sequence"])
        table = _result_table(ds, row)
        if not table.exists():
            absent.append((entry, table.path))
            continue
        scoped.add(entry)
        path_map[entry] = (table, ParquetLoadSpec())

    return ResolvedInput(
        scoped,
        path_map,
        full_order,
        path_map_all,
        tracks_compositions=tracks_read,
        root_compositions=roots_read,
        run_id=run_id,
        tables_missing=tuple(
            sorted(path for entry, path in absent if entry not in scoped)
        ),
    )


def _neighboring_entry_input(
    file_specs: FileSpecs | None,
    entry_key: str | None,
    filter_factory: FilterFactory | None,
    *,
    expands_individuals: bool,
    projection: ColumnProjection | None,
    join: InputJoin | None,
) -> pd.DataFrame | None:
    """The input of a neighboring entry under its own filters, ``None`` for none.

    The filters come from *filter_factory* for the neighboring entry's key, and
    only when the entry has files.
    """
    if file_specs is None:
        return None
    filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]] = ()
    if filter_factory is not None and entry_key is not None:
        filters = filter_factory(entry_key)
    return load_neighbor(
        file_specs,
        filters,
        expands_individuals=expands_individuals,
        projection=projection,
        join=join,
    )


def print_progress(label: str, done: int, total: int, interval: int = 10) -> None:
    """Print ``[<label>] Processed <done>/<total> sequences`` to standard error.

    The line is printed every *interval* entries and at the last one, and never
    without a *label*.
    """
    if label and (done % interval == 0 or done == total):
        print(f"[{label}] Processed {done}/{total} sequences", file=sys.stderr)


def skip_rows_missing(entry_key: str, exc: EntryRowsMissing) -> None:
    """An ``on_rows_missing`` that skips the entry, for a read beside the apply loop.

    A fit's input stream and a verification read the entries that the apply
    loop reads, and the apply loop records the lost entry.
    """
    del entry_key, exc


@overload
def iter_manifest(
    manifest: Manifest,
    *,
    filter_factory: FilterFactory | None = None,
    overlap_frames: None = None,
    progress_label: str = "",
    progress_interval: int = 10,
    cross_join: bool = False,
    expands_individuals: bool = False,
    on_rows_missing: Callable[[str, EntryRowsMissing], None] | None = None,
    on_unmatched: Callable[[str, tuple[UnmatchedRows, ...]], None] | None = None,
    before_load: Callable[[str], None] | None = None,
    join: InputJoin | None = None,
    on_source_failed: Callable[[str, SourceReadFailed], None] | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]: ...


@overload
def iter_manifest(
    manifest: Manifest,
    *,
    filter_factory: FilterFactory | None = None,
    overlap_frames: int,
    progress_label: str = "",
    progress_interval: int = 10,
    cross_join: bool = False,
    expands_individuals: bool = False,
    on_rows_missing: Callable[[str, EntryRowsMissing], None] | None = None,
    on_unmatched: Callable[[str, tuple[UnmatchedRows, ...]], None] | None = None,
    before_load: Callable[[str], None] | None = None,
    join: InputJoin | None = None,
    on_source_failed: Callable[[str, SourceReadFailed], None] | None = None,
) -> Iterator[tuple[str, pd.DataFrame, CoreSelector]]: ...


def iter_manifest(
    manifest: Manifest,
    *,
    filter_factory: FilterFactory | None = None,
    overlap_frames: int | None = None,
    progress_label: str = "",
    progress_interval: int = 10,
    cross_join: bool = False,
    expands_individuals: bool = False,
    on_rows_missing: Callable[[str, EntryRowsMissing], None] | None = None,
    on_unmatched: Callable[[str, tuple[UnmatchedRows, ...]], None] | None = None,
    before_load: Callable[[str], None] | None = None,
    join: InputJoin | None = None,
    on_source_failed: Callable[[str, SourceReadFailed], None] | None = None,
) -> Iterator[tuple[str, pd.DataFrame] | tuple[str, pd.DataFrame, CoreSelector]]:
    """Iterate manifest entries, yielding data per sequence.

    When overlap_frames is None (default), yields (entry_key, df).
    When overlap_frames is an int, yields (entry_key, df, selector) -- see
    :class:`CoreSelector`, which names the rows of the *output* that belong to
    this entry.

    Call :func:`verify_overlap_supported` before iterating with
    ``overlap_frames > 0``. This does not re-check per entry: the selector's
    exactness rests on the segments not sharing frame numbers, and that is
    established once for the whole manifest rather than rediscovered here.

    *cross_join* passes the frame-only-merge escape down to the loader, for the one
    feature that declares it (``loading.CROSS_JOIN_FEATURES``).
    *expands_individuals* passes the widening of individual inputs onto pair
    rows down to the loader, for both the entry and its neighbors
    (``loading.expands_individuals``). An entry that loses rows its merge needs
    (:class:`~mosaic.core.pipeline.loading.EntryRowsMissing`, as when input 0
    then holds no pair rows, or an input that joins by the entry holds none) is
    handed to *on_rows_missing* and skipped, and raises without it.
    *before_load* is called with each entry's key before its table is read.

    *join* is the step's declared merge, for the entry and for its neighbors
    (:func:`build_manifest`). An entry that a later input lacks
    (``ManifestEntry.missing_inputs``) is refused as
    :class:`~mosaic.core.pipeline.loading.JoinedInputMissing`.

    *on_unmatched* is called with the key of an entry whose merge dropped rows and
    the records of the drops, once the entry's load returns, whether or not it
    gives rows. A load that raises reports none. A neighbor's load reports none.
    Without it the merge counts nothing.

    A table of the entry that is converted when it is read and cannot be
    (:class:`~mosaic.core.pipeline.converted_table.SourceReadFailed`) is handed
    to *on_source_failed* and the entry is skipped, and raises without it. A
    neighbor's raises.
    """
    n_entries = len(manifest)
    collector = PacedCollector()
    for i, (entry_key, entry) in enumerate(manifest.items()):
        # Build filters for this entry
        filters: Iterable[Callable[[pd.DataFrame], pd.DataFrame]] = ()
        if filter_factory is not None:
            filters = filter_factory(entry_key)

        # Load current segment
        if before_load is not None:
            before_load(entry_key)
        unmatched: list[UnmatchedRows] | None = None if on_unmatched is None else []
        try:
            df = load_entry_data(
                entry.file_specs,
                filters=filters,
                cross_join=cross_join,
                expands_individuals=expands_individuals,
                projection=entry.projection,
                join=join,
                unmatched=unmatched,
                missing_inputs=entry.missing_inputs,
            )
        except EntryRowsMissing as exc:
            if on_rows_missing is None:
                raise
            on_rows_missing(entry_key, exc)
            continue
        except SourceReadFailed as exc:
            if on_source_failed is None:
                raise
            on_source_failed(entry_key, exc)
            continue
        if on_unmatched is not None and unmatched:
            on_unmatched(entry_key, tuple(unmatched))
        if df is None:
            continue

        if overlap_frames is None:
            yield entry_key, df
        else:
            selector = core_selector(df, entry_key)
            if overlap_frames > 0:
                # Neighbors are loaded whole, with their own filters, and then
                # windowed by frame value.
                previous = _neighboring_entry_input(
                    entry.prev_file_specs,
                    entry.prev_entry_key,
                    filter_factory,
                    expands_individuals=expands_individuals,
                    projection=entry.projection,
                    join=join,
                )
                following = _neighboring_entry_input(
                    entry.next_file_specs,
                    entry.next_entry_key,
                    filter_factory,
                    expands_individuals=expands_individuals,
                    projection=entry.projection,
                    join=join,
                )
                df = with_neighbors(df, previous, following, overlap_frames)

            yield entry_key, df, selector

        collector.finished(int(df.memory_usage(index=True).sum()))
        del df
        release_arrow_memory()

        print_progress(progress_label, i + 1, n_entries, progress_interval)
