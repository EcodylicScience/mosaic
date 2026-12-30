"""The forward pass for feature runs.

A feature run is a directory ``features/<storage>/<run_id>/`` holding one parquet
per entry plus ``params.json`` and the ``.identity_scheme`` marker, with one index
row per entry all sharing ``run_id``. Re-addressing one means renaming the
directory to the new ``run_id``, refreshing the marker, and restamping every row's
``run_id`` and ``abs_path`` -- a metadata move, no recompute.

The run_id is recomputed by the one identity site, :func:`compute_run_id`, fed a
``Feature`` rebuilt from the recorded ``params.json`` and a ``ResolvedScope``
rebuilt from the same file's ``_scope`` and ``_resolved`` blocks.
Feature-to-feature upstreams are substituted through the shared remap first,
so a chain re-addresses in one bottom-up pass; the runs here are ordered so
an upstream lands before the downstream that reads it. A run over several
cameras names a run or a tracks variant for each, and both are substituted.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.helpers import text_cell
from mosaic.core.index_backup import backup_index
from mosaic.core.pipeline._loaders import LoadSpec, ParquetLoadSpec
from mosaic.core.pipeline.artifact_kinds import LinkedKind
from mosaic.core.pipeline._utils import (
    LabelRevisionTerm,
    ResolvedScope,
)
from mosaic.core.pipeline._views import feature_references, views_of
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.definitions.sidecar import DefinitionRef
from mosaic.core.pipeline.definitions.store import is_definition_slug
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.storage_names import feature_slug_of
from mosaic.core.pipeline.dataset_indexes import feature_storages
from mosaic.core.pipeline.inventory.params import (
    RunParams,
    RunParamsRead,
    BehaviorReadRecord,
    TagReadRecord,
    read_run_params,
)
from mosaic.core.pipeline.identity_scheme import (
    FEATURE_IDENTITY_SCHEME,
    read_identity_scheme,
    summary_join_pending,
    tag_term_over_values,
    write_identity_scheme,
)
from mosaic.core.pipeline.index import (
    LEGACY_SUMMARY_JOIN,
    feature_index,
    feature_index_path,
    feature_run_root,
    feature_run_roots,
)
from mosaic.core.pipeline.parquet_reader import ParquetUnreadable
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcilePass,
    ReconcileState,
    ReconcileStopped,
    Verdict,
    register_identity_reconciler,
)
from mosaic.core.pipeline.reconcile_cameras import tracks_terms
from mosaic.core.pipeline.rename_history import (
    RenameHistory,
    RenameHistoryUnreadable,
    read_rename_history,
)
from mosaic.core.pipeline.reconcile_moves import (
    MoveRecord,
    RunReading,
    RunReadings,
    VariantEntries,
    delete_move_record,
    drop_rows_of_deleted_target,
    move_record_path,
    pending_moves,
    readings_of_run,
    relocate_by_record,
    resume_recorded_moves,
    retract_move,
    variant_entries,
)
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.manifest import entries_by_variant
from mosaic.core.pipeline.loading import (
    CROSS_JOIN_FEATURES,
    entry_summary_join,
    expands_individuals,
)
from mosaic.core.pipeline.run import (
    build_output_path,
    build_run_params_payload,
    compute_run_id,
    input_manifest,
)
from mosaic.core.pipeline.rows_file import FeatureParams, IndexMutation
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.tracks_identity import read_tracks_variant, tracks_run_id
from mosaic.core.pipeline.types import Result
from mosaic.core.pipeline.verified_view import index_present
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.types import Feature


_HASH_LEN = 10
_HEX = frozenset("0123456789abcdef")


def _split_feature_run_id(run_id: str) -> tuple[str, str] | None:
    """Split ``<version>-<10-hex-digest>`` into ``(version, digest)``, or ``None``.

    ``compute_run_id`` builds ``f"{feature.version}-{params_hash}"`` with a
    10-hex-char digest, so the version is everything before the final ``-`` and the
    digest is the last ten characters. Keeping the recorded version is what makes a
    version bump a new recipe rather than a re-address of old bytes.
    """
    if len(run_id) < _HASH_LEN + 2 or run_id[-(_HASH_LEN + 1)] != "-":
        return None
    version, digest = run_id[: -(_HASH_LEN + 1)], run_id[-_HASH_LEN:]
    if not version or any(char not in _HEX for char in digest):
        return None
    return version, digest


def _feature_class(slug: str) -> type | None:
    """The feature class named *slug* in the ambient definition scope, or ``None``.

    The lookup :func:`~mosaic.core.pipeline.graph.resolve.feature_class_for_slug`
    performs, returning ``None`` for a class without an ``Inputs`` model: a run
    whose feature has been removed from the registry is one this pass reports as
    unresolvable and steps past, not one that aborts the sweep.

    Raises:
        ClassifiedError: *slug* names a definition that the scope refuses or
            cannot read.
    """
    from pydantic import BaseModel

    from mosaic.core.pipeline.graph.resolve import feature_class_for_slug

    cls = feature_class_for_slug(slug)
    inputs_cls = getattr(cls, "Inputs", None)
    if isinstance(inputs_cls, type) and issubclass(inputs_cls, BaseModel):
        return cls
    return None


def _missing_feature(slug: str, recorded: DefinitionRef | None) -> str:
    """Why *slug* names no class: no such registered feature, or no such version."""
    if recorded is None:
        from mosaic.core.pipeline.graph.resolve import unknown_feature_hint

        return f"feature {slug!r} is not in the registry. {unknown_feature_hint(slug)}"
    return (
        f"definition {recorded.name!r} version {recorded.digest[:12]} is not in "
        "this dataset's feature definitions"
    )


def _overlap_frames(params: RunParams | None) -> int:
    """The overlap a run recorded, defaulting to none.

    A file written before the key existed reads as 0, which is the right answer:
    the argument existed then, but the digest did not cover it, so a run that
    used it was addressed as though it had not. Such a run keeps the address it
    has, and a fresh identical invocation mints a new one -- the one-wrong-cache-
    miss migration this repository has taken before.
    """
    return 0 if params is None else int(params.overlap_frames)


@dataclass
class _RunRead:
    """Everything read off disk about one feature run, before it is recomputed."""

    storage_name: str
    slug: str
    run_id: str
    run_root: Path
    index_path: Path
    scheme: str
    feature: "Feature | None"
    build_error: str
    frame_start: int | None
    frame_end: int | None
    time_window: TimeWindow
    overlap_frames: int
    join: InputJoin | None
    entries: set[tuple[str, str]]
    # Written back by the restamp. The inventory measures the run against the
    # entries every invocation asked for.
    asked: set[tuple[str, str]]
    asked_all: bool
    compositions: dict[tuple[str, str], dict[str, str]]
    tracks_old: tuple[str, ...]
    labels_old: tuple[str, ...]
    labels_content: tuple[str, ...]
    label_revisions: tuple[LabelRevisionTerm, ...]
    records_resolutions: bool
    upstream_feature_runs: tuple[str, ...]
    # Carried, never re-derived: a re-address moves an artifact somebody else
    # produced, so the attempt and the toolkit version stay the ones recorded.
    execution_id: str
    mosaic_version: str
    # The tag revision the run read, as recorded.
    tag_read: TagReadRecord | None
    # What the run read of each behavior revision, as recorded.
    behavior_reads: tuple[BehaviorReadRecord, ...] = ()
    # The track space the run recorded for its output, carried like the version and
    # as written, so a space a later release names survives a restamp.
    output_space_record: str | None = None
    # Whether the document carried the key at all, so a restamp of a run that
    # predates the record leaves it out.
    states_output_space: bool = True
    # Whether the run reads camera views, a table of each entry for each camera.
    reads_views: bool = False
    # The scope rebuilt with upstreams substituted, filled by ``_classify`` and
    # read by ``_relocate`` to rewrite the run's recorded provenance so the next
    # pass reproduces its new identifier.
    scope: "ResolvedScope | None" = None
    # Set by ``_moves_of``: why the run cannot follow a move of its tracks, when some
    # of the rows that it read did not move or cannot be told.
    unfollowed: str = ""
    # Set by ``_summary_marks``: why the marker of the run is not raised, when the
    # inputs of an unmarked entry cannot be read.
    unread: str = ""
    # Set by ``_look_up_moved_inputs``: the new id of each input that moved in an
    # earlier pass, by ``(kind, storage, id)``, the storage of a label blank. These
    # are moves of this run's inputs alone, so they never enter ``state.remap``.
    moved_inputs: dict[tuple[ReconcileKey, str, str], str] = field(default_factory=dict)


def _recorded_scope(read: _RunRead) -> ResolvedScope:
    """The scope that a run recorded, its upstreams as they were."""
    return ResolvedScope(
        entries=set(read.entries),
        frame_start=read.frame_start,
        frame_end=read.frame_end,
        tracks_variants=tuple(sorted(set(read.tracks_old))),
        labels_variants=tuple(sorted(set(read.labels_old))),
        labels_content=read.labels_content,
        label_revisions=read.label_revisions,
        compositions=read.compositions,
    )


def _run_ids(ds: "Dataset", storage_name: str) -> list[str]:
    index_path = feature_index_path(ds, storage_name)
    if not index_present(index_path):
        return []
    frame = feature_index(index_path).read()
    return sorted({str(run_id) for run_id in frame["run_id"]})


def _covered(
    ds: "Dataset", storage_name: str, run_id: str, latest: set[tuple[str, str]]
) -> set[tuple[str, str]]:
    """The entries that a run read: those it has rows of, and those of *latest*.

    *latest* is the scope of its latest invocation, all that its record names. A run
    filled by several invocations has a row of every entry.
    """
    return latest | _rowed(ds, storage_name, run_id)


def _rowed(ds: "Dataset", storage_name: str, run_id: str) -> set[tuple[str, str]]:
    """The entries that a run has index rows of."""
    frame = feature_index(feature_index_path(ds, storage_name)).read(run_id=run_id)
    rows = zip(frame["group"], frame["sequence"], strict=True)
    return {(str(group), str(sequence)) for group, sequence in rows}


def _entries_judged(
    ds: "Dataset",
    storage_name: str,
    run_id: str,
    run_root: Path,
    latest: set[tuple[str, str]],
    *,
    views: bool,
) -> set[tuple[str, str]]:
    """The entries that tell which rows of a moved tracks variant a run read.

    These are the entries of :func:`_covered`, and a run over views leaves out
    those that it certainly lost: an entry with no index row of the run, no output
    in *run_root* and none in a linked root of the run. One camera that lacks an
    entry is enough to lose it, so such an entry says nothing about the others.
    While a link that provides features is unread, an output may be behind it, so
    none is left out, and a run that lost an entry can be reported for a recompute
    until the link is back. A run that lost every entry keeps them all.
    """
    covered = _covered(ds, storage_name, run_id, latest)
    if not views:
        return covered
    roots = (run_root, *feature_run_roots(ds, storage_name, run_id))
    if ds.unreachable_links("features"):
        return covered
    rowed = _rowed(ds, storage_name, run_id)
    kept = {
        entry
        for entry in covered
        if entry in rowed
        or any(build_output_path(*entry, root).exists() for root in roots)
    }
    return kept or covered


@dataclass(frozen=True, slots=True)
class _Recorded:
    """What a run read, as far as a tracks move asks.

    Attributes:
        named: The tracks variants that it records.
        entries: The entries that it read.
        views: Whether it reads camera views.
    """

    named: tuple[str, ...] = ()
    entries: set[tuple[str, str]] = field(default_factory=set)
    views: bool = False


def _recorded(
    ds: "Dataset", storage_name: str, run_id: str, run_root: Path | None = None
) -> _Recorded | None:
    """What a run read, ``None`` when its record is unreadable.

    A run with no record at all can never be relocated, and reads no variant. The
    record is read from *run_root*, by default the directory of *run_id*.
    """
    root = run_root or feature_run_root(ds, storage_name, run_id)
    read = read_run_params(root)
    if read.params is None:
        return None if read.state == "unreadable" else _Recorded()
    views = read.params.reads_views()
    entries = _entries_judged(
        ds, storage_name, run_id, root, read.params.entry_scope(), views=views
    )
    return _Recorded(read.params.variant_ids()[0], entries, views)


def _recorded_mid_move(
    ds: "Dataset", storage_name: str, run_id: str
) -> _Recorded | None:
    """What a run read whose own move is recorded and not finished.

    The move may have taken the directory to the new id already, while the index
    rows still name *run_id*, so the record is read where the directory is now.
    ``None`` when nothing there can be read.
    """
    roots = [feature_run_root(ds, storage_name, run_id)]
    roots.extend(
        ds.resolve_path(record.new_root)
        for record in pending_moves(ds.base_dir)
        if record.key == "features"
        and record.old_address == run_id
        and ds.resolve_path(record.index_path).parent.name == storage_name
    )
    found = [
        _recorded(ds, storage_name, run_id, root) for root in roots if root.is_dir()
    ]
    readable = [recorded for recorded in found if recorded is not None]
    if not readable or len(readable) != len(found):
        return None
    return _Recorded(
        tuple(dict.fromkeys(old for run in readable for old in run.named)),
        {entry for run in readable for entry in run.entries},
        any(run.views for run in readable),
    )


def runs_by_reading(ds: "Dataset", old: str, new: str) -> dict[RunReading, list[str]]:
    """The feature runs that name the tracks variant *old*, which moved to *new*.

    Args:
        ds: The dataset.
        old: The run id before the move.
        new: The run id after it.

    Returns:
        ``<storage>/<run id>`` of each such run whose record can be read, by
        which rows of *old* it read, for a move that an earlier pass finished.
    """
    variants = variant_entries(ds)
    runs: dict[RunReading, list[str]] = {
        "before": [],
        "later": [],
        "shared": [],
        "linked": [],
        "mixed": [],
        "source_moved": [],
        "unplaced": [],
        "undecided": [],
    }
    moves = {
        record.old_address: record.new_address
        for record in pending_moves(ds.base_dir)
        if record.key == "tracking"
    }
    moves[old] = new
    for storage_name in feature_storages(ds):
        for run_id in _run_ids(ds, storage_name):
            run = _recorded(ds, storage_name, run_id)
            if run is None or old not in run.named:
                continue
            named = {one: moves[one] for one in run.named if one in moves}
            readings = readings_of_run(
                ds,
                variants,
                run.named,
                run.entries,
                named,
                views=run.views,
                earlier=named,
            )
            runs[readings.by_move[old]].append(f"{storage_name}/{run_id}")
    return runs


@contextmanager
def _moves_of(
    ds: "Dataset",
    read: _RunRead,
    state: ReconcileState,
    variants: VariantEntries,
) -> Generator[dict[str, RunReading]]:
    """Hide from *state* each tracks move that is not of *read*.

    A run over a variant written again under the old id of a move is relocated
    only when it is from before the move, and one over rows of a linked dataset
    alone reads none that moved. A run that mixes such rows with rows that moved, one
    whose entries have no row, and one that may be from before or after the move keep
    the move in *state*, and ``unfollowed`` tells why they cannot follow it.

    Yields:
        Which rows the run read, by the old id of each move that it names.
    """
    hidden: dict[tuple[ReconcileKey, str], str] = {}
    moves = _camera_moves(read.tracks_old, state)
    readings = RunReadings()
    if moves:
        entries = _entries_judged(
            ds,
            read.storage_name,
            read.run_id,
            read.run_root,
            read.entries,
            views=read.reads_views,
        )
        run = _Recorded(read.tracks_old, entries, read.reads_views)
        readings = _readings_under(ds, variants, run, state)
    for old, reading in readings.by_move.items():
        new = moves[old]
        if reading == "unplaced":
            read.unfollowed = (
                f"no index has a row of the entries it read from tracks variant {old}, "
                f"so nothing tells whether they moved to {new}; compute it again "
                "or remove it"
            )
        elif reading == "mixed":
            read.unfollowed = (
                f"it read some rows of tracks variant {old} in this dataset, which "
                f"moved to {new}, and some through a link, which did not; compute "
                "it again"
            )
        elif reading == "source_moved":
            read.unfollowed = (
                f"it read some rows of tracks variant {readings.source_moved} "
                "through a link, and the linked dataset has moved that variant "
                "since, so no dataset holds what the run names; compute it again"
            )
        elif reading == "shared":
            read.unfollowed = (
                f"nothing tells whether it read the rows of tracks variant {old} that "
                f"moved to {new}, or the other rows that have the old id now; remove "
                "the run and compute it again, or, if it was made after the move, "
                f"delete the move record {_record_path_of(ds, old, new)}, which "
                "gives up relocating the other runs that wait for it"
            )
        elif reading != "before":
            for key in ("tracks", "tracking"):
                hidden[(key, old)] = state.remap.pop((key, old))
    try:
        yield readings.by_move
    finally:
        state.remap.update(hidden)


def _camera_moves(named: tuple[str, ...], state: ReconcileState) -> dict[str, str]:
    """The new id of each variant of *named* that *state* moves for its camera."""
    return {
        old: new
        for old in named
        if (new := state.remap.get(("tracking", old))) is not None
    }


def _readings_under(
    ds: "Dataset", variants: VariantEntries, run: _Recorded, state: ReconcileState
) -> RunReadings:
    """:func:`~.reconcile_moves.readings_of_run` for the moves of *state*."""
    moves = _camera_moves(run.named, state)
    return readings_of_run(
        ds,
        variants,
        run.named,
        run.entries,
        moves,
        views=run.views,
        other_moves={
            old: new
            for old in run.named
            if (new := state.remap.get(("tracks", old))) is not None
        },
        earlier={old for old in moves if ("tracking", old) in state.earlier},
    )


def _record_path_of(ds: "Dataset", old: str, new: str) -> Path:
    """The record of the move of tracks variant *old* to *new*."""
    return next(
        move_record_path(ds, record)
        for record in pending_moves(ds.base_dir)
        if (record.key, record.old_address, record.new_address)
        == ("tracking", old, new)
    )


def _needs_move(reading: RunReading, *, followed: bool) -> bool:
    """Whether a later pass needs the move to relocate or to report the run."""
    if reading == "before":
        return not followed
    return reading in ("shared", "mixed", "source_moved", "unplaced", "undecided")


class FeatureReconciler:
    """Recompute and re-address feature runs. Registered under ``"features"``."""

    key: ReconcileKey = "features"
    # Tracks and labels are read by features, so they must be reconciled first --
    # a moved tracks variant changes the ``_tracks`` term of every feature that
    # read it. The ``tracking`` pass names the moves of earlier passes. The
    # feature-to-feature ordering is handled inside this reconciler.
    depends_on: tuple[ReconcileKey, ...] = ("tracks", "tracking", "labels")

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds

    # -- enumeration -------------------------------------------------------

    def _read_run(self, storage_name: str, run_id: str) -> _RunRead:
        ds = self._ds
        run_root = feature_run_root(ds, storage_name, run_id)
        index_path = feature_index_path(ds, storage_name)
        slug = feature_slug_of(storage_name)
        scheme = read_identity_scheme(run_root)

        read = read_run_params(run_root)
        params = read.params
        frame_start, frame_end = params.frames() if params else (None, None)
        time_window = params.time_window() if params else TimeWindow()
        overlap_frames = _overlap_frames(params)
        entries = params.entry_scope() if params else set()
        compositions = params.entry_compositions(entries) if params else {}
        tracks_old, labels_old = params.variant_ids() if params else ((), ())

        feature, build_error, upstream = self._build(slug, read)

        return _RunRead(
            storage_name=storage_name,
            slug=slug,
            run_id=run_id,
            run_root=run_root,
            index_path=index_path,
            scheme=scheme,
            feature=feature,
            build_error=build_error,
            frame_start=frame_start,
            frame_end=frame_end,
            time_window=time_window,
            overlap_frames=overlap_frames,
            join=None if params is None else params.join,
            entries=entries,
            asked=params.asked_scope() if params else set(),
            asked_all=params.scope.asked_all if params else False,
            compositions=compositions,
            tracks_old=tracks_old,
            labels_old=labels_old,
            labels_content=tuple(params.scope.labels_content) if params else (),
            label_revisions=params.label_revisions() if params else (),
            records_resolutions=params is not None and params.records_resolutions,
            upstream_feature_runs=upstream,
            execution_id=params.execution_id if params is not None else "",
            mosaic_version=params.mosaic_version if params is not None else "",
            tag_read=params.scope.tag_read if params is not None else None,
            behavior_reads=tuple(params.scope.behavior_reads)
            if params is not None
            else (),
            output_space_record=params.output_space_record
            if params is not None
            else None,
            states_output_space=params is None or params.records_output_space,
            reads_views=params is not None and params.reads_views(),
        )

    def _build(
        self, slug: str, read: RunParamsRead
    ) -> tuple["Feature | None", str, tuple[str, ...]]:
        """Rebuild the ``Feature`` and collect its upstream feature run ids.

        Returns ``(feature, error, upstream_run_ids)``. On any failure the feature
        is ``None`` and the error is a one-line reason -- the run is then
        unresolvable, and the sweep continues.

        The reason distinguishes a missing sidecar from an unreadable one, which
        the single ``params.json missing or unreadable`` message could not: the
        first is a run predating provenance and cannot be recovered, the second
        is a file to go and look at.
        """
        params = read.params
        if params is None:
            return None, read.finding, ()
        recorded = params.definition
        if is_definition_slug(slug) and recorded is None:
            return None, f"the run of {slug!r} records no definition", ()
        lookup = slug if recorded is None else recorded.slug
        from mosaic.core.pipeline.definitions.loader import narrow_to_apply

        try:
            with definition_scope(self._ds, load=False):
                cls = _feature_class(lookup)
                if cls is None:
                    return None, _missing_feature(slug, recorded), ()
                inputs_cls = getattr(cls, "Inputs", None)
                if inputs_cls is None:
                    return None, f"feature {slug!r} has no Inputs model", ()
                inputs_obj = inputs_cls.model_validate(params.inputs)
                feature = cls(inputs_obj, params.params)  # pyright: ignore[reportCallIssue]
                # As a run does: the id of an apply covers no entries.
                narrow_to_apply(feature)
        except ClassifiedError as exc:
            return None, f"feature {slug!r} cannot be read: {exc}", ()
        except (ValidationError, ValueError, TypeError) as exc:
            return None, f"could not rebuild feature: {exc}", ()
        return feature, "", _upstream_feature_runs(feature)

    # -- recompute + classify + apply -------------------------------------

    def reconcile(
        self,
        state: ReconcileState,
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcilePass:
        builder = PassBuilder(stop_on_error=stop_on_error and apply)
        resume_recorded_moves(
            self._ds,
            "features",
            state,
            builder,
            apply=apply,
            finish=self._finish_move,
        )
        reads: list[_RunRead] = []
        # The old id of each move that a run still needs, and whether a run whose
        # record cannot be read may need any.
        needed: set[str] = set()
        unknown = False
        waiting: list[str] = []
        variants = variant_entries(self._ds)
        for storage_name in feature_storages(self._ds):
            for run_id in _run_ids(self._ds, storage_name):
                if state.is_pending("features", run_id):
                    # Left to its record, and still a run that may need a move.
                    recorded = _recorded_mid_move(self._ds, storage_name, run_id)
                    if recorded is None:
                        unknown = True
                    else:
                        needed |= self._needed_moves(recorded, state, variants)
                    continue
                try:
                    reads.append(self._read_run(storage_name, run_id))
                except Exception as exc:  # noqa: BLE001 - a user feature's constructor can raise anything; the error is listed and the sweep goes on (rw-losses-reported)
                    builder.error(f"features/{storage_name}/{run_id}: {exc}")
                    recorded = _recorded(self._ds, storage_name, run_id)
                    if recorded is None:
                        unknown = True
                    else:
                        needed |= self._needed_moves(recorded, state, variants)
        # What was not looked up is said after the runs have followed, so that
        # stopping at it leaves none of them behind.
        lookups = _look_up_moved_inputs(self._ds, reads, state, apply=apply)
        try:
            for read in _topo_order(reads):
                with _moves_of(self._ds, read, state, variants) as readings:
                    followed = self._process(read, state, builder, apply=apply)
                needed |= {
                    old
                    for old, reading in readings.items()
                    if _needs_move(reading, followed=followed)
                }
                if "undecided" in readings.values():
                    waiting.append(f"{read.storage_name}/{read.run_id}")
                unknown = unknown or (
                    read.feature is None
                    and _recorded(self._ds, read.storage_name, read.run_id) is None
                )
            if waiting:
                print(
                    "[reconcile] a linked dataset cannot be read, and these feature runs "
                    f"may have read tracks through it, so they wait: {', '.join(waiting)}",
                    file=sys.stderr,
                )
            if apply and not unknown:
                self._delete_tracking_records(state, needed, builder)
        except ReconcileStopped as stopped:
            if not lookups:
                raise
            raise ReconcileStopped(
                "; ".join((stopped.message, *lookups)), stopped.applied
            ) from stopped
        # A stop raises at the first message, so it gets all of them as one.
        if builder.stop_on_error and lookups:
            lookups = ["; ".join(lookups)]
        for message in lookups:
            builder.error(message)
        return builder.build()

    def _needed_moves(
        self, run: _Recorded, state: ReconcileState, variants: VariantEntries
    ) -> set[str]:
        """The old id of each move that a run which was not processed needs."""
        readings = _readings_under(self._ds, variants, run, state)
        return {
            old
            for old, reading in readings.by_move.items()
            if _needs_move(reading, followed=False)
        }

    def _delete_tracking_records(
        self,
        state: ReconcileState,
        needed: set[str],
        builder: PassBuilder,
    ) -> None:
        """Delete each finished ``tracking`` record that no run needs.

        Such a record is what names a moved variant to a later pass. It is deleted
        once this pass has named the move and every run over the rows that moved has
        followed it. A run that did not follow keeps it: another process, which has its
        feature, may relocate the run, or else each pass reports it until the run is
        removed. So does a pass without the ``tracking`` pass, and one that could not
        complete the tracks move. Nor does a pass that leaves the tracks move's own
        record unmarked: the next apply resumes that move, and only the ``tracking``
        record says that it was a camera move, which a run over linked rows does not
        follow.
        """
        records = pending_moves(self._ds.base_dir)
        unmarked = {
            (record.old_address, record.new_address)
            for record in records
            if record.key == "tracks" and not record.finished
        }
        for record in records:
            old = record.old_address
            if (
                record.key == "tracking"
                and record.finished
                and ("tracks", old) in state.remap
                and ("tracking", old) in state.remap
                and not state.is_blocked("tracks", old)
                and (old, record.new_address) not in unmarked
                and old not in needed
            ):
                try:
                    delete_move_record(self._ds, record)
                    continue
                except (
                    Exception
                ) as exc:  # the record stays and is listed (rw-losses-reported)
                    message = (
                        f"tracking/{old}: cannot delete the record "
                        f"{move_record_path(self._ds, record)}: {exc}"
                    )
                builder.error(message)

    def _process(
        self,
        read: _RunRead,
        state: ReconcileState,
        builder: PassBuilder,
        *,
        apply: bool,
    ) -> bool:
        """Decide one run, and return whether it was relocated."""
        # Before the classification, which points the rebuilt feature at its
        # upstreams' new addresses, and before any move is recorded. A dry run
        # reads the inputs where they sit. The errors caught are the ones a read
        # of the inputs raises: a run or file that is gone (OSError, which holds
        # the manifest's missing-run errors), an input the manifest refuses
        # (ValueError), a catalog lookup (ClassifiedError) and a table that does
        # not parse (ParquetUnreadable). Any other error is a defect and stops
        # the sweep.
        try:
            marks = self._summary_marks(read, state, apply=apply)
        except (OSError, ValueError, ClassifiedError, ParquetUnreadable) as exc:
            self._block_unreadable(read, state, builder, exc, apply=apply)
            return False
        verdict, new_run_id, reason = self._classify(read, state)
        if (
            verdict == "identity_shift_relocatable"
            and feature_run_root(self._ds, read.storage_name, new_run_id).exists()
        ):
            # Decided here, where the move is recorded, so that a run that cannot
            # move is blocked like any other and no run reads an address that has
            # no directory. A dry run reports the same.
            reason = (
                f"cannot re-address {read.run_id} -> {new_run_id}; "
                "target directory already exists: the new run is there, and the old "
                "run can be removed"
            )
            builder.error(f"features/{read.storage_name}: {reason}")
            verdict = "identity_shift_recompute"
        if marks:
            action = "marked" if apply else "would mark"
            reason = (
                f"{reason}; {action} {len(marks)} entry(ies) merged before "
                "summary keys joined"
            )
        finding = ReconcileFinding(
            key="features",
            verdict=verdict,
            old_address=read.run_id,
            new_address=new_run_id,
            index_path=read.index_path,
            run_root=str(read.run_root),
            reason=reason,
        )
        # State first, so a downstream sees this run's outcome regardless of
        # whether files are being written this pass -- a dry run's report must show
        # the same cascade an applied run would.
        if verdict == "identity_shift_relocatable":
            state.record_move("features", read.run_id, new_run_id)
        elif verdict in ("identity_shift_recompute", "unresolvable_pre_provenance"):
            state.record_blocked("features", read.run_id)

        if not apply:
            builder.add(finding)
            return False
        try:
            if verdict == "identity_shift_relocatable":
                state.refuse_reserved(
                    "features", read.storage_name, read.run_id, new_run_id
                )
            if marks:
                self._write_summary_marks(read, marks, builder)
            applied, unfollowed = self._apply(read, finding, state, builder)
        except Exception as exc:  # noqa: BLE001 - a run that cannot be written must not lose the report of the moves made; the error is listed and the next pass finishes it (rw-losses-reported)
            if ("features", read.run_id) in state.remap:
                retract_move(state, "features", read.run_id)
            builder.error(f"features/{read.storage_name}/{read.run_id}: {exc}")
            return False
        builder.add_with_errors(applied, unfollowed)
        return applied.action == "relocated"

    def _block_unreadable(
        self,
        read: _RunRead,
        state: ReconcileState,
        builder: PassBuilder,
        error: Exception,
        *,
        apply: bool,
    ) -> None:
        """Report a run whose recorded inputs cannot be read, and block it.

        Its rows cannot be marked and no honest recompute is possible, so the run
        stays at its address with its marker, and the next pass reads it again.
        It is blocked in the pass state, so a run that reads it is reported as
        recompute instead of being re-addressed onto an id that will not exist. A
        dry run and an applied run report the same.
        """
        message = f"cannot read the summary keys its inputs join on: {error}"
        builder.error(f"features/{read.storage_name}/{read.run_id}: {message}")
        state.record_blocked("features", read.run_id)
        finding = ReconcileFinding(
            key="features",
            verdict="unresolvable_pre_provenance",
            old_address=read.run_id,
            new_address=read.run_id,
            index_path=read.index_path,
            run_root=str(read.run_root),
            reason=message,
        )
        builder.add(finding.with_action("reported") if apply else finding)

    def _summary_marks(
        self, read: _RunRead, state: ReconcileState, *, apply: bool
    ) -> dict[Entry, str]:
        """The ``legacy:`` cell that each row merged before summary keys joined gets.

        Selects a run whose feature rebuilt, that :func:`summary_join_pending`
        accepts by its marker and input count, and whose inputs
        ``may_share_summary_key`` finds able to hold a summary key. For each of its
        rows that records a blank cell, it reads the footers of the entry's input
        files once and computes the keys the current rule joins. A row whose
        current cell is blank, which the old rule merged the same way, is left out,
        and so is a row already marked.

        The inputs are read where they sit now. Under *apply* an upstream run
        that moved this pass is read at its new address.

        An entry whose inputs cannot be read is not marked, and ``unread`` of *read*
        then says so. Such a run is reported for a recompute and keeps its marker, so
        that its row does not read as current.

        Returns:
            Each entry to mark, with the cell its row gets, never the current
            cell: that would make the row look current and serve old-rule output.
        """
        feature = read.feature
        if feature is None or not summary_join_pending(
            read.scheme, len(feature.inputs.root)
        ):
            return {}
        from mosaic.core.pipeline.graph.columns import may_share_summary_key

        with definition_scope(self._ds, load=False):
            if not may_share_summary_key(feature):
                return {}
        recorded = self._recorded_summary_cells(read)
        blank = sorted(entry for entry, cell in recorded.items() if not cell)
        if not blank:
            return {}
        tracks = set(read.tracks_old)
        # An input that moved in an earlier pass is read at its new id in a dry run
        # too, because that move has been made.
        with _repointed(feature, read.moved_inputs, state if apply else None):
            if apply:
                tracks = {state.resolved("tracks", variant) for variant in tracks}
            marks: dict[Entry, str] = {}
            unread = set(blank)
            for variant, entries in self._asked_by_variant(feature, tracks, blank):
                manifest, _ = input_manifest(
                    self._ds,
                    feature,
                    Scope(entries=entries),
                    tracks_run_id=variant,
                    join=read.join,
                )
                for item in manifest.values():
                    if not _has_footers(item.file_specs):
                        continue
                    entry = (item.group, item.sequence)
                    unread.discard(entry)
                    keys = entry_summary_join(
                        item.file_specs,
                        cross_join=feature.name in CROSS_JOIN_FEATURES,
                        expands_individuals=expands_individuals(feature),
                        join=read.join,
                    )
                    if keys:
                        marks[entry] = f"{LEGACY_SUMMARY_JOIN}{keys}"
        if unread:
            named = ", ".join(sorted(make_entry_key(*entry) for entry in unread))
            read.unread = (
                f"the inputs of {named} cannot be read, so nothing tells which summary "
                "keys the current rule joins for them; restore the inputs and "
                "reconcile again, or remove the run and compute it again"
            )
        return marks

    def _asked_by_variant(
        self, feature: Feature, tracks: set[str], entries: list[Entry]
    ) -> list[tuple[str | None, list[Entry]]]:
        """*entries* by the variant of *tracks* that the run read them from.

        The one group of a run that reads no tracks, or that records no variant,
        names none. An entry that no variant has a row of is left out.
        """
        if len(tracks) == 1:
            return [(next(iter(tracks)), entries)]
        if not tracks or "tracks" not in feature.inputs.root:
            return [(None, entries)]
        found = entries_by_variant(self._ds, tracks, entries)
        return [(variant, read) for variant, read in found.items()]

    def _recorded_summary_cells(self, read: _RunRead) -> dict[Entry, str]:
        """The ``consumed_summary_join`` each row of the run records, blank when absent."""
        frame = feature_index(read.index_path).read(run_id=read.run_id)
        if "consumed_summary_join" not in frame.columns:
            frame = frame.assign(consumed_summary_join="")
        return {
            (str(group), str(sequence)): text_cell(cell)
            for group, sequence, cell in zip(
                frame["group"],
                frame["sequence"],
                frame["consumed_summary_join"],
                strict=True,
            )
        }

    def _write_summary_marks(
        self, read: _RunRead, marks: dict[Entry, str], builder: PassBuilder
    ) -> None:
        """Write the marks into the run's rows, before any write of its marker."""
        builder.backed_up(backup_index(read.index_path))
        _ = feature_index(read.index_path).update_entry_cells(
            read.run_id,
            {entry: {"consumed_summary_join": cell} for entry, cell in marks.items()},
        )

    def _classify(
        self, read: _RunRead, state: ReconcileState
    ) -> tuple[Verdict, str, str]:
        """Return ``(verdict, new_run_id, reason)`` for one run.

        The recomputed identifier keeps the run's *recorded* version and swaps in
        the freshly recomputed digest: ``run_id = <version>-<params_hash>``, and a
        version bump is a new recipe (a fresh run), never a re-address of old bytes
        under a new version. Only the digest -- driven by the identity machinery
        and the resolved inputs -- decides a move here.

        ``new_run_id`` is the recorded id when nothing moved or nothing could be
        computed, so a finding always carries a usable address.
        """
        if read.feature is None:
            return "unresolvable_pre_provenance", read.run_id, read.build_error
        split = _split_feature_run_id(read.run_id)
        if split is None:
            return (
                "unresolvable_pre_provenance",
                read.run_id,
                f"run id {read.run_id!r} is not <version>-<digest>",
            )
        recorded_version, recorded_hash = split

        if read.label_revisions and tag_term_over_values(read.scheme):
            # The recorded digest covers the tag values, and the current rule
            # hashes the definitions alone: replaying it gives an address that no
            # run mints. The run stays where it is and is computed again.
            return (
                "identity_shift_recompute",
                read.run_id,
                "its tag term was digested over the tag values",
            )

        # Read before the substitution below changes the rebuilt feature: the
        # recorded identifier is the one of the recorded upstreams.
        if self._predates_values(read, recorded_hash):
            return (
                "identity_shift_recompute",
                read.run_id,
                "computed before its values changed; recompute rather than move",
            )

        # Substitute every upstream's new address (features, tracks, labels) into
        # this run's inputs before recomputing. Mutates the rebuilt feature in
        # place, the same idiom `resolve_references` uses.
        _remap_feature_refs(read.feature, read.moved_inputs, state)
        _remap_view_variants(read.feature, state)
        tracks_new = tuple(
            sorted({state.resolved("tracks", v) for v in read.tracks_old})
        )
        labels_new = tuple(
            sorted(
                {
                    state.resolved(
                        "labels", read.moved_inputs.get(("labels", "", v), v)
                    )
                    for v in read.labels_old
                }
            )
        )
        scope = replace(
            _recorded_scope(read),
            tracks_variants=tracks_new,
            labels_variants=labels_new,
        )
        read.scope = scope
        try:
            _, new_hash = compute_run_id(
                read.feature,
                read.frame_start,
                read.frame_end,
                scope,
                overlap_frames=read.overlap_frames,
                time_window=read.time_window,
                join=read.join,
            )
        except Exception as exc:  # noqa: BLE001 - a user feature's identity terms can raise anything; the run is reported unresolvable and the sweep goes on (rw-losses-reported)
            return (
                "unresolvable_pre_provenance",
                read.run_id,
                f"recompute failed: {exc}",
            )
        new_run_id = f"{recorded_version}-{new_hash}"

        blocked = self._upstream_blocked(read, state)
        if blocked:
            # An input is now at an unknown address, so this run cannot be a pure
            # re-address whether or not its own digest happens to have moved.
            return "identity_shift_recompute", new_run_id, blocked
        conflict = self._camera_conflict(read, state) or read.unfollowed or read.unread
        if conflict:
            return "identity_shift_recompute", new_run_id, conflict

        scheme_current = read.scheme == FEATURE_IDENTITY_SCHEME
        if new_hash == recorded_hash:
            if scheme_current:
                return "ok", read.run_id, "identifier and scheme current"
            if not read.records_resolutions:
                # An equal digest is not evidence of sameness here. The recompute
                # reads the run's upstream variants out of ``_resolved``, and a
                # file predating that block yields none -- so the payload omits
                # the ``_tracks``/``_labels`` terms exactly as the original mint
                # did, and the digests agree by construction. A live run resolves
                # the indexes instead, finds whatever variant they now name, and
                # mints a different identifier. Refreshing the marker on that
                # would assert the run is current under a scheme whose identity
                # for its inputs is a different digest, stranding it at an address
                # nothing will address again while claiming the opposite.
                return (
                    "identity_shift_recompute",
                    read.run_id,
                    "run predates the recorded-resolution block, so its upstream "
                    "variants are unknown and an unchanged digest cannot confirm "
                    "the recipe; recompute rather than refresh",
                )
            return (
                "scheme_stale",
                read.run_id,
                f"identifier unchanged; marker {read.scheme or 'absent'!r} "
                f"-> {FEATURE_IDENTITY_SCHEME!r}",
            )

        # The digest moved. That is honest only when the identity machinery moved
        # (an older scheme) or an upstream was re-addressed this pass. A digest that
        # moved under the *current* scheme with no upstream move is an unexplained
        # divergence -- a recorded recipe that no longer hashes to its own id --
        # and re-addressing on it would be a guess, so decline.
        if scheme_current and not self._upstream_moved(read, state):
            return (
                "unresolvable_pre_provenance",
                new_run_id,
                "digest changed under the current scheme with no upstream move; "
                "recorded recipe does not reproduce its own identifier",
            )
        unconfirmed = self._unconfirmed_inputs(read)
        if unconfirmed:
            return "identity_shift_recompute", new_run_id, unconfirmed
        return (
            "identity_shift_relocatable",
            new_run_id,
            f"identity machinery moved ({read.run_id} -> {new_run_id}); "
            f"recipe confirmed unchanged",
        )

    def _predates_values(self, read: _RunRead, recorded_hash: str) -> bool:
        """True when the run was written before its params' ``value_terms``.

        The params of such a run give its recorded identifier with those terms
        left out. Its stored values are not the ones the recipe computes now, so
        no move may give it the identifier that names them, whatever else moved
        it.
        """
        feature = read.feature
        if feature is None:
            return False
        if not set(feature.params.value_terms) & set(feature.params.identity_dump()):
            return False
        try:
            _, earlier = compute_run_id(
                feature,
                read.frame_start,
                read.frame_end,
                _recorded_scope(read),
                overlap_frames=read.overlap_frames,
                time_window=read.time_window,
                join=read.join,
                without_value_terms=True,
            )
        except Exception:  # noqa: BLE001 - a user feature's identity terms can raise anything; the recompute below reports it
            return False
        return earlier == recorded_hash

    def _upstream_moved(self, read: _RunRead, state: ReconcileState) -> bool:
        """True if any upstream this run reads was re-addressed this pass."""
        if read.moved_inputs:
            return True
        if any(("features", old) in state.remap for old in read.upstream_feature_runs):
            return True
        if any(("tracks", old) in state.remap for old in read.tracks_old):
            return True
        return any(("labels", old) in state.remap for old in read.labels_old)

    def _upstream_blocked(self, read: _RunRead, state: ReconcileState) -> str:
        """A reason string if any upstream could not be re-addressed, else ``""``."""
        for old in read.upstream_feature_runs:
            if state.is_blocked("features", old):
                return f"upstream feature run {old} could not be re-addressed"
        for old in read.tracks_old:
            if state.is_blocked("tracks", old):
                return f"upstream tracks variant {old} could not be re-addressed"
        for old in read.labels_old:
            if state.is_blocked("labels", old):
                return f"upstream labels variant {old} could not be re-addressed"
        return ""

    def _camera_conflict(self, read: _RunRead, state: ReconcileState) -> str:
        """A reason if the run names another camera than a variant moved to.

        A run names a camera in ``params.camera``, as an overlay drawn over the
        coordinates of a camera does, and as the key of each view over a tracks
        variant. Such a run cannot follow a variant of another camera, because a
        fresh run would be refused. The views name the new ids here
        (:func:`_remap_view_variants`).
        """
        if read.feature is None:
            return ""
        camera: object = getattr(read.feature.params, "camera", None)
        views = views_of(read.feature)
        for old in read.tracks_old:
            new = state.remap.get(("tracking", old))
            if new is None:
                continue
            if (
                isinstance(camera, str)
                and camera
                and not self._read_from(old, new, camera)
            ):
                return (
                    f"params.camera names {camera!r}, and tracks variant {old} "
                    f"moved to {new}, which was not read from that camera"
                )
            for key, view in [] if views is None else views.ordered():
                if view == new and not self._read_from(old, new, key):
                    return (
                        f"views[{key}] names tracks variant {old}, which moved to "
                        f"{new}, which was not read from camera {key!r}"
                    )
        return ""

    def _read_from(self, old: str, new: str, camera: str) -> bool:
        """Whether the variant *old*, which moved to *new*, was read from *camera*.

        The camera of a moved variant is the one that mints its new id, which its
        sidecar tells before and after the move.
        """
        root = self._ds.get_root("tracks")
        sidecar = read_tracks_variant(root, new) or read_tracks_variant(root, old)
        return sidecar is not None and new == tracks_run_id(
            sidecar.op,
            sidecar.version,
            {**tracks_terms(sidecar), "camera": camera},
        )

    def _unconfirmed_inputs(self, read: _RunRead) -> str:
        """A reason a moved id cannot be trusted as a pure re-address, else ``""``.

        The confirmation predicate: every upstream reference must be pinned to a
        concrete run (an unpinned ``run_id`` means "latest, whichever that was",
        which cannot be re-derived), and a run written before either the scheme
        marker or the recorded-resolution block predates the provenance a
        re-address relies on.
        """
        if read.feature is None:
            return "feature could not be rebuilt"
        if read.scheme == "":
            return "run predates the identity-scheme marker; recompute rather than move"
        if not read.records_resolutions:
            return (
                "run predates the recorded-resolution block, so its upstream "
                "variants are unknown; recompute rather than move"
            )
        for where, ref in _feature_refs(read.feature):
            if ref.run_id is not None:
                continue
            if where.startswith("inputs["):
                return f"upstream {ref.feature!r} was never pinned to a run"
            return f"{where} reference {ref.feature!r} was never pinned"
        return ""

    def _apply(
        self,
        read: _RunRead,
        finding: ReconcileFinding,
        state: ReconcileState,
        builder: PassBuilder,
    ) -> tuple[ReconcileFinding, tuple[str, ...]]:
        """Apply *finding*, and return what was done and what did not follow."""
        if finding.verdict == "scheme_stale":
            write_identity_scheme(read.run_root, FEATURE_IDENTITY_SCHEME)
            return finding.with_action("marker_refreshed"), ()
        if finding.verdict != "identity_shift_relocatable":
            return finding.with_action("reported"), ()
        return self._relocate(read, finding, state, builder)

    def _relocate(
        self,
        read: _RunRead,
        finding: ReconcileFinding,
        state: ReconcileState,
        builder: PassBuilder,
    ) -> tuple[ReconcileFinding, tuple[str, ...]]:
        ds = self._ds
        new_run_root = feature_run_root(ds, read.storage_name, finding.new_address)
        builder.backed_up(backup_index(read.index_path))
        record = MoveRecord(
            key="features",
            old_address=read.run_id,
            new_address=finding.new_address,
            index_path=str(read.index_path),
            old_root=str(read.run_root),
            new_root=str(new_run_root),
            params_payload=self._provenance_payload(read),
        )
        return relocate_by_record(
            ds,
            record,
            finding,
            self._finish_move,
            state,
            stop_on_error=builder.stop_on_error,
        )

    def _finish_move(self, record: MoveRecord) -> None:
        """The steps of a relocation, each safe to repeat from its record.

        Moves the run directory unless it has moved, restamps the marker and the
        provenance in the new root, and remaps the index rows, which a repeat finds
        already remapped and leaves.
        """
        ds = self._ds
        old_root = Path(record.old_root)
        new_root = Path(record.new_root)
        index = feature_index(Path(record.index_path))
        drop_rows_of_deleted_target(ds, record, index)
        if old_root.exists() and not new_root.exists():
            _ = shutil.move(str(old_root), str(new_root))
        write_identity_scheme(new_root, FEATURE_IDENTITY_SCHEME)
        sidecars: list[IndexMutation] = []
        if record.params_payload is not None:
            sidecars.append(
                FeatureParams(
                    index=record.index_path,
                    run_id=record.new_address,
                    document=record.params_payload,
                )
            )

        def _rewrite(stored: str) -> str:
            return ds.relative_to_root(new_root / Path(stored).name)

        _ = index.remap_run_id(
            record.old_address,
            record.new_address,
            path_rewrite=_rewrite,
            sidecars=sidecars,
            resolver=ds.resolve_path,
        )

    def _provenance_payload(self, read: _RunRead) -> dict[str, object] | None:
        """The ``params.json`` the moved run is given, to record its new upstream ids.

        When a run relocates because an upstream moved, its recorded ``_inputs`` and
        ``_resolved`` still name the *old* upstream, so the next pass could not
        reproduce the new identifier. This restamps them from the substituted
        feature (whose ``Result`` ids and view variants ``_classify`` already set
        to their new values) and the resolved tracks/labels variants, preserving
        ``_scope`` and ``_frame_range`` exactly. A relocation with no upstream move
        rewrites the same content -- harmless.
        """
        if read.feature is None or read.scope is None:
            return None
        # The feature references of ``_resolved``, from the substituted feature
        # (whose Result ids ``_classify`` pinned to their new values);
        # ``build_run_params_payload`` appends the tracks/labels variants from the
        # scope. The order and the skip rule are those of ``resolve_references``.
        resolutions: list[dict[str, str | None]] = [
            {"where": where, "feature": ref.feature, "run_id": ref.run_id}
            for where, ref in _feature_refs(read.feature)
        ]
        return build_run_params_payload(
            read.feature,
            read.frame_start,
            read.frame_end,
            read.scope,
            resolutions,
            overlap_frames=read.overlap_frames,
            time_window=read.time_window,
            join=read.join,
            # Carried from the document being replaced, not minted here. This
            # pass re-addresses an artifact it did not produce, so restamping it
            # with the running toolkit's version would make every re-addressed
            # run claim it was computed by whichever mosaic last reconciled.
            execution_id=read.execution_id,
            mosaic_version=read.mosaic_version,
            asked=read.asked,
            asked_all=read.asked_all,
            tag_read=read.tag_read,
            behavior_reads=read.behavior_reads,
            output_track_space=read.output_space_record,
            states_output_space=read.states_output_space,
        )


def _has_footers(file_specs: Sequence[tuple[TableReference, LoadSpec]]) -> bool:
    """Whether the footer of every parquet of *file_specs* can be read."""
    try:
        for table, spec in file_specs:
            if isinstance(spec, ParquetLoadSpec):
                _ = table.footer()
    except ParquetUnreadable:
        return False
    return True


def _feature_refs(feature: "Feature") -> Generator[tuple[str, "Result[str]"]]:
    """Every upstream feature reference of *feature*, pinned or not, with its place.

    The references of :func:`~._views.feature_references`, which
    ``resolve_references`` pins, that name a feature. A param whose ``Result``
    names none is no upstream.
    """
    for where, ref in feature_references(feature):
        if ref.feature:
            yield where, ref


def _upstream_feature_runs(feature: "Feature") -> tuple[str, ...]:
    """Every concrete upstream feature run id this feature reads.

    Used to order the runs bottom-up and to detect a blocked upstream.
    """
    return tuple(
        ref.run_id for _, ref in _feature_refs(feature) if ref.run_id is not None
    )


def _remap_feature_refs(
    feature: "Feature",
    moved_inputs: Mapping[tuple[ReconcileKey, str, str], str],
    state: ReconcileState | None,
) -> None:
    """Point every upstream feature reference at its new address, in place.

    Mutates ``run_id`` on each ``Result``, the same in-place idiom
    ``resolve_references`` uses -- ``Result`` is a mutable ``StrictModel``. A
    reference takes the id that it was looked up at (*moved_inputs*), and then the
    move of this pass in *state*, when one is given. An upstream that did not move
    keeps its id.
    """
    for _, ref in _feature_refs(feature):
        if ref.run_id is None:
            continue
        found = moved_inputs.get(("features", ref.feature, ref.run_id), ref.run_id)
        ref.run_id = found if state is None else state.resolved("features", found)


def _remap_view_variants(feature: "Feature", state: ReconcileState) -> None:
    """Point each tracks variant of *feature*'s views at its new id, in place.

    No part of :func:`_remap_feature_refs`, because :func:`_repointed` calls that
    one and restores run ids alone.
    """
    views = views_of(feature)
    if views is None:
        return
    # All views are of one kind, so this holds every camera or none.
    variants = {
        camera: state.resolved("tracks", view)
        for camera, view in views.root.items()
        if isinstance(view, str)
    }
    if variants:
        views.root = variants


@contextmanager
def _repointed(
    feature: "Feature",
    moved_inputs: Mapping[tuple[ReconcileKey, str, str], str],
    state: ReconcileState | None,
) -> Generator[None]:
    """Point the references of *feature* at their new addresses for the block alone.

    See :func:`_remap_feature_refs`. The recorded ids come back afterwards, because
    ``_classify`` compares the recorded identifier with the one of those upstreams.
    """
    recorded = [(ref, ref.run_id) for _, ref in _feature_refs(feature)]
    _remap_feature_refs(feature, moved_inputs, state)
    try:
        yield
    finally:
        for ref, run_id in recorded:
            ref.run_id = run_id


def _topo_order(reads: list[_RunRead]) -> list[_RunRead]:
    """Order runs so every upstream feature run precedes the runs that read it.

    Keyed on ``run_id`` -- an identifier is a hash over params, inputs and range,
    so a collision across two features is not a practical concern, and a
    feature-to-feature edge names its upstream by run id. A reference to a run not
    in this set (an upstream directory deleted by hand) is simply not an edge; that
    run resolves to its own id and the reader recomputes over it unchanged.
    """
    by_run: dict[str, _RunRead] = {read.run_id: read for read in reads}
    ordered: list[_RunRead] = []
    placed: set[str] = set()

    def place(read: _RunRead) -> None:
        if read.run_id in placed:
            return
        placed.add(read.run_id)  # mark first so a cycle terminates
        looked_up = (
            new for (kind, _, _), new in read.moved_inputs.items() if kind == "features"
        )
        for upstream in (*read.upstream_feature_runs, *looked_up):
            parent = by_run.get(upstream)
            if parent is not None:
                place(parent)
        ordered.append(read)

    for read in reads:
        place(read)
    return ordered


def _look_up_moved_inputs(
    ds: "Dataset", reads: list[_RunRead], state: ReconcileState, *, apply: bool
) -> list[str]:
    """Find the inputs of *reads* that moved in an earlier pass.

    A run can miss the pass in which its feature or label input moved, because
    its own move was refused or failed. It would then read as current while it
    names an id that is gone. Such an input has no directory, here or in a
    linked dataset, and the rename history gives it another id that has one. It
    is then treated as moved in this pass, for that run alone. While a link
    that provides its kind cannot be opened, nothing of the kind is looked up,
    because the linked dataset may hold it. Links are opened only for an input
    that has no directory in the dataset itself and that the history renamed.
    The linked datasets are only read, and what comes back is an id, so no path
    under a link reaches the pass.

    Tracks inputs, the variants of views included, are left out, because a run
    can have read the old id through a link, and the history does not say.
    :func:`~.reconcile_moves.reading_of_move` decides what a link read for camera
    moves alone. A move to a new identity scheme that an earlier pass finished is
    neither followed nor reported, for an input and a view alike.

    Returns:
        What to list as errors: a link that does not open for another reason
        than being away, and, under *apply*, a history that does not read. An
        apply reads the history before its first change, but this read is later
        and can fail on its own. A dry run lists such a history itself.
    """
    try:
        history = read_rename_history(ds.base_dir)
    except RenameHistoryUnreadable as exc:
        if not apply:
            return []
        return [
            "features: the inputs that moved in an earlier pass are not looked "
            f"up: {exc}"
        ]
    if not history.entries:
        return []
    links = _LinkGate(ds)
    for read in reads:
        if read.feature is None:
            continue
        for _, ref in _feature_refs(read.feature):
            if ref.run_id is None:
                continue
            new = _moved_feature_run(ds, links, history, state, ref.feature, ref.run_id)
            if new is not None:
                read.moved_inputs[("features", ref.feature, ref.run_id)] = new
        for old in read.labels_old:
            new = _moved_labels(ds, links, history, state, old)
            if new is not None:
                read.moved_inputs[("labels", "", old)] = new
    return links.errors


class _LinkGate:
    """Whether every link of a kind can be opened, asked once when first needed."""

    def __init__(self, ds: "Dataset") -> None:
        self._ds = ds
        self._open: dict[LinkedKind, bool] = {}
        self.errors: list[str] = []
        """One message for each kind that a link refused to open."""

    def opens(self, kind: LinkedKind) -> bool:
        """Open the links providing *kind*, and return whether all of them did."""
        known = self._open.get(kind)
        if known is not None:
            return known
        found = not self._ds.fresh_unreachable_links(kind)
        broken = [
            (link, self._ds.broken_links()[link.id])
            for link in self._ds.manifest.links
            if kind in link.provides and link.id in self._ds.broken_links()
        ]
        for link, _ in broken:
            self._ds.note_listed_link(link.id)
        if broken:
            listing = "; ".join(
                f"{link.id!r} at {self._ds.resolve_link_path(link)}: {exc}"
                for link, exc in broken
            )
            self.errors.append(
                f"features: the {kind} inputs that moved in an earlier pass are not "
                f"looked up, because a link providing {kind} does not open "
                f"({listing})"
            )
        self._open[kind] = found
        return found


def _moved_feature_run(
    ds: "Dataset",
    links: _LinkGate,
    history: RenameHistory,
    state: ReconcileState,
    storage: str,
    old: str,
) -> str | None:
    """The id of the feature run that *old* of *storage* moved to earlier."""
    if ("features", old) in state.remap:
        return None
    if feature_run_root(ds, storage, old).is_dir():
        return None
    new = history.current("features", storage, old)
    if new == old or not links.opens("features"):
        return None
    if feature_run_roots(ds, storage, old) or not feature_run_roots(ds, storage, new):
        return None
    return new


def _moved_labels(
    ds: "Dataset",
    links: _LinkGate,
    history: RenameHistory,
    state: ReconcileState,
    old: str,
) -> str | None:
    """The id of the labels variant that *old* moved to in an earlier pass.

    A run does not record the kind of a label input, so every kind that the
    history names for *old* is asked, and they must agree.
    """
    kinds = {
        entry.storage
        for entry in history.entries
        if entry.kind == "labels" and entry.old_run_id == old
    }
    if not kinds or ("labels", old) in state.remap:
        return None
    if ds.has_root("labels") and _holds_variant(ds.get_root("labels"), old):
        return None
    targets = {history.current("labels", kind, old) for kind in kinds}
    if len(targets) != 1:
        return None
    (new,) = targets
    if new == old or not links.opens("labels"):
        return None
    roots = [
        linked.dataset.get_root("labels")
        for linked in ds.lookup_order("labels")
        if linked.dataset.has_root("labels")
    ]
    if any(_holds_variant(root, old) for root in roots) or not any(
        (root / kind / new).is_dir() for root in roots for kind in kinds
    ):
        return None
    return new


def _holds_variant(labels_root: Path, run_id: str) -> bool:
    """Whether some label kind under *labels_root* has the variant *run_id*."""
    return any(path.is_dir() for path in labels_root.glob(f"*/{run_id}"))


def _build(ds: Dataset) -> FeatureReconciler:
    return FeatureReconciler(ds)


register_identity_reconciler("features", _build)
