from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from mosaic.core import scope as scope_module
from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.pipeline.atomic_temps import atomic_temp_prefix
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.markers import ATOMIC_TEMP_SUFFIX
from mosaic.core.pipeline.publish_temp import move_into_place
from mosaic.core.pipeline.series_layout import SeriesLayout, SeriesMemberFiles
from mosaic.core.pipeline.storage_names import text_digest
from mosaic.core.spaces import TableSchema, TrackSpace

# ``now_iso`` / ``new_execution_id`` now live in the dependency-light leaf
# ``mosaic.runlog`` (so external readers can import them without the heavy pipeline).
# Re-exported here to keep the historical ``from ._utils import ...`` call sites working.
from mosaic.runlog import (
    new_execution_id as new_execution_id,
    now_iso as now_iso,
)

# --- Pipeline data types ---


@dataclass(frozen=True, slots=True)
class LabelRevisionTerm:
    """One revision of a label series that a run read, as its identity records it.

    Attributes:
        series: Which label series.
        origin_uuid: The manifest uuid of the dataset that saved the revision,
            recorded and never hashed.
        key: What the revision is a revision of.
        digest: The digest of what the run read of the revision. With the key,
            this alone enters the run identifier.
        revision: The revision's number, recorded and never hashed.
        payload_digest: The digest of the revision's whole payload, recorded
            and never hashed.
    """

    series: str
    origin_uuid: str
    key: str
    digest: str
    revision: int
    payload_digest: str


@dataclass(frozen=True, slots=True)
class InputTracksPart:
    """One input's part of a run's joined tracks composition cell.

    The view of each camera counts as an input. ``source`` is the
    ``(storage, run_id)`` of a feature input or of a view over a run, and
    ``None`` for the ``"tracks"`` input and for a view over a variant.
    ``entries`` are the entries that input resolved, so a stacked run does not
    read a blank cell of an entry the input never held as that input's
    blindness. ``cells`` is the input's composition per entry, and an entry it
    names no cell for reads blank. Never hashed.
    """

    source: tuple[str, str] | None
    entries: Set[Entry]
    cells: Mapping[Entry, str]


@dataclass
class ResolvedScope:
    """What a feature run resolved to, before it computes anything.

    ``entries`` is the source of truth for *which sequences* -- a set of
    (group, sequence) tuples, from which ``groups``, ``sequences``,
    ``entry_keys`` and ``entry_map`` are all derived.

    ``tracks_variants`` is the other half of "what this run reads": which tracks
    recipes produced the tables behind those entries, sorted and deduplicated,
    empty when nothing said. It rides here because ``build_manifest`` is what
    learns it and ``compute_run_id`` already takes a ``ResolvedScope``, so no
    third channel is needed between them and no state has to be stashed on the
    feature's ``Inputs`` -- which is a module-level shared default in two dozen
    feature modules and would leak a pin across datasets and across tests.

    **It is deliberately computed before the groups/sequences/entries narrowing**
    (see ``_resolve_tracks``). A scope-free feature gets one identifier for every
    scope, and a term that moved with the narrowing would quietly end that,
    minting several identifiers for one computation and leaving ``Pipeline.clean``
    to delete all but the one it predicted.

    ``labels_variants`` is the exact label analog: which label recipes
    produced the ``labels/<kind>/`` tables a run reads. It follows every rule
    ``tracks_variants`` does -- collected before the narrowing, sorted,
    deduplicated, empty when nothing said -- and enters the identifier through its
    own ``compute_run_id`` term for the same reason.

    ``labels_content`` is the digest of the authored label rows a run reads, one
    for each labels source that selects any, sorted and deduplicated. An authored
    row records no variant, so ``labels_variants`` leaves it out and an edit of its
    file would leave the identifier in place. The digest is measured off disk over
    the whole dataset, collected before the narrowing like ``labels_variants``, and
    enters the identifier through a term of its own, omitted when empty.

    ``label_revisions`` is the label series revisions a run read, one term for
    each. Like ``labels_variants`` it is collected before the narrowing and
    enters the identifier through a term of its own, omitted when empty. Only
    each term's ``key`` and ``digest`` are hashed. An origin, a revision number
    or a payload digest that changed with the same digest leaves the identifier
    where it was.

    ``compositions`` rides here for the same reason -- ``build_manifest`` is what
    reads them and ``compute_run_id`` already takes a ``ResolvedScope`` -- but
    under the **opposite** rule, and a reader who generalizes from
    ``tracks_variants`` gets it wrong. A tracks variant is a property of the
    dataset under the selector, so it is collected before the narrowing. A
    composition is inherently per-entry: it is keyed on ``(group, sequence)``
    and there is no dataset-wide answer to collect. It is therefore populated
    for the entries actually in scope, and it reaches a digest only for a
    ``scope_dependent`` feature -- where per-entry facts are already what
    identity is made of.

    ``selector`` is the :class:`~mosaic.core.scope.Scope` this was resolved
    from, and it answers two questions the entry set cannot. When a
    resolution is empty, the entry set alone cannot say whether an unset
    selector met an empty index or a selector named a group that is not
    there, and an op that refuses an unscoped run reads the selector to make
    that distinction. An ``entries``-only selector needs no index at all, a
    fact visible only from the selector that was given.
    """

    entries: set[tuple[str, str]] = field(default_factory=set)
    frame_start: int | None = None
    frame_end: int | None = None
    tracks_variants: tuple[str, ...] = ()
    labels_variants: tuple[str, ...] = ()
    labels_content: tuple[str, ...] = ()
    label_revisions: tuple[LabelRevisionTerm, ...] = ()
    compositions: Mapping[tuple[str, str], Mapping[str, str]] = field(
        default_factory=dict
    )
    selector: scope_module.Scope = field(default_factory=scope_module.Scope)
    cameras_named: Mapping[Entry, frozenset[str]] = field(
        default_factory=dict[Entry, frozenset[str]]
    )
    """The cameras that a camera-addressed ``selector`` names of each entry, empty
    for any other. Read by a plan, which narrows its per-camera steps to them.
    Never hashed."""
    tracks_schemas: Mapping[tuple[str, str], str] = field(
        default_factory=dict[tuple[str, str], str]
    )
    """The schema each in-scope entry's tracks table records, keyed like
    ``entries``; ``""`` for a row written before the column existed. Recorded
    for consumers that place coordinates on video, which must ask the space of
    the table they were handed rather than of whichever row an index lookup
    meets first. Never hashed."""
    table_schemas: Mapping[Entry, TableSchema] = field(
        default_factory=dict[Entry, TableSchema]
    )
    """What each in-scope entry's tracks row records of its schema, keyed like
    ``tracks_schemas``, which holds the names alone. Read it through
    :meth:`table_schema`. Never hashed."""
    tracks_cameras: Mapping[Entry, str] = field(default_factory=dict[Entry, str])
    """The camera each in-scope entry's tracks row records, keyed like
    ``tracks_schemas``; ``""`` for a blank cell. ``run_feature`` passes these to
    ``DriftReads.input_cameras`` as the cameras of the run's ``tracks`` input.
    Never hashed."""
    tables_missing: tuple[Path, ...] = ()
    """The tables that an index names for entries of ``selector`` and no file
    holds, input by input. An input that names one holds no table of its entry,
    so the entry may be left out of ``entries``. Never hashed."""
    track_spaces: frozenset[TrackSpace] = frozenset()
    """The :data:`~mosaic.core.spaces.TrackSpace` of every track-shaped table this
    run reads: the recorded schema's space for a ``"tracks"`` input, and
    ``"world_m"`` for a track-shaped ``Result`` carrying ``Z``. A schema not
    registered in this process contributes nothing, because nothing can be said
    about it. What :func:`~mosaic.core.pipeline.track_space.refuse_unsupported_track_space`
    checks a feature's ``track_spaces`` against. Never hashed."""
    input_track_spaces: tuple[frozenset[TrackSpace], ...] = ()
    """The spaces of each input, in input order: what ``track_spaces`` unions. A
    ``"tracks"`` input holds the spaces of its in-scope schemas, a track-shaped
    ``Result`` the spaces behind it, and an input of unknown space, or one that is
    not track-shaped, an empty set. The union hides such an input beside a known
    one, and a feature that must judge each input reads this instead. Never
    hashed."""
    input_tracks_compositions: Mapping[tuple[str, str], str] | None = None
    """Per entry, the tracks compositions a run with a feature input or with
    views read: each input's cell joined with ``+`` in input order, ``""`` when
    every part is blank. The views of a run count as inputs, in sorted camera
    order. A feature input's cell is its upstream row's
    ``consumed_tracks_composition``, and a view over a variant has that
    variant's own compositions. ``None`` for any other run, where the tracks
    variants' own compositions are the cell. Never hashed."""
    input_root_compositions: Mapping[Entry, str] | None = None
    """Per entry, the declared-root compositions and fit states a run with a feature
    input read: each input's part joined with ``+`` in input order, ``""`` when
    every part is blank. A feature input's part is its upstream row's
    ``consumed_composition`` and ``consumed_input_composition`` as
    ``own/inherited``, led by ``media_scale=<cell>;`` (its ``consumed_media_scale``),
    ``join=<keys>;`` (its ``consumed_summary_join``) and then ``state|`` (its
    ``consumed_model_state``) when each is not blank:
    ``media_scale=<cell>;join=<keys>;state|own/inherited``. ``references=<cell>;``
    (its ``consumed_param_runs``) leads all of them when it is not blank. A
    ``tracks`` input's part is blank. ``None`` when no input is a feature. Never
    hashed."""
    input_tracks_parts: tuple[InputTracksPart, ...] = ()
    """Each input's part of ``input_tracks_compositions``, in input order, so a
    blank part is told from a known one: the joined cell spells both ``X+`` and
    ``+Y`` and holds ``+`` inside a feature input's own part. Empty where
    ``input_tracks_compositions`` is ``None``. Never hashed."""
    feature_inputs: tuple[tuple[str, str], ...] = ()
    """The ``(storage, run_id)`` of each feature input, in input order, or of
    each view over a run, in sorted camera order. Never hashed."""
    entries_left_out: Mapping[Entry, tuple[int, ...]] = field(
        default_factory=dict[Entry, tuple[int, ...]]
    )
    """The entries that the run loses, each with the declared positions of the
    inputs that lack it: those that the intersection of the inputs left out of a
    run whose selector names entries, and those of ``unknown_camera`` under every
    selector. The intersection leaves none for a run with no selector, which names
    no entry to lose, for a step that stacks its inputs and for a step that
    declares its merge, whose entries are input 0's. Never hashed."""
    unknown_camera: Mapping[Entry, tuple[str, ...]] = field(
        default_factory=dict[Entry, tuple[str, ...]]
    )
    """The entries of ``entries_left_out`` that the ``tracks`` input lost because
    nothing names the camera of their rows, each with the variants of those rows.
    Never hashed."""
    series_layout: SeriesLayout | None = None
    """The recordings of a run that reads each series across a recording, with
    each member's case per input and the parts they make
    (:func:`~mosaic.core.pipeline.series_layout.series_layout`). ``None`` for every
    other run. Never hashed."""
    series_files: Mapping[Entry, SeriesMemberFiles[object]] = field(
        default_factory=dict[Entry, SeriesMemberFiles[object]]
    )
    """The files of each member of ``series_layout``, and under a declared merge the
    later inputs that hold none. Empty where ``series_layout`` is ``None``. Never
    hashed. The type of a file is open: this module lies on an import path of
    modules that lie on no cycle, and a table reference reaches the converters."""

    def composition_of(self, entry: tuple[str, str], root: str) -> str:
        """*root*'s recorded composition for *entry*, or ``""`` when none is.

        An honest empty, and callers must treat it as **absent** rather than as a
        value: two sequences whose compositions are both unrecorded are not known
        to be alike.
        """
        return self.compositions.get(entry, {}).get(root, "")

    @property
    def op_entries(self) -> list[Entry] | None:
        """The entry list an op body reads, or ``None`` for every entry.

        An unset selector covers every indexed entry, and an op reads ``None``
        as that. A selector that named something and resolved to nothing covers
        none, and reaches the op as ``[]``. The selector's ``is_unset`` decides
        between the two, never the size of the resolution. Collapsing an empty
        resolution into ``None`` runs a misspelled group name over the whole
        dataset.

        Sorted, because an op's entry list is compared and recorded.
        """
        if self.selector.is_unset:
            return None
        return sorted(self.entries)

    @property
    def groups(self) -> set[str]:
        return {group for group, _ in self.entries}

    @property
    def sequences(self) -> set[str]:
        return {seq for _, seq in self.entries}

    @property
    def entry_keys(self) -> set[str]:
        return {make_entry_key(group, seq) for group, seq in self.entries}

    @property
    def entry_map(self) -> dict[str, tuple[str, str]]:
        return {make_entry_key(group, seq): (group, seq) for group, seq in self.entries}

    def table_schema(self, entry: Entry) -> TableSchema | None:
        """What the tracks row of *entry* records of its schema, ``None`` without one.

        A scope built with ``tracks_schemas`` alone answers with the name and no
        record.
        """
        recorded = self.table_schemas.get(entry)
        if recorded is not None:
            return recorded
        name = self.tracks_schemas.get(entry)
        return None if name is None else TableSchema(name)


@dataclass
class FeatureMeta:
    """Output metadata for a single (group, sequence) within run_feature."""

    group: str
    sequence: str
    out_path: Path


# --- Utility functions ---


def _ordering_key(value: object) -> str:
    """Total, deterministic order for already-serialized values.

    ``sorted()`` on a set of mixed or unorderable elements (dicts, or ints
    beside strings) raises. Everything reaching here has been through the
    conversion below, so it is plain JSON data and re-serializing is total.
    """
    return json.dumps(value, sort_keys=True)


def _ready(obj: object, *, strict: bool) -> object:
    """Recursively make *obj* JSON-serializable.

    ``strict`` selects the identity contract over the provenance one; see
    ``identity_ready`` and ``json_ready``.
    """
    if isinstance(obj, BaseModel):
        obj = obj.model_dump()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _ready(v, strict=strict) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        # Ordered, because a set has none of its own: iteration order varies
        # with PYTHONHASHSEED, and ``json.dumps(sort_keys=True)`` orders dict
        # keys only, so an unordered set in identity hashes differently in every
        # process. Sorted on the serialized form so heterogeneous sets work.
        return sorted((_ready(v, strict=strict) for v in obj), key=_ordering_key)
    if isinstance(obj, (list, tuple)):
        # NOT ordered. Sequence order is semantic wherever it is hashed today:
        # ``Inputs`` is a tuple whose order feeds both the digest and
        # ``storage_suffix()``, ``_frame_range`` is ``[start, end]``, and the
        # per-camera composition is mixed: its outer list is sorted and its
        # inner uid list never is. Sorting here would move identifiers and
        # corrupt that composition.
        return [_ready(v, strict=strict) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if not isinstance(obj, (str, int, float, bool, type(None))):
        if strict:
            raise TypeError(
                f"{type(obj).__name__} cannot be represented in an identity "
                f"payload. Every value of an unrepresentable type would hash "
                f"alike, so the collision would present as a cache hit serving "
                f"another run's outputs. Convert it to a JSON-representable "
                f"value (see JsonValue), or exclude it from identity with "
                f"HASH_EXCLUDE if it is a throughput knob."
            )
        return f"<{type(obj).__name__}>"
    return obj


def json_ready(obj: object) -> object:
    """Recursively make an object JSON-serializable, degrading if it cannot.

    The **provenance** contract. Used by the writers that record what ran --
    ``params.json`` and the two ``run_params.json`` files -- each of which
    writes best-effort inside a ``try/except`` that prints and continues. An
    unrepresentable value becomes a ``"<TypeName>"`` placeholder, because a
    lossy record of what ran beats no record at all.

    Never use this for identity: the placeholder is a constant, so every value
    of that type collapses to one digest. Use ``identity_ready``.
    """
    return _ready(obj, strict=False)


def identity_ready(obj: object) -> object:
    """Recursively make an object JSON-serializable, raising if it cannot.

    The **identity** contract, and the input to ``hash_params``. Differs from
    ``json_ready`` in exactly two ways, both of which are correctness rather
    than taste:

    - a set is ordered before hashing, so the digest does not vary by process
    - an unrepresentable value raises instead of collapsing to a constant

    Raises:
        TypeError: if any value cannot be represented in JSON.
    """
    return _ready(obj, strict=True)


def hash_params(d: object) -> str:
    """The 40-bit identity digest over *d*.

    **The width is fixed at 10 hex characters and does not change.** This
    function mints more than feature identity: the frame-extraction identifier,
    the TREx run id, the transcode run id, and every tracking-op id all come
    from here. The frame-extraction one is pinned outside mosaic -- the control
    plane writes it to ``AnnotationFrame.run_id`` and embeds it mid-string in
    ``image_path``, on version-controlled rows carrying keypoint annotation
    labor -- so moving it orphans annotation work rather than costing a
    recompute.

    Collision headroom is not the constraint: the namespace is one
    ``features/<name>/`` directory, where the birthday bound is 4.5e-7 at a
    thousand distinct parameter sets and reaching a tenth of a percent takes
    roughly 47,000. If a family ever does need more, widen it inside that
    family's own minter behind an identity-scheme bump, not here.
    """
    return text_digest(canonical_json(d))


def canonical_json(d: object) -> str:
    """The canonical JSON text of *d* that :func:`hash_params` digests.

    ``identity_ready`` with sorted keys. ``json.dumps`` takes no ``default=``
    fallback. A fallback stringifies the values that ``identity_ready`` rejects,
    and its raise becomes unreachable.

    Raises:
        TypeError: if any value cannot be represented in JSON.
    """
    return json.dumps(identity_ready(d), sort_keys=True)


# Process umask, read once at import (single-threaded startup). Used to restore
# sensible permissions on temp files, which ``mkstemp`` creates mode 0600.
_UMASK = os.umask(0)
os.umask(_UMASK)


def atomic_savez(final_path: Path, **arrays: object) -> None:
    """Write a compressed ``.npz`` to *final_path* atomically.

    The npz counterpart of :func:`atomic_write`, and it exists as its own function
    for one reason: ``np.savez_compressed`` handed a *path* without an ``.npz``
    suffix appends one, which would defeat the temp-then-rename entirely -- the
    bytes would land beside the temp file rather than in it. Handed an open file
    object it writes exactly there, so that is what this does.
    """
    atomic_write(final_path, _savez_writer(arrays))


def atomic_savez_digested(final_path: Path, **arrays: object) -> str:
    """Write *final_path* as :func:`atomic_savez` does, and return its digest.

    The digest is that of the staged file's bytes (:func:`file_digest`), taken
    before the rename, so a writer that renames over *final_path* after this one
    does not move it.
    """
    return atomic_write_digested(final_path, _savez_writer(arrays))


def _savez_writer(arrays: dict[str, object]) -> Callable[[Path], None]:
    """The writer of a compressed ``.npz`` of *arrays* into the temp path it is handed."""

    def write(temp: Path) -> None:
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    return write


def fill_temporary(
    final_path: Path,
    write_fn: Callable[[Path], object],
    *,
    create_parent: bool = True,
    on_staged: Callable[[Path], object] | None = None,
) -> Path:
    """Fill a temporary file beside *final_path* and return its path.

    The first half of :func:`atomic_write`, with its arguments, for a writer that
    publishes the file later. The caller moves the file over *final_path* or
    removes it. A write that fails or is interrupted removes it.

    Raises:
        FileNotFoundError: When *create_parent* is ``False`` and the parent
            directory does not exist. Nothing is created.
    """
    if create_parent:
        final_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=final_path.parent,
        prefix=atomic_temp_prefix(final_path.stem),
        suffix=ATOMIC_TEMP_SUFFIX,
    )
    os.close(fd)  # mkstemp returns an open fd; the writer reopens tmp by path
    tmp_path = Path(tmp)
    try:
        os.chmod(tmp_path, 0o666 & ~_UMASK)  # mkstemp is 0600; restore umask perms
        write_fn(tmp_path)
        if on_staged is not None:
            on_staged(tmp_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def atomic_write(
    final_path: Path,
    write_fn: Callable[[Path], object],
    *,
    create_parent: bool = True,
    on_staged: Callable[[Path], object] | None = None,
) -> None:
    """Write *final_path* atomically: *write_fn* fills a temp file, then rename.

    ``write_fn`` receives a temp path in the same directory and must write the
    full contents there. On success the temp is ``os.replace``-d onto
    *final_path* (a same-filesystem rename), so a concurrent reader never sees a
    partial file. A write that fails or is interrupted while the temp is filled
    removes it and leaves *final_path* as it was.

    The rename is :func:`~mosaic.core.pipeline.publish_temp.move_into_place`, which
    retries an ``EACCES`` or ``EBUSY`` refusal for a bounded time. A Linux CIFS
    client removes the target of a rename it retries after a refusal, so a failed
    write can leave *final_path* absent or empty there. The temp then holds the
    only copy of the new content: it is kept, and the error names it. In every
    other failure the temp is removed and *final_path* keeps its content.

    The temp name is a leading-dot, ``.tmp``-suffixed hidden file so an orphan left
    by a hard kill never matches ``*.parquet`` output filters. It names its writer,
    so that the next run of the run root removes an orphan and leaves the temp of a
    write still running
    (:func:`~mosaic.core.pipeline.atomic_temps.sweep_atomic_temps`).

    Args:
        final_path: The file to write.
        write_fn: Fills the temp path it is handed.
        create_parent: Whether to create the parent directory. The entry task
            passes ``False``: a worker writes into the run root its parent
            created, and must not recreate one that a removal deleted.
        on_staged: Called with the temp path once it is filled and before the
            rename, for a caller that records something of the bytes it is about
            to publish. An error it raises ends the write as one of *write_fn*'s.

    Raises:
        FileNotFoundError: When *create_parent* is ``False`` and the parent
            directory does not exist. Nothing is created.
        OSError: The rename failed.
    """
    temporary = fill_temporary(
        final_path, write_fn, create_parent=create_parent, on_staged=on_staged
    )
    move_into_place(temporary, final_path)


def atomic_write_digested(
    final_path: Path,
    write_fn: Callable[[Path], object],
    *,
    create_parent: bool = True,
) -> str:
    """Write *final_path* as :func:`atomic_write` does, and return the digest of its bytes.

    The digest is :func:`file_digest` of the staged file, taken before the rename.
    A writer that renames over *final_path* after this one, and a reader that digests
    *final_path* afterwards, then each see their own bytes: the digest is that of the
    file this call wrote.
    """
    digests: list[str] = []
    atomic_write(
        final_path,
        write_fn,
        create_parent=create_parent,
        on_staged=lambda staged: digests.append(file_digest(staged)),
    )
    return digests[0]


def staging_path(path: Path) -> Path:
    """The name *path* is written under until it is published beside it.

    ``.partial`` goes before the last suffix: ``labels.slp`` stages as
    ``labels.partial.slp``. The staged name keeps the suffix by which a writer,
    such as sleap-io or ffmpeg, picks its format.
    """
    return path.with_name(f"{path.stem}.partial{path.suffix}")


def coerce_np(obj: object) -> object:
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
