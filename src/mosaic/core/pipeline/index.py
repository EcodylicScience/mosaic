from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import pandas as pd

from mosaic.core.entry import Entry, entry_token, make_entry_key
from mosaic.core.manifest import UNUSABLE_LINK_ERRORS, DatasetLink
from mosaic.core.pipeline.cache_disposition import cached_entry_disposition
from mosaic.core.pipeline.composition import input_part, join_input_cells
from mosaic.core.pipeline.media_scale import (
    entry_media_scale_cells,
    scale_cameras,
)
from mosaic.core.pipeline.dataset_indexes import (
    feature_storages,
    register_reconcilable_index,
)
from mosaic.core.pipeline.index_commit import pending_count
from mosaic.core.pipeline.index_csv import (
    family_index,
    IndexCSV,
    RunIndexRowBase,
    filter_index_rows,
)
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.linked_rows import merge_linked_rows
from mosaic.core.pipeline.parquet_reader import (
    ParquetFooter,
    ParquetUnreadable,
    read_footer,
)
from mosaic.core.pipeline.param_runs import (
    RunReference,
    encode_param_runs,
    param_runs_moved,
    referred_value,
)
from mosaic.core.pipeline.series_cell import (
    MemberCells,
    encode_overlap,
    recompute_reason,
)
from mosaic.core.pipeline.storage_names import feature_slug_of
from mosaic.core.pipeline.series_layout import (
    SeriesInput,
    SeriesLayout,
    SeriesRecording,
    SeriesSide,
    run_reads_recording_series,
    series_sides,
)
from mosaic.core.pipeline.verified_view import index_present
from mosaic.core.recording import RecordingKey
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.arena_index import ArenaLookup
    from mosaic.core.pipeline.fit_scope import FitScope
    from mosaic.core.pipeline.inventory.params import InputSource, RunParams
    from mosaic.core.pipeline.tracks_index import TracksCameras


class DatasetRoots(Protocol):
    """A dataset's named roots, the one part of it that feature paths read."""

    def get_root(self, key: str, /) -> Path: ...


def feature_run_root(ds: DatasetRoots, feature_name: str, run_id: str) -> Path:
    return ds.get_root("features") / feature_name / run_id


def feature_index_path(ds: DatasetRoots, feature_name: str) -> Path:
    return ds.get_root("features") / feature_name / "index.csv"


def _may_fit(ds: Dataset, storage: str, params: RunParams) -> bool:
    """Whether the run that recorded *params* fits, as far as can be told.

    A run that depends on its scope counts as one, because it can save what it reads
    from its entries (:func:`~.fit_scope.records_fit_inputs`). A definition counts
    only when it declares ``fits``, because one that depends on its scope may save
    nothing. It is read as its sidecar declares it, so none of its code is loaded. A
    feature that is not installed, or whose recorded params build none, may fit.
    """
    from mosaic.core.pipeline.definitions.scope import definition_scope
    from mosaic.core.pipeline.fit_scope import records_fit_inputs
    from mosaic.core.pipeline.graph.resolve import build_feature

    slug = feature_slug_of(storage)
    try:
        with definition_scope(ds, load=False):
            feature = build_feature(slug, params.inputs, params.params)
    except Exception:  # any failure to build leaves the question open
        return True
    if params.definition is not None:
        return bool(getattr(feature, "fits", False))
    return records_fit_inputs(feature)


def _empty_by_params(ds: Dataset, storage: str, params: RunParams | None) -> bool:
    """Whether the run's tables are empty by what it is, not by what it read.

    A run whose feature writes no rows under its params
    (:func:`~.column_contract.writes_no_rows`), as an unmapped ``global-tsne``,
    writes an empty table for an entry whose inputs hold rows. A run without
    readable *params* counts as one when its feature can be such a run. A feature
    that is not installed counts as none, and so does a definition that sets
    ``empty_output_when``, because its sidecar does not record the attribute.
    """
    from mosaic.core.json_object import JSON_OBJECT
    from mosaic.core.pipeline.column_contract import (
        empty_output_condition,
        writes_no_rows,
    )
    from mosaic.core.pipeline.definitions.scope import definition_scope
    from mosaic.core.pipeline.graph.resolve import feature_class_for_slug

    slug = feature_slug_of(storage)
    if params is not None and params.definition is not None:
        slug = params.definition.slug
    try:
        with definition_scope(ds, load=False):
            cls = feature_class_for_slug(slug)
    except Exception:  # an unreadable definition leaves the question open
        return True
    if cls is None:
        return False
    if params is None and empty_output_condition(cls) is not None:
        return True
    recorded = {} if params is None else JSON_OBJECT.validate_python(params.params)
    return writes_no_rows(cls, recorded)


def missing_outputs_error(
    feature_name: str, run_id: str, missing: list[Path], total: int
) -> FileNotFoundError:
    """Build an actionable error for a feature run whose output files are missing.

    Raised when output files for a run are unreachable after
    ``Dataset.resolve_path``. Every file missing is the classic "dataset moved /
    synced with non-portable absolute paths" signal. Preferred over a raw
    ``FileNotFoundError`` (loud + fixable) and over silently skipping every
    entry (which would compute a downstream feature over an empty manifest).

    Args:
        feature_name: Storage name of the feature whose run is stale.
        run_id: The run whose outputs are missing.
        missing: Resolved paths that do not exist (non-empty).
        total: Total number of output rows examined for the run.
    """
    first = missing[0]
    every = "all " if len(missing) == total else ""
    return FileNotFoundError(
        f"Feature {feature_name!r} run {run_id!r}: {every}{len(missing)} of "
        f"{total} output file(s) are missing, first: {first}. The index likely "
        f"points at another machine's paths (dataset moved, or synced with "
        f"non-portable absolute paths). Repair a moved/synced dataset with "
        f"ds.make_portable() on the machine whose root matches the stored "
        f"paths, or ds.rewrite_index_paths({{old_prefix: new_prefix}}); if the "
        f"outputs were deleted, recompute the feature (or ds.reindex_features() "
        f"to drop the stale index rows)."
    )


_MAX_LISTED_MATCHES: Final = 5
"""How many matches an ambiguity names before it counts the rest.

A run root holds one output per sequence, so a hundred-sequence dataset would
otherwise put a hundred filenames in one message."""


class AmbiguousArtifactFile(ValueError):
    """A pattern that matches more than one file of a run root."""


def ambiguous_artifact_error(
    field_name: str, feature_name: str, run_root: Path, pattern: str, files: list[Path]
) -> AmbiguousArtifactFile:
    """Build an actionable error for a pattern that names more than one file.

    Args:
        field_name: The params field holding the reference.
        feature_name: Storage name of the feature that wrote the run root.
        run_root: The producer's run directory that was searched.
        pattern: The glob that matched.
        files: The matches, sorted (more than one).
    """
    listed = ", ".join(path.name for path in files[:_MAX_LISTED_MATCHES])
    if len(files) > _MAX_LISTED_MATCHES:
        listed = f"{listed}, and {len(files) - _MAX_LISTED_MATCHES} more"
    return AmbiguousArtifactFile(
        f"Field {field_name!r} references feature {feature_name!r}, whose run root "
        f"{run_root} holds {len(files)} files matching {pattern!r}: {listed}. A run "
        f"root is not a directory of named state files -- it holds one per-entry "
        f"output parquet per sequence beside whatever the feature saved -- so this "
        f"pattern does not name one artifact. Name the file: on a recipe reference "
        f'write {{"step": ..., "pattern": "<filename>"}}, and in library code use '
        f"the producing feature's pinned artifact class."
    )


def resolve_artifact_file(
    field_name: str, feature_name: str, run_root: Path, pattern: str
) -> Path | None:
    """The one file *pattern* names in *run_root*, or None when it names none.

    The single funnel every artifact reference resolves through, so a graph-driven
    run and a library-driven one cannot disagree. More than one match is refused
    rather than guessed: this used to take ``sorted(...)[0]``, which for the
    derived ``*.parquet`` glob is a per-entry output rather than the artifact the
    reference meant, and every layer downstream read it as the real thing.

    Returning ``None`` for no match is deliberate and is not the same question. A
    consumer branches on whether its field resolved, so an absent artifact is a
    state features already handle; an ambiguous one is a wrong answer.

    Args:
        field_name: The params field holding the reference.
        feature_name: Storage name of the feature that wrote the run root.
        run_root: The producer's run directory to search.
        pattern: The glob to match, already defaulted by ``ArtifactSpec``.

    Raises:
        AmbiguousArtifactFile: The pattern matched more than one file.
    """
    files = sorted(run_root.glob(pattern))
    if len(files) > 1:
        raise ambiguous_artifact_error(
            field_name, feature_name, run_root, pattern, files
        )
    return files[0] if files else None


# --- Feature Index ---


@dataclass(frozen=True, slots=True)
class FeatureIndexRow(RunIndexRowBase):
    """Typed row for the feature index CSV."""

    feature: str
    version: str
    group: str
    sequence: str
    params_hash: str
    n_rows: int = 0
    # Which hashing contract minted this row's run_id. Defaulted rather than
    # required so the five sibling row types are unaffected and every existing
    # construction site keeps working. Rows written before the marker existed
    # read back as "" -- an honest "predates the scheme", which is a more useful
    # answer than stamping the current one onto history that cannot be verified.
    # Reconstructed rows (Dataset.reindex_features) cannot know the historical
    # value and must leave it empty for the same reason.
    identity_scheme: str = ""
    # What this entry was made from, recorded and never hashed.
    #
    # ``consumed_roots`` is the feature's declaration (comma-joined, sorted);
    # ``consumed_composition`` is this entry's composition under those roots at
    # the moment it was computed. Both are empty for the forty features that
    # declare no root, which is the ordinary case and not a gap.
    #
    # Recorded rather than hashed, and the distinction is the whole design. A
    # per-frame identifier names a directory holding *every* entry, so a
    # per-entry fact in it would rename the directory that holds another
    # sequence's already-correct output. The composition each entry consumed
    # belongs beside that entry's row, where the delete set can read it and
    # delete that entry's tracks and features, not re-identify them.
    consumed_roots: str = ""
    consumed_composition: str = ""
    # The source composition of the *tracks* this entry read, copied from the tracks
    # row that recorded it. A separate column rather than folded into
    # ``consumed_composition`` on purpose: folding would make every row written
    # before this existed read as one-side-known, hence stale, and force a full
    # recompute of every tracks-consuming feature on every dataset. Empty here means
    # "predates the column" and is served with a warning, so only rows written from
    # now on are checkable. A run with a feature input or over camera views records
    # its inputs' cells joined with ``+`` in input order, the views in camera order.
    # The cell of a feature input or of a view over a run is its upstream row's own
    # (``build_manifest``).
    consumed_tracks_composition: str = ""
    # What a run's feature inputs recorded: per input in input order, joined with
    # ``+``, the upstream row's ``consumed_composition`` and
    # ``consumed_input_composition`` as ``own/inherited``, led by
    # ``media_scale=<cell>;`` (its ``consumed_media_scale``), ``join=<keys>;`` (its
    # ``consumed_summary_join``) and then ``state|`` (its ``consumed_model_state``)
    # when each is not blank: ``media_scale=<cell>;join=<keys>;state|own/inherited``
    # (``input_part`` in ``composition.py``). ``references=<cell>;`` (its
    # ``consumed_param_runs``) leads all of them when it is not blank.
    # A ``tracks`` input's part is blank, and so is the cell of a run whose every
    # part is blank. Kept apart from ``consumed_composition``, which holds this
    # run's own declared roots.
    consumed_input_composition: str = ""
    # The neighbors an overlapped run read for this entry, each by entry key with
    # its tracks composition (``neighbor_compositions`` in ``run.py``). Empty at
    # ``overlap_frames=0``, and out of the run id, like the cells above.
    consumed_neighbors: str = ""
    # The fit states a row read, spelled by ``fit_state_cell``: one part per fit
    # reference of its run, keyed by params field, holding the ``state_digest`` in
    # that fit's ``fit_scope.json``, and a ``_state`` part holding the digest of
    # the state the run itself loaded or saved when its run root has a fit
    # record. A fit's own rows carry the ``_state`` part. Blank on a row that
    # read no fit state, and on a row written before the column existed. A text
    # cell and not a path, so ``merge_linked_rows`` leaves it as stored. Out of
    # the run id, like the cells above.
    consumed_model_state: str = ""
    # The summary keys that the shared-key join of the merge joined for this entry,
    # sorted and joined with ``,`` (``summary_join_cell`` in ``loading.py``). ``""``
    # when it joined none, and for a row written before the column existed. A row
    # that ``mosaic reconcile`` found merged under the earlier rule reads
    # ``legacy:<keys>``, which ``reconcile`` alone writes. Recorded and compared
    # against the cell the entry has now, never hashed. A text cell and not a path,
    # so ``merge_linked_rows`` leaves it as stored.
    consumed_summary_join: str = ""
    # The media scale this entry read, spelled by ``media_scale_cell``
    # (``cm_per_pixel=<scale>``, or ``cm_per_pixel=unrecorded``). Blank when the row
    # read none: an explicit scale, a feature that reads none, or a row written before
    # the column existed. A non-blank cell says that the row read the media scale, so a
    # reader that does not know the feature compares it with the scale the media
    # records now, and a blank cell is never compared by such a reader. Recorded and
    # compared, never hashed, so a recalibration recomputes the entry under its run id.
    # A run that reads this row as a feature input takes the cell into its part of
    # ``consumed_input_composition`` (``input_part``), so it recomputes with this row.
    consumed_media_scale: str = ""
    # For each params field of a definition's run that names another run, what
    # the referred row of this entry held (``param_runs.py``). Blank on every
    # other row, a built-in's included. Recorded and compared, never hashed. A
    # text cell and not a path, so ``merge_linked_rows`` leaves it as stored.
    consumed_param_runs: str = ""
    # The digest of the output file's bytes, taken by the publisher from the staged
    # file before its rename (``write_parquet_digested``), or from the file for an
    # output the publisher did not write. Blank on a row written before the column
    # existed, which is read unchecked, and on the marker row of a run with no
    # per-entry output. A text cell and not a path, so ``merge_linked_rows`` leaves it
    # as stored. Recorded, never hashed.
    output_digest: str = ""
    # The installed package that supplied the feature that computed this entry, as
    # ``<distribution> <version>``. Blank for a built-in feature, a definition and a
    # class registered in Python, and on a row written before the column existed. A
    # row served from an earlier attempt keeps its cell. Recorded, never hashed.
    feature_distribution: str = ""


LEGACY_SUMMARY_JOIN: Final = "legacy:"
"""The prefix of a ``consumed_summary_join`` cell that marks an earlier merge."""


def adopt_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Bring a feature index read off disk up to the current schema, in memory.

    ``feature_index`` had no ``adopt`` hook, which was survivable while every
    added column was a string: ``_read_frame`` passes ``keep_default_na=False``
    and ``to_csv`` writes NaN as empty, so a missing string column round-trips as
    ``""``. It stops being survivable the moment one is numeric -- an absent
    column concatenated against a real row widens the integer, and ``40`` reaches
    disk as ``40.0``. The hook is cheap now and load-bearing later.

    Same shape as ``tracks_index.adopt_legacy_columns``: every column built with
    an explicit ``object`` dtype, missing ones added empty, NaN coerced, and
    off-schema columns dropped.
    """
    out = pd.DataFrame(index=df.index)
    for column in FEATURE_INDEX_COLUMNS:
        if column in df.columns:
            cells = ["" if pd.isna(cell) else cell for cell in df[column]]
        else:
            cells = [""] * len(df)
        out[column] = pd.Series(cells, index=df.index, dtype="object")
    return out


FEATURE_INDEX_COLUMNS: list[str] = [field.name for field in fields(FeatureIndexRow)]
"""The schema, in CSV order. Derived from the row so the two cannot drift."""


FEATURE_FAMILY = register_row_family(
    FeatureIndexRow,
    dedup_keys=["run_id", "group", "sequence"],
    adopt=adopt_feature_columns,
    per_entry=True,
    per_camera=False,
    output_column="abs_path",
)


def feature_index(path: Path) -> IndexCSV[FeatureIndexRow]:
    """Factory: return an IndexCSV configured for the feature index schema."""
    return family_index(path, FEATURE_FAMILY)


def list_feature_runs(ds: Dataset, feature_name: str) -> pd.DataFrame:
    return feature_index(feature_index_path(ds, feature_name)).list_runs()


def _read_feature_frame(path: Path) -> pd.DataFrame:
    """The whole index at *path*, which exists or is held by this process's records."""
    return feature_index(path).read()


def _index_is_present(path: Path) -> bool:
    """Whether the index at *path* is a file, or has records this process holds.

    An attempt writes no file until its rows are committed, and a later step of the
    process reads the records it holds.
    """
    return pending_count(path) > 0 or index_present(path)


_FEATURE_ROW_KEYS: Final = ("run_id", "group", "sequence")
"""The columns that identify a feature index row."""

_FEATURE_ROWS_PATH_COLUMNS: Final = ("abs_path",)
"""The feature index columns that name one file each."""


def _read_index_if_present(
    path: Path, read_frame: Callable[[Path], pd.DataFrame]
) -> pd.DataFrame:
    """The index at *path*, or the schema's empty frame when there is none."""
    if not _index_is_present(path):
        return pd.DataFrame(columns=FEATURE_INDEX_COLUMNS)
    return read_frame(path)


def has_feature_index(ds: Dataset, storage: str) -> bool:
    """Whether *ds* or a dataset it links has an index for the feature *storage*.

    An index that this process has records for counts although its file is absent
    (:func:`_index_is_present`).
    """
    return any(
        _index_is_present(feature_index_path(linked.dataset, storage))
        for linked in ds.lookup_order("features")
    )


def feature_rows(
    ds: Dataset,
    storage: str,
    *,
    run_id: str | None = None,
    read_frame: Callable[[Path], pd.DataFrame] = _read_feature_frame,
) -> pd.DataFrame:
    """The feature index of *storage* merged with those of the datasets *ds* links.

    Reads the index of each dataset of ``ds.lookup_order("features")`` and
    merges the frames with :func:`~mosaic.core.pipeline.linked_rows.merge_linked_rows`,
    keyed on ``(run_id, group, sequence)``: an own row shadows a linked row of the same
    run and entry, and an earlier link shadows a later one. The ``abs_path`` of a linked
    row is made absolute against its own dataset, and own cells stay as stored. Writes
    nothing.

    Args:
        ds: The reading dataset.
        storage: The feature's storage directory name.
        run_id: When set, only the rows of this run.
        read_frame: Reads the whole index at a path that exists. A caller that
            reads many indexes passes one that remembers what it read.

    Returns:
        The merged rows with a ``link_id`` column that names the link of each
        row and is ``""`` for an own row. Empty, with the schema's columns, when
        no dataset of the lookup holds a row.
    """
    merged = merge_linked_rows(
        [
            (
                linked.link_id,
                linked.dataset.base_dir,
                _read_index_if_present(
                    feature_index_path(linked.dataset, storage), read_frame
                ),
            )
            for linked in ds.lookup_order("features")
        ],
        _FEATURE_ROW_KEYS,
        _FEATURE_ROWS_PATH_COLUMNS,
    )
    if run_id is None:
        return merged
    return merged[merged["run_id"] == run_id].reset_index(drop=True)


def feature_run_rows(
    ds: Dataset,
    storage: str,
    run_id: str,
    *,
    filter_ext: str | None = None,
    scope: Scope | None = None,
) -> pd.DataFrame:
    """The merged rows of one run, as :meth:`IndexCSV.read` returns one index's.

    Args:
        ds: The reading dataset.
        storage: The feature's storage directory name.
        run_id: The run whose rows to read.
        filter_ext: Keep only rows whose ``abs_path`` ends with this suffix.
        scope: Which rows to keep. ``None`` keeps every row.

    Returns:
        The rows of :func:`feature_rows` for the run, filtered.

    Raises:
        FileNotFoundError: No dataset of the lookup has an index for *storage*,
            or none holds a row of *run_id*.
    """
    path = feature_index_path(ds, storage)
    if not has_feature_index(ds, storage):
        raise FileNotFoundError(f"Index not found: {path}")
    rows = feature_rows(ds, storage, run_id=run_id)
    if rows.empty:
        raise FileNotFoundError(f"No entries for run_id '{run_id}' in {path}")
    return filter_index_rows(rows, filter_ext=filter_ext, scope=scope)


def feature_run_roots(ds: Dataset, storage: str, run_id: str) -> tuple[Path, ...]:
    """Each existing root of a run, in lookup order, for a site that globs a pattern.

    A run directory that *ds* created and a linked one that holds the rest of
    the same run are both listed, *ds* first once it exists. A linked dataset
    whose manifest declares no ``features`` root holds no run, and is passed
    over.

    Returns:
        The run root of each dataset of ``ds.lookup_order("features")`` whose
        directory exists. Empty when none does.
    """
    roots = (
        feature_run_root(linked.dataset, storage, run_id)
        for linked in ds.lookup_order("features")
        if not linked.link_id or linked.dataset.has_root("features")
    )
    return tuple(root for root in roots if root.is_dir())


def feature_run_file(ds: Dataset, storage: str, run_id: str, name: str) -> Path | None:
    """The run-level file *name* in the first run root that holds it.

    A run-level file such as ``params.json``, a fit or a report has no entry
    key, so a read goes to the first root of :func:`feature_run_roots` that
    contains it.

    Returns:
        The file's path, or ``None`` when no root holds it.
    """
    located = feature_run_file_location(ds, storage, run_id, name)
    return None if located is None else located[1]


def feature_run_file_location(
    ds: Dataset, storage: str, run_id: str, name: str
) -> tuple[str, Path] | None:
    """The run-level file *name* in the first root that holds it, and the link.

    Returns:
        The link id of the dataset of ``ds.lookup_order("features")`` whose run
        root holds the file, ``""`` for *ds* itself, and the file's path.
        ``None`` when no root holds it.
    """
    for linked in ds.lookup_order("features"):
        candidate = feature_run_root(linked.dataset, storage, run_id) / name
        if candidate.is_file():
            return linked.link_id, candidate
    return None


@dataclass(frozen=True)
class FitReference:
    """A params field that names a pinned fit: the state a run reads from it.

    Attributes:
        field: The top-level params field holding the reference.
        feature: The fit's feature storage.
        run_id: The fit's run id.
        pattern: The glob an ``ArtifactSpec`` names in the fit's root, and
            ``None`` for a ``DefinitionModel``, whose fit saved its state into
            the run root itself.
    """

    field: str
    feature: str
    run_id: str
    pattern: str | None


@dataclass(frozen=True)
class EntryCells:
    """The cells an entry's row records of what it consumed, and its recording part.

    Attributes:
        roots: The entry's composition under the run's declared roots.
        tracks: The tracks cell: the tracks rows of the run's variants, or its
            inputs' cells joined in input order.
        inputs: The upstream-roots cell: its feature inputs' parts joined in
            input order, blank for a run whose only input is ``tracks``.
        part: The name of the recording part that holds the entry, for a run
            that reads its series across a recording
            (:func:`~.series_layout.run_reads_recording_series`) and blank for
            every other run. A fit records it so that a change of the part
            drifts the fit. Blank on both sides is absence.
    """

    roots: str
    tracks: str
    inputs: str
    part: str = ""


OWN_STATE_PART: Final = "_state"
"""The part of a fit-state cell that holds the digest of the run's own state.

No params field takes the name, since a Pydantic field cannot begin with an
underscore.
"""


def fit_state_cell(states: Mapping[str, str]) -> str:
    """The ``consumed_model_state`` cell of a row that read *states*.

    Args:
        states: Each fit the row read, keyed by its params field, and the run's
            own state under :data:`OWN_STATE_PART`, each mapped to its digest.

    Returns:
        A bare digest for one part, sorted ``field=digest`` pairs for several,
        and ``""`` when every part is blank.
    """
    from .sequence_index import encode_entry_composition

    return encode_entry_composition(states, states.keys())


def fit_state_root(ds: Dataset, reference: FitReference) -> Path | None:
    """The run root a fit reference loads its state from, in lookup order.

    For a reference with a pattern, the first root of :func:`feature_run_roots`
    in which :func:`resolve_artifact_file` finds it. For one without, the first
    root with the fit's ``fit_scope.json``. A fit writes that file after it
    saves its state.

    Returns:
        The root, or ``None`` when no root holds the state.

    Raises:
        AmbiguousArtifactFile: The pattern matches more than one file of a root.
            The message names the reference's field.
    """
    from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME

    if reference.pattern is None:
        fit_scope = feature_run_file(
            ds, reference.feature, reference.run_id, FIT_SCOPE_NAME
        )
        return None if fit_scope is None else fit_scope.parent
    for root in feature_run_roots(ds, reference.feature, reference.run_id):
        found = resolve_artifact_file(
            reference.field, reference.feature, root, reference.pattern
        )
        if found is not None:
            return root
    return None


def readable_feature_storages(ds: Dataset) -> list[str]:
    """The feature storages of *ds* and of the datasets it links, each once.

    Returns:
        The storage directories of each dataset of ``ds.lookup_order("features")``
        in that order, sorted within a dataset, the first occurrence of a name
        kept.
    """
    seen: dict[str, None] = {}
    for linked in ds.lookup_order("features"):
        seen.update(dict.fromkeys(feature_storages(linked.dataset)))
    return list(seen)


def _latest_recorded_run_id(path: Path) -> str | None:
    """The most recent run of the index at *path*, or ``None`` when it records none."""
    index = feature_index(path)
    if not index_present(index.path):
        return None
    runs = index.list_runs()
    return None if runs.empty else str(runs.iloc[0]["run_id"])


def latest_feature_run_root(ds: Dataset, feature_name: str) -> tuple[str, Path]:
    """The latest run of *feature_name* and its run root.

    The latest run of *ds* itself when its index records one, and otherwise the latest
    run of the first linked dataset whose index does. A later run in a link does not
    displace *ds*'s own work. A finished run comes before an unfinished one, as in
    :meth:`~mosaic.core.pipeline.index_csv.IndexCSV.latest_run_id`.

    Returns:
        The run's identifier and the root of the dataset that records it.

    Raises:
        FileNotFoundError: No dataset records a run and *ds* has no index.
        ValueError: No dataset records a run and *ds*'s index is empty.
    """
    for linked in ds.lookup_order("features"):
        run_id = _latest_recorded_run_id(
            feature_index_path(linked.dataset, feature_name)
        )
        if run_id is not None:
            return run_id, feature_run_root(linked.dataset, feature_name, run_id)
    run_id = feature_index(feature_index_path(ds, feature_name)).latest_run_id()
    return run_id, feature_run_root(ds, feature_name, run_id)


@dataclass(frozen=True, slots=True)
class RecordedTracksReads:
    """What one entry's feature row records reading from the tracks tables.

    Attributes:
        composition: The entry's ``consumed_tracks_composition``.
        neighbors: Its ``consumed_neighbors``, empty without overlap.
        model_state: Its ``consumed_model_state``, empty for a row that read no
            fit state.
        summary_join: Its ``consumed_summary_join``, empty when the shared-key join
            joined no summary key.
        media_scale: Its ``consumed_media_scale``, empty when the row read no media
            scale.
        param_runs: Its ``consumed_param_runs``, empty for a row of a run that
            names no other run in its params.
        inputs: Its ``consumed_input_composition``, empty without a feature
            input whose upstream records a declared root.
        output_digest: Its ``output_digest``, empty for a row written before the
            column existed.
        distribution: Its ``feature_distribution``, empty for a row that records
            no installed package.
    """

    composition: str = ""
    neighbors: str = ""
    model_state: str = ""
    summary_join: str = ""
    media_scale: str = ""
    param_runs: str = ""
    inputs: str = ""
    output_digest: str = ""
    distribution: str = ""


def recorded_tracks_reads(
    ds: Dataset, feature_name: str, run_id: str
) -> dict[tuple[str, str], RecordedTracksReads]:
    """Per entry, the cells each row recorded of what it read.

    Its own reader rather than a third element on :func:`recorded_consumption`,
    which drops every row whose ``consumed_roots`` is empty -- and that is the forty
    features this exists for.
    """
    return _tracks_reads_of(_run_rows(ds, feature_name, run_id))


def _run_rows(ds: Dataset, feature_name: str, run_id: str) -> pd.DataFrame:
    """One run's rows of its feature index and its links', empty when there are none."""
    return feature_rows(ds, feature_name, run_id=run_id)


def _tracks_reads_of(rows: pd.DataFrame) -> dict[Entry, RecordedTracksReads]:
    """Per entry, the cells that *rows* recorded of what they read."""
    return {
        (str(row["group"]), str(row["sequence"])): RecordedTracksReads(
            composition=str(row.get("consumed_tracks_composition", "")),
            neighbors=str(row.get("consumed_neighbors", "")),
            model_state=str(row.get("consumed_model_state", "")),
            summary_join=str(row.get("consumed_summary_join", "")),
            media_scale=str(row.get("consumed_media_scale", "")),
            param_runs=str(row.get("consumed_param_runs", "")),
            inputs=str(row.get("consumed_input_composition", "")),
            output_digest=str(row.get("output_digest", "")),
            distribution=str(row.get("feature_distribution", "")),
        )
        for _, row in rows.iterrows()
    }


def recorded_consumption(
    ds: Dataset, feature_name: str, run_id: str
) -> dict[tuple[str, str], tuple[tuple[str, ...], str]]:
    """What each entry of *run_id* recorded consuming: its roots, and its digest.

    One reader for the two callers that need it -- :func:`drifted_entries`, which
    compares the digest against the present, and ``run_feature``'s cache-hit
    pre-pass, which carries it forward rather than restamping a skipped entry.
    Two loops over the same three cells would be two answers to the delete set's
    walk. ``encode_entry_composition`` already makes the same argument one level
    down.

    An **absent** entry is not one recording ``""``. The first has no row at all:
    an output on disk that nothing describes, whose provenance cannot be stated.
    The second is a row written before the column existed, or one whose root was
    not establishable. Neither is evidence of change; both are for the delete set
    to fail closed on. Entries declaring no root are dropped here, having nothing
    to say.
    """
    return _consumption_of(_run_rows(ds, feature_name, run_id))


def _consumption_of(rows: pd.DataFrame) -> dict[Entry, tuple[tuple[str, ...], str]]:
    """Per entry of one run's *rows* that declares a root, its roots and digest."""
    from .sequence_index import decode_consumed_roots

    recorded: dict[Entry, tuple[tuple[str, ...], str]] = {}
    for _, row in rows.iterrows():
        roots = decode_consumed_roots(str(row.get("consumed_roots", "")))
        if not roots:
            continue
        entry = (str(row["group"]), str(row["sequence"]))
        recorded[entry] = (roots, str(row.get("consumed_composition", "")))
    return recorded


def _member_rows(
    ds: Dataset,
    universe: Iterable[Entry],
    tracks_variants: Sequence[str],
    upstream_runs: Sequence[tuple[str, str]],
) -> pd.DataFrame | None:
    """The tracks rows of the continuous groups holding *universe*, for a read.

    Read as ``build_manifest`` reads them (:func:`~.manifest.continuous_rows`),
    under the variants the inputs read. A member with two labeled variants that
    the inputs do not choose between has no rows here: a read does not raise,
    and the members that the inputs hold place themselves.
    """
    from .manifest import continuous_rows

    try:
        return continuous_rows(ds, universe, None, tracks_variants, upstream_runs)
    except ValueError:
        return None


class SeriesNow:
    """The recording as it is now, for the comparison of a series cell.

    The layout of the run's inputs (:func:`~.series_layout.series_layout`) and
    each member's cells, which ``consumed_neighbors`` records. The cells of a
    recording's members are built by one :func:`current_entry_cells` call, the
    first time any of them is asked for.
    """

    def __init__(
        self,
        reads: DriftReads,
        run_params: RunParams,
        layout: SeriesLayout,
        unreadable: frozenset[int],
    ) -> None:
        self._reads: DriftReads = reads
        self._run_params: RunParams = run_params
        self._layout: SeriesLayout = layout
        self._unreadable: frozenset[int] = unreadable
        self._recording_of: dict[str, SeriesRecording] = {
            make_entry_key(*member.entry): recording
            for recording in layout.recordings
            for member in recording.members
        }
        self._built: set[RecordingKey] = set()
        self._cells: dict[str, EntryCells] = {}

    @property
    def layout(self) -> SeriesLayout:
        """The layout of the run's inputs now."""
        return self._layout

    def sides(self, entry: Entry) -> tuple[SeriesSide, SeriesSide] | None:
        """The members before and after *entry* that a walk may read now.

        ``None`` for an entry that no recording of the layout holds.
        """
        if entry not in self._layout:
            return None
        return series_sides(self._layout, entry)

    def part_of(self, entry: Entry) -> str:
        """The name of the recording part that holds *entry* now.

        Blank for an entry that no recording of the layout holds.
        """
        return self._layout.part_of(entry) if entry in self._layout else ""

    def unreadable(self, position: int) -> bool:
        """Whether input *position*'s upstream run records no readable scope.

        Such a run reads as asked for nothing, so a member it lacks reads as an
        edge whatever its asked scope was.
        """
        return position in self._unreadable

    def cells(self, key: str) -> MemberCells:
        """The cells the member *key* would record now, blank if unknown."""
        recording = self._recording_of.get(key)
        if recording is not None and recording.key not in self._built:
            self._built.add(recording.key)
            built, _ = current_entry_cells(
                self._reads,
                self._run_params,
                [member.entry for member in recording.members],
            )
            self._cells.update(
                {make_entry_key(*entry): cells for entry, cells in built.items()}
            )
        return self._cells.get(key, EntryCells(roots="", tracks="", inputs=""))


@dataclass(frozen=True, slots=True)
class SuppliedCameras:
    """The cameras that the paths of a run's inputs name of each entry.

    Attributes:
        named: Per entry, each camera that a path names.
        unknown: The entries that a path of unknown camera supplies.
        lost: Per unknown entry of a run that read a run without rows of it now, one
            such run as ``(storage, run_id)``.
        over_views: The entries that a run over views with no recorded frame camera
            supplied anywhere on the paths, over runs or over variants
            (``RunParams.reads_views``), with those that
            :meth:`DriftReads.supplied_cameras` marks by the records behind a run
            that lost its rows.
        frame_cameras: Per entry, the cameras on whose frames the rows are. A path
            ends at a run that records its frame camera
            (``RunParams.output_frame_camera``) and brings that camera, and any
            other path brings the cameras of its tracks.
    """

    named: dict[Entry, set[str]]
    unknown: frozenset[Entry]
    lost: dict[Entry, tuple[str, str]]
    over_views: frozenset[Entry]
    frame_cameras: dict[Entry, set[str]]


@dataclass(frozen=True, slots=True)
class _ViewsBehind:
    """What the views runs behind some data say of its frame axis.

    Attributes:
        unrecorded: Whether a views run with no recorded frame camera is among them.
        cameras: The frame cameras that the others record.
    """

    unrecorded: bool = False
    cameras: frozenset[str] = frozenset()


def _runs_to_frame_camera(params: RunParams) -> tuple[tuple[str, str], ...]:
    """The data inputs of a run, none where it records its frame camera.

    The rows of such a run are on that camera's frames, whatever its inputs are on.
    """
    return () if params.output_frame_camera is not None else params.input_runs()


@dataclass(frozen=True, slots=True)
class InputCameras:
    """What the inputs of a run say of the camera behind each entry.

    Attributes:
        read: Per entry, the one camera that is read
            (:meth:`DriftReads.input_cameras`).
        mixed: Per entry, the cameras of one whose inputs name two or more, all of
            them indexed. Such an entry has no camera in *read*.
    """

    read: dict[Entry, str]
    mixed: dict[Entry, tuple[str, ...]]


class DriftReads:
    """The index reads that several :func:`drifted_entries` calls share.

    An inventory scan builds one and passes it to the call for every run: each feature
    storage's index is read once and divided by run once, the tracks cells of each set
    of variants are computed once, each root's compositions are composed once, each
    fit's ``fit_scope.json`` is read once, and the arenas lookup and the clock
    digests are each taken once. A call given none builds one for itself.

    Args:
        ds: The dataset whose indexes are read.
        feature_frame: Reads a feature storage's whole index from a path that
            exists, in this dataset and in the datasets it links. The default
            reads it through :func:`feature_index`. A scan passes the reader it
            reads the indexes with, and the file is read once.
        strict: :meth:`fit_record` raises for a record that cannot be read
            instead of reading it as none.
        mismatched_links: The links providing features that *ds* leaves out
            because their path holds another dataset. Each may hold the row
            that :meth:`param_runs_now` does not find.
        compositions: Every entry's :func:`~.sequence_index.recorded_compositions`,
            for a caller that holds them, or ``None`` to read them on first use.
    """

    def __init__(
        self,
        ds: Dataset,
        feature_frame: Callable[[Path], pd.DataFrame] = _read_feature_frame,
        *,
        strict: bool = False,
        mismatched_links: Sequence[DatasetLink] = (),
        compositions: dict[Entry, dict[str, str]] | None = None,
    ) -> None:
        self._ds: Dataset = ds
        self._feature_frame: Callable[[Path], pd.DataFrame] = feature_frame
        self._strict: bool = strict
        self._fit_records: dict[
            tuple[str, str], tuple[str, FitScope | None] | None
        ] = {}
        self._runs: dict[str, dict[str, pd.DataFrame]] = {}
        self._tracks: dict[tuple[str, ...], dict[Entry, str]] = {}
        self._cameras: dict[tuple[str, ...], dict[Entry, set[str]]] = {}
        self._held: dict[tuple[str, ...], frozenset[Entry]] = {}
        self._arena_lookup: ArenaLookup | None = None
        self._clock_digests: Mapping[Entry, str] | None = None
        self._recorded: dict[Entry, dict[str, str]] | None = compositions
        self._fit_states: dict[FitReference, str] = {}
        self._upstream_params: dict[tuple[str, str], RunParams | None] = {}
        self._asked: dict[tuple[str, str], frozenset[Entry]] = {}
        self._views_behind: dict[tuple[tuple[str, str], Entry], _ViewsBehind] = {}
        self._camera_reader: TracksCameras | None = None
        self._listed: dict[Entry, set[str]] | None = None
        self._series: tuple[RunParams, SeriesNow] | None = None
        self._entry_rows: dict[tuple[str, str], dict[Entry, tuple[str, str]]] = {}
        self._run_roots: dict[tuple[str, str], tuple[Path, ...]] = {}
        self._table_rows: dict[Entry, list[Mapping[str, object]]] | None = None
        self._settled: dict[tuple[str, str, Entry], bool] = {}
        self._unfinished: dict[tuple[str, str], bool] = {}
        self._by_params: dict[tuple[str, str], bool] = {}
        self._mismatched_links: Sequence[DatasetLink] = mismatched_links
        self._referred: dict[tuple[str, str], tuple[dict[Entry, str], bool]] = {}
        self._link_missing: bool | None = None

    @property
    def dataset(self) -> Dataset:
        """The dataset whose indexes are read."""
        return self._ds

    def _rows(self, storage: str, run_id: str) -> pd.DataFrame:
        runs = self._runs.get(storage)
        if runs is None:
            frame = feature_rows(self._ds, storage, read_frame=self._feature_frame)
            runs = (
                {}
                if frame.empty or "run_id" not in frame.columns
                else {
                    str(key): rows for key, rows in frame.groupby("run_id", sort=False)
                }
            )
            self._runs[storage] = runs
        return runs.get(run_id, pd.DataFrame())

    def tracks_reads(
        self, storage: str, run_id: str
    ) -> dict[Entry, RecordedTracksReads]:
        """What :func:`recorded_tracks_reads` returns, from the shared frame."""
        return _tracks_reads_of(self._rows(storage, run_id))

    def param_runs_now(self, references: Sequence[RunReference], entry: Entry) -> str:
        """The ``consumed_param_runs`` cell that a status read compares for *entry*.

        It names each field of *references* whose referred run has an answer. A
        run with a row of *entry* answers with that row. A run with rows of
        other entries, or one that wrote none by rule
        (:meth:`wrote_no_row_by_rule`), answers that it has none, unless a link
        that provides features is offline or mismatched and may hold the row.
        Every other field is left out, and :func:`~.param_runs.param_runs_moved`
        does not compare it.
        """
        values: dict[str, str] = {}
        for reference in references:
            digests, ran = self._referred_run(reference.feature, reference.run_id)
            digest = digests.get(entry)
            if digest is None and (not ran or self._a_link_is_missing()):
                continue
            values[reference.field] = referred_value(digest)
        return encode_param_runs(values)

    def _referred_run(self, storage: str, run_id: str) -> tuple[dict[Entry, str], bool]:
        """A referred run's digests by entry, and whether it is known to have run."""
        known = self._referred.get((storage, run_id))
        if known is None:
            digests = {
                entry: read.output_digest
                for entry, read in self.tracks_reads(storage, run_id).items()
            }
            ran = bool(digests) or self.wrote_no_row_by_rule(storage, run_id)
            known = self._referred[storage, run_id] = (digests, ran)
        return known

    def _a_link_is_missing(self) -> bool:
        """Is a link that provides features offline or mismatched now? Asked once.

        The links are opened again, because a link that opened for an earlier
        read may be offline by now and its index then reads as empty. A link
        that cannot be used counts as missing, so this read raises for none.
        """
        if self._link_missing is None:
            try:
                self._link_missing = bool(
                    self._mismatched_links
                    or self._ds.fresh_unreachable_links("features")
                )
            except UNUSABLE_LINK_ERRORS:
                self._link_missing = True
        return self._link_missing

    def fit_state(self, reference: FitReference) -> str:
        """The fit-state digest of the fit *reference* names, read once per fit.

        Read from the root :func:`fit_state_root` resolves, through the
        datasets the dataset links. A fit that no reachable root holds, a
        ``fit_scope.json`` that cannot be read and a pattern that matches more
        than one file of a root (:class:`AmbiguousArtifactFile`) read as blank:
        a status read does not raise.

        Returns:
            The digest, and ``""`` when none is recorded or readable.
        """
        from .fit_scope import FitStateUnreadable, read_fit_state_digest

        digest = self._fit_states.get(reference)
        if digest is None:
            try:
                root = fit_state_root(self._ds, reference)
                digest = "" if root is None else read_fit_state_digest(root)
            except (AmbiguousArtifactFile, FitStateUnreadable):
                digest = ""
            self._fit_states[reference] = digest
        return digest

    def fit_record(self, storage: str, run_id: str) -> FitScope | None:
        """The ``fit_scope.json`` of a run, read once per run.

        Read through :meth:`located_fit_record`.

        Returns:
            The record, and ``None`` when no dataset holds one, or, unless the
            reads are strict, when it cannot be read.

        Raises:
            FitStateUnreadable: The reads are strict and the record cannot be
                read.
        """
        located = self.located_fit_record(storage, run_id)
        return None if located is None else located[1]

    def located_fit_record(
        self, storage: str, run_id: str
    ) -> tuple[str, FitScope | None] | None:
        """The ``fit_scope.json`` of a run and the link it is under, read once.

        Read through :func:`~.fit_scope.read_located_fit_scope`, in the first
        dataset of the lookup that holds one.

        Returns:
            The link id of the dataset holding the record, ``""`` for the
            reading dataset, and the record, ``None`` when it cannot be read
            and the reads are not strict. ``None`` when no dataset holds one.

        Raises:
            FitStateUnreadable: The reads are strict and the record cannot be
                read.
        """
        from .fit_scope import read_located_fit_scope

        key = (storage, run_id)
        if key not in self._fit_records:
            self._fit_records[key] = read_located_fit_scope(
                self._ds, storage, run_id, strict=self._strict
            )
        return self._fit_records[key]

    def consumption(
        self, storage: str, run_id: str
    ) -> dict[Entry, tuple[tuple[str, ...], str]]:
        """What :func:`recorded_consumption` returns, from the shared frame."""
        return _consumption_of(self._rows(storage, run_id))

    def tracks_cells(self, variants: Sequence[str]) -> dict[Entry, str]:
        """The tracks cells of *variants*, as ``tracks_compositions`` builds them."""
        from .tracks_index import tracks_compositions

        key = tuple(sorted(set(variants)))
        cells = self._tracks.get(key)
        if cells is None:
            cells = tracks_compositions(self._ds, key)
            self._tracks[key] = cells
        return cells

    def tracks_camera_names(self, variants: Iterable[str]) -> dict[Entry, set[str]]:
        """What ``tracks_index.tracks_camera_names`` returns, read once per set."""
        from .tracks_index import tracks_camera_names

        key = tuple(sorted(set(variants)))
        names = self._cameras.get(key)
        if names is None:
            names = tracks_camera_names(self._ds, key, self._tracks_cameras_reader())
            self._cameras[key] = names
        return names

    def variant_cameras(self, variants: Iterable[str], entry: Entry) -> set[str]:
        """The cameras of the tracks that one ``tracks`` input read of *entry*.

        The rows of *variants* name them, and a blank row beside a named one
        does not count, because an input reads one row per entry. A run records
        labeled variants only, so an entry with no row of them and an unlabeled
        row may have been read from that row, so no camera is known for it.
        Where the entry has neither, as after its tables are deleted and the
        dataset reindexed, the record of each variant names them. Which variant
        held the entry is not recorded, so every one must then name a camera.
        An unlabeled row that was deleted and reindexed away leaves nothing to
        say which kind of row the entry had, so the records answer for it too.

        Args:
            variants: The tracks variants that the input's run recorded.
            entry: The ``(group, sequence)`` it read.

        Returns:
            The cameras, empty when the input's camera is unknown.
        """
        wanted = {variant for variant in variants if variant}
        rows = self.tracks_camera_names(wanted)
        if entry in rows:
            return set(rows[entry])
        # The entries that hold an unlabeled row, under no labeled variant.
        if entry in self.tracks_entries(()):
            return set()
        reader = self._tracks_cameras_reader()
        records = {reader.recorded(variant) for variant in wanted}
        return set() if "" in records else records

    def _tracks_cameras_reader(self) -> TracksCameras:
        """The reader of each tracks row's camera, shared by every question."""
        from .tracks_index import TracksCameras

        if self._camera_reader is None:
            self._camera_reader = TracksCameras(self._ds)
        return self._camera_reader

    def _listed_cameras(self, entry: Entry) -> set[str]:
        """The cameras that the media index lists for *entry*, read once."""
        from mosaic.core.media.facts_columns import read_link_cell

        if self._listed is None:
            self._listed = {}
            for row in self._ds.read_media_index():
                key = (read_link_cell(row, "group"), read_link_cell(row, "sequence"))
                self._listed.setdefault(key, set()).add(read_link_cell(row, "camera"))
        return self._listed.get(entry, set())

    def input_cameras(
        self,
        direct: Mapping[Entry, AbstractSet[str]],
        feature_inputs: Iterable[tuple[str, str]],
    ) -> dict[Entry, str]:
        """:attr:`InputCameras.read` of :meth:`input_camera_reads`."""
        return self.input_camera_reads(direct, feature_inputs).read

    def supplied_cameras(
        self,
        direct: Mapping[Entry, AbstractSet[str]],
        feature_inputs: Iterable[tuple[str, str]],
        *,
        one_per_input: bool = False,
    ) -> SuppliedCameras:
        """Every camera of the tracks that each entry of a run's inputs was made from.

        A feature input is followed back through the inputs of its run, whatever its
        output holds. Every path that supplies an entry's data counts: the run's
        ``tracks`` input, the ``tracks`` input of each run behind a feature input
        (:meth:`variant_cameras`), each input of a run that had several, and an
        input of unknown origin. The origin is unknown for a run without a
        readable ``params.json``, one written before it recorded the variants it
        read, and an input that names no run. A run supplies the entries that its
        index rows hold, and under *one_per_input* the origin of an entry is also
        unknown where a run it read lost the rows of it (:meth:`_lost_inputs`).

        A run over several cameras (``RunParams.reads_views``) holds a row of an
        entry that had data of each, so it supplies the cameras that it records
        (``RunParams.view_cameras``), whatever its inputs hold now and whatever
        *one_per_input* says. A run over views of runs is also followed into the
        run of each camera, so that an input that lost its rows leaves the entry of
        unknown camera besides.

        ``over_views`` holds the entries of the rows of a views run with no recorded
        frame camera and, under *one_per_input*, those where the run that supplied
        them lost its rows and a record still tells that such views are behind it:
        of a lost input (:meth:`_behind_views`), and of a stacked run
        (:meth:`_stacked_behind_views`). ``frame_cameras`` follows the same paths up
        to the first run of each that records its frame camera
        (``RunParams.output_frame_camera``).

        Args:
            direct: As for :meth:`input_camera_reads`.
            feature_inputs: The ``(storage, run_id)`` of each feature input.
            one_per_input: Name at most one camera per ``tracks`` input, which reads
                one row per entry. Where the variants of its run are of several
                cameras, the input is of the camera whose table the row of the run
                records (:meth:`_recorded_camera`), or of unknown camera.
        """
        from .inventory.params import RunParams, linked_run_params, upstream_runs

        named: dict[Entry, set[str]] = {}
        unknown: set[Entry] = set()
        lost: dict[Entry, tuple[str, str]] = {}
        over_views: set[Entry] = set()
        frame_cameras: dict[Entry, set[str]] = {}

        def supply(entry: Entry, cameras: AbstractSet[str], on_axis: bool) -> None:
            if not cameras:
                unknown.add(entry)
                return
            named.setdefault(entry, set()).update(cameras)
            if on_axis:
                frame_cameras.setdefault(entry, set()).update(cameras)

        for entry, cameras in direct.items():
            supply(entry, cameras, True)
        starts = list(feature_inputs)
        read_params = linked_run_params(self._ds)
        # The runs that a path reaches before any that records its frame camera.
        reached = {
            run
            for run, _ in upstream_runs(
                self._ds,
                starts,
                self._upstream_params,
                read_params=read_params,
                follow=_runs_to_frame_camera,
            )
        }
        for run, params in upstream_runs(
            self._ds,
            starts,
            self._upstream_params,
            read_params=read_params,
            follow=RunParams.input_runs,
        ):
            if params is None:
                for entry in self.tracks_reads(*run):
                    supply(entry, set(), run in reached)
                continue
            recorded = params.output_frame_camera
            if recorded is not None and run in reached:
                for entry in self.tracks_reads(*run):
                    frame_cameras.setdefault(entry, set()).add(recorded)
            # Whether what the run holds and read is on its rows' frame axis.
            on_axis = recorded is None and run in reached
            if one_per_input:
                for entry in self.tracks_reads(*run):
                    behind: list[_ViewsBehind] = []
                    if gone := self._lost_inputs(params, entry):
                        supply(entry, set(), on_axis)
                        _ = lost.setdefault(entry, gone[0])
                        # A lost run has no row to say what it supplied.
                        if on_axis:
                            behind = [
                                self._behind_views(source, entry) for source in gone
                            ]
                    elif on_axis and params.scope.stacks_inputs is True:
                        behind = [self._stacked_behind_views(params, entry)]
                    for found in behind:
                        if found.unrecorded:
                            over_views.add(entry)
                        if found.cameras:
                            frame_cameras.setdefault(entry, set()).update(found.cameras)
            sources = params.input_sources()
            if params.reads_views():
                held = self.tracks_reads(*run)
                if on_axis:
                    over_views.update(held)
                cameras = params.view_cameras()
                for entry in held:
                    supply(entry, cameras, on_axis)
                continue
            unnamed = any(
                isinstance(source, tuple) and not source[1] for source in sources
            )
            reads_tracks = "tracks" in sources
            if not (unnamed or reads_tracks):
                continue
            variants = params.consumed_tracks_variants()
            by_row = one_per_input and not self._of_one_camera(variants)
            for entry, row in self.tracks_reads(*run).items():
                if unnamed:
                    supply(entry, set(), on_axis)
                if reads_tracks:
                    if by_row:
                        # The row joins the cells of its inputs, the first one's first.
                        first = row.composition.partition("+")[0]
                        cell = first if sources[0] == "tracks" else ""
                        found_cameras = self._recorded_camera(variants, entry, cell)
                    else:
                        found_cameras = self.variant_cameras(variants, entry)
                    supply(entry, found_cameras, on_axis)
        return SuppliedCameras(
            named, frozenset(unknown), lost, frozenset(over_views), frame_cameras
        )

    def _lost_inputs(self, params: RunParams, entry: Entry) -> list[tuple[str, str]]:
        """The runs read for *entry* that are without a row of it that they owe.

        A stacked run reads each entry from the one input that holds it, and a
        declared join that keeps a row without a later input computes an entry
        without that input, so neither shows such a loss.

        Args:
            params: The ``params.json`` of a run that holds a row of *entry*.
            entry: The ``(group, sequence)`` entry.
        """
        if params.scope.stacks_inputs is True:
            return []
        sources = params.input_sources()
        if params.join is not None and params.join.missing == "keep":
            sources = sources[:1]
        return [
            source
            for source in sources
            if isinstance(source, tuple)
            and source[1]
            and entry not in self._rows_by_entry(*source)
            and not self.owes_nothing(*source, entry)
        ]

    def _behind_views(self, run: tuple[str, str], entry: Entry) -> _ViewsBehind:
        """What the views runs behind *entry* of *run* say of its frame axis.

        *run* and the runs behind its data inputs are walked, up to a run that
        records its frame camera. A stacked run leads to the inputs that hold
        *entry* now and, where none does, is answered by
        :meth:`_stacked_behind_views`. Any other run leads to every input. The
        records answer whatever rows the other runs hold. A run whose
        ``params.json`` cannot be read leads no further.
        """
        key = (run, entry)
        behind = self._views_behind.get(key)
        if behind is not None:
            return behind
        # Ends a walk of records that name each other.
        self._views_behind[key] = _ViewsBehind()
        params = self.upstream_params(*run)
        if params is None:
            behind = _ViewsBehind()
        elif params.output_frame_camera is not None:
            behind = _ViewsBehind(False, frozenset({params.output_frame_camera}))
        else:
            sources = list(params.input_runs())
            stacked = params.scope.stacks_inputs is True
            if stacked:
                sources = [
                    source
                    for source in sources
                    if entry in self._rows_by_entry(*source)
                ]
            if stacked and not sources:
                behind = self._stacked_behind_views(params, entry)
            else:
                found = [self._behind_views(source, entry) for source in sources]
                behind = _ViewsBehind(
                    params.reads_views() or any(each.unrecorded for each in found),
                    frozenset[str]().union(*(each.cameras for each in found)),
                )
        self._views_behind[key] = behind
        return behind

    def _asked_of(self, run: tuple[str, str]) -> frozenset[Entry]:
        """The entries that *run* was asked for, none for an unreadable record."""
        asked = self._asked.get(run)
        if asked is None:
            read = self.upstream_params(*run)
            asked = self._asked[run] = frozenset(
                () if read is None else read.asked_scope()
            )
        return asked

    def _stacked_behind_views(self, params: RunParams, entry: Entry) -> _ViewsBehind:
        """What views say of the axis of *entry* of a stacked run whose inputs lost it.

        A stacked run reads each entry from the one input that holds it. When no
        input holds *entry* now, it was one that was asked for it, and views are
        behind the entry when they are behind each of those whose record can be
        read. Where those differ, the supplier and so the axis is not known: the
        entry counts as over views with no recorded camera, which refuses a join
        and names no camera that the rows may not be of.

        Which input supplied the entry is not read from the run's row, so two cases
        answer by the other inputs. An input without a readable record is left out,
        so an entry that it supplied counts as over views where every other input
        that was asked for it is. An input that holds the entry now says nothing
        of views, also where it was run again with a wider scope after another
        input, over views, had supplied the entry and lost it.

        Args:
            params: The ``params.json`` of a stacked run that holds a row of *entry*.
            entry: The ``(group, sequence)`` entry.
        """
        sources: list[tuple[str, str]] = []
        for source in params.input_sources():
            # The tracks, or an input that names no run, may hold the entry.
            if not isinstance(source, tuple) or not source[1]:
                return _ViewsBehind()
            if entry in self._rows_by_entry(*source):
                return _ViewsBehind()
            sources.append(source)
        behind = [
            self._behind_views(source, entry)
            for source in sources
            if entry in self._asked_of(source)
        ]
        if not behind or not all(each.unrecorded or each.cameras for each in behind):
            return _ViewsBehind()
        cameras = {each.cameras for each in behind}
        if len(cameras) > 1:
            return _ViewsBehind(unrecorded=True)
        return _ViewsBehind(any(each.unrecorded for each in behind), cameras.pop())

    def run_cameras(self, storage: str, run_id: str) -> SuppliedCameras:
        """The cameras of the tracks behind the rows of one stored run, by entry.

        :meth:`supplied_cameras` with one camera per ``tracks`` input.
        """
        return self.supplied_cameras({}, [(storage, run_id)], one_per_input=True)

    def _of_one_camera(self, variants: Iterable[str]) -> bool:
        """Whether every row of *variants* is of one camera that is known.

        A variant without a row is of the camera that its record names.
        """
        reader = self._tracks_cameras_reader()
        cameras: set[str] = set()
        for variant in set(variants):
            held = self.tracks_camera_names((variant,)).values()
            cameras |= set[str]().union(*held) or {reader.recorded(variant)}
        return len(cameras) == 1 and "" not in cameras

    def _recorded_camera(
        self, variants: Iterable[str], entry: Entry, recorded: str
    ) -> set[str]:
        """The camera of the one table of *entry* that a run over *variants* read.

        The variants of the run are of several cameras, and the table that it read
        can be gone or written again while another variant holds the entry.

        Args:
            variants: The tracks variants that the run recorded.
            entry: The ``(group, sequence)`` it read.
            recorded: The tracks cell that its row recorded, ``""`` when that is not
                known apart from the cells of other inputs.

        Returns:
            The camera of the variant whose table holds the recorded values, empty
            when none does or when such tables name several. Without a recorded
            digest, the one camera of :meth:`variant_cameras`, empty when it names
            several.
        """
        from .tracks_index import names_table_values

        found = self.variant_cameras(variants, entry)
        if found and names_table_values(recorded):
            found = set[str]()
            for variant in set(variants):
                if self.tracks_cells((variant,)).get(entry) == recorded:
                    named = self.tracks_camera_names((variant,)).get(entry)
                    found.update(named or {""})
        return found if len(found) == 1 and "" not in found else set()

    def input_camera_reads(
        self,
        direct: Mapping[Entry, AbstractSet[str]],
        feature_inputs: Iterable[tuple[str, str]],
    ) -> InputCameras:
        """The camera of the tracks that each entry of a run's inputs was made from.

        What ``run_feature`` and the drift scan read a media scale by, chosen from
        the cameras of :meth:`supplied_cameras`.

        Args:
            direct: Per entry that the run's ``tracks`` input supplies, the
                cameras of its rows, empty when the camera is unknown.
            feature_inputs: The ``(storage, run_id)`` of each feature input.

        Returns:
            Per entry one camera. A camera that a path names and that the media
            index does not list for the entry is kept, whatever the other paths
            name, so that the run refuses it instead of reading another camera's
            scale. Of two such cameras the first in sorted order is kept.
            Otherwise the one camera that the paths name is kept. The entry is
            left out, and every camera of it is read, when they name two or none,
            or when one path names a camera and another is of unknown origin.
        """
        supplied = self.supplied_cameras(direct, feature_inputs)
        read: dict[Entry, str] = {}
        mixed: dict[Entry, tuple[str, ...]] = {}
        for entry, cameras in supplied.named.items():
            unlisted = sorted(cameras - self._listed_cameras(entry))
            if unlisted:
                read[entry] = unlisted[0]
            elif len(cameras) > 1:
                mixed[entry] = tuple(sorted(cameras))
            elif entry not in supplied.unknown:
                (read[entry],) = cameras
        return InputCameras(read=read, mixed=mixed)

    def recorded_compositions(self) -> dict[Entry, dict[str, str]]:
        """Every entry's :func:`~.sequence_index.recorded_compositions`, read once."""
        from .sequence_index import recorded_compositions

        if self._recorded is None:
            self._recorded = recorded_compositions(self._ds)
        return self._recorded

    def arena_lookup(self) -> ArenaLookup:
        """The :func:`~.arena_index.cached_arena_lookup` of the dataset, taken once."""
        from .arena_index import cached_arena_lookup

        if self._arena_lookup is None:
            self._arena_lookup = cached_arena_lookup(self._ds)
        return self._arena_lookup

    def clock_digests(self) -> Mapping[Entry, str]:
        """The clock composition of each entry that has a clock, read once.

        As :func:`~.clock_index.clocks_compositions` gives them.
        """
        from .clock_index import cached_clock_rows

        if self._clock_digests is None:
            self._clock_digests = cached_clock_rows(self._ds).digests()
        return self._clock_digests

    def upstream_params(self, storage: str, run_id: str) -> RunParams | None:
        """An upstream run's ``params.json``, ``None`` when unreadable."""
        from .inventory.params import read_linked_run_params

        key = (storage, run_id)
        if key not in self._upstream_params:
            read = read_linked_run_params(self._ds, storage, run_id) if run_id else None
            self._upstream_params[key] = None if read is None else read.params
        return self._upstream_params[key]

    def _input_universe(
        self, run_params: RunParams
    ) -> tuple[list[frozenset[Entry]], list[tuple[str, str]]]:
        """Each input's entries now, and the runs of the feature inputs."""
        variants, _ = run_params.variant_ids()
        held: list[frozenset[Entry]] = []
        runs: list[tuple[str, str]] = []
        for source in run_params.input_sources():
            if source == "tracks":
                held.append(self.tracks_entries(variants))
                continue
            runs.append(source)
            held.append(frozenset(self.tracks_reads(*source)))
        return held, runs

    def series_now(self, run_params: RunParams) -> SeriesNow:
        """The recording now, for a run that reads its series across one.

        Laid out as ``build_manifest`` lays it out: the tracks rows of the
        continuous groups the inputs hold under the variants they read, and the
        entries every input holds, through the dataset's recording rule
        (:func:`~.manifest.series_layout_over`), with each feature input's
        upstream run read once for the entries it was asked for.

        The layout of the last *run_params* object asked for is kept, so every
        call that reads one run's series shares it.

        Args:
            run_params: The run's ``params.json``, which names its inputs.

        Returns:
            The layout, and each member's cells on demand.
        """
        from .manifest import series_layout_over

        if self._series is not None and self._series[0] is run_params:
            return self._series[1]
        held, runs = self._input_universe(run_params)
        variants, _ = run_params.variant_ids()
        inputs: list[SeriesInput | None] = []
        unreadable: set[int] = set()
        feature_inputs = iter(runs)
        for position, (source, entries) in enumerate(
            zip(run_params.input_sources(), held, strict=True)
        ):
            if source == "tracks":
                inputs.append(None)
                continue
            upstream = self.upstream_params(*next(feature_inputs))
            if upstream is None:
                unreadable.add(position)
            inputs.append(SeriesInput.of_run(entries, upstream))
        universe = frozenset[Entry]().union(*held)
        now = SeriesNow(
            self,
            run_params,
            series_layout_over(
                self._ds,
                _member_rows(self._ds, universe, variants, runs),
                universe,
                inputs,
            ),
            frozenset(unreadable),
        )
        self._series = (run_params, now)
        return now

    def neighbors_now(self, run_params: RunParams) -> dict[Entry, str]:
        """The ``overlap_frames`` cell now of each entry of input 0's order.

        The neighbors are those of ``build_manifest``: over the entries input 0
        holds, or every input for a stacked run, before any scope narrows
        them (:func:`~.manifest.neighbors_of_order`), each with its tracks cell
        as :func:`~.run.neighbor_compositions` spells it.

        Args:
            run_params: The run's ``params.json``, which names its inputs.
        """
        from .manifest import neighbors_of_order
        from .tracks_index import frame_extents_of

        held, runs = self._input_universe(run_params)
        if not held:
            return {}
        order = (
            frozenset[Entry]().union(*held)
            if run_params.scope.stacks_inputs is True
            else held[0]
        )
        variants, _ = run_params.variant_ids()
        rows = _member_rows(self._ds, order, variants, runs)
        extents = {} if rows is None else frame_extents_of(rows)
        neighbors = neighbors_of_order(self._ds, order, extents)
        tracks, _, _ = _current_input_cells(self, run_params)
        by_key = {make_entry_key(*entry): cell for entry, cell in tracks.items()}
        cells: dict[Entry, str] = {}
        for entry in order:
            previous, following = neighbors.get(entry, (None, None))
            cells[entry] = encode_overlap(
                None if previous is None else make_entry_key(*previous),
                None if following is None else make_entry_key(*following),
                by_key,
            )
        return cells

    def owes_nothing(self, storage: str, run_id: str, entry: Entry) -> bool:
        """Is *entry* settled for the run: no input of the run holds a row of it?

        A run writes no index row and no output for an entry whose inputs hold no
        rows, so such an entry is not missing. It is settled when the run holds
        neither a row nor an output of it and every input the run's
        ``params.json`` names holds zero rows of it: a tracks table whose row
        records a count of zero and exists, an upstream run's row that records a
        count of zero beside its output, or an upstream run that *entry* is
        settled for in turn. A run that writes no rows under its params, as an
        unmapped ``global-tsne``, says nothing about its inputs, so its empty
        tables settle nothing. Anything unknown settles nothing: an unreadable
        ``params.json``, a run without per-entry inputs, a blank count, a missing
        row or a missing file. A run of a fitting feature settles nothing either
        until it holds ``fit_scope.json``, the record of a finished fit: a fit
        that failed or was stopped has written ``params.json`` and no row, as a
        run over entries without rows has.

        Args:
            storage: The run's feature storage directory.
            run_id: The run.
            entry: The ``(group, sequence)`` entry.
        """
        key = (storage, run_id, entry)
        known = self._settled.get(key)
        if known is None:
            known = self._settled[key] = self._owes_nothing(storage, run_id, entry)
        return known

    def owes_nothing_throughout(
        self, storage: str, run_id: str, entries: Collection[Entry]
    ) -> bool:
        """Is each of *entries* settled for the run (:meth:`owes_nothing`)?

        Returns:
            ``False`` for no entry, since that says nothing about the run.
        """
        return bool(entries) and all(
            self.owes_nothing(storage, run_id, entry) for entry in entries
        )

    def wrote_no_row_by_rule(self, storage: str, run_id: str) -> bool:
        """Does the run hold no row because every entry it was asked for is settled?

        A run writes a row per entry it computes, so one whose every entry is
        settled writes none. It ran, and an input that names it holds no entry. A
        run without a readable ``params.json`` is not one.
        """
        if self._rows_by_entry(storage, run_id):
            return False
        params = self.upstream_params(storage, run_id)
        return params is not None and self.owes_nothing_throughout(
            storage, run_id, params.asked_scope()
        )

    def _owes_nothing(self, storage: str, run_id: str, entry: Entry) -> bool:
        if entry in self._rows_by_entry(storage, run_id):
            return False
        params = self.upstream_params(storage, run_id)
        if params is None:
            return False
        views = params.reads_views()
        # Over views of variants an entry whose tables all have no rows is
        # computed and holds a row, or fails where a camera's variant has no
        # table with rows. Nothing settles it.
        if views and "tracks" in params.input_sources():
            return False
        if not self.inputs_hold_no_rows(
            params.input_sources(),
            params.consumed_tracks_variants(),
            entry,
            stacked=not views and params.scope.stacks_inputs is True,
        ):
            return False
        return not (
            self.holds_output(storage, run_id, entry)
            or self._fit_unfinished(storage, run_id, params)
        )

    def _fit_unfinished(self, storage: str, run_id: str, params: RunParams) -> bool:
        """Is the run one that fits and shows no sign of a finished fit?

        The sign is ``fit_scope.json``, or an index row, which a run writes only
        after its fit.
        """
        from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME

        known = self._unfinished.get((storage, run_id))
        if known is None:
            known = self._unfinished[storage, run_id] = (
                not self._rows_by_entry(storage, run_id)
                and feature_run_file(self._ds, storage, run_id, FIT_SCOPE_NAME) is None
                and _may_fit(self._ds, storage, params)
            )
        return known

    def holds_output(self, storage: str, run_id: str, entry: Entry) -> bool:
        """Is there an output of *entry* for the run, here or behind a link?"""
        name = f"{make_entry_key(*entry)}.parquet"
        return any((root / name).exists() for root in self._roots_of(storage, run_id))

    def output_footer(
        self, storage: str, run_id: str, entry: Entry
    ) -> ParquetFooter | None:
        """The footer of the run's output of *entry*, ``None`` where none is read."""
        name = f"{make_entry_key(*entry)}.parquet"
        for root in self._roots_of(storage, run_id):
            if (root / name).exists():
                try:
                    return read_footer(root / name)
                except ParquetUnreadable:
                    return None
        return None

    def inputs_hold_no_rows(
        self,
        sources: Sequence[InputSource],
        variants: AbstractSet[str],
        entry: Entry,
        *,
        stacked: bool = False,
    ) -> bool:
        """Does every one of *sources* hold zero rows of *entry*, as far as is known?

        The rule :meth:`owes_nothing` applies to a run's recorded inputs, for a
        run that has no record yet.

        Args:
            sources: A run's inputs in order, ``"tracks"`` or the ``(storage,
                run_id)`` of an upstream run.
            variants: The tracks variants a ``"tracks"`` input reads.
            entry: The ``(group, sequence)`` entry.
            stacked: Whether the run reads its inputs as runs over disjoint
                entries. Only the inputs that hold *entry* are then asked: those
                with a row or a table of it, or asked for it.

        Returns:
            ``False`` for no input, and for any input of unknown rows.
        """
        if stacked:
            sources = [
                source for source in sources if self._holds(source, variants, entry)
            ]
        return bool(sources) and all(
            self._table_holds_no_rows(variants, entry)
            if source == "tracks"
            else self._input_holds_no_rows(*source, entry)
            for source in sources
        )

    def _holds(
        self, source: InputSource, variants: AbstractSet[str], entry: Entry
    ) -> bool:
        """Is *entry* one of the entries that *source* answers for?"""
        if source == "tracks":
            return bool(self._tables_read(variants, entry))
        if entry in self._rows_by_entry(*source):
            return True
        params = self.upstream_params(*source)
        return params is not None and entry in params.asked_scope()

    def _input_holds_no_rows(self, storage: str, run_id: str, entry: Entry) -> bool:
        row = self._rows_by_entry(storage, run_id).get(entry)
        if row is None:
            return self.owes_nothing(storage, run_id, entry)
        from .tracks_index import count_cell

        n_rows, abs_path = row
        return (
            count_cell(n_rows) == 0
            and self._ds.resolve_path(abs_path).exists()
            and not self._writes_no_rows(storage, run_id)
        )

    def _writes_no_rows(self, storage: str, run_id: str) -> bool:
        """Are the run's tables empty by its params (:func:`_empty_by_params`)?"""
        known = self._by_params.get((storage, run_id))
        if known is None:
            known = self._by_params[storage, run_id] = _empty_by_params(
                self._ds, storage, self.upstream_params(storage, run_id)
            )
        return known

    def _table_holds_no_rows(self, variants: AbstractSet[str], entry: Entry) -> bool:
        """Does the tracks table of *entry* that a run over *variants* reads hold no rows?"""
        from .tracks_index import tables_hold_no_rows

        return tables_hold_no_rows(self._ds, self._tables_read(variants, entry))

    def _tables_read(
        self, variants: AbstractSet[str], entry: Entry
    ) -> list[Mapping[str, object]]:
        """The tracks rows of *entry* that a run over *variants* reads.

        The rows are those of *variants*, else the unlabeled one.
        """
        from .tracks_index import tracks_rows

        if self._table_rows is None:
            self._table_rows = {}
            for record in tracks_rows(self._ds).to_dict("records"):
                held = (str(record.get("group", "")), str(record.get("sequence", "")))
                self._table_rows.setdefault(held, []).append(
                    {str(column): value for column, value in record.items()}
                )
        rows = self._table_rows.get(entry, [])
        return [row for row in rows if str(row.get("run_id", "")) in variants] or [
            row for row in rows if str(row.get("run_id", "")) == ""
        ]

    def _rows_by_entry(self, storage: str, run_id: str) -> dict[Entry, tuple[str, str]]:
        """The ``n_rows`` and ``abs_path`` cells of each entry's row of a run."""
        held = self._entry_rows.get((storage, run_id))
        if held is None:
            rows = self._rows(storage, run_id)
            held = self._entry_rows[storage, run_id] = {
                (str(row.get("group", "")), str(row.get("sequence", ""))): (
                    str(row.get("n_rows", "")),
                    str(row.get("abs_path", "")),
                )
                for row in rows.to_dict("records")
            }
        return held

    def _roots_of(self, storage: str, run_id: str) -> tuple[Path, ...]:
        roots = self._run_roots.get((storage, run_id))
        if roots is None:
            roots = self._run_roots[storage, run_id] = feature_run_roots(
                self._ds, storage, run_id
            )
        return roots

    def tracks_entries(self, variants: Sequence[str]) -> frozenset[Entry]:
        """The entries the tracks index holds a row for under *variants*.

        An unlabelled row counts beside a row of *variants*, because a run
        records only the labelled variants it read. A row whose composition is
        blank counts too: it is absent from :meth:`tracks_cells` but present here.
        """
        from .tracks_index import tracks_rows

        key = tuple(sorted(set(variants)))
        held = self._held.get(key)
        if held is None:
            readable = {"", *key}
            held = frozenset(
                (str(row.get("group", "")), str(row.get("sequence", "")))
                for _, row in tracks_rows(self._ds).iterrows()
                if str(row.get("run_id", "")) in readable
            )
            self._held[key] = held
        return held


def drifted_entries(
    ds: Dataset,
    feature_name: str,
    run_id: str,
    run_params: RunParams | None,
    reads: DriftReads | None = None,
    fit_drifted: bool | None = None,
    *,
    behavior_now: Callable[[Collection[Entry]], Mapping[Entry, str]] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Entries whose sources moved since this run recorded what it consumed.

    Each entry's row is compared, channel by channel, with what the dataset
    records now, under :func:`~.cache_disposition.cached_entry_disposition`,
    the rule ``run_feature`` applies before it serves a cached entry. An entry
    is drifted when any channel says ``recompute``. The entries reported are
    those a run would recompute:

    - its declared roots: the row's ``consumed_composition`` against the
      entry's composition under those roots, composed from each root's
      ``index.csv`` through the verified view, its layout digest when a row or
      the run declares ``arenas``, and its clock digest when one declares
      ``clocks`` (:func:`~.arena_index.entry_compositions`);
    - its tracks: the row's ``consumed_tracks_composition`` against the tracks
      rows of the run's variants
      (:func:`~.tracks_index.tracks_compositions`) for a run whose only input
      is ``tracks``, or against its inputs' cells joined in input order
      (:func:`~.composition.join_input_cells`), a feature input's cell being
      its upstream row's ``consumed_tracks_composition``. The views of a run
      count as inputs, in camera order, and a view over a variant has that
      variant's cell;
    - its upstreams' roots and fit states: the row's
      ``consumed_input_composition`` against its feature inputs' parts
      (:func:`~.composition.input_part` of each upstream row's declared roots,
      inputs cell, ``consumed_model_state`` and ``consumed_summary_join``),
      joined the same way, which recomputes an entry after a fit its upstream
      read was fitted again, and after its upstream entry was merged under
      another rule. The upstream row's ``consumed_param_runs`` is in its part
      too;
    - the runs its params name: the row's ``consumed_param_runs`` against what
      the referred rows of the entry hold now, field by field
      (:meth:`DriftReads.param_runs_now`,
      :func:`~.param_runs.param_runs_moved`). A referred run that has no answer
      is not compared;
    - its merge: a row whose ``consumed_summary_join`` is
      :data:`LEGACY_SUMMARY_JOIN` followed by keys, which ``mosaic reconcile``
      writes on a row that an earlier rule merged differently. It differs from
      every cell a run writes, and it is read from the row alone, with no input
      footer;
    - its media scale: a row whose ``consumed_media_scale`` is not blank read the scale
      of its entry from the media index, and is compared with the scale the media
      records now (:func:`~.media_scale.entry_media_scale_cells`). A blank cell is not
      compared: the row read no media scale, or predates the cell, and a read that does
      not import the feature cannot tell which;
    - its fits: the row's ``consumed_model_state`` against the cell of
      :func:`fit_state_cell` over the digest each fit reference of the run
      records now (:meth:`DriftReads.fit_state`), and the run's own digest
      under :data:`OWN_STATE_PART` when the run holds a fit record
      (:meth:`DriftReads.fit_record`). A fit under an unreachable link, or
      whose record cannot be read, reads as blank.

    The neighbors cell of a row that records one is compared through
    :func:`~.series_cell.recompute_reason`, as ``run_feature`` compares it:
    against the recording now for a run that reads its series across one
    (:meth:`DriftReads.series_now`), and against the cell of the entry's
    neighbors now for an overlapped run (:meth:`DriftReads.neighbors_now`). A
    row that records none is not reported for it; ``run_feature`` computes it
    once. An entry the run's inputs no longer resolve, dropped from the tracks
    index for instance, is not reported: a run would recompute nothing for it.
    A run that intersects its inputs resolves an entry every input holds, a
    stacked run one that any input holds, and a run that declares its merge
    (``RunParams.join``) one that input 0 holds. A ``params.json`` written
    before it recorded stacking counts an entry any input holds: a false drift
    there lasts one run, which records the stacking, while counting only the
    entries every input holds misses the drift of a stacked run that nothing
    then recomputes.

    **A drifted fit reports every entry its rows hold.** A run whose fit has
    drifted (:func:`fit_drift`) is fitted again, which recomputes every entry
    it is asked for. The comparison above is skipped and each entry of its rows
    is reported, whether or not its inputs still resolve it.

    **Both sides are recorded values.** A value recomputed from the present
    would always agree with itself. Reading recorded values also keeps a status
    display free of any filesystem measurement.

    **One known side is drift**, and two blank sides are not. A row written
    before its cell existed against a present that records one is recomputed
    once, after which the row records the present. Two blanks cannot converge:
    the run serves them with a warning, and reporting them here would ask for a
    recompute that changes nothing.

    Args:
        ds: The dataset holding the run.
        feature_name: The run's feature storage.
        run_id: The run.
        run_params: The run's ``params.json``, which names its inputs and
            tracks variants. ``None`` compares the declared roots alone.
        reads: The index reads shared with other calls, or ``None`` to read
            them for this call alone.
        fit_drifted: Whether the run's fit has drifted, for a caller that
            measured it with :func:`fit_drift`, or ``None`` to measure it here.
        behavior_now: As in :func:`fit_drift`, which reads it too when this call
            measures the fit.

    Returns:
        The drifted entries, sorted.
    """
    shared = DriftReads(ds) if reads is None else reads
    recorded_roots = shared.consumption(feature_name, run_id)
    recorded_reads = shared.tracks_reads(feature_name, run_id) if run_params else {}
    fits_now = _current_fit_cell(shared, feature_name, run_id, run_params)
    entries = sorted(set(recorded_roots) | set(recorded_reads))
    if not entries:
        return ()
    if fit_drifted is None:
        fit = fit_drift(
            ds, feature_name, run_id, run_params, shared, behavior_now=behavior_now
        )
        fit_drifted = fit is not None and fit.drifted
    if fit_drifted:
        return tuple(entries)
    declared = tuple(run_params.scope.consumed_roots) if run_params else ()
    cells_now, held = current_entry_cells(
        shared,
        run_params,
        entries,
        recorded_roots={entry: roots for entry, (roots, _) in recorded_roots.items()},
        behavior_cells=None if behavior_now is None else behavior_now(entries),
    )

    neighbors_of = _neighbors_now(shared, run_params, recorded_reads, entries)
    scaled = [
        entry
        for entry in entries
        if entry in held
        and entry in recorded_reads
        and recorded_reads[entry].media_scale
    ]
    cameras: dict[Entry, str] = {}
    if scaled and run_params:
        direct: dict[Entry, set[str]] = {}
        if "tracks" in run_params.input_sources():
            variants = run_params.variant_ids()[0]
            direct = {
                entry: shared.variant_cameras(variants, entry) for entry in scaled
            }
        cameras = shared.input_cameras(direct, run_params.input_runs())
    scales_now = entry_media_scale_cells(ds, scale_cameras(scaled, cameras))
    drifted: list[tuple[str, str]] = []
    for entry in entries:
        if entry not in held:
            continue
        roots, was = recorded_roots.get(entry, (declared, ""))
        cells = cells_now[entry]
        channels = [(was, cells.roots) if roots else ("", "")]
        earlier_merge = False
        moved_neighbors = False
        moved_references = False
        if run_params is not None:
            read = recorded_reads.get(entry, RecordedTracksReads())
            channels.append((read.composition, cells.tracks))
            channels.append((read.inputs, cells.inputs))
            channels.append((read.model_state, fits_now))
            if read.media_scale:
                channels.append((read.media_scale, scales_now[entry]))
            earlier_merge = read.summary_join.startswith(LEGACY_SUMMARY_JOIN)
            moved_references = param_runs_moved(
                read.param_runs,
                shared.param_runs_now(run_params.run_references(), entry),
            )
            moved_neighbors = bool(read.neighbors) and (
                recompute_reason(
                    read.neighbors,
                    entry,
                    series=neighbors_of.series,
                    overlap=neighbors_of.overlap.get(entry, ""),
                )
                is not None
            )
        if (
            earlier_merge
            or moved_neighbors
            or moved_references
            or any(
                cached_entry_disposition(recorded, current) == "recompute"
                for recorded, current in channels
            )
        ):
            drifted.append(entry)
    return tuple(drifted)


@dataclass(frozen=True, slots=True)
class _NeighborsNow:
    """What a recorded neighbors cell is compared with, for one run.

    Attributes:
        series: The recording now, for a run that reads its series across one.
        overlap: Each entry's ``overlap_frames`` cell now, for an overlap run.
    """

    series: SeriesNow | None = None
    overlap: Mapping[Entry, str] = field(default_factory=dict[Entry, str])


def _neighbors_now(
    reads: DriftReads,
    run_params: RunParams | None,
    recorded: Mapping[Entry, RecordedTracksReads],
    entries: Sequence[Entry],
) -> _NeighborsNow:
    """The neighbors now of a run, read only if a row of it records a cell."""
    if run_params is None or not any(
        recorded[e].neighbors for e in entries if e in recorded
    ):
        return _NeighborsNow()
    if run_params.overlap_frames > 0:
        return _NeighborsNow(overlap=reads.neighbors_now(run_params))
    if run_reads_recording_series(run_params):
        return _NeighborsNow(series=reads.series_now(run_params))
    return _NeighborsNow()


def current_entry_cells(
    reads: DriftReads,
    run_params: RunParams | None,
    entries: Sequence[Entry],
    *,
    recorded_roots: Mapping[Entry, Sequence[str]] | None = None,
    tag_cells: Mapping[Entry, str] | None = None,
    behavior_cells: Mapping[Entry, str] | None = None,
) -> tuple[dict[Entry, EntryCells], frozenset[Entry]]:
    """The cells each of *entries* would record for a run of *run_params* now.

    The one construction of an entry's cells from the dataset's indexes, built
    as ``build_manifest`` builds them: the entry's composition under its
    declared roots, the tracks cell and the upstream-roots cell
    (:class:`EntryCells`). The comparison of :func:`drifted_entries` and the
    record of a fit's inputs both read it.

    A run whose only input is ``tracks`` compares its variants' tracks rows and
    no upstream roots. A run with a feature input joins each input's part in
    input order, a ``tracks`` input's roots part being blank. An entry no input
    holds has blank tracks and upstream-roots cells. A run that reads its series
    across a recording (:func:`~.series_layout.run_reads_recording_series`)
    also gives each entry the recording part that holds it now; the part is
    blank for every other run.

    Args:
        reads: The index reads shared with other calls.
        run_params: The run's ``params.json``, which names its declared roots,
            inputs and tracks variants. ``None`` builds the roots cell alone,
            under *recorded_roots*, and holds every entry.
        entries: The entries to build the cells of.
        recorded_roots: The roots an entry's row recorded, which replace the
            declared roots for that entry. An entry it leaves out is built
            under the declared roots.
        tag_cells: Each entry's digest of its named tag values, which replace
            the read of the tag table, for a caller that holds them already.
            ``None`` reads the table of the revision *run_params* records,
            when ``tags`` is among the roots in play: the latest revision of
            the origin the run read. A table that does not resolve gives a
            blank ``tags`` part.
        behavior_cells: Each entry's ``behavior`` cell, which replaces the read of
            the revisions, for a caller that holds them already or compares with
            another revision than the latest. ``None`` rebuilds the cell from the
            reads *run_params* records, when ``behavior`` is among the roots in play,
            over the latest revision of each recorded origin. A revision that does not
            resolve gives a blank ``behavior`` part.

    Returns:
        The cells of each of *entries*, and the entries the run's inputs still
        resolve: those every input holds a row for, or any input for a stacked
        run or one whose file does not say, whether or not the row records a
        composition. An entry outside it has no input to read.
    """
    from .arena_index import ARENAS_ROOT, entry_compositions
    from .clock_index import CLOCKS_ROOT
    from .sequence_index import encode_entry_composition
    from .behavior_reads import BEHAVIOR_ROOT
    from .tag_reads import TAGS_ROOT

    declared = tuple(run_params.scope.consumed_roots) if run_params else ()
    recorded: Mapping[Entry, Sequence[str]] = (
        {} if recorded_roots is None else recorded_roots
    )
    in_play = set(declared).union(*recorded.values())
    lookup = reads.arena_lookup() if ARENAS_ROOT in in_play else None
    clock_digests = reads.clock_digests() if CLOCKS_ROOT in in_play else None
    tags_in_play = TAGS_ROOT in in_play
    behavior_in_play = BEHAVIOR_ROOT in in_play
    compositions = entry_compositions(
        reads.dataset,
        entries,
        in_play,
        lookup=lookup,
        clock_digests=clock_digests,
        recorded=reads.recorded_compositions(),
        tags=run_params.tag_composition_read()
        if run_params and tags_in_play and tag_cells is None
        else None,
        behavior=run_params.behavior_composition_read()
        if run_params and behavior_in_play and behavior_cells is None
        else None,
    )
    if behavior_in_play and behavior_cells is not None:
        for entry in entries:
            if entry in behavior_cells:
                compositions.setdefault(entry, {})[BEHAVIOR_ROOT] = behavior_cells[
                    entry
                ]
    if tags_in_play and tag_cells is not None:
        for entry in entries:
            if entry in tag_cells:
                compositions.setdefault(entry, {})[TAGS_ROOT] = tag_cells[entry]
    tracks_now, inputs_now, held = (
        _current_input_cells(reads, run_params)
        if run_params
        else ({}, {}, frozenset(entries))
    )
    series = (
        reads.series_now(run_params)
        if run_params and run_reads_recording_series(run_params)
        else None
    )
    cells: dict[Entry, EntryCells] = {}
    for entry in entries:
        roots = tuple(recorded.get(entry, declared))
        cells[entry] = EntryCells(
            roots=encode_entry_composition(compositions.get(entry, {}), roots)
            if roots
            else "",
            tracks=tracks_now.get(entry, ""),
            inputs=inputs_now.get(entry, ""),
            part="" if series is None else series.part_of(entry),
        )
    return cells, held


def _current_fit_cell(
    reads: DriftReads, storage: str, run_id: str, run_params: RunParams | None
) -> str:
    """The fit-state cell a run of *storage* would record for a row now.

    Built as ``run_feature`` builds it: each fit reference of the run's
    ``params.json`` with the digest its fit records now, and the run's own
    digest when the run holds a fit record. ``""`` without params.
    """
    if run_params is None:
        return ""
    states = {
        reference.field: reads.fit_state(reference)
        for reference in run_params.fit_references()
    }
    own = reads.fit_record(storage, run_id)
    if own is not None:
        states[OWN_STATE_PART] = own.state_digest
    return fit_state_cell(states)


def _current_input_cells(
    reads: DriftReads, run_params: RunParams
) -> tuple[dict[Entry, str], dict[Entry, str], frozenset[Entry]]:
    """Per entry, the tracks cell and the upstream-roots cell a run would compare now.

    Built as ``build_manifest`` builds them: a run whose only input is ``tracks``
    compares its variants' tracks rows and no upstream roots, a run over views of
    variants joins each camera's variant in camera order and compares no
    upstream roots, and a run with a feature input or over views of runs joins
    each input's part in input order, a ``tracks`` input's roots part being
    blank. The third element holds the entries the inputs still resolve: those
    every input holds a row for, or any input for a stacked run or one whose
    file does not say, whether or not the row records a composition, and those
    input 0 holds for a run that declares its merge (``RunParams.join``), which
    keeps every entry of input 0.
    """
    tracks_variants, _ = run_params.variant_ids()
    sources = run_params.input_sources()
    if all(source == "tracks" for source in sources):
        if run_params.reads_views():
            cells = join_input_cells(
                [
                    reads.tracks_cells((variant,))
                    for _, variant in run_params.variant_views()
                ]
            )
        else:
            cells = reads.tracks_cells(tracks_variants)
        return cells, {}, reads.tracks_entries(tracks_variants)
    per_input_tracks: list[Mapping[Entry, str]] = []
    per_input_roots: list[Mapping[Entry, str]] = []
    per_input_held: list[frozenset[Entry]] = []
    for source in sources:
        if source == "tracks":
            per_input_tracks.append(reads.tracks_cells(tracks_variants))
            per_input_roots.append({})
            per_input_held.append(reads.tracks_entries(tracks_variants))
            continue
        storage, upstream_run = source
        upstream_reads = reads.tracks_reads(storage, upstream_run)
        per_input_held.append(frozenset(upstream_reads))
        upstream_roots = reads.consumption(storage, upstream_run)
        per_input_tracks.append(
            {entry: read.composition for entry, read in upstream_reads.items()}
        )
        per_input_roots.append(
            {
                entry: input_part(
                    upstream_roots.get(entry, ((), ""))[1],
                    read.inputs,
                    read.model_state,
                    read.summary_join,
                    read.media_scale,
                    read.param_runs,
                )
                for entry, read in upstream_reads.items()
            }
        )
    if run_params.join is not None:
        held = per_input_held[0]
    elif run_params.scope.stacks_inputs is not False or run_params.reads_views():
        held = frozenset[Entry]().union(*per_input_held)
    else:
        held = per_input_held[0].intersection(*per_input_held[1:])
    return (
        join_input_cells(per_input_tracks),
        join_input_cells(per_input_roots),
        held,
    )


@dataclass(frozen=True)
class FitDrift:
    """How a fit's recorded inputs compare with what the dataset holds now.

    Attributes:
        link_id: The link of the dataset that holds the fit's record, and
            ``""`` for the reading dataset.
        recorded: Whether the record holds the inputs of the fit, their cells or
            the referred tables of their entries. A fit saved before it did holds
            none and does not read as drifted.
        moved: The recorded entries whose cells or referred tables moved, sorted.
        dropped: The recorded entries the run's inputs no longer hold, sorted.
            Always empty for a run whose entry set is in its run id.
        refitted: The params fields whose fit records another state than the
            fit read, sorted.
    """

    link_id: str
    recorded: bool
    moved: tuple[Entry, ...]
    dropped: tuple[Entry, ...]
    refitted: tuple[str, ...]

    @property
    def drifted(self) -> bool:
        """Whether the fit read inputs that have changed since."""
        return self.recorded and bool(self.moved or self.dropped or self.refitted)


def fit_drift(
    ds: Dataset,
    storage: str,
    run_id: str,
    run_params: RunParams | None,
    reads: DriftReads | None = None,
    *,
    behavior_now: Callable[[Collection[Entry]], Mapping[Entry, str]] | None = None,
) -> FitDrift | None:
    """Compare the inputs a run's fit recorded with what the dataset holds now.

    The run's ``fit_scope.json`` is read from the first dataset of the lookup
    that holds it (:meth:`DriftReads.located_fit_record`). Each recorded entry
    the run's inputs still hold has its cells compared with those
    :func:`current_entry_cells` builds now, and each fit the run read has the
    digest it recorded compared with the one that fit records now
    (:meth:`DriftReads.fit_state`), each under
    :func:`~.cache_disposition.cached_entry_disposition`: a side blank on both
    is not drift, and one known side is.

    A recorded entry the inputs no longer hold is dropped for a run whose entry
    set is not in its run id: a fit pinned to its training set, or a fit that
    reads tags. A scope-dependent run resolves a new run id once an entry
    leaves, and the entry is left out of its comparison.

    A fit of a definition that names other runs also records what their rows of
    each of its entries held. Each is compared with
    :meth:`DriftReads.param_runs_now` through
    :func:`~.param_runs.param_runs_moved`, whether or not the run's inputs still
    hold the entry, and a different one is moved and never dropped. Without
    *run_params* the referred runs are unknown and this is not compared.

    Both sides are recorded values. The read writes nothing, takes no lock and
    imports no feature definition.

    Args:
        ds: The dataset reading.
        storage: The run's feature storage.
        run_id: The run.
        run_params: The run's ``params.json``, which names its inputs, its fit
            references, the runs its params name and whether its scope is in
            its run id. ``None`` compares the fits read alone.
        reads: The index reads shared with other calls, or ``None`` to read
            them for this call alone. Strict reads raise for a record that
            cannot be read.
        behavior_now: Builds the ``behavior`` cell of each entry it is given over
            the revisions that the caller resolved, or ``None`` to compare with the
            latest revision of each recorded origin. An inventory gives none, since
            it names no revision to compare with.

    Returns:
        The drift, or ``None`` when no dataset holds a readable record of the
        run.

    Raises:
        FitStateUnreadable: *reads* are strict and the record cannot be read.
    """
    shared = DriftReads(ds) if reads is None else reads
    located = shared.located_fit_record(storage, run_id)
    if located is None:
        return None
    link_id, record = located
    if record is None:
        return None
    references = (
        {reference.field: reference for reference in run_params.fit_references()}
        if run_params
        else {}
    )
    refitted = {
        read.field
        for read in record.via
        if cached_entry_disposition(
            read.state_digest,
            shared.fit_state(
                references.get(
                    read.field,
                    FitReference(
                        field=read.field,
                        feature=read.feature,
                        run_id=read.run_id,
                        pattern=None,
                    ),
                )
            ),
        )
        == "recompute"
    }
    moved: set[Entry] = set()
    dropped: set[Entry] = set()
    if record.inputs and run_params is not None:
        recorded = {(item.group, item.sequence): item.cells for item in record.inputs}
        fitted = sorted(recorded)
        cells_now, held = current_entry_cells(
            shared,
            run_params,
            fitted,
            behavior_cells=None if behavior_now is None else behavior_now(fitted),
        )
        for entry, was in recorded.items():
            if entry not in held:
                if not run_params.scope.scope_dependent:
                    dropped.add(entry)
                continue
            now = cells_now[entry]
            channels = (
                (was.roots, now.roots),
                (was.tracks, now.tracks),
                (was.inputs, now.inputs),
                (was.part, now.part),
            )
            if any(
                cached_entry_disposition(before, after) == "recompute"
                for before, after in channels
            ):
                moved.add(entry)
    if record.reference_inputs and run_params is not None:
        named = run_params.run_references()
        for item in record.reference_inputs:
            entry = (item.group, item.sequence)
            now_referred = shared.param_runs_now(named, entry)
            if param_runs_moved(item.consumed_param_runs, now_referred):
                moved.add(entry)
    return FitDrift(
        link_id=link_id,
        recorded=record.inputs is not None or record.reference_inputs is not None,
        moved=tuple(sorted(moved)),
        dropped=tuple(sorted(dropped)),
        refitted=tuple(sorted(refitted)),
    )


def refit_sample(drift: FitDrift, *, sample: int = 5) -> tuple[str, ...]:
    """The entries of *drift* a summary names: up to *sample*, moved before dropped.

    Each is named by :func:`~mosaic.core.entry.entry_token` and each group is
    sorted.
    """
    entries = [*sorted(drift.moved), *sorted(drift.dropped)]
    return tuple(
        entry_token(group, sequence) for group, sequence in entries[: max(sample, 0)]
    )


def describe_refit(
    moved: int, dropped: int, refitted: Iterable[str], named: Sequence[str]
) -> str:
    """One line saying what changed under a fit, from its counts and its sample.

    ``<moved> moved, <dropped> gone, fitted again: <fields>``, a zero count and
    an empty field list left out, then the entries *named* in parentheses with
    the count of those left out.

    Args:
        moved: How many recorded entries moved.
        dropped: How many recorded entries the inputs no longer hold.
        refitted: The params fields whose fit was fitted again.
        named: The entries to name, as :func:`refit_sample` lists them.

    Returns:
        The summary, and ``""`` when nothing changed.
    """
    parts: list[str] = []
    if moved:
        parts.append(f"{moved} moved")
    if dropped:
        parts.append(f"{dropped} gone")
    fields = sorted(refitted)
    if fields:
        parts.append(f"fitted again: {', '.join(fields)}")
    summary = ", ".join(parts)
    if not named:
        return summary
    rest = moved + dropped - len(named)
    listed = ", ".join(named) + (f" and {rest} more" if rest else "")
    return f"{summary} ({listed})"


def refit_summary(drift: FitDrift, *, sample: int = 5) -> str:
    """One line saying what changed under a fit.

    :func:`describe_refit` over the counts of *drift* and up to *sample* of its
    entries.

    Args:
        drift: The fit's drift.
        sample: How many entries to name at most.

    Returns:
        The summary, and ``""`` for a drift that names nothing.
    """
    return describe_refit(
        len(drift.moved),
        len(drift.dropped),
        drift.refitted,
        refit_sample(drift, sample=sample),
    )


# Registered with the shared registry beside the tracker indexes. One reconcile
# pass then covers every root that has an ``IndexCSV`` behind it.
register_reconcilable_index("features", feature_index)
