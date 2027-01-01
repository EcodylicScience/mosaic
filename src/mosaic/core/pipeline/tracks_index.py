"""The typed index of the standardized tracks under ``tracks/``.

Not to be confused with :mod:`mosaic.core.pipeline.tracks_raw_index`, which
indexes the *raw* uploads under ``tracks_raw/``. Every public name there carries
``tracks_raw`` so the two never read alike.

``tracks/index.csv`` was the last index in the toolkit written by hand: an
eleven-name column list projected with ``row.get(k, "")``, concatenated onto
whatever was already on disk, and written with a bare ``to_csv`` -- no lock, no
atomic rename, no run identity, and read with four different NA policies by six
different callers. It is also the only index with three producers in two
packages (a registered converter, the TREx tracker, an inference op), which is
why the row lives here rather than beside any one of them.

**One row per ``(run_id, group, sequence)``.** The triple its six sibling indexes
use. It was the ``(group, sequence)`` pair while every writer targeted one flat
``tracks/<group>__<seq>.parquet``, where a second row for an entry would have
named a file the first had already overwritten; now each variant has its own
directory and two rows describe two real tables.

Writing a second row and *resolving* one are different questions, and only the
first belongs to the writer. :func:`select_variant_rows` answers the second: an
unlabelled row loses to a labelled one, and two genuinely different recipes for
one entry refuse to be guessed between.

**Adoption is on write, tolerance is on read.** An older index is brought up to
this schema by :func:`adopt_legacy_columns`, wired in as ``IndexCSV``'s ``adopt``
hook so it runs in memory inside the write lock (in memory so the adoption and
the append commit as one atomic write: a reader never sees a widened file with
none of the appended rows). Readers go through
:func:`read_tracks_index`, which projects in memory and never touches disk -- so
listing sequences on a read-only mount works, and a legacy dataset is not
silently rewritten by someone merely looking at it.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import threading
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast, get_args, override

import numpy as np
import pandas as pd

from mosaic.core.entry import Entry, EntryKeyCollisionError
from mosaic.core.helpers import make_entry_key, text_cell, to_safe_name
from mosaic.core.pipeline.entry_cameras import (
    multi_camera_entries,
    unknown_camera_remedy,
)
from mosaic.core.pipeline.entry_keys import (
    append_refusing_key_collision,
    key_collision_at_write,
)
from mosaic.core.pipeline.verified_view import index_present, refused_opens
from mosaic.core.pose_columns import pose_column_pairs
from mosaic.core.pipeline.types.data_config import COLUMNS
from mosaic.core.pipeline.types.views import CameraViews
from mosaic.core.pipeline.parquet_reader import (
    FooterColumn,
    read_footer,
    ParquetUnreadable,
    read_parquet_column_names,
    values_digest,
)
from mosaic.core.pipeline.writers import read_parquet_table_columns
from mosaic.core.pipeline.composition import compositions_disagree
from mosaic.core.pipeline.dataset_indexes import register_reconcilable_index
from mosaic.core.pipeline.file_digest import (
    MODEL_DIGEST_HEX,
    output_digest,
    output_digest_or_blank,
)
from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    overlaid_index,
    read_committed_index,
    read_index_frame,
    stamp_with_overlay,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import (
    family_index,
    IndexCSV,
    RunIndexRowBase,
    index_records,
    project_to_schema,
)
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.index_stamp import FileStamp, IndexStamp, file_stamp
from mosaic.core.pipeline.linked_rows import LINK_ID_COLUMN, merge_linked_rows
from mosaic.core.pipeline.converted_table import (
    ConvertedOnRead,
    RecordRefused,
    SourceRow,
    SourceTableRefused,
    recorded_params,
)
from mosaic.core.pipeline.source_cells import (
    CONVERTER_PARAMS_COLUMN,
    STORAGE_COLUMN,
    SourceCompanion,
    TrackStorage,
    converter_params_cell,
    read_converter_params,
    read_source_companions,
    read_storage,
    source_companions_cell,
    storage_cell,
    table_columns_cell,
)
from mosaic.core.pipeline.raw_companions import companions_of
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS, reads_media
from mosaic.core.pipeline.tracks_axis import (
    BackfillReads,
    RuleValue,
    Unanswered,
    recorded_frames_read,
    recorded_media_frames,
    recorded_tail_loss,
)
from mosaic.core.pipeline.tracks_identity import (
    CHAINED_OPS,
    TracksRecipe,
    converted_format,
    names_model_by_path,
    read_tracks_variant,
    recipe_without_camera,
    recorded_camera,
    recorded_model_id,
    recorded_op_params,
    tracks_variant_record,
    tracks_variant_root,
)
from mosaic.core.pipeline.variant_sidecar import VariantSidecar, recorded_models
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    TimedTrackConvertParams,
    ensure_track_converters_registered,
)
from mosaic.core.pipeline.variant_rows import (
    check_variant_sidecar,
    keep_last_of_each_key,
    parse_variant_run_id,
    refuse_rows_with_inputs,
    refuse_unnamed_entry,
    validated_entries,
)
from mosaic.core.schema import (
    TableSchema,
    ensure_track_schema,
    get_track_schema,
    schema_record,
)
from mosaic.entry_points import InstalledOrigin
from mosaic.core.pipeline.sequence_index import (
    SourceRoot,
    encode_entry_composition,
    read_entry_compositions,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "DROPPED_LEGACY_COLUMNS",
    "NO_IDS",
    "ROW_TABLE_COLUMNS",
    "TRACKS_INDEX_COLUMNS",
    "TRACKS_INDEX_PATH_COLUMNS",
    "TRACKS_ROWS_PATH_COLUMNS",
    "CellBackfill",
    "CellRow",
    "FrameMeasures",
    "MeasuredTable",
    "measure_table",
    "TracksIndexRow",
    "is_source_row",
    "refuse_source_rows",
    "source_row",
    "TracksMadeWith",
    "TracksMadeWithEntry",
    "TracksRowDraft",
    "adopt_legacy_columns",
    "backfill_frames_read",
    "backfill_known_tail_loss",
    "backfill_media_frames",
    "backfill_pair_frames",
    "backfill_table_digests",
    "consumed_composition_for",
    "chained_rows",
    "changed_rows",
    "conversion_is_done",
    "recorded_companions",
    "consumed_compositions_for",
    "consumed_roots_for",
    "count_cell",
    "encode_source_roots",
    "entry_tracks_row",
    "FrameAxisFindings",
    "FrameAxisMismatch",
    "FrameAxisVerdict",
    "FrameTailShortfall",
    "AmbiguousTracksVariant",
    "TracksCameras",
    "unpinned_candidates",
    "unpinned_read",
    "UnknownCameraWarning",
    "source_variant",
    "unknown_camera_message",
    "prefer_known_rows",
    "TailAllowance",
    "frame_axis_findings",
    "frame_axis_mismatches",
    "frame_axis_verdict",
    "frame_tail_shortfalls",
    "frame_measures",
    "index_tracks_variant",
    "legacy_view",
    "media_drift",
    "read_first_frame",
    "Regridding",
    "cell_first_frames",
    "read_frames_read",
    "read_ids_per_frame",
    "read_known_tail_loss",
    "recorded_schema",
    "read_media_frames",
    "read_pair_frames",
    "located_row_table",
    "located_tracks_table",
    "read_committed_tracks_index",
    "read_tracks_index",
    "resolve_raw_files",
    "row_in_scope",
    "RecordedRow",
    "recorded_rows",
    "records_no_ids",
    "row_table",
    "row_tables",
    "rows_in_scope",
    "rows_with_tables",
    "storage_to_write",
    "select_variant_rows",
    "select_view_rows",
    "tail_allowance",
    "variant_candidate_rows",
    "variant_entry_rows",
    "variant_for_producer_run",
    "tracks_index",
    "tracks_index_path",
    "tracks_made_with",
    "tracks_row_table",
    "tracks_rows",
    "tracks_variant_location",
    "refuse_colliding_drafts",
    "RawRowRemoved",
    "write_tracks_row",
    "write_tracks_rows",
]


@dataclass(frozen=True, slots=True)
class TracksIndexRow(RunIndexRowBase):
    """One row of ``tracks/index.csv``.

    Field order is the CSV column order, after ``abs_path``/``run_id``/
    ``started_at``/``finished_at`` from the bases.

    ``run_id`` is the *tracks variant* identity from
    :mod:`mosaic.core.pipeline.tracks_identity` -- what recipe produced this
    table -- and is deliberately not the producing op's run. ``producer_run_id``
    is that: the TREx or inference run whose output this table was bridged from,
    empty for a conversion, which has no op run at all. Keeping them apart is
    what stops an op-version bump relocating every tracks table, and it is the
    column that makes a separate ``predictions`` root unnecessary.

    ``producer`` is ``convert-<src_format>``, ``trex`` or ``infer-<kind>`` --
    exactly ``parse_op_run_id(run_id).kind``, and exactly the segment of a
    variant's directory name that precedes the version. Typed a bare ``str``
    rather than a ``Literal`` because the set is open: converters register
    through ``@register_track_converter`` and inference kinds through
    ``@register_op``, so a closed alias would be a claim this module cannot
    keep.

    ``source_abs_path`` is a ``str``, not a ``Path``: "this table has no source
    file" is a real state (the inference bridge builds from an in-memory frame),
    and ``Path("")`` renders as ``"."``. It holds a path, so it is registered in
    :data:`TRACKS_INDEX_PATH_COLUMNS` for the portability rewrites.

    ``std_format`` is the track schema the table was validated under, the
    producer's declared ``output_schema``.

    ``std_format_base`` is the nearest built-in schema that ``std_format`` builds
    on, the schema itself for a built-in one, and blank for a schema that builds on
    none. ``std_format_space`` is the schema's coordinate space. A machine without
    the package that declares the schema reads both (:func:`recorded_schema`). The
    row builder takes them from the registry, or, for a schema that is not
    registered, from the record of the row that the table was made from. Blank for
    a row written before the columns. Like ``camera``, they are outside
    ``dedup_keys``, every composition and every identifier, and a release without
    the columns leaves them out when it writes the index.

    ``source_md5`` is the MD5 of the uploaded file a conversion read, copied from
    its ``tracks_raw`` row. It is blank for a table that no uploaded file
    produced.

    ``consumed_source_roots`` names the dataset *roots* this table was derived
    from, not paths -- comma-joined and sorted by :func:`encode_source_roots`.
    Roots rather than files because the question it answers is "did a change
    under ``tracks_raw`` invalidate this?", and because a multi-valued *path*
    cell would need split/rewrite/rejoin support the portability passes do not
    have. Empty means "not establishable", never "none".

    ``consumed_composition`` is what those roots *held* for this entry when the
    table was written. ``consumed_source_roots`` answers "which root would a
    change have to be under?"; only this answers "has it changed?", which is the
    question the source-change walk in :mod:`mosaic.core.pipeline.provenance`
    asks. Encoded by :func:`encode_entry_composition`, the same minter the
    feature row uses.

    **It sits on the row and never in ``run_id``**, and the distinction is forced
    rather than stylistic. A tracks variant is params-only and scope-free: one
    identity names one recipe covering many sequences, which under one variant
    legitimately hold *different* compositions. Folding a per-sequence
    value into the name would rename one recipe's whole directory because one
    other sequence's source moved -- the same reason a per-frame feature records
    its composition here rather than in its identifier.

    ``consumed_media_composition`` is what the entry's media was when a producer
    that read video, or the media facts of a conversion, wrote the table
    (:func:`media_composition_for`). It is compared through
    :func:`~mosaic.core.pipeline.composition.compositions_disagree`, so a
    re-transcode reads as drift. It is blank for a conversion of an entry
    without indexed media, for a row written before conversions recorded it, and
    where the composition cannot be established.

    ``n_keypoints`` is how many ``(poseX<k>, poseY<k>)`` pairs the table carries,
    measured from the frame as it is written. Keypoints are optional -- a
    centroid-only tracker reports none, and ``mosaic_v1`` no longer demands a
    fabricated pair -- so "does this entry have keypoints" became a question with
    no answer on disk, needing a parquet open per entry. It is recorded here for
    the same reason ``n_rows`` is.

    **A blank cell means unknown, not zero.** Rows written before this column
    existed project to ``""``, exactly as they do for ``n_rows``, so a reader
    testing for "no keypoints" must not treat a legacy row as one.

    ``frame_min`` / ``frame_max`` are the smallest and largest value of the
    table's ``frame`` column, measured from the parquet as it is written, for the
    same reason ``n_keypoints`` is. They are what lets a *continuous* group be
    put in temporal order and checked: which sequence precedes which, and whether
    the group really is one frame axis rather than several restarting at zero.
    Deriving that from the tables would need a parquet open per entry at every
    manifest build, including the builds that run before anything is computed.

    They are **text**, for the reason ``cm_per_pixel`` is text on the media
    index: zero is a real and common answer here -- it is where the first
    sequence of every recording begins -- so a numeric column could not spell
    "unknown" without inventing a sentinel. Empty means unknown, and the writer
    records empty whenever the extent could not be measured rather than
    substituting a value that reads as a measurement. :func:`read_frame_extent`
    is the only reader; it parses, and returns ``None`` for a blank.

    ``media_frames`` is how many frames the producer's tool should have read:
    the entry's media, summed over its clips, when the run read the whole entry,
    and the source's when it read a media variant that keeps every source frame
    (:attr:`~mosaic.core.pipeline.placement.EntryAxis.media_frames`). Blank for
    a run that read less on purpose, under a frame window or from a trimmed or
    decimated variant, and for a table that no tool made from media: a
    conversion, a resampling. Text, blank-is-unknown and read by
    :func:`read_media_frames`, under the rules above.

    ``frames_read`` is how many frames the producer's tool did read for this
    table, on the axis of the file it read: the frames of a TRex ``.pv``, the
    frames a runner decoded. Text, blank-is-unknown and read by
    :func:`read_frames_read`. It is passed by the producer, because only the tool
    knows it, and it is not the table's extent: a table with rows only where an
    animal was seen ends at the last sighting, however many frames the tool read
    after it. A conversion passes its converter's count of the source file's
    frames, blank for a converter that keeps no count.

    **The two come apart where a tool loses frames.** TRex under-counts every
    file it opens and reads only as many frames as it counted, which was two
    frames short of a 60-frame clip in a measured conversion. Handed a session's
    clips, it dropped the tail of each one, and the table's ``frame`` column was
    on the tracker's axis while every consumer reading pixels was on the
    media's: correct at the start of a sequence and progressively wrong after
    each clip. Measured on a six-clip fixture: 1,788 frames read where the media
    held 1,800, the offset stepping by two at every boundary.

    Recording both is what makes that visible;
    :func:`frame_axis_mismatches` is the comparison. Deliberately *recorded and
    compared* rather than enforced -- the disagreement costs nothing to anything
    computed inside the table, and refusing the table would lose the analyses
    that are perfectly sound along with the registration that is not.

    ``known_tail_loss`` is how many frames short of the end of the file it read
    this row's tool is known to stop: what its root's rule
    (``TrackingRoot.tail_loss``) gives that file's header. TRex stops short of
    the end by the file's reorder depth, and by one more when the container
    records no frame count. A shortfall within it is reported apart, by
    :func:`frame_tail_shortfalls`. Zero for a run whose tool read several files,
    which loses frames at each boundary rather than at the end. Text,
    blank-is-unknown and read by :func:`read_known_tail_loss`: blank for a
    producer that declares no loss, and for a file whose header was not read,
    which is then allowed the most the producer loses on any file
    (:func:`tail_allowance`).

    ``first_frame`` is the sequence's first frame on its recording's frame axis
    that a producer reading media numbered the table from
    (:attr:`~mosaic.core.pipeline.placement.EntryAxis.first_frame`). It moves
    when a member before the sequence in a continuous group changes length.
    :func:`media_drift` then reports the table, and a first frame past 0 enters
    the composition that a feature compares (:func:`tracks_compositions`). Text,
    blank-is-unknown and read by :func:`read_first_frame`: a conversion records
    it only for a division, the frame it moved the table by, and leaves it blank
    for every other entry, which keeps the frame numbers of its source. A tracker
    row that records a media composition and was written before this column was
    placed at frame 0.

    ``camera`` is the camera that the table was read at: the camera that a tracker's
    or an inference op's params name, copied from the variant's record
    (:func:`recorded_camera`), which owns it. An op that derives a variant from
    another writes its source row's camera. Blank for a conversion, a pooled or fused
    table, a run that named no camera and a row written before the column. A release
    without the column also leaves it blank on the rows it writes, so
    :class:`TracksCameras` reads it. It is outside ``dedup_keys`` and every
    composition.

    ``appearance_abs_path`` is the root-relative path of the row's appearance
    table, the per-instance vectors that sit beside the tracks table. Blank for
    a row with no such table, and for every row written before the column.

    ``carries_tracklets`` says whether the table's ``id`` follows one animal
    over time: ``"true"``, ``"false"``, or blank for unknown. A blank is not
    refused. :func:`read_carries_tracklets` answers it from ``producer`` where
    the producer settles the answer, and leaves it unknown for a conversion
    that does not know and for every producer that does not settle it.

    ``pair_frames`` and ``ids_per_frame`` count the animals present, measured
    from the ``frame`` and ``id`` columns as the table is written. With ``n_f``
    the distinct non-null ids at frame ``f``, ``pair_frames`` is the sum of
    ``n_f * (n_f - 1)`` over the frames, the ordered pairs a pair-level feature
    computes, and ``ids_per_frame`` is the number of distinct ``(frame, id)``
    pairs over the frames of the extent, ``frame_max - frame_min + 1``, so a
    frame with no row counts 0 and a tracklet is not counted as an animal. A row
    with a null ``id`` counts in neither cell, and its frame still counts in the
    extent. ``ids_per_frame`` is written to four decimal places. A table with no
    ``id`` column records :data:`NO_IDS` in both cells: measured, and holding no
    ids. Text and blank-is-unknown like the other count cells, and read by
    :func:`read_pair_frames`, :func:`read_ids_per_frame` and
    :func:`records_no_ids`.

    ``converter_distribution`` is the installed package that supplied the
    converter of a conversion, as the distribution's name and version,
    ``<name> <version>``. Blank for a built-in converter, for a converter that a
    caller registered in Python, and for a distribution that is unknown. It is
    provenance: recorded and never hashed, so a release of the package that
    leaves the output unchanged keeps the variant.

    ``table_digest`` is a digest of the table's column names, Arrow types and values
    (:func:`~mosaic.core.pipeline.parquet_reader.values_digest`), measured where the
    table is written and carried on the row's draft. It is what a feature compares
    beside ``consumed_composition``: a table written again from unchanged sources
    with other values reads as changed, and one written again with the same values
    under another parquet writer does not (:func:`_numbered_composition`). Blank for
    a row written before the column existed, which reads as unknown and not as a
    change, and which ``mosaic measure-tracks`` fills. It rides the row's
    composition and never an identifier, as ``consumed_composition`` does.

    ``output_digest`` is the digest of the table file's bytes
    (:func:`~mosaic.core.pipeline.file_digest.output_digest`), taken by the
    publisher from the staged file before its rename, or from the file when the
    row records a table the writer did not stage. It is what tells a table that
    another writer renamed over this one from the table the row describes, and
    unlike ``table_digest`` it moves with any change of the bytes. Blank for a row
    written before the column existed, which is read unchecked. It rides the row
    and never an identifier.

    ``storage``, ``table_columns``, ``source_companions`` and
    ``converter_params`` are blank on a row whose table is a file. A row of
    storage ``source`` (:func:`is_source_row`) records a conversion whose table
    is not stored: ``abs_path`` names where it would be, and no rule that asks
    for a file applies to it. ``table_columns`` holds the table's columns as its
    parquet footer would give them, ``source_companions`` the name and digest of
    each file beside the source, and ``converter_params`` the converter params
    that the variant's ``params.json`` lacks because they are not hashed.
    :mod:`~mosaic.core.pipeline.source_cells` writes and reads the three cells.
    """

    group: str
    sequence: str
    producer: str
    std_format: str
    std_format_base: str = ""
    std_format_space: str = ""
    producer_run_id: str = ""
    source_abs_path: str = ""
    source_md5: str = ""
    consumed_source_roots: str = ""
    n_rows: int = 0
    n_keypoints: int = 0
    consumed_composition: str = ""
    consumed_media_composition: str = ""
    frame_min: str = ""
    frame_max: str = ""
    media_frames: str = ""
    frames_read: str = ""
    known_tail_loss: str = ""
    first_frame: str = ""
    camera: str = ""
    appearance_abs_path: str = ""
    carries_tracklets: str = ""
    pair_frames: str = ""
    ids_per_frame: str = ""
    converter_distribution: str = ""
    table_digest: str = ""
    output_digest: str = ""
    storage: str = ""
    table_columns: str = ""
    source_companions: str = ""
    converter_params: str = ""

    @classmethod
    @override
    def needs_no_file(cls, cells: Mapping[str, object]) -> bool:
        """A ``source`` row records no file (:func:`is_source_row`)."""
        return is_source_row(cells)


TRACKS_INDEX_COLUMNS: Final[list[str]] = [
    field.name for field in fields(TracksIndexRow)
]
"""The schema, in CSV order. Derived from the row so the two cannot drift."""

_FRAME_MIN: Final = "frame_min"
_FRAME_MAX: Final = "frame_max"
"""The two extent cells, named once so reader and row cannot drift."""

_MEDIA_FRAMES: Final = "media_frames"
"""The media-axis length cell, named once for the same reason."""

_FRAMES_READ: Final = "frames_read"
"""The cell of the frames the producer's tool read, named once for the same reason."""

_KNOWN_TAIL_LOSS: Final = "known_tail_loss"
"""The cell of the tool's known loss at the end of its file, named once likewise."""

_FIRST_FRAME: Final = "first_frame"
"""The cell of the first frame that a table was numbered from, named once likewise."""

_MEDIA_TERM: Final = "media"
"""The term a conversion row's media composition adds to a feature's tracks cell."""

_TABLE_TERM: Final = "table"
"""The term a row's table digest adds to a feature's tracks cell."""

_TABLE_DIGEST: Final = "table_digest"
"""The cell of the digest of a table's values, named once likewise."""

_CAMERA: Final = "camera"
"""The cell of the camera that a table was read at, named once likewise."""

_STD_FORMAT: Final = "std_format"
_STD_FORMAT_BASE: Final = "std_format_base"
_STD_FORMAT_SPACE: Final = "std_format_space"
"""The cells of a table's schema and of its record, named once likewise."""


def recorded_schema(row: Mapping[str, object] | pd.Series) -> TableSchema:
    """The schema that a tracks *row* records, with the record's blanks kept.

    The only reader of ``std_format_base`` and ``std_format_space``.
    """
    return TableSchema(
        name=text_cell(row.get(_STD_FORMAT)),
        base=text_cell(row.get(_STD_FORMAT_BASE)),
        space=text_cell(row.get(_STD_FORMAT_SPACE)),
    )


_CARRIES_TRACKLETS: Final = "carries_tracklets"
"""The cell recording whether ids follow an animal, named once likewise."""

_PAIR_FRAMES: Final = "pair_frames"
_IDS_PER_FRAME: Final = "ids_per_frame"
"""The two cells of the animals present per frame, named once likewise."""

NO_IDS: Final = "none"
"""What both cells hold for a table with no ``id`` column: measured, no ids."""

_IDS_PER_FRAME_DIGITS: Final = 4
"""The decimal places that ``ids_per_frame`` is written to."""

_TRACKLETS_TRUE: Final = "true"
_TRACKLETS_FALSE: Final = "false"
"""The two answers that a cell spells. Any other cell reads as unknown."""

PRODUCERS_WITHOUT_TRACKLETS: Final[frozenset[str]] = frozenset(
    {"infer-pose", "infer-points", "infer-localizer"}
)
"""Producers whose ids never follow an animal: a detection number, or always 0."""

PRODUCERS_WITH_TRACKLETS: Final[frozenset[str]] = frozenset(
    {"trex", "ultralytics", "litpose"}
)
"""Producers whose ids follow an animal.

``litpose`` writes one ``id`` 0 track per video, which names one animal over time.
"""

TRACKS_INDEX_PATH_COLUMNS: Final[tuple[str, ...]] = (
    "source_abs_path",
    "appearance_abs_path",
)
"""Path-bearing columns beyond ``abs_path``.

Named here because ``Dataset``'s two path-rewriting passes and the tracks
reconciler read raw CSVs and have no row class to ask. A path column of
:class:`TracksIndexRow` missing from this tuple keeps its old path after a
reindex, a relocation or a re-address. ``consumed_source_roots`` is absent
because it holds root keys, which no machine move changes.
"""

TRACKS_ROWS_PATH_COLUMNS: Final[tuple[str, ...]] = (
    "abs_path",
    *TRACKS_INDEX_PATH_COLUMNS,
)
"""The path columns of a linked row that :func:`tracks_rows` anchors at its dataset.

``abs_path`` and :data:`TRACKS_INDEX_PATH_COLUMNS`, the columns the portability
passes rewrite, so the two cannot name different columns.
"""

_TRACKS_ROW_KEYS: Final[tuple[str, ...]] = ("run_id", "group", "sequence")
"""The columns that identify a tracks row across a dataset and its links."""

_ROOT_SEPARATOR: Final = ","
"""Comma, matching every other multi-valued index cell in the toolkit.

pandas quotes a comma-bearing cell and both readers restore it intact, and a
dataset root key can never contain one.
"""


def is_source_row(row: CellRow) -> bool:
    """Whether *row* records a conversion whose table is not stored.

    Every rule that asks for the file of a row asks this first.

    Raises:
        ValueError: If the ``storage`` cell does not parse.
    """
    return read_storage(row.get(STORAGE_COLUMN)) == "source"


def source_row(ds: Dataset, row: CellRow) -> SourceRow:
    """The ``source`` row *row* as a remedy names it.

    The params are read from the variant's ``params.json``, in the linked dataset
    for a linked row, and from the row's ``converter_params``. Writes nothing.

    Args:
        ds: The dataset that reads the row.
        row: A row of :func:`tracks_rows` or of :func:`read_tracks_index`.

    Returns:
        The row, with ``unresolved`` set where no command repeats its conversion.
    """
    entry = (text_cell(row.get("group")), text_cell(row.get("sequence")))
    variant = text_cell(row.get("run_id"))
    producer = text_cell(row.get("producer"))
    link = text_cell(row.get(LINK_ID_COLUMN))
    src_format = converted_format(producer) or ""
    holder: Dataset | None = ds
    if link:
        holder = next(
            (
                linked.dataset
                for linked in ds.lookup_order("tracks")
                if linked.link_id == link
            ),
            None,
        )
    found = SourceRow(entry, variant, src_format, ds.manifest_path, link=link)
    # A linked dataset can leave after it was opened, and resolving a root of one
    # without its manifest makes a directory in the manifest's place.
    if holder is None or (link and not holder.manifest_path.is_file()):
        return dataclasses.replace(found, unresolved="the link cannot be reached")
    tracks_root = holder.get_root("tracks")
    found = dataclasses.replace(
        found,
        record=tracks_variant_record(tracks_root, variant),
        link_manifest=holder.manifest_path if link else None,
    )
    if not src_format:
        cause = f"the row records no converter: {producer!r}"
        return dataclasses.replace(found, unresolved=cause)
    try:
        _, params = recorded_params(
            variant,
            src_format,
            read_tracks_variant(tracks_root, variant),
            read_converter_params(row.get(CONVERTER_PARAMS_COLUMN)),
            entry=entry,
            manifest=holder.manifest_path,
        )
    except RecordRefused as error:
        return dataclasses.replace(
            found,
            unresolved=error.cause,
            recorded_version=error.recorded_version,
            installed_version=error.installed_version,
        )
    except ValueError as error:
        return dataclasses.replace(found, unresolved=str(error))
    return dataclasses.replace(found, params_json=params.model_dump_json())


def refuse_source_rows(ds: Dataset, rows: Iterable[CellRow], reader: str) -> None:
    """Refuse the ``source`` rows of *rows*, for a reader that opens stored files.

    Args:
        ds: The dataset that reads the rows.
        rows: The rows whose tables *reader* is about to read.
        reader: What needs the stored tables.

    Raises:
        SourceTableRefused: Naming every entry of a ``source`` row.
        ValueError: If a ``storage`` cell does not parse.
    """
    refused = [source_row(ds, row) for row in rows if is_source_row(row)]
    if refused:
        raise SourceTableRefused(refused, reader)


DROPPED_LEGACY_COLUMNS: Final[tuple[str, ...]] = (
    "group_safe",
    "sequence_safe",
    "collection",
    "collection_safe",
)
"""What the hand-written writer emitted that this schema deliberately does not.

Recorded rather than merely omitted, so a reader of an old index knows these were
dropped on purpose and where the two that mattered went. ``group_safe`` and
``sequence_safe`` are pure functions of ``group``/``sequence`` -- the old writer
recomputed them on every write rather than trusting its caller, so they were a
cache, and :func:`legacy_view` re-derives them. ``collection`` and
``collection_safe`` duplicated either ``group`` or the raw file's grouping hint
and had no reader anywhere: not in the toolkit, its tests, its notebooks, or the
sibling repos.
"""


def tracks_index_path(ds: Dataset) -> Path:
    """Where the standardized-tracks index lives."""
    return ds.get_root("tracks") / "index.csv"


def tracks_index(path: Path) -> IndexCSV[TracksIndexRow]:
    """Factory: an ``IndexCSV`` configured for the tracks schema.

    ``dedup_keys`` is the ``run_id``-led triple its six sibling indexes use.
    Each variant has its own directory, so two rows for one entry describe two
    real tables.

    Which row an entry *resolves* to is a separate question, and not one the
    writer can answer -- see :func:`select_variant_rows`.
    """
    return family_index(path, TRACKS_FAMILY)


def encode_source_roots(roots: Iterable[str]) -> str:
    """Encode dataset root keys into one ``consumed_source_roots`` cell.

    Sorted and deduplicated, so one set of roots has one spelling however the
    caller ordered them -- the same reason identity payloads sort their
    collections.
    """
    return _ROOT_SEPARATOR.join(sorted({root for root in roots if root}))


def consumed_roots_for(ds: Dataset, paths: Iterable[Path | str]) -> tuple[str, ...]:
    """Which declared roots contain *paths*.

    Longest-prefix wins, because roots nest: ``trex`` defaults under
    ``tracks_raw/`` and ``frames`` under ``media/``, so a shortest-match answer
    would name the parent and lose what actually produced the file. A path under
    no declared root contributes nothing -- an honest omission rather than a
    guess.
    """
    roots: list[tuple[Path, str]] = []
    for key in ds.roots:
        try:
            roots.append((ds.get_root(key).resolve(), key))
        except (KeyError, OSError):
            continue
    found: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        candidate = ds.resolve_path(raw).resolve()
        best: tuple[int, str] | None = None
        for root_path, key in roots:
            if candidate == root_path or root_path in candidate.parents:
                depth = len(root_path.parts)
                if best is None or depth > best[0]:
                    best = (depth, key)
        if best is not None:
            found.add(best[1])
    return tuple(sorted(found))


def adopt_legacy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Bring a frame read off disk up to the current schema, in memory.

    Wired in as ``IndexCSV``'s ``adopt`` hook, so it runs inside the write lock
    and its result is written by the ``write_index_file`` that ends that block.
    Idempotent: a frame already in schema is projected onto itself.

    Four things happen, and each is load-bearing:

    1. **Missing columns are added empty.** A row that predates a column has no
       honest value for it, and ``""`` is what the rest of the toolkit already
       uses to mean "predates the scheme".
    2. **NaN is coerced to ``""``.** Not merely defensive: the previous writer
       concatenated an eleven-key row onto a frame it had read with default NA
       handling, so real NaN is *already on disk* in the widened columns.
    3. **Off-schema columns are dropped**, including the four the old writer
       emitted (see ``_DROPPED_LEGACY_COLUMNS``). Destructive, deliberately, and
       recoverable: :func:`legacy_view` re-derives the two that had a reader.

    It deliberately does **not** collapse duplicates. It did while an entry could
    only have one row -- keep-last, which is what every reader effectively did
    with a duplicate written before string columns were read as strings. Now that
    two variants of one sequence are two real tables in two directories, dropping
    one here would discard a row silently on the way *in*, since this is
    ``IndexCSV``'s ``adopt`` hook and runs on write as well as on read. Choosing
    between rows moved to :func:`select_variant_rows`, which is a read concern and
    can refuse.

    Returns a frame carrying every schema column -- the contract ``IndexCSV``
    requires, because a partial adoption still leaves ``list_runs`` and
    ``latest_run_id`` raising on ``finished_at``. The projection itself is
    :func:`project_to_schema`, shared with the other typed indexes.
    """
    return project_to_schema(df, TRACKS_INDEX_COLUMNS)


def _claim_directory(ds: Dataset, cells: Mapping[str, str]) -> Path | None:
    """The directory in which the producer of a table claimed its entry, if it did.

    A tracker or an inference run keeps the working directory of each entry of its
    run under the root of its kind, which is also the row's ``producer``. A
    conversion has no run, and claims no directory.
    """
    producer = cells.get("producer", "")
    run_id = cells.get("producer_run_id", "")
    if not producer or not run_id or not ds.has_root(producer):
        return None
    return (
        ds.get_root(producer)
        / run_id
        / make_entry_key(cells.get("group", ""), cells.get("sequence", ""))
    )


TRACKS_FAMILY = register_row_family(
    TracksIndexRow,
    dedup_keys=["run_id", "group", "sequence"],
    adopt=adopt_legacy_columns,
    refuses_key_collision=True,
    per_entry=True,
    per_camera=False,
    output_column="abs_path",
    claim_directory=_claim_directory,
)


class AmbiguousTracksVariant(ValueError):
    """One entry carries two recipes, and the caller named neither.

    Attributes:
        entry: The ``(group, sequence)`` with no single answer.
        variants: Its recipes, sorted.
    """

    def __init__(self, entry: Entry, variants: Sequence[str]) -> None:
        self.entry: Entry = entry
        self.variants: tuple[str, ...] = tuple(variants)
        super().__init__(_ambiguous_variant_message(entry, list(variants)))


_MULTI_CAMERA_CACHE: Final[
    dict[Path, tuple[tuple[FileStamp, IndexStamp], frozenset[Entry]]]
] = {}
"""This process's multi-camera entries of each media index."""

_MULTI_CAMERA_LOCK: Final = threading.Lock()


def _cached_multi_camera_entries(ds: Dataset) -> frozenset[Entry]:
    """The entries that the media index of *ds* lists with two or more cameras.

    The index is read again only when the file or the process's pending records
    of it change, so a caller that asks once per entry reads it once. Entries read
    while the open of the index was refused are returned and not held.
    """
    media_root = ds.resolve_media_root()
    if not ds.has_root(media_root):
        return frozenset()
    path = ds.get_root(media_root) / "index.csv"
    with _MULTI_CAMERA_LOCK:
        stamps = (file_stamp(path), stamp_with_overlay(path))
        cached = _MULTI_CAMERA_CACHE.get(path)
        if cached is not None and cached[0] == stamps:
            return cached[1]
        with refused_opens() as refused:
            entries = frozenset(multi_camera_entries(ds))
        if not refused:
            _MULTI_CAMERA_CACHE[path] = (stamps, entries)
        return entries


_CAMERA_COLUMNS: Final = (
    "run_id",
    "group",
    "sequence",
    "producer",
    _CAMERA,
    "link_id",
    "consumed_source_roots",
    "source_abs_path",
)
"""The cells that decide whether a row is of unknown camera."""


def _unknown_camera_rows(ds: Dataset, frame: pd.DataFrame) -> np.ndarray:
    """Which rows of *frame* are of unknown camera.

    Such a row belongs to *ds* itself, is of an entry that the media index of *ds*
    lists with two or more cameras, and :meth:`TracksCameras.unknown` holds for
    it: it is of a tracker or an ``infer-*`` op and names no camera, or it was
    made from such a row. The media index is read only when a row passes the
    checks that its cells answer, and the camera of a variant that was made from
    media is decided once for all its rows that name none.
    """
    found = np.zeros(len(frame), dtype=bool)
    if frame.empty:
        return found
    columns = {
        name: [text_cell(value) for value in frame[name].tolist()]
        for name in _CAMERA_COLUMNS
        if name in frame.columns
    }
    blank = [""] * len(frame)
    cameras_named = columns[_CAMERA]
    linked = columns.get("link_id", blank)
    producers = columns["producer"]
    chained = [
        _made_from_tracks(value)
        for value in columns.get("consumed_source_roots", blank)
    ]
    suspects = [
        position
        for position, (producer, camera, link_id, from_tracks) in enumerate(
            zip(producers, cameras_named, linked, chained, strict=True)
        )
        if not camera and not link_id and (from_tracks or reads_media(producer))
    ]
    if not suspects:
        return found
    several = _cached_multi_camera_entries(ds)
    if not several:
        return found
    cameras = TracksCameras(ds)
    groups, sequences = columns["group"], columns["sequence"]
    for position in suspects:
        if (groups[position], sequences[position]) not in several:
            continue
        if chained[position]:
            row = {name: cells[position] for name, cells in columns.items()}
            found[position] = cameras.unknown(row)
        else:
            found[position] = not cameras.recorded(columns["run_id"][position])
    return found


class UnknownCameraWarning(UserWarning):
    """A read that names no tracks variant left an entry out for its camera.

    :func:`unknown_camera_message` is its message.
    """


def unknown_camera_message(unread: Mapping[Entry, tuple[str, ...]]) -> str:
    """Why the tracks of each entry of *unread* are not read, and what reads them.

    Args:
        unread: Each entry with the variants of its rows of unknown camera, as
            :func:`unpinned_read` returns them.
    """
    keys = sorted(make_entry_key(*entry) for entry in unread)
    listing = ", ".join(keys[:3])
    if len(keys) > 3:
        listing += f" and {len(keys) - 3} more"
    held = {variant for found in unread.values() for variant in found}
    variants = ", ".join(sorted(repr(variant) for variant in held))
    # The variants that an op made from another one, with that op.
    derived = {
        variant: parsed.kind
        for variant in held
        if (parsed := parse_op_run_id(variant)) is not None
        and not reads_media(parsed.kind)
    }
    tracked = held - derived.keys()

    def named(found: set[str]) -> str:
        return ", ".join(sorted(repr(variant) for variant in found))

    # What is said of a table made from another holds whatever became of its
    # source, so a message needs no more than the variant ids.
    made_from = "were made from tracks whose camera nothing names."
    subject = f"The tracks of {listing} in {variants}"
    if tracked:
        made = (
            f"The tracks of {listing} in {named(tracked)} were made before "
            "per-camera tracking, and nothing names the camera that they were read "
            "at."
        )
        if derived:
            made += f" The tracks in {named(set(derived))} {made_from}"
    else:
        made = f"{subject} {made_from}"
    remedies: list[str] = []
    if tracked:
        producers = {
            "" if (parsed := parse_op_run_id(variant)) is None else parsed.kind
            for variant in tracked
        }
        remedy = unknown_camera_remedy(producers.pop() if len(producers) == 1 else "")
        remedies.append(f"{remedy} and read those tracks.")
    if derived:
        kinds = " and ".join(sorted(set(derived.values())))
        run = "Then run" if tracked else "Run"
        remedies.append(
            f"{run} {kinds} again over tracks of a known camera (source_tracks_run_id). "
            "For a source that moved or was tracked again, that is the new variant."
        )
    return (
        f"{made} Each of these entries has several cameras, so a read that names no "
        f"variant leaves those tracks out. {' '.join(remedies)} To read the tracks "
        "as they are, name the variant (tracks_run_id=, run_id= on load_tracks, or "
        "--tracks-run-id on the command line)."
    )


def unpinned_read(
    ds: Dataset, frame: pd.DataFrame
) -> tuple[pd.DataFrame, dict[Entry, tuple[str, ...]]]:
    """Return :func:`unpinned_candidates` of *frame*, and what it leaves nothing of.

    For a caller that reports the entries itself.

    Args:
        ds: The dataset whose media index names the cameras of each entry.
        frame: Tracks index rows, such as :func:`tracks_rows` returns.

    Returns:
        The rows kept, and each entry of *frame* that has none, with the
        variants of its rows, sorted.
    """
    left_out = _unknown_camera_rows(ds, frame)
    if not left_out.any():
        return frame, {}
    _keep_beside_readable(frame, left_out)
    kept = frame.loc[~left_out]
    remaining = set(zip(kept["group"], kept["sequence"], strict=True))
    lost = frame.loc[left_out]
    unread: dict[Entry, set[str]] = {}
    for group, sequence, run_id in zip(
        lost["group"], lost["sequence"], lost["run_id"], strict=True
    ):
        if (group, sequence) not in remaining:
            entry = (text_cell(group), text_cell(sequence))
            unread.setdefault(entry, set()).add(text_cell(run_id))
    return kept.reset_index(drop=True), {
        entry: tuple(sorted(variants)) for entry, variants in sorted(unread.items())
    }


def _keep_beside_readable(frame: pd.DataFrame, left_out: np.ndarray) -> None:
    """Keep in *left_out* each derived row that its entry has nothing else beside.

    A table made from tracks of unknown camera stays a candidate beside a row of
    its entry that is read and has a variant id, so a choice between the two is
    refused. Without it the other variant would be read alone, after a move as
    after a new run of a tracker. Beside an unlabeled row only, it stays left
    out: a choice prefers any variant id over none.
    """
    if "consumed_source_roots" not in frame.columns:
        return
    roots = frame["consumed_source_roots"].tolist()
    derived = [
        position
        for position in np.flatnonzero(left_out)
        if _made_from_tracks(text_cell(roots[position]))
    ]
    if not derived:
        return
    groups, sequences = frame["group"].tolist(), frame["sequence"].tolist()
    readable = {
        (group, sequence)
        for group, sequence, run_id, out in zip(
            groups, sequences, frame["run_id"].tolist(), left_out, strict=True
        )
        if not out and text_cell(run_id)
    }
    for position in derived:
        if (groups[position], sequences[position]) in readable:
            left_out[position] = False


def unpinned_candidates(
    ds: Dataset, frame: pd.DataFrame, *, warn: bool = True
) -> pd.DataFrame:
    """Return the rows of *frame* that a read naming no tracks variant chooses from.

    A row of a tracker or an ``infer-*`` op whose camera is unknown, on an entry
    that the media index lists with two or more cameras, was made before
    per-camera tracking and is left out. A row made from such a row
    (:meth:`TracksCameras.unknown`) is left out where its entry has no other
    labeled row that is read. A row read through a link is kept. The index keeps
    every row, and a read that names its variant reads it.

    Every reader that resolves tracks without a named variant takes its rows from
    here or from :func:`unpinned_read` before :func:`select_variant_rows` or
    :func:`variant_candidate_rows`, so all of them resolve the same rows.

    Args:
        ds: The dataset whose media index names the cameras of each entry.
        frame: Tracks index rows, such as :func:`tracks_rows` returns.
        warn: Whether to warn of an entry that has no row left. A read of the
            tables warns. A plan, a report and a read of one entry pass
            ``False``, since each says it in its own result or concerns other
            entries.

    Warns:
        UnknownCameraWarning: Under *warn*, an entry has no row left, with the
            reason and the remedy.
    """
    kept, unread = unpinned_read(ds, frame)
    if warn and unread:
        warnings.warn(
            unknown_camera_message(unread), UnknownCameraWarning, stacklevel=2
        )
    return kept


def prefer_known_rows(ds: Dataset, frame: pd.DataFrame) -> pd.DataFrame:
    """Return *frame* without the rows of unknown camera that another row replaces.

    For a reader of named variants: a row that :func:`unpinned_candidates` leaves
    out is left out here only where its entry has a labeled row of known camera in
    *frame*, so the only labeled row of an entry is read.

    Args:
        ds: The dataset whose media index names the cameras of each entry.
        frame: Tracks index rows of the variants named.
    """
    unknown = _unknown_camera_rows(ds, frame)
    if not unknown.any():
        return frame
    entries = list(zip(frame["group"], frame["sequence"], strict=True))
    known = {
        entry
        for entry, left, run_id in zip(entries, unknown, frame["run_id"], strict=True)
        if not left and text_cell(run_id)
    }
    keep = [
        not left or entry not in known
        for entry, left in zip(entries, unknown, strict=True)
    ]
    return frame.loc[keep].reset_index(drop=True)


def variant_candidate_rows(df: pd.DataFrame, run_id: str | None = None) -> pd.DataFrame:
    """Reduce a tracks frame to one row per entry and recipe. Order-preserving.

    What :func:`select_variant_rows` chooses among, for a caller whose question
    does not need the choice made. ``run_id`` given keeps that variant exactly.
    ``None`` applies the rule that an empty ``run_id`` is unknown, so it keeps a
    labelled row of an entry over an unlabelled one, and the last row of a recipe.
    A caller that passes ``None`` passes *df* through :func:`unpinned_candidates`
    first.
    """
    if df.empty:
        return df.reset_index(drop=True)

    # The three identity columns as plain lists, once. Row-wise ``df.iloc[i]``
    # inside the loops below would be quadratic on an index with a row per
    # sequence, and this is on the path of every feature run.
    run_ids = [str(value) for value in df["run_id"]]
    groups = [str(value) for value in df["group"]]
    sequences = [str(value) for value in df["sequence"]]

    if run_id is not None:
        named = [i for i, value in enumerate(run_ids) if value == run_id]
        return df.iloc[named].reset_index(drop=True)

    positions_by_entry: dict[tuple[str, str], list[int]] = {}
    for position, entry in enumerate(zip(groups, sequences, strict=True)):
        positions_by_entry.setdefault(entry, []).append(position)

    keep: list[int] = []
    for positions in positions_by_entry.values():
        labelled = [p for p in positions if run_ids[p]]
        # Last wins within one recipe, matching what every reader effectively
        # did with a duplicate before the index enforced uniqueness.
        last_of_recipe = {run_ids[p]: p for p in labelled or positions}
        keep.extend(last_of_recipe.values())
    return df.iloc[sorted(keep)].reset_index(drop=True)


def select_variant_rows(df: pd.DataFrame, run_id: str | None = None) -> pd.DataFrame:
    """Reduce a tracks frame to one row per ``(group, sequence)``.

    The single place that decides *which variant an entry resolves to*, so the
    resolver, ``Dataset.load_tracks`` and the chain runner's target universe
    cannot answer it three different ways. Order-preserving.

    ``run_id`` given selects that variant exactly. ``""`` is a legal argument and
    names the *unlabelled* tables -- rows written before variants existed -- which
    is how those rows stay addressable by name.

    ``run_id`` of ``None`` means "whichever variant this entry has", and the rule
    it applies is that **an empty ``run_id`` is unknown, never a peer variant**.
    Every dataset converted before variants existed has a full index of empty
    ones, and the first ordinary re-conversion writes a labelled row beside
    each. Treating those as two competing recipes would make the ambiguity below
    fire on every existing dataset, with ``''`` as one of the candidates the user
    is asked to choose between -- so a labelled row supersedes an unlabelled one
    for the same entry. Nothing is deleted: the row stays in the index as a record, and
    ``run_id=""`` still finds it.

    Two genuinely different recipes for one entry is the case with no defensible
    default, and it raises. Different entries carrying different variants -- some
    converted, some tracked -- stays legal and is the mixed dataset the resolver
    has always been expected to handle.

    The rows come from :func:`variant_candidate_rows`, so what counts as a
    candidate is decided once.

    A caller that passes ``run_id=None`` passes *df* through
    :func:`unpinned_candidates` first.

    Raises:
        AmbiguousTracksVariant: An entry carries two recipes and ``run_id`` is
            ``None``.
    """
    candidates = variant_candidate_rows(df, run_id)
    if run_id is not None or candidates.empty:
        return candidates
    variants_by_entry: dict[tuple[str, str], list[str]] = {}
    for variant, group, sequence in zip(
        candidates["run_id"], candidates["group"], candidates["sequence"], strict=True
    ):
        entry = (str(group), str(sequence))
        variants_by_entry.setdefault(entry, []).append(str(variant))
    for entry, variants in variants_by_entry.items():
        if len(variants) > 1:
            raise AmbiguousTracksVariant(entry, sorted(variants))
    return candidates


def select_view_rows(df: pd.DataFrame, views: CameraViews) -> pd.DataFrame:
    """Reduce a tracks frame to one row per ``(group, sequence, camera)`` of *views*.

    Each camera takes the rows of the variant that *views* names for it, as
    :func:`select_variant_rows` does for a named variant. The rows come in sorted
    camera order with every column of *df*, so :func:`row_tables` can open them.
    An entry that a camera's variant lacks has no row for that camera.

    The ``camera`` cell of each row is checked against the camera that names its
    variant. The caller fills a blank cell from the row's source first
    (:meth:`TracksCameras.of`), since a variant named explicitly keeps its rows of
    unknown camera, and an index rewritten by a release without the column lacks
    it.

    Raises:
        ValueError: A camera of *views* names a feature run, a row's ``camera``
            cell names another camera, or a row's cell is blank.
    """
    selected: list[pd.DataFrame] = []
    for camera, variant in views.ordered():
        if not isinstance(variant, str):
            msg = (
                f"camera {camera!r} names a feature run, which selects no tracks "
                "row. Name a tracks variant for each camera."
            )
            raise ValueError(msg)
        rows = select_variant_rows(df, variant)
        for row in index_records(rows):
            cell = text_cell(row.get(_CAMERA))
            if cell == camera:
                continue
            found = (
                f"tracks variant {variant!r} holds a row of entry "
                f"({row['group']!r}, {row['sequence']!r})"
            )
            if cell:
                msg = f"{found} that names camera {cell!r}, listed under camera {camera!r}"
            else:
                msg = (
                    f"{found} whose camera is unknown, so it cannot be read as camera "
                    f"{camera!r}. Run `mosaic reconcile --apply`, or track the camera "
                    "again."
                )
            raise ValueError(msg)
        selected.append(rows)
    return pd.concat(selected, ignore_index=True)


def variant_entry_rows(ds: Dataset, run_id: str | None, entry: Entry) -> pd.DataFrame:
    """The tracks-index rows of *entry* in variant *run_id*, none when it has no row.

    *run_id* is read as by :func:`select_variant_rows`, over the
    :func:`unpinned_candidates` when it is ``None``. Reads the merged rows of
    :func:`tracks_rows` and writes nothing.

    Raises:
        AmbiguousTracksVariant: As :func:`select_variant_rows`.
        FileNotFoundError: *run_id* is ``None`` and every row of the entry is one
            that :func:`unpinned_candidates` leaves out.
    """
    rows = tracks_rows(ds)
    if run_id is None:
        rows, unread = unpinned_read(ds, rows)
        if entry in unread:
            raise FileNotFoundError(unknown_camera_message({entry: unread[entry]}))
    rows = select_variant_rows(rows, run_id)
    if rows.empty:
        return rows
    return _rows_of_entry(rows, entry)


def _rows_of_entry(rows: pd.DataFrame, entry: Entry) -> pd.DataFrame:
    """The rows of *rows* that are of *entry*."""
    group, sequence = entry
    return rows[
        (rows["group"].astype(str) == group)
        & (rows["sequence"].astype(str) == sequence)
    ]


def row_in_scope(row: CellRow, entries: Collection[Entry] | None) -> bool:
    """Return whether a run over *entries* covers one tracks-index row.

    ``None`` covers every row, and an unset selector resolves to it. An empty
    collection does not cover any row, and a selector naming entries that the
    index does not contain resolves to it.
    """
    if entries is None:
        return True
    group = text_cell(row.get("group"))
    sequence = text_cell(row.get("sequence"))
    return (group, sequence) in entries


def rows_in_scope(df: pd.DataFrame, entries: Collection[Entry] | None) -> pd.DataFrame:
    """Return the tracks-index rows of *df* that a run over *entries* covers.

    Applies `row_in_scope` to each row and keeps the order of *df*, with a fresh
    positional index.
    """
    keep = [
        position
        for position, (_, row) in enumerate(df.iterrows())
        if row_in_scope(row, entries)
    ]
    return df.iloc[keep].reset_index(drop=True)


def chained_rows(
    ds: Dataset,
    source_tracks_run_id: str,
    entries: Collection[Entry] | None,
) -> pd.DataFrame:
    """The rows of variant *source_tracks_run_id* over *entries*, one per entry.

    An op that chains from the tracks reads these. ``""`` names the unlabeled
    tables.
    """
    index = tracks_rows(ds)
    if index.empty:
        return index
    resolved = select_variant_rows(index, source_tracks_run_id)
    if resolved.empty:
        return resolved
    return rows_in_scope(resolved, entries)


def variant_for_producer_run(df: pd.DataFrame, producer_run_id: str) -> str | None:
    """Which tracks variant a producing op's run wrote, or ``None`` if none did.

    The reverse of what the index records. ``TracksIndexRow.run_id`` is the
    *tracks variant* -- which recipe produced the table -- and
    ``producer_run_id`` is the op run behind it, empty for a conversion, which
    has no op run at all. Nothing could ask the reverse question, so anything
    holding a tracker's run identifier and wanting the tables it produced had to
    pass that identifier straight through as a variant.

    **That works today only by coincidence, and the coincidence is deliberate.**
    ``tracker_variant_payload`` is ``return dict(settings)``, so a tracker's
    variant digest and its op digest are the same string -- which is what makes
    the two directories obviously one run. But they are two identities with two
    reasons to move: an op version bump moves one and not the other. Passing an
    op run where a variant is wanted is a latent wrong answer waiting for that
    bump, and it resolves silently to a directory that does not exist.

    Args:
        df: A tracks index frame, as ``read_tracks_index`` returns.
        producer_run_id: The op run to look up. ``""`` matches nothing, because
            an empty producer cell means *a conversion*, which is every
            converted row -- not one run to be found.

    Returns:
        The variant identifier, or ``None`` when no row records this producer.
        Raises when two variants claim one producer run, on the same reasoning
        :func:`select_variant_rows` refuses two recipes for one entry: there is
        no defensible way to pick, and guessing serves a silent wrong answer.
    """
    if not producer_run_id or df.empty:
        return None
    if "producer_run_id" not in df.columns or "run_id" not in df.columns:
        return None
    found = {
        record["run_id"]
        for record in index_records(df)
        if record.get("producer_run_id", "") == producer_run_id
    }
    if not found:
        return None
    if len(found) > 1:
        listing = ", ".join(repr(variant) for variant in sorted(found))
        raise ValueError(
            f"producer run {producer_run_id!r} is recorded against more than one "
            f"tracks variant ({listing}); the index cannot say which one a "
            f"reader wants"
        )
    return found.pop()


@dataclass(frozen=True, slots=True, order=True)
class TracksMadeWithEntry:
    """One entry's table in a tracks variant made with a trained model.

    Ordered by variant, then group, then sequence.

    Attributes:
        variant: The tracks variant, as the index row's ``run_id`` names it.
        group: The entry's group.
        sequence: The entry's sequence.
        producer: The op that produced the variant.
        producer_run_id: The op run the table was bridged from.
    """

    variant: str
    group: str
    sequence: str
    producer: str
    producer_run_id: str


@dataclass(frozen=True, slots=True)
class TracksMadeWith:
    """What :func:`tracks_made_with` found for one model.

    Attributes:
        entries: Every entry whose variant's record names the model, in order.
        unreadable_variants: The variants whose record is absent or unreadable,
            sorted. Any of them might name the model. ``""`` names the
            unlabelled tables, as it does for :func:`select_variant_rows`: they
            were written before variants existed, and no record says what made
            them.
        unconfirmed_variants: The variants whose record has no ``models`` entry
            and names a model only by a digest that does not match, sorted. Any
            of them might have been made with the model: as a member of a SLEAP
            model set, whose digest covers every member and equals none of them,
            or by an inference run recorded under tracks identity scheme 1 from
            a model handed in by path, whose digest is of the path string. The
            record cannot tell the first apart from a different SLEAP model
            handed in by path.
    """

    entries: tuple[TracksMadeWithEntry, ...]
    unreadable_variants: tuple[str, ...]
    unconfirmed_variants: tuple[str, ...]


type _Verdict = Literal["made", "not_made", "unreadable", "unconfirmed"]
"""What one variant's record says about the model, as :func:`_verdict` reads it."""


_DIGEST_HEX_LENGTHS: Final = frozenset({MODEL_DIGEST_HEX, len(hash_params({}))})
"""The lengths, in hex characters, of the model digests matched as exact values.

A model named by its content carries one of two digests: ``MODEL_DIGEST_HEX``
(sixteen) hex characters of blake2b over a weights file, or ``hash_params``'s
ten of SHA-1 over the file digests of a SLEAP or Lightning Pose model directory.
Either is at least 40 random bits, so, like a run id, a value in a payload that
equals one is a reference to that model. No model is named by a value of any
other length, or one that is not lowercase hex, and such a value could equal a
setting.
"""


def tracks_made_with(ds: Dataset, model_run_id: str, *, digest: str) -> TracksMadeWith:
    """Which of *ds*'s tracks entries were made with the trained model *model_run_id*.

    A tracker or an inference op records every model it ran in its variant's
    ``observed`` provenance
    (:func:`~mosaic.core.pipeline.tracks_identity.observed_models`): by the
    training run id when the model was named by one, and by its content digest
    when it was handed in by path. The model is found when *model_run_id* or
    *digest* is among them. That covers each member of a SLEAP model set, whose
    payload names the set by one digest over all its members, and a model served
    by a linked dataset, because the record names the run and not where it was
    stored.

    A record with no ``models`` entry is judged by its identity payload. Such a
    record comes from a producer that runs no model, whose payload names none (a
    conversion, ``resample-tracks`` or ``upgrade-tracks``), or from a model run
    that predates the entry. The run id and the digest are matched as exact
    strings anywhere in the payload, through nested mappings and lists, rather
    than under a known key. Each tool names its model under a key of its own,
    such as ``model``, or TREx's ``detect_model`` and
    ``visual_identification_model_path``, and ``core`` cannot import the tools
    that declare them. A run id or a digest is distinctive enough that an exact
    match is a reference to it. A producer that runs one model names it by that
    model's own digest, so a digest that differs rules the model out. Such a
    payload cannot rule out a member of a SLEAP model set, whose digest covers
    every member and equals none of them, or a model handed in by path to an
    inference run recorded under tracks identity scheme 1, whose digest is of
    the path string. A variant whose record names its model only by such a
    digest is reported as unconfirmed.

    A variant derived from another, such as the output of ``resample-tracks``, is
    not followed to the variant that it was derived from, so its entries are not
    found. The variant that it was derived from names the model itself and is
    found, so the model is reported in use through it.

    Reads the merged rows of :func:`tracks_rows`, and each variant's record
    from the first dataset that holds the variant
    (:func:`tracks_variant_location`). A variant that no dataset holds reads
    as one whose record is absent. Writes nothing.

    Args:
        ds: The dataset whose tracks are searched.
        model_run_id: The training run identifier.
        digest: The content digest of the model's artifact, as model resolution
            reports it for *model_run_id*. A variant made from the same bytes
            handed in by path names the model by this digest alone.

    Returns:
        The entries found, the variants whose record could not be read, and
        those whose record can neither confirm nor rule out the model.

    Raises:
        ValueError: *model_run_id* is not a run identifier, or *digest* is not
            lowercase hex of ten or sixteen characters.
    """
    if parse_op_run_id(model_run_id) is None:
        message = (
            f"{model_run_id!r} is not a run id; name a trained model by the run "
            "id of the training that made it."
        )
        raise ValueError(message)
    if not _is_model_digest(digest):
        lengths = " or ".join(str(n) for n in sorted(_DIGEST_HEX_LENGTHS))
        message = (
            f"{digest!r} is not a model digest, which is lowercase hex of "
            f"{lengths} characters."
        )
        raise ValueError(message)
    named = frozenset({model_run_id, digest})
    verdicts: dict[str, _Verdict] = {}
    entries: set[TracksMadeWithEntry] = set()
    for record in index_records(tracks_rows(ds)):
        variant = record["run_id"]
        if variant not in verdicts:
            location = tracks_variant_location(ds, variant)
            tracks_root = ds.get_root("tracks") if location is None else location.parent
            verdicts[variant] = _verdict(tracks_root, variant, named)
        if verdicts[variant] == "made":
            entries.add(
                TracksMadeWithEntry(
                    variant=variant,
                    group=record["group"],
                    sequence=record["sequence"],
                    producer=record["producer"],
                    producer_run_id=record["producer_run_id"],
                )
            )
    return TracksMadeWith(
        entries=tuple(sorted(entries)),
        unreadable_variants=_variants_judged(verdicts, "unreadable"),
        unconfirmed_variants=_variants_judged(verdicts, "unconfirmed"),
    )


def _variants_judged(
    verdicts: Mapping[str, _Verdict], verdict: _Verdict
) -> tuple[str, ...]:
    """The variants in *verdicts* judged *verdict*, sorted."""
    return tuple(
        sorted(variant for variant, judged in verdicts.items() if judged == verdict)
    )


def _is_model_digest(value: str) -> bool:
    """Whether *value* is lowercase hex of a length in ``_DIGEST_HEX_LENGTHS``."""
    return len(value) in _DIGEST_HEX_LENGTHS and all(
        char in "0123456789abcdef" for char in value
    )


def _verdict(tracks_root: Path, variant: str, named: frozenset[str]) -> _Verdict:
    """What *variant*'s record says about whether it was made with the model.

    *named* holds the model's run id and its digest. A record that names its
    variant's models decides: made when one of them is in *named*. A record
    without that entry is made when its payload holds one of *named*, and
    unconfirmed when its provenance names a model set by a content digest
    (:attr:`~mosaic.core.pipeline.tracking_roots.TrackingRoot.model_sets`), or
    its payload names the model by a digest of its path.
    """
    if not variant:
        return "unreadable"
    sidecar = read_tracks_variant(tracks_root, variant)
    if sidecar is None:
        return "unreadable"
    models = recorded_models(sidecar)
    if models is not None:
        return "made" if named.intersection(models) else "not_made"
    if _holds(sidecar.params, named):
        return "made"
    model_id = recorded_model_id(sidecar)
    by_content = bool(model_id) and parse_op_run_id(model_id) is None
    if (by_content and _runs_model_sets(sidecar.op)) or names_model_by_path(sidecar):
        return "unconfirmed"
    return "not_made"


def _runs_model_sets(op: str) -> bool:
    """Whether the producer *op* runs a set of models under one digest."""
    root = TRACKING_ROOTS.get(op)
    return root is not None and root.model_sets


def _holds(node: object, values: frozenset[str]) -> bool:
    """Whether *node* is one of *values*, or holds one in a nested mapping or list."""
    if isinstance(node, str):
        return node in values
    if is_str_mapping(node):
        return any(_holds(child, values) for child in node.values())
    if is_object_list(node):
        return any(_holds(child, values) for child in node)
    return False


def _ambiguous_variant_message(entry: tuple[str, str], variants: list[str]) -> str:
    """Name the entry, both candidates, and the keyword that resolves it."""
    group, sequence = entry
    listing = ", ".join(repr(variant) for variant in variants)
    return (
        f"tracks/index.csv holds {len(variants)} variants of "
        f"(group={group!r}, sequence={sequence!r}): {listing}. "
        f"There is no defensible default between two recipes, so say which one "
        f"to read: pass tracks_run_id=<variant> to run_feature, build_manifest, "
        f"load_tracks or drop_entries, or --tracks-run-id on the command line."
    )


def legacy_view(df: pd.DataFrame) -> pd.DataFrame:
    """Add back the derived safe-name columns some callers still name.

    ``group_safe``/``sequence_safe`` are pure functions of ``group``/``sequence``
    -- the old writer recomputed them on every write rather than trusting what it
    was handed -- so storing them was caching, not recording. They are re-derived
    here for the two readers that ask for them by name, and never written back.

    Derived unconditionally rather than only when absent. A present-but-empty
    cell is the state a migrated index leaves behind, and the old
    ``row.get("group_safe") or ...`` fallback does not fire on one: a NaN is
    truthy, so it returned the NaN and the next ``.lower()`` raised.
    """
    out = df.copy()
    out["group_safe"] = [
        to_safe_name(str(value)) if str(value) else "" for value in out["group"]
    ]
    out["sequence_safe"] = [
        to_safe_name(str(value)) if str(value) else "" for value in out["sequence"]
    ]
    return out


def empty_tracks_frame() -> pd.DataFrame:
    """The full-schema, zero-row frame an absent index reads as.

    The column set is load-bearing, not cosmetic: callers filter on ``group`` and
    ``sequence`` straight away, and a column-less empty frame turns "there are no
    tracks yet" into ``KeyError: 'group'``.
    """
    return pd.DataFrame(
        {column: pd.Series(dtype="object") for column in TRACKS_INDEX_COLUMNS}
    )


def read_tracks_index(ds: Dataset) -> pd.DataFrame:
    """Read ``tracks/index.csv``, projected onto the current schema.

    The single reader. An absent index reads as an *empty* one -- absence and
    emptiness are two spellings of "this dataset has no standardized tracks", and
    answering them differently is what left six callers with four different
    policies. So does a zero-byte file, which ``index_lock`` leaves for the moment
    between creating an absent index and the first write that fills it. Callers that
    want to tell a human to run a conversion check for zero rows; that check is the
    same for both spellings.

    A process in attempt mode reads the rows with its own uncommitted changes applied
    (:func:`~mosaic.core.pipeline.index_commit.overlaid_index`). The file is read
    through the process's verified view
    (:func:`~mosaic.core.pipeline.index_commit.read_index_frame`).

    Never writes. Adoption on disk happens only when something appends, so
    reading a legacy dataset from a read-only mount works and merely listing its
    sequences does not rewrite it.

    Uses only ``ds.get_root``, so the duck-typed dataset stand-ins in the test
    suite keep working. An unset ``tracks`` root still raises ``KeyError`` from
    ``get_root``: that is a misconfigured dataset, not an absent file.
    """
    path = tracks_index_path(ds)
    overlaid = overlaid_index(path)
    return _tracks_frame_of_text(
        read_index_frame(path) if overlaid is None else overlaid
    )


def read_committed_tracks_index(ds: Dataset) -> pd.DataFrame:
    """The rows that ``tracks/index.csv`` holds as committed.

    As :func:`read_tracks_index`, without the uncommitted changes of a process in
    attempt mode. The read waits for the file of the latest commit
    (:func:`~mosaic.core.pipeline.index_commit.read_committed_index`). It is for a
    step that acts on files once the rows say so.
    """
    return _tracks_frame_of_text(read_committed_index(tracks_index_path(ds)))


def _tracks_frame_of_text(base: pd.DataFrame) -> pd.DataFrame:
    """The frame :func:`read_tracks_index` reads from the file that *base* was read from.

    :func:`~mosaic.core.pipeline.index_commit.write_index_file` hands a ``build``
    callback the rows as text. A frame with no columns is the empty index, as an
    absent or zero-byte file reads.
    """
    if base.columns.empty:
        return empty_tracks_frame()
    return adopt_legacy_columns(base)


def entry_tracks_row(
    ds: Dataset,
    group: str,
    sequence: str,
    run_id: str | None,
    *,
    every_camera: bool = False,
) -> pd.DataFrame:
    """The tracks row of one entry that the loader reads under *run_id*.

    With *every_camera*, a ``None`` *run_id* chooses among every row of the entry,
    those of unknown camera too, which the loader leaves out: for a caller that
    holds positions read from a variant that nothing names.

    Returns:
        The one row, or an empty frame when the entry has none.

    Raises:
        AmbiguousTracksVariant: If the entry holds two variants and *run_id* is
            ``None``.
    """
    index = tracks_rows(ds)
    if index.empty:
        return index
    hit = index[(index["group"] == group) & (index["sequence"] == sequence)]
    if run_id is None and not every_camera:
        hit = unpinned_candidates(ds, hit, warn=False)
    return select_variant_rows(hit, run_id)


def tracks_rows(ds: Dataset) -> pd.DataFrame:
    """The tracks index of *ds* merged with those of the datasets it links.

    Reads each dataset of ``ds.lookup_order("tracks")`` with
    :func:`read_tracks_index` and merges the frames with
    :func:`~mosaic.core.pipeline.linked_rows.merge_linked_rows`, keyed on
    ``(run_id, group, sequence)``: an own row shadows a linked row of the same
    variant and entry, and an earlier link shadows a later one. The cells of
    :data:`TRACKS_ROWS_PATH_COLUMNS` in a linked row are made absolute against
    its own dataset, so they name its files from *ds*. Own cells stay as stored.

    Writes nothing.

    Returns:
        The merged rows, with a ``link_id`` column that names the link of each
        row and is ``""`` for an own row. For a dataset that links nothing, the
        frame :func:`read_tracks_index` returns plus that column.
    """
    return merge_linked_rows(
        [
            (linked.link_id, linked.dataset.base_dir, read_tracks_index(linked.dataset))
            for linked in ds.lookup_order("tracks")
        ],
        _TRACKS_ROW_KEYS,
        TRACKS_ROWS_PATH_COLUMNS,
    )


def located_tracks_table(ds: Dataset, variant: str, entry: Entry) -> Path | None:
    """The path of the stored table that the merged row of *variant* and *entry* names.

    Answers for stored tables alone, for a reader that takes a path. Writes
    nothing.

    Returns:
        The table's path, or ``None`` when no dataset of the lookup has a row
        of the entry in the variant, the row's table is absent, or the table is
        converted when it is read (:func:`located_row_table` gives that one).
    """
    table = located_row_table(ds, variant, entry)
    match table:
        case StoredTable():
            return table.path
        case ConvertedOnRead() | None:
            return None


ROW_TABLE_COLUMNS: Final = (
    "abs_path",
    STORAGE_COLUMN,
    "run_id",
    "group",
    "sequence",
    "source_abs_path",
    "table_columns",
    "n_rows",
    "table_digest",
)
"""The cells of a tracks row that the reference to its table is made from.

A caller that narrows the columns of the index before it asks for a row's table
narrows it with :func:`rows_with_tables`.
"""


def rows_with_tables(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """*frame* narrowed to *columns* and the cells that :func:`row_tables` reads.

    Args:
        frame: A frame of :func:`tracks_rows` or of :func:`read_tracks_index`.
        columns: The columns that the caller reads beside the tables.

    Returns:
        The rows of *frame*, each column once. The link of a row is kept where
        *frame* has one, so a linked row still names its link.

    Raises:
        KeyError: If *frame* lacks a column of *columns* or of
            :data:`ROW_TABLE_COLUMNS`.
    """
    wanted = dict.fromkeys((*columns, *ROW_TABLE_COLUMNS))
    if LINK_ID_COLUMN in frame.columns:
        wanted[LINK_ID_COLUMN] = None
    return frame.loc[:, list(wanted)]


def row_tables(ds: Dataset, rows: Iterable[Mapping[str, str]]) -> list[TableReference]:
    """The reference to the table of each of *rows*, in their order.

    A row is a record of :func:`tracks_rows`, as
    :func:`~mosaic.core.pipeline.index_csv.index_records` returns it, and *ds*
    is the dataset whose merged rows hold it. A row of :func:`read_tracks_index`
    reads alike, as a row of the dataset's own. The paths are resolved together.
    No file is read, no converter is needed and no file is tested. Writes
    nothing.

    A row of storage ``source`` gives a
    :class:`~mosaic.core.pipeline.converted_table.ConvertedOnRead` without a
    plan, which answers from the row and cannot be opened yet.

    Raises:
        KeyError: If a row lacks a column of :data:`ROW_TABLE_COLUMNS`.
        ValueError: If a ``storage`` cell does not parse.
    """
    records = list(rows)
    cells = [{column: row[column] for column in ROW_TABLE_COLUMNS} for row in records]
    paths = ds.resolve_paths(cell["abs_path"] for cell in cells)
    on_read = [is_source_row(cell) for cell in cells]
    sources = iter(
        resolve_raw_files(
            ds,
            [
                cell["source_abs_path"]
                for cell, converted in zip(cells, on_read, strict=True)
                if converted
            ],
        )
    )
    return [
        ConvertedOnRead(
            path=path,
            entry=(cell["group"], cell["sequence"]),
            variant=cell["run_id"],
            source=next(sources),
            n_rows=count_cell(cell["n_rows"]) or 0,
            table_columns=cell["table_columns"],
            table_digest=cell["table_digest"],
            link=row.get(LINK_ID_COLUMN, ""),
        )
        if converted
        else StoredTable(path)
        for row, cell, path, converted in zip(
            records, cells, paths, on_read, strict=True
        )
    ]


def resolve_raw_files(ds: Dataset, cells: Sequence[str]) -> list[Path]:
    """The raw files that *cells* name, one for each cell and in its order.

    A share that is offline can refuse the examination of a path. The file is
    named all the same, and whoever reads it reports it. A refused absolute cell
    is taken under the dataset's path map where a pair matches it, and a relative
    one is placed under the dataset. Two sets of raw files that are compared are
    both resolved here, so that one file has one spelling.
    """
    try:
        return ds.resolve_paths(cells)
    except OSError:
        return [_raw_path(ds, cell) for cell in cells]


def _raw_path(ds: Dataset, cell: str) -> Path:
    try:
        return ds.resolve_path(cell)
    except OSError:
        # Lexical, so it examines no file and cannot be refused again.
        return ds.base_dir / ds.remap_path(cell)


def row_table(ds: Dataset, row: Mapping[str, str]) -> TableReference | None:
    """The reference to the table of *row*, ``None`` when it is absent.

    As :func:`row_tables` for one row, and ``None`` for a stored table that is
    not a file. A table that is converted when it is read is never absent.

    Raises:
        KeyError: If the row lacks a column of :data:`ROW_TABLE_COLUMNS`.
    """
    (table,) = row_tables(ds, [row])
    return table if table.is_file() else None


def tables_hold_no_rows(ds: Dataset, rows: Sequence[Mapping[str, object]]) -> bool:
    """Do the tracks *rows* of one entry all record a table of zero rows that exists?

    ``False`` for no row, for a blank or unreadable count and for a stored table
    that is absent.
    """
    return bool(rows) and all(
        count_cell(row.get("n_rows")) == 0
        and row_table(
            ds, {column: text_cell(row.get(column)) for column in ROW_TABLE_COLUMNS}
        )
        is not None
        for row in rows
    )


def located_row_table(ds: Dataset, variant: str, entry: Entry) -> TableReference | None:
    """The table that the merged row of *variant* and *entry* names.

    The row is the one :func:`tracks_rows` keeps, an own row before a linked
    one. Writes nothing.

    Returns:
        The reference, or ``None`` when no dataset of the lookup has a row of
        the entry in the variant or the row's stored table is absent.
    """
    rows = tracks_rows(ds)
    group, sequence = entry
    matched = rows[
        (rows["run_id"] == variant)
        & (rows["group"] == group)
        & (rows["sequence"] == sequence)
    ]
    if matched.empty:
        return None
    return row_table(ds, index_records(matched)[-1])


def conversion_is_done(
    table: TableReference | None, store: TrackStorage | None, *, current: bool
) -> bool:
    """Whether a conversion has nothing to do for an entry.

    A current entry is done when its stored table is a file, whatever storage
    is asked for. A current entry whose table is converted when it is read is
    done unless a stored table is asked for.

    Args:
        table: The table of the entry's row in the variant, ``None`` for no row.
        store: The storage asked for, ``None`` to keep the row's own.
        current: Whether the row was made from what its source holds now.
    """
    if table is None or not current:
        return False
    match table:
        case StoredTable():
            return table.is_file()
        case ConvertedOnRead():
            return store != "table"


def storage_to_write(
    table: TableReference | None, store: TrackStorage | None
) -> TrackStorage:
    """The storage that a conversion of an entry writes.

    Args:
        table: The table of the entry's row in the variant, ``None`` for no row.
        store: The storage asked for, ``None`` to keep the row's own.

    Returns:
        *store*, else the storage of the row, else ``"table"``.
    """
    if store is not None:
        return store
    match table:
        case ConvertedOnRead():
            return "source"
        case StoredTable() | None:
            return "table"


def recorded_companions(
    raw_row: Mapping[str, object],
) -> tuple[SourceCompanion, ...]:
    """The companions that a raw index row records, as a tracks row records them.

    Raises:
        ValueError: If the row's cell is not the one a scan writes.
    """
    return tuple(
        sorted(
            (
                SourceCompanion(record.name, record.md5)
                for record in companions_of(raw_row)
            ),
            key=lambda companion: companion.name,
        )
    )


def _records_another_digest(
    record: Mapping[str, str], raw_row: Mapping[str, object]
) -> bool:
    md5 = text_cell(raw_row.get("md5", ""))
    return bool(md5) and md5 != record.get("source_md5", "")


def _records_another_source(
    record: Mapping[str, str], raw_row: Mapping[str, object]
) -> bool:
    if _records_another_digest(record, raw_row):
        return True
    try:
        held = recorded_companions(raw_row)
        measured = read_source_companions(record.get("source_companions", ""))
    except ValueError:
        # A cell that cannot be read proves nothing, and converting reports it.
        return False
    digests = {companion.name: companion.md5 for companion in measured}
    if digests.keys() != {companion.name for companion in held}:
        return True
    return any(
        companion.md5 and companion.md5 != digests[companion.name] for companion in held
    )


def changed_rows(
    ds: Dataset,
    records: Sequence[Mapping[str, str]],
    raw_rows: pd.DataFrame | None,
) -> list[Mapping[str, str]]:
    """The *records* whose raw file has changed, as the raw index says it.

    A row that keeps no table was measured from the digests that it holds. It is
    stale when the raw index records another digest, or other companions, for
    its file and format. A blank digest proves nothing, and neither does a file
    that the raw index does not hold. A file that names no sequence records no
    composition, so this is what says that it changed.

    A row of a stored table is among them only beside such a stale row of the
    same variant and file, when it records another digest than the raw index.
    The stale row can be of an entry that the file no longer lists, which no
    conversion makes again, so a plan reads the file as converted only from a
    row of the present digest. No raw file is read.

    Args:
        ds: The dataset of the rows.
        records: Tracks rows as text cells (:func:`index_records`), with every
            row of a variant that the stored ones are judged beside.
        raw_rows: The rows of ``tracks_raw/index.csv``, with whatever digests a
            run has filled, ``None`` when there are none.
    """
    measured: list[Mapping[str, str]] = []
    stored: list[Mapping[str, str]] = []
    for record in records:
        is_measured = record.get("storage", "") == storage_cell("source")
        (measured if is_measured else stored).append(record)
    if not measured or raw_rows is None:
        return []
    raw = [
        {str(name): cell for name, cell in row.items()}
        for row in raw_rows.to_dict("records")
    ]
    files = resolve_raw_files(ds, [text_cell(row.get("abs_path")) for row in raw])
    by_source: dict[tuple[str, Path], list[dict[str, object]]] = {}
    for row, file in zip(raw, files, strict=True):
        by_source.setdefault((text_cell(row.get("src_format")), file), []).append(row)

    def moved_on(
        candidates: Sequence[Mapping[str, str]],
        differs: Callable[[Mapping[str, str], Mapping[str, object]], bool],
    ) -> list[tuple[tuple[str, str, Path], Mapping[str, str]]]:
        sources = resolve_raw_files(
            ds, [record.get("source_abs_path", "") for record in candidates]
        )
        found: list[tuple[tuple[str, str, Path], Mapping[str, str]]] = []
        for record, file in zip(candidates, sources, strict=True):
            src_format = converted_format(record.get("producer", "")) or ""
            held = by_source.get((src_format, file), [])
            if held and all(differs(record, row) for row in held):
                found.append(((record.get("run_id", ""), src_format, file), record))
        return found

    stale = moved_on(measured, _records_another_source)
    if not stale:
        return []
    beside = {key for key, _ in stale}
    return [record for _, record in stale] + [
        record
        for key, record in moved_on(stored, _records_another_digest)
        if key in beside
    ]


def tracks_row_table(ds: Dataset, stored_path: str | Path) -> Path | None:
    """The table that a row of :func:`tracks_rows` names, ``None`` when it is absent.

    *stored_path* is the row's ``abs_path``, resolved by *ds*, the dataset whose
    merged rows hold it. It answers for a table stored at that path. Writes
    nothing.
    """
    path = ds.resolve_path(stored_path)
    return path if StoredTable(path).is_file() else None


def tracks_variant_location(ds: Dataset, variant: str) -> Path | None:
    """The directory ``tracks/<variant>/`` of the first dataset that holds it.

    Looks in each dataset of ``ds.lookup_order("tracks")``, *ds* first, so a
    variant that *ds* holds itself is read there. Writes nothing.

    Returns:
        The variant's directory, or ``None`` for an empty *variant* or when no
        dataset of the lookup holds one.
    """
    if not variant:
        return None
    for linked in ds.lookup_order("tracks"):
        root = tracks_variant_root(linked.dataset.get_root("tracks"), variant)
        if root.is_dir():
            return root
    return None


def consumed_composition_for(
    ds: Dataset, group: str, sequence: str, roots: Iterable[str]
) -> str:
    """What *roots* recorded for this entry, as one cell.

    Only the **source** roots among *roots* can answer: a composition exists for
    a root that holds what cannot be recomputed, and ``consumed_source_roots``
    legitimately names derived ones too (the TREx bridge records ``trex``, the
    inference bridge ``models``). Filtering against :data:`SourceRoot` rather than
    against "has a ``sequences.csv``" keeps the answer the same on a dataset whose
    projection has not been written yet -- absent, not wrong.

    The composition is that of the root's ``index.csv`` as the verified view reads
    it, composed by :func:`~mosaic.core.pipeline.sequence_index.composed_compositions`.
    The root's ``sequences.csv`` is not read, so a file that is stale or absent
    changes no answer.

    Read per entry rather than per variant, deliberately. One variant covers many
    sequences and their compositions differ, so there is no per-variant answer to
    cache. The reads this costs sit beside a parquet write and a locked
    whole-file index append, which dominate them. A writer of many rows asks
    :func:`consumed_compositions_for` once instead.
    """
    return consumed_compositions_for(ds, [((group, sequence), roots)])[0]


def consumed_compositions_for(
    ds: Dataset,
    wanted: Sequence[tuple[Entry, Iterable[str]]],
    *,
    recorded: Mapping[Entry, Mapping[str, str]] | None = None,
) -> list[str]:
    """What each entry's roots recorded, as :func:`consumed_composition_for` gives it.

    Composes each source root that *wanted* names once for all of it, from its index.

    Args:
        ds: The dataset.
        wanted: Each entry with the roots it consumed.
        recorded: Every entry's source root compositions, already composed with
            :func:`~mosaic.core.pipeline.sequence_index.recorded_compositions`, or
            ``None`` to compose them for this call. A caller that asks for many
            entries one at a time composes once and passes it.

    Returns:
        One cell for each element of *wanted*, in its order.
    """
    asked = [
        (entry, [root for root in roots if root in get_args(SourceRoot)])
        for entry, roots in wanted
    ]
    entries = [entry for entry, source_roots in asked if source_roots]
    if recorded is None:
        named = sorted({root for _, source_roots in asked for root in source_roots})
        recorded = read_entry_compositions(ds, entries, named) if entries else {}
    return [
        encode_entry_composition(recorded.get(entry, {}), source_roots)
        if source_roots
        else ""
        for entry, source_roots in asked
    ]


def count_keypoints(path: Path) -> int:
    """How many ``(poseX<k>, poseY<k>)`` pairs a written track table carries.

    Reads the parquet footer, not the table: the answer is in the schema, and a
    keypoint-less table is an ordinary thing to be asked about.

    An unreadable file counts as zero rather than raising. This runs while
    recording a row about a table that has just been written, and a file that
    cannot be opened one line later is a problem for ``readable_tracks_table`` to
    report, not for the index writer to raise from mid-append.
    """
    names = read_parquet_column_names(path)
    return 0 if names is None else len(pose_column_pairs(names))


def frame_extent(path: Path) -> tuple[int, int] | None:
    """The ``(min, max)`` of a written track table's ``frame`` column.

    ``None`` when the answer is unknown -- an absent file, an unreadable one, a
    table with no ``frame`` column, or one whose every ``frame`` is null. The
    caller records a blank cell for that, which is not the same claim as
    ``(0, 0)``: frame 0 is where the first sequence of a recording begins.

    Reads the one column rather than the whole table, as the ultralytics run
    index does for its frame count and the tracker bridge does for its id check.
    Unlike :func:`count_keypoints` this cannot be a schema read -- a column's
    extent is data, not a name -- so it is one column chunk rather than one
    footer, on a path that has just written the whole file.

    Errors are swallowed for the same reason ``count_keypoints`` swallows them:
    this runs while recording a row about a table written one line earlier, and a
    file that cannot be opened now is for ``readable_tracks_table`` to report,
    not for the index writer to raise from mid-append.
    """
    if not path.exists():
        return None
    try:
        column = read_parquet_table_columns(path, [COLUMNS.frame_col])
    except (OSError, ValueError, KeyError):
        return None
    if COLUMNS.frame_col not in column.columns:
        return None
    return _extent_of(_numeric_frames(column[COLUMNS.frame_col]))


def _numeric_frames(column: pd.Series) -> pd.Series:
    """The non-null numeric values of a ``frame`` column, keeping their index."""
    return pd.to_numeric(column, errors="coerce").dropna()


def _extent_of(frames: pd.Series) -> tuple[int, int] | None:
    """The ``(min, max)`` of *frames*, or ``None`` when it is empty."""
    if frames.empty:
        return None
    return int(frames.min()), int(frames.max())


@dataclass(frozen=True, slots=True)
class FrameMeasures:
    """What one read of a track table's ``frame`` and ``id`` columns measures.

    Attributes:
        extent: The ``(min, max)`` of the ``frame`` column, as :func:`frame_extent`.
        pair_frames: The sum over the frames of ``n_f * (n_f - 1)``, with ``n_f``
            the distinct non-null ids at frame ``f``. ``None`` for a table with
            no ``id`` column.
        ids_per_frame: The distinct non-null ``(frame, id)`` pairs over the
            frames of the extent, unrounded. ``None`` for a table with no ``id``
            column.
    """

    extent: tuple[int, int]
    pair_frames: int | None
    ids_per_frame: float | None


def frame_measures(path: Path) -> FrameMeasures | None:
    """The extent, pair frames and ids per frame of a written track table.

    Reads the ``frame`` and ``id`` columns once. ``None`` when the extent is
    unknown, under the conditions of :func:`frame_extent`, which this extends and
    whose errors it swallows for the same reason. A table with no ``id`` column
    gives an extent and no counts. A row with a null ``id`` is left out of both
    counts and its frame stays in the extent, so a frame with no non-null id
    counts 0 in the mean.
    """
    if not path.exists():
        return None
    try:
        columns = read_parquet_column_names(path)
        if columns is None:
            return None
        wanted = [COLUMNS.frame_col]
        if COLUMNS.id_col in columns:
            wanted.append(COLUMNS.id_col)
        table = read_parquet_table_columns(path, wanted)
    except (OSError, ValueError, KeyError):
        return None
    if COLUMNS.frame_col not in table.columns:
        return None
    frames = _numeric_frames(table[COLUMNS.frame_col])
    extent = _extent_of(frames)
    if extent is None:
        return None
    first, last = extent
    if COLUMNS.id_col not in table.columns:
        return FrameMeasures(extent=extent, pair_frames=None, ids_per_frame=None)
    pairs = pd.DataFrame(
        {"frame": frames, "id": table.loc[frames.index, COLUMNS.id_col]}
    )
    pairs = pairs[pairs["id"].notna()].drop_duplicates()
    per_frame = pairs.groupby("frame").size().to_numpy(dtype="int64")
    return FrameMeasures(
        extent=extent,
        pair_frames=int((per_frame * (per_frame - 1)).sum()),
        ids_per_frame=len(pairs) / (last - first + 1),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredTable:
    """What the row of a table that is not kept records about it.

    The process that converts the table measures it, because no file is there to
    measure when the row is written.

    Attributes:
        frames: What :func:`frame_measures` gives.
        n_keypoints: What :func:`count_keypoints` gives.
        columns: The table's columns, as its parquet footer gives them.
        companions: Each file beside the source that the conversion read.
        converter_params: The converter params that the variant's
            ``params.json`` lacks because they are not hashed.
    """

    frames: FrameMeasures | None
    n_keypoints: int
    columns: tuple[FooterColumn, ...]
    companions: tuple[SourceCompanion, ...]
    converter_params: Mapping[str, object]


def measure_table(
    path: Path,
    *,
    companions: Iterable[SourceCompanion],
    converter_params: Mapping[str, object],
) -> MeasuredTable:
    """Measure the table at *path* for a row that records no file.

    Args:
        path: The table, which the caller may remove after this.
        companions: :attr:`MeasuredTable.companions`.
        converter_params: :attr:`MeasuredTable.converter_params`.

    Raises:
        ParquetUnreadable: If the footer of *path* does not read.
    """
    columns = read_footer(path).columns
    return MeasuredTable(
        frames=frame_measures(path),
        n_keypoints=count_keypoints(path),
        columns=columns,
        companions=tuple(companions),
        converter_params=dict(converter_params),
    )


class CellRow(Protocol):
    """One index row whose cells are read by column name, as a pandas row is."""

    def get(self, key: str, /) -> object:
        """Return the cell in column *key*, or ``None`` when the row has none."""
        ...


def read_frame_extent(row: CellRow) -> tuple[int, int] | None:
    """The recorded ``(frame_min, frame_max)`` of one index row, or ``None``.

    The only reader of those two cells, so the blank-is-unknown rule is applied
    in one place rather than at each caller. ``None`` covers every way the answer
    can be absent: a legacy row written before the columns existed, a row whose
    table could not be measured, and a half-written pair. A blank is never read
    as zero.
    """
    raw_min = text_cell(row.get(_FRAME_MIN))
    raw_max = text_cell(row.get(_FRAME_MAX))
    if not raw_min or not raw_max:
        return None
    try:
        return int(float(raw_min)), int(float(raw_max))
    except ValueError:
        return None


def read_pair_frames(row: CellRow) -> int | None:
    """The recorded ordered pairs summed over one row's frames, or ``None``.

    The only reader of the cell, under the rule :func:`read_media_frames` applies.
    ``None`` covers a blank cell, a table with no ids (:func:`records_no_ids`)
    and a value that will not parse.
    """
    return count_cell(row.get(_PAIR_FRAMES))


def read_ids_per_frame(row: CellRow) -> float | None:
    """The recorded mean ids present per frame of one row, or ``None``.

    The only reader of the cell, under the rule :func:`read_pair_frames` applies.
    """
    raw = text_cell(row.get(_IDS_PER_FRAME))
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def records_no_ids(row: CellRow) -> bool:
    """Whether one row records a table with no ``id`` column.

    The only reader of that answer. A blank cell is not it: a blank cell means
    the table was not measured.
    """
    return (
        _recorded_cell(row.get(_PAIR_FRAMES)) == NO_IDS
        and _recorded_cell(row.get(_IDS_PER_FRAME)) == NO_IDS
    )


def _recorded_cell(value: object) -> str:
    """One cell as it was recorded: ``""`` when blank, else its trimmed text.

    Unlike :func:`~mosaic.core.helpers.text_cell` it does not read
    :data:`NO_IDS` as an absent spelling.
    """
    if (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and math.isnan(value))
    ):
        return ""
    return str(value).strip()


def read_media_frames(row: CellRow) -> int | None:
    """The recorded length of one row's media axis, or ``None`` when unknown.

    The only reader of the cell, so blank-is-unknown is applied once rather than
    at each caller -- the sibling of :func:`read_frame_extent` and for the same
    reason. ``None`` covers a legacy row, a producer that did not ask the
    question, and a value that will not parse.
    """
    return count_cell(row.get(_MEDIA_FRAMES))


def read_frames_read(row: CellRow) -> int | None:
    """The recorded number of frames one row's tool read, or ``None`` when unknown.

    The only reader of the cell, under the rule :func:`read_media_frames` applies.
    ``None`` covers a legacy row, a producer that cannot know the count, and a
    value that will not parse.
    """
    return count_cell(row.get(_FRAMES_READ))


def read_known_tail_loss(row: CellRow) -> int | None:
    """The recorded known tail loss of one row's tool, or ``None`` when unknown.

    The only reader of the cell, under the rule :func:`read_media_frames` applies.
    ``None`` covers a legacy row, a producer that declares no loss, a file whose
    header was not read, and a value that will not parse.
    """
    return count_cell(row.get(_KNOWN_TAIL_LOSS))


def read_first_frame(row: CellRow) -> int | None:
    """Return the first frame that one row's table was numbered from, or ``None``.

    A tracker row with a blank cell and a recorded media composition was
    written before the column existed, and numbered its table from frame 0. A
    conversion row records a first frame only for a division, so its blank cell
    reads as unknown whatever its media cell holds. ``None`` covers a blank
    conversion cell, a row whose media composition is unknown, and a value that
    will not parse.
    """
    recorded = count_cell(row.get(_FIRST_FRAME))
    if recorded is not None:
        return recorded
    if (
        text_cell(row.get(_FIRST_FRAME))
        or not text_cell(row.get("consumed_media_composition"))
        or converted_format(text_cell(row.get("producer"))) is not None
    ):
        return None
    return 0


def read_carries_tracklets(row: CellRow) -> bool | None:
    """Return whether one row's table has ids that follow an animal, or ``None``.

    The only reader of the cell. A recorded ``"true"`` or ``"false"`` is the
    answer. A blank cell, or one that spells neither, is answered from the row's
    ``producer`` where the producer settles it
    (:data:`PRODUCERS_WITH_TRACKLETS`, :data:`PRODUCERS_WITHOUT_TRACKLETS`), so
    a row written before the cell keeps the answer of its producer. ``None``
    covers a conversion that was not told, a SLEAP run, and every derived
    variant, whose answer only the row can give.
    """
    recorded = text_cell(row.get(_CARRIES_TRACKLETS)).lower()
    if recorded == _TRACKLETS_TRUE:
        return True
    if recorded == _TRACKLETS_FALSE:
        return False
    producer = text_cell(row.get("producer"))
    if producer in PRODUCERS_WITH_TRACKLETS:
        return True
    if producer in PRODUCERS_WITHOUT_TRACKLETS:
        return False
    return None


def _rows_a_run_reads(
    ds: Dataset, frame: pd.DataFrame, tracks_run_id: str | None
) -> pd.DataFrame:
    """Return the one row of *frame* per entry that a run over the tracks input reads.

    Raises:
        AmbiguousTracksVariant: As :func:`select_variant_rows`.
    """
    if tracks_run_id is None:
        frame = unpinned_candidates(ds, frame, warn=False)
    return select_variant_rows(frame, tracks_run_id)


def rows_without_tracklets(
    ds: Dataset,
    tracks_run_id: str | None,
    entries: Collection[Entry] | None,
    *,
    index: pd.DataFrame | None = None,
) -> tuple[tuple[Entry, str], ...]:
    """Return ``(entry, run_id)`` for each tracks row that records no tracklets, sorted.

    Each entry is read from the row that :func:`select_variant_rows` resolves
    for *tracks_run_id*, over the rows in scope of *entries*, and ``run_id`` is
    that row's variant, empty for an unlabeled one. An entry whose row reads
    ``True`` or unknown (:func:`read_carries_tracklets`) is left out. An entry
    holding two variants when *tracks_run_id* is ``None`` raises
    :class:`AmbiguousTracksVariant` in the resolver; the planner refuses that
    case before it asks, so this answers ``()``.

    *index* is the tracks rows already read with :func:`tracks_rows`, or
    ``None`` to read them for this call.
    """
    frame = tracks_rows(ds) if index is None else index
    try:
        rows = rows_in_scope(_rows_a_run_reads(ds, frame, tracks_run_id), entries)
    except AmbiguousTracksVariant:
        return ()
    return tuple(
        sorted(
            (
                (text_cell(row.get("group")), text_cell(row.get("sequence"))),
                text_cell(row.get("run_id")),
            )
            for _, row in rows.iterrows()
            if read_carries_tracklets(row) is False
        )
    )


def tracklets_by_entry(
    ds: Dataset,
    tracks_run_id: str | None,
    entries: Collection[Entry],
    *,
    variants: Collection[str] | None = None,
) -> dict[Entry, bool | None]:
    """Return each entry's :func:`read_carries_tracklets`, sorted by entry.

    The answer is that of the row a run over *tracks_run_id* reads for the entry
    (:func:`select_variant_rows`), an unlabeled one included. An entry of
    *entries* that such a run reads no row of is left out.

    *variants* are the variants that a run without a *tracks_run_id* resolved. A
    row of any other one is not read, so a variant published after the run
    resolved its inputs neither changes an answer nor refuses the run.

    Raises:
        AmbiguousTracksVariant: As :func:`select_variant_rows`.
    """
    if not entries:
        return {}
    frame = rows_in_scope(tracks_rows(ds), entries)
    if tracks_run_id is None and variants is not None:
        frame = frame[frame["run_id"].isin({*variants, ""})].reset_index(drop=True)
    rows = _rows_a_run_reads(ds, frame, tracks_run_id)
    answers = {
        (text_cell(row.get("group")), text_cell(row.get("sequence"))): (
            read_carries_tracklets(row)
        )
        for _, row in rows.iterrows()
    }
    return dict(sorted(answers.items()))


def tracklets_by_view_entry(
    ds: Dataset, variants: Collection[str], entries: Collection[Entry]
) -> dict[Entry, bool | None]:
    """Return each entry's answer for a run over camera views, sorted by entry.

    Such a run reads the table of each entry under every one of *variants*, one
    for each camera. Each camera answers as :func:`tracklets_by_entry` does for
    its variant. The entry's ids follow animals only when every camera that has a
    row of it says so: one ``False`` makes it ``False``, and otherwise a row that
    does not say makes it ``None``.

    Raises:
        AmbiguousTracksVariant: As :func:`select_variant_rows`.
    """
    found: dict[Entry, set[bool | None]] = {}
    for variant in variants:
        for entry, answer in tracklets_by_entry(ds, variant, entries).items():
            found.setdefault(entry, set()).add(answer)
    return {
        entry: False if False in answers else None if None in answers else True
        for entry, answers in sorted(found.items())
    }


@dataclass(frozen=True, slots=True)
class RecordedRow:
    """The tracks row that records an entry's published table.

    Attributes:
        first_frame: The first frame that the table was numbered from, or
            ``None`` when the row does not establish it
            (:func:`read_first_frame`).
        media_changed: Whether the entry's media differs from what the row records
            (``consumed_media_composition``). An unknown media on either side is
            not a change.
    """

    first_frame: int | None
    media_changed: bool = False


def recorded_rows(ds: Dataset, run_id: str) -> dict[Entry, RecordedRow]:
    """Return the entries that dataset *ds*'s tracks index rows under variant *run_id*.

    Reads only the dataset's own index. A row of a linked dataset records a
    table in that dataset, and not the one that this dataset's variant
    directory holds. An entry with several rows takes its last. An entry
    without a row is left out.
    """
    from mosaic.core.pipeline.sequence_index import media_compositions_for

    index = read_tracks_index(ds)
    rows = {
        (text_cell(row.get("group")), text_cell(row.get("sequence"))): row
        for _, row in index[index["run_id"].astype(str) == run_id].iterrows()
    }
    current = media_compositions_for(ds, rows)
    return {
        entry: RecordedRow(
            first_frame=read_first_frame(row),
            media_changed=compositions_disagree(
                text_cell(row.get("consumed_media_composition")),
                current.get(entry, ""),
            ),
        )
        for entry, row in rows.items()
    }


def count_cell(value: object) -> int | None:
    """Parse the count in one cell, or ``None`` for a blank or bad one."""
    raw = text_cell(value)
    if not raw:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


type FrameAxisVerdict = Literal["tail_short", "mismatch"]
"""How a tool's read of a file disagrees with the frames the file holds.

``tail_short`` is a shortfall within what the producer's tool is known to lose
at the end of the file it read (:func:`tail_allowance`). ``mismatch`` is every
other disagreement: a larger shortfall, an overshoot, or any shortfall of a
producer that declares no loss.
"""


@dataclass(frozen=True, slots=True)
class TailAllowance:
    """How many frames short of the end of its file a table's tool may stop.

    Attributes:
        frames: The shortfall allowed as a known tail loss.
        known: Whether *frames* is the loss that the file's own header gives,
            or zero for a producer that declares no loss. ``False`` when the
            file is unknown or could not be probed, and *frames* is the most the
            producer loses on any file.
    """

    frames: int
    known: bool

    def describe(self, producer: str) -> str:
        """Say what *producer*'s tool is allowed, for a report of a tail loss."""
        if self.known:
            return (
                f"the {self.frames} that {producer} leaves unread at the end of "
                "this file"
            )
        return (
            f"the {self.frames} that {producer} leaves unread at the end of any "
            "file at most, because the file it read is unknown or could not be "
            "probed"
        )


def tail_allowance(producer: str, known_tail_loss: int | None) -> TailAllowance:
    """How far short of the end of its file a table's tool may stop reading.

    *known_tail_loss* is the loss recorded for the file the tool read, and is
    allowed when there is one. Otherwise the table is allowed the most that
    *producer*'s root declares it loses on any file (``TrackingRoot.tail_loss``),
    and nothing for a producer that declares none, including one that is no
    tracking root.
    """
    if known_tail_loss is not None:
        return TailAllowance(frames=known_tail_loss, known=True)
    root = TRACKING_ROOTS.get(producer)
    loss = None if root is None else root.tail_loss
    return TailAllowance(frames=0 if loss is None else loss.most, known=loss is None)


def frame_axis_verdict(
    producer: str, *, read: int, media: int, known_tail_loss: int | None
) -> FrameAxisVerdict | None:
    """Classify *read* frames against *media*, for a table that *producer* made.

    The one rule for the comparison, which the bridge applies as it publishes and
    :func:`frame_axis_mismatches` and :func:`frame_tail_shortfalls` apply to the
    recorded cells.

    Returns:
        ``None`` when the two agree, ``"tail_short"`` when the tool read short by
        no more than :func:`tail_allowance` gives *known_tail_loss*, and
        ``"mismatch"`` otherwise.
    """
    if read == media:
        return None
    allowed = tail_allowance(producer, known_tail_loss).frames
    if 0 < media - read <= allowed:
        return "tail_short"
    return "mismatch"


@dataclass(frozen=True, slots=True)
class FrameAxisMismatch:
    """One table whose tool read a different number of frames than its media holds.

    Carries the variant as well as the entry, because an entry legitimately
    holds several and they need not agree: re-tracking under a new recipe leaves
    the old table in place, and "which of these is off, and by how much" is the
    question being asked.

    ``read`` is the row's ``frames_read`` and ``media`` its ``media_frames``.
    """

    run_id: str
    group: str
    sequence: str
    read: int
    media: int


@dataclass(frozen=True, slots=True)
class FrameTailShortfall:
    """One table whose tool read short of its media by no more than it is allowed.

    ``producer`` is the row's producer, and ``allowance`` how many frames short
    of the end of its file the tool may stop, and whether that is the file's own
    loss or the most the producer loses on any file. The count says how many
    frames are missing and not where: the same number lost earlier in the file
    would read the same.
    """

    run_id: str
    group: str
    sequence: str
    producer: str
    read: int
    media: int
    allowance: TailAllowance


def frame_axis_mismatches(
    ds: Dataset, run_id: str | None = None
) -> tuple[FrameAxisMismatch, ...]:
    """Every table whose tool read a different number of frames than its media holds.

    The comparison the two measurements exist for. A tool can read fewer frames
    than the media holds, as TRex does at the end of every file it opens. When
    the frames it misses are not all at the end, the result is a table whose
    ``frame`` column no longer addresses the video. Nothing else in the toolkit
    notices: the table is schema-valid, and every quantity computed *inside* it
    is right.

    A shortfall within what the producer's tool is known to lose at the end of
    the file it read is not a mismatch. :func:`frame_tail_shortfalls` reports it,
    and :func:`frame_axis_verdict` decides between the two.

    **Rows are reported, never resolved between.** This deliberately does not go
    through :func:`select_variant_rows`, which refuses to choose between two
    recipes for one entry -- correct when a caller needs *the* table, and exactly
    wrong here. A dataset re-tracked under a new recipe holds both variants for
    a while, and that is the dataset most in need of this answer; resolving
    would raise on it instead. So each row answers for itself and names its
    variant.

    **Both cells must be non-empty to count**, the honest-empty rule
    :func:`drifted_media_entries` follows. A blank on either side is the absence
    of an answer and never evidence of agreement or of disagreement.

    The table's own extent is not compared. ``frame_max`` is the last frame
    carrying a row, not the last frame the tool read, so a recording that ends
    with no animal in view would read as a short axis on every ordinary run.
    A record holds both counts and the variant, for the caller to decide what
    to do.

    An overshoot is reported too, and in the same shape. A container frame count
    that disagrees with what a tool decoded by a frame or two is mundane --
    :meth:`~mosaic.core.media.timeline.ConcatenatedTimeline.segment_for_frame`
    already tolerates it -- but it is still the two axes disagreeing, and
    deciding which direction is benign is the caller's call to make with the
    numbers in hand.

    Args:
        ds: The dataset whose tracks index is read.
        run_id: One tracks variant, or ``None`` for every row in the index.

    Returns:
        One record per disagreeing table, ordered by variant then entry. Empty
        when they agree or when neither side was measured.
    """
    return frame_axis_findings(_variant_rows(ds, run_id)).mismatches


def frame_tail_shortfalls(
    ds: Dataset, run_id: str | None = None
) -> tuple[FrameTailShortfall, ...]:
    """Every table whose tool read short by no more than it is known to lose.

    The rows that :func:`frame_axis_mismatches` leaves out, under the same rules:
    each row answers for itself, and both cells must be recorded. A tail loss
    moves no frame of the table off the video. A count cannot show that the
    missing frames were at the end, so a record names the allowance beside the
    two numbers, and whether it is the file's own, and a caller reporting it says
    what it cannot show.

    Args:
        ds: The dataset whose tracks index is read.
        run_id: One tracks variant, or ``None`` for every row in the index.

    Returns:
        One record per such table, ordered by variant then entry.
    """
    return frame_axis_findings(_variant_rows(ds, run_id)).tail_shortfalls


@dataclass(frozen=True, slots=True)
class FrameAxisFindings:
    """The tables whose tool read another number of frames than their media holds.

    Attributes:
        mismatches: What :func:`frame_axis_mismatches` reports.
        tail_shortfalls: What :func:`frame_tail_shortfalls` reports.
    """

    mismatches: tuple[FrameAxisMismatch, ...]
    tail_shortfalls: tuple[FrameTailShortfall, ...]


def frame_axis_findings(rows: pd.DataFrame) -> FrameAxisFindings:
    """Classify every row of *rows*, as read from the tracks index, in one pass.

    For a caller that already holds the rows, as the inventory does, so that
    each variant is not read again. :func:`frame_axis_mismatches` and
    :func:`frame_tail_shortfalls` give the same records for a variant they read.
    """
    measured = _measured_rows(rows)
    return FrameAxisFindings(
        mismatches=tuple(
            FrameAxisMismatch(
                run_id=row.run_id,
                group=row.group,
                sequence=row.sequence,
                read=row.read,
                media=row.media,
            )
            for row in measured
            if row.verdict == "mismatch"
        ),
        tail_shortfalls=tuple(
            FrameTailShortfall(
                run_id=row.run_id,
                group=row.group,
                sequence=row.sequence,
                producer=row.producer,
                read=row.read,
                media=row.media,
                allowance=row.allowance,
            )
            for row in measured
            if row.verdict == "tail_short"
        ),
    )


def _variant_rows(ds: Dataset, run_id: str | None) -> pd.DataFrame:
    """The tracks rows of variant *run_id*, or all of them for ``None``."""
    df = tracks_rows(ds)
    if run_id is None or df.empty:
        return df
    return df[df["run_id"].astype(str) == run_id]


@dataclass(frozen=True, slots=True)
class _MeasuredRow:
    """One tracks row whose two counts are recorded and disagree."""

    run_id: str
    group: str
    sequence: str
    producer: str
    read: int
    media: int
    allowance: TailAllowance
    verdict: FrameAxisVerdict


def _measured_rows(rows: pd.DataFrame) -> list[_MeasuredRow]:
    """Every row of *rows* whose recorded counts disagree.

    Ordered by variant, then group, then sequence.
    """
    found: list[_MeasuredRow] = []
    for _, series in rows.iterrows():
        read = read_frames_read(series)
        media = read_media_frames(series)
        if read is None or media is None:
            continue
        producer = text_cell(series.get("producer"))
        known = read_known_tail_loss(series)
        verdict = frame_axis_verdict(
            producer, read=read, media=media, known_tail_loss=known
        )
        if verdict is None:
            continue
        found.append(
            _MeasuredRow(
                run_id=str(series.get("run_id", "")),
                group=str(series["group"]),
                sequence=str(series["sequence"]),
                producer=producer,
                read=read,
                media=media,
                allowance=tail_allowance(producer, known),
                verdict=verdict,
            )
        )
    return sorted(found, key=lambda m: (m.run_id, m.group, m.sequence))


FrameExtents = dict[tuple[str, str], tuple[int, int]]
"""Each entry's recorded ``(frame_min, frame_max)``. Absent means unmeasured."""


def read_frame_extents(
    ds: Dataset,
    run_id: str | None = None,
    *,
    groups: Collection[str] | None = None,
    variants: Collection[str] | None = None,
) -> FrameExtents:
    """Every entry's recorded frame extent, from the merged tracks rows.

    Read from the **index**, never from the tables. Adjacency is computed during
    :func:`build_manifest`, which also runs to *predict* an identifier before
    anything has been computed -- there is no parquet to measure there, and a
    read per entry at every manifest build would not be affordable if there were.

    An entry whose extent was never recorded is simply absent from the result;
    see :func:`~mosaic.core.pipeline.tracks_index.read_frame_extent` for the ways
    that happens. Sourced from the tracks index whatever a feature's inputs are,
    because when a recording was divided in time is a property of the dataset,
    not of whichever input a caller happened to list first.

    Args:
        ds: The dataset whose tracks rows to read, with its links'.
        run_id: The tracks variant to read, or ``None`` for the variant each
            entry resolves to (:func:`select_variant_rows`).
        groups: Read only the entries of these groups, or ``None`` for every
            entry. An entry outside them is not resolved. Two labeled variants
            of it do not refuse the read.
        variants: Under ``run_id=None``, resolve each entry among these variants
            and its unlabeled rows, or ``None`` for every variant.

    Raises:
        ValueError: If an entry read under ``run_id=None`` has two labeled
            variants among those considered.
    """
    return frame_extents_of(
        read_variant_rows(ds, run_id, groups=groups, variants=variants)
    )


def read_variant_rows(
    ds: Dataset,
    run_id: str | None = None,
    *,
    groups: Collection[str] | None = None,
    variants: Collection[str] | None = None,
) -> pd.DataFrame:
    """Every entry's tracks row under one variant, from the merged tracks rows.

    The rows :func:`read_frame_extents` reads its extents from, so the entries
    the index holds and their extents come from one resolution.

    Args:
        ds: The dataset whose tracks rows to read, with its links'.
        run_id: The tracks variant to read, or ``None`` for the variant each
            entry resolves to (:func:`select_variant_rows`).
        groups: Read only the entries of these groups, or ``None`` for every
            entry.
        variants: Under ``run_id=None``, resolve each entry among these variants
            and its unlabeled rows, or ``None`` for every variant.

    Returns:
        One row per entry, as :func:`select_variant_rows` returns them.

    Raises:
        ValueError: If an entry read under ``run_id=None`` has two labeled
            variants among those considered.
    """
    df = tracks_rows(ds)
    if groups is not None:
        df = df[df["group"].astype(str).isin(set(groups))]
    if run_id is None:
        if variants is None:
            df = unpinned_candidates(ds, df, warn=False)
        else:
            df = prefer_known_rows(
                ds, df[df["run_id"].astype(str).isin({*variants, ""})]
            )
    return select_variant_rows(df, run_id)


def frame_extents_of(rows: pd.DataFrame) -> FrameExtents:
    """Return the recorded frame extent of each entry of *rows*.

    Args:
        rows: Tracks index rows, one per entry, such as
            :func:`select_variant_rows` returns.

    Returns:
        Each entry's extent. An entry without a recorded extent is absent.
    """
    extents: FrameExtents = {}
    for _, series in rows.iterrows():
        extent = read_frame_extent(series)
        if extent is not None:
            extents[(str(series["group"]), str(series["sequence"]))] = extent
    return extents


def backfill_frame_extents(ds: Dataset, *, dry_run: bool = False) -> pd.DataFrame:
    """Measure and record the frame extent of every row that lacks one.

    The migration path for a dataset converted before the columns existed. Its
    rows read blank, and ``overlap_frames`` refuses a continuous group with a
    blank extent, since nothing knows whether its sequences share one frame
    axis. A dataset whose continuous groups use overlap has to be measured once.
    Rows that the current writer appends record the extent already.

    The only thing in the toolkit that re-measures an index column: ``reindex``
    prunes rows and never opens a file, and ``reconcile`` re-addresses runs from
    their sidecars. This opens one column of each parquet.

    The measurement runs as the decision of the write, over the rows the write is
    handed, for the reason ``prune_missing`` does: an append landing between the
    read and the rewrite would be erased by a frame computed before it existed. A
    dry run writes nothing and takes no lock.

    A ``source`` row is left as it is (:func:`is_source_row`), as every pass of
    ``mosaic measure-tracks`` leaves it.

    Returns the rows it filled (or would fill), with the measured values.
    """
    path = tracks_index_path(ds)
    if not index_present(path):
        return empty_tracks_frame()

    def build(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
        df = _tracks_frame_of_text(base)
        if df.empty:
            return IndexBuild(None, df.iloc[0:0])
        filled: list[int] = []
        for position, row in df.iterrows():
            if is_source_row(row) or read_frame_extent(row) is not None:
                continue
            extent = frame_extent(ds.resolve_path(str(row["abs_path"])))
            if extent is None:
                continue
            df.at[position, _FRAME_MIN] = str(extent[0])
            df.at[position, _FRAME_MAX] = str(extent[1])
            filled.append(cast("int", position))
        measured = df.loc[filled].reset_index(drop=True)
        return IndexBuild(df if filled else None, measured)

    return write_index_file(path, build, dry_run=dry_run)


def backfill_pair_frames(ds: Dataset, *, dry_run: bool = False) -> pd.DataFrame:
    """Measure and record the pair frames and ids per frame of every row that lacks them.

    The migration path for a dataset indexed before the two cells existed. A row
    is filled when its ``pair_frames`` cell is blank, so a row that records
    :data:`NO_IDS` is not opened again, and a table that cannot be measured stays
    blank. Opens the ``frame`` and ``id`` columns of each such table.

    The measurement runs as the decision of the write, as in
    :func:`backfill_frame_extents`. A dry run writes nothing and takes no lock.

    Returns the rows it filled (or would fill), with the measured values.
    """
    path = tracks_index_path(ds)
    if not index_present(path):
        return empty_tracks_frame()

    def build(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
        df = _tracks_frame_of_text(base)
        if df.empty:
            return IndexBuild(None, df.iloc[0:0])
        filled: list[int] = []
        for position, row in df.iterrows():
            if is_source_row(row) or _recorded_cell(row.get(_PAIR_FRAMES)):
                continue
            measures = frame_measures(ds.resolve_path(str(row["abs_path"])))
            if measures is None:
                continue
            df.at[position, _PAIR_FRAMES] = _pair_frames_cell(measures)
            df.at[position, _IDS_PER_FRAME] = _ids_per_frame_cell(measures)
            filled.append(cast("int", position))
        measured = df.loc[filled].reset_index(drop=True)
        return IndexBuild(df if filled else None, measured)

    return write_index_file(path, build, dry_run=dry_run)


def backfill_table_digests(ds: Dataset, *, dry_run: bool = False) -> pd.DataFrame:
    """Record the table digest of every row that lacks one.

    The migration path for a dataset indexed before the column existed. Its rows
    read blank, and a feature over them cannot tell a table written again in place
    from the one it read. A row is filled when its ``table_digest`` cell is blank
    and its table can be read, so a table that is missing or unreadable stays
    blank. A row that holds a digest is not opened again, so a table written
    again under a row is recorded by the write that replaced the row and not by
    this. **Decodes every column of each such table**, which takes longer than any
    other pass over this index.

    The digests are computed before the write, as :func:`_backfill_cell` asks its
    rule, because reading the tables of a large index takes longer than a producer
    publishing meanwhile waits for the lock. They are applied as the decision of
    the write, over the rows it is handed, and a row that changed or was added
    since it was read keeps its cell. A dry run writes nothing and takes no lock.

    Returns the rows it filled (or would fill), with the measured digests.
    """
    path = tracks_index_path(ds)
    if not index_present(path):
        return empty_tracks_frame()
    judged = read_tracks_index(ds)
    digests: dict[tuple[str, ...], str] = {}
    for position in range(len(judged)):
        row = judged.iloc[position]
        if is_source_row(row) or text_cell(row.get(_TABLE_DIGEST)):
            continue
        try:
            digests[_row_cells(judged, position)] = values_digest(
                ds.resolve_path(text_cell(row["abs_path"]))
            )
        except (OSError, ParquetUnreadable):
            continue

    def build(base: pd.DataFrame) -> IndexBuild[pd.DataFrame]:
        df = _tracks_frame_of_text(base)
        filled: list[int] = []
        for position in range(len(df)):
            digest = digests.get(_row_cells(df, position))
            if digest is None:
                continue
            df.at[position, _TABLE_DIGEST] = digest
            filled.append(position)
        measured = df.loc[filled].reset_index(drop=True)
        return IndexBuild(df if filled else None, measured)

    return write_index_file(path, build, dry_run=dry_run)


def _pair_frames_cell(measures: FrameMeasures) -> str:
    """The ``pair_frames`` cell of *measures*."""
    return NO_IDS if measures.pair_frames is None else str(measures.pair_frames)


def _ids_per_frame_cell(measures: FrameMeasures) -> str:
    """The ``ids_per_frame`` cell of *measures*."""
    if measures.ids_per_frame is None:
        return NO_IDS
    return f"{measures.ids_per_frame:.{_IDS_PER_FRAME_DIGITS}f}"


@dataclass(frozen=True, slots=True)
class CellBackfill:
    """The rows that one pass over a count cell of the tracks index changed or kept.

    A pass rewrites every row whose cell the rule answers for, and leaves the
    rest. Each frame contains whole index rows. A dry run reports the same rows
    and writes nothing.

    Attributes:
        written: The rows given a count they did not hold, blank or different,
            with the count.
        cleared: The rows whose cell the rule leaves blank and which held a
            value, with the value they held.
        not_established: The rows holding a value that the pass could not check,
            because what their run read cannot be established now, with the value
            they keep.
        unregistered: The rows the pass could not judge, whatever they hold,
            because their producer's op is not registered in this process.
            ``mosaic.tracking.register_ops`` registers every tracking op and its
            readers. Reported apart from ``not_established`` because the same
            pass, run after that call, answers for them.
    """

    written: pd.DataFrame
    cleared: pd.DataFrame
    not_established: pd.DataFrame
    unregistered: pd.DataFrame


type CellRule = Callable[[CellRow], RuleValue | Unanswered]
"""The publication rule for one row's count cell: its value, or why it has none."""


def _backfill_cell(
    ds: Dataset,
    column: str,
    judge: Callable[[pd.DataFrame], CellRule],
    *,
    dry_run: bool,
) -> CellBackfill:
    """Rewrite *column* of every row to what the rule gives it.

    *judge* is given the index as read, reads the records that its rows share
    (:class:`~mosaic.core.pipeline.tracks_axis.BackfillReads`), and returns the
    rule for one row. A row that the rule leaves
    :data:`~mosaic.core.pipeline.tracks_axis.Unanswered` keeps its cell.

    **The rule is asked before the write.** It reads media, the files each run
    left and their headers, which over a large index can take longer than a
    producer publishing meanwhile waits for the lock. The answers are applied as
    the decision of the write, over the rows it is handed, and a row that changed
    or was added since it was judged keeps its cell: its producer wrote it after
    the rule was asked. A dry run writes nothing and takes no lock.
    """
    path = tracks_index_path(ds)
    if not index_present(path):
        empty = empty_tracks_frame()
        return CellBackfill(
            written=empty, cleared=empty, not_established=empty, unregistered=empty
        )
    judged = read_tracks_index(ds)
    rule = judge(judged)
    # A ``source`` row is not judged and keeps its cell.
    answers = {
        _row_cells(judged, position): rule(judged.iloc[position])
        for position in range(len(judged))
        if not is_source_row(judged.iloc[position])
    }

    def build(base: pd.DataFrame) -> IndexBuild[CellBackfill]:
        df = _tracks_frame_of_text(base)
        before = df.copy()
        written: list[int] = []
        cleared: list[int] = []
        kept: list[int] = []
        unread: list[int] = []
        for position in range(len(df)):
            value = answers.get(_row_cells(df, position))
            if value is None:
                continue
            held = text_cell(df.at[position, column])
            if value == "unregistered":
                unread.append(position)
                continue
            if value == "not-established":
                if held:
                    kept.append(position)
                continue
            if value.count is None:
                if not held:
                    continue
                cleared.append(position)
                df.at[position, column] = ""
                continue
            if count_cell(held) == value.count:
                continue
            written.append(position)
            df.at[position, column] = str(value.count)
        return IndexBuild(
            df if written or cleared else None,
            CellBackfill(
                written=df.loc[written].reset_index(drop=True),
                cleared=before.loc[cleared].reset_index(drop=True),
                not_established=df.loc[kept].reset_index(drop=True),
                unregistered=df.loc[unread].reset_index(drop=True),
            ),
        )

    return write_index_file(path, build, dry_run=dry_run)


def _row_cells(frame: pd.DataFrame, position: int) -> tuple[str, ...]:
    """Every cell of the row at *position* of *frame*, as text.

    What a row was when it was judged, which tells it from a row republished or
    added since.
    """
    return tuple(text_cell(cell) for cell in frame.iloc[position])


def _entries_of(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """The ``(group, sequence)`` entry of each row of *frame*."""
    return [
        (text_cell(group), text_cell(sequence))
        for group, sequence in zip(frame["group"], frame["sequence"], strict=True)
    ]


def backfill_media_frames(ds: Dataset, *, dry_run: bool = False) -> CellBackfill:
    """Rewrite every row's media-axis length to what the bridge's rule gives it.

    The migration path for tables published before the column existed, and for
    cells an earlier pass filled against the rule. A run records the number as it
    publishes, and the bridge serves an existing parquet before it converts
    anything, so a table already on disk gains the cell here or not at all,
    unless its tracker publishes it again through a republish. The comparison
    needs the frames the tool read as well, which :func:`backfill_frames_read`
    fills.

    **Its own pass, not an extension of :func:`backfill_frame_extents`.** The two
    read different sources of truth: that one opens a column of each parquet,
    this one asks the media index what the entry resolves to. Folding them
    together would put one function's failure mode on the other's.

    **A row is rewritten by the rule a producer records it by.** The axis of what
    the row's run read is rebuilt from the variant's record and the media index
    (:func:`~mosaic.core.pipeline.tracks_axis.recorded_media_frames`). A count is
    written over a blank or a different value. A cell the rule leaves blank is
    cleared: a run under a frame window, a run on a trimmed or decimated media
    variant, and a converted, resampled or upgraded table, which no tool made
    from media. An earlier version of this pass filled the cell of a windowed
    run, or of a table that no tool made, from the entry's media, and such a cell
    compared with a count of frames read reports a mismatch that is not there.

    **A row whose run cannot be established keeps its value**, and is reported
    in ``not_established``: an unmounted or moved media root, a lost variant
    record, or media changed since the run, none of which shows the cell to be
    wrong. A tracker row whose op this process has not registered keeps its
    value too, and is reported in ``unregistered``:
    ``mosaic.tracking.register_ops`` registers every tracking op.

    Returns:
        The rows written, cleared and left unchecked, or that would be.
    """

    def judge(rows: pd.DataFrame) -> CellRule:
        reads = BackfillReads(ds, _entries_of(rows))

        def rule(row: CellRow) -> RuleValue | Unanswered:
            return recorded_media_frames(
                ds,
                producer=text_cell(row.get("producer")),
                variant=text_cell(row.get("run_id")),
                group=text_cell(row.get("group")),
                sequence=text_cell(row.get("sequence")),
                consumed_media=text_cell(row.get("consumed_media_composition")),
                reads=reads,
            )

        return rule

    return _backfill_cell(ds, _MEDIA_FRAMES, judge, dry_run=dry_run)


def backfill_frames_read(ds: Dataset, *, dry_run: bool = False) -> CellBackfill:
    """Rewrite every row's count of frames read to what its run left on disk.

    The count is the tool's, so only something the run left on disk can tell it
    after the fact (:func:`~mosaic.core.pipeline.tracks_axis.recorded_frames_read`):
    the ``.pv`` a TRex conversion wrote, the response a runner wrote beside its
    predictions, or a Lightning Pose table, which has a row at every frame read.
    A conversion's count is read from its source by its converter, so its cell is
    filled when blank and rewritten when the source now holds another count. A
    count is written over a blank or a different value, and a resampled or
    upgraded table's cell is cleared, since no tool read media for it, as is a
    converted table's whose converter records no count. A row keeps its value,
    and is reported in ``not_established``, when its producer leaves nothing that
    tells, as SLEAP's tracker and the localizer do, when what it left is gone,
    and when a conversion's source is missing or unreadable. A missing file never
    clears a cell. A tracker row whose op this process has not registered, and a
    conversion whose converter it has not registered, keep their values and are
    reported in ``unregistered``. ``mosaic.tracking.register_ops`` registers
    every tracking op and its reader.

    A separate pass, as :func:`backfill_media_frames` is, because it reads
    another source of truth.

    Returns:
        The rows written, cleared and left unchecked, or that would be.
    """

    def rule(row: CellRow) -> RuleValue | Unanswered:
        source = text_cell(row.get("source_abs_path"))
        return recorded_frames_read(
            ds,
            producer=text_cell(row.get("producer")),
            table=ds.resolve_path(text_cell(row.get("abs_path"))),
            source=ds.resolve_path(source) if source else None,
        )

    def judge(_rows: pd.DataFrame) -> CellRule:
        return rule

    return _backfill_cell(ds, _FRAMES_READ, judge, dry_run=dry_run)


def backfill_known_tail_loss(ds: Dataset, *, dry_run: bool = False) -> CellBackfill:
    """Rewrite every row's known tail loss to what the file its tool read gives.

    Only a producer whose root declares a loss (``TrackingRoot.tail_loss``) has
    one, and only what its run left on disk names the file it read
    (:func:`~mosaic.core.pipeline.tracks_axis.recorded_tail_loss`): the source a
    TRex ``.pv`` records, or the clip list a TRex run index row records once the
    ``.pv`` is swept. A count is written over a blank or a different value,
    and every other producer's cell is cleared. A row keeps its value, and is
    reported in ``not_established``, when the record or the file is gone, the
    file's header cannot be read, or the entry's media has changed since the run,
    which leaves another file at the path the run recorded. Such a row, when
    blank, is allowed the most the producer loses on any file
    (:func:`tail_allowance`). A tracker row whose op this process has not
    registered is reported in ``unregistered``.

    A separate pass, as :func:`backfill_media_frames` is, because it reads
    another source of truth.

    Returns:
        The rows written, cleared and left unchecked, or that would be.
    """

    def judge(rows: pd.DataFrame) -> CellRule:
        reads = BackfillReads(ds, _entries_of(rows))

        def rule(row: CellRow) -> RuleValue | Unanswered:
            source = text_cell(row.get("source_abs_path"))
            return recorded_tail_loss(
                ds,
                producer=text_cell(row.get("producer")),
                table=ds.resolve_path(text_cell(row.get("abs_path"))),
                source=ds.resolve_path(source) if source else None,
                group=text_cell(row.get("group")),
                sequence=text_cell(row.get("sequence")),
                consumed_media=text_cell(row.get("consumed_media_composition")),
                reads=reads,
            )

        return rule

    return _backfill_cell(ds, _KNOWN_TAIL_LOSS, judge, dry_run=dry_run)


class RawRowRemoved(RuntimeError):
    """The raw row of a conversion was removed before its row was written."""

    @classmethod
    def of(cls, draft: TracksRowDraft) -> RawRowRemoved:
        """The error for *draft*, naming its source and its entry."""
        key = make_entry_key(text_cell(draft.group), text_cell(draft.sequence))
        return cls(
            f"the raw row of {draft.source} was removed, so no row was written "
            f"for entry {key}."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TracksRowDraft:
    """The arguments of one :func:`write_tracks_row` call, held for a later write.

    A worker that writes a table returns its draft, and the process that owns the
    index writes it, in an order of its choosing. The fields are those of
    :func:`write_tracks_row` after ``ds``, which documents each of them.

    ``camera`` is required, as ``carries_tracklets`` is, so that every producer
    states the camera of its table and a blank is never an omission.

    ``table_digest`` is the digest of the table's values
    (:func:`~mosaic.core.pipeline.parquet_reader.values_digest`), which the
    process that writes the table computes and the one that commits the row
    does not: a decode of every column would serialize a run's publication. It is
    required, so no publisher leaves it out.

    ``output_digest`` is the digest of the table file's bytes, which the process that
    stages the table takes from the staged file (:func:`~mosaic.core.pipeline.staged_tables.staged_file_digest`),
    before the rename, and the one that commits the row does not read. It is required
    for the same reason. A writer that rows a file it did not stage passes the digest
    of that file, and blank is a row read unchecked.

    ``measured`` makes the row one of storage ``source`` (:func:`is_source_row`),
    which records no file at ``out_path``. The row takes its counts, its columns
    and its storage cells from ``measured`` instead of from a file, and its
    ``output_digest`` is blank. ``None`` for a table that is at ``out_path``.
    """

    run_id: str
    group: object
    sequence: object
    out_path: Path
    producer: str
    std_format: str
    n_rows: int
    carries_tracklets: bool | None
    camera: str
    table_digest: str
    output_digest: str
    producer_run_id: str = ""
    source: Path | str = ""
    source_md5: str = ""
    consumed_source_roots: Sequence[str] = ()
    records_media: bool = False
    media_composition: str | None = None
    media_frames: int | None = None
    frames_read: int | None = None
    known_tail_loss: int | None = None
    first_frame: int | None = None
    consumed_composition: str | None = None
    appearance_path: Path | None = None
    converter_origin: InstalledOrigin | None = None
    table_schema: TableSchema | None = None
    measured: MeasuredTable | None = None

    def write(self, ds: Dataset) -> None:
        """Write the row, as :func:`write_tracks_row` does.

        Raises:
            RawRowRemoved: If the draft consumes ``tracks_raw`` and no row of
                ``tracks_raw/index.csv`` names its source. No row is written.
        """
        if write_tracks_rows(ds, [self]):
            raise RawRowRemoved.of(self)


def write_tracks_row(
    ds: Dataset,
    *,
    run_id: str,
    group: object,
    sequence: object,
    out_path: Path,
    producer: str,
    std_format: str,
    n_rows: int,
    carries_tracklets: bool | None,
    camera: str,
    producer_run_id: str = "",
    source: Path | str = "",
    source_md5: str = "",
    consumed_source_roots: Sequence[str] = (),
    records_media: bool = False,
    media_composition: str | None = None,
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
    first_frame: int | None = None,
    consumed_composition: str | None = None,
    appearance_path: Path | None = None,
    converter_origin: InstalledOrigin | None = None,
    output_digest: str | None = None,
    table_schema: TableSchema | None = None,
) -> None:
    """Record one standardized-tracks table.

    The only way to write one row of this index. :func:`write_tracks_rows` writes
    several rows in one write of the same index, and this calls it with one row.

    Keyword-only throughout: the call sites pass ``group`` and
    ``sequence`` adjacently, and transposing them would be silent.

    ``n_keypoints`` is **measured from the parquet just written**, not passed in.
    Every caller already holds the frame and could have passed a count, but then
    six call sites would each have to remember to, and one that forgot would
    record "no keypoints" -- a claim, not an absence -- about a table full of
    them. Reading it back costs one footer read on a path that has just written
    the whole file.

    ``group``/``sequence`` are typed ``object`` and read through
    :func:`~mosaic.core.helpers.text_cell` here because one caller reads them
    straight off a pandas ``Series``, where they arrive as ``numpy`` scalars; a
    frozen dataclass does no coercion, so an ``np.int64`` would land as an
    integer CSV column and defeat the dedup that holds this index to one row per
    entry. ``str()`` alone was not enough: it spells a blank group -- a float
    NaN off a CSV -- as the word "nan", which then names an entry that has no
    composition recorded under it.

    ``media_frames`` is how many frames the producer's *media* held, passed
    rather than measured here for the reason ``records_media`` is: only the
    caller knows what it resolved and read. ``None`` records a blank, which is
    the honest cell for a producer that never asked -- a conversion, which reads
    the media's facts and not its frames, or a run deliberately covering less
    than the whole video. :func:`frame_axis_mismatches` compares it with
    ``frames_read`` and does not compare a conversion row.
    ``frames_read`` is how many frames the producer's tool read, passed for the
    same reason, and ``None`` records a blank for a producer that cannot know it.
    A conversion passes its converter's count of the source file's frames.
    ``known_tail_loss`` is how many frames short of the end of the file it read
    the tool is known to stop, and ``None`` records a blank where no loss is
    declared or the file's header was not read. ``first_frame`` is the
    sequence's first frame that a producer reading media numbered the table
    from. A conversion passes it only for a division, the frame it moved the
    table by, and ``None`` records a blank for every other conversion.
    ``consumed_composition`` is recorded in place of the composition of the
    source roots among ``consumed_source_roots``. An op that computes a table
    from another variant passes what that table was built from, which no source
    root records. ``appearance_path`` is the appearance table written beside
    the tracks table, stored root-relative, and ``None`` records a blank.
    ``carries_tracklets`` says whether the table's ``id`` follows one animal
    over time. It is recorded as ``"true"`` or ``"false"``, and ``None``
    records a blank for a producer that cannot say. A caller always passes it,
    so a blank is never an omission.

    ``camera`` is the camera that the table was read at: the camera that the
    producer's params name, or the camera of the source row for an op that derives
    the variant from another. ``""`` for a producer that read no camera, as a
    conversion, and for a run whose params named none. A caller always passes it.

    ``converter_origin`` is the entry point and distribution of an installed
    converter, which a conversion passes and every other producer leaves
    ``None``. It is recorded as the ``converter_distribution`` cell,
    ``<name> <version>``, and ``None`` records a blank.

    The row records the built-in schema and the space of ``std_format`` from the
    registry. ``table_schema`` is the record to write when ``std_format`` is not
    registered, which an op that derives a variant passes from its source row.

    ``table_digest`` is **measured from the table at ``out_path``**, as
    ``n_keypoints`` is, by the caller's own thread and before the index is
    locked, and a table that cannot be read records a blank, as it does for the
    other measured cells. A publisher that stages its tables and commits them in
    batches builds :class:`TracksRowDraft` itself and passes the digest it measured
    in its worker (:func:`~mosaic.core.pipeline.staged_tables.staged_table_digest`).

    ``output_digest`` is the digest of the table file's bytes. A writer that wrote
    the table through :func:`~mosaic.core.pipeline.writers.write_parquet_digested`
    passes the digest it returned, which is of the staged bytes before the rename.
    ``None`` measures the file at ``out_path``, for a row that records a table the
    caller did not write: a reuse, a republish or an adopted table. An unreadable
    file records a blank.

    ``records_media`` says whether this producer read the entry's media, which
    the row then records as it stands at the write. A **bridge** read video -- a
    tracker or an inference run opens the entry's media -- so its row records
    what that media was, and a re-transcode then shows as drift rather than as a
    current run over different pixels. A **conversion** reads the media's facts
    -- the measured rate and the recorded frames and size that bound its table
    -- and its row records them the same way. Passed rather than inferred,
    because only the caller knows which it is.

    ``media_composition``, when set, is recorded in place of that read, whatever
    ``records_media`` says, as a set ``consumed_composition`` is. A conversion
    passes the composition it read when it started, because a re-probe between
    that read and this write would otherwise record media that the table was not
    timed against and the table would read current.

    Paths are stored root-relative via ``Dataset.relative_to_root`` so the index
    survives a move or a sync between machines. Call this *after* writing the
    parquet: ``IndexRowBase`` existence-checks an absolute ``abs_path``, which is
    what a ``tracks`` root outside the dataset tree produces.

    Raises:
        RawRowRemoved: If the row consumes ``tracks_raw`` and no row of
            ``tracks_raw/index.csv`` names its source. No row is written.
    """
    TracksRowDraft(
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=out_path,
        producer=producer,
        std_format=std_format,
        n_rows=n_rows,
        carries_tracklets=carries_tracklets,
        camera=camera,
        table_digest=_digest_or_blank(out_path),
        output_digest=(
            output_digest_or_blank(out_path) if output_digest is None else output_digest
        ),
        producer_run_id=producer_run_id,
        source=source,
        source_md5=source_md5,
        consumed_source_roots=consumed_source_roots,
        records_media=records_media,
        media_composition=media_composition,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        first_frame=first_frame,
        consumed_composition=consumed_composition,
        appearance_path=appearance_path,
        converter_origin=converter_origin,
        table_schema=table_schema,
    ).write(ds)


def _digest_or_blank(path: Path) -> str:
    """The digest of the table at *path*, or blank when the file cannot be read.

    Blank is the unknown that :func:`count_keypoints` and :func:`frame_extent` leave
    for the same reason: the row is about a table written one line earlier, and a
    file that cannot be opened now is for ``readable_tracks_table`` to report.
    ``mosaic measure-tracks`` fills the cell once the table can be read.
    """
    try:
        return values_digest(path)
    except ParquetUnreadable:
        return ""


def write_tracks_rows(
    ds: Dataset, drafts: Sequence[TracksRowDraft]
) -> list[TracksRowDraft]:
    """Record several standardized-tracks tables in one write of the index.

    What :func:`write_tracks_row` does for one table, for a writer that publishes
    many: the rows are built, checked for key collisions and appended in one
    read-modify-write of the index under its lock, and the compositions they
    record are read once. Writing each row alone rereads and rewrites the whole
    index, which makes a run over thousands of entries quadratic.

    The result is the index that writing the drafts one after another gives. A
    draft that names an entry (and variant) another draft of the batch names
    replaces it, so the last of them keeps its row, at its place in the order. A
    collision between any two entries of the batch, or with the index, refuses
    the whole batch and writes none of it.

    A draft that consumes the ``tracks_raw`` root and records a source, as a
    conversion does, is written only if a row of ``tracks_raw/index.csv`` names
    that source. The write reads that index as committed, inside the build of
    the write and on every run of it, so a delete of the import that landed
    first is seen. A draft whose source no raw row names is left out, and so is
    every earlier draft of its entry. A table the caller moved into place for
    such a draft stays where it is, and the caller removes it.

    Returns:
        The last draft of each entry the write left out, in the order of
        *drafts*. Empty when every row was written.

    Raises:
        EntryKeyCollisionError: If a new entry shares its key with an entry of
            the index, of the media index or of the batch, or takes a continuous
            group's name.
    """
    from mosaic.core.pipeline.sequence_index import media_compositions_for

    if not drafts:
        return []
    entries = validated_entries((draft.group, draft.sequence) for draft in drafts)
    unrecorded = [
        position
        for position, draft in enumerate(drafts)
        if draft.consumed_composition is None
    ]
    looked_up = dict(
        zip(
            unrecorded,
            consumed_compositions_for(
                ds,
                [
                    (entries[position], drafts[position].consumed_source_roots)
                    for position in unrecorded
                ],
            ),
            strict=True,
        )
    )
    media = media_compositions_for(
        ds,
        [
            entry
            for entry, draft in zip(entries, drafts, strict=True)
            if draft.records_media and draft.media_composition is None
        ],
    )
    rows = [
        _tracks_row(
            ds,
            draft,
            entry,
            consumed_composition=(
                looked_up[position]
                if draft.consumed_composition is None
                else draft.consumed_composition
            ),
            media_composition=_recorded_media(draft, entry, media),
        )
        for position, (entry, draft) in enumerate(zip(entries, drafts, strict=True))
    ]
    draft_of = {
        (row.run_id, row.group, row.sequence): draft
        for row, draft in zip(rows, drafts, strict=True)
    }
    left_out = append_refusing_key_collision(
        ds,
        tracks_index(tracks_index_path(ds)),
        keep_last_of_each_key(rows),
        set(entries),
        keep=_keeping_rows_with_raw_rows(ds, draft_of),
    )
    return [draft_of[(row.run_id, row.group, row.sequence)] for row in left_out]


_RAW_TRACKS_ROOT: Final = "tracks_raw"


def _keeping_rows_with_raw_rows(
    ds: Dataset, draft_of: Mapping[tuple[str, str, str], TracksRowDraft]
) -> Callable[
    [Sequence[TracksIndexRow]], tuple[list[TracksIndexRow], list[TracksIndexRow]]
]:
    """The ``keep`` of the tracks index write, which leaves out rows.

    A row is left out when its draft consumes the raw tracks root, it records a
    source, and no row of ``tracks_raw/index.csv`` names the file that source
    resolves to. A row that records no source names no raw file and is kept.
    The raw index is read, as committed, once for each call, and not at all
    when no row of the call is checked. Stored cells are compared first, which
    touches no file. Only a checked row whose cell no raw row holds sends the
    call to compare the paths with their links followed, and the raw rows are
    then resolved once.

    Args:
        ds: The dataset that holds both indexes.
        draft_of: The draft that each row was built from, by the row's
            ``(run_id, group, sequence)``.
    """

    def names_a_raw_file(row: TracksIndexRow) -> bool:
        draft = draft_of[(row.run_id, row.group, row.sequence)]
        return _RAW_TRACKS_ROOT in draft.consumed_source_roots and bool(
            row.source_abs_path
        )

    def keep(
        rows: Sequence[TracksIndexRow],
    ) -> tuple[list[TracksIndexRow], list[TracksIndexRow]]:
        if not any(names_a_raw_file(row) for row in rows):
            return list(rows), []
        stored = {
            cell
            for record in index_records(
                read_committed_index(ds.get_root(_RAW_TRACKS_ROOT) / "index.csv")
            )
            if (cell := record["abs_path"].strip())
        }
        resolved: set[Path] | None = None

        def is_named(row: TracksIndexRow) -> bool:
            nonlocal resolved
            if row.source_abs_path in stored:
                return True
            if resolved is None:
                resolved = {ds.resolved_stored_path(cell) for cell in stored}
            return ds.resolved_stored_path(row.source_abs_path) in resolved

        kept: list[TracksIndexRow] = []
        left_out: list[TracksIndexRow] = []
        for row in rows:
            gone = names_a_raw_file(row) and not is_named(row)
            (left_out if gone else kept).append(row)
        return kept, left_out

    return keep


def _recorded_media(
    draft: TracksRowDraft, entry: Entry, read: Mapping[Entry, str]
) -> str:
    """What the row of *draft* records as its entry's media composition.

    The composition the draft carries when it carries one, else the one *read*
    at the write for a draft that records media, else blank.
    """
    if draft.media_composition is not None:
        return draft.media_composition
    return read.get(entry, "") if draft.records_media else ""


_CONVERSION_CELLS: Final = (
    "source_abs_path",
    "source_md5",
    "consumed_source_roots",
    "consumed_composition",
    "consumed_media_composition",
)
"""The cells of a row that only a conversion or a tracker fills."""


def index_tracks_variant(
    ds: Dataset, run_id: str, *, std_format: str, carries_tracklets: bool | None
) -> int:
    """Record the tables already under ``tracks/<run_id>/`` in the tracks index.

    The call reads the dataset's tables and records them without converting: no
    table is written, moved or renamed. It writes one row per
    ``<entry key>.parquet`` of the variant directory through
    :func:`write_tracks_rows`, in one write. A name that starts with ``.`` (a
    table being staged) and every file that is not a ``.parquet`` are skipped.

    A row records ``producer`` as the kind of *run_id* and ``n_rows`` as the
    footer's row count. The counts that every row measures are measured. The
    source, its md5, the consumed source roots, the consumed composition and the
    first frame stay blank, and the row records no media, as for a conversion
    whose source file the dataset does not contain. The camera is the one the
    variant's record names (:func:`recorded_camera`), blank when it names none. A
    rerun writes the same rows apart from ``started_at`` and replaces the earlier
    ones by key.

    Args:
        ds: The dataset that holds the variant.
        run_id: The variant's run id, the name of its directory under ``tracks/``.
        std_format: The registered track schema that every table is checked
            against and that its row records.
        carries_tracklets: Whether the tables' ``id`` follows one animal over
            time, or ``None`` when that is not known.

    Returns:
        The number of rows written.

    Raises:
        ValueError: Before any row is written, if *run_id* is not an op run id,
            the variant directory has no readable ``params.json``, the
            sidecar's op is not the kind of *run_id*, a table's ``group`` and
            ``sequence`` columns do not hold the one entry that its file name
            gives, a table fails the strict schema check for *std_format*, or
            the index holds a row of *run_id* that records a source, its md5,
            consumed source roots, or a consumed composition or media
            composition. Such a row comes from a conversion or a tracker, and
            replacing it would drop the inputs it records.
    """
    parsed = parse_variant_run_id(run_id)
    root = tracks_variant_root(ds.get_root("tracks"), run_id)
    sidecar = check_variant_sidecar(
        root, parsed, read_tracks_variant(ds.get_root("tracks"), run_id)
    )
    camera = recorded_camera(sidecar)
    held = read_tracks_index(ds)
    refuse_rows_with_inputs(
        held[held["run_id"] == run_id], run_id, _CONVERSION_CELLS, "tracks index"
    )
    drafts: list[TracksRowDraft] = []
    for table in sorted(root.glob("*.parquet")):
        if table.name.startswith(".") or not table.is_file():
            continue
        frame = pd.read_parquet(table)
        group, sequence = _single_entry(frame, table)
        _ = ensure_track_schema(frame, std_format, strict=True, source=str(table))
        drafts.append(
            TracksRowDraft(
                run_id=run_id,
                group=group,
                sequence=sequence,
                out_path=table,
                producer=parsed.kind,
                std_format=std_format,
                n_rows=read_footer(table).n_rows,
                carries_tracklets=carries_tracklets,
                camera=camera,
                table_digest=values_digest(table),
                output_digest=output_digest(table),
            )
        )
    _ = write_tracks_rows(ds, drafts)
    return len(drafts)


def _single_entry(frame: pd.DataFrame, table: Path) -> tuple[str, str]:
    """The one ``(group, sequence)`` of *frame*, checked against *table*'s stem.

    Raises:
        ValueError: If a column is absent or holds more than one value, or the
            values are not the entry whose key is the file's stem.
    """
    values: list[str] = []
    for column in ("group", "sequence"):
        if column not in frame.columns:
            raise ValueError(f"{table} has no {column!r} column.")
        held = {text_cell(value) for value in frame[column].unique()}
        if len(held) != 1:
            raise ValueError(
                f"{table} holds {len(held)} values in its {column!r} column, "
                "and a table holds one entry."
            )
        values.append(held.pop())
    group, sequence = values
    refuse_unnamed_entry(table, group, sequence)
    return group, sequence


def refuse_colliding_drafts(ds: Dataset, drafts: Sequence[TracksRowDraft]) -> None:
    """Refuse *drafts* that :func:`write_tracks_rows` would refuse for a key collision.

    Reads the index without its lock, as the first check of a write does, so a
    caller can refuse a batch before it moves the tables the batch describes. The
    write checks again under the lock.

    Raises:
        EntryKeyCollisionError: As :func:`write_tracks_rows` does.
    """
    reason = key_collision_at_write(
        ds,
        validated_entries((draft.group, draft.sequence) for draft in drafts),
        tracks_index_path(ds),
    )
    if reason is not None:
        raise EntryKeyCollisionError(reason)


def _tracks_row(
    ds: Dataset,
    draft: TracksRowDraft,
    entry: Entry,
    *,
    consumed_composition: str,
    media_composition: str,
) -> TracksIndexRow:
    """The index row of one draft.

    It is measured from the table at the draft's ``out_path``, or takes what the
    draft measured where no table is kept.
    """
    out_path = draft.out_path
    # An unknown extent is recorded as a blank pair, never as (0, 0): frame 0 is
    # a real and common value, so a substituted zero would read as the start of a
    # recording rather than as the absence of an answer.
    measured = draft.measured
    if measured is None:
        measures = frame_measures(out_path)
        n_keypoints = count_keypoints(out_path)
    else:
        measures, n_keypoints = measured.frames, measured.n_keypoints
    record = schema_record(draft.std_format)
    if draft.table_schema is not None and get_track_schema(draft.std_format) is None:
        record = draft.table_schema
    return TracksIndexRow(
        abs_path=Path(ds.relative_to_root(out_path)),
        run_id=draft.run_id,
        group=entry[0],
        sequence=entry[1],
        producer=draft.producer,
        std_format=draft.std_format,
        std_format_base=record.base,
        std_format_space=record.space,
        producer_run_id=draft.producer_run_id,
        source_abs_path=ds.relative_to_root(draft.source) if draft.source else "",
        source_md5=draft.source_md5,
        consumed_source_roots=encode_source_roots(draft.consumed_source_roots),
        n_rows=int(draft.n_rows),
        n_keypoints=n_keypoints,
        consumed_composition=consumed_composition,
        consumed_media_composition=media_composition,
        frame_min="" if measures is None else str(measures.extent[0]),
        frame_max="" if measures is None else str(measures.extent[1]),
        media_frames=(
            "" if draft.media_frames is None else str(int(draft.media_frames))
        ),
        frames_read="" if draft.frames_read is None else str(int(draft.frames_read)),
        known_tail_loss=(
            "" if draft.known_tail_loss is None else str(int(draft.known_tail_loss))
        ),
        first_frame="" if draft.first_frame is None else str(int(draft.first_frame)),
        camera=draft.camera,
        appearance_abs_path=(
            ""
            if draft.appearance_path is None
            else ds.relative_to_root(draft.appearance_path)
        ),
        carries_tracklets=(
            ""
            if draft.carries_tracklets is None
            else (_TRACKLETS_TRUE if draft.carries_tracklets else _TRACKLETS_FALSE)
        ),
        pair_frames="" if measures is None else _pair_frames_cell(measures),
        ids_per_frame="" if measures is None else _ids_per_frame_cell(measures),
        converter_distribution=""
        if draft.converter_origin is None
        else draft.converter_origin.distribution_cell(),
        table_digest=draft.table_digest,
        output_digest=draft.output_digest if measured is None else "",
        storage="" if measured is None else storage_cell("source"),
        table_columns="" if measured is None else table_columns_cell(measured.columns),
        source_companions=""
        if measured is None
        else source_companions_cell(measured.companions),
        converter_params=""
        if measured is None
        else converter_params_cell(measured.converter_params),
    )


# Reconciled through the shared registry, beside the tracker indexes, so one
# pass covers every root that has an ``IndexCSV`` behind it.
register_reconcilable_index("tracks", tracks_index)


def media_composition_for(ds: Dataset, group: str, sequence: str) -> str:
    """What one entry's media was, as one cell. Empty when not establishable.

    Composes the ``media_raw`` index, the originals, so it answers for the entry
    whatever file the routing verdict sent a producer to -- which is the point: a
    producer reading a transcode derivative reads under a *derived* root, and every
    root-filtered composition records nothing for it.
    """
    from mosaic.core.pipeline.sequence_index import media_compositions_for

    return media_compositions_for(ds, [(group, sequence)]).get((group, sequence), "")


def drifted_media_entries(ds: Dataset, run_id: str) -> tuple[tuple[str, str], ...]:
    """Entries of one tracks variant whose media has moved since it was written.

    **Compared, not hashed.** A bridged variant's identity is its params plus its
    model, with no term for the pixels it read, so a re-transcode leaves the
    identifier exactly where it was -- and a reuse gate keyed on identity alone
    serves the old tables over a different encode and reports the work done.

    A blank cell on either side is not drift, except for the rows :func:`media_drift`
    names.
    """
    return media_drift(ds, _variant_rows(ds, run_id))


def media_drift(ds: Dataset, rows: pd.DataFrame) -> tuple[tuple[str, str], ...]:
    """Entries of *rows*, one variant's tracks rows, whose media moved since written.

    What :func:`drifted_media_entries` reports, for a caller that already holds
    the rows. An entry has drifted when its media composition differs from the
    recorded one, when the table was numbered from a first frame
    (:func:`read_first_frame`) that the sequence no longer starts at, or when no
    media was recorded for a table that a measured rate timed. The first frame is
    compared for a sequence of a divided recording, and for a table numbered past
    frame 0, whose group may no longer be divided. A first frame that cannot be
    established now is not drift.

    A row of a variant that a timed converter made at the version this toolkit
    registers, whose params set no ``fps``, drifts when its media cell is blank
    and the entry's media composition is known: its table was timed at a rate that
    no row recorded. Every other blank cell is not drift, and neither is one
    beside a composition that cannot be established, as for a dataset whose media
    root is ``media``.

    A row read through a link (a ``link_id`` cell) is compared with the current
    composition of the linked dataset, read in place, and with that of *ds*; a
    difference from either is drift. Writes nothing.
    """
    from mosaic.core.pipeline.sequence_index import media_compositions_for

    if rows.empty or "consumed_media_composition" not in rows.columns:
        return ()
    records = index_records(rows)
    entry_of = [
        (str(record.get("group", "")), str(record.get("sequence", "")))
        for record in records
    ]
    own = media_compositions_for(ds, entry_of)
    links = {
        linked.link_id: linked.dataset
        for linked in ds.lookup_order("tracks")
        if linked.link_id
    }
    linked_entries: dict[str, list[tuple[str, str]]] = {}
    for record, entry in zip(records, entry_of, strict=True):
        link = record.get("link_id", "")
        if link in links:
            linked_entries.setdefault(link, []).append(entry)
    linked = {
        link: media_compositions_for(links[link], entries)
        for link, entries in linked_entries.items()
    }
    timed: dict[tuple[str, str], bool] = {}
    drifted: set[tuple[str, str]] = set()
    for record, entry in zip(records, entry_of, strict=True):
        link = record.get("link_id", "")
        known = [own.get(entry, ""), linked.get(link, {}).get(entry, "")]
        recorded = record.get("consumed_media_composition", "")
        if recorded:
            if any(compositions_disagree(recorded, now) for now in known):
                drifted.add(entry)
            continue
        if not any(known):
            continue
        variant = (link, record.get("run_id", ""))
        if variant not in timed:
            holder = links.get(link, ds)
            timed[variant] = _times_at_measured_rate(
                read_tracks_variant(holder.get_root("tracks"), variant[1])
            )
        if timed[variant]:
            drifted.add(entry)
    numbered: dict[tuple[str, str], int] = {}
    for _, row in rows.iterrows():
        entry = (str(row.get("group", "")), str(row.get("sequence", "")))
        first_frame = read_first_frame(row)
        if first_frame is None:
            continue
        if first_frame or ds.recording_kind(entry[0]) == "divided":
            numbered[entry] = first_frame
    first_frames = ds.sequence_first_frames(numbered)
    drifted.update(
        entry
        for entry, first_frame in numbered.items()
        if first_frames.get(entry) and first_frame not in first_frames[entry]
    )
    return tuple(sorted(drifted))


def _times_at_measured_rate(sidecar: VariantSidecar | None) -> bool:
    """Whether a variant's tables were timed at their entry's measured media rate.

    That is a variant of a converter whose params are timed
    (:class:`~mosaic.core.track_converter.TimedTrackConvertParams`), at the
    version this toolkit registers for the converter, whose params set no ``fps``.
    ``False`` without a readable record of the variant.
    """
    if sidecar is None:
        return False
    src_format = converted_format(sidecar.op)
    if src_format is None:
        return False
    ensure_track_converters_registered()
    converter = TRACK_CONVERTERS.get(src_format)
    return (
        converter is not None
        and issubclass(converter.Params, TimedTrackConvertParams)
        and sidecar.version == converter.version
        and recorded_op_params(sidecar).get("fps") is None
    )


def tracks_compositions(
    ds: Dataset, variants: Sequence[str]
) -> dict[tuple[str, str], str]:
    """Per entry, what the tracks tables of *variants* were built from.

    The tracks row records the source composition its table was converted from and
    a digest of the table's own values (:attr:`TracksIndexRow.table_digest`), and
    this folds both in. The source composition catches a source that moved. The
    digest catches a table written again from unchanged sources with other values,
    which no composition shows: a republish, an overwrite, an inference run, a
    conversion with ``overwrite``. It reads the table's values and not its bytes,
    so a table written again under another parquet writer or version is not a
    change, and a nondeterministic tracker whose re-run writes other values is.
    The two rules for a table that a chained op wrote beside this one: its row
    records the digest of its own values here, and its ``consumed_composition``
    folds in a digest of the bytes of the table it was built from, which decides
    whether the op writes the table again.

    A table numbered from a first frame past 0 (:attr:`TracksIndexRow.first_frame`)
    adds it to its cell: a tracker publishes a later sequence of a continuous
    group again when a member before it changes length, and the media that the
    table was made from is unchanged. A conversion row that records its media
    adds that after it, because a reconversion re-times a table in place
    (:func:`_numbered_composition`). Every other table keeps the bare
    composition.

    Joined across variants when a feature reads several, sorted so one set of inputs
    has one spelling. The join does not say which variant gave which part, so a run
    over views of variants calls this once per camera and joins in camera order.
    """
    if not variants:
        return {}
    index = tracks_rows(ds)
    if index.empty:
        return {}
    wanted = set(variants)
    per_entry: dict[tuple[str, str], set[str]] = {}
    rows = prefer_known_rows(ds, index[index["run_id"].isin(wanted)])
    for _, row in rows.iterrows():
        entry = (str(row.get("group", "")), str(row.get("sequence", "")))
        digest = _numbered_composition(row)
        if digest:
            per_entry.setdefault(entry, set()).add(digest)
    return {entry: "|".join(sorted(d)) for entry, d in per_entry.items()}


type Regridding = Literal["resampled", "unknown_origin"]
"""Why a table cannot be taken to number the frames of its entry's media.

``resampled``: ``resample-tracks`` wrote it, or wrote a table that it was made
from. ``unknown_origin``: nothing says what it was made from.
"""

_RESAMPLE_OP: Final = "resample-tracks"
"""The op whose tables number the frames of another rate than their source's."""


class TracksCameras:
    """The camera that each tracks row of one dataset was read at, for one pass.

    A row names its camera in its ``camera`` cell. A release without the column
    leaves it out when it writes the index, so a blank cell reads the camera that
    the record of the row's variant names (:func:`recorded_camera`). The record of
    a variant that was made from another names none, so a blank row of one reads
    the camera of the row that it was made from. A row for which none of these
    names a camera is of unknown camera.

    The same walk from a row to the row it was made from (:meth:`sources`) answers
    what else a table's chain says of it: :meth:`regridded`, :meth:`first_frames`,
    :meth:`older_media` and :meth:`short_read`. Those take the tracks variants
    behind one input and the entry, and read the variants in sorted order.

    An instance reads each record at most once and writes nothing.
    """

    def __init__(
        self, ds: Dataset, sidecars: dict[Path, VariantSidecar | None] | None = None
    ) -> None:
        """Read the cameras of the tracks rows of *ds*.

        Args:
            ds: The dataset whose rows are asked about, its own and linked.
            sidecars: The records already read, keyed by variant directory, which
                the instances of one pass share.
        """
        self._ds = ds
        self._sidecars: dict[Path, VariantSidecar | None] = (
            {} if sidecars is None else sidecars
        )
        self._recorded: dict[str, str] = {}
        self._rows: dict[tuple[str, str, str], dict[str, str]] | None = None
        self._indexed: set[str] = set()
        self._runs: dict[tuple[str, str, str, str], dict[str, str]] | None = None

    def sidecar(self, tracks_root: Path, variant: str) -> VariantSidecar | None:
        """The record of *variant* under *tracks_root*, ``None`` if unreadable."""
        directory = tracks_variant_root(tracks_root, variant)
        if directory not in self._sidecars:
            self._sidecars[directory] = read_tracks_variant(tracks_root, variant)
        return self._sidecars[directory]

    def _record(self, variant: str) -> VariantSidecar | None:
        """The first readable record of *variant* in the tracks lookup."""
        for linked in self._ds.lookup_order("tracks"):
            sidecar = self.sidecar(linked.dataset.get_root("tracks"), variant)
            if sidecar is not None:
                return sidecar
        return None

    def recorded(self, variant: str) -> str:
        """The camera that the record of *variant* names, or ``""``.

        Read from the first dataset of the tracks lookup that holds a readable
        record of the variant.
        """
        if not variant:
            return ""
        if variant not in self._recorded:
            sidecar = self._record(variant)
            self._recorded[variant] = (
                "" if sidecar is None else recorded_camera(sidecar)
            )
        return self._recorded[variant]

    def recipe(self, variant: str) -> TracksRecipe | None:
        """What *variant* was made with, apart from the camera, by its record.

        ``None`` for a variant with no readable record, or whose id names no version.
        """
        sidecar = self._record(variant) if variant else None
        return None if sidecar is None else recipe_without_camera(variant, sidecar)

    def of(self, row: CellRow) -> str:
        """The camera of the tracks *row*, or ``""`` when it is unknown."""
        return self._trace(row)[0]

    def unknown(self, row: CellRow) -> bool:
        """Whether *row* holds tracks of a camera that nothing names.

        True when :meth:`of` finds no camera and the table that the row's was made
        from, however many steps back, was read from media: by a tracker or an
        ``infer-*`` op. A table whose source is no longer indexed is followed
        through the ``source_tracks_run_id`` that the source's record names. It
        counts as well unless that ends at a conversion, because it may have
        been read from media and nothing says from which camera.
        """
        return self._trace(row)[1]

    def _trace(self, row: CellRow) -> tuple[str, bool]:
        """What :meth:`of` and :meth:`unknown` answer, from one walk to the source."""
        seen: set[str] = set()
        while True:
            variant = text_cell(row.get("run_id"))
            if camera := text_cell(row.get(_CAMERA)) or self.recorded(variant):
                return camera, False
            seen.add(variant)
            entry = (text_cell(row.get("group")), text_cell(row.get("sequence")))
            gone = ""
            for source, made_from in self.sources(row):
                if source in seen:
                    break
                if made_from is None:
                    gone = source
                    break
                row = made_from
                if camera := text_cell(row.get(_CAMERA)) or self.recorded(source):
                    return camera, False
                seen.add(source)
            if not gone:
                return "", reads_media(text_cell(row.get("producer")))
            # Past a source whose row is gone, the records name what came before.
            while (made_from := self._row(gone, entry)) is None:
                seen.add(gone)
                if camera := self.recorded(gone):
                    return camera, False
                if converted_format(gone) is not None:
                    return "", False
                sidecar = self._record(gone)
                before = (
                    None
                    if sidecar is None
                    else sidecar.params.get("source_tracks_run_id")
                )
                if not isinstance(before, str) or not before or before in seen:
                    return "", True
                gone = before
            row = made_from

    def sources(self, row: CellRow) -> Iterator[tuple[str, dict[str, str] | None]]:
        """Yield the variant and row of each table behind the tracks *row*.

        The table that *row*'s was made from comes first (:func:`source_variant`),
        then the one that it was made from, to the table that records none. A
        source whose row is gone is yielded without a row and ends the walk.

        A source without a variant id, directly under the tracks root, is yielded
        under the name of that directory and without its row, so
        :meth:`older_media` and :meth:`short_read` do not judge a table made from
        one.
        """
        entry = (text_cell(row.get("group")), text_cell(row.get("sequence")))
        seen = {text_cell(row.get("run_id"))}
        while (source := source_variant(row)) and source not in seen:
            seen.add(source)
            made_from = self._row(source, entry)
            yield source, made_from
            if made_from is None:
                return
            row = made_from

    def regridded(
        self, variants: Iterable[str], entry: Entry
    ) -> tuple[str, Regridding] | None:
        """The first table behind *entry* that may not number its media's frames.

        Each of *variants* is followed to what it was made from. Where one of
        them holds a row of *entry*, a variant that has rows of other entries
        only is left out, as a run reads one variant for one entry and another
        for another. A row without a producer, a variant without a row and a
        source whose row is gone are judged by the kind that the variant's id
        names.

        The index does not say which entries a run read a variant for. A
        resampled variant is therefore missed when only the row of *entry* was
        removed and another of *variants* holds one. A variant that only other
        entries read, and whose rows were all removed, is judged for *entry* too.

        Returns:
            The variant of the table and why, or ``None`` when every chain ends
            at a table that numbers the frames of its media.
        """
        found = [(name, self._row(name, entry)) for name in sorted(set(variants))]
        held = any(row is not None for _, row in found)
        for variant, row in found:
            if row is None and held and variant in self._indexed:
                continue
            behind = () if row is None else self.sources(row)
            for name, made in itertools.chain([(variant, row)], behind):
                producer = "" if made is None else text_cell(made.get("producer"))
                if not producer:
                    parsed = parse_op_run_id(name)
                    producer = "" if parsed is None else parsed.kind
                if producer == _RESAMPLE_OP:
                    return name, "resampled"
                if converted_format(producer) is not None:
                    break
                roots = (
                    "" if made is None else text_cell(made.get("consumed_source_roots"))
                )
                if made is not None and _made_from_tracks(roots):
                    if not source_variant(made):
                        return name, "unknown_origin"
                    continue
                # A chained row without roots, as index_tracks_variant writes
                # it, does not say which table it was made from.
                if not roots and producer in CHAINED_OPS:
                    return name, "unknown_origin"
                break
            else:
                # Only a cycle of sources runs out, so no table is its origin.
                return variant, "unknown_origin"
        return None

    def first_frames(self, variants: Iterable[str], entry: Entry) -> frozenset[int]:
        """The first frames that the rows of *variants* record for *entry*.

        Each is what :func:`read_first_frame` gives. A variant without a row of
        *entry*, and a row whose first frame is unknown, add nothing.
        """
        rows = (self._row(variant, entry) for variant in set(variants))
        numbered = (read_first_frame(row) for row in rows if row is not None)
        return frozenset(frame for frame in numbered if frame is not None)

    def older_media(
        self,
        variants: Iterable[str],
        entry: Entry,
        *,
        frames: int,
        composition: str,
    ) -> tuple[str, int] | None:
        """A table of *entry* that was made from a file of another length.

        Judged where the row that the tool wrote records *composition* as its
        media composition, so that the entry's recordings are the ones the tool
        read. A blank *composition*, a blank cell and a source whose row is gone
        are unknown.

        Args:
            variants: The tracks variants behind the input.
            entry: The entry.
            frames: The number of frames that the entry's media holds now.
            composition: The entry's present media composition.

        Returns:
            The variant of the first row on the way to the tool's that records
            another number of media frames than *frames*, and that number, or
            ``None``.
        """
        if not composition:
            return None
        for variant in sorted(set(variants)):
            way = self._way_to_tool(variant, entry)
            if way is None:
                continue
            _, tool = way[-1]
            if text_cell(tool.get("consumed_media_composition")) != composition:
                continue
            for name, row in way:
                held = read_media_frames(row)
                if held is not None and held != frames:
                    return name, held
        return None

    def short_read(
        self, variants: Iterable[str], entry: Entry
    ) -> FrameAxisMismatch | None:
        """A table of *entry* whose tool read fewer frames than its media holds.

        Judged on the row that the tool wrote, and a loss at the end of the file
        that the tool is allowed (:func:`frame_axis_verdict`) is none. A copied
        row is not judged: where its tail loss is blank, the verdict would allow
        what the copying op loses.

        Returns:
            The first such row with both counts, or ``None``.
        """
        for variant in sorted(set(variants)):
            way = self._way_to_tool(variant, entry)
            if way is None:
                continue
            name, tool = way[-1]
            read, media = read_frames_read(tool), read_media_frames(tool)
            if read is None or media is None or read >= media:
                continue
            verdict = frame_axis_verdict(
                text_cell(tool.get("producer")),
                read=read,
                media=media,
                known_tail_loss=read_known_tail_loss(tool),
            )
            if verdict == "mismatch":
                return FrameAxisMismatch(name, *entry, read=read, media=media)
        return None

    def _way_to_tool(
        self, variant: str, entry: Entry
    ) -> list[tuple[str, dict[str, str]]] | None:
        """The rows from *variant*'s to the one that the tool wrote, for *entry*.

        ``None`` when one of them is not indexed or names no source.
        """
        row = self._row(variant, entry)
        if row is None:
            return None
        way = [(variant, row)]
        for source, made_from in self.sources(row):
            if made_from is None:
                return None
            way.append((source, made_from))
        _, last = way[-1]
        if _made_from_tracks(text_cell(last.get("consumed_source_roots"))):
            return None
        return way

    def of_producer_run(self, producer: str, run_id: str, entry: Entry) -> str:
        """The camera of the row that the run *run_id* of *producer* wrote.

        ``""`` when no row of *entry* names that run, or its camera is unknown.
        """
        if self._runs is None:
            self._runs = {
                (
                    row["producer"],
                    row["producer_run_id"],
                    row["group"],
                    row["sequence"],
                ): row
                for row in index_records(tracks_rows(self._ds))
            }
        row = self._runs.get((producer, run_id, *entry))
        return "" if row is None else self.of(row)

    def _row(self, variant: str, entry: Entry) -> dict[str, str] | None:
        """The tracks row of *variant* and *entry*, from the index read once."""
        if self._rows is None:
            self._rows = {
                (row["run_id"], row["group"], row["sequence"]): row
                for row in index_records(tracks_rows(self._ds))
            }
            self._indexed = {run_id for run_id, _, _ in self._rows}
        return self._rows.get((variant, *entry))


def _made_from_tracks(consumed_source_roots: str) -> bool:
    """Whether a row that records *consumed_source_roots* was made from a table."""
    return "tracks" in consumed_source_roots.split(",")


def source_variant(row: CellRow) -> str:
    """The variant of the tracks table that *row*'s table was made from, or ``""``.

    A row made from another records that table under ``tracks/<variant>/``.
    """
    if not _made_from_tracks(text_cell(row.get("consumed_source_roots"))):
        return ""
    source = text_cell(row.get("source_abs_path"))
    return Path(source).parent.name if source else ""


def tracks_camera_names(
    ds: Dataset, variants: Iterable[str], cameras: TracksCameras | None = None
) -> dict[Entry, set[str]]:
    """Per entry that has a row in *variants*, the cameras that those rows name.

    Each row's camera is read by :class:`TracksCameras`, so an entry whose rows
    are all of unknown camera maps to an empty set. *cameras* is the reader of the
    caller's pass.
    """
    wanted = {variant for variant in variants if variant}
    if not wanted:
        return {}
    index = tracks_rows(ds)
    if index.empty:
        return {}
    reader = TracksCameras(ds) if cameras is None else cameras
    named: dict[Entry, set[str]] = {}
    for row in index_records(index[index["run_id"].isin(wanted)]):
        held = named.setdefault((row["group"], row["sequence"]), set())
        if camera := reader.of(row):
            held.add(camera)
    return named


def _numbered_composition(row: CellRow) -> str:
    """Return one row's source composition, with what its table was timed and placed by.

    A table placed past frame 0 adds ``;first_frame=N``. A conversion row with a
    media composition then adds ``;media=<composition>``: a reconversion over
    unchanged raw files re-times the table in place and leaves the row's source
    composition as it was, where a tracker's re-run writes new tool output that
    its consumed root covers. A tracker row and a conversion row with a blank
    media cell keep the spelling without the term.

    A row that records a table digest adds ``;table=<digest>`` last, the values of
    the table itself: a table written again under the same row from unchanged
    sources, by a republish, an overwrite, an inference run or a conversion, moves
    the cell whenever its values moved, and a table written again with the same
    values does not. A row with a digest and no composition is the digest alone,
    which is a cell a feature can compare, where the bare composition was blank and
    its consumers undetectable. A row that records no digest, from before the
    column, keeps the spelling without the term. A chained table's composition
    already ends in a ``table=`` term of the bytes of its source table
    (:func:`~mosaic.tracking.ops.chained_tracks.table_composition`), recorded in
    ``consumed_composition``; this term is of the table the row describes.
    """
    composition = text_cell(row.get("consumed_composition"))
    first_frame = count_cell(row.get(_FIRST_FRAME))
    if first_frame:
        composition = f"{composition};{_FIRST_FRAME}={first_frame}"
    media = text_cell(row.get("consumed_media_composition"))
    if media and converted_format(text_cell(row.get("producer"))) is not None:
        composition = f"{composition};{_MEDIA_TERM}={media}"
    digest = text_cell(row.get(_TABLE_DIGEST))
    if digest:
        term = f"{_TABLE_TERM}={digest}"
        composition = f"{composition};{term}" if composition else term
    return composition


def cell_first_frames(cell: str) -> frozenset[int]:
    """The first frames that the tracks cell *cell* records.

    These are the numbers of its ``first_frame`` terms
    (:func:`_numbered_composition`), of every variant and input that the cell
    joins. A table numbered from frame 0 adds no term.
    """
    return frozenset(
        int(number) for number in re.findall(rf";{_FIRST_FRAME}=(\d+)", cell)
    )


def names_table_values(cell: str) -> bool:
    """Whether the tracks cell *cell* ends in the digest of a table.

    Two rows of such a cell hold the same values. A cell without one says only what
    the table was made from.
    """
    return cell.rpartition(";")[2].startswith(f"{_TABLE_TERM}=")
