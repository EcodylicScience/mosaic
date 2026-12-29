"""The per-sequence index: ``<source root>/sequences.csv``.

The row that has been missing. Every index in a dataset is per *file*
(``media_raw``, ``tracks_raw``) or per *run* (``features``, ``models``,
``tracks``), and neither can hold a fact about a sequence. This one can, and it
sits beside its root's ``index.csv``, one per source root.

**What the file is for, and what decides.** A composition is a function of its
root's ``index.csv``: the members of a sequence, grouped and digested, give it.
A reader that decides takes it from that index, read through the verified view,
by :func:`composed_compositions`, because the file records no generation: a
post-commit hook or a coordinator writes it after its index, and a host can read
the index of one generation and the file of another. The answer then follows the
index the process verified, whatever the file holds. The file stays written,
beside the index it projects, for a person to read and for ``if_changed``, which
compares it with what the rows compose to skip a write.

**And why not on the per-file rows.** A composition is a property of the
sequence, so putting it on every member row means rewriting every row to record
one change, and leaves no way to tell a stale copy from a current one when they
disagree.

**Write order, and it must not be inverted.** A writer commits its
``index.csv`` first, releases, and only then writes ``sequences.csv``. Writing
``sequences.csv`` first would record a composition for an index state that
never committed -- a confident value nothing on disk supports. A crash between
the two leaves the projection absent or stale, which over-reports on the next
comparison and heals on the next write.

A queued conversion records the digests it fills and writes no projection. The
commit that applies them rebuilds ``tracks_raw/sequences.csv`` afterwards, from the
committed rows, through :func:`sequence_composition_frame`
(:func:`~mosaic.core.pipeline.tracks_raw_index.rebuild_tracks_raw_compositions`).
A reader that decides never waits for that rebuild.

Two files, two locks, and still never nested -- no longer for safety, since
``index_lock`` holds a sidecar the atomic rename never touches (see
:mod:`mosaic.core.pipeline.index_lock`), but because nesting two different
paths' locks is a lock-ordering hazard with no upside here, and ``index_lock``
is re-entrant per resolved path so it would not catch an accidental one.

**The display name is not stored here**, although it is a per-sequence fact
like the compositions. A composition is a property of ``(sequence, root)``; a
label is a property of the sequence alone. On one row per root, a sequence with
both media and tracks would carry two display names with no rule saying which
wins, and ``Dataset.set_display_name`` would have to pick a root it has no
basis to pick. The label lives in a dataset-level ``sequences.csv`` instead.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, get_args

import pandas as pd

from mosaic.core.entry import CameraEntry
from mosaic.core.pipeline._utils import now_iso
from mosaic.core.pipeline.composition import (
    LABELS_RAW_COMPOSITION_SCHEME,
    MEDIA_COMPOSITION_SCHEME,
    TRACKS_RAW_COMPOSITION_SCHEME,
    SequenceComposition,
)
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    overlaid_index,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import IndexCSV, SchemaRowBase, family_index
from mosaic.core.pipeline.row_families import register_row_family
from mosaic.core.pipeline.media_index import (
    media_members_from_rows,
    media_raw_compositions,
)
from mosaic.core.pipeline.rows_file import frame_cells, rows_frame
from mosaic.core.pipeline.verified_view import index_present

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "composed_compositions",
    "compositions_within",
    "media_compositions_for",
    "SEQUENCE_INDEX_COLUMNS",
    "SEQUENCE_INDEX_PATH_COLUMNS",
    "SequenceIndexRow",
    "SourceRoot",
    "adopt_sequence_columns",
    "empty_sequence_frame",
    "read_sequence_index",
    "recorded_compositions",
    "sequence_composition_frame",
    "sequence_index",
    "sequence_index_path",
    "write_sequence_compositions",
]

SourceRoot = Literal["media_raw", "tracks_raw", "labels_raw"]
"""A root holding what cannot be recomputed, and therefore has a composition.

A closed alias, unlike ``TracksIndexRow.producer`` which is deliberately a bare
``str`` because converters register at runtime. This set is closed because
nothing else in the dataset is a *source*, so the claim is one this module can
keep, and it makes "which composition function applies" exhaustively checkable
rather than a dict lookup that can miss.

``labels_raw`` holds the uploaded raw label files a kind is converted from. It
is not a partition of ``tracks_raw``: a format like ``calms21_npy`` is
registered as both a track converter and a label converter, so one raw file is
at once a track source and a label source. Membership is therefore by index,
not by directory, and the two roots hold overlapping files without either
owning the other.
"""

_SCHEME_BY_ROOT: Final[dict[str, str]] = {
    "media_raw": MEDIA_COMPOSITION_SCHEME,
    "tracks_raw": TRACKS_RAW_COMPOSITION_SCHEME,
    "labels_raw": LABELS_RAW_COMPOSITION_SCHEME,
}


@dataclass(frozen=True, slots=True)
class SequenceIndexRow(SchemaRowBase):
    """One row of ``<source root>/sequences.csv``: what a sequence was made of.

    No ``abs_path``, which is why :class:`SchemaRowBase` exists. A sequence is
    not a file, and borrowing its directory to satisfy a base class would let
    ``prune_missing`` delete the drift baseline whenever that directory moved.

    ``composition`` is the digest, or ``""`` for *not establishable* -- a member
    carrying no identity, which is the honest state for a ``tracks_raw`` sequence
    whose checksums are turned off, or a media sequence holding a store with no
    uuid. ``member_count`` is what distinguishes that from *nothing here*, and it
    is the only cell a human can read without recomputing.

    ``identity_scheme`` is the per-family constant at mint time, typed ``str``
    and never ``int`` for the reason ``identity_scheme.py`` spells out: an
    integer column round-trips through a ``pd.concat`` against an all-NaN column
    as ``1.0`` and reads back as the string ``"1.0"``, which is two on-disk
    spellings of one scheme and silently defeats the detector.

    ``computed_at`` is provenance and never hashed. It is what makes a crash
    between the index write and this one diagnosable: an index newer than its own
    projection is visible rather than inferred.
    """

    group: str = ""
    sequence: str = ""
    composition: str = ""
    member_count: int = 0
    identity_scheme: str = ""
    computed_at: str = ""


SEQUENCE_INDEX_COLUMNS: Final[list[str]] = [
    field.name for field in fields(SequenceIndexRow)
]
"""The schema, in CSV order. Derived from the row so the two cannot drift."""

SEQUENCE_INDEX_PATH_COLUMNS: Final[tuple[str, ...]] = ()
"""Path-bearing columns: none, deliberately.

Recorded as an empty tuple rather than omitted so a new path-bearing column
joins the portability rewrite lists in the same change, and has somewhere to be
added. Both of ``Dataset``'s rewrite passes hard-code ``<root>/index.csv`` and
would skip ``sequences.csv`` anyway; this says that is correct rather than
forgotten.
"""


def sequence_index_path(ds: Dataset, root: SourceRoot) -> Path:
    """Where *root*'s per-sequence index lives, beside its ``index.csv``."""
    return ds.get_root(root) / "sequences.csv"


def _root_or_none(ds: Dataset, root: SourceRoot) -> Path | None:
    """*root*'s per-sequence index path, or ``None`` when the root is unset.

    Asks ``get_root`` and catches, rather than testing ``has_root`` first, for
    the reason ``read_tracks_index`` gives: the duck-typed dataset stand-ins in
    the test suite implement ``get_root`` and nothing else, and a reader that
    needs more of the ``Dataset`` surface than it uses is a reader those
    stand-ins cannot serve.
    """
    try:
        return sequence_index_path(ds, root)
    except KeyError:
        return None


def sequence_index(path: Path) -> IndexCSV[SequenceIndexRow]:
    """Factory: an ``IndexCSV`` configured for the per-sequence schema.

    ``dedup_keys`` is ``(group, sequence)`` and stays that way: one row per
    sequence per root is the whole invariant, and unlike the tracks index there
    is no variant axis that could ever make a second row legal.
    """
    return family_index(path, SEQUENCE_FAMILY)


def empty_sequence_frame() -> pd.DataFrame:
    """The full-schema, zero-row frame an absent index reads as.

    The column set is load-bearing, exactly as it is for ``empty_tracks_frame``:
    callers filter on ``group``/``sequence`` immediately, and a column-less empty
    frame turns "this root has never been indexed" into ``KeyError: 'group'``.
    """
    return pd.DataFrame(
        {column: pd.Series(dtype="object") for column in SEQUENCE_INDEX_COLUMNS}
    )


def adopt_sequence_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Bring a frame read off disk up to the current schema, in memory.

    Wired in as ``IndexCSV``'s ``adopt`` hook so it runs inside the write lock
    and its result is written by the ``atomic_write`` that ends that block.
    Idempotent.

    Every column is built with an explicit ``object`` dtype. An empty list
    assigned to a column lands as ``float64``, and a later ``pd.concat`` against
    a real row then widens ``member_count`` so ``3`` reaches disk as ``3.0`` --
    the same trap that made ``identity_scheme`` a ``str`` rather than an ``int``.
    """
    out = pd.DataFrame(index=df.index)
    for column in SEQUENCE_INDEX_COLUMNS:
        if column in df.columns:
            cells = ["" if pd.isna(cell) else cell for cell in df[column]]
        else:
            cells = [""] * len(df)
        out[column] = pd.Series(cells, index=df.index, dtype="object")
    deduped = out.drop_duplicates(subset=["group", "sequence"], keep="last")
    return deduped.reset_index(drop=True)


SEQUENCE_FAMILY = register_row_family(
    SequenceIndexRow,
    dedup_keys=["group", "sequence"],
    adopt=adopt_sequence_columns,
    per_entry=False,
    per_camera=False,
)


def read_sequence_index(ds: Dataset, root: SourceRoot) -> pd.DataFrame:
    """Read *root*'s per-sequence index, projected onto the current schema.

    The single reader. An absent index -- or an unset root, which is the state
    every dataset that never recorded one is in -- reads as an *empty* one:
    absence and emptiness are two spellings of "this root has recorded no
    compositions", and answering them differently is what left the tracks index
    with four policies across six callers.

    Never writes, so reading a legacy dataset from a read-only mount works and
    merely looking at it does not rewrite it. The file has no generation record, so
    what it holds can be older or newer than the root's index: a reader that
    decides takes a root's compositions from :func:`composed_compositions`.
    This reader serves display and the ``if_changed`` comparison.
    """
    path = _root_or_none(ds, root)
    if path is None or not index_present(path):
        return empty_sequence_frame()
    return adopt_sequence_columns(read_index_frame(path))


def _composition_rows(
    root: SourceRoot, compositions: Mapping[tuple[str, str], SequenceComposition]
) -> list[SequenceIndexRow]:
    """The rows of *root*'s per-sequence index for *compositions*, in key order."""
    scheme = _SCHEME_BY_ROOT[root]
    stamped = now_iso()
    return [
        SequenceIndexRow(
            group=group,
            sequence=sequence,
            composition=value.digest,
            member_count=value.member_count,
            # Only a real digest was minted under a scheme. Stamping one on an
            # unestablishable row would claim it was produced by a contract that
            # never ran.
            identity_scheme=scheme if value.digest else "",
            computed_at=stamped,
        )
        for (group, sequence), value in sorted(compositions.items())
    ]


def sequence_composition_frame(
    root: SourceRoot, compositions: Mapping[tuple[str, str], SequenceComposition]
) -> pd.DataFrame:
    """The frame of *root*'s per-sequence index for exactly *compositions*.

    The rows are those :func:`write_sequence_compositions` writes: one for each
    ``(group, sequence)`` in key order, carrying the root's identity scheme only where
    a digest was minted. The post-commit hook of the raw tracks index writes this frame
    directly.
    """
    rows = _composition_rows(root, compositions)
    frame = rows_frame(rows) if rows else SEQUENCE_FAMILY.empty_frame()
    return frame[list(SEQUENCE_INDEX_COLUMNS)]


def sequence_compositions_current(
    ds: Dataset,
    root: SourceRoot,
    compositions: Mapping[tuple[str, str], SequenceComposition],
) -> bool:
    """Whether *root*'s per-sequence index already holds exactly *compositions*.

    Compares every column but ``computed_at``, which each write stamps anew. An
    absent index holds none. Writes nothing.
    """
    held = read_sequence_index(ds, root)
    wanted = sequence_composition_frame(root, compositions)
    columns = [name for name in SEQUENCE_INDEX_COLUMNS if name != "computed_at"]
    return bool(
        held[columns]
        .astype(str)
        .reset_index(drop=True)
        .equals(wanted[columns].astype(str).reset_index(drop=True))
    )


def write_sequence_compositions(
    ds: Dataset,
    root: SourceRoot,
    *,
    compositions: Mapping[tuple[str, str], SequenceComposition],
) -> Path | None:
    """Replace *root*'s per-sequence index with exactly *compositions*.

    A projection of what the root's ``index.csv`` now says, so it *replaces*
    rather than appends: a sequence that has gone away must leave, and an append
    with dedup keys can only ever add. Returns the written path, or ``None`` when
    the root is unset and there is nowhere to write.

    Call this **after** the index write and **outside** its lock -- see the
    module docstring for why that order is not interchangeable.
    """
    path = _root_or_none(ds, root)
    if path is None:
        return None
    sequence_index(path).replace(_composition_rows(root, compositions))
    return path


@dataclass(frozen=True, slots=True)
class SequenceLabelRow(SchemaRowBase):
    """One row of the dataset-level ``sequences.csv``: what a sequence is called.

    Separate from :class:`SequenceIndexRow`, because a composition is a
    property of ``(sequence, root)`` -- a sequence has one per root and they
    change independently. A label is a property of the sequence alone. Put it
    on the per-root row and a sequence with both media and tracks carries two
    display names that can disagree, with no rule saying which wins, and
    ``Dataset.set_display_name`` has to pick a root it has no basis to pick.

    ``group``/``sequence`` are the stable **token**: minted once, part of every
    filename and every index join key, and never rewritten. ``display_group``
    and ``display_name`` are the label: relabelled freely, read by humans, and
    touching nothing on disk. An empty label means "no label recorded", and
    every reader falls back to the token -- so a dataset that never names
    anything behaves exactly as it did before this file existed.

    ``derived_from`` records the tracker run that a promoted manual correction
    was corrected from.
    """

    group: str = ""
    sequence: str = ""
    display_group: str = ""
    display_name: str = ""
    derived_from: str = ""


SEQUENCE_LABEL_COLUMNS: Final[list[str]] = [
    field.name for field in fields(SequenceLabelRow)
]
"""The label schema, in CSV order. Derived from the row so the two cannot drift."""


def sequence_label_path(ds: Dataset) -> Path:
    """Where a dataset's sequence labels live: one file, at the dataset root.

    Not under a source root, because a label is not a property of a root. Beside
    the manifest, because it is a property of the dataset the manifest describes.
    """
    return ds.base_dir / "sequences.csv"


def sequence_labels(path: Path) -> IndexCSV[SequenceLabelRow]:
    """Factory: an ``IndexCSV`` configured for the label schema."""
    return family_index(path, SEQUENCE_LABEL_FAMILY)


def empty_label_frame() -> pd.DataFrame:
    """The full-schema, zero-row frame an absent label file reads as."""
    return pd.DataFrame(
        {column: pd.Series(dtype="object") for column in SEQUENCE_LABEL_COLUMNS}
    )


def adopt_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Bring a label frame read off disk up to the current schema, in memory."""
    out = pd.DataFrame(index=df.index)
    for column in SEQUENCE_LABEL_COLUMNS:
        if column in df.columns:
            cells = ["" if pd.isna(cell) else cell for cell in df[column]]
        else:
            cells = [""] * len(df)
        out[column] = pd.Series(cells, index=df.index, dtype="object")
    deduped = out.drop_duplicates(subset=["group", "sequence"], keep="last")
    return deduped.reset_index(drop=True)


SEQUENCE_LABEL_FAMILY = register_row_family(
    SequenceLabelRow,
    dedup_keys=["group", "sequence"],
    adopt=adopt_label_columns,
    per_entry=False,
    per_camera=False,
)


def read_sequence_labels(ds: Dataset) -> pd.DataFrame:
    """Read a dataset's sequence labels, projected onto the current schema.

    The single reader. Absent reads as the full-schema empty frame -- which
    every dataset without a label file is, and which is why the fallback to the
    token has to be the ordinary path rather than an error case.
    """
    path = sequence_label_path(ds)
    if not index_present(path):
        return empty_label_frame()
    return adopt_label_columns(sequence_labels(path).read())


def amend_sequence_labels(
    ds: Dataset,
    entries: Iterable[tuple[str, str]],
    amend: Callable[[SequenceLabelRow], SequenceLabelRow | None],
) -> None:
    """Record the amended label row of each ``(group, sequence)`` of *entries*.

    The one writer of ``sequences.csv``. *amend* receives an entry's current
    row, or an empty one, and returns the row to record, or ``None`` to leave
    the entry as it is. A cell *amend* does not change keeps its value, so a
    writer of one cell does not clear another's: *amend* runs over the rows the
    write is handed, under the file's lock, so it may run again over other rows.
    """
    keys = list(entries)
    if not keys:
        return
    path = sequence_label_path(ds)
    labels = sequence_labels(path)

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        frame = adopt_label_columns(base)
        cells = frame[SEQUENCE_LABEL_COLUMNS].astype(str).to_numpy().tolist()
        rows = (
            SequenceLabelRow(**dict(zip(SEQUENCE_LABEL_COLUMNS, row, strict=True)))
            for row in cells
        )
        current = {(row.group, row.sequence): row for row in rows}
        amended: list[SequenceLabelRow] = []
        for group, sequence in keys:
            prior = current.get((group, sequence))
            row = amend(prior or SequenceLabelRow(group=group, sequence=sequence))
            if row is not None:
                amended.append(row)
        if not amended:
            return IndexBuild(None, None)
        return IndexBuild(labels.appended(base, pd.DataFrame(amended)), None)

    write_index_file(path, build)


def decode_consumed_roots(cell: str) -> tuple[str, ...]:
    """The roots a ``consumed_roots`` cell names, in the order it names them.

    The reader for what ``encode_consumed_roots`` wrote, kept beside the
    composition encoder for the same reason it exists: three callers now parse
    this cell -- the drift comparison, ``run_feature``'s pre-pass and the
    reverse-dependency walk -- and three spellings of "which roots" would be
    three answers to the same question.

    An empty cell yields an empty tuple: a consumer that declared nothing, which
    a caller must not confuse with one whose declared root recorded nothing.
    """
    return tuple(root for root in cell.split(",") if root)


def encode_entry_composition(recorded: Mapping[str, str], roots: Iterable[str]) -> str:
    """Encode one entry's recorded compositions into a single index cell.

    The one minter for that cell, shared by the feature row and the tracks row,
    because two spellings of one answer would be two answers to the delete-set
    block check.

    One root is the whole of today's reality -- two features declare
    ``media_raw``, a converted tracks table reads ``tracks_raw`` -- so the
    common forms are a bare digest and ``""``. Several roots join as
    ``root=digest`` pairs, sorted, so the cell says which value came from where
    without a second column to keep in step.

    **The shape follows what was declared, not what was found.** A consumer
    declaring two roots writes a labelled pair for each even where one recorded
    nothing (``tracks_raw=abc,media_raw=``), because the alternative -- emitting
    only what was present -- collapses "two roots, one recorded" onto the same
    bare digest as "one root, recorded", and a reader comparing the two cannot
    tell which root the digest came from. That is the honest-empty rule one
    level up: an empty needs a companion saying which kind of empty it is, and
    here the declaration is the companion.

    Empty means **nothing recorded**, never "recorded as empty". It covers a
    consumer that declares no source root and one whose every declared root has
    recorded nothing, and a reader must draw no conclusion from it -- two
    entries whose compositions are both unrecorded are not known to be alike.

    Only the labelled branch changes shape, and no consumer takes it today:
    both tracks bridges filter to exactly one source root (a TREx run reads
    ``media_raw`` and ``trex``, an inference run ``media_raw`` and ``models``,
    and the derived halves drop out), and the two features that declare a root
    declare one. The branch exists for a consumer that declares several roots,
    such as a promoted correction in ``tracks_raw`` beside a video in
    ``media_raw``.
    """
    declared = sorted({root for root in roots if root})
    found = [(root, recorded.get(root, "")) for root in declared]
    if not any(digest for _, digest in found):
        return ""
    if len(declared) == 1:
        return found[0][1]
    return ",".join(f"{root}={digest}" for root, digest in found)


def read_entry_compositions(
    ds: Dataset,
    entries: Iterable[tuple[str, str]],
    roots: Iterable[str] | None = None,
) -> dict[tuple[str, str], dict[str, str]]:
    """Every source root's composition, for each of *entries*.

    Two levels -- entry, then root -- rather than one flattened value per
    entry. A track-only sequence gaining its first video would move a
    tracks-only identifier under a flattened value, and one combined hash cannot
    tell that apart from a change that mattered.

    Composes each source root once, rather than once per entry, from its index
    (:func:`composed_compositions`). A root with no index, an entry with no row in
    it, and an unestablishable composition all contribute **nothing** -- not an empty
    string. That distinction is the mechanism the omission rule rests on: an
    absent key digests differently from a key whose value is empty, which is
    what keeps an identifier still on a dataset that has recorded no
    compositions yet.

    Args:
        ds: The dataset.
        entries: The entries to read.
        roots: The roots to compose, or ``None`` for every source root.
    """
    wanted = set(entries)
    if not wanted:
        return {}
    return compositions_within(recorded_compositions(ds, roots), wanted)


def composed_compositions(
    ds: Dataset, root: SourceRoot
) -> dict[tuple[str, str], SequenceComposition]:
    """What *root*'s ``index.csv`` composes, for each sequence that has a digest.

    The rows are read through the verified view
    (:func:`~mosaic.core.pipeline.index_commit.read_index_frame`) and composed as the
    root's writer composes them: the members of each sequence give its digest, and a
    sequence whose composition cannot be established, with a member that has no digest,
    is left out, as a blank cell of the per-sequence file is. A ``media_raw`` row that
    names no sequence composes under ``(group, "")``, a ``tracks_raw`` or ``labels_raw``
    row that names none under no key. A root that is unset, which is how a legacy
    dataset holds its media, and an index that is absent compose nothing. A process in
    attempt mode composes the rows with its own pending changes applied
    (:func:`~mosaic.core.pipeline.index_commit.overlaid_index`), as the readers of the
    raw index do, so a later step sees the digests and rows its earlier steps recorded.
    Writes nothing.

    Returns:
        The compositions in ``(group, sequence)`` order, with their member counts.
    """
    from mosaic.core.pipeline.tracks_raw_index import (
        labels_raw_compositions,
        tracks_raw_compositions,
    )

    try:
        index = ds.get_root(root) / "index.csv"
    except KeyError:
        return {}
    overlaid = overlaid_index(index)
    rows = frame_cells(read_index_frame(index) if overlaid is None else overlaid)
    compose = {
        "media_raw": media_raw_compositions,
        "tracks_raw": tracks_raw_compositions,
        "labels_raw": labels_raw_compositions,
    }[root]
    composed = compose(rows)
    return {key: found for key, found in sorted(composed.items()) if found.digest}


def recorded_compositions(
    ds: Dataset, roots: Iterable[str] | None = None
) -> dict[tuple[str, str], dict[str, str]]:
    """Every source root's composition, for every entry that has one.

    What :func:`read_entry_compositions` returns for all the entries at once:
    each root composed once through :func:`composed_compositions`, from its index
    as the process verified it. A caller that asks for several sets of entries reads
    it once and narrows it with :func:`compositions_within`.

    Args:
        ds: The dataset.
        roots: The roots to compose, or ``None`` for every source root. A caller that
            reads one root composes no other.
    """
    found: dict[tuple[str, str], dict[str, str]] = {}
    named = None if roots is None else set(roots)
    for root in get_args(SourceRoot):
        if named is not None and root not in named:
            continue
        for entry, composition in composed_compositions(ds, root).items():
            found.setdefault(entry, {})[root] = composition.digest
    return found


def compositions_within(
    recorded: Mapping[tuple[str, str], Mapping[str, str]],
    entries: Iterable[tuple[str, str]],
) -> dict[tuple[str, str], dict[str, str]]:
    """The compositions of *recorded* for each of *entries*, as fresh dicts.

    The order is that of *recorded*, which :func:`recorded_compositions` keeps
    as the indexes list the entries. A caller may add to a returned dict
    without changing *recorded*.
    """
    wanted = set(entries)
    return {entry: dict(roots) for entry, roots in recorded.items() if entry in wanted}


def media_compositions_for(
    ds: Dataset, entries: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], str]:
    """What each entry's media was, as one comparable cell per entry.

    The media sibling of :func:`consumed_composition_for`, promoted out of the
    frame extractor where it was written. Frames and TREx each recorded a media
    composition for themselves; every other producer that reads media recorded
    nothing, so a re-transcode under an unchanged recipe was invisible to them.

    **Compared, never hashed.** This is the same design decision
    ``consumed_tracks_composition`` documents: a per-entry fact must not enter a
    run identifier, because one identity names one recipe covering many entries
    and folding a per-entry value in would rename a whole directory because one
    other entry's source moved.

    A legacy ``media``-rooted dataset records nothing, the carve-out
    ``Dataset._write_media_compositions`` already makes: that root holds
    derivatives, and a derivative has no composition of its own.

    Returns:
        One cell per requested entry. Empty means *not establishable* -- a
        dataset with no ``media_raw``, or an entry whose rows compose no digest --
        and never "no media", exactly as it does for every other
        composition cell.
    """
    wanted = set(entries)
    if not wanted or ds.resolve_media_root() != "media_raw":
        return {}
    recorded = read_entry_compositions(ds, wanted, ["media_raw"])
    return {
        entry: encode_entry_composition(recorded.get(entry, {}), ["media_raw"])
        for entry in wanted
    }


def media_uuids_for(
    ds: Dataset, entries: Iterable[tuple[str, str]] | None = None
) -> dict[CameraEntry, str]:
    """The uuids of each camera's original videos, in ``video_order``, comma-joined.

    The camera's part of what :func:`media_compositions_for` digests for the whole
    entry, so a replaced video of one camera leaves the cells of the others alone.
    The order is the clips' own and never sorted.

    They are read from the ``media_raw`` index and never from ``ResolvedMedia.facts``.
    ``Dataset.route_media_row`` hands back a transcode's facts for a video that needs
    one, and their uuid names the transcode.

    Args:
        ds: The dataset. Read only.
        entries: The entries to read, or ``None`` for every indexed one.

    Returns:
        One cell per camera of *entries* that the index names. A cell is empty when
        a clip of the camera has no uuid. The mapping is empty for a dataset whose
        media root is ``media``, which holds derivatives.
    """
    wanted = None if entries is None else set(entries)
    if wanted == set() or ds.resolve_media_root() != "media_raw":
        return {}
    uuids: dict[CameraEntry, str] = {}
    for entry, members in media_members_from_rows(ds.read_media_index()).items():
        if wanted is not None and entry not in wanted:
            continue
        for camera in {member.camera for member in members}:
            ordered = [
                member.uid
                for member in sorted(members, key=lambda member: member.video_order)
                if member.camera == camera
            ]
            uuids[(*entry, camera)] = ",".join(ordered) if all(ordered) else ""
    return uuids
