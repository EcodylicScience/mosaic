"""What a conversion step has left to convert, read from the raw index.

A recipe plans ``convert-tracks`` over every raw row of its format unless a step
scope narrows it, so a plan measuring it against the tables the dataset holds would
read a conversion that stopped part way as complete. Its work is the raw rows of its
format, so the plan measures it against them: each entry that the rows name, and each
raw file that names no sequence, is held when a table of the step's variant answers
for it. A step scope narrows the entries the rows name to those it selects.

A conversion is measured by the storage that the step asks for. With ``store:
"table"`` an entry whose row keeps no table is missing, so the step runs and
writes it. With ``store: "source"`` or none, a current row is held whatever it
keeps (:func:`~mosaic.core.pipeline.tracks_index.conversion_is_done`).

A held entry that a raw row of the format names, and whose table was made from
sources that have since changed, is missing again. The comparison is the one a
conversion makes before it skips a table
(:meth:`~mosaic.core.dataset.ConversionFacts.is_current`): the composition the
row recorded against what the raw source holds now, so a companion file that
appeared, vanished or changed, or an edit of the source itself, reads as work
once a scan has recorded it. A row that records no composition, and an entry
whose source has none, are current, so a table from before compositions were
recorded is not made again. The run id stays as it was.

A file that names no sequence is expanded into entries of its own that only
reading it can list. Until a table of the variant records it as its source, it
stands in the target as an entry of group ``""`` named by its path. Once one
does, the stand-in leaves the target and the file's own entries are the
variant's, so a file converted in part reads converted.

A ``convert-labels`` step is measured the same way against ``labels_raw``, for
the rows its converter selects. A labels variant covers the entries its files
annotate, which need not be the dataset's entries, so the labels step's target
is the entries the variant holds and a stand-in for each selected file that no
row of the variant names as its source. A file that holds no sequence has no row to
name it, so the variant records the files it parsed to nothing, and one of them at
its present checksum is held as a file with a row is.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.core.dataset import unnamed_file_selected
from mosaic.core.entry import Entry
from mosaic.core.pipeline.converted_table import ConvertedOnRead
from mosaic.core.pipeline.inventory.scan import existing_tracks_records
from mosaic.core.pipeline.labels_index import (
    RecordedLabelSource,
    label_source_is_kept,
    label_source_state,
    labels_rows,
    recorded_empty_label_sources,
    recorded_label_sources,
)
from mosaic.core.pipeline.tracks_index import (
    conversion_is_done,
    resolve_raw_files,
    rows_with_tables,
    tracks_rows,
)
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import ConversionFacts, Dataset
    from mosaic.core.pipeline.source_cells import TrackStorage
    from mosaic.core.pipeline.convert_ops import (
        ConvertLabelsParams,
        ConvertTracksParams,
    )

__all__ = [
    "ConversionRemainder",
    "UnnamedFiles",
    "conversion_remainder",
    "label_conversion_remainder",
    "stand_ins",
]


@dataclass(frozen=True, slots=True)
class UnnamedFiles:
    """The pending raw files of one conversion that name no sequence.

    Attributes:
        source_format: The raw rows' format.
        group_from: The conversion's group policy.
        groups: The stand-in entry of each pending file, mapped to the group
            its raw row names, ``""`` for a blank one.
    """

    source_format: str = ""
    group_from: str | None = None
    groups: Mapping[Entry, str] = field(default_factory=dict[Entry, str])

    def selected(self, scope: Scope | None) -> frozenset[Entry]:
        """The stand-ins of the files that a reader under *scope* could select.

        A file is left out when its group is one that *scope* cannot select an
        entry of (:func:`~mosaic.core.dataset.unnamed_file_selected`), because
        a reader of that scope reads no entry of it.
        """
        return frozenset(
            stand_in
            for stand_in, group in self.groups.items()
            if unnamed_file_selected(scope, self.source_format, group, self.group_from)
        )


@dataclass(frozen=True, slots=True)
class ConversionRemainder:
    """The work of one ``convert-tracks`` step, and what of it is not yet done.

    Attributes:
        target: Every entry that the raw rows of the step's format name, a
            stand-in for each file that names no sequence and has no table yet, and
            each held entry that is stale.
        missing: The part of *target* that no table of the variant answers for,
            or that the variant's table answers for from sources that have since
            changed.
        unnamed: The stand-ins of *target*, one for each pending file that names
            no sequence.
        files: The groups of the files behind *unnamed*.
    """

    target: frozenset[Entry]
    missing: frozenset[Entry]
    unnamed: frozenset[Entry]
    files: UnnamedFiles = field(default_factory=UnnamedFiles)


def conversion_remainder(
    ds: Dataset,
    params: ConvertTracksParams,
    variant: str,
    scope: Scope | None = None,
) -> ConversionRemainder:
    """Measure the raw rows of *params*' format against the tables of *variant*.

    A *scope* that is set narrows the measure to the entries it selects among the
    rows that name a sequence. A file that names none stays unless the scope can
    select no entry of its group (:func:`~mosaic.core.dataset.unnamed_file_selected`,
    the test the conversion applies before it reads the file), because only
    reading it lists its entries.

    Reads the raw index, the per-sequence compositions and the tracks rows of
    *ds* and its links, and writes nothing.
    """
    sources = ds.track_conversion_sources(params.source_format)
    entries = sources.entries
    if scope is not None and not scope.is_unset:
        selects = scope.selecting()
        entries = frozenset(entry for entry in entries if selects(entry))
    frame = tracks_rows(ds)
    frame = rows_with_tables(
        frame.loc[frame["run_id"] == variant],
        "group",
        "sequence",
        "source_abs_path",
        "source_md5",
    )
    facts = ds.conversion_facts({variant}, bounded_listed=False)
    # Only a file that names no sequence is looked up among the held sources.
    held_sources: set[Path] = set()
    if sources.files:
        records = [
            record
            for record in existing_tracks_records(ds, frame)
            if record.get("source_abs_path")
        ]
        held_sources = _held_files(
            ds, records, variant, facts, sources.file_digests, params.store, scope
        )
    pending = [
        file
        for file in sources.files
        if file not in held_sources
        and unnamed_file_selected(
            scope, params.source_format, sources.file_groups[file], params.group_from
        )
    ]
    pending_entries = _stand_in_by_file(ds, pending)
    unconverted = frozenset(pending_entries.values())
    undone = frozenset(
        entry
        for entry in entries
        if not conversion_is_done(
            facts.located_table(variant, *entry),
            params.store,
            current=facts.is_current(variant, *entry),
        )
    )
    return ConversionRemainder(
        target=entries | unconverted,
        missing=undone | unconverted,
        unnamed=unconverted,
        files=UnnamedFiles(
            source_format=params.source_format,
            group_from=params.group_from,
            groups={
                pending_entries[file]: sources.file_groups[file] for file in pending
            },
        ),
    )


def _held_files(
    ds: Dataset,
    records: list[dict[str, str]],
    variant: str,
    facts: ConversionFacts,
    digests: Mapping[Path, str],
    store: TrackStorage | None,
    scope: Scope | None,
) -> set[Path]:
    """The raw files that the *records*, the rows of *variant*, hold.

    A file with a row is held, unless a row of it is made again and no current
    row of it shows that the file is converted. Two kinds of row are made again.
    A stale one (``ConversionFacts.changed``, which the conversion judges by
    too), and, where *store* asks for a table, one that keeps none and whose
    entry *scope* selects. A row is current
    when it records the digest that the raw index has now, in *digests*, and a
    blank digest proves nothing.

    A file can list another entry than it did, which leaves a row that is made
    again behind for good, and the current row of the new entry is the proof. A
    current row without a table whose entry *scope* leaves out is not made again,
    because the conversion writes nothing for it. It answers for a stale row of
    its file, and not for a selected entry that still lacks its table.
    """
    files = resolve_raw_files(ds, [record["source_abs_path"] for record in records])
    selects = None if scope is None or scope.is_unset else scope.selecting()
    stale: set[Path] = set()
    unstored: set[Path] = set()
    left_out: set[Path] = set()
    proven: set[Path] = set()
    for record, file in zip(records, files, strict=True):
        entry = (record["group"], record["sequence"])
        if entry in facts.changed and variant in facts.changed[entry]:
            stale.add(file)
            continue
        digest = digests.get(file, "")
        current = bool(digest) and record["source_md5"] == digest
        table = facts.located_table(variant, *entry)
        if store == "table" and isinstance(table, ConvertedOnRead):
            if current and selects is not None and not selects(entry):
                left_out.add(file)
            else:
                unstored.add(file)
        elif current:
            proven.add(file)
    return set(files) - (unstored - proven) - (stale - proven - left_out)


def label_conversion_remainder(
    ds: Dataset, params: ConvertLabelsParams, variant: str
) -> ConversionRemainder:
    """Measure the raw rows that *params*' converter selects against *variant*.

    A selected file is held when a row of the labels variant names it as its
    source and records the checksum the raw row has now, as
    :func:`~mosaic.core.pipeline.labels_index.label_source_state` compares them
    for a conversion, so a file edited since is not held. A file that the
    variant's conversion parsed to no entry has no row, and is held when the
    variant records it at the checksum the raw row has now. Every other selected
    file stands in the target as an entry of group ``""`` named by its path,
    because only reading it lists its entries. The target adds the entries that
    the variant holds, which are present. A variant with a row that names no
    source reads no file as unconverted. The variant is read through the links
    of *ds*, so a copy that links the dataset converted from the same files
    holds them.

    Reads the raw index and the labels indexes of *ds* and its links, and
    writes nothing.
    """
    rows = ds.label_rows_to_convert(params.kind, params.source_format, params.params)
    held_rows = labels_rows(ds, params.kind)
    held_rows = held_rows[held_rows["run_id"] == variant]
    held = frozenset(zip(held_rows["group"], held_rows["sequence"], strict=True))
    recorded = recorded_label_sources(ds, held_rows)
    if any(source is None for source, _ in recorded.values()):
        # A row with no source cannot say which file it came from, and a
        # conversion keeps such a row, so no file can be read as unconverted.
        return ConversionRemainder(
            target=held, missing=frozenset(), unnamed=frozenset()
        )
    by_source: dict[Path, list[RecordedLabelSource]] = {}
    for row in recorded.values():
        if row[0] is not None:
            by_source.setdefault(row[0], []).append(row)
    empty = recorded_empty_label_sources(ds, params.kind, variant)
    pending: list[Path] = []
    files = resolve_raw_files(ds, [str(cell) for cell in rows["abs_path"]])
    for file, (_, raw_row) in zip(files, rows.iterrows(), strict=True):
        resolved = file.resolve()
        md5 = str(raw_row.get("md5", "") or "")
        recorded_rows = list(by_source.get(resolved, ()))
        if resolved in empty:
            recorded_rows.append((resolved, empty[resolved]))
        if not any(
            label_source_is_kept(label_source_state(row, resolved, md5))
            for row in recorded_rows
        ):
            pending.append(file)
    unconverted = stand_ins(ds, pending)
    return ConversionRemainder(
        target=held | unconverted,
        missing=unconverted,
        unnamed=unconverted,
    )


def stand_ins(ds: Dataset, files: list[Path]) -> frozenset[Entry]:
    """The stand-in entries of *files*: group ``""`` and the file as a label.

    The label is the path relative to the dataset root, or the file name for a
    file outside the dataset tree, so that no machine's absolute path reaches a
    plan. Two files that would share a label keep their full paths.
    """
    return frozenset(_stand_in_by_file(ds, files).values())


def _stand_in_by_file(ds: Dataset, files: list[Path]) -> dict[Path, Entry]:
    """The stand-in entry of each of *files*, as :func:`stand_ins` names it."""
    labels = {file: _label(ds, file) for file in files}
    counts = Counter(labels.values())
    return {
        file: ("", label if counts[label] == 1 else str(file))
        for file, label in labels.items()
    }


def _label(ds: Dataset, file: Path) -> str:
    """The path of *file* relative to the dataset root, else its name."""
    stored = ds.relative_to_root(file)
    return file.name if Path(stored).is_absolute() else stored
