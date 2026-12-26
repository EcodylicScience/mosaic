"""A reference to a tracks table that is converted from its raw file when it is read.

A tracks row of storage ``source`` records a conversion whose table is not stored.
:class:`ConvertedOnRead` stands for that table where a
:class:`~mosaic.core.pipeline.stored_table.StoredTable` stands for a stored one.
The row alone gives its columns and row count. Its rows come from a scratch parquet
file that :meth:`ConvertedOnRead.opened` writes from the raw file and removes.

A read refuses with :class:`SourceReadFailed` when what it reads is not what was
measured: the raw file or a companion, the converter or its version, or the values
of the table.

The reference is frozen and holds values alone, so it pickles to a worker process.
:class:`SourceTableRefused` is the refusal of a reader that needs the stored file
and cannot convert. It and a linked row share one remedy,
:func:`stored_table_remedy`.

This module imports no pandas and no converter at module scope.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, override

from mosaic.core.entry import Entry, entry_token

from .error_kind import ClassifiedError, ErrorKind
from .file_digest import md5_digest
from .parquet_reader import ParquetFooter
from .source_cells import SourceCompanion, read_table_columns
from .track_scratch import ScratchUnavailable, scratch_table, scratch_unavailable

if TYPE_CHECKING:
    from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
    from pathlib import Path

    import pandas as pd

    from mosaic.core.track_converter import (
        EntryHints,
        TrackConverter,
        TrackConvertParams,
    )

    from .entry_conversion import ConversionBounds
    from .variant_sidecar import VariantSidecar

__all__ = [
    "ConversionPlan",
    "ConvertedOnRead",
    "RecordRefused",
    "SourceReadFailed",
    "SourceRow",
    "SourceTableRefused",
    "convert_command",
    "entry_phrase",
    "other_version_remedy",
    "read_hints",
    "recorded_params",
    "source_refusal",
    "source_state",
    "stored_table_remedy",
    "write_scratch_table",
]

_NAMED_ENTRIES: Final = 10
"""The most entries that a refusal names one by one."""


class SourceReadFailed(RuntimeError):
    """A table that is converted when it is read could not be read.

    It is deliberately no :class:`OSError` and no error of a stored table, which
    a loader can take for an entry without rows.

    Attributes:
        entry: The entry that was read.
        cause: What kept it from being read.
        remedy: What to do about it, as one or more sentences.
    """

    def __init__(self, entry: Entry, cause: str, remedy: str) -> None:
        # All three are the arguments, so that the error pickles from a worker.
        super().__init__(entry, cause, remedy)
        self.entry: Entry = entry
        self.cause: str = cause
        self.remedy: str = remedy

    @override
    def __str__(self) -> str:
        token = entry_token(*self.entry)
        return f"cannot read the tracks of entry {token!r}: {self.cause}. {self.remedy}"


@dataclass(frozen=True, slots=True)
class SourceRow:
    """A ``source`` row that something cannot read, as a remedy has to name it.

    Attributes:
        entry: The entry of the row.
        variant: The tracks variant of the row.
        src_format: The converter of the raw file, ``""`` when the row names none.
        manifest: The manifest of the dataset that reads the row.
        params_json: Every param of the recorded conversion, ``""`` when the
            record does not give them.
        record: The ``params.json`` of the variant, ``None`` when the linked
            dataset that holds it cannot be reached.
        unresolved: Why no command repeats the conversion, ``""`` when one does.
        recorded_version: The converter version that the variant records, when
            that version is not the installed one.
        installed_version: The installed version, ``""`` when the converter is
            not installed.
        link: The link id of a linked row, ``""`` for an own one.
        link_manifest: The manifest of that linked dataset.
    """

    entry: Entry
    variant: str
    src_format: str
    manifest: Path
    params_json: str = ""
    record: Path | None = None
    unresolved: str = ""
    link: str = ""
    link_manifest: Path | None = None
    recorded_version: str = ""
    installed_version: str = ""


def _store_command(
    row: SourceRow, entries: Sequence[Entry] | None, manifest: Path
) -> str:
    """The command that stores the tables of *row*'s variant, in backquotes."""
    params: dict[str, object] = json.loads(row.params_json)
    return convert_command(
        entries, row.src_format, params, "--store", "table", manifest=manifest
    )


def _linked_from(row: SourceRow) -> str:
    return f"the linked dataset {row.link!r}"


def _unstated(row: SourceRow) -> str:
    """What a remedy says where no complete command can be stated."""
    if row.record is None:
        return (
            f"No complete command can be stated for variant {row.variant}, which "
            f"{_linked_from(row)} holds and which cannot be reached. Reach it, or "
            "convert the entries there with `--store table`."
        )
    manifest = row.link_manifest or row.manifest
    held = f", which {_linked_from(row)} holds," if row.link else ""
    if row.recorded_version:
        return _unstated_version(row, manifest, held)
    converter = f" of format {row.src_format}" if row.src_format else ""
    return (
        f"No complete command can be stated for variant {row.variant}{held} because "
        f"{row.unresolved.rstrip('.')}. Its record is {row.record}. Convert the "
        f"entries{converter} with `convert-tracks` on {manifest}, with `--store "
        "table` and the params that the record holds."
    )


def _unstated_version(row: SourceRow, manifest: Path, held: str) -> str:
    """What a remedy says where the recorded converter version is not installed."""
    measured = (
        f"Variant {row.variant}{held} was measured with version "
        f"{row.recorded_version} of the converter {row.src_format!r}"
    )
    if row.installed_version:
        missing = (
            f"{measured}, and version {row.installed_version} is installed, which "
            f"writes another variant. Install version {row.recorded_version}, which "
            "stores this one:"
        )
    else:
        missing = (
            f"{measured}, and {row.unresolved.rstrip('.')}. Install or repair the "
            f"package that declares it, at version {row.recorded_version}, and then"
        )
    return (
        f"{missing} convert the entries with `convert-tracks` on {manifest}, with "
        f"`--store table` and the params that {row.record} records."
    )


def drop_rows_lines(
    manifest: Path, run_id: str, entries: str, *, delete_files: bool = False
) -> tuple[str, str, str, str]:
    """The Python that drops the rows of variant *run_id* from a tracks index.

    Args:
        manifest: The manifest of the dataset whose index holds the rows.
        run_id: The variant, ``""`` for the unlabelled rows.
        entries: The Python expression for the entries to drop.
        delete_files: Delete the tables of the rows too.

    Returns:
        Two imports, the line that opens the dataset as ``ds``, and the call.
    """
    flag = ", delete_files=True" if delete_files else ""
    return (
        "from mosaic.core.dataset import Dataset",
        "from mosaic.core.scope import Scope",
        f"ds = Dataset({str(manifest.absolute())!r}).load()",
        f"ds.drop_entries(scope=Scope(entries={entries}), run_id={run_id!r}{flag})",
    )


def _drop_remedy(row: SourceRow, entries: Sequence[Entry]) -> str:
    """The sentence about an entry that its raw file no longer holds.

    It names the entry where *entries* is one. Of several, the reader has to say
    which one, because a command that named them all would drop the good rows.
    """
    if row.link and row.link_manifest is None:
        return ""
    named = repr(list(entries)) if len(entries) == 1 else "[('<group>', '<sequence>')]"
    command = "; ".join(
        drop_rows_lines(row.link_manifest or row.manifest, row.variant, named)
    )
    where = f" in {_linked_from(row)}" if row.link else ""
    return (
        " For an entry that its raw file no longer holds, drop its row"
        f"{where} with `{command}`."
    )


def _variant_remedy(row: SourceRow, entries: Sequence[Entry]) -> str:
    """The remedy for the *entries* whose rows are otherwise alike *row*."""
    dropping = _drop_remedy(row, entries)
    if row.unresolved:
        return f"{_unstated(row)}{dropping}"
    scoped: Sequence[Entry] | None = entries
    scoping = ""
    if len(entries) > _NAMED_ENTRIES:
        scoped = None
        scoping = (
            " Give one `--entries` for each entry needed. Without `--entries` the "
            f"command converts every raw file of {row.src_format} and stores a "
            "table for every `source` entry among them."
        )
    if row.link_manifest is None:
        return (
            f"To store the tables of variant {row.variant}, run "
            f"{_store_command(row, scoped, row.manifest)}.{scoping}{dropping}"
        )
    return (
        f"To store the tables of variant {row.variant} in {_linked_from(row)}, "
        f"run {_store_command(row, scoped, row.link_manifest)}. In a "
        "dataset that holds the rows of the raw files (`adopt_raw_rows`, "
        "`adopt_tracks_raw_rows`), "
        f"{_store_command(row, scoped, row.manifest)} stores them here instead."
        f"{scoping}{dropping}"
    )


def stored_table_remedy(rows: Collection[SourceRow]) -> str:
    """How to store the tables of the ``source`` *rows*.

    Each variant, format and link has its own command, which names the manifest,
    the entries, the format and the params that the conversion changed, and stores
    the table. Above :data:`_NAMED_ENTRIES` entries a command leaves the entries to
    be filled in. Where the recorded params cannot be resolved, the text names the
    variant's ``params.json`` and states no command.
    """
    alike: dict[SourceRow, set[Entry]] = {}
    for row in rows:
        alike.setdefault(dataclasses.replace(row, entry=("", "")), set()).add(row.entry)
    ordered = sorted(alike.items(), key=lambda item: (sorted(item[1]), item[0].variant))
    return " ".join(_variant_remedy(row, sorted(entries)) for row, entries in ordered)


def entry_phrase(entries: Iterable[Entry]) -> str:
    """``entry 'g:s'`` or ``entries ...``, the first of them by name, sorted."""
    ordered = sorted(set(entries))
    named = ", ".join(repr(entry_token(*entry)) for entry in ordered[:_NAMED_ENTRIES])
    if len(ordered) > _NAMED_ENTRIES:
        named += f" and {len(ordered) - _NAMED_ENTRIES} more"
    noun = "entry" if len(ordered) == 1 else "entries"
    return f"{noun} {named}"


def source_refusal(rows: Collection[SourceRow], reader: str) -> str:
    """Why *reader* cannot take the ``source`` *rows*, and the remedy.

    Args:
        rows: The rows that record a conversion with no stored table.
        reader: What needs the stored tables.
    """
    named = entry_phrase(row.entry for row in rows)
    return (
        f"{reader} needs the stored tracks table of {named}, and the tracks "
        "index records a conversion whose table is not stored. "
        f"{stored_table_remedy(rows)}"
    )


class SourceTableRefused(ClassifiedError, ValueError):
    """A reader that cannot convert was handed rows that have no stored table.

    It is deliberately no :class:`OSError`, which a caller can take for a table
    that is not there yet.

    Attributes:
        entries: The entries refused, sorted.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(self, rows: Collection[SourceRow], reader: str) -> None:
        super().__init__(source_refusal(rows, reader))
        self.entries: tuple[Entry, ...] = tuple(sorted({row.entry for row in rows}))


class RecordRefused(ValueError):
    """Why the installed converter cannot repeat a recorded conversion.

    Attributes:
        cause: What refuses it.
        remedy: What to do about it, as one or more sentences.
        recorded_version: The version that the variant records.
        installed_version: The installed version, ``""`` when the converter is
            not installed.
    """

    def __init__(
        self, cause: str, remedy: str, recorded_version: str, installed_version: str
    ) -> None:
        # All are the arguments, so that the error pickles from a worker.
        super().__init__(cause, remedy, recorded_version, installed_version)
        self.cause: str = cause
        self.remedy: str = remedy
        self.recorded_version: str = recorded_version
        self.installed_version: str = installed_version

    @override
    def __str__(self) -> str:
        return self.cause


@dataclass(frozen=True, slots=True)
class ConversionPlan:
    """What a worker needs to convert one entry without a dataset.

    A plan with a *problem* is never converted, so its other fields may be unset.

    Attributes:
        src_format: The converter's format.
        version: The converter version that the variant records.
        manifest: The manifest of the dataset that reads, which holds the row.
        params_json: Every param of the converter, as JSON.
        input_file: The file that the converter's ``input_file`` returned.
        source_md5: The digest of the raw file that was measured.
        companions: The name and digest of each file beside it that was measured.
        hints: The entry to produce, with its group and sequence, placed at its
            division.
        bounds: What the table may hold.
        recorded_source: The ``source_abs_path`` cell of the row, which a path map
            can spell otherwise than the raw file that is read.
        problem: Why the entry cannot be read, when that is known already.
        remedy: What to do about *problem*, ``""`` for measuring the entry again
            once its cause is fixed.
        record_unusable: Whether *problem* is the record of the variant, whose
            params the command then cannot name.
    """

    src_format: str
    version: str
    manifest: Path
    params_json: str = ""
    input_file: Path | None = None
    source_md5: str = ""
    companions: tuple[SourceCompanion, ...] = ()
    hints: EntryHints | None = None
    bounds: ConversionBounds | None = None
    recorded_source: str = ""
    problem: str = ""
    remedy: str = ""
    record_unusable: bool = False


def read_hints(
    converter: TrackConverter[TrackConvertParams], path: Path, entry: Entry
) -> Entry:
    """The group and sequence that a read of *entry* hints an enumerable converter.

    A raw file of an enumerable format can record its group inside the file, and
    a tracks row does not record whether its conversion was hinted that group or
    the cells of the raw row. A read and a measurement both ask here.

    Args:
        converter: An enumerable converter.
        path: The raw file, which is listed.
        entry: The entry that is read.

    Returns:
        The group and sequence that the file lists when the listed sequence is
        that of *entry*, else *entry* itself.

    Raises:
        ValueError: If the file does not list exactly one sequence.
    """
    listed = converter.enumerate_sequences(path)
    if len(listed) != 1:
        msg = f"{path} holds {len(listed)} sequences, and a read needs one"
        raise ValueError(msg)
    ((group, sequence),) = listed
    return (group or "", sequence) if sequence == entry[1] else entry


def source_state(
    source: Path, converter: TrackConverter[TrackConvertParams]
) -> tuple[str, tuple[SourceCompanion, ...]]:
    """The digest of the raw file *source* and of each of its companions.

    The companions are those that a scan records: the converter's list for the
    resolved file, without one that is absent.

    Returns:
        The raw file's digest, and the companions sorted by name.

    Raises:
        OSError: If a file cannot be read.
    """
    from .tracks_raw_index import companion_records

    resolved = source.resolve()
    records = companion_records(resolved, converter.companion_files, md5_digest)
    return md5_digest(resolved), tuple(
        SourceCompanion(record.name, record.md5) for record in records
    )


def write_scratch_table(table: pd.DataFrame, scratch: Path) -> str:
    """Write *table* to *scratch* as a stored table is written, and digest it.

    A read and the measurement of a table that is not kept write through here, so
    both digest the same file.

    Returns:
        The digest of the table's values, blank when the file was removed.

    Raises:
        ScratchUnavailable: If the file cannot be written.
        ParquetUnreadable: If the written file cannot be read.
    """
    from .staged_tables import staged_table_digest
    from .writers import write_parquet_atomic

    # Around the write alone, so that an OSError of a raw file is not reported as
    # a scratch directory that takes no file.
    try:
        _ = write_parquet_atomic(table, scratch)
    except OSError as error:
        raise scratch_unavailable(error) from error
    return staged_table_digest(scratch)


def _changed_params(
    src_format: str, params: Mapping[str, object]
) -> Mapping[str, object]:
    """The *params* that a command has to name.

    Those that differ from the converter's defaults, and ``fallback_fps`` even
    when it is ``None``, because a dataset fills a missing one from its
    ``fps_default``. Every one of *params* where the installed converter cannot
    say what its defaults are.
    """
    from mosaic.core.track_converter import get_track_converter

    try:
        converter = get_track_converter(src_format)
        validated = type(converter).Params.model_validate(params)
    except ValueError:
        return params
    filled = validated.model_dump(mode="json", include={"fallback_fps"})
    return {**validated.model_dump(mode="json", exclude_defaults=True), **filled}


def _manifest_words(manifest: Path) -> list[str]:
    """The words of a command that name the dataset of *manifest*, from anywhere."""
    return ["-m", shlex.quote(str(manifest.absolute()))]


def convert_command(
    entries: Sequence[Entry] | None,
    src_format: str,
    params: Mapping[str, object],
    *flags: str,
    manifest: Path,
) -> str:
    """The command that converts *entries* with *params*, in backquotes.

    Every ``--entries`` token holds the ``:``, so a sequence of the empty group
    that itself holds one is read back as it is. ``None`` for *entries* leaves a
    placeholder that has to be filled in.
    """
    words = ["mosaic convert-tracks", *_manifest_words(manifest)]
    if entries is None:
        words += ["--entries", "<group:sequence>"]
    else:
        for group, sequence in entries:
            words += ["--entries", shlex.quote(f"{group}:{sequence}")]
    words += ["--source-format", shlex.quote(src_format) if src_format else "<format>"]
    # No params are recorded params that are unknown, so none is filled in.
    if params and (changed := _changed_params(src_format, params)):
        words += ["--params", shlex.quote(json.dumps(changed, sort_keys=True))]
    return f"`{' '.join([*words, *flags])}`"


def other_version_remedy(command: str, installed: str, recorded: str) -> str:
    """What to do where a variant's converter is installed in another version.

    Args:
        command: The command that converts the entries with the installed
            converter, in backquotes.
        installed: The installed version.
        recorded: The version that the variant records.
    """
    return (
        f"Run {command}, which writes a variant of version {installed}, or install "
        f"version {recorded}."
    )


def _measure_again(command: str) -> str:
    return f"Once the cause is fixed, {command} measures the entry again."


def _converter_of_version(
    entry: Entry,
    src_format: str,
    recorded: str,
    params: Mapping[str, object],
    manifest: Path,
) -> TrackConverter[TrackConvertParams]:
    """The installed converter of *src_format*, at the version *recorded*.

    Args:
        entry: The entry that the converter is wanted for.
        src_format: The converter's format.
        recorded: The version that the variant records.
        params: The recorded params, for the command of the remedy.
        manifest: The manifest that the command of the remedy names.

    Raises:
        RecordRefused: If none is installed, or another version is.
    """
    from mosaic.core.track_converter import get_track_converter

    try:
        converter = get_track_converter(src_format)
    except ValueError as error:
        cause = f"the converter {src_format!r} is not installed: {error}"
        command = convert_command(
            [entry], src_format, params, "--overwrite", manifest=manifest
        )
        remedy = f"Install the package that declares it. {_measure_again(command)}"
        raise RecordRefused(cause.rstrip("."), remedy, recorded, "") from error
    installed = type(converter).version
    if installed != recorded:
        cause = (
            f"it was measured with version {recorded} of the converter "
            f"{src_format!r}, and version {installed} is installed. A stored table "
            "survives a converter upgrade and a `source` row does not"
        )
        command = convert_command([entry], src_format, params, manifest=manifest)
        remedy = other_version_remedy(command, installed, recorded)
        raise RecordRefused(cause, remedy, recorded, installed)
    return converter


def recorded_params(
    variant: str,
    src_format: str,
    sidecar: VariantSidecar | None,
    converter_params: Mapping[str, object],
    *,
    entry: Entry,
    manifest: Path,
) -> tuple[TrackConverter[TrackConvertParams], TrackConvertParams]:
    """The converter and the full params that the variant *variant* was measured with.

    The hashed params are those of the variant's ``params.json``, and
    *converter_params* adds those that are not hashed. Together they must name
    the variant again, so an edited record does not convert under the variant's
    name.

    Args:
        variant: The tracks variant.
        src_format: The converter's format.
        sidecar: The variant's ``params.json``, ``None`` when it cannot be read.
        converter_params: The ``converter_params`` cell of the row, parsed.
        entry: The entry of the row, which a remedy names.
        manifest: The manifest of the dataset that holds the row, which a remedy
            names.

    Raises:
        RecordRefused: If the converter is not installed in the recorded version.
            It carries the remedy.
        ValueError: With the reason, if the record cannot be read, the converter
            refuses the params, or they name another variant.
    """
    from .tracks_identity import (
        convert_variant_payload,
        converter_op,
        recorded_op_params,
        tracks_run_id,
    )

    if sidecar is None:
        msg = f"the params.json of variant {variant} cannot be read"
        raise ValueError(msg)
    merged = {**recorded_op_params(sidecar), **converter_params}
    converter = _converter_of_version(
        entry, src_format, sidecar.version, merged, manifest
    )
    try:
        params = type(converter).Params.model_validate(merged)
    except ValueError as error:
        msg = f"the converter {src_format!r} refuses the recorded params: {error}"
        raise ValueError(msg) from error
    named = tracks_run_id(
        converter_op(src_format),
        sidecar.version,
        convert_variant_payload(params.identity_dump(), sidecar.correction),
    )
    if named != variant:
        msg = f"the recorded params name variant {named} and not {variant}"
        raise ValueError(msg)
    return converter, params


def _described(error: Exception) -> str:
    """The type and the text of *error*, the type alone when it has no text."""
    text = str(error).rstrip(".")
    name = type(error).__name__
    return f"{name}: {text}" if text else name


def _companion_changes(
    measured: tuple[SourceCompanion, ...], found: tuple[SourceCompanion, ...]
) -> str:
    """How *found* differs from the *measured* companions, ``""`` when it does not."""
    before = {companion.name: companion.md5 for companion in measured}
    after = {companion.name: companion.md5 for companion in found}
    changes = {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed": sorted(
            name for name in before.keys() & after.keys() if before[name] != after[name]
        ),
    }
    return "; ".join(
        f"{change}: {', '.join(names)}" for change, names in changes.items() if names
    )


@dataclass(frozen=True, slots=True)
class ConvertedOnRead:
    """A tracks table that is converted from its raw file each time it is opened.

    A value without a *plan* answers from its row. A dataset prepares one before
    its rows are read (``Dataset.prepared_tables``).

    Attributes:
        path: Where the stored table would be. It names the table and is never
            opened.
        entry: The entry of the row.
        variant: The tracks variant of the row.
        source: The raw file.
        n_rows: The row count that was measured.
        table_columns: The row's ``table_columns`` cell.
        table_digest: The digest of the values that were measured.
        link: The link id of a linked row, ``""`` for an own one.
        plan: What the conversion needs, ``None`` until the value is prepared.
    """

    path: Path
    entry: Entry
    variant: str
    source: Path
    n_rows: int
    table_columns: str
    table_digest: str
    link: str = ""
    plan: ConversionPlan | None = None

    def exists(self) -> bool:
        """``True``: a measured row always resolves, and a read may still fail."""
        return True

    def is_file(self) -> bool:
        """``True``, as :meth:`exists`."""
        return True

    def footer(self) -> ParquetFooter:
        """The schema and the row count that the row records. No file is read.

        Raises:
            ValueError: If the ``table_columns`` cell does not parse.
        """
        return ParquetFooter(
            columns=read_table_columns(self.table_columns), n_rows=self.n_rows
        )

    def column_names(self) -> tuple[str, ...] | None:
        """The column names that the row records, or ``None`` for none it can parse."""
        try:
            columns = self.footer().columns
        except ValueError:
            return None
        return tuple(column.name for column in columns) or None

    @contextmanager
    def opened(self) -> Generator[Path]:
        """Convert the raw file into a scratch parquet file and yield its path.

        The file is written as a stored table is written, and is removed on exit.
        An error of the block passes unchanged.

        Raises:
            SourceReadFailed: If the entry cannot be read, or what is read is not
                what was measured.
            RuntimeError: If the value was not prepared.
        """
        table = self._converted()
        yielded = False
        try:
            with scratch_table() as scratch:
                self._write_measured(table, scratch)
                # The block reads the file, so the frame is not held beside it.
                del table
                yielded = True
                yield scratch
        except ScratchUnavailable as error:
            if yielded:
                raise
            raise self._failed(str(error).rstrip("."), self._again()) from error

    def _recorded(self) -> Mapping[str, object]:
        """The params of the plan, empty when it holds none."""
        if self.plan is None or not self.plan.params_json:
            return {}
        params: dict[str, object] = json.loads(self.plan.params_json)
        return params

    def _command(self, *flags: str) -> str:
        """The command that converts the entry, in backquotes."""
        if self.plan is None:
            msg = "a reference that was not prepared names no command"
            raise RuntimeError(msg)
        return convert_command(
            [self.entry],
            self.plan.src_format,
            self._recorded(),
            *flags,
            manifest=self.plan.manifest,
        )

    def _again(self) -> str:
        return _measure_again(self._command("--overwrite"))

    def _default_remedy(self, plan: ConversionPlan) -> str:
        """The remedy of a problem whose plan states none."""
        if plan.params_json:
            return self._again()
        if not plan.src_format:
            return (
                f"Convert the entry again with {self._command('--overwrite')}, "
                "where `--source-format` names the format of its raw file."
            )
        needs = (
            "The command needs the params that the params.json of variant "
            f"{self.variant} records."
        )
        if plan.record_unusable:
            return (
                "Repair the record of the variant, or run "
                f"{self._command('--overwrite')} to measure the entry again. {needs}"
            )
        return f"{self._again()} {needs}"

    def _after_a_scan(self, plan: ConversionPlan, run: str = "Run") -> str:
        scan = " ".join(
            ["mosaic scan", *_manifest_words(plan.manifest), "--kind tracks"]
        )
        return (
            f"{run} `{scan}` and then "
            f"{self._command('--overwrite')} to measure it again."
        )

    def _failed(self, cause: str, remedy: str) -> SourceReadFailed:
        """The error of a failed read, which names the variant."""
        return SourceReadFailed(self.entry, f"{cause} (variant {self.variant})", remedy)

    def _converted(self) -> pd.DataFrame:
        """The converter's table of the entry, after the checks of its inputs.

        Raises:
            SourceReadFailed: As :meth:`opened` does.
            RuntimeError: If the value was not prepared.
        """
        plan = self.plan
        if plan is None:
            msg = (
                f"the reference to the tracks of entry {entry_token(*self.entry)!r} "
                "was not prepared: pass it through Dataset.prepared_tables before "
                "it is opened"
            )
            raise RuntimeError(msg)
        if plan.problem:
            remedy = plan.remedy or self._default_remedy(plan)
            raise self._failed(plan.problem.rstrip("."), remedy)
        if plan.input_file is None or plan.hints is None or plan.bounds is None:
            msg = f"the plan of {self.entry!r} has no problem and lacks what it needs"
            raise RuntimeError(msg)
        try:
            converter = _converter_of_version(
                self.entry,
                plan.src_format,
                plan.version,
                self._recorded(),
                plan.manifest,
            )
        except RecordRefused as error:
            raise self._failed(error.cause, error.remedy) from error
        self._check_source(plan, converter)
        return self._convert(plan, converter, plan.input_file, plan.hints, plan.bounds)

    def _check_source(
        self,
        plan: ConversionPlan,
        converter: TrackConverter[TrackConvertParams],
    ) -> None:
        try:
            digest, companions = source_state(self.source, converter)
        except MemoryError:
            raise
        except Exception as error:
            remedy = (
                "Make the file readable again. If it moved or changed, "
                f"{self._after_a_scan(plan, 'run')}"
            )
            named = str(self.source)
            if plan.recorded_source not in ("", named):
                named += f" (recorded as {plan.recorded_source})"
            cause = f"the raw file {named} cannot be read: {_described(error)}"
            raise self._failed(cause, remedy) from error
        if digest != plan.source_md5:
            cause = f"the raw file {self.source} has changed since it was measured"
            named = repr([self.entry])
            drop = "; ".join(drop_rows_lines(plan.manifest, self.variant, named))
            remedy = (
                f"{self._after_a_scan(plan)} If the raw file no longer holds this "
                f"entry, drop its row with `{drop}`."
            )
            raise self._failed(cause, remedy)
        if changes := _companion_changes(plan.companions, companions):
            cause = (
                f"the files beside the raw file {self.source} have changed since it "
                f"was measured ({changes})"
            )
            raise self._failed(cause, self._after_a_scan(plan))

    def _convert(
        self,
        plan: ConversionPlan,
        converter: TrackConverter[TrackConvertParams],
        input_file: Path,
        hints: EntryHints,
        bounds: ConversionBounds,
    ) -> pd.DataFrame:
        # Imported here: it loads pandas and the converter module.
        from .entry_conversion import convert_entry_table

        if converter.enumerable:
            try:
                group, sequence = read_hints(converter, self.source, self.entry)
                hints = dataclasses.replace(hints, group=group, sequence=sequence)
            except MemoryError:
                raise
            except Exception as error:
                cause = (
                    f"the raw file {self.source} cannot be listed: {_described(error)}"
                )
                raise self._failed(cause, self._after_a_scan(plan)) from error
        try:
            return convert_entry_table(
                converter,
                input_file,
                type(converter).Params.model_validate_json(plan.params_json),
                hints,
                entry=self.entry,
                source=str(self.source),
                bounds=lambda: bounds,
            )
        except MemoryError:
            raise
        except Exception as error:
            cause = f"the conversion failed: {_described(error)}"
            raise self._failed(cause, self._again()) from error

    def _write_measured(self, table: pd.DataFrame, scratch: Path) -> None:
        """Write *table* to *scratch* and refuse other values than were measured.

        Raises:
            ScratchUnavailable: If the file cannot be written.
            SourceReadFailed: If the table cannot be written as parquet, or its
                values differ.
        """
        try:
            digest = write_scratch_table(table, scratch)
        except (ScratchUnavailable, MemoryError):
            raise
        except Exception as error:
            cause = f"the converted table cannot be written: {_described(error)}"
            raise self._failed(cause, self._again()) from error
        if digest != self.table_digest:
            cause = (
                "the conversion gives other values than were measured: the media "
                "index has changed what it says of the entry, a file that a "
                "converter param names has changed, or the converter gives other "
                "values at each run"
            )
            remedy = (
                f"Run {self._command('--overwrite')} to measure it again. If the "
                "converter gives other values at each run, add `--store table`, "
                "which keeps one conversion."
            )
            raise self._failed(cause, remedy)
