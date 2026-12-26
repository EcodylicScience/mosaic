"""A conversion that keeps no table measures each entry and writes its row alone.

The row has to say what the row of a stored table says, a read of it has to give
the stored table, and a second conversion has to find nothing to do. What cannot
be read back is refused, for the entry or for the whole call, before a row or a
table of it exists.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Annotated, ClassVar, Final, override

import pandas as pd
import pytest
from pydantic import Field

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.manifest import (
    SOURCE_TRACKS_MANIFEST_VERSION,
    DatasetLink,
    declared_manifest_version,
)
from mosaic.core.params import HASH_EXCLUDE
from mosaic.core.pipeline.conversion_output import SourceConversionRefused
from mosaic.core.pipeline.converted_table import SourceReadFailed
from mosaic.core.pipeline.graph import read_recipe, run_pipeline
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    row_tables,
    tracks_rows,
    write_tracks_row,
)
from mosaic.core.pipeline.tracks_raw_index import (
    TracksRawIndexScope,
    load_tracks_raw_index_frame,
)
from mosaic.core.scope import Scope
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    TimedTrackConvertParams,
    TrackConvertParams,
    register_track_converter,
)
from mosaic.runlog import batch_commit_state
from tests.helpers import (
    CompanionReadConverter,
    Killed,
    ListedConverter,
    MediaClip,
    as_source_rows,
    companion_of,
    conversion_count,
    convert_as_source,
    convert_every_call_as_source,
    count_media_reads,
    converted_read_dataset,
    execution_id,
    in_a_batch,
    install_read_converters,
    make_dataset,
    read_raw_file,
    registered_read_converters,
    scanned_read_dataset,
    write_media_index,
    write_read_file,
    run_drop_commands,
)

COMPANION: Final = "read__companion"
SEQUENCES: Final = ("s1", "s2")
ATTEMPT: Final = execution_id(91)

STORAGE_CELLS: Final = (
    "storage",
    "table_columns",
    "source_companions",
    "converter_params",
    "output_digest",
    "started_at",
    "finished_at",
)


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


@pytest.fixture(autouse=True)
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary directory of the test's own, whose content it can count."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    return root


def _scanned(
    root: Path, sequences: tuple[str, ...] = SEQUENCES, src_format: str = COMPANION
) -> Dataset:
    return scanned_read_dataset(root, sequences, src_format=src_format)


def _counts(ds: Dataset, sequences: tuple[str, ...] = SEQUENCES) -> list[int]:
    return [conversion_count(read_raw_file(ds, sequence)) for sequence in sequences]


def _rows(ds: Dataset) -> list[dict[str, str]]:
    return index_records(read_tracks_index(ds))


def _storages(ds: Dataset) -> dict[str, str]:
    return {row["sequence"]: row["storage"] for row in _rows(ds)}


def _variant_files(ds: Dataset) -> list[str]:
    root = ds.get_root("tracks")
    return sorted(
        path.name
        for variant in root.iterdir()
        if variant.is_dir()
        for path in variant.iterdir()
    )


def _read_tables(ds: Dataset) -> dict[tuple[str, str, str], pd.DataFrame]:
    """The table of each row, read through its reference."""
    records = index_records(tracks_rows(ds))
    tables = ds.prepared_tables(row_tables(ds, records))
    found: dict[tuple[str, str, str], pd.DataFrame] = {}
    for record, table in zip(records, tables, strict=True):
        with table.opened() as path:
            key = (record["run_id"], record["group"], record["sequence"])
            found[key] = pd.read_parquet(path)
    return found


def _version(ds: Dataset) -> int:
    declared = declared_manifest_version(ds.manifest_path)
    assert declared is not None
    return declared


def _rescan(ds: Dataset) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=COMPANION,
        group_from_path=lambda _path: "g",
    )


def _assign(
    ds: Dataset, directory: Path, sequence: str, src_format: str, group: str = "g"
) -> None:
    _ = ds.write_tracks_raw_index(
        [TracksRawIndexScope(directory, group, sequence, src_format)],
        patterns=["*.rt"],
    )


# --- the row and the read ---------------------------------------------------------


@pytest.mark.parametrize("src_format", [COMPANION, "read__objects", "read__timed"])
def test_a_measured_row_says_what_the_row_of_a_stored_table_says(
    tmp_path: Path, src_format: str
) -> None:
    stored = _scanned(tmp_path / "stored", src_format=src_format)
    source = _scanned(tmp_path / "source", src_format=src_format)
    assert stored.convert_all_tracks().ok

    assert convert_as_source(source).ok

    def said(ds: Dataset) -> list[dict[str, str]]:
        return [
            {name: cell for name, cell in row.items() if name not in STORAGE_CELLS}
            for row in _rows(ds)
        ]

    assert said(source) == said(stored)
    assert set(_storages(source).values()) == {"source"}
    assert {row["output_digest"] for row in _rows(source)} == {""}
    assert _variant_files(source) == ["params.json"]
    read, kept = _read_tables(source), _read_tables(stored)
    assert read.keys() == kept.keys()
    for key, table in kept.items():
        pd.testing.assert_frame_equal(read[key], table)
    for record in index_records(tracks_rows(source)):
        (stored_record,) = [
            row
            for row in index_records(tracks_rows(stored))
            if row["sequence"] == record["sequence"]
        ]
        (on_read,) = row_tables(source, [record])
        (on_disk,) = row_tables(stored, [stored_record])
        assert on_read.footer() == on_disk.footer()


def test_the_companions_of_a_source_are_recorded(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    _ = companion_of(read_raw_file(ds, "s1")).write_text("2", encoding="utf-8")
    _rescan(ds)

    assert convert_as_source(ds).ok

    (row,) = _rows(ds)
    assert '"name":"s1.rt.scale"' in row["source_companions"]
    assert row["converter_params"] == '{"strict_schema":false}'
    (table,) = _read_tables(ds).values()
    assert table["X"].iloc[0] == 2.0


def test_a_conversion_in_worker_processes_keeps_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_read_converters(monkeypatch, tmp_path / "plugins")
    ds = _scanned(tmp_path / "ds")

    outcome = convert_as_source(
        ds, parallel=ParallelSettings(workers=2, mode="process")
    )

    assert outcome.ok, outcome.failures
    assert set(_storages(ds).values()) == {"source"}
    assert _variant_files(ds) == ["params.json"]


# --- a second conversion ----------------------------------------------------------


def _again_direct(ds: Dataset) -> None:
    assert ds.convert_all_tracks().ok


def _again_as_source(ds: Dataset) -> None:
    assert convert_as_source(ds).ok


def _again_op(ds: Dataset) -> None:
    _ = run_op(ds, "convert-tracks", {"source_format": COMPANION})


def _again_recipe(ds: Dataset) -> None:
    recipe = read_recipe(
        {
            "steps": [
                {
                    "id": "convert",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": COMPANION},
                }
            ]
        }
    )
    _ = run_pipeline(ds, recipe)


@pytest.mark.parametrize(
    "again",
    [_again_direct, _again_as_source, _again_op, _again_recipe],
    ids=["unset", "source", "op", "recipe"],
)
def test_a_second_conversion_converts_nothing(
    tmp_path: Path, again: Callable[[Dataset], None]
) -> None:
    ds = _scanned(tmp_path / "ds")
    # One entry is stored already, and the pass that measures the rest keeps it.
    assert ds.convert_all_tracks(scope=Scope(sequences=["s1"])).ok
    assert convert_as_source(ds).ok
    assert _storages(ds) == {"s1": "", "s2": "source"}
    before = _counts(ds)

    again(ds)

    assert _counts(ds) == before == [1, 1]
    assert _storages(ds) == {"s1": "", "s2": "source"}
    assert [name for name in _variant_files(ds) if name != "params.json"] == [
        "g__s1.parquet"
    ]


def test_overwrite_makes_each_entry_again_in_its_own_storage(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds")
    assert ds.convert_all_tracks(scope=Scope(sequences=["s1"])).ok
    assert convert_as_source(ds).ok

    assert ds.convert_all_tracks(overwrite=True).ok

    assert _storages(ds) == {"s1": "", "s2": "source"}
    assert _counts(ds) == [2, 2]


def test_a_stale_source_row_is_measured_again_and_stays_source(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0, frames=4)
    _rescan(ds)

    _ = run_op(ds, "convert-tracks", {"source_format": COMPANION})

    assert _storages(ds) == {"s1": "source"}
    (table,) = _read_tables(ds).values()
    assert table["X"].iloc[0] == 5.0
    assert _variant_files(ds) == ["params.json"]


def test_an_attempt_publishes_a_measured_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0, frames=4)
    _rescan(ds)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(ds, "convert-tracks", {"source_format": COMPANION}, execution_id=ATTEMPT)

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    (row,) = _rows(ds)
    assert (row["storage"], row["n_rows"]) == ("source", "4")


@pytest.mark.parametrize("second_row", ["another format", "a correction"])
def test_an_entry_with_a_second_raw_row_is_measured_and_read(
    tmp_path: Path, second_row: str
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    directory = ds.base_dir / "second"
    name = "corrected.rev1.rt" if second_row == "a correction" else "s1.rt"
    src_format = COMPANION if second_row == "a correction" else "read__objects"
    _ = write_read_file(directory / name, value=7.0)
    _assign(ds, directory, "s1", src_format)

    outcome = convert_as_source(ds)

    assert outcome.ok, outcome.failures
    assert [row["storage"] for row in _rows(ds)] == ["source", "source"]
    assert len(outcome.variants) == 2
    values = sorted(table["X"].iloc[0] for table in _read_tables(ds).values())
    assert values == [1.0, 7.0]


# --- a source that is not what the raw index records ------------------------------


def _rewrite_source(ds: Dataset) -> None:
    _ = write_read_file(read_raw_file(ds, "s1"), value=9.0, frames=5)


def _add_companion(ds: Dataset) -> None:
    _ = companion_of(read_raw_file(ds, "s1")).write_text("3", encoding="utf-8")


def _change_companion(ds: Dataset) -> None:
    _ = companion_of(read_raw_file(ds, "s1")).write_text("4", encoding="utf-8")


def _remove_companion(ds: Dataset) -> None:
    companion_of(read_raw_file(ds, "s1")).unlink()


_CHANGES: Final[Mapping[str, tuple[bool, Callable[[Dataset], None]]]] = {
    "source": (False, _rewrite_source),
    "added companion": (False, _add_companion),
    "changed companion": (True, _change_companion),
    "removed companion": (True, _remove_companion),
}
"""Whether the file has a companion at the scan, and what changes afterwards."""


@pytest.mark.parametrize("when", ["before the pass", "during the pass"])
@pytest.mark.parametrize("change", list(_CHANGES))
def test_a_file_that_changes_after_the_scan_fails_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, when: str
) -> None:
    has_companion, apply = _CHANGES[change]
    ds = _scanned(tmp_path / "ds")
    if has_companion:
        _ = companion_of(read_raw_file(ds, "s1")).write_text("2", encoding="utf-8")
        _rescan(ds)
    if when == "before the pass":
        apply(ds)
    else:
        convert = CompanionReadConverter.convert

        def converting(
            self: CompanionReadConverter,
            path: Path,
            params: TrackConvertParams,
            hints: EntryHints,
        ) -> pd.DataFrame:
            table = convert(self, path, params, hints)
            if hints.sequence == "s1":
                apply(ds)
            return table

        monkeypatch.setattr(CompanionReadConverter, "convert", converting)
    raw_index = ds.get_root("tracks_raw") / "index.csv"
    recorded = raw_index.read_bytes()
    failures: dict[str, str] = {}

    outcome = convert_as_source(
        ds, on_failure=lambda key, error: failures.update({key: str(error)})
    )

    assert [failure.key for failure in outcome.failures] == [make_entry_key("g", "s1")]
    assert "mosaic scan --kind tracks" in failures[make_entry_key("g", "s1")]
    assert _storages(ds) == {"s2": "source"}
    assert raw_index.read_bytes() == recorded
    assert _variant_files(ds) == ["params.json"]


def test_a_pass_that_is_killed_leaves_no_unmeasured_row_and_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scratch_root: Path
) -> None:
    ds = _scanned(tmp_path / "ds")
    convert = CompanionReadConverter.convert

    def dying(
        self: CompanionReadConverter,
        path: Path,
        params: TrackConvertParams,
        hints: EntryHints,
    ) -> pd.DataFrame:
        if hints.sequence == "s2":
            raise Killed
        return convert(self, path, params, hints)

    with monkeypatch.context() as patched:
        patched.setattr(CompanionReadConverter, "convert", dying)
        with pytest.raises(Killed):
            _ = convert_as_source(ds)

    assert _storages(ds) == {"s1": "source"}
    assert all(row["table_columns"] and row["table_digest"] for row in _rows(ds))
    assert _variant_files(ds) == ["params.json"]
    assert list(scratch_root.iterdir()) == []

    assert convert_as_source(ds).ok
    assert _storages(ds) == {"s1": "source", "s2": "source"}
    assert _counts(ds) == [1, 1]


class _OpaqueParams(TrackConvertParams):
    """A throughput setting that JSON has no form for."""

    handle: Annotated[object, HASH_EXCLUDE] = Field(default_factory=object)


class _OpaqueConverter(CompanionReadConverter):
    src_format: ClassVar[str] = "read__opaque"
    Params: ClassVar[type[TrackConvertParams]] = _OpaqueParams


def test_a_param_that_json_cannot_hold_fails_its_entry_alone(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    directory = ds.base_dir / "opaque"
    _ = write_read_file(directory / "o1.rt")
    _assign(ds, directory, "o1", _OpaqueConverter.src_format)
    _ = register_track_converter(_OpaqueConverter)
    try:
        outcome = convert_as_source(ds)
    finally:
        _ = TRACK_CONVERTERS.pop(_OpaqueConverter.src_format)

    assert [failure.key for failure in outcome.failures] == [make_entry_key("g", "o1")]
    assert _storages(ds) == {"s1": "source"}


# --- what reads and writes a source row -------------------------------------------


def test_load_tracks_reads_a_source_row_and_convert_one_track_stores_it(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    assert convert_as_source(ds).ok

    table = ds.load_tracks("g", "s1")

    assert list(table["X"])[0] == 1.0
    assert _storages(ds) == {"s1": "source"}
    assert _variant_files(ds) == ["params.json"]

    raw = pd.read_csv(ds.get_root("tracks_raw") / "index.csv").iloc[0]
    path = ds.convert_one_track(raw)

    assert _storages(ds) == {"s1": ""}
    pd.testing.assert_frame_equal(pd.read_parquet(path), table)


@pytest.mark.parametrize("store", [None, "table"], ids=["unset", "table"])
def test_a_linking_dataset_stores_a_linked_source_row_when_asked(
    tmp_path: Path, store: str | None
) -> None:
    library = _scanned(tmp_path / "library")
    assert convert_as_source(library).ok
    ds = make_dataset((tmp_path / "reader").resolve())
    _ = ds.add_link(
        DatasetLink(id="lib", path=str(library.base_dir), provides=("tracks",))
    )
    _ = ds.adopt_raw_rows(library)

    assert convert_as_source(ds, store="table" if store else None).ok

    own = _storages(ds)
    assert own == ({"s1": "", "s2": ""} if store else {})
    assert _counts(library) == ([2, 2] if store else [1, 1])


def test_a_merged_stored_table_is_kept_by_a_request_that_asks_for_no_storage(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    assert ds.convert_all_tracks(merge_per_sequence=True).ok

    with pytest.raises(SourceConversionRefused, match="'g:s1'"):
        _ = convert_as_source(ds, merge_per_sequence=True)
    assert ds.convert_all_tracks(merge_per_sequence=True).ok

    assert _storages(ds) == {"s1": ""}
    assert _counts(ds, ("s1",)) == [1]


# --- the manifest version ---------------------------------------------------------


def test_the_manifest_is_raised_before_the_first_entry_is_converted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    seen: list[int] = []
    convert = CompanionReadConverter.convert

    def watching(
        self: CompanionReadConverter,
        path: Path,
        params: TrackConvertParams,
        hints: EntryHints,
    ) -> pd.DataFrame:
        seen.append(_version(ds))
        return convert(self, path, params, hints)

    monkeypatch.setattr(CompanionReadConverter, "convert", watching)

    assert convert_as_source(ds).ok

    assert seen == [SOURCE_TRACKS_MANIFEST_VERSION]


def test_the_manifest_stays_when_no_entry_is_or_will_be_source(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds")
    assert ds.convert_all_tracks().ok

    assert convert_as_source(ds).ok

    assert _version(ds) < SOURCE_TRACKS_MANIFEST_VERSION


def test_a_conversion_over_source_rows_raises_a_manifest_that_lost_the_version(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    as_source_rows(ds)
    assert _version(ds) < SOURCE_TRACKS_MANIFEST_VERSION

    assert ds.convert_all_tracks().ok

    assert _version(ds) == SOURCE_TRACKS_MANIFEST_VERSION


# --- an enumerable format ----------------------------------------------------------


def _enumerable(
    root: Path,
    *,
    src_format: str = "read__listed",
    sequences: tuple[str, ...] = (),
    group: str = "",
    named: bool = True,
) -> Dataset:
    """One raw file ``s1.rt``, its raw row naming ``s1`` or no sequence."""
    ds = make_dataset(root.resolve())
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=sequences, group=group)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=src_format,
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=not named,
    )
    return ds


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_file_of_one_sequence_is_measured_and_read(
    tmp_path: Path, named: bool
) -> None:
    ds = _enumerable(tmp_path / "ds", named=named)

    assert convert_as_source(ds).ok

    assert _storages(ds) == {"s1": "source"}
    (table,) = _read_tables(ds).values()
    assert list(table["X"]) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("named", "scope"),
    [
        (False, None),
        (False, Scope(sequences=["s1"])),
        (True, None),
    ],
    ids=["unnamed", "scoped", "named"],
)
def test_a_file_of_several_sequences_is_refused_whole(
    tmp_path: Path, named: bool, scope: Scope | None
) -> None:
    ds = _enumerable(tmp_path / "ds", sequences=("s1", "s2"), named=named)
    other = ds.base_dir / "other"
    _ = write_read_file(other / "o1.rt")
    _assign(ds, other, "o1", COMPANION)

    with pytest.raises(ValueError, match='store: "table"') as refused:
        _ = convert_as_source(ds, scope=scope)

    assert str(read_raw_file(ds, "s1")) in str(refused.value)
    assert _rows(ds) == []
    assert _variant_files(ds) in ([], ["params.json"])
    assert _version(ds) < SOURCE_TRACKS_MANIFEST_VERSION
    assert conversion_count(read_raw_file(ds, "s1")) == 0
    assert conversion_count(other / "o1.rt") == 0


def test_a_source_row_is_not_made_again_from_a_file_that_gained_a_sequence(
    tmp_path: Path,
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("s1", "s2"), value=2.0)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format="read__listed",
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=True,
    )

    with pytest.raises(ValueError, match='store: "table"'):
        _ = ds.convert_all_tracks()

    assert _storages(ds) == {"s1": "source"}
    assert _variant_files(ds) == ["params.json"]


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_listing_that_raises_fails_its_file_alone(
    tmp_path: Path, named: bool
) -> None:
    ds = _enumerable(tmp_path / "ds", src_format="read__unlistable", named=named)
    other = ds.base_dir / "other"
    _ = write_read_file(other / "o1.rt")
    _assign(ds, other, "o1", COMPANION)
    failures: dict[str, str] = {}

    outcome = convert_as_source(
        ds, on_failure=lambda key, error: failures.update({key: str(error)})
    )

    key = make_entry_key("g", "s1") if named else "raw/s1.rt"
    assert list(failures) == [key]
    assert "records no list of sequences" in failures[key]
    assert outcome.failed == 1
    assert _storages(ds) == {"o1": "source"}
    assert conversion_count(read_raw_file(ds, "s1")) == 0


def test_a_done_entry_does_not_fail_for_a_listing_that_raises(tmp_path: Path) -> None:
    ds = _enumerable(tmp_path / "ds", src_format="read__unlistable")
    assert ds.convert_all_tracks().ok

    outcome = convert_as_source(ds)

    assert outcome.ok, outcome.failures
    assert _storages(ds) == {"s1": ""}


def test_a_file_that_records_another_group_is_measured_and_read(
    tmp_path: Path,
) -> None:
    ds = _enumerable(tmp_path / "ds", group="inside")

    assert convert_as_source(ds).ok

    assert conversion_count(read_raw_file(ds, "s1")) == 2
    (table,) = _read_tables(ds).values()
    assert list(table["group"]) == ["g"] * 3


@pytest.mark.parametrize("failure", ["other values", "a second conversion that raises"])
def test_an_entry_that_no_read_could_convert_is_not_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    src_format = "read__group_valued" if failure == "other values" else "read__listed"
    ds = _enumerable(tmp_path / "ds", src_format=src_format, group="inside")
    if failure != "other values":
        convert = ListedConverter.convert

        def refusing(
            self: ListedConverter,
            path: Path,
            params: TrackConvertParams,
            hints: EntryHints,
        ) -> pd.DataFrame:
            if hints.group == "inside":
                raise ValueError("this group is refused")
            return convert(self, path, params, hints)

        monkeypatch.setattr(ListedConverter, "convert", refusing)

    outcome = convert_as_source(ds)

    assert [found.key for found in outcome.failures] == [make_entry_key("g", "s1")]
    assert 'store: "table"' in outcome.failures[0].error
    assert _rows(ds) == []
    assert _variant_files(ds) == ["params.json"]


def test_a_conversion_in_worker_processes_fails_a_changed_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scratch_root: Path
) -> None:
    install_read_converters(monkeypatch, tmp_path / "plugins")
    ds = _scanned(tmp_path / "ds")
    _rewrite_source(ds)

    outcome = convert_as_source(
        ds, parallel=ParallelSettings(workers=2, mode="process")
    )

    assert [failure.key for failure in outcome.failures] == [make_entry_key("g", "s1")]
    assert _storages(ds) == {"s2": "source"}
    assert list(scratch_root.iterdir()) == []


def test_an_attempt_raises_the_manifest_before_its_first_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    seen: list[int] = []
    convert = CompanionReadConverter.convert

    def watching(
        self: CompanionReadConverter,
        path: Path,
        params: TrackConvertParams,
        hints: EntryHints,
    ) -> pd.DataFrame:
        seen.append(_version(ds))
        return convert(self, path, params, hints)

    monkeypatch.setattr(CompanionReadConverter, "convert", watching)
    convert_every_call_as_source(monkeypatch)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(ds, "convert-tracks", {"source_format": COMPANION}, execution_id=ATTEMPT)

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert seen == [SOURCE_TRACKS_MANIFEST_VERSION]
    assert _storages(ds) == {"s1": "source"}


# --- the bounds that a measured table is checked against --------------------------


class _ListedTimedConverter(ListedConverter):
    """A :class:`ListedConverter` that times its rows from the entry's media."""

    src_format: ClassVar[str] = "read__listed_timed"
    Params: ClassVar[type[TrackConvertParams]] = TimedTrackConvertParams

    @override
    def convert(
        self, path: Path, params: TrackConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        table = super().convert(path, params, hints)
        table["time"] = table["frame"] / (hints.fps or 10.0)
        return table


def _with_media_of_a_group(tmp_path: Path, src_format: str, start: int) -> Dataset:
    """A file that names no sequence, its media indexed under a group of its own.

    A blank group matches the media of any group by the sequence.
    """
    ds = make_dataset((tmp_path / "ds").resolve())
    write_media_index(ds, [MediaClip(sequence="s1", group="m", video_uuid="u")])
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("s1",), start=start)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=src_format,
        group_from_path=lambda _path: "",
        multi_sequences_per_file=True,
    )
    return ds


def test_the_media_of_a_measured_entry_is_not_that_of_a_stored_table(
    tmp_path: Path,
) -> None:
    _ = register_track_converter(_ListedTimedConverter)
    try:
        ds = make_dataset((tmp_path / "ds").resolve())
        write_media_index(ds, [MediaClip(sequence="s1", group="m", video_uuid="u")])
        # One sequence in two files of two formats, and the second file holds
        # frames that the media does not.
        for name, src_format, start in (
            ("measured", "read__listed", 0),
            ("stored", "read__listed_timed", 500),
        ):
            raw = ds.base_dir / name / "s1.rt"
            _ = write_read_file(raw, sequences=("s1",), start=start)
            _ = ds.index_tracks_raw(
                [raw.parent],
                patterns=["*.rt"],
                src_format=src_format,
                group_from_path=lambda _path: "",
                multi_sequences_per_file=True,
            )
        assert ds.convert_all_tracks(source_format="read__listed_timed").ok
        assert convert_as_source(ds, source_format="read__listed").ok
        alone = {(row["producer"], row["storage"]): row for row in _rows(ds)}

        outcome = ds.convert_all_tracks(overwrite=True)
    finally:
        _ = TRACK_CONVERTERS.pop(_ListedTimedConverter.src_format)

    assert outcome.ok, outcome.failures
    together = {(row["producer"], row["storage"]): row for row in _rows(ds)}
    assert together.keys() == alone.keys()
    for key, row in together.items():
        for column in ("table_digest", "n_rows", "consumed_media_composition"):
            assert row[column] == alone[key][column], (key, column)


def test_a_conversion_names_the_command_that_drops_an_abandoned_source_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    _write_listed(ds, "t1", 5.0)
    _ = capsys.readouterr()

    assert convert_as_source(ds).ok

    err = capsys.readouterr().err
    # A row that keeps no table has no file to delete.
    assert "delete_files" not in err
    assert "cannot be read without that file" in err
    assert run_drop_commands(err) == 1
    assert [row["sequence"] for row in _rows(ds)] == ["t1"]


def _two_files_one_renamed(root: Path) -> Dataset:
    """Two files that name no sequence, measured, the first then listing ``t1``.

    The row of ``s1`` is then claimed by no raw source.
    """
    ds = make_dataset(root.resolve())
    for name in ("s1", "s2"):
        _ = write_read_file(read_raw_file(ds, name), sequences=(name,))
    _rescan_unnamed(ds)
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("t1",), value=5.0)
    _rescan_unnamed(ds)
    return ds


def _garble(path: Path) -> None:
    _ = path.write_text("not a table", encoding="utf-8")


@pytest.mark.parametrize("spoil", [_garble, Path.unlink], ids=["listing", "absent"])
def test_no_entry_is_reported_while_a_file_cannot_be_listed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    spoil: Callable[[Path], None],
) -> None:
    ds = _two_files_one_renamed(tmp_path / "ds")
    spoil(read_raw_file(ds, "s2"))
    _ = capsys.readouterr()

    outcome = convert_as_source(ds)

    assert not outcome.ok
    err = capsys.readouterr().err
    assert "are not reported" in err
    assert "s2.rt" in err
    assert "drop_entries" not in err
    assert "('g', 's1')" not in err


def test_a_named_file_that_fails_leaves_the_others_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _two_files_one_renamed(tmp_path / "ds")
    other = ds.base_dir / "other" / "s3.rt"
    _garble(write_read_file(other))
    _ = ds.index_tracks_raw(
        [other.parent],
        patterns=["*.rt"],
        src_format="read__companion",
        group_from_path=lambda _path: "g",
    )
    _ = capsys.readouterr()

    outcome = convert_as_source(ds)

    assert [failure.entry for failure in outcome.failures] == [("g", "s3")]
    assert run_drop_commands(capsys.readouterr().err) == 1
    assert [row["sequence"] for row in _rows(ds)] == ["s2", "t1"]


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_an_unlabelled_table_waits_for_the_files_that_a_call_leaves_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], named: bool
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    for name, src_format in (("one", "read__companion"), ("two", "read__listed")):
        raw = ds.base_dir / name / f"{name}.rt"
        _ = write_read_file(raw, sequences=(name,))
        _ = ds.index_tracks_raw(
            [raw.parent],
            patterns=["*.rt"],
            src_format=src_format,
            group_from_path=lambda _path: "g",
            multi_sequences_per_file=src_format == "read__listed" and not named,
        )
    # An unlabelled table is of any format, so also of the file that is left out.
    table = ds.get_root("tracks") / "old.parquet"
    pd.DataFrame({"frame": [0]}).to_parquet(table)
    write_tracks_row(
        ds,
        run_id="",
        group="g",
        sequence="elsewhere",
        out_path=table,
        producer="",
        std_format="trex_v1",
        n_rows=1,
        carries_tracklets=None,
        camera="",
    )
    _ = capsys.readouterr()

    assert ds.convert_all_tracks(source_format="read__companion").ok

    assert ("elsewhere" in capsys.readouterr().err) is named


def test_a_table_outside_the_media_that_a_read_matches_is_not_measured(
    tmp_path: Path,
) -> None:
    ds = _with_media_of_a_group(tmp_path, "read__listed", start=500)

    outcome = convert_as_source(ds)

    assert [failure.key for failure in outcome.failures] == [make_entry_key("", "s1")]
    assert _rows(ds) == []


@pytest.mark.parametrize("src_format", ["read__listed", "read__listed_timed"])
def test_a_table_inside_the_media_that_a_read_matches_is_measured_and_read(
    tmp_path: Path, src_format: str
) -> None:
    _ = register_track_converter(_ListedTimedConverter)
    try:
        ds = _with_media_of_a_group(tmp_path, src_format, start=0)

        assert convert_as_source(ds).ok
        table = ds.load_tracks("", "s1")
        assert ds.convert_all_tracks().ok
    finally:
        _ = TRACK_CONVERTERS.pop(_ListedTimedConverter.src_format)

    assert len(table) == 3
    assert conversion_count(read_raw_file(ds, "s1")) == 2


# --- a scope and a file of several sequences --------------------------------------


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_file_of_several_sequences_that_a_scope_leaves_out_is_not_refused(
    tmp_path: Path, named: bool
) -> None:
    ds = _enumerable(tmp_path / "ds", sequences=("s1", "s2"), named=named)
    other = ds.base_dir / "other"
    _ = write_read_file(other / "o1.rt")
    _assign(ds, other, "o1", COMPANION)

    outcome = convert_as_source(ds, scope=Scope(sequences=["o1"]))

    assert outcome.ok, outcome.failures
    assert _storages(ds) == {"o1": "source"}


# --- a source row of a file that names no sequence --------------------------------


class _ListedCompanionConverter(ListedConverter):
    """A :class:`ListedConverter` that reads the companion beside its file."""

    src_format: ClassVar[str] = "read__listed_companion"

    @override
    def companion_files(self, path: Path) -> tuple[Path, ...]:
        return tuple(file for file in (companion_of(path),) if file.exists())


@pytest.fixture
def listed_companion() -> Generator[str]:
    _ = register_track_converter(_ListedCompanionConverter)
    try:
        yield _ListedCompanionConverter.src_format
    finally:
        _ = TRACK_CONVERTERS.pop(_ListedCompanionConverter.src_format)


def _rescan_unnamed(
    ds: Dataset, src_format: str = "read__listed", *, compute_md5: bool = True
) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=src_format,
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=True,
        compute_md5=compute_md5,
    )


def _convert_listed(ds: Dataset) -> None:
    assert ds.convert_all_tracks().ok


def _run_listed_recipe(ds: Dataset) -> None:
    recipe = read_recipe(
        {
            "steps": [
                {
                    "id": "convert",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": "read__listed"},
                }
            ]
        }
    )
    _ = run_pipeline(ds, recipe)


def _convert_the_one_file(ds: Dataset) -> None:
    raw = load_tracks_raw_index_frame(ds.get_root("tracks_raw") / "index.csv").iloc[0]
    outcome = ds.convert_track_file(raw, {}, overwrite=False)
    assert outcome.failure is None
    assert [found.row.sequence for found in outcome.tables] in ([], ["s1"])


@pytest.mark.parametrize(
    "again", [_convert_listed, _run_listed_recipe], ids=["plain", "recipe"]
)
def test_a_changed_file_that_names_no_sequence_is_measured_once_more(
    tmp_path: Path, again: Callable[[Dataset], None]
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0)
    _rescan_unnamed(ds)

    again(ds)
    again(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 2
    assert _storages(ds) == {"s1": "source"}
    (table,) = _read_tables(ds).values()
    assert table["X"].iloc[0] == 5.0


@pytest.mark.parametrize("changed", [True, False], ids=["changed", "unchanged"])
def test_one_file_converted_alone_judges_its_source_row(
    tmp_path: Path, changed: bool
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    if changed:
        _ = write_read_file(read_raw_file(ds, "s1"), value=5.0)
        _rescan_unnamed(ds)

    _convert_the_one_file(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 1 + changed


def test_a_changed_companion_of_a_file_that_names_no_sequence_is_measured(
    tmp_path: Path, listed_companion: str
) -> None:
    ds = _enumerable(tmp_path / "ds", src_format=listed_companion, named=False)
    companion = companion_of(read_raw_file(ds, "s1"))
    _ = companion.write_text("2", encoding="utf-8")
    _rescan_unnamed(ds, listed_companion)
    assert convert_as_source(ds).ok
    before = _rows(ds)[0]["source_companions"]
    _ = companion.write_text("30", encoding="utf-8")
    _rescan_unnamed(ds, listed_companion)

    _convert_listed(ds)
    _convert_listed(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 2
    assert _rows(ds)[0]["source_companions"] != before


def test_a_stored_table_of_a_changed_unnamed_file_stays_current(
    tmp_path: Path,
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    _convert_listed(ds)
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0)
    _rescan_unnamed(ds)

    _convert_listed(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 1


def test_a_blank_raw_digest_proves_nothing(tmp_path: Path) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    (row,) = _rows(ds)
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0)
    _rescan_unnamed(ds, compute_md5=False)

    facts = ds.conversion_facts({row["run_id"]}, bounded_listed=False)

    assert facts.is_current(row["run_id"], "g", "s1")


def test_an_attempt_judges_a_source_row_by_the_digests_it_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=5.0)
    _rescan_unnamed(ds, compute_md5=False)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds, "convert-tracks", {"source_format": "read__listed"}, execution_id=ATTEMPT
    )

    assert conversion_count(read_raw_file(ds, "s1")) == 2


def test_a_file_that_no_entry_needs_is_not_listed(tmp_path: Path) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    _convert_listed(ds)

    def listings() -> int:
        counter = read_raw_file(ds, "s1").with_name("s1.rt.listings")
        return len(counter.read_text(encoding="utf-8").splitlines())

    def listed_by_a_conversion() -> int:
        before = listings()
        _convert_listed(ds)
        return listings() - before

    without_source_rows = listed_by_a_conversion()
    other = ds.base_dir / "other"
    _ = write_read_file(other / "o1.rt")
    _ = ds.write_tracks_raw_index(
        [TracksRawIndexScope(other, "g", "o1", "read__listed")], patterns=["*.rt"]
    )
    assert convert_as_source(ds, scope=Scope(sequences=["o1"])).ok
    assert _storages(ds) == {"s1": "", "o1": "source"}

    # Every source row is done, so no entry of the unnamed file can be measured.
    assert listed_by_a_conversion() == without_source_rows


def test_a_pending_source_row_of_another_variant_lists_no_file(
    tmp_path: Path,
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    _convert_listed(ds)
    counter = read_raw_file(ds, "s1").with_name("s1.rt.listings")

    def listed_by_a_conversion() -> int:
        before = len(counter.read_text(encoding="utf-8").splitlines())
        _convert_listed(ds)
        return len(counter.read_text(encoding="utf-8").splitlines()) - before

    without_source_rows = listed_by_a_conversion()
    other = ds.base_dir / "other"
    _ = write_read_file(other / "o1.rt")
    _assign(ds, other, "o1", COMPANION)
    assert convert_as_source(ds, scope=Scope(sequences=["o1"])).ok
    _ = write_read_file(other / "o1.rt", value=5.0)
    _assign(ds, other, "o1", COMPANION)

    # The row to measure is of another variant than the unnamed file's.
    assert listed_by_a_conversion() == without_source_rows
    assert conversion_count(other / "o1.rt") == 2


# --- a source row that its file no longer names -----------------------------------


def _write_listed(ds: Dataset, sequence: str, value: float, group: str = "g") -> None:
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=(sequence,), value=value)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format="read__listed",
        group_from_path=lambda _path: group,
        multi_sequences_per_file=True,
    )


@pytest.mark.parametrize(
    ("sequence", "group"), [("t1", "g"), ("s1", "h")], ids=["renamed", "regrouped"]
)
def test_a_file_that_names_another_entry_is_converted_once_by_a_recipe(
    tmp_path: Path, sequence: str, group: str
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    assert convert_as_source(ds).ok
    _write_listed(ds, sequence, 5.0, group)

    for _ in range(3):
        _run_listed_recipe(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 2
    assert {(row["group"], row["sequence"]) for row in _rows(ds)} == {
        ("g", "s1"),
        (group, sequence),
    }


@pytest.mark.parametrize("last", ["s1", "t1"], ids=["same entry", "another entry"])
def test_an_older_stored_row_does_not_hold_a_file_with_a_stale_source_row(
    tmp_path: Path, last: str
) -> None:
    ds = _enumerable(tmp_path / "ds", named=False)
    _write_listed(ds, "s0", 1.0)
    _convert_listed(ds)
    _write_listed(ds, "s1", 2.0)
    assert convert_as_source(ds).ok
    assert _storages(ds) == {"s0": "", "s1": "source"}
    _write_listed(ds, last, 3.0)

    for _ in range(3):
        _run_listed_recipe(ds)

    assert conversion_count(read_raw_file(ds, "s1")) == 3


def test_a_read_that_media_indexed_since_has_changed_names_the_media_index(
    tmp_path: Path,
) -> None:
    _ = register_track_converter(_ListedTimedConverter)
    try:
        ds = make_dataset((tmp_path / "ds").resolve())
        _ = write_read_file(read_raw_file(ds, "s1"))
        _ = ds.index_tracks_raw(
            [ds.base_dir / "raw"],
            patterns=["*.rt"],
            src_format="read__listed_timed",
            group_from_path=lambda _path: "",
            multi_sequences_per_file=True,
        )
        assert convert_as_source(ds).ok
        write_media_index(ds, [MediaClip(sequence="s1", group="m", video_uuid="u")])

        with pytest.raises(SourceReadFailed, match="media index"):
            _ = ds.load_tracks("", "s1")
    finally:
        _ = TRACK_CONVERTERS.pop(_ListedTimedConverter.src_format)


def test_the_media_of_the_listed_entries_is_read_once_for_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    for sequence in ("s1", "s2", "s3"):
        _ = write_read_file(read_raw_file(ds, sequence))
    _rescan_unnamed(ds)
    reads = count_media_reads(monkeypatch)

    assert convert_as_source(ds).ok

    # The read of the facts, which holds no media here, and one for the three.
    assert reads == [0, 3]


# --- refused before any work ------------------------------------------------------


def _raw_index(ds: Dataset) -> str:
    return (ds.get_root("tracks_raw") / "index.csv").read_text(encoding="utf-8")


def _without_digests(ds: Dataset) -> str:
    """Blank the digests of the raw index, which a conversion fills."""
    index = ds.get_root("tracks_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.assign(md5="").to_csv(index, index=False)
    return _raw_index(ds)


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_refused_request_for_no_table_leaves_the_raw_index_as_it_was(
    tmp_path: Path, named: bool
) -> None:
    ds = _enumerable(tmp_path / "ds", sequences=("s1", "s2"), named=named)
    before = _without_digests(ds)

    with pytest.raises(SourceConversionRefused, match="several sequences"):
        _ = convert_as_source(ds)

    assert _raw_index(ds) == before


def test_a_request_for_no_table_refuses_a_merge_before_any_work(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds")
    before = _without_digests(ds)

    with pytest.raises(SourceConversionRefused, match='store: "table"') as refused:
        _ = convert_as_source(ds, merge_per_sequence=True)

    assert "'g:s1'" in str(refused.value) and "'g:s2'" in str(refused.value)
    assert _raw_index(ds) == before
    assert _rows(ds) == []
    assert _version(ds) < SOURCE_TRACKS_MANIFEST_VERSION
    assert _counts(ds) == [0, 0]


def test_a_merge_over_a_stale_source_row_is_refused_whole(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds", ("s1", "s2"))
    assert convert_as_source(ds, scope=Scope(sequences=["s1"])).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=9.0)
    _rescan(ds)
    before = _rows(ds)
    version = _version(ds)

    with pytest.raises(SourceConversionRefused, match="'g:s1'") as refused:
        _ = ds.convert_all_tracks(merge_per_sequence=True)

    assert "'g:s2'" not in str(refused.value)
    assert _rows(ds) == before
    assert _version(ds) == version
    assert _variant_files(ds) == ["params.json"]
    assert _counts(ds, ("s2",)) == [0]


def test_a_merge_over_a_current_source_row_runs(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds", ("s1", "s2"))
    assert convert_as_source(ds, scope=Scope(sequences=["s1"])).ok

    assert ds.convert_all_tracks(merge_per_sequence=True).ok

    assert _storages(ds) == {"s1": "source", "s2": ""}
