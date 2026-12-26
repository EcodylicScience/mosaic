"""The file of a stored table that a ``source`` row replaces.

A conversion that keeps no table over a stored row writes the new row and then
removes the old file, once, at the end of the run. It removes that file alone,
and only where nothing says that it is still wanted: the file is the one that
this conversion would write, the row says ``source``, the file is the one that
was there before the conversion, its bytes are those that the old row records,
no other row names it and the dataset has no uncommitted rows. A file that
cannot be examined stays, and the conversion does not fail for it.

Dropping entries with their files deletes no file outside the tracks root.
"""

from __future__ import annotations

import functools
import os
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    write_index_file,
)
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.parallelism import ParallelMode, ParallelSettings
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.source_cells import TrackStorage
from mosaic.core.pipeline.staged_tables import TableCommitter
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.core.schema import TrackSchemaError
from mosaic.core.scope import Scope
from mosaic.core.track_converter import EntryHints, TrackConvertParams
from tests.helpers import (
    needs_refusal,
    refused_directory,
    CompanionReadConverter,
    Killed,
    ReceivedRowsFeature,
    commit,
    convert_as_source,
    converted_read_dataset,
    execution_id,
    in_a_batch,
    install_read_converters,
    make_dataset,
    read_raw_file,
    registered_read_converters,
    write_read_file,
)

COMPANION: Final = "read__companion"
SEQUENCES: Final = ("s1", "s2")
ATTEMPT: Final = execution_id(71)
OTHER: Final = execution_id(72)
SPLIT: Final = f"{ATTEMPT}.s"
DIGEST: Final = "mosaic.core.dataset.file_digest"
STAMP: Final = "mosaic.core.dataset.file_stamp"


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


@pytest.fixture(autouse=True)
def no_held_records(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    forget_pending()
    yield
    forget_pending()


def _stored(root: Path, sequences: tuple[str, ...] = SEQUENCES) -> Dataset:
    return converted_read_dataset(root, sequences, src_format=COMPANION)


def _rescan(ds: Dataset) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=COMPANION,
        group_from_path=lambda _path: "g",
    )


def _change(ds: Dataset, *sequences: str, value: float = 5.0) -> None:
    """Rewrite the raw file of each of *sequences*, so that its table is stale."""
    for sequence in sequences:
        _ = write_read_file(read_raw_file(ds, sequence), value=value, frames=12)
    _rescan(ds)


def _rows(ds: Dataset) -> dict[str, dict[str, str]]:
    frame = read_tracks_index(ds)
    return {
        str(row["sequence"]): {str(name): str(cell) for name, cell in row.items()}
        for _, row in frame.iterrows()
    }


def _storages(ds: Dataset) -> dict[str, str]:
    return {sequence: row["storage"] for sequence, row in _rows(ds).items()}


def _tables(ds: Dataset) -> dict[str, Path]:
    """Where the table of each row is, or would be."""
    return {
        sequence: ds.resolve_path(row["abs_path"])
        for sequence, row in _rows(ds).items()
    }


def _set_cell(ds: Dataset, sequence: str, column: str, value: str) -> None:
    def build(base: pd.DataFrame) -> IndexBuild[None]:
        frame = base.copy()
        frame.loc[frame["sequence"] == sequence, column] = value
        return IndexBuild(frame=frame, value=None)

    _ = write_index_file(tracks_index_path(ds), build, dataset_dir=ds.base_dir)


def _count_digests(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The files whose digest the removal reads, in the order it reads them."""
    read: list[Path] = []

    def counted(path: Path) -> str:
        read.append(path)
        return file_digest(path)

    monkeypatch.setattr(DIGEST, counted)
    return read


def _while_converting(
    monkeypatch: pytest.MonkeyPatch, step: Callable[[Path], None]
) -> None:
    """Run *step* on the raw file as each conversion starts to read it."""
    convert = CompanionReadConverter.convert

    def converting(
        self: CompanionReadConverter,
        path: Path,
        params: TrackConvertParams,
        hints: EntryHints,
    ) -> pd.DataFrame:
        step(path)
        return convert(self, path, params, hints)

    monkeypatch.setattr(CompanionReadConverter, "convert", converting)


REMOVAL = (
    "No later conversion removes them by itself. To remove them, convert their "
    'entries twice: with store "table", then with store "source" and overwrite '
    "(mosaic convert-tracks: `--store table`, then `--store source --overwrite`)."
)
"""What a line about replaced tables that stay says of removing them."""


def _run_op(ds: Dataset, attempt: str, store: TrackStorage | None = None) -> None:
    params = {"source_format": COMPANION, "store": store}
    _ = run_op(ds, "convert-tracks", params, execution_id=attempt)


def _leave_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()


# --- the file that goes -----------------------------------------------------------


@pytest.mark.parametrize("mode", [None, "thread", "process"])
def test_a_stale_stored_table_that_is_measured_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ParallelMode | None
) -> None:
    if mode == "process":
        install_read_converters(monkeypatch, tmp_path / "plugins")
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _change(ds, "s1")
    read = _count_digests(monkeypatch)

    outcome = convert_as_source(
        ds,
        parallel=None if mode is None else ParallelSettings(workers=2, mode=mode),
    )

    assert outcome.ok, outcome.failures
    assert _storages(ds) == {"s1": "source", "s2": ""}
    assert not tables["s1"].exists()
    assert tables["s2"].is_file()
    assert read == [tables["s1"]]


def test_overwrite_replaces_a_current_stored_table(tmp_path: Path) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)

    assert convert_as_source(ds, overwrite=True).ok

    assert set(_storages(ds).values()) == {"source"}
    assert not any(table.exists() for table in tables.values())


def test_a_current_stored_table_keeps_its_file_and_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    rows, tables = _rows(ds), _tables(ds)
    read = _count_digests(monkeypatch)

    assert convert_as_source(ds).ok

    assert _rows(ds) == rows
    assert all(table.is_file() for table in tables.values())
    assert read == []


def test_a_conversion_that_replaces_nothing_reads_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    assert convert_as_source(ds, overwrite=True).ok
    _change(ds, "s1")
    read = _count_digests(monkeypatch)

    assert convert_as_source(ds).ok
    assert convert_as_source(ds, store="table").ok
    _change(ds, "s2")
    assert ds.convert_all_tracks().ok

    assert read == []


# --- the file that stays ----------------------------------------------------------


def test_a_row_without_an_output_digest_keeps_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _set_cell(ds, "s1", "output_digest", "")
    _change(ds, "s1")
    read = _count_digests(monkeypatch)

    assert convert_as_source(ds).ok

    assert _storages(ds)["s1"] == "source"
    assert tables["s1"].is_file()
    assert read == []


def test_a_file_whose_bytes_the_row_does_not_record_stays(tmp_path: Path) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    with table.open("ab") as handle:
        _ = handle.write(b"another writer's table")
    _change(ds, "s1")

    assert convert_as_source(ds).ok

    assert _storages(ds)["s1"] == "source"
    assert table.is_file()


def _another_file_of_the_same_bytes(table: Path) -> None:
    """Put a new file of the same bytes and times in the place of *table*."""
    before = table.stat()
    copy = table.with_name("copy.tmp")
    _ = shutil.copyfile(table, copy)
    os.replace(copy, table)
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))


def _another_time(table: Path) -> None:
    before = table.stat()
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))


def _another_size(table: Path) -> None:
    before = table.stat()
    with table.open("ab") as handle:
        _ = handle.write(b"more")
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize(
    "change", [_another_file_of_the_same_bytes, _another_time, _another_size]
)
def test_a_file_that_is_not_the_one_that_was_noted_stays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], None],
) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    _change(ds, "s1")

    def digest_then_change(path: Path) -> str:
        found = file_digest(path)
        change(path)
        return found

    monkeypatch.setattr(DIGEST, digest_then_change)

    assert convert_as_source(ds).ok

    assert _storages(ds)["s1"] == "source"
    assert table.is_file()


def test_the_file_is_noted_before_the_conversion_reads_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    _change(ds, "s1")
    _while_converting(monkeypatch, lambda _path: _another_file_of_the_same_bytes(table))

    assert convert_as_source(ds).ok

    assert table.is_file()


def test_a_file_that_another_row_names_stays(tmp_path: Path) -> None:
    """Another spelling of the file, as one entry renamed in letter case has."""
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    tables["s2"].unlink()
    os.link(tables["s1"], tables["s2"])
    _change(ds, "s1")

    assert convert_as_source(ds, scope=Scope(sequences=["s1"])).ok

    assert _storages(ds) == {"s1": "source", "s2": ""}
    assert tables["s1"].is_file()


@pytest.mark.parametrize("shared", [False, True], ids=["apart", "shared-directory"])
def test_a_linked_row_keeps_its_file(tmp_path: Path, shared: bool) -> None:
    """Also where this dataset would write its table at the linked one's path."""
    library = _stored(tmp_path / "library")
    tables = _tables(library)
    ds = make_dataset((tmp_path / "reader").resolve())
    _ = ds.add_link(
        DatasetLink(id="lib", path=str(library.base_dir), provides=("tracks",))
    )
    _ = ds.adopt_raw_rows(library)
    if shared:
        directory = tables["s1"].parent
        ds.get_root("tracks").mkdir(parents=True, exist_ok=True)
        (ds.get_root("tracks") / directory.name).symlink_to(directory)

    assert convert_as_source(ds, overwrite=True).ok

    assert set(_storages(ds).values()) == {"source"}
    assert all(table.is_file() for table in tables.values())
    assert set(_storages(library).values()) == {""}


def test_a_failed_entry_keeps_its_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)

    def failing(path: Path) -> None:
        if path.stem == "s1":
            msg = "unreadable"
            raise ValueError(msg)

    _while_converting(monkeypatch, failing)

    outcome = convert_as_source(ds, overwrite=True)

    assert outcome.failed == 1
    assert _storages(ds) == {"s1": "", "s2": "source"}
    assert tables["s1"].is_file()
    assert not tables["s2"].exists()


def _refused(*_args: object, **_kwargs: object) -> str:
    msg = "the share refuses"
    raise PermissionError(msg)


@pytest.mark.parametrize(
    "unexaminable",
    [
        DIGEST,
        STAMP,
        "mosaic.core.dataset.read_committed_tracks_index",
        "mosaic.core.pipeline.commit.refuse_uncommitted_rows",
    ],
)
def test_what_cannot_be_examined_keeps_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unexaminable: str,
) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    _change(ds, "s1")
    monkeypatch.setattr(unexaminable, _refused)

    outcome = convert_as_source(ds)

    assert outcome.ok, outcome.failures
    assert _storages(ds)["s1"] == "source"
    assert table.is_file()
    assert "the share refuses" in capsys.readouterr().err


def test_another_row_that_cannot_be_examined_keeps_the_file(tmp_path: Path) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    blocked = tables["s2"].with_name("a_file")
    _ = blocked.write_text("", encoding="utf-8")
    _set_cell(ds, "s2", "abs_path", str(blocked / "s2.parquet"))
    _change(ds, "s1")

    outcome = convert_as_source(ds, scope=Scope(sequences=["s1"]))

    assert outcome.ok, outcome.failures
    assert _storages(ds)["s1"] == "source"
    assert tables["s1"].is_file()


# --- in a batch -------------------------------------------------------------------


def test_an_attempt_that_is_its_own_batch_removes_after_its_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _change(ds, "s1")
    in_a_batch(monkeypatch, ATTEMPT)

    _run_op(ds, ATTEMPT, "source")

    _leave_batch(monkeypatch)
    assert _storages(ds) == {"s1": "source", "s2": ""}
    assert not tables["s1"].exists()
    assert tables["s2"].is_file()
    # No removal is tried before the commit, which would say that it keeps the file.
    assert "kept" not in capsys.readouterr().err


def test_an_attempt_that_is_one_of_several_leaves_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    _change(ds, "s1")
    in_a_batch(monkeypatch, SPLIT)
    _run_op(ds, ATTEMPT, "source")
    assert table.is_file()
    _leave_batch(monkeypatch)

    ran = commit(ds, [ATTEMPT], batch=SPLIT)

    assert ran.outcome.status == "finished"
    assert _storages(ds)["s1"] == "source"
    assert table.is_file()


def test_an_attempt_that_is_killed_before_its_commit_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    rows, table = _rows(ds), _tables(ds)["s1"]
    _change(ds, "s1")
    in_a_batch(monkeypatch, ATTEMPT)

    def killed(*_args: object, **_kwargs: object) -> None:
        raise Killed

    monkeypatch.setattr("mosaic.core.pipeline.ops.commit_own_attempt", killed)

    with pytest.raises(Killed):
        _run_op(ds, ATTEMPT, "source")

    _leave_batch(monkeypatch)
    assert _rows(ds) == rows
    assert table.is_file()


def test_an_entry_dropped_before_the_step_runs_keeps_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    table = _tables(ds)["s1"]
    _change(ds, "s1")
    steps: list[Callable[[], None]] = []

    def held(_ctx: JobContext, _label: str, step: Callable[[], None]) -> None:
        steps.append(step)

    monkeypatch.setattr(JobContext, "after_commit", held)
    in_a_batch(monkeypatch, ATTEMPT)
    _run_op(ds, ATTEMPT, "source")
    _leave_batch(monkeypatch)
    assert ds.drop_entries(scope=Scope(entries=[("g", "s1")])) == 1

    for step in steps:
        step()

    assert len(steps) == 1
    assert table.is_file()


@pytest.mark.parametrize("stale", [True, False], ids=["stale", "overwritten"])
def test_the_table_that_a_batch_has_not_committed_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool
) -> None:
    ds = _stored(tmp_path / "ds", ("s1",))
    table = _tables(ds)["s1"]
    _change(ds, "s1")
    in_a_batch(monkeypatch, SPLIT)
    _run_op(ds, ATTEMPT)
    published = file_digest(table)
    _leave_batch(monkeypatch)

    assert convert_as_source(ds, overwrite=not stale).ok

    assert _storages(ds) == {"s1": "source"}
    assert file_digest(table) == published
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert _storages(ds) == {"s1": ""}
    assert file_digest(table) == published


def test_the_new_tables_of_a_batch_over_source_rows_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    assert convert_as_source(ds, overwrite=True).ok
    with monkeypatch.context() as patch:
        in_a_batch(patch, SPLIT)
        _run_op(ds, ATTEMPT, "table")
        _run_op(ds, OTHER, "table")
    forget_pending()

    assert ds.convert_all_tracks(overwrite=True).ok

    assert set(_storages(ds).values()) == {"source"}
    assert all(table.is_file() for table in tables.values())
    ran = commit(ds, [ATTEMPT, OTHER], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert set(_storages(ds).values()) == {""}


# --- what the features see --------------------------------------------------------


def test_features_stay_current_until_a_new_table_has_another_digest(
    tmp_path: Path,
) -> None:
    ds = _stored(tmp_path / "ds")
    first = run_feature(ds, ReceivedRowsFeature())
    assert not first.cache_hit

    assert convert_as_source(ds, overwrite=True).ok
    assert run_feature(ds, ReceivedRowsFeature()).cache_hit
    assert convert_as_source(ds, store="table").ok
    assert set(_storages(ds).values()) == {""}
    assert run_feature(ds, ReceivedRowsFeature()).cache_hit

    assert convert_as_source(ds, overwrite=True).ok
    _change(ds, "s1")
    assert convert_as_source(ds, store="table").ok
    assert not run_feature(ds, ReceivedRowsFeature()).cache_hit


# --- a file of another dataset ----------------------------------------------------


def _copied(tmp_path: Path, layout: str) -> tuple[Dataset, Dataset]:
    """A dataset and a copy of it whose rows name the original's tables.

    Both layouts give rows of absolute cells: ``cells`` writes them so, and
    ``symlink`` keeps the tracks on another disk, reached through a link.
    """
    original = _stored(tmp_path / "original")
    if layout == "cells":
        for sequence, table in _tables(original).items():
            _set_cell(original, sequence, "abs_path", str(table))
    else:
        disk = tmp_path.resolve() / "disk"
        _ = shutil.move(original.get_root("tracks"), disk)
        original.get_root("tracks").symlink_to(disk)
        for sequence, table in _tables(original).items():
            moved = disk / table.relative_to(original.get_root("tracks"))
            _set_cell(original, sequence, "abs_path", str(moved))
    _ = shutil.copytree(original.base_dir, tmp_path / "copy")
    copy = Dataset(manifest_path=tmp_path.resolve() / "copy" / "dataset.yaml").load()
    return original, copy


def _assert_reads(ds: Dataset) -> None:
    assert all(table.is_file() for table in _tables(ds).values())
    for sequence in SEQUENCES:
        assert len(ds.load_tracks("g", sequence)) == 12


@pytest.mark.parametrize("layout", ["cells", "symlink"])
def test_a_conversion_in_a_copy_keeps_the_originals_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], layout: str
) -> None:
    original, copy = _copied(tmp_path, layout)

    assert convert_as_source(copy, overwrite=True).ok

    assert set(_storages(copy).values()) == {"source"}
    assert capsys.readouterr().err.count("which is another file") == len(SEQUENCES)
    _assert_reads(original)


@pytest.mark.parametrize("layout", ["cells", "symlink"])
@pytest.mark.parametrize("drop", ["entries", "raw"])
def test_dropping_in_a_copy_keeps_the_originals_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], layout: str, drop: str
) -> None:
    original, copy = _copied(tmp_path, layout)

    if drop == "entries":
        entries = [("g", sequence) for sequence in SEQUENCES]
        assert copy.drop_entries(scope=Scope(entries=entries), delete_files=True) == 2
    else:
        assert len(copy.drop_raw_tracks([copy.base_dir / "raw"]).tracks) == 2

    assert _storages(copy) == {}
    err = capsys.readouterr().err
    assert "kept 2 file(s)" in err and "outside" in err
    _assert_reads(original)


def test_dropping_keeps_an_appearance_table_outside_the_tracks_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _stored(tmp_path / "ds", ("s1",))
    table = ds.get_root("tracks") / "sleap" / "a.parquet"
    table.parent.mkdir(parents=True)
    _ = table.write_bytes(b"table")
    appearance = tmp_path / "elsewhere" / "a.parquet"
    appearance.parent.mkdir()
    _ = appearance.write_bytes(b"appearance")
    write_tracks_row(
        ds,
        run_id="sleap.1.6-aaaaaaaaaa",
        group="g",
        sequence="a",
        out_path=table,
        producer="sleap",
        std_format="trex_v1",
        n_rows=1,
        appearance_path=appearance,
        carries_tracklets=None,
        camera="",
    )

    assert ds.drop_entries(scope=Scope(entries=[("g", "a")]), delete_files=True) == 1

    assert not table.exists()
    assert appearance.is_file()
    assert "kept 1 file(s)" in capsys.readouterr().err


@pytest.mark.parametrize("absolute", ["cell", "root"])
def test_dropping_deletes_under_a_linked_tracks_root(
    tmp_path: Path, absolute: str
) -> None:
    """The file and the root are one place, whichever of them names it by the link."""
    ds = _stored(tmp_path / "ds", ("s1",))
    linked = ds.base_dir / "tracks"
    table = _tables(ds)["s1"]
    disk = tmp_path.resolve() / "disk"
    _ = shutil.move(linked, disk)
    linked.symlink_to(disk)
    if absolute == "cell":
        _set_cell(ds, "s1", "abs_path", str(table))
    else:
        ds.roots["tracks"] = str(linked)

    assert ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True) == 1

    assert not table.exists()


# --- rows that wait for their commit ----------------------------------------------


@pytest.mark.parametrize("records", [True, False], ids=["with-records", "without"])
def test_no_file_goes_while_the_dataset_has_uncommitted_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    records: bool,
) -> None:
    ds = _stored(tmp_path / "ds", ("s1",))
    table = _tables(ds)["s1"]
    if records:
        _change(ds, "s1", value=3.0)
        in_a_batch(monkeypatch, OTHER)
        _run_op(ds, OTHER)
        _leave_batch(monkeypatch)
    _change(ds, "s1")
    in_a_batch(monkeypatch, SPLIT)
    _run_op(ds, ATTEMPT)
    _leave_batch(monkeypatch)
    assert ds.convert_all_tracks().ok

    assert convert_as_source(ds, overwrite=True).ok

    err = capsys.readouterr().err
    assert SPLIT in err and "do no harm" in err
    assert REMOVAL in err
    assert table.is_file()
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    if _storages(ds) == {"s1": ""}:
        assert table.is_file()


# --- once, at the end of the run --------------------------------------------------


def _flush_each_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mosaic.core.dataset.TableCommitter",
        functools.partial(TableCommitter, max_batch=1),
    )


def test_a_run_of_several_flushes_removes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _flush_each_table(monkeypatch)
    checks: list[Path] = []
    monkeypatch.setattr(
        "mosaic.core.pipeline.commit.refuse_uncommitted_rows", checks.append
    )

    assert convert_as_source(ds, overwrite=True).ok

    assert checks == [ds.base_dir]
    assert not any(table.exists() for table in tables.values())


def test_a_run_that_ends_early_removes_nothing_and_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _flush_each_table(monkeypatch)

    def refused(path: Path) -> None:
        if path.stem == "s2":
            msg = "refused"
            raise TrackSchemaError(msg)

    _while_converting(monkeypatch, refused)

    with pytest.raises(TrackSchemaError):
        _ = convert_as_source(ds, overwrite=True)

    assert _storages(ds) == {"s1": "source", "s2": ""}
    assert all(table.is_file() for table in tables.values())
    err = capsys.readouterr().err
    assert "kept 1 replaced tracks table(s)" in err
    assert REMOVAL in err


def test_an_attempt_of_several_flushes_removes_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    tables = _tables(ds)
    _change(ds, *SEQUENCES)
    _flush_each_table(monkeypatch)
    in_a_batch(monkeypatch, ATTEMPT)

    _run_op(ds, ATTEMPT, "source")

    _leave_batch(monkeypatch)
    assert not any(table.exists() for table in tables.values())


# --- a format whose file lists its sequences --------------------------------------


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_table_of_a_listed_file_is_replaced(tmp_path: Path, named: bool) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())

    def scan(value: float) -> None:
        _ = write_read_file(read_raw_file(ds, "s1"), value=value)
        _ = ds.index_tracks_raw(
            [ds.base_dir / "raw"],
            patterns=["*.rt"],
            src_format="read__listed",
            group_from_path=lambda _path: "g",
            multi_sequences_per_file=not named,
        )

    scan(1.0)
    assert ds.convert_all_tracks().ok
    table = _tables(ds)["s1"]
    scan(5.0)

    assert convert_as_source(ds, overwrite=True).ok

    assert _storages(ds) == {"s1": "source"}
    assert not table.exists()


def test_the_replaceable_files_are_read_only_for_a_run_that_keeps_no_table(
    tmp_path: Path,
) -> None:
    ds = _stored(tmp_path / "ds", ("s1",))
    variants = {_rows(ds)["s1"]["run_id"]}

    assert ds.conversion_facts(variants).replaceable == {}
    assert ds.conversion_facts(variants, store="table").replaceable == {}
    assert ds.conversion_facts(variants, store="source").replaceable


# --- a drop beside rows that are not dropped --------------------------------


@needs_refusal
def test_a_row_that_cannot_be_examined_does_not_stop_the_deletion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _stored(tmp_path / "ds")
    own = _tables(ds)["s1"]
    share = tmp_path / "share"
    share.mkdir()
    _set_cell(ds, "s2", "abs_path", str(share / "other.parquet"))

    with refused_directory(share):
        dropped = ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True)

    assert dropped == 1
    assert not own.exists()
    assert "kept" not in capsys.readouterr().err


@needs_refusal
def test_a_row_that_cannot_be_examined_keeps_the_file_that_it_may_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _stored(tmp_path / "ds")
    own = _tables(ds)["s1"]
    share = tmp_path / "share"
    share.mkdir()
    _set_cell(ds, "s2", "abs_path", str(share / own.name))

    with refused_directory(share):
        dropped = ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True)

    assert dropped == 1
    assert own.is_file()
    err = capsys.readouterr().err
    assert f"kept {own}" in err and "cannot be examined" in err


@needs_refusal
def test_a_dropped_table_that_cannot_be_examined_is_kept_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _stored(tmp_path / "ds")
    share = tmp_path / "share"
    share.mkdir()
    _set_cell(ds, "s1", "abs_path", str(share / "gone.parquet"))

    with refused_directory(share):
        dropped = ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True)

    assert dropped == 1
    assert "which cannot be examined" in capsys.readouterr().err


@pytest.mark.parametrize("linked", ["file", "folder"])
def test_a_drop_keeps_a_file_that_a_row_names_through_a_symlink(
    tmp_path: Path, linked: str
) -> None:
    ds = _stored(tmp_path / "ds")
    own = _tables(ds)["s1"]
    if linked == "file":
        other = own.with_name("another_name.parquet")
        other.symlink_to(own)
    else:
        folder = tmp_path / "folder"
        folder.symlink_to(own.parent)
        other = folder / own.name
    _set_cell(ds, "s2", "abs_path", str(other))

    assert ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True) == 1

    assert own.is_file()


def test_a_drop_keeps_a_file_that_a_row_spells_in_another_case(
    tmp_path: Path,
) -> None:
    ds = _stored(tmp_path / "ds")
    own = _tables(ds)["s1"]
    other = own.with_name(own.name.upper())
    if not other.exists():
        pytest.skip("the file system tells letter case apart")
    _set_cell(ds, "s2", "abs_path", str(other))

    assert ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True) == 1

    assert own.is_file()


def test_a_drop_beside_many_rows_looks_at_few_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _stored(tmp_path / "ds")
    own = _tables(ds)["s1"]
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    template = rows[rows["sequence"] == "s2"]
    many = pd.concat([template] * 1000, ignore_index=True)
    many["sequence"] = [f"m{number}" for number in range(1000)]
    folder = Path(str(template["abs_path"].iloc[0])).parent
    cells = [str(folder / f"m{number}.parquet") for number in range(1000)]
    many["abs_path"] = cells
    for cell in cells:
        _ = (ds.base_dir / cell).write_bytes(b"table")
    pd.concat([rows, many], ignore_index=True).to_csv(path, index=False)
    looks: list[str] = []

    def counted[**P, R](call: Callable[P, R]) -> Callable[P, R]:
        def counting(*args: P.args, **kwargs: P.kwargs) -> R:
            looks.append(call.__name__)
            return call(*args, **kwargs)

        return counting

    for name in ("stat", "lstat", "scandir"):
        monkeypatch.setattr(os, name, counted(getattr(os, name)))

    assert ds.drop_entries(scope=Scope(entries=[("g", "s1")]), delete_files=True) == 1
    total = Counter(looks)
    monkeypatch.undo()

    assert not own.exists()
    assert sum(total.values()) < 500, total


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a directory that refuses a removal",
)
def test_dropping_raw_tracks_writes_the_compositions_before_the_tables_go(
    tmp_path: Path,
) -> None:
    ds = _stored(tmp_path / "ds")
    folder = _tables(ds)["s1"].parent
    projection = ds.get_root("tracks_raw") / "sequences.csv"
    assert "s1" in projection.read_text(encoding="utf-8")

    folder.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            _ = ds.drop_raw_tracks([ds.base_dir / "raw"])
    finally:
        folder.chmod(0o755)

    assert "s1" not in projection.read_text(encoding="utf-8")
