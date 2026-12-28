"""Every toolkit writer of a tracked index commits a generation.

An index with generation records is *tracked*. A shared-mode write to it is one
generation: its decision is taken over the base the latest record vouches for, its
changes are recorded in this process's rows file, and a write outside the fence
stops commits until ``accept_current`` takes the file as it is.
"""

from __future__ import annotations

import errno
import os
import threading
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from pydantic import TypeAdapter

from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.entry import Entry, EntryKeyCollisionError
from mosaic.core.pipeline import entry_keys, index_commit
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.arena_index import arena_index_path
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraKey,
    camera_index_path,
    write_camera_files,
)
from mosaic.core.pipeline.entry_keys import append_refusing_key_collision
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    GenerationWriter,
    IndexGenerationStale,
    AppliedRange,
    RecordRows,
    SidecarRules,
    IndexFenceUnsupported,
    content_digest,
    generation_directory,
    tracked_dataset_dir,
    verified_index_read,
)
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    accept_current,
    direct_writer,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.index_csv import (
    IndexCSV,
    RunIndexRowBase,
    SchemaRowBase,
    family_index,
)
from mosaic.core.pipeline.label_series import TAGS_SERIES
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    series_index_path,
)
from mosaic.core.pipeline.label_series import revision_of
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    IndexMutation,
    RowsWriter,
    Finish,
    Replace,
    RowsRead,
    UpdateCells,
    csv_text,
    index_frame_from_bytes,
    parse_rows_file,
    row_cells,
    rows_frame,
)
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.row_families import PendingFinish, register_row_family
from mosaic.core.pipeline.sequence_index import sequence_label_path
from mosaic.core.scope import Scope
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    SharedView,
    visibility_limit,
)
from tests.helpers import (
    accepted_rows,
    INDEX_NAME,
    CONCURRENT,
    TRACKED_WRITERS,
    HostFaults,
    Writer,
    KeyRow,
    Killed,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    add_track_sequences,
    commit_over,
    concurrent_row,
    foreign_write,
    key_append,
    key_row_frame,
    link_record,
    make_dataset,
    params_record,
    records_of,
    rows_build,
    run_fresh,
    tag_table,
    track_index,
    wall_clock_of,
    write_rows_file,
    write_tags,
)

FOREIGN_ACCEPTED_AT: Final = "2026-12-10T14:03:11Z"


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


class Fence:
    """The commit of ``write_index_file``, on a stepped clock, with work before it.

    The functions in :attr:`before` run once each, in order, ahead of the first
    commit, which is after every read a caller makes of its own and before the
    fence observes: the moment another host's generation can land.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.clock = SteppedClock()
        self.before: list[Callable[[], object]] = []
        real = index_commit.commit_generation

        def commit[V](
            view: SharedView,
            base_dir: Path,
            index: Path,
            build: Callable[[pd.DataFrame], GenerationBuild[V]],
            writer: GenerationWriter,
            *,
            rules: SidecarRules,
            record_rows: RecordRows | None = None,
            on_foreign: Callable[
                [pd.DataFrame, tuple[PendingFinish, ...]], GenerationBuild[V]
            ]
            | None = None,
            on_sidecars: Callable[[], V] | None = None,
            on_adopted: Callable[[tuple[str, ...]], None] | None = None,
        ) -> V:
            while self.before:
                self.before.pop(0)()
            return real(
                view,
                base_dir,
                index,
                build,
                writer,
                rules=rules,
                clock=self.clock,
                sleep=self.clock.sleep,
                record_rows=record_rows,
                on_foreign=on_foreign,
                on_sidecars=on_sidecars,
                on_adopted=on_adopted,
            )

        monkeypatch.setattr(index_commit, "commit_generation", commit)


@pytest.fixture
def fence(monkeypatch: pytest.MonkeyPatch) -> Fence:
    return Fence(monkeypatch)


def _unchanged(base: pd.DataFrame) -> GenerationBuild[None]:
    return GenerationBuild(base.copy(), None)


def _row(key: str) -> KeyRow:
    return KeyRow(abs_path=Path("a.parquet"), run_id="r", key=key)


def _rows_index(path: Path) -> IndexCSV[KeyRow]:
    return IndexCSV(path, KeyRow, dedup_keys=["key"])


def _keys(index: Path) -> list[str]:
    return read_index_frame(index)["key"].tolist()


def _file_keys(index: Path) -> list[str]:
    """The keys the file holds right now, whatever the process verified of it."""
    return index_frame_from_bytes(index.read_bytes())["key"].tolist()


def _tracked_rows(tmp_path: Path, index: Path, *keys: str) -> IndexCSV[KeyRow]:
    """An index of *keys* that is tracked, with one generation per key after the first."""
    rows = _rows_index(index)
    rows.append([_row(keys[0])])
    track_index(tmp_path, index)
    for key in keys[1:]:
        rows.append([_row(key)])
    return rows


def _direct_file(tmp_path: Path) -> str:
    return f".mosaic/rows/direct/{direct_writer().process}.jsonl"


def _direct_records(tmp_path: Path) -> RowsRead:
    return parse_rows_file((tmp_path / _direct_file(tmp_path)).read_bytes())


def _direct_count(tmp_path: Path) -> int:
    """The records this process has written to its rows file under *tmp_path*."""
    if not (tmp_path / _direct_file(tmp_path)).exists():
        return 0
    return len(_direct_records(tmp_path).records)


_APPLIED = TypeAdapter(list[dict[str, object]])


def _applied(record: dict[str, object]) -> list[dict[str, object]]:
    return _APPLIED.validate_python(record["applied"])


def _no_entries(_path: Path) -> set[Entry]:
    return set()


# --- What a tracked write records ---------------------------------------------


def test_a_tracked_write_that_names_no_change_records_its_result_as_one_replace_record(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a", "b")

    def drop_b(base: pd.DataFrame) -> IndexBuild[str]:
        return IndexBuild(base[base["key"] != "b"].reset_index(drop=True), "dropped")

    value = write_index_file(index, drop_b, dataset_dir=tmp_path)

    assert value == "dropped"
    record = records_of(tmp_path, index)[-1]
    first = _applied(record)[0]["from"]
    assert _applied(record) == [
        {"file": _direct_file(tmp_path), "from": first, "to": first}
    ]
    read = _direct_records(tmp_path)
    assert read.header is not None and read.header.batch == "direct"
    replace = next(item.mutation for item in read.records if item.seq == first)
    assert isinstance(replace, Replace)
    assert replace.index == INDEX_NAME
    assert [cell["key"] for cell in replace.cells] == ["a"]
    assert replace.columns == tuple(read_index_frame(index).columns)


def test_a_build_that_names_only_a_params_document_also_records_its_rows_as_a_replace(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    before = _direct_count(tmp_path)
    params = params_record(INDEX_NAME, "r", "x")

    write_index_file(
        index,
        lambda base: IndexBuild(
            rows.appended(base, rows_frame([_row("b")])), None, mutations=[params]
        ),
        dataset_dir=tmp_path,
    )

    written = _recorded_since(tmp_path, before)
    assert [type(record) for record in written] == [Replace, FeatureParams]
    replace = written[0]
    assert isinstance(replace, Replace)
    assert [cell["key"] for cell in replace.cells] == ["a", "b"]


def test_changes_a_build_names_are_recorded_in_order_and_the_record_names_their_range(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    before = _direct_count(tmp_path)

    def append_two(base: pd.DataFrame) -> IndexBuild[None]:
        new = [_row("b"), _row("c")]
        records = [
            Append(index=str(index), family="KeyRow", cells=tuple(row_cells([row])))
            for row in new
        ]
        return IndexBuild(rows.appended(base, rows_frame(new)), None, mutations=records)

    write_index_file(index, append_two, dataset_dir=tmp_path)

    record = records_of(tmp_path, index)[-1]
    assert _applied(record) == [
        {
            "file": _direct_file(tmp_path),
            "from": before + 1,
            "to": before + 2,
        }
    ]
    written = [
        item.mutation for item in _direct_records(tmp_path).records if item.seq > before
    ]
    assert [
        (type(m), m.index, [cell["key"] for cell in m.cells])
        for m in written
        if isinstance(m, Append)
    ] == [(Append, INDEX_NAME, ["b"]), (Append, INDEX_NAME, ["c"])]
    assert _keys(index) == ["a", "b", "c"]


def test_an_append_through_index_csv_records_an_append_of_its_family(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")

    _rows_index(index).append([_row("b")])

    record = records_of(tmp_path, index)[-1]
    last = _applied(record)[0]["to"]
    mutation = next(
        item.mutation for item in _direct_records(tmp_path).records if item.seq == last
    )
    assert isinstance(mutation, Append)
    assert (mutation.index, mutation.family) == (INDEX_NAME, "KeyRow")


def test_an_index_with_a_family_of_its_own_is_recorded_as_a_whole_result(
    tmp_path: Path, index: Path
) -> None:
    @dataclass(frozen=True)
    class Unregistered(SchemaRowBase):
        key: str

    own = IndexCSV(index, Unregistered)
    own.append([Unregistered("a")])
    track_index(tmp_path, index)

    own.append([Unregistered("b")])

    last = _applied(records_of(tmp_path, index)[-1])[0]["to"]
    mutation = next(
        item.mutation for item in _direct_records(tmp_path).records if item.seq == last
    )
    assert isinstance(mutation, Replace)
    assert [cell["key"] for cell in mutation.cells] == ["a", "b"]


def test_a_mutation_argument_is_recorded_when_the_build_names_none(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    record = Append(
        index="elsewhere", family="KeyRow", cells=tuple(row_cells([_row("b")]))
    )

    write_index_file(
        index,
        lambda base: IndexBuild(rows.appended(base, rows_frame([_row("b")])), None),
        dataset_dir=tmp_path,
        mutation=record,
    )

    last = _applied(records_of(tmp_path, index)[-1])[0]["to"]
    written = next(
        item.mutation for item in _direct_records(tmp_path).records if item.seq == last
    )
    assert isinstance(written, Append) and written.index == INDEX_NAME


def test_a_build_that_writes_no_frame_records_nothing(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    before = records_of(tmp_path, index)

    write_index_file(index, lambda base: IndexBuild(None, None), dataset_dir=tmp_path)

    assert records_of(tmp_path, index) == before


@dataclass(frozen=True, slots=True)
class EntryRunRow(RunIndexRowBase):
    """A row of a run index that names its entry."""

    group: str = ""
    sequence: str = ""


ENTRY_RUN_FAMILY = register_row_family(
    EntryRunRow,
    dedup_keys=["run_id", "group", "sequence"],
    per_entry=True,
    per_camera=False,
)


def _entry_row(sequence: str, run_id: str = "r") -> EntryRunRow:
    return EntryRunRow(
        abs_path=Path("a.parquet"), run_id=run_id, group="g", sequence=sequence
    )


def _tracked_entry_rows(
    tmp_path: Path, index: Path, *sequences: str
) -> IndexCSV[EntryRunRow]:
    rows = family_index(index, ENTRY_RUN_FAMILY)
    rows.append([_entry_row(sequences[0])])
    track_index(tmp_path, index)
    for sequence in sequences[1:]:
        rows.append([_entry_row(sequence)])
    return rows


def _recorded_since(tmp_path: Path, before: int) -> list[IndexMutation]:
    """The records this process wrote to its rows file after the first *before*."""
    return [
        item.mutation for item in _direct_records(tmp_path).records if item.seq > before
    ]


def test_mark_finished_records_a_finish_of_its_family_and_no_replace(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    before = _direct_count(tmp_path)

    rows.mark_finished("r")

    (written,) = _recorded_since(tmp_path, before)
    assert isinstance(written, Finish)
    assert (written.index, written.family, written.run_id, written.entries) == (
        INDEX_NAME,
        "KeyRow",
        "r",
        None,
    )
    assert read_index_frame(index)["finished_at"].tolist() == [written.at]


def test_drop_entries_records_a_drop_of_its_family_and_no_replace(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_entry_rows(tmp_path, index, "s1", "s2")
    before = _direct_count(tmp_path)

    _ = rows.drop_entries(scope=Scope(entries=[("g", "s2")]), run_id="r")

    (written,) = _recorded_since(tmp_path, before)
    assert isinstance(written, DropEntries)
    assert (written.index, written.family, written.entries, written.run_id) == (
        INDEX_NAME,
        "EntryRunRow",
        (("g", "s2"),),
        "r",
    )
    assert read_index_frame(index)["sequence"].tolist() == ["s1"]


def test_update_cells_records_an_update_of_its_family_and_no_replace(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    before = _direct_count(tmp_path)

    _ = rows.update_cells("r", {"key": "z"})

    (written,) = _recorded_since(tmp_path, before)
    assert isinstance(written, UpdateCells)
    assert (written.index, written.family, written.run_id, dict(written.values)) == (
        INDEX_NAME,
        "KeyRow",
        "r",
        {"key": "z"},
    )
    assert _keys(index) == ["z"]


# --- Replay -------------------------------------------------------------------


class _Kill:
    """Kills a write at the rename that publishes the index."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, index: Path) -> None:
        view = RecordingView(OsView())

        def hook(operation: str, path: Path) -> None:
            if operation == "rename" and path == index:
                raise Killed

        view.hook = hook
        monkeypatch.setattr(index_commit, "OS_VIEW", view)


def _repair(tmp_path: Path, index: Path) -> None:
    clock = SteppedClock()
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        _unchanged,
        clock,
        wall_clock=wall_clock_of(clock),
    )


@pytest.mark.parametrize("through", ["append", "whole result"])
def test_a_writer_that_dies_after_its_link_leaves_a_generation_that_replays(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch, through: str
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b")
    stuck = index.read_bytes()
    with monkeypatch.context() as patched:
        _ = _Kill(patched, index)
        with pytest.raises(Killed):
            if through == "append":
                rows.append([_row("c")])
            else:
                write_index_file(
                    index,
                    lambda base: IndexBuild(
                        base[base["key"] != "a"].reset_index(drop=True), None
                    ),
                    dataset_dir=tmp_path,
                )
    assert index.read_bytes() == stuck
    wanted = ["a", "b", "c"] if through == "append" else ["b"]

    _repair(tmp_path, index)

    latest = records_of(tmp_path, index)[-2]
    assert content_digest(index.read_bytes()) == _digest_of_generation(
        tmp_path, index, int(str(latest["generation"]))
    )
    assert _keys(index) == wanted


def _digest_of_generation(tmp_path: Path, index: Path, number: int) -> str:
    return str(records_of(tmp_path, index)[number]["digest"])


def test_a_whole_result_replays_only_over_the_base_its_generation_names(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    held = index.read_bytes()
    clock = SteppedClock()
    replace = Replace.of_frame(INDEX_NAME, read_index_frame(index).iloc[0:0])
    file = write_rows_file(tmp_path, "w", [replace])
    latest = int(str(records_of(tmp_path, index)[-1]["generation"]))
    link_record(
        tmp_path,
        index,
        latest + 1,
        base="sha256:" + "0" * 64,
        digest=content_digest(csv_text(replace.frame()).encode("utf-8")),
        applied=(AppliedRange(file, 1, 1),),
    )

    with pytest.raises(IndexGenerationStale, match="whole file"):
        _ = commit_over(
            OsView(),
            tmp_path,
            index,
            _unchanged,
            clock,
            wall_clock=wall_clock_of(clock),
        )

    assert index.read_bytes() == held


def test_the_row_families_of_the_core_indexes_register_in_a_fresh_interpreter() -> None:
    from mosaic.core.pipeline.tracks_index import TRACKS_FAMILY

    code = (
        "from mosaic.core.pipeline.row_families import row_family\n"
        f"print(row_family({TRACKS_FAMILY.name!r}).name)"
    )

    assert run_fresh(code) == TRACKS_FAMILY.name


def test_a_replace_record_reads_back_as_the_frame_it_was_made_from() -> None:
    frame = pd.DataFrame(
        {
            "group": ["g", ""],
            "n": [1, 2],
            "scale": [0.1, 1.5],
            "text": ['a,"b"', "007"],
            "flag": [True, False],
        }
    )

    record = Replace.of_frame("x/index.csv", frame)

    assert csv_text(record.frame()) == csv_text(frame)
    assert csv_text(Replace.of_frame("x", frame.iloc[0:0]).frame()) == csv_text(
        frame.iloc[0:0]
    )
    assert csv_text(Replace.of_frame("x", pd.DataFrame()).frame()) == csv_text(
        pd.DataFrame()
    )


# --- The file the process writes -----------------------------------------------


def test_a_process_that_wrote_a_tracked_index_ends_its_rows_file_with_a_trailer(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    code = (
        "import sys\nfrom pathlib import Path\n"
        "from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file\n"
        "from mosaic.core.pipeline.index_commit import direct_writer\n"
        "root = Path(sys.argv[1])\n"
        "write_index_file(root / sys.argv[2], lambda base: IndexBuild(base.iloc[0:0], None), dataset_dir=root)\n"
        "print(direct_writer().process)"
    )

    process = run_fresh(code, args=[str(tmp_path), INDEX_NAME])

    read = parse_rows_file(
        (tmp_path / ".mosaic" / "rows" / "direct" / f"{process}.jsonl").read_bytes()
    )
    assert read.trailer is not None
    assert read.trailer.count == len(read.records) == 1
    assert read.first_gap is None


# --- A tracked index reached without its dataset -------------------------------


def test_a_write_that_names_no_dataset_still_goes_through_the_fence_of_a_tracked_index(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    before = len(records_of(tmp_path, index))

    rows.append([_row("b")])
    _ = rows.mark_finished("r")

    after = records_of(tmp_path, index)
    assert len(after) == before + 2
    assert after[-1]["base"] == after[-2]["digest"]
    assert after[-1]["applied"]


def test_the_dataset_of_a_tracked_index_is_found_from_the_index_alone(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    other = tmp_path / "features" / "other" / "index.csv"
    other.parent.mkdir(parents=True)

    assert tracked_dataset_dir(OsView(), index, None) == tmp_path
    assert tracked_dataset_dir(OsView(), other, None) is None
    assert tracked_dataset_dir(OsView(), index, tmp_path) == tmp_path


def test_a_dataset_directory_that_does_not_hold_the_index_leaves_discovery_to_the_index(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    manifest_directory = tmp_path / "dataset.yaml"
    manifest_directory.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    assert tracked_dataset_dir(OsView(), index, manifest_directory) == tmp_path
    assert tracked_dataset_dir(OsView(), index, elsewhere) == tmp_path


def test_an_index_with_no_records_is_written_without_any(
    tmp_path: Path, index: Path
) -> None:
    rows = _rows_index(index)

    rows.append([_row("a")])

    assert records_of(tmp_path, index) == []
    assert not (tmp_path / ".mosaic" / "rows").exists()


# --- A write on a stale read ---------------------------------------------------


class _RootedView:
    """A simulated host inside *root* and this machine's file system outside it."""

    def __init__(self, inside: SharedView, root: Path) -> None:
        self.inside = inside
        self.root = root
        self.outside = OsView()

    def _view(self, path: Path) -> SharedView:
        return self.inside if path.is_relative_to(self.root) else self.outside

    def read_bytes(self, path: Path) -> bytes:
        return self._view(path).read_bytes(path)

    def list_directory(self, path: Path) -> tuple[str, ...]:
        return self._view(path).list_directory(path)

    def stat(self, path: Path):
        return self._view(path).stat(path)

    def link(self, source: Path, target: Path) -> None:
        self._view(target).link(source, target)

    def rename(self, source: Path, target: Path) -> None:
        self._view(target).rename(source, target)

    def unlink(self, path: Path) -> None:
        self._view(path).unlink(path)

    def fsync_directory(self, path: Path) -> None:
        self._view(path).fsync_directory(path)

    def refresh_directory(self, path: Path) -> None:
        self._view(path).refresh_directory(path)

    def change_directory(self, path: Path) -> None:
        self._view(path).change_directory(path)


def test_a_reindex_on_a_host_whose_read_is_stale_loses_no_row_another_host_appended(
    tmp_path: Path, index: Path, fence: Fence, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "kept.parquet").write_bytes(b"x")
    rows = _rows_index(index)
    rows.append(
        [
            KeyRow(abs_path=Path("kept.parquet"), run_id="r", key="kept"),
            KeyRow(abs_path=Path("gone.parquet"), run_id="r", key="gone"),
        ]
    )
    track_index(tmp_path, index)
    share = SimulatedShare(tmp_path)
    stale = share.host("login")
    stale.faults = HostFaults(file_lag=3, listing_lag=3)
    other = share.host("worker")
    monkeypatch.setattr(index_commit, "OS_VIEW", _RootedView(stale, tmp_path))
    _ = stale.read_bytes(index)
    appended = KeyRow(abs_path=Path("kept.parquet"), run_id="r", key="worker")
    appending = _rows_index(index)

    def append_from_another_host(base: pd.DataFrame) -> GenerationBuild[None]:
        return GenerationBuild(appending.appended(base, rows_frame([appended])), None)

    fence.before.append(
        lambda: commit_over(
            other, tmp_path, index, append_from_another_host, SteppedClock()
        )
    )

    dropped = rows.prune_missing(lambda stored: tmp_path / stored)

    assert dropped["key"].tolist() == ["gone"]
    assert _keys(index) == ["kept", "worker"]


# --- Decisions over the verified base ------------------------------------------


@dataclass(frozen=True, slots=True)
class _EntryRow(SchemaRowBase):
    group: str
    sequence: str


def _commit_rows(base_dir: Path, index: Path, rows: pd.DataFrame) -> None:
    """Another writer's generation that adds *rows*."""
    _ = commit_over(
        OsView(),
        base_dir,
        index,
        lambda base: GenerationBuild(pd.concat([base, rows], ignore_index=True), None),
        SteppedClock(),
    )


def test_a_key_collision_is_decided_over_the_rows_a_concurrent_generation_added(
    tmp_path: Path, fence: Fence, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    (dataset.base_dir / "entries").mkdir()
    entries = IndexCSV(dataset.base_dir / "entries" / "index.csv", _EntryRow)
    entries.append([_EntryRow("other", "x")])
    track_index(dataset.base_dir, entries.path)
    monkeypatch.setattr(entry_keys, "index_entries", _no_entries)
    fence.before.append(
        lambda: _commit_rows(
            dataset.base_dir,
            entries.path,
            pd.DataFrame([{"group": "train", "sequence": "s1"}]),
        )
    )

    with pytest.raises(EntryKeyCollisionError):
        _ = append_refusing_key_collision(
            dataset, entries, [_EntryRow("", "train__s1")], [("", "train__s1")]
        )

    assert read_index_frame(entries.path)["sequence"].tolist() == ["x", "s1"]


def test_a_series_save_numbers_past_a_revision_a_concurrent_save_committed(
    tmp_path: Path, fence: Fence
) -> None:
    ds = make_dataset(tmp_path / "ds", name="project")
    _ = write_tags(ds, tag_table({("g", "s"): {"site": "a"}}, {"site": "text"}))
    path = series_index_path(ds, TAGS_SERIES)
    track_index(ds.base_dir, path)
    fence.before.append(
        lambda: write_tags(ds, tag_table({("g", "s"): {"site": "b"}}, {"site": "text"}))
    )

    saved = write_tags(ds, tag_table({("g", "s"): {"site": "c"}}, {"site": "text"}))

    rows = read_label_series(ds, TAGS_SERIES)
    revisions = rows["revision"].astype(int).tolist()
    assert revisions == sorted(set(revisions)) and len(revisions) == 3
    assert saved.revision == max(revisions)
    assert rows.iloc[-1]["digest"] == saved.digest
    assert _revision_directories(path) == revisions


def test_a_series_save_whose_build_runs_again_after_a_lost_link_leaves_one_directory_and_one_row(
    tmp_path: Path, fence: Fence, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", name="project")
    _ = write_tags(ds, tag_table({("g", "s"): {"site": "a"}}, {"site": "text"}))
    path = series_index_path(ds, TAGS_SERIES)
    track_index(ds.base_dir, path)
    _lose_the_next_link(monkeypatch, ds.base_dir, path)

    saved = write_tags(ds, tag_table({("g", "s"): {"site": "b"}}, {"site": "text"}))

    rows = read_label_series(ds, TAGS_SERIES)
    assert rows["revision"].astype(int).tolist() == [1, saved.revision]
    assert _revision_directories(path) == [1, saved.revision]
    assert fence.clock.sleeps


def _revision_directories(index: Path) -> list[int]:
    """The revisions that have a directory under the one key of a tags series."""
    return sorted(
        revision_of(child.name)
        for child in (index.parent / "dataset").iterdir()
        if revision_of(child.name)
    )


def _lose_the_next_link(
    monkeypatch: pytest.MonkeyPatch, base_dir: Path, index: Path
) -> None:
    """Make another writer take the generation number the next write links."""
    view = RecordingView(OsView())
    fired: list[bool] = []

    def hook(operation: str, path: Path) -> None:
        if operation == "link" and path.suffix == ".json" and not fired:
            fired.append(True)
            _ = commit_over(OsView(), base_dir, index, _unchanged, SteppedClock())

    view.hook = hook
    monkeypatch.setattr(index_commit, "OS_VIEW", view)


def test_a_series_save_whose_reservation_goes_stale_after_a_lost_link_ends_with_the_last_save_latest(
    tmp_path: Path, fence: Fence, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", name="project")
    _ = write_tags(ds, tag_table({("g", "s"): {"site": "a"}}, {"site": "text"}))
    path = series_index_path(ds, TAGS_SERIES)
    track_index(ds.base_dir, path)
    view = RecordingView(OsView())
    fired: list[bool] = []

    def another_save_takes_the_number(operation: str, link: Path) -> None:
        if operation == "link" and link.suffix == ".json" and not fired:
            fired.append(True)

            def concurrent(base: pd.DataFrame) -> GenerationBuild[None]:
                row = base.iloc[[-1]].copy()
                row["revision"] = str(int(row["revision"].iloc[0]) + 1)
                row["digest"] = "sha256:other"
                return GenerationBuild(pd.concat([base, row], ignore_index=True), None)

            _ = commit_over(OsView(), ds.base_dir, path, concurrent, SteppedClock())

    view.hook = another_save_takes_the_number
    monkeypatch.setattr(index_commit, "OS_VIEW", view)

    saved = write_tags(ds, tag_table({("g", "s"): {"site": "mine"}}, {"site": "text"}))

    rows = read_label_series(ds, TAGS_SERIES)
    revisions = rows["revision"].astype(int).tolist()
    assert revisions == [1, 2, 3]
    assert saved.revision == 3
    assert rows.iloc[-1]["digest"] == saved.digest
    assert _revision_directories(path) == [1, 3]


def test_a_sequence_label_is_amended_over_the_labels_a_concurrent_generation_added(
    tmp_path: Path, fence: Fence
) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.set_display_name("g", "s", "First")
    path = sequence_label_path(ds)
    track_index(ds.base_dir, path)
    fence.before.append(lambda: ds.set_display_name("g", "t", "Second"))

    ds.set_display_name("g", "u", "Third")

    assert sorted(path.read_text().splitlines()[1:]) == [
        "g,s,,First,",
        "g,t,,Second,",
        "g,u,,Third,",
    ]


def test_an_arena_layout_is_refused_or_written_over_the_rows_a_concurrent_generation_added(
    tmp_path: Path, fence: Fence
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"), ("", "other"), ("", "third"))
    layout = ArenaLayout(
        width=200,
        height=100,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=200, y1=100)),),
    )
    _ = ds.set_arena_layout(layout, group="", sequence="solo")
    path = arena_index_path(ds)
    track_index(ds.base_dir, path)
    fence.before.append(lambda: ds.set_arena_layout(layout, group="", sequence="other"))

    _ = ds.set_arena_layout(layout, group="", sequence="third")

    assert len(path.read_text().splitlines()[1:]) == 3


def test_a_camera_file_is_written_over_the_rows_a_concurrent_generation_added(
    tmp_path: Path, fence: Fence
) -> None:
    ds = make_dataset(tmp_path / "ds")

    def write(sequence: str) -> object:
        camera_file = CameraFile(
            key=CameraKey("", sequence, ""),
            digest="d",
            width=640,
            height=480,
            provenance="declared",
            rig="r",
            text="{}",
        )
        return write_camera_files(
            ds, "calibration", [camera_file], replace_recordings=True
        )

    _ = write("solo")
    path = camera_index_path(ds)
    track_index(ds.base_dir, path)
    fence.before.append(lambda: write("other"))

    _ = write("third")

    assert len(path.read_text().splitlines()[1:]) == 3
    assert len(list(ds.get_root("cameras").glob("*.calibration.json"))) == 3


# --- Every writer of a dataset ---------------------------------------------------


def _tracked_writer(tmp_path: Path, name: str) -> tuple[Writer, list[Path]]:
    """A writer set up, and the indexes it writes, each tracked.

    A writer that creates its indexes runs once first, so that the run under test
    rewrites tracked ones.
    """
    writer = TRACKED_WRITERS[name](tmp_path)
    if writer.prepare is not None:
        writer.prepare()
    elif not any(path.is_file() for path in writer.indexes):
        _ = writer.write()
    tracked = [path for path in writer.indexes if path.is_file()]
    for path in tracked:
        track_index(writer.dataset.base_dir, path)
    return writer, tracked


@pytest.mark.parametrize("name", list(TRACKED_WRITERS))
def test_a_dataset_writer_commits_a_generation_of_each_tracked_index_it_changes(
    tmp_path: Path, name: str
) -> None:
    writer, tracked = _tracked_writer(tmp_path, name)
    base_dir = writer.dataset.base_dir
    counts = {path: len(records_of(base_dir, path)) for path in tracked}

    _ = writer.write()

    writer.check()
    grown = [path for path in tracked if len(records_of(base_dir, path)) > counts[path]]
    assert grown
    for path in grown:
        records = records_of(base_dir, path)
        last = records[-1]
        assert last["base"] == records[-2]["digest"]
        assert content_digest(path.read_bytes()) == last["digest"]
        assert str(_applied(last)[0]["file"]).startswith(".mosaic/rows/direct/")


def _assert_the_concurrent_row_is_held_once(tracked: list[Path]) -> None:
    for path in tracked:
        landed = read_index_frame(path)
        assert (
            landed["sequence" if "sequence" in landed else "key"] == CONCURRENT
        ).sum() == 1


@pytest.mark.parametrize("name", list(TRACKED_WRITERS))
def test_a_dataset_writer_builds_over_the_generation_a_concurrent_writer_committed(
    tmp_path: Path, name: str, fence: Fence
) -> None:
    writer, tracked = _tracked_writer(tmp_path, name)
    base_dir = writer.dataset.base_dir
    counts = {path: len(records_of(base_dir, path)) for path in tracked}

    def land_a_row_everywhere() -> None:
        for path in tracked:
            _ = commit_over(
                OsView(),
                base_dir,
                path,
                lambda base: GenerationBuild(
                    pd.concat(
                        [base, concurrent_row(base, base_dir)], ignore_index=True
                    ),
                    None,
                ),
                SteppedClock(),
            )

    fence.before.append(land_a_row_everywhere)
    if writer.refused_after_concurrent_row is not None:
        with pytest.raises(ValueError, match=writer.refused_after_concurrent_row):
            _ = writer.write()
        _assert_the_concurrent_row_is_held_once(tracked)
        return

    _ = writer.write()

    writer.check()
    _assert_the_concurrent_row_is_held_once(tracked)
    assert any(len(records_of(base_dir, path)) > counts[path] + 1 for path in tracked)
    for path in tracked:
        records = records_of(base_dir, path)
        assert [record["generation"] for record in records] == list(range(len(records)))
        for earlier, later in zip(records[1:], records[2:], strict=False):
            assert later["base"] == earlier["digest"]


# --- A write outside the fence -----------------------------------------------


def test_a_direct_write_by_the_code_of_main_stops_every_commit_and_names_the_recovery(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b", "c")
    foreign = foreign_write(index, ["a"], key_row_frame("m"))
    before = records_of(tmp_path, index)

    with visibility_limit(0):
        with pytest.raises(IndexGenerationStale) as raised:
            rows.append([_row("d")])

    message = str(raised.value)
    assert "writer outside the generation fence" in message
    assert (
        f"mosaic runs commit -m dataset.yaml --accept-current {INDEX_NAME}" in message
    )
    assert index.read_bytes() == foreign
    assert records_of(tmp_path, index) == before


def test_a_verified_read_of_a_foreign_file_names_the_recovery(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a", "b")
    _ = foreign_write(index, ["a"], key_row_frame("m"))

    with visibility_limit(0):
        with pytest.raises(IndexGenerationStale, match="--accept-current"):
            _ = verified_index_read(OsView(), tmp_path, index)


def test_accept_current_restores_the_appends_a_foreign_write_dropped(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b", "c")
    foreign = foreign_write(index, ["a"], key_row_frame("m"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 2
    assert _keys(index) == ["a", "m", "b", "c"]
    last = records_of(tmp_path, index)[-1]
    assert last["foreign"] is True
    assert last["base"] == content_digest(foreign)
    assert content_digest(index.read_bytes()) == last["digest"]
    rows.append([_row("d")])
    assert _keys(index) == ["a", "m", "b", "c", "d"]
    assert "foreign" not in records_of(tmp_path, index)[-1]


def test_accept_current_returns_none_for_an_index_that_matches_its_records(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a")
    before = records_of(tmp_path, index)

    assert accept_current(tmp_path, index) is None

    assert records_of(tmp_path, index) == before


def test_the_generation_that_accepts_a_foreign_file_replays(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _tracked_rows(tmp_path, index, "a", "b")
    _ = foreign_write(index, ["a"], key_row_frame("m"))
    with monkeypatch.context() as patched:
        _ = _Kill(patched, index)
        with pytest.raises(Killed):
            _ = accept_current(tmp_path, index)
    assert _file_keys(index) == ["a", "m"]

    _repair(tmp_path, index)

    assert _keys(index) == ["a", "m", "b"]


def test_accept_current_applies_the_finish_records_of_the_retained_generations(
    tmp_path: Path, index: Path
) -> None:
    clock = SteppedClock()
    file = write_rows_file(
        tmp_path,
        "1",
        [
            key_append(INDEX_NAME, "a"),
            Finish(INDEX_NAME, "KeyRow", "r", None, FOREIGN_ACCEPTED_AT),
        ],
    )
    unfinished = pd.DataFrame()
    for first in (1, 2):
        build = rows_build(tmp_path, file, first, first, INDEX_NAME)
        _ = commit_over(OsView(), tmp_path, index, build, clock)
        if first == 1:
            unfinished = read_index_frame(index)
    _ = foreign_write(index, ["a"], key_row_frame("m"))
    held = csv_text(pd.concat([unfinished, key_row_frame("m")], ignore_index=True))
    atomic_write(index, lambda temporary: temporary.write_text(held, encoding="utf-8"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    frame = read_index_frame(index)
    assert dict(zip(frame["key"], frame["finished_at"], strict=True)) == {
        "a": FOREIGN_ACCEPTED_AT,
        "m": FOREIGN_ACCEPTED_AT,
    }


@dataclass(frozen=True)
class _Plain(SchemaRowBase):
    key: str


_ = register_row_family(_Plain, per_entry=False, per_camera=False)


def test_accept_current_does_not_hold_twice_a_row_a_family_without_keys_already_has(
    tmp_path: Path, index: Path
) -> None:
    plain = IndexCSV(index, _Plain)
    plain.append([_Plain("x")])
    track_index(tmp_path, index)
    plain.append([_Plain("a")])
    plain.append([_Plain("b")])
    _ = foreign_write(index, ["x", "a"], pd.DataFrame({"key": ["m"]}))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert read_index_frame(index)["key"].tolist() == ["x", "a", "m", "b"]


@pytest.mark.parametrize("how", ["absent", "empty"])
def test_an_emptied_tracked_index_is_never_recreated_empty_by_a_commit(
    tmp_path: Path, index: Path, how: str
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b")
    if how == "absent":
        index.unlink()
    else:
        index.write_bytes(b"")
    before = records_of(tmp_path, index)

    with visibility_limit(0):
        with pytest.raises(IndexGenerationStale, match="absent or empty"):
            rows.append([_row("c")])

    assert (index.exists() and index.stat().st_size == 0) == (how == "empty")
    assert records_of(tmp_path, index) == before


def test_accept_current_rebuilds_an_absent_tracked_index_from_the_retained_appends(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a", "b", "c")
    index.unlink()

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 2
    assert _keys(index) == ["b", "c"]


def _feature_row(sequence: str) -> FeatureIndexRow:
    return FeatureIndexRow(
        run_id="r1",
        feature="speed",
        version="0.1",
        group="g",
        sequence=sequence,
        abs_path=Path(f"{sequence}.parquet"),
        params_hash="",
        n_rows=1,
    )


def test_accept_current_leaves_a_finished_row_finished_and_counts_only_the_rows_it_adds(
    tmp_path: Path,
) -> None:
    path = tmp_path / "features" / "speed" / "index.csv"
    path.parent.mkdir(parents=True)
    runs = feature_index(path)
    runs.append([_feature_row("s0")])
    track_index(tmp_path, path)
    runs.append([_feature_row("s1")])
    runs.append([_feature_row("s2")])
    runs.mark_finished("r1")
    finished = read_index_frame(path)
    stale = finished[finished["sequence"].isin(["s0", "s1"])]
    atomic_write(
        path,
        lambda temporary: temporary.write_text(csv_text(stale), encoding="utf-8"),
    )

    restored = accepted_rows(accept_current(tmp_path, path))

    after = read_index_frame(path).set_index("sequence")["finished_at"]
    held = finished.set_index("sequence")["finished_at"]
    assert restored == 1
    assert after["s0"] == held["s0"] != ""
    assert after["s1"] == held["s1"] != ""
    assert sorted(after.index) == ["s0", "s1", "s2"]


def test_accept_current_restores_a_finished_at_a_foreign_write_dropped(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a")
    rows.mark_finished("r")
    stamped = read_index_frame(index)["finished_at"].tolist()
    unfinished = read_index_frame(index).assign(finished_at="")
    held = csv_text(pd.concat([unfinished, key_row_frame("m")], ignore_index=True))
    atomic_write(index, lambda temporary: temporary.write_text(held, encoding="utf-8"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    frame = read_index_frame(index)
    assert frame["key"].tolist() == ["a", "m"]
    assert frame["finished_at"].tolist()[0] == stamped[0] != ""


def _dropped_by_a_record(
    index: Path, tmp_path: Path, sequence: str, run_id: str = "r"
) -> None:
    """Drop *sequence* of *run_id* with a recorded ``DropEntries`` and no replace."""
    drop = DropEntries(str(index), "EntryRunRow", (("g", sequence),), run_id)

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        dropped = (base["sequence"] == sequence) & (base["run_id"] == run_id)
        return IndexBuild(base[~dropped].reset_index(drop=True), None, mutations=[drop])

    write_index_file(index, build, dataset_dir=tmp_path)


def _foreign_entry_write(index: Path, keep: list[str], added: str) -> None:
    held = read_index_frame(index)
    kept = held[held["sequence"].isin(keep)]
    added_frame = pd.DataFrame(row_cells([_entry_row(added)]))
    data = csv_text(pd.concat([kept, added_frame], ignore_index=True))
    atomic_write(index, lambda temporary: temporary.write_text(data, encoding="utf-8"))


def test_accept_current_keeps_dropped_a_row_a_later_drop_entries_names(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_entry_rows(tmp_path, index, "s1", "s2")
    _dropped_by_a_record(index, tmp_path, "s2")
    _foreign_entry_write(index, ["s1"], "m")

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert read_index_frame(index)["sequence"].tolist() == ["s1", "m"]


def test_accept_current_restores_a_row_a_drop_of_another_entry_leaves(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_entry_rows(tmp_path, index, "s1", "s2", "s3")
    _dropped_by_a_record(index, tmp_path, "s2")
    _foreign_entry_write(index, ["s1"], "m")

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert read_index_frame(index)["sequence"].tolist() == ["s1", "m", "s3"]


def test_accept_current_restores_a_row_of_a_run_a_later_drop_entries_does_not_name(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_entry_rows(tmp_path, index, "s1", "s2")
    _dropped_by_a_record(index, tmp_path, "s2", run_id="other")
    _foreign_entry_write(index, ["s1"], "m")

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert read_index_frame(index)["sequence"].tolist() == ["s1", "m", "s2"]


def test_accept_current_keeps_dropped_a_row_a_later_replace_does_not_hold(
    tmp_path: Path, index: Path
) -> None:
    _ = _tracked_rows(tmp_path, index, "a", "b")
    write_index_file(
        index,
        lambda base: IndexBuild(base[base["key"] == "a"].reset_index(drop=True), None),
        dataset_dir=tmp_path,
    )
    _ = foreign_write(index, [], key_row_frame("z"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert _keys(index) == ["z"]


def test_accept_current_restores_a_row_appended_after_the_last_replace(
    tmp_path: Path, index: Path
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b")
    write_index_file(
        index,
        lambda base: IndexBuild(base[base["key"] == "a"].reset_index(drop=True), None),
        dataset_dir=tmp_path,
    )
    rows.append([_row("c")])
    _ = foreign_write(index, ["a"], key_row_frame("m"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert _keys(index) == ["a", "m", "c"]


def test_accept_current_makes_no_generation_for_an_index_that_is_healthy_inside_the_fence(
    tmp_path: Path, index: Path, fence: Fence
) -> None:
    rows = _tracked_rows(tmp_path, index, "a", "b")
    healthy = index.read_bytes()
    _ = foreign_write(index, ["a"], key_row_frame("m"))
    fence.before.append(
        lambda: atomic_write(index, lambda temporary: temporary.write_bytes(healthy))
    )
    before = records_of(tmp_path, index)

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored is None
    assert index.read_bytes() == healthy
    assert records_of(tmp_path, index) == before
    rows.append([_row("c")])
    assert _keys(index) == ["a", "b", "c"]


def test_a_forked_child_does_not_wait_on_the_rows_file_lock_its_parent_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_commit.end_direct_files()
    inside = threading.Event()
    release = threading.Event()
    parent = threading.Thread(
        target=lambda: index_commit.record_direct(
            tmp_path, [key_append(INDEX_NAME, "a")]
        )
    )
    real_append = RowsWriter.append

    opened: list[RowsWriter] = []

    def append(self: RowsWriter, mutations: Sequence[IndexMutation]) -> int:
        opened.append(self)
        if threading.current_thread() is parent:
            inside.set()
            assert release.wait(30)
        return real_append(self, mutations)

    monkeypatch.setattr(RowsWriter, "append", append)
    parent.start()
    assert inside.wait(30)
    index_commit.forget_direct_files_after_fork()
    child = threading.Thread(
        target=lambda: index_commit.record_direct(
            tmp_path / "child", [key_append(INDEX_NAME, "b")]
        )
    )

    child.start()
    child.join(10)
    waiting = child.is_alive()
    release.set()
    parent.join(30)
    child.join(30)
    for writer in opened:
        writer.end()
    index_commit.end_direct_files()

    assert not waiting


# --- An index on a network mount ----------------------------------------------

NETWORK_FILESYSTEMS: Final = ("nfs", "nfs4", "gpfs", "cifs", "smb3", "smbfs", "lustre")
"""The types of mount that carry a shared dataset between hosts."""

OTHER_FILESYSTEMS: Final = ("ceph", "fuse.sshfs", "9p", "beegfs")
"""Types no list names, which a dataset on a shared mount may sit on."""

LOCAL_DISKS: Final = ("ext4", "xfs", "btrfs", "tmpfs", "overlay", "zfs")


def _on_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filesystem: str | None
) -> None:
    """Report the mount holding *tmp_path* as *filesystem*, or as one that cannot be read."""
    held = None if filesystem is None else (str(tmp_path), filesystem)

    def mount_of(_directory: Path) -> tuple[str, str] | None:
        return held

    monkeypatch.setattr(index_commit, "mount_of", mount_of)


def _first_write(tmp_path: Path, index: Path, *, dataset: bool = True) -> None:
    """Append one row to the absent *index*, naming the dataset or leaving it to be found."""
    if not dataset:
        _rows_index(index).append([_row("a")])
        return
    rows = _rows_index(index)

    def append(base: pd.DataFrame) -> IndexBuild[None]:
        return rows.append_build(base, [_row("a")])

    _ = write_index_file(index, append, dataset_dir=tmp_path)


@pytest.mark.parametrize("filesystem", [*NETWORK_FILESYSTEMS, *OTHER_FILESYSTEMS])
def test_the_first_shared_write_on_a_network_mount_tracks_the_index(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    _on_mount(monkeypatch, tmp_path, filesystem)

    _first_write(tmp_path, index)

    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1]
    assert records[0]["base"] == records[0]["digest"] == content_digest(b"")
    assert records[1]["base"] == records[0]["digest"]
    assert records[1]["digest"] == content_digest(index.read_bytes())
    assert _file_keys(index) == ["a"]
    assert tracked_dataset_dir(OsView(), index, None) == tmp_path


def test_a_write_on_a_network_mount_finds_the_dataset_from_the_index(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".mosaic").mkdir()
    _on_mount(monkeypatch, tmp_path, "cifs")

    _first_write(tmp_path, index, dataset=False)

    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1]


def test_a_write_on_a_network_mount_outside_any_dataset_stays_untracked(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "nfs4")

    _first_write(tmp_path, index, dataset=False)

    assert _file_keys(index) == ["a"]
    assert list(tmp_path.rglob(".mosaic")) == []


def test_a_later_write_on_a_network_mount_adds_a_generation_over_the_last(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    _first_write(tmp_path, index)

    _rows_index(index).append([_row("b")])

    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1, 2]
    assert records[2]["base"] == records[1]["digest"]
    assert _keys(index) == ["a", "b"]


@pytest.mark.parametrize("filesystem", ["nfs", "cifs", "ceph"])
def test_a_write_that_changes_nothing_on_a_network_mount_makes_no_record(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    _on_mount(monkeypatch, tmp_path, filesystem)

    value = write_index_file(
        index, lambda _base: IndexBuild(None, "unchanged"), dataset_dir=tmp_path
    )

    assert value == "unchanged"
    assert records_of(tmp_path, index) == []
    assert not index.exists()


@pytest.mark.parametrize("filesystem", ["nfs", "cifs", "ceph"])
def test_a_write_past_the_fence_of_a_network_index_stops_until_the_file_is_accepted(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    _on_mount(monkeypatch, tmp_path, filesystem)
    _first_write(tmp_path, index)
    rows = _rows_index(index)
    rows.append([_row("b")])
    foreign = foreign_write(index, ["a"], key_row_frame("m"))
    before = records_of(tmp_path, index)

    with visibility_limit(0):
        with pytest.raises(IndexGenerationStale) as raised:
            rows.append([_row("c")])

    assert "writer outside the generation fence" in str(raised.value)
    assert f"mosaic runs commit -m dataset.yaml --accept-current {INDEX_NAME}" in str(
        raised.value
    )
    assert index.read_bytes() == foreign
    assert records_of(tmp_path, index) == before

    assert accepted_rows(accept_current(tmp_path, index)) == 1
    rows.append([_row("c")])

    assert _keys(index) == ["a", "m", "b", "c"]


@pytest.mark.parametrize("filesystem", [*LOCAL_DISKS, None])
def test_a_local_disk_or_an_unreported_mount_leaves_the_index_untracked_and_its_bytes_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filesystem: str | None
) -> None:
    _on_mount(monkeypatch, tmp_path, filesystem)
    (tmp_path / ".mosaic").mkdir()
    named = tmp_path / "named" / "index.csv"
    found = tmp_path / "found" / "index.csv"
    named.parent.mkdir()
    found.parent.mkdir()
    frame = pd.concat([key_row_frame("a"), key_row_frame("b")], ignore_index=True)
    expected = csv_text(frame).encode("utf-8")

    for path, dataset_dir in ((named, tmp_path), (found, None)):
        _ = write_index_file(
            path, lambda _base: IndexBuild(frame, None), dataset_dir=dataset_dir
        )

        assert path.read_bytes() == expected
        assert records_of(tmp_path, path) == []
    assert not (tmp_path / ".mosaic" / "index-generations").exists()
    assert not (tmp_path / ".mosaic" / "rows").exists()
    assert sorted(path.name for path in named.parent.iterdir()) == sorted(
        path.name for path in found.parent.iterdir()
    )


# --- A mount that refuses hard links ------------------------------------------


def _refusing_links(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """Make every hard link of this process fail with *code*, as a share without them does."""

    def refuse(_view: OsView, _source: Path, _target: Path) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(OsView, "link", refuse)


@pytest.fixture
def unfenced_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start with no dataset that this process warned about."""
    monkeypatch.setattr(index_commit, "_unfenced_datasets", set[Path]())


def _left_behind(tmp_path: Path, index: Path) -> list[str]:
    """The files under the dataset's generation and rows directories."""
    found = [
        path
        for directory in (
            generation_directory(tmp_path, index),
            tmp_path / ".mosaic" / "rows",
        )
        if directory.is_dir()
        for path in directory.rglob("*")
        if path.is_file()
    ]
    return sorted(path.name for path in found)


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP])
@pytest.mark.parametrize("filesystem", ["cifs", "nfs", "ceph"])
@pytest.mark.usefixtures("unfenced_warnings")
def test_a_network_mount_that_refuses_hard_links_writes_the_index_untracked_with_a_warning(
    tmp_path: Path,
    index: Path,
    monkeypatch: pytest.MonkeyPatch,
    filesystem: str,
    code: int,
) -> None:
    _on_mount(monkeypatch, tmp_path, filesystem)
    _refusing_links(monkeypatch, code)

    with pytest.warns(UserWarning, match="hard links") as caught:
        _first_write(tmp_path, index)

    assert len(caught) == 1
    assert str(tmp_path) in str(caught[0].message)
    assert _file_keys(index) == ["a"]
    assert records_of(tmp_path, index) == []
    assert _left_behind(tmp_path, index) == []
    assert [
        path.name for path in index.parent.iterdir() if path.name.endswith(".tmp")
    ] == []


@pytest.mark.usefixtures("unfenced_warnings")
def test_a_second_write_on_a_mount_that_refuses_hard_links_lands_the_same_way_without_a_warning(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    _refusing_links(monkeypatch, errno.EPERM)
    with pytest.warns(UserWarning, match="hard links"):
        _first_write(tmp_path, index)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rows_index(index).append([_row("b")])

    assert _file_keys(index) == ["a", "b"]
    assert records_of(tmp_path, index) == []
    assert _left_behind(tmp_path, index) == []


@pytest.mark.usefixtures("unfenced_warnings")
def test_an_index_with_records_on_a_mount_that_refuses_hard_links_still_raises(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    rows = _tracked_rows(tmp_path, index, "a")
    before = records_of(tmp_path, index)
    _refusing_links(monkeypatch, errno.EPERM)

    with pytest.raises(IndexFenceUnsupported):
        rows.append([_row("b")])

    assert records_of(tmp_path, index) == before
    assert _file_keys(index) == ["a"]


@pytest.mark.usefixtures("unfenced_warnings")
def test_a_mount_that_refuses_a_later_link_after_record_zero_raises_and_keeps_the_record(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    real = OsView.link
    links: list[Path] = []

    def link_once(view: OsView, source: Path, target: Path) -> None:
        if links:
            raise OSError(errno.EPERM, os.strerror(errno.EPERM))
        links.append(target)
        real(view, source, target)

    monkeypatch.setattr(OsView, "link", link_once)

    with pytest.raises(IndexFenceUnsupported):
        _first_write(tmp_path, index)

    assert [record["generation"] for record in records_of(tmp_path, index)] == [0]


@pytest.mark.usefixtures("unfenced_warnings")
def test_a_record_that_appears_before_the_fallback_takes_the_lock_stops_the_write(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    refusing = [True]

    def link(view: OsView, source: Path, target: Path) -> None:
        if refusing[0]:
            raise OSError(errno.EPERM, os.strerror(errno.EPERM))
        target.hardlink_to(source)

    monkeypatch.setattr(OsView, "link", link)
    real_lock = index_commit.index_lock
    locks: list[Path] = []

    @contextmanager
    def lock(path: Path) -> Generator[None]:
        locks.append(path)
        if len(locks) == 2:
            refusing[0] = False
            _ = commit_over(
                OsView(),
                tmp_path,
                path,
                lambda _base: GenerationBuild(key_row_frame("x"), None),
                SteppedClock(),
            )
            refusing[0] = True
        with real_lock(path):
            yield

    monkeypatch.setattr(index_commit, "index_lock", lock)

    with pytest.raises(IndexFenceUnsupported):
        _first_write(tmp_path, index)

    assert _file_keys(index) == ["x"]
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1]


@pytest.mark.usefixtures("unfenced_warnings")
def test_a_fallback_write_that_changes_no_rows_leaves_an_absent_index_absent(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _on_mount(monkeypatch, tmp_path, "cifs")
    _refusing_links(monkeypatch, errno.EPERM)
    params = params_record(INDEX_NAME, "r", "x")

    with pytest.warns(UserWarning, match="hard links"):
        _ = write_index_file(
            index,
            lambda _base: IndexBuild(None, None, mutations=[params]),
            dataset_dir=tmp_path,
        )

    assert not index.exists()
    assert records_of(tmp_path, index) == []
