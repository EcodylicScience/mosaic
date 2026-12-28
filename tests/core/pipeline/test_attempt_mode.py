"""Attempt mode: a process that names a batch records its index changes.

``MOSAIC_ROWS_BATCH`` puts a process in attempt mode. The process that opens the
attempt's ``job_context`` creates a rows file before it writes ``started``,
acknowledges each append with a ``rows`` event, and ends the file before its
terminal event. An index write records its change in that file and writes nothing,
and a write that names no change, or that another process makes, is refused.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import warnings
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraKey,
    write_camera_files,
)
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    DirectIndexWriteRefused,
    IndexBuild,
    UnprobedMountWarning,
    write_index_file,
)
from mosaic.core.pipeline import job as job_module
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.media_index import MEDIA_INDEX_COLUMNS, write_media_index_rows
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    Finish,
    RowsRead,
    UpdateCells,
    parse_rows_file,
)
from mosaic.core.scope import Scope
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    LossyFeature,
    add_track_sequences,
    all_logged_events,
    make_dataset,
    read_mounts_as_local,
    run_child,
    run_fresh,
    tag_table,
    write_tags,
)


BATCH = "array-77"
ATTEMPT = "01J00000000000000000000009"


@pytest.fixture
def batch(monkeypatch: pytest.MonkeyPatch) -> str:
    """Put this process in attempt mode, in the batch :data:`BATCH`."""
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    return BATCH


def _row(tmp_path: Path, sequence: str = "s", run_id: str = "0.1-aaaaaaaaaa"):
    """A feature index row whose output file exists."""
    output = tmp_path / f"{sequence}.parquet"
    output.touch()
    return FeatureIndexRow(
        abs_path=output,
        run_id=run_id,
        feature="feat",
        version="0.1",
        group="g",
        sequence=sequence,
        params_hash="aaaaaaaaaa",
    )


def _rows_files(ds: Dataset, name: str = BATCH) -> list[Path]:
    return sorted((ds.base_dir / ".mosaic" / "rows" / name).glob("*.jsonl"))


def _read(path: Path) -> RowsRead:
    return parse_rows_file(path.read_bytes())


def _feature_index_path(ds: Dataset) -> Path:
    return ds.base_dir / "features" / "feat" / "index.csv"


def _events(ds: Dataset, execution_id: str) -> list[dict[str, object]]:
    return all_logged_events(ds.base_dir, execution_id)


# --- A rowed entry names the run it is rowed in ---------------------------------


def test_an_entry_marked_rowed_before_the_run_is_named_is_refused_in_attempt_mode(
    tmp_path: Path, batch: str
) -> None:
    del batch
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        with pytest.raises(RuntimeError, match="names its run"):
            ctx.entry_ended(1, 1, "g__s", None, rowed=True)
        ctx.set_run_id("0.1-aaaaaaaaaa")
        ctx.entry_ended(1, 1, "g__s", None, rowed=True)

    ended = [
        event for event in _events(ds, ctx.execution_id) if event["ev"] == "entry_end"
    ]
    assert [(event["key"], event["rowed"]) for event in ended] == [("g__s", True)]


def test_an_entry_ended_without_a_row_needs_no_run_id_in_attempt_mode(
    tmp_path: Path, batch: str
) -> None:
    del batch
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        ctx.entry_ended(1, 1, "g__s", None)


def test_an_entry_marked_rowed_without_a_run_id_is_accepted_in_shared_mode(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        ctx.entry_ended(1, 1, "g__s", None, rowed=True)


# --- The started event and the file it names ------------------------------------


def test_started_names_the_batch_and_the_rows_file(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        pass

    (started,) = [
        event for event in _events(ds, ctx.execution_id) if event["ev"] == "started"
    ]
    (file,) = _rows_files(ds)
    assert started["rows_batch"] == BATCH
    assert started["rows_file"] == file.name
    assert file.name.startswith(f"{ctx.execution_id}.")
    header = _read(file).header
    assert header is not None
    assert (header.batch, header.execution_id) == (BATCH, ctx.execution_id)


def test_the_snapshot_carries_the_batch_of_the_attempt(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        pass

    snapshot = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snapshot is not None
    assert snapshot["rows_batch"] == BATCH


def test_an_attempt_outside_a_batch_records_no_rows_and_names_none(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        feature_index(_feature_index_path(ds)).append([_row(tmp_path)])

    (started,) = [
        event for event in _events(ds, ctx.execution_id) if event["ev"] == "started"
    ]
    assert "rows_batch" not in started and "rows_file" not in started
    assert not (ds.base_dir / ".mosaic" / "rows").exists()
    assert _feature_index_path(ds).exists()
    snapshot = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snapshot is not None
    assert snapshot["rows_batch"] == ""


@pytest.mark.parametrize("name", ["direct", "Direct", "has space", "a/b"])
def test_a_variable_that_names_no_batch_refuses_the_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, name)

    with pytest.raises(ValueError, match=ROWS_BATCH_VARIABLE):
        with job_context(ds, kind="feature", target="speed"):
            pass

    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_an_untracked_attempt_in_a_batch_is_refused_at_its_start(
    tmp_path: Path, batch: str
) -> None:
    """An attempt that keeps no run-log has nowhere to acknowledge rows."""
    ds = make_dataset(tmp_path)
    ran = False

    with pytest.raises(RuntimeError, match=f"{ROWS_BATCH_VARIABLE}.*untracked"):
        with job_context(ds, kind="feature", target="speed", track=False):
            ran = True

    assert not ran
    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_an_attempt_whose_run_log_cannot_be_opened_is_refused_at_its_start(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(job_module, "JsonlRunLog", refuse)

    with pytest.raises(
        RuntimeError, match=f"{ROWS_BATCH_VARIABLE}.*could not be opened.*read-only"
    ):
        with job_context(ds, kind="feature", target="speed"):
            pass

    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_an_empty_variable_is_shared_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "")

    with job_context(ds, kind="feature", target="speed"):
        feature_index(_feature_index_path(ds)).append([_row(tmp_path)])

    assert _feature_index_path(ds).exists()


# --- The order of the file, the run-log and the disk ------------------------------


def _watch_rows_file_syncs(
    monkeypatch: pytest.MonkeyPatch, ds: Dataset
) -> list[list[object]]:
    """Record the events the run-log holds at each ``fsync`` of a rows file.

    Returns:
        The list that gains one entry per ``fsync`` of a rows file: the event names
        of every run-log of the dataset at that moment, in file order.
    """
    seen: list[list[object]] = []
    real_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        status = os.fstat(descriptor)
        rows = (ds.base_dir / ".mosaic" / "rows").glob("*/*.jsonl")
        if any(path.stat().st_ino == status.st_ino for path in rows):
            logs = sorted(run_log_dir(ds.base_dir).glob("*.jsonl"))
            names: list[object] = []
            for log in logs:
                names.extend(
                    json.loads(line)["ev"] for line in log.read_text().splitlines()
                )
            seen.append(names)
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    return seen


def test_the_header_is_synced_before_started_and_the_trailer_before_the_terminal_event(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    syncs = _watch_rows_file_syncs(monkeypatch, ds)

    with job_context(ds, kind="feature", target="speed"):
        pass

    header_sync, trailer_sync = syncs
    assert "started" not in header_sync
    assert "started" in trailer_sync and "finished" not in trailer_sync


def test_each_append_is_synced_before_the_rows_event_that_acknowledges_it(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    syncs = _watch_rows_file_syncs(monkeypatch, ds)
    index = feature_index(_feature_index_path(ds))

    with job_context(ds, kind="feature", target="speed") as ctx:
        index.append([_row(tmp_path, "a")])
        index.append([_row(tmp_path, "b")])

    _header, first, second, _trailer = syncs
    assert first.count("rows") == 0
    assert second.count("rows") == 1
    rows = [e for e in _events(ds, ctx.execution_id) if e["ev"] == "rows"]
    (file,) = _rows_files(ds)
    assert [(e["file"], e["count"]) for e in rows] == [
        (file.name, 1),
        (file.name, 2),
    ]


def test_the_terminal_event_names_the_final_counts_after_the_trailer(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))

    with job_context(ds, kind="feature", target="speed") as ctx:
        index.append([_row(tmp_path, "a")])
        index.append([_row(tmp_path, "b")])

    events = _events(ds, ctx.execution_id)
    (file,) = _rows_files(ds)
    assert events[-1]["ev"] == "finished"
    assert events[-1]["rows_final"] == {file.name: 2}
    read = _read(file)
    assert read.trailer is not None and read.trailer.count == 2
    assert [type(record.mutation) for record in read.records] == [Append, Append]


def test_a_failed_attempt_ends_its_rows_file_and_names_its_counts(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))

    with pytest.raises(RuntimeError, match="boom"):
        with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT):
            index.append([_row(tmp_path)])
            raise RuntimeError("boom")

    (file,) = _rows_files(ds)
    last = _events(ds, ATTEMPT)[-1]
    assert last["ev"] == "failed" and last["rows_final"] == {file.name: 1}
    assert _read(file).trailer is not None


def test_a_cancelled_attempt_ends_its_rows_file_and_names_its_counts(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT):
            raise KeyboardInterrupt

    (file,) = _rows_files(ds)
    last = _events(ds, ATTEMPT)[-1]
    assert last["ev"] == "cancelled" and last["rows_final"] == {file.name: 0}


def test_an_attempt_that_records_nothing_still_ends_a_file_of_no_records(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed") as ctx:
        pass

    (file,) = _rows_files(ds)
    assert _events(ds, ctx.execution_id)[-1]["rows_final"] == {file.name: 0}
    assert not any(event["ev"] == "rows" for event in _events(ds, ctx.execution_id))


def test_a_resumed_attempt_writes_a_second_file(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))
    execution_id = "01J00000000000000000000001"

    with job_context(ds, kind="feature", target="speed", execution_id=execution_id):
        index.append([_row(tmp_path, "a")])
    with job_context(ds, kind="feature", target="speed", execution_id=execution_id):
        index.append([_row(tmp_path, "b")])

    first, second = _rows_files(ds)
    assert first.name != second.name
    assert first.name.startswith(execution_id) and second.name.startswith(execution_id)
    started = [e for e in _events(ds, execution_id) if e["ev"] == "started"]
    assert sorted(str(e["rows_file"]) for e in started) == [first.name, second.name]
    assert len(_read(first).records) == len(_read(second).records) == 1


# --- Which process records ---------------------------------------------------------

_SETUP = """
import os
import sys
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraKey,
    write_camera_files,
)
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.index_commit import DirectIndexWriteRefused
from mosaic.core.pipeline.job import job_context

ds = Dataset(manifest_path=Path(sys.argv[1])).load()
output = Path(sys.argv[2])
output.touch()
row = FeatureIndexRow(
    abs_path=output, run_id="r", feature="feat", version="0.1", group="g",
    sequence="s", params_hash="h",
)
index = feature_index(Path(sys.argv[3]))
"""

_FORKED_CHILD_APPENDS = (
    _SETUP
    + """
with job_context(ds, kind="feature", target="t"):
    pid = os.fork()
    if pid == 0:
        try:
            index.append([row])
        except DirectIndexWriteRefused:
            os._exit(0)
        except BaseException:
            os._exit(4)
        os._exit(3)
    _, status = os.waitpid(pid, 0)
    index.append([row])
print(os.waitstatus_to_exitcode(status))
"""
)

_PROCESS_WITHOUT_AN_ATTEMPT_APPENDS = (
    _SETUP
    + """
try:
    index.append([row])
except DirectIndexWriteRefused:
    print("refused")
else:
    print("recorded")
"""
)


def _fresh_environment() -> dict[str, str]:
    return {**os.environ, ROWS_BATCH_VARIABLE: BATCH}


def test_an_index_mutator_in_a_forked_child_raises_and_the_parent_still_records(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    index_path = _feature_index_path(ds)

    exit_code = run_fresh(
        _FORKED_CHILD_APPENDS,
        args=[str(ds.manifest_path), str(tmp_path / "out.parquet"), str(index_path)],
        env=_fresh_environment(),
    )

    assert exit_code == "0"
    (file,) = _rows_files(ds)
    assert len(_read(file).records) == 1
    assert not index_path.exists()


def test_an_index_mutator_in_a_process_that_opened_no_attempt_raises(
    tmp_path: Path,
) -> None:
    """A spawned pool worker inherits the variable and opens no attempt."""
    ds = make_dataset(tmp_path)
    index_path = _feature_index_path(ds)

    answer = run_fresh(
        _PROCESS_WITHOUT_AN_ATTEMPT_APPENDS,
        args=[str(ds.manifest_path), str(tmp_path / "out.parquet"), str(index_path)],
        env=_fresh_environment(),
    )

    assert answer == "refused"
    assert not index_path.exists()
    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_the_refusal_of_a_process_without_an_attempt_is_an_error_it_sees(
    tmp_path: Path,
) -> None:
    """A whole-file write by a process that opened no attempt fails, as an error."""
    ds = make_dataset(tmp_path)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file\n"
        "import pandas as pd\n"
        "write_index_file(Path(sys.argv[1]),"
        " lambda base: IndexBuild(pd.DataFrame({'a': ['1']}), None))\n"
    )

    completed = run_child(
        [sys.executable, "-c", code, str(ds.base_dir / "x.csv")],
        env=_fresh_environment(),
    )

    assert completed.returncode != 0
    assert "DirectIndexWriteRefused" in completed.stderr


# --- Direct writers ----------------------------------------------------------------


def test_a_series_revision_is_refused_and_leaves_no_revision_directory(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    table = tag_table({("g", "s1"): {"treatment": "a"}}, {"treatment": "categorical"})

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused):
            _ = write_tags(ds, table)

    series_root = ds.get_root("labels_raw") / "tags"
    assert not list(series_root.rglob("rev*")) if series_root.exists() else True


def test_an_arena_layout_is_refused_and_writes_no_layout_file(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("", "solo"))
    layout = ArenaLayout(
        width=200,
        height=100,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=200, y1=100)),),
    )

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused):
            _ = ds.set_arena_layout(layout, group="", sequence="solo")

    assert not list(ds.get_root("arenas").glob("*.json"))


def test_a_camera_file_is_refused_and_writes_no_file(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("", "solo"))
    camera_file = CameraFile(
        key=CameraKey("", "solo", "left"),
        digest="d",
        width=640,
        height=480,
        provenance="declared",
        rig="r",
        text="{}",
    )

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused):
            _ = write_camera_files(
                ds, "calibration", [camera_file], replace_recordings=True
            )

    assert not [path for path in ds.get_root("cameras").rglob("*") if path.is_file()]


def test_a_write_outside_the_job_context_is_refused_and_says_who_writes(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))
    refused: list[str] = []

    def write() -> None:
        try:
            index.append([_row(tmp_path)])
        except DirectIndexWriteRefused as error:
            refused.append(str(error))

    with job_context(ds, kind="feature", target="speed"):
        worker = threading.Thread(target=write)
        worker.start()
        worker.join()

    (message,) = refused
    assert "the thread of the job writes index changes" in message
    assert "its pool workers, threads or processes, return their rows to it" in message
    assert "process that opened" not in message


def test_a_media_index_write_is_refused(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index_path = ds.base_dir / "media" / "index.csv"
    frame = pd.DataFrame([{column: "" for column in MEDIA_INDEX_COLUMNS}])

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused):
            write_media_index_rows(index_path, frame)

    assert not index_path.exists()


def test_a_whole_file_replacement_is_refused_in_the_attempt(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused, match="replaces the whole index"):
            index.replace([_row(tmp_path)])

    assert not index.path.exists()


def test_an_index_outside_the_dataset_is_refused(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path / "ds")
    elsewhere = feature_index(tmp_path / "elsewhere" / "index.csv")

    with job_context(ds, kind="feature", target="speed"):
        with pytest.raises(DirectIndexWriteRefused, match="outside the dataset"):
            elsewhere.append([_row(tmp_path)])

    assert not elsewhere.path.exists()


def test_a_write_that_changes_nothing_is_not_refused(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="speed"):
        value = write_index_file(
            ds.base_dir / "x.csv", lambda base: IndexBuild(None, "kept")
        )

    assert value == "kept"
    assert not (ds.base_dir / "x.csv").exists()


def test_a_dry_run_in_attempt_mode_reads_and_writes_nothing(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))
    seen: list[int] = []

    with job_context(ds, kind="feature", target="speed"):
        _ = write_index_file(
            index.path,
            lambda base: IndexBuild(pd.DataFrame({"a": ["1"]}), seen.append(len(base))),
            dry_run=True,
        )

    assert seen == [0]
    assert not index.path.exists()


# --- What is recorded, and what is not written ------------------------------------


def test_ensure_and_an_append_leave_the_index_and_its_lock_absent(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))

    with job_context(ds, kind="feature", target="speed"):
        index.ensure()
        index.append([_row(tmp_path)])

    assert not index.path.exists()
    assert not index.path.with_name("index.csv.lock").exists()
    assert not index.path.parent.exists()
    (file,) = _rows_files(ds)
    (record,) = _read(file).records
    assert isinstance(record.mutation, Append)
    assert record.mutation.index == "features/feat/index.csv"
    assert record.mutation.family == "FeatureIndexRow"
    (cells,) = record.mutation.cells
    assert (cells["run_id"], cells["sequence"]) == ("0.1-aaaaaaaaaa", "s")


def test_an_append_over_an_existing_index_leaves_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))
    index.append([_row(tmp_path, "a")])
    before = index.path.read_bytes()
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with job_context(ds, kind="feature", target="speed"):
        index.append([_row(tmp_path, "b")])

    assert index.path.read_bytes() == before


def test_a_drop_an_update_and_a_finish_are_recorded_for_an_absent_index(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_feature_index_path(ds))

    with job_context(ds, kind="feature", target="speed"):
        _ = index.drop_entries(scope=Scope(entries=[("g", "s")]), run_id="r1")
        _ = index.update_cells("r1", {"n_rows": "7"})
        index.mark_finished("r1")

    assert not index.path.exists()
    (file,) = _rows_files(ds)
    kinds = [type(record.mutation) for record in _read(file).records]
    assert kinds == [DropEntries, UpdateCells, Finish]


# --- Entries that owe a row ---------------------------------------------------------


def test_a_feature_run_marks_the_entries_whose_row_it_owes(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"), ("g", "c"))

    result = ds.run_feature(LossyFeature(fail_on=("b",)))

    assert result.execution_id is not None
    ended = [
        event
        for event in _events(ds, result.execution_id)
        if event["ev"] == "entry_end"
    ]
    assert sorted(str(event["key"]) for event in ended) == ["g__a", "g__c"]
    assert all(event.get("rowed") is True for event in ended)


def test_an_entry_end_without_a_row_is_not_marked(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    with job_context(ds, kind="feature", target="t") as ctx:
        ctx.entry_ended(1, 2, "g__a", None)
        ctx.entry_ended(2, 2, "g__b", None, rowed=True)

    ended = [
        event for event in _events(ds, ctx.execution_id) if event["ev"] == "entry_end"
    ]
    assert ["rowed" in event for event in ended] == [False, True]


# --- The mount rule ------------------------------------------------------------------


def _mounted(monkeypatch: pytest.MonkeyPatch, path: Path, filesystem: str) -> None:
    """Report *path* as a mount of the filesystem type *filesystem*."""
    mountinfo = "\n".join(
        [
            "22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
            f"512 22 0:61 / {path.resolve()} rw,relatime shared:300 - {filesystem} "
            "//server/share rw",
        ]
    )
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: mountinfo)


@pytest.mark.parametrize(
    "filesystem", ["cifs", "smb3", "ceph", "lustre", "fuse.sshfs", "9p"]
)
def test_an_attempt_on_an_unprobed_mount_warns_and_names_it(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    ds = make_dataset(tmp_path)
    _mounted(monkeypatch, tmp_path, filesystem)

    with pytest.warns(UnprobedMountWarning, match=filesystem) as caught:
        with job_context(ds, kind="feature", target="speed"):
            pass

    assert str(tmp_path.resolve()) in str(caught[0].message)


def test_an_attempt_on_a_caching_cifs_mount_records_its_rows_and_is_not_refused(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _mounted(monkeypatch, tmp_path, "cifs")
    index = feature_index(_feature_index_path(ds))

    with pytest.warns(UnprobedMountWarning, match="cifs"):
        with job_context(ds, kind="feature", target="speed"):
            index.append([_row(tmp_path)])

    (file,) = _rows_files(ds)
    assert [type(record.mutation) for record in _read(file).records_before_gap] == [
        Append
    ]
    assert not index.path.exists()


@pytest.mark.parametrize("filesystem", ["nfs", "nfs4", "gpfs", "ext4", "xfs", "tmpfs"])
def test_an_attempt_on_a_probed_mount_or_a_local_disk_does_not_warn(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch, filesystem: str
) -> None:
    ds = make_dataset(tmp_path)
    _mounted(monkeypatch, tmp_path, filesystem)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnprobedMountWarning)
        with job_context(ds, kind="feature", target="speed"):
            pass


def test_a_process_outside_attempt_mode_does_not_warn_on_any_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _mounted(monkeypatch, tmp_path, "cifs")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnprobedMountWarning)
        with job_context(ds, kind="feature", target="speed"):
            pass


def test_an_unreadable_mount_table_does_not_warn(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    read_mounts_as_local(monkeypatch)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnprobedMountWarning)
        with job_context(ds, kind="feature", target="speed"):
            pass
