"""A process in attempt mode reads its own pending index changes.

An attempt records each index change in its rows file and applies none. Until a
commit, the indexes it wrote still hold the rows they held before, so a read of one
merges the process's own records over the committed file: the four reads of the
indexes a process writes (``IndexCSV.read``, ``read_tracks_index``, the inventory's
``IndexReader.frame`` and ``entry_keys.index_entries``), the decision of a write, and
the stamp that tells a held inventory its view moved. The records are the
process's alone. An earlier attempt's rows file is never read, and a process in
shared mode reads the committed file as it always did.
"""

from __future__ import annotations

import os
from contextlib import AbstractContextManager
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import EntryKeyCollisionError
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.entry_keys import (
    append_refusing_key_collision,
    index_entries,
)
from mosaic.core.pipeline.graph import PipelineRun, run_pipeline
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline import index_commit
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    hold_pending,
    pending_count,
    read_index_frame,
)
from mosaic.core.pipeline.index_stamp import IndexStamp
from mosaic.core.pipeline.inventory.cache import InventoryCache
from mosaic.core.pipeline.inventory._read import IndexReader
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.labels_index import LabelsIndexRow, labels_index
from mosaic.core.pipeline.labels_index import read_labels_index
from mosaic.core.pipeline.rows_file import FeatureParams
from mosaic.core.pipeline.tracks_index import (
    TracksIndexRow,
    read_tracks_index,
    tracks_index,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.scope import Scope
from tests.helpers import (
    add_track_sequences,
    chain_recipe,
    make_dataset,
    run_fresh,
    speed_recipe,
    track_table,
)

BATCH = "array-91"
FEATURE_RUN = "0.1-aaaaaaaaaa"


@pytest.fixture(autouse=True)
def on_a_local_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read every mount as unknown, which no mount rule warns for."""
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)


@pytest.fixture
def batch(monkeypatch: pytest.MonkeyPatch) -> str:
    """Put this process in attempt mode."""
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    return BATCH


def _index_path(ds: Dataset) -> Path:
    return ds.base_dir / "features" / "feat" / "index.csv"


def _row(ds: Dataset, sequence: str, *, run_id: str = FEATURE_RUN) -> FeatureIndexRow:
    """A feature index row whose output file exists."""
    output = ds.base_dir / f"{run_id}-{sequence}.parquet"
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


def _sequences(frame: pd.DataFrame) -> list[str]:
    return sorted(str(sequence) for sequence in frame["sequence"])


def _attempt(ds: Dataset) -> AbstractContextManager[JobContext]:
    return job_context(ds, kind="feature", target="speed")


# --- IndexCSV.read ---------------------------------------------------------------


def test_a_read_sees_an_append_to_an_index_that_is_absent(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        frame = index.read()

    assert _sequences(frame) == ["a"]
    assert not index.path.exists()


def test_a_read_merges_an_append_over_the_committed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    committed = index.path.read_bytes()
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        index.append([_row(ds, "b")])
        frame = index.read()

    assert _sequences(frame) == ["a", "b"]
    assert index.path.read_bytes() == committed


def test_a_read_keeps_the_types_the_committed_file_reads_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    reference = feature_index(ds.base_dir / "reference" / "index.csv")
    reference.append([_row(ds, "007"), _row(ds, "008")])
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "007")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        index.append([_row(ds, "008")])
        merged = index.read()

    expected = reference.read()
    assert list(merged["sequence"]) == ["007", "008"]
    assert dict(merged.dtypes) == dict(expected.dtypes)


def test_a_read_sees_a_drop_of_a_committed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a"), _row(ds, "b")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        _ = index.drop_entries(scope=Scope(entries=[("g", "a")]), run_id=FEATURE_RUN)
        frame = index.read()

    assert _sequences(frame) == ["b"]
    assert _sequences(pd.read_csv(index.path, dtype=str)) == ["a", "b"]


def test_a_read_sees_an_update_of_a_committed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        _ = index.update_cells(FEATURE_RUN, {"n_rows": "7"})
        frame = index.read()

    assert [int(cell) for cell in frame["n_rows"]] == [7]


def test_a_read_sees_a_finish_of_a_pending_row(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        before = index.read()
        index.mark_finished(FEATURE_RUN)
        after = index.read()

    assert list(before["finished_at"]) == [""]
    assert all(str(cell) for cell in after["finished_at"])


def test_a_read_with_a_run_id_finds_a_pending_run(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        frame = index.read(run_id=FEATURE_RUN)

    assert _sequences(frame) == ["a"]


def test_a_read_still_raises_for_an_index_nothing_was_recorded_for(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        with pytest.raises(FileNotFoundError):
            _ = index.read()


def test_a_read_sees_the_rows_of_an_attempt_that_has_ended_in_this_process(
    tmp_path: Path, batch: str
) -> None:
    """A second step of one process reads what the first step recorded."""
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
    with _attempt(ds):
        index.append([_row(ds, "b")])
        frame = index.read()

    assert _sequences(frame) == ["a", "b"]


def test_a_read_outside_an_attempt_of_a_process_in_attempt_mode_sees_the_rows(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])

    assert _sequences(index.read()) == ["a"]


def test_each_read_of_a_growing_overlay_equals_the_records_applied_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        index.append([_row(ds, "b")])
        assert _sequences(index.read()) == ["a", "b"]
        index.append([_row(ds, "c")])
        assert _sequences(index.read()) == ["a", "b", "c"]
        _ = index.drop_entries(scope=Scope(entries=[("g", "b")]), run_id=FEATURE_RUN)
        assert _sequences(index.read()) == ["a", "c"]
        index.append([_row(ds, "b")])
        assert _sequences(index.read()) == ["a", "b", "c"]


def test_a_committed_file_that_moves_under_the_overlay_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        index.append([_row(ds, "b")])
        assert _sequences(index.read()) == ["a", "b"]
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    index.append([_row(ds, "c")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    assert _sequences(index.read()) == ["a", "b", "c"]


# --- A write decides over the overlay -----------------------------------------------


def test_a_drop_counts_the_rows_the_attempt_appended(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        dropped = index.drop_entries(
            scope=Scope(entries=[("g", "a")]), run_id=FEATURE_RUN
        )

    assert _sequences(dropped) == ["a"]


def test_an_update_counts_the_rows_the_attempt_appended(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a"), _row(ds, "b")])
        rewritten = index.update_cells(FEATURE_RUN, {"n_rows": "3"})

    assert rewritten == 2


def test_every_attempt_write_reads_the_committed_rows_it_decides_over(
    tmp_path: Path, batch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    reads: list[Path] = []
    committed_read = index_commit.read_committed_index

    def counted(path: Path) -> pd.DataFrame:
        reads.append(path)
        return committed_read(path)

    monkeypatch.setattr(index_commit, "read_committed_index", counted)

    with _attempt(ds):
        for sequence in ("a", "b", "c"):
            index.append([_row(ds, sequence)])

    assert len(reads) == 3


def test_a_write_decides_over_the_committed_rows_its_read_returns_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A committed row that shows up while the file's stat is unchanged is seen."""
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    extra = feature_index(ds.base_dir / "other" / "index.csv")
    extra.append([_row(ds, "z")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    committed_read = index_commit.read_committed_index
    calls: list[int] = []

    def late(path: Path) -> pd.DataFrame:
        calls.append(1)
        frame = committed_read(path)
        if len(calls) < 3:
            return frame
        return pd.concat([frame, read_index_frame(extra.path)], ignore_index=True)

    monkeypatch.setattr(index_commit, "read_committed_index", late)

    with _attempt(ds):
        index.append([_row(ds, "b")])
        index.append([_row(ds, "c")])
        dropped = index.drop_entries(
            scope=Scope(entries=[("g", "z")]), run_id=FEATURE_RUN
        )

    assert _sequences(dropped) == ["z"]


def test_forgetting_the_pending_rows_of_one_index_leaves_the_others(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    first = feature_index(_index_path(ds))
    second = feature_index(ds.base_dir / "features" / "other" / "index.csv")

    with _attempt(ds):
        first.append([_row(ds, "a")])
        second.append([_row(ds, "b")])
        forget_pending(first.path)

        assert pending_count(first.path) == 0
        assert pending_count(second.path) == 1
        assert _sequences(second.read()) == ["b"]
        with pytest.raises(FileNotFoundError):
            _ = first.read()
        forget_pending()
        assert pending_count(second.path) == 0


def test_a_record_that_changes_no_rows_is_not_held(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    hold_pending(
        ds.base_dir,
        [FeatureParams("features/feat/index.csv", FEATURE_RUN, {"feature": "feat"})],
    )

    assert pending_count(index.path) == 0


# --- read_tracks_index and read_labels_index ------------------------------------------


def _write_tracks_row(ds: Dataset, group: str, sequence: str) -> None:
    run_id = "convert-x.0.1-aaaaaaaaaa"
    out = ds.base_dir / f"{group}__{sequence}.parquet"
    track_table(group, sequence, n_rows=3).to_parquet(out)
    write_tracks_row(
        ds,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=out,
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=3,
        carries_tracklets=None,
    )


def test_the_tracks_index_reads_the_rows_the_attempt_wrote(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with _attempt(ds):
        _write_tracks_row(ds, "g", "a")
        frame = read_tracks_index(ds)

    assert _sequences(frame) == ["a"]
    assert not tracks_index_path(ds).exists()


def test_the_tracks_index_merges_over_the_committed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _write_tracks_row(ds, "g", "a")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with _attempt(ds):
        _write_tracks_row(ds, "g", "b")
        frame = read_tracks_index(ds)

    assert _sequences(frame) == ["a", "b"]
    assert set(read_tracks_index(ds).columns) == set(frame.columns)


def test_the_labels_index_reads_the_rows_the_attempt_wrote(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    path = ds.get_root("labels") / "behavior" / "index.csv"
    table = ds.base_dir / "labels.parquet"
    table.touch()

    with _attempt(ds):
        labels_index(path).append(
            [
                LabelsIndexRow(
                    abs_path=table,
                    run_id="v1",
                    group="g",
                    sequence="a",
                    producer="convert-labels-x",
                    label_kind="behavior",
                )
            ]
        )
        frame = read_labels_index(ds, "behavior")

    assert _sequences(frame) == ["a"]
    assert not path.exists()


# --- entry_keys ---------------------------------------------------------------------


def test_the_entries_of_an_index_include_the_pending_rows(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        entries = index_entries(index.path)

    assert entries == {("g", "a")}


def test_a_key_collision_is_checked_over_the_committed_index_and_the_overlay(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = tracks_index(tracks_index_path(ds))
    out = ds.base_dir / "out.parquet"
    out.touch()

    def row(group: str, sequence: str) -> TracksIndexRow:
        return TracksIndexRow(
            abs_path=out,
            run_id="v1",
            group=group,
            sequence=sequence,
            producer="convert-x",
            std_format="mosaic_v1",
            n_rows=1,
        )

    with _attempt(ds):
        append_refusing_key_collision(ds, index, [row("a", "b")], [("a", "b")])
        with pytest.raises(EntryKeyCollisionError):
            append_refusing_key_collision(ds, index, [row("", "a__b")], [("", "a__b")])
        assert _sequences(index.read()) == ["b"]


# --- IndexReader.frame and the held inventory ----------------------------------------


def test_a_frame_read_through_the_inventory_reader_sees_the_pending_rows(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        reader = IndexReader()
        frame = reader.frame(index.path, lambda: index.read())

    assert _sequences(frame) == ["a"]


def test_the_stamp_of_an_index_moves_with_the_pending_rows(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))

    with _attempt(ds):
        index.append([_row(ds, "a")])
        first = IndexReader()
        _ = first.frame(index.path, lambda: index.read())
        index.append([_row(ds, "b")])
        second = IndexReader()
        _ = second.frame(index.path, lambda: index.read())

    assert first.stamps() != second.stamps()
    assert not index.path.exists()


def test_a_held_inventory_notices_a_row_that_is_only_pending(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))
    cache = InventoryCache(ds)
    _ = cache.get()
    assert cache.revalidate().changed == ()

    with _attempt(ds):
        _write_tracks_row(ds, "g", "b")
        report = cache.revalidate()

    assert tracks_index_path(ds) in report.changed


# --- The pipeline ---------------------------------------------------------------------


def _states(done: PipelineRun) -> list[str]:
    return [outcome.state for outcome in done.outcomes]


def test_a_step_of_a_pipeline_reads_its_own_rows_and_is_not_stalled(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))

    done = run_pipeline(ds, speed_recipe())

    (outcome,) = done.outcomes
    assert outcome.state == "ran"
    assert (outcome.covered, outcome.target) == (2, 2)


def test_a_second_step_of_one_process_reads_the_rows_of_the_first(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"), n_rows=60)

    done = run_pipeline(ds, chain_recipe())

    assert _states(done) == ["ran", "ran"]


# --- Whose records are read -----------------------------------------------------------

_EARLIER_ATTEMPT = """
import sys
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.job import JobContext, job_context

ds = Dataset(manifest_path=Path(sys.argv[1])).load()
output = Path(sys.argv[2])
output.touch()
row = FeatureIndexRow(
    abs_path=output, run_id="0.1-aaaaaaaaaa", feature="feat", version="0.1",
    group="g", sequence="earlier", params_hash="aaaaaaaaaa",
)
with job_context(ds, kind="feature", target="t"):
    feature_index(Path(sys.argv[3])).append([row])
"""


def test_an_earlier_attempts_rows_file_is_not_read(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    earlier_output = ds.base_dir / "earlier.parquet"

    _ = run_fresh(
        _EARLIER_ATTEMPT,
        args=[str(ds.manifest_path), str(earlier_output), str(index.path)],
        env={**os.environ, ROWS_BATCH_VARIABLE: BATCH},
    )
    assert list((ds.base_dir / ".mosaic" / "rows" / BATCH).glob("*.jsonl"))

    with _attempt(ds):
        index.append([_row(ds, "own")])
        frame = index.read()
        entries = index_entries(index.path)

    assert _sequences(frame) == ["own"]
    assert entries == {("g", "own")}


def test_the_records_of_another_dataset_are_not_read(
    tmp_path: Path, batch: str
) -> None:
    first = make_dataset(tmp_path / "first")
    second = make_dataset(tmp_path / "second")

    with _attempt(first):
        feature_index(_index_path(first)).append([_row(first, "a")])
    with _attempt(second):
        assert not _index_path(second).exists()
        with pytest.raises(FileNotFoundError):
            _ = feature_index(_index_path(second)).read()
        assert index_entries(_index_path(second)) == set()


# --- Shared mode ----------------------------------------------------------------------


def test_a_process_in_shared_mode_reads_the_committed_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    index.append([_row(ds, "a")])
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    with _attempt(ds):
        index.append([_row(ds, "b")])
        _ = index.drop_entries(scope=Scope(entries=[("g", "a")]), run_id=FEATURE_RUN)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)

    assert _sequences(index.read()) == ["a"]
    assert index_entries(index.path) == {("g", "a")}
    reader = IndexReader()
    _ = reader.frame(index.path, lambda: index.read())
    assert reader.stamps()[index.path.resolve()] == IndexStamp.of(index.path)


def test_a_process_in_shared_mode_stamps_an_index_as_the_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(_index_path(ds))
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    with _attempt(ds):
        index.append([_row(ds, "a")])
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)

    cache = InventoryCache(ds)
    _ = cache.get()
    assert cache.revalidate().changed == ()
