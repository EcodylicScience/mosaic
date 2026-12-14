"""``write_index_file``: one function writes an index file and owns its lock.

The function takes the index's lock, reads the current rows, hands them to the
caller's ``build`` callback and writes what it returns atomically. The cases
here cover what a caller relies on: the bytes it writes, an index that stays
absent when nothing is written, a read under the lock, a dry run that touches
nothing, and the writers that went through a bare ``to_csv`` before.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    feature_index,
    feature_index_path,
)
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.index_lock import index_lock, lock_path_for
from mosaic.core.pipeline.label_series_index import (
    LABEL_SERIES_INDEX_COLUMNS,
    label_series_frame,
)
from mosaic.core.pipeline.markers import ATOMIC_TEMP_SUFFIX
from mosaic.core.pipeline.media_frame import media_index_frame
from mosaic.core.pipeline.media_index import (
    MEDIA_INDEX_COLUMNS,
    write_media_index_rows,
)
from mosaic.core.pipeline.rows_file import UpdateCells
from mosaic.core.pipeline.tracks_raw_index import (
    TRACKS_RAW_INDEX_COLUMNS,
    tracks_raw_index_frame,
)
from tests.helpers import make_dataset, observed, wait_for


def _rows(*keys: str) -> pd.DataFrame:
    return pd.DataFrame({"key": list(keys)})


def _write(index: Path, frame: pd.DataFrame) -> None:
    atomic_write(index, lambda path: frame.to_csv(path, index=False))


def _append(key: str):
    def build(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(pd.concat([base, _rows(key)], ignore_index=True), None)

    return build


# --- What is written -----------------------------------------------------------


def test_a_write_gives_the_bytes_atomic_write_gives_and_adds_only_dataset_lock_files_under_mosaic(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame({"run_id": ["a", "b"], "n_rows": [1, 20]})
    expected = tmp_path / "expected.csv"
    _write(expected, frame)
    index = tmp_path / "features" / "speed" / "index.csv"

    write_index_file(index, lambda base: IndexBuild(frame, None), dataset_dir=tmp_path)

    assert index.read_bytes() == expected.read_bytes()
    assert {path.name for path in (tmp_path / ".mosaic").iterdir()} <= {
        "dataset.lock",
        "dataset.lock.holders",
    }


def test_build_is_handed_every_cell_as_text(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    index.write_text("key,count,flag\n007,1.50,true\n,,\n")
    handed: list[pd.DataFrame] = []

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        handed.append(base)
        return IndexBuild(None, None)

    write_index_file(index, build)

    (base,) = handed
    assert base.to_dict("records") == [
        {"key": "007", "count": "1.50", "flag": "true"},
        {"key": "", "count": "", "flag": ""},
    ]


def test_an_unchanged_row_is_written_back_as_it_was_read(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"
    index.write_text("key,count\n007,1.50\n")

    write_index_file(index, _append("new"))

    assert index.read_text() == "key,count\n007,1.50\nnew,\n"


def test_the_value_of_a_build_is_returned(tmp_path: Path) -> None:
    index = tmp_path / "index.csv"

    value = write_index_file(index, lambda base: IndexBuild(_rows("a"), len(base)))

    assert value == 0
    assert write_index_file(index, lambda base: IndexBuild(base, len(base))) == 1


def test_an_absent_index_is_read_as_the_empty_frame(tmp_path: Path) -> None:
    index = tmp_path / "sub" / "index.csv"
    handed: list[pd.DataFrame] = []

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        handed.append(base)
        return IndexBuild(_rows("a"), None)

    write_index_file(index, build)

    assert [(len(frame), list(frame.columns)) for frame in handed] == [(0, [])]
    assert index.read_text() == "key\na\n"


@pytest.mark.parametrize("content", ["", "\n"], ids=["empty", "headerless"])
def test_an_index_without_a_header_is_read_as_the_empty_frame(
    tmp_path: Path, content: str
) -> None:
    index = tmp_path / "index.csv"
    index.write_text(content)

    write_index_file(index, _append("a"))

    assert index.read_text() == "key\na\n"


def test_a_failed_write_leaves_the_old_index_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "index.csv"
    _write(index, _rows("old"))
    before = index.read_bytes()

    def half_written(self: Path, data: bytes) -> int:
        _ = self.write_text("key\nhal")
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(Path, "write_bytes", half_written)

    with pytest.raises(OSError, match="disk full"):
        write_index_file(index, _append("new"))

    assert index.read_bytes() == before
    assert [p for p in tmp_path.iterdir() if p.name.endswith(ATOMIC_TEMP_SUFFIX)] == []


# --- A write that does not happen ----------------------------------------------


class _Boom(RuntimeError):
    pass


def _raises(base: pd.DataFrame) -> IndexBuild[None]:
    raise _Boom


def _writes_nothing(base: pd.DataFrame) -> IndexBuild[None]:
    return IndexBuild(None, None)


@pytest.mark.parametrize("existing", [False, True], ids=["absent", "existing"])
@pytest.mark.parametrize("outcome", ["raises", "no frame"])
def test_a_build_that_writes_nothing_leaves_the_index_as_it_was(
    tmp_path: Path, existing: bool, outcome: str
) -> None:
    index = tmp_path / "index.csv"
    before: tuple[bytes, int] | None = None
    if existing:
        index.write_text("key\nold\n")
        before = (index.read_bytes(), index.stat().st_mtime_ns)

    if outcome == "raises":
        with pytest.raises(_Boom):
            write_index_file(index, _raises)
    else:
        write_index_file(index, _writes_nothing)

    assert index.exists() is existing
    if before is not None:
        assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert lock_path_for(index.resolve()).exists()


@pytest.mark.parametrize("existing", [False, True], ids=["absent", "existing"])
def test_a_mutation_without_a_frame_leaves_the_index_as_it_was(
    tmp_path: Path, existing: bool
) -> None:
    index = tmp_path / "index.csv"
    before: tuple[bytes, int] | None = None
    if existing:
        index.write_text("key\nold\n")
        before = (index.read_bytes(), index.stat().st_mtime_ns)

    write_index_file(
        index,
        lambda base: IndexBuild(
            None,
            None,
            mutations=[
                UpdateCells(index="index.csv", family="F", run_id="r", values={})
            ],
        ),
    )

    assert index.exists() is existing
    if before is not None:
        assert (index.read_bytes(), index.stat().st_mtime_ns) == before


def test_an_empty_index_that_the_caller_made_is_left_when_nothing_is_written(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"
    index.write_bytes(b"")

    write_index_file(index, _writes_nothing)

    assert index.exists()


def test_a_second_writer_reads_the_absent_index_as_empty_after_the_first_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first takes the lock, which creates the index, and its build raises.

    The second opened the index before the first removed it and holds the lock
    after. It finds no file and writes its rows.
    """
    context = multiprocessing.get_context("fork")
    index = tmp_path / "index.csv"
    first_in_build = tmp_path / "first-in-build"
    second_waiting = tmp_path / "second-waiting"
    seen = tmp_path / "seen.json"

    def first() -> None:
        def build(base: pd.DataFrame) -> IndexBuild[None]:
            first_in_build.touch()
            wait_for(second_waiting.exists, 30, "the second writer never waited")
            raise _Boom

        try:
            write_index_file(index, build)
        except _Boom:
            sys.exit(7)

    def second() -> None:
        def build(base: pd.DataFrame) -> IndexBuild[None]:
            seen.write_text(json.dumps({"rows": len(base), "index": index.exists()}))
            return IndexBuild(_rows("second"), None)

        write_index_file(index, build)

    def note_waiting(fd: int, path: Path, timeout: float) -> None:
        second_waiting.touch()

    first_process = context.Process(target=first)
    first_process.start()
    wait_for(first_in_build.exists, 30, "the first writer never reached its build")
    # Patched after the first process forked, so only the second one notes that it
    # waits for the lock.
    real_acquire: Callable[[int, Path, float], None] = getattr(lock_module, "_acquire")
    monkeypatch.setattr(lock_module, "_acquire", observed(real_acquire, note_waiting))
    second_process = context.Process(target=second)
    second_process.start()
    first_process.join(60)
    second_process.join(60)

    assert first_process.exitcode == 7
    assert second_process.exitcode == 0
    assert json.loads(seen.read_text()) == {"rows": 0, "index": False}
    assert index.read_text() == "key\nsecond\n"


# --- The read happens under the lock -------------------------------------------


def test_build_is_handed_the_rows_as_they_are_once_the_lock_is_held(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"
    second = threading.Thread(target=write_index_file, args=(index, _append("second")))

    with index_lock(index):
        second.start()
        # The second writer waits for the lock. Whatever it read before waiting
        # would not hold this write.
        second.join(0.3)
        _write(index, _rows("first"))
    second.join(30)

    assert index.read_text() == "key\nfirst\nsecond\n"


# --- A caller that holds the index lock ------------------------------------------


def test_a_write_from_a_thread_that_holds_the_lock_of_the_index_is_refused(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"
    index.write_text("key\nold\n")
    called: list[None] = []

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        called.append(None)
        return IndexBuild(_rows("new"), None)

    with index_lock(index):
        with pytest.raises(RuntimeError, match="index.csv"):
            write_index_file(index, build)

    assert called == []
    assert index.read_text() == "key\nold\n"


def test_a_refused_write_to_an_absent_index_creates_nothing_of_its_own(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"

    with index_lock(index):
        with pytest.raises(RuntimeError):
            write_index_file(index, _append("a"), dataset_dir=tmp_path)

    assert not (tmp_path / ".mosaic").exists()


def test_a_write_beside_the_hold_of_another_index_goes_through(
    tmp_path: Path,
) -> None:
    held, written = tmp_path / "held.csv", tmp_path / "written.csv"

    with index_lock(held):
        write_index_file(written, _append("a"))

    assert written.read_text() == "key\na\n"


def test_a_dry_run_under_a_hold_of_the_lock_reads_as_it_always_did(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.csv"
    index.write_text("key\nold\n")

    with index_lock(index):
        value = write_index_file(
            index, lambda base: IndexBuild(_rows("new"), len(base)), dry_run=True
        )

    assert value == 1
    assert index.read_text() == "key\nold\n"


# --- A dry run ------------------------------------------------------------------


@pytest.mark.parametrize("existing", [False, True], ids=["absent", "existing"])
def test_a_dry_run_calls_build_writes_nothing_and_takes_no_lock(
    tmp_path: Path, existing: bool
) -> None:
    index = tmp_path / "index.csv"
    before: tuple[bytes, int] | None = None
    if existing:
        index.write_text("key\nold\n")
        before = (index.read_bytes(), index.stat().st_mtime_ns)

    value = write_index_file(
        index, lambda base: IndexBuild(_rows("new"), len(base)), dry_run=True
    )

    assert value == (1 if existing else 0)
    assert index.exists() is existing
    if before is not None:
        assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert not lock_path_for(index.resolve()).exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == (
        ["index.csv"] if existing else []
    )


# --- The pure frame of each writer ----------------------------------------------


def test_the_media_frame_is_what_the_writer_writes(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"extra": ["x"], **{column: [""] for column in reversed(MEDIA_INDEX_COLUMNS)}}
    )
    index = tmp_path / "index.csv"

    write_media_index_rows(index, frame)

    projected = media_index_frame(frame)
    assert list(projected.columns) == list(MEDIA_INDEX_COLUMNS)
    assert index.read_bytes() == projected.to_csv(index=False).encode()


def test_the_tracks_raw_frame_is_what_the_writer_writes(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "extra": ["x"],
            **{column: [""] for column in reversed(TRACKS_RAW_INDEX_COLUMNS)},
        }
    )
    index = tmp_path / "index.csv"

    projected = tracks_raw_index_frame(frame)
    write_index_file(index, lambda _base: IndexBuild(projected, None))

    assert list(projected.columns) == list(TRACKS_RAW_INDEX_COLUMNS)
    assert index.read_bytes() == projected.to_csv(index=False).encode()


def test_the_label_series_frame_is_what_the_writer_writes(tmp_path: Path) -> None:
    rows = [
        {"origin_uuid": "u", "key": "k", "revision": "10", "series": "second"},
        {"origin_uuid": "u", "key": "k", "revision": "9", "series": "first"},
    ]
    index = tmp_path / "index.csv"

    frame = label_series_frame(rows)
    write_index_file(index, lambda _base: IndexBuild(frame, None))

    assert list(frame.columns) == list(LABEL_SERIES_INDEX_COLUMNS)
    assert list(frame["series"][:2]) == ["first", "second"]
    assert index.read_bytes() == frame.to_csv(index=False).encode()


# --- The passes that rewrote an index in place -----------------------------------


def _absolute_feature_row(tmp_path: Path, prefix: str) -> tuple[Path, Path]:
    """A dataset whose feature index names its one file under *prefix*."""
    dataset = make_dataset(tmp_path / "ds")
    index_path = feature_index_path(dataset, "feat")
    index = feature_index(index_path)
    index.ensure()
    index.append(
        [
            FeatureIndexRow(
                run_id="r",
                feature="feat",
                version="0.1",
                group="g",
                sequence="s",
                abs_path=Path("features/feat/r/g__s.parquet"),
                n_rows=1,
                params_hash="h",
            )
        ]
    )
    frame = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    frame["abs_path"] = [f"{prefix}/{value}" for value in frame["abs_path"]]
    frame.to_csv(index_path, index=False)
    return dataset.base_dir, index_path


def _break_the_index_write(monkeypatch: pytest.MonkeyPatch) -> None:
    def half_written(self: Path, data: bytes) -> int:
        _ = self.write_text("run_id,fea")
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(Path, "write_bytes", half_written)


def test_rewrite_index_paths_with_a_failing_write_leaves_the_old_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.dataset import Dataset

    base, index_path = _absolute_feature_row(tmp_path, "/old/machine")
    before = index_path.read_bytes()
    dataset = Dataset(manifest_path=base / "dataset.yaml").load()
    _break_the_index_write(monkeypatch)

    with pytest.raises(OSError, match="disk full"):
        _ = dataset.rewrite_index_paths({"/old/machine": str(base)})

    assert index_path.read_bytes() == before
    leftovers = [
        p for p in index_path.parent.iterdir() if p.name.endswith(ATOMIC_TEMP_SUFFIX)
    ]
    assert leftovers == []


def test_make_portable_with_a_failing_write_leaves_the_old_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.dataset import Dataset

    base, index_path = _absolute_feature_row(tmp_path, str((tmp_path / "ds").resolve()))
    before = index_path.read_bytes()
    dataset = Dataset(manifest_path=base / "dataset.yaml").load()
    _break_the_index_write(monkeypatch)

    with pytest.raises(OSError, match="disk full"):
        _ = dataset.make_portable()

    assert index_path.read_bytes() == before
    leftovers = [
        p for p in index_path.parent.iterdir() if p.name.endswith(ATOMIC_TEMP_SUFFIX)
    ]
    assert leftovers == []


def test_a_pass_that_changes_no_path_leaves_no_lock_beside_the_index(
    tmp_path: Path,
) -> None:
    from mosaic.core.dataset import Dataset

    base, index_path = _absolute_feature_row(tmp_path, "/elsewhere")
    lock_path_for(index_path.resolve()).unlink(missing_ok=True)
    dataset = Dataset(manifest_path=base / "dataset.yaml").load()

    changed = dataset.rewrite_index_paths({"/old/machine": str(base)})

    assert changed == {}
    assert not lock_path_for(index_path.resolve()).exists()
