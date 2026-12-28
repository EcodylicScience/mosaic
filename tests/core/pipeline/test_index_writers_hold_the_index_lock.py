"""A writer whose decision reads an index makes it inside the write of that index.

Each writer here refuses, numbers or amends over the rows it is handed. The rows are
read under the lock that ``write_index_file`` takes, so a second writer waits for the
first and decides over what the first wrote.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, EntryKeyCollisionError
from mosaic.core.pipeline import entry_keys
from mosaic.core.pipeline.arena_index import arena_index_path
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraKey,
    camera_index_path,
    write_camera_files,
)
from mosaic.core.pipeline.entry_keys import append_refusing_key_collision
from mosaic.core.pipeline.index_csv import IndexCSV, SchemaRowBase
from mosaic.core.pipeline.index_lock import index_lock, lock_path_for
from mosaic.core.pipeline.label_series import TAGS_SERIES
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.sequence_index import sequence_label_path
from tests.helpers import (
    MediaClip,
    add_track_sequences,
    make_dataset,
    tag_table,
    write_media_index,
    write_tags,
)

WAIT_SECONDS = 0.3
"""How long a writer is given to run past a lock that another holder has."""


def _waits_for_the_lock(index_path: Path, write: Callable[[], object]) -> None:
    """Assert that *write* does not finish while another holder has *index_path*'s lock.

    The holder releases after a pause, and *write* then finishes without an error.
    """
    done = threading.Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            _ = write()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=run)
    with index_lock(index_path):
        thread.start()
        assert not done.wait(WAIT_SECONDS), "the write ran under another holder's lock"
    assert done.wait(60), "the write never ran after the lock was released"
    thread.join()
    assert errors == []


@dataclass(frozen=True, slots=True)
class _EntryRow(SchemaRowBase):
    group: str
    sequence: str


class TestKeyCollisions:
    @pytest.fixture
    def dataset(self, tmp_path: Path) -> Dataset:
        ds = make_dataset(tmp_path / "ds")
        (ds.base_dir / "entries").mkdir()
        return ds

    @staticmethod
    def _index(ds: Dataset) -> IndexCSV[_EntryRow]:
        return IndexCSV(ds.base_dir / "entries" / "index.csv", _EntryRow)

    def test_a_refused_first_write_leaves_no_index_and_no_lock(
        self, dataset: Dataset
    ) -> None:
        write_media_index(dataset, [MediaClip(sequence="train__s1")])
        index = self._index(dataset)

        with pytest.raises(EntryKeyCollisionError):
            _ = append_refusing_key_collision(
                dataset, index, [_EntryRow("train", "s1")], [("train", "s1")]
            )

        assert not index.path.exists()
        assert not lock_path_for(index.path).exists()

    def test_the_decision_runs_over_the_rows_the_write_is_handed(
        self, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index = self._index(dataset)
        _ = append_refusing_key_collision(
            dataset, index, [_EntryRow("train", "s1")], [("train", "s1")]
        )
        before = index.path.read_bytes()
        # The first check reads the index before the lock. A writer that passed it
        # before the first write landed is the one this decision has to stop.

        def nothing_indexed(_path: Path) -> set[Entry]:
            return set()

        monkeypatch.setattr(entry_keys, "index_entries", nothing_indexed)

        with pytest.raises(EntryKeyCollisionError):
            _ = append_refusing_key_collision(
                dataset, index, [_EntryRow("", "train__s1")], [("", "train__s1")]
            )

        assert index.path.read_bytes() == before

    def test_a_second_writer_waits_for_the_lock_of_the_index(
        self, dataset: Dataset
    ) -> None:
        index = self._index(dataset)
        index.ensure()

        _waits_for_the_lock(
            index.path,
            lambda: append_refusing_key_collision(
                dataset, index, [_EntryRow("g", "s")], [("g", "s")]
            ),
        )

        assert index.read()["sequence"].tolist() == ["s"]


def test_a_sequence_label_waits_for_the_lock_of_sequences_csv(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.set_display_name("g", "s", "First")
    path = sequence_label_path(ds)

    _waits_for_the_lock(path, lambda: ds.set_display_name("g", "t", "Second"))

    assert sorted(path.read_text().splitlines()[1:]) == ["g,s,,First,", "g,t,,Second,"]


def test_an_arena_layout_waits_for_the_lock_of_the_arenas_index(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"), ("", "other"))
    layout = ArenaLayout(
        width=200,
        height=100,
        arenas=(Arena(name="all", region=Rect(x0=0, y0=0, x1=200, y1=100)),),
    )
    _ = ds.set_arena_layout(layout, group="", sequence="solo")

    _waits_for_the_lock(
        arena_index_path(ds),
        lambda: ds.set_arena_layout(layout, group="", sequence="other"),
    )

    rows = arena_index_path(ds).read_text().splitlines()[1:]
    assert len(rows) == 2


def test_a_camera_file_waits_for_the_lock_of_the_cameras_index(
    tmp_path: Path,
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

    _waits_for_the_lock(camera_index_path(ds), lambda: write("other"))

    assert len(camera_index_path(ds).read_text().splitlines()[1:]) == 2


def test_a_series_revision_waits_for_the_lock_of_the_series_index(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", name="project")
    _ = write_tags(ds, tag_table({("g", "s"): {"site": "a"}}, {"site": "text"}))

    _waits_for_the_lock(
        series_index_path(ds, TAGS_SERIES),
        lambda: write_tags(
            ds, tag_table({("g", "s"): {"site": "b"}}, {"site": "text"})
        ),
    )

    revisions = series_index_path(ds, TAGS_SERIES).read_text().splitlines()[1:]
    assert len(revisions) == 2
