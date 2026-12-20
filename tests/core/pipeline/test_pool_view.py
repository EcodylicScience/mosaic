"""Pool workers read the index generations their parent verified.

A pool's workers serve deciding work, so they read the frames the parent's verified
view holds and never a newer retained record or an older file. A thread shares the
parent's process and a worker process starts with a view of its own, so the pool hands
each call the frames of the view as the call was submitted.
"""

from __future__ import annotations

import os
import pickle
import re
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_pool import EntryPool, dataset_ref, worker_dataset
from mosaic.core.pipeline.generations import GenerationBuild
from mosaic.core.pipeline.parallelism import ParallelMode
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.core.pipeline.verified_view import VerifiedView, process_view
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    SteppedClock,
    commit_over,
    make_dataset,
    record_numbers,
    replace_file,
)

RUN: Final = "convert-x.0.1-aaaaaaaaaa"
VERIFIED: Final = ["a", "b"]
"""The sequences of the generation the parent verified."""


@pytest.fixture(autouse=True)
def a_short_visibility_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")


@dataclass(frozen=True, slots=True)
class Adding:
    """A ``build`` that appends one row for each of *sequences*."""

    sequences: tuple[str, ...]
    directory: Path

    def __call__(self, base: pd.DataFrame) -> GenerationBuild[None]:
        added = pd.DataFrame(
            [
                {
                    "run_id": RUN,
                    "group": "",
                    "sequence": sequence,
                    "abs_path": str(self.directory / f"{sequence}.parquet"),
                }
                for sequence in self.sequences
            ],
            dtype=str,
        )
        return GenerationBuild(pd.concat([base, added], ignore_index=True), None)


def commit_sequences(ds: Dataset, index: Path, *sequences: str) -> bytes:
    """Commit a generation of *index* that adds *sequences*, and return the file."""
    commit_over(
        OS_VIEW, ds.base_dir, index, Adding(sequences, ds.base_dir), SteppedClock()
    )
    return index.read_bytes()


@dataclass(frozen=True, slots=True)
class Parent:
    """A dataset whose tracks index the parent process verified at its second generation.

    Attributes:
        ds: The dataset.
        index: The tracks index.
        older: The file as the first generation left it.
    """

    ds: Dataset
    index: Path
    older: bytes

    def moves_on(self) -> None:
        """Commit a third generation, which the file shows and a record retains."""
        _ = commit_sequences(self.ds, self.index, "c")

    def regresses(self) -> None:
        """Put the first generation back in the file, as a stalled writer's late rename."""
        replace_file(self.index, self.older)


@pytest.fixture
def parent(tmp_path: Path) -> Parent:
    ds = make_dataset(tmp_path / "ds")
    index = tracks_index_path(ds)
    older = commit_sequences(ds, index, "a")
    _ = commit_sequences(ds, index, "b")
    _ = process_view().verify(index, generation=record_numbers(ds.base_dir, index)[-1])
    assert process_view().held_generation(index) == 2
    return Parent(ds, index, older)


def sequences_in(rows: pd.DataFrame | Sequence[Mapping[str, str]]) -> list[str]:
    cells = (
        rows["sequence"]
        if isinstance(rows, pd.DataFrame)
        else [row["sequence"] for row in rows]
    )
    return sorted(str(cell) for cell in cells)


def read_sequences(ref: Dataset | str) -> list[str]:
    """What a worker reads of the tracks index of the dataset *ref* names."""
    return sequences_in(read_tracks_index(worker_dataset(ref)))


@dataclass
class Heard:
    results: dict[str, list[str]] = field(default_factory=dict)
    errors: list[Exception] = field(default_factory=list)

    def on_result(self, tag: str, result: list[str]) -> None:
        self.results[tag] = result

    def on_error(self, _tag: str, exc: Exception) -> None:
        self.errors.append(exc)


POOLS: Final = [(1, "thread"), (2, "thread"), (1, "process"), (2, "process")]
POOL_IDS: Final = ["inline", "threads", "inline-process-setting", "processes"]


def pool_of(
    heard: Heard, workers: int, mode: ParallelMode
) -> EntryPool[str, list[str]]:
    return EntryPool(
        workers=workers, mode=mode, on_result=heard.on_result, on_error=heard.on_error
    )


def test_a_worker_given_the_parents_triple_refuses_a_newer_retained_record(
    parent: Parent,
) -> None:
    shipment = process_view().ship()
    parent.moves_on()
    assert sequences_in(VerifiedView().read(parent.index)) == ["a", "b", "c"]

    with shipment.pinned():
        read = VerifiedView().read(parent.index)

    assert sequences_in(read) == VERIFIED


def test_a_worker_given_the_parents_triple_reads_its_frame_after_a_regress(
    parent: Parent,
) -> None:
    shipment = process_view().ship()
    parent.regresses()
    assert sequences_in(VerifiedView().read(parent.index)) == ["a"]

    with shipment.pinned():
        read = VerifiedView().read(parent.index)

    assert sequences_in(read) == VERIFIED


def test_a_worker_reads_the_frame_a_private_copy_holds(
    parent: Parent, tmp_path: Path
) -> None:
    copies = tmp_path / "copies"
    shipment = process_view().ship(lambda: copies)
    parent.moves_on()

    arrived = pickle.loads(pickle.dumps(shipment))
    with arrived.pinned():
        read = VerifiedView().read(parent.index)
        generation = VerifiedView().held_generation(parent.index)

    assert sequences_in(read) == VERIFIED
    assert generation == 2


def test_a_shipment_holds_the_frames_of_the_view_when_it_was_made(
    parent: Parent,
) -> None:
    before = process_view().ship()
    parent.moves_on()
    _ = process_view().verify(
        parent.index, generation=record_numbers(parent.ds.base_dir, parent.index)[-1]
    )

    after = process_view().ship()

    with before.pinned():
        assert VerifiedView().held_generation(parent.index) == 2
    with after.pinned():
        assert VerifiedView().held_generation(parent.index) == 3


def test_an_index_the_shipment_does_not_hold_reads_as_the_worker_would(
    parent: Parent,
) -> None:
    other = parent.ds.base_dir / "features" / "speed" / "index.csv"
    shipment = process_view().ship()

    with shipment.pinned():
        read = VerifiedView().read(other)

    assert read.empty


def test_a_shipment_made_inside_a_pin_hands_on_the_pinned_frames(
    parent: Parent,
) -> None:
    shipment = process_view().ship()
    parent.moves_on()

    with shipment.pinned():
        handed_on = VerifiedView().ship()

    with handed_on.pinned():
        assert VerifiedView().held_generation(parent.index) == 2
        assert sequences_in(VerifiedView().read(parent.index)) == VERIFIED


@pytest.mark.parametrize(("workers", "mode"), POOLS, ids=POOL_IDS)
def test_workers_read_the_verified_generation_when_the_file_moves_on(
    parent: Parent, workers: int, mode: ParallelMode
) -> None:
    heard = Heard()
    pool = pool_of(heard, workers, mode)
    parent.moves_on()

    pool.submit("only", read_sequences, dataset_ref(parent.ds, mode))
    pool.finish()
    pool.close()

    assert heard.errors == []
    assert heard.results == {"only": VERIFIED}


@pytest.mark.parametrize(("workers", "mode"), POOLS, ids=POOL_IDS)
def test_workers_read_the_verified_generation_when_the_file_regresses(
    parent: Parent, workers: int, mode: ParallelMode
) -> None:
    heard = Heard()
    pool = pool_of(heard, workers, mode)
    parent.regresses()

    pool.submit("only", read_sequences, dataset_ref(parent.ds, mode))
    pool.finish()
    pool.close()

    assert heard.errors == []
    assert heard.results == {"only": VERIFIED}


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_thread_and_process_workers_read_the_one_generation_the_parent_did(
    parent: Parent, mode: ParallelMode
) -> None:
    heard = Heard()
    pool = pool_of(heard, 2, mode)
    parent_read = sequences_in(read_tracks_index(parent.ds))
    parent.moves_on()

    pool.submit("worker", read_sequences, dataset_ref(parent.ds, mode))
    pool.finish()
    pool.close()

    assert parent_read == VERIFIED
    assert heard.results == {"worker": parent_read}


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_call_reads_the_view_as_it_was_when_the_call_was_submitted(
    parent: Parent, mode: ParallelMode
) -> None:
    heard = Heard()
    pool = pool_of(heard, 2, mode)
    ref = dataset_ref(parent.ds, mode)
    parent.moves_on()

    pool.submit("before", read_sequences, ref)
    _ = process_view().verify(
        parent.index, generation=record_numbers(parent.ds.base_dir, parent.index)[-1]
    )
    pool.submit("after", read_sequences, ref)
    pool.finish()
    pool.close()

    assert heard.errors == []
    assert heard.results == {"before": VERIFIED, "after": ["a", "b", "c"]}


@pytest.mark.parametrize("ending", ["finish", "close"])
def test_a_process_pool_removes_its_private_copies_when_it_ends(
    parent: Parent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    heard = Heard()
    pool = pool_of(heard, 2, "process")

    pool.submit("only", read_sequences, dataset_ref(parent.ds, "process"))
    assert list(scratch.iterdir()) != []
    if ending == "finish":
        pool.finish()
    else:
        pool.close()

    assert list(scratch.iterdir()) == []
    pool.close()


def test_a_process_pool_writes_no_copy_when_the_view_holds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    heard = Heard()
    pool = pool_of(heard, 2, "process")

    pool.submit("only", read_sequences, dataset_ref(ds, "process"))
    pool.finish()
    pool.close()

    assert heard.results == {"only": []}
    assert list(scratch.iterdir()) == []


def test_a_pinned_index_reports_the_generation_of_its_shipped_frame(
    parent: Parent,
) -> None:
    shipment = process_view().ship()
    parent.moves_on()
    _ = process_view().verify(
        parent.index, generation=record_numbers(parent.ds.base_dir, parent.index)[-1]
    )
    assert process_view().held_generation(parent.index) == 3

    with shipment.pinned():
        pinned = process_view().held_generation(parent.index)

    assert pinned == 2


def test_a_shipment_loads_a_private_copy_only_when_an_index_is_read(
    parent: Parent, tmp_path: Path
) -> None:
    copies = tmp_path / "copies"
    shipment = process_view().ship(lambda: copies)
    for copy in copies.iterdir():
        copy.unlink()
    other = parent.ds.base_dir / "features" / "speed" / "index.csv"

    with shipment.pinned():
        assert VerifiedView().read(other).empty
        with pytest.raises(FileNotFoundError):
            _ = VerifiedView().read(parent.index)


def scratch_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def copy_directory_of(pool: EntryPool[str, list[str]], scratch: Path) -> Path:
    """The one directory that *pool* has made under *scratch* after a submit."""
    (directory,) = scratch.iterdir()
    return directory


def test_a_process_pool_keeps_its_private_copies_in_a_directory_only_its_owner_enters(
    parent: Parent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = scratch_directory(tmp_path, monkeypatch)
    pool = pool_of(Heard(), 2, "process")

    pool.submit("only", read_sequences, dataset_ref(parent.ds, "process"))
    directory = copy_directory_of(pool, scratch)
    mode = stat.S_IMODE(directory.stat().st_mode)
    pool.finish()
    pool.close()

    assert re.fullmatch(rf"mosaic-view-[0-9a-f]{{8}}-{os.getpid()}-.+", directory.name)
    assert mode == 0o700


def test_pools_of_one_host_and_namespace_name_their_directories_by_one_token(
    parent: Parent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = scratch_directory(tmp_path, monkeypatch)
    tokens: list[str] = []
    for _ in range(2):
        pool = pool_of(Heard(), 2, "process")
        pool.submit("only", read_sequences, dataset_ref(parent.ds, "process"))
        tokens.append(copy_directory_of(pool, scratch).name.split("-")[2])
        pool.finish()
        pool.close()

    assert tokens[0] == tokens[1]


def test_a_new_process_pool_removes_the_directories_of_processes_that_ended(
    parent: Parent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = scratch_directory(tmp_path, monkeypatch)
    first = pool_of(Heard(), 2, "process")
    first.submit("only", read_sequences, dataset_ref(parent.ds, "process"))
    token = copy_directory_of(first, scratch).name.split("-")[2]
    first.finish()
    first.close()
    ended = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    gone = scratch / f"mosaic-view-{token}-{ended}-abcdefgh"
    foreign = scratch / f"mosaic-view-ffffffff-{ended}-abcdefgh"
    running = scratch / f"mosaic-view-{token}-{os.getppid()}-abcdefgh"
    unrelated = scratch / f"mosaic-view-{token}-notapid-abcdefgh"
    for directory in (gone, foreign, running, unrelated):
        directory.mkdir()
        _ = (directory / "copy.csv").write_text("x", encoding="utf-8")
    pool = pool_of(Heard(), 2, "process")

    pool.submit("only", read_sequences, dataset_ref(parent.ds, "process"))
    pool.finish()
    pool.close()

    assert not gone.exists()
    assert foreign.exists()
    assert running.exists()
    assert unrelated.exists()


def test_a_copy_of_a_newer_generation_is_read_in_place_of_the_one_loaded_before(
    parent: Parent, tmp_path: Path
) -> None:
    copies = tmp_path / "copies"
    with process_view().ship(lambda: copies).pinned():
        assert sequences_in(VerifiedView().read(parent.index)) == VERIFIED
    parent.moves_on()
    _ = process_view().verify(
        parent.index, generation=record_numbers(parent.ds.base_dir, parent.index)[-1]
    )

    with process_view().ship(lambda: copies).pinned():
        read = VerifiedView().read(parent.index)

    assert sequences_in(read) == ["a", "b", "c"]
