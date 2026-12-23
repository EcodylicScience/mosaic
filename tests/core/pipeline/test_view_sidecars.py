"""A run's ``params.json`` is read against the generation record that names it.

``read_run_params`` finds the newest retained record of the run's feature index that
names the sidecar, and returns a sidecar that differs from it as ``unreadable``, naming
the generation. It never raises, with a view or without one. A sidecar that no record
names, on an untracked run, reads as it always has, and a block that shows the
dataset reads the file as it is.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.generations import (
    GenerationRecord,
    IndexGenerationStale,
    generation_directory,
    shown_sidecar,
)
from mosaic.core.pipeline.graph.parents import pinned_parents
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.rows_file import FeatureParams
from mosaic.core.pipeline.verified_view import (
    VerifiedView,
    display_reads,
    process_view,
)
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    INDEX_NAME,
    SimulatedShare,
    SteppedClock,
    commit,
    execution_id,
    make_dataset,
    record_numbers,
    replace_file,
    write_attempt,
    written_unseen,
)


LIMIT: Final = 30.0
RUN: Final = "r1"
OTHER: Final = "r2"
STORAGE_ROOT: Final = "features/speed"

type Entry = tuple[str, str]


@pytest.fixture(autouse=True)
def an_immediate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a sidecar that matches no record at once, as a limit of zero does."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def _document(execution: str, *asked: Entry) -> dict[str, object]:
    return {
        "_params": {},
        "_execution_id": execution,
        "_scope": {
            "entries": [list(entry) for entry in asked],
            "asked": [list(entry) for entry in sorted(asked)],
            "asked_all": False,
        },
    }


def _record(run_id: str, execution: str, *asked: Entry) -> FeatureParams:
    return FeatureParams(INDEX_NAME, run_id, _document(execution, *asked))


def _root(ds: Dataset, run_id: str = RUN) -> Path:
    return ds.base_dir / STORAGE_ROOT / run_id


def _commit(ds: Dataset, number: int, *records: FeatureParams) -> None:
    for record in records:
        (_root(ds, record.run_id)).mkdir(parents=True, exist_ok=True)
    written = write_attempt(
        ds.base_dir, f"array-{number}", execution_id(number), list(records)
    )
    _ = commit(ds, [written], batch=f"array-{number}")


@pytest.fixture
def regressed(ds: Dataset) -> Dataset:
    """A tracked run whose sidecar holds the bytes of generation 1 under generation 2."""
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    older = (_root(ds) / "params.json").read_bytes()
    _commit(ds, 2, _record(RUN, "e2", ("g", "b")))
    assert (_root(ds) / "params.json").read_bytes() != older
    _ = (_root(ds) / "params.json").write_bytes(older)
    return ds


def test_a_regressed_sidecar_reads_as_unreadable_through_a_view(
    regressed: Dataset,
) -> None:
    read = read_run_params(_root(regressed), view=process_view())

    assert read.state == "unreadable"
    assert read.params is None
    assert "generation 2" in read.error
    assert read.finding.startswith("params.json is unreadable")


def test_a_regressed_sidecar_reads_as_unreadable_without_a_view(
    regressed: Dataset,
) -> None:
    read = read_run_params(_root(regressed))

    assert read.state == "unreadable"
    assert read.params is None
    assert "generation 2" in read.error


def test_a_sidecar_that_matches_the_newest_record_naming_it_is_read(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    _commit(ds, 2, _record(RUN, "e2", ("g", "b")))

    through = read_run_params(_root(ds), view=process_view())
    without = read_run_params(_root(ds))

    assert through.state == "present"
    assert without.state == "present"
    assert through.params is not None
    assert through.params.asked_scope() == {("g", "a"), ("g", "b")}


def test_the_record_is_found_from_the_sidecars_path_not_from_the_newest_record(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    _commit(ds, 2, _record(OTHER, "e2", ("g", "b")))

    assert read_run_params(_root(ds)).state == "present"
    assert read_run_params(_root(ds, OTHER)).state == "present"


def test_a_sidecar_gone_from_a_run_whose_record_names_it_is_unreadable(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    (_root(ds) / "params.json").unlink()

    read = read_run_params(_root(ds))

    assert read.state == "unreadable"
    assert "generation" in read.error


def test_a_regressed_sidecar_reads_as_it_is_inside_a_display_block(
    regressed: Dataset,
) -> None:
    with display_reads():
        read = read_run_params(_root(regressed))

    assert read.state == "present"
    assert read.params is not None
    assert read.params.asked_scope() == {("g", "a")}


def test_a_display_block_does_not_keep_the_unmatched_read_for_a_later_read(
    regressed: Dataset,
) -> None:
    with display_reads():
        _ = read_run_params(_root(regressed))

    assert read_run_params(_root(regressed)).state == "unreadable"


def test_a_mismatch_is_returned_and_never_raised(regressed: Dataset) -> None:
    for view in (None, process_view(), VerifiedView()):
        read = read_run_params(_root(regressed), view=view)

        assert read.state == "unreadable"
        assert read.params is None


def test_a_call_without_the_keyword_on_an_untracked_run_reads_as_before(
    tmp_path: Path,
) -> None:
    root = tmp_path / "features" / "speed" / RUN
    root.mkdir(parents=True)
    _ = (root / "params.json").write_text(json.dumps(_document("e1", ("g", "a"))))

    read = read_run_params(root)

    assert read.state == "present"
    assert read.params is not None
    assert read_run_params(tmp_path / "features" / "speed" / "none").state == "absent"


def test_a_sidecar_no_record_names_reads_as_before_on_a_tracked_index(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    other = _root(ds, OTHER)
    other.mkdir(parents=True)
    _ = (other / "params.json").write_text(json.dumps(_document("e9", ("g", "z"))))

    assert read_run_params(other).state == "present"


def test_a_sidecar_that_matches_no_record_is_waited_for_once_and_then_refused_at_once(
    regressed: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    path = _root(regressed) / "params.json"
    view = VerifiedView()
    clock = SteppedClock()
    index = regressed.base_dir / INDEX_NAME

    def read() -> bytes | None:
        return view.read_sidecar(
            path,
            index=index,
            base_dir=regressed.base_dir,
            clock=clock,
            sleep=clock.sleep,
        )

    with pytest.raises(IndexGenerationStale, match="generation 2"):
        _ = read()
    after_the_wait = len(clock.sleeps)
    assert after_the_wait > 0
    with pytest.raises(IndexGenerationStale, match="generation 2"):
        _ = read()

    assert len(clock.sleeps) == after_the_wait


def test_bytes_that_change_near_the_end_of_the_wait_get_a_window_of_their_own(
    regressed: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    path = _root(regressed) / "params.json"
    clock = SteppedClock()
    changed = False

    def sleep(seconds: float) -> None:
        nonlocal changed
        clock.sleep(seconds)
        if clock.now >= LIMIT - 5.0 and not changed:
            changed = True
            replace_file(path, path.read_bytes() + b"\n")

    with pytest.raises(IndexGenerationStale, match="generation 2"):
        _ = VerifiedView().read_sidecar(
            path,
            index=regressed.base_dir / INDEX_NAME,
            base_dir=regressed.base_dir,
            clock=clock,
            sleep=sleep,
        )

    assert changed
    assert clock.now > LIMIT * 1.5


def test_a_sidecar_that_does_not_decode_is_unreadable(tmp_path: Path) -> None:
    root = tmp_path / "features" / "speed" / RUN
    root.mkdir(parents=True)
    _ = (root / "params.json").write_bytes(b"\xff")

    read = read_run_params(root)

    assert read.state == "unreadable"
    assert read.params is None


def test_the_records_kept_of_an_index_drop_those_retention_removed(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    _commit(ds, 2, _record(OTHER, "e2", ("g", "b")))
    index = ds.base_dir / INDEX_NAME
    records: dict[int, GenerationRecord] = {}
    _ = shown_sidecar(
        OS_VIEW, ds.base_dir, index, _root(ds) / "params.json", records=records
    )
    numbers = record_numbers(ds.base_dir, index)
    assert len(records) > 1
    assert set(records) <= set(numbers)
    for number in numbers[:-1]:
        (generation_directory(ds.base_dir, index) / f"{number}.json").unlink()

    _ = shown_sidecar(
        OS_VIEW, ds.base_dir, index, _root(ds, OTHER) / "params.json", records=records
    )

    assert set(records) == {numbers[-1]}


class _EvictedByAnotherReader(dict[int, GenerationRecord]):
    """Records that another thread's look removes between a snapshot and the removal."""

    def __iter__(self) -> Iterator[int]:
        snapshot = list(super().__iter__())
        for number in snapshot:
            _ = self.pop(number, None)
        return iter(snapshot)


def test_a_record_another_reader_already_evicted_does_not_fail_the_look(
    ds: Dataset,
) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    _commit(ds, 2, _record(OTHER, "e2", ("g", "b")))
    index = ds.base_dir / INDEX_NAME
    records: dict[int, GenerationRecord] = {}
    _ = shown_sidecar(
        OS_VIEW, ds.base_dir, index, _root(ds) / "params.json", records=records
    )
    numbers = record_numbers(ds.base_dir, index)
    for number in numbers[:-1]:
        (generation_directory(ds.base_dir, index) / f"{number}.json").unlink()
    shared = _EvictedByAnotherReader(records)

    shown = shown_sidecar(
        OS_VIEW, ds.base_dir, index, _root(ds, OTHER) / "params.json", records=shared
    )

    assert shown.agrees


def test_the_view_returns_the_bytes_of_a_sidecar_that_matches(ds: Dataset) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    path = _root(ds) / "params.json"

    got = VerifiedView().read_sidecar(
        path, index=ds.base_dir / INDEX_NAME, base_dir=ds.base_dir
    )

    assert got == path.read_bytes()


def test_the_view_reads_a_sidecar_no_record_names_plainly(ds: Dataset) -> None:
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    other = _root(ds, OTHER)
    other.mkdir(parents=True)
    _ = (other / "params.json").write_bytes(b"{}")

    got = VerifiedView().read_sidecar(
        other / "params.json", index=ds.base_dir / INDEX_NAME, base_dir=ds.base_dir
    )

    assert got == b"{}"


def test_the_readers_of_run_logs_keep_their_parameters() -> None:
    assert list(inspect.signature(pinned_parents).parameters) == [
        "ds",
        "recipe",
        "request",
        "step_id",
        "view",
        "clock",
        "sleep",
    ]


def test_a_sidecar_read_inside_an_attempt_finds_a_hidden_generation_record(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    _commit(ds, 1, _record(RUN, "e1", ("g", "a")))
    _commit(ds, 2, _record(RUN, "e2", ("g", "b")))
    index = ds.base_dir / INDEX_NAME
    share = SimulatedShare(ds.base_dir)
    host = share.host("reader")
    host.faults.hidden_until_changed = True
    directory = generation_directory(ds.base_dir, index)
    written_unseen(share, directory / f"{record_numbers(ds.base_dir, index)[-1]}.json")
    path = _root(ds) / "params.json"
    clock = SteppedClock()

    with job_context(ds, kind="feature", target="speed"):
        data = VerifiedView().read_sidecar(
            path,
            index=index,
            base_dir=ds.base_dir,
            view=host,
            clock=clock,
            sleep=clock.sleep,
        )

    assert data == path.read_bytes()
    assert clock.now < LIMIT
