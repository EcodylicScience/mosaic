"""``accept_current`` takes up a sidecar that no longer matches its generation record.

A ``params.json`` edited by hand, or written by an older release, differs from the
digest the newest record naming it holds, and a repair that merges the records over it
does not give that digest back. Every writer of the index then stops. A writer names
the file and the command that recovers it, and ``accept_current`` records the digest
of the file as it is in a generation of its own.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import generations, index_commit
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    IndexGenerationStale,
    content_digest,
    verified_index_read,
)
from mosaic.core.pipeline.index_commit import (
    Accepted,
    IndexBuild,
    accept_current,
    forget_pending,
    write_index_file,
)
from mosaic.core.pipeline.rows_file import FeatureParams
from mosaic.core.pipeline.sidecar_rules import SIDECAR_RULES
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE, OsView
from tests.helpers import (
    INDEX_NAME,
    Killed,
    RecordingView,
    SteppedClock,
    commit_over,
    foreign_write,
    key_append,
    kill_at,
    key_row_frame,
    make_dataset,
    records_of,
    replace_file,
    rows_build,
    wall_clock_of,
    write_rows_file,
)

INDEX: Final = INDEX_NAME
RUN: Final = "r1"
PARAMS: Final = f"features/speed/{RUN}/params.json"

type Entry = tuple[str, str]


@pytest.fixture(autouse=True)
def a_short_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A writer that meets a damaged state waits a moment and judges it as dead."""
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.05")
    monkeypatch.setattr(generations, "LIVENESS_INTERVAL_SECONDS", 0.0)
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    made = make_dataset(tmp_path)
    (made.base_dir / PARAMS).parent.mkdir(parents=True)
    return made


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


def _bytes(document: dict[str, object]) -> bytes:
    return json.dumps(document, indent=2).encode("utf-8")


def _params(execution: str, *asked: Entry, run: str = RUN) -> FeatureParams:
    return FeatureParams(INDEX, run, _document(execution, *asked))


def _write_params(ds: Dataset, execution: str, *asked: Entry, run: str = RUN) -> None:
    write_index_file(
        ds.base_dir / INDEX,
        lambda _base: IndexBuild(
            None, None, mutations=[_params(execution, *asked, run=run)]
        ),
    )


def _generations(ds: Dataset) -> list[dict[str, object]]:
    return records_of(ds.base_dir, ds.base_dir / INDEX)


def _tracked_with_params(ds: Dataset) -> Path:
    """A tracked index whose run wrote ``params.json`` in two generations."""
    index = ds.base_dir / INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"key\na\n")
    _ = commit_over(
        OsView(),
        ds.base_dir,
        index,
        lambda base: GenerationBuild(base.copy(), None),
        SteppedClock(),
    )
    _write_params(ds, "e1", ("g", "a"))
    _write_params(ds, "e2", ("g", "b"))
    return index


def _hand_edit(ds: Dataset) -> bytes:
    """Replace the file with one asking for an entry that no record asked for."""
    edited = _bytes(_document("by-hand", ("g", "hand")))
    replace_file(ds.base_dir / PARAMS, edited)
    return edited


def _stale_on_a_write(ds: Dataset) -> str:
    with pytest.raises(IndexGenerationStale) as raised:
        _write_params(ds, "e3", ("g", "c"))
    return str(raised.value)


def test_a_writer_that_meets_a_hand_edited_sidecar_raises_naming_the_file_and_the_recovery(
    ds: Dataset,
) -> None:
    _ = _tracked_with_params(ds)
    edited = _hand_edit(ds)
    before = len(_generations(ds))

    message = _stale_on_a_write(ds)

    assert PARAMS in message
    assert f"--accept-current {INDEX}" in message
    assert len(_generations(ds)) == before
    assert (ds.base_dir / PARAMS).read_bytes() == edited


def test_accept_current_records_the_digest_of_a_hand_edited_sidecar_and_the_next_write_succeeds(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    edited = _hand_edit(ds)
    index_bytes = index.read_bytes()
    before = len(_generations(ds))

    accepted_now = accept_current(ds.base_dir, index)

    assert accepted_now == Accepted(0, (PARAMS,))
    accepted = _generations(ds)
    assert len(accepted) == before + 1
    record = accepted[-1]
    assert record["foreign"] is True
    assert record["sidecars"] == {PARAMS: content_digest(edited)}
    assert record["base"] == record["digest"] == content_digest(index_bytes)
    assert (ds.base_dir / PARAMS).read_bytes() == edited
    assert index.read_bytes() == index_bytes
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW,
        ds.base_dir,
        index,
        sidecars=[ds.base_dir / PARAMS],
        clock=clock,
        sleep=clock.sleep,
    )

    _write_params(ds, "e3", ("g", "c"))

    asked = json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]["asked"]
    assert asked == [["g", "c"], ["g", "hand"]]
    assert "foreign" not in _generations(ds)[-1]


def test_a_sidecar_that_matches_its_record_is_untouched_by_accept_current(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    kept = (ds.base_dir / PARAMS).stat().st_mtime_ns
    before = _generations(ds)
    time.sleep(0.01)

    assert accept_current(ds.base_dir, index) is None

    assert _generations(ds) == before
    assert (ds.base_dir / PARAMS).stat().st_mtime_ns == kept


def test_accept_current_of_a_foreign_index_leaves_a_matching_sidecar_out_of_its_record(
    ds: Dataset,
) -> None:
    index = ds.base_dir / INDEX
    one = write_rows_file(ds.base_dir, "1", [key_append(INDEX, "a")])
    two = write_rows_file(
        ds.base_dir, "2", [key_append(INDEX, "b"), _params("e1", ("g", "a"))]
    )
    _commit_rows(ds, index, one, 1)
    _commit_rows(ds, index, two, 2)
    sidecar = (ds.base_dir / PARAMS).read_bytes()
    _ = foreign_write(index, ["a"], key_row_frame("m"))

    restored = accept_current(ds.base_dir, index)

    assert restored == Accepted(1, ())
    record = _generations(ds)[-1]
    assert record["foreign"] is True
    assert record["sidecars"] == {}
    assert (ds.base_dir / PARAMS).read_bytes() == sidecar


def test_accept_current_of_a_foreign_index_also_adopts_a_hand_edited_sidecar(
    ds: Dataset,
) -> None:
    index = ds.base_dir / INDEX
    one = write_rows_file(ds.base_dir, "1", [key_append(INDEX, "a")])
    two = write_rows_file(
        ds.base_dir, "2", [key_append(INDEX, "b"), _params("e1", ("g", "a"))]
    )
    _commit_rows(ds, index, one, 1)
    _commit_rows(ds, index, two, 2)
    edited = _hand_edit(ds)
    _ = foreign_write(index, ["a"], key_row_frame("m"))

    restored = accept_current(ds.base_dir, index)

    assert restored == Accepted(1, (PARAMS,))
    record = _generations(ds)[-1]
    assert record["foreign"] is True
    assert record["sidecars"] == {PARAMS: content_digest(edited)}
    assert (ds.base_dir / PARAMS).read_bytes() == edited
    _write_params(ds, "e3", ("g", "c"))


def test_accept_current_leaves_a_sidecar_that_the_records_reproduce_to_the_next_repair(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    behind = (ds.base_dir / PARAMS).read_bytes()
    _write_params(ds, "e3", ("g", "c"))
    replace_file(ds.base_dir / PARAMS, behind)
    before = _generations(ds)

    assert accept_current(ds.base_dir, index) is None

    assert _generations(ds) == before
    assert (ds.base_dir / PARAMS).read_bytes() == behind
    _write_params(ds, "e4", ("g", "d"))
    asked = json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]["asked"]
    assert asked == [["g", "a"], ["g", "b"], ["g", "c"], ["g", "d"]]


def test_accept_current_rebuilds_a_sidecar_that_is_gone_from_the_retained_records(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    whole = (ds.base_dir / PARAMS).read_bytes()
    (ds.base_dir / PARAMS).unlink()

    message = _stale_on_a_write(ds)
    assert PARAMS in message

    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))

    assert (ds.base_dir / PARAMS).read_bytes() == whole
    assert _generations(ds)[-1]["sidecars"] == {PARAMS: content_digest(whole)}
    _write_params(ds, "e3", ("g", "c"))


def _commit_rows(ds: Dataset, index: Path, file: str, last: int) -> None:
    _ = commit_over(
        OsView(),
        ds.base_dir,
        index,
        rows_build(ds.base_dir, file, 1, last, INDEX, rules=SIDECAR_RULES),
        SteppedClock(),
        rules=SIDECAR_RULES,
    )


def _accepted_chain(ds: Dataset) -> tuple[Path, bytes, bytes]:
    """Generations where one accepts an edited sidecar between two that merge over it.

    Returns:
        The index, the index bytes of the first generation, and the index bytes
        after the last.
    """
    index = ds.base_dir / INDEX
    one = write_rows_file(ds.base_dir, "1", [key_append(INDEX, "a")])
    two = write_rows_file(
        ds.base_dir, "2", [key_append(INDEX, "b"), _params("e1", ("g", "a"))]
    )
    three = write_rows_file(
        ds.base_dir, "3", [key_append(INDEX, "c"), _params("e3", ("g", "c"))]
    )
    _commit_rows(ds, index, one, 1)
    first = index.read_bytes()
    _commit_rows(ds, index, two, 2)
    _ = _hand_edit(ds)
    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))
    _commit_rows(ds, index, three, 2)
    return index, first, index.read_bytes()


def test_the_generations_after_an_accepted_sidecar_replay_to_the_digests_they_record(
    ds: Dataset,
) -> None:
    index, first, last = _accepted_chain(ds)
    sidecar = (ds.base_dir / PARAMS).read_bytes()
    numbers = len(_generations(ds))
    replace_file(index, first)
    clock = SteppedClock()

    _ = commit_over(
        OsView(),
        ds.base_dir,
        index,
        lambda base: GenerationBuild(None, None),
        clock,
        rules=SIDECAR_RULES,
        wall_clock=wall_clock_of(clock),
    )

    assert index.read_bytes() == last
    assert (ds.base_dir / PARAMS).read_bytes() == sidecar
    assert len(_generations(ds)) == numbers
    asked = json.loads(sidecar)["_scope"]["asked"]
    assert asked == [["g", "c"], ["g", "hand"]]


def _killed_accept_of_a_gone_sidecar(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, bytes]:
    """A sidecar that an accept rebuilt, whose process died after the record's link."""
    index = _tracked_with_params(ds)
    whole = (ds.base_dir / PARAMS).read_bytes()
    (ds.base_dir / PARAMS).unlink()
    dying = RecordingView(OS_VIEW)
    dying.hook = kill_at("rename", "params.json")

    with monkeypatch.context() as patched:
        patched.setattr(index_commit, "OS_VIEW", dying)
        with pytest.raises(Killed):
            _ = accept_current(ds.base_dir, index)

    assert not (ds.base_dir / PARAMS).exists()
    assert _generations(ds)[-1]["foreign"] is True
    return index, whole


def test_a_writer_restores_a_sidecar_that_an_accept_rebuilt_and_died_before_writing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _killed_accept_of_a_gone_sidecar(ds, monkeypatch)
    numbers = len(_generations(ds))

    _write_params(ds, "e3", ("g", "c"))

    asked = json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]["asked"]
    assert asked == [["g", "a"], ["g", "b"], ["g", "c"]]
    assert len(_generations(ds)) == numbers + 1


def test_accept_current_restores_a_sidecar_that_an_earlier_accept_died_before_writing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index, whole = _killed_accept_of_a_gone_sidecar(ds, monkeypatch)
    numbers = len(_generations(ds))

    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))

    assert (ds.base_dir / PARAMS).read_bytes() == whole
    assert len(_generations(ds)) == numbers
    _write_params(ds, "e3", ("g", "c"))


def test_a_sidecar_taken_as_found_is_not_written_again(ds: Dataset) -> None:
    index = _tracked_with_params(ds)
    edited = _hand_edit(ds)
    before = (ds.base_dir / PARAMS).stat()
    time.sleep(0.01)

    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))

    after = (ds.base_dir / PARAMS).stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert _generations(ds)[-1]["sidecars"] == {PARAMS: content_digest(edited)}


def test_several_sidecars_taken_up_together_are_one_generation(ds: Dataset) -> None:
    second = "features/speed/r2/params.json"
    (ds.base_dir / second).parent.mkdir(parents=True)
    index = _tracked_with_params(ds)
    _write_params(ds, "e1", ("g", "a"), run="r2")
    _write_params(ds, "e2", ("g", "b"), run="r2")
    first_edit = _hand_edit(ds)
    second_edit = _bytes(_document("by-hand", ("g", "other")))
    replace_file(ds.base_dir / second, second_edit)
    numbers = len(_generations(ds))

    accepted = accept_current(ds.base_dir, index)

    assert accepted == Accepted(0, (PARAMS, second))
    assert len(_generations(ds)) == numbers + 1
    assert _generations(ds)[-1]["sidecars"] == {
        PARAMS: content_digest(first_edit),
        second: content_digest(second_edit),
    }
    _write_params(ds, "e3", ("g", "c"))
    _write_params(ds, "e3", ("g", "c"), run="r2")


def test_a_sidecar_edited_again_after_an_accept_stops_the_writers_until_it_is_accepted_again(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    _ = _hand_edit(ds)
    _ = accept_current(ds.base_dir, index)
    again = _bytes(_document("by-hand-again", ("g", "again")))
    replace_file(ds.base_dir / PARAMS, again)

    message = _stale_on_a_write(ds)

    assert PARAMS in message
    assert f"--accept-current {INDEX}" in message
    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))
    assert (ds.base_dir / PARAMS).read_bytes() == again
    assert _generations(ds)[-1]["sidecars"] == {PARAMS: content_digest(again)}
    _write_params(ds, "e3", ("g", "c"))


def test_a_sidecar_edited_after_an_accept_rebuilt_it_stops_the_writers_and_is_kept(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    (ds.base_dir / PARAMS).unlink()
    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))
    edited = _hand_edit(ds)
    numbers = len(_generations(ds))

    message = _stale_on_a_write(ds)

    assert PARAMS in message
    assert f"--accept-current {INDEX}" in message
    assert (ds.base_dir / PARAMS).read_bytes() == edited
    assert len(_generations(ds)) == numbers
    before = (ds.base_dir / PARAMS).stat()
    time.sleep(0.01)

    assert accept_current(ds.base_dir, index) == Accepted(0, (PARAMS,))

    after = (ds.base_dir / PARAMS).stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert (ds.base_dir / PARAMS).read_bytes() == edited
    assert _generations(ds)[-1]["sidecars"] == {PARAMS: content_digest(edited)}
    _write_params(ds, "e3", ("g", "c"))


def test_a_writer_that_finds_an_adopted_sidecar_gone_names_the_restore_step(
    ds: Dataset,
) -> None:
    index = _tracked_with_params(ds)
    _ = _hand_edit(ds)
    _ = accept_current(ds.base_dir, index)
    (ds.base_dir / PARAMS).unlink()

    message = _stale_on_a_write(ds)

    assert PARAMS in message
    assert "Restore the file" in message
    assert f"--accept-current {INDEX}" in message
