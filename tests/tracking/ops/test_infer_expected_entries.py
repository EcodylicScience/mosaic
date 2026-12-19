"""An inference run states the entries it owes before it runs any.

``infer-pose`` is the producer of a batch of one when its attempt's execution id names
its own batch. Before the first entry it records the entries its scope resolves, those
it could not hand to the model included, and it declares the tracks index and its
variant as the pair the batch judges them in. A run that publishes no tracks declares
the same pair, and no entry owes a row in it. An attempt of a split batch adopts the
record its definer wrote, and it computes every entry its scope resolves, whatever the
record names.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import forget_pending, index_from_root
from mosaic.core.pipeline.ops import run_op
from mosaic.core.scope import Scope
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.runlog import batch_commit_state, commit_execution_id
from tests.helpers import (
    commit,
    declared_entries,
    declared_pairs,
    ended_entries_of,
    execution_id,
    expect_entries,
    expected_record_path,
    in_a_batch,
    install_fake_pose_inference,
    stub_media_dataset,
    terminal_of,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

ATTEMPT: Final = execution_id(82)
SPLIT: Final = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT: Final = commit_execution_id(ATTEMPT)
ENTRIES: Final = (("", "vid1"), ("", "vid2"))


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A raw model path, with the inference tool faked."""
    _ = install_fake_pose_inference(monkeypatch)
    path = tmp_path / "m.pt"
    _ = path.write_bytes(b"weights")
    return path


def test_a_run_in_a_batch_of_one_states_its_entries_and_its_tracks_pair(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = run_op(ds, "infer-pose", {"model": str(model)}, execution_id=ATTEMPT)

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": ENTRIES}
    pair = (index_from_root(ds.base_dir, tracks_index_path(ds)), run_id)
    assert declared_pairs(ds.base_dir, ATTEMPT) == [[pair]]
    ended = ended_entries_of(ds.base_dir, ATTEMPT)
    assert all("no_row" not in event for event in ended.values())
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert terminal_of(ds.base_dir, COMMIT)["expected"] == {
        "count": 2,
        "in": [{"index": pair[0], "run_id": pair[1]}],
    }
    assert set(read_tracks_index(ds)["sequence"]) == {"vid1", "vid2"}


def test_a_run_that_publishes_no_tracks_owes_the_tracks_pair_no_entry(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = run_op(
        ds,
        "infer-pose",
        {"model": str(model), "convert_to_tracks": False},
        execution_id=ATTEMPT,
    )

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": ENTRIES}
    pair = (index_from_root(ds.base_dir, tracks_index_path(ds)), run_id)
    assert declared_entries(ds.base_dir, ATTEMPT) == {pair: []}
    ended = ended_entries_of(ds.base_dir, ATTEMPT)
    assert all("rowed" not in event for event in ended.values())
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


def test_a_run_over_an_empty_scope_states_an_empty_record_and_drops_nothing(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds,
        "infer-pose",
        {"model": str(model)},
        scope=Scope(groups=["no-such-group"]),
        execution_id=ATTEMPT,
    )

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": ()}
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


def test_an_attempt_of_a_split_batch_adopts_the_record_and_declares_its_pair(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    _ = expect_entries(ds, list(ENTRIES), batch=SPLIT)
    held = expected_record_path(ds.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    run_id = run_op(ds, "infer-pose", {"model": str(model)}, execution_id=ATTEMPT)

    assert expected_record_path(ds.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    pair = (index_from_root(ds.base_dir, tracks_index_path(ds)), run_id)
    assert declared_pairs(ds.base_dir, ATTEMPT) == [[pair]]
    assert "commit" not in terminal_of(ds.base_dir, ATTEMPT)
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())


def test_an_entry_the_record_lacks_is_still_computed(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    _ = expect_entries(ds, [("", "vid1")], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)

    _ = run_op(ds, "infer-pose", {"model": str(model)}, execution_id=ATTEMPT)

    assert set(read_tracks_index(ds)["sequence"]) == {"vid1", "vid2"}
    assert ended_entries_of(ds.base_dir, ATTEMPT)["vid2"]["rowed"] is True


def test_a_run_outside_a_batch_states_nothing(tmp_path: Path, model: Path) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])

    _ = run_op(ds, "infer-pose", {"model": str(model)}, execution_id=ATTEMPT)

    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    assert declared_pairs(ds.base_dir, ATTEMPT) == []
