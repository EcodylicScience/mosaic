"""A feature run states the entries it owes before it computes any.

``run_feature`` is the producer of a batch of one when its attempt's execution id
names its own batch. After it resolves its scope it records the manifest's entries
and the entries the inputs' intersection left out, and the batch's commit judges
each against the feature's index. A linked entry and an entry with no input row own
no row of their own, so each says why (``no_row``). A feature without inputs writes
one row for the whole run, and its record judges nothing. An attempt of a split
batch adopts the record its definer wrote, declares the pair its entries are judged
in, and ends the entries it owes no row.

Each test runs a real feature through ``run_feature`` with the variable naming the
batch, so the commit reads what the run recorded.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.expected_entries import (
    ExpectedEntries,
    read_expected_entries,
)
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    index_from_root,
)
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.types import Result
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.core.scope import Scope
from mosaic.runlog import (
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
)
from tests.helpers import (
    SOURCE_ENTRIES,
    GlobalFeature,
    PlainFeature,
    add_track_sequences,
    add_tracks_table,
    all_logged_events,
    commit,
    copy_of,
    declared_join_dataset,
    echo_of,
    execution_id,
    expect_entries,
    expected_record_path,
    keyed_run,
    make_dataset,
    raw_source,
    track_table,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

ATTEMPT: Final = execution_id(61)
SPLIT: Final = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT: Final = commit_execution_id(ATTEMPT)
VARIANT: Final = "convert-trex.0.2-1111111111"
"""The tracks variant of the entries the linked source holds."""


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


def in_a_batch(monkeypatch: pytest.MonkeyPatch, batch: str) -> None:
    """Name *batch* for the runs that follow the test's set-up, which name none."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)


def in_a_batch_of_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name the batch :data:`ATTEMPT`, so the run of that attempt is its own batch."""
    in_a_batch(monkeypatch, ATTEMPT)


def run_stand_in(
    ds: Dataset,
    feature: PlainFeature,
    *,
    execution_id: str | None = None,
    cancel_token: CancelToken | None = None,
) -> Result:
    """Run *feature* through the dataset's own entry point, as an attempt of its own."""
    result: Result = ds.run_feature(
        feature, execution_id=execution_id, cancel_token=cancel_token
    )
    return result


def ended_entries(ds: Dataset) -> dict[str, dict[str, object]]:
    """The ``entry_end`` event of each entry :data:`ATTEMPT` ended, by key."""
    return {
        str(event["key"]): event
        for event in all_logged_events(ds.base_dir, ATTEMPT)
        if event["ev"] == "entry_end"
    }


def terminal_of(ds: Dataset, name: str = ATTEMPT) -> dict[str, object]:
    """The last event of an attempt's run-log, which is its terminal event."""
    return all_logged_events(ds.base_dir, name)[-1]


def index_of(ds: Dataset, storage: str) -> str:
    """The index of *storage*, named from the dataset root as a rows file names it."""
    return index_from_root(ds.base_dir, feature_index_path(ds, storage))


# --- A linked entry -------------------------------------------------------------------


def test_a_linked_entry_is_accounted_for_by_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = raw_source(tmp_path / "source")
    for group, sequence in SOURCE_ENTRIES:
        add_tracks_table(
            source,
            VARIANT,
            track_table(group, sequence, n_rows=40, n_ids=2),
            std_format="mosaic_v1",
        )
    held = run_stand_in(source, PlainFeature())
    copy = copy_of(source, tmp_path / "copy")
    in_a_batch_of_one(monkeypatch)

    result = run_stand_in(copy, PlainFeature(), execution_id=ATTEMPT)

    assert result.run_id == held.run_id
    found = read_expected_entries(copy.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": SOURCE_ENTRIES}
    ended = ended_entries(copy)
    assert set(ended) == {make_entry_key(*entry) for entry in SOURCE_ENTRIES}
    for served in ended.values():
        assert served["no_row"] == "linked"
        assert "rowed" not in served
    assert terminal_of(copy)["commit"] == "finished"
    state = batch_commit_state(copy.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert result.run_id is not None
    assert terminal_of(copy, COMMIT)["expected"] == {
        "count": 2,
        "in": [{"index": index_of(copy, result.feature), "run_id": result.run_id}],
    }


# --- An entry with no input row -------------------------------------------------------


def test_an_entry_the_inputs_leave_out_is_accounted_for_by_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2", "s3")
    first = keyed_run(ds, "a")
    second = keyed_run(ds, "b", scope=Scope(entries=[("g", "s1")]))
    in_a_batch_of_one(monkeypatch)

    result = run_feature(
        ds,
        echo_of(first, second),
        scope=Scope(entries=[("g", "s1"), ("g", "s2"), ("g", "s3")]),
        execution_id=ATTEMPT,
    )

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (("g", "s1"), ("g", "s2"), ("g", "s3"))}
    ended = ended_entries(ds)
    for sequence in ("s2", "s3"):
        left_out = ended[make_entry_key("g", sequence)]
        assert left_out["no_row"] == "no_input"
        assert "rowed" not in left_out
    assert ended[make_entry_key("g", "s1")]["rowed"] is True
    assert terminal_of(ds)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert result.run_id is not None
    assert terminal_of(ds, COMMIT)["expected"] == {
        "count": 3,
        "in": [{"index": index_of(ds, result.feature), "run_id": result.run_id}],
    }


# --- A feature without inputs ---------------------------------------------------------


def test_a_feature_without_inputs_states_a_record_that_judges_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))
    in_a_batch_of_one(monkeypatch)

    result = run_stand_in(ds, GlobalFeature(), execution_id=ATTEMPT)

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks is None
    assert terminal_of(ds)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    frame = pd.read_csv(feature_index_path(ds, result.feature))
    assert frame["sequence"].tolist() == ["__global__"]


# --- The record comes first -----------------------------------------------------------


class ReadsTheRecord(PlainFeature):
    """A feature that reads the batch's record as it applies its first entry."""

    name = "prov-reads-record"

    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self.base_dir = base_dir
        self.found: list[ExpectedEntries | None] = []

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.found:
            self.found.append(read_expected_entries(self.base_dir, ATTEMPT))
        return df


def test_the_record_is_in_place_before_the_first_entry_is_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))
    in_a_batch_of_one(monkeypatch)
    feature = ReadsTheRecord(ds.base_dir)

    _ = run_stand_in(ds, feature, execution_id=ATTEMPT)

    (found,) = feature.found
    assert found is not None
    assert found.tasks == {"": (("g", "a"), ("g", "b"))}


# --- A cache hit ----------------------------------------------------------------------


def test_a_cache_hit_is_accounted_for_by_its_committed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))
    first = run_stand_in(ds, PlainFeature())
    in_a_batch_of_one(monkeypatch)

    again = run_stand_in(ds, PlainFeature(), execution_id=ATTEMPT)

    assert again.run_id == first.run_id
    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (("g", "a"), ("g", "b"))}
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert first.run_id is not None
    assert terminal_of(ds, COMMIT)["expected"] == {
        "count": 2,
        "in": [{"index": index_of(ds, first.feature), "run_id": first.run_id}],
    }


# --- An attempt that ends after its scope resolved ------------------------------------

SCOPE: Final = (("g", "a"), ("g", "b"), ("g", "c"), ("g", "d"))
COMPUTED_BEFORE_THE_CANCEL: Final = 2


class CancelsAfterTwo(PlainFeature):
    """A feature that cancels its run once it has applied two entries."""

    name = "prov-cancels"

    def __init__(self, token: CancelToken) -> None:
        super().__init__()
        self.token = token
        self.applied = 0

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.applied += 1
        if self.applied == COMPUTED_BEFORE_THE_CANCEL:
            self.token.cancel()
        return df


def test_a_cancelled_attempt_drops_the_entries_it_never_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, *SCOPE)
    in_a_batch_of_one(monkeypatch)
    token = CancelToken()

    with pytest.raises(Cancelled):
        _ = run_stand_in(
            ds, CancelsAfterTwo(token), cancel_token=token, execution_id=ATTEMPT
        )

    assert terminal_of(ds)["ev"] == "cancelled"
    assert terminal_of(ds)["commit"] == "finished"
    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": SCOPE}
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert state.status == "committed"
    storage = "prov-cancels__from__tracks"
    assert [(item.entry, item.reason) for item in state.entries_dropped] == [
        (entry, "not_reached") for entry in SCOPE[COMPUTED_BEFORE_THE_CANCEL:]
    ]
    assert {item.index for item in state.entries_dropped} == {index_of(ds, storage)}
    assert all(isinstance(item, DroppedEntry) for item in state.entries_dropped)


def test_a_run_that_fails_before_it_records_a_row_or_its_params_names_the_pair_it_owed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))
    in_a_batch_of_one(monkeypatch)

    def disk_gone(*_arguments: object) -> Path:
        raise OSError("the run root cannot be made")

    monkeypatch.setattr(run_module, "feature_run_root", disk_gone)

    with pytest.raises(OSError, match="run root"):
        _ = run_stand_in(ds, PlainFeature(), execution_id=ATTEMPT)

    (named,) = [
        event for event in all_logged_events(ds.base_dir, ATTEMPT) if "rows_in" in event
    ]
    run_id = str(named["run_id"])
    index = index_of(ds, "prov-plain__from__tracks")
    assert terminal_of(ds)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert state.entries_dropped == (
        DroppedEntry(index, run_id, ("g", "a"), "not_reached"),
        DroppedEntry(index, run_id, ("g", "b"), "not_reached"),
    )


# --- An attempt of a split batch ---------------------------------------------------


def test_an_attempt_of_a_split_batch_adopts_the_record_and_states_what_it_owes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2", "s3")
    first = keyed_run(ds, "a")
    second = keyed_run(ds, "b", scope=Scope(entries=[("g", "s1")]))
    scope = [("g", "s1"), ("g", "s2"), ("g", "s3")]
    _ = expect_entries(ds, scope, batch=SPLIT)
    held = expected_record_path(ds.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    result = run_feature(
        ds, echo_of(first, second), scope=Scope(entries=scope), execution_id=ATTEMPT
    )

    assert expected_record_path(ds.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    index = index_of(ds, result.feature)
    (declared,) = [
        event for event in all_logged_events(ds.base_dir, ATTEMPT) if "rows_in" in event
    ]
    assert declared["rows_in"] == [
        {"index": index, "run_id": result.run_id, "generation": -1}
    ]
    ended = ended_entries(ds)
    for sequence in ("s2", "s3"):
        assert ended[make_entry_key("g", sequence)]["no_row"] == "no_input"
    assert ended[make_entry_key("g", "s1")]["rowed"] is True
    assert "commit" not in terminal_of(ds)
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())
