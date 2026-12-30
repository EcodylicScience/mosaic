"""The run-log fields of an attempt: ``no_row``, ``rows_in`` and a drop's ``reason``.

Each field is written only when it is set. A log of an attempt that sets none is
the log an older mosaic wrote. A reader ignores a field it does not know. A log
written before these fields reads unchanged. ``JobContext.expect_entries`` records the
entries a batch of one owes, and does nothing in any other batch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.expected_entries import (
    read_expected_entries,
    write_expected_entries,
)
from mosaic.core.pipeline.generations import content_digest, generation_directory
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE, forget_pending
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.verified_view import process_view
from mosaic.core.pipeline.visibility import OS_VIEW
from mosaic.core.session_clock import PairCounts
from mosaic.runlog import (
    DroppedEntry,
    JsonlRunLog,
    attempt_outcome,
    batch_commit_state,
    commit_execution_id,
    read_run,
    reduce_run_log,
    run_log_dir,
    run_log_path,
)
from mosaic.version import DISTRIBUTION_NAME, installed_version, toolkit_label
from tests.helpers import (
    Appending,
    CameraRow,
    SteppedClock,
    all_logged_events,
    commit_over,
    execution_id,
    expected_record_path,
    index_text,
    link_record,
    logged_events,
    make_dataset,
    record_numbers,
    write_run_log,
)


ATTEMPT: Final = execution_id(61)
OTHER_BATCH: Final = "array-9001"
INDEX: Final = "features/speed/index.csv"
SECOND_INDEX: Final = "tracks/index.csv"
UNTRACKED_INDEX: Final = "frames/index.csv"
ENTRIES: Final = [("g", "s1"), ("g", "s2")]


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


# --- no_row ------------------------------------------------------------------------


def test_an_entry_end_writes_no_row_only_when_it_is_set(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.entry_ended(1, 2, "g:s1", None)
        ctx.entry_ended(2, 2, "g:s2", None, no_row="linked")

    first, second = logged_events(ds.base_dir, ATTEMPT, "entry_end")

    assert "no_row" not in first
    assert second["no_row"] == "linked"


def test_the_run_log_writes_no_row_beside_the_fields_it_already_writes(
    tmp_path: Path,
) -> None:
    with JsonlRunLog(run_log_path(tmp_path, ATTEMPT), ATTEMPT) as log:
        log.on_entry_end(1, 3, "g:s1")
        log.on_entry_end(2, 3, "g:s2", no_row="no_input")
        log.on_entry_end(3, 3, "g:s3", rowed=True)

    unset, no_row, rowed = logged_events(tmp_path, ATTEMPT, "entry_end")

    assert "no_row" not in unset
    assert no_row["no_row"] == "no_input"
    assert "rowed" not in no_row
    assert "no_row" not in rowed


def test_an_entry_cannot_owe_a_row_and_owe_none(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        with pytest.raises(ValueError, match="owes a row and owes none"):
            ctx.entry_ended(1, 1, "g:s1", None, rowed=True, no_row="linked")

    assert logged_events(ds.base_dir, ATTEMPT, "entry_end") == []


# --- rows_in -----------------------------------------------------------------------


def test_a_run_id_event_writes_rows_in_only_when_it_is_given(tmp_path: Path) -> None:
    pairs = [{"index": INDEX, "run_id": "r1", "generation": 4}]
    with JsonlRunLog(run_log_path(tmp_path, ATTEMPT), ATTEMPT) as log:
        log.set_run_id("r1")
        log.set_run_id("r1", rows_in=pairs)

    plain, declared = logged_events(tmp_path, ATTEMPT, "run_id")

    assert "rows_in" not in plain
    assert declared["rows_in"] == pairs
    assert declared["run_id"] == "r1"


def list_generations(ds: Dataset, index: str, numbers: range) -> None:
    directory = generation_directory(ds.base_dir, ds.base_dir / index)
    directory.mkdir(parents=True)
    _ = (directory / "not-a-record.tmp").write_bytes(b"")
    for number in numbers:
        _ = (directory / f"{number}.json").write_bytes(b"")


def test_an_attempt_declares_each_pair_with_the_newest_generation_this_host_lists(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    list_generations(ds, INDEX, range(0, 3))
    list_generations(ds, SECOND_INDEX, range(0))
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.set_run_id("r1")
        ctx.declare_rows_in(
            [
                (ds.base_dir / SECOND_INDEX, "v1"),
                (ds.base_dir / INDEX, "r1"),
                (ds.base_dir / UNTRACKED_INDEX, "u1"),
            ]
        )

    declared = logged_events(ds.base_dir, ATTEMPT, "run_id")[-1]

    assert declared["run_id"] == "r1"
    assert declared["rows_in"] == [
        {"index": INDEX, "run_id": "r1", "generation": 2},
        {"index": UNTRACKED_INDEX, "run_id": "u1", "generation": -1},
        {"index": SECOND_INDEX, "run_id": "v1", "generation": -1},
    ]


def test_an_attempt_declares_the_generation_its_view_holds_of_a_judged_index(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    index = ds.base_dir / INDEX
    for key in ("a", "b"):
        _ = commit_over(OS_VIEW, ds.base_dir, index, Appending(key), SteppedClock())
    held = record_numbers(ds.base_dir, index)[-1]
    _ = process_view().verify(index, generation=held)
    link_record(
        ds.base_dir,
        index,
        held + 1,
        base=content_digest(index.read_bytes()),
        digest=content_digest(index_text("a", "b", "c")),
    )
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.set_run_id("r1")
        ctx.declare_rows_in([(index, "r1")])

    declared = logged_events(ds.base_dir, ATTEMPT, "run_id")[-1]

    assert declared["rows_in"] == [{"index": INDEX, "run_id": "r1", "generation": held}]


def test_an_attempt_whose_view_holds_no_frame_declares_the_listed_generation_unread(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    index = ds.base_dir / INDEX
    for key in ("a", "b"):
        _ = commit_over(OS_VIEW, ds.base_dir, index, Appending(key), SteppedClock())
    listed = record_numbers(ds.base_dir, index)[-1]
    index.write_bytes(b"\0 not an index")
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.set_run_id("r1")
        ctx.declare_rows_in([(index, "r1")])

    declared = logged_events(ds.base_dir, ATTEMPT, "run_id")[-1]

    assert declared["rows_in"] == [
        {"index": INDEX, "run_id": "r1", "generation": listed}
    ]
    assert process_view().held_generation(index) is None


def test_a_declaration_names_the_family_of_a_pair_keyed_by_camera(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.set_run_id("r1")
        ctx.declare_rows_in(
            [(ds.base_dir / INDEX, "r1"), (ds.base_dir / SECOND_INDEX, "r1")],
            families={(ds.base_dir / INDEX, "r1"): CameraRow},
        )

    declared = logged_events(ds.base_dir, ATTEMPT, "run_id")[-1]

    assert declared["rows_in"] == [
        {"index": INDEX, "run_id": "r1", "generation": -1, "family": "CameraRow"},
        {"index": SECOND_INDEX, "run_id": "r1", "generation": -1},
    ]


def test_a_declaration_reads_no_index_and_leaves_the_fold_of_the_log_as_it_was(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.set_run_id("r1")
        ctx.declare_rows_in([(ds.base_dir / INDEX, "r1")])

    snapshot = read_run(run_log_dir(ds.base_dir), ATTEMPT)

    assert snapshot is not None
    assert snapshot["run_id"] == "r1"
    assert not (ds.base_dir / INDEX).exists()


def test_an_attempt_that_has_not_named_its_run_cannot_declare_rows(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        with pytest.raises(RuntimeError, match="set_run_id"):
            ctx.declare_rows_in([(ds.base_dir / INDEX, "r1")])


# --- views_unpaired ----------------------------------------------------------------


PAIR_COUNTS: Final = PairCounts(
    camera_a="left",
    camera_b="right",
    tolerance_s=0.05,
    paired=17,
    unpaired_a=1,
    unpaired_b=2,
    median_offset_s=0.0,
    p99_offset_s=0.0,
)


def test_the_unpaired_views_are_one_event_and_leave_the_attempt_finished(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        ctx.views_unpaired("g:s1", [PAIR_COUNTS])
        assert ctx.failed_keys == []

    (event,) = logged_events(ds.base_dir, ATTEMPT, "views_unpaired")
    snapshot = reduce_run_log(run_log_path(ds.base_dir, ATTEMPT))

    assert {key: value for key, value in event.items() if key not in ("t", "ev")} == {
        "key": "g:s1",
        "pairs": [
            {
                "camera_a": "left",
                "camera_b": "right",
                "tolerance_s": 0.05,
                "paired": 17,
                "unpaired_a": 1,
                "unpaired_b": 2,
            }
        ],
    }
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 0
    outcome = attempt_outcome(snapshot["status"], snapshot["entries_failed"])
    assert outcome == "finished"


def test_the_unpaired_views_without_a_run_log_are_not_written(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(
        ds, kind="feature", target="speed", execution_id=ATTEMPT, track=False
    ) as ctx:
        assert isinstance(ctx, JobContext)
        assert ctx.run_log is None
        ctx.views_unpaired("g:s1", [PAIR_COUNTS])

    assert not run_log_path(ds.base_dir, ATTEMPT).exists()


# --- a drop's reason ---------------------------------------------------------------


def commit_log(ds: Dataset) -> JsonlRunLog:
    name = commit_execution_id(OTHER_BATCH)
    return JsonlRunLog(run_log_path(ds.base_dir, name), name)


def test_a_dropped_entry_writes_its_reason_only_when_it_has_one(ds: Dataset) -> None:
    bare = DroppedEntry(INDEX, "r1", ("g", "s1"))
    reasoned = DroppedEntry(INDEX, "r1", ("g", "s2"), reason="not_reached")
    with commit_log(ds) as log:
        log.started(kind="commit", target=OTHER_BATCH)
        log.committed(("E1",), {INDEX: 1}, (bare, reasoned))
        log.finished()

    (event,) = logged_events(ds.base_dir, commit_execution_id(OTHER_BATCH), "committed")
    items = TypeAdapter(list[dict[str, object]]).validate_python(
        event["entries_dropped"]
    )

    assert ["reason" in item for item in items] == [False, True]
    assert batch_commit_state(ds.base_dir, OTHER_BATCH).entries_dropped == (
        bare,
        reasoned,
    )


def test_a_dropped_entry_of_an_older_log_reads_with_no_reason(ds: Dataset) -> None:
    name = commit_execution_id(OTHER_BATCH)
    old = {"index": INDEX, "run_id": "r1", "entry": ["g", "s1"]}
    _ = write_run_log(
        ds.base_dir,
        name,
        [
            {"t": "2026-01-01T00:00:00Z", "ev": "started", "kind": "commit"},
            {
                "t": "2026-01-01T00:00:01Z",
                "ev": "committed",
                "attempts": ["E1"],
                "generations": {INDEX: 1},
                "entries_dropped": [old],
            },
            {"t": "2026-01-01T00:00:02Z", "ev": "finished"},
        ],
    )

    state = batch_commit_state(ds.base_dir, OTHER_BATCH)

    assert state.entries_dropped == (DroppedEntry(INDEX, "r1", ("g", "s1")),)
    assert state.entries_dropped[0].reason == ""


def test_a_dropped_entry_with_a_field_the_reader_does_not_know_still_reads(
    ds: Dataset,
) -> None:
    name = commit_execution_id(OTHER_BATCH)
    newer = {
        "index": INDEX,
        "run_id": "r1",
        "entry": ["g", "s1"],
        "reason": "held",
        "from_a_later_mosaic": {"a": 1},
    }
    _ = write_run_log(
        ds.base_dir,
        name,
        [
            {"t": "2026-01-01T00:00:00Z", "ev": "started", "kind": "commit"},
            {
                "t": "2026-01-01T00:00:01Z",
                "ev": "committed",
                "attempts": ["E1"],
                "generations": {},
                "entries_dropped": [newer],
            },
        ],
    )

    state = batch_commit_state(ds.base_dir, OTHER_BATCH)

    assert state.entries_dropped == (
        DroppedEntry(INDEX, "r1", ("g", "s1"), reason="held"),
    )


# --- a log written before these fields ---------------------------------------------


def log_lines(extra: Mapping[str, object]) -> list[dict[str, object]]:
    """One attempt's lines, with *extra* merged into ``run_id`` and ``entry_end``."""
    return [
        {"t": "2026-01-01T00:00:00Z", "ev": "started", "kind": "feature"},
        {"t": "2026-01-01T00:00:01Z", "ev": "run_id", "run_id": "r1", **extra},
        {
            "t": "2026-01-01T00:00:02Z",
            "ev": "entry_end",
            "index": 1,
            "total": 2,
            "key": "g:s1",
            "rowed": True,
            **extra,
        },
        {"t": "2026-01-01T00:00:03Z", "ev": "finished"},
    ]


def test_a_run_log_with_the_new_fields_folds_as_one_without_them(ds: Dataset) -> None:
    older = "01J0000000000000000000A001"
    newer = "01J0000000000000000000A002"
    _ = write_run_log(ds.base_dir, older, log_lines({}))
    _ = write_run_log(
        ds.base_dir,
        newer,
        log_lines(
            {
                "no_row": "linked",
                "rows_in": [{"index": INDEX, "run_id": "r1", "generation": 3}],
            }
        ),
    )

    folded_older = read_run(run_log_dir(ds.base_dir), older)
    folded_newer = read_run(run_log_dir(ds.base_dir), newer)

    assert folded_older is not None
    assert folded_newer is not None
    assert folded_newer == {
        **folded_older,
        "execution_id": folded_newer["execution_id"],
    }
    assert folded_older["status"] == "finished"


def test_an_older_log_is_read_by_the_current_reader_line_for_line(ds: Dataset) -> None:
    lines = log_lines({})
    _ = write_run_log(ds.base_dir, ATTEMPT, lines)

    assert all_logged_events(ds.base_dir, ATTEMPT) == lines
    snapshot = read_run(run_log_dir(ds.base_dir), ATTEMPT)
    assert snapshot is not None
    assert (snapshot["run_id"], snapshot["status"]) == ("r1", "finished")


# --- expect_entries ----------------------------------------------------------------


def expected_text(ds: Dataset, batch: str) -> str:
    return expected_record_path(ds.base_dir, batch).read_text()


def test_the_toolkit_label_names_the_distribution_and_the_installed_version() -> None:
    version = installed_version()

    assert toolkit_label() == (
        f"{DISTRIBUTION_NAME} {version}" if version else DISTRIBUTION_NAME
    )


def test_the_toolkit_label_is_the_name_alone_when_no_version_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mosaic.version.installed_version", lambda: "")

    assert toolkit_label() == DISTRIBUTION_NAME


def test_a_batch_of_one_writes_the_record_of_its_entries(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        record = ctx.expect_entries(ENTRIES)

    held = read_expected_entries(ds.base_dir, ATTEMPT)

    assert held is not None
    assert held.tasks == {"": tuple(ENTRIES)}
    assert held.written_by == toolkit_label()
    assert record == held


def test_a_batch_of_one_adopts_the_record_it_finds(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)
    _ = write_expected_entries(
        ds.base_dir, ATTEMPT, {"": [("g", "s1"), ("g", "s9")]}, written_by="earlier"
    )
    before = expected_text(ds, ATTEMPT)

    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        record = ctx.expect_entries(ENTRIES)

    assert record is not None
    assert record.written_by == "earlier"
    assert record.tasks == {"": (("g", "s1"), ("g", "s9"))}
    assert expected_text(ds, ATTEMPT) == before


def test_a_batch_of_several_writes_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, OTHER_BATCH)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        record = ctx.expect_entries(ENTRIES)

    assert record is None
    assert not expected_record_path(ds.base_dir, OTHER_BATCH).exists()
    assert not (ds.base_dir / ".mosaic" / "rows" / ATTEMPT).exists()


def test_an_attempt_outside_attempt_mode_writes_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        record = ctx.expect_entries(ENTRIES)

    assert record is None
    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_an_attempt_that_records_no_rows_writes_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)
    with job_context(
        ds,
        kind="feature",
        target="speed",
        execution_id=ATTEMPT,
        records_rows=False,
    ) as ctx:
        record = ctx.expect_entries(ENTRIES)

    assert record is None
    assert not expected_record_path(ds.base_dir, ATTEMPT).exists()


def test_the_record_a_batch_of_one_wrote_holds_what_json_says(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, ATTEMPT)
    with job_context(ds, kind="feature", target="speed", execution_id=ATTEMPT) as ctx:
        _ = ctx.expect_entries([("", "s1", "top")])

    payload = json.loads(expected_text(ds, ATTEMPT))

    assert payload["tasks"] == {"": [["", "s1", "top"]]}
    assert payload["batch"] == ATTEMPT
