"""A regressed index: the verified reader's refusal and ``mosaic runs commit --repair``.

A regressed index holds the digest of an older generation than its latest record, which
a late rename, a rename that never happened or a client's stale cache leaves. A verified
reader waits the visibility limit for the newer generation and then refuses, flagging
the refusal as a regression and naming the repair verb. The verb replays the newest
record under the fence, once it has seen the regression for the limit and the newest
record's writer is not live. A reader never repairs.

The library tests run on a stepped clock, so a wait of the visibility limit costs no
time. The verb's tests run on the real clock with a limit of a third of a second.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.generations import (
    GenerationWriter,
    IndexGenerationStale,
    NO_SIDECAR_RULES,
    content_digest,
    repair_generation,
    verified_index_snapshot,
)
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.visibility import (
    OS_VIEW,
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    visibility_limit,
)
from tests.helpers import (
    INDEX_NAME,
    RecordingView,
    SteppedClock,
    assert_tree_unchanged,
    commit,
    commit_over,
    execution_id,
    key_append,
    make_dataset,
    records_of,
    replace_file,
    rows_build,
    file_digests,
    tree_snapshot,
    wall_clock_of,
    write_attempt,
    write_rows_file,
)

LIMIT: Final = 1800.0
REPAIRER: Final = GenerationWriter(execution_id="", process="01REPAIRER")
PAYLOAD: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


@pytest.fixture(autouse=True)
def _no_held_records() -> None:
    forget_pending()


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


def _keys(index: Path) -> list[str]:
    return [str(key) for key in read_index_frame(index)["key"]]


def _three_generations(root: Path, index: Path) -> list[bytes]:
    """Commit the keys a, b and c as generations 1 to 3; return the three files."""
    files: list[bytes] = []
    for name, key in (("1", "a"), ("2", "b"), ("3", "c")):
        rows = write_rows_file(root, name, [key_append(INDEX_NAME, key)])
        _ = commit_over(
            OsView(),
            root,
            index,
            rows_build(root, rows, 1, 1, INDEX_NAME),
            SteppedClock(),
        )
        files.append(index.read_bytes())
    return files


def _regressed(root: Path, index: Path) -> list[bytes]:
    """Three generations, with the file put back to the first one's bytes."""
    files = _three_generations(root, index)
    replace_file(index, files[0])
    return files


def _repair(
    view: OsView | RecordingView,
    root: Path,
    index: Path,
    clock: SteppedClock,
    *,
    live_writer: bool = False,
) -> bool:
    """Repair *index* on *clock*.

    The wall clock runs with *clock*, so the newest record ages past its writer's
    liveness while the repair waits, unless *live_writer* stops it at the real time.
    """
    now = datetime.now(UTC)
    return repair_generation(
        view,
        root,
        index,
        REPAIRER,
        rules=NO_SIDECAR_RULES,
        clock=clock,
        sleep=clock.sleep,
        wall_clock=(lambda: now) if live_writer else wall_clock_of(clock),
    )


# --- The verified reader --------------------------------------------------------


def test_a_verified_reader_refuses_a_regressed_index_after_the_limit_naming_the_repair(
    tmp_path: Path, index: Path
) -> None:
    regressed = _regressed(tmp_path, index)[0]
    before = tree_snapshot(tmp_path)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_snapshot(
            OS_VIEW, tmp_path, index, at_least=3, clock=clock, sleep=clock.sleep
        )

    assert raised.value.regressed
    assert f"mosaic runs commit -m dataset.yaml --repair {INDEX_NAME}" in str(
        raised.value
    )
    assert clock.now >= LIMIT
    assert index.read_bytes() == regressed
    assert_tree_unchanged(tmp_path, before)


def test_a_file_one_generation_behind_is_refused_as_a_regression(
    tmp_path: Path, index: Path
) -> None:
    files = _three_generations(tmp_path, index)
    replace_file(index, files[1])
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_snapshot(
            OS_VIEW, tmp_path, index, at_least=3, clock=clock, sleep=clock.sleep
        )

    assert raised.value.regressed
    assert f"--repair {INDEX_NAME}" in str(raised.value)
    assert clock.now >= LIMIT


def test_a_regressed_index_that_comes_back_within_the_limit_is_read(
    tmp_path: Path, index: Path
) -> None:
    files = _regressed(tmp_path, index)
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            replace_file(index, files[2])

    snapshot = verified_index_snapshot(
        OS_VIEW, tmp_path, index, at_least=3, clock=clock, sleep=sleep
    )

    assert snapshot.generation == 3
    assert clock.now < LIMIT


def test_a_generation_not_yet_listed_is_refused_as_no_regression(
    tmp_path: Path, index: Path
) -> None:
    _ = _three_generations(tmp_path, index)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_snapshot(
            OS_VIEW, tmp_path, index, at_least=4, clock=clock, sleep=clock.sleep
        )

    assert not raised.value.regressed
    assert "--repair" not in str(raised.value)


# --- The repair -----------------------------------------------------------------


def test_repair_publishes_the_newest_generation_once_its_writer_is_not_live(
    tmp_path: Path, index: Path
) -> None:
    files = _regressed(tmp_path, index)
    records = records_of(tmp_path, index)
    clock = SteppedClock()
    view = RecordingView(OsView())
    renamed_at: list[float] = []
    view.hook = lambda operation, path: (
        renamed_at.append(clock.now)
        if operation == "rename" and path == index
        else None
    )

    repaired = _repair(view, tmp_path, index, clock)

    assert repaired
    assert index.read_bytes() == files[2]
    assert content_digest(index.read_bytes()) == records[-1]["digest"]
    assert records_of(tmp_path, index) == records
    assert renamed_at
    assert renamed_at[0] >= LIMIT


def test_repair_leaves_a_regressed_index_while_its_writer_is_live(
    tmp_path: Path, index: Path
) -> None:
    files = _regressed(tmp_path, index)
    paths = sorted(tree_snapshot(tmp_path))
    digests = file_digests(tmp_path)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale) as raised:
        _ = _repair(OsView(), tmp_path, index, clock, live_writer=True)

    assert raised.value.regressed
    assert clock.now >= LIMIT
    assert index.read_bytes() == files[0]
    # The wait changes directories, which moves their times and leaves no file.
    assert sorted(tree_snapshot(tmp_path)) == paths
    assert file_digests(tmp_path) == digests


def test_repair_of_an_index_that_matches_its_newest_record_writes_nothing(
    tmp_path: Path, index: Path
) -> None:
    _ = _three_generations(tmp_path, index)
    before = tree_snapshot(tmp_path)
    clock = SteppedClock()

    repaired = _repair(OsView(), tmp_path, index, clock)

    assert not repaired
    assert clock.sleeps == []
    assert_tree_unchanged(tmp_path, before)


# --- The verb -------------------------------------------------------------------


@pytest.fixture
def ds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.3")
    return make_dataset(tmp_path / "dataset")


def _run_commit(ds: Dataset, *arguments: str) -> Result:
    return CliRunner().invoke(
        app, ["runs", "commit", "-m", str(ds.manifest_path), *arguments, "--json"]
    )


def _committed_twice_and_regressed(ds: Dataset) -> tuple[bytes, bytes]:
    """Commit a, then b, in two batches; put the file back to the first; return both."""
    files: list[bytes] = []
    for number, key in ((1, "a"), (2, "b")):
        batch = f"array-910{number}"
        written = write_attempt(
            ds.base_dir, batch, execution_id(number), [key_append(INDEX_NAME, key)]
        )
        assert commit(ds, [written], batch=batch).outcome.status == "finished"
        files.append((ds.base_dir / INDEX_NAME).read_bytes())
    replace_file(ds.base_dir / INDEX_NAME, files[0])
    return files[0], files[1]


def test_the_command_a_regressed_index_names_repairs_it(ds: Dataset) -> None:
    index = ds.base_dir / INDEX_NAME
    _, newest = _committed_twice_and_regressed(ds)
    with pytest.raises(IndexGenerationStale) as raised:
        _ = verified_index_snapshot(OS_VIEW, ds.base_dir, index, at_least=2)
    named = re.search(
        r"mosaic runs commit -m dataset\.yaml --repair ([^`\s]+)", str(raised.value)
    )
    assert named is not None

    result = _run_commit(ds, "--repair", named.group(1))

    assert result.exit_code == 0, result.stderr
    assert PAYLOAD.validate_json(result.stdout) == {
        "status": "repaired",
        "index": INDEX_NAME,
    }
    assert index.read_bytes() == newest
    assert _keys(index) == ["a", "b"]


def test_repair_of_a_current_index_reports_it_current(ds: Dataset) -> None:
    _, newest = _committed_twice_and_regressed(ds)
    index = ds.base_dir / INDEX_NAME
    replace_file(index, newest)
    records = records_of(ds.base_dir, index)

    result = _run_commit(ds, "--repair", INDEX_NAME)

    assert result.exit_code == 0, result.stderr
    assert PAYLOAD.validate_json(result.stdout) == {
        "status": "current",
        "index": INDEX_NAME,
    }
    assert index.read_bytes() == newest
    assert records_of(ds.base_dir, index) == records


@pytest.mark.parametrize(
    "others",
    [["--batch", "array-9101"], ["--accept-current", INDEX_NAME]],
)
def test_repair_takes_no_other_option(ds: Dataset, others: list[str]) -> None:
    regressed, _ = _committed_twice_and_regressed(ds)

    result = _run_commit(ds, "--repair", INDEX_NAME, *others)

    assert result.exit_code == 2
    assert (ds.base_dir / INDEX_NAME).read_bytes() == regressed


def test_repair_of_an_untracked_index_exits_two(ds: Dataset) -> None:
    result = _run_commit(ds, "--repair", "features/none/index.csv")

    assert result.exit_code == 2
    assert "not a tracked index" in result.stderr


def test_repair_that_cannot_publish_exits_one_and_names_the_index(
    ds: Dataset,
) -> None:
    _ = _committed_twice_and_regressed(ds)
    foreign = pd.DataFrame({"key": ["z"]}).to_csv(index=False).encode("utf-8")
    replace_file(ds.base_dir / INDEX_NAME, foreign)

    with visibility_limit(0):
        result = _run_commit(ds, "--repair", INDEX_NAME)

    assert result.exit_code == 1
    assert f"repairing {INDEX_NAME} failed" in result.stderr
    assert "--accept-current" in result.stderr
    assert (ds.base_dir / INDEX_NAME).read_bytes() == foreign
