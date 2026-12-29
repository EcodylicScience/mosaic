"""Incomplete generations, replay of a regression, retention and verified reads.

A writer killed after its link leaves a record whose index rename, or whose sidecar
write, never happened. These cases kill a writer at one operation and check what
the next writer, a verified reader and the retention of a later commit do: only a
writer repairs, only after it has seen the state for the visibility limit and the
record's writer is not live, and a folder that is gone is never created or waited on.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.commit import refuse_uncommitted_rows
from mosaic.core.pipeline import generations
from mosaic.core.pipeline.generations import (
    AppliedRange,
    GenerationBuild,
    GenerationWriter,
    NO_SIDECAR_RULES,
    IndexGenerationStale,
    SidecarRule,
    commit_generation,
    content_digest,
    generation_directory,
    named_rows_files,
    verified_index_read,
)
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.rows_file import (
    FeatureParams,
    Finish,
    IndexMutation,
    MediaRows,
    RawDigests,
    RowsRead,
    RowsWriter,
    UpdateCells,
    direct_rows_file_path,
    row_cells,
)
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    SharedView,
    visibility_limit_seconds,
)
from tests.helpers import (
    ASKED_RULES,
    INDEX_NAME,
    WRITER,
    Appending,
    Killed,
    KeyRow,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    age_records,
    asked_bytes,
    commit_over,
    index_text,
    key_append,
    link_record,
    params_record,
    raw_frame,
    raw_row_cells,
    record_numbers,
    records_of,
    replace_file,
    rows_build,
    wall_clock_of,
    write_rows_file,
)

SIDECAR = "features/speed/run-a/params.json"
LIMIT = 1800.0
LONG_AGO = "2026-01-01T00:00:00Z"
OTHER_HOST = "another-host.invalid"


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


def _keys(index: Path) -> list[str]:
    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    return frame["key"].tolist()


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _seed(root: Path, index: Path, *keys: str) -> None:
    _ = commit_over(OsView(), root, index, Appending(*keys), SteppedClock())


def _killed[V](
    root: Path,
    index: Path,
    build: Callable[[pd.DataFrame], GenerationBuild[V]],
    at: Path,
    *,
    writer: GenerationWriter = WRITER,
) -> None:
    """Run a commit that dies at the rename of *at*, after its record is linked."""
    view = RecordingView(OsView())

    def hook(operation: str, path: Path) -> None:
        if operation == "rename" and path == at:
            raise Killed

    view.hook = hook
    with pytest.raises(Killed):
        _ = commit_over(
            view, root, index, build, SteppedClock(), writer=writer, rules=ASKED_RULES
        )


def _incomplete_index(
    root: Path, index: Path, *, writer: GenerationWriter = WRITER
) -> str:
    """Seed one generation, then kill the next after its link; return its rows file."""
    _seed(root, index, "s")
    file = write_rows_file(root, "1", [key_append(INDEX_NAME, "a", "b")])
    _killed(root, index, rows_build(root, file, 1, 1, INDEX_NAME), index, writer=writer)
    return file


def _sidecar_only(
    root: Path, index: Path, *asked: str, writer: GenerationWriter = WRITER
) -> str:
    """Seed one generation, then kill a sidecar-only generation before its sidecar."""
    _seed(root, index, "s")
    (root / SIDECAR).parent.mkdir(parents=True, exist_ok=True)
    file = write_rows_file(root, "p", [params_record(INDEX_NAME, "run-a", *asked)])
    build = rows_build(root, file, 1, 1, INDEX_NAME, rules=ASKED_RULES)
    _killed(root, index, build, root / SIDECAR, writer=writer)
    return file


def _killed_with_a_sidecar(root: Path, index: Path) -> None:
    """Seed one generation, then kill the next after its link; it names one sidecar."""
    _seed(root, index, "s")
    (root / SIDECAR).parent.mkdir(parents=True, exist_ok=True)
    file = write_rows_file(
        root,
        "1",
        [key_append(INDEX_NAME, "a"), params_record(INDEX_NAME, "run-a", "x")],
    )
    _killed(
        root,
        index,
        rows_build(root, file, 1, 2, INDEX_NAME, rules=ASKED_RULES),
        index,
    )


def _run_log(
    root: Path,
    execution_id: str,
    *events: tuple[str, float],
    interval: float = 60.0,
) -> None:
    """Write a run-log of events, each as its name and the seconds it happened ago.

    The ``started`` event declares a liveness interval of *interval* seconds.
    """
    now = datetime.now(UTC)
    lines: list[str] = []
    for name, ago in events:
        record: dict[str, object] = {
            "ev": name,
            "t": (now - timedelta(seconds=ago)).isoformat(),
        }
        if name == "started":
            record |= {"kind": "run", "host": OTHER_HOST, "liveness_interval": interval}
        lines.append(json.dumps(record))
    path = root / ".mosaic" / "runs" / f"{execution_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _repair_with(
    view: SharedView,
    root: Path,
    index: Path,
    clock: SteppedClock,
    *keys: str,
) -> Appending:
    """Commit *keys* as a writer whose wall clock runs with the stepped clock."""
    build = Appending(*keys)
    _ = commit_over(
        view,
        root,
        index,
        build,
        clock,
        rules=ASKED_RULES,
        wall_clock=wall_clock_of(clock),
    )
    return build


# --- Repair of an incomplete index ---------------------------------------------


def test_a_writer_repairs_an_incomplete_generation_by_replaying_its_ranges_after_the_limit(
    tmp_path: Path, index: Path
) -> None:
    _ = _incomplete_index(tmp_path, index)
    stuck = index.read_bytes()
    clock = SteppedClock()
    view = RecordingView(OsView())
    renamed_at: list[float] = []
    view.hook = lambda operation, path: (
        renamed_at.append(clock.now)
        if operation == "rename" and path == index
        else None
    )

    _ = _repair_with(view, tmp_path, index, clock, "c")

    records = records_of(tmp_path, index)
    assert _keys(index) == ["s", "a", "b", "c"]
    assert [record["generation"] for record in records] == [0, 1, 2, 3]
    assert records[3]["base"] == records[2]["digest"]
    assert content_digest(index.read_bytes()) == records[3]["digest"]
    assert index.read_bytes() != stuck
    assert renamed_at[0] >= LIMIT
    assert visibility_limit_seconds() == LIMIT


def test_a_live_writer_is_not_repaired_and_the_commit_gives_up_at_the_limit(
    tmp_path: Path, index: Path
) -> None:
    _ = _incomplete_index(tmp_path, index)
    before = _tree(tmp_path)
    build = Appending("c")

    with pytest.raises(IndexGenerationStale, match="visibility limit"):
        _ = commit_over(OsView(), tmp_path, index, build, SteppedClock())

    assert build.bases == []
    assert _tree(tmp_path) == before


def test_a_writer_whose_run_log_is_terminal_is_repaired_at_once_after_the_limit(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-DEAD", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-DEAD", ("started", 5.0), ("finished", 1.0))
    clock = SteppedClock()
    view = RecordingView(OsView())
    renamed_at: list[float] = []
    view.hook = lambda operation, path: (
        renamed_at.append(clock.now)
        if operation == "rename" and path == index
        else None
    )

    _ = commit_over(view, tmp_path, index, Appending("c"), clock)

    assert _keys(index) == ["s", "a", "b", "c"]
    assert renamed_at[0] >= LIMIT


def test_a_writer_whose_run_log_is_current_is_not_repaired(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-LIVE", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-LIVE", ("started", 30.0), ("alive", 20.0))

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == ["s"]


def test_a_writer_silent_for_more_than_two_intervals_and_less_than_the_window_is_live(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-SILENT", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-SILENT", ("started", 900.0), ("alive", 200.0))

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == ["s"]


def test_a_writer_whose_run_log_reads_dead_by_the_window_is_repaired(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-DEAD", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-DEAD", ("started", 1500.0), ("alive", 700.0))

    _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == ["s", "a", "b", "c"]


def test_a_writer_is_live_for_the_window_its_own_run_log_declares(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-SLOW", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-SLOW", ("started", 2500.0), ("alive", 1000.0), interval=300.0)

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == ["s"]


def test_a_writer_with_no_run_log_is_judged_by_the_age_of_its_record(
    tmp_path: Path, index: Path
) -> None:
    _ = _incomplete_index(tmp_path, index)
    clock = SteppedClock()

    _ = _repair_with(OsView(), tmp_path, index, clock, "c")

    assert _keys(index) == ["s", "a", "b", "c"]


def test_a_writer_whose_run_log_declares_no_interval_is_judged_by_the_age_of_its_record(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-OLD", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-OLD", ("started", 30.0), ("alive", 20.0), interval=0.0)

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "c")

    assert _keys(index) == ["s", "a", "b", "c"]


def test_a_writer_whose_run_log_declares_no_interval_is_live_while_its_record_is_young(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-NEW", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-NEW", ("started", 30.0), ("alive", 20.0), interval=0.0)

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == ["s"]


def test_a_replay_that_does_not_reproduce_the_digest_raises_and_writes_nothing(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "s")
    file = write_rows_file(tmp_path, "1", [key_append(INDEX_NAME, "a")])
    link_record(
        tmp_path,
        index,
        2,
        base=str(records_of(tmp_path, index)[1]["digest"]),
        digest="sha256:" + "0" * 64,
        applied=(AppliedRange(file, 1, 1),),
        at=LONG_AGO,
    )
    before = _tree(tmp_path)

    with pytest.raises(IndexGenerationStale, match="does not reproduce"):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _tree(tmp_path) == before


def test_a_replay_of_a_generation_holding_only_a_finish_applies_it(
    tmp_path: Path, index: Path
) -> None:
    stamp = "2026-12-12T09:00:00+00:00"
    seeded = pd.DataFrame(
        row_cells([KeyRow(abs_path=Path("a.parquet"), run_id="r", key="s")])
    )
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        lambda base: GenerationBuild(seeded.copy(), None),
        SteppedClock(),
    )
    file = write_rows_file(
        tmp_path, "1", [Finish(INDEX_NAME, "KeyRow", "r", None, stamp)]
    )
    _killed(tmp_path, index, rows_build(tmp_path, file, 1, 1, INDEX_NAME), index)

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "c")

    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    assert frame["key"].tolist() == ["s", "c"]
    assert frame["finished_at"].tolist()[0] == stamp


def test_a_replay_of_a_media_record_applies_it(tmp_path: Path, index: Path) -> None:
    _seed(tmp_path, index, "s")
    record = MediaRows(INDEX_NAME, ({"abs_path": "media/a.mp4", "video_uuid": "v"},))
    file = write_rows_file(tmp_path, "1", [record])
    _killed(tmp_path, index, rows_build(tmp_path, file, 1, 1, INDEX_NAME), index)

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "c")

    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    assert frame["abs_path"].tolist() == ["", "media/a.mp4", ""]
    assert frame["video_uuid"].tolist() == ["", "v", ""]


def test_a_replay_of_a_generation_holding_raw_digests_reproduces_its_digest(
    tmp_path: Path,
) -> None:
    raw_index = tmp_path / "tracks_raw" / "index.csv"
    seeded = raw_frame(
        raw_row_cells("raw/a.npz"), raw_row_cells("raw/b.npz", sequence="t")
    )
    _ = commit_over(
        OsView(),
        tmp_path,
        raw_index,
        lambda base: GenerationBuild(seeded.copy(), None),
        SteppedClock(),
    )
    record = RawDigests(
        index="tracks_raw/index.csv",
        family="TracksRawRow",
        run_id="convert.1-abcdef0123",
        abs_path="raw/a.npz",
        size_bytes=10,
        mtime_iso="2026-12-01T10:00:00+00:00",
        md5="0123456789abcdef0123456789abcdef",
        companions=(),
    )
    file = write_rows_file(tmp_path, "1", [record])
    _killed(
        tmp_path,
        raw_index,
        rows_build(tmp_path, file, 1, 1, "tracks_raw/index.csv"),
        raw_index,
    )
    clock = SteppedClock()

    _ = commit_over(
        OsView(),
        tmp_path,
        raw_index,
        lambda base: GenerationBuild(base.copy(), None),
        clock,
        rules=ASKED_RULES,
        wall_clock=wall_clock_of(clock),
    )

    frame = pd.read_csv(raw_index, dtype=str, keep_default_na=False)
    assert frame["md5"].tolist() == ["0123456789abcdef0123456789abcdef", ""]


def test_repair_waits_for_the_rows_of_its_ranges_to_be_visible(
    tmp_path: Path, index: Path
) -> None:
    file = _incomplete_index(tmp_path, index)
    clock = SteppedClock()
    view = RecordingView(OsView())
    view.invisible = {tmp_path / file}

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.now >= 2 * LIMIT:
            view.invisible = set()

    _ = commit_generation(
        view,
        tmp_path,
        index,
        Appending("c"),
        WRITER,
        rules=NO_SIDECAR_RULES,
        clock=clock,
        sleep=sleep,
        wall_clock=wall_clock_of(clock),
    )

    assert _keys(index) == ["s", "a", "b", "c"]


# --- Sidecar-only generations ---------------------------------------------------


def test_a_sidecar_only_generation_killed_after_its_link_is_repaired_by_the_next_writer(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    assert not (tmp_path / SIDECAR).exists()
    records = records_of(tmp_path, index)
    assert records[2]["base"] == records[2]["digest"]
    clock = SteppedClock()

    _ = _repair_with(OsView(), tmp_path, index, clock, "b")

    assert (tmp_path / SIDECAR).read_bytes() == asked_bytes("x")
    assert _keys(index) == ["s", "b"]
    assert clock.now >= LIMIT


def test_a_half_merged_params_file_is_repaired_to_the_merged_document_the_record_holds(
    tmp_path: Path, index: Path
) -> None:
    (tmp_path / SIDECAR).parent.mkdir(parents=True)
    _ = (tmp_path / SIDECAR).write_bytes(asked_bytes("w"))
    _ = _sidecar_only(tmp_path, index, "x")
    assert (tmp_path / SIDECAR).read_bytes() == asked_bytes("w")

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "b")

    merged = asked_bytes("w", "x", last="x")
    assert (tmp_path / SIDECAR).read_bytes() == merged
    assert records_of(tmp_path, index)[2]["sidecars"] == {
        SIDECAR: content_digest(merged)
    }


def test_a_sidecar_that_stays_refused_is_not_repaired(
    tmp_path: Path, index: Path
) -> None:
    (tmp_path / SIDECAR).parent.mkdir(parents=True)
    _ = (tmp_path / SIDECAR).write_bytes(asked_bytes("w"))
    _ = _sidecar_only(tmp_path, index, "x")
    before = _tree(tmp_path)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[tmp_path / SIDECAR] = ["einval"] * 500

    with pytest.raises(IndexGenerationStale, match="refused to open") as refused:
        _ = _repair_with(host, tmp_path, index, SteppedClock(), "b")

    assert refused.value.command is None
    assert _tree(tmp_path) == before


def _refusing_the_repair_read(
    clock: SteppedClock, sidecar: Path, times: int
) -> SharedView:
    """A view that refuses *times* reads of *sidecar* which follow the check of a look."""
    view = RecordingView(OsView())
    checked_at: list[float] = []
    refusals: list[float] = []

    def refuse_the_second_read_of_a_look(operation: str, path: Path) -> None:
        if operation != "read_bytes" or path != sidecar or len(refusals) == times:
            return
        if checked_at and checked_at[-1] == clock.now:
            refusals.append(clock.now)
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        checked_at.append(clock.now)

    view.hook = refuse_the_second_read_of_a_look
    return view


def test_a_repair_waits_when_it_cannot_open_the_sidecar(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    clock = SteppedClock()
    view = _refusing_the_repair_read(clock, tmp_path / SIDECAR, times=1)

    _ = _repair_with(view, tmp_path, index, clock, "b")

    assert (tmp_path / SIDECAR).read_bytes() == asked_bytes("x")
    assert index.read_bytes() == index_text("s", "b")


def test_a_refused_open_at_every_repair_read_of_a_sidecar_rebuilds_nothing(
    tmp_path: Path, index: Path
) -> None:
    (tmp_path / SIDECAR).parent.mkdir(parents=True)
    _ = (tmp_path / SIDECAR).write_bytes(asked_bytes("w"))
    _ = _sidecar_only(tmp_path, index, "x")
    before = _tree(tmp_path)
    clock = SteppedClock()
    view = _refusing_the_repair_read(clock, tmp_path / SIDECAR, times=500)

    with pytest.raises(IndexGenerationStale, match="refused to open") as refused:
        _ = _repair_with(view, tmp_path, index, clock, "b")

    assert refused.value.command is None
    assert refused.value.path == tmp_path / SIDECAR
    assert _tree(tmp_path) == before


def test_a_merge_that_misses_the_recorded_digest_raises_and_leaves_the_sidecar_alone(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "s")
    file = write_rows_file(tmp_path, "p", [params_record(INDEX_NAME, "run-a", "x")])
    digest = str(records_of(tmp_path, index)[1]["digest"])
    link_record(
        tmp_path,
        index,
        2,
        base=digest,
        digest=digest,
        applied=(AppliedRange(file, 1, 1),),
        sidecars={SIDECAR: "sha256:" + "1" * 64},
        at=LONG_AGO,
    )
    (tmp_path / SIDECAR).parent.mkdir(parents=True)

    with pytest.raises(IndexGenerationStale, match="params.json"):
        _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "b")

    assert not (tmp_path / SIDECAR).exists()


def test_a_sidecar_without_rules_to_rebuild_it_raises_instead_of_guessing(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale, match="cannot be rebuilt"):
        _ = commit_over(
            OsView(),
            tmp_path,
            index,
            Appending("b"),
            clock,
            wall_clock=wall_clock_of(clock),
        )

    assert not (tmp_path / SIDECAR).exists()


def test_a_second_hosts_generation_does_not_proceed_while_the_latest_sidecar_is_unwritten(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    before = _tree(tmp_path)
    build = Appending("b")

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(
            OsView(), tmp_path, index, build, SteppedClock(), rules=ASKED_RULES
        )

    assert build.bases == []
    assert _tree(tmp_path) == before


def test_a_verified_reader_waits_for_the_sidecar_and_then_reads(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            replace_file(tmp_path / SIDECAR, asked_bytes("x"))

    frame = verified_index_read(
        OsView(),
        tmp_path,
        index,
        sidecars=[tmp_path / SIDECAR],
        clock=clock,
        sleep=sleep,
    )

    assert frame["key"].tolist() == ["s"]
    assert len(clock.sleeps) == 3


def test_a_verified_reader_past_the_limit_raises_and_leaves_the_tree_byte_identical(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    before = _tree(tmp_path)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale, match="params.json"):
        _ = verified_index_read(
            OsView(),
            tmp_path,
            index,
            sidecars=[tmp_path / SIDECAR],
            clock=clock,
            sleep=clock.sleep,
        )

    assert clock.now >= LIMIT
    assert _tree(tmp_path) == before


def test_a_verified_reader_does_not_repair_an_incomplete_index_whatever_the_writer(
    tmp_path: Path, index: Path
) -> None:
    writer = GenerationWriter(execution_id="E-DEAD", process="p")
    _ = _incomplete_index(tmp_path, index, writer=writer)
    _run_log(tmp_path, "E-DEAD", ("started", 5.0), ("finished", 1.0))
    before = _tree(tmp_path)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale):
        _ = verified_index_read(
            OsView(), tmp_path, index, clock=clock, sleep=clock.sleep
        )

    assert _tree(tmp_path) == before


# --- A sidecar whose folder is gone ---------------------------------------------


def test_a_sidecar_whose_folder_is_gone_is_not_incomplete_and_nothing_waits_on_it(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    shutil.rmtree((tmp_path / SIDECAR).parent)
    clock = SteppedClock()

    _ = commit_over(OsView(), tmp_path, index, Appending("b"), clock, rules=ASKED_RULES)

    assert clock.sleeps == []
    assert _keys(index) == ["s", "b"]
    assert not (tmp_path / SIDECAR).parent.exists()


def test_a_commit_does_not_create_the_folder_of_a_sidecar_it_names(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "s")
    body = asked_bytes("x")

    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        Appending("b", sidecars={SIDECAR: body}),
        SteppedClock(),
    )

    assert _keys(index) == ["s", "b"]
    assert not (tmp_path / SIDECAR).parent.exists()
    assert records_of(tmp_path, index)[-1]["sidecars"] == {
        SIDECAR: content_digest(body)
    }


def test_a_commit_writes_the_sidecar_whose_folder_exists(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "s")
    (tmp_path / SIDECAR).parent.mkdir(parents=True)
    body = asked_bytes("x")

    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        Appending("b", sidecars={SIDECAR: body}),
        SteppedClock(),
    )

    assert (tmp_path / SIDECAR).read_bytes() == body


def test_a_view_that_flaps_between_two_damaged_states_ends_in_a_refusal(
    tmp_path: Path, index: Path
) -> None:
    old: list[bytes] = []
    for key in "abc":
        _seed(tmp_path, index, key)
        old.append(index.read_bytes())
    _seed(tmp_path, index, "d")
    reads = [0]

    class Flapping(OsView):
        def read_bytes(self, path: Path) -> bytes:
            if path != index:
                return super().read_bytes(path)
            reads[0] += 1
            return old[reads[0] % 2]

    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        assert clock.now < 60 * LIMIT, "the wait never ended"

    with pytest.raises(IndexGenerationStale):
        _ = commit_generation(
            Flapping(),
            tmp_path,
            index,
            Appending("e"),
            WRITER,
            rules=NO_SIDECAR_RULES,
            clock=clock,
            sleep=sleep,
            wall_clock=wall_clock_of(clock),
        )


def test_repair_of_an_index_creates_no_folder_for_a_sidecar_whose_folder_is_gone(
    tmp_path: Path, index: Path
) -> None:
    _killed_with_a_sidecar(tmp_path, index)
    shutil.rmtree((tmp_path / SIDECAR).parent)

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "c")

    assert _keys(index) == ["s", "a", "c"]
    assert not (tmp_path / SIDECAR).parent.exists()


def test_a_repair_by_a_writer_without_rules_skips_the_sidecar_of_a_gone_folder(
    tmp_path: Path, index: Path
) -> None:
    _killed_with_a_sidecar(tmp_path, index)
    shutil.rmtree((tmp_path / SIDECAR).parent)

    clock = SteppedClock()
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        Appending("c"),
        clock,
        wall_clock=wall_clock_of(clock),
    )

    assert _keys(index) == ["s", "a", "c"]
    assert not (tmp_path / SIDECAR).parent.exists()


def test_a_folder_that_goes_between_the_check_and_the_write_is_not_created_by_repair(
    tmp_path: Path, index: Path
) -> None:
    _killed_with_a_sidecar(tmp_path, index)
    view = RecordingView(OsView())

    def remove_the_folder(operation: str, path: Path) -> None:
        if operation == "rename" and path == tmp_path / SIDECAR:
            shutil.rmtree(path.parent)

    view.hook = remove_the_folder

    _ = _repair_with(view, tmp_path, index, SteppedClock(), "c")

    assert _keys(index) == ["s", "a", "c"]
    assert not (tmp_path / SIDECAR).parent.exists()


def test_a_repair_that_leaves_the_damage_as_it_was_gives_up_after_a_few_limits(
    tmp_path: Path, index: Path
) -> None:
    class DropsSidecarRenames(OsView):
        def rename(self, source: Path, target: Path) -> None:
            if target.name != "params.json":
                super().rename(source, target)

    _killed_with_a_sidecar(tmp_path, index)
    (tmp_path / SIDECAR).write_bytes(b"{}")
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        assert clock.now < 12 * LIMIT, "the wait never ended"

    with pytest.raises(IndexGenerationStale):
        _ = commit_generation(
            DropsSidecarRenames(),
            tmp_path,
            index,
            Appending("c"),
            WRITER,
            clock=clock,
            sleep=sleep,
            rules=ASKED_RULES,
            wall_clock=wall_clock_of(clock),
        )

    assert _keys(index) == ["s", "a"]


def test_repair_waits_for_a_rows_file_that_reads_short(
    tmp_path: Path, index: Path
) -> None:
    file = _incomplete_index(tmp_path, index)
    clock = SteppedClock()

    class ShortRows(OsView):
        def read_bytes(self, path: Path) -> bytes:
            data = super().read_bytes(path)
            if path == tmp_path / file and clock.now < 2 * LIMIT:
                return data.splitlines(keepends=True)[0]
            return data

    _ = commit_over(
        ShortRows(),
        tmp_path,
        index,
        Appending("c"),
        clock,
        rules=ASKED_RULES,
        wall_clock=wall_clock_of(clock),
    )

    assert _keys(index) == ["s", "a", "b", "c"]


def test_a_verified_reader_that_cannot_see_the_folder_skips_the_check_and_does_not_wait(
    tmp_path: Path, index: Path
) -> None:
    _ = _sidecar_only(tmp_path, index, "x")
    view = RecordingView(OsView())
    view.invisible = {(tmp_path / SIDECAR).parent}
    clock = SteppedClock()

    frame = verified_index_read(
        view,
        tmp_path,
        index,
        sidecars=[tmp_path / SIDECAR],
        clock=clock,
        sleep=clock.sleep,
    )

    assert frame["key"].tolist() == ["s"]
    assert clock.sleeps == []


# --- The sidecars an observe pass reads -----------------------------------------


def test_observe_reads_each_sidecar_of_the_latest_record_once_and_no_older_sidecar(
    tmp_path: Path, index: Path
) -> None:
    older = "features/speed/run-old/params.json"
    latest = {
        f"features/speed/run-{n}/params.json": asked_bytes(str(n)) for n in range(3)
    }
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        Appending("s0", sidecars={older: asked_bytes("o")}),
        SteppedClock(),
    )
    _ = commit_over(
        OsView(), tmp_path, index, Appending("s1", sidecars=latest), SteppedClock()
    )
    view = RecordingView(OsView())

    _ = commit_over(view, tmp_path, index, Appending("t"), SteppedClock())

    for name in latest:
        assert view.calls.count(("read_bytes", tmp_path / name)) == 1
    assert view.calls.count(("read_bytes", tmp_path / older)) == 0


def test_a_record_naming_five_hundred_sidecars_observes_in_at_most_five_hundred_reads(
    tmp_path: Path, index: Path
) -> None:
    many = {
        f"features/many/run-{n}/params.json": asked_bytes(str(n)) for n in range(500)
    }
    _ = commit_over(
        OsView(), tmp_path, index, Appending("s", sidecars=many), SteppedClock()
    )
    view = RecordingView(OsView())

    _ = commit_over(view, tmp_path, index, Appending("t"), SteppedClock())

    assert view.count("read_bytes", under=tmp_path / "features" / "many") == 500


# --- Replay of a regression -----------------------------------------------------


def _three_generations(root: Path, index: Path) -> list[bytes]:
    """Append a, rename every row's key to m, append c; return the three files."""
    first = write_rows_file(root, "1", [key_append(INDEX_NAME, "a")])
    second = write_rows_file(
        root, "2", [UpdateCells(INDEX_NAME, "KeyRow", "r", {"key": "m"})]
    )
    third = write_rows_file(root, "3", [key_append(INDEX_NAME, "c")])
    files: list[bytes] = []
    for file in (first, second, third):
        _ = commit_over(
            OsView(),
            root,
            index,
            rows_build(root, file, 1, 1, INDEX_NAME),
            SteppedClock(),
        )
        files.append(index.read_bytes())
    return files


def test_a_regression_to_an_older_digest_is_replayed_in_record_order_after_the_limit(
    tmp_path: Path, index: Path
) -> None:
    files = _three_generations(tmp_path, index)
    assert _keys(index) == ["m", "c"]
    replace_file(index, files[0])
    clock = SteppedClock()
    view = RecordingView(OsView())
    renamed_at: list[float] = []
    view.hook = lambda operation, path: (
        renamed_at.append(clock.now)
        if operation == "rename" and path == index
        else None
    )

    _ = _repair_with(view, tmp_path, index, clock, "d")

    assert _keys(index) == ["m", "c", "d"]
    records = records_of(tmp_path, index)
    assert records[-1]["base"] == records[3]["digest"]
    assert renamed_at[0] >= LIMIT


def test_a_verified_reader_does_not_replay_a_regression(
    tmp_path: Path, index: Path
) -> None:
    files = _three_generations(tmp_path, index)
    replace_file(index, files[0])
    before = _tree(tmp_path)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale):
        _ = verified_index_read(
            OsView(), tmp_path, index, clock=clock, sleep=clock.sleep
        )

    assert _tree(tmp_path) == before


def _shared_digest(root: Path, index: Path) -> tuple[bytes, str]:
    """Generations 1 to 4 where 1 and 2 hold one file; the rows of 2 are then gone."""
    (root / SIDECAR).parent.mkdir(parents=True, exist_ok=True)
    one = write_rows_file(root, "1", [key_append(INDEX_NAME, "a")])
    two = write_rows_file(root, "2", [params_record(INDEX_NAME, "run-a", "x")])
    three = write_rows_file(
        root,
        "3",
        [key_append(INDEX_NAME, "b"), params_record(INDEX_NAME, "run-a", "y")],
    )
    _ = commit_over(
        OsView(), root, index, rows_build(root, one, 1, 1, INDEX_NAME), SteppedClock()
    )
    older = index.read_bytes()
    for file, last in ((two, 1), (three, 2)):
        _ = commit_over(
            OsView(),
            root,
            index,
            rows_build(root, file, 1, last, INDEX_NAME, rules=ASKED_RULES),
            SteppedClock(),
        )
    four = write_rows_file(root, "4", [key_append(INDEX_NAME, "c")])
    _ = commit_over(
        OsView(), root, index, rows_build(root, four, 1, 1, INDEX_NAME), SteppedClock()
    )
    (root / two).unlink()
    return older, two


def test_a_regression_to_a_digest_several_records_share_replays_from_the_newest_of_them(
    tmp_path: Path, index: Path
) -> None:
    older, _ = _shared_digest(tmp_path, index)
    records = records_of(tmp_path, index)
    assert records[1]["digest"] == records[2]["digest"]
    replace_file(index, older)
    replace_file(tmp_path / SIDECAR, asked_bytes("x"))

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "d")

    assert _keys(index) == ["a", "b", "c", "d"]
    assert (tmp_path / SIDECAR).read_bytes() == asked_bytes("x", "y", last="y")


def test_replay_creates_no_folder_for_a_sidecar_whose_folder_is_gone(
    tmp_path: Path, index: Path
) -> None:
    older, _ = _shared_digest(tmp_path, index)
    replace_file(index, older)
    shutil.rmtree((tmp_path / SIDECAR).parent)

    _ = _repair_with(OsView(), tmp_path, index, SteppedClock(), "d")

    assert _keys(index) == ["a", "b", "c", "d"]
    assert not (tmp_path / SIDECAR).parent.exists()


# --- Retention ------------------------------------------------------------------


def test_retention_keeps_the_latest_two_records_and_those_younger_than_fourteen_days(
    tmp_path: Path, index: Path
) -> None:
    for key in "abcde":
        _seed(tmp_path, index, key)
    age_records(tmp_path, index, 0, 1, 2)

    _seed(tmp_path, index, "z")

    assert record_numbers(tmp_path, index) == [3, 4, 5, 6]


def test_retention_keeps_the_latest_two_records_however_old(
    tmp_path: Path, index: Path
) -> None:
    for key in "abcd":
        _seed(tmp_path, index, key)
    age_records(tmp_path, index, 0, 1, 2, 3, 4)

    _seed(tmp_path, index, "z")

    assert record_numbers(tmp_path, index) == [4, 5]


def test_retention_deletes_the_rows_files_every_record_of_which_an_expired_record_names_and_keeps_the_records_of_the_rest(
    tmp_path: Path, index: Path
) -> None:
    def rows(name: str, count: int, *, end: bool = True) -> str:
        mutations = [key_append(INDEX_NAME, f"{name}{n}") for n in range(count)]
        return write_rows_file(tmp_path, name, mutations, end=end)

    whole, split, partial = rows("w", 3), rows("s", 4), rows("p", 4)
    open_ended, held, unnamed = rows("o", 2, end=False), rows("h", 4), rows("u", 2)
    plan = [
        (whole, 1, 3),
        (split, 1, 2),
        (split, 3, 4),
        (partial, 1, 2),
        (open_ended, 1, 2),
        (held, 1, 2),
        (held, 3, 4),
    ]
    for file, first, last in plan:
        _ = commit_over(
            OsView(),
            tmp_path,
            index,
            rows_build(tmp_path, file, first, last, INDEX_NAME),
            SteppedClock(),
        )
    age_records(tmp_path, index, *range(0, 7))

    _seed(tmp_path, index, "z")

    assert record_numbers(tmp_path, index) == [4, 5, 6, 7, 8]
    assert not (tmp_path / whole).exists()
    assert not (tmp_path / split).exists()
    for kept in (partial, open_ended, held, unnamed):
        assert (tmp_path / kept).exists(), kept


OTHER_NAME = "features/other/index.csv"


def _two_index_file(root: Path, name: str, own: int, other: int) -> str:
    """A rows file of *own* appends to the first index, then *other* to the second."""
    mutations: list[IndexMutation] = [
        key_append(INDEX_NAME, f"{name}-a{n}") for n in range(own)
    ]
    mutations += [key_append(OTHER_NAME, f"{name}-b{n}") for n in range(other)]
    return write_rows_file(root, name, mutations)


def _commit_range(
    root: Path, index: Path, file: str, first: int, last: int, name: str
) -> None:
    _ = commit_over(
        OsView(),
        root,
        index,
        rows_build(root, file, first, last, index.relative_to(root).as_posix()),
        SteppedClock(),
    )


def _expire(root: Path, index: Path) -> None:
    """Age every record of *index* and commit twice, so each is past the latest two."""
    age_records(root, index, *record_numbers(root, index))
    _seed(root, index, "x")
    _seed(root, index, "y")


def test_retention_keeps_a_rows_file_that_another_index_has_not_committed(
    tmp_path: Path, index: Path
) -> None:
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()


def test_retention_keeps_a_rows_file_that_a_retained_record_of_another_index_names(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()
    assert 1 in record_numbers(tmp_path, index)


def _lists_the_records_of(view: RecordingView, root: Path, index: Path) -> bool:
    directory = generation_directory(root, index)
    return (
        view.count("list_directory", directory)
        + view.count("refresh_directory", directory)
        > 0
    )


def test_retention_reads_no_other_index_while_nothing_has_expired(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    view = RecordingView(OsView())

    _ = commit_over(view, tmp_path, index, Appending("z"), SteppedClock())

    assert not _lists_the_records_of(view, tmp_path, other)


def test_retention_holds_an_expired_record_of_a_file_it_cannot_delete_while_another_index_names_it(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 1, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    _seed(tmp_path, index, "x")

    _seed(tmp_path, index, "y")

    assert (tmp_path / file).exists()
    assert 1 in record_numbers(tmp_path, index)


def test_retention_reads_no_other_index_while_a_retained_record_of_this_index_names_the_file(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 1, "m")
    _commit_range(tmp_path, index, file, 2, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    age_records(tmp_path, index, 0, 1)
    view = RecordingView(OsView())

    _ = commit_over(view, tmp_path, index, Appending("y"), SteppedClock())

    assert not _lists_the_records_of(view, tmp_path, other)
    assert 1 in record_numbers(tmp_path, index)


def test_retention_reads_another_index_while_no_retained_record_of_this_index_names_the_file(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 2, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    _seed(tmp_path, index, "x")
    view = RecordingView(OsView())

    _ = commit_over(view, tmp_path, index, Appending("y"), SteppedClock())

    assert _lists_the_records_of(view, tmp_path, other)


def test_retention_deletes_a_rows_file_once_every_index_it_names_has_expired_its_records(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    _seed(tmp_path, other, "p")
    _seed(tmp_path, other, "q")
    age_records(tmp_path, other, *record_numbers(tmp_path, other))
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")

    _expire(tmp_path, index)

    assert not (tmp_path / file).exists()


def test_retention_keeps_the_records_that_name_a_file_while_another_index_does_not_read(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    _ = (generation_directory(tmp_path, other) / "0.json").write_bytes(b"{")
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()
    assert 1 in record_numbers(tmp_path, index)


def test_retention_by_a_host_that_does_not_see_the_rows_file_yet_deletes_it_once_seen(
    tmp_path: Path, index: Path
) -> None:
    share = SimulatedShare(tmp_path, seed=0, sleep=SteppedClock().sleep)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 3
    file = write_rows_file(
        tmp_path, "m", [key_append(INDEX_NAME, f"m{n}") for n in range(2)]
    )
    _commit_range(tmp_path, index, file, 1, 2, "m")
    _seed(tmp_path, index, "p")
    age_records(tmp_path, index, 0, 1)
    data = (tmp_path / file).read_bytes()
    (tmp_path / file).unlink()
    writer.write_bytes(tmp_path / file, data)

    _ = commit_over(reader, tmp_path, index, Appending("z"), SteppedClock())

    assert not (tmp_path / file).exists()
    assert record_numbers(tmp_path, index) == [2, 3]


def test_a_range_covered_by_two_passes_is_deleted_on_the_second(
    tmp_path: Path, index: Path
) -> None:
    file = write_rows_file(
        tmp_path, "m", [key_append(INDEX_NAME, f"m{n}") for n in range(4)]
    )
    _commit_range(tmp_path, index, file, 1, 2, "m")
    _commit_range(tmp_path, index, file, 3, 4, "m")
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")
    age_records(tmp_path, index, 0, 1)

    _seed(tmp_path, index, "r")

    assert (tmp_path / file).exists()
    assert 1 in record_numbers(tmp_path, index)

    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    _seed(tmp_path, index, "s")

    assert not (tmp_path / file).exists()
    assert record_numbers(tmp_path, index) == [5, 6]


# --- Verified reads -------------------------------------------------------------


def test_a_verified_read_returns_the_frame_when_the_file_matches_a_record_at_least_the_one_asked(
    tmp_path: Path, index: Path
) -> None:
    for key in "ab":
        _seed(tmp_path, index, key)
    build = Appending("c")
    _killed(tmp_path, index, build, index)
    clock = SteppedClock()

    frame = verified_index_read(
        OsView(), tmp_path, index, at_least=2, clock=clock, sleep=clock.sleep
    )

    assert frame["key"].tolist() == ["a", "b"]
    assert clock.sleeps == []


def test_a_verified_read_waits_for_a_record_above_the_file_and_then_raises(
    tmp_path: Path, index: Path
) -> None:
    for key in "ab":
        _seed(tmp_path, index, key)
    _killed(tmp_path, index, Appending("c"), index)
    before = _tree(tmp_path)

    for at_least in (3, 9):
        clock = SteppedClock()
        with pytest.raises(IndexGenerationStale, match="visibility limit"):
            _ = verified_index_read(
                OsView(),
                tmp_path,
                index,
                at_least=at_least,
                clock=clock,
                sleep=clock.sleep,
            )
        assert clock.now >= LIMIT

    assert _tree(tmp_path) == before


def test_a_verified_read_without_a_generation_needs_the_latest_record(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "a")
    clock = SteppedClock()

    frame = verified_index_read(
        OsView(), tmp_path, index, clock=clock, sleep=clock.sleep
    )

    assert frame["key"].tolist() == ["a"]
    assert clock.sleeps == []


def test_a_sidecar_is_checked_against_the_newest_record_that_names_it(
    tmp_path: Path, index: Path
) -> None:
    (tmp_path / SIDECAR).parent.mkdir(parents=True)
    for body in (b"first", b"second"):
        _ = commit_over(
            OsView(),
            tmp_path,
            index,
            Appending(body.decode(), sidecars={SIDECAR: body}),
            SteppedClock(),
        )
    replace_file(tmp_path / SIDECAR, b"first")
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale, match="params.json"):
        _ = verified_index_read(
            OsView(),
            tmp_path,
            index,
            sidecars=[tmp_path / SIDECAR],
            clock=clock,
            sleep=clock.sleep,
        )
    replace_file(tmp_path / SIDECAR, b"second")
    frame = verified_index_read(
        OsView(), tmp_path, index, sidecars=[tmp_path / SIDECAR], clock=SteppedClock()
    )

    assert frame["key"].tolist() == ["first", "second"]


def test_a_sidecar_that_no_retained_record_names_is_read_unchecked(
    tmp_path: Path, index: Path
) -> None:
    _seed(tmp_path, index, "a")
    other = tmp_path / "features" / "speed" / "run-z" / "params.json"
    replace_file(other, b"anything")
    clock = SteppedClock()

    frame = verified_index_read(
        OsView(), tmp_path, index, sidecars=[other], clock=clock, sleep=clock.sleep
    )

    assert frame["key"].tolist() == ["a"]
    assert clock.sleeps == []


def test_a_verified_read_of_an_untracked_index_returns_it_as_it_is(
    tmp_path: Path, index: Path
) -> None:
    replace_file(index, index_text("a"))

    frame = verified_index_read(
        OsView(), tmp_path, index, clock=SteppedClock(), sleep=SteppedClock().sleep
    )

    assert frame["key"].tolist() == ["a"]


def test_the_rules_of_a_sidecar_name_and_merge_it() -> None:
    rule = ASKED_RULES[FeatureParams]
    mutation = params_record(INDEX_NAME, "run-a", "x")

    assert isinstance(rule, SidecarRule)
    assert rule.path_of(mutation) == SIDECAR
    assert rule.merge(None, [mutation]) == asked_bytes("x")
    assert rule.merge(asked_bytes("x"), [mutation]) == asked_bytes("x")


def test_a_generation_build_may_name_no_rows_and_no_sidecar(
    tmp_path: Path, index: Path
) -> None:
    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        return GenerationBuild(base, None)

    _seed(tmp_path, index, "a")
    _ = commit_over(OsView(), tmp_path, index, build, SteppedClock())

    records = records_of(tmp_path, index)
    assert records[2]["base"] == records[2]["digest"]


# --- direct rows files ----------------------------------------------------------------


def _dead_process() -> int:
    """The pid of a process that has ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    _ = child.wait()
    return child.pid


def _direct_file(
    root: Path,
    name: str,
    count: int,
    *,
    pid: int,
    host: str | None = None,
    end: bool = False,
) -> str:
    """Write ``.mosaic/rows/direct/<name>.jsonl`` of *count* records, as process *pid* of *host*."""
    path = direct_rows_file_path(root, name)
    writer = RowsWriter(
        path,
        batch="direct",
        execution_id="",
        process=name,
        host=socket.gethostname() if host is None else host,
        boot_id=current_boot_id(),
        pid=pid,
        mosaic_version="0",
        acknowledge=lambda count: None,
    )
    for number in range(count):
        _ = writer.append([key_append(INDEX_NAME, f"{name}{number}")])
    if end:
        writer.end()
    writer.close()
    return path.relative_to(root).as_posix()


def test_retention_deletes_a_direct_rows_file_without_a_trailer_once_its_process_is_dead(
    tmp_path: Path, index: Path
) -> None:
    file = _direct_file(tmp_path, "d", 4, pid=_dead_process())
    _commit_range(tmp_path, index, file, 1, 2, "d")

    _expire(tmp_path, index)

    assert not (tmp_path / file).exists()


def test_retention_keeps_a_direct_rows_file_while_its_process_lives(
    tmp_path: Path, index: Path
) -> None:
    file = _direct_file(tmp_path, "d", 4, pid=os.getpid())
    _commit_range(tmp_path, index, file, 1, 2, "d")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()


def test_retention_keeps_a_direct_rows_file_of_another_host_without_a_trailer(
    tmp_path: Path, index: Path
) -> None:
    file = _direct_file(tmp_path, "d", 2, pid=_dead_process(), host=OTHER_HOST)
    _commit_range(tmp_path, index, file, 1, 2, "d")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()


def test_retention_deletes_a_direct_rows_file_with_a_trailer_whatever_its_pid_says(
    tmp_path: Path, index: Path
) -> None:
    file = _direct_file(tmp_path, "d", 2, pid=os.getpid(), end=True)
    _commit_range(tmp_path, index, file, 1, 2, "d")

    _expire(tmp_path, index)

    assert not (tmp_path / file).exists()


def test_retention_keeps_a_direct_rows_file_that_a_retained_record_names(
    tmp_path: Path, index: Path
) -> None:
    file = _direct_file(tmp_path, "d", 4, pid=_dead_process())
    _commit_range(tmp_path, index, file, 1, 2, "d")
    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    _commit_range(tmp_path, index, file, 3, 4, "d")
    _seed(tmp_path, index, "x")

    _seed(tmp_path, index, "y")

    assert (tmp_path / file).exists()


def test_retention_keeps_a_rows_file_of_a_batch_without_a_trailer_though_its_process_is_dead(
    tmp_path: Path, index: Path
) -> None:
    file = write_rows_file(tmp_path, "o", [key_append(INDEX_NAME, "o0")], end=False)
    _commit_range(tmp_path, index, file, 1, 1, "o")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()


# --- records of a file that retention keeps -------------------------------------------


def _killed_batch_file(root: Path, index: Path) -> str:
    """A rows file of a killed process, no trailer, that one record applied."""
    file = write_rows_file(
        root,
        "k",
        [key_append(INDEX_NAME, "k0"), key_append(INDEX_NAME, "k1")],
        end=False,
    )
    _commit_range(root, index, file, 1, 2, "k")
    return file


def test_retention_keeps_the_record_that_names_a_batch_file_it_keeps(
    tmp_path: Path, index: Path
) -> None:
    file = _killed_batch_file(tmp_path, index)
    _seed(tmp_path, index, "p")
    _seed(tmp_path, index, "q")

    _expire(tmp_path, index)

    assert (tmp_path / file).exists()
    assert 1 in record_numbers(tmp_path, index)
    assert named_rows_files(OsView(), tmp_path, index) == {file}


def test_retention_deletes_the_records_between_a_kept_record_and_the_newest_expired_one(
    tmp_path: Path, index: Path
) -> None:
    _ = _killed_batch_file(tmp_path, index)
    for key in "pqr":
        _seed(tmp_path, index, key)

    _expire(tmp_path, index)

    assert record_numbers(tmp_path, index) == [1, 4, 5, 6]


def test_retention_deletes_every_expired_record_when_none_is_kept(
    tmp_path: Path, index: Path
) -> None:
    for key in "pqr":
        _seed(tmp_path, index, key)

    _expire(tmp_path, index)

    assert record_numbers(tmp_path, index) == [4, 5]


def _a_live_process() -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])


def test_a_direct_file_kept_for_a_live_process_keeps_its_record_and_goes_with_it_later(
    tmp_path: Path, index: Path
) -> None:
    process = _a_live_process()
    try:
        file = _direct_file(tmp_path, "d", 4, pid=process.pid)
        _commit_range(tmp_path, index, file, 1, 2, "d")
        for key in "pq":
            _seed(tmp_path, index, key)

        _expire(tmp_path, index)

        assert (tmp_path / file).exists()
        assert 1 in record_numbers(tmp_path, index)
    finally:
        process.kill()
        _ = process.wait()

    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    _seed(tmp_path, index, "z")

    assert not (tmp_path / file).exists()
    assert record_numbers(tmp_path, index) == [5, 6]


# --- holes in the record numbers ------------------------------------------------------


def _hole_below(tmp_path: Path, index: Path, *, aged: tuple[int, ...]) -> str:
    """Five records, the first naming a file, record 2 deleted, those of *aged* old."""
    file = write_rows_file(
        tmp_path, "m", [key_append(INDEX_NAME, f"m{n}") for n in range(2)]
    )
    _commit_range(tmp_path, index, file, 1, 2, "m")
    for key in "abcd":
        _seed(tmp_path, index, key)
    age_records(tmp_path, index, *aged)
    (generation_directory(tmp_path, index) / "2.json").unlink()
    return file


def test_a_record_that_retention_deleted_below_an_expired_record_is_not_a_gap(
    tmp_path: Path, index: Path
) -> None:
    file = _hole_below(tmp_path, index, aged=(1, 3))

    assert named_rows_files(OsView(), tmp_path, index) == {file}


def test_an_absent_record_below_a_fresh_record_is_a_gap(
    tmp_path: Path, index: Path
) -> None:
    _ = _hole_below(tmp_path, index, aged=(1,))

    assert named_rows_files(OsView(), tmp_path, index) is None


def test_a_retention_that_keeps_one_record_leaves_the_history_complete(
    tmp_path: Path, index: Path
) -> None:
    file = _killed_batch_file(tmp_path, index)
    for key in "pq":
        _seed(tmp_path, index, key)

    _expire(tmp_path, index)

    assert named_rows_files(OsView(), tmp_path, index) == {file}
    assert record_numbers(tmp_path, index) == [1, 3, 4, 5]


def test_a_dataset_does_not_wait_on_the_file_of_a_killed_attempt_after_its_records_expired(
    tmp_path: Path, index: Path
) -> None:
    _ = _killed_batch_file(tmp_path, index)
    for key in "pq":
        _seed(tmp_path, index, key)

    _expire(tmp_path, index)

    assert refuse_uncommitted_rows(tmp_path) is None


def test_a_dataset_does_not_wait_on_a_file_that_another_index_still_names_after_expiry(
    tmp_path: Path, index: Path
) -> None:
    other = tmp_path / OTHER_NAME
    file = _two_index_file(tmp_path, "m", 2, 2)
    _commit_range(tmp_path, index, file, 1, 4, "m")
    _commit_range(tmp_path, other, file, 1, 4, "m")
    for key in "pq":
        _seed(tmp_path, index, key)

    _expire(tmp_path, index)

    assert refuse_uncommitted_rows(tmp_path) is None


def test_a_gap_below_an_expired_record_is_not_probed_number_by_number(
    tmp_path: Path, index: Path
) -> None:
    file = _killed_batch_file(tmp_path, index)
    for key in "pqrstu":
        _seed(tmp_path, index, key)
    _expire(tmp_path, index)
    present = set(record_numbers(tmp_path, index))
    assert len(present) < max(present) - 1
    view = RecordingView(OsView())

    assert named_rows_files(view, tmp_path, index) == {file}

    directory = generation_directory(tmp_path, index)
    assert [path for path in view.misses if path.is_relative_to(directory)] == []


def test_a_gap_below_a_young_record_is_probed_and_reads_incomplete(
    tmp_path: Path, index: Path
) -> None:
    _ = _hole_below(tmp_path, index, aged=(1,))
    view = RecordingView(OsView())

    assert named_rows_files(view, tmp_path, index) is None

    directory = generation_directory(tmp_path, index)
    assert view.misses == [directory / "2.json"]


def test_retention_does_not_parse_a_batch_file_without_a_trailer_that_it_keeps(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _killed_batch_file(tmp_path, index)
    for key in "pq":
        _seed(tmp_path, index, key)
    _expire(tmp_path, index)
    parsed: list[int] = []
    real = generations.parse_rows_file

    def counted(data: bytes) -> RowsRead:
        parsed.append(len(data))
        return real(data)

    monkeypatch.setattr(generations, "parse_rows_file", counted)

    _seed(tmp_path, index, "z")

    assert (tmp_path / file).exists()
    assert parsed == []


def test_retention_does_not_parse_a_direct_file_whose_process_lives(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _direct_file(tmp_path, "d", 4, pid=os.getpid())
    _commit_range(tmp_path, index, file, 1, 2, "d")
    for key in "pq":
        _seed(tmp_path, index, key)
    _expire(tmp_path, index)
    parsed: list[int] = []
    real = generations.parse_rows_file

    def counted(data: bytes) -> RowsRead:
        parsed.append(len(data))
        return real(data)

    monkeypatch.setattr(generations, "parse_rows_file", counted)

    _seed(tmp_path, index, "z")

    assert (tmp_path / file).exists()
    assert parsed == []
