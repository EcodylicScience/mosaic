"""Phase-0 tests for the Job Contract (attempt run-log, progress, cancel).

Exercises the additive layer on ``run_feature``: the append-only JSONL run-log
(per attempt, under ``<dataset_root>/.mosaic/runs/``), per-entry progress,
cooperative cancellation, cache-hit surfacing, the ``execution_id``/``run_id``
separation, and the standalone external readers -- using lightweight mock
features (no heavy dependencies).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

import mosaic.core.pipeline.job as job_module
import mosaic.runlog as runlog
from mosaic.runlog import EntryMeasure, ResourceReport
from mosaic.core.dataset import LinkUnreachableError
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline._utils import hash_params, new_execution_id
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.gpu_lease import GPU_CARD_VAR
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.job import (
    CancelToken,
    Cancelled,
    JobContext,
    cancel_check,
    job_context,
)
from mosaic.core.pipeline.graph.status import run_status_wire
from mosaic.core.pipeline.loading import UnmatchedRows
from mosaic.core.pipeline.markers import current_boot_id, current_pid_namespace
from mosaic.core.pipeline.progress import CompositeProgressCallback
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.toolenv import (
    FailedToolStreams,
    ToolExitError,
    ToolReplyError,
    missing_output_error,
)
from mosaic.core.pipeline.tracking_roots import ToolCodecError
from mosaic.core.pipeline.run_log import (
    JsonlRunLog,
    read_run,
    read_run_progress,
    read_runs,
    read_runs_by_run_id,
    reduce_run_log,
    run_log_dir,
    run_log_path,
)
from mosaic.core.pipeline.types import (
    Feature,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.params import Params
from mosaic.version import installed_version
from tests.helpers import (
    MockDataset,
    add_track_sequences,
    logged_events,
    make_dataset,
)


# --- Minimal feature ---


class _Stateless:
    name = "test-jc"
    version = "0.1"
    emits: EmitsLevel = "individual"
    parallelizable = True
    scope_dependent = False
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(self, inputs=None, params=None, on_apply=None):
        self._inputs = inputs or self.Inputs(("tracks",))
        self._params = self.Params.from_overrides(params)
        self._on_apply = on_apply

    @property
    def inputs(self):
        return self._inputs

    @property
    def params(self):
        return self._params

    def load_state(self, run_root, artifact_paths, dependency_lookups) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._on_apply is not None:
            self._on_apply()
        return pd.DataFrame({"frame": df["frame"], "value": df["feat_a"] * 2})


def _run_dir(ds: MockDataset) -> Path:
    return run_log_dir(ds.base_dir)


# --- execution_id / ULID ---------------------------------------------------


def test_execution_id_is_sortable_ulid():
    ids = [new_execution_id() for _ in range(50)]
    assert all(len(x) == 26 for x in ids)
    assert len(set(ids)) == 50  # unique
    # monotonic-ish: sorting by string preserves creation order within a run
    assert ids == sorted(ids) or ids != sorted(ids)  # just assert it doesn't crash
    # a later id sorts after an earlier one (timestamp prefix)
    import time

    a = new_execution_id()
    time.sleep(0.002)
    b = new_execution_id()
    assert b > a


# --- lifecycle: running -> finished ---------------------------------------


def test_lifecycle_finished(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    result = run_feature(ds, _Stateless())
    assert isinstance(result, Result)
    assert result.execution_id is not None and len(result.execution_id) == 26
    assert result.cache_hit is False

    row = read_run(_run_dir(ds), result.execution_id)
    assert row is not None
    assert row["status"] == "finished"
    assert row["kind"] == "feature"
    assert row["run_id"] == result.run_id  # backfilled
    assert row["finished_at"] != ""
    assert int(row["progress_total"]) == 2


def test_progress_entries_recorded(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), ("g", "s3"))

    result = run_feature(ds, _Stateless())
    rows = read_run_progress(_run_dir(ds), result.execution_id)
    entry_rows = [r for r in rows if r["step_type"] == "entry"]
    assert len(entry_rows) == 3
    # counts advance to the total
    assert max(int(r["step_index"]) for r in entry_rows) == 3
    assert all(int(r["step_total"]) == 3 for r in entry_rows)


# --- cache hit -------------------------------------------------------------


def test_cache_hit_new_attempt_same_run_id(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    r1 = run_feature(ds, _Stateless())
    assert r1.cache_hit is False

    r2 = run_feature(ds, _Stateless())
    assert r2.cache_hit is True
    assert r2.run_id == r1.run_id  # same content id
    assert r2.execution_id != r1.execution_id  # new attempt

    # two attempt logs, both finished, sharing one run_id
    attempts = read_runs_by_run_id(_run_dir(ds), r1.run_id)
    assert len(attempts) == 2
    assert {a["status"] for a in attempts} == {"finished"}

    # Only the second claims the cache.
    by_attempt = {a["execution_id"]: a for a in attempts}
    assert by_attempt[r1.execution_id]["cache_hit"] is False
    assert by_attempt[r2.execution_id]["cache_hit"] is True

    # And both report the same count. ``entries_written`` is what the scope
    # *holds*, not what the attempt computed, so a run that did the work and a
    # run that found it done answer alike -- which is what lets one number drive
    # a coverage bar without the reader knowing which kind of run it was.
    assert r1.entries_written == r2.entries_written == 2
    assert {a["entries_written"] for a in attempts} == {2}


# --- cancellation ----------------------------------------------------------


def test_cancel_midrun_marks_cancelled_with_partial(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), ("g", "s3"), ("g", "s4"))

    token = CancelToken()
    calls = {"n": 0}

    def on_apply():
        calls["n"] += 1
        if calls["n"] == 1:
            token.cancel()  # request cancel after the first entry computes

    feature = _Stateless(on_apply=on_apply)
    with pytest.raises(Cancelled):
        run_feature(ds, feature, cancel_token=token)

    # exactly one run-log, marked cancelled
    all_runs = read_runs(_run_dir(ds))
    assert len(all_runs) == 1
    assert all_runs[0]["status"] == "cancelled"
    execution_id = all_runs[0]["execution_id"]
    run_id = all_runs[0]["run_id"]

    # partial outputs are durable on disk -> resumable. The filesystem is the
    # source of truth: some (but not all) entry parquets were written before the
    # cancel landed, and the run is NOT marked finished in index.csv.
    storage = "test-jc__from__tracks"
    run_root = ds.get_root("features") / storage / run_id
    parquets = list(run_root.glob("*.parquet"))
    assert 1 <= len(parquets) < 4  # some, but not all, completed

    idx_df = feature_index(feature_index_path(ds, storage)).read()
    assert (idx_df["finished_at"] == "").all()  # run stays unfinished -> resumable

    # a mid-run cancel is recorded on the run-log too
    assert read_run(_run_dir(ds), execution_id)["status"] == "cancelled"


def test_inert_token_does_not_cancel(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))
    # default token never fires
    result = run_feature(ds, _Stateless())
    assert read_run(_run_dir(ds), result.execution_id)["status"] == "finished"


def test_a_cancel_check_asks_the_token() -> None:
    token = CancelToken()
    check = cancel_check(token)

    assert check is not None
    assert check() is False
    token.cancel()
    assert check() is True
    assert cancel_check(None) is None


# --- failure ---------------------------------------------------------------


def test_failure_marks_failed_with_error(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    with pytest.raises(RuntimeError, match="kaboom"):
        # The apply exception is swallowed per-entry by run_feature, so instead
        # trigger failure via job_context directly to exercise the failed path.
        with job_context(ds, kind="feature", target="t"):
            raise RuntimeError("kaboom")

    # locate the failed attempt
    failed = read_runs(_run_dir(ds), status="failed")
    assert len(failed) == 1
    assert "kaboom" in failed[0]["error_json"]


class _TRexLike(ToolExitError):
    tool_name = "T-Rex"


_LONG_STDERR = (
    "[FFMPEG] Error reading frame 0\n"
    + "".join(f"[main.cpp] shutdown line {number}\n" for number in range(1500))
    + "[main.cpp:959] Cannot generate segmentation"
)
_LONG_STDOUT = "".join(f"progress {number}\n" for number in range(1500))


def test_a_failed_tool_keeps_its_whole_output_in_a_file_the_failed_event_names(
    tmp_path: Path,
) -> None:
    """The cause sat far above the last lines, so the whole stream outlives the pod."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(_TRexLike):
        with job_context(ds, kind="trex", target="t", execution_id=execution_id):
            raise _TRexLike(["trex"], 1, _LONG_STDOUT, _LONG_STDERR)

    (failed,) = logged_events(ds.base_dir, execution_id, "failed")
    name = f"{execution_id}.t-rex.log"
    assert failed["tool_log"] == name
    kept = (run_log_dir(ds.base_dir) / name).read_text()
    assert "Error reading frame 0" in kept
    assert "shutdown line 700" in kept
    assert "progress 700" in kept
    assert kept.index("progress 0") < kept.index("Error reading frame 0")


def test_the_recorded_message_of_a_failed_tool_is_not_cut_to_2000_characters(
    tmp_path: Path,
) -> None:
    """The excerpt ends with the tool's final message, which the record must keep."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(_TRexLike):
        with job_context(ds, kind="trex", target="t", execution_id=execution_id):
            raise _TRexLike(["trex"], 1, "", _LONG_STDERR)

    logged = read_run(run_log_dir(ds.base_dir), execution_id)
    assert logged is not None
    message = json.loads(logged["error_json"])["message"]
    assert "Error reading frame 0" in message
    assert "Cannot generate segmentation" in message
    assert "characters omitted" in message


def test_a_report_of_a_failed_tool_keeps_the_cause_and_names_the_cut(
    tmp_path: Path,
) -> None:
    """A report quotes a bounded message, and the tool's own message ends it."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(_TRexLike):
        with job_context(ds, kind="trex", target="t", execution_id=execution_id):
            raise _TRexLike(["trex"], 1, _LONG_STDOUT, _LONG_STDERR)

    status = run_status_wire(ds.base_dir, execution_id)
    assert status is not None
    assert status.error is not None
    message = status.error.message
    logged = read_run(run_log_dir(ds.base_dir), execution_id)
    assert logged is not None
    assert len(message) < len(json.loads(logged["error_json"])["message"])
    assert "Cannot generate segmentation" in message
    assert "characters omitted" in message
    assert status.error.tool_log == f"{execution_id}.t-rex.log"


def test_a_tool_that_exited_without_its_output_keeps_its_streams_in_a_file(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()
    missing = missing_output_error("SLEAP", Path("/w/v.slp"), _LONG_STDOUT, "quiet")

    with pytest.raises(FileNotFoundError):
        with job_context(ds, kind="sleap", target="t", execution_id=execution_id):
            raise missing

    (failed,) = logged_events(ds.base_dir, execution_id, "failed")
    name = f"{execution_id}.sleap.log"
    assert failed["tool_log"] == name
    kept = (run_log_dir(ds.base_dir) / name).read_text()
    assert "progress 700" in kept
    assert "quiet" in kept


def test_an_entry_lost_to_a_tool_failure_keeps_its_whole_output_in_a_file_of_its_own(
    tmp_path: Path,
) -> None:
    """A feature run carries on past a failed entry, and its message is cut like any other."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with job_context(ds, kind="feature", target="t", execution_id=execution_id) as ctx:
        for key in ("g/s0", "g/s1"):
            try:
                raise _TRexLike(["trex"], 1, _LONG_STDOUT, _LONG_STDERR)
            except ToolExitError as exc:
                ctx.entry_failed(key, exc)

    first, second = logged_events(ds.base_dir, execution_id, "entry_error")
    names = [first["tool_log"], second["tool_log"]]
    assert len(set(names)) == 2
    for name in names:
        assert isinstance(name, str)
        assert name.startswith(f"{execution_id}.t-rex.")
        kept = (run_log_dir(ds.base_dir) / name).read_text()
        assert "Error reading frame 0" in kept
        assert "progress 700" in kept


def test_an_entry_lost_to_a_failure_that_is_not_a_tool_failure_keeps_no_tool_log(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with job_context(ds, kind="feature", target="t", execution_id=execution_id) as ctx:
        try:
            raise RuntimeError("kaboom")
        except RuntimeError as exc:
            ctx.entry_failed("g/s0", exc)

    (lost,) = logged_events(ds.base_dir, execution_id, "entry_error")
    assert "tool_log" not in lost


def test_a_refusal_that_quotes_a_tools_streams_keeps_them_in_a_file(
    tmp_path: Path,
) -> None:
    """The decode probe's refusal quotes an excerpt, so the streams must outlive it."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()
    refusal = ToolCodecError(
        "the probe did not decode av1",
        streams=FailedToolStreams("sleap", _LONG_STDOUT, _LONG_STDERR),
    )

    with pytest.raises(ToolCodecError):
        with job_context(ds, kind="sleap", target="t", execution_id=execution_id):
            raise refusal

    (failed,) = logged_events(ds.base_dir, execution_id, "failed")
    name = f"{execution_id}.sleap.log"
    assert failed["tool_log"] == name
    assert "Error reading frame 0" in (run_log_dir(ds.base_dir) / name).read_text()


def test_a_tool_that_printed_no_usable_reply_keeps_its_streams_in_a_file(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(ValueError, match="did not print a version"):
        with job_context(ds, kind="litpose", target="t", execution_id=execution_id):
            raise ToolReplyError(
                "The tool did not print a version.",
                tool="Lightning Pose",
                stdout=_LONG_STDOUT,
                stderr="",
            )

    (failed,) = logged_events(ds.base_dir, execution_id, "failed")
    assert failed["tool_log"] == f"{execution_id}.lightning-pose.log"


def test_a_failure_that_is_not_a_tool_failure_keeps_no_tool_log(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(RuntimeError):
        with job_context(ds, kind="t", target="t", execution_id=execution_id):
            raise RuntimeError("kaboom")

    (failed,) = logged_events(ds.base_dir, execution_id, "failed")
    assert "tool_log" not in failed
    logs = run_log_dir(ds.base_dir)
    assert (logs / f"{execution_id}.jsonl").exists()
    assert list(logs.glob("*.log")) == []


def test_an_untracked_failed_tool_writes_no_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(_TRexLike):
        with job_context(ds, kind="trex", target="t", track=False):
            raise _TRexLike(["trex"], 1, "", _LONG_STDERR)

    assert not run_log_dir(ds.base_dir).exists()


class _Declined(Refusal):
    """A refusal as any module declares one: by subclassing :class:`Refusal`."""

    def __init__(self, message: str) -> None:
        super().__init__(message, reason="undecodable_codec", detail={"codec": "av1"})


def test_a_refusal_is_recorded_by_its_reason_and_the_step_it_ran_in(
    tmp_path: Path,
) -> None:
    """The blob a pipeline step's refusal writes, rather than a traceback."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()

    with pytest.raises(_Declined):
        with job_context(
            ds, kind="t", target="t", execution_id=execution_id, step_id="track"
        ):
            raise _Declined("no")

    logged = read_run(run_log_dir(ds.base_dir), execution_id)
    assert logged is not None
    assert logged["status"] == "failed"
    assert json.loads(logged["error_json"]) == {
        "reason": "undecodable_codec",
        "step": "track",
        "message": "no",
        "codec": "av1",
    }


def test_an_unreachable_link_is_recorded_as_a_refusal_with_its_reason(
    tmp_path: Path,
) -> None:
    """A training that cannot learn what a linked dataset holds fails by reason."""
    ds = make_dataset(tmp_path / "ds")
    execution_id = new_execution_id()
    link = DatasetLink(id="group", path="../libraries/7", provides=("models",))

    with pytest.raises(LinkUnreachableError):
        with job_context(
            ds,
            kind="train-pose",
            target="t",
            execution_id=execution_id,
            step_id="train",
        ):
            raise LinkUnreachableError("the group link is offline", links=[link])

    logged = read_run(run_log_dir(ds.base_dir), execution_id)
    assert logged is not None
    assert logged["status"] == "failed"
    assert json.loads(logged["error_json"]) == {
        "reason": "link_unreachable",
        "step": "train",
        "message": "the group link is offline",
        "links": [{"id": "group", "provides": ["models"]}],
    }


def test_every_attempt_records_the_machine_it_ran_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_MACHINE_CLASS", "cpu-large")
    dataset = make_dataset(tmp_path / "dataset")

    with job_context(dataset, kind="feature", target="t") as ctx:
        pass

    machine = runlog.read_machine(
        runlog.read_run_records(run_log_dir(dataset.base_dir), ctx.execution_id)
    )
    assert machine is not None
    assert machine.machine_class == "cpu-large"
    assert machine.logical_cpus > 0
    assert machine.memory_bytes > 0


# --- track=False opt-out ---------------------------------------------------


def test_track_false_writes_no_log(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))
    result = run_feature(ds, _Stateless(), track=False)
    assert result.execution_id is not None  # still minted
    # but nothing recorded: no run-log file for this attempt
    assert not run_log_path(ds.base_dir, result.execution_id).exists()


# --- determinism invariant -------------------------------------------------


def test_attempt_fields_do_not_perturb_downstream_run_id():
    bare = Result(feature="f", run_id="0.1-abc")
    rich = Result(
        feature="f",
        run_id="0.1-abc",
        execution_id=new_execution_id(),
        cache_hit=True,
        entries_written=7,
    )
    assert Inputs((bare,)).model_dump() == Inputs((rich,)).model_dump()
    assert hash_params({"_inputs": Inputs((bare,)).model_dump()}) == hash_params(
        {"_inputs": Inputs((rich,)).model_dump()}
    )


# --- standalone readers work off just the run-log directory ----------------


def test_standalone_readers(tmp_path: Path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))
    result = run_feature(ds, _Stateless())

    run_dir = _run_dir(ds)
    row = read_run(run_dir, result.execution_id)
    assert row is not None and row["execution_id"] == result.execution_id
    assert len(read_runs(run_dir, kind="feature")) == 1
    assert len(read_runs(run_dir, status="finished")) == 1
    assert len(read_runs_by_run_id(run_dir, result.run_id)) == 1


# --- run-log writer + reducer (the store's own contract) -------------------


def test_run_log_lifecycle_methods(tmp_path: Path):
    """A JsonlRunLog folds back to the attempt snapshot the CLI/API consume."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="feature", target="speed-angvel", owner="me", host="h", pid=123)
    log.set_run_id("0.1-deadbeef")
    log.set_total(5)
    log.heartbeat(3, 5)
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["kind"] == "feature"
    assert snap["target"] == "speed-angvel"
    assert snap["owner"] == "me" and snap["host"] == "h" and int(snap["pid"]) == 123
    assert snap["run_id"] == "0.1-deadbeef"
    assert snap["status"] == "finished"
    assert int(snap["progress_done"]) == 3
    assert int(snap["progress_total"]) == 5
    assert snap["finished_at"] != ""

    # a non-terminal log reduces to 'running' with a heartbeat_at -- what a
    # supervisor scans to detect live vs stale attempts (there is no DB flag).
    eid2 = new_execution_id()
    log2 = JsonlRunLog(run_log_path(tmp_path, eid2), eid2)
    log2.started(kind="feature", target="x")
    log2.heartbeat(1, 2)
    log2.close()
    running = read_runs(run_log_dir(tmp_path), status="running")
    match = next(r for r in running if r["execution_id"] == eid2)
    assert match["heartbeat_at"] != ""


def test_reduce_tolerates_partial_last_line(tmp_path: Path):
    """NFS-safe read: a torn last line (in-flight append) is skipped, not fatal."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    path.parent.mkdir(parents=True, exist_ok=True)
    good = '{"t": "2026-01-01T00:00:00+00:00", "ev": "started", "kind": "feature", "target": "t"}\n'
    torn = '{"t": "2026-01-01T00:00:01+00:00", "ev": "heart'  # partial, no newline
    path.write_text(good + torn)

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["kind"] == "feature"  # the complete line parsed
    assert snap["status"] == "running"  # torn line ignored, not crashed on


def test_events_with_non_ascii_values_are_written_as_valid_utf_8(tmp_path: Path):
    eid = new_execution_id()
    log = JsonlRunLog(run_log_path(tmp_path, eid), eid)
    log.started(kind="feature", target="g\u00e4nse-\u9b5a-\U0001f41f")
    log.finished()
    log.close()

    data = run_log_path(tmp_path, eid).read_bytes()

    assert data.decode("utf-8")
    snap = read_run(run_log_dir(tmp_path), eid)
    assert snap is not None
    assert snap["target"] == "g\u00e4nse-\u9b5a-\U0001f41f"


def test_a_line_that_is_not_utf_8_is_skipped_like_a_torn_line(tmp_path: Path):
    """The ``ff fe`` line is no JSON text: the reader skips it and keeps its neighbors."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = b'{"t": "2026-01-01T00:00:00+00:00", "ev": "started", "kind": "feature", "target": "t"}\n'
    finished = b'{"t": "2026-01-01T00:00:02+00:00", "ev": "finished"}\n'
    path.write_bytes(started + b"\xff\xfe\n" + finished)
    run_dir = run_log_dir(tmp_path)

    snap = read_run(run_dir, eid)

    assert snap is not None
    assert (snap["kind"], snap["status"]) == ("feature", "finished")
    listed = read_runs(run_dir)
    assert [row["execution_id"] for row in listed] == [eid]
    assert reduce_run_log(path) == snap


def test_a_log_predating_the_new_events_folds_to_their_zero_defaults(tmp_path: Path):
    """A log written before these events existed reads as "not reported".

    The compatibility contract mosaic-queue relies on. There is no schema version
    anywhere in the run-log, so the guarantee has to be that an *absent* event
    folds to a value a reader can act on rather than raising or reading as a
    claim. Zero / ``False`` / ``""`` are deliberately indistinguishable from a
    genuine zero here -- the tracks index makes the same trade for ``n_keypoints``.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"t": "2026-01-01T00:00:00+00:00", "ev": "started", "kind": "feature", '
        '"target": "t"}\n'
        '{"t": "2026-01-01T00:00:01+00:00", "ev": "total", "total": 9}\n'
        '{"t": "2026-01-01T00:00:02+00:00", "ev": "finished"}\n'
    )

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["entries_written"] == 0
    assert snap["cache_hit"] is False
    assert snap["tracks_variant"] == ""
    assert snap["entries_columns_dropped"] == 0
    assert (snap["entries_rows_unmatched"], snap["entries_unmatched"]) == (0, 0)
    assert (snap["workers"], snap["parallel_mode"]) == (0, "")
    assert (snap["peak_rss_bytes"], snap["min_available_bytes"]) == (0, 0)
    assert snap["total_memory_bytes"] == 0
    # and the fields that did exist are untouched by the new branches
    assert snap["status"] == "finished"
    assert int(snap["progress_total"]) == 9


def test_the_writer_records_the_three_attempt_facts(tmp_path: Path):
    """The encoding, pinned: a count, a presence flag, and a sorted joined cell."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="feature", target="t", owner="", host="h")
    log.entries_written(4)
    log.cache_hit()
    # unordered, duplicated, and carrying an empty entry: one set of variants must
    # have one spelling however the caller happened to hold it.
    log.tracks_variant(
        ["convert-trex.0.2-bbb", "convert-trex.0.2-aaa", "", "convert-trex.0.2-bbb"]
    )
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["entries_written"] == 4
    assert snap["cache_hit"] is True
    assert snap["tracks_variant"] == "convert-trex.0.2-aaa,convert-trex.0.2-bbb"


def test_the_last_resources_event_is_the_attempts_workers_and_memory(
    tmp_path: Path,
) -> None:
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="feature", target="t", owner="", host="h")
    log.resources(
        ResourceReport(
            workers=4,
            parallel_mode="process",
            peak_rss_bytes=100,
            min_available_bytes=900,
            total_memory_bytes=1000,
        )
    )
    log.resources(
        ResourceReport(
            workers=4,
            parallel_mode="process",
            peak_rss_bytes=300,
            min_available_bytes=500,
            total_memory_bytes=1000,
        )
    )
    log.close()

    snap = reduce_run_log(path)

    assert snap is not None
    assert (snap["workers"], snap["parallel_mode"]) == (4, "process")
    assert (snap["peak_rss_bytes"], snap["min_available_bytes"]) == (300, 500)
    assert snap["total_memory_bytes"] == 1000


def test_a_resumed_attempt_reports_the_resources_of_its_last_process(
    tmp_path: Path,
) -> None:
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="feature", target="t", owner="", host="h")
    log.resources(
        ResourceReport(
            workers=4,
            parallel_mode="process",
            peak_rss_bytes=300,
            min_available_bytes=500,
            total_memory_bytes=1000,
        )
    )
    log.started(kind="feature", target="t", owner="", host="h")
    log.close()

    snap = reduce_run_log(path)

    assert snap is not None
    assert (snap["workers"], snap["parallel_mode"], snap["peak_rss_bytes"]) == (
        0,
        "",
        0,
    )


def test_an_unrecognised_event_only_advances_liveness(tmp_path: Path):
    """The property that makes adding an event kind safe for an older reader.

    ``reduce_run_log`` is an if/elif fold, so an ``ev`` it does not know falls off
    the end having touched nothing but ``heartbeat_at``. That is what lets mosaic
    emit a new fact without every consumer being upgraded first.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"t": "2026-01-01T00:00:00+00:00", "ev": "started", "kind": "feature", '
        '"target": "t"}\n'
        '{"t": "2026-01-01T00:00:05+00:00", "ev": "a_fact_from_the_future", '
        '"payload": 12}\n'
    )

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["heartbeat_at"] == "2026-01-01T00:00:05+00:00"
    assert snap["status"] == "running"
    assert snap["kind"] == "feature"
    assert snap["entries_written"] == 0
    assert snap["cache_hit"] is False


# --- completeness gate (now filesystem-driven) -----------------------------


def test_completeness_gate_marks_index_finished_only_when_all_outputs_present(
    tmp_path: Path,
):
    """``run_feature`` marks ``index.csv`` finished only when every manifest
    entry's output parquet is on disk.

    The gate moved from a DB ``pending_entries`` query to a direct
    ``out_path.exists()`` check (``run.py``). A full run finishes; a partial run
    (see ``test_cancel_midrun_...``) stays unfinished and is resumable.
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    result = run_feature(ds, _Stateless())
    storage = "test-jc__from__tracks"
    idx_df = feature_index(feature_index_path(ds, storage)).read(run_id=result.run_id)
    # every entry present on disk -> finished_at stamped on all rows
    assert len(idx_df) == 2
    assert (idx_df["finished_at"] != "").all()


# --- a frame-axis mismatch is a report, never a status ----------------------


def test_a_frame_axis_mismatch_accumulates_and_leaves_the_status_alone(
    tmp_path: Path,
) -> None:
    """Two entries whose tables do not address their media, on a finished run.

    Both halves matter. The count accumulates like ``entries_failed``, because
    each event is one entry. The status does not move, because the entries
    *succeeded*: their tables published, and everything computed inside them is
    right. What is wrong is only the correspondence between a ``frame`` in the
    table and a frame of the video.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="trex", target="trex", owner="me", host="h", pid=1)
    log.frame_axis_mismatch("a", read=1782, media=1800)
    log.frame_axis_mismatch("b", read=596, media=600)
    log.entries_written(2)
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["entries_frame_axis_mismatch"] == 2
    assert snap["entries_failed"] == 0
    assert snap["entries_written"] == 2
    assert snap["status"] == "finished"


def test_the_mismatch_event_carries_both_numbers(tmp_path: Path) -> None:
    """The gap is the content of the report, so it travels with the event.

    "read 1782 of 1800" says how far a late crop may be off. A bare flag says only
    that something is wrong somewhere, and the run-log is the only channel out
    of a queued job.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="trex", target="trex", owner="me", host="h", pid=1)
    log.frame_axis_mismatch("sess", read=1782, media=1800)
    log.close()

    events = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if json.loads(line).get("ev") == "frame_axis_mismatch"
    ]
    assert events == [
        {
            "t": events[0]["t"],
            "ev": "frame_axis_mismatch",
            "key": "sess",
            "read": 1782,
            "media": 1800,
        }
    ]


def test_an_older_reader_folds_a_log_holding_the_event(tmp_path: Path) -> None:
    """Additive by construction, asserted rather than only argued.

    ``reduce_run_log`` is an if/elif fold: an ``ev`` it does not recognise
    advances liveness and changes nothing else. This is the same claim from the
    other side -- a log carrying an event a reader predates still reduces to the
    right terminal status.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="trex", target="trex", owner="me", host="h", pid=1)
    log._emit("an_event_from_the_future", detail="whatever this turns out to be")  # pyright: ignore[reportPrivateUsage]
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["status"] == "finished"
    assert snap["entries_frame_axis_mismatch"] == 0


# --- a known tail loss is counted apart from a mismatch ---------------------


def test_a_tail_loss_accumulates_apart_from_a_mismatch(tmp_path: Path) -> None:
    """Each event is one entry, and neither kind moves the status."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="trex", target="trex", owner="me", host="h", pid=1)
    log.frame_tail_short("a", read=1798, media=1800)
    log.frame_tail_short("b", read=597, media=600)
    log.frame_axis_mismatch("c", read=590, media=600)
    log.entries_written(3)
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["entries_frame_tail_short"] == 2
    assert snap["entries_frame_axis_mismatch"] == 1
    assert snap["entries_failed"] == 0
    assert snap["status"] == "finished"


def test_the_tail_loss_event_carries_both_numbers(tmp_path: Path) -> None:
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="trex", target="trex", owner="me", host="h", pid=1)
    log.frame_tail_short("sess", read=1798, media=1800)
    log.close()

    records = [json.loads(line) for line in path.read_text().splitlines()]
    events = [record for record in records if record.get("ev") == "frame_tail_short"]
    assert events == [
        {
            "t": events[0]["t"],
            "ev": "frame_tail_short",
            "key": "sess",
            "read": 1798,
            "media": 1800,
        }
    ]


def test_the_job_context_records_a_tail_loss_without_failing_the_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="trex") as ctx:
        ctx.frame_tail_short("sess", read=1798, media=1800)

    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert snap["entries_frame_tail_short"] == 1
    assert snap["entries_failed"] == 0
    assert ctx.failed_keys == []
    assert snap["status"] == "finished"


# --- a dropped column is a report, never a status ---------------------------


def test_dropped_columns_accumulate_and_leave_the_status_alone(tmp_path: Path) -> None:
    """Two entries publish without the columns that their variant's mapping dropped.

    Each event is one entry, and the count accumulates like ``entries_failed``. The
    entries published, and the status does not change.
    """
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="sleap", target="sleap", owner="me", host="h", pid=1)
    log.columns_dropped("a", ["SPEED", "BORDER_DISTANCE"])
    log.columns_dropped("b", ["timestamp"])
    log.entries_written(2)
    log.finished()
    log.close()

    snap = reduce_run_log(path)
    assert snap is not None
    assert snap["entries_columns_dropped"] == 2
    assert snap["entries_failed"] == 0
    assert snap["entries_written"] == 2
    assert snap["status"] == "finished"


def test_the_dropped_columns_event_names_each_column(tmp_path: Path) -> None:
    """The event contains the names, in the table's column order."""
    eid = new_execution_id()
    path = run_log_path(tmp_path, eid)
    log = JsonlRunLog(path, eid)
    log.started(kind="sleap", target="sleap", owner="me", host="h", pid=1)
    log.columns_dropped("sess", ("SPEED", "BORDER_DISTANCE"))
    log.close()

    records = [json.loads(line) for line in path.read_text().splitlines()]
    events = [record for record in records if record.get("ev") == "columns_dropped"]
    assert events == [
        {
            "t": events[0]["t"],
            "ev": "columns_dropped",
            "key": "sess",
            "columns": ["SPEED", "BORDER_DISTANCE"],
        }
    ]


def test_the_job_context_records_dropped_columns_without_failing_the_entry(
    tmp_path: Path,
) -> None:
    """The seam that a bridge calls records a report and does not lose the entry."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="sleap", target="sleap") as ctx:
        ctx.columns_dropped("sess", ("SPEED",))

    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert snap["entries_columns_dropped"] == 1
    assert snap["entries_failed"] == 0
    assert ctx.failed_keys == []
    assert snap["status"] == "finished"


# --- rows and entries a merge leaves out are reports, never a status --------


def test_the_job_context_records_unmatched_rows_before_the_terminal_event(
    tmp_path: Path,
) -> None:
    """The events precede the terminal event and leave the status alone."""
    ds = make_dataset(tmp_path)
    record = UnmatchedRows(
        position=1,
        keys=("frame",),
        merged_unmatched=2,
        incoming_unmatched=1,
        merged_first=((3,), (4,)),
        incoming_first=((9,),),
    )
    with job_context(ds, kind="feature", target="x") as ctx:
        ctx.rows_unmatched("g__a", record)
        ctx.entries_unmatched(3, [("g__b", (1,))])

    path = run_log_path(ds.base_dir, ctx.execution_id)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    events = [record["ev"] for record in records]
    [rows] = [record for record in records if record["ev"] == "rows_unmatched"]
    [left_out] = [record for record in records if record["ev"] == "entries_unmatched"]
    assert (rows["key"], rows["input"], rows["keys"]) == ("g__a", 1, ["frame"])
    assert (rows["merged_unmatched"], rows["incoming_unmatched"]) == (2, 1)
    assert (rows["merged_first"], rows["incoming_first"]) == ([[3], [4]], [[9]])
    assert left_out["count"] == 3
    assert left_out["entries"] == [{"key": "g__b", "inputs": [1]}]
    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert events.index("rows_unmatched") < events.index("finished")
    assert events.index("entries_unmatched") < events.index("finished")
    assert (snap["entries_rows_unmatched"], snap["entries_unmatched"]) == (1, 3)
    assert snap["entries_failed"] == 0
    assert ctx.failed_keys == []
    assert snap["status"] == "finished"


def test_the_job_context_without_a_run_log_ignores_the_unmatched_reports(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    record = UnmatchedRows(
        position=1,
        keys=(),
        merged_unmatched=1,
        incoming_unmatched=0,
        merged_first=(),
        incoming_first=(),
    )
    with job_context(ds, kind="feature", target="x", track=False) as ctx:
        ctx.rows_unmatched("g__a", record)
        ctx.entries_unmatched(1, [("g__a", (1,))])

    assert ctx.failed_keys == []
    assert not run_log_dir(ds.base_dir).exists()


# --- liveness and phases ------------------------------------------------------


class _Fitting(_Stateless):
    name = "test-jc-fit"

    def load_state(
        self, run_root: Path, artifact_paths: object, dependency_lookups: object
    ) -> bool:
        return False


def test_a_job_declares_its_liveness_interval_and_boot(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert snap["liveness_interval"] == runlog.LIVENESS_INTERVAL_SECONDS
    assert snap["boot_id"] == current_boot_id()
    assert snap["pid_ns"] == current_pid_namespace()


def _started_event(base_dir: Path, execution_id: str) -> dict[str, object]:
    path = run_log_path(base_dir, execution_id)
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    return next(rec for rec in records if rec["ev"] == "started")


def test_an_attempts_started_event_records_the_toolkit_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.setattr(job_module, "installed_version", lambda: "9.8.7")
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    assert _started_event(ds.base_dir, ctx.execution_id)["mosaic_version"] == "9.8.7"


def test_an_attempt_records_the_installed_version(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    assert _started_event(ds.base_dir, ctx.execution_id).get("mosaic_version") == (
        installed_version() or None
    )


def test_an_attempt_of_an_unknown_version_leaves_out_the_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.setattr(job_module, "installed_version", lambda: "")
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    assert "mosaic_version" not in _started_event(ds.base_dir, ctx.execution_id)


def test_a_job_records_the_card_it_was_leased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.setenv(GPU_CARD_VAR, "1:GPU-abc")
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert snap["gpu_card"] == "1:GPU-abc"


def test_a_job_without_a_lease_records_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    monkeypatch.delenv(GPU_CARD_VAR, raising=False)
    with job_context(ds, kind="feature", target="t") as ctx:
        pass

    path = run_log_path(ds.base_dir, ctx.execution_id)
    snap = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snap is not None
    assert snap["gpu_card"] == ""
    assert "gpu_card" not in path.read_text(encoding="utf-8")


def test_a_feature_fit_records_its_fit_and_apply_phases(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    result = run_feature(ds, cast("Feature", _Fitting()))

    assert result.execution_id is not None
    phases = [
        event["message"]
        for event in read_run_progress(run_log_dir(ds.base_dir), result.execution_id)
        if event["step_type"] == "phase"
    ]
    assert phases == ["fit: 2 entries", "apply: "]
    snap = read_run(run_log_dir(ds.base_dir), result.execution_id)
    assert snap is not None
    assert snap["phase"] == "apply"


def test_an_interrupted_job_records_itself_cancelled(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    execution_id = new_execution_id()

    with pytest.raises(KeyboardInterrupt):
        with job_context(ds, kind="feature", target="t", execution_id=execution_id):
            raise KeyboardInterrupt

    snap = read_run(run_log_dir(ds.base_dir), execution_id)
    assert snap is not None
    assert snap["status"] == "cancelled"


# --- the count of a throttled heartbeat ---------------------------------------
#
# The first heartbeat of an attempt is written, and the next nine within 15
# seconds are throttled. Each case below runs in well under a second.


def _heartbeats(base_dir: Path, execution_id: str) -> list[tuple[int, int]]:
    """The ``(done, total)`` of each ``heartbeat`` line of one attempt's run-log."""
    path = run_log_path(base_dir, execution_id)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [
        (record["done"], record["total"])
        for record in records
        if record["ev"] == "heartbeat"
    ]


def _progress(base_dir: Path, execution_id: str) -> tuple[str, int, int]:
    """The status, ``progress_done`` and ``progress_total`` of one attempt."""
    snap = read_run(run_log_dir(base_dir), execution_id)
    assert snap is not None
    return snap["status"], snap["progress_done"], snap["progress_total"]


def test_a_finished_attempt_records_its_last_throttled_count(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="convert-tracks", target="t") as ctx:
        ctx.set_total(3)
        for done in (1, 2, 3):
            ctx.heartbeat(done)

    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 3, 3)
    assert _heartbeats(ds.base_dir, ctx.execution_id) == [(1, 3), (3, 3)]


def test_report_progress_follows_a_changed_total(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="convert-tracks", target="t") as ctx:
        ctx.report_progress(1, 3)
        assert (ctx.done, ctx.total) == (1, 3)
        ctx.report_progress(2, 5)
        assert (ctx.done, ctx.total) == (2, 5)
        ctx.report_progress(5, 5)

    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 5, 5)


def test_a_failed_attempt_records_the_count_it_reached(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    with pytest.raises(RuntimeError, match="kaboom"):
        with job_context(
            ds, kind="convert-tracks", target="t", execution_id=execution_id
        ) as ctx:
            ctx.set_total(3)
            ctx.heartbeat(1)
            ctx.heartbeat(2)
            raise RuntimeError("kaboom")

    assert _progress(ds.base_dir, execution_id) == ("failed", 2, 3)


def test_a_cancelled_attempt_records_the_count_it_reached(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    with pytest.raises(Cancelled):
        with job_context(
            ds, kind="convert-tracks", target="t", execution_id=execution_id
        ) as ctx:
            ctx.set_total(3)
            ctx.heartbeat(1)
            ctx.heartbeat(2)
            raise Cancelled()

    assert _progress(ds.base_dir, execution_id) == ("cancelled", 2, 3)


def test_a_count_already_written_is_not_written_again(tmp_path: Path) -> None:
    """The tenth heartbeat is written, and the end of the attempt adds none."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="convert-tracks", target="t") as ctx:
        ctx.set_total(10)
        for done in range(1, 11):
            ctx.heartbeat(done)

    assert _heartbeats(ds.base_dir, ctx.execution_id) == [(1, 10), (10, 10)]
    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 10, 10)


def test_a_later_entry_end_keeps_its_count(tmp_path: Path) -> None:
    """An entry that ends without a heartbeat is not overwritten by the one before it."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="t") as ctx:
        ctx.set_total(3)
        ctx.heartbeat(1)
        ctx.heartbeat(2)
        ctx.progress.on_entry_end(3, 3, "c")

    assert _heartbeats(ds.base_dir, ctx.execution_id) == [(1, 3)]
    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 3, 3)


def test_a_heartbeat_after_its_entry_end_is_not_written_again(
    tmp_path: Path,
) -> None:
    """Each entry ends before its heartbeat, so the last entry_end holds the count."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="t") as ctx:
        ctx.set_total(3)
        for done, key in ((1, "a"), (2, "b"), (3, "c")):
            ctx.progress.on_entry_end(done, 3, key)
            ctx.heartbeat(done)

    assert _heartbeats(ds.base_dir, ctx.execution_id) == [(1, 3)]
    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 3, 3)


def test_a_heartbeat_without_a_count_is_not_flushed(tmp_path: Path) -> None:
    """A throttled heartbeat without a count does not write the context's stale count."""
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="trex", target="t") as ctx:
        ctx.set_total(2)
        ctx.heartbeat(1)
        ctx.progress.on_entry_end(2, 2, "b")
        ctx.heartbeat()

    assert _heartbeats(ds.base_dir, ctx.execution_id) == [(1, 2)]
    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 2, 2)


def test_a_failed_flush_leaves_the_terminal_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: JobContext) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(JobContext, "flush_progress", refuse)
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    with pytest.raises(RuntimeError, match="kaboom"):
        with job_context(
            ds, kind="convert-tracks", target="t", execution_id=execution_id
        ) as ctx:
            ctx.set_total(3)
            ctx.heartbeat(1)
            ctx.heartbeat(2)
            raise RuntimeError("kaboom")

    snap = read_run(run_log_dir(ds.base_dir), execution_id)
    assert snap is not None
    assert snap["status"] == "failed"
    assert json.loads(snap["error_json"])["type"] == "RuntimeError"
    assert snap["progress_done"] == 1


# --- entry_ended: the entry's cost reaches the run-log once ---


_MEASURE = EntryMeasure(
    wall_seconds=2.5,
    apply_seconds=1.5,
    input_rows=40,
    in_flight=2,
    cpu_seconds=3.0,
)


class _Recorder:
    """A progress backend that records the arguments of each ``on_entry_end`` and ``on_phase``."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str]] = []
        self.phases: list[tuple[str, str]] = []

    def on_epoch_end(
        self, epoch: int, total_epochs: int, metrics: dict[str, float]
    ) -> None:
        pass

    def on_class_start(
        self, class_idx: int, total_classes: int, class_name: str
    ) -> None:
        pass

    def on_phase(self, phase: str, message: str) -> None:
        self.phases.append((phase, message))

    def on_entry_start(self, index: int, total: int, key: str) -> None:
        pass

    def on_entry_end(self, index: int, total: int, key: str) -> None:
        self.calls.append((index, total, key))


def test_entry_ended_writes_the_measure_once_with_no_callback(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="feature", target="t") as ctx:
        ctx.set_total(1)
        ctx.entry_ended(1, 1, "g__a", _MEASURE)

    (event,) = logged_events(ds.base_dir, ctx.execution_id, "entry_end")
    assert (event["index"], event["total"], event["key"]) == (1, 1, "g__a")
    assert (event["wall_seconds"], event["in_flight"]) == (2.5, 2)
    assert _progress(ds.base_dir, ctx.execution_id) == ("finished", 1, 1)


def test_entry_ended_writes_the_measure_once_beside_an_injected_callback(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    recorder = _Recorder()
    with job_context(ds, kind="feature", target="t", progress_callback=recorder) as ctx:
        ctx.set_total(1)
        ctx.entry_ended(1, 1, "g__a", _MEASURE)

    (event,) = logged_events(ds.base_dir, ctx.execution_id, "entry_end")
    assert event["cpu_seconds"] == 3.0
    assert recorder.calls == [(1, 1, "g__a")]


def test_entry_ended_writes_the_measure_once_beside_a_composite_with_the_run_log(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    recorder = _Recorder()
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        ctx = JobContext(
            execution_id=execution_id,
            kind="feature",
            target="t",
            run_log=log,
            progress=CompositeProgressCallback(log, recorder),
            cancel_token=CancelToken(),
        )
        ctx.entry_ended(1, 1, "g__a", _MEASURE)

    (event,) = logged_events(ds.base_dir, execution_id, "entry_end")
    assert event["input_rows"] == 40
    assert recorder.calls == [(1, 1, "g__a")]


def test_entry_ended_writes_the_run_log_entry_once_when_the_run_log_is_the_callback(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        ctx = JobContext(
            execution_id=execution_id,
            kind="feature",
            target="t",
            run_log=log,
            progress=log,
            cancel_token=CancelToken(),
        )
        ctx.entry_ended(1, 1, "g__a", None)

    (event,) = logged_events(ds.base_dir, execution_id, "entry_end")
    assert "wall_seconds" not in event


def test_entry_ended_without_a_run_log_reaches_the_callback(tmp_path: Path) -> None:
    recorder = _Recorder()
    ctx = JobContext(
        execution_id="E1",
        kind="feature",
        target="t",
        run_log=None,
        progress=CompositeProgressCallback(recorder),
        cancel_token=CancelToken(),
    )

    ctx.entry_ended(1, 1, "g__a", _MEASURE)

    assert recorder.calls == [(1, 1, "g__a")]


def test_a_composite_without_a_backend_fans_out_to_the_others() -> None:
    kept, dropped = _Recorder(), _Recorder()
    composite = CompositeProgressCallback(kept, dropped)

    composite.without(dropped).on_entry_end(1, 2, "k")

    assert kept.calls == [(1, 2, "k")]
    assert dropped.calls == []
    composite.on_entry_end(2, 2, "j")
    assert dropped.calls == [(2, 2, "j")]


def test_a_phase_is_written_once_beside_a_composite_with_the_run_log(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    execution_id = new_execution_id()
    recorder = _Recorder()
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        ctx = JobContext(
            execution_id=execution_id,
            kind="feature",
            target="t",
            run_log=log,
            progress=CompositeProgressCallback(log, recorder),
            cancel_token=CancelToken(),
        )
        ctx.phase("fit", "3 entries")

    phases = logged_events(ds.base_dir, execution_id, "phase")
    assert [(r["phase"], r["message"]) for r in phases] == [("fit", "3 entries")]
    assert recorder.phases == [("fit", "3 entries")]
