"""A retry of a batch waits for a holder of its own batch before it skips an entry.

A Kubernetes index retry, a Slurm requeue or a rerun task is an attempt of the same
batch as the attempt it follows, so a holder that names the taker's batch is an
earlier attempt of the same work. It is dead or about to read so, and the taker waits
for it, counting from its own start, at most the liveness window plus the visibility
limit. A holder of another batch is skipped at once, and a skipped entry ends with
``held_by``.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import entry_claim
from mosaic.core.pipeline.entry_claim import held_entries, open_entry, release_entry
from mosaic.core.pipeline.job import Cancelled, JobContext, job_context
from mosaic.core.pipeline.markers import (
    InflightMarker,
    clear_inflight,
    read_inflight,
    write_inflight,
)
from mosaic.core.pipeline.visibility import visibility_limit
from mosaic.runlog import LIVENESS_STALE_INTERVALS
from tests.helpers import enter_attempt_mode, logged_events, make_dataset, write_run_log

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

UTC = datetime.UTC
BATCH = "array-9"
OTHER_BATCH = "array-10"
ELSEWHERE = "node-elsewhere"
ELSEWHERE_BOOT = "linux:elsewhere-boot"
KEY = "g__s1"
LIMIT = 5.0


def _now() -> datetime.datetime:
    return datetime.datetime.now(UTC)


def _at(seconds_before_now: float) -> str:
    return (_now() - datetime.timedelta(seconds=seconds_before_now)).isoformat()


def _holder_claim(*, expires_in: float = 3600.0) -> InflightMarker:
    return InflightMarker(
        execution_id="HOLDER",
        host=ELSEWHERE,
        pid=4242,
        boot_id=ELSEWHERE_BOOT,
        started_at=_at(3600),
        expires_at=(_now() + datetime.timedelta(seconds=expires_in)).isoformat(),
    )


def _started(batch: str, interval: float | None) -> dict[str, object]:
    line: dict[str, object] = {
        "t": _at(3600),
        "ev": "started",
        "kind": "trex",
        "target": "tracks",
        "owner": "",
        "host": ELSEWHERE,
        "pid": 4242,
        "created_at": _at(3600),
        "boot_id": ELSEWHERE_BOOT,
    }
    if interval is not None:
        line["liveness_interval"] = interval
    if batch:
        line["rows_batch"] = batch
    return line


def _held_by_an_earlier_attempt(
    ds: Dataset,
    *,
    batch: str = BATCH,
    interval: float | None = 100.0,
    lines: Sequence[dict[str, object]] = (),
    last_line_ago: float = 0.0,
    expires_in: float = 3600.0,
) -> Path:
    """Plant a claim of ``HOLDER`` on another host, and its run-log.

    The run-log's last line is *last_line_ago* seconds old, and a run-log with a
    declared *interval* reads ``alive`` for ten of them after it.
    """
    work_dir = ds.base_dir / "root" / KEY
    work_dir.mkdir(parents=True)
    write_inflight(work_dir, _holder_claim(expires_in=expires_in))
    _ = write_run_log(
        ds.base_dir,
        "HOLDER",
        [
            _started(batch, interval),
            *lines,
            {"t": _at(last_line_ago), "ev": "alive"},
        ],
    )
    return work_dir


class _Waits:
    """The polls of the wait, which a test hooks to change what the next one finds."""

    def __init__(self) -> None:
        self.count = 0
        self.heartbeats = 0
        self.before: Callable[[int], None] | None = None


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.fixture
def ctx(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> Iterator[JobContext]:
    _ = enter_attempt_mode(monkeypatch, BATCH)
    with job_context(ds, kind="trex", target="tracks") as context:
        yield context


@pytest.fixture
def waits(ctx: JobContext, monkeypatch: pytest.MonkeyPatch) -> _Waits:
    """Count the polls of a wait and make each short."""
    monkeypatch.setattr(entry_claim, "ENTRY_WAIT_POLL_SECONDS", 0.01)
    record = _Waits()
    real_wait = ctx.cancel_token.wait

    def counted(timeout: float) -> bool:
        record.count += 1
        if record.before is not None:
            record.before(record.count)
        return real_wait(timeout)

    real_heartbeat = ctx.heartbeat

    def heartbeat(done: int | None = None) -> None:
        record.heartbeats += 1
        real_heartbeat(done)

    monkeypatch.setattr(ctx.cancel_token, "wait", counted)
    monkeypatch.setattr(ctx, "heartbeat", heartbeat)
    return record


class _Clock:
    """A monotonic clock that moves *step* seconds each time it is read."""

    def __init__(self, step: float) -> None:
        self.seconds = 0.0
        self.step = step

    def __call__(self) -> float:
        self.seconds += self.step
        return self.seconds


def _ticking(monkeypatch: pytest.MonkeyPatch, step: float) -> _Clock:
    """Read the wait's monotonic clock as one that moves *step* seconds per read."""
    clock = _Clock(step)
    monkeypatch.setattr(entry_claim, "monotonic", clock)
    return clock


def _open(ds: Dataset, ctx: JobContext) -> tuple[Path, InflightMarker] | None:
    return open_entry(ds, ctx, ds.base_dir / "root", KEY, kind="trex", overwrite=False)


def _entry_end_held_by(ctx: JobContext) -> list[object]:
    """What the attempt's ``entry_end`` events of ``KEY`` name as their holder."""
    assert ctx.base_dir is not None
    return [
        event.get("held_by")
        for event in logged_events(ctx.base_dir, ctx.execution_id, "entry_end")
        if event["key"] == KEY
    ]


def test_a_retry_of_the_same_batch_waits_and_takes_over_once_the_holder_reads_dead(
    ds: Dataset, ctx: JobContext, waits: _Waits
) -> None:
    """The holder is live, then silent for its window of half a second."""
    interval = 0.5 / LIVENESS_STALE_INTERVALS
    work_dir = _held_by_an_earlier_attempt(ds, interval=interval)

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)

    assert taken is not None
    assert waits.count >= 1
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id


def test_a_retry_takes_the_entry_once_the_holder_lets_go(
    ds: Dataset, ctx: JobContext, waits: _Waits
) -> None:
    work_dir = _held_by_an_earlier_attempt(ds)

    def let_go(count: int) -> None:
        if count == 2:
            clear_inflight(work_dir)

    waits.before = let_go

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)

    assert taken is not None
    assert waits.count == 2
    assert waits.heartbeats == 2


def test_the_wait_is_counted_from_the_retry_own_start(
    ds: Dataset, ctx: JobContext, waits: _Waits
) -> None:
    """A holder that declared no interval, and wrote nothing for an hour, is waited for.

    Its window is the default one. Counted from its last line, the bound would be
    over before the retry looked.
    """
    work_dir = _held_by_an_earlier_attempt(
        ds, interval=None, last_line_ago=3600, expires_in=0.3
    )

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)

    assert taken is not None
    assert waits.count >= 1
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id


def test_a_retry_skips_an_entry_past_its_bound_and_ends_it_held_by(
    ds: Dataset,
    ctx: JobContext,
    waits: _Waits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bound is the window of the holder's interval plus the visibility limit.

    The clock moves so that the wait is over past the bound, and not past the window
    alone: the second poll falls between the two.
    """
    interval = 100.0
    bound = LIVENESS_STALE_INTERVALS * interval + LIMIT
    clock = _ticking(monkeypatch, (bound - LIMIT / 2) / 3)
    work_dir = _held_by_an_earlier_attempt(ds, interval=interval)

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)
    ctx.entry_ended(1, 1, KEY, None)

    assert taken is None
    assert waits.count == 2
    assert clock.seconds > bound
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == "HOLDER"
    assert _entry_end_held_by(ctx) == ["HOLDER"]


def test_a_retry_that_is_cancelled_while_it_waits_ends_the_wait(
    ds: Dataset, ctx: JobContext, waits: _Waits, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _ticking(monkeypatch, 100.0)
    _ = _held_by_an_earlier_attempt(ds)
    waits.before = lambda count: ctx.cancel_token.cancel() if count == 2 else None

    with visibility_limit(LIMIT), pytest.raises(Cancelled):
        _ = _open(ds, ctx)

    assert waits.count == 2


def test_a_retry_skips_at_once_when_a_holder_of_another_batch_takes_over_meanwhile(
    ds: Dataset, ctx: JobContext, waits: _Waits, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _ticking(monkeypatch, 100.0)
    work_dir = _held_by_an_earlier_attempt(ds)

    def newcomer_takes_the_entry(count: int) -> None:
        if count == 2:
            write_inflight(
                work_dir,
                _holder_claim().model_copy(update={"execution_id": "NEWCOMER"}),
            )
            _ = write_run_log(
                ds.base_dir,
                "NEWCOMER",
                [_started(OTHER_BATCH, 100.0), {"t": _at(0), "ev": "alive"}],
            )

    waits.before = newcomer_takes_the_entry

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)
    ctx.entry_ended(1, 1, KEY, None)

    assert taken is None
    assert waits.count == 2
    assert _entry_end_held_by(ctx) == ["NEWCOMER"]


def test_an_entry_taken_after_a_skip_ends_without_a_holder(
    ds: Dataset, ctx: JobContext, waits: _Waits, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _ticking(monkeypatch, 100.0)
    work_dir = _held_by_an_earlier_attempt(ds, batch=OTHER_BATCH)
    assert _open(ds, ctx) is None
    clear_inflight(work_dir)

    assert _open(ds, ctx) is not None
    ctx.entry_ended(1, 1, KEY, None)

    assert _entry_end_held_by(ctx) == [None]


@pytest.mark.parametrize("batch", [OTHER_BATCH, ""])
def test_a_holder_of_another_batch_is_skipped_at_once(
    ds: Dataset,
    ctx: JobContext,
    waits: _Waits,
    monkeypatch: pytest.MonkeyPatch,
    batch: str,
) -> None:
    _ = _ticking(monkeypatch, 100.0)
    work_dir = _held_by_an_earlier_attempt(ds, batch=batch)

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)
    ctx.entry_ended(1, 1, KEY, None)

    assert taken is None
    assert waits.count == 0
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == "HOLDER"
    assert _entry_end_held_by(ctx) == ["HOLDER"]


def test_a_holder_closed_failed_is_taken_at_once(
    ds: Dataset, ctx: JobContext, waits: _Waits
) -> None:
    """``close_earlier_attempts`` writes ``failed`` into a predecessor's run-log."""
    work_dir = _held_by_an_earlier_attempt(
        ds, lines=[{"t": _at(5), "ev": "failed", "error": "pod failed"}]
    )

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)

    assert taken is not None
    assert waits.count == 0
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id


def test_an_attempt_that_holds_a_claim_skips_a_holder_of_its_batch_at_once(
    ds: Dataset,
    ctx: JobContext,
    waits: _Waits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Waiting while holding a claim would let two shards wait for each other."""
    _ = _ticking(monkeypatch, 100.0)
    _ = _held_by_an_earlier_attempt(ds)
    first = open_entry(
        ds, ctx, ds.base_dir / "root", "g__s0", kind="trex", overwrite=False
    )
    assert first is not None

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)
    ctx.entry_ended(1, 1, KEY, None)

    assert taken is None
    assert waits.count == 0
    assert _entry_end_held_by(ctx) == ["HOLDER"]


def test_an_attempt_that_released_its_claims_waits_again(
    ds: Dataset, ctx: JobContext, waits: _Waits
) -> None:
    work_dir = _held_by_an_earlier_attempt(ds)
    first = open_entry(
        ds, ctx, ds.base_dir / "root", "g__s0", kind="trex", overwrite=False
    )
    assert first is not None
    release_entry(first[0], ctx.execution_id)
    waits.before = lambda count: clear_inflight(work_dir) if count == 2 else None

    with visibility_limit(LIMIT):
        taken = _open(ds, ctx)

    assert taken is not None
    assert waits.count == 2


def test_a_held_set_of_entries_skips_a_holder_of_its_batch_at_once(
    ds: Dataset,
    ctx: JobContext,
    waits: _Waits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second shard of one run id takes the cameras the first one left."""
    _ = _ticking(monkeypatch, 100.0)
    work_dir = _held_by_an_earlier_attempt(ds)

    with (
        visibility_limit(LIMIT),
        held_entries(
            ds,
            ctx,
            ds.base_dir / "root",
            ["g__s0", KEY],
            kind="trex",
            idle_seconds=60.0,
        ) as holds,
    ):
        assert list(holds) == ["g__s0"]

    assert waits.count == 0
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == "HOLDER"
