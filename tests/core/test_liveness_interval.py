"""The liveness interval a process declares, and the reader that trusts it.

A process records ``liveness_interval`` on its ``started`` event: the value of
``MOSAIC_LIVENESS_INTERVAL_SECONDS`` when it is set, 60 seconds otherwise. A
reader on another host multiplies the recorded interval by
``LIVENESS_STALE_INTERVALS`` and never uses an interval of its own.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.process_liveness import attempt_liveness
from mosaic.core.pipeline.run_log import read_run, run_log_dir
from mosaic.runlog import LIVENESS_STALE_INTERVALS
from tests.helpers import make_dataset

VARIABLE = "MOSAIC_LIVENESS_INTERVAL_SECONDS"
STARTED = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.UTC)


def _declared_interval(tmp_path: Path) -> float:
    ds = make_dataset(tmp_path)
    with job_context(ds, kind="feature", target="t") as ctx:
        pass
    snapshot = read_run(run_log_dir(ds.base_dir), ctx.execution_id)
    assert snapshot is not None
    return snapshot["liveness_interval"]


def test_a_process_records_the_interval_its_site_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VARIABLE, "7.5")

    assert _declared_interval(tmp_path) == 7.5


def test_a_process_without_the_variable_records_sixty_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(VARIABLE, raising=False)

    assert _declared_interval(tmp_path) == 60.0


@pytest.mark.parametrize("text", ["", "soon", "0", "-5", "nan", "inf"])
def test_an_invalid_interval_refuses_naming_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setenv(VARIABLE, text)
    ds = make_dataset(tmp_path)

    with pytest.raises(ValueError, match=VARIABLE):
        with job_context(ds, kind="feature", target="t"):
            pass


@pytest.mark.parametrize("batch", [None, "array-9001"])
def test_a_refused_interval_leaves_no_run_log_and_no_rows_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch: str | None
) -> None:
    monkeypatch.setenv(VARIABLE, "soon")
    if batch is None:
        monkeypatch.delenv(ROWS_BATCH_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)
    ds = make_dataset(tmp_path)

    with pytest.raises(ValueError, match=VARIABLE):
        with job_context(ds, kind="feature", target="t"):
            pass

    assert not list(run_log_dir(ds.base_dir).glob("*"))
    assert not list((ds.base_dir / ".mosaic" / "rows").rglob("*.jsonl"))


def _reads_after(declared: float, silent_seconds: float) -> str:
    return attempt_liveness(
        status="running",
        host="another-host",
        pid=0,
        started_at=STARTED.isoformat(),
        heartbeat_at=STARTED.isoformat(),
        liveness_interval=declared,
        now=STARTED + datetime.timedelta(seconds=silent_seconds),
    )


@pytest.mark.parametrize(
    ("declared", "silent_seconds", "verdict"),
    [
        (30.0, 299.0, "alive"),
        (30.0, 301.0, "dead"),
        (120.0, 1199.0, "alive"),
        (120.0, 1201.0, "dead"),
    ],
)
def test_a_reader_multiplies_the_interval_the_writer_declared(
    declared: float, silent_seconds: float, verdict: str
) -> None:
    assert LIVENESS_STALE_INTERVALS == 10
    assert _reads_after(declared, silent_seconds) == verdict
