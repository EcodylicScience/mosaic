"""Which earlier run a step's estimate is taken from, and the reads it costs.

The rules about real attempts, cache hits, probes, fits and job arrays run
features through ``run_feature`` and ``run_pipeline``. The rules about the order
and number of reads write logs by hand, numbered so that a higher number is a
newer attempt.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.pipeline.fit_scope import (
    FIT_SCOPE_NAME,
    FitScope,
    FitSource,
    FitSourceRef,
    read_fit_scope,
    write_fit_scope,
)
from mosaic.core.pipeline.graph import last_run, run_pipeline
from mosaic.core.pipeline.graph.last_run import (
    LastRun,
    LastRuns,
    NoLastRun,
    RowsRead,
    RunSearch,
)
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.inventory.params import RunParamsRead, read_run_params
from mosaic.core.pipeline.params_facts import params_identity_digest
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Feature, Result
from mosaic.runlog import (
    FirstLine,
    ProbeRecord,
    RunRecordsRead,
    new_execution_id,
    read_first_lines,
    read_run,
    read_run_log,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    LONG_AGO,
    SPEED_STORAGE,
    add_tracks_variant,
    commit,
    entry_end_line,
    make_dataset,
    run_id_line,
    speed_recipe_stepping,
    started_line,
    write_run_log,
)

STORAGE = "speed"
VERSION = "1.0"
NONE_AMONG_TEN = "no earlier run among the 10 logs read for this storage"
OTHER_ROWS = "no earlier run over the same frames and with the same overlap and join"
UNKNOWN_ROWS = (
    "the frames that the earlier run covered are not recorded or cannot be read"
)
_UNFILTERED: Final[Mapping[str, object]] = {"_frame_range": [None, None]}


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    """Two schema-valid track tables, and nothing computed."""
    dataset = make_dataset(tmp_path / "dataset")
    add_tracks_variant(
        dataset,
        "convert-trex.0.2-1111111111",
        "seq_a",
        "seq_b",
        std_format="mosaic_v1",
    )
    return dataset


def _speed(step_size: int = 1) -> SpeedAngvel:
    return SpeedAngvel(params={"step_size": step_size})


def _ran(
    ds: Dataset,
    feature: Feature,
    *,
    overwrite: bool = False,
    execution_id: str | None = None,
    probe: ProbeRecord | None = None,
) -> Result:
    result = run_feature(
        ds,
        feature,
        overwrite=overwrite,
        execution_id=execution_id,
        probe=probe,
    )
    assert result.execution_id
    return result


def _search(feature: Feature, storage: str, *, fits: bool = False) -> RunSearch:
    return RunSearch(
        storage=storage,
        version=feature.version,
        fits=fits,
        definition=None,
        rows_read=RowsRead(),
    )


def _find(ds: Dataset, search: RunSearch, digest: str | None) -> LastRun | NoLastRun:
    return LastRuns(ds, {"step": search}).find("step", digest)


def _found(ds: Dataset, search: RunSearch, digest: str | None) -> LastRun:
    answer = _find(ds, search, digest)
    assert isinstance(answer, LastRun), answer
    return answer


def _id(number: int) -> str:
    return f"01J{number:023d}"


def _log(
    ds: Dataset,
    number: int,
    *,
    storage: str = STORAGE,
    digest: str = "other",
    kind: str = "feature",
    machine: bool = True,
    cache_hit: bool = False,
    measured: bool = True,
    fit_seconds: float = 0.0,
    fit_input_rows: int = 0,
    run_id: str = "run",
) -> str:
    """Write the log of a finished attempt that measured one entry of 100 rows.

    Its run records no filter, no overlap and no declared join. With *measured* false it records no computed entry.
    """
    execution_id = _id(number)
    started = {
        **started_line(batch="", rows_file="", at=LONG_AGO),
        "kind": kind,
        "target": storage,
    }
    if machine:
        started["machine"] = {"cpu_model": "a processor", "logical_cpus": 4}
    resources: dict[str, object] = {
        "t": LONG_AGO,
        "ev": "resources",
        "feature_version": VERSION,
        "fit_seconds": fit_seconds,
        "fit_input_rows": fit_input_rows,
    }
    if digest:
        resources["params_digest"] = digest
    lines: list[dict[str, object]] = [
        started,
        run_id_line(run_id),
        {
            **entry_end_line("seq_a"),
            **({"in_flight": 1, "input_rows": 100} if measured else {}),
        },
        resources,
    ]
    if cache_hit:
        lines.append({"t": LONG_AGO, "ev": "cache_hit"})
    lines.append({"t": LONG_AGO, "ev": "finished"})
    _ = write_run_log(ds.base_dir, execution_id, lines)
    _write_params(ds, run_id, _UNFILTERED, storage=storage)
    return execution_id


def _write_params(
    ds: Dataset,
    run_id: str,
    document: Mapping[str, object] | str | None,
    *,
    storage: str = STORAGE,
) -> None:
    """Write the ``params.json`` of a run, text as it is, ``None`` for no file."""
    run_root = feature_run_root(ds, storage, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "params.json"
    if document is None:
        path.unlink(missing_ok=True)
        return
    text = document if isinstance(document, str) else json.dumps(document)
    _ = path.write_text(text)


def _row(ds: Dataset, run_id: str, sequence: str, *, storage: str = STORAGE) -> None:
    """Add the index row of *sequence* to the run *run_id*."""
    run_root = feature_run_root(ds, storage, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    table = run_root / f"{sequence}.parquet"
    _ = table.write_bytes(b"")
    feature_index(feature_index_path(ds, storage)).append(
        [
            FeatureIndexRow(
                run_id=run_id,
                abs_path=table,
                feature=storage,
                version=VERSION,
                group="",
                sequence=sequence,
                params_hash="0",
            )
        ]
    )


def _record(
    ds: Dataset,
    run_id: str,
    execution_id: str,
    *,
    storage: str = STORAGE,
    source: FitSource = "stream",
    via: tuple[FitSourceRef, ...] = (),
) -> None:
    """Index the run *run_id* and record that *execution_id* fitted it."""
    _row(ds, run_id, "seq_a", storage=storage)
    run_root = feature_run_root(ds, storage, run_id)
    write_fit_scope(
        run_root,
        FitScope(
            scope_dependent=True,
            entries=(("", "seq_a"),),
            tracks_variants=None,
            labels_variants=None,
            fitted_at=LONG_AGO,
            identity_scheme="",
            source=source,
            via=via,
            execution_id=execution_id,
        ),
    )


def _fit(
    ds: Dataset,
    number: int,
    *,
    digest: str = "other",
    counts: bool = True,
) -> str:
    """A fitted run of :data:`STORAGE` with its record and its log."""
    run_id = f"fit-{number}"
    execution_id = _log(
        ds,
        number,
        digest=digest,
        cache_hit=not counts,
        fit_seconds=2.0,
        fit_input_rows=70,
        run_id=run_id,
    )
    _record(ds, run_id, execution_id)
    return execution_id


def _applying(rows_read: RowsRead = RowsRead()) -> RunSearch:
    return RunSearch(
        storage=STORAGE,
        version=VERSION,
        fits=False,
        definition=None,
        rows_read=rows_read,
    )


def _fitting(rows_read: RowsRead = RowsRead()) -> RunSearch:
    return RunSearch(
        storage=STORAGE,
        version=VERSION,
        fits=True,
        definition=None,
        rows_read=rows_read,
    )


# --- which attempts count ------------------------------------------------


def test_newer_cache_hits_change_nothing(ds: Dataset) -> None:
    real = _ran(ds, _speed())
    from_driver = [
        run_pipeline(ds, speed_recipe_stepping(1)).outcomes[0].execution_id
        for _ in range(3)
    ]
    direct = [_ran(ds, _speed()) for _ in range(3)]
    run_dir = run_log_dir(ds.base_dir)
    for execution_id in from_driver:
        assert read_run_log(run_dir, execution_id).records[0].get("machine") is None
    for result in direct:
        snapshot = read_run(run_dir, result.execution_id or "")
        assert snapshot is not None and snapshot["cache_hit"]

    feature = _speed()
    answer = _found(
        ds,
        _search(feature, SPEED_STORAGE),
        params_identity_digest(feature.params),
    )

    assert answer.cost.execution_id == real.execution_id
    assert answer.same_params
    assert not answer.one_of_several
    assert answer.rows == answer.cost.rows_measured == 160
    assert answer.finished_at


def test_another_version_an_unfinished_run_and_a_probe_are_skipped(
    ds: Dataset,
) -> None:
    real = _ran(ds, _speed())
    other = _speed()
    other.version = "99.0"
    _ = _ran(ds, other)
    probe = ProbeRecord(request_id="r", step="speed", entries=("seq_a",), kind="probe")
    _ = _ran(ds, _speed(), overwrite=True, probe=probe)
    unfinished = _ran(ds, _speed(), overwrite=True)
    log = run_log_path(ds.base_dir, unfinished.execution_id or "")
    lines = log.read_text().splitlines(keepends=True)
    _ = log.write_text("".join(line for line in lines if '"finished"' not in line))

    feature = _speed()
    answer = _found(
        ds,
        _search(feature, SPEED_STORAGE),
        params_identity_digest(feature.params),
    )

    assert answer.cost.execution_id == real.execution_id


def test_a_run_with_the_same_params_wins_over_a_newer_one(ds: Dataset) -> None:
    older = _ran(ds, _speed(1))
    _ = _ran(ds, _speed(2))

    feature = _speed(1)
    answer = _found(
        ds,
        _search(feature, SPEED_STORAGE),
        params_identity_digest(feature.params),
    )

    assert answer.cost.execution_id == older.execution_id
    assert answer.same_params


def test_without_the_same_params_the_newest_counts(ds: Dataset) -> None:
    _ = _ran(ds, _speed(1))
    newer = _ran(ds, _speed(2))

    feature = _speed(3)
    answer = _found(
        ds,
        _search(feature, SPEED_STORAGE),
        params_identity_digest(feature.params),
    )

    assert answer.cost.execution_id == newer.execution_id
    assert not answer.same_params


@pytest.mark.parametrize("digest", [None, "mine"])
def test_a_log_without_a_digest_is_not_the_same_params(
    ds: Dataset, digest: str | None
) -> None:
    _ = _log(ds, 1, digest="")
    newer = _log(ds, 2, digest="other")

    answer = _found(ds, _applying(), digest)

    assert answer.cost.execution_id == newer
    assert not answer.same_params

    newest = _log(ds, 3, digest="")

    answer = _found(ds, _applying(), digest)

    assert answer.cost.execution_id == newest
    assert not answer.same_params


def test_a_run_that_neither_fitted_nor_computed_is_skipped(ds: Dataset) -> None:
    computed = _log(ds, 1)
    fitted = _log(ds, 2, storage="fitted", measured=False, fit_seconds=2.0)
    _ = _log(ds, 3, measured=False)

    assert _found(ds, _applying(), None).cost.execution_id == computed
    only_a_fit = RunSearch(
        storage="fitted",
        version=VERSION,
        fits=False,
        definition=None,
        rows_read=RowsRead(),
    )
    assert _found(ds, only_a_fit, None).cost.execution_id == fitted


# --- the limits ----------------------------------------------------------


def test_reading_stops_at_five_that_count_and_at_ten_read(ds: Dataset) -> None:
    sixth = _log(ds, 1, digest="mine")
    for number in range(2, 7):
        _ = _log(ds, number)

    answer = _found(ds, _applying(), "mine")

    assert answer.cost.execution_id == _id(6), f"{sixth} lies past five that count"
    assert not answer.same_params


def test_the_fifth_that_counts_is_compared(ds: Dataset) -> None:
    fifth = _log(ds, 1, digest="mine")
    for number in range(2, 6):
        _ = _log(ds, number)

    answer = _found(ds, _applying(), "mine")

    assert answer.cost.execution_id == fifth
    assert answer.same_params


@pytest.mark.parametrize(("newer", "found"), [(9, True), (10, False)])
def test_ten_logs_are_read_for_a_storage(ds: Dataset, newer: int, found: bool) -> None:
    counting = _log(ds, 1)
    for number in range(2, 2 + newer):
        _ = _log(ds, number, cache_hit=True)

    answer = _find(ds, _applying(), "mine")

    if found:
        assert isinstance(answer, LastRun)
        assert answer.cost.execution_id == counting
    else:
        assert answer == NoLastRun(NONE_AMONG_TEN)


def test_a_run_behind_the_newest_first_lines_is_not_found(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(last_run, "FIRST_LINE_LOGS", 2)
    _ = _log(ds, 1)
    _ = _log(ds, 2, storage="elsewhere")
    _ = _log(ds, 3, storage="elsewhere")

    assert _find(ds, _applying(), None) == NoLastRun("no earlier run")


def test_only_a_jobs_own_log_of_the_storage_is_a_candidate(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(last_run, "LOGS_READ_PER_STORAGE", 1)
    own = _log(ds, 1)
    _ = _log(ds, 2, machine=False)
    _ = _log(ds, 3, kind="pipeline-step")
    _ = _log(ds, 4, storage="elsewhere")

    assert _found(ds, _applying(), None).cost.execution_id == own


# --- fits ----------------------------------------------------------------


def _templates(ds: Dataset, speed_run: str) -> ExtractTemplates:
    return ExtractTemplates(
        ExtractTemplates.Inputs((Result(feature=SPEED_STORAGE, run_id=speed_run),)),
        {"n_templates": 4},
    )


def test_a_fit_is_found_through_its_record_and_not_through_first_lines(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    speed_run = _ran(ds, _speed()).run_id
    assert speed_run
    fitted = _ran(ds, _templates(ds, speed_run))
    storage = fitted.feature
    other = _templates(ds, speed_run)
    other.version = "99.0"
    _ = _ran(ds, other)
    # A newer attempt of the storage that no fit record names.
    unrecorded = "7" + "Z" * 25
    _ = write_run_log(
        ds.base_dir,
        unrecorded,
        [
            {**record, "t": LONG_AGO}
            for record in read_run_log(
                run_log_dir(ds.base_dir), fitted.execution_id or ""
            ).records
        ],
    )
    monkeypatch.setattr(last_run, "LOGS_READ_PER_STORAGE", 1)
    feature = _templates(ds, speed_run)
    digest = params_identity_digest(feature.params)

    answer = _found(ds, _search(feature, storage, fits=True), digest)

    assert answer.cost.execution_id == fitted.execution_id
    assert answer.cost.fit_seconds > 0
    assert answer.rows == answer.cost.fit_input_rows > 0
    applying = _found(ds, _search(feature, storage), digest)
    assert applying.cost.execution_id == unrecorded


def _index_counter(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    read: list[Path] = []

    def counting(path: Path) -> IndexCSV[FeatureIndexRow]:
        read.append(path)
        return feature_index(path)

    monkeypatch.setattr(last_run, "feature_index", counting)
    return read


def _record_counter(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read: list[str] = []

    def counting(run_root: Path) -> FitScope | None:
        read.append(run_root.name)
        return read_fit_scope(run_root)

    monkeypatch.setattr(last_run, "read_fit_scope", counting)
    return read


def test_the_fit_records_of_a_storage_are_read_once(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = [_fit(ds, number) for number in range(1, 4)]
    indexes = _index_counter(monkeypatch)
    records = _record_counter(monkeypatch)
    searches = {"first": _fitting(), "second": _fitting(), "model": _applying()}
    runs = LastRuns(ds, searches)

    for step in searches:
        answer = runs.find(step, None)
        assert isinstance(answer, LastRun)
        assert answer.cost.execution_id == fits[-1]
        assert answer.rows == 70

    assert len(indexes) == 1
    assert sorted(records) == ["fit-1", "fit-2", "fit-3"]


def test_an_index_that_cannot_be_read_is_read_once(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = feature_index_path(ds, STORAGE)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"run_id,version\n\xff\xfe,\xff\n")
    indexes = _index_counter(monkeypatch)
    runs = LastRuns(ds, {"first": _fitting(), "second": _fitting()})

    for step in ("second", "first"):
        assert runs.find(step, None) == NoLastRun("the feature index cannot be read")

    assert len(indexes) == 1


def test_the_records_of_the_runs_with_the_newest_rows_are_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    oldest = _fit(ds, 1)
    _ = _fit(ds, 2, counts=False)
    _ = _fit(ds, 3, counts=False)
    monkeypatch.setattr(last_run, "FIT_RUNS_READ", 2)

    assert _find(ds, _fitting(), None) == NoLastRun(
        "no earlier run among the 2 newest runs of this version"
    )

    monkeypatch.setattr(last_run, "FIT_RUNS_READ", 3)

    assert _found(ds, _fitting(), None).cost.execution_id == oldest

    # A fit applied to a further entry has a newer row than the runs after it.
    _row(ds, "fit-1", "seq_b")
    monkeypatch.setattr(last_run, "FIT_RUNS_READ", 1)

    assert _found(ds, _fitting(), None).cost.execution_id == oldest


@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize(
    ("recorded", "found"),
    [
        (
            '{"_frame_range": [null, null], '
            '"_definition": {"name": "d", "digest": "abc"}}',
            True,
        ),
        (
            '{"_frame_range": [null, null], '
            '"_definition": {"name": "d", "digest": "other"}}',
            False,
        ),
        ("{}", False),
        ("not json", False),
        (None, False),
    ],
    ids=["same", "other", "built-in", "unreadable", "missing"],
)
def test_a_run_of_a_definition_counts_by_its_recorded_digest(
    ds: Dataset, fits: bool, recorded: str | None, found: bool
) -> None:
    execution_id = _log(ds, 1, run_id="run-1", fit_seconds=2.0 if fits else 0.0)
    _record(ds, "run-1", execution_id)
    _write_params(ds, "run-1", recorded)
    search = RunSearch(
        storage=STORAGE,
        version=VERSION,
        fits=fits,
        definition="abc",
        rows_read=RowsRead(),
    )

    answer = _find(ds, search, None)

    assert isinstance(answer, LastRun) is found, answer


def test_the_rows_of_a_fit_are_given_for_its_own_stream_only(
    ds: Dataset,
) -> None:
    via = (FitSourceRef("templates", "upstream", "run", known=True),)
    cases: Sequence[tuple[str, FitSource, tuple[FitSourceRef, ...], int | None]] = (
        ("stream", "stream", (), 70),
        ("applied", "stream", via, None),
        ("templates", "artifacts", via, None),
        ("videos", "unknown", (), None),
    )
    for number, (storage, source, pinned, rows) in enumerate(cases, start=1):
        execution_id = _log(
            ds,
            number,
            storage=storage,
            fit_seconds=2.0,
            fit_input_rows=70,
            run_id="run",
        )
        _record(ds, "run", execution_id, storage=storage, source=source, via=pinned)
        for fits in (True, False):
            search = RunSearch(
                storage=storage,
                version=VERSION,
                fits=fits,
                definition=None,
                rows_read=RowsRead(),
            )
            assert _found(ds, search, None).rows == rows, (storage, fits)
    _ = _log(ds, 5, storage="unrecorded", fit_seconds=2.0, fit_input_rows=70)
    _ = _log(ds, 6, storage="applying", fit_input_rows=70)
    unrecorded = RunSearch(
        storage="unrecorded",
        version=VERSION,
        fits=False,
        definition=None,
        rows_read=RowsRead(),
    )
    applying = RunSearch(
        storage="applying",
        version=VERSION,
        fits=False,
        definition=None,
        rows_read=RowsRead(),
    )

    assert _found(ds, unrecorded, None).rows is None
    assert _found(ds, applying, None).rows == 100


# --- batches -------------------------------------------------------------


def _commit(ds: Dataset, result: Result) -> None:
    """Commit the rows of the attempt into the batch named in the environment."""
    batch = os.environ["MOSAIC_ROWS_BATCH"]
    assert result.execution_id
    ran = commit(ds, [result.execution_id], batch=batch)
    assert ran.outcome.status == "finished", ran.outcome


def test_one_task_of_an_array_is_marked_and_a_step_of_a_request_is_not(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    feature = _speed()
    search = _search(feature, SPEED_STORAGE)
    digest = params_identity_digest(feature.params)
    monkeypatch.setenv("MOSAIC_ROWS_BATCH", new_execution_id())
    task = _ran(ds, _speed(), overwrite=True)
    # The task writes its params.json when its batch is committed.
    assert _find(ds, search, digest) == NoLastRun(UNKNOWN_ROWS)
    _commit(ds, task)

    answer = _found(ds, search, digest)

    assert answer.cost.execution_id == task.execution_id
    assert answer.one_of_several

    step_id = new_execution_id()
    monkeypatch.setenv("MOSAIC_ROWS_BATCH", step_id)
    step = _ran(ds, _speed(), overwrite=True, execution_id=step_id)
    _commit(ds, step)

    answer = _found(ds, search, digest)

    assert answer.cost.execution_id == step_id
    assert not answer.one_of_several


# --- what is missing or broken -------------------------------------------


def test_a_broken_log_and_a_broken_record_are_passed_over(ds: Dataset) -> None:
    good = _fit(ds, 1)
    broken_log = _fit(ds, 2)
    log = run_log_path(ds.base_dir, broken_log)
    first = log.read_bytes().splitlines(keepends=True)[0]
    _ = log.write_bytes(first + b"\xff\x00{not json\n[1]\n")
    _ = _fit(ds, 3)
    _ = (feature_run_root(ds, STORAGE, "fit-3") / FIT_SCOPE_NAME).write_text("{")
    _ = _fit(ds, 4)
    _ = (feature_run_root(ds, STORAGE, "fit-4") / FIT_SCOPE_NAME).write_text("{}")
    _ = run_log_path(ds.base_dir, _id(5)).write_bytes(b"\xff not a log\n")
    undecodable = _fit(ds, 6)
    _ = (feature_run_root(ds, STORAGE, "fit-6") / FIT_SCOPE_NAME).write_bytes(b"\xff")

    for search in (_fitting(), _applying()):
        answer = _find(ds, search, None)
        assert isinstance(answer, LastRun), answer
        expected = good if search.fits else undecodable
        assert answer.cost.execution_id == expected
    assert _found(ds, _applying(), None).rows is None


@pytest.mark.parametrize("fits", [True, False])
def test_no_index_and_no_logs_give_no_earlier_run(ds: Dataset, fits: bool) -> None:
    search = RunSearch(
        storage=STORAGE,
        version=VERSION,
        fits=fits,
        definition=None,
        rows_read=RowsRead(),
    )

    assert _find(ds, search, "mine") == NoLastRun("no earlier run")


def test_an_index_that_cannot_be_read_gives_a_reason(ds: Dataset) -> None:
    path = feature_index_path(ds, STORAGE)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"run_id,version\n\xff\xfe,\xff\n")

    assert _find(ds, _fitting(), None) == NoLastRun("the feature index cannot be read")


def test_a_log_deleted_before_it_is_read_gives_no_earlier_run(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record(ds, "gone", _id(9))
    assert _find(ds, _fitting(), None) == NoLastRun("no earlier run")

    older = _log(ds, 1)
    newer = _log(ds, 2)

    def listing_then_deleting(
        run_dir: Path | str, *, limit: int, max_bytes: int
    ) -> list[FirstLine]:
        lines = read_first_lines(run_dir, limit=limit, max_bytes=max_bytes)
        run_log_path(ds.base_dir, newer).unlink()
        return lines

    monkeypatch.setattr(last_run, "read_first_lines", listing_then_deleting)

    assert _found(ds, _applying(), None).cost.execution_id == older

    newer = _log(ds, 2)
    monkeypatch.setattr(last_run, "LOGS_READ_PER_STORAGE", 1)

    assert _find(ds, _applying(), None) == NoLastRun(
        "no earlier run among the 1 logs read for this storage"
    )


# --- steps that share a storage ------------------------------------------


def _read_counter(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read: list[str] = []

    def counting(run_dir: Path | str, execution_id: str) -> RunRecordsRead:
        read.append(execution_id)
        return read_run_log(run_dir, execution_id)

    monkeypatch.setattr(last_run, "read_run_log", counting)
    return read


@pytest.mark.parametrize("asked", [("fit", "model"), ("model", "fit")])
def test_two_steps_of_one_storage_get_the_same_answer_in_either_order(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, asked: tuple[str, str]
) -> None:
    fits = [_fit(ds, number, digest="fitted") for number in range(1, 6)]
    model = _log(ds, 6, digest="applied", run_id="applied")
    read = _read_counter(monkeypatch)
    runs = LastRuns(ds, {"fit": _fitting(), "model": _applying()})
    digests = {"fit": "fitted", "model": "applied"}

    answers = {step: runs.find(step, digests[step]) for step in asked}

    fit, applied = answers["fit"], answers["model"]
    assert isinstance(fit, LastRun) and isinstance(applied, LastRun)
    assert fit.cost.execution_id == fits[-1]
    assert applied.cost.execution_id == model
    assert applied.same_params
    assert sorted(read) == sorted([*fits, model])


@pytest.mark.parametrize("asked", [("fit", "model"), ("model", "fit")])
def test_the_ten_reads_of_a_storage_go_to_the_earlier_step(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, asked: tuple[str, str]
) -> None:
    fits = [_fit(ds, number, counts=False) for number in range(1, 11)]
    _ = _log(ds, 11, run_id="applied")
    read = _read_counter(monkeypatch)
    runs = LastRuns(ds, {"fit": _fitting(), "model": _applying()})

    answers = {step: runs.find(step, None) for step in asked}

    assert answers["model"] == NoLastRun(NONE_AMONG_TEN)
    assert answers["fit"] == NoLastRun(NONE_AMONG_TEN)
    assert sorted(read) == fits


def test_a_step_asked_alone_has_the_answer_it_has_after_a_later_one(
    ds: Dataset,
) -> None:
    """A later step reads more logs, and they do not reach back to an earlier one."""
    _ = _fit(ds, 1)
    older_model = _log(ds, 2, digest="mine", run_id="applied")
    for number in range(3, 8):
        _ = _fit(ds, number)
    searches = {"first": _fitting(), "later": _applying()}
    alone = LastRuns(ds, searches).find("first", "mine")
    runs = LastRuns(ds, searches)
    later = runs.find("later", "mine")

    assert runs.find("first", "mine") == alone
    assert isinstance(alone, LastRun) and not alone.same_params
    assert isinstance(later, LastRun)
    assert later.cost.execution_id != older_model


# --- the rows a run read and how it merged them --------------------------

_FULL: Final = RowsRead()
_FRAMES: Final = RowsRead(frame_range=(0, 500))
_LATER_FRAMES: Final = RowsRead(frame_range=(500, None))
_TIMES: Final = RowsRead(time_range=TimeWindow(0.0, 30.0))
_OVERLAP: Final = RowsRead(overlap_frames=5)
_JOINED: Final = RowsRead(join=InputJoin())
_DROPPING: Final = RowsRead(join=InputJoin(extra="drop"))


def _document(read: RowsRead) -> dict[str, object]:
    """The keys that a run over *read* writes into its ``params.json``."""
    return {
        "_frame_range": list(read.frame_range),
        "_overlap_frames": read.overlap_frames,
        "_time_range": list(read.time_range),
        "_join": None if read.join is None else read.join.identity_dump(),
    }


@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize(
    ("ran", "asked"),
    [
        (_FRAMES, _FULL),
        (_FULL, _FRAMES),
        (_FRAMES, _LATER_FRAMES),
        (_TIMES, _FULL),
        (_FULL, _TIMES),
        (_OVERLAP, _FULL),
        (_FULL, _OVERLAP),
        (_JOINED, _FULL),
        (_FULL, _JOINED),
        (_DROPPING, _JOINED),
    ],
)
def test_a_run_over_other_rows_or_another_merge_is_not_an_earlier_run(
    ds: Dataset, fits: bool, ran: RowsRead, asked: RowsRead
) -> None:
    execution_id = _log(ds, 1, digest="same", run_id="run-1", fit_seconds=2.0)
    _record(ds, "run-1", execution_id)
    _write_params(ds, "run-1", _document(ran))
    search = _fitting(asked) if fits else _applying(asked)

    assert _find(ds, search, "same") == NoLastRun(OTHER_ROWS)


@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize("read", [_FULL, _FRAMES, _TIMES, _OVERLAP, _JOINED, _DROPPING])
def test_a_run_over_the_same_rows_and_merge_counts(
    ds: Dataset, fits: bool, read: RowsRead
) -> None:
    execution_id = _log(ds, 1, digest="same", run_id="run-1", fit_seconds=2.0)
    _record(ds, "run-1", execution_id)
    _write_params(ds, "run-1", _document(read))
    search = _fitting(read) if fits else _applying(read)

    answer = _found(ds, search, "same")

    assert answer.cost.execution_id == execution_id
    assert answer.same_params


def test_an_equal_run_is_taken_over_a_newer_one_over_other_rows(
    ds: Dataset,
) -> None:
    older = _log(ds, 1, digest="same", run_id="full")
    _ = _log(ds, 2, digest="same", run_id="part")
    _write_params(ds, "part", _document(_FRAMES))

    assert _found(ds, _applying(), "same").cost.execution_id == older


@pytest.mark.parametrize(
    ("document", "found"),
    [
        # Written before the time window, the overlap and the join were recorded.
        ({"_frame_range": [None, None]}, True),
        ({"_overlap_frames": 0}, False),
        ({"_frame_range": ["0", None]}, False),
        ({"_frame_range": [0]}, False),
        ("{}", False),
        ("not json", False),
        (None, False),
    ],
    ids=[
        "old",
        "no-frame-range",
        "text-bound",
        "one-bound",
        "empty",
        "unreadable",
        "missing",
    ],
)
def test_a_run_whose_frame_range_is_not_known_is_not_an_earlier_run(
    ds: Dataset, document: Mapping[str, object] | str | None, found: bool
) -> None:
    _ = _log(ds, 1, run_id="run-1")
    _write_params(ds, "run-1", document)

    answer = _find(ds, _applying(), None)

    if found:
        assert isinstance(answer, LastRun), answer
    else:
        assert answer == NoLastRun(UNKNOWN_ROWS)


def test_a_log_without_a_run_id_says_that_its_frames_are_not_known(
    ds: Dataset,
) -> None:
    _ = _log(ds, 1, run_id="")

    assert _find(ds, _applying(), None) == NoLastRun(UNKNOWN_ROWS)


def test_a_run_whose_folder_was_removed_says_that_its_frames_are_not_known(
    ds: Dataset,
) -> None:
    _ = _log(ds, 1, run_id="run-1")
    shutil.rmtree(feature_run_root(ds, STORAGE, "run-1"))

    assert _find(ds, _applying(), None) == NoLastRun(UNKNOWN_ROWS)


@pytest.mark.parametrize("newer", ["other-rows", "unknown"])
def test_other_rows_are_named_before_unknown_frames(ds: Dataset, newer: str) -> None:
    _ = _log(ds, 1, run_id="first")
    _ = _log(ds, 2, run_id="second")
    other, unknown = (
        ("second", "first") if newer == "other-rows" else ("first", "second")
    )
    _write_params(ds, other, _document(_FRAMES))
    _write_params(ds, unknown, None)

    assert _find(ds, _applying(), None) == NoLastRun(OTHER_ROWS)


def test_trials_that_use_up_the_reads_give_the_reason_of_the_reads(
    ds: Dataset,
) -> None:
    _ = _log(ds, 1, run_id="full")
    for number in range(2, 12):
        _ = _log(ds, number, run_id=f"part-{number}")
        _write_params(ds, f"part-{number}", _document(_FRAMES))

    assert _find(ds, _applying(), None) == NoLastRun(NONE_AMONG_TEN)


def test_the_params_of_a_run_are_read_once_and_only_for_a_log_that_is_read(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in (1, 2, 3):
        _ = _log(ds, number, run_id=f"run-{number}", cache_hit=number == 3)
    read: list[str] = []

    def counting(run_root: Path) -> RunParamsRead:
        read.append(run_root.name)
        return read_run_params(run_root)

    monkeypatch.setattr(last_run, "read_run_params", counting)
    runs = LastRuns(ds, {"first": _applying(), "second": _applying()})

    for step in ("first", "second"):
        _ = runs.find(step, None)

    assert sorted(read) == ["run-1", "run-2"]
