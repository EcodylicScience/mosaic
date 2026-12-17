"""A run's and a variant's ``params.json`` go through the generation that commits them.

In attempt mode a worker records the document of a feature run (``feature_params``) or
the arguments of a tracks variant (``variant_params``), and the commit merges the
records of a run or a variant into one file, written as a sidecar of the generation
it commits to the index. In shared mode the same two writes are one ``write_index_file``
call that returns no frame: an untracked index gets the file under its lock, and a
tracked one a generation whose base equals its digest. An index that was absent stays
absent, and one that exists keeps its bytes and its modification time.
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.core.pipeline import generations, index_commit
from mosaic.core.pipeline.commit import UncommittedRows, refuse_uncommitted_rows
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    IndexGenerationStale,
    commit_generation,
    content_digest,
    generation_directory,
    named_rows_files,
    sidecars_over,
    verified_index_read,
)
from mosaic.core.pipeline.index import FeatureIndexRow
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    DirectIndexWriteRefused,
    IndexBuild,
    forget_pending,
    read_index_frame,
    records_before_job,
    write_index_file,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.reconcile_moves import MoveRecord, write_move_record
from mosaic.core.pipeline.rows_file import (
    FeatureParams,
    VariantCorrection,
    VariantParams,
)
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.sidecar_rules import SIDECAR_RULES
from mosaic.core.pipeline.tracks_identity import write_tracks_variant
from mosaic.core.pipeline.tracks_index import TracksIndexRow
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE, OsView
from mosaic.core.scope import Scope
from mosaic.tracking.common.mint import MintedRun, mint_tracker_run
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    PlainFeature,
    SteppedClock,
    add_track_sequences,
    commit,
    commit_over,
    copy_dataset,
    execution_id,
    kill_at,
    key_append,
    Killed,
    RecordingView,
    make_dataset,
    recorded_mutations,
    records_of,
    track_index,
    write_attempt,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

LIMIT: Final = 30.0
INDEX: Final = INDEX_NAME
RUN: Final = "r1"
PARAMS: Final = f"features/speed/{RUN}/params.json"
TRACKS_INDEX: Final = "tracks/index.csv"
VARIANT: Final = "trex.1-abc"
VARIANT_PARAMS: Final = f"tracks/{VARIANT}/params.json"

type Entry = tuple[str, str]


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a visibility limit that a stepped clock passes in a few sleeps."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    made = make_dataset(tmp_path)
    (made.base_dir / PARAMS).parent.mkdir(parents=True)
    (made.base_dir / VARIANT_PARAMS).parent.mkdir(parents=True)
    return made


def _document(
    execution: str, *asked: Entry, asked_all: bool = False
) -> dict[str, object]:
    """The ``params.json`` document of one invocation that asked for *asked*."""
    return {
        "_params": {},
        "_execution_id": execution,
        "_scope": {
            "entries": [list(entry) for entry in asked],
            "asked": [list(entry) for entry in sorted(asked)],
            "asked_all": asked_all,
        },
    }


def _bytes(document: dict[str, object]) -> bytes:
    return json.dumps(document, indent=2).encode("utf-8")


def _params(execution: str, *asked: Entry, asked_all: bool = False) -> FeatureParams:
    return FeatureParams(INDEX, RUN, _document(execution, *asked, asked_all=asked_all))


def _variant(models: str, observed: str = "x") -> VariantParams:
    return VariantParams(
        TRACKS_INDEX.rpartition("/")[0],
        VARIANT,
        "trex",
        "1",
        {"a": 1},
        {"models": models, "x": observed},
    )


def _generations(ds: Dataset, index: str = INDEX) -> list[dict[str, object]]:
    return records_of(ds.base_dir, ds.base_dir / index)


def _sidecars(record: dict[str, object]) -> dict[str, str]:
    named = record["sidecars"]
    assert is_str_mapping(named)
    return {name: str(digest) for name, digest in named.items()}


def _variant_oracle(path: Path, *models: tuple[str, str]) -> bytes:
    """The ``params.json`` that shared-mode writes leave for the same variant records."""
    tracks = path / "tracks"
    tracks.mkdir(parents=True)
    for names, observed in models:
        _ = write_tracks_variant(
            tracks, VARIANT, "trex", "1", {"a": 1}, {"models": names, "x": observed}
        )
    return (tracks / VARIANT / "params.json").read_bytes()


# --- The merge of a run's records ---------------------------------------------------------


def test_the_asked_scope_of_three_shards_is_a_union_and_the_rest_comes_from_the_last(
    ds: Dataset,
) -> None:
    written = [
        write_attempt(
            ds.base_dir,
            BATCH,
            execution_id(number),
            [_params(f"e{number}", ("g", name), asked_all=number == 2)],
        )
        for number, name in ((1, "a"), (2, "b"), (3, "c"))
    ]

    ran = commit(ds, written)

    assert ran.outcome.status == "finished"
    expected = _document("e3", ("g", "c"))
    scope = expected["_scope"]
    assert isinstance(scope, dict)
    scope["asked"] = [["g", "a"], ["g", "b"], ["g", "c"]]
    scope["asked_all"] = True
    assert (ds.base_dir / PARAMS).read_bytes() == _bytes(expected)


def test_a_commit_merges_its_records_over_the_file_a_run_left(ds: Dataset) -> None:
    (ds.base_dir / PARAMS).write_bytes(_bytes(_document("e0", ("g", "z"))))
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )

    _ = commit(ds, [written])

    merged = json.loads((ds.base_dir / PARAMS).read_bytes())
    assert merged["_scope"]["asked"] == [["g", "a"], ["g", "z"]]
    assert merged["_execution_id"] == "e1"


@pytest.mark.parametrize("left", [b"{not json", b"[1, 2]", b""])
def test_a_file_that_does_not_read_adds_nothing_to_the_asked_scope(
    ds: Dataset, left: bytes
) -> None:
    (ds.base_dir / PARAMS).write_bytes(left)
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )

    _ = commit(ds, [written])

    merged = json.loads((ds.base_dir / PARAMS).read_bytes())
    assert merged["_scope"]["asked"] == [["g", "a"]]


def test_the_variant_models_of_three_shards_are_a_union_in_commit_order(
    ds: Dataset, tmp_path: Path
) -> None:
    runs = (("m1", "1"), ("m2,m1", "2"), ("m3", "3"))
    written = [
        write_attempt(
            ds.base_dir, BATCH, execution_id(number), [_variant(models, observed)]
        )
        for number, (models, observed) in enumerate(runs, start=1)
    ]

    _ = commit(ds, written)

    expected = _variant_oracle(tmp_path / "oracle", *runs)
    assert (ds.base_dir / VARIANT_PARAMS).read_bytes() == expected
    assert json.loads(expected)["observed"]["models"] == "m1,m2,m3"


def test_the_generation_names_the_digest_of_the_file_it_wrote(ds: Dataset) -> None:
    written = [
        write_attempt(ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))])
    ]

    _ = commit(ds, written)

    record = _generations(ds)[-1]
    assert _sidecars(record) == {
        PARAMS: content_digest((ds.base_dir / PARAMS).read_bytes())
    }
    assert record["base"] == record["digest"]


def test_params_alone_commit_without_creating_the_index(ds: Dataset) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert not (ds.base_dir / INDEX).exists()
    assert (ds.base_dir / PARAMS).exists()


def test_rows_and_params_of_one_attempt_are_one_generation(ds: Dataset) -> None:
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [key_append(INDEX, "a"), _params("e1", ("g", "a"))],
    )

    _ = commit(ds, [written])

    assert [record["generation"] for record in _generations(ds)] == [0, 1]
    assert _sidecars(_generations(ds)[-1]) == {
        PARAMS: content_digest((ds.base_dir / PARAMS).read_bytes())
    }
    assert read_index_frame(ds.base_dir / INDEX)["key"].tolist() == ["a"]


# --- The rows file of a record that changes no row ------------------------------------------


def test_a_rows_file_of_params_alone_is_uncommitted_until_a_generation_names_it(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )

    with pytest.raises(UncommittedRows):
        refuse_uncommitted_rows(ds.base_dir)

    _ = commit(ds, [written])

    refuse_uncommitted_rows(ds.base_dir)
    assert written.relative in (
        named_rows_files(OS_VIEW, ds.base_dir, ds.base_dir / INDEX) or frozenset()
    )


def test_a_variant_rows_file_of_params_alone_is_named_by_the_tracks_index(
    ds: Dataset,
) -> None:
    written = write_attempt(ds.base_dir, BATCH, execution_id(1), [_variant("m1")])

    with pytest.raises(UncommittedRows):
        refuse_uncommitted_rows(ds.base_dir)

    _ = commit(ds, [written])

    refuse_uncommitted_rows(ds.base_dir)
    assert written.relative in (
        named_rows_files(OS_VIEW, ds.base_dir, ds.base_dir / TRACKS_INDEX)
        or frozenset()
    )


# --- A commit that stops after its record ---------------------------------------------------


def test_a_commit_killed_before_it_writes_the_file_is_completed_by_the_resume(
    ds: Dataset, tmp_path: Path
) -> None:
    written = [
        write_attempt(ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]),
        write_attempt(ds.base_dir, BATCH, execution_id(2), [_params("e2", ("g", "b"))]),
    ]

    with pytest.raises(Killed):
        _ = commit(ds, written, hook=kill_at("rename", "params.json"))

    assert not (ds.base_dir / PARAMS).exists()
    assert [record["generation"] for record in _generations(ds)] == [0, 1]
    resumed = commit(ds, written)

    assert resumed.outcome.status == "finished"
    expected = _document("e2", ("g", "b"))
    scope = expected["_scope"]
    assert isinstance(scope, dict)
    scope["asked"] = [["g", "a"], ["g", "b"]]
    assert (ds.base_dir / PARAMS).read_bytes() == _bytes(expected)
    assert [record["generation"] for record in _generations(ds)] == [0, 1]


def test_a_variant_commit_killed_before_it_writes_the_file_is_completed_by_the_resume(
    ds: Dataset, tmp_path: Path
) -> None:
    runs = (("m1", "1"), ("m2", "2"))
    written = [
        write_attempt(
            ds.base_dir, BATCH, execution_id(number), [_variant(models, observed)]
        )
        for number, (models, observed) in enumerate(runs, start=1)
    ]

    with pytest.raises(Killed):
        _ = commit(ds, written, hook=kill_at("rename", "params.json"))

    _ = commit(ds, written)

    assert (ds.base_dir / VARIANT_PARAMS).read_bytes() == _variant_oracle(
        tmp_path / "oracle", *runs
    )


# --- A sidecar is read against the newest record that names it -----------------------------


def test_a_reader_checks_a_sidecar_against_the_newest_record_naming_it(
    ds: Dataset,
) -> None:
    first = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )
    _ = commit(ds, [first])
    older = (ds.base_dir / PARAMS).read_bytes()
    second = write_attempt(
        ds.base_dir, "array-2", execution_id(2), [_params("e2", ("g", "b"))]
    )
    _ = commit(ds, [second], batch="array-2")
    path = ds.base_dir / PARAMS
    newer = path.read_bytes()
    assert older != newer
    index = ds.base_dir / INDEX

    def read() -> pd.DataFrame:
        clock = SteppedClock()
        return verified_index_read(
            OS_VIEW,
            ds.base_dir,
            index,
            sidecars=[path],
            clock=clock,
            sleep=clock.sleep,
        )

    _ = read()
    _ = path.write_bytes(older)
    with pytest.raises(IndexGenerationStale):
        _ = read()
    _ = path.write_bytes(newer)
    _ = read()


# --- A shared-mode write -------------------------------------------------------------------


def _write_params(
    ds: Dataset, document: dict[str, object], *, index: str = INDEX
) -> None:
    write_index_file(
        ds.base_dir / index,
        lambda _base: IndexBuild(
            None, None, mutations=[FeatureParams(index, RUN, document)]
        ),
    )


def test_a_params_write_on_an_untracked_index_writes_the_file_and_nothing_else(
    ds: Dataset,
) -> None:
    _write_params(ds, _document("e1", ("g", "a")))

    assert (ds.base_dir / PARAMS).read_bytes() == _bytes(_document("e1", ("g", "a")))
    assert not (ds.base_dir / INDEX).exists()
    assert not (ds.base_dir / ".mosaic" / "index-generations").exists()


def test_a_params_write_on_an_untracked_index_merges_over_the_file(ds: Dataset) -> None:
    _write_params(ds, _document("e1", ("g", "a")))
    _write_params(ds, _document("e2", ("g", "b"), asked_all=True))

    merged = json.loads((ds.base_dir / PARAMS).read_bytes())
    assert merged["_scope"]["asked"] == [["g", "a"], ["g", "b"]]
    assert merged["_scope"]["asked_all"] is True
    assert merged["_execution_id"] == "e2"


class _FailsOnB(PlainFeature):
    """The plain feature, failing on sequence ``b`` so that its run writes no row."""

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if str(df["sequence"].iloc[0]) == "b":
            msg = "apply failed on purpose"
            raise RuntimeError(msg)
        return super().apply(df)


def test_a_second_run_that_writes_only_params_leaves_the_bytes_and_time_of_an_index(
    tmp_path: Path,
) -> None:
    made = make_dataset(tmp_path / "d")
    add_track_sequences(made, ("g", "a"), ("g", "b"))
    made.run_feature(PlainFeature(), scope=Scope(entries=[("g", "a")]))
    (index,) = sorted((made.base_dir / "features").rglob("index.csv"))
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    time.sleep(0.01)

    with pytest.raises(AllEntriesFailed):
        made.run_feature(_FailsOnB(), scope=Scope(entries=[("g", "b")]))

    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    asked = json.loads(_only_params(made).read_bytes())["_scope"]["asked"]
    assert asked == [["g", "a"], ["g", "b"]]


def test_a_params_write_on_a_tracked_index_commits_a_generation_that_names_the_file(
    ds: Dataset,
) -> None:
    index = ds.base_dir / INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    numbers = len(_generations(ds))
    time.sleep(0.01)

    _write_params(ds, _document("e1", ("g", "a")))

    record = _generations(ds)[-1]
    assert len(_generations(ds)) == numbers + 1
    assert record["base"] == record["digest"]
    assert _sidecars(record) == {
        PARAMS: content_digest((ds.base_dir / PARAMS).read_bytes())
    }
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW,
        ds.base_dir,
        index,
        sidecars=[ds.base_dir / PARAMS],
        clock=clock,
        sleep=clock.sleep,
    )


def test_a_params_write_on_a_tracked_index_that_is_absent_creates_no_index(
    ds: Dataset,
) -> None:
    written = write_attempt(
        ds.base_dir, BATCH, execution_id(1), [_params("e1", ("g", "a"))]
    )
    _ = commit(ds, [written])
    index = ds.base_dir / INDEX
    assert not index.exists()
    numbers = len(_generations(ds))

    _write_params(ds, _document("e2", ("g", "b")))

    assert not index.exists()
    assert len(_generations(ds)) == numbers + 1
    merged = json.loads((ds.base_dir / PARAMS).read_bytes())
    assert merged["_scope"]["asked"] == [["g", "a"], ["g", "b"]]


def test_the_params_write_of_a_tracked_index_is_recorded_in_the_direct_rows_file(
    ds: Dataset,
) -> None:
    index = ds.base_dir / INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)

    _write_params(ds, _document("e1", ("g", "a")))

    record = _generations(ds)[-1]
    applied = record["applied"]
    assert is_object_list(applied) and applied
    first = applied[0]
    assert is_str_mapping(first)
    assert str(first["file"]).startswith(".mosaic/rows/direct/")


# --- A feature run, in each mode ----------------------------------------------------------


def _normalized(path: Path) -> dict[str, object]:
    """The document of a ``params.json`` without the fields that name the attempt."""
    document = json.loads(path.read_bytes())
    for name in ("_execution_id", "_mosaic_version"):
        document.pop(name)
    return document


def _only_params(ds: Dataset) -> Path:
    (found,) = sorted((ds.base_dir / "features").rglob("params.json"))
    return found


def _attempt_ids(ds: Dataset) -> list[str]:
    return sorted(
        path.stem for path in (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")
    )


def test_a_feature_run_in_attempt_mode_records_its_document_and_commits_the_file_a_shared_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_dataset(tmp_path / "base")
    add_track_sequences(base, ("g", "a"), ("g", "b"))
    shared = copy_dataset(base, tmp_path / "shared")
    attempt = copy_dataset(base, tmp_path / "attempt")
    shared.run_feature(PlainFeature(), scope=Scope(entries=[("g", "a")]))
    shared.run_feature(PlainFeature(), scope=Scope(entries=[("g", "b")]))
    forget_pending()
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    attempt.run_feature(PlainFeature(), scope=Scope(entries=[("g", "a")]))

    assert not list((attempt.base_dir / "features").rglob("params.json"))
    assert not list((attempt.base_dir / "features").rglob("index.csv"))
    assert any(
        isinstance(record, FeatureParams)
        for record in recorded_mutations(attempt.base_dir, BATCH)
    )
    ids = _attempt_ids(attempt)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    assert commit(attempt, ids).outcome.status == "finished"
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-2")
    attempt.run_feature(PlainFeature(), scope=Scope(entries=[("g", "b")]))
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    later = [name for name in _attempt_ids(attempt) if name not in ids]
    assert commit(attempt, later, batch="array-2").outcome.status == "finished"

    assert _normalized(_only_params(attempt)) == _normalized(_only_params(shared))


def test_a_first_shared_feature_run_ends_with_a_headed_feature_index(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))

    ds.run_feature(PlainFeature())

    (index,) = sorted((ds.base_dir / "features").rglob("index.csv"))
    frame = pd.read_csv(index)
    assert list(frame.columns) == list(FeatureIndexRow.__dataclass_fields__)
    assert len(frame) == 1


def test_a_shared_feature_run_on_a_tracked_index_commits_a_generation_naming_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))
    ds.run_feature(PlainFeature(), scope=Scope(entries=[("g", "a")]))
    (index,) = sorted((ds.base_dir / "features").rglob("index.csv"))
    track_index(ds.base_dir, index)
    name = index.relative_to(ds.base_dir).as_posix()

    ds.run_feature(PlainFeature(), scope=Scope(entries=[("g", "b")]))

    (params,) = sorted((ds.base_dir / "features").rglob("params.json"))
    relative = params.relative_to(ds.base_dir).as_posix()
    named = [
        record for record in _generations(ds, name) if relative in _sidecars(record)
    ]
    assert named
    assert _sidecars(named[-1])[relative] == content_digest(params.read_bytes())
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW,
        ds.base_dir,
        index,
        sidecars=[params],
        clock=clock,
        sleep=clock.sleep,
    )
    assert json.loads(params.read_bytes())["_scope"]["asked"] == [
        ["g", "a"],
        ["g", "b"],
    ]


# --- A tracks variant ----------------------------------------------------------------------


def test_a_variant_write_before_any_tracks_index_exists_creates_none(
    tmp_path: Path,
) -> None:
    tracks = tmp_path / "tracks"

    path = write_tracks_variant(tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m"})

    assert path.read_bytes()
    assert not (tracks / "index.csv").exists()


def test_a_variant_write_on_an_untracked_index_gives_the_bytes_of_the_record(
    tmp_path: Path,
) -> None:
    tracks = tmp_path / "tracks"

    path = write_tracks_variant(tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m"})

    assert path.read_bytes() == _bytes(
        {
            "identity_scheme": "2",
            "op": "trex",
            "version": "1",
            "params": {"a": 1},
            "observed": {"models": "m"},
        }
    )


def test_a_variant_write_on_a_tracked_index_commits_a_generation_naming_the_file(
    ds: Dataset,
) -> None:
    index = ds.base_dir / TRACKS_INDEX
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)

    path = write_tracks_variant(
        ds.base_dir / "tracks", VARIANT, "trex", "1", {"a": 1}, {"models": "m1"}
    )
    _ = write_tracks_variant(
        ds.base_dir / "tracks", VARIANT, "trex", "1", {"a": 1}, {"models": "m2"}
    )

    record = _generations(ds, TRACKS_INDEX)[-1]
    assert record["base"] == record["digest"]
    assert _sidecars(record) == {VARIANT_PARAMS: content_digest(path.read_bytes())}
    assert json.loads(path.read_bytes())["observed"]["models"] == "m1,m2"
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW,
        ds.base_dir,
        index,
        sidecars=[path],
        clock=clock,
        sleep=clock.sleep,
    )


def test_a_variant_write_in_attempt_mode_makes_its_folder_and_writes_no_file(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    tracks = ds.base_dir / "tracks"
    (ds.base_dir / VARIANT_PARAMS).parent.rmdir()
    with job_context(ds, kind="feature", target="variants"):
        _ = write_tracks_variant(
            tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m1"}
        )

    (recorded,) = [
        record
        for record in recorded_mutations(ds.base_dir, BATCH)
        if isinstance(record, VariantParams)
    ]
    assert recorded == VariantParams(
        "tracks", VARIANT, "trex", "1", {"a": 1}, {"models": "m1"}
    )
    assert (tracks / VARIANT).is_dir()
    assert not (tracks / VARIANT / "params.json").exists()
    assert not (tracks / "index.csv").exists()


# --- A variant's correction ---------------------------------------------------------------


def _variant_document(**extra: object) -> dict[str, object]:
    return {
        "identity_scheme": "2",
        "op": "convert-trex_npz",
        "version": "1",
        "params": {"a": 1},
        **extra,
        "observed": {"x": "y"},
    }


def _correction(revision: int = 2) -> VariantCorrection:
    return VariantCorrection("tracks", VARIANT, revision)


def _variant_params() -> VariantParams:
    return VariantParams(
        "tracks", VARIANT, "convert-trex_npz", "1", {"a": 1}, {"x": "y"}
    )


def test_a_correction_record_is_a_sidecar_record_of_the_variants_params_file() -> None:
    rule = SIDECAR_RULES[VariantCorrection]

    assert rule.path_of(_correction()) == VARIANT_PARAMS
    assert rule.path_of(_variant_params()) == VARIANT_PARAMS


def test_a_correction_record_sets_the_correction_key_and_keeps_every_other_key() -> (
    None
):
    current = json.dumps(
        {**_variant_document(), "kept": {"anything": [1, 2]}}, indent=2
    ).encode()

    merged = SIDECAR_RULES[VariantCorrection].merge(current, [_correction(3)])

    document = json.loads(merged)
    assert document["correction"] == 3
    assert document["kept"] == {"anything": [1, 2]}
    assert document["params"] == {"a": 1}
    assert document["observed"] == {"x": "y"}
    assert document["op"] == "convert-trex_npz"


def test_a_correction_record_replaces_a_correction_the_file_holds() -> None:
    current = json.dumps(_variant_document(correction=1), indent=2).encode()

    merged = SIDECAR_RULES[VariantCorrection].merge(current, [_correction(4)])

    assert json.loads(merged)["correction"] == 4


def test_a_correction_record_merged_again_over_its_own_result_changes_nothing() -> None:
    rule = SIDECAR_RULES[VariantCorrection]
    once = rule.merge(json.dumps(_variant_document()).encode(), [_correction()])

    assert rule.merge(once, [_correction()]) == once


def test_a_correction_record_over_no_file_is_refused() -> None:
    with pytest.raises(ValueError, match="no document"):
        SIDECAR_RULES[VariantCorrection].merge(None, [_correction()])


def test_a_params_record_keeps_the_correction_the_file_holds() -> None:
    current = json.dumps(_variant_document(correction=2), indent=2).encode()

    merged = SIDECAR_RULES[VariantParams].merge(current, [_variant_params()])

    assert json.loads(merged)["correction"] == 2
    assert merged == current


def test_a_params_record_and_a_correction_record_of_one_group_merge_in_order() -> None:
    records = [_variant_params(), _correction()]

    forward = SIDECAR_RULES[VariantParams].merge(None, records)
    first_key_is_params = SIDECAR_RULES[VariantCorrection].merge(None, records)

    assert json.loads(forward)["correction"] == 2
    assert forward == first_key_is_params
    assert list(json.loads(forward)) == [
        "identity_scheme",
        "op",
        "version",
        "params",
        "correction",
        "observed",
    ]


def test_an_uncorrected_variant_write_leaves_no_correction_key(tmp_path: Path) -> None:
    tracks = tmp_path / "tracks"

    path = write_tracks_variant(tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m"})

    assert "correction" not in json.loads(path.read_bytes())


def test_a_corrected_variant_write_on_an_untracked_index_holds_the_correction(
    tmp_path: Path,
) -> None:
    tracks = tmp_path / "tracks"

    path = write_tracks_variant(
        tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m"}, correction=2
    )

    assert path.read_bytes() == _bytes(
        {
            "identity_scheme": "2",
            "op": "trex",
            "version": "1",
            "params": {"a": 1},
            "correction": 2,
            "observed": {"models": "m"},
        }
    )


def test_a_rewrite_of_a_corrected_variant_keeps_its_correction(tmp_path: Path) -> None:
    tracks = tmp_path / "tracks"
    path = write_tracks_variant(
        tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m1"}, correction=2
    )

    again = write_tracks_variant(
        tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m2"}
    )

    assert again == path
    document = json.loads(path.read_bytes())
    assert document["correction"] == 2
    assert document["observed"]["models"] == "m1,m2"


def test_a_corrected_variant_write_on_a_tracked_index_commits_the_file_with_its_correction(
    ds: Dataset,
) -> None:
    index = _tracked_tracks_index(ds)

    path = write_tracks_variant(
        ds.base_dir / "tracks", VARIANT, "trex", "1", {"a": 1}, correction=2
    )

    record = _generations(ds, TRACKS_INDEX)[-1]
    assert json.loads(path.read_bytes())["correction"] == 2
    assert _sidecars(record) == {VARIANT_PARAMS: content_digest(path.read_bytes())}
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW, ds.base_dir, index, sidecars=[path], clock=clock, sleep=clock.sleep
    )


# --- A tracker names its variant before it opens its attempt ------------------------------


def _tracked_tracks_index(ds: Dataset) -> Path:
    index = ds.base_dir / TRACKS_INDEX
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)
    return index


def _mint(ds: Dataset, models: str, knob: int = 1) -> MintedRun:
    """The first step of a tracker: name the variant, with the models it ran."""
    return mint_tracker_run(
        ds,
        kind="trex",
        version="1",
        settings={"a": knob},
        observed={"models": models},
    )


def _shard(ds: Dataset, minted: MintedRun | None = None) -> None:
    """The attempt that a tracker opens after it has named its variant."""
    with job_context(
        ds,
        kind="trex",
        target="shard",
        records_before=() if minted is None else minted.records_before,
    ):
        pass


def _variant_records(ds: Dataset) -> list[VariantParams]:
    return [
        record
        for record in recorded_mutations(ds.base_dir, BATCH)
        if isinstance(record, VariantParams)
    ]


def _variant_file(ds: Dataset, minted: MintedRun) -> Path:
    return ds.base_dir / "tracks" / minted.tracks_variant / "params.json"


def test_the_tracker_sequence_in_attempt_mode_writes_nothing_before_the_commit_and_commits_the_union(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    before = _generations(ds, TRACKS_INDEX)

    for models in ("m1", "m2"):
        minted = _mint(ds, models)
        _shard(ds, minted)

    path = _variant_file(ds, minted)
    assert _generations(ds, TRACKS_INDEX) == before
    assert not path.exists()
    assert (
        len(
            [
                r
                for r in recorded_mutations(ds.base_dir, BATCH)
                if isinstance(r, VariantParams)
            ]
        )
        == 2
    )
    ids = _attempt_ids(ds)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    assert commit(ds, ids).outcome.status == "finished"

    assert json.loads(path.read_bytes())["observed"]["models"] == "m1,m2"
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW, ds.base_dir, index, sidecars=[path], clock=clock, sleep=clock.sleep
    )


def test_a_variant_with_a_record_and_no_table_gets_its_file_from_the_commit(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    minted = _mint(ds, "m1")
    _shard(ds, minted)

    path = _variant_file(ds, minted)
    assert path.parent.is_dir()
    assert not path.exists()
    ids = _attempt_ids(ds)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    assert commit(ds, ids).outcome.status == "finished"

    assert path.is_file()
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW, ds.base_dir, index, sidecars=[path], clock=clock, sleep=clock.sleep
    )


def test_a_tracker_that_opens_no_job_after_naming_its_variant_leaves_nothing_for_a_later_job(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    before = _generations(ds, TRACKS_INDEX)

    minted = _mint(ds, "m1")

    assert [type(record) for record in minted.records_before] == [VariantParams]
    assert _generations(ds, TRACKS_INDEX) == before
    assert not _variant_file(ds, minted).exists()
    assert not list((ds.base_dir / ".mosaic" / "rows").rglob("*.jsonl"))
    with job_context(ds, kind="feature", target="speed"):
        pass
    assert not _variant_records(ds)


def test_the_variant_records_of_two_threads_each_reach_the_job_of_their_own_tracker(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    arrived = threading.Barrier(2)

    def mint_on_a_thread(knob: int) -> MintedRun:
        _ = arrived.wait(timeout=30)
        return _mint(ds, f"m{knob}", knob)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(mint_on_a_thread, knob) for knob in (1, 2)]
        minted = [first.result(), second.result()]

    assert minted[0].tracks_variant != minted[1].tracks_variant
    for own in minted:
        _shard(ds, own)
    _shard(ds)

    assert [record.run_id for record in _variant_records(ds)] == [
        own.tracks_variant for own in minted
    ]


def test_a_rows_record_cannot_be_handed_to_a_job(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    with pytest.raises(DirectIndexWriteRefused):
        with job_context(
            ds,
            kind="trex",
            target="shard",
            records_before=[key_append(INDEX, "b")],
        ):
            pass

    assert not recorded_mutations(ds.base_dir, BATCH)
    assert not list((ds.base_dir / ".mosaic" / "runs").rglob("*.jsonl"))


def test_a_record_handed_to_a_job_outside_attempt_mode_is_refused(ds: Dataset) -> None:
    held = VariantParams(
        tracks_root="tracks",
        run_id=VARIANT,
        operation="trex",
        version="1",
        params_identity={"a": 1},
        observed=None,
    )

    with pytest.raises(ValueError, match=ROWS_BATCH_VARIABLE):
        with job_context(ds, kind="trex", target="shard", records_before=[held]):
            pass


def test_a_process_with_no_recorder_and_nothing_handed_over_is_refused(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    before = _generations(ds, TRACKS_INDEX)

    with pytest.raises(DirectIndexWriteRefused):
        _ = write_tracks_variant(
            ds.base_dir / "tracks", VARIANT, "trex", "1", {"a": 1}, {"models": "m"}
        )
    with pytest.raises(DirectIndexWriteRefused):
        _write_params(ds, _document("e1", ("g", "a")))

    assert _generations(ds, TRACKS_INDEX) == before
    assert not (ds.base_dir / VARIANT_PARAMS).exists()
    assert not (ds.base_dir / PARAMS).exists()


def test_only_a_sidecar_record_can_wait_for_the_job_of_a_process(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _tracked_tracks_index(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    index = ds.base_dir / INDEX

    with records_before_job(ds.base_dir) as held:
        with pytest.raises(DirectIndexWriteRefused):
            write_index_file(
                index,
                lambda base: IndexBuild(
                    base.copy(), None, mutations=[key_append(INDEX, "b")]
                ),
            )
        with pytest.raises(DirectIndexWriteRefused):
            write_index_file(
                index,
                lambda _base: IndexBuild(
                    None, None, mutations=[key_append(INDEX, "b")]
                ),
            )
        with pytest.raises(DirectIndexWriteRefused):
            write_index_file(index, lambda _base: IndexBuild(None, None))

    assert held == []
    _shard(ds)
    assert not recorded_mutations(ds.base_dir, BATCH)


def test_a_record_reaches_the_job_it_is_handed_to_and_no_other(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = _tracked_tracks_index(ds)
    elsewhere = make_dataset(tmp_path / "elsewhere")
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    minted = _mint(ds, "m1")
    _shard(ds)
    _shard(elsewhere)
    assert not recorded_mutations(elsewhere.base_dir, BATCH)
    assert not _variant_records(ds)
    _shard(ds, minted)
    _shard(ds)

    assert [record.run_id for record in _variant_records(ds)] == [minted.tracks_variant]


def test_a_replay_of_a_shared_runs_generation_keeps_what_every_run_asked(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = ds.base_dir / INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)
    _write_params(ds, _document("e1", ("g", "a")))
    dying = RecordingView(OS_VIEW)
    dying.hook = kill_at("rename", "params.json")
    monkeypatch.setattr(index_commit, "OS_VIEW", dying)
    with pytest.raises(Killed):
        _write_params(ds, _document("e2", ("g", "b"), asked_all=True))
    monkeypatch.setattr(index_commit, "OS_VIEW", OS_VIEW)
    assert json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]["asked"] == [
        ["g", "a"]
    ]

    clock = SteppedClock()
    _ = commit_over(
        OsView(),
        ds.base_dir,
        index,
        lambda base: GenerationBuild(base.copy(), None),
        clock,
        rules=SIDECAR_RULES,
        wall_clock=lambda: datetime.now(UTC) + timedelta(hours=1),
    )

    scope = json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]
    assert scope["asked"] == [["g", "a"], ["g", "b"]]
    assert scope["asked_all"] is True
    clock = SteppedClock()
    _ = verified_index_read(
        OS_VIEW,
        ds.base_dir,
        index,
        sidecars=[ds.base_dir / PARAMS],
        clock=clock,
        sleep=clock.sleep,
    )


def test_a_shared_write_repairs_the_generation_of_a_killed_shared_run_with_its_rules(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = ds.base_dir / INDEX
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"key\na\n")
    track_index(ds.base_dir, index)
    _write_params(ds, _document("e1", ("g", "a")))
    dying = RecordingView(OS_VIEW)
    dying.hook = kill_at("rename", "params.json")
    monkeypatch.setattr(index_commit, "OS_VIEW", dying)
    with pytest.raises(Killed):
        _write_params(ds, _document("e2", ("g", "b")))
    monkeypatch.setattr(index_commit, "OS_VIEW", OS_VIEW)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.05")
    monkeypatch.setattr(generations, "LIVENESS_INTERVAL_SECONDS", 0.0)

    _write_params(ds, _document("e3", ("g", "c")))

    asked = json.loads((ds.base_dir / PARAMS).read_bytes())["_scope"]["asked"]
    assert asked == [["g", "a"], ["g", "b"], ["g", "c"]]


def test_no_sidecar_rules_are_assumed_by_a_writer_that_names_none() -> None:
    for function in (commit_generation, sidecars_over):
        rules = inspect.signature(function).parameters["rules"]
        assert rules.default is inspect.Parameter.empty, function.__name__


# --- A cleanup and a relocation: the folder follows the index ------------------------------


def _seeded_index(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    """Write *path* as an index of *rows*, with a blank cell where a row gives none."""
    frame = pd.DataFrame(
        [{name: row.get(name, "") for name in columns} for row in rows]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(frame.to_csv(index=False))


def _feature_rows(*run_ids: str) -> list[dict[str, str]]:
    return [
        {"run_id": run_id, "abs_path": f"features/speed/{run_id}/x.parquet"}
        for run_id in run_ids
    ]


def _clean_pipeline(monkeypatch: pytest.MonkeyPatch, kept: str) -> Pipeline:
    """A pipeline of one step on the storage ``speed`` whose current run is *kept*."""
    pipeline = Pipeline()
    resolved: list[dict[str, object]] = [
        {
            "step": FeatureStep(
                name="speed", feature_cls=type("F", (), {"name": "speed"})
            ),
            "storage_name": "speed",
            "expected_run_id": kept,
            "cached": True,
            "stale": False,
            "mock_result": None,
            "feature_short": "speed",
        }
    ]

    def resolve(_ds: Dataset) -> list[dict[str, object]]:
        return resolved

    monkeypatch.setattr(pipeline, "_resolve_step_cache", resolve)
    return pipeline


def _run_folders(ds: Dataset, *run_ids: str) -> None:
    for run_id in run_ids:
        folder = ds.base_dir / "features" / "speed" / run_id
        folder.mkdir(parents=True)
        _ = (folder / "x.parquet").write_bytes(b"x")


def test_a_clean_drops_the_rows_of_a_run_before_it_removes_its_folder(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, kept = "0.1-old", "0.1-kept"
    _run_folders(ds, old, kept)
    index = ds.base_dir / "features" / "speed" / "index.csv"
    _seeded_index(
        index, list(FeatureIndexRow.__dataclass_fields__), _feature_rows(old, kept)
    )
    seen: list[bool] = []
    original = IndexCSV[FeatureIndexRow].drop_runs

    def watching(
        self: IndexCSV[FeatureIndexRow],
        run_ids: Iterable[str],
        *,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        seen.append((ds.base_dir / "features" / "speed" / old).exists())
        return original(self, run_ids, dry_run=dry_run)

    monkeypatch.setattr(IndexCSV, "drop_runs", watching)

    _ = _clean_pipeline(monkeypatch, kept).clean(ds, dry_run=False)

    assert seen == [True]
    assert not (ds.base_dir / "features" / "speed" / old).exists()
    assert (ds.base_dir / "features" / "speed" / kept).exists()
    assert read_index_frame(index)["run_id"].tolist() == [kept]


def test_a_clean_of_a_run_that_the_latest_record_names_waits_for_nothing_and_leaves_no_folder(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, kept = "0.1-old", "0.1-kept"
    _run_folders(ds, old, kept)
    index = ds.base_dir / "features" / "speed" / "index.csv"
    _seeded_index(
        index, list(FeatureIndexRow.__dataclass_fields__), _feature_rows(old, kept)
    )
    track_index(ds.base_dir, index)
    relative = index.relative_to(ds.base_dir).as_posix()
    write_index_file(
        index,
        lambda _base: IndexBuild(
            None,
            None,
            mutations=[FeatureParams(relative, old, _document("e1", ("g", "a")))],
        ),
    )
    named = _generations(ds, relative)[-1]
    assert f"features/speed/{old}/params.json" in _sidecars(named)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    _ = _clean_pipeline(monkeypatch, kept).clean(ds, dry_run=False)

    assert sleeps == []
    assert not (ds.base_dir / "features" / "speed" / old).exists()
    assert generation_directory(ds.base_dir, index).is_dir()


# --- A relocation: one write names the new file and remaps the rows ---------------------------


def test_a_feature_relocation_on_a_tracked_index_is_one_generation_that_names_the_new_file(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = "0.1-old", "0.1-new"
    index = ds.base_dir / "features" / "speed" / "index.csv"
    old_root = index.parent / old
    new_root = index.parent / new
    old_root.mkdir(parents=True)
    _ = (old_root / "params.json").write_bytes(_bytes(_document("e0", ("g", "z"))))
    _seeded_index(
        index,
        list(FeatureIndexRow.__dataclass_fields__),
        [{"run_id": old, "abs_path": f"features/speed/{old}/a.parquet"}],
    )
    track_index(ds.base_dir, index)
    numbers = len(_generations(ds))
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    new_root.parent.mkdir(parents=True, exist_ok=True)
    _ = old_root.rename(new_root)
    write_move_record(
        ds,
        MoveRecord(
            key="features",
            old_address=old,
            new_address=new,
            index_path=str(index),
            old_root=str(old_root),
            new_root=str(new_root),
            params_payload=_document("e0", ("g", "z")),
        ),
    )

    _ = ds.reconcile(apply=True, only=("features",))

    assert sleeps == []
    assert not old_root.exists()
    relative = f"features/speed/{new}/params.json"
    written = _generations(ds, "features/speed/index.csv")
    assert len(written) == numbers + 1
    assert _sidecars(written[-1]) == {
        relative: content_digest((new_root / "params.json").read_bytes())
    }
    assert read_index_frame(index)["run_id"].tolist() == [new]


def test_a_variant_relocation_on_a_tracked_index_is_one_generation_that_names_the_new_file(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = "trex.1-new"
    tracks = ds.base_dir / "tracks"
    index = tracks / "index.csv"
    old_root = tracks / VARIANT
    new_root = tracks / new
    _ = write_tracks_variant(tracks, VARIANT, "trex", "1", {"a": 1}, {"models": "m1"})
    _seeded_index(
        index,
        list(TracksIndexRow.__dataclass_fields__),
        [{"run_id": VARIANT, "abs_path": f"tracks/{VARIANT}/a.parquet"}],
    )
    track_index(ds.base_dir, index)
    numbers = len(_generations(ds, TRACKS_INDEX))
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    old_root_name = str(old_root.resolve())
    _ = old_root.rename(new_root)
    write_move_record(
        ds,
        MoveRecord(
            key="tracks",
            old_address=VARIANT,
            new_address=new,
            index_path=str(index),
            old_root=old_root_name,
            new_root=str(new_root),
        ),
    )

    _ = ds.reconcile(apply=True, only=("tracks",))

    assert sleeps == []
    assert not old_root.exists()
    written = _generations(ds, TRACKS_INDEX)
    assert len(written) == numbers + 1
    assert _sidecars(written[-1]) == {
        f"tracks/{new}/params.json": content_digest(
            (new_root / "params.json").read_bytes()
        )
    }
    assert read_index_frame(index)["run_id"].tolist() == [new]
    assert json.loads((new_root / "params.json").read_bytes())["observed"] == {
        "models": "m1"
    }
