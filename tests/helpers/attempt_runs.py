"""The producers that a test runs in attempt mode and in shared mode, and what it compares.

A :class:`Producer` names the dataset a run starts from and the run itself, so that one
test runs it in each mode and another checks the files a shared run creates.
:func:`assert_attempt_matches_shared` runs any producer in both modes, commits the
attempt, and compares the two datasets strictly: every file outside ``.mosaic/`` by its
bytes, and every index in every cell but the two times a run stamps.
:func:`set_attempt_mode_variables` sets every variable of attempt mode, for a test that
shows a value computed in the process does not depend on them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
from mosaic.core.pipeline.rows_file import ROWS_TASK_VARIABLE
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from tests.helpers.commits import commit
from tests.helpers.datasets import copy_dataset, make_dataset
from tests.helpers.generations import track_index
from tests.helpers.media import stub_media_dataset, write_media_index
from tests.helpers.litpose import install_fake_litpose, write_litpose_model
from tests.helpers.rows_files import enter_attempt_mode, recorded_mutations
from tests.helpers.sleap import install_fake_sleap, write_sleap_model
from tests.helpers.stand_in_features import PlainFeature
from tests.helpers.trex import install_fake_trex
from tests.helpers.ultralytics import install_fake_ultralytics
from tests.helpers.tracks import add_track_sequences, calms21_dataset

__all__ = [
    "ATTEMPT_MODE_VARIABLES",
    "PRODUCERS",
    "Producer",
    "assert_attempt_matches_shared",
    "assert_same_indexes",
    "assert_same_outputs",
    "dataset_indexes",
    "dataset_outputs",
    "read_mounts_as_local",
    "set_attempt_mode_variables",
]

BATCH: Final = "array-2020"
STAMPED: Final = ("started_at", "finished_at")
"""The columns that hold the time a run began and ended, in both modes."""
ATTEMPT_STAMPS: Final = frozenset(
    {"_execution_id", "execution_id", "completed_at", "started_at", "expires_at"}
)
"""The keys of a JSON file that name the attempt that wrote it and when it ran."""
STAMP_VALUE: Final = re.compile(
    rb'("(?:'
    + rb"|".join(key.encode() for key in sorted(ATTEMPT_STAMPS))
    + rb')":\s*)"[^"]*"'
)

ATTEMPT_MODE_VARIABLES: Final = {
    ROWS_BATCH_VARIABLE: "array-77",
    AFTER_BATCHES_VARIABLE: "array-76",
    ROWS_TASK_VARIABLE: "3",
    VISIBILITY_LIMIT_VARIABLE: "45",
}
"""Every variable of attempt mode, set to a value that names a batch or a task."""


def read_mounts_as_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read every mount as unknown, which no mount rule warns for."""
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: None)


def set_attempt_mode_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set every variable of :data:`ATTEMPT_MODE_VARIABLES` for the test."""
    for name, value in ATTEMPT_MODE_VARIABLES.items():
        monkeypatch.setenv(name, value)


@dataclass(frozen=True)
class Producer:
    """A producer, the dataset it starts from and the run that it makes.

    Attributes:
        build: Makes the dataset in a new directory. It may patch the tool the run
            calls.
        produce: Runs the producer in the dataset.
        tracked: Whether an index of the dataset is tracked before the run.
    """

    build: Callable[[Path, pytest.MonkeyPatch], Dataset]
    produce: Callable[[Dataset], object]
    tracked: bool = False


def _speed_dataset(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    del monkeypatch
    ds = make_dataset(path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))
    return ds


def _calms21(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    del monkeypatch
    return calms21_dataset(path, {"g0": {"a": {"s1": 4, "s2": 3}}})


def _stub_media(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    _ = install_fake_trex(monkeypatch)
    return stub_media_dataset(path, ["vid1", "vid2"])


def _tracks_tracked_after_vid1(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """A dataset whose tracks index holds ``vid1`` and is tracked, beside a new ``vid2``."""
    _ = install_fake_trex(monkeypatch)
    ds = stub_media_dataset(path, ["vid1"])
    _ = _run_tracker(ds)
    track_index(ds.base_dir, tracks_index_path(ds))
    write_media_index(ds, ["vid1", "vid2"])
    return ds


def _run_plain_feature(ds: Dataset) -> object:
    return ds.run_feature(PlainFeature())


def _run_library_feature(slug: str) -> Callable[[Dataset], object]:
    def run(ds: Dataset) -> object:
        from mosaic.cli._features import build_feature

        return ds.run_feature(build_feature(slug, None, None))

    return run


def _convert_tracks(ds: Dataset) -> object:
    from mosaic.core.pipeline.ops import run_op
    from mosaic.tracking import register_ops

    register_ops()
    return run_op(ds, "convert-tracks", {"source_format": "calms21_npy"})


def _run_tracker(ds: Dataset) -> object:
    from mosaic.tracking.trex.dataset_runs import run_trex
    from mosaic.tracking.trex.params import TrexParams

    return run_trex(ds, TrexParams())


def _sleap_media(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    _ = install_fake_sleap(monkeypatch)
    return stub_media_dataset(path, ["vid1", "vid2"])


def _run_sleap(ds: Dataset) -> object:
    from mosaic.tracking.sleap.dataset_runs import run_sleap
    from mosaic.tracking.sleap.params import SleapParams

    model = write_sleap_model(
        ds.base_dir.parent / "sleap_model", head="single_instance"
    )
    return run_sleap(ds, SleapParams(model_paths=[str(model)]))


def _litpose_media(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    _ = install_fake_litpose(monkeypatch)
    return stub_media_dataset(path, ["vid1", "vid2"])


def _run_litpose(ds: Dataset) -> object:
    from mosaic.tracking.litpose.dataset_runs import run_litpose
    from mosaic.tracking.litpose.params import LitposeParams

    model = write_litpose_model(ds.base_dir.parent / "litpose_model")
    return run_litpose(ds, LitposeParams(model_path=str(model)))


def _ultralytics_media(path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    _ = install_fake_ultralytics(monkeypatch)
    return stub_media_dataset(path, ["vid1", "vid2"])


def _run_ultralytics(ds: Dataset) -> object:
    from mosaic.tracking.ultralytics_track.dataset_runs import run_ultralytics
    from mosaic.tracking.ultralytics_track.params import UltralyticsParams

    model = ds.base_dir.parent / "yolo" / "best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    _ = model.write_bytes(b"weights")
    return run_ultralytics(
        ds, UltralyticsParams.model_validate({"model_path": str(model)})
    )


PRODUCERS: Final = {
    "a plain feature": Producer(_speed_dataset, _run_plain_feature),
    "speed-angvel": Producer(_speed_dataset, _run_library_feature("speed-angvel")),
    "track-coverage": Producer(_speed_dataset, _run_library_feature("track-coverage")),
    "convert-tracks": Producer(_calms21, _convert_tracks),
    "a tracker": Producer(_stub_media, _run_tracker),
    "a SLEAP tracker": Producer(_sleap_media, _run_sleap),
    "a Lightning Pose tracker": Producer(_litpose_media, _run_litpose),
    "an Ultralytics tracker": Producer(_ultralytics_media, _run_ultralytics),
    "a tracker on a tracked tracks index": Producer(
        _tracks_tracked_after_vid1, _run_tracker, tracked=True
    ),
}
"""A feature, a library feature, an op and each tracker, TREx on a tracked index too."""


def dataset_outputs(ds: Dataset) -> dict[str, bytes]:
    """The bytes of every file the runs wrote, but the indexes and ``.mosaic/``.

    A run's logs, rows files and generation records live under ``.mosaic/`` and
    differ by design. Every other file is an output, a sidecar or a manifest, and
    carries no row, batch name or generation. The dataset's own directory is
    replaced by ``<base>``, since the two runs live in two directories and a tool
    may write the path of the media it read.
    """
    base = str(ds.base_dir).encode()
    return {
        path.relative_to(ds.base_dir).as_posix(): path.read_bytes().replace(
            base, b"<base>"
        )
        for path in sorted(ds.base_dir.rglob("*"))
        if path.is_file()
        and ".mosaic" not in path.relative_to(ds.base_dir).parts
        and path.name != "index.csv"
        and path.suffix != ".lock"
    }


def _without_attempt_stamps(name: str, held: bytes) -> bytes:
    """The bytes of a file, with the value of each stamp of a JSON file masked."""
    return STAMP_VALUE.sub(rb'\1"<stamp>"', held) if name.endswith(".json") else held


def assert_same_outputs(
    expected: Mapping[str, bytes], actual: Mapping[str, bytes]
) -> None:
    """Assert that two sets of files hold the same names and the same bytes.

    A JSON file may differ in the string values of the keys of
    :data:`ATTEMPT_STAMPS`, which name the attempt that wrote it and when it
    ended, and in no other byte.

    Raises:
        AssertionError: A file is missing or extra, or differs, naming where.
    """
    assert sorted(actual) == sorted(expected)
    for name, held in expected.items():
        left = _without_attempt_stamps(name, held)
        right = _without_attempt_stamps(name, actual[name])
        if left != right:
            at = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(left, right, strict=False))
                    if a != b
                ),
                min(len(left), len(right)),
            )
            pytest.fail(f"{name} differs at byte {at} of {len(left)}")


def dataset_indexes(ds: Dataset) -> dict[str, pd.DataFrame]:
    """Every index of the dataset as text, with the dataset's own path made neutral."""
    base = str(ds.base_dir)
    return {
        path.relative_to(ds.base_dir).as_posix(): read_index_frame(path)
        .astype(str)
        .replace(base, "<base>", regex=False)
        .reset_index(drop=True)
        for path in sorted(ds.base_dir.rglob("index.csv"))
    }


def assert_same_indexes(
    expected: Mapping[str, pd.DataFrame], actual: Mapping[str, pd.DataFrame]
) -> None:
    """Assert that two sets of indexes agree in every cell but the two stamped times.

    Each stamped column must exist in both. A run that ended in one and not in the
    other differs in whether ``finished_at`` is filled, and that fails too, so a row
    a commit left unfinished is not taken for a finished one.

    Raises:
        AssertionError: An index is missing or extra, a row is missing or extra, or
            any other cell differs.
    """
    assert actual.keys() == expected.keys()
    for name, frame in expected.items():
        other = actual[name]
        assert list(other.columns) == list(frame.columns), name
        assert len(other) == len(frame), name
        for column in STAMPED:
            if column in frame.columns:
                assert other[column].ne("").tolist() == frame[column].ne("").tolist(), (
                    name,
                    column,
                )
        pd.testing.assert_frame_equal(
            other.drop(columns=[c for c in STAMPED if c in other.columns]),
            frame.drop(columns=[c for c in STAMPED if c in frame.columns]),
            obj=name,
        )


def _index_files(ds: Dataset) -> dict[str, bytes]:
    """The bytes of every index file under the dataset."""
    return {
        path.relative_to(ds.base_dir).as_posix(): path.read_bytes()
        for path in sorted(ds.base_dir.rglob("index.csv"))
    }


def _attempt_names(ds: Dataset) -> set[str]:
    """The attempts that logged a run in the dataset."""
    return {path.stem for path in (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")}


def assert_attempt_matches_shared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    base: Dataset,
    produce: Callable[[Dataset], object],
    *,
    byte_exact: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run *produce* in shared mode and in attempt mode, commit, and compare strictly.

    The attempt starts from a copy of *base*, and no index file of it changes before
    the commit. After the commit, every index agrees with the shared run's in every
    cell but the two stamped times, and every file outside ``.mosaic/`` has the same
    name and bytes (:func:`assert_same_indexes`, :func:`assert_same_outputs`).

    Args:
        tmp_path: A directory to hold the two copies of *base*.
        monkeypatch: The test's, which puts the process in attempt mode and out of it.
        base: The dataset both runs start from, with every tool of the run faked.
        produce: Runs the producer in the dataset it is given.
        byte_exact: Whether the files must hold the same bytes. ``False`` only for a
            producer whose own tool stamps the wall clock into its files, so that two
            shared runs differ too. The files must still have the same names, and the
            indexes are compared in full.

    Returns:
        The indexes of the shared run, which are nonempty.
    """
    read_mounts_as_local(monkeypatch)
    shared = copy_dataset(base, tmp_path / "shared")
    attempt = copy_dataset(base, tmp_path / "attempt")

    _ = produce(shared)
    held = _attempt_names(attempt)
    before = _index_files(attempt)
    _ = enter_attempt_mode(monkeypatch, BATCH)
    _ = produce(attempt)
    assert recorded_mutations(attempt.base_dir, BATCH)
    assert _index_files(attempt) == before
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    ran = commit(attempt, sorted(_attempt_names(attempt) - held), batch=BATCH)

    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == ()
    expected = dataset_indexes(shared)
    assert any(len(frame) for frame in expected.values())
    assert_same_indexes(expected, dataset_indexes(attempt))
    shared_outputs = dataset_outputs(shared)
    assert shared_outputs
    if byte_exact:
        assert_same_outputs(shared_outputs, dataset_outputs(attempt))
    else:
        assert sorted(dataset_outputs(attempt)) == sorted(shared_outputs)
    return expected
