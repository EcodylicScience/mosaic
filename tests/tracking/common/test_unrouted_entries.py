"""A tracker or inference run loses an entry whose media cannot be routed.

An entry whose analysis verdict is ``required`` and that has no derivative
cannot be read. The run records that entry as failed, with the routing error's
text, and tracks the other entries. Losing every entry raises
``AllEntriesFailed``.

The fixture indexes ``vid1``, a clean clip, and ``vid2``, a rotated clip. A
rotated clip's verdict requires an analysis transcode, and no derivative is
registered.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pytest
from mosaic_media import MediaProbeError

import mosaic.tracking.litpose.dataset_runs as litpose_runs
import mosaic.tracking.sleap.dataset_runs as sleap_runs
import mosaic.tracking.trex.dataset_runs as trex_runs
import mosaic.tracking.ultralytics_track.dataset_runs as ultralytics_runs
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.runlog import batch_commit_state
from mosaic.tracking.common.scope import build_work_items
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.ultralytics_track.params import UltralyticsParams

from tests.helpers import (
    MediaClip,
    entry_error_lines,
    in_a_batch,
    install_fake_litpose,
    install_fake_point_inference,
    install_fake_pose_inference,
    install_fake_sleap,
    install_fake_trex,
    install_fake_ultralytics,
    latest_snapshot,
    make_dataset,
    write_litpose_model,
    write_media_index,
    write_sleap_model,
)

_ROTATED = MediaClip(sequence="vid2", rotation=90)
_EXECUTION_ID = "exec-unrouted"


class Runs(Protocol):
    """Runs a tracker over a dataset as the attempt *execution_id*."""

    def __call__(
        self,
        ds: Dataset,
        tmp_path: Path,
        execution_id: str | None,
        convert_to_tracks: bool = True,
    ) -> str: ...


@dataclass(frozen=True)
class Tracker:
    """A tracker under test: how it is installed and how it runs."""

    name: str
    run: Runs
    install: Callable[[pytest.MonkeyPatch], object]


def _run_sleap(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    params = SleapParams(
        model_paths=[str(write_sleap_model(tmp_path / "sleap"))],
        convert_to_tracks=convert_to_tracks,
    )
    return sleap_runs.run_sleap(ds, params, execution_id=execution_id)


def _run_trex(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    del tmp_path
    params = TrexParams(
        detect_type="background_subtraction", convert_to_tracks=convert_to_tracks
    )
    return trex_runs.run_trex(ds, params, execution_id=execution_id)


def _run_litpose(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    params = LitposeParams(
        model_path=str(write_litpose_model(tmp_path / "lp")),
        convert_to_tracks=convert_to_tracks,
    )
    return litpose_runs.run_litpose(ds, params, execution_id=execution_id)


def _run_ultralytics(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    weights = tmp_path / "yolo" / "best.pt"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"weights")
    params = UltralyticsParams.model_validate(
        {"model_path": str(weights), "convert_to_tracks": convert_to_tracks}
    )
    return ultralytics_runs.run_ultralytics(ds, params, execution_id=execution_id)


def _run_infer_pose(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    model = tmp_path / "pose.pt"
    _ = model.write_bytes(b"w")
    return run_op(
        ds,
        "infer-pose",
        {"model": str(model), "convert_to_tracks": convert_to_tracks},
        execution_id=execution_id,
    )


def _run_infer_points(
    ds: Dataset,
    tmp_path: Path,
    execution_id: str | None,
    convert_to_tracks: bool = True,
) -> str:
    model = tmp_path / "points.pt"
    _ = model.write_bytes(b"w")
    return run_op(
        ds,
        "infer-points",
        {"model": str(model), "convert_to_tracks": convert_to_tracks},
        execution_id=execution_id,
    )


TRACKERS = [
    Tracker("sleap", _run_sleap, install_fake_sleap),
    Tracker("trex", _run_trex, install_fake_trex),
    Tracker("litpose", _run_litpose, install_fake_litpose),
    Tracker("ultralytics", _run_ultralytics, install_fake_ultralytics),
    Tracker("infer-pose", _run_infer_pose, install_fake_pose_inference),
    Tracker("infer-points", _run_infer_points, install_fake_point_inference),
]


@pytest.fixture(params=TRACKERS, ids=lambda tracker: tracker.name)
def tracker(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Tracker:
    found: Tracker = request.param
    _ = found.install(monkeypatch)
    return found


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``vid1`` routes to its original, and ``vid2`` needs a transcode it lacks."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, ["vid1", _ROTATED])
    return ds


@pytest.fixture
def unroutable(tmp_path: Path) -> Dataset:
    """Every indexed entry needs a transcode that it lacks."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [_ROTATED, MediaClip(sequence="vid3", rotation=90)])
    return ds


def test_the_work_items_name_the_entry_that_cannot_be_routed(mixed: Dataset) -> None:
    unrouted: dict[Entry, MediaProbeError] = {}
    scope = mixed.resolve_media_scope(None, errors=unrouted)

    built = build_work_items(mixed, scope, kind="sleap", unrouted=unrouted)

    assert [item.key for item in built.items] == ["vid1"]
    (failure,) = built.failures
    assert failure.key == "vid2"
    assert "requires an analysis transcode" in str(failure.error)


def test_a_run_tracks_the_routable_entry_and_loses_the_other(
    mixed: Dataset, tracker: Tracker, tmp_path: Path
) -> None:
    _ = tracker.run(mixed, tmp_path, _EXECUTION_ID)

    assert list(read_tracks_index(mixed)["sequence"]) == ["vid1"]
    (line,) = entry_error_lines(mixed, _EXECUTION_ID)
    assert '"vid2"' in line
    assert "requires an analysis transcode" in line
    snapshot = latest_snapshot(mixed)
    assert snapshot["entries_failed"] == 1
    assert snapshot["entries_written"] == 1


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_batch_of_one_states_an_unroutable_entry_and_accounts_for_it_by_its_error(
    mixed: Dataset,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forget_pending()
    in_a_batch(monkeypatch, _EXECUTION_ID)

    _ = tracker.run(mixed, tmp_path, _EXECUTION_ID)

    found = read_expected_entries(mixed.base_dir, _EXECUTION_ID)
    assert found is not None
    assert found.tasks == {"": (("", "vid1"), ("", "vid2"))}
    state = batch_commit_state(mixed.base_dir, _EXECUTION_ID)
    assert (state.status, state.entries_dropped) == ("committed", ())
    forget_pending()


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_batch_of_one_that_publishes_no_tracks_drops_nothing(
    mixed: Dataset,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forget_pending()
    in_a_batch(monkeypatch, _EXECUTION_ID)

    _ = tracker.run(mixed, tmp_path, _EXECUTION_ID, convert_to_tracks=False)

    found = read_expected_entries(mixed.base_dir, _EXECUTION_ID)
    assert found is not None
    assert found.tasks == {"": (("", "vid1"), ("", "vid2"))}
    assert read_tracks_index(mixed).empty
    state = batch_commit_state(mixed.base_dir, _EXECUTION_ID)
    assert (state.status, state.entries_dropped) == ("committed", ())
    forget_pending()


def test_the_lost_entry_records_the_traceback_of_its_routing_error(
    mixed: Dataset, tracker: Tracker, tmp_path: Path
) -> None:
    _ = tracker.run(mixed, tmp_path, _EXECUTION_ID)

    (line,) = entry_error_lines(mixed, _EXECUTION_ID)
    assert "Traceback (most recent call last)" in line
    assert "NoneType: None" not in line


def test_a_run_that_loses_every_entry_fails_naming_them(
    unroutable: Dataset, tracker: Tracker, tmp_path: Path
) -> None:
    with pytest.raises(AllEntriesFailed, match="vid2, vid3"):
        _ = tracker.run(unroutable, tmp_path, _EXECUTION_ID)

    assert len(entry_error_lines(unroutable, _EXECUTION_ID)) == 2
    assert read_tracks_index(unroutable).empty


def test_a_nameless_entry_that_cannot_be_routed_is_named_as_the_scope_names_it(
    tmp_path: Path,
) -> None:
    """The scope labels a nameless entry by its first file's stem, and the run by its row."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, [MediaClip(sequence="", filename="clipA.mp4", rotation=90), "vid1"]
    )
    unrouted: dict[Entry, MediaProbeError] = {}
    scope = ds.resolve_media_scope(None, errors=unrouted)

    built = build_work_items(ds, scope, kind="sleap", unrouted=unrouted)

    (failure,) = built.failures
    assert (failure.group, failure.sequence) == ("", "clipA")
    assert failure.key == "clipA"
    assert failure.run_entry == ("", "")
