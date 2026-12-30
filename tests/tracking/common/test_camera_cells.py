"""The camera that a tracks table was read at is a cell of its index rows.

A tracker and an inference op write the camera their params name on the row of the
tracks index, and a tracker also on its own run row. It is blank when the params leave
it unset. An op that derives a variant from another copies its source row's cell, and
a conversion writes it blank.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking.common.index import TrackerRunRowBase, list_tracker_runs
from tests.helpers import (
    TRACKER_RUNS,
    MediaClip,
    add_tracks_table,
    converted_source,
    install_fake_pose_inference,
    make_dataset,
    track_table,
    tracker_run_dataset,
    write_media_index,
)

_CLIPS = [
    MediaClip(sequence="multi", filename="cam0.mp4", camera="cam0", video_uuid="u0"),
    MediaClip(sequence="multi", filename="cam1.mp4", camera="cam1", video_uuid="u1"),
    MediaClip(sequence="solo", filename="solo.mp4", video_uuid="us"),
]
_SOURCE = "convert-trex_npz.0.2-aaaaaaaaaa"


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


@pytest.fixture(params=sorted(TRACKER_RUNS))
def tracker(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    kind: str = request.param
    _ = TRACKER_RUNS[kind][0](monkeypatch)
    return kind


def _cameras(ds: Dataset, sequence: str) -> list[str]:
    """The camera cell of each tracks row of *sequence*."""
    index = read_tracks_index(ds)
    return [str(cell) for cell in index.loc[index["sequence"] == sequence, "camera"]]


def test_a_tracker_run_records_the_camera_it_read_on_both_rows(
    tmp_path: Path, tracker: str
) -> None:
    ds = tracker_run_dataset(tmp_path, _CLIPS)
    params = {**TRACKER_RUNS[tracker][1](tmp_path), "camera": "cam1"}

    _ = run_op(ds, tracker, params, scope=Scope(entries=[("", "multi")]))

    assert _cameras(ds, "multi") == ["cam1"]
    runs = list_tracker_runs(ds, tracker, TrackerRunRowBase)
    assert list(runs["sequence"]) == ["multi"]
    assert list(runs["camera"]) == ["cam1"]


def test_a_tracker_run_with_no_camera_records_a_blank_on_both_rows(
    tmp_path: Path, tracker: str
) -> None:
    ds = tracker_run_dataset(tmp_path, _CLIPS)

    _ = run_op(ds, tracker, TRACKER_RUNS[tracker][1](tmp_path))

    assert _cameras(ds, "solo") == [""]
    runs = list_tracker_runs(ds, tracker, TrackerRunRowBase)
    assert list(runs["sequence"]) == ["solo"]
    assert list(runs["camera"]) == [""]


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.pt"
    _ = path.write_bytes(b"weights")
    return path


def test_an_inference_run_records_the_camera_it_read(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_pose_inference(monkeypatch)
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, _CLIPS)

    _ = run_op(
        ds,
        "infer-pose",
        {"model": str(model), "camera": "cam1"},
        scope=Scope(entries=[("", "multi")]),
    )

    assert _cameras(ds, "multi") == ["cam1"]


def test_an_inference_run_with_no_camera_records_a_blank(
    tmp_path: Path, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_pose_inference(monkeypatch)
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, _CLIPS)

    _ = run_op(ds, "infer-pose", {"model": str(model)})

    assert _cameras(ds, "solo") == [""]


def test_resample_tracks_copies_the_camera_of_its_source_row(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    for sequence, camera in (("s1", "cam1"), ("s2", "")):
        add_tracks_table(
            ds,
            _SOURCE,
            track_table("", sequence, n_rows=200),
            std_format="trex_v2",
            camera=camera,
        )

    params = {"target_fps": 25.0, "source_tracks_run_id": _SOURCE}
    _ = run_op(ds, "resample-tracks", params, track=False)

    index = read_tracks_index(ds)
    derived = index[index["producer"] == "resample-tracks"].set_index("sequence")
    assert str(derived.loc["s1", "camera"]) == "cam1"
    assert str(derived.loc["s2", "camera"]) == ""


def test_a_conversion_writes_a_blank_camera(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")

    index = read_tracks_index(source)

    assert not index.empty
    assert set(index["camera"]) == {""}
