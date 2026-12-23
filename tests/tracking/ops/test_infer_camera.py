"""An inference op reads the camera that its params name, and refuses an entry it cannot read.

``Dataset.resolve_media_scope`` yields one entry per ``(group, sequence, camera)``,
while the op's working directory and its tracks variant address an entry by
``(group, sequence)``. With ``camera`` unset the op reads an entry's only camera and
fails an entry of several alone with ``camera_required``. With ``camera`` set it
reads that camera. An entry that the run's scope names and that lacks it fails alone
with ``camera_absent``, and an unscoped run leaves such an entry out.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking.ops import infer as infer_module
from tests.helpers import (
    FakeInference,
    MediaClip,
    entry_error_reasons,
    in_a_batch,
    install_fake_point_inference,
    install_fake_pose_inference,
    latest_snapshot,
    make_dataset,
    names_called_by,
    write_media_index,
)

_ATTEMPT = "exec-infer-camera"

_MULTI = [
    MediaClip(sequence="multi", filename="cam0.mp4", camera="cam0", video_uuid="u0"),
    MediaClip(sequence="multi", filename="cam1.mp4", camera="cam1", video_uuid="u1"),
]
_SOLO = MediaClip(sequence="solo", filename="solo.mp4", video_uuid="us")
_OTHER_MULTI = [
    MediaClip(sequence="more", filename="m0.mp4", camera="cam0", video_uuid="v0"),
    MediaClip(sequence="more", filename="m1.mp4", camera="cam1", video_uuid="v1"),
]


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    """Start each test with no record held by this process."""
    forget_pending()


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.pt"
    _ = path.write_bytes(b"weights")
    return path


@pytest.fixture
def mixed(tmp_path: Path) -> Dataset:
    """``multi`` has two cameras, and ``solo`` has one."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [*_MULTI, _SOLO])
    return ds


@pytest.fixture
def only_multi(tmp_path: Path) -> Dataset:
    """Every entry has two cameras."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [*_MULTI, *_OTHER_MULTI])
    return ds


@pytest.fixture(params=["infer-pose", "infer-points"])
def kind(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    chosen: str = request.param
    if chosen == "infer-pose":
        _ = install_fake_pose_inference(monkeypatch)
    else:
        _ = install_fake_point_inference(monkeypatch)
    return chosen


def test_an_entry_of_several_cameras_fails_alone_when_none_is_named(
    mixed: Dataset, kind: str, model: Path
) -> None:
    _ = run_op(mixed, kind, {"model": str(model)}, execution_id=_ATTEMPT)

    assert entry_error_reasons(mixed.base_dir, _ATTEMPT) == {"multi": "camera_required"}
    assert list(read_tracks_index(mixed)["sequence"]) == ["solo"]
    snapshot = latest_snapshot(mixed)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)


def test_the_named_camera_is_the_file_that_the_model_reads(
    mixed: Dataset, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake: FakeInference = install_fake_pose_inference(monkeypatch)

    _ = run_op(
        mixed,
        "infer-pose",
        {"model": str(model), "camera": "cam1"},
        scope=Scope(entries=[("", "multi")]),
        execution_id=_ATTEMPT,
    )

    assert [video.name for video in fake.videos] == ["cam1.mp4"]
    assert entry_error_reasons(mixed.base_dir, _ATTEMPT) == {}


def test_a_scoped_run_fails_the_entry_that_lacks_the_camera(
    mixed: Dataset, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake: FakeInference = install_fake_pose_inference(monkeypatch)

    _ = run_op(
        mixed,
        "infer-pose",
        {"model": str(model), "camera": "cam1"},
        scope=Scope(entries=[("", "multi"), ("", "solo")]),
        execution_id=_ATTEMPT,
    )

    assert entry_error_reasons(mixed.base_dir, _ATTEMPT) == {"solo": "camera_absent"}
    assert [video.name for video in fake.videos] == ["cam1.mp4"]
    assert list(read_tracks_index(mixed)["sequence"]) == ["multi"]


def test_an_unscoped_run_states_no_entry_that_lacks_the_camera(
    mixed: Dataset, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_pose_inference(monkeypatch)
    in_a_batch(monkeypatch, _ATTEMPT)

    _ = run_op(
        mixed,
        "infer-pose",
        {"model": str(model), "camera": "cam1"},
        execution_id=_ATTEMPT,
    )

    found = read_expected_entries(mixed.base_dir, _ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (("", "multi"),)}
    assert entry_error_reasons(mixed.base_dir, _ATTEMPT) == {}
    assert list(read_tracks_index(mixed)["sequence"]) == ["multi"]


def test_an_unscoped_run_of_a_camera_that_no_entry_holds_names_the_cameras(
    mixed: Dataset, kind: str, model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params: dict[str, JsonValue] = {"model": str(model), "camera": "cam9"}
    _ = run_op(mixed, kind, params, execution_id=_ATTEMPT)

    assert (
        f"[{kind}] No media entries match the given scope: no entry holds camera "
        "'cam9', and the indexed cameras are <unnamed>, cam0, cam1."
    ) in capsys.readouterr().out
    assert latest_snapshot(mixed)["status"] == "finished"


def test_a_run_that_refuses_every_entry_fails_with_one_error_for_each(
    only_multi: Dataset, kind: str, model: Path
) -> None:
    with pytest.raises(AllEntriesFailed):
        _ = run_op(only_multi, kind, {"model": str(model)}, execution_id=_ATTEMPT)

    assert entry_error_reasons(only_multi.base_dir, _ATTEMPT) == {
        "multi": "camera_required",
        "more": "camera_required",
    }
    assert read_tracks_index(only_multi).empty


def test_the_inference_loop_reads_the_camera_through_the_one_rule() -> None:
    """Read from the parsed body, which fails when the loop stops asking the rule."""
    called = names_called_by(infer_module, "_run_inference_op")
    assert "route_cameras_read" in called
