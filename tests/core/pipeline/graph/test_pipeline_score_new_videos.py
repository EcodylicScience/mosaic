"""A study that holds videos without tracks is scored as the study that was finished.

A recipe that tracks covers such a video. A scoring answers for the models that the
recipe fitted, so it covers the entries with tracks and the held-out ones: the
tracker starts for no other video, and no fit is given another id.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.graph import (
    ScoreAnswers,
    ScoreProtocol,
    ScoreResult,
    run_pipeline,
    score_heldout,
)
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    SCORED_FRAMES,
    FakeTrex,
    calms21_dataset,
    install_fake_trex,
    mark_as_source,
    scored_camera_recipe,
    write_cameras,
)

register_ops()

SCOPES: Final = {"labeled": Scope(groups=["train"])}
RECIPE: Final = scored_camera_recipe("classify")
ONE_CAMERA: Final = {
    ("train", "s1"): ["a"],
    ("train", "s2"): ["a"],
    ("test", "t1"): ["a"],
}
SEVERAL_CAMERAS: Final = {
    ("train", "s1"): ["a", "b"],
    ("train", "s2"): ["a", "b"],
    ("test", "t1"): ["a", "b"],
}
STUDIES: Final = pytest.mark.parametrize(
    "cameras", [ONE_CAMERA, SEVERAL_CAMERAS], ids=["one-camera", "per-camera"]
)


def _finished(base: Path, cameras: Mapping[Entry, Sequence[str]]) -> Dataset:
    """A labeled study of *cameras* whose recipe ran to the end, its tracker included."""
    files: dict[str, dict[str, dict[str, int]]] = {}
    for group, sequence in cameras:
        files.setdefault(group, {"a": {}})["a"][sequence] = SCORED_FRAMES
    ds = calms21_dataset(base / "study", files, seed=11, n_classes=2)
    ds.set_splits("test", ["test"])
    write_cameras(ds, cameras)
    _ = run_pipeline(ds, RECIPE, step_scopes=SCOPES)
    return ds


def _tracker() -> FakeTrex:
    """A tracker whose tables hold the pose points that the recipe reads."""
    pose = {
        f"pose{axis}{point}": np.arange(SCORED_FRAMES, dtype=float)
        + point * (1 + index)
        for index, axis in enumerate("XY")
        for point in range(7)
    }
    return FakeTrex(npz_frames=SCORED_FRAMES, npz_per_track=2, extra_fields=pose)


def _score(study: Dataset, out: Path, *, dry_run: bool = False) -> ScoreResult:
    return score_heldout(
        study,
        RECIPE,
        answers=ScoreAnswers(models={"clf": ["classify"]}),
        heldout="test",
        out=out,
        protocol=ScoreProtocol(perspective=0, average_over=[0, 1]),
        step_scopes=SCOPES,
        dry_run=dry_run,
    )


def _add_video(
    ds: Dataset,
    cameras: Mapping[Entry, Sequence[str]],
    entry: Entry,
) -> None:
    """Index a video of *entry*, filmed as the other entries are, with no tracks."""
    names = next(iter(cameras.values()))
    write_cameras(ds, {**cameras, entry: names})


def _tracked_videos(fake: FakeTrex) -> list[str]:
    return sorted(path.name for path in fake.converted)


@STUDIES
@pytest.mark.parametrize("group", ["train", "other"])
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "run"])
def test_a_video_outside_the_held_out_group_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cameras: Mapping[Entry, Sequence[str]],
    group: str,
    dry_run: bool,
) -> None:
    fake = install_fake_trex(monkeypatch, _tracker())
    ds = _finished(tmp_path, cameras)
    fake.converted.clear()
    plain = _score(ds, tmp_path / "plain", dry_run=dry_run)
    _add_video(ds, cameras, (group, "new"))

    added = _score(ds, tmp_path / "added", dry_run=dry_run)

    assert _tracked_videos(fake) == []
    assert added.moved == []
    assert added.steps_before == plain.steps_before
    assert added.warnings == plain.warnings
    assert added.table == plain.table


def test_an_entry_held_by_a_source_row_is_scored_as_one_with_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoring leaves out videos without tracks, which such an entry is not."""
    _ = install_fake_trex(monkeypatch, _tracker())
    ds = _finished(tmp_path, ONE_CAMERA)
    _add_video(ds, ONE_CAMERA, ("other", "new"))
    plain = _score(ds, tmp_path / "plain", dry_run=True)
    mark_as_source(ds, [("train", "s1")])

    marked = _score(ds, tmp_path / "marked", dry_run=True)

    assert marked.moved == []
    assert marked.steps_before == plain.steps_before


@STUDIES
def test_a_held_out_video_without_tracks_is_tracked_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cameras: Mapping[Entry, Sequence[str]],
) -> None:
    fake = install_fake_trex(monkeypatch, _tracker())
    ds = _finished(tmp_path, cameras)
    fake.converted.clear()
    plain = _score(ds, tmp_path / "plain")
    names = next(iter(cameras.values()))
    write_cameras(ds, {**cameras, ("test", "new"): names, ("train", "late"): names})

    added = _score(ds, tmp_path / "added")

    assert _tracked_videos(fake) == [
        f"test_new_{camera}.mp4" for camera in next(iter(cameras.values()))
    ]
    assert added.moved == []
    assert added.steps_before == plain.steps_before
    assert not [line for line in added.warnings if "not complete" in line]
