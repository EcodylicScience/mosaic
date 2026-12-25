"""A recipe hands an op a nameless video by the key that the media index holds it under.

The index holds such a video with no group and no sequence, and the plan names it by
its file's stem, which is what its tracks and results are stored under. An op's media
is looked up by the key of the index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, override

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Plan,
    RecipeRefused,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from mosaic.tracking.trex.run import TRexTrackResult
from tests.helpers import (
    TREX_STEP,
    FakeTrex,
    MediaClip,
    install_fake_trex,
    make_dataset,
    recipe_of,
    write_media_index,
)

register_ops()

NAMED: Final = ("g", "s1")
LABEL: Final = ("", "solo")
TRACKER: Final = recipe_of(TREX_STEP)
VARIANT: Final = "trex.0.3-14576b2f8a"
NAMED_VIDEO: Final = MediaClip(sequence="s1", group="g", filename="g_s1.mp4")
NAMELESS_VIDEO: Final = MediaClip(sequence="", filename="solo.mp4")


@pytest.fixture(autouse=True)
def fake_trex(monkeypatch: pytest.MonkeyPatch) -> None:
    _ = install_fake_trex(monkeypatch)


def _dataset(base: Path, *videos: MediaClip) -> Dataset:
    ds = make_dataset(base / "ds")
    write_media_index(ds, list(videos))
    return ds


def _rows(ds: Dataset) -> set[tuple[str, str, str]]:
    rows = read_tracks_index(ds)
    return set(zip(rows["run_id"], rows["group"], rows["sequence"], strict=True))


def _incomplete(plan: Plan) -> list[str]:
    return [
        step.step_id
        for step in plan.steps
        if not step.coverage.target <= step.coverage.present
    ]


def test_a_nameless_video_beside_a_tracked_entry_is_tracked(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, NAMED_VIDEO)
    _ = run_pipeline(ds, TRACKER)
    write_media_index(ds, [NAMED_VIDEO, NAMELESS_VIDEO])

    _ = run_pipeline(ds, TRACKER)

    assert _rows(ds) == {(VARIANT, *NAMED), (VARIANT, *LABEL)}
    assert _incomplete(plan_pipeline(ds, TRACKER)) == []


@pytest.mark.parametrize(
    "videos",
    [[NAMELESS_VIDEO], [NAMED_VIDEO, NAMELESS_VIDEO]],
    ids=["alone", "beside-a-named-one"],
)
def test_a_nameless_video_without_tracks_is_tracked(
    tmp_path: Path, videos: list[MediaClip]
) -> None:
    ds = _dataset(tmp_path, *videos)

    _ = run_pipeline(ds, TRACKER)
    _ = run_pipeline(ds, TRACKER)

    assert (VARIANT, *LABEL) in _rows(ds)
    assert _incomplete(plan_pipeline(ds, TRACKER)) == []


def test_an_entry_indexed_under_the_name_of_a_stem_keeps_it(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, MediaClip(sequence="solo", filename="other.mp4"))

    _ = run_pipeline(ds, TRACKER)

    assert _rows(ds) == {(VARIANT, *LABEL)}


def test_that_name_is_kept_beside_a_nameless_video_of_the_same_stem(
    tmp_path: Path,
) -> None:
    named = MediaClip(sequence="solo", filename="other.mp4")
    ds = _dataset(tmp_path, named, NAMELESS_VIDEO)

    planned = plan_pipeline(ds, TRACKER, refuse=False)

    assert _asked(planned, "trex") == {LABEL}


def _asked(plan: Plan, step_id: str) -> set[Entry]:
    return set(plan.step(step_id).spec.entries.entry_pairs or set())


def test_a_preprocess_step_is_handed_the_stem(tmp_path: Path) -> None:
    """It records the entries of its scope, and a batch refuses a blank sequence."""
    params: dict[str, JsonValue] = {"steps": [{"step": "grayscale"}]}
    step: dict[str, JsonValue] = {
        "id": "media",
        "type": "op",
        "kind": "preprocess",
        "params": params,
    }
    ds = _dataset(tmp_path, NAMELESS_VIDEO)

    planned = plan_pipeline(
        ds, recipe_of(step), scope=Scope(entries=[LABEL]), refuse=False
    )

    assert _asked(planned, "media") == {LABEL}


CAMERA_A: Final = MediaClip(sequence="", camera="a", filename="ca.mp4")
CAMERA_B: Final = MediaClip(sequence="", camera="b", filename="cb.mp4")
LABEL_A: Final = ("", "ca")
LABEL_B: Final = ("", "cb")


@pytest.mark.parametrize("scoped", ["request", "step"])
def test_a_scope_that_names_one_camera_of_a_nameless_entry_is_refused(
    tmp_path: Path, scoped: str
) -> None:
    """The op reads every camera under the one key of the media index."""
    ds = _dataset(tmp_path, NAMED_VIDEO, CAMERA_A, CAMERA_B)
    selected = Scope(entries=[NAMED, LABEL_A])

    with pytest.raises(RecipeRefused) as refused:
        if scoped == "request":
            _ = submit_request(ds, TRACKER, scope=selected)
        else:
            _ = submit_request(ds, TRACKER, step_scopes={"trex": selected})

    [problem] = refused.value.problems
    assert (problem.step, problem.where) == ("trex", "scope")
    assert "scoped to ca without cb" in problem.message


def test_a_scope_that_names_every_camera_of_a_nameless_entry_tracks_them(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, NAMED_VIDEO, CAMERA_A, CAMERA_B)

    _ = run_pipeline(ds, TRACKER, scope=Scope(entries=[LABEL_A, LABEL_B]))

    assert _rows(ds) == {(VARIANT, *LABEL_A), (VARIANT, *LABEL_B)}


class _UnreadableExport(FakeTrex):
    """A TREx whose exports of one video cannot be published."""

    def __init__(self, stem: str) -> None:
        super().__init__()
        self.stem = stem

    @override
    def track(self, pv_path: Path, seq_dir: Path, **kwargs: object) -> TRexTrackResult:
        tracked = super().track(pv_path, seq_dir, **kwargs)
        if self.stem in seq_dir.as_posix():
            for export in tracked.npz_paths:
                _ = export.write_bytes(b"no archive")
        return tracked


@pytest.mark.parametrize(
    ("video", "key"),
    [
        (NAMELESS_VIDEO, "solo"),
        (MediaClip(sequence="s2", group="g", filename="g_s2.mp4"), "g__s2"),
    ],
    ids=["nameless", "named"],
)
def test_a_failed_video_is_reported_in_the_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, video: MediaClip, key: str
) -> None:
    _ = install_fake_trex(monkeypatch, _UnreadableExport(key))
    ds = _dataset(tmp_path, NAMED_VIDEO, video)

    ran = run_pipeline(ds, TRACKER, allow_partial=True)

    [outcome] = ran.outcomes
    assert outcome.failed_entries == (key,)
