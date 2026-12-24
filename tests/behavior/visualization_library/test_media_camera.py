"""The crops and the overlay read the camera that their coordinates came from.

An entry of several cameras has one video for each, and the coordinates in its
tracks are pixels of one of them. Each clip of the two-camera entry here spells its
own frame code, so a decoded crop or rendered frame tells which video it was read
from.

The camera is that of every input of the run: the tracks row that a ``tracks``
input reads, and the rows that the run behind each feature input read. An entry of
several cameras without one known camera is refused.

A dataset of several cameras normally holds a tracks variant for each, so the runs
here read one variant beside the other camera's.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.pair_interaction_filter import (
    PairInteractionFilter,
)
from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.behavior.visualization_library import overlay_feature
from mosaic.behavior.visualization_library.interaction_crop import (
    InteractionCropPipeline,
)
from mosaic.behavior.visualization_library.overlay_feature import Overlay
from mosaic.behavior.visualization_library.playback import (
    play_video,
    play_video_with_spec,
)
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.media.video_io import open_frame_reader
from mosaic.core.pipeline.entry_cameras import CameraUnknown
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.types import Result
from tests.helpers import (
    CAMERA_CODE_BASES,
    add_labels,
    add_recorded_variant,
    add_tracks_row,
    drop_camera_column,
    record_variant_camera,
    entry_error_lines,
    latest_events,
    make_dataset,
    paint_frame_code,
    read_frame_code,
    result_run_root,
    track_table,
    write_painted_entry,
    write_two_camera_entry,
)

type _Input = Literal["tracks"] | Result

pytestmark = pytest.mark.media

_FRAMES = 6
_SIZE = (64, 48)
_LEFT = "convert-left.0.1-1111111111"
_RIGHT = "convert-right.0.1-2222222222"
_UNLABELED = "convert-none.0.1-3333333333"


@pytest.fixture
def dataset(tmp_path: Path, requires_ffmpeg: None) -> Dataset:
    """Entries ``s`` and ``t``, each with a ``left`` and a ``right`` clip."""
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds, sequences=("s", "t"))
    return ds


def _tracks(sequence: str) -> pd.DataFrame:
    """Two individuals close together at the middle of the frame."""
    table = track_table("", sequence, n_rows=_FRAMES, n_ids=2)
    return table.assign(
        X=np.where(table["id"] == 0, 30.0, 34.0), Y=_SIZE[1] / 2, ANGLE=0.0
    )


def _add_row(ds: Dataset, variant: str, sequence: str, camera: str) -> None:
    """Write the tracks of *sequence* into *variant*, recording *camera*."""
    add_tracks_row(ds, variant, _tracks(sequence), sequence=sequence, camera=camera)


def _add_variants(
    ds: Dataset, camera: str = "right", sequences: Sequence[str] = ("s", "t")
) -> None:
    """Track *sequences* twice: ``_RIGHT`` of *camera*, ``_LEFT`` of another one."""
    other = "right" if camera == "left" else "left"
    for sequence in sequences:
        _add_row(ds, _RIGHT, sequence, camera)
        _add_row(ds, _LEFT, sequence, other)


def _crop(
    inputs: tuple[_Input, ...] = ("tracks",),
) -> EgocentricCrop:
    """An egocentric crop of the whole frame around one individual, as PNG files."""
    return EgocentricCrop(
        inputs=EgocentricCrop.Inputs(inputs),
        params={
            "crop_size": _SIZE,
            "margin_factor": 1.0,
            "rotate_to_heading": False,
            "center_mode": "xy",
            "target_id": 0,
            "output_mode": "frames",
        },
    )


def _cropped_codes(ds: Dataset, result: Result, sequence: str) -> list[int]:
    """The frame code of each frame that a crop run cut for *sequence*."""
    root = result_run_root(ds, result)
    codes: list[int] = []
    for path in sorted(root.glob(f"*{sequence}/frames_id0/*.png")):
        image = cv2.imread(str(path))
        assert image is not None
        codes.append(read_frame_code(np.asarray(image, dtype=np.uint8)))
    return codes


def _codes_of(camera: str, sequence: str = "s") -> list[int]:
    base = CAMERA_CODE_BASES[camera] + (1000 if sequence == "t" else 0)
    return list(range(base, base + _FRAMES))


def _errors(ds: Dataset, result: Result) -> str:
    assert result.execution_id is not None
    return "\n".join(entry_error_lines(ds, result.execution_id))


def _lost(ds: Dataset) -> str:
    """The errors of the run that just lost every entry."""
    return "\n".join(str(event["error"]) for event in latest_events(ds, "entry_error"))


# --- egocentric crop -----------------------------------------------------------


@pytest.mark.parametrize("camera", ["left", "right"])
def test_a_crop_cuts_from_the_camera_of_its_tracks_row(
    dataset: Dataset, camera: str
) -> None:
    _add_variants(dataset, camera)

    result = run_feature(dataset, _crop(), tracks_run_id=_RIGHT)

    assert not result.failed_entries
    assert _cropped_codes(dataset, result, "s") == _codes_of(camera)


def test_a_crop_of_a_feature_result_cuts_from_the_camera_behind_it(
    dataset: Dataset,
) -> None:
    _add_variants(dataset)
    smoothed = run_feature(dataset, TrajectorySmooth(), tracks_run_id=_RIGHT)

    result = run_feature(dataset, _crop((smoothed,)))

    assert not result.failed_entries
    assert _cropped_codes(dataset, result, "s") == _codes_of("right")


def test_an_unknown_camera_fails_its_entry_and_names_the_commands(
    dataset: Dataset,
) -> None:
    _add_variants(dataset, sequences=("s",))
    _add_variants(dataset, "", sequences=("t",))

    result = run_feature(dataset, _crop(), tracks_run_id=_RIGHT)

    assert result.failed_entries == ("t",)
    assert _cropped_codes(dataset, result, "s") == _codes_of("right")
    assert _cropped_codes(dataset, result, "t") == []
    errors = _errors(dataset, result)
    assert "mosaic reconcile -m <manifest> --apply" in errors
    assert "again with the camera set" in errors
    assert "mosaic track ... --set camera=<camera>" in errors
    assert "mosaic run ... --params" in errors
    # The message reaches a client of the API, which is not told where the
    # dataset lies on the server.
    assert str(dataset.manifest_path) not in errors


def test_a_camera_that_the_media_no_longer_lists_is_refused_by_name(
    dataset: Dataset,
) -> None:
    _add_variants(dataset, sequences=("s",))
    _add_variants(dataset, "back", sequences=("t",))

    result = run_feature(dataset, _crop(), tracks_run_id=_RIGHT)

    assert result.failed_entries == ("t",)
    errors = _errors(dataset, result)
    assert "camera_absent" in errors
    assert "'back'" in errors


# --- interaction crop ----------------------------------------------------------


def _segments(ds: Dataset, variant: str) -> Result:
    return run_feature(
        ds,
        PairInteractionFilter(
            params={
                "max_dist": 40.0,
                "require_facing": False,
                "min_run_frames": 2,
                "frame_padding": 0,
                "morphological_structure_size": 0,
                "use_pixel_coords": False,
            }
        ),
        tracks_run_id=variant,
    )


def _interaction_crop(
    segments: Result, out: Path, table: _Input = "tracks"
) -> InteractionCropPipeline:
    return InteractionCropPipeline(
        inputs=InteractionCropPipeline.Inputs((table, segments)),
        params={
            "crop_size": _SIZE,
            "margin_factor": 1.0,
            "center_mode": "xy",
            "rotate_to_heading": False,
            "output_root": str(out),
        },
    )


def _clip_codes(out: Path, sequence: str) -> list[int]:
    codes: list[int] = []
    for path in sorted(out.rglob("*.mp4")):
        if make_entry_key("", sequence) not in path.relative_to(out).parts[0]:
            continue
        with open_frame_reader(path, target="raw") as reader:
            codes.extend(read_frame_code(image) for _, image in reader)
    return codes


def test_an_interaction_crop_cuts_from_the_camera_of_its_tracks_row(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_variants(dataset, sequences=("s",))
    _add_variants(dataset, "", sequences=("t",))
    segments = _segments(dataset, _RIGHT)

    result = run_feature(
        dataset,
        _interaction_crop(segments, tmp_path / "clips"),
        tracks_run_id=_RIGHT,
    )

    assert result.failed_entries == ("t",)
    assert "mosaic reconcile -m " in _errors(dataset, result)
    codes = _clip_codes(tmp_path / "clips", "s")
    assert codes and set(codes) == set(_codes_of("right"))


def test_an_interaction_crop_of_feature_results_cuts_from_the_camera_behind_them(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_variants(dataset)
    smoothed = run_feature(dataset, TrajectorySmooth(), tracks_run_id=_RIGHT)
    segments = _segments(dataset, _RIGHT)

    result = run_feature(
        dataset, _interaction_crop(segments, tmp_path / "clips", smoothed)
    )

    assert not result.failed_entries
    codes = _clip_codes(tmp_path / "clips", "s")
    assert codes and set(codes) == set(_codes_of("right"))


def test_inputs_from_two_cameras_are_refused(dataset: Dataset, tmp_path: Path) -> None:
    for sequence in ("s", "t"):
        _add_row(dataset, _LEFT, sequence, "left")
        _add_row(dataset, _RIGHT, sequence, "right")
    segments = _segments(dataset, _LEFT)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(
            dataset,
            _interaction_crop(segments, tmp_path / "clips"),
            tracks_run_id=_RIGHT,
        )

    assert not list((tmp_path / "clips").rglob("*.mp4"))
    errors = _lost(dataset)
    assert "more than one of them (left, right). Read inputs of one camera" in errors
    assert "reconcile" not in errors
    assert "again with the camera set" not in errors


# --- overlay -------------------------------------------------------------------


def _clip(ds: Dataset, camera: str, sequence: str) -> list[npt.NDArray[np.uint8]]:
    path = ds.resolve_media("", sequence, camera=camera).paths[0]
    with open_frame_reader(path, target="raw") as reader:
        return [image for _, image in reader]


def _camera_drawn(ds: Dataset, video: Path, sequence: str = "s") -> str:
    """The camera whose clip the frames of *video* are nearest to."""
    with open_frame_reader(video, target="raw") as reader:
        rendered = [image.astype(np.int16) for _, image in reader]
    assert len(rendered) == _FRAMES
    distances = {
        camera: sum(
            float(np.abs(drawn - source.astype(np.int16)).mean())
            for drawn, source in zip(rendered, _clip(ds, camera, sequence), strict=True)
        )
        for camera in CAMERA_CODE_BASES
    }
    return min(distances, key=distances.__getitem__)


def _render(
    ds: Dataset,
    *,
    camera: str | None = None,
    inputs: Sequence[_Input] = ("tracks",),
    variant: str | None = _RIGHT,
) -> Result:
    overlay = Overlay(
        Overlay.Inputs(tuple(inputs)),
        params={"labels": None, "hide_unlabeled": True, "camera": camera},
    )
    return run_feature(ds, overlay, tracks_run_id=variant)


def _video(ds: Dataset, result: Result, sequence: str = "s") -> Path:
    return result_run_root(ds, result) / f"{make_entry_key('', sequence)}.mp4"


@pytest.mark.parametrize(
    ("row", "asked"),
    [("right", None), ("left", None), ("right", "right")],
    ids=["right-unset", "left-unset", "right-asked"],
)
def test_the_overlay_draws_the_camera_of_the_tracks_row(
    dataset: Dataset, row: str, asked: str | None
) -> None:
    _add_variants(dataset, row)

    result = _render(dataset, camera=asked)

    assert not result.failed_entries
    assert _camera_drawn(dataset, _video(dataset, result)) == row


@pytest.mark.parametrize("asked", [None, "right"], ids=["unset", "asked"])
def test_the_overlay_of_a_feature_result_draws_the_camera_behind_it(
    dataset: Dataset, asked: str | None
) -> None:
    _add_variants(dataset)
    smoothed = run_feature(dataset, TrajectorySmooth(), tracks_run_id=_RIGHT)

    result = _render(dataset, camera=asked, inputs=(smoothed,), variant=None)

    assert not result.failed_entries
    assert _camera_drawn(dataset, _video(dataset, result)) == "right"


def test_the_overlay_refuses_a_camera_that_differs_from_the_row_s(
    dataset: Dataset,
) -> None:
    _add_variants(dataset)

    with pytest.raises(AllEntriesFailed):
        _ = _render(dataset, camera="left")

    assert "camera='left' differs from 'right'" in _lost(dataset)
    assert not list(dataset.get_root("features").rglob("*.mp4"))


@pytest.mark.parametrize("asked", [None, "left"], ids=["unset", "asked"])
def test_the_overlay_refuses_an_unknown_camera_of_several(
    dataset: Dataset, asked: str | None
) -> None:
    _add_variants(dataset, "")

    with pytest.raises(AllEntriesFailed):
        _ = _render(dataset, camera=asked)

    assert "mosaic reconcile -m " in _lost(dataset)
    assert not list(dataset.get_root("features").rglob("*.mp4"))


def test_the_overlay_refuses_labels_computed_on_another_camera(
    dataset: Dataset,
) -> None:
    for sequence in ("s", "t"):
        _add_row(dataset, _LEFT, sequence, "left")
        _add_row(dataset, _RIGHT, sequence, "right")
    smoothed = run_feature(dataset, TrajectorySmooth(), tracks_run_id=_LEFT)

    with pytest.raises(AllEntriesFailed):
        _ = _render(dataset, inputs=("tracks", smoothed))

    errors = _lost(dataset)
    assert "the inputs that overlay reads come from more than one" in errors
    assert "reconcile" not in errors


def _observed[**P, R](
    call: Callable[P, R], observe: Callable[[R], None]
) -> Callable[P, R]:
    """*call*, with each of its results handed to *observe*."""

    def spy(*args: P.args, **kwargs: P.kwargs) -> R:
        result = call(*args, **kwargs)
        observe(result)
        return result

    return spy


def test_the_overlay_colored_by_ground_truth_draws_the_camera_of_its_tracks(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels of a sequence are of no camera, and leave the tracks' camera known."""
    _add_variants(dataset)
    for sequence in ("s", "t"):
        _ = add_labels(dataset, "", sequence, [(0, -1, -1, 1), (3, -1, -1, 2)])
    drawn: list[str] = []
    monkeypatch.setattr(
        overlay_feature,
        "build_overlay",
        _observed(
            overlay_feature.build_overlay,
            lambda built: drawn.append(str(built[0]["per_frame"][0]["global_labels"])),
        ),
    )

    result = run_feature(
        dataset, Overlay(params={"color_by": "gt"}), tracks_run_id=_RIGHT
    )

    assert not result.failed_entries
    assert len(drawn) == 2 and all("label_name" in labels for labels in drawn)
    assert _camera_drawn(dataset, _video(dataset, result)) == "right"


# --- cells dropped by an older write --------------------------------------------


def _tracked_then_dropped(ds: Dataset, camera: str) -> None:
    """Track ``s`` and ``t`` of *camera* into ``_RIGHT``, then drop the column."""
    record_variant_camera(ds, _RIGHT, camera)
    _add_variants(ds, camera)
    drop_camera_column(ds)


@pytest.mark.parametrize("camera", ["left", "right"])
def test_a_crop_over_dropped_cells_cuts_from_the_recorded_camera(
    dataset: Dataset, camera: str
) -> None:
    _tracked_then_dropped(dataset, camera)

    result = run_feature(dataset, _crop(), tracks_run_id=_RIGHT)

    assert not result.failed_entries
    assert _cropped_codes(dataset, result, "s") == _codes_of(camera)


def test_an_overlay_over_dropped_cells_draws_the_recorded_camera(
    dataset: Dataset,
) -> None:
    _tracked_then_dropped(dataset, "right")

    result = _render(dataset)

    assert not result.failed_entries
    assert _camera_drawn(dataset, _video(dataset, result)) == "right"


def test_play_video_over_dropped_cells_draws_the_recorded_camera(
    dataset: Dataset, tmp_path: Path
) -> None:
    _tracked_then_dropped(dataset, "right")

    written = _play(dataset, tmp_path / "out.mp4")

    assert written is not None
    assert _camera_drawn(dataset, written) == "right"


# --- play_video ----------------------------------------------------------------


def _play(
    ds: Dataset,
    out: Path,
    *,
    camera: str | None = None,
    variant: str | None = _RIGHT,
) -> Path | None:
    return play_video(
        ds,
        "",
        "s",
        feature_runs={},
        output_path=out,
        tracks_run_id=variant,
        hide_unlabeled=True,
        camera=camera,
    )


def test_play_video_draws_the_camera_of_the_variant_it_draws(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_row(dataset, _LEFT, "s", "left")
    _add_row(dataset, _RIGHT, "s", "right")

    for variant, camera in ((_LEFT, "left"), (_RIGHT, "right")):
        written = _play(dataset, tmp_path / f"{camera}.mp4", variant=variant)
        assert written is not None
        assert _camera_drawn(dataset, written) == camera


def test_play_video_refuses_a_camera_that_differs_from_the_row_s(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_variants(dataset, sequences=("s",))

    with pytest.raises(ValueError, match="camera='left' differs from 'right'"):
        _ = _play(dataset, tmp_path / "out.mp4", camera="left")

    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("asked", [None, "left"], ids=["unset", "asked"])
def test_play_video_refuses_an_unlabeled_row_of_several_cameras(
    dataset: Dataset, tmp_path: Path, asked: str | None
) -> None:
    _add_variants(dataset, "", sequences=("s",))

    with pytest.raises(CameraUnknown, match="mosaic reconcile") as refused:
        _ = _play(dataset, tmp_path / "out.mp4", camera=asked)

    assert refused.value.reason == "camera_unknown"
    assert not (tmp_path / "out.mp4").exists()


def test_play_video_with_spec_draws_the_camera_of_the_variant_it_names(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_row(dataset, _LEFT, "s", "left")
    _add_row(dataset, _RIGHT, "s", "right")

    written = play_video_with_spec(
        dataset,
        "",
        "s",
        {},
        {},
        output_path=tmp_path / "spec.mp4",
        tracks_run_id=_RIGHT,
        hide_unlabeled=True,
    )

    assert written is not None
    assert _camera_drawn(dataset, written) == "right"


def test_play_video_draws_a_supplied_overlay_of_one_camera_as_asked(
    tmp_path: Path, requires_ffmpeg: None
) -> None:
    """Two variants leave the drawn one unknown, which one camera does not need."""
    ds = make_dataset(tmp_path / "ds")
    _ = write_painted_entry(ds, "s", [(_FRAMES, 30.0)], paint_frame_code, size=_SIZE)
    _add_row(ds, _LEFT, "s", "")
    _add_row(ds, _UNLABELED, "s", "")

    written = play_video(
        ds,
        "",
        "s",
        feature_runs={},
        overlay_data={"per_frame": {}},
        output_path=tmp_path / "out.mp4",
    )

    assert written is not None and written.is_file()


def test_play_video_asks_which_variant_a_supplied_overlay_draws(
    dataset: Dataset, tmp_path: Path
) -> None:
    _add_variants(dataset, sequences=("s",))

    with pytest.raises(ValueError, match="pass tracks_run_id=") as refused:
        _ = play_video(
            dataset,
            "",
            "s",
            feature_runs={},
            overlay_data={"per_frame": {}},
            output_path=tmp_path / "out.mp4",
            camera="left",
        )

    assert "reconcile" not in str(refused.value)
    assert not (tmp_path / "out.mp4").exists()


def _play_supplied(ds: Dataset, out: Path, camera: str | None) -> None:
    _ = play_video(
        ds,
        "",
        "s",
        feature_runs={},
        overlay_data={"per_frame": {}},
        output_path=out,
        camera=camera,
    )


def test_a_supplied_overlay_over_a_blank_and_a_known_row_asks_for_the_variant(
    dataset: Dataset, tmp_path: Path
) -> None:
    """The overlay may hold the positions of either row."""
    _ = add_recorded_variant(dataset, "trex", ("", "s"))
    _ = add_recorded_variant(dataset, "trex", ("", "s"), camera="left")

    with pytest.raises(ValueError, match="pass tracks_run_id="):
        _play_supplied(dataset, tmp_path / "out.mp4", None)

    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("asked", [None, "right"], ids=["unset", "asked"])
def test_a_supplied_overlay_over_a_blank_row_alone_is_refused(
    dataset: Dataset, tmp_path: Path, asked: str | None
) -> None:
    _ = add_recorded_variant(dataset, "trex", ("", "s"))

    with pytest.raises(CameraUnknown):
        _play_supplied(dataset, tmp_path / "out.mp4", asked)

    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("labeled", [_LEFT, _RIGHT], ids=["other-camera", "same"])
def test_play_video_draws_the_labels_of_its_camera_only(
    dataset: Dataset, tmp_path: Path, labeled: str
) -> None:
    _add_variants(dataset, sequences=("s",))
    smoothed = run_feature(dataset, TrajectorySmooth(), tracks_run_id=labeled)
    out = tmp_path / "out.mp4"

    def play() -> Path | None:
        return play_video(
            dataset,
            "",
            "s",
            feature_runs={smoothed.feature: smoothed.run_id},
            output_path=out,
            tracks_run_id=_RIGHT,
        )

    if labeled == _RIGHT:
        assert play() == out
        assert _camera_drawn(dataset, out) == "right"
        return
    with pytest.raises(CameraUnknown, match="Read inputs of one camera") as refused:
        _ = play()
    assert refused.value.reason == "camera_unknown"
    assert not out.exists()
