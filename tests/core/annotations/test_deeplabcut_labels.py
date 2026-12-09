"""Reading DeepLabCut and Lightning Pose label files as an annotation set."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from PIL import Image
import pytest

from mosaic.core.annotations.model import AnnotationSet
from mosaic.core.annotations.readers import read_deeplabcut_labels

from tests.helpers import write_dlc_csv, write_dlc_labels

_BODYPARTS = ["snout", "neck", "tail"]
_NAMES = ["img000.png", "img001.png", "img002.png"]
_SIZES = [(40, 30), (64, 48), (50, 20)]
_NAN = np.nan
# Row 0 places nothing, row 1 places everything, row 2 leaves the neck unplaced.
_PAIRS: npt.NDArray[np.float64] = np.array(
    [
        [[_NAN, _NAN], [_NAN, _NAN], [_NAN, _NAN]],
        [[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]],
        [[7.0, 8.0], [_NAN, _NAN], [9.0, 10.0]],
    ]
)

Layout = Literal["csv", "csv3", "h5", "h53"]
_LAYOUTS: list[Layout] = ["csv", "csv3", "h5", "h53"]


def _images(root: Path, directory: str) -> None:
    """Small images of known, distinct sizes under ``root/directory``."""
    (root / directory).mkdir(parents=True, exist_ok=True)
    for name, size in zip(_NAMES, _SIZES, strict=True):
        Image.new("RGB", size).save(root / directory / name)


def _project(tmp_path: Path, layout: Layout) -> Path:
    """A DeepLabCut project with three images and its label file in ``layout``."""
    _images(tmp_path, "labeled-data/video")
    suffix = ".h5" if layout.startswith("h5") else ".csv"
    path = tmp_path / "labeled-data" / "video" / f"CollectedData_me{suffix}"
    write_dlc_labels(
        path,
        [f"labeled-data/video/{name}" for name in _NAMES],
        _BODYPARTS,
        _PAIRS,
        path_columns=3 if layout.endswith("3") else 1,
    )
    return path


def _summary(
    annotations: AnnotationSet,
) -> list[tuple[int, int, int, list[list[tuple[float, float, int]]]]]:
    """Each frame's size, frame index and objects as plain values, NaN as -1."""
    return [
        (
            frame.width,
            frame.height,
            frame.frame_index,
            [
                [
                    (
                        -1.0 if math.isnan(point.x) else point.x,
                        -1.0 if math.isnan(point.y) else point.y,
                        point.visibility,
                    )
                    for point in obj.keypoints
                ]
                for obj in frame.objects
            ],
        )
        for frame in annotations.frames
    ]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_each_layout_gives_the_same_set(tmp_path: Path, layout: Layout) -> None:
    annotations = read_deeplabcut_labels(_project(tmp_path, layout))

    assert annotations.schema.names == tuple(_BODYPARTS)
    assert annotations.source_format == "deeplabcut"
    assert annotations.categories == ("animal",)
    assert _summary(annotations) == [
        (40, 30, 0, []),
        (64, 48, 1, [[(1.5, 2.5, 2), (3.5, 4.5, 2), (5.5, 6.5, 2)]]),
        (50, 20, 2, [[(7.0, 8.0, 2), (-1.0, -1.0, 0), (9.0, 10.0, 2)]]),
    ]
    assert [frame.image_path for frame in annotations.frames] == [
        Path("labeled-data/video") / name for name in _NAMES
    ]
    assert {frame.video for frame in annotations.frames} == {"video"}
    assert annotations.image_root == tmp_path


@pytest.mark.parametrize("suffix", [".csv", ".h5"])
def test_a_windows_row_path_reads_as_the_slash_form(
    tmp_path: Path, suffix: str
) -> None:
    _images(tmp_path, "labeled-data/video")
    path = tmp_path / "labeled-data" / "video" / f"CollectedData_me{suffix}"
    write_dlc_labels(
        path,
        [f"labeled-data\\video\\{name}" for name in _NAMES],
        _BODYPARTS,
        _PAIRS,
    )

    annotations = read_deeplabcut_labels(path)

    assert [frame.image_path for frame in annotations.frames] == [
        Path("labeled-data/video") / name for name in _NAMES
    ]
    assert {frame.video for frame in annotations.frames} == {"video"}
    assert [frame.frame_index for frame in annotations.frames] == [0, 1, 2]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_an_unplaced_keypoint_is_absent_and_a_placed_one_is_visible(
    tmp_path: Path, layout: Layout
) -> None:
    annotations = read_deeplabcut_labels(_project(tmp_path, layout))

    (obj,) = annotations.frames[2].objects
    assert obj.keypoints[1].visibility == 0
    assert not obj.keypoints[1].is_placed
    assert [point.visibility for point in obj.keypoints[::2]] == [2, 2]
    assert obj.track_id == ""


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_a_row_with_nothing_placed_is_an_annotated_empty_frame(
    tmp_path: Path, layout: Layout
) -> None:
    annotations = read_deeplabcut_labels(_project(tmp_path, layout))

    assert annotations.frames[0].objects == ()
    assert len(annotations.frames) == 3


def test_a_flat_lightning_pose_project_has_no_video(tmp_path: Path) -> None:
    _images(tmp_path, "labeled-data")
    path = tmp_path / "CollectedData.csv"
    write_dlc_labels(
        path, [f"labeled-data/{name}" for name in _NAMES], _BODYPARTS, _PAIRS
    )

    annotations = read_deeplabcut_labels(path)

    assert annotations.image_root == tmp_path
    assert {frame.video for frame in annotations.frames} == {""}
    assert [frame.frame_index for frame in annotations.frames] == [0, 1, 2]
    assert [frame.image_path for frame in annotations.frames] == [
        Path("labeled-data") / name for name in _NAMES
    ]
    assert [(frame.width, frame.height) for frame in annotations.frames] == _SIZES
    assert [len(frame.objects) for frame in annotations.frames] == [0, 1, 1]


def test_a_name_that_is_not_img_digits_has_no_frame_index(tmp_path: Path) -> None:
    (tmp_path / "labeled-data" / "v").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(tmp_path / "labeled-data" / "v" / "frame7.png")
    path = tmp_path / "CollectedData.csv"
    write_dlc_labels(
        path, ["labeled-data/v/frame7.png"], ["a"], np.array([[[1.0, 2.0]]])
    )

    (frame,) = read_deeplabcut_labels(path).frames

    assert frame.frame_index == -1
    assert frame.video == "v"


def test_a_path_outside_labeled_data_has_no_video(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "img3.png")
    path = tmp_path / "CollectedData.csv"
    write_dlc_labels(path, ["img3.png"], ["a"], np.array([[[1.0, 2.0]]]))

    (frame,) = read_deeplabcut_labels(path).frames

    assert frame.video == ""
    assert frame.frame_index == 3
    assert frame.image_path == Path("img3.png")


def test_an_explicit_image_root_wins(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _images(project, "labeled-data/video")
    path = tmp_path / "elsewhere" / "CollectedData_me.csv"
    write_dlc_labels(
        path,
        [f"labeled-data/video/{name}" for name in _NAMES],
        _BODYPARTS,
        _PAIRS,
    )

    annotations = read_deeplabcut_labels(path, image_root=project)

    assert annotations.image_root == project
    assert [(frame.width, frame.height) for frame in annotations.frames] == _SIZES


def test_a_missing_image_is_refused_with_its_path_and_the_root(
    tmp_path: Path,
) -> None:
    path = _project(tmp_path, "csv")
    (tmp_path / "labeled-data" / "video" / "img001.png").unlink()

    with pytest.raises(FileNotFoundError) as refusal:
        _ = read_deeplabcut_labels(path)

    assert "labeled-data/video/img001.png" in str(refusal.value)
    assert str(tmp_path) in str(refusal.value)


def test_a_category_names_every_object(tmp_path: Path) -> None:
    annotations = read_deeplabcut_labels(_project(tmp_path, "csv"), category="mouse")

    assert annotations.categories == ("mouse",)
    assert {obj.category for frame in annotations.frames for obj in frame.objects} == {
        "mouse"
    }


def test_a_skeleton_names_edges_by_keypoint(tmp_path: Path) -> None:
    annotations = read_deeplabcut_labels(
        _project(tmp_path, "csv"), skeleton=(("snout", "neck"), ("neck", "tail"))
    )

    assert annotations.schema.skeleton == ((0, 1), (1, 2))


def test_an_unknown_skeleton_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ear"):
        _ = read_deeplabcut_labels(
            _project(tmp_path, "csv"), skeleton=(("snout", "ear"),)
        )


def test_a_prediction_table_with_likelihood_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    _ = write_dlc_csv(path, _BODYPARTS, n_frames=3)

    with pytest.raises(ValueError, match="deeplabcut track converter"):
        _ = read_deeplabcut_labels(path)


def test_a_table_indexed_by_frame_number_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    _ = path.write_text(
        "\n".join(
            ["scorer,S,S", "bodyparts,a,a", "coords,x,y", "0,1.0,2.0", "1,3.0,4.0"]
        )
    )

    with pytest.raises(ValueError, match="deeplabcut track converter"):
        _ = read_deeplabcut_labels(path)


# Row 0: m1 places everything and m2 nothing. Row 1: both place everything.
# Row 2: m1 places nothing and m2 leaves its neck unplaced.
_TWO_ANIMALS: npt.NDArray[np.float64] = np.stack(
    [
        np.stack([_PAIRS[1], _PAIRS[0]]),
        np.stack([_PAIRS[1] + 10.0, _PAIRS[1] + 20.0]),
        np.stack([_PAIRS[0], _PAIRS[2]]),
    ]
)
_UNIQUE_PAIRS: npt.NDArray[np.float64] = np.array(
    [[[1.0, 1.0]], [[2.0, 2.0]], [[_NAN, _NAN]]]
)


def _multi_animal_project(
    tmp_path: Path,
    *,
    suffix: Literal[".csv", ".h5"] = ".csv",
    unique: bool = False,
) -> Path:
    """A project whose label file has two individuals, and a ``single`` block."""
    _images(tmp_path, "labeled-data/video")
    path = tmp_path / "labeled-data" / "video" / f"CollectedData_me{suffix}"
    write_dlc_labels(
        path,
        [f"labeled-data/video/{name}" for name in _NAMES],
        _BODYPARTS,
        _TWO_ANIMALS,
        individuals=["m1", "m2"],
        unique_bodyparts=["feeder"] if unique else [],
        unique_values=_UNIQUE_PAIRS if unique else None,
    )
    return path


@pytest.mark.parametrize("suffix", [".csv", ".h5"])
def test_each_individual_with_a_placed_keypoint_is_one_object(
    tmp_path: Path, suffix: Literal[".csv", ".h5"]
) -> None:
    annotations = read_deeplabcut_labels(_multi_animal_project(tmp_path, suffix=suffix))

    assert annotations.schema.names == tuple(_BODYPARTS)
    assert [
        [(obj.track_id, obj.keypoints[0].x) for obj in frame.objects]
        for frame in annotations.frames
    ] == [[("m1", 1.5)], [("m1", 11.5), ("m2", 21.5)], [("m2", 7.0)]]


def test_an_individual_with_nothing_placed_in_a_row_is_no_object(
    tmp_path: Path,
) -> None:
    annotations = read_deeplabcut_labels(_multi_animal_project(tmp_path))

    assert [len(frame.objects) for frame in annotations.frames] == [1, 2, 1]
    (second,) = annotations.frames[2].objects
    assert not second.keypoints[1].is_placed


def test_unique_bodyparts_are_refused_by_name(tmp_path: Path) -> None:
    path = _multi_animal_project(tmp_path, unique=True)

    with pytest.raises(ValueError, match="feeder") as refusal:
        _ = read_deeplabcut_labels(path)

    assert "drop_unique_bodyparts" in str(refusal.value)


@pytest.mark.parametrize("suffix", [".csv", ".h5"])
def test_dropping_unique_bodyparts_reads_the_animals_only(
    tmp_path: Path, suffix: Literal[".csv", ".h5"]
) -> None:
    path = _multi_animal_project(tmp_path, suffix=suffix, unique=True)

    annotations = read_deeplabcut_labels(path, drop_unique_bodyparts=True)

    assert annotations.schema.names == tuple(_BODYPARTS)
    assert [len(frame.objects) for frame in annotations.frames] == [1, 2, 1]
    assert all(
        len(obj.keypoints) == len(_BODYPARTS)
        for frame in annotations.frames
        for obj in frame.objects
    )


def test_the_flag_changes_nothing_without_unique_bodyparts(tmp_path: Path) -> None:
    path = _multi_animal_project(tmp_path)

    kept = read_deeplabcut_labels(path, drop_unique_bodyparts=True)

    assert _summary(kept) == _summary(read_deeplabcut_labels(path))


def test_individuals_with_different_bodyparts_are_refused(tmp_path: Path) -> None:
    _images(tmp_path, "labeled-data/video")
    path = tmp_path / "CollectedData_me.csv"
    path.write_text(
        "\n".join(
            [
                "scorer,me,me,me,me,me,me",
                "individuals,m1,m1,m1,m1,m2,m2",
                "bodyparts,snout,snout,neck,neck,snout,snout",
                "coords,x,y,x,y,x,y",
                "labeled-data/video/img000.png,1,2,3,4,5,6",
            ]
        )
    )

    with pytest.raises(ValueError, match="m2"):
        _ = read_deeplabcut_labels(path)
