"""A crop's heading, its center and where it is equalized.

A row whose heading is missing used to be cut unrotated, and with a center offset
its center still moved along +x. It now takes the nearest row's heading, in both
crop features. ``interaction-crop-pipeline`` can also take its center from two
named columns, and with ``clahe_tile_px`` equalize the region it reads before
rotating it, in tiles of a set size.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.behavior.visualization_library.helpers import fill_missing_headings
from mosaic.behavior.visualization_library.interaction_crop import (
    InteractionCropPipeline,
)
from mosaic.core.media.preprocess.appearance import apply_clahe, make_clahe, to_gray

NAN = float("nan")
_CROPS = (EgocentricCrop, InteractionCropPipeline)


def _table(angles: list[float]) -> pd.DataFrame:
    n = len(angles)
    frame = np.arange(n, dtype=np.int64)
    return pd.DataFrame(
        {
            "frame": frame,
            "time": frame / 30.0,
            "id": np.zeros(n, dtype=np.int64),
            "group": "g",
            "sequence": "s",
            "X": np.full(n, 100.0),
            "Y": np.full(n, 50.0),
            "ANGLE": np.asarray(angles, dtype=float),
            "X#head": 200.0 + frame,
            "Y#head": 80.0 + frame,
        }
    )


def test_a_missing_heading_takes_the_nearest_rows_and_the_earlier_on_a_tie() -> None:
    angles = np.array([NAN, 0.5, NAN, NAN, 1.5, NAN, NAN, NAN, 2.5, NAN])

    filled, has_heading = fill_missing_headings(angles)

    assert filled.tolist() == [0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5]
    assert has_heading.all()


def test_without_any_heading_every_row_is_unrotated_and_has_none() -> None:
    filled, has_heading = fill_missing_headings(np.full(4, NAN))

    assert filled.tolist() == [0.0] * 4
    assert not has_heading.any()


@pytest.mark.parametrize("crop", _CROPS, ids=lambda c: c.name)
def test_a_crop_with_a_missing_heading_faces_and_moves_as_its_neighbor(
    crop: type[EgocentricCrop] | type[InteractionCropPipeline],
) -> None:
    feature = crop(
        params={"center_mode": "xy", "angle_col": "ANGLE", "center_offset_px": 10.0}
    )

    angles, cx, cy = feature.precompute_geometry(
        _table([np.pi / 2, NAN, np.pi / 2]), False
    )

    assert angles == pytest.approx([np.pi / 2] * 3)
    # The offset moves the center along +y, the heading, never along +x.
    assert cx == pytest.approx([100.0] * 3)
    assert cy == pytest.approx([60.0] * 3)


@pytest.mark.parametrize("crop", _CROPS, ids=lambda c: c.name)
def test_a_crop_without_any_heading_is_not_offset(
    crop: type[EgocentricCrop] | type[InteractionCropPipeline],
) -> None:
    feature = crop(
        params={"center_mode": "xy", "angle_col": "ANGLE", "center_offset_px": 10.0}
    )

    angles, cx, cy = feature.precompute_geometry(_table([NAN, NAN]), False)

    assert angles == pytest.approx([0.0, 0.0])
    assert cx == pytest.approx([100.0, 100.0])
    assert cy == pytest.approx([50.0, 50.0])


def test_center_columns_name_the_center_and_the_offset_follows_the_heading() -> None:
    feature = InteractionCropPipeline(
        params={
            "center_columns": ("X#head", "Y#head"),
            "angle_col": "ANGLE",
            "center_offset_px": 22.0,
        }
    )

    _, cx, cy = feature.precompute_geometry(_table([0.0, np.pi / 2]), False)

    assert cx == pytest.approx([222.0, 201.0])
    assert cy == pytest.approx([80.0, 103.0])


def test_center_columns_refuse_a_center_mode_beside_them() -> None:
    with pytest.raises(ValueError, match="center_columns.*center_mode='xy'"):
        _ = InteractionCropPipeline(
            params={"center_columns": ("X#head", "Y#head"), "center_mode": "xy"}
        )


def test_a_clahe_tile_below_one_pixel_is_refused() -> None:
    with pytest.raises(ValueError, match="clahe_tile_px is 0"):
        _ = InteractionCropPipeline(params={"clahe_tile_px": 0})


def _frame() -> npt.NDArray[np.uint8]:
    rows, cols = np.mgrid[0:300, 0:300]
    texture = (rows * 7 + cols * 13 + (rows * cols) % 31) % 256
    image = np.stack([texture, (texture * 3) % 256, (texture * 5) % 256], axis=-1)
    return image.astype(np.uint8)


def test_clahe_tile_px_equalizes_the_region_read_before_rotation() -> None:
    """At heading 0 the crop is the middle of the equalized 120 px region."""
    params: dict[str, object] = {
        "crop_size": (80, 80),
        "margin_factor": 1.5,
        "grayscale": True,
        "use_clahe": True,
        "clahe_clip_limit": 2.56,
        "clahe_tile_px": 25,
    }
    feature = InteractionCropPipeline(params=params)
    frame = _frame()

    crop = feature.extract_crop(frame, (150.0, 150.0), 0.0)

    region = to_gray(frame[90:210, 90:210])
    # 120 px over 25 px tiles is 5 tiles per side.
    expected = apply_clahe(region, make_clahe(2.56, 5))[20:100, 20:100]
    np.testing.assert_array_equal(crop, expected)
    unset = InteractionCropPipeline(params={**params, "clahe_tile_px": None})
    assert not np.array_equal(unset.extract_crop(frame, (150.0, 150.0), 0.0), crop)
