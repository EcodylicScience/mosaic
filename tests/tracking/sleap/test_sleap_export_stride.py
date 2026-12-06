"""The stride check of an exported SLEAP input, apart from the ops that call it.

sleap-nn below 0.4 resizes an exported input to ``int(size * scale)`` and does not
pad it to the model's ``max_stride``, so a size that is not a multiple of it
shifts the keypoints.
"""

from __future__ import annotations

import pytest

from mosaic.tracking.sleap.stride import ScaledInput, require_stride_aligned_inputs


def _frame(height: int, *, scale: float = 0.5, stride: int = 16) -> ScaledInput:
    return ScaledInput(
        name="model", kind="frame", height=height, width=640, scale=scale, stride=stride
    )


def test_a_size_is_truncated_to_a_whole_number_as_sleap_nn_does() -> None:
    with pytest.raises(ValueError, match=r"571 scaled by 0\.5 is 285"):
        require_stride_aligned_inputs([_frame(571)], sleap_nn_version="0.3.5")


def test_a_size_that_scales_to_a_multiple_of_the_stride_is_accepted() -> None:
    require_stride_aligned_inputs([_frame(576), _frame(577)], sleap_nn_version="0.3.5")


def test_every_misaligned_axis_of_every_input_is_named() -> None:
    inputs = [
        ScaledInput(
            name="centroid", kind="frame", height=570, width=650, scale=0.5, stride=16
        ),
        ScaledInput(
            name="instance", kind="crop", height=100, width=96, scale=1.0, stride=16
        ),
    ]

    with pytest.raises(ValueError) as caught:
        require_stride_aligned_inputs(inputs, sleap_nn_version="0.3.5")

    message = str(caught.value)
    assert "centroid" in message
    assert "frame height 570 scaled by 0.5 is 285" in message
    assert "frame width 650 scaled by 0.5 is 325" in message
    assert "instance" in message
    assert "crop height 100 scaled by 1.0 is 100" in message
    assert "crop width" not in message


@pytest.mark.parametrize("version", ["0.4.0", "0.4.0a0", "0.4.2", "0.5.0"])
def test_a_release_that_pads_the_input_is_not_judged(version: str) -> None:
    require_stride_aligned_inputs([_frame(570)], sleap_nn_version=version)


@pytest.mark.parametrize("version", ["0.3.5", "0.3.5rc1", "0.2.0", ""])
def test_a_release_below_0_4_or_without_a_release_number_is_judged(
    version: str,
) -> None:
    with pytest.raises(ValueError, match=r"below 0\.4\.0 do not pad"):
        require_stride_aligned_inputs([_frame(570)], sleap_nn_version=version)


def test_the_advice_follows_the_kind_of_each_problem() -> None:
    frame = _frame(570)
    crop = ScaledInput(
        name="instance", kind="crop", height=100, width=96, scale=1.0, stride=16
    )

    with pytest.raises(ValueError) as only_frame:
        require_stride_aligned_inputs([frame], sleap_nn_version="0.3.5")
    with pytest.raises(ValueError) as only_crop:
        require_stride_aligned_inputs([crop], sleap_nn_version="0.3.5")
    with pytest.raises(ValueError) as both:
        require_stride_aligned_inputs([frame, crop], sleap_nn_version="0.3.5")

    assert "Crop or pad the media" in str(only_frame.value)
    assert "crop_size" not in str(only_frame.value)
    assert "Train the centered_instance model" in str(only_crop.value)
    assert "scaled by the model's scale" in str(only_crop.value)
    assert "pad the media" not in str(only_crop.value)
    assert "Crop or pad the media" in str(both.value)
    assert "Train the centered_instance model" in str(both.value)
    for caught in (only_frame, only_crop, both):
        assert 'runtime="checkpoint"' in str(caught.value)
