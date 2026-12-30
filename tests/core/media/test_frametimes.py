"""``frametimes.npy`` holds two rows: each frame's number and its time."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from mosaic_media import MediaProbeError

from mosaic.core.media.frametimes import read_frametimes_npy

NUMBERS = (1.0, 2.0, 3.0, 4.0, 5.0)
TIMES = (0.0, 0.1, 0.2, 0.2, 0.5)


def _write(tmp_path: Path, array: npt.NDArray[np.generic]) -> Path:
    path = tmp_path / "frametimes.npy"
    np.save(path, array)
    return path


def _rows(
    numbers: Sequence[float] = NUMBERS, times: Sequence[float] = TIMES
) -> npt.NDArray[np.float64]:
    return np.array([numbers, times], dtype=np.float64)


def test_both_rows_are_returned(tmp_path: Path) -> None:
    numbers, times = read_frametimes_npy(_write(tmp_path, _rows()))
    assert numbers.dtype == np.int64
    assert numbers.tolist() == [1, 2, 3, 4, 5]
    assert times.dtype == np.float64
    assert times.tolist() == list(TIMES)


@pytest.mark.parametrize(
    ("array", "named"),
    [
        (_rows().T, "shape"),
        (np.array(NUMBERS), "shape"),
        (_rows(numbers=(1.0, 2.0, 3.5, 4.0, 5.0)), "whole"),
        (_rows(numbers=(1.0, 2.0, float("nan"), 4.0, 5.0)), "whole"),
        (_rows(numbers=(1.0, 2.0, 2.0, 4.0, 5.0)), "increas"),
        (_rows(times=(0.0, 0.1, 0.3, 0.2, 0.5)), "decrease"),
        (_rows(times=(0.0, 0.1, float("nan"), 0.2, 0.5)), "finite"),
        (_rows().astype(object), "numbers"),
        (_rows().astype(str), "numbers"),
    ],
    ids=[
        "transposed",
        "one-row",
        "fraction",
        "number-nan",
        "repeated",
        "time-back",
        "time-nan",
        "object",
        "text",
    ],
)
def test_a_wrong_array_is_refused_with_the_file_named(
    tmp_path: Path, array: npt.NDArray[np.generic], named: str
) -> None:
    path = _write(tmp_path, array)
    with pytest.raises(MediaProbeError) as refusal:
        _ = read_frametimes_npy(path)
    assert str(path) in str(refusal.value)
    assert named in str(refusal.value).replace(str(path), "")


@pytest.mark.parametrize("content", [b"", b"not an array"], ids=["empty", "text"])
def test_a_file_that_is_no_array_is_refused(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "frametimes.npy"
    _ = path.write_bytes(content)
    with pytest.raises(MediaProbeError) as refusal:
        _ = read_frametimes_npy(path)
    assert str(path) in str(refusal.value)
