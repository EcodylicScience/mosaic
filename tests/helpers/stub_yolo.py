"""A ``YOLO`` that needs numpy alone, for a runner that predicts on real frames.

The weights file holds the model's task, ``pose``, ``detect`` or ``locate``. The
model finds one animal in every frame, at a horizontal position that is the
frame's mean pixel, so a table tells which frames it was made from.

:mod:`tests.helpers.stub_environment` writes this module's source as the
``ultralytics`` package of a runner's own process. It therefore imports nothing
from the suite or from mosaic.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


class StubArray:
    """An Ultralytics ``Boxes``, ``Keypoints`` or ``Locations``: one array."""

    def __init__(self, data: np.ndarray) -> None:
        self.data: np.ndarray = data

    @property
    def id(self) -> np.ndarray | None:
        """The track ids of a tracked ``Boxes``, its fifth column."""
        tracked = self.data.ndim == 2 and self.data.shape[1] >= 7
        return self.data[:, 4] if tracked else None

    def cpu(self) -> StubArray:
        return self

    def numpy(self) -> StubArray:
        return self


class StubResult:
    """One frame's ``Results`` for a model of *task*."""

    names: dict[int, str] = {0: "animal"}

    def __init__(self, task: str, mean: float, *, tracked: bool) -> None:
        identity = [1.0] if tracked else []
        box = [mean, 2.0, mean + 4.0, 6.0, *identity, 0.9, 0.0]
        keypoints = [[[mean, 3.0, 0.8], [mean, 4.0, 0.8]]]
        self.boxes: StubArray = StubArray(np.array([box]))
        self.keypoints: StubArray | None = (
            StubArray(np.array(keypoints)) if task == "pose" else None
        )
        self.locations: StubArray | None = (
            StubArray(np.array([[mean, 3.0, 0.9, 0.0]])) if task == "locate" else None
        )


class YOLO:
    """Weights whose file holds their task."""

    def __init__(self, path: str) -> None:
        self.task: str = Path(path).read_text().strip()

    def track(
        self, source: Sequence[np.ndarray], **_kwargs: object
    ) -> list[StubResult]:
        return [
            StubResult(self.task, float(np.mean(frame)), tracked=True)
            for frame in source
        ]

    def predict(
        self, source: Sequence[np.ndarray], **_kwargs: object
    ) -> list[StubResult]:
        return [
            StubResult(self.task, float(np.mean(frame)), tracked=False)
            for frame in source
        ]
