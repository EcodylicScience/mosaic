"""Write a small SLEAP labels file (``.slp``) with ``sleap_io``, for the readers of one.

:func:`slp_labels` builds a :class:`sleap_io.Labels` of one video and one
skeleton from the instances a test lists frame by frame, and :func:`write_slp`
saves it. A test that needs a file the readers refuse, such as one with two videos,
changes the labels before it saves them. Every file is written by a test, and none
is recorded.

``sleap_io`` is imported inside each function, because a test environment without
the ``sleap-io`` extra imports this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sleap_io.model.labels import Labels

__all__ = ["SlpInstance", "slp_labels", "write_slp"]


@dataclass(frozen=True, slots=True)
class SlpInstance:
    """One instance of a labeled frame.

    Attributes:
        track: The name of its track, ``None`` for an untracked instance.
        points: One ``(x, y)`` per node, ``NaN`` for a node that is not labeled.
        predicted: Whether it is a predicted instance and not a user instance.
        scores: A predicted instance's score per node, ``None`` for none.
    """

    track: str | None
    points: Sequence[tuple[float, float]]
    predicted: bool = False
    scores: Sequence[float] | None = None


def slp_labels(
    frames: Mapping[int, Sequence[SlpInstance]],
    *,
    nodes: Sequence[str],
    tracks: Sequence[str],
    provenance: Mapping[str, object] | None = None,
) -> Labels:
    """Return the labels of one video holding *frames*.

    Args:
        frames: The instances of each labeled frame, by frame index. A frame with
            no instance is still a labeled frame.
        nodes: The skeleton's node names, in order.
        tracks: The names of the file's tracks, in order. An instance names its
            track by one of them.
        provenance: The file's provenance mapping.

    Returns:
        The labels, unsaved.
    """
    from sleap_io.model.instance import Instance, PredictedInstance, Track
    from sleap_io.model.labeled_frame import LabeledFrame
    from sleap_io.model.labels import Labels
    from sleap_io.model.skeleton import Node, Skeleton
    from sleap_io.model.video import Video

    skeleton = Skeleton([Node(name) for name in nodes])
    track_by_name = {name: Track(name) for name in tracks}
    video = Video(filename="video.mp4", open_backend=False)
    labeled: list[LabeledFrame] = []
    for frame_idx, instances in sorted(frames.items()):
        built: list[Instance | PredictedInstance] = []
        for item in instances:
            track = None if item.track is None else track_by_name[item.track]
            points = np.asarray(item.points, dtype=np.float64)
            if item.predicted:
                scores = None if item.scores is None else np.asarray(item.scores)
                built.append(
                    PredictedInstance.from_numpy(
                        points, skeleton, point_scores=scores, score=1.0, track=track
                    )
                )
            else:
                built.append(Instance.from_numpy(points, skeleton, track=track))
        labeled.append(LabeledFrame(video, frame_idx, built))
    return Labels(
        labeled,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(track_by_name.values()),
        provenance=dict(provenance or {}),
    )


def write_slp(path: Path, labels: Labels) -> Path:
    """Save *labels* at *path* and return *path*.

    Args:
        path: The file to write.
        labels: The labels, from :func:`slp_labels` or changed after it.
    """
    from sleap_io.io.main import save_slp

    save_slp(labels, str(path), embed=False, verbose=False)
    return path
