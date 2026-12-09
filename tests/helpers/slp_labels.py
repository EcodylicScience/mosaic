"""Write a small SLEAP labels file (``.slp``) with ``sleap_io``, for the readers of one.

:func:`slp_labels` builds a :class:`sleap_io.Labels` of one video and one
skeleton from the instances a test lists frame by frame and the events it lists,
and :func:`write_slp` saves it. A test that needs a file the readers refuse, such
as one with two videos, changes the labels before it saves them. Every file is
written by a test, and none is recorded. :func:`write_pkg_slp` saves a package
(``.pkg.slp``) that embeds the frames of each video.

``sleap_io`` is imported inside each function, because a test environment without
the ``sleap-io`` extra imports this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from sleap_io.model.labels import Labels

__all__ = [
    "ImageFormat",
    "SlpEvent",
    "SlpInstance",
    "slp_labels",
    "write_pkg_slp",
    "write_slp",
]

ImageFormat = Literal["png", "hdf5"]
"""The format that a package stores its embedded frames in."""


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


@dataclass(frozen=True, slots=True)
class SlpEvent:
    """One user event of a labels file: a bout of one behavior.

    Attributes:
        action: The name of its event type.
        subject: The name of the track that acts, ``None`` for an event of no
            track.
        target: The name of the track acted on, ``None`` for a self-directed event.
        start_frame: The first frame, inclusive.
        end_frame: The last frame, inclusive.
    """

    action: str
    subject: str | None
    target: str | None
    start_frame: int
    end_frame: int


def slp_labels(
    frames: Mapping[int, Sequence[SlpInstance]],
    *,
    nodes: Sequence[str],
    tracks: Sequence[str],
    provenance: Mapping[str, object] | None = None,
    events: Sequence[SlpEvent] = (),
    event_types: Sequence[str] = (),
) -> Labels:
    """Return the labels of one video holding *frames*.

    Args:
        frames: The instances of each labeled frame, by frame index. A frame with
            no instance is still a labeled frame.
        nodes: The skeleton's node names, in order.
        tracks: The names of the file's tracks, in order. An instance names its
            track by one of them.
        provenance: The file's provenance mapping.
        events: The file's events. An event names its tracks by one of *tracks*.
        event_types: The names of the event types that the file's catalog holds
            beside those of *events*, which have no bout.

    Returns:
        The labels, unsaved.
    """
    from sleap_io.model.event import Event, EventType, UserEvent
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
    built_events: list[Event] = [
        UserEvent(
            type=event.action,
            video=video,
            start_frame=event.start_frame,
            end_frame=event.end_frame,
            subject=None if event.subject is None else track_by_name[event.subject],
            target=None if event.target is None else track_by_name[event.target],
        )
        for event in events
    ]
    return Labels(
        labeled,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(track_by_name.values()),
        events=built_events,
        event_types=[EventType(name) for name in event_types],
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


def write_pkg_slp(path: Path, labels: Labels, image_format: ImageFormat) -> Path:
    """Save *labels* at *path* as a package that embeds the frames of each video.

    For each video it writes one small PNG per frame, up to the video's highest
    labeled frame index, into ``<path.parent>/<video file stem>_frames/``
    (``video.mp4`` gives ``video_frames/``), and embeds them. *labels* itself is
    not changed.

    ``save_slp`` takes no image format and embeds in PNG. The frames are embedded
    into a staging file with ``embed_frames``, which takes one. ``save_slp`` does
    not re-embed frames that are stored as an ``hdf5`` array, so each video is
    then pointed at its group of the staging file by its metadata alone
    (``open_videos=False`` does the same for a file that is read) and
    ``save_slp(embed=None)`` copies the group into the package, whatever its
    format.

    Args:
        path: The package to write, such as ``clip.pkg.slp``.
        labels: The labels, from :func:`slp_labels` or changed after it.
        image_format: The format of the embedded frames.

    Returns:
        *path*.
    """
    from sleap_io.io.main import save_slp
    from sleap_io.io.slp import embed_frames
    from sleap_io.io.video_reading import HDF5Video
    from sleap_io.model.video import Video

    packaged = labels.copy()
    last_frame: dict[int, int] = {}
    for labeled in packaged.labeled_frames:
        key = id(labeled.video)
        last_frame[key] = max(last_frame.get(key, -1), labeled.frame_idx)
    for video in list(packaged.videos):
        name = video.filename if isinstance(video.filename, str) else video.filename[0]
        folder = path.parent / f"{Path(name).stem}_frames"
        folder.mkdir(exist_ok=True)
        images: list[str] = []
        for index in range(last_frame.get(id(video), -1) + 1):
            image = folder / f"{index:06d}.png"
            pixels = np.full((8, 8), index % 256, dtype=np.uint8)
            Image.fromarray(pixels).save(image)
            images.append(str(image))
        packaged.replace_videos(
            video_map={video: Video(filename=images, open_backend=True)}
        )
    staging = path.with_name(f"{path.stem}.staging.slp")
    embed_frames(
        str(staging),
        packaged,
        [(labeled.video, labeled.frame_idx) for labeled in packaged.labeled_frames],
        image_format=image_format,
        verbose=False,
    )
    for video in list(packaged.videos):
        backend = video.backend
        assert isinstance(backend, HDF5Video)
        metadata = {
            "type": "HDF5Video",
            "shape": list(video.shape or ()),
            "filename": ".",
            "dataset": backend.dataset,
            "input_format": "channels_last",
            "convert_range": False,
            "has_embedded_images": image_format != "hdf5",
            "grayscale": True,
            "fps": None,
        }
        packaged.replace_videos(
            video_map={
                video: Video(
                    filename=str(staging),
                    backend_metadata=metadata,
                    source_video=video.source_video,
                    open_backend=False,
                )
            }
        )
    save_slp(packaged, str(path), embed=None, verbose=False)
    staging.unlink()
    return path
