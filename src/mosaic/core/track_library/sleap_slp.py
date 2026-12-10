"""SLEAP labels-file track converter.

Converts a SLEAP labels file (``.slp``) or package (``.pkg.slp``) to the
standardized ``mosaic_v1`` parquet schema, in pixels. The file is read through the
``sleap-io`` package, which the ``sleap-io`` extra installs and which is imported
only when a file is read.
:func:`load_slp` and :func:`track_ids` are the one way that a mosaic module opens
a labels file and names its tracks. A reader of the file's events then matches the
tracks of this converter.

A package is a labels file that embeds frames of its video. It is read as the labels
file it packages: its embedded frames are not opened, its media comes from the
dataset's media sources, and its entry is named by the file's stem less ``.pkg``
(:func:`slp_sequence_from_stem`), so ``clip.pkg.slp`` and ``clip.slp`` name the entry
``clip``.

One file holds one video and one skeleton, and a file of several videos is refused.
Each track of the file is one ``id``, its index in the file's track list, and the
track's name is written in a ``track_name`` column. A frame is the labeled frame's
``frame_idx``.

A file records the poses of a track as user instances (labeled by hand) and as
predicted instances. :attr:`SleapSlpParams.instances` chooses between them where a
track has both on one frame.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field, field_validator

from mosaic.core.params import Declared
from mosaic.core.track_converter import (
    EntryHints,
    KeepEmptyFrames,
    TimedTrackConvertParams,
    TrackConverter,
    conversion_rate,
    register_track_converter,
)
from mosaic.core.track_library.helpers import norm_hint
from mosaic.core.track_library.safe_load import (
    check_hdf5_link,
    check_hdf5_member,
    require_within_limit,
)
from mosaic.core.track_library.sleap import empty_sleap_tracks, track_table

if TYPE_CHECKING:
    from sleap_io.model.instance import Instance, PredictedInstance
    from sleap_io.model.labels import Labels
    from sleap_io.model.skeleton import Skeleton
    from sleap_io.model.video import Video

    from mosaic.optional_dependency import OptionalModule

__all__ = [
    "SleapSlpConverter",
    "SleapSlpParams",
    "frame_count",
    "keypoint_names",
    "load_slp",
    "repeated",
    "require_dense_within_limit",
    "sleap_io_prerequisite",
    "slp_sequence_from_stem",
    "track_ids",
    "video_name",
]


@cache
def sleap_io_prerequisite() -> OptionalModule:
    """Return the prerequisite that names the ``sleap-io`` package.

    Every reader of a labels file lists it, and its ``load`` imports the package
    or refuses with the install line of the extra.

    Built on the first call, because ``optional_dependency`` imports
    ``mosaic.core.pipeline``, which importing ``mosaic.core.track_library`` must
    not load.
    """
    from mosaic.optional_dependency import OptionalModule

    return OptionalModule(
        "sleap_io",
        "sleap-io",
        "reading SLEAP labels files (.slp) and packages (.pkg.slp)",
    )


_KEYPOINTS_DESCRIPTION = (
    "The keypoints to write, by name and in this order, as the columns poseX0, "
    "poseY0, poseX1 and so on. A name that the skeleton lacks is written as NaN. "
    "Unset writes every node of the skeleton in its order. Only a set list is "
    "recorded with the variant."
)

_ALIASES_DESCRIPTION = (
    "Renames a skeleton node, from its name in the file to its name here, before "
    "keypoints selects by name."
)

_INSTANCES_DESCRIPTION = (
    "Which instance a track takes on a frame where it has a user instance and a "
    "predicted one: 'user' takes the user instance, 'predicted' the predicted one, "
    "and 'refuse' fails the conversion. A track with one kind on a frame takes "
    "that one, except under 'refuse'."
)

_UNTRACKED_DESCRIPTION = (
    "What to do with an instance that has no track: 'refuse' fails the "
    "conversion, and 'drop' leaves the instance out."
)

_RATE_KEY_DESCRIPTION = (
    "The key of the file's provenance that holds the frame rate. The rate is fps, "
    "else this key's value, else the entry's measured media rate, else "
    "fallback_fps. Unset reads no key of the file."
)


def repeated(names: Sequence[str]) -> list[str]:
    """Return the names that occur more than once in *names*, sorted."""
    return sorted({name for name in names if names.count(name) > 1})


class SleapSlpParams(TimedTrackConvertParams):
    """Parameters for the SLEAP labels-file converter."""

    keypoints: Annotated[
        list[str] | None,
        Field(min_length=1),
        Declared(_KEYPOINTS_DESCRIPTION, keypoint="name"),
    ] = None
    aliases: Annotated[dict[str, str], Declared(_ALIASES_DESCRIPTION)] = Field(
        default_factory=dict
    )
    instances: Annotated[
        Literal["user", "predicted", "refuse"], Declared(_INSTANCES_DESCRIPTION)
    ] = "user"
    untracked: Annotated[
        Literal["refuse", "drop"], Declared(_UNTRACKED_DESCRIPTION)
    ] = "refuse"
    rate_key: Annotated[str | None, Declared(_RATE_KEY_DESCRIPTION)] = None
    keep_empty_frames: KeepEmptyFrames = False

    @field_validator("keypoints")
    @classmethod
    def _distinct_keypoints(cls, names: list[str] | None) -> list[str] | None:
        if names is not None:
            twice = repeated(names)
            if twice:
                msg = f"keypoints names {twice} more than once"
                raise ValueError(msg)
        return names


_EMBEDDED_FRAMES: Final = re.compile(r"video[0-9]+/video")
"""The member that holds the frames of a video that the file embeds."""


def _check_members(path: Path) -> None:
    """Refuse the labels file at *path* if reading its tables is unsafe, unread.

    Every member except the frames of an embedded video passes
    :func:`~mosaic.core.track_library.safe_load.check_hdf5_member`. It refuses
    a link that leaves the file, external storage and a dataset of objects.
    Variable-length strings pass, because the file stores its JSON and its
    names that way. The bytes that the datasets declare together fit in
    ``raw_array_limit_bytes``. The frames of an embedded video (``videoN/video``)
    pass :func:`~mosaic.core.track_library.safe_load.check_hdf5_link` alone and
    count no bytes, because no reader opens them. The other members under
    ``videoN/``, such as ``source_video/json``, are read and are checked and
    counted like any other.

    The limit bounds bytes and not the objects that ``sleap-io`` builds from
    them. A crafted file can declare millions of rows in unwritten chunks,
    which read as zeros and become as many instances. A variable-length
    string counts only its reference. Its text is unbounded as well.

    Raises:
        UnsafeRawFileError: A member is refused, or the datasets declare more than
            the limit.
        OSError: The file is not HDF5.
    """
    # Deferred for the reason that ``sleap._read_analysis_h5`` gives.
    import h5py

    with h5py.File(str(path), "r") as handle:
        names: list[str] = []
        handle.visit_links(names.append)
        total = 0
        for name in names:
            if _EMBEDDED_FRAMES.fullmatch(name):
                check_hdf5_link(path, handle, name)
            else:
                total += check_hdf5_member(path, handle, name, variable_strings=True)
    require_within_limit(path, total, "its datasets declare")


def load_slp(path: Path) -> Labels:
    """Load the labels file at *path*, without opening its video.

    The file is untrusted. Its members are checked before ``sleap-io`` reads any
    of them (:func:`_check_members`).

    Args:
        path: A SLEAP labels file.

    Returns:
        The labels, with one video.

    Raises:
        MissingOptionalDependency: The ``sleap-io`` extra is not installed.
        UnsafeRawFileError: A member of the file is refused, or the datasets
            declare more than ``raw_array_limit_bytes``.
        ValueError: The file holds other than one video.
        OSError: The file is not HDF5.
    """
    _ = sleap_io_prerequisite().load()
    _check_members(path)
    # Deferred, after the prerequisite names the extra that a missing package needs.
    # ``read_labels`` is what ``sleap_io.load_slp`` calls for a local path. The
    # package binds its names lazily, which leaves them untyped, and ``load_slp``
    # annotates its path parameter without a type argument.
    from sleap_io.io.slp import read_labels

    labels = read_labels(str(path), open_videos=False)
    if len(labels.videos) != 1:
        names = ", ".join(
            video_name(video, index) for index, video in enumerate(labels.videos)
        )
        msg = (
            f"{path} has {len(labels.videos)} videos ({names}), and mosaic reads "
            "one video per file. Save the labels of each video to a file of their "
            "own."
        )
        raise ValueError(msg)
    return labels


def video_name(video: Video, index: int) -> str:
    """Return the name that identifies *video*, the *index*-th of its file.

    A video is named by its file name and an image sequence by the folder of its
    first image. An embedded video, whose file is a labels file, is named by its
    source video under the same rule, or ``embedded video <index>`` when the file
    keeps no source video.
    """
    source = video.original_video
    if source is not None:
        return video_name(source, index)
    filename = video.filename
    if isinstance(filename, str):
        path = Path(filename)
        return f"embedded video {index}" if path.suffix.lower() == ".slp" else path.name
    if not filename:
        return f"video {index}"
    return Path(filename[0]).parent.name


def track_ids(labels: Labels) -> dict[str, int]:
    """Return the ``id`` of each track of *labels*, by the track's name.

    An id is the track's index in the file's track list.

    Raises:
        ValueError: Two tracks share a name.
    """
    ids: dict[str, int] = {}
    for index, track in enumerate(labels.tracks):
        if track.name in ids:
            msg = f"two tracks of the file are named {track.name!r}"
            raise ValueError(msg)
        ids[track.name] = index
    return ids


def _skeleton(labels: Labels) -> Skeleton:
    """The one skeleton of *labels*."""
    if len(labels.skeletons) != 1:
        msg = f"the file has {len(labels.skeletons)} skeletons, and mosaic reads one"
        raise ValueError(msg)
    return labels.skeletons[0]


def _written_nodes(
    labels: Labels, params: SleapSlpParams
) -> tuple[list[str], list[int | None]]:
    """The names of the written keypoints, and each one's node in the skeleton.

    A name that the skeleton lacks has no node.

    Raises:
        ValueError: *params* gives two nodes of the skeleton one name.
    """
    renamed = [params.aliases.get(name, name) for name in _skeleton(labels).node_names]
    twice = repeated(renamed)
    if twice:
        msg = f"the aliases give more than one node the name {twice}"
        raise ValueError(msg)
    if params.keypoints is None:
        return renamed, list(range(len(renamed)))
    nodes = [
        renamed.index(name) if name in renamed else None for name in params.keypoints
    ]
    return list(params.keypoints), nodes


def keypoint_names(labels: Labels, params: SleapSlpParams) -> list[str]:
    """Return the names of the keypoints that a conversion writes, in order.

    Position ``k`` names ``poseX<k>`` and ``poseY<k>``.

    Args:
        labels: The file's labels (:func:`load_slp`).
        params: The conversion's parameters.

    Raises:
        ValueError: The file has other than one skeleton, or *params* gives two
            nodes one name.
    """
    return _written_nodes(labels, params)[0]


def frame_count(labels: Labels) -> int:
    """The highest frame index of a labeled frame plus one, 0 without a frame."""
    return max((lf.frame_idx for lf in labels.labeled_frames), default=-1) + 1


def _instance_of_slot(
    user: Instance | None,
    predicted: PredictedInstance | None,
    policy: Literal["user", "predicted", "refuse"],
    where: str,
) -> Instance | PredictedInstance:
    """The instance that a track takes on one frame, from its two kinds.

    Raises:
        ValueError: The track has both kinds under ``"refuse"``.
    """
    if user is not None and predicted is not None:
        if policy == "refuse":
            msg = f"{where} has a user instance and a predicted one"
            raise ValueError(msg)
        return user if policy == "user" else predicted
    chosen = user if user is not None else predicted
    if chosen is None:
        msg = f"{where} has no instance"
        raise ValueError(msg)
    return chosen


def _provenance_rate(labels: Labels, key: str | None) -> float | None:
    """The frame rate that the file's provenance holds under *key*, if any.

    Raises:
        ValueError: The value is not a positive, finite number.
    """
    if key is None or key not in labels.provenance:
        return None
    value: object = labels.provenance[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        msg = f"the provenance value {key!r} is {value!r}, not a positive frame rate"
        raise ValueError(msg)
    return float(value)


def _by_track[T: Instance](
    instances: Sequence[T],
    ids: dict[str, int],
    frame: int,
    untracked: Literal["refuse", "drop"],
) -> dict[int, T]:
    """The instances of one frame, by the id of their track.

    Raises:
        ValueError: An instance has no track and *untracked* refuses it, or a track
            has two instances.
    """
    found: dict[int, T] = {}
    for instance in instances:
        if instance.track is None:
            if untracked == "refuse":
                msg = f"frame {frame} has an instance without a track"
                raise ValueError(msg)
            continue
        track = ids[instance.track.name]
        if track in found:
            msg = (
                f"frame {frame} has two instances of track {instance.track.name!r} "
                "of one kind"
            )
            raise ValueError(msg)
        found[track] = instance
    return found


def require_dense_within_limit(
    path: Path, n_frames: int, bytes_per_frame: int, measure: str
) -> None:
    """Refuse *path* if arrays on its frame axis would take too many bytes.

    A frame axis is as long as the highest frame index of the file, so a small
    file can ask for far more than it contains. Call this before allocating
    anything from :func:`frame_count`, with the bytes that every array of that
    axis takes per frame, the copies that a later join makes included.

    Args:
        path: The file, as the refusal names it.
        n_frames: The length of the frame axis.
        bytes_per_frame: The bytes that all the arrays take on one frame.
        measure: How the refusal says they take them, such as ``"its frames, as
            arrays, take"``.

    Raises:
        UnsafeRawFileError: The bytes exceed ``raw_array_limit_bytes``.
    """
    require_within_limit(path, n_frames * bytes_per_frame, measure)


def _pose_arrays(
    path: Path, labels: Labels, params: SleapSlpParams
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The points and scores of every track, on one frame axis.

    Returns:
        ``(positions, scores)``: ``(n_frames, n_tracks, n_keypoints, 2)`` and
        ``(n_frames, n_tracks, n_keypoints)``, float64, NaN where the file has no
        value.

    Raises:
        UnsafeRawFileError: The arrays and the table made from them would pass
            ``raw_array_limit_bytes``.
        ValueError: An instance has no track and *params* does not drop it, a
            frame is labeled twice, a track has two instances of one kind on a
            frame, or the policy refuses a frame.
    """
    from sleap_io.model.instance import PredictedInstance

    ids = track_ids(labels)
    names, nodes = _written_nodes(labels, params)
    n_frames = frame_count(labels)
    # Per frame and track: the points (``2 * n_keypoints`` values), the scores
    # (``n_keypoints``), and the table's ``frame``, ``time``, ``id``, ``X``, ``Y``
    # and three pose columns per keypoint, plus three text columns counted at 8
    # bytes each.
    values = 3 * len(names) + 8 + 3 * len(names)
    require_dense_within_limit(
        path,
        n_frames,
        len(ids) * values * 8,
        "its frames, as arrays and a table, take",
    )
    positions = np.full((n_frames, len(ids), len(names), 2), np.nan)
    scores = np.full(positions.shape[:3], np.nan)
    seen: set[int] = set()
    for labeled in labels.labeled_frames:
        frame = labeled.frame_idx
        if frame in seen:
            msg = f"frame {frame} is labeled twice"
            raise ValueError(msg)
        seen.add(frame)
        predicted_found = [
            i for i in labeled.instances if isinstance(i, PredictedInstance)
        ]
        user_found = [
            i for i in labeled.instances if not isinstance(i, PredictedInstance)
        ]
        users = _by_track(user_found, ids, frame, params.untracked)
        predictions = _by_track(predicted_found, ids, frame, params.untracked)
        for track in sorted(users.keys() | predictions.keys()):
            predicted = predictions.get(track)
            chosen = _instance_of_slot(
                users.get(track),
                predicted,
                params.instances,
                f"frame {frame}, track {labels.tracks[track].name!r}",
            )
            point_scores: npt.NDArray[np.float64] | None = None
            if predicted is not None and chosen is predicted:
                block = predicted.numpy(scores=True)
                points, point_scores = block[:, :2], block[:, 2]
            else:
                points = chosen.numpy()
            for out, node in enumerate(nodes):
                if node is None:
                    continue
                positions[frame, track, out] = points[node]
                if point_scores is not None:
                    scores[frame, track, out] = point_scores[node]
    return positions, scores


def slp_sequence_from_stem(stem: str) -> str:
    """Return the sequence a SLEAP file with this *stem* belongs to.

    A package (``clip.pkg.slp``) holds the labels of ``clip.slp`` with its
    frames embedded, so both name the sequence ``clip``. Only one trailing
    ``.pkg`` goes, and a stem that is ``.pkg`` alone stays whole, because an
    empty name is no sequence.

    Args:
        stem: A file name without its final suffix, as ``Path.stem`` gives it.

    Returns:
        The stem less a trailing ``.pkg``.
    """
    base = stem.removesuffix(".pkg")
    return base or stem


@register_track_converter
class SleapSlpConverter(TrackConverter[SleapSlpParams]):
    """SLEAP labels ``.slp`` or package ``.pkg.slp`` -> a ``mosaic_v1`` table."""

    src_format = "sleap_slp"
    version = "0.1"
    output_schema = "mosaic_v1"
    # The file cannot say: a track is an animal only if the user made it one.
    carries_tracklets = None
    Params = SleapSlpParams

    @override
    def sequence_from_stem(self, stem: str) -> str:
        return slp_sequence_from_stem(stem)

    def convert(
        self, path: Path, params: SleapSlpParams, hints: EntryHints
    ) -> pd.DataFrame:
        labels = load_slp(path)
        positions, scores = _pose_arrays(path, labels, params)
        group = norm_hint(hints.group) or ""
        sequence = norm_hint(hints.sequence) or self.sequence_from_stem(path.stem)
        explicit = (
            params.fps
            if params.fps is not None
            else _provenance_rate(labels, params.rate_key)
        )
        fps = conversion_rate(explicit, params.fallback_fps, hints, str(path))
        frames: list[pd.DataFrame] = []
        for track, track_name in enumerate(track.name for track in labels.tracks):
            table = track_table(
                positions[:, track],
                scores[:, track],
                track,
                group,
                sequence,
                fps,
                params.keep_empty_frames,
            )
            if table is not None:
                table["track_name"] = track_name
                frames.append(table)
        return pd.concat(frames, ignore_index=True) if frames else empty_sleap_tracks()

    @override
    def frames_read(self, path: Path) -> int | None:
        """Return the highest frame index of a labeled frame of *path*, plus one.

        The count is the file's, which the table's extent understates when the
        last labeled frames lack an instance.

        Args:
            path: The SLEAP labels file.

        Raises:
            MissingOptionalDependency: The ``sleap-io`` extra is not installed.
            ValueError: The file holds other than one video.
            OSError: The file cannot be read.
        """
        return frame_count(load_slp(path))
