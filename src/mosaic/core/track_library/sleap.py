"""SLEAP analysis-HDF5 track converter.

Converts a SLEAP *analysis* HDF5 export (``sleap-convert --format analysis``)
to the standardized ``mosaic_v1`` parquet schema. mosaic reads the HDF5 with
``h5py`` alone, so no SLEAP package is needed in the mosaic environment -- the
same dependency-free bridge TREx's per-id NPZ converter provides.

SLEAP analysis HDF5 layout
--------------------------
The default (``matlab``) export is column-major/transposed, but every array
dataset carries a ``dims`` attribute naming its axes, e.g.::

    tracks         (n_tracks, 2, n_nodes, n_frames)   dims ["track","xy","node","frame"]
    point_scores   (n_tracks, n_nodes, n_frames)      dims ["track","node","frame"]

This converter reads those ``dims`` and reorders each array to a canonical
``(frame, track, node, xy)`` before flattening, so it works whether the file was
written with the ``matlab`` or ``standard`` preset. When the attribute is
missing (an older ``sleap-io``), it falls back to the documented ``matlab``
order.

Each SLEAP ``Track`` becomes one ``id`` (its 0-based track index), emitted only
on frames where that track is present, unless ``keep_empty_frames`` is set: then
every track has a row on every frame ``0 .. n_frames - 1`` of the file, with NaN
keypoints, ``X``, ``Y`` and scores where every node of the track is NaN, and a
track absent from every frame has its rows too. Keypoints are written in node
order as ``poseX0..N`` / ``poseY0..N`` (with ``poseP0..N`` point confidence), and
``X``/``Y`` carry the mean of that frame's keypoints as the body center.

Nothing else is derived here. Velocity, speed and heading used to be computed in
this module and written into the table, where they were indistinguishable from
something SLEAP had reported -- and the heading in particular came from a
principal-component fit whose sign is arbitrary. They belong to the
``speed-angvel`` and ``heading`` features, where the method is chosen, recorded
in a run identifier, and visible to whoever reads the numbers.

The readback of tracked instances (:class:`AppearanceReadback`) is the ``.npz``
that a snippet in the SLEAP environment writes from a predictions ``.slp``: one
record per instance with a track, and its appearance vector where it has one.
:func:`read_appearance_readback` reads it with numpy alone.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, override

import numpy as np
import numpy.typing as npt
import pandas as pd

from mosaic.core.params import Declared
from mosaic.core.pose_columns import keypoint_centroid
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
    brief,
    checked_hdf5_datasets,
    read_hdf5_attribute,
    read_hdf5_strings,
)

if TYPE_CHECKING:
    import h5py

# Axis-name aliases. sleap-io names the coordinate axis "xy"; the others are
# singular, but tolerate a plural just in case a future writer emits one.
_XY_ALIASES = frozenset({"xy", "coords", "coord"})
_FRAME_ALIASES = frozenset({"frame", "frames"})
_TRACK_ALIASES = frozenset({"track", "tracks"})
_NODE_ALIASES = frozenset({"node", "nodes"})

# The documented matlab-preset axis orders, used when a dataset has no ``dims``.
_TRACKS_MATLAB_DIMS = ("track", "xy", "node", "frame")
_SCORES_MATLAB_DIMS = ("track", "node", "frame")

# The order `_read_analysis_h5` gives ``tracks``, with the frame axis first.
_TRACKS_CANONICAL_DIMS = ("frame", "track", "node", "xy")

# The arrays the converter reads, each as float64.
_ANALYSIS_ARRAYS = ("tracks", "point_scores")


def _canon_axis(token: str) -> str:
    """Map an axis token to its canonical name (``frame``/``track``/``node``/``xy``)."""
    t = token.lower()
    if t in _XY_ALIASES:
        return "xy"
    if t in _FRAME_ALIASES:
        return "frame"
    if t in _TRACK_ALIASES:
        return "track"
    if t in _NODE_ALIASES:
        return "node"
    return t


def _decode_token(item: object) -> str:
    """Decode one axis-name token (``bytes`` from HDF5, or already a ``str``)."""
    if isinstance(item, (bytes, bytearray)):
        return item.decode("utf-8", "replace")
    return str(item)


def _decode_dims(raw: object) -> tuple[str, ...] | None:
    """Decode a dataset ``dims`` attribute into axis-name tokens, or None.

    sleap-io stores it as a JSON string; tolerate a raw list / bytes array too.
    """
    value: object = raw
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        return None
    tokens = [_decode_token(item) for item in value]
    return tuple(tokens) if tokens else None


def _dataset_dims(path: Path, dataset: h5py.Dataset) -> tuple[str, ...] | None:
    """The decoded ``dims`` attribute of *dataset*, or None when it has none."""
    return _decode_dims(
        read_hdf5_attribute(path, dataset, "dims", variable_string=True)
    )


def _tracks_dataset(
    path: Path, arrays: dict[str, h5py.Dataset]
) -> tuple[h5py.Dataset, tuple[int, ...], list[int]]:
    """The ``tracks`` dataset among *arrays*, its shape, and its axis order.

    The axis order takes the dataset's axes to ``(frame, track, node, xy)``
    from its ``dims``, or from the documented ``matlab`` order when it has none.

    Raises:
        ValueError: *arrays* has no ``tracks`` dataset, the dataset has no
            shape, or its ``dims`` do not name the axes the converter reads.
    """
    if "tracks" not in arrays:
        raise ValueError(f"SLEAP analysis HDF5 has no 'tracks' dataset: {path}")
    dataset = arrays["tracks"]
    shape = dataset.shape
    if shape is None:
        raise ValueError(f"SLEAP analysis 'tracks' dataset has no shape: {path}")
    dims = _dataset_dims(path, dataset) or _TRACKS_MATLAB_DIMS
    return dataset, shape, _axis_order(len(shape), dims, _TRACKS_CANONICAL_DIMS)


def _axis_order(ndim: int, dims: tuple[str, ...], target: tuple[str, ...]) -> list[int]:
    """The axes of an *ndim*-axis array named *dims*, in *target* canonical order.

    Raises:
        ValueError: *dims* names another number of axes than *ndim*, or lacks an
            axis of *target*.
    """
    canon = [_canon_axis(d) for d in dims]
    if ndim != len(canon):
        msg = f"SLEAP analysis dataset has {ndim} axes but dims={brief(dims)}"
        raise ValueError(msg)
    try:
        return [canon.index(name) for name in target]
    except ValueError as exc:
        raise ValueError(
            f"SLEAP analysis dataset dims {brief(dims)} do not cover {target}"
        ) from exc


def _reorder(
    arr: np.ndarray, dims: tuple[str, ...], target: tuple[str, ...]
) -> np.ndarray:
    """Transpose *arr* whose axes are *dims* into *target* canonical order."""
    return np.transpose(arr, _axis_order(arr.ndim, dims, target))


def _read_analysis_h5(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a SLEAP analysis HDF5 into canonical arrays.

    Returns ``(tracks, point_scores)`` where ``tracks`` is
    ``(n_frames, n_tracks, n_nodes, 2)`` and ``point_scores`` is
    ``(n_frames, n_tracks, n_nodes)`` or ``None`` when the file has no scores.
    """
    # Deferred, against the convention that imports sit at module scope, because
    # importing any ``mosaic.core.*`` module would execute it: ``core/__init__`` imports
    # ``track_library``, which imports this module. That made a binary HDF5 stack a hard
    # requirement for reading three field names off a leaf, and an environment without
    # h5py met a ModuleNotFoundError rather than the missing converter it could have
    # done without. Costs 86 ms and 235 modules, paid by the callers that open an
    # HDF5 file.
    import h5py

    with h5py.File(str(path), "r") as handle:
        arrays = checked_hdf5_datasets(
            path, handle, _ANALYSIS_ARRAYS, read_as=np.dtype(np.float64)
        )
        tracks_dataset, _, tracks_order = _tracks_dataset(path, arrays)
        tracks_raw = np.asarray(tracks_dataset, dtype=np.float64)
        tracks = np.transpose(tracks_raw, tracks_order)

        scores: np.ndarray | None = None
        if "point_scores" in arrays:
            scores_dataset = arrays["point_scores"]
            scores_raw = np.asarray(scores_dataset, dtype=np.float64)
            scores_dims = _dataset_dims(path, scores_dataset) or _SCORES_MATLAB_DIMS
            scores = _reorder(scores_raw, scores_dims, ("frame", "track", "node"))

    return tracks, scores


def track_table(
    xy: np.ndarray,
    scores: np.ndarray | None,
    track_id: int,
    group: str,
    sequence: str,
    fps: float | None,
    keep_empty_frames: bool,
    *,
    times: npt.NDArray[np.float64] | None = None,
) -> pd.DataFrame | None:
    """Build a per-frame ``mosaic_v1`` frame for one track.

    The one writer of the rows of a pose file, shared by the converters that read
    one. The frame of a row is its index on the frame axis of *xy*.

    The time of a row is ``frame / fps`` when the file has a rate, or ``times[frame]``
    when the file records the time of each frame. Give exactly one of *fps* and
    *times*. *times* has one entry per frame of *xy*, kept as given where it repeats
    or steps back.

    *xy* is ``(n_frames, n_nodes, 2)`` for this track; *scores* is
    ``(n_frames, n_nodes)`` or None. Frames where every node is NaN (the track is
    absent) are dropped, so the table is per-detection, and a track present on no
    frame returns None.

    With *keep_empty_frames*, every frame ``0 .. n_frames - 1`` is a row, a track
    present on no frame included. On a frame where every node is NaN the
    keypoints, ``X``, ``Y`` and every score are NaN, whatever score the file
    holds there.

    Raises:
        ValueError: Both or neither of *fps* and *times* are given, or *times* does
            not have one entry per frame of *xy*.
    """
    if (fps is None) == (times is None):
        message = "track_table takes exactly one of fps and times"
        raise ValueError(message)
    n_frames, n_nodes = xy.shape[0], xy.shape[1]
    if times is not None and times.shape != (n_frames,):
        message = (
            f"times has shape {times.shape}, "
            f"but the frame axis of xy has {n_frames} frames"
        )
        raise ValueError(message)
    present = ~np.all(np.isnan(xy.reshape(n_frames, -1)), axis=1)
    if keep_empty_frames:
        rows = np.ones(n_frames, dtype=bool)
    elif present.any():
        rows = present
    else:
        return None
    frame_idx = np.nonzero(rows)[0].astype(int)

    x = xy[rows, :, 0]
    y = xy[rows, :, 1]
    cx, cy = keypoint_centroid(x, y)

    frame_time = times[frame_idx] if times is not None else frame_idx / fps

    data: dict[str, np.ndarray] = {
        "frame": frame_idx,
        "time": frame_time,
        "id": np.full(len(frame_idx), track_id, dtype=int),
        "X": cx,
        "Y": cy,
        "group": np.full(len(frame_idx), group),
        "sequence": np.full(len(frame_idx), sequence),
    }
    for k in range(n_nodes):
        data[f"poseX{k}"] = x[:, k]
        data[f"poseY{k}"] = y[:, k]
    if scores is not None:
        track_scores = np.where(present[rows, None], scores[rows, :], np.nan)
        for k in range(n_nodes):
            data[f"poseP{k}"] = track_scores[:, k]

    return pd.DataFrame(data)


_TRACKS_NAMED_DESCRIPTION = (
    "Whether the export's tracks are named: each track index follows one animal "
    "over the video. A SLEAP export records identities only when its tracks are "
    "named, so the file cannot say. Leave unset to record no answer; the plan then "
    "does not refuse a step that needs ids following an animal."
)


class SleapConvertParams(TimedTrackConvertParams):
    """Parameters for the SLEAP analysis-HDF5 converter."""

    tracks_named: Annotated[
        bool | None,
        Declared(_TRACKS_NAMED_DESCRIPTION, descriptive_name="Tracks are named"),
    ] = None
    keep_empty_frames: KeepEmptyFrames = False

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, without the fields that are at their defaults.

        ``tracks_named`` and ``keep_empty_frames`` are left out at their
        defaults, so a conversion without an answer, and one that keeps only the
        frames with a track, has the identity it had before the fields existed.
        An answer enters the identity, because a table converted again under the
        same identifier would be served from the cache with its old row. The
        rates are left out while unset, as the base does.
        """
        return self.drop_at_default(
            super().identity_dump(), ("tracks_named", "keep_empty_frames")
        )


def empty_sleap_tracks() -> pd.DataFrame:
    """Return the tracks table of an entry that has no tracked instance."""
    return pd.DataFrame(columns=["frame", "time", "id", "group", "sequence"])


def named_track_tables(
    tracks: Iterable[tuple[str, np.ndarray, np.ndarray | None]],
    hints: EntryHints,
    file_sequence: str,
    *,
    keep_empty_frames: bool,
    fps: float | None = None,
    times: npt.NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Build the ``mosaic_v1`` table of the named tracks of one pose file.

    The track ids are the positions in *tracks*. The group and the sequence come
    from *hints*, with *file_sequence* as the sequence when they give none. Each
    row carries its track's name in ``track_name``. A track present on no frame
    has no rows, and no track at all gives the empty tracks table.

    Args:
        tracks: Each track's name, its ``(n_frames, n_nodes, 2)`` keypoints and its
            ``(n_frames, n_nodes)`` scores or None.
        hints: The entry's hints.
        file_sequence: The sequence the file's name gives, as the converter's
            ``sequence_from_stem`` reads it.
        keep_empty_frames: Write a row for every frame, as `track_table` does.
        fps: The frame rate, when the file has one.
        times: The time of each frame, when the file records it.

    Raises:
        ValueError: Both or neither of *fps* and *times* are given.
    """
    group = norm_hint(hints.group) or ""
    sequence = norm_hint(hints.sequence) or file_sequence
    frames: list[pd.DataFrame] = []
    for track_id, (name, xy, scores) in enumerate(tracks):
        table = track_table(
            xy,
            scores,
            track_id,
            group,
            sequence,
            fps,
            keep_empty_frames,
            times=times,
        )
        if table is not None:
            table["track_name"] = name
            frames.append(table)
    return pd.concat(frames, ignore_index=True) if frames else empty_sleap_tracks()


@register_track_converter
class SleapAnalysisH5Converter(TrackConverter[SleapConvertParams]):
    """SLEAP analysis ``.h5`` -> a ``mosaic_v1`` table."""

    src_format = "sleap_analysis_h5"
    # 0.2: derived columns (VX/VY/SPEED/ANGLE and a duplicated #wcentroid
    # pair) are no longer invented here -- they belong to features, where
    # the method is chosen and recorded. The params that picked a heading
    # went with them, so the recipe changed twice over.
    # 0.3: an unset rate is the entry's measured media rate, else the dataset's
    # fps_default, and no rate is a refusal. It was 30 fps, so a table converted
    # under 0.2 may be timed at a rate that its media does not have.
    version = "0.3"
    output_schema = "mosaic_v1"
    # The file cannot say: its tracks are named only if the user named them.
    carries_tracklets = None
    writes_keypoints = True
    Params = SleapConvertParams

    @override
    def tracklets(self, params: SleapConvertParams) -> bool | None:
        return params.tracks_named

    def convert(
        self, path: Path, params: SleapConvertParams, hints: EntryHints
    ) -> pd.DataFrame:
        tracks, scores = _read_analysis_h5(path)
        group = norm_hint(hints.group) or ""
        sequence = norm_hint(hints.sequence) or path.stem

        fps = conversion_rate(params.fps, params.fallback_fps, hints, str(path))
        n_tracks = tracks.shape[1]
        frames: list[pd.DataFrame] = []
        for t in range(n_tracks):
            df = track_table(
                tracks[:, t, :, :],
                scores[:, t, :] if scores is not None else None,
                t,
                group,
                sequence,
                fps,
                params.keep_empty_frames,
            )
            if df is not None:
                frames.append(df)

        return pd.concat(frames, ignore_index=True) if frames else empty_sleap_tracks()

    @override
    def frames_read(self, path: Path) -> int | None:
        """Return the length of the frame axis of the ``tracks`` dataset in *path*.

        The count is read from the dataset's shape and its ``dims``, with no data
        read, and the file is refused as `convert` refuses it. It is the file's
        frame count, which the table's extent understates when the last frames
        lack a track.

        Args:
            path: The SLEAP analysis HDF5.

        Raises:
            ValueError: The file has no ``tracks`` dataset, or its ``dims`` do
                not name the axes the converter reads.
            UnsafeRawFileError: An array is refused.
            OSError: The file is not HDF5.
        """
        # Deferred for the reason that ``_read_analysis_h5`` gives.
        import h5py

        with h5py.File(str(path), "r") as handle:
            arrays = checked_hdf5_datasets(
                path, handle, _ANALYSIS_ARRAYS, read_as=np.dtype(np.float64)
            )
            _, shape, order = _tracks_dataset(path, arrays)
            return shape[order[0]]


@dataclass(frozen=True, slots=True)
class AppearanceReadback:
    """The tracked instances of a SLEAP predictions file, in file order.

    Row ``i`` of every array describes one instance that has a track: labeled
    frames in stored order, and each frame's instances in stored order.

    Attributes:
        frame_idx: Each instance's frame index, ``(n,)``.
        track_name: The name of each instance's track, ``(n,)``.
        is_user: Whether each instance is a user instance, ``(n,)``.
        has_vector: Whether each instance has an appearance vector, ``(n,)``.
        vectors: ``(n, D)``, zeros where ``has_vector`` is false. A file
            without embeddings has a ``D`` of 0, and ``has_vector`` is false on
            every row.

    Raises:
        ValueError: The arrays' lengths differ, ``vectors`` is not
            two-dimensional, or a row claims a vector that has no columns.
    """

    frame_idx: npt.NDArray[np.int64]
    track_name: npt.NDArray[np.str_]
    is_user: npt.NDArray[np.bool_]
    has_vector: npt.NDArray[np.bool_]
    vectors: npt.NDArray[np.float32]

    def __post_init__(self) -> None:
        n = self.frame_idx.shape[0]
        columns = (
            ("frame_idx", self.frame_idx.shape),
            ("track_name", self.track_name.shape),
            ("is_user", self.is_user.shape),
            ("has_vector", self.has_vector.shape),
        )
        for name, shape in columns:
            if shape != (n,):
                msg = f"{name} has shape {shape}, not ({n},)"
                raise ValueError(msg)
        if self.vectors.ndim != 2 or self.vectors.shape[0] != n:
            msg = f"vectors has shape {self.vectors.shape}, not ({n}, D)"
            raise ValueError(msg)
        if self.vectors.shape[1] == 0 and bool(self.has_vector.any()):
            msg = "has_vector is true on a row, but vectors has no columns"
            raise ValueError(msg)

    @classmethod
    def empty(cls, dim: int) -> AppearanceReadback:
        """Return the readback of a file without a tracked instance, for vectors of *dim*."""
        return cls(
            frame_idx=np.empty(0, dtype=np.int64),
            track_name=np.empty(0, dtype=np.str_),
            is_user=np.empty(0, dtype=np.bool_),
            has_vector=np.empty(0, dtype=np.bool_),
            vectors=np.empty((0, dim), dtype=np.float32),
        )


_READBACK_KINDS: Final = {
    "frame_idx": np.dtype(np.int64),
    "is_user": np.dtype(np.bool_),
    "has_vector": np.dtype(np.bool_),
    "vectors": np.dtype(np.float32),
}
"""The dtype of each readback array but ``track_name``, whose width varies."""


def read_appearance_readback(path: Path) -> AppearanceReadback:
    """Read the readback ``.npz`` of tracked instances at *path*.

    Args:
        path: A file written by the readback snippet.

    Returns:
        Its records.

    Raises:
        ValueError: An array is missing, has another dtype, or its length
            disagrees with the others. The message names the array and *path*.
    """
    with np.load(path, allow_pickle=False) as npz:
        arrays = {name: npz[name] for name in npz.files}
    for name in ("frame_idx", "track_name", "is_user", "has_vector", "vectors"):
        if name not in arrays:
            msg = f"the readback {path} has no {name} array"
            raise ValueError(msg)
    for name, dtype in _READBACK_KINDS.items():
        if arrays[name].dtype != dtype:
            msg = f"{name} of the readback {path} is {arrays[name].dtype}, not {dtype}"
            raise ValueError(msg)
    if arrays["track_name"].dtype.kind != "U":
        found = arrays["track_name"].dtype
        msg = f"track_name of the readback {path} is {found}, not str"
        raise ValueError(msg)
    try:
        return AppearanceReadback(
            frame_idx=arrays["frame_idx"].astype(np.int64, copy=False),
            track_name=arrays["track_name"].astype(np.str_, copy=False),
            is_user=arrays["is_user"].astype(np.bool_, copy=False),
            has_vector=arrays["has_vector"].astype(np.bool_, copy=False),
            vectors=arrays["vectors"].astype(np.float32, copy=False),
        )
    except ValueError as exc:
        msg = f"the readback {path} is malformed: {exc}"
        raise ValueError(msg) from exc


def read_analysis_track_names(path: Path) -> tuple[str, ...]:
    """Read the ``track_names`` of the SLEAP analysis HDF5 at *path*.

    Position ``i`` names the track that :class:`SleapAnalysisH5Converter`
    writes as ``id`` ``i``.

    Args:
        path: The SLEAP analysis HDF5.

    Returns:
        The decoded track names, in track-axis order.

    Raises:
        ValueError: The file has no ``track_names`` dataset.
        UnsafeRawFileError: `read_hdf5_strings` refuses the dataset.
    """
    # Deferred for the reason that ``_read_analysis_h5`` gives.
    import h5py

    with h5py.File(str(path), "r") as handle:
        if handle.get("track_names", getlink=True) is None:
            msg = f"SLEAP analysis HDF5 has no 'track_names' dataset: {path}"
            raise ValueError(msg)
        names = read_hdf5_strings(path, handle, "track_names")
    return tuple(_decode_token(name) for name in names)


def appearance_rows(
    readback: AppearanceReadback,
    track_names: Sequence[str],
    *,
    group: str,
    sequence: str,
) -> pd.DataFrame:
    """Key the vectors of *readback* by the tracks table's ``(frame, id)``.

    A record's ``id`` is the position of its track in *track_names*, the track
    axis of the analysis HDF5. Each ``(frame, id)`` slot takes the record that
    the analysis export keeps: the last user instance in file order, else the
    last predicted instance.

    Args:
        readback: The tracked instances of a predictions file.
        track_names: The analysis HDF5's ``track_names``
            (:func:`read_analysis_track_names`).
        group: The ``group`` cell of every row.
        sequence: The ``sequence`` cell of every row.

    Returns:
        One row per slot, sorted by ``frame`` and ``id``, with string
        ``group`` and ``sequence``, int64 ``frame`` and ``id``, bool
        ``has_vector`` and one float32 ``emb_<k>`` column per vector
        component. A slot whose winning record has no vector has
        ``has_vector`` false and NaN in its ``emb_`` columns. A readback of
        dimension 0 gives no ``emb_`` columns.

    Raises:
        ValueError: *track_names* repeats a name, or a record's track is not
            in *track_names*.
    """
    # Deferred because ``core.pipeline.appearance`` imports the tracks index,
    # which imports ``core.track_library`` and with it this module.
    from mosaic.core.pipeline.appearance import appearance_columns

    index: dict[str, int] = {}
    for position, name in enumerate(track_names):
        if name in index:
            msg = f"track_names repeats the track {name!r}"
            raise ValueError(msg)
        index[name] = position

    winners: dict[tuple[int, int], tuple[int, bool]] = {}
    for record, (frame, name, is_user) in enumerate(
        zip(
            readback.frame_idx.tolist(),
            readback.track_name.tolist(),
            readback.is_user.tolist(),
            strict=True,
        )
    ):
        if name not in index:
            msg = f"the readback names the track {name!r}, which track_names lacks"
            raise ValueError(msg)
        slot = (frame, index[name])
        held = winners.get(slot)
        if is_user or held is None or not held[1]:
            winners[slot] = (record, is_user)

    slots = sorted(winners)
    chosen = np.asarray([winners[slot][0] for slot in slots], dtype=np.int64)
    has_vector = readback.has_vector[chosen]
    vectors = readback.vectors[chosen].astype(np.float32, copy=True)
    vectors[~has_vector] = np.nan
    # A string dtype stated rather than inferred, which an empty list would
    # make float64.
    data: dict[str, npt.NDArray[np.generic] | pd.Series[str]] = {
        "group": pd.Series([group] * len(slots), dtype=str),
        "sequence": pd.Series([sequence] * len(slots), dtype=str),
        "frame": np.asarray([frame for frame, _ in slots], dtype=np.int64),
        "id": np.asarray([identity for _, identity in slots], dtype=np.int64),
        "has_vector": has_vector,
    }
    for position, column in enumerate(appearance_columns(vectors.shape[1])):
        data[column] = vectors[:, position]
    return pd.DataFrame(data)
