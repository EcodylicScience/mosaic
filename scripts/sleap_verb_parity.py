"""Compare ``sleap-nn track`` and ``sleap-nn predict`` on the same models.

mosaic runs every SLEAP inference through ``predict``. This script measures that
the verb alone changes nothing: it runs ``predict`` with the argv that
:func:`~mosaic.tracking.sleap.run.sleap_predict_argv` builds, and ``track`` with
the same argv apart from the verb and the output path, in one SLEAP environment,
and compares what they wrote.

A video case exports both predictions to the analysis HDF5 that mosaic publishes
tracks from and compares the arrays ``tracks``, ``point_scores``,
``instance_scores`` and ``track_occupancy``. The frames case builds the
frames-only ``.slp`` of the frame adapter from PNG images and compares what the
adapter's readback reports. Per frame the comparison covers the instance count,
the NaN pattern, the largest absolute keypoint difference and the score
differences of each matched instance (by track name when tracked, else by
order), and the track of every instance.

Each run adds its case and device to a JSON report and rewrites the markdown
summary beside it. Run it in the SLEAP environment of the measurement, for
example::

    MOSAIC_SLEAP_CONDA_ENV=<env> python scripts/sleap_verb_parity.py \\
        --case bottomup-tracked --video clip.mp4 --model <model> \\
        --out <scratch> --report parity.json --summary parity.md \\
        --input-label "<what the input is>"

A run's ``--note`` records what caused a difference. It goes in the report row,
stays through a rerun of that case and device, and prints in the summary. To
write or change a note without running anything, rewrite the summary from the
report::

    python scripts/sleap_verb_parity.py --summary-only --report parity.json \\
        --summary parity.md [--case <case> --device <device> --note "<cause>"]

The analysis export keeps one instance per track and frame and drops instances
without a track, so a case also compares the instance count of every frame as
the two ``.slp`` files store it. To compare the outputs of an earlier
run without running sleap-nn, give the two files::

    python scripts/sleap_verb_parity.py --compare-existing track.slp predict.slp

The exit status is 1 when a run's outcome is ``stop``: a keypoint differs by more
than 0.5 px, or an instance count changed in any frame. A case whose ``track`` or
``predict`` output holds no instances is refused with exit status 2 and no report
row: the analysis export of such a file writes nothing, and two empty outputs
compare equal without testing anything.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final, Literal, get_args, override

import h5py
import numpy as np
import numpy.typing as npt

from mosaic.core.strict_model import StrictModel
from mosaic.tracking.frame_predictions.adapter import FrameImage
from mosaic.tracking.sleap.frames import (
    FRAMES_NAME,
    PLACEHOLDER_SCHEMA,
    SleapReadback,
    frames_only,
    read_sleap_predictions,
)
from mosaic.tracking.sleap.labels import write_slp
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.sleap.probe import probe_sleap
from mosaic.tracking.sleap.run import (
    SLEAP_DEFAULT_BATCH_SIZE,
    SLEAP_NN_SCRIPT,
    SleapError,
    SleapTrackerArgs,
    publish_from_snippet,
    run_sleap_script,
    run_sleap_analysis_export,
    sleap_invocation,
    sleap_predict_argv,
)

__all__ = [
    "ENVIRONMENT_SNIPPET",
    "KEYPOINT_STOP_PIXELS",
    "KEYPOINT_TOLERANCE_PIXELS",
    "SCORE_TOLERANCE",
    "Comparison",
    "ComparisonReport",
    "Difference",
    "EmptyPredictionsError",
    "PredictionArrays",
    "Report",
    "ReportRun",
    "RunEnvironment",
    "add_frame_count_differences",
    "compare_existing",
    "compare_predictions",
    "count_instances",
    "frame_instance_counts",
    "gather_environment",
    "load_report",
    "main",
    "read_analysis_arrays",
    "read_report",
    "refuse_empty_predictions",
    "report_comparison",
    "report_with_note",
    "report_with_run",
    "summary_markdown",
]

KEYPOINT_TOLERANCE_PIXELS: Final = 1e-3
"""Keypoints within this many pixels are equal."""

SCORE_TOLERANCE: Final = 1e-6
"""Scores within this are equal."""

KEYPOINT_STOP_PIXELS: Final = 0.5
"""A keypoint difference above this many pixels is outside the design."""

ParityCase = Literal[
    "bottomup-tracked",
    "topdown-tracked",
    "single-instance",
    "analysis-range",
    "frames",
]
DifferenceKind = Literal[
    "count", "nan_pattern", "track", "keypoint", "point_score", "instance_score"
]
Outcome = Literal["equal", "differences", "stop"]

_KIND_ORDER: Final = get_args(DifferenceKind)
_PEAK_THRESHOLD: Final = float(SleapParams.model_fields["peak_threshold"].default)
_INFERENCE_IDLE_SECONDS: Final = 1800.0
_LISTED_PER_RUN: Final = 20
_WHOLE_FRAME: Final = "the frame"
_ENVIRONMENT_IDLE_SECONDS: Final = 300.0

_MATLAB_DIMS: Final = {
    "tracks": ("track", "xy", "node", "frame"),
    "point_scores": ("track", "node", "frame"),
    "instance_scores": ("track", "frame"),
    "track_occupancy": ("frame", "track"),
}
_CANONICAL_DIMS: Final = {
    "tracks": ("frame", "track", "node", "xy"),
    "point_scores": ("frame", "track", "node"),
    "instance_scores": ("frame", "track"),
    "track_occupancy": ("frame", "track"),
}

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PredictionArrays:
    """The predictions of one run as dense arrays.

    Attributes:
        keypoints: ``(frames, instances, nodes, 2)``, NaN where a node is not
            placed.
        point_scores: ``(frames, instances, nodes)``.
        instance_scores: ``(frames, instances)``.
        present: ``(frames, instances)``, whether the instance exists in the
            frame.
        track_names: The track name of each instance slot, or empty when the
            run assigns no tracks.
    """

    keypoints: FloatArray
    point_scores: FloatArray
    instance_scores: FloatArray
    present: BoolArray
    track_names: tuple[str, ...]


class Difference(StrictModel):
    """One difference between the two runs.

    Attributes:
        kind: What differs.
        frame: The frame index.
        instance: The track name, or ``slot N`` when the run is untracked.
        value: The size of the difference in pixels or score units, or ``None``
            for a difference with no size.
        detail: What differs, in words.
    """

    kind: DifferenceKind
    frame: int
    instance: str
    value: float | None
    detail: str

    @override
    def __str__(self) -> str:
        return (
            f"{self.kind} at frame {self.frame}, instance {self.instance}: "
            f"{self.detail}"
        )


@dataclass(slots=True)
class Comparison:
    """What the comparison of two runs found.

    Attributes:
        frames: The frames compared, the longer run's.
        instances_first: The instances present in the first run.
        instances_second: The instances present in the second run.
        differences: Every difference beyond the tolerances, by frame.
        max_keypoint_difference: The largest absolute coordinate difference over
            every matched instance, in pixels.
        max_point_score_difference: The largest point score difference.
        max_instance_score_difference: The largest instance score difference.
    """

    frames: int
    instances_first: int
    instances_second: int
    differences: list[Difference] = field(default_factory=list)
    max_keypoint_difference: float = 0.0
    max_point_score_difference: float = 0.0
    max_instance_score_difference: float = 0.0

    @property
    def outcome(self) -> Outcome:
        """``stop`` on a changed count or a keypoint beyond the stop bound."""
        if self.max_keypoint_difference > KEYPOINT_STOP_PIXELS or any(
            difference.kind == "count" for difference in self.differences
        ):
            return "stop"
        return "differences" if self.differences else "equal"


def _instances(count: int) -> str:
    return f"{count} instance" if count == 1 else f"{count} instances"


def _padded(arrays: PredictionArrays, frames: int) -> PredictionArrays:
    """Return *arrays* extended to *frames* frames with absent instances."""
    missing = frames - arrays.keypoints.shape[0]
    if missing == 0:
        return arrays

    def extend(
        values: npt.NDArray[np.generic], fill: float | bool
    ) -> npt.NDArray[np.generic]:
        shape = (missing, *values.shape[1:])
        return np.concatenate([values, np.full(shape, fill, dtype=values.dtype)])

    return PredictionArrays(
        keypoints=np.asarray(extend(arrays.keypoints, np.nan), dtype=np.float64),
        point_scores=np.asarray(extend(arrays.point_scores, np.nan), dtype=np.float64),
        instance_scores=np.asarray(
            extend(arrays.instance_scores, np.nan), dtype=np.float64
        ),
        present=np.asarray(extend(arrays.present, False), dtype=np.bool_),
        track_names=arrays.track_names,
    )


def _pairs(
    first: PredictionArrays, second: PredictionArrays, *, tracked: bool
) -> list[tuple[str, int | None, int | None]]:
    """Return ``(label, slot in first, slot in second)`` for every instance.

    A tracked run matches by track name and an untracked one by order. A slot
    one run lacks is ``None``.
    """
    if not tracked:
        slots = max(first.present.shape[1], second.present.shape[1])
        return [
            (
                f"slot {slot}",
                slot if slot < first.present.shape[1] else None,
                slot if slot < second.present.shape[1] else None,
            )
            for slot in range(slots)
        ]
    for arrays in (first, second):
        if len(arrays.track_names) != arrays.present.shape[1]:
            message = (
                f"{len(arrays.track_names)} track names for "
                f"{arrays.present.shape[1]} instance slots"
            )
            raise ValueError(message)
        if len(set(arrays.track_names)) != len(arrays.track_names):
            message = f"duplicate track names in {arrays.track_names}"
            raise ValueError(message)
    first_slot = {name: slot for slot, name in enumerate(first.track_names)}
    second_slot = {name: slot for slot, name in enumerate(second.track_names)}
    names = [
        *first.track_names,
        *(n for n in second.track_names if n not in first_slot),
    ]
    return [(name, first_slot.get(name), second_slot.get(name)) for name in names]


def _largest(
    delta: FloatArray, both: BoolArray
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Return the largest delta of each frame and its flat index, -1 where none.

    A NaN delta, and every delta of a frame where one run lacks the instance,
    counts for nothing.
    """
    flat = delta.reshape(delta.shape[0], -1)
    flat = np.where(both[:, None] & ~np.isnan(flat), flat, -1.0)
    return flat.max(axis=1), flat.argmax(axis=1)


def _nan_pattern(
    first: FloatArray,
    second: FloatArray,
    both: BoolArray,
    label: str,
    what: str,
) -> list[Difference]:
    """Report the frames where the two runs leave different nodes unplaced."""
    unplaced_first = np.isnan(first)
    unplaced_second = np.isnan(second)
    if first.ndim == 3:
        unplaced_first = unplaced_first.any(axis=-1)
        unplaced_second = unplaced_second.any(axis=-1)
    changed = (unplaced_first != unplaced_second) & both[:, None]
    found: list[Difference] = []
    for frame in np.nonzero(changed.any(axis=1))[0]:
        nodes = ", ".join(str(int(node)) for node in np.nonzero(changed[frame])[0])
        found.append(
            Difference(
                kind="nan_pattern",
                frame=int(frame),
                instance=label,
                value=None,
                detail=f"node {nodes} {what} is missing in only one run",
            )
        )
    return found


def _nearest_tracks(
    first: PredictionArrays,
    second: PredictionArrays,
    pairs: Sequence[tuple[str, int | None, int | None]],
) -> list[tuple[int, int, str]]:
    """Return ``(frame, pair index, detail)`` for each instance whose track changed.

    An instance's track changed when another instance of the second run lies
    closer to it than the one of the same name, or when the second run has none
    of that name and another instance lies on it.
    """
    frames, slots_first = first.present.shape
    slots_second = second.present.shape[1]
    delta = np.abs(
        first.keypoints[:, :, None, :, :] - second.keypoints[:, None, :, :, :]
    )
    per_node = np.fmax.reduce(delta, axis=-1)
    per_node = np.where(np.isnan(per_node), -1.0, per_node)
    distance = per_node.max(axis=-1)
    usable = first.present[:, :, None] & second.present[:, None, :] & (distance >= 0)
    distance = np.where(usable, distance, np.inf)
    found: list[tuple[int, int, str]] = []
    if slots_second == 0 or slots_first == 0:
        return found
    nearest = distance.argmin(axis=2)
    for index, (label, slot_first, slot_second) in enumerate(pairs):
        if slot_first is None:
            continue
        for frame in range(frames):
            if not first.present[frame, slot_first]:
                continue
            closest = int(nearest[frame, slot_first])
            closest_distance = float(distance[frame, slot_first, closest])
            same_distance = (
                float(distance[frame, slot_first, slot_second])
                if slot_second is not None
                else float("inf")
            )
            if (
                np.isfinite(closest_distance)
                and closest != slot_second
                and (closest_distance < same_distance)
            ):
                other = second.track_names[closest]
                found.append(
                    (
                        frame,
                        index,
                        f"track {label} of the first run is track {other} of the "
                        f"second: {closest_distance:.3g} px from it and "
                        f"{same_distance:.3g} px from the second run's {label}",
                    )
                )
    return found


def compare_predictions(
    first: PredictionArrays, second: PredictionArrays, *, tracked: bool
) -> Comparison:
    """Compare the predictions of two runs frame by frame.

    Instances are matched by track name when *tracked* and by order otherwise.
    A difference is listed for an instance present in one run only, a NaN
    pattern that changed, a track that moved to another instance, a coordinate
    off by more than :data:`KEYPOINT_TOLERANCE_PIXELS`, and a score off by more
    than :data:`SCORE_TOLERANCE`. The largest differences are reported whether
    or not they pass the tolerances. A run with fewer frames is read as having
    no instance in the frames it lacks.

    Args:
        first: The first run, the reference.
        second: The second run.
        tracked: Whether the runs assign tracks, so that instances match by
            name.

    Returns:
        The comparison. Its :attr:`~Comparison.outcome` is the gate.

    Raises:
        ValueError: The runs have different node counts, or a tracked run's
            track names do not name its instance slots once each.
    """
    nodes = (first.keypoints.shape[2], second.keypoints.shape[2])
    if nodes[0] != nodes[1]:
        message = (
            f"cannot compare a run of {nodes[0]} nodes with one of {nodes[1]} nodes"
        )
        raise ValueError(message)
    frames = max(first.keypoints.shape[0], second.keypoints.shape[0])
    first = _padded(first, frames)
    second = _padded(second, frames)
    pairs = _pairs(first, second, tracked=tracked)
    counts_first = first.present.sum(axis=1)
    counts_second = second.present.sum(axis=1)
    comparison = Comparison(
        frames=frames,
        instances_first=int(counts_first.sum()),
        instances_second=int(counts_second.sum()),
    )
    ranked: list[tuple[int, int, int, Difference]] = []

    def add(index: int, difference: Difference) -> None:
        ranked.append(
            (difference.frame, index, _KIND_ORDER.index(difference.kind), difference)
        )

    nowhere = np.zeros(frames, dtype=np.bool_)
    for index, (label, slot_first, slot_second) in enumerate(pairs):
        in_first = first.present[:, slot_first] if slot_first is not None else nowhere
        in_second = (
            second.present[:, slot_second] if slot_second is not None else nowhere
        )
        for frame in np.nonzero(in_first != in_second)[0]:
            only = "first" if in_first[frame] else "second"
            detail = (
                f"the first run has {_instances(int(counts_first[frame]))} and the "
                f"second {_instances(int(counts_second[frame]))}; {label} is in "
                f"the {only} run only"
            )
            add(
                index,
                Difference(
                    kind="count",
                    frame=int(frame),
                    instance=label,
                    value=None,
                    detail=detail,
                ),
            )
        if slot_first is None or slot_second is None:
            continue
        both = in_first & in_second
        keypoints_first = first.keypoints[:, slot_first]
        keypoints_second = second.keypoints[:, slot_second]
        scores_first = first.point_scores[:, slot_first]
        scores_second = second.point_scores[:, slot_second]
        for difference in _nan_pattern(
            keypoints_first, keypoints_second, both, label, "of the keypoints"
        ) + _nan_pattern(
            scores_first, scores_second, both, label, "of the point scores"
        ):
            add(index, difference)

        per_node = np.fmax.reduce(np.abs(keypoints_first - keypoints_second), axis=-1)
        largest, where = _largest(per_node, both)
        comparison.max_keypoint_difference = max(
            comparison.max_keypoint_difference, float(largest.max(initial=0.0))
        )
        for frame in np.nonzero(largest > KEYPOINT_TOLERANCE_PIXELS)[0]:
            add(
                index,
                Difference(
                    kind="keypoint",
                    frame=int(frame),
                    instance=label,
                    value=float(largest[frame]),
                    detail=f"node {int(where[frame])} is "
                    f"{float(largest[frame]):.6g} px off",
                ),
            )

        largest, where = _largest(np.abs(scores_first - scores_second), both)
        comparison.max_point_score_difference = max(
            comparison.max_point_score_difference, float(largest.max(initial=0.0))
        )
        for frame in np.nonzero(largest > SCORE_TOLERANCE)[0]:
            add(
                index,
                Difference(
                    kind="point_score",
                    frame=int(frame),
                    instance=label,
                    value=float(largest[frame]),
                    detail=f"the score of node {int(where[frame])} is "
                    f"{float(largest[frame]):.6g} off",
                ),
            )

        instance_delta = np.abs(
            first.instance_scores[:, slot_first, None]
            - second.instance_scores[:, slot_second, None]
        )
        largest, _ = _largest(instance_delta, both)
        comparison.max_instance_score_difference = max(
            comparison.max_instance_score_difference, float(largest.max(initial=0.0))
        )
        for frame in np.nonzero(largest > SCORE_TOLERANCE)[0]:
            add(
                index,
                Difference(
                    kind="instance_score",
                    frame=int(frame),
                    instance=label,
                    value=float(largest[frame]),
                    detail=f"the instance score is {float(largest[frame]):.6g} off",
                ),
            )

    if tracked:
        for frame, index, detail in _nearest_tracks(first, second, pairs):
            add(
                index,
                Difference(
                    kind="track",
                    frame=frame,
                    instance=pairs[index][0],
                    value=None,
                    detail=detail,
                ),
            )

    ranked.sort(key=lambda entry: entry[:3])
    comparison.differences = [entry[3] for entry in ranked]
    return comparison


# ---------------------------------------------------------------------------
# Reading predictions
# ---------------------------------------------------------------------------


def _analysis_dims(dataset: h5py.Dataset, name: str) -> tuple[str, ...]:
    """Return the axis names of *dataset*: its ``dims`` attribute, else the matlab order."""
    raw = dataset.attrs.get("dims")
    if raw is None:
        return _MATLAB_DIMS[name]
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return tuple(str(axis) for axis in json.loads(text))


def _in_canonical_order(handle: h5py.File, name: str) -> FloatArray:
    """Read the dataset *name* with its axes in the canonical order."""
    node = handle.get(name)
    if not isinstance(node, h5py.Dataset):
        message = f"the analysis file has no dataset {name!r}"
        raise ValueError(message)
    dims = _analysis_dims(node, name)
    target = _CANONICAL_DIMS[name]
    if sorted(dims) != sorted(target):
        message = f"dataset {name!r} has axes {dims}, not a layout of {target}"
        raise ValueError(message)
    values = np.asarray(node[()], dtype=np.float64)
    return np.transpose(values, [dims.index(axis) for axis in target])


def read_analysis_arrays(path: Path) -> PredictionArrays:
    """Read an analysis HDF5 export as :class:`PredictionArrays`.

    Every dataset is reordered to ``(frame, track, node, xy)`` from its ``dims``
    attribute, so the ``matlab`` and ``standard`` presets read the same.

    Args:
        path: The analysis ``.h5``.

    Returns:
        The arrays, with the file's track names.

    Raises:
        ValueError: A dataset is missing or its axes are not a known layout.
    """
    with h5py.File(path, "r") as handle:
        keypoints = _in_canonical_order(handle, "tracks")
        point_scores = _in_canonical_order(handle, "point_scores")
        instance_scores = _in_canonical_order(handle, "instance_scores")
        occupancy = _in_canonical_order(handle, "track_occupancy")
        names = handle.get("track_names")
        track_names = (
            tuple(
                item.decode("utf-8") if isinstance(item, bytes) else str(item)
                for item in names[()]
            )
            if isinstance(names, h5py.Dataset)
            else ()
        )
    return PredictionArrays(
        keypoints=keypoints,
        point_scores=point_scores,
        instance_scores=instance_scores,
        present=occupancy > 0,
        track_names=track_names,
    )


def readback_arrays(
    readback: SleapReadback, images: Sequence[Path]
) -> PredictionArrays:
    """Return the frame adapter's readback of a predicted ``.slp`` as arrays.

    A frame is an image, in the order of *images*, and an instance slot is the
    order of the instances that sleap-nn stored.

    Raises:
        ValueError: The readback names an image outside *images*.
    """
    position = {path.resolve(): index for index, path in enumerate(images)}
    per_frame: list[list[tuple[float | None, list[tuple[float | None, ...]]]]] = [
        [] for _ in images
    ]
    for frame in readback.frames:
        reported = Path(frame.image).resolve()
        if reported not in position:
            message = (
                f"the predictions name the image {reported}, which is not an input"
            )
            raise ValueError(message)
        per_frame[position[reported]] = [
            (instance.score, [tuple(point) for point in instance.points])
            for instance in frame.instances
        ]
    slots = max((len(instances) for instances in per_frame), default=0)
    nodes = len(readback.nodes)
    keypoints = np.full((len(images), slots, nodes, 2), np.nan)
    point_scores = np.full((len(images), slots, nodes), np.nan)
    instance_scores = np.full((len(images), slots), np.nan)
    present = np.zeros((len(images), slots), dtype=np.bool_)
    for frame, instances in enumerate(per_frame):
        for slot, (score, points) in enumerate(instances):
            present[frame, slot] = True
            instance_scores[frame, slot] = np.nan if score is None else score
            for node, (x, y, point_score) in enumerate(points):
                keypoints[frame, slot, node] = [
                    np.nan if x is None else x,
                    np.nan if y is None else y,
                ]
                point_scores[frame, slot, node] = (
                    np.nan if point_score is None else point_score
                )
    return PredictionArrays(
        keypoints=keypoints,
        point_scores=point_scores,
        instance_scores=instance_scores,
        present=present,
        track_names=(),
    )


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


class ComparisonReport(StrictModel):
    """What one run's comparison found.

    Attributes:
        outcome: ``equal``, ``differences`` or ``stop``.
        frames: The frames compared.
        instances_first: The instances the ``track`` run found.
        instances_second: The instances the ``predict`` run found.
        max_keypoint_difference: Pixels.
        max_point_score_difference: Score units.
        max_instance_score_difference: Score units.
        difference_counts: The number of differences of each kind.
        differences: The first differences, by frame.
    """

    outcome: Outcome
    frames: int
    instances_first: int
    instances_second: int
    max_keypoint_difference: float
    max_point_score_difference: float
    max_instance_score_difference: float
    difference_counts: dict[str, int]
    differences: list[Difference]


class RunEnvironment(StrictModel):
    """The machine and the torch build that a run measured on.

    Attributes:
        torch_version: The SLEAP environment's torch release.
        cuda_build: The CUDA release torch was built for, ``None`` for a CPU
            build.
        device_name: The name of the GPU the run's device selects when it ran on
            CUDA, else the CPU model.
        hostname: The machine's host name.
    """

    torch_version: str
    cuda_build: str | None
    device_name: str
    hostname: str


ENVIRONMENT_SNIPPET: Final = """
import json
import platform
import socket
import sys

import torch

device = sys.argv[1]
index = 0
suffix = device.split(":", 1)[-1]
if suffix.isdigit():
    index = int(suffix)
if device != "cpu" and torch.cuda.is_available():
    name = torch.cuda.get_device_name(index)
else:
    name = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    name = name or platform.processor() or "cpu"
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump(
        {
            "torch_version": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "device_name": name,
            "hostname": socket.gethostname(),
        },
        handle,
    )
"""
"""Run by the SLEAP interpreter with the run's device and the path of its answer."""


class ReportRun(StrictModel):
    """One case on one device.

    Attributes:
        case: The case.
        device: The ``--device`` value.
        input_label: What the input is, as the person running it named it.
        seconds_predict: Wall-clock seconds of the ``predict`` run.
        seconds_track: Wall-clock seconds of the ``track`` run.
        argv_predict: The ``predict`` argv after ``sleap-nn``.
        argv_track: The ``track`` argv after ``sleap-nn``.
        comparison: What the comparison found, the ``track`` run first.
        environment: Where the run measured, ``None`` in a row written before
            the script recorded it.
        note: What the person running it found the cause of a difference to be.
    """

    case: ParityCase
    device: str
    input_label: str
    seconds_predict: float
    seconds_track: float
    argv_predict: list[str]
    argv_track: list[str]
    comparison: ComparisonReport
    environment: RunEnvironment | None = None
    note: str | None = None


class Report(StrictModel):
    """The report of one measurement: its runs and the sleap-nn they ran on."""

    sleap_nn_version: str
    runs: list[ReportRun]


def report_comparison(
    comparison: Comparison, *, listed: int = _LISTED_PER_RUN
) -> ComparisonReport:
    """Return *comparison* for the report, listing its first *listed* differences."""
    counts = {
        kind: sum(1 for difference in comparison.differences if difference.kind == kind)
        for kind in _KIND_ORDER
    }
    return ComparisonReport(
        outcome=comparison.outcome,
        frames=comparison.frames,
        instances_first=comparison.instances_first,
        instances_second=comparison.instances_second,
        max_keypoint_difference=comparison.max_keypoint_difference,
        max_point_score_difference=comparison.max_point_score_difference,
        max_instance_score_difference=comparison.max_instance_score_difference,
        difference_counts={kind: count for kind, count in counts.items() if count},
        differences=comparison.differences[:listed],
    )


def report_with_run(report: Report, run: ReportRun) -> Report:
    """Return *report* with *run* in place of the row of its case and device.

    A run without a note keeps the note of the row it replaces, so the cause of
    a difference survives a rerun. The row goes last.
    """
    kept = [r for r in report.runs if (r.case, r.device) != (run.case, run.device)]
    replaced = [r for r in report.runs if (r.case, r.device) == (run.case, run.device)]
    if run.note is None and replaced:
        run = run.model_copy(update={"note": replaced[-1].note})
    return report.model_copy(update={"runs": [*kept, run]})


def report_with_note(
    report: Report, case: ParityCase, device: str, note: str
) -> Report:
    """Return *report* with *note* on the row of *case* and *device*.

    An empty *note* clears it.

    Raises:
        ValueError: The report has no row of that case and device.
    """
    if not any((r.case, r.device) == (case, device) for r in report.runs):
        message = f"the report has no run of {case} on {device}"
        raise ValueError(message)
    return report.model_copy(
        update={
            "runs": [
                r.model_copy(update={"note": note or None})
                if (r.case, r.device) == (case, device)
                else r
                for r in report.runs
            ]
        }
    )


def load_report(path: Path) -> Report:
    """Return the report at *path*, whatever sleap-nn release wrote it."""
    return Report.model_validate_json(path.read_text(encoding="utf-8"))


def read_report(path: Path, sleap_nn_version: str) -> Report:
    """Return the report at *path*, or an empty one when it does not exist.

    Raises:
        ValueError: The report was written on another sleap-nn release.
    """
    if not path.is_file():
        return Report(sleap_nn_version=sleap_nn_version, runs=[])
    report = load_report(path)
    if report.sleap_nn_version != sleap_nn_version:
        message = (
            f"{path} holds runs on sleap-nn {report.sleap_nn_version}, and this "
            f"environment has {sleap_nn_version}"
        )
        raise ValueError(message)
    return report


def _environment_line(environment: RunEnvironment) -> str:
    cuda = (
        f"CUDA {environment.cuda_build}"
        if environment.cuda_build
        else "no CUDA in the torch build"
    )
    return (
        f"torch {environment.torch_version}, {cuda}, {environment.device_name}, "
        f"host {environment.hostname}"
    )


def summary_markdown(runs: Sequence[ReportRun]) -> str:
    """Return the markdown summary of *runs*: a table, then each run's differences."""
    lines = [
        "| case | device | frames | instances (track, predict) | max keypoint px "
        "| max point score | max instance score | outcome |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        found = run.comparison
        lines.append(
            f"| {run.case} | {run.device} | {found.frames} "
            f"| {found.instances_first}, {found.instances_second} "
            f"| {found.max_keypoint_difference:.3g} "
            f"| {found.max_point_score_difference:.3g} "
            f"| {found.max_instance_score_difference:.3g} | {found.outcome} |"
        )
    for run in runs:
        found = run.comparison
        lines.extend(
            ["", f"## {run.case} on {run.device}", "", f"Input: {run.input_label}."]
        )
        lines.append(
            f"Seconds: track {run.seconds_track:.1f}, predict {run.seconds_predict:.1f}."
        )
        if run.environment is not None:
            lines.append(f"Environment: {_environment_line(run.environment)}.")
        if run.note is not None:
            lines.append(f"Note: {run.note}.")
        if not found.differences:
            lines.append("No difference beyond the tolerances.")
            continue
        counts = ", ".join(f"{k}: {n}" for k, n in found.difference_counts.items())
        lines.append(f"Differences ({counts}); the first {len(found.differences)}:")
        lines.append("")
        lines.extend(f"- {difference}" for difference in found.differences)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------


def _tracker(case: ParityCase, max_tracks: int | None) -> SleapTrackerArgs | None:
    """Return the tracker options of *case*: ``None`` where it tracks nothing."""
    if case in ("single-instance", "frames"):
        return None
    if case == "topdown-tracked":
        return SleapTrackerArgs(candidates_method="local_queues", max_tracks=max_tracks)
    return SleapTrackerArgs()


def _png_size(path: Path) -> tuple[int, int]:
    """Return the width and height that the header of the PNG at *path* states."""
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        message = f"{path} is not a PNG file"
        raise ValueError(message)
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _frames_slp(images: Sequence[Path], directory: Path, out: Path) -> Path:
    """Write the frames-only ``.slp`` that the frame adapter writes for *images*."""
    sizes = [_png_size(image) for image in images]
    named = [
        FrameImage(
            position=position, key=image.name, path=image, width=width, height=height
        )
        for position, (image, (width, height)) in enumerate(
            zip(images, sizes, strict=True)
        )
    ]
    return write_slp(
        frames_only(named, PLACEHOLDER_SCHEMA, directory), out / FRAMES_NAME
    )


def _run_verb(argv: Sequence[str], log: Path) -> float:
    """Run ``sleap-nn`` with *argv*, write its output to *log*, return the seconds."""
    started = time.monotonic()
    try:
        stdout, stderr = run_sleap_script(
            sleap_invocation(SLEAP_NN_SCRIPT),
            list(argv),
            idle_timeout=_INFERENCE_IDLE_SECONDS,
        )
    except SleapError as error:
        _write_log(log, error.stdout, error.stderr)
        raise
    seconds = time.monotonic() - started
    _write_log(log, stdout, stderr)
    return seconds


def _write_log(log: Path, stdout: str, stderr: str) -> None:
    _ = log.write_text(f"{stdout}\n--- stderr ---\n{stderr}", encoding="utf-8")


class EmptyPredictionsError(Exception):
    """A case's ``track`` or ``predict`` output holds no instances."""


def count_instances(slp: Path) -> int:
    """Return the number of instances that the ``.slp`` at *slp* stores.

    A ``.slp`` is an HDF5 file whose ``instances`` dataset has one row per
    instance, so the count needs neither sleap-io nor the SLEAP environment.

    Raises:
        ValueError: The file has no ``instances`` dataset.
    """
    with h5py.File(slp, "r") as handle:
        node = handle.get("instances")
        if not isinstance(node, h5py.Dataset):
            message = f"{slp} is not a SLEAP labels file: it has no instances dataset"
            raise ValueError(message)
        return len(node)


def frame_instance_counts(slp: Path) -> dict[int, int]:
    """Return the instances that each frame of the ``.slp`` at *slp* holds.

    The ``frames`` dataset gives each frame the rows ``instance_id_start`` up to
    ``instance_id_end`` of the ``instances`` dataset. A frame without instances
    is listed with 0.

    Returns:
        The count by frame index in the video.

    Raises:
        ValueError: The file has no ``frames`` dataset or labels more than one
            video, whose frame indices would collide.
    """
    with h5py.File(slp, "r") as handle:
        node = handle.get("frames")
        if not isinstance(node, h5py.Dataset):
            message = f"{slp} is not a SLEAP labels file: it has no frames dataset"
            raise ValueError(message)
        videos = np.asarray(node["video"][()], dtype=np.int64)
        indices = np.asarray(node["frame_idx"][()], dtype=np.int64)
        starts = np.asarray(node["instance_id_start"][()], dtype=np.int64)
        ends = np.asarray(node["instance_id_end"][()], dtype=np.int64)
    if np.unique(videos).size > 1:
        message = f"{slp} labels more than one video, so its frames cannot be keyed"
        raise ValueError(message)
    counts: dict[int, int] = {}
    for frame, size in zip(indices.tolist(), (ends - starts).tolist(), strict=True):
        counts[frame] = counts.get(frame, 0) + size
    return counts


def frame_count_differences(
    first: Mapping[int, int], second: Mapping[int, int]
) -> list[Difference]:
    """Return a ``count`` difference for each frame whose instance counts differ.

    A frame that one mapping lacks holds no instances there.
    """
    return [
        Difference(
            kind="count",
            frame=frame,
            instance=_WHOLE_FRAME,
            value=None,
            detail=(
                f"the first run's labels hold {_instances(first.get(frame, 0))} and "
                f"the second's {_instances(second.get(frame, 0))}"
            ),
        )
        for frame in sorted(first.keys() | second.keys())
        if first.get(frame, 0) != second.get(frame, 0)
    ]


def add_frame_count_differences(
    comparison: Comparison, first: Mapping[int, int], second: Mapping[int, int]
) -> Comparison:
    """Return *comparison* with the frame counts of the two ``.slp`` files added.

    The analysis export drops instances without a track and keeps one instance
    per track and frame, so the arrays can agree where the files do not. A frame
    whose count the arrays already report keeps that difference, which names the
    instance. The instance totals become the files' totals.

    Args:
        comparison: What the arrays showed. It is not changed.
        first: The first run's instances by frame, from :func:`frame_instance_counts`.
        second: The second run's.
    """
    reported = {
        difference.frame
        for difference in comparison.differences
        if difference.kind == "count"
    }
    added = [
        difference
        for difference in frame_count_differences(first, second)
        if difference.frame not in reported
    ]
    return replace(
        comparison,
        instances_first=sum(first.values()),
        instances_second=sum(second.values()),
        differences=sorted(
            [*comparison.differences, *added], key=lambda difference: difference.frame
        ),
    )


def compare_existing(track: Path, predict: Path) -> list[Difference]:
    """Return the frames whose instance counts differ between two ``.slp`` files.

    This is the frame-count half of a case, for outputs that an earlier run left.
    """
    return frame_count_differences(
        frame_instance_counts(track), frame_instance_counts(predict)
    )


def refuse_empty_predictions(
    case: ParityCase, device: str, *, track: Path, predict: Path
) -> None:
    """Refuse a case whose ``track`` or ``predict`` output holds no instances.

    sleap-nn writes a ``.slp`` without labeled frames when a model detects
    nothing, and the analysis export of that file writes no analysis file. Two
    empty outputs would compare equal without testing anything. One empty output
    against a non-empty one is a changed instance count, which the comparison
    reports as a ``stop``, so it is refused under that name.

    Args:
        case: The case, named in the message.
        device: The ``--device`` value, named in the message.
        track: The ``.slp`` that ``sleap-nn track`` wrote.
        predict: The ``.slp`` that ``sleap-nn predict`` wrote.

    Raises:
        EmptyPredictionsError: At least one output holds no instances.
        ValueError: An output is not a ``.slp``.
    """
    counts = {"track": count_instances(track), "predict": count_instances(predict)}
    empty = [verb for verb, count in counts.items() if count == 0]
    where = f"{case} on {device}"
    if len(empty) == 2:
        message = (
            f"{where}: track and predict wrote no instances, so there is nothing "
            "to compare. Use input the model detects something in."
        )
    elif empty:
        full = "predict" if empty[0] == "track" else "track"
        message = (
            f"{where}: a changed instance count: {empty[0]} wrote no instances "
            f"and {full} wrote {counts[full]}"
        )
    else:
        return
    raise EmptyPredictionsError(message)


def _arrays_of(
    predicted: Path, work: Path, images: Sequence[Path] | None
) -> PredictionArrays:
    """Return the predictions in *predicted* as arrays, by the reader of the case."""
    if images is not None:
        readback = read_sleap_predictions(predicted, predicted.with_suffix(".json"))
        return readback_arrays(readback, images)
    exported = work / f"{predicted.stem}.analysis.h5"
    _ = run_sleap_analysis_export(predicted, exported)
    return read_analysis_arrays(exported)


def gather_environment(directory: Path, device: str) -> RunEnvironment:
    """Return the machine and torch build of the SLEAP environment.

    A snippet run by the interpreter beside ``sleap-nn`` writes its answer in
    *directory*. The device name is the GPU that *device* selects when CUDA is
    available and *device* is not ``cpu``, else the CPU model.
    """
    answer = directory / "environment.json"
    _ = publish_from_snippet(
        sleap_invocation("python"),
        ENVIRONMENT_SNIPPET,
        [device],
        answer,
        idle_timeout=_ENVIRONMENT_IDLE_SECONDS,
    )
    return RunEnvironment.model_validate_json(answer.read_text(encoding="utf-8"))


def run_case(
    case: ParityCase,
    *,
    video: Path | None,
    images_directory: Path | None,
    models: Sequence[Path],
    device: str,
    frames: str | None,
    max_tracks: int | None,
    out: Path,
    input_label: str,
) -> ReportRun:
    """Run both verbs on one case and compare what they wrote.

    The ``track`` argv is the ``predict`` argv of
    :func:`~mosaic.tracking.sleap.run.sleap_predict_argv` with the verb replaced
    and its own output path.

    Returns:
        The case's report.

    Raises:
        EmptyPredictionsError: An output holds no instances, so there is nothing
            to compare. Raised before the analysis export.
    """
    work = out / f"{case}-{device}"
    work.mkdir(parents=True, exist_ok=True)
    environment = gather_environment(work, device)
    images: list[Path] | None = None
    if images_directory is not None:
        images = sorted(images_directory.glob("*.png"))
        if not images:
            message = f"{images_directory} holds no PNG images"
            raise ValueError(message)
        source = _frames_slp(images, images_directory, work)
    elif video is not None:
        source = video
    else:
        raise ValueError("a case needs a video or an image directory")

    def argv_for(output: Path) -> list[str]:
        return sleap_predict_argv(
            source,
            output,
            models,
            tracker=_tracker(case, max_tracks),
            save_embeddings=False,
            peak_threshold=_PEAK_THRESHOLD,
            batch_size=SLEAP_DEFAULT_BATCH_SIZE,
            max_instances=None,
            frames=frames,
            input_scale=None,
            runtime="checkpoint",
            device=device,
            extra_settings=None,
        )

    predict_out = work / "predict.slp"
    track_out = work / "track.slp"
    argv_predict = argv_for(predict_out)
    argv_track = ["track", *argv_for(track_out)[1:]]
    seconds_track = _run_verb(argv_track, work / "track.log")
    seconds_predict = _run_verb(argv_predict, work / "predict.log")

    refuse_empty_predictions(case, device, track=track_out, predict=predict_out)
    first = _arrays_of(track_out, work, images)
    second = _arrays_of(predict_out, work, images)
    comparison = add_frame_count_differences(
        compare_predictions(
            first, second, tracked=_tracker(case, max_tracks) is not None
        ),
        frame_instance_counts(track_out),
        frame_instance_counts(predict_out),
    )
    return ReportRun(
        case=case,
        device=device,
        input_label=input_label,
        seconds_predict=seconds_predict,
        seconds_track=seconds_track,
        argv_predict=argv_predict,
        argv_track=argv_track,
        comparison=report_comparison(comparison),
        environment=environment,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--case", choices=get_args(ParityCase))
    source = parser.add_mutually_exclusive_group()
    _ = source.add_argument("--video", type=Path, help="The input video.")
    _ = source.add_argument(
        "--images", type=Path, help="A directory of PNG images, for the frames case."
    )
    _ = parser.add_argument(
        "--model",
        type=Path,
        action="append",
        help="A model directory; repeat for a top-down pair, centroid first.",
    )
    _ = parser.add_argument("--device", help="Passed as -d. Defaults to auto.")
    _ = parser.add_argument("--frames", help="The --frames range of analysis-range.")
    _ = parser.add_argument(
        "--max-tracks", type=int, help="The track cap of topdown-tracked."
    )
    _ = parser.add_argument("--out", type=Path, help="A scratch directory.")
    _ = parser.add_argument("--report", type=Path, help="The JSON report, added to.")
    _ = parser.add_argument(
        "--summary", type=Path, help="The markdown summary, rewritten from the report."
    )
    _ = parser.add_argument(
        "--input-label", help="What the input is, as the report names it."
    )
    _ = parser.add_argument(
        "--note",
        help=(
            "What the cause of a difference is. A rerun of the case keeps the "
            "note of its row unless it gives one."
        ),
    )
    _ = parser.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "Rewrite --summary from --report without running a case. With --case, "
            "--device and --note, set the note of that row first."
        ),
    )
    _ = parser.add_argument(
        "--compare-existing",
        type=Path,
        nargs=2,
        metavar=("TRACK_SLP", "PREDICT_SLP"),
        help=(
            "Compare the instance count of every frame of two earlier outputs, "
            "without running sleap-nn or writing a report."
        ),
    )
    _ = parser.add_argument(
        "--expect-sleap-nn",
        help="Refuse to run unless the environment has this sleap-nn release.",
    )
    return parser


def _check_arguments(
    parser: argparse.ArgumentParser, arguments: argparse.Namespace
) -> None:
    options = {
        "--case": arguments.case,
        "--video": arguments.video,
        "--images": arguments.images,
        "--model": arguments.model,
        "--device": arguments.device,
        "--frames": arguments.frames,
        "--max-tracks": arguments.max_tracks,
        "--out": arguments.out,
        "--report": arguments.report,
        "--summary": arguments.summary,
        "--input-label": arguments.input_label,
        "--note": arguments.note,
    }
    if arguments.compare_existing is not None:
        if arguments.summary_only:
            parser.error("--compare-existing and --summary-only exclude each other")
        given = [name for name, value in options.items() if value is not None]
        if given:
            parser.error(f"--compare-existing takes no {given[0]}")
        return
    if arguments.summary_only:
        for name in ("--report", "--summary"):
            if options[name] is None:
                parser.error(f"{name} is required with --summary-only")
        allowed = {"--report", "--summary", "--case", "--device", "--note"}
        extra = [n for n, v in options.items() if v is not None and n not in allowed]
        if extra:
            parser.error(f"--summary-only takes no {extra[0]}")
        row = [options[name] is not None for name in ("--case", "--device", "--note")]
        if any(row) and not all(row):
            parser.error("--case, --device and --note go together with --summary-only")
        return
    run_options = options
    for name in ("--case", "--model", "--out", "--report", "--input-label"):
        if run_options[name] is None:
            parser.error(f"{name} is required")
    if arguments.video is None and arguments.images is None:
        parser.error("one of --video and --images is required")
    case: ParityCase = arguments.case
    models: list[Path] = arguments.model
    if (case == "frames") != (arguments.images is not None):
        parser.error(
            "--images is for the frames case, and every other case takes --video"
        )
    if len(models) != (2 if case == "topdown-tracked" else 1):
        parser.error(f"{case} takes {2 if case == 'topdown-tracked' else 1} --model")
    if (case == "analysis-range") != (arguments.frames is not None):
        parser.error("--frames is for the analysis-range case alone, and it needs it")
    if (case == "topdown-tracked") != (arguments.max_tracks is not None):
        parser.error(
            "--max-tracks is for the topdown-tracked case alone, and it needs it"
        )


def _print_frame_comparison(track: Path, predict: Path) -> int:
    """Print the frames whose instance counts differ between two ``.slp`` files."""
    first = frame_instance_counts(track)
    second = frame_instance_counts(predict)
    print(f"{track}: {_instances(sum(first.values()))} in {len(first)} frames")
    print(f"{predict}: {_instances(sum(second.values()))} in {len(second)} frames")
    differences = frame_count_differences(first, second)
    for difference in differences:
        print(difference)
    if not differences:
        print("no frame differs in its instance count")
    return 1 if differences else 0


def _write_report(report: Report, path: Path, summary: Path | None) -> None:
    """Write *report* to *path*, and its markdown summary to *summary* when given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if summary is not None:
        summary.parent.mkdir(parents=True, exist_ok=True)
        _ = summary.write_text(summary_markdown(report.runs), encoding="utf-8")


def _rewrite_summary(arguments: argparse.Namespace) -> int:
    """Rewrite the summary from the report, after setting a row's note if given."""
    report = load_report(arguments.report)
    if arguments.note is not None:
        report = report_with_note(
            report, arguments.case, arguments.device, arguments.note
        )
    _write_report(report, arguments.report, arguments.summary)
    print(f"{arguments.summary} rewritten from {arguments.report}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one case on one device and add it to the report.

    Returns:
        1 when the case's outcome is ``stop``, else 0. A case with an empty
        output exits with status 2 and adds no report row. With
        ``--compare-existing``, 1 when a frame's instance count differs. With
        ``--summary-only``, 0.
    """
    parser = _parser()
    arguments = parser.parse_args(argv)
    _check_arguments(parser, arguments)
    if arguments.compare_existing is not None:
        track, predict = arguments.compare_existing
        return _print_frame_comparison(track, predict)
    if arguments.summary_only:
        return _rewrite_summary(arguments)
    version = probe_sleap().sleap_nn_version
    if arguments.expect_sleap_nn is not None and version != arguments.expect_sleap_nn:
        parser.error(
            f"the SLEAP environment has sleap-nn {version}, not {arguments.expect_sleap_nn}"
        )
    try:
        run = run_case(
            arguments.case,
            video=arguments.video,
            images_directory=arguments.images,
            models=arguments.model,
            device=arguments.device or "auto",
            frames=arguments.frames,
            max_tracks=arguments.max_tracks,
            out=arguments.out,
            input_label=arguments.input_label,
        )
    except EmptyPredictionsError as error:
        parser.error(str(error))
    if arguments.note is not None:
        run = run.model_copy(update={"note": arguments.note or None})
    report = report_with_run(read_report(arguments.report, version), run)
    _write_report(report, arguments.report, arguments.summary)
    print(f"{run.case} on {run.device}: {run.comparison.outcome}", flush=True)
    return 1 if run.comparison.outcome == "stop" else 0


if __name__ == "__main__":
    sys.exit(main())
