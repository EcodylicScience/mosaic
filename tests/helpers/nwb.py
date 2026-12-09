"""Write small NWB files with ``pynwb`` and ``ndx-pose``, for the readers of one.

:func:`write_nwb_pose` and :func:`write_nwb_position` write the containers that a
test lists through ``NWBHDF5IO``, as a lab's own writer would: a ``Skeletons``
container with the skeleton that a ``PoseEstimation`` links, a series on its own
timestamps or on a start and a rate, a series that shares another's timestamps,
and the ``conversion`` and ``offset`` of its values. The refusal fixtures change
a written file with ``h5py``: :func:`add_external_link`,
:func:`add_external_storage` and :func:`add_soft_link`. Every file is written by a
test, and none is recorded.

:func:`dandi_file` finds a file of the DANDI sets that the converters are measured
on, and skips the test where the machine holds none.

``h5py``, ``pynwb`` and ``ndx_pose`` are imported inside each function, because a
test environment without the ``nwb`` extra imports this module.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from ndx_pose import PoseEstimation, Skeleton
    from pynwb import NWBFile
    from pynwb.base import ProcessingModule, TimeSeries
    from pynwb.behavior import BehavioralTimeSeries, Position

__all__ = [
    "DANDI_DATA_VARIABLE",
    "NwbPoseSpec",
    "NwbPositionSpec",
    "NwbSeriesSpec",
    "add_external_link",
    "add_external_storage",
    "add_soft_link",
    "dandi_file",
    "write_nwb_pose",
    "write_nwb_position",
]

DANDI_DATA_VARIABLE = "MOSAIC_DANDI_DATA"
"""The environment variable that names the directory of the downloaded DANDI sets."""

_DEFAULT_RATE = 30.0


@dataclass(frozen=True, slots=True)
class NwbSeriesSpec:
    """One series of a container.

    The time axis is the first of *timestamps_of*, *timestamps* and *rate* that is
    given, and a series that gives none runs at 30 Hz from time 0.

    Attributes:
        name: The series' name in its container.
        data: One row per sample.
        unit: The unit of the values. ``None`` writes ``pixels`` for a pose series
            and ``meters`` for a position series.
        conversion: The factor from the stored values to the unit.
        offset: The offset added after the conversion.
        confidence: One value per sample of a pose series, ``None`` for none.
        timestamps: The time of each sample, ``None`` for a series on a rate.
        starting_time: The first sample's time of a series on a rate.
        rate: The samples per second of a series on a rate.
        timestamps_of: The name of an earlier series of the container, whose
            ``timestamps`` this series links instead of storing its own.
        plain: Write a plain ``TimeSeries`` of unit ``n/a``, which holds no
            position. Only a ``BehavioralTimeSeries`` takes one.
    """

    name: str
    data: npt.ArrayLike
    unit: str | None = None
    conversion: float = 1.0
    offset: float = 0.0
    confidence: npt.ArrayLike | None = None
    timestamps: npt.ArrayLike | None = None
    starting_time: float | None = None
    rate: float | None = None
    timestamps_of: str | None = None
    plain: bool = False


@dataclass(frozen=True, slots=True)
class NwbPoseSpec:
    """One ``PoseEstimation`` container.

    Attributes:
        name: The container's name.
        series: Its ``PoseEstimationSeries``, in the order they are added.
        nodes: The nodes of the skeleton that the container links, ``None`` for a
            container that links none.
        module: The processing module that holds it.
    """

    name: str
    series: Sequence[NwbSeriesSpec]
    nodes: Sequence[str] | None = None
    module: str = "behavior"


@dataclass(frozen=True, slots=True)
class NwbPositionSpec:
    """One ``Position`` or ``BehavioralTimeSeries`` container.

    Attributes:
        name: The container's name.
        series: Its series, in the order they are added.
        container: The neurodata type that holds them.
        module: The processing module that holds it.
    """

    name: str
    series: Sequence[NwbSeriesSpec]
    container: Literal["Position", "BehavioralTimeSeries"] = "Position"
    module: str = "behavior"


def write_nwb_pose(
    path: Path,
    poses: Sequence[NwbPoseSpec],
    *,
    positions: Sequence[NwbPositionSpec] = (),
) -> Path:
    """Write an NWB file holding *poses*, and *positions* beside them.

    Returns:
        *path*.
    """
    return _write(path, poses, positions)


def write_nwb_position(
    path: Path,
    positions: Sequence[NwbPositionSpec],
    *,
    poses: Sequence[NwbPoseSpec] = (),
) -> Path:
    """Write an NWB file holding *positions*, and *poses* beside them.

    Returns:
        *path*.
    """
    return _write(path, poses, positions)


def _write(
    path: Path,
    poses: Sequence[NwbPoseSpec],
    positions: Sequence[NwbPositionSpec],
) -> Path:
    from ndx_pose import Skeleton, Skeletons
    from pynwb import NWBFile, NWBHDF5IO

    nwbfile = NWBFile(
        session_description="a session of a test",
        identifier=path.stem,
        session_start_time=datetime(2020, 1, 1, tzinfo=UTC),
    )
    skeletons: dict[str, list[Skeleton]] = {}
    for pose in poses:
        module = _module(nwbfile, pose.module)
        skeleton = None
        if pose.nodes is not None:
            skeleton = Skeleton(name=f"{pose.name}_skeleton", nodes=list(pose.nodes))
            skeletons.setdefault(pose.module, []).append(skeleton)
        module.add(_pose_container(pose, skeleton))
    for module_name, held in skeletons.items():
        _module(nwbfile, module_name).add(Skeletons(skeletons=held))
    for position in positions:
        _module(nwbfile, position.module).add(_position_container(position))
    with NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
    return path


def _module(nwbfile: NWBFile, name: str) -> ProcessingModule:
    """The processing module *name* of *nwbfile*, made on the first use."""
    if name not in nwbfile.processing:
        return nwbfile.create_processing_module(name, f"the {name} module")
    return nwbfile.processing[name]


class _TimeAxis(TypedDict, total=False):
    """The arguments of a series that say when its samples were taken."""

    timestamps: npt.ArrayLike | TimeSeries
    starting_time: float
    rate: float


def _time_axis(spec: NwbSeriesSpec, earlier: Mapping[str, TimeSeries]) -> _TimeAxis:
    """The time arguments of *spec*, a series that follows the *earlier* ones."""
    if spec.timestamps_of is not None:
        return {"timestamps": earlier[spec.timestamps_of]}
    if spec.timestamps is not None:
        return {"timestamps": spec.timestamps}
    if spec.rate is not None:
        return {
            "starting_time": 0.0 if spec.starting_time is None else spec.starting_time,
            "rate": spec.rate,
        }
    return {"starting_time": 0.0, "rate": _DEFAULT_RATE}


def _pose_container(pose: NwbPoseSpec, skeleton: Skeleton | None) -> PoseEstimation:
    from ndx_pose import PoseEstimation, PoseEstimationSeries

    built: dict[str, PoseEstimationSeries] = {}
    for spec in pose.series:
        built[spec.name] = PoseEstimationSeries(
            name=spec.name,
            data=spec.data,
            reference_frame="the frame of a test",
            confidence=spec.confidence,
            unit="pixels" if spec.unit is None else spec.unit,
            conversion=spec.conversion,
            offset=spec.offset,
            **_time_axis(spec, built),
        )
    return PoseEstimation(
        name=pose.name,
        pose_estimation_series=list(built.values()),
        skeleton=skeleton,
    )


def _position_container(position: NwbPositionSpec) -> Position | BehavioralTimeSeries:
    from pynwb.base import TimeSeries
    from pynwb.behavior import BehavioralTimeSeries, Position, SpatialSeries

    built: dict[str, TimeSeries] = {}
    spatial: list[SpatialSeries] = []
    for spec in position.series:
        if spec.plain:
            built[spec.name] = TimeSeries(
                name=spec.name,
                data=spec.data,
                unit="n/a" if spec.unit is None else spec.unit,
                **_time_axis(spec, built),
            )
            continue
        series = SpatialSeries(
            name=spec.name,
            data=spec.data,
            reference_frame="the frame of a test",
            unit="meters" if spec.unit is None else spec.unit,
            conversion=spec.conversion,
            offset=spec.offset,
            **_time_axis(spec, built),
        )
        built[spec.name] = series
        spatial.append(series)
    if position.container == "Position":
        return Position(name=position.name, spatial_series=spatial)
    return BehavioralTimeSeries(name=position.name, time_series=list(built.values()))


def add_external_link(path: Path, member: str, target_file: Path, target: str) -> None:
    """Replace *member* of the file at *path* with an external link to *target_file*.

    Args:
        path: A file that a ``write_nwb_*`` call wrote.
        member: The path of the member to replace, such as
            ``"processing/behavior/pe/nose"``.
        target_file: The file that the link names.
        target: The path of the member in *target_file*.
    """
    import h5py

    with h5py.File(str(path), "r+") as handle:
        del handle[member]
        handle[member] = h5py.ExternalLink(str(target_file), target)


def add_soft_link(path: Path, member: str, target: str) -> None:
    """Replace *member* of the file at *path* with a soft link to *target*."""
    import h5py

    with h5py.File(str(path), "r+") as handle:
        del handle[member]
        handle[member] = h5py.SoftLink(target)


def add_external_storage(path: Path, member: str, external_file: Path) -> None:
    """Make dataset *member* of the file at *path* keep its data in *external_file*.

    The dataset keeps its shape and its type. *external_file* is written with the
    zeros that fill it.
    """
    import h5py

    with h5py.File(str(path), "r+") as handle:
        old = handle[member]
        assert isinstance(old, h5py.Dataset)
        shape = old.shape
        assert shape is not None
        dtype = old.dtype
        del handle[member]
        size = int(np.prod(shape)) * dtype.itemsize
        _ = external_file.write_bytes(bytes(size))
        _ = handle.create_dataset(
            member,
            shape=shape,
            dtype=dtype,
            external=[(str(external_file), 0, size)],
        )


def dandi_file(relative: str) -> Path:
    """Return the DANDI file *relative* to the data directory, or skip the test.

    The directory is ``$MOSAIC_DANDI_DATA``, else ``~/dandi/data``.

    Args:
        relative: The file's path under the directory, such as
            ``"001845/sub-ER1/sub-ER1_ses-01-rc100_behavior.nwb"``.
    """
    root = Path(os.environ.get(DANDI_DATA_VARIABLE, "~/dandi/data")).expanduser()
    path = root / relative
    if not path.is_file():
        pytest.skip(f"{path} is not downloaded")
    return path
