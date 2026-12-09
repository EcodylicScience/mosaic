"""Track converters for Neurodata Without Borders (NWB) files.

The converters read a file through ``pynwb`` and ``ndx-pose``, which the ``nwb``
extra installs. They import both only when they read a file.

:func:`read_nwb` is the adapter. It checks the file's members with the readers of
``safe_load``, as ``sleap_slp`` does before ``sleap_io`` opens a labels file, and
then hands the file to ``pynwb``, which follows links and checks no storage. It
returns plain records, so a converter touches no ``pynwb`` object.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np

from mosaic.core.track_library.safe_load import (
    check_hdf5_link,
    check_hdf5_storage,
    declared_bytes,
    require_within_limit,
    resolve_hdf5_soft_link,
)

if TYPE_CHECKING:
    import h5py
    import numpy.typing as npt
    from pynwb import NWBFile
    from pynwb.base import TimeSeries

    from mosaic.optional_dependency import OptionalModule

__all__ = [
    "NwbContainer",
    "NwbKind",
    "NwbSeries",
    "check_nwb_members",
    "nwb_prerequisites",
    "read_nwb",
]

type NwbKind = Literal["pose", "position"]
"""What :func:`read_nwb` reads: ndx-pose ``PoseEstimation`` containers, or the
``SpatialSeries`` of ``Position`` and ``BehavioralTimeSeries`` containers."""

type NwbContainerKind = Literal["PoseEstimation", "Position", "BehavioralTimeSeries"]


@cache
def nwb_prerequisites() -> tuple[OptionalModule, ...]:
    """Return the prerequisites that name the ``pynwb`` and ``ndx-pose`` packages.

    Every reader of an NWB file lists them, and their ``load`` imports the package
    or refuses with the install line of the ``nwb`` extra.

    Built on the first call, because ``optional_dependency`` imports
    ``mosaic.core.pipeline``, which importing ``mosaic.core.track_library`` must
    not load.
    """
    from mosaic.optional_dependency import OptionalModule

    purpose = "reading NWB files"
    return (
        OptionalModule("pynwb", "nwb", purpose),
        OptionalModule("ndx_pose", "nwb", purpose),
    )


@dataclass(frozen=True, slots=True)
class NwbSeries:
    """One series of a container, read.

    Attributes:
        name: The series' name in its container.
        unit: The unit the file states, as the file spells it.
        values: ``(n, 2)`` positions in that unit, which is ``data * conversion +
            offset`` of the file.
        confidence: One value per row of a pose series that stores them, else
            ``None``.
        times: The time of each row in seconds, as the file stores it
            (``starting_time + k / rate`` for a series on a rate). A repeated
            time or a step back is kept.
    """

    name: str
    unit: str
    values: npt.NDArray[np.float64]
    confidence: npt.NDArray[np.float64] | None
    times: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NwbContainer:
    """One container of a file, read.

    Attributes:
        path: The container's path in the file.
        name: The container's name.
        kind: The container's neurodata type.
        skeleton_nodes: The node names of the skeleton that a ``PoseEstimation``
            links, in order. ``None`` for another container and for a
            ``PoseEstimation`` with no skeleton.
        series: The container's series, sorted by name.
    """

    path: str
    name: str
    kind: NwbContainerKind
    skeleton_nodes: tuple[str, ...] | None
    series: tuple[NwbSeries, ...]


def check_nwb_members(path: Path) -> None:
    """Refuse the file at *path* if a member would make ``pynwb`` read outside it.

    Every external link is refused. A soft link must name a member of the file
    through hard links alone, which is what ``pynwb`` writes for a series that
    shares another's timestamps and for a skeleton. A dataset must keep its data
    in the file, neither in external storage nor mapped from other datasets.
    Reference and object datasets pass, since NWB stores in-file references that
    ``pynwb`` resolves. No value is read.

    Raises:
        UnsafeRawFileError: A member is refused.
        OSError: The file is not HDF5.
    """
    # Deferred so that importing the module loads no HDF5.
    import h5py

    with h5py.File(str(path), "r") as handle:
        names: list[str] = []
        handle.visit_links(names.append)
        for name in names:
            link = handle.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                _ = resolve_hdf5_soft_link(path, handle, name)
                continue
            check_hdf5_link(path, handle, name)
            member = handle[name]
            if isinstance(member, h5py.Dataset):
                check_hdf5_storage(path, member)


def read_nwb(path: Path, kind: NwbKind) -> list[NwbContainer]:
    """Read the containers of *kind* of the NWB file at *path*.

    The file is untrusted. Its members are checked before ``pynwb`` opens it
    (:func:`check_nwb_members`), and the ``data``, ``confidence`` and stored
    ``timestamps`` of the series read must fit in ``raw_array_limit_bytes``,
    counted from their shapes before any value is read. The other datasets of
    the file are not read and not counted.

    Every processing module is searched. A container left with no series of the
    type is skipped. Warnings that ``pynwb`` raises while it builds the file's
    objects, such as those about a cached schema, are not re-emitted: every value
    the result holds is checked here.

    Args:
        path: An NWB file.
        kind: ``"pose"`` reads every ``PoseEstimation`` and its
            ``PoseEstimationSeries``. ``"position"`` reads every ``Position`` and
            the ``SpatialSeries`` of every ``BehavioralTimeSeries``.

    Returns:
        The containers, sorted by path.

    Raises:
        MissingOptionalDependency: The ``nwb`` extra is not installed.
        UnsafeRawFileError: A member is refused, or the series declare more than
            the limit.
        ValueError: ``pynwb`` cannot read the file, or a series is not ``(n, 2)``
            positions, or its confidence or time axis does not have one value per
            row.
        OSError: The file is not HDF5.
    """
    for prerequisite in nwb_prerequisites():
        _ = prerequisite.load()
    check_nwb_members(path)
    # Deferred, after the prerequisites name the extra that a missing package needs.
    from pynwb import NWBHDF5IO

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        io = _built(path, lambda: NWBHDF5IO(path, "r", load_namespaces=True))
        with io:
            found = _containers(_built(path, io.read), kind)
            _require_within_limit(path, found)
            return [_read_container(path, each) for each in found]


@dataclass(frozen=True, slots=True)
class _Found:
    """A container of the file, with its series not yet read."""

    path: str
    name: str
    kind: NwbContainerKind
    skeleton_nodes: tuple[str, ...] | None
    series: dict[str, TimeSeries]


def _built[T](path: Path, build: Callable[[], T]) -> T:
    """Return what *build* makes from the file, or fail with the file named.

    ``pynwb`` and the HDMF library under it raise their own errors for a file they
    cannot read, such as one with no NWB schema or one whose schema they cannot
    build.

    Raises:
        ValueError: *build* raised, and the error is its cause.
    """
    try:
        return build()
    except Exception as exc:
        msg = f"{path} cannot be read as an NWB file: {exc}"
        raise ValueError(msg) from exc


def _containers(nwbfile: NWBFile, kind: NwbKind) -> list[_Found]:
    """The containers of *kind* in every processing module, with a series each."""
    from ndx_pose import PoseEstimation
    from pynwb.behavior import BehavioralTimeSeries, Position, SpatialSeries

    found: list[_Found] = []
    for module_name, module in nwbfile.processing.items():
        for name, interface in module.data_interfaces.items():
            where = f"/processing/{module_name}/{name}"
            if kind == "pose" and isinstance(interface, PoseEstimation):
                skeleton = interface.skeleton
                nodes = (
                    None
                    if skeleton is None
                    else tuple(str(node) for node in skeleton.nodes)
                )
                series: dict[str, TimeSeries] = {**interface.pose_estimation_series}
                found.append(_Found(where, name, "PoseEstimation", nodes, series))
            elif kind == "position" and isinstance(interface, Position):
                series = {**interface.spatial_series}
                found.append(_Found(where, name, "Position", None, series))
            elif kind == "position" and isinstance(interface, BehavioralTimeSeries):
                series = {
                    key: each
                    for key, each in interface.time_series.items()
                    if isinstance(each, SpatialSeries)
                }
                found.append(_Found(where, name, "BehavioralTimeSeries", None, series))
    return sorted((each for each in found if each.series), key=lambda each: each.path)


def _require_within_limit(path: Path, found: Sequence[_Found]) -> None:
    """Refuse the file if the series to read declare more than the limit.

    The count is the declared bytes of each series' ``data``, ``confidence`` and
    stored ``timestamps``, read as float64, and eight bytes a row for the
    timestamps that a series on a rate computes. It reads no value.
    """
    read_as = np.dtype(np.float64)
    total = 0
    for container in found:
        for series in container.series.values():
            total += declared_bytes(series.data, read_as)
            confidence = _confidence(series)
            if confidence is not None:
                total += declared_bytes(confidence, read_as)
            if series.timestamps is not None:
                total += declared_bytes(series.timestamps, read_as)
            else:
                total += (series.data.shape or (0,))[0] * read_as.itemsize
    require_within_limit(path, total, "its series declare")


def _confidence(series: TimeSeries) -> h5py.Dataset | None:
    """The confidence dataset of a pose series, ``None`` for any other series."""
    from ndx_pose import PoseEstimationSeries

    if isinstance(series, PoseEstimationSeries):
        return series.confidence
    return None


def _read_container(path: Path, found: _Found) -> NwbContainer:
    """Read every series of *found*."""
    series = tuple(
        _read_series(path, found, name, each)
        for name, each in sorted(found.series.items())
    )
    return NwbContainer(
        found.path, found.name, found.kind, found.skeleton_nodes, series
    )


def _read_series(
    path: Path, container: _Found, name: str, series: TimeSeries
) -> NwbSeries:
    """Read one series, and refuse it unless every array has one value per row.

    Raises:
        ValueError: The values are not ``(n, 2)``, or the confidence or the time
            axis does not have ``n`` values.
    """
    where = f"{path}: series {name!r} of {container.path}"
    values = np.asarray(_built(path, series.get_data_in_units), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        msg = (
            f"{where} holds data of shape {values.shape}, and mosaic reads "
            "positions of shape (n, 2)"
        )
        raise ValueError(msg)
    rows = values.shape[0]
    times = np.asarray(_built(path, series.get_timestamps), dtype=np.float64)
    if times.shape != (rows,):
        msg = f"{where} has a time axis of shape {times.shape} for {rows} rows"
        raise ValueError(msg)
    dataset = _confidence(series)
    confidence = None
    if dataset is not None:
        confidence = np.asarray(_built(path, lambda: dataset[()]), dtype=np.float64)
        if confidence.shape != (rows,):
            msg = f"{where} has confidence of shape {confidence.shape} for {rows} rows"
            raise ValueError(msg)
    return NwbSeries(name, series.unit, values, confidence, times)
