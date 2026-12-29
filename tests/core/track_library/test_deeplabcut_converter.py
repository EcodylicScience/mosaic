"""Tests for the generic DeepLabCut track converter."""

from __future__ import annotations

import math
from pathlib import Path
import pickle
import struct
import tracemalloc
from typing import Literal
import warnings

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from mosaic.core.schema import ensure_track_schema
from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.deeplabcut import DlcConverter, DlcParams, load_dlc
from mosaic.core.track_library.safe_load import (
    TRUST_VARIABLE,
    PickledFormatNotTrustedError,
    UnsafeRawFileError,
    check_hdf5_file,
    read_pandas_hdf_frame,
)

from tests.helpers import unpickling_member, write_dlc_csv, write_pandas_hdf

_BODYPARTS = ["snout", "midbody", "tailtip"]
_BLOSC_FILTER = 32001
# The bytes one decoded label takes besides its stored bytes.
_PYTHON_OBJECT_BYTES = 64


def test_load_dlc_single_animal(tmp_path: Path) -> None:
    csv = tmp_path / "single.csv"
    vals = write_dlc_csv(csv, _BODYPARTS, n_frames=20)

    individuals = load_dlc(csv)
    assert len(individuals) == 1
    indiv = individuals[0]
    assert indiv.bodyparts == _BODYPARTS
    assert indiv.x.shape == (20, len(_BODYPARTS))
    assert indiv.likelihood is not None
    np.testing.assert_allclose(indiv.x[:, 0], vals[:, 0, 0], rtol=1e-5)
    np.testing.assert_allclose(indiv.likelihood[:, 1], vals[:, 1, 2], rtol=1e-5)


def test_dlc_converter_single_animal_schema(tmp_path: Path) -> None:
    csv = tmp_path / "single.csv"
    write_dlc_csv(csv, _BODYPARTS, n_frames=20)

    df = DlcConverter().convert(
        csv, DlcParams(fps=50.0), EntryHints(group="g1", sequence="s1")
    )

    # Required trex_v1 columns + pose prefixes present.
    _, report = ensure_track_schema(df, "trex_v1", strict=True, source=str(csv))
    assert report["missing_required"] == []
    assert report["missing_prefixes"] == []

    assert len(df) == 20
    assert set(df["id"]) == {0}
    assert (df["group"] == "g1").all()
    assert (df["sequence"] == "s1").all()
    # 3 keypoints -> poseX0..2, poseY0..2, poseP0..2
    for k in range(len(_BODYPARTS)):
        assert f"poseX{k}" in df.columns
        assert f"poseY{k}" in df.columns
        assert f"poseP{k}" in df.columns
    # time derived from fps
    np.testing.assert_allclose(df["time"].to_numpy(), np.arange(20) / 50.0)
    # centroid equals mean of keypoint x's
    pose_x = df[[f"poseX{k}" for k in range(len(_BODYPARTS))]].to_numpy()
    np.testing.assert_allclose(
        df["X"].to_numpy(), np.nanmean(pose_x, axis=1), rtol=1e-6
    )


def test_dlc_converter_multi_animal(tmp_path: Path) -> None:
    csv = tmp_path / "multi.csv"
    individuals = ("fish0", "fish1")
    _ = write_dlc_csv(csv, _BODYPARTS, n_frames=15, individuals=individuals)
    n = len(individuals)

    assert len(load_dlc(csv)) == n

    df = DlcConverter().convert(
        csv, DlcParams(fps=30.0), EntryHints(group="g", sequence="rec")
    )
    assert set(df["id"]) == set(range(n))
    # Each individual contributes n_frames rows.
    assert len(df) == 15 * n


def test_dlc_converter_keeps_a_first_frame_without_detections(tmp_path: Path) -> None:
    """A table whose first row is empty cells is a frame 0 with NaN positions."""
    csv = tmp_path / "tracklets.csv"
    values = np.arange(4 * len(_BODYPARTS) * 3, dtype=float).reshape(4, -1, 3)
    values[0] = np.nan
    _ = write_dlc_csv(csv, _BODYPARTS, values=values)

    df = DlcConverter().convert(csv, DlcParams(fps=10.0), EntryHints())

    assert df["frame"].tolist() == [0, 1, 2, 3]
    assert df[["poseX0", "poseY0", "poseP0"]].iloc[0].isna().all()
    assert df["poseX0"].iloc[1] == values[1, 0, 0]
    assert df["poseY2"].iloc[3] == values[3, 2, 1]
    np.testing.assert_allclose(df["time"].to_numpy(), np.arange(4) / 10.0)


def test_dlc_converter_csv_h5_roundtrip(tmp_path: Path) -> None:
    """A DLC export saved as HDF5 yields the same poses as the CSV form."""
    csv = tmp_path / "single.csv"
    write_dlc_csv(csv, _BODYPARTS, n_frames=12)

    indiv = load_dlc(csv)[0]
    # Build the equivalent maDLC-less HDF5 with a (scorer, bodypart, coord) index.
    cols = pd.MultiIndex.from_tuples(
        [("DLC_model", bp, c) for bp in _BODYPARTS for c in ("x", "y", "likelihood")],
        names=["scorer", "bodyparts", "coords"],
    )
    flat = np.empty((12, len(_BODYPARTS) * 3))
    for b in range(len(_BODYPARTS)):
        flat[:, b * 3 + 0] = indiv.x[:, b]
        flat[:, b * 3 + 1] = indiv.y[:, b]
        assert indiv.likelihood is not None
        flat[:, b * 3 + 2] = indiv.likelihood[:, b]
    h5 = tmp_path / "single.h5"
    write_pandas_hdf(pd.DataFrame(flat, columns=cols), h5, key="df")

    converter = DlcConverter()
    df_csv = converter.convert(csv, DlcParams(fps=30.0), EntryHints())
    df_h5 = converter.convert(h5, DlcParams(fps=30.0), EntryHints())
    np.testing.assert_allclose(
        df_csv[["poseX0", "poseY1", "poseP2"]].to_numpy(),
        df_h5[["poseX0", "poseY1", "poseP2"]].to_numpy(),
        rtol=1e-6,
    )


def _dlc_frame(individuals: tuple[str, ...]) -> pd.DataFrame:
    """A DeepLabCut pose table with a missing value, as DeepLabCut writes it."""
    levels: list[list[str]] = [["DLC_model"]]
    names = ["scorer"]
    if individuals:
        levels.append(list(individuals))
        names.append("individuals")
    levels += [_BODYPARTS, ["x", "y", "likelihood"]]
    names += ["bodyparts", "coords"]
    columns = pd.MultiIndex.from_product(levels, names=names)
    values = np.random.default_rng(0).uniform(0, 100, (7, len(columns)))
    values[2, 1] = np.nan
    return pd.DataFrame(values, columns=columns)


def _pandas_frame(path: Path) -> pd.DataFrame:
    """The frame that pandas itself reads from *path*."""
    frame = pd.read_hdf(path)
    assert isinstance(frame, pd.DataFrame)
    return frame


@pytest.fixture
def untrusted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the trust flag, so a layout the reader refuses cannot fall back."""
    monkeypatch.delenv(TRUST_VARIABLE, raising=False)


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize("fmt", ["fixed", "table"])
@pytest.mark.parametrize("individuals", [(), ("fish0", "fish1")])
def test_a_pandas_hdf_frame_reads_as_pandas_reads_it(
    tmp_path: Path, fmt: Literal["fixed", "table"], individuals: tuple[str, ...]
) -> None:
    path = tmp_path / "pose.h5"
    write_pandas_hdf(_dlc_frame(individuals), path, format=fmt)

    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize("fmt", ["fixed", "table"])
def test_a_frame_of_several_dtypes_reads_in_its_column_order(
    tmp_path: Path, fmt: Literal["fixed", "table"]
) -> None:
    path = tmp_path / "mixed.h5"
    frame = pd.DataFrame(
        {"a": [1.5, 2.5], "b": np.array([1, 2], dtype=np.int32), "c": [0.5, np.nan]},
        index=pd.Index([10, 20], name="frame"),
    )
    write_pandas_hdf(frame, path, key="pose", format=fmt)

    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))


def test_an_object_column_is_refused_before_anything_unpickles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "marker"
    path = tmp_path / "hostile.h5"
    frame = pd.DataFrame({"x": [1.0], "payload": unpickling_member(marker)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        write_pandas_hdf(frame, path)
    monkeypatch.setenv(TRUST_VARIABLE, "1")

    with pytest.raises(UnsafeRawFileError, match="variable-length"):
        read_pandas_hdf_frame(path)

    assert not marker.exists(), "the refusal unpickled the payload"
    _ = pd.read_hdf(path)
    assert marker.exists(), "the fixture must unpickle when pandas reads it"


def _pose_group(path: Path) -> h5py.File:
    """An HDF5 file holding one group with a small dataset, open for writing."""
    handle = h5py.File(path, "w")
    handle.create_group("pose").create_dataset("values", data=np.zeros(4))
    return handle


def test_a_soft_link_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "soft.h5"
    with _pose_group(path) as handle:
        handle["pose/alias"] = h5py.SoftLink("/pose/values")

    with pytest.raises(UnsafeRawFileError, match="link") as caught:
        read_pandas_hdf_frame(path)

    assert caught.value.member == "pose/alias"


def test_an_external_link_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as handle:
        handle["data"] = np.zeros(4)
    path = tmp_path / "external_link.h5"
    with _pose_group(path) as handle:
        handle["pose/elsewhere"] = h5py.ExternalLink(str(other), "/data")

    with pytest.raises(UnsafeRawFileError, match="link"):
        read_pandas_hdf_frame(path)


def test_a_dataset_stored_in_another_file_is_refused(tmp_path: Path) -> None:
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"\0" * 32)
    path = tmp_path / "external_storage.h5"
    with _pose_group(path) as handle:
        handle.create_dataset(
            "pose/outside", shape=(4,), dtype="<f8", external=[(str(raw), 0, 32)]
        )

    with pytest.raises(UnsafeRawFileError, match="external") as caught:
        read_pandas_hdf_frame(path)

    assert caught.value.member == "pose/outside"


def test_a_virtual_dataset_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "virtual.h5"
    with _pose_group(path) as handle:
        layout = h5py.VirtualLayout(shape=(4,), dtype="<f8")
        layout[:] = h5py.VirtualSource(".", "pose/values", shape=(4,))
        handle.create_virtual_dataset("pose/mapped", layout)

    with pytest.raises(UnsafeRawFileError, match="virtual"):
        read_pandas_hdf_frame(path)


def test_a_huge_declared_shape_is_refused_without_allocating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "huge.h5"
    with _pose_group(path) as handle:
        handle.create_dataset("pose/huge", shape=(2**40,), dtype="<f8", chunks=(1024,))
    monkeypatch.setenv(TRUST_VARIABLE, "1")

    with pytest.raises(UnsafeRawFileError, match="MOSAIC_RAW_ARRAY_LIMIT_BYTES"):
        read_pandas_hdf_frame(path)


@pytest.mark.usefixtures("untrusted")
def test_a_file_must_hold_exactly_one_top_level_group(tmp_path: Path) -> None:
    path = tmp_path / "two.h5"
    with _pose_group(path) as handle:
        handle.create_group("second")

    with pytest.raises(PickledFormatNotTrustedError, match="one top-level group"):
        read_pandas_hdf_frame(path)


def test_an_unknown_layout_loads_only_when_pickled_files_are_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dated.h5"
    frame = pd.DataFrame(
        {"x": [1.0, 2.0]}, index=pd.date_range("2026-01-01", periods=2)
    )
    write_pandas_hdf(frame, path)
    monkeypatch.delenv(TRUST_VARIABLE, raising=False)

    with pytest.raises(PickledFormatNotTrustedError, match="CSV"):
        read_pandas_hdf_frame(path)

    monkeypatch.setenv(TRUST_VARIABLE, "1")
    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))


def test_the_converter_reads_h5_through_the_safe_reader(tmp_path: Path) -> None:
    path = tmp_path / "soft.h5"
    with _pose_group(path) as handle:
        handle["pose/alias"] = h5py.SoftLink("/pose/values")

    with pytest.raises(UnsafeRawFileError) as caught:
        load_dlc(path)

    assert caught.value.member == "pose/alias"


def _copy_attribute(
    source: h5py.Group | h5py.Dataset, target: h5py.Group | h5py.Dataset, name: str
) -> None:
    """Copy attribute *name* in its stored datatype.

    h5py converts the values it reads, and it has no conversion for the one-bit
    bitfield that PyTables 3.12 stores a boolean in.
    """
    stored = source.attrs.get_id(name)
    datatype = stored.get_type()
    copy = h5py.h5a.create(target.id, name.encode(), datatype, stored.get_space())
    if stored.shape is None:
        return
    value = np.zeros(stored.shape, dtype=stored.dtype)
    stored.read(value, mtype=datatype)
    copy.write(value, mtype=datatype)


def _with_attribute(tmp_path: Path, name: str, payload: bytes) -> Path:
    """A DeepLabCut table-format export whose group attribute *name* is *payload*."""
    written = tmp_path / "written.h5"
    write_pandas_hdf(_dlc_frame(()), written, format="table")
    # A group made in the latest format stores an attribute past the 64 KiB
    # that a node's header holds, which the group PyTables writes cannot. The
    # table's own index is left behind, since the reader does not read it.
    path = tmp_path / "pose.h5"
    with (
        h5py.File(written, "r") as source,
        h5py.File(path, "w", libver="latest") as handle,
    ):
        original = source["df_with_missing"]
        table = source["df_with_missing/table"]
        assert isinstance(original, h5py.Group)
        assert isinstance(table, h5py.Dataset)
        group = handle.create_group("df_with_missing")
        for key in original.attrs.keys():
            _copy_attribute(original, group, key)
        group.copy(table, "table")
        group.attrs[name] = np.bytes_(payload)
    return path


def _calling_payloads(marker: Path) -> dict[str, bytes]:
    """Pickles that call code when unpickled: through a global and a persistent id."""
    return {
        "global": pickle.dumps(unpickling_member(marker)[0], protocol=0),
        "persistent id": b"Pmarker\n.",
    }


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize("payload_name", ["global", "persistent id"])
@pytest.mark.parametrize("attribute", ["pandas_type", "info"])
def test_a_pickled_attribute_that_calls_code_is_refused_without_running(
    tmp_path: Path, payload_name: str, attribute: str
) -> None:
    marker = tmp_path / "marker"
    payload = _calling_payloads(marker)[payload_name]
    path = _with_attribute(tmp_path, attribute, payload)

    with pytest.raises(PickledFormatNotTrustedError, match=attribute):
        read_pandas_hdf_frame(path)

    assert not marker.exists(), "the refusal ran the pickle"


def _memo_bomb(text_bytes: int, references: int) -> bytes:
    """A pickle of one string, memoized, then a list naming it *references* times."""
    text = b"x" * text_bytes
    head = b"\x80\x04X" + struct.pack("<I", len(text)) + text + b"\x94("
    return head + b"h\x00" * references + b"l."


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize(
    ("payload", "refusal"),
    [
        (_memo_bomb(30_000, 15_000), "pandas"),
        (b"\x80\x02" + b"]" * 20_000 + b"a" * 19_999 + b".", "nests"),
        (b"\x80\x02]q\x00h\x00a.", "nests"),
    ],
    ids=["memo-bomb", "deep-nesting", "self-reference"],
)
@pytest.mark.parametrize("attribute", ["pandas_type", "index_cols"])
def test_a_pickled_attribute_that_expands_is_refused_in_bounded_memory(
    tmp_path: Path, payload: bytes, refusal: str, attribute: str
) -> None:
    path = _with_attribute(tmp_path, attribute, payload)

    tracemalloc.start()
    try:
        with pytest.raises(PickledFormatNotTrustedError, match=refusal) as caught:
            read_pandas_hdf_frame(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(str(caught.value)) < 1_000
    assert peak < 20 * 1024**2


def _with_group_attribute(
    tmp_path: Path, name: str, value: object, dtype: np.dtype[np.generic] | None = None
) -> Path:
    """A DeepLabCut fixed-format export whose group attribute *name* is *value*."""
    path = tmp_path / "pose.h5"
    write_pandas_hdf(_dlc_frame(()), path)
    with h5py.File(path, "a") as handle:
        group = handle["df_with_missing"]
        del group.attrs[name]
        group.attrs.create(name, value, dtype=dtype)
    return path


@pytest.mark.parametrize(
    "attribute",
    [
        pytest.param(_memo_bomb(100_000, 10_000), id="pickle-over-cap"),
        pytest.param(b"x" * 100_000, id="text-over-cap"),
    ],
)
def test_an_attribute_past_the_cap_is_refused_unread(
    tmp_path: Path, attribute: bytes
) -> None:
    path = _with_attribute(tmp_path, "pandas_type", attribute)

    with pytest.raises(UnsafeRawFileError, match="attribute pandas_type") as caught:
        read_pandas_hdf_frame(path)

    assert not isinstance(caught.value, PickledFormatNotTrustedError)


def test_a_variable_length_attribute_is_refused_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _with_group_attribute(
        tmp_path, "pandas_type", ["frame", "frame"], dtype=h5py.string_dtype()
    )
    read_names: list[str] = []
    read_attribute = h5py.AttributeManager.__getitem__

    def recording_read(manager: h5py.AttributeManager, name: str) -> object:
        read_names.append(name)
        return read_attribute(manager, name)

    monkeypatch.setattr(h5py.AttributeManager, "__getitem__", recording_read)
    monkeypatch.setenv(TRUST_VARIABLE, "1")

    tracemalloc.start()
    try:
        with pytest.raises(UnsafeRawFileError, match="variable-length") as caught:
            read_pandas_hdf_frame(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert caught.value.member == "df_with_missing"
    assert peak < 20 * 1024**2
    assert "pandas_type" not in read_names


@pytest.mark.usefixtures("untrusted")
def test_an_array_where_a_scalar_attribute_belongs_is_refused(tmp_path: Path) -> None:
    path = _with_group_attribute(
        tmp_path, "pandas_type", np.array([b"frame", b"frame"])
    )

    with pytest.raises(PickledFormatNotTrustedError, match="pandas_type"):
        read_pandas_hdf_frame(path)


def test_a_string_index_that_expands_past_the_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "labeled.h5"
    rows = 500
    frame = pd.DataFrame(
        {"x": np.zeros(rows)},
        index=pd.Index([f"{row % 100:02d}" for row in range(rows)]),
    )
    write_pandas_hdf(frame, path)
    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", "10000")
    with h5py.File(path, "r") as handle:
        labels = handle["df_with_missing/axis1"]
        assert isinstance(labels, h5py.Dataset)
        assert labels.dtype.itemsize * rows < 10_000

    with pytest.raises(
        UnsafeRawFileError, match="MOSAIC_RAW_ARRAY_LIMIT_BYTES"
    ) as caught:
        read_pandas_hdf_frame(path)

    assert not isinstance(caught.value, PickledFormatNotTrustedError)


@pytest.mark.usefixtures("untrusted")
def test_a_string_level_of_a_fixed_multiindex_is_charged_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "levels.h5"
    columns = pd.MultiIndex.from_product(
        [[f"animal{number:03d}" for number in range(40)], ["x", "y"]],
        names=["individuals", "coords"],
    )
    frame = pd.DataFrame(np.zeros((3, len(columns))), columns=columns)
    write_pandas_hdf(frame, path, key="pose")
    with h5py.File(path, "r") as handle:
        declared = check_hdf5_file(path, handle)
        pose = handle["pose"]
        assert isinstance(pose, h5py.Group)
        decoded = 0
        for name in pose.keys():
            node = pose[name]
            if not isinstance(node, h5py.Dataset):
                continue
            if any(part in name for part in ("_level", "_label", "_items")):
                per_element = _PYTHON_OBJECT_BYTES
                if node.dtype.kind == "S":
                    per_element += 4 * node.dtype.itemsize
                decoded += math.prod(node.shape or ()) * per_element
    limit = declared + decoded

    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", str(limit))
    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))

    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", str(limit - 1))
    with pytest.raises(UnsafeRawFileError, match="MOSAIC_RAW_ARRAY_LIMIT_BYTES"):
        read_pandas_hdf_frame(path)


@pytest.mark.skipif(
    h5py.h5z.filter_avail(_BLOSC_FILTER), reason="h5py reads blosc here"
)
def test_a_filter_only_pytables_reads_loads_only_when_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "blosc.h5"
    write_pandas_hdf(_dlc_frame(()), path, complib="blosc", complevel=5)
    monkeypatch.delenv(TRUST_VARIABLE, raising=False)

    with pytest.raises(PickledFormatNotTrustedError, match="filter"):
        read_pandas_hdf_frame(path)

    monkeypatch.setenv(TRUST_VARIABLE, "1")
    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))


def test_a_datatype_without_a_numpy_equivalent_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "time.h5"
    with _pose_group(path) as handle:
        group = handle["pose"]
        assert isinstance(group, h5py.Group)
        space = h5py.h5s.create_simple((4,))
        h5py.h5d.create(group.id, b"stamps", h5py.h5t.UNIX_D32LE, space)

    with pytest.raises(UnsafeRawFileError, match="datatype") as caught:
        read_pandas_hdf_frame(path)

    assert caught.value.member == "pose/stamps"


def _bitfield(*, size: int = 1, precision: int = 1, offset: int = 0) -> h5py.h5t.TypeID:
    """A bitfield datatype, by default the one of a PyTables 3.12 boolean.

    h5py cannot set the precision or the offset of a datatype. This decodes HDF5's
    encoding of one: a prefix and the class, the size, the offset and the precision.
    """
    return h5py.h5t.decode(
        b"\x03\x00\x14\x00\x00\x00" + struct.pack("<IHH", size, offset, precision)
    )


def _replace_attribute(
    node: h5py.Group | h5py.Dataset,
    name: str,
    value: np.ndarray,
    datatype: h5py.h5t.TypeID,
) -> None:
    """Store *value* as attribute *name* of *node* in *datatype*, unconverted."""
    if name in node.attrs:
        del node.attrs[name]
    space = h5py.h5s.create_simple(value.shape) if value.shape else _scalar_space()
    attribute = h5py.h5a.create(node.id, name.encode(), datatype, space)
    attribute.write(value, mtype=datatype)


def _scalar_space() -> h5py.h5s.SpaceID:
    return h5py.h5s.create(h5py.h5s.SCALAR)


def _replace_dataset(
    group: h5py.Group, key: str, value: np.ndarray, datatype: h5py.h5t.TypeID
) -> None:
    """Store *value* as dataset *key* in *datatype*, keeping its attributes."""
    old = group[key]
    assert isinstance(old, h5py.Dataset)
    del group[key]
    space = h5py.h5s.create_simple(value.shape)
    stored = h5py.h5d.create(group.id, key.encode(), datatype, space)
    contiguous = np.ascontiguousarray(value)
    stored.write(h5py.h5s.ALL, h5py.h5s.ALL, contiguous, mtype=datatype)
    new = group[key]
    assert isinstance(new, h5py.Dataset)
    for name in old.attrs.keys():
        _copy_attribute(old, new, name)


def _store_transposed_in_one_bit(group: h5py.Group) -> None:
    """Rewrite each ``transposed`` attribute under *group* as PyTables 3.12 does."""
    for key in group.keys():
        node = group[key]
        if isinstance(node, h5py.Dataset) and "transposed" in node.attrs:
            value = np.ones((), dtype=np.uint8)
            _replace_attribute(node, "transposed", value, _bitfield())


def _fixed_format_group(handle: h5py.File) -> h5py.Group:
    group = handle["df_with_missing"]
    assert isinstance(group, h5py.Group)
    return group


_FLAGS = pd.DataFrame({"still": [True, False, True], "moving": [False, False, True]})


@pytest.mark.usefixtures("untrusted")
def test_a_fixed_frame_with_one_bit_attributes_reads(tmp_path: Path) -> None:
    path = tmp_path / "pose.h5"
    frame = _dlc_frame(("fish0", "fish1"))
    write_pandas_hdf(frame, path)
    with h5py.File(path, "a") as handle:
        _store_transposed_in_one_bit(_fixed_format_group(handle))

    assert_frame_equal(read_pandas_hdf_frame(path), frame)


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize(
    ("byte", "transposed"),
    [
        pytest.param(1, True, id="true"),
        pytest.param(0, False, id="false"),
        pytest.param(0xFE, False, id="false-with-unused-bits-set"),
    ],
)
def test_a_one_bit_transposed_attribute_orients_the_values(
    tmp_path: Path, byte: int, transposed: bool
) -> None:
    path = tmp_path / "square.h5"
    frame = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["a", "b"])
    write_pandas_hdf(frame, path)
    with h5py.File(path, "a") as handle:
        block = _fixed_format_group(handle)["block0_values"]
        assert isinstance(block, h5py.Dataset)
        stored = block[()]
        value = np.array(byte, dtype=np.uint8)
        _replace_attribute(block, "transposed", value, _bitfield())

    values = read_pandas_hdf_frame(path).to_numpy()

    np.testing.assert_array_equal(values, stored if transposed else stored.T)


@pytest.mark.usefixtures("untrusted")
@pytest.mark.parametrize("datatype", ["full-width", "one-bit"])
def test_a_fixed_boolean_array_reads_alike_from_either_pytables(
    tmp_path: Path, datatype: str
) -> None:
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path)
    stored = h5py.h5t.STD_B8LE if datatype == "full-width" else _bitfield()
    with h5py.File(path, "a") as handle:
        values = _FLAGS.to_numpy(dtype=np.uint8)
        _replace_dataset(_fixed_format_group(handle), "block0_values", values, stored)

    assert_frame_equal(read_pandas_hdf_frame(path), _FLAGS.astype(np.uint8))


@pytest.mark.usefixtures("untrusted")
def test_the_unused_bits_of_a_one_bit_boolean_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path)
    values = _FLAGS.to_numpy(dtype=np.uint8) | 0xFE
    with h5py.File(path, "a") as handle:
        group = _fixed_format_group(handle)
        _replace_dataset(group, "block0_values", values, _bitfield())

    assert_frame_equal(read_pandas_hdf_frame(path), _FLAGS.astype(np.uint8))


@pytest.mark.usefixtures("untrusted")
def test_one_bit_booleans_that_were_never_stored_read_as_zeros(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5 leaves the read buffer unchanged for values without storage."""
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path)
    with h5py.File(path, "a") as handle:
        group = _fixed_format_group(handle)
        del group["block0_values"]
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        space = h5py.h5s.create_simple(_FLAGS.shape)
        _ = h5py.h5d.create(group.id, b"block0_values", _bitfield(), space, plist)
        block = group["block0_values"]
        assert isinstance(block, h5py.Dataset)
        value = np.ones((), dtype=np.uint8)
        _replace_attribute(block, "transposed", value, _bitfield())
    allocate = np.empty

    def allocate_dirty(
        shape: int | tuple[int, ...], dtype: npt.DTypeLike = float
    ) -> np.ndarray:
        """An uninitialized array whose bytes are all set, as reused memory can be."""
        array = allocate(shape, dtype=dtype)
        if array.dtype == np.uint8:
            array.fill(0xFF)
        return array

    monkeypatch.setattr(np, "empty", allocate_dirty)
    frame = read_pandas_hdf_frame(path)
    monkeypatch.undo()

    assert_frame_equal(frame, _FLAGS.astype(np.uint8) * 0)


def test_a_table_of_one_bit_booleans_is_refused_by_column_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path, format="table")
    row = np.dtype([("index", "<i8"), ("values_block_0", "u1", (2,))])
    rows = np.zeros(len(_FLAGS), dtype=row)
    rows["index"] = np.arange(len(_FLAGS))
    rows["values_block_0"] = _FLAGS.to_numpy(dtype=np.uint8)
    datatype = h5py.h5t.create(h5py.h5t.COMPOUND, row.itemsize)
    assert isinstance(datatype, h5py.h5t.TypeCompoundID)
    datatype.insert(b"index", 0, h5py.h5t.STD_I64LE)
    flags = h5py.h5t.array_create(_bitfield(), (2,))
    datatype.insert(b"values_block_0", 8, flags)
    with h5py.File(path, "a") as handle:
        _replace_dataset(_fixed_format_group(handle), "table", rows, datatype)
    monkeypatch.delenv(TRUST_VARIABLE, raising=False)

    with pytest.raises(PickledFormatNotTrustedError, match="'still', 'moving'"):
        read_pandas_hdf_frame(path)

    monkeypatch.setenv(TRUST_VARIABLE, "1")
    assert_frame_equal(read_pandas_hdf_frame(path), _pandas_frame(path))


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param({"size": 2, "precision": 9}, id="size"),
        pytest.param({"precision": 3}, id="precision"),
        pytest.param({"offset": 1}, id="offset"),
    ],
)
@pytest.mark.parametrize("place", ["attribute", "array"])
def test_another_partial_bitfield_is_refused_even_when_trusted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    malformed: dict[str, int],
    place: str,
) -> None:
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path)
    datatype = _bitfield(**malformed)
    dtype = np.dtype(f"u{malformed.get('size', 1)}")
    with h5py.File(path, "a") as handle:
        group = _fixed_format_group(handle)
        _store_transposed_in_one_bit(group)
        if place == "array":
            values = _FLAGS.to_numpy(dtype=dtype)
            _replace_dataset(group, "block0_values", values, datatype)
        else:
            block = group["block0_values"]
            assert isinstance(block, h5py.Dataset)
            value = np.ones((), dtype=dtype)
            _replace_attribute(block, "transposed", value, datatype)
    monkeypatch.setenv(TRUST_VARIABLE, "1")

    with pytest.raises(UnsafeRawFileError, match="bitfield") as caught:
        read_pandas_hdf_frame(path)

    assert not isinstance(caught.value, PickledFormatNotTrustedError)
    assert caught.value.member == "df_with_missing/block0_values"


@pytest.mark.usefixtures("untrusted")
def test_an_array_of_one_bit_booleans_is_no_scalar_attribute(tmp_path: Path) -> None:
    path = tmp_path / "flags.h5"
    write_pandas_hdf(_FLAGS, path)
    with h5py.File(path, "a") as handle:
        block = _fixed_format_group(handle)["block0_values"]
        assert isinstance(block, h5py.Dataset)
        value = np.ones(2, dtype=np.uint8)
        _replace_attribute(block, "transposed", value, _bitfield())

    with pytest.raises(PickledFormatNotTrustedError, match="transposed is an array"):
        read_pandas_hdf_frame(path)
