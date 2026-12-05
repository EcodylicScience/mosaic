"""MAT-files that a test builds byte by byte, where ``savemat`` writes no such file.

The element builders follow the layout of the MathWorks "MAT-File Format" document:
a header, then data elements that each open with a tag, an miMATRIX holding array
flags, dimensions, a name and its parts.
"""

from __future__ import annotations

from pathlib import Path
import struct
import zlib

import h5py
import numpy as np

MI_INT8 = 1
MI_UINT8 = 2
MI_INT32 = 5
MI_UINT32 = 6
MI_DOUBLE = 9
MI_MATRIX = 14
MI_COMPRESSED = 15
MI_UTF8 = 16
MX_CELL = 1
MX_STRUCT = 2
MX_CHAR = 4
MX_DOUBLE = 6
MAT_COMPLEX_FLAG = 0x08
MAT_HEADER_BYTES = 128
_HEADER_TEXT_BYTES = 116
_USER_BLOCK_BYTES = 512


def mat_header(order: str = "<") -> bytes:
    """The 128 bytes that open a MAT v5 file, in byte order *order* (``"<"`` or ``">"``)."""
    version = struct.pack(order + "H", 0x0100)
    marker = b"IM" if order == "<" else b"MI"
    text = b"MATLAB 5.0 MAT-file".ljust(_HEADER_TEXT_BYTES, b" ")
    return text + bytes(8) + version + marker


def mat_element(data_type: int, data: bytes, *, order: str = "<") -> bytes:
    """A data element in its normal form, padded to a multiple of 8 bytes."""
    padding = bytes(-len(data) % 8)
    return struct.pack(order + "II", data_type, len(data)) + data + padding


def mat_small_element(data_type: int, data: bytes, *, order: str = "<") -> bytes:
    """A data element of at most 4 bytes, in the small form."""
    assert len(data) <= 4
    word = data_type | len(data) << 16
    return struct.pack(order + "I", word) + data.ljust(4, b"\0")


def mat_compressed_element(inflated: bytes, *, order: str = "<") -> bytes:
    """An miCOMPRESSED element holding the zlib stream of *inflated*, which has no padding."""
    stream = zlib.compress(inflated)
    return struct.pack(order + "II", MI_COMPRESSED, len(stream)) + stream


def mat_matrix(
    mx_class: int,
    dims: tuple[int, ...],
    name: bytes,
    *parts: bytes,
    order: str = "<",
    flag_bits: int = 0,
) -> bytes:
    """An miMATRIX element with its array flags, dimensions and name, then *parts*."""
    word = mx_class | flag_bits << 8
    flags = mat_element(MI_UINT32, struct.pack(order + "II", word, 0), order=order)
    shape = mat_element(
        MI_INT32, struct.pack(f"{order}{len(dims)}i", *dims), order=order
    )
    body = flags + shape + mat_element(MI_INT8, name, order=order) + b"".join(parts)
    return mat_element(MI_MATRIX, body, order=order)


def mat_scalar(value: float, *, order: str = "<") -> bytes:
    """A 1 by 1 double matrix with an empty name, as a cell holds it."""
    data = mat_element(MI_DOUBLE, struct.pack(order + "d", value), order=order)
    return mat_matrix(MX_DOUBLE, (1, 1), b"", data, order=order)


def mat_zero_field_struct(count: int, name: bytes) -> bytes:
    """A 1 by *count* struct matrix that has no fields, so it holds no nested matrix."""
    length = mat_element(MI_INT32, struct.pack("<i", 1))
    return mat_matrix(MX_STRUCT, (1, count), name, length, mat_element(MI_INT8, b""))


def write_mat_elements(path: Path, *elements: bytes, order: str = "<") -> Path:
    """Write a MAT v5 file of its header and then *elements*, and return *path*."""
    _ = path.write_bytes(mat_header(order) + b"".join(elements))
    return path


def write_v73_mat(path: Path, variable: str = "m1") -> Path:
    """Write a MATLAB v7.3 file holding one HDF5 dataset named *variable*.

    A v7.3 file is HDF5 behind a 512-byte user block that holds a MAT header.

    Args:
        path: Where to write the file.
        variable: The name of the dataset.

    Returns:
        *path*.
    """
    bare = path.with_suffix(".h5")
    with h5py.File(bare, "w") as handle:
        _ = handle.create_dataset(variable, data=np.zeros(3))
    text = b"MATLAB 7.3 MAT-file".ljust(_HEADER_TEXT_BYTES, b" ")
    header = text + b"\x00" * 8 + b"\x00\x02" + b"IM"
    _ = path.write_bytes(header.ljust(_USER_BLOCK_BYTES, b"\x00") + bare.read_bytes())
    return path


def write_mat_with_oversized_dimensions(path: Path, declared_bytes: int) -> Path:
    """Write a compressed MAT v5 file whose dimensions element declares *declared_bytes*.

    The element holds that many zero bytes, which compress to almost nothing, so
    the file is far smaller than what a reader allocates for the element.

    Args:
        path: Where to write the file.
        declared_bytes: The byte count of the dimensions sub-element.

    Returns:
        *path*.
    """
    flags = mat_element(MI_UINT32, struct.pack("<II", MX_DOUBLE, 0))
    dimensions = mat_element(MI_INT32, bytes(declared_bytes))
    name = mat_element(MI_INT8, b"x")
    matrix = mat_element(MI_MATRIX, flags + dimensions + name)
    return write_mat_elements(path, mat_compressed_element(matrix))
