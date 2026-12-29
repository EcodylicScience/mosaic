"""Load raw files that a user, or an upload, supplied.

A supplied file is untrusted. A loader here never unpickles one, so the file
cannot run code, and refuses arrays whose declared sizes add up past
`raw_array_limit_bytes`, so it cannot exhaust memory. A format that can only be
read by unpickling loads only when `MOSAIC_TRUST_PICKLED_FILES=1` says the
files are trusted. A MAT v5 file is bounded by walking its elements, which
counts what `scipy.io.loadmat` would allocate for them, before any is loaded.
`load_mat_variables` and `mat_file_variables` are the only readers of a MAT-file:
no converter names `loadmat` or `whosmat`
(`tests/meta/test_converters_do_not_unpickle.py`).

The refusals are `UnsafeRawFileError`, not a `TrackSchemaError`, so a batch
conversion records the refused file as failed and goes on to the next one.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import pickle
import posixpath
import reprlib
import struct
from typing import TYPE_CHECKING, NoReturn
import zipfile
import zlib

import numpy as np
import pandas as pd

from mosaic.core.narrowing import (
    is_object_list,
    is_object_mapping,
    is_object_set,
    is_object_tuple,
)
from mosaic.env_settings import flag_env, int_env

if TYPE_CHECKING:
    import h5py

__all__ = [
    "LIMIT_VARIABLE",
    "TRUST_VARIABLE",
    "PickledFormatNotTrustedError",
    "UnsafeRawFileError",
    "brief",
    "check_hdf5_file",
    "check_hdf5_link",
    "check_hdf5_member",
    "check_mat_v5",
    "check_npz",
    "checked_hdf5_datasets",
    "load_mat_variables",
    "load_pickled_dataframe",
    "load_pickled_npy_dict",
    "mat_file_variables",
    "pickled_files_trusted",
    "raw_array_limit_bytes",
    "read_hdf5_attribute",
    "read_hdf5_strings",
    "read_pandas_hdf_frame",
    "require_pickled_trust",
    "require_within_limit",
]

LIMIT_VARIABLE = "MOSAIC_RAW_ARRAY_LIMIT_BYTES"
"""The environment variable that sets the size limit, in bytes."""

TRUST_VARIABLE = "MOSAIC_TRUST_PICKLED_FILES"
"""The environment variable that, set to ``1``, trusts pickled files."""

_DEFAULT_LIMIT_BYTES = 2 * 1024**3
_MAX_NPZ_MEMBERS = 4096
# Each variable-length string is read on its own, so this bounds the reads.
_MAX_VARIABLE_STRINGS = 65536
# Each read of one element inflates its whole chunk unless h5py's chunk cache,
# 1 MiB by default, holds it. The file stores a variable-length string as its
# length and a global heap ID, 16 bytes.
_CHUNK_CACHE_BYTES = 1024**2
_VARIABLE_STRING_STORED_BYTES = 16
# PyTables stores an attribute in its node's header, which holds 64 KiB, so an
# attribute pandas writes, a pickle included, is smaller unless the file uses
# the latest format. A SLEAP ``dims`` attribute is far smaller.
_MAX_ATTRIBUTE_BYTES = 64 * 1024
# A decoded label is a Python object held through an 8-byte pointer: a short
# str takes about 50 bytes and an int 28. A str takes up to four bytes per
# character, and each stored byte decodes to one character at most.
_PYTHON_OBJECT_BYTES = 64
_STRING_BYTES_PER_STORED_BYTE = 4
# One matrix header of a MAT v5 file becomes a Python object (a dict, a str or
# an ndarray) and its buffers. Measured on the task machine with scipy 1.18.1
# and numpy 2.5.5 as the peak tracemalloc of `loadmat` on zlib-compressed files
# of 10,000 one-element struct fields and of a 10,000-element cell of scalars,
# divided by their 10,001 matrices and rounded up. With simplify_cells=True the
# struct measured 221 and the cell 212; with simplify_cells=False, which loads
# structured object arrays, the struct measured 600 and the cell 358. The same
# measure over a 10,000-element struct array gave, per element, 12 (False) and
# 226 (True) without fields. With one scalar field, nested matrix included, it
# gave 360 and 446, and 790 (True) in a process that had loaded files before,
# where cyclic garbage waits longer for a collection. A struct element's record
# is therefore charged one matrix of its own, beside the matrices it nests.
_MAT_MATRIX_BYTES = 600
_MAT_HEADER_BYTES = 128
_MAT_VERSION = 0x0100
_MAT_VERSION_5 = 1
_MAT_VERSION_73 = 2
# MATLAB nests a struct or a cell a few levels. A deeper file would also exhaust
# the recursion of the reader that loads it.
_MAX_MAT_DEPTH = 64
_MAX_MAT_DIMENSIONS = 32
_MAT_INFLATE_CHUNK_BYTES = 64 * 1024
_MI_INT8 = 1
_MI_INT32 = 5
_MI_UINT32 = 6
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MX_CELL = 1
_MX_STRUCT = 2
_MX_CHAR = 4
_MX_FIRST_NUMERIC = 6
_MX_LAST_NUMERIC = 15
_MX_COMPLEX_FLAG = 0x08
_COMPLEX_ELEMENT_BYTES = 16
_MX_UNWALKED_CLASSES = {
    3: "object",
    5: "sparse",
    16: "function handle",
    17: "opaque",
}
_ZIP_LOCAL_HEADER = b"PK\x03\x04"
_ZIP_SIGNATURES = (_ZIP_LOCAL_HEADER, b"PK\x05\x06")
_HEADER_READERS = {
    (1, 0): np.lib.format.read_array_header_1_0,
    (2, 0): np.lib.format.read_array_header_2_0,
}


class UnsafeRawFileError(ValueError):
    """A supplied raw file is refused because loading it would be unsafe.

    Attributes:
        path: The refused file.
        reason: Why the file is refused.
        member: The member refused, or ``None`` for the whole file.
    """

    def __init__(self, path: Path, reason: str, *, member: str | None = None) -> None:
        where = f"{path} (member {member})" if member is not None else str(path)
        super().__init__(f"{where}: {reason}")
        self.path = path
        self.reason = reason
        self.member = member


class PickledFormatNotTrustedError(UnsafeRawFileError):
    """A file in a format that loads by unpickling, without the trust flag."""


def raw_array_limit_bytes() -> int:
    """The most bytes the arrays of one supplied file may declare in total.

    Returns:
        ``MOSAIC_RAW_ARRAY_LIMIT_BYTES``, or 2 GiB when it is unset.
    """
    return int_env(LIMIT_VARIABLE, _DEFAULT_LIMIT_BYTES)


def pickled_files_trusted() -> bool:
    """Whether ``MOSAIC_TRUST_PICKLED_FILES=1`` trusts files that unpickle."""
    return flag_env(TRUST_VARIABLE)


def require_pickled_trust(path: Path, fmt: str, safe_form: str) -> None:
    """Refuse *path*, a file that loads by unpickling, unless pickles are trusted.

    Args:
        path: The file about to be loaded.
        fmt: The file's format, as the refusal names it.
        safe_form: A form of the same data that loads without unpickling, such
            as JSON or CSV.

    Raises:
        PickledFormatNotTrustedError: If `pickled_files_trusted` is false.
    """
    if pickled_files_trusted():
        return
    reason = (
        f"a {fmt} file loads by unpickling, which can run code. Convert it to "
        f"{safe_form}, or set {TRUST_VARIABLE}=1 if you trust where it came from."
    )
    raise PickledFormatNotTrustedError(path, reason)


def load_pickled_npy_dict(path: Path, fmt: str, safe_form: str) -> dict[str, object]:
    """Load the dict that a pickled ``.npy`` holds, when pickled files are trusted.

    A file that is not trusted is refused before it is read.

    Args:
        path: The ``.npy`` file.
        fmt: The file's format, as a refusal names it.
        safe_form: A form of the same data that loads without unpickling.

    Returns:
        The dict that the file pickles, with its values as the file wrote them.

    Raises:
        PickledFormatNotTrustedError: If `pickled_files_trusted` is false.
        ValueError: If the file pickles something other than a dict.
    """
    require_pickled_trust(path, fmt, safe_form)
    array = np.load(path, allow_pickle=True)
    loaded: object = array.item() if array.size == 1 else array
    if not is_object_mapping(loaded):
        raise ValueError(
            f"{path}: expected a pickled dict, got {type(loaded).__name__}"
        )
    return {str(key): value for key, value in loaded.items()}


def load_pickled_dataframe(path: Path, fmt: str, safe_form: str) -> object:
    """Load a pandas pickle, when pickled files are trusted.

    A file that is not trusted is refused before it is read.

    Args:
        path: The pickle file.
        fmt: The file's format, as a refusal names it.
        safe_form: A form of the same data that loads without unpickling.

    Returns:
        The object that the file pickles, which the caller checks is a frame.

    Raises:
        PickledFormatNotTrustedError: If `pickled_files_trusted` is false.
    """
    require_pickled_trust(path, fmt, safe_form)
    return pd.read_pickle(path)


def check_npz(path: Path) -> None:
    """Refuse an ``.npz`` that cannot be loaded safely, from its headers alone.

    No member's data is read. The file must start as a zip archive does, the
    test ``np.load`` makes. Each member must be a ``.npy`` of format 1.0 or 2.0
    whose dtype holds no Python objects, which ``np.load`` would unpickle, and
    whose shape, with no negative dimension, declares a size that fits in the
    member. The declared sizes together must fit in `raw_array_limit_bytes`.

    Args:
        path: The file to check.

    Raises:
        UnsafeRawFileError: If the file fails any of these checks.
    """
    with path.open("rb") as stream:
        leading = stream.read(len(_ZIP_LOCAL_HEADER))
    # `np.load` decides from the leading bytes, and `is_zipfile` from the end
    # record, so a file must pass both to be read as the archive checked here.
    if leading not in _ZIP_SIGNATURES or not zipfile.is_zipfile(path):
        raise UnsafeRawFileError(path, "not a zip archive, so not an .npz")
    total = 0
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > _MAX_NPZ_MEMBERS:
            reason = f"holds {len(members)} members, more than {_MAX_NPZ_MEMBERS}"
            raise UnsafeRawFileError(path, reason)
        for info in members:
            total += _declared_bytes(path, archive, info)
    require_within_limit(path, total, "its arrays declare")


def require_within_limit(
    path: Path, total: int, measure: str, *, member: str | None = None
) -> None:
    """Refuse *path* if *total* bytes exceed `raw_array_limit_bytes`.

    Args:
        path: The file, as the refusal names it.
        total: The bytes the file's arrays take.
        measure: How the refusal says they take them, such as ``"its arrays
            declare"``.
        member: The member that took the total past the limit, if one did.

    Raises:
        UnsafeRawFileError: If *total* exceeds the limit.
    """
    limit = raw_array_limit_bytes()
    if total > limit:
        reason = (
            f"{measure} {total} bytes, more than the {limit} that "
            f"{LIMIT_VARIABLE} allows"
        )
        raise UnsafeRawFileError(path, reason, member=member)


def _declared_bytes(path: Path, archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> int:
    """The bytes that member *info* declares, refusing an unsafe header."""
    member = info.filename
    if not member.endswith(".npy"):
        raise UnsafeRawFileError(path, "not an .npy array", member=member)
    with archive.open(info) as stream:
        try:
            version = np.lib.format.read_magic(stream)
        except ValueError as exc:
            raise UnsafeRawFileError(
                path, f"not an .npy array: {exc}", member=member
            ) from exc
        read_header = _HEADER_READERS.get(version)
        if read_header is None:
            reason = f"format version {version[0]}.{version[1]} is not 1.0 or 2.0"
            raise UnsafeRawFileError(path, reason, member=member)
        try:
            shape, _, dtype = read_header(stream)
        except ValueError as exc:
            reason = f"unreadable .npy header: {exc}"
            raise UnsafeRawFileError(path, reason, member=member) from exc
    if dtype.hasobject:
        reason = "holds Python objects, which load only by unpickling"
        raise UnsafeRawFileError(path, reason, member=member)
    if any(dimension < 0 for dimension in shape):
        reason = f"declares a negative dimension in shape {shape}"
        raise UnsafeRawFileError(path, reason, member=member)
    # A zero-width dtype costs memory per element once loaded, so each element
    # counts as at least one byte.
    declared = math.prod(shape) * max(dtype.itemsize, 1)
    if declared > info.file_size:
        reason = f"declares {declared} bytes but holds {info.file_size}"
        raise UnsafeRawFileError(path, reason, member=member)
    return declared


def check_mat_v5(path: Path) -> None:
    """Refuse a MAT v5 file that would load past the size limit, before loading it.

    Walks the file's elements by their tags and sub-element headers, following
    the layout of the MathWorks "MAT-File Format" document, and reads no array
    data. A compressed element is inflated in bounded chunks, so no more than
    `raw_array_limit_bytes` of its stream is held. Each matrix costs
    ``_MAT_MATRIX_BYTES``, the Python object and buffers that ``loadmat`` makes
    for its header, and each element of a struct costs one more for the record
    that holds its fields. A real numeric array costs its stored data bytes, and a
    complex one the complex128 array and the temporary that it loads through. A
    char array costs four bytes per character, counted from its dimensions or
    from its stored bytes, whichever is more, and one Python object, since a
    decoded ``str`` takes up to four bytes per character whatever the stored
    encoding. The costs together must fit in the limit.

    The walk covers numeric, char, struct and cell matrices. A sparse, object,
    function, opaque or unknown class is refused by name.

    Args:
        path: The file to check.

    Raises:
        UnsafeRawFileError: If the costs exceed the limit, a declared byte
            count runs past the end of the file or past the limit, a class is
            not walked, or the file is malformed. A malformed file's refusal
            names the byte offset of the element.
    """
    limit = raw_array_limit_bytes()
    size = path.stat().st_size
    budget = _MatBudget(path, limit)
    with path.open("rb") as stream:
        order = _mat_byte_order(path, stream.read(_MAT_HEADER_BYTES))
        walker = _MatWalker(path, budget, _file_reader(stream), order)
        offset = _MAT_HEADER_BYTES
        while offset < size:
            tag = walker.tag(offset, size, walker.container)
            require_within_limit(path, tag.count, "an element declares")
            if tag.dtype == _MI_COMPRESSED:
                inflated = _inflate_mat_element(path, stream, tag, limit)
                inner = _MatWalker(
                    path,
                    budget,
                    _buffer_reader(inflated),
                    order,
                    container="the compressed element",
                    scope=f", in the compressed element at byte {tag.offset}",
                )
                position = 0
                while position < len(inflated):
                    element = inner.tag(position, len(inflated), inner.container)
                    inner.top_level(element, "an miMATRIX element")
                    position = element.after
            else:
                walker.top_level(tag, "an miMATRIX or miCOMPRESSED element")
            offset = tag.after
    require_within_limit(path, budget.total, "its elements load to")


def _mat_byte_order(path: Path, header: bytes) -> str:
    """The byte order that a MAT v5 header declares, refusing any other header."""
    if len(header) < _MAT_HEADER_BYTES:
        reason = f"a MAT v5 header is {_MAT_HEADER_BYTES} bytes, found {len(header)}"
        raise UnsafeRawFileError(path, reason)
    marker = header[126:128]
    if marker not in (b"IM", b"MI"):
        reason = f"bytes 126 to 128 give the byte order, IM or MI, found {marker!r}"
        raise UnsafeRawFileError(path, reason)
    order = "<" if marker == b"IM" else ">"
    version = struct.unpack(order + "H", header[124:126])[0]
    if version != _MAT_VERSION:
        reason = (
            f"MAT version {version:#06x}, not the {_MAT_VERSION:#06x} of a v5 or "
            "v7 file"
        )
        raise UnsafeRawFileError(path, reason)
    return order


def _file_reader(stream: io.BufferedReader) -> Callable[[int, int], bytes]:
    def read(offset: int, size: int) -> bytes:
        stream.seek(offset)
        return stream.read(size)

    return read


def _buffer_reader(buffer: bytearray) -> Callable[[int, int], bytes]:
    def read(offset: int, size: int) -> bytes:
        return bytes(buffer[offset : offset + size])

    return read


def _inflate_mat_element(
    path: Path, stream: io.BufferedReader, tag: _MatTag, limit: int
) -> bytearray:
    """Inflate the miCOMPRESSED element at *tag*, holding at most *limit* bytes."""
    decoder = zlib.decompressobj()
    inflated = bytearray()
    remaining = tag.count
    stream.seek(tag.data)
    try:
        while remaining and not decoder.eof:
            chunk = stream.read(min(_MAT_INFLATE_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            while chunk:
                room = max(limit - len(inflated), 0) + 1
                piece = decoder.decompress(chunk, room)
                held = len(inflated) + len(piece)
                require_within_limit(
                    path, held, "its compressed elements inflate to at least"
                )
                inflated += piece
                chunk = decoder.unconsumed_tail
    except zlib.error as exc:
        reason = f"holds a corrupt compressed element: {exc} (byte {tag.offset})"
        raise UnsafeRawFileError(path, reason) from exc
    if not decoder.eof:
        reason = f"holds a truncated compressed element (byte {tag.offset})"
        raise UnsafeRawFileError(path, reason)
    return inflated


@dataclass(frozen=True)
class _MatTag:
    """The tag of one data element of a MAT v5 file."""

    offset: int
    dtype: int
    count: int
    data: int
    after: int


@dataclass
class _MatBudget:
    """The bytes that a MAT v5 file's matrices load to, as the walk counts them."""

    path: Path
    limit: int
    total: int = 0

    def charge(self, cost: int) -> None:
        """Add *cost*, refusing as soon as the total passes the limit."""
        self.total += cost
        if self.total > self.limit:
            require_within_limit(self.path, self.total, "its elements load to at least")


class _MatWalker:
    """Walks the data elements of one range of a MAT v5 file, reading headers only.

    Attributes:
        path: The file, as a refusal names it.
        budget: The total that every walker of the file charges.
        read: Reads ``size`` bytes at ``offset`` of the range the walker covers.
        order: ``"<"`` or ``">"``, the file's byte order.
        container: What the range is, as a refusal names it.
        scope: Where the range lies when it is not the file itself.
    """

    def __init__(
        self,
        path: Path,
        budget: _MatBudget,
        read: Callable[[int, int], bytes],
        order: str,
        *,
        container: str = "the file",
        scope: str = "",
    ) -> None:
        self.path = path
        self.budget = budget
        self.read = read
        self.order = order
        self.container = container
        self.scope = scope

    def refuse(self, reason: str, offset: int) -> NoReturn:
        raise UnsafeRawFileError(self.path, f"{reason} (byte {offset}{self.scope})")

    def read_exactly(self, offset: int, size: int) -> bytes:
        raw = self.read(offset, size)
        if len(raw) != size:
            self.refuse(f"truncated: {size} bytes expected, {len(raw)} read", offset)
        return raw

    def tag(self, offset: int, end: int, within: str) -> _MatTag:
        """The tag at *offset*, whose element must end by *end* inside *within*."""
        if end - offset < 8:
            self.refuse("truncated tag", offset)
        word, size = struct.unpack(self.order + "II", self.read_exactly(offset, 8))
        if word >> 16:
            # The small form: the type and the byte count share the first word,
            # and the data fills the second.
            dtype, count = word & 0xFFFF, word >> 16
            data, after = offset + 4, offset + 8
            if count > 4:
                self.refuse(f"a small element holds {count} bytes, over 4", offset)
        else:
            dtype, count, data = word, size, offset + 8
            padding = 0 if dtype == _MI_COMPRESSED else -count % 8
            after = data + count + padding
        if data + count > end:
            reason = f"an element of {count} bytes runs past the end of {within}"
            self.refuse(reason, offset)
        return _MatTag(offset, dtype, count, data, min(after, end))

    def element(self, offset: int, end: int, dtype: int | None, what: str) -> _MatTag:
        """The tag at *offset* of a sub-element, which must be *what*, of *dtype*."""
        tag = self.tag(offset, end, "its matrix")
        if dtype is not None and tag.dtype != dtype:
            self.refuse(f"expected the {what}, found data type {tag.dtype}", offset)
        return tag

    def top_level(self, tag: _MatTag, expected: str) -> None:
        """Walk the element at *tag*, which must be an miMATRIX."""
        if tag.dtype != _MI_MATRIX:
            reason = f"expected {expected}, found data type {tag.dtype}"
            self.refuse(reason, tag.offset)
        self.matrix(tag, 0)

    def matrix(self, tag: _MatTag, depth: int) -> None:
        """Charge the miMATRIX at *tag* and every matrix nested in it."""
        if depth > _MAX_MAT_DEPTH:
            self.refuse(f"nests matrices more than {_MAX_MAT_DEPTH} deep", tag.offset)
        self.budget.charge(_MAT_MATRIX_BYTES)
        if tag.count == 0:
            return
        end = tag.data + tag.count
        flags = self.element(tag.data, end, _MI_UINT32, "array flags")
        if flags.count != 8:
            self.refuse(
                f"the array flags hold {flags.count} bytes, not 8", flags.offset
            )
        word = struct.unpack(self.order + "I", self.read_exactly(flags.data, 4))[0]
        mx_class = word & 0xFF
        self.require_walked_class(mx_class, tag.offset)
        dims, dims_tag = self.dimensions(flags.after, end)
        name = self.element(dims_tag.after, end, _MI_INT8, "array name")
        position = name.after
        if mx_class == _MX_STRUCT:
            self.struct_fields(tag, math.prod(dims), position, end, depth)
            return
        if mx_class == _MX_CELL:
            self.nested(tag, math.prod(dims), position, end, depth, "cell")
            return
        if mx_class == _MX_CHAR:
            data = self.element(position, end, None, "character data")
            # The dimensions and the stored bytes each bound the characters
            # that decode, and either can be the larger in a crafted file.
            characters = max(
                _STRING_BYTES_PER_STORED_BYTE * math.prod(dims),
                _STRING_BYTES_PER_STORED_BYTE * data.count,
            )
            self.budget.charge(characters + _PYTHON_OBJECT_BYTES)
            position = data.after
        else:
            is_complex = bool((word >> 8) & _MX_COMPLEX_FLAG)
            stored = 0
            for _ in range(2 if is_complex else 1):
                data = self.element(position, end, None, "numeric data")
                stored += data.count
                position = data.after
            # A real array keeps the stored type. A complex one is built as
            # complex128 from its parts, plus a temporary of the same size,
            # whatever type the parts are stored in.
            loaded = 2 * _COMPLEX_ELEMENT_BYTES * math.prod(dims) if is_complex else 0
            self.budget.charge(max(stored, loaded))
        if position != end:
            extra = end - position
            self.refuse(f"{extra} bytes follow the last sub-element", position)

    def require_walked_class(self, mx_class: int, offset: int) -> None:
        name = _MX_UNWALKED_CLASSES.get(mx_class)
        walked = (
            mx_class in (_MX_CELL, _MX_STRUCT, _MX_CHAR)
            or _MX_FIRST_NUMERIC <= mx_class <= _MX_LAST_NUMERIC
        )
        if name is None and walked:
            return
        if name is None:
            kind = f"a matrix of class {mx_class}"
        else:
            kind = f"a {name} matrix (class {mx_class})"
        reason = f"holds {kind}, which the size check does not walk"
        self.refuse(reason, offset)

    def dimensions(self, offset: int, end: int) -> tuple[tuple[int, ...], _MatTag]:
        tag = self.element(offset, end, _MI_INT32, "dimensions")
        count, remainder = divmod(tag.count, 4)
        if remainder or not 0 < count <= _MAX_MAT_DIMENSIONS:
            reason = f"the dimensions hold {tag.count} bytes, not 1 to {_MAX_MAT_DIMENSIONS} int32"
            self.refuse(reason, tag.offset)
        dims = struct.unpack(
            f"{self.order}{count}i", self.read_exactly(tag.data, tag.count)
        )
        if min(dims) < 0:
            self.refuse(f"declares a negative dimension in {dims}", tag.offset)
        return dims, tag

    def struct_fields(
        self, tag: _MatTag, elements: int, offset: int, end: int, depth: int
    ) -> None:
        """Walk the fields of the struct at *tag*, which holds *elements* elements."""
        length_tag = self.element(offset, end, _MI_INT32, "field-name length")
        if length_tag.count != 4:
            reason = f"the field-name length holds {length_tag.count} bytes, not 4"
            self.refuse(reason, length_tag.offset)
        length = struct.unpack(self.order + "i", self.read_exactly(length_tag.data, 4))[
            0
        ]
        names = self.element(length_tag.after, end, _MI_INT8, "field names")
        if length > 0:
            fields, remainder = divmod(names.count, length)
        else:
            fields, remainder = 0, names.count
        if length < 0 or remainder:
            reason = f"{names.count} bytes of field names do not divide into names of {length} bytes"
            self.refuse(reason, names.offset)
        # Each element loads to a record or a dict, whatever its field count, and
        # a struct without fields nests nothing that would stand for it.
        self.budget.charge(elements * _MAT_MATRIX_BYTES)
        self.nested(tag, elements * fields, names.after, end, depth, "struct")

    def nested(
        self, tag: _MatTag, expected: int, offset: int, end: int, depth: int, kind: str
    ) -> None:
        """Walk the matrices that fill the *kind* at *tag* from *offset* to *end*."""
        seen = 0
        while offset < end:
            child = self.element(offset, end, _MI_MATRIX, "nested matrix")
            seen += 1
            if seen > expected:
                break
            self.matrix(child, depth + 1)
            offset = child.after
        if seen != expected:
            holds = f"holds {seen}" if seen < expected else "holds more"
            reason = f"a {kind} declares {expected} nested matrices but {holds}"
            self.refuse(reason, tag.offset)


def _require_mat_v5_or_v7(path: Path) -> None:
    """Refuse a file that is not a MATLAB v5 or v7 MAT-file, reading its header only.

    Raises:
        ValueError: If the file is a v7.3 (HDF5) file, which names the command
            that saves it again, or is not a MAT-file, as an empty file or one
            cut inside its header is not.
    """
    from scipy.io.matlab import MatReadError, matfile_version

    try:
        major, _ = matfile_version(path, appendmat=False)
    except (ValueError, IndexError, MatReadError) as error:
        size = path.stat().st_size
        reason = (
            f"it holds {size} bytes, and the header alone is {_MAT_HEADER_BYTES}"
            if size < _MAT_HEADER_BYTES
            else str(error)
        )
        msg = f"{path}: not a MATLAB v5/v7 MAT-file ({reason})"
        raise ValueError(msg) from error
    if major == _MAT_VERSION_73:
        msg = (
            f"{path}: a MATLAB v7.3 (HDF5) file, which this converter does not "
            "read. Save it again with save(..., '-v7')"
        )
        raise ValueError(msg)
    if major != _MAT_VERSION_5:
        msg = f"{path}: not a MATLAB v5/v7 MAT-file (version {major})"
        raise ValueError(msg)


def mat_file_variables(path: Path) -> list[tuple[str, tuple[int, ...], str]]:
    """The name, shape and class of each variable of a MAT-file, without its data.

    The file is bounded by `check_mat_v5` first, because `scipy.io.whosmat`
    inflates each compressed element and reads its dimensions whole.

    Args:
        path: A MATLAB v5 or v7 MAT-file.

    Returns:
        One ``(name, shape, class)`` per variable, in file order, the class
        named as MATLAB names it (``"double"``, ``"char"``, ``"struct"``).

    Raises:
        ValueError: If the file is a v7.3 (HDF5) file, which names the command
            that saves it again, or is not a MATLAB v5 or v7 MAT-file.
        UnsafeRawFileError: If the whole file loads to more than
            `raw_array_limit_bytes`, or the file is malformed or holds a class
            that `check_mat_v5` does not walk.
    """
    from scipy.io.matlab import whosmat

    _require_mat_v5_or_v7(path)
    check_mat_v5(path)
    return [
        (name, tuple(shape), kind)
        for name, shape, kind in whosmat(path, appendmat=False)
    ]


def load_mat_variables(
    path: Path, names: Sequence[str], *, simplify_cells: bool
) -> dict[str, object]:
    """Load the named variables of a MAT-file, after bounding what it loads to.

    Args:
        path: A MATLAB v5 or v7 MAT-file.
        names: The variables to load. A name the file lacks is absent from the
            result.
        simplify_cells: Whether a struct loads as a mapping and a cell as a
            list, as `scipy.io.loadmat` does for ``simplify_cells``, instead of
            keeping the shapes MATLAB stored.

    Returns:
        The loaded variables by name, and no other entry.

    Raises:
        ValueError: If the file is a v7.3 (HDF5) file, which names the command
            that saves it again, or is not a MATLAB v5 or v7 MAT-file.
        UnsafeRawFileError: If the whole file loads to more than
            `raw_array_limit_bytes`, whichever variables are named, or the file
            is malformed or holds a class that `check_mat_v5` does not walk.
    """
    from scipy.io.matlab import loadmat

    _require_mat_v5_or_v7(path)
    check_mat_v5(path)
    loaded = loadmat(
        path,
        appendmat=False,
        spmatrix=False,
        simplify_cells=simplify_cells,
        variable_names=list(names),
    )
    return {name: loaded[name] for name in names if name in loaded}


def check_hdf5_link(path: Path, group: h5py.Group, name: str) -> None:
    """Refuse member *name* of *group* unless it is a hard link.

    A soft or external link can point outside the file.

    Args:
        path: The file that *group* belongs to, as the refusal names it.
        group: The group that contains the member.
        name: The member's path relative to *group*.

    Raises:
        UnsafeRawFileError: If the member is a soft or an external link.
    """
    import h5py

    link = group.get(name, getlink=True)
    if not isinstance(link, h5py.HardLink):
        kind = "an external" if isinstance(link, h5py.ExternalLink) else "a soft"
        reason = f"is {kind} link, which can point outside the file"
        raise UnsafeRawFileError(path, reason, member=_member_name(group, name))


def check_hdf5_member(
    path: Path,
    group: h5py.Group,
    name: str,
    *,
    read_as: np.dtype[np.generic] | None = None,
    variable_strings: bool = False,
) -> int:
    """Refuse member *name* of *group* if reading it is unsafe, from its metadata.

    No data is read. The member must be a hard link, since a soft or external
    link can point outside the file. A dataset must keep its data in the file,
    neither in external storage nor mapped from other datasets, and must hold
    no variable-length, reference or object values, which h5py returns as
    Python objects.

    Args:
        path: The file that *group* belongs to, as the refusal names it.
        group: The group holding the member.
        name: The member's path relative to *group*.
        read_as: The dtype the caller converts the values to as it reads
            them, when that differs from the stored one.
        variable_strings: Whether a dataset of variable-length strings
            passes. Its declared bytes count only the references to its
            strings, so the caller reads it through `read_hdf5_strings`.

    Returns:
        The bytes the member declares, and 0 for a group. A dataset declares
        the larger of its shape and its chunk shape, since HDF5 inflates a
        whole chunk to read any element of it, times the larger of its item
        size and that of *read_as*.

    Raises:
        UnsafeRawFileError: If the member fails any of these checks, or has a
            datatype that h5py cannot read.
    """
    import h5py

    member = _member_name(group, name)
    check_hdf5_link(path, group, name)
    target = group[name]
    if not isinstance(target, h5py.Dataset):
        return 0
    check_hdf5_storage(path, target)
    try:
        dtype = target.dtype
    except TypeError as exc:
        reason = "has a datatype with no numpy equivalent"
        raise UnsafeRawFileError(path, reason, member=member) from exc
    if dtype.hasobject and not (variable_strings and _is_variable_string(dtype)):
        reason = "holds variable-length, reference or object values"
        raise UnsafeRawFileError(path, reason, member=member)
    return declared_bytes(target, read_as)


def check_hdf5_storage(path: Path, dataset: h5py.Dataset) -> None:
    """Refuse *dataset* unless it keeps its own data in the file.

    Args:
        path: The file that *dataset* belongs to, as the refusal names it.
        dataset: The dataset to check.

    Raises:
        UnsafeRawFileError: If the dataset is virtual, which maps data from
            other datasets, or keeps its data in external files.
    """
    member = _member_name(dataset)
    if dataset.is_virtual:
        reason = "is a virtual dataset, which maps data from other datasets"
        raise UnsafeRawFileError(path, reason, member=member)
    if dataset.external:
        reason = "keeps its data in external files"
        raise UnsafeRawFileError(path, reason, member=member)


def declared_bytes(dataset: h5py.Dataset, read_as: np.dtype[np.generic] | None) -> int:
    """The bytes *dataset* declares, from its metadata alone.

    HDF5 inflates a whole chunk to read any element of it, so the count uses
    the larger of the shape and the chunk shape.

    Args:
        dataset: A dataset whose datatype has a numpy equivalent.
        read_as: The dtype the caller converts the values to as it reads
            them, when that differs from the stored one.

    Returns:
        The larger of the shape and the chunk shape, in items, times the
        larger of the stored item size and that of *read_as*, and 0 for a
        dataset without a shape.
    """
    if dataset.shape is None:
        return 0
    read_itemsize = 0 if read_as is None else read_as.itemsize
    items = max(math.prod(dataset.shape), math.prod(dataset.chunks or ()))
    return items * max(dataset.dtype.itemsize, read_itemsize, 1)


def resolve_hdf5_soft_link(
    path: Path, group: h5py.Group, name: str
) -> tuple[h5py.Group, str]:
    """Find the parent group and name of the member that soft link *name* names.

    The target path is walked from the file's root through hard links alone,
    so the target lies in the file. The link itself is never followed, and no
    data is read.

    Args:
        path: The file that *group* belongs to, as the refusal names it.
        group: The group holding the link.
        name: The link's path relative to *group*. A relative target is
            resolved from the group that holds the link.

    Returns:
        The group that holds the target and the target's name in it.

    Raises:
        UnsafeRawFileError: If the target's path crosses an external link or
            another soft link, passes through a dataset, names no member, or
            is the root group.
        ValueError: If *name* is not a soft link.
    """
    import h5py

    link = group.get(name, getlink=True)
    if not isinstance(link, h5py.SoftLink):
        message = f"{_member_name(group, name)} is not a soft link"
        raise ValueError(message)
    member = _member_name(group, name)
    holder = posixpath.dirname(posixpath.join(group.name or "/", name))
    target = (
        link.path if link.path.startswith("/") else posixpath.join(holder, link.path)
    )
    parts = [part for part in target.split("/") if part not in ("", ".")]
    if not parts:
        reason = f"is a soft link to the root group {link.path!r}"
        raise UnsafeRawFileError(path, reason, member=member)
    parent: h5py.Group = group.file
    for index, part in enumerate(parts):
        step = parent.get(part, getlink=True)
        if step is None:
            reason = f"is a soft link to {link.path!r}, which has no member {part!r}"
            raise UnsafeRawFileError(path, reason, member=member)
        if not isinstance(step, h5py.HardLink):
            kind = "an external" if isinstance(step, h5py.ExternalLink) else "a soft"
            reason = f"is a soft link to {link.path!r}, which crosses {kind} link"
            raise UnsafeRawFileError(path, reason, member=member)
        if index < len(parts) - 1:
            node = parent[part]
            if not isinstance(node, h5py.Group):
                reason = f"is a soft link to {link.path!r}, where {part!r} is no group"
                raise UnsafeRawFileError(path, reason, member=member)
            parent = node
    return parent, parts[-1]


def checked_hdf5_datasets(
    path: Path,
    group: h5py.Group,
    names: Sequence[str],
    *,
    read_as: np.dtype[np.generic],
) -> dict[str, h5py.Dataset]:
    """Look up the datasets *names* of *group*, each refused if unsafe, unread.

    A name the group lacks is left out. Each name it holds passes
    `check_hdf5_member`, counted at *read_as*, and is a dataset. The datasets
    together fit in `raw_array_limit_bytes`. The link is looked up, not the
    name, since a name in a group follows an external link into its file.

    Args:
        path: The file that *group* belongs to, as the refusal names it.
        group: The group holding the datasets.
        names: The datasets' paths relative to *group*.
        read_as: The dtype the caller converts the values to as it reads them.

    Returns:
        The datasets present, by name, in the order of *names*.

    Raises:
        UnsafeRawFileError: If a member is refused by `check_hdf5_member`, is
            not a dataset, or the datasets together pass the limit.
    """
    import h5py

    datasets: dict[str, h5py.Dataset] = {}
    total = 0
    for name in names:
        if group.get(name, getlink=True) is None:
            continue
        total += check_hdf5_member(path, group, name, read_as=read_as)
        node = group[name]
        if not isinstance(node, h5py.Dataset):
            raise UnsafeRawFileError(
                path, "is not a dataset", member=_member_name(group, name)
            )
        datasets[name] = node
    require_within_limit(path, total, f"its arrays, read as {read_as}, take")
    return datasets


def _member_name(
    node: h5py.Group | h5py.Dataset | h5py.Datatype, child: str | None = None
) -> str:
    """The path of *node*, or of its member *child*, without the leading slash."""
    base = node.name or "/"
    return (base if child is None else posixpath.join(base, child)).lstrip("/")


def _is_partial_bitfield(datatype: h5py.h5t.TypeID) -> bool:
    """Whether *datatype* is a bitfield that leaves bits of its bytes unused.

    h5py cannot convert one, and a read through its high-level API raises.
    """
    from h5py import h5t

    full_widths = (
        h5t.STD_B8LE,
        h5t.STD_B8BE,
        h5t.STD_B16LE,
        h5t.STD_B16BE,
        h5t.STD_B32LE,
        h5t.STD_B32BE,
        h5t.STD_B64LE,
        h5t.STD_B64BE,
    )
    return isinstance(datatype, h5t.TypeBitfieldID) and not any(
        datatype.equal(full) for full in full_widths
    )


def _is_one_bit_boolean(datatype: h5py.h5t.TypeID) -> bool:
    """Whether *datatype* is the one in which PyTables 3.12 stores a boolean.

    The comparison covers the class, size, precision and offset.
    """
    from h5py import h5t

    return datatype.equal(h5t.decode(_ONE_BIT_BOOLEAN))


def _table_field_datatypes(table: h5py.Dataset) -> dict[str, h5py.h5t.TypeID]:
    """The element datatype of each field of *table*, by the field's name."""
    from h5py import h5t

    row = table.id.get_type()
    if not isinstance(row, h5t.TypeCompoundID):
        return {}
    datatypes: dict[str, h5py.h5t.TypeID] = {}
    for member in range(row.get_nmembers()):
        datatype = row.get_member_type(member)
        while isinstance(datatype, h5t.TypeArrayID):
            datatype = datatype.get_super()
        datatypes[row.get_member_name(member).decode()] = datatype
    return datatypes


def _is_variable_string(dtype: np.dtype[np.generic]) -> bool:
    """Whether *dtype* is h5py's dtype for variable-length strings."""
    import h5py

    info = h5py.check_string_dtype(dtype)
    return info is not None and info.length is None


def _check_hdf5_attribute(
    path: Path,
    node: h5py.Group | h5py.Dataset | h5py.Datatype,
    name: str,
    *,
    variable_string: bool = False,
) -> None:
    """Refuse attribute *name* of *node* from its datatype and shape, unread.

    h5py builds a Python object for each element of a variable-length or
    reference attribute, and the elements of one can all name a single large
    object in the file, so such an attribute is refused before it is read, as
    is one that declares more than ``_MAX_ATTRIBUTE_BYTES``.

    Args:
        path: The file that *node* belongs to, as the refusal names it.
        node: The object holding the attribute.
        name: The attribute's name.
        variable_string: Whether a single variable-length string passes. It
            names one object in the file, so it costs at most what the file
            holds.

    Raises:
        UnsafeRawFileError: If the attribute holds variable-length,
            reference or object values, has a datatype with no numpy
            equivalent, or declares more than ``_MAX_ATTRIBUTE_BYTES``.
    """
    member = _member_name(node)
    attribute = node.attrs.get_id(name)
    try:
        dtype = attribute.dtype
    except TypeError as exc:
        reason = f"attribute {name} has a datatype with no numpy equivalent"
        raise UnsafeRawFileError(path, reason, member=member) from exc
    elements = math.prod(attribute.shape or ())
    one_string = variable_string and elements == 1 and _is_variable_string(dtype)
    if dtype.hasobject and not one_string:
        reason = f"attribute {name} holds variable-length or reference values"
        raise UnsafeRawFileError(path, reason, member=member)
    declared = elements * max(dtype.itemsize, 1)
    if declared > _MAX_ATTRIBUTE_BYTES:
        reason = (
            f"attribute {name} declares {declared} bytes, more than the "
            f"{_MAX_ATTRIBUTE_BYTES} an attribute may"
        )
        raise UnsafeRawFileError(path, reason, member=member)


def read_hdf5_attribute(
    path: Path,
    node: h5py.Group | h5py.Dataset | h5py.Datatype,
    name: str,
    *,
    variable_string: bool = False,
) -> object:
    """Read attribute *name* of *node* once `_check_hdf5_attribute` passes it.

    A variable-length string is refused once read if it is longer than
    ``_MAX_ATTRIBUTE_BYTES``, the size a fixed-size attribute may declare.

    Args:
        path: The file that *node* belongs to, as the refusal names it.
        node: The object holding the attribute.
        name: The attribute's name.
        variable_string: Whether a single variable-length string passes.

    Returns:
        The attribute's value as h5py reads it, or ``None`` if *node* has no
        attribute *name*.

    Raises:
        UnsafeRawFileError: If `_check_hdf5_attribute` refuses the attribute,
            or its string is longer than ``_MAX_ATTRIBUTE_BYTES``.
    """
    if name not in node.attrs:
        return None
    _check_hdf5_attribute(path, node, name, variable_string=variable_string)
    value = node.attrs[name]
    if isinstance(value, str | bytes) and len(value) > _MAX_ATTRIBUTE_BYTES:
        member = _member_name(node)
        reason = (
            f"attribute {name} holds a string of {len(value)} characters, "
            f"more than {_MAX_ATTRIBUTE_BYTES}"
        )
        raise UnsafeRawFileError(path, reason, member=member)
    return value


def read_hdf5_strings(path: Path, group: h5py.Group, name: str) -> list[bytes]:
    """Read dataset *name* of *group*, of fixed- or variable-length strings.

    The dataset passes `check_hdf5_member`. The bytes it declares and its
    strings, counted as the bytes objects they are read into and the text
    they decode to, must fit in `raw_array_limit_bytes`. An empty dataset holds
    no strings, whatever dtype that check passes. A fixed-length string
    declares its size, so those are counted before any is read. The elements
    of a variable-length dataset can all name one large string in the file, so
    its strings are read one at a time, at most ``_MAX_VARIABLE_STRINGS`` of
    them, and the reading stops at the first that takes the total past the
    limit. A single string costs at most what the file holds. Its chunks must
    fit in h5py's chunk cache, or each read would inflate a whole chunk again.

    Args:
        path: The file that *group* belongs to, as the refusal names it.
        group: The group holding the dataset.
        name: The dataset's path relative to *group*.

    Returns:
        The strings, flattened in C order.

    Raises:
        UnsafeRawFileError: If the dataset fails `check_hdf5_member`, holds
            values other than strings, has chunks larger than the chunk
            cache, or its strings pass the limit.
    """
    import h5py

    declared = check_hdf5_member(path, group, name, variable_strings=True)
    member = _member_name(group, name)
    dataset = group[name]
    if not isinstance(dataset, h5py.Dataset):
        raise UnsafeRawFileError(path, "is a group, not strings", member=member)
    shape = dataset.shape
    if shape is None or math.prod(shape) == 0:
        return []
    count = math.prod(shape)
    dtype = dataset.dtype
    variable = _is_variable_string(dtype)
    if not variable and dtype.kind != "S":
        reason = f"holds {dtype} values, not strings"
        raise UnsafeRawFileError(path, reason, member=member)
    measure = "its strings, read and decoded, take"
    per_byte = 1 + _STRING_BYTES_PER_STORED_BYTE
    if not variable:
        objects = count * (_PYTHON_OBJECT_BYTES + per_byte * dtype.itemsize)
        total = declared + objects
        require_within_limit(path, total, measure, member=member)
        return _stored_strings(path, member, dataset[()])
    if count > _MAX_VARIABLE_STRINGS:
        reason = f"holds {count} strings, more than {_MAX_VARIABLE_STRINGS}"
        raise UnsafeRawFileError(path, reason, member=member)
    chunks = dataset.chunks
    chunk = 0 if chunks is None else math.prod(chunks) * _VARIABLE_STRING_STORED_BYTES
    if chunk > _CHUNK_CACHE_BYTES:
        reason = (
            f"stores its strings in chunks of {chunk} bytes, more than the "
            f"{_CHUNK_CACHE_BYTES} the chunk cache holds"
        )
        raise UnsafeRawFileError(path, reason, member=member)
    total = declared + count * _PYTHON_OBJECT_BYTES
    require_within_limit(path, total, measure, member=member)
    strings: list[bytes] = []
    for position in np.ndindex(shape):
        one = tuple(slice(index, index + 1) for index in position)
        for string in _stored_strings(path, member, dataset[one]):
            total += per_byte * len(string)
            require_within_limit(path, total, measure, member=member)
            strings.append(string)
    return strings


def _stored_strings(path: Path, member: str, values: object) -> list[bytes]:
    """The strings that h5py read from *member*, flattened in C order."""
    strings: list[bytes] = []
    for _, raw in np.ndenumerate(np.asarray(values)):
        if not isinstance(raw, bytes):
            reason = f"holds a {type(raw).__name__}, not a string"
            raise UnsafeRawFileError(path, reason, member=member)
        strings.append(bytes(raw))
    return strings


def check_hdf5_file(path: Path, handle: h5py.File) -> int:
    """Refuse an open HDF5 file whose members cannot be read safely.

    Each link in the file passes `check_hdf5_member`, and the bytes its
    datasets declare together fit in `raw_array_limit_bytes`. No data is read.

    Args:
        path: The file, as the refusal names it.
        handle: The file, open for reading.

    Returns:
        The bytes the file's datasets declare.

    Raises:
        UnsafeRawFileError: If a member fails `check_hdf5_member`, or the
            declared sizes add up past the limit.
    """
    names: list[str] = []
    handle.visit_links(names.append)
    total = sum(check_hdf5_member(path, handle, name) for name in names)
    require_within_limit(path, total, "its datasets declare")
    return total


def read_pandas_hdf_frame(path: Path) -> pd.DataFrame:
    """Read a DataFrame that pandas wrote to HDF5, without unpickling.

    The file passes `check_hdf5_file` and holds exactly one top-level group, a
    DataFrame in pandas' ``fixed`` or ``table`` format, whatever its key. The
    frame's values are numbers or booleans, and its index and column levels
    numbers or strings. The pickled attributes of the ``table`` format decode
    to builtin containers and scalars only, nested a few levels deep at most.
    The Python objects that index labels decode to count toward the limit with
    the declared sizes.

    A file in another layout loads through `pd.read_hdf`, which unpickles,
    only when `pickled_files_trusted` says so. A file refused as unsafe never
    does.

    Args:
        path: The ``.h5`` file to read.

    Returns:
        The frame, equal to what `pd.read_hdf` returns for the file, except that
        the booleans of a ``fixed`` frame are ``uint8`` 0 and 1.

    Raises:
        UnsafeRawFileError: If the file fails `check_hdf5_file` or is not HDF5.
        PickledFormatNotTrustedError: If the layout is another one, without the
            trust flag.
        ValueError: If the trusted fallback reads an object other than a
            DataFrame.
    """
    # Deferred for the reason the SLEAP reader in ``sleap.py`` gives.
    import h5py

    try:
        handle = h5py.File(path, "r")
    except OSError as exc:
        raise UnsafeRawFileError(path, f"not a readable HDF5 file: {exc}") from exc
    with handle:
        declared = check_hdf5_file(path, handle)
        try:
            return _PandasGroupReader.open(path, handle, declared).frame()
        except _UnrecognizedLayoutError as exc:
            refusal = exc
    if not pickled_files_trusted():
        reason = (
            f"{refusal.reason}. Only pandas reads that layout, and it unpickles, "
            f"which can run code. Convert the file to CSV, or set "
            f"{TRUST_VARIABLE}=1 if you trust where it came from."
        )
        raise PickledFormatNotTrustedError(path, reason) from refusal
    frame = pd.read_hdf(path)
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{path}: holds a {type(frame).__name__}, not a DataFrame")
    return frame


class _UnrecognizedLayoutError(UnsafeRawFileError):
    """A file laid out in a way the reader does not know, but not unsafe."""


class _ForbiddenPickleError(Exception):
    """A pickle that asks for an object other than a builtin one."""


class _BuiltinUnpickler(pickle.Unpickler):
    """An unpickler that builds builtin containers and scalars only.

    A pickle calls code only through a callable it gets from `find_class`,
    which also resolves the extension registry, or from `persistent_load`. Both
    raise, so the pickle can call nothing. A pickle that needs a callable, such
    as a numpy scalar's, is a layout the reader refuses.
    """

    def find_class(self, module_name: str, global_name: str, /) -> NoReturn:
        raise _ForbiddenPickleError(f"{module_name}.{global_name}")

    def persistent_load(self, pid: object, /) -> NoReturn:
        raise _ForbiddenPickleError("a persistent object")


_UNREADABLE_PICKLE = (
    pickle.UnpicklingError,
    EOFError,
    ValueError,
    OverflowError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
)
# pandas nests its pickled attributes four levels deep at most:
# ``non_index_axes`` is a list of tuples of a list of tuples.
_MAX_PICKLE_DEPTH = 8
_BRIEF = reprlib.Repr(
    maxlevel=2,
    maxtuple=4,
    maxlist=4,
    maxdict=4,
    maxset=4,
    maxfrozenset=4,
    maxstring=60,
    maxlong=40,
    maxother=60,
)
# The one-byte bitfield of precision 1 and offset 0, in HDF5's encoding of a
# datatype. h5py reads neither the precision nor the offset of a datatype.
_ONE_BIT_BOOLEAN = bytes.fromhex("0300140000000100000000000100")
_NUMERIC_KINDS = {"integer": "iu", "float": "f", "bool": "b"}
_VALUE_KINDS = "biuf"


def _as_list(value: object) -> list[object] | None:
    """*value* if it is a list, which is what a pickled list decodes to."""
    return value if is_object_list(value) else None


def _as_mapping(value: object) -> Mapping[object, object] | None:
    """*value* if it is a mapping, which is what a pickled dict decodes to."""
    return value if is_object_mapping(value) else None


def brief(value: object) -> str:
    """A short repr of *value*, which a refusal can show whatever its size.

    Args:
        value: The value to show.

    Returns:
        Its repr, with long strings, numbers and containers cut short.
    """
    return _BRIEF.repr(value)


def _children(value: object) -> list[object]:
    """The items of a container that a pickle decodes to, keys included."""
    if is_object_list(value) or is_object_tuple(value) or is_object_set(value):
        return list(value)
    if is_object_mapping(value):
        return [*value.keys(), *value.values()]
    return []


def _nests_within(value: object, depth: int) -> bool:
    """Whether *value* nests containers *depth* levels deep at most.

    A container that holds itself nests without end, so it never does. Each
    level visits each container once, however many times the pickle refers to
    it.
    """
    level = [value]
    for _ in range(depth):
        nested = {id(child): child for item in level for child in _children(item)}
        level = [child for child in nested.values() if _children(child)]
        if not level:
            return True
    return False


def _column_labels(non_index_axes: object) -> list[object] | None:
    """The column labels of a table's ``non_index_axes``, ``[(1, labels)]``."""
    axes = _as_list(non_index_axes)
    if axes is None or len(axes) != 1:
        return None
    axis = axes[0]
    if not is_object_tuple(axis) or len(axis) != 2 or axis[0] != 1:
        return None
    return _as_list(axis[1])


@dataclass
class _PandasGroupReader:
    """Reads the one pandas group of a file the way pandas' own reader does.

    Attributes:
        path: The file, as a refusal names it.
        group: The file's one top-level group.
        encoding: The codec the group's strings are stored in.
        errors: The codec's error handler.
        charged: The bytes the file's datasets declare, plus those of the
            Python objects decoded from them so far.
        charged_keys: The datasets whose Python objects are in *charged*.
    """

    path: Path
    group: h5py.Group
    encoding: str
    errors: str
    charged: int
    charged_keys: set[str] = field(default_factory=set)

    @classmethod
    def open(cls, path: Path, handle: h5py.File, declared: int) -> _PandasGroupReader:
        import h5py

        keys = list(handle.keys())
        group = handle[keys[0]] if len(keys) == 1 else None
        if not isinstance(group, h5py.Group):
            reason = f"holds {len(keys)} top-level members, not one top-level group"
            raise _UnrecognizedLayoutError(path, reason)
        reader = cls(path, group, "UTF-8", "strict", declared)
        reader.encoding = reader.text(group, "encoding", "UTF-8")
        reader.errors = reader.text(group, "errors", "strict")
        try:
            _ = codecs.lookup(reader.encoding)
            _ = codecs.lookup_error(reader.errors)
        except LookupError:
            reader.fail(f"stores strings as {reader.encoding} ({reader.errors})")
        return reader

    def frame(self) -> pd.DataFrame:
        pandas_type = self.attribute(self.group, "pandas_type")
        if pandas_type == "frame":
            return self.fixed_frame()
        if pandas_type == "frame_table":
            return self.table_frame()
        return self.fail(f"holds a pandas object of type {brief(pandas_type)}")

    def fixed_frame(self) -> pd.DataFrame:
        """A frame in the fixed format, as `BlockManagerFixed.read` reads it."""
        if self.integer(self.group, "ndim") != 2:
            self.fail("holds a fixed-format object that is not two-dimensional")
        columns = self.fixed_index("axis0")
        index = self.fixed_index("axis1")
        blocks: list[pd.DataFrame] = []
        for number in range(self.integer(self.group, "nblocks")):
            items = self.fixed_index(f"block{number}_items")
            values = self.array(f"block{number}_values", _VALUE_KINDS).T
            positions = columns.get_indexer(items)
            if values.shape != (len(index), len(items)) or (positions < 0).any():
                self.fail(f"block {number} does not match the frame's axes")
            block = pd.DataFrame(
                np.asfortranarray(values),
                columns=columns[positions],
                index=index,
                copy=False,
            )
            blocks.append(block)
        if not blocks:
            return pd.DataFrame(columns=columns, index=index)
        return pd.concat(blocks, axis=1).reindex(columns=columns)

    def fixed_index(self, key: str) -> pd.Index:
        """An axis of the fixed format, as `GenericFixed.read_index` reads it."""
        variety = self.attribute(self.group, f"{key}_variety")
        if variety == "regular":
            return self.index_node(key)
        if variety != "multi":
            return self.fail(f"axis {key} is of the variety {brief(variety)}")
        levels: list[pd.Index] = []
        codes: list[list[int]] = []
        for level in range(self.integer(self.group, f"{key}_nlevels")):
            levels.append(self.index_node(f"{key}_level{level}"))
            self.charge_objects(f"{key}_level{level}")
            level_codes = self.array(f"{key}_label{level}", "iu")
            self.charge_objects(f"{key}_label{level}")
            codes.append([int(code) for code in level_codes])
        try:
            return pd.MultiIndex(
                levels=[level.tolist() for level in levels],
                codes=codes,
                names=[level.name for level in levels],
                verify_integrity=True,
            )
        except (TypeError, ValueError) as exc:
            return self.fail(f"axis {key} is not a valid MultiIndex: {brief(str(exc))}")

    def index_node(self, key: str) -> pd.Index:
        """One index node, as `GenericFixed.read_index_node` reads it."""
        node = self.dataset(key)
        for special in ("index_class", "tz", "shape", "value_type"):
            if special in node.attrs:
                self.fail(f"index {key} carries {special}")
        if self.attribute(node, "freq") is not None:
            self.fail(f"index {key} carries a frequency")
        name = self.attribute(node, "name")
        if name is not None and not isinstance(name, str | int | float):
            self.fail(f"index {key} has a name of type {type(name).__name__}")
        kind = self.attribute(node, "kind")
        if isinstance(kind, str) and kind in _NUMERIC_KINDS:
            values = self.array(key, _NUMERIC_KINDS[kind])
        elif kind == "string":
            values = self.strings(key, self.nan_rep(node))
        else:
            return self.fail(f"index {key} is of the kind {brief(kind)}")
        return pd.Index(values, name=name)

    def table_frame(self) -> pd.DataFrame:
        """A frame in the table format, as `AppendableFrameTable.read` reads it."""
        group = self.group
        if self.attribute(group, "table_type") != "appendable_frame":
            self.fail("holds a table that is not an appendable frame")
        if self.attribute(group, "index_cols") != [(0, "index")]:
            self.fail("indexes its table by other than one index column")
        if self.attribute(group, "data_columns") not in (None, []):
            self.fail("holds data columns")
        if not isinstance(self.attribute(group, "levels"), int | None):
            self.fail("has a MultiIndex for its rows")
        values_cols = _as_list(self.attribute(group, "values_cols"))
        info = _as_mapping(self.attribute(group, "info"))
        if values_cols is None or info is None:
            return self.fail("does not describe its table's columns")
        labels = _column_labels(self.attribute(group, "non_index_axes"))
        if labels is None:
            return self.fail("does not describe its table's column axis")
        table = self.dataset("table")
        if table.dtype.names != ("index", *values_cols):
            self.fail("has a table whose fields are not its index and value blocks")
        self.check_table_booleans(table)
        rows = table[()]
        index = pd.Index(
            self.table_index(table, rows, info), name=self.index_name(info)
        )
        column_info = _as_mapping(info.get(1, {}))
        if column_info is None:
            return self.fail("describes its column axis with a non-mapping")
        blocks = [
            self.table_block(table, rows, block, column_info, index)
            for block in values_cols
        ]
        frame = blocks[0] if len(blocks) == 1 else pd.concat(blocks, axis=1)
        order = pd.Index(labels)
        if not order.equals(frame.columns):
            frame = frame.loc[:, order.unique()]
        return frame

    def check_table_booleans(self, table: h5py.Dataset) -> None:
        """Refuse a table with a column of one-bit booleans, naming its columns.

        Raises:
            UnsafeRawFileError: If a field is any other partial bitfield.
            _UnrecognizedLayoutError: If a field stores one-bit booleans.
        """
        for name, datatype in _table_field_datatypes(table).items():
            if self.is_one_bit(datatype, table, f"field {name}"):
                labels = self.attribute(table, f"{name}_kind")
                self.fail(f"table field {name} stores booleans, in {brief(labels)}")

    def table_index(
        self, table: h5py.Dataset, rows: np.ndarray, info: Mapping[object, object]
    ) -> np.ndarray:
        kind = self.attribute(table, "index_kind")
        if not isinstance(kind, str) or kind not in _NUMERIC_KINDS:
            return self.fail(f"has a table index of the kind {brief(kind)}")
        if self.attribute(table, "index_meta") is not None:
            self.fail("has a table index with metadata")
        values = rows["index"]
        if values.dtype.kind not in _NUMERIC_KINDS[kind]:
            self.fail(f"has a table index of {values.dtype}, not {kind}")
        return np.asarray(values)

    def index_name(self, info: Mapping[object, object]) -> str | int | float | None:
        index_info = _as_mapping(info.get("index", {}))
        if index_info is None:
            return self.fail("describes its table index with a non-mapping")
        if any(index_info.get(key) is not None for key in ("freq", "tz", "ordered")):
            self.fail("has a table index with a frequency, zone or order")
        name = index_info.get("index_name")
        if name is not None and not isinstance(name, str | int | float):
            return self.fail(f"names its table index with a {type(name).__name__}")
        return name

    def table_block(
        self,
        table: h5py.Dataset,
        rows: np.ndarray,
        block: object,
        column_info: Mapping[object, object],
        index: pd.Index,
    ) -> pd.DataFrame:
        """One value block of the table, as `DataCol.convert` reads it."""
        if not isinstance(block, str):
            return self.fail("names a value block with a non-string")
        values = rows[block]
        dtype_name = self.attribute(table, f"{block}_dtype")
        if values.ndim != 2 or values.dtype.kind not in _VALUE_KINDS:
            self.fail(f"block {block} holds {values.dtype} values, not numbers")
        if dtype_name != values.dtype.name:
            self.fail(
                f"block {block} declares {brief(dtype_name)} but holds {values.dtype}"
            )
        if self.attribute(table, f"{block}_meta") is not None:
            self.fail(f"block {block} carries metadata")
        labels = _as_list(self.attribute(table, f"{block}_kind"))
        if labels is None or len(labels) != values.shape[1]:
            return self.fail(f"block {block} does not label each of its columns")
        multi = column_info.get("type") == "MultiIndex"
        if multi and not all(is_object_tuple(label) for label in labels):
            self.fail(f"block {block} labels a MultiIndex with non-tuples")
        try:
            # A list of tuples builds the MultiIndex that `from_tuples` does.
            columns = pd.Index(labels)
            names = column_info.get("names")
            if names is not None:
                columns = columns.set_names(names)
        except (TypeError, ValueError) as exc:
            return self.fail(
                f"block {block} has unusable column labels: {brief(str(exc))}"
            )
        return pd.DataFrame(values, columns=columns, index=index, copy=False)

    def dataset(self, key: str) -> h5py.Dataset:
        import h5py

        node = self.group.get(key)
        if not isinstance(node, h5py.Dataset):
            return self.fail(f"has no dataset {key}")
        plist = node.id.get_create_plist()
        for index in range(plist.get_nfilters()):
            code, _, _, name = plist.get_filter(index)
            if not h5py.h5z.filter_avail(code):
                filter_name = brief(name.decode(errors="replace"))
                self.fail(f"dataset {key} needs the {filter_name} filter")
        return node

    def charge_objects(self, key: str) -> None:
        """Count the Python objects that dataset *key* decodes to toward the limit.

        A dataset counts once, however many readers of the axis reach it.

        Raises:
            UnsafeRawFileError: If the count passes the limit.
        """
        if key in self.charged_keys:
            return
        self.charged_keys.add(key)
        node = self.dataset(key)
        elements = math.prod(node.shape or ())
        per_element = _PYTHON_OBJECT_BYTES
        if node.dtype.kind == "S":
            per_element += _STRING_BYTES_PER_STORED_BYTE * node.dtype.itemsize
        self.charged += elements * per_element
        measure = "its datasets, with the Python objects their labels decode to, take"
        require_within_limit(self.path, self.charged, measure)

    def array(self, key: str, kinds: str) -> np.ndarray:
        """A dataset's values, as `GenericFixed.read_array` reads them.

        Booleans are returned as ``uint8`` 0 and 1, whichever PyTables wrote them.
        """
        from h5py import h5s

        node = self.dataset(key)
        for special in ("value_type", "shape"):
            if special in node.attrs:
                self.fail(f"array {key} carries {special}")
        if node.dtype.kind not in kinds:
            self.fail(f"array {key} holds {node.dtype} values")
        if self.is_one_bit(node.id.get_type(), node, "the dataset"):
            if node.shape is None:
                return self.fail(f"array {key} is empty")
            # HDF5 leaves the buffer unchanged where the file has no stored values.
            values = np.zeros(node.shape, dtype=np.uint8)
            node.id.read(h5s.ALL, h5s.ALL, values, mtype=node.id.get_type())
            values &= 1
        else:
            values = np.asarray(node[()])
        return values.T if self.attribute(node, "transposed") else values

    def strings(self, key: str, nan_rep: str | None) -> np.ndarray:
        """A dataset of encoded strings, as `_unconvert_string_array` decodes them."""
        node = self.dataset(key)
        if node.dtype.kind != "S":
            self.fail(f"strings {key} are stored as {node.dtype}")
        self.charge_objects(key)
        stored = node[()]
        decoded = np.empty(stored.shape, dtype=object)
        try:
            for position, raw in np.ndenumerate(stored):
                if not isinstance(raw, bytes):
                    return self.fail(f"strings {key} hold a {type(raw).__name__}")
                decoded[position] = raw.decode(self.encoding, self.errors)
        except UnicodeError as exc:
            return self.fail(f"strings {key} do not decode: {brief(str(exc))}")
        if nan_rep is not None:
            decoded[decoded == nan_rep] = np.nan
        return decoded

    def nan_rep(self, node: h5py.Dataset) -> str | None:
        """The string a string index stores for a missing value, if any."""
        if "nan_rep" not in node.attrs:
            return "nan"
        nan_rep = self.attribute(node, "nan_rep")
        if nan_rep is not None and not isinstance(nan_rep, str):
            return self.fail("stores a missing string as a non-string")
        return nan_rep or None

    def integer(self, node: h5py.Group | h5py.Dataset, name: str) -> int:
        value = self.attribute(node, name)
        if not isinstance(value, int) or isinstance(value, bool):
            return self.fail(f"attribute {name} is not an integer")
        return value

    def text(self, node: h5py.Group, name: str, default: str) -> str:
        value = self.attribute(node, name)
        if value is None:
            return default
        if not isinstance(value, str):
            return self.fail(f"attribute {name} is not a string")
        return value

    def attribute(self, node: h5py.Group | h5py.Dataset, name: str) -> object:
        """Attribute *name* of *node* as PyTables reads it, or ``None``.

        PyTables stores a value it cannot store natively as a pickle, and
        unpickles any byte string that ends with a period, keeping the bytes
        when that fails. This does the same with `_BuiltinUnpickler`.
        """
        import h5py

        if name not in node.attrs:
            return None
        self.check_attribute(node, name)
        stored = node.attrs.get_id(name)
        if self.is_one_bit(stored.get_type(), node, f"attribute {name}"):
            if stored.shape is None:
                return self.fail(f"attribute {name} is empty")
            bit = np.zeros(stored.shape, dtype=np.uint8)
            stored.read(bit, mtype=stored.get_type())
            return int(bit[()] & 1)
        value = node.attrs[name]
        if isinstance(value, h5py.Empty):
            return ""
        scalar = np.asarray(value)
        if scalar.ndim == 0 and scalar.dtype.kind in _VALUE_KINDS:
            if scalar.dtype.kind == "b":
                return bool(scalar)
            if scalar.dtype.kind == "f":
                return float(scalar)
            return int(scalar)
        if not isinstance(value, bytes):
            return value
        value = bytes(value)
        if value.endswith(b".") and value not in (b"0", b"0."):
            member = _member_name(node)
            try:
                decoded = self.unpickle(value)
            except (_ForbiddenPickleError, RecursionError) as exc:
                reason = f"attribute {name} cannot be unpickled: {brief(str(exc))}"
                raise _UnrecognizedLayoutError(
                    self.path, reason, member=member
                ) from exc
            except _UNREADABLE_PICKLE:
                pass
            else:
                if not _nests_within(decoded, _MAX_PICKLE_DEPTH):
                    reason = (
                        f"attribute {name} nests more than {_MAX_PICKLE_DEPTH} "
                        f"levels deep"
                    )
                    raise _UnrecognizedLayoutError(self.path, reason, member=member)
                return decoded
        try:
            return value.decode()
        except UnicodeDecodeError:
            return value

    def is_one_bit(
        self, datatype: h5py.h5t.TypeID, node: h5py.Group | h5py.Dataset, what: str
    ) -> bool:
        """Whether *datatype*, that of *what* in *node*, is a one-bit boolean.

        Raises:
            UnsafeRawFileError: If it is any other partial bitfield. The trusted
                fallback is not offered, because PyTables before 3.12 writes past
                its buffer when it reads one wider than a byte.
        """
        if _is_one_bit_boolean(datatype):
            return True
        if _is_partial_bitfield(datatype):
            reason = f"{what} is a bitfield that leaves bits of its bytes unused"
            raise UnsafeRawFileError(self.path, reason, member=_member_name(node))
        return False

    def check_attribute(self, node: h5py.Group | h5py.Dataset, name: str) -> None:
        """Refuse attribute *name* of *node* unread, as `_check_hdf5_attribute` does.

        pandas writes each attribute that the reader reads as a scalar.

        Raises:
            UnsafeRawFileError: If `_check_hdf5_attribute` refuses it.
            _UnrecognizedLayoutError: If the attribute is not a scalar.
        """
        _check_hdf5_attribute(self.path, node, name)
        attribute = node.attrs.get_id(name)
        if attribute.shape not in (None, ()):
            self.fail(f"attribute {name} is an array of shape {attribute.shape}")

    @staticmethod
    def unpickle(value: bytes) -> object:
        try:
            return _BuiltinUnpickler(io.BytesIO(value)).load()
        except UnicodeDecodeError:
            # A pickle that Python 2 wrote, which PyTables decodes as Latin-1.
            return _BuiltinUnpickler(io.BytesIO(value), encoding="latin1").load()

    def fail(self, reason: str) -> NoReturn:
        raise _UnrecognizedLayoutError(
            self.path, f"pandas layout not recognized: {reason}"
        )
