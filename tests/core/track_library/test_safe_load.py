"""Raw files a user supplies load without unpickling and within a size limit.

Each hostile file here is built from its header alone, written by hand into a zip
member, so a test of an oversized declaration never allocates the array it
declares. A MAT-file is written by scipy where scipy writes the element a test
needs, and byte by byte where it does not.
"""

from __future__ import annotations

from collections.abc import Callable
import io
from pathlib import Path
import struct
from typing import NamedTuple
import tracemalloc
import zipfile

import h5py
import numpy as np
import pytest
import scipy.io
import scipy.sparse

from mosaic.core.track_library import safe_load
from mosaic.core.track_library.safe_load import (
    LIMIT_VARIABLE,
    PickledFormatNotTrustedError,
    UnsafeRawFileError,
    check_mat_v5,
    check_hdf5_storage,
    check_npz,
    checked_hdf5_datasets,
    declared_bytes,
    load_mat_variables,
    mat_file_variables,
    pickled_files_trusted,
    raw_array_limit_bytes,
    require_pickled_trust,
    resolve_hdf5_soft_link,
)
from mosaic.core.schema import TrackSchemaError
from tests.helpers import (
    MAT_COMPLEX_FLAG,
    MAT_HEADER_BYTES,
    MI_COMPRESSED,
    MI_DOUBLE,
    MI_INT8,
    MI_INT32,
    MI_MATRIX,
    MI_UINT8,
    MI_UTF8,
    MX_CELL,
    MX_CHAR,
    MX_DOUBLE,
    MX_STRUCT,
    mat_compressed_element,
    mat_element,
    mat_header,
    mat_matrix,
    mat_scalar,
    mat_small_element,
    mat_zero_field_struct,
    unpickling_member,
    write_mat_elements,
    write_mat_with_oversized_dimensions,
    write_v73_mat,
)

_GIB = 1024**3


def _header_member(
    shape: tuple[int, ...],
    *,
    dtype: str | list[tuple[str, str]] = "<f8",
    version: tuple[int, int] = (1, 0),
    payload: bytes = b"",
) -> bytes:
    """The bytes of a `.npy` member: a header declaring *shape*, then *payload*."""
    buffer = io.BytesIO()
    header = {"descr": dtype, "fortran_order": False, "shape": shape}
    if version == (1, 0):
        np.lib.format.write_array_header_1_0(buffer, header)
    else:
        np.lib.format.write_array_header_2_0(buffer, header)
    raw = bytearray(buffer.getvalue())
    raw[6:8] = bytes(version)
    return bytes(raw) + payload


def _write_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def test_a_plain_npz_passes(tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, x=np.arange(10.0), y=np.zeros((3, 4), dtype=np.int32))

    check_npz(path)


def test_an_object_member_is_refused_without_being_unpickled(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    path = tmp_path / "hostile.npz"
    payload = unpickling_member(marker)
    np.savez(path, allow_pickle=True, x=np.arange(3.0), payload=payload)

    with pytest.raises(UnsafeRawFileError, match="object") as caught:
        check_npz(path)

    assert caught.value.path == path
    assert caught.value.member == "payload.npy"
    assert not marker.exists(), "the refusal unpickled the member"
    with np.load(path, allow_pickle=True) as data:
        _ = data["payload"]
    assert marker.exists(), "the fixture must unpickle when it is allowed to"


def test_an_oversized_declaration_is_refused_without_allocating_it(
    tmp_path: Path,
) -> None:
    path = _write_zip(tmp_path / "big.npz", {"x.npy": _header_member((3 * _GIB,))})

    with pytest.raises(UnsafeRawFileError, match="declares"):
        check_npz(path)


def test_a_shape_whose_int64_product_wraps_is_refused(tmp_path: Path) -> None:
    shape = (2**32, 2**32)
    assert np.prod(np.array(shape, dtype=np.int64)) == 0, "the product must wrap"
    member = _header_member(shape, dtype="|i1")
    path = _write_zip(tmp_path / "wrap.npz", {"x.npy": member})

    with pytest.raises(UnsafeRawFileError, match="declares"):
        check_npz(path)


def test_a_header_declaring_more_bytes_than_its_member_holds_is_refused(
    tmp_path: Path,
) -> None:
    member = _header_member((100,), payload=b"\0" * 8 * 10)
    path = _write_zip(tmp_path / "short.npz", {"x.npy": member})

    with pytest.raises(UnsafeRawFileError, match="declares") as caught:
        check_npz(path)

    assert caught.value.member == "x.npy"


def test_arrays_past_the_limit_together_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "two.npz"
    np.savez(path, x=np.zeros(8), y=np.zeros(8))
    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", "100")

    with pytest.raises(UnsafeRawFileError, match="MOSAIC_RAW_ARRAY_LIMIT_BYTES"):
        check_npz(path)

    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", "128")
    check_npz(path)


def test_a_member_that_is_not_npy_is_refused(tmp_path: Path) -> None:
    path = _write_zip(
        tmp_path / "extra.npz",
        {"x.npy": _header_member((1,), payload=b"\0" * 8), "notes.pkl": b"\x80\x04."},
    )

    with pytest.raises(UnsafeRawFileError, match=r"\.npy") as caught:
        check_npz(path)

    assert caught.value.member == "notes.pkl"


def test_too_many_members_are_refused(tmp_path: Path) -> None:
    empty = _header_member((0,))
    path = _write_zip(
        tmp_path / "many.npz", {f"m{index}.npy": empty for index in range(4097)}
    )

    with pytest.raises(UnsafeRawFileError, match="4096"):
        check_npz(path)


def test_a_file_that_is_not_a_zip_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    with path.open("wb") as stream:
        np.save(stream, np.arange(3.0))

    with pytest.raises(UnsafeRawFileError, match="zip"):
        check_npz(path)


def test_an_npy_with_a_zip_appended_is_refused(tmp_path: Path) -> None:
    """`np.load` decides by the first bytes, so the leading `.npy` would load."""
    archive = _write_zip(
        tmp_path / "inner.npz", {"x.npy": _header_member((1,), payload=b"\0" * 8)}
    )
    leading = _header_member((4,), payload=b"\0" * 32)
    path = tmp_path / "polyglot.npz"
    path.write_bytes(leading + archive.read_bytes())
    assert zipfile.is_zipfile(path), "the fixture must look like a zip from its end"

    with pytest.raises(UnsafeRawFileError, match="zip"):
        check_npz(path)


def test_an_empty_archive_passes(tmp_path: Path) -> None:
    path = tmp_path / "empty.npz"
    np.savez(path)

    check_npz(path)


def test_a_negative_dimension_cannot_offset_an_oversized_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", "1000")
    path = _write_zip(
        tmp_path / "negative.npz",
        {
            "big.npy": _header_member((400,), payload=b"\0" * 8 * 400),
            "offset.npy": _header_member((-1, 10**6)),
        },
    )

    with pytest.raises(UnsafeRawFileError, match="negative") as caught:
        check_npz(path)

    assert caught.value.member == "offset.npy"


@pytest.mark.parametrize("dtype", ["|S0", "|V0"])
def test_a_zero_width_dtype_with_a_huge_shape_is_refused(
    tmp_path: Path, dtype: str
) -> None:
    path = _write_zip(
        tmp_path / "zero.npz", {"x.npy": _header_member((10**7,), dtype=dtype)}
    )

    with pytest.raises(UnsafeRawFileError, match="declares"):
        check_npz(path)


def test_an_empty_structured_dtype_with_a_huge_shape_is_refused(
    tmp_path: Path,
) -> None:
    assert np.dtype([]).itemsize == 0
    member = _header_member((10**7,), dtype=[])
    path = _write_zip(tmp_path / "empty_fields.npz", {"x.npy": member})

    with pytest.raises(UnsafeRawFileError, match="declares"):
        check_npz(path)


def test_format_version_3_is_refused(tmp_path: Path) -> None:
    member = _header_member((1,), version=(3, 0), payload=b"\0" * 8)
    path = _write_zip(tmp_path / "v3.npz", {"x.npy": member})

    with pytest.raises(UnsafeRawFileError, match="version"):
        check_npz(path)


def test_format_version_2_passes(tmp_path: Path) -> None:
    member = _header_member((1,), version=(2, 0), payload=b"\0" * 8)
    path = _write_zip(tmp_path / "v2.npz", {"x.npy": member})

    check_npz(path)


def test_the_errors_reach_the_per_file_failure_handler() -> None:
    """A `TrackSchemaError` is re-raised past it, so these must not be one."""
    assert not issubclass(UnsafeRawFileError, TrackSchemaError)
    assert issubclass(PickledFormatNotTrustedError, UnsafeRawFileError)


def test_the_limit_defaults_to_two_gib_and_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", raising=False)
    assert raw_array_limit_bytes() == 2 * _GIB

    monkeypatch.setenv("MOSAIC_RAW_ARRAY_LIMIT_BYTES", "4096")
    assert raw_array_limit_bytes() == 4096


def test_pickled_files_are_untrusted_unless_the_flag_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MOSAIC_TRUST_PICKLED_FILES", raising=False)
    assert not pickled_files_trusted()

    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    assert pickled_files_trusted()


def test_the_trust_refusal_names_the_file_the_variable_and_the_safe_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MOSAIC_TRUST_PICKLED_FILES", raising=False)
    path = tmp_path / "calms21.npy"

    with pytest.raises(PickledFormatNotTrustedError) as caught:
        require_pickled_trust(path, "pickled .npy", "JSON")

    message = str(caught.value)
    assert str(path) in message
    assert "MOSAIC_TRUST_PICKLED_FILES=1" in message
    assert "JSON" in message
    assert caught.value.path == path

    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    require_pickled_trust(path, "pickled .npy", "JSON")


def _save(path: Path, content: dict[str, object], *, compress: bool) -> Path:
    scipy.io.savemat(path, content, do_compression=compress)
    return path


class _UnitCosts(NamedTuple):
    """What the check charges per matrix and per string, read back from it."""

    matrix: int
    string: int

    def total(
        self,
        *,
        numeric: int = 0,
        characters: int = 0,
        strings: int = 0,
        matrices: int,
    ) -> int:
        """The total charged for a file's arrays."""
        return numeric + 4 * characters + strings * self.string + matrices * self.matrix


def _smallest_passing_limit(path: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    """The least limit at which the check passes *path*, by bisection."""
    low, high = 0, 1 << 40
    while low < high:
        middle = (low + high) // 2
        monkeypatch.setenv(LIMIT_VARIABLE, str(middle))
        try:
            check_mat_v5(path)
        except UnsafeRawFileError:
            low = middle + 1
        else:
            high = middle
    return low


@pytest.fixture
def costs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _UnitCosts:
    """The per-matrix and per-string charges, from the limits of three tiny files."""
    one = write_mat_elements(
        tmp_path / "one.mat", mat_matrix(MX_CELL, (1, 1), b"c", mat_scalar(1.0))
    )
    two = write_mat_elements(
        tmp_path / "two.mat",
        mat_matrix(MX_CELL, (1, 2), b"c", mat_scalar(1.0), mat_scalar(2.0)),
    )
    char = mat_matrix(MX_CHAR, (1, 1), b"", mat_element(MI_UTF8, b"a"))
    text = write_mat_elements(
        tmp_path / "text.mat", mat_matrix(MX_CELL, (1, 1), b"c", char)
    )
    matrix = (
        _smallest_passing_limit(two, monkeypatch)
        - _smallest_passing_limit(one, monkeypatch)
        - 8
    )
    string = _smallest_passing_limit(text, monkeypatch) - 2 * matrix - 4
    assert matrix >= string > 0, "a matrix costs at least the object it becomes"
    return _UnitCosts(matrix, string)


def _passes_at_and_is_refused_one_byte_below(
    path: Path, total: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LIMIT_VARIABLE, str(total))
    check_mat_v5(path)
    monkeypatch.setenv(LIMIT_VARIABLE, str(total - 1))
    with pytest.raises(UnsafeRawFileError, match="its elements load to"):
        check_mat_v5(path)


def test_a_small_compressed_mat_file_passes(tmp_path: Path) -> None:
    path = _save(
        tmp_path / "small.mat",
        {"m1": np.arange(12.0).reshape(3, 4), "name": "hello"},
        compress=True,
    )

    check_mat_v5(path)


def test_a_compressed_file_that_inflates_past_the_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path / "zeros.mat", {"z": np.zeros(1_000_000)}, compress=True)
    assert path.stat().st_size < 100_000
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    with pytest.raises(UnsafeRawFileError, match="inflates? to"):
        check_mat_v5(path)


def test_inflation_holds_no_more_than_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 1024**2
    path = _save(tmp_path / "huge.mat", {"z": np.zeros(8 * 1024**2)}, compress=True)
    monkeypatch.setenv(LIMIT_VARIABLE, str(limit))

    tracemalloc.start()
    try:
        with pytest.raises(UnsafeRawFileError, match="inflates? to"):
            check_mat_v5(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 4 * limit, f"held {peak} bytes while inflating a 64 MiB element"


def test_an_element_declaring_more_bytes_than_the_file_holds_is_refused(
    tmp_path: Path,
) -> None:
    path = _save(tmp_path / "a.mat", {"a": np.arange(3.0)}, compress=False)
    raw = bytearray(path.read_bytes())
    declared = struct.unpack_from("<I", raw, MAT_HEADER_BYTES + 4)[0]
    struct.pack_into("<I", raw, MAT_HEADER_BYTES + 4, declared + 1000)
    path.write_bytes(raw)

    with pytest.raises(UnsafeRawFileError, match="past the end of the file"):
        check_mat_v5(path)


def test_an_element_declaring_more_bytes_than_the_limit_is_refused_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compressed element is never opened: its declared size alone refuses."""
    noise = np.random.default_rng(0).random(300)
    path = _save(tmp_path / "a.mat", {"a": noise}, compress=True)
    assert path.stat().st_size > 1000
    monkeypatch.setenv(LIMIT_VARIABLE, "1000")

    def fail(*args: object) -> object:
        raise AssertionError("the element was inflated")

    monkeypatch.setattr(safe_load.zlib, "decompressobj", fail)

    with pytest.raises(UnsafeRawFileError, match="declares"):
        check_mat_v5(path)


def test_a_file_cut_short_is_refused(tmp_path: Path) -> None:
    path = _save(tmp_path / "a.mat", {"a": np.arange(300.0)}, compress=True)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])

    with pytest.raises(UnsafeRawFileError, match="past the end of the file"):
        check_mat_v5(path)


def test_a_file_truncated_inside_a_compressed_element_is_refused(
    tmp_path: Path,
) -> None:
    whole = _save(tmp_path / "whole.mat", {"a": np.arange(300.0)}, compress=True)
    stream = whole.read_bytes()[MAT_HEADER_BYTES + 8 :]
    kept = stream[: len(stream) // 2]
    path = write_mat_elements(
        tmp_path / "cut.mat", struct.pack("<II", MI_COMPRESSED, len(kept)) + kept
    )

    with pytest.raises(UnsafeRawFileError, match="truncated"):
        check_mat_v5(path)


def test_a_corrupt_compressed_stream_is_refused(tmp_path: Path) -> None:
    garbage = bytes(range(1, 200))
    path = write_mat_elements(
        tmp_path / "bad.mat", struct.pack("<II", MI_COMPRESSED, len(garbage)) + garbage
    )

    with pytest.raises(UnsafeRawFileError, match="corrupt"):
        check_mat_v5(path)


@pytest.mark.parametrize("compress", [False, True])
def test_a_cell_of_scalars_meets_its_threshold_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts, compress: bool
) -> None:
    count = 10_000
    cell = np.empty((1, count), dtype=object)
    for index in range(count):
        cell[0, index] = float(index)
    path = _save(tmp_path / "cell.mat", {"c": cell}, compress=compress)
    total = costs.total(numeric=8 * count, matrices=count + 1)

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)

    assert path.stat().st_size < total - 1, "the stored bytes alone would pass"


def test_a_struct_meets_its_threshold_exactly_compressed_or_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    """A one-byte name, nested struct and cell fields, and an odd names block."""
    content: dict[str, object] = {
        "s": {
            "a": {"b": 1.5, "cc": np.array([1, 2, 3], dtype=np.int16)},
            "d": np.array([2.0, np.arange(4.0)], dtype=object),
            "t": "hello",
        }
    }
    plain = _save(tmp_path / "plain.mat", content, compress=False)
    packed = _save(tmp_path / "packed.mat", content, compress=True)
    # Matrices: s, a, b, cc, d, its two elements, t. Records: s and a.
    total = costs.total(numeric=8 + 6 + 8 + 32, characters=5, strings=1, matrices=10)

    _passes_at_and_is_refused_one_byte_below(plain, total, monkeypatch)
    _passes_at_and_is_refused_one_byte_below(packed, total, monkeypatch)


def test_a_struct_array_costs_a_record_per_element_beside_its_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    records = np.zeros((1, 3), dtype=[("a", "f8"), ("b", "f8")])
    path = _save(tmp_path / "array.mat", {"s": records}, compress=False)
    # Matrices: the struct and six fields. Records: three elements.
    total = costs.total(numeric=6 * 8, matrices=1 + 6 + 3)

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)


@pytest.mark.parametrize("compress", [False, True])
def test_a_struct_without_fields_costs_a_matrix_per_element(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts, compress: bool
) -> None:
    """Each element loads to an object though it holds no nested matrix."""
    count = 10_000
    struct_matrix = mat_zero_field_struct(count, b"s")
    packed = (mat_compressed_element(struct_matrix),) if compress else (struct_matrix,)
    path = write_mat_elements(tmp_path / "bare.mat", *packed)
    total = costs.total(matrices=count + 1)

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)

    assert path.stat().st_size < 1_000, "the stored bytes alone would pass"


def test_a_struct_without_fields_declaring_millions_of_elements_is_refused_unloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_mat_elements(
        tmp_path / "huge.mat", mat_zero_field_struct(10_000_000, b"s")
    )
    monkeypatch.setenv(LIMIT_VARIABLE, "4096")

    peak = _peak_of_refusal(
        lambda: load_mat_variables(path, ["s"], simplify_cells=True)
    )

    assert peak < 1_000_000


def test_strings_cost_their_decoded_size_not_their_stored_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    strings = 50
    length = 1000
    cell = np.empty((1, strings), dtype=object)
    for index in range(strings):
        cell[0, index] = "x" * length
    path = _save(tmp_path / "text.mat", {"c": cell}, compress=False)
    total = costs.total(
        characters=strings * length, strings=strings, matrices=strings + 1
    )
    assert path.stat().st_size < total - 1

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)


def test_a_complex_matrix_costs_the_complex_array_it_loads_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    """Parts stored as bytes load to 16 bytes per element, and a copy is made."""
    count = 20_000
    part = mat_element(MI_UINT8, bytes(count))
    matrix = mat_matrix(
        MX_DOUBLE, (1, count), b"a", part, part, flag_bits=MAT_COMPLEX_FLAG
    )
    path = write_mat_elements(tmp_path / "complex.mat", matrix)
    assert scipy.io.loadmat(path, spmatrix=False)["a"].dtype == np.complex128
    total = costs.total(numeric=2 * 16 * count, matrices=1)
    assert 2 * count < total - 1, "the stored bytes alone would pass"

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)


def test_a_complex_matrix_written_by_scipy_costs_its_loaded_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    count = 5_000
    values = np.arange(count) * (1 + 2j)
    path = _save(tmp_path / "complex.mat", {"z": values}, compress=False)
    total = costs.total(numeric=2 * 16 * count, matrices=1)

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)


def test_a_char_matrix_costs_its_stored_data_when_its_dimensions_are_smaller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    stored = 20_000
    text = mat_element(MI_UTF8, b"x" * stored)
    path = write_mat_elements(
        tmp_path / "char.mat", mat_matrix(MX_CHAR, (1, 0), b"t", text)
    )
    total = costs.total(characters=stored, strings=1, matrices=1)

    _passes_at_and_is_refused_one_byte_below(path, total, monkeypatch)


def test_a_dimension_patched_negative_is_refused(tmp_path: Path) -> None:
    path = _save(tmp_path / "a.mat", {"a": np.zeros((2, 3))}, compress=False)
    raw = bytearray(path.read_bytes())
    dims_data = MAT_HEADER_BYTES + 8 + 16 + 8
    assert struct.unpack_from("<2i", raw, dims_data) == (2, 3)
    struct.pack_into("<i", raw, dims_data + 4, -1)
    path.write_bytes(raw)

    with pytest.raises(UnsafeRawFileError, match="negative"):
        check_mat_v5(path)


def test_a_zero_byte_matrix_in_a_cell_passes_and_costs_one_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    empty = mat_element(MI_MATRIX, b"")
    cell = mat_matrix(MX_CELL, (1, 2), b"c", mat_scalar(2.5), empty)
    path = write_mat_elements(tmp_path / "empty.mat", cell)
    loaded = scipy.io.loadmat(path, spmatrix=False)
    assert loaded["c"][0, 1].size == 0, "scipy reads the element as empty"

    _passes_at_and_is_refused_one_byte_below(
        path, costs.total(numeric=8, matrices=3), monkeypatch
    )


@pytest.mark.parametrize("order", ["<", ">"])
def test_either_byte_order_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts, order: str
) -> None:
    cell = mat_matrix(
        MX_CELL,
        (1, 2),
        b"c",
        mat_scalar(1.0, order=order),
        mat_scalar(2.0, order=order),
        order=order,
    )
    path = write_mat_elements(tmp_path / "order.mat", cell, order=order)
    assert scipy.io.loadmat(path, spmatrix=False)["c"].shape == (1, 2)

    _passes_at_and_is_refused_one_byte_below(
        path, costs.total(numeric=16, matrices=3), monkeypatch
    )


def test_a_field_name_length_in_normal_form_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    length = mat_element(MI_INT32, struct.pack("<i", 32))
    names = mat_element(MI_INT8, b"f".ljust(32, b"\0"))
    struct_matrix = mat_matrix(MX_STRUCT, (1, 1), b"s", length, names, mat_scalar(4.0))
    path = write_mat_elements(tmp_path / "normal.mat", struct_matrix)
    assert scipy.io.loadmat(path, spmatrix=False)["s"]["f"][0, 0][0, 0] == 4.0

    # The struct, its one record and its one field.
    _passes_at_and_is_refused_one_byte_below(
        path, costs.total(numeric=8, matrices=3), monkeypatch
    )


def test_a_field_name_length_in_small_form_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, costs: _UnitCosts
) -> None:
    length = mat_small_element(MI_INT32, struct.pack("<i", 32))
    names = mat_element(MI_INT8, b"f".ljust(32, b"\0"))
    struct_matrix = mat_matrix(MX_STRUCT, (1, 1), b"s", length, names, mat_scalar(4.0))
    path = write_mat_elements(tmp_path / "small.mat", struct_matrix)
    assert scipy.io.loadmat(path, spmatrix=False)["s"]["f"][0, 0][0, 0] == 4.0

    # The struct, its one record and its one field.
    _passes_at_and_is_refused_one_byte_below(
        path, costs.total(numeric=8, matrices=3), monkeypatch
    )


def test_a_sparse_matrix_is_refused_naming_its_class(tmp_path: Path) -> None:
    path = _save(
        tmp_path / "sparse.mat",
        {"m": scipy.sparse.csc_array(np.eye(3))},
        compress=False,
    )

    with pytest.raises(UnsafeRawFileError, match="sparse"):
        check_mat_v5(path)


@pytest.mark.parametrize(
    ("class_byte", "name"),
    [(3, "object"), (16, "function"), (17, "opaque"), (18, "matrix of")],
)
def test_other_classes_are_refused_naming_the_class(
    tmp_path: Path, class_byte: int, name: str
) -> None:
    path = _save(tmp_path / "a.mat", {"a": np.arange(3.0)}, compress=False)
    raw = bytearray(path.read_bytes())
    flags_data = MAT_HEADER_BYTES + 8 + 8
    assert raw[flags_data] == MX_DOUBLE
    raw[flags_data] = class_byte
    path.write_bytes(raw)

    with pytest.raises(
        UnsafeRawFileError, match=rf"{name}.*class {class_byte}\)?, which"
    ) as caught:
        check_mat_v5(path)

    assert "unknown" not in str(caught.value)


def test_a_matrix_whose_parts_are_out_of_order_is_refused_with_its_offset(
    tmp_path: Path,
) -> None:
    path = _save(tmp_path / "a.mat", {"a": np.arange(3.0)}, compress=False)
    raw = bytearray(path.read_bytes())
    flags_tag = MAT_HEADER_BYTES + 8
    struct.pack_into("<I", raw, flags_tag, MI_INT32)
    path.write_bytes(raw)

    with pytest.raises(UnsafeRawFileError, match=rf"array flags.*byte {flags_tag}\b"):
        check_mat_v5(path)


def test_a_sub_element_running_past_its_parent_is_refused(tmp_path: Path) -> None:
    overlong = struct.pack("<II", MI_MATRIX, 1000)
    cell = mat_matrix(MX_CELL, (1, 1), b"c", overlong)
    path = write_mat_elements(tmp_path / "long.mat", cell)

    with pytest.raises(UnsafeRawFileError, match="past the end"):
        check_mat_v5(path)


def test_a_truncated_tag_is_refused_with_its_offset(tmp_path: Path) -> None:
    path = write_mat_elements(tmp_path / "tag.mat", b"\x0e\x00\x00\x00")

    with pytest.raises(
        UnsafeRawFileError, match=rf"truncated tag.*byte {MAT_HEADER_BYTES}\b"
    ):
        check_mat_v5(path)


def test_a_cell_with_fewer_elements_than_its_dimensions_is_refused(
    tmp_path: Path,
) -> None:
    cell = mat_matrix(MX_CELL, (1, 3), b"c", mat_scalar(1.0))
    path = write_mat_elements(tmp_path / "few.mat", cell)

    with pytest.raises(UnsafeRawFileError, match="declares 3"):
        check_mat_v5(path)


def test_a_cell_with_more_elements_than_its_dimensions_is_refused(
    tmp_path: Path,
) -> None:
    cell = mat_matrix(MX_CELL, (1, 1), b"c", mat_scalar(1.0), mat_scalar(2.0))
    path = write_mat_elements(tmp_path / "many.mat", cell)

    with pytest.raises(UnsafeRawFileError, match="declares 1"):
        check_mat_v5(path)


def test_matrices_nested_too_deeply_are_refused(tmp_path: Path) -> None:
    nested = mat_scalar(1.0)
    for _ in range(200):
        nested = mat_matrix(MX_CELL, (1, 1), b"", nested)
    path = write_mat_elements(tmp_path / "deep.mat", nested)

    with pytest.raises(UnsafeRawFileError, match="nest"):
        check_mat_v5(path)


def test_a_file_that_is_not_a_mat_file_is_refused(tmp_path: Path) -> None:
    short = tmp_path / "short.mat"
    short.write_bytes(b"MATLAB")
    with pytest.raises(UnsafeRawFileError, match="header"):
        check_mat_v5(short)

    unmarked = tmp_path / "unmarked.mat"
    unmarked.write_bytes(mat_header()[:126] + b"XX")
    with pytest.raises(UnsafeRawFileError, match="byte order"):
        check_mat_v5(unmarked)

    hdf5_flagged = tmp_path / "v73.mat"
    hdf5_flagged.write_bytes(
        b"MATLAB 7.3 MAT-file".ljust(124) + struct.pack("<H", 0x0200) + b"IM"
    )
    with pytest.raises(UnsafeRawFileError, match="version"):
        check_mat_v5(hdf5_flagged)


def test_a_top_level_element_that_is_not_a_matrix_is_refused(tmp_path: Path) -> None:
    path = write_mat_elements(
        tmp_path / "raw.mat", mat_element(MI_DOUBLE, struct.pack("<d", 1.0))
    )

    with pytest.raises(UnsafeRawFileError, match="miMATRIX"):
        check_mat_v5(path)


def test_an_empty_mat_file_passes(tmp_path: Path) -> None:
    check_mat_v5(write_mat_elements(tmp_path / "none.mat"))


def test_a_compressed_element_must_hold_a_matrix(tmp_path: Path) -> None:
    inner = mat_compressed_element(mat_element(MI_DOUBLE, struct.pack("<d", 1.0)))
    path = write_mat_elements(tmp_path / "inner.mat", inner)

    with pytest.raises(UnsafeRawFileError, match="miMATRIX"):
        check_mat_v5(path)


def _peak_of_loading(path: Path, *, simplify_cells: bool) -> int:
    tracemalloc.start()
    try:
        loaded = scipy.io.loadmat(path, spmatrix=False, simplify_cells=simplify_cells)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del loaded
    return peak


@pytest.mark.parametrize("simplify_cells", [False, True])
def test_the_charge_covers_what_loadmat_allocates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simplify_cells: bool
) -> None:
    count = 10_000
    cell = np.empty((1, count), dtype=object)
    for index in range(count):
        cell[0, index] = float(index)
    fields = {f"f{index}": float(index) for index in range(count)}
    records = np.zeros((1, count), dtype=[("a", "f8")])
    cases = {
        "cell": _save(tmp_path / "cell.mat", {"c": cell}, compress=True),
        "struct": _save(tmp_path / "struct.mat", {"s": fields}, compress=True),
        "struct array": _save(tmp_path / "array.mat", {"s": records}, compress=True),
        "struct without fields": write_mat_elements(
            tmp_path / "bare.mat", mat_zero_field_struct(count, b"s")
        ),
    }

    for name, path in cases.items():
        charged = _smallest_passing_limit(path, monkeypatch)
        peak = _peak_of_loading(path, simplify_cells=simplify_cells)
        assert charged >= peak, f"the {name} loads to {peak} bytes, charged {charged}"


def test_the_variables_of_a_file_are_listed_with_shape_and_class(
    tmp_path: Path,
) -> None:
    path = _save(
        tmp_path / "listed.mat",
        {
            "positions": np.zeros((4, 3, 2)),
            "label": "hello",
            "record": {"a": 1.0},
            "counts": np.zeros((5, 1), dtype=np.int16),
        },
        compress=True,
    )

    listed = {name: (shape, kind) for name, shape, kind in mat_file_variables(path)}

    assert listed.pop("label")[1] == "char"
    assert listed == {
        "positions": ((4, 3, 2), "double"),
        "record": ((1, 1), "struct"),
        "counts": ((5, 1), "int16"),
    }


def test_listing_refuses_a_file_that_loads_past_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path / "zeros.mat", {"z": np.zeros(1_000_000)}, compress=True)
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    with pytest.raises(UnsafeRawFileError, match="inflates? to"):
        _ = mat_file_variables(path)


def _peak_of_refusal(read: Callable[[], object]) -> int:
    """The peak traced memory, in bytes, of a read that must raise `UnsafeRawFileError`."""
    tracemalloc.start()
    try:
        with pytest.raises(UnsafeRawFileError):
            _ = read()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_listing_refuses_an_oversized_dimensions_element_without_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_mat_with_oversized_dimensions(tmp_path / "dims.mat", 4_000_000)
    assert path.stat().st_size < 10_000
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    peak = _peak_of_refusal(lambda: mat_file_variables(path))

    assert peak < 1_000_000


def test_loading_refuses_an_oversized_dimensions_element_without_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_mat_with_oversized_dimensions(tmp_path / "dims.mat", 4_000_000)
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    peak = _peak_of_refusal(
        lambda: load_mat_variables(path, ["x"], simplify_cells=False)
    )

    assert peak < 1_000_000


def test_listing_refuses_a_v73_file_with_the_remedy(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"v7\.3.*-v7"):
        _ = mat_file_variables(write_v73_mat(tmp_path / "v73.mat"))


def test_listing_refuses_a_file_that_is_not_a_mat_file(tmp_path: Path) -> None:
    path = tmp_path / "text.mat"
    _ = path.write_bytes(b"not a mat file at all" * 20)

    with pytest.raises(ValueError, match=r"not a MATLAB v5/v7 MAT-file"):
        _ = mat_file_variables(path)


def test_only_the_named_variables_are_loaded(tmp_path: Path) -> None:
    path = _save(
        tmp_path / "two.mat",
        {"wanted": np.arange(6.0).reshape(2, 3), "other": np.ones(4)},
        compress=True,
    )

    loaded = load_mat_variables(path, ["wanted"], simplify_cells=False)

    assert set(loaded) == {"wanted"}
    np.testing.assert_array_equal(loaded["wanted"], np.arange(6.0).reshape(2, 3))


def test_a_name_the_file_lacks_is_absent_from_the_result(tmp_path: Path) -> None:
    path = _save(tmp_path / "one.mat", {"present": np.ones(2)}, compress=True)

    assert set(
        load_mat_variables(path, ["present", "absent"], simplify_cells=False)
    ) == {"present"}


def test_simplify_cells_turns_a_struct_into_a_mapping(tmp_path: Path) -> None:
    path = _save(tmp_path / "record.mat", {"record": {"a": 1.0}}, compress=True)

    simplified = load_mat_variables(path, ["record"], simplify_cells=True)
    stored = load_mat_variables(path, ["record"], simplify_cells=False)

    assert simplified["record"] == {"a": 1.0}
    assert isinstance(stored["record"], np.ndarray)


def test_loading_refuses_a_v73_file_with_the_remedy(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"v7\.3.*-v7"):
        _ = load_mat_variables(
            write_v73_mat(tmp_path / "v73.mat"), ["m1"], simplify_cells=False
        )


def test_loading_refuses_a_file_that_is_not_a_mat_file(tmp_path: Path) -> None:
    path = tmp_path / "bare.mat"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("m1", data=np.zeros(3))

    with pytest.raises(ValueError, match=r"not a MATLAB v5/v7 MAT-file"):
        _ = load_mat_variables(path, ["m1"], simplify_cells=False)


@pytest.mark.parametrize("size", [0, 1, 19, 20, MAT_HEADER_BYTES - 2])
def test_a_file_shorter_than_a_header_is_refused_naming_the_file(
    tmp_path: Path, size: int
) -> None:
    path = tmp_path / "cut.mat"
    _ = path.write_bytes(mat_header()[:size])
    refusal = rf"cut\.mat: not a MATLAB v5/v7 MAT-file \(it holds {size} bytes"

    with pytest.raises(ValueError, match=refusal):
        _ = load_mat_variables(path, ["a"], simplify_cells=True)
    with pytest.raises(ValueError, match=refusal):
        _ = mat_file_variables(path)


def test_a_header_of_zeros_is_refused_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "zeros.mat"
    _ = path.write_bytes(bytes(MAT_HEADER_BYTES))

    with pytest.raises(ValueError, match=r"zeros\.mat: not a MATLAB v5/v7 MAT-file"):
        _ = load_mat_variables(path, ["a"], simplify_cells=True)


def test_loading_refuses_a_compressed_file_that_inflates_past_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(tmp_path / "zeros.mat", {"z": np.zeros(1_000_000)}, compress=True)
    assert path.stat().st_size < 100_000
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    with pytest.raises(UnsafeRawFileError, match="inflates? to"):
        _ = load_mat_variables(path, ["z"], simplify_cells=False)


def test_loading_refuses_a_file_past_the_limit_whichever_variables_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _save(
        tmp_path / "wide.mat",
        {"small": np.ones(2), "large": np.zeros(200_000)},
        compress=False,
    )
    monkeypatch.setenv(LIMIT_VARIABLE, "100000")

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = load_mat_variables(path, ["small"], simplify_cells=False)


_FLOAT64 = np.dtype(np.float64)


def _write_datasets(path: Path, arrays: dict[str, np.ndarray]) -> Path:
    with h5py.File(path, "w") as handle:
        for name, values in arrays.items():
            _ = handle.create_dataset(name, data=values)
    return path


def test_a_dataset_the_group_lacks_is_left_out_of_the_lookup(tmp_path: Path) -> None:
    path = _write_datasets(tmp_path / "one.h5", {"first": np.arange(4.0)})

    with h5py.File(path, "r") as handle:
        found = checked_hdf5_datasets(
            path, handle, ("first", "second"), read_as=_FLOAT64
        )

        assert list(found) == ["first"]
        assert found["first"].shape == (4,)


def test_a_group_where_a_dataset_is_expected_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "group.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_group("first")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="is not a dataset") as caught:
            _ = checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)

    assert caught.value.member == "first"


def test_a_soft_link_is_refused_by_the_lookup(tmp_path: Path) -> None:
    path = tmp_path / "soft.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("target", data=np.arange(4.0))
        handle["first"] = h5py.SoftLink("/target")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="soft link") as caught:
            _ = checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)

    assert caught.value.member == "first"


def test_an_external_link_is_refused_without_opening_its_file(tmp_path: Path) -> None:
    other = _write_datasets(tmp_path / "other.h5", {"first": np.arange(4.0)})
    path = tmp_path / "external.h5"
    with h5py.File(path, "w") as handle:
        handle["first"] = h5py.ExternalLink(str(other), "/first")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="external link"):
            _ = checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)


def test_a_dataset_declaring_past_the_limit_is_refused_by_the_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_datasets(tmp_path / "large.h5", {"first": np.zeros(1000)})
    monkeypatch.setenv(LIMIT_VARIABLE, "7999")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
            _ = checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)


def test_datasets_within_the_limit_one_by_one_are_refused_together_not_below(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arrays = {"first": np.zeros(500), "second": np.ones(300)}
    path = _write_datasets(tmp_path / "pair.h5", arrays)
    threshold = sum(values.nbytes for values in arrays.values())
    assert max(values.nbytes for values in arrays.values()) < threshold - 1

    with h5py.File(path, "r") as handle:
        monkeypatch.setenv(LIMIT_VARIABLE, str(threshold))
        found = checked_hdf5_datasets(path, handle, tuple(arrays), read_as=_FLOAT64)
        assert list(found) == ["first", "second"]

        monkeypatch.setenv(LIMIT_VARIABLE, str(threshold - 1))
        for name in arrays:
            assert list(
                checked_hdf5_datasets(path, handle, (name,), read_as=_FLOAT64)
            ) == [name]
        with pytest.raises(
            UnsafeRawFileError, match=r"its arrays, read as float64, take 6400 bytes"
        ):
            _ = checked_hdf5_datasets(path, handle, tuple(arrays), read_as=_FLOAT64)


def test_float32_datasets_count_at_the_size_they_are_read_as(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = np.zeros(1000, dtype=np.float32)
    path = _write_datasets(tmp_path / "single.h5", {"first": values})
    read_bytes = values.size * _FLOAT64.itemsize

    with h5py.File(path, "r") as handle:
        monkeypatch.setenv(LIMIT_VARIABLE, str(read_bytes))
        assert list(
            checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)
        ) == ["first"]

        monkeypatch.setenv(LIMIT_VARIABLE, str(read_bytes - 1))
        assert values.nbytes < read_bytes - 1
        with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
            _ = checked_hdf5_datasets(path, handle, ("first",), read_as=_FLOAT64)


def test_a_soft_link_to_a_group_resolves_to_its_parent_and_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "group.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_group("a/b")
        handle["link"] = h5py.SoftLink("/a/b")

    with h5py.File(path, "r") as handle:
        parent, name = resolve_hdf5_soft_link(path, handle, "link")

        assert parent.name == "/a"
        assert name == "b"
        assert isinstance(parent[name], h5py.Group)


def test_a_soft_link_to_a_dataset_resolves_to_its_parent_and_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dataset.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("a/values", data=np.arange(4.0))
        handle["link"] = h5py.SoftLink("/a/values")

    with h5py.File(path, "r") as handle:
        parent, name = resolve_hdf5_soft_link(path, handle, "link")

        assert parent.name == "/a"
        assert name == "values"
        assert isinstance(parent[name], h5py.Dataset)


def test_a_relative_soft_link_resolves_from_the_group_that_holds_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "relative.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("a/values", data=np.arange(4.0))
        _ = handle.create_group("a/inner")
        handle["a/inner/link"] = h5py.SoftLink("../values")
        handle["a/sibling"] = h5py.SoftLink("values")

    with h5py.File(path, "r") as handle:
        parent, name = resolve_hdf5_soft_link(path, handle, "a/sibling")
        assert (parent.name, name) == ("/a", "values")

        with pytest.raises(UnsafeRawFileError, match="no member"):
            _ = resolve_hdf5_soft_link(path, handle, "a/inner/link")


def test_a_soft_link_is_resolved_from_a_group_below_the_root(tmp_path: Path) -> None:
    path = tmp_path / "below.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("a/values", data=np.arange(4.0))
        handle["a/link"] = h5py.SoftLink("values")

    with h5py.File(path, "r") as handle:
        group = handle["a"]
        assert isinstance(group, h5py.Group)
        parent, name = resolve_hdf5_soft_link(path, group, "link")

        assert (parent.name, name) == ("/a", "values")


def test_a_dangling_soft_link_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "dangling.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_group("a")
        handle["link"] = h5py.SoftLink("/a/missing")
        handle["far"] = h5py.SoftLink("/nowhere/missing")

    with h5py.File(path, "r") as handle:
        for name in ("link", "far"):
            with pytest.raises(UnsafeRawFileError, match="no member") as caught:
                _ = resolve_hdf5_soft_link(path, handle, name)
            assert caught.value.member == name


def test_a_soft_link_to_a_soft_link_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "chain.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("values", data=np.arange(4.0))
        handle["inner"] = h5py.SoftLink("/values")
        handle["outer"] = h5py.SoftLink("/inner")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="soft link") as caught:
            _ = resolve_hdf5_soft_link(path, handle, "outer")

    assert caught.value.member == "outer"


def test_a_soft_link_through_a_soft_link_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "through.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("a/values", data=np.arange(4.0))
        handle["alias"] = h5py.SoftLink("/a")
        handle["link"] = h5py.SoftLink("/alias/values")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="soft link"):
            _ = resolve_hdf5_soft_link(path, handle, "link")


def test_a_soft_link_through_an_external_link_is_refused_without_opening_it(
    tmp_path: Path,
) -> None:
    other = _write_datasets(tmp_path / "other.h5", {"values": np.arange(4.0)})
    path = tmp_path / "external.h5"
    with h5py.File(path, "w") as handle:
        handle["outside"] = h5py.ExternalLink(str(other), "/")
        handle["link"] = h5py.SoftLink("/outside/values")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="external link") as caught:
            _ = resolve_hdf5_soft_link(path, handle, "link")

    assert caught.value.member == "link"


def test_a_soft_link_through_a_dataset_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "dataset_path.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("values", data=np.arange(4.0))
        handle["link"] = h5py.SoftLink("/values/inner")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="is no group"):
            _ = resolve_hdf5_soft_link(path, handle, "link")


def test_a_soft_link_to_the_root_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "root.h5"
    with h5py.File(path, "w") as handle:
        handle["link"] = h5py.SoftLink("/")

    with h5py.File(path, "r") as handle:
        with pytest.raises(UnsafeRawFileError, match="root"):
            _ = resolve_hdf5_soft_link(path, handle, "link")


def test_a_member_that_is_not_a_soft_link_is_not_resolved(tmp_path: Path) -> None:
    path = _write_datasets(tmp_path / "hard.h5", {"values": np.arange(4.0)})

    with h5py.File(path, "r") as handle:
        with pytest.raises(ValueError, match="not a soft link"):
            _ = resolve_hdf5_soft_link(path, handle, "values")


def test_declared_bytes_of_a_dataset_is_its_shape_times_its_item_size(
    tmp_path: Path,
) -> None:
    path = _write_datasets(tmp_path / "plain.h5", {"values": np.zeros((5, 2))})

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        assert declared_bytes(dataset, None) == 5 * 2 * 8


def test_declared_bytes_of_a_chunked_dataset_counts_a_whole_chunk(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chunked.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset(
            "values", data=np.zeros(3), chunks=(1000,), maxshape=(None,)
        )

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        assert dataset.shape == (3,)
        assert declared_bytes(dataset, None) == 1000 * 8


def test_declared_bytes_counts_the_dtype_the_values_are_read_as(
    tmp_path: Path,
) -> None:
    path = _write_datasets(
        tmp_path / "narrow.h5", {"values": np.zeros(10, dtype=np.float32)}
    )

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        assert declared_bytes(dataset, None) == 10 * 4
        assert declared_bytes(dataset, _FLOAT64) == 10 * 8
        assert declared_bytes(dataset, np.dtype(np.int8)) == 10 * 4


def test_storage_in_the_file_passes(tmp_path: Path) -> None:
    path = _write_datasets(tmp_path / "plain.h5", {"values": np.arange(4.0)})

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        check_hdf5_storage(path, dataset)


def test_storage_in_another_file_is_refused(tmp_path: Path) -> None:
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"\0" * 32)
    path = tmp_path / "external_storage.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset(
            "values", shape=(4,), dtype="<f8", external=[(str(raw), 0, 32)]
        )

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        with pytest.raises(UnsafeRawFileError, match="external files") as caught:
            check_hdf5_storage(path, dataset)

    assert caught.value.member == "values"


def test_a_virtual_dataset_is_refused_by_the_storage_check(tmp_path: Path) -> None:
    path = tmp_path / "virtual.h5"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("source", data=np.arange(4.0))
        layout = h5py.VirtualLayout(shape=(4,), dtype="<f8")
        layout[:] = h5py.VirtualSource(".", "source", shape=(4,))
        _ = handle.create_virtual_dataset("values", layout)

    with h5py.File(path, "r") as handle:
        dataset = handle["values"]
        assert isinstance(dataset, h5py.Dataset)
        with pytest.raises(UnsafeRawFileError, match="virtual dataset") as caught:
            check_hdf5_storage(path, dataset)

    assert caught.value.member == "values"
