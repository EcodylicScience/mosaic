"""The header read of ``csv_columns``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mosaic.core.track_library.csv_columns import read_csv_header


def test_the_header_is_the_names_of_the_first_line(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    _ = path.write_bytes(b"frame,x1,y1\n1,2,3\n")

    assert read_csv_header(path) == ["frame", "x1", "y1"]


def test_a_byte_order_mark_and_a_carriage_return_are_not_part_of_a_name(
    tmp_path: Path,
) -> None:
    path = tmp_path / "table.csv"
    _ = path.write_bytes(b"\xef\xbb\xbfframe,x1,y1\r\n1,2,3\r\n")

    assert read_csv_header(path) == ["frame", "x1", "y1"]


def test_a_header_without_a_line_end_is_read(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    _ = path.write_bytes(b"x1,y1")

    assert read_csv_header(path) == ["x1", "y1"]


@pytest.mark.parametrize("content", [b"", b"\n", b"\r\n", b"\xef\xbb\xbf\n"])
def test_a_file_with_no_header_line_is_refused_naming_it(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / "table.csv"
    _ = path.write_bytes(content)

    with pytest.raises(
        ValueError, match=rf"{re.escape(str(path))}: the file has no header line"
    ):
        _ = read_csv_header(path)
