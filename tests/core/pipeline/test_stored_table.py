"""The reference to a parquet table stored at a path."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline._loaders import ParquetLoadSpec
from mosaic.core.pipeline.parquet_reader import (
    ParquetFooterMemo,
    ParquetUnreadable,
    memoized_footers,
    read_footer,
    read_parquet_column_names,
)
from mosaic.core.pipeline.stored_table import StoredTable
from tests.helpers import (
    answer_from_copies,
    modules_loaded_by,
    record_path_calls,
    stored_specs,
)


def _write(path: Path, columns: dict[str, list[int]]) -> None:
    pd.DataFrame(columns).to_parquet(path, index=False)


def _make(tmp_path: Path, kind: str) -> Path:
    path = tmp_path / f"{kind}.parquet"
    match kind:
        case "table":
            _write(path, {"x": [1, 2, 3]})
        case "directory":
            path.mkdir()
        case "torn":
            _ = path.write_bytes(b"torn")
        case _:
            pass
    return path


def _outcome(call: Callable[[], object]) -> object:
    """What *call* returns, or what identifies the error that it raises."""
    try:
        return call()
    except ParquetUnreadable as error:
        return (str(error), error.path, type(error.__cause__), str(error.__cause__))


@pytest.mark.parametrize("kind", ["table", "absent", "directory", "torn"])
def test_each_method_answers_as_the_function_it_wraps(
    tmp_path: Path, kind: str
) -> None:
    path = _make(tmp_path, kind)
    table = StoredTable(path)

    assert table.exists() == path.exists()
    assert table.is_file() == path.is_file()
    assert _outcome(table.footer) == _outcome(lambda: read_footer(path))
    assert table.column_names() == read_parquet_column_names(path)
    with table.opened() as opened:
        assert opened == path


def test_the_footer_of_an_absent_file_is_caused_by_its_absence(tmp_path: Path) -> None:
    table = StoredTable(tmp_path / "absent.parquet")

    with pytest.raises(ParquetUnreadable) as raised:
        _ = table.footer()

    assert isinstance(raised.value.__cause__, FileNotFoundError)
    assert table.column_names() is None


def test_a_directory_exists_and_is_no_file(tmp_path: Path) -> None:
    table = StoredTable(_make(tmp_path, "directory"))

    assert table.exists()
    assert not table.is_file()


def test_a_pickled_reference_is_equal_to_the_original(tmp_path: Path) -> None:
    table = StoredTable(tmp_path / "a.parquet")

    assert pickle.loads(pickle.dumps(table)) == table


def test_a_memo_parses_once_and_records_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = StoredTable(_make(tmp_path, "table"))
    parsed = record_path_calls(monkeypatch, parquet_reader, "parse_footer")
    memo = ParquetFooterMemo()

    with memoized_footers(memo):
        footer = table.footer()
        names = table.column_names()

    assert names == ("x",)
    assert parsed == [table.path]
    assert [record.footer for record in memo.records([table.path])] == [footer]


def test_the_module_loads_no_pandas() -> None:
    statement = "import mosaic.core.pipeline.stored_table"

    assert modules_loaded_by(statement, ("pandas",)) == []


def test_stored_specs_pair_each_path_with_a_parquet_spec(tmp_path: Path) -> None:
    paths = (tmp_path / "a.parquet", tmp_path / "b.parquet")

    assert stored_specs(*paths) == [
        (StoredTable(paths[0]), ParquetLoadSpec()),
        (StoredTable(paths[1]), ParquetLoadSpec()),
    ]


def test_a_moved_path_answers_from_its_copy_and_others_from_themselves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = StoredTable(tmp_path / "moved.parquet")
    copy = tmp_path / "copy.parquet"
    stays = StoredTable(tmp_path / "stays.parquet")
    _write(copy, {"copied": [1, 2]})
    _write(stays.path, {"kept": [1]})

    answer_from_copies(monkeypatch, {moved.path: copy})

    assert moved.exists()
    assert moved.is_file()
    assert moved.footer().n_rows == 2
    assert moved.column_names() == ("copied",)
    with moved.opened() as opened:
        assert opened == copy
    assert stays.column_names() == ("kept",)
    with stays.opened() as opened:
        assert opened == stays.path
