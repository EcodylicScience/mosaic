"""A CalMS21 file is parsed once to list its sequences and once to convert them.

The listing of a dataset conversion states the entries before its first table. The
conversion of the file then parses it once for all its sequences.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.calms21 import (
    Calms21Converter,
    Calms21Params,
    calms21_to_trex_df,
)
from mosaic.core.track_library.helpers import load_calms21
from tests.helpers import make_dataset, write_calms21_json

_SEQUENCES = {
    "annotator": {"task1/train/m1": 4, "task1/train/m2": 5, "task1/test/m3": 6}
}


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """One item per ``json.load``, the parse that makes a CalMS21 file expensive."""
    calls: list[object] = []
    real_load: Callable[..., object] = json.load

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(args[0])
        return real_load(*args, **kwargs)

    monkeypatch.setattr(json, "load", counting)
    return calls


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "calms21.json"
    write_calms21_json(path, _SEQUENCES, seed=1)
    return path


def test_a_converted_file_is_parsed_once_for_all_its_sequences(
    source: Path, parses: list[object]
) -> None:
    converter = Calms21Converter()
    params = Calms21Params()

    pairs = converter.enumerate_sequences(source)
    tables = [
        converter.convert(source, params, EntryHints(group=group, sequence=sequence))
        for group, sequence in pairs
    ]

    assert [len(table) for table in tables] == [8, 10, 12]
    assert len(parses) == 1


def test_one_convert_reads_its_file_at_most_once(
    source: Path, parses: list[object]
) -> None:
    _ = Calms21Converter().convert(
        source,
        Calms21Params(),
        EntryHints(group="annotator", sequence="task1__train__m2"),
    )

    assert len(parses) == 1


def test_the_table_function_reads_its_file_at_most_once(
    source: Path, parses: list[object]
) -> None:
    _ = calms21_to_trex_df(source, prefer_sequence="task1__train__m1")

    assert len(parses) == 1


def test_a_dataset_conversion_parses_each_file_once_to_list_it_and_once_to_convert_it(
    tmp_path: Path, source: Path, parses: list[object]
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    _ = ds.index_tracks_raw(
        [source.parent],
        patterns=["*.json"],
        src_format="calms21_json",
        multi_sequences_per_file=True,
    )

    ds.convert_all_tracks()

    assert len(parses) == 2


def test_a_changed_file_is_read_again(tmp_path: Path, parses: list[object]) -> None:
    path = tmp_path / "calms21.json"
    write_calms21_json(path, {"g": {"s0": 3}})
    converter = Calms21Converter()
    assert converter.enumerate_sequences(path) == [("g", "s0")]

    write_calms21_json(path, {"g": {"s0": 3, "s1": 3}})

    assert converter.enumerate_sequences(path) == [("g", "s0"), ("g", "s1")]
    assert len(parses) == 2


def test_a_parse_lives_only_as_long_as_its_converter(
    source: Path, parses: list[object]
) -> None:
    _ = Calms21Converter().enumerate_sequences(source)
    _ = Calms21Converter().enumerate_sequences(source)

    assert len(parses) == 2


def test_loading_a_file_keeps_nothing_between_calls(
    source: Path, parses: list[object]
) -> None:
    _ = load_calms21(source)
    _ = load_calms21(source)

    assert len(parses) == 2
