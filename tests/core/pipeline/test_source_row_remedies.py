"""The commands that a refusal of a ``source`` row prints.

A printed command stores the table of the row that was refused, so its manifest,
entries, format and params are checked to name that row's variant. Where no such
command can be stated, none is printed. The commands of a failed read measure the
entry again, and are run as printed.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
from collections.abc import Callable, Collection, Generator, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, parse_entry_tokens
from mosaic.core.label_converter import TracksPlacementRefused
from mosaic.core.pipeline.converted_table import (
    SourceReadFailed,
    SourceTableRefused,
)
from mosaic.core.manifest import DatasetLink, TracksScanSource
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    converter_op,
    tracks_run_id,
    tracks_variant_root,
)
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    refuse_source_rows,
    row_tables,
    tracks_rows,
)
from mosaic.core.scope import Scope
from mosaic.core.track_converter import TRACK_CONVERTERS, get_track_converter
from tests.helpers import (
    CompanionReadConverter,
    ReceivedRowsFeature,
    as_source_rows,
    converted_read_dataset,
    invoke_ok,
    latest_events,
    make_dataset,
    option_values,
    printed_commands,
    read_raw_file,
    registered_read_converters,
    write_read_file,
)

STORE: Final = ["--store", "table"]


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


def _variant_of(command: list[str]) -> str:
    """The variant that the conversion of *command* writes."""
    (src_format,) = option_values(command, "--source-format")
    converter = get_track_converter(src_format)
    (params_json,) = option_values(command, "--params") or ["{}"]
    params = type(converter).Params.model_validate(json.loads(params_json))
    return tracks_run_id(
        converter_op(src_format),
        type(converter).version,
        convert_variant_payload(params.identity_dump(), 0),
    )


def _variants(ds: Dataset) -> dict[Entry, str]:
    index = read_tracks_index(ds)
    return {
        (str(group), str(sequence)): str(variant)
        for group, sequence, variant in zip(
            index["group"], index["sequence"], index["run_id"], strict=True
        )
    }


def _assert_stores(
    command: list[str],
    ds: Dataset,
    variant: str,
    entries: Collection[Entry],
) -> None:
    """Assert that *command* stores the tables of *entries* of *variant* in *ds*."""
    assert option_values(command, "-m") == [str(ds.manifest_path)]
    assert parse_entry_tokens(option_values(command, "--entries")) == sorted(entries)
    assert command[-2:] == STORE
    assert _variant_of(command) == variant


def _resample_refusal(ds: Dataset, source: str) -> str:
    """The refusal of a resampling of *ds* from the variant *source*."""
    params: dict[str, object] = {"target_fps": 5.0, "source_tracks_run_id": source}
    with pytest.raises(ClassifiedError) as refusal:
        _ = run_op(ds, "resample-tracks", params)
    return str(refusal.value)


def _timed_dataset(root: Path, rates: Mapping[str, float]) -> Dataset:
    """One entry per sequence of *rates*, each converted at its own rate."""
    ds = make_dataset(root.resolve())
    for sequence in rates:
        _ = write_read_file(ds.base_dir / "raw" / f"{sequence}.rt")
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format="read__timed",
        group_from_path=lambda _path: "g",
    )
    for sequence, rate in rates.items():
        outcome = ds.convert_all_tracks(
            params={"fps": rate}, scope=Scope(entries=[("g", sequence)])
        )
        assert outcome.ok, outcome.failures
    return ds


# --- a row of this dataset -------------------------------------------------------


def test_the_command_stores_the_refused_variant(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1", "s2"))
    variants = _variants(ds)
    as_source_rows(ds, [("g", "s2")])

    message = _resample_refusal(ds, variants["g", "s2"])

    (command,) = printed_commands(message)
    _assert_stores(command, ds, variants["g", "s2"], [("g", "s2")])
    assert variants["g", "s2"] in message


def test_the_printed_command_stores_the_table_that_the_step_asked_for(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1", "s2"))
    variant = _variants(ds)["g", "s2"]
    as_source_rows(ds, [("g", "s2")])
    (command,) = printed_commands(_resample_refusal(ds, variant))

    _ = invoke_ok(command[1:])

    params: dict[str, object] = {"target_fps": 5.0, "source_tracks_run_id": variant}
    _ = run_op(ds, "resample-tracks", params)


def test_the_command_names_the_changed_params(tmp_path: Path) -> None:
    ds = _timed_dataset(tmp_path / "ds", {"s1": 30.0})
    variant = _variants(ds)["g", "s1"]
    as_source_rows(ds)

    (command,) = printed_commands(_resample_refusal(ds, variant))

    _assert_stores(command, ds, variant, [("g", "s1")])
    (params,) = option_values(command, "--params")
    assert json.loads(params)["fps"] == 30.0


def test_each_variant_has_its_own_command(tmp_path: Path) -> None:
    ds = _timed_dataset(tmp_path / "ds", {"s1": 30.0, "s2": 20.0})
    variants = _variants(ds)
    assert len(set(variants.values())) == 2
    as_source_rows(ds)

    rows = (row for _, row in read_tracks_index(ds).iterrows())
    with pytest.raises(ClassifiedError) as refusal:
        refuse_source_rows(ds, rows, "resample-tracks")
    commands = printed_commands(str(refusal.value))

    named = {
        _variant_of(command): parse_entry_tokens(option_values(command, "--entries"))
        for command in commands
    }
    assert named == {variant: [entry] for entry, variant in variants.items()}


def test_above_the_limit_the_command_has_to_be_scoped(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", [f"s{i:02}" for i in range(12)])
    (variant,) = set(_variants(ds).values())
    as_source_rows(ds)

    message = _resample_refusal(ds, variant)

    (command,) = printed_commands(message)
    assert option_values(command, "--entries") == ["<group:sequence>"]
    assert command[-2:] == STORE
    assert "Without `--entries`" in message
    assert "and 2 more" in message


def test_an_entry_of_the_empty_group_with_a_colon_round_trips(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("a:b",), group="")
    variant = _variants(ds)["", "a:b"]
    as_source_rows(ds)

    (command,) = printed_commands(_resample_refusal(ds, variant))

    _assert_stores(command, ds, variant, [("", "a:b")])


def _without_record(
    ds: Dataset, variant: str, _monkeypatch: pytest.MonkeyPatch
) -> None:
    (tracks_variant_root(ds.get_root("tracks"), variant) / "params.json").unlink()


def _without_converter(
    _ds: Dataset, _variant: str, _monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = TRACK_CONVERTERS.pop("read__companion")


def _at_another_version(
    _ds: Dataset, _variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CompanionReadConverter, "version", "0.2")


type _Unresolve = Callable[[Dataset, str, pytest.MonkeyPatch], None]


@pytest.mark.parametrize(
    ("unresolve", "said"),
    [
        (_without_record, ["cannot be read"]),
        (
            _without_converter,
            [
                "the converter 'read__companion' is not installed: ",
                "Install or repair the package that declares it, at version 0.1",
            ],
        ),
        (
            _at_another_version,
            [
                "version 0.2 is installed, which writes another variant",
                "Install version 0.1, which stores this one",
            ],
        ),
    ],
    ids=["no-record", "no-converter", "another-version"],
)
def test_no_command_is_printed_where_the_params_are_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unresolve: _Unresolve,
    said: list[str],
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1",))
    variant = _variants(ds)["g", "s1"]
    as_source_rows(ds)
    unresolve(ds, variant, monkeypatch)

    message = _resample_refusal(ds, variant)

    assert printed_commands(message) == []
    for text in said:
        assert text in message
    record = tracks_variant_root(ds.get_root("tracks"), variant) / "params.json"
    assert str(record) in message
    assert "--store table" in message


def test_a_converter_that_failed_to_load_keeps_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1",))
    as_source_rows(ds)
    rows = [row for _, row in read_tracks_index(ds).iterrows()]

    def refused(_src_format: str) -> object:
        msg = "its package failed to load: no module named 'absent'"
        raise ValueError(msg)

    monkeypatch.setattr("mosaic.core.track_converter.get_track_converter", refused)

    with pytest.raises(SourceTableRefused, match="no module named 'absent'"):
        refuse_source_rows(ds, rows, "a reader")


@pytest.mark.parametrize("unresolve", [_without_converter, _at_another_version])
def test_an_unusable_converter_of_a_linked_row_names_the_linked_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unresolve: _Unresolve
) -> None:
    library, ds, variant = _linked(tmp_path, ("s1",))
    rows = [row for _, row in tracks_rows(ds).iterrows()]
    unresolve(library, variant, monkeypatch)

    with pytest.raises(SourceTableRefused) as refusal:
        refuse_source_rows(ds, rows, "a reader")

    message = str(refusal.value)
    record = tracks_variant_root(library.get_root("tracks"), variant) / "params.json"
    assert "which the linked dataset 'lib' holds," in message
    assert f"on {library.manifest_path}," in message
    assert str(record) in message
    assert str(ds.manifest_path) not in message


def test_an_own_row_without_a_manifest_file_is_not_called_linked(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1",))
    as_source_rows(ds)
    rows = [row for _, row in read_tracks_index(ds).iterrows()]
    ds.manifest_path.unlink()

    with pytest.raises(SourceTableRefused) as refusal:
        refuse_source_rows(ds, rows, "a reader")

    assert "linked dataset" not in str(refusal.value)


def test_a_linked_dataset_that_is_gone_is_refused_and_not_made_again(
    tmp_path: Path,
) -> None:
    library, ds, variant = _linked(tmp_path, ("s1",))
    rows = [row for _, row in tracks_rows(ds).iterrows()]
    library_root = library.base_dir
    shutil.rmtree(library_root)

    with pytest.raises(SourceTableRefused) as refusal:
        refuse_source_rows(ds, rows, "a reader")

    message = str(refusal.value)
    assert f"variant {variant}" in message
    assert "'lib' holds and which cannot be reached" in message
    assert printed_commands(message) == []
    assert not library_root.exists()


# --- a linked row ----------------------------------------------------------------


def _linked(root: Path, sequences: tuple[str, ...]) -> tuple[Dataset, Dataset, str]:
    """A library of ``source`` rows, a plain link to it, and their variant.

    The reading dataset adopts no raw row, so only the library can convert.
    """
    library = converted_read_dataset(root / "library", sequences, group="")
    (variant,) = set(_variants(library).values())
    as_source_rows(library)
    ds = make_dataset(root / "reader")
    _ = ds.add_link(
        DatasetLink(id="lib", path=str(library.base_dir), provides=("tracks",))
    )
    return library, ds, variant


def _assert_names_the_link_first(
    message: str,
    library: Dataset,
    ds: Dataset,
    variant: str,
    entries: Collection[Entry],
) -> None:
    there, here = printed_commands(message)
    _assert_stores(there, library, variant, entries)
    _assert_stores(here, ds, variant, entries)
    assert "linked dataset 'lib'" in message
    assert "adopt_raw_rows" in message


def test_a_prepared_read_of_a_linked_row_names_the_linked_dataset(
    tmp_path: Path,
) -> None:
    library, ds, variant = _linked(tmp_path, ("s1",))

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, ReceivedRowsFeature())

    (event,) = latest_events(ds, "entry_error")
    error: dict[str, str] = json.loads(str(event["error"]))
    message = error["message"]
    _assert_names_the_link_first(message, library, ds, variant, [("", "s1")])


def test_a_chained_op_over_a_linked_row_names_the_linked_dataset(
    tmp_path: Path,
) -> None:
    library, ds, variant = _linked(tmp_path, ("s1",))

    message = _resample_refusal(ds, variant)

    _assert_names_the_link_first(message, library, ds, variant, [("", "s1")])


def test_a_label_placement_on_a_linked_row_names_the_linked_dataset(
    tmp_path: Path,
) -> None:
    library, ds, variant = _linked(tmp_path, ("obs__ant",))
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    pd.DataFrame(
        {
            "Observation id": ["obs"],
            "Subject": ["ant"],
            "Behavior": ["approach"],
            "Behavior type": ["STATE"],
            "Start (s)": [0.2],
            "Stop (s)": [0.5],
            "FPS": [10.0],
        }
    ).to_pickle(uploads / "boris.pkl")
    ds.index_labels_raw([uploads], patterns=["*.pkl"], src_format="boris_pandas_pickle")

    with pytest.raises(TracksPlacementRefused) as refusal:
        _ = ds.convert_all_labels(kind="behavior", source_format="boris_pandas_pickle")

    _assert_names_the_link_first(
        str(refusal.value), library, ds, variant, [("", "obs__ant")]
    )


# --- a failed read ---------------------------------------------------------------


def _read(ds: Dataset, variant: str) -> pd.DataFrame:
    """Read the table of *variant*, from its file or from its raw file."""
    rows = tracks_rows(ds)
    records = index_records(rows[rows["run_id"] == variant])
    (table,) = ds.prepared_tables(row_tables(ds, records))
    with table.opened() as path:
        return pd.read_parquet(path)


def _move_the_raw_file(ds: Dataset, _monkeypatch: pytest.MonkeyPatch) -> None:
    raw = read_raw_file(ds, "s1")
    moved = raw.parent / "moved" / raw.name
    moved.parent.mkdir()
    _ = raw.rename(moved)


def _change_the_raw_file(ds: Dataset, _monkeypatch: pytest.MonkeyPatch) -> None:
    _ = write_read_file(read_raw_file(ds, "s1"), value=7.0, frames=12)


def _upgrade_the_converter(_ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CompanionReadConverter, "version", "0.2")


def _lose_the_record(ds: Dataset, _monkeypatch: pytest.MonkeyPatch) -> None:
    (variant,) = set(_variants(ds).values())
    (tracks_variant_root(ds.get_root("tracks"), variant) / "params.json").unlink()


type _Break = Callable[[Dataset, pytest.MonkeyPatch], None]


@pytest.mark.parametrize(
    ("broken", "verbs"),
    [
        (_move_the_raw_file, ["scan", "convert-tracks"]),
        (_change_the_raw_file, ["scan", "convert-tracks"]),
        (_upgrade_the_converter, ["convert-tracks"]),
        (_lose_the_record, ["convert-tracks"]),
    ],
    ids=["unreachable", "changed", "another-version", "no-record"],
)
def test_the_commands_of_a_failed_read_run_as_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broken: _Break,
    verbs: list[str],
) -> None:
    ds = converted_read_dataset(tmp_path / "my data", ("s1",), group="")
    ds.declare_scan_source(
        TracksScanSource(
            id="raw",
            path=str(ds.base_dir / "raw"),
            patterns=("*.rt",),
            src_format="read__companion",
        )
    )
    before = set(_variants(ds).values())
    as_source_rows(ds)
    broken(ds, monkeypatch)
    (variant,) = before
    with pytest.raises(SourceReadFailed) as refusal:
        _ = _read(ds, variant)

    quoted: list[str] = re.findall(r"`(mosaic [^`]*)`", str(refusal.value))
    commands = [shlex.split(text) for text in quoted]
    assert [command[1] for command in commands] == verbs
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for command in commands:
        _ = invoke_ok(command[1:])

    reopened = Dataset(ds.manifest_path).load()
    written = set(read_tracks_index(reopened)["run_id"])
    # Another converter version writes another variant, which stores its table.
    (current,) = written - before or before
    assert len(_read(reopened, current)) == 12
