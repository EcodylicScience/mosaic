"""The reference to a table that is converted when it is read."""

from __future__ import annotations

import errno
import json
import pickle
import weakref
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import NoReturn

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import entry_token
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline import entry_conversion, writers
from mosaic.core.pipeline.converted_table import (
    ConversionPlan,
    ConvertedOnRead,
    RecordRefused,
    SourceReadFailed,
    read_hints,
    recorded_params,
    source_state,
)
from mosaic.core.pipeline.entry_conversion import ConversionBounds
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.track_scratch import ScratchUnavailable
from mosaic.core.pipeline.tracks_identity import read_tracks_variant
from mosaic.core.pipeline.source_cells import (
    SourceCompanion,
    read_converter_params,
    read_source_companions,
)
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
)
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    get_track_converter,
)
from tests.helpers import (
    CompanionReadConverter,
    ListedConverter,
    as_source_rows,
    companion_of,
    conversion_count,
    install_read_converters,
    invoke_ok,
    make_dataset,
    md5_of,
    modules_loaded_by,
    printed_commands,
    read_x,
    registered_read_converters,
    run_drop_commands,
    write_read_file,
)

GROUP = "cage"
ENTRY = (GROUP, "seq")
CONVERT = "--entries cage:seq --source-format"
SCAN = "`mosaic scan -m "


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


@pytest.fixture(autouse=True)
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary directory of the test's own, whose content it can count."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    return root


@dataclass(frozen=True)
class Measured:
    """A converted entry: its reference, and the table that was stored for it."""

    ds: Dataset
    raw: Path
    ref: ConvertedOnRead
    stored: pd.DataFrame
    stored_columns: tuple[str, ...]
    stored_footer: object


def _raw_file(root: Path) -> Path:
    return root / "ds" / "raw" / "seq.rt"


def _convert(
    root: Path,
    src_format: str,
    params: Mapping[str, object] | None = None,
    *,
    raw: Path | None = None,
    group: str = GROUP,
    unnamed: bool = False,
    fps_default: float | None = None,
) -> Measured:
    """Convert the raw file *raw*, then make its row a ``source`` row.

    An *unnamed* raw row names no sequence, so the file's listing names it.
    """
    raw = raw or _raw_file(root)
    ds = make_dataset((root / "ds").resolve())
    if fps_default is not None:
        ds.meta["fps_default"] = fps_default
    _ = ds.index_tracks_raw(
        [raw.parent],
        patterns=["*.rt"],
        src_format=src_format,
        multi_sequences_per_file=unnamed,
        group_from_path=lambda _path: group,
    )
    outcome = ds.convert_all_tracks(params=dict(params or {}))
    assert outcome.ok, outcome.failures
    rows = read_tracks_index(ds)
    table = StoredTable(ds.resolve_path(text_cell(rows.iloc[0]["abs_path"])))
    stored = pd.read_parquet(table.path)
    footer = table.footer()
    columns = table.column_names()
    assert columns is not None
    as_source_rows(ds)
    return Measured(
        ds, raw.resolve(), _reference(ds, src_format), stored, columns, footer
    )


def _reference(ds: Dataset, src_format: str) -> ConvertedOnRead:
    """The reference of the one ``source`` row of *ds*, built from its cells."""
    row = read_tracks_index(ds).iloc[0]
    entry = (text_cell(row["group"]), text_cell(row["sequence"]))
    variant = text_cell(row["run_id"])
    source = ds.resolve_path(text_cell(row["source_abs_path"]))
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    converter, params = recorded_params(
        variant,
        src_format,
        sidecar,
        read_converter_params(row["converter_params"]),
        entry=entry,
        manifest=ds.manifest_path,
    )
    source_md5 = text_cell(row["source_md5"])
    plan = ConversionPlan(
        src_format=src_format,
        version=sidecar.version,
        params_json=params.model_dump_json(),
        input_file=converter.input_file(source, params, source_md5, lambda _key: None),
        source_md5=source_md5,
        companions=read_source_companions(row["source_companions"]),
        hints=EntryHints(group=entry[0], sequence=entry[1]),
        bounds=ConversionBounds(),
        manifest=ds.manifest_path,
    )
    return ConvertedOnRead(
        path=ds.resolve_path(text_cell(row["abs_path"])),
        entry=entry,
        variant=variant,
        source=source,
        n_rows=int(row["n_rows"]),
        table_columns=text_cell(row["table_columns"]),
        table_digest=text_cell(row["table_digest"]),
        plan=plan,
    )


def _refusal(ref: ConvertedOnRead) -> str:
    """The message with which *ref* refuses to open."""
    with pytest.raises(SourceReadFailed) as raised, ref.opened():
        pass
    message = str(raised.value)
    assert repr(entry_token(*ref.entry)) in message
    assert f"variant {ref.variant}" in message
    return message


def _command(message: str) -> list[str]:
    """The words of the ``convert-tracks`` command that *message* names."""
    (command,) = printed_commands(message)
    return command


def _option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _scratch_content(root: Path) -> list[Path]:
    return sorted(root.rglob("*"))


# --- the table that is read ---


@pytest.mark.parametrize(
    "src_format",
    [
        "read__companion",
        "read__side_file",
        "read__objects",
        "read__printing",
        "read__listed",
        "read__group_valued",
    ],
)
def test_the_opened_file_holds_the_stored_table(
    tmp_path: Path, src_format: str
) -> None:
    raw = write_read_file(_raw_file(tmp_path), group=GROUP)
    params: dict[str, object] = {}
    if src_format == "read__companion":
        _ = companion_of(raw).write_text("3.0", encoding="utf-8")
    if src_format == "read__side_file":
        side = tmp_path / "side.txt"
        _ = side.write_text("5.0", encoding="utf-8")
        params["side"] = str(side)
    measured = _convert(tmp_path, src_format, params)

    with measured.ref.opened() as path:
        table = pd.read_parquet(path)

    pd.testing.assert_frame_equal(table, measured.stored, check_exact=True)
    assert table.index.equals(measured.stored.index)


def test_an_entry_read_twice_is_converted_each_time(tmp_path: Path) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    before = conversion_count(raw)

    for _ in range(2):
        with measured.ref.opened():
            pass

    assert conversion_count(raw) == before + 2


def test_footer_and_column_names_read_no_file(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    ref = replace(
        measured.ref,
        source=tmp_path / "gone",
        path=tmp_path / "gone.parquet",
        plan=None,
    )

    assert ref.footer() == measured.stored_footer
    assert ref.column_names() == measured.stored_columns
    assert ref.exists()
    assert ref.is_file()
    assert replace(ref, table_columns="").column_names() is None
    assert replace(ref, table_columns="torn").column_names() is None


def test_a_reference_pickles_to_an_equal_value(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    restored: TableReference = pickle.loads(pickle.dumps(measured.ref))

    assert restored == measured.ref
    with restored.opened() as path:
        pd.testing.assert_frame_equal(pd.read_parquet(path), measured.stored)


def test_a_failed_read_pickles() -> None:
    failed = SourceReadFailed(ENTRY, "the cause", "The remedy.")

    restored: SourceReadFailed = pickle.loads(pickle.dumps(failed))

    assert str(restored) == str(failed)
    assert (restored.entry, restored.cause, restored.remedy) == (
        ENTRY,
        "the cause",
        "The remedy.",
    )
    assert "'cage:seq'" in str(failed)
    assert isinstance(failed, RuntimeError)
    assert not isinstance(failed, OSError)


def test_importing_the_references_loads_no_pandas() -> None:
    statement = (
        "import mosaic.core.pipeline.converted_table\n"
        "import mosaic.core.pipeline.table_reference"
    )
    assert modules_loaded_by(statement, ("pandas",)) == []


def test_the_references_are_exported_by_the_package() -> None:
    statement = (
        "from mosaic.core.pipeline import "
        "ConvertedOnRead, SourceReadFailed, TableReference"
    )
    assert modules_loaded_by(statement, ("pandas",)) == []


# --- the scratch file ---


def test_the_scratch_file_is_gone_after_the_block(
    tmp_path: Path, scratch_root: Path
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    with measured.ref.opened() as path:
        assert path.is_file()
        assert path.is_relative_to(scratch_root)

    assert _scratch_content(scratch_root) == []


@pytest.mark.parametrize(
    "error", [OSError(errno.ENOSPC, "full"), ScratchUnavailable("the caller's own")]
)
def test_an_error_of_the_block_passes_unchanged(
    tmp_path: Path, scratch_root: Path, error: Exception
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    with pytest.raises(type(error)) as raised, measured.ref.opened():
        raise error

    assert raised.value is error
    assert _scratch_content(scratch_root) == []


def test_a_temporary_directory_that_takes_no_file_fails_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "absent"))

    message = _refusal(measured.ref)

    assert "TMPDIR" in message
    assert CONVERT in message


def test_a_full_disk_fails_the_read(
    tmp_path: Path, scratch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    def full(df: pd.DataFrame, path: Path) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(writers, "write_parquet_atomic", full)
    message = _refusal(measured.ref)

    assert "No space left on device" in message
    assert "TMPDIR" in message
    assert _scratch_content(scratch_root) == []


# --- what a read refuses ---


@pytest.mark.parametrize("change", ["content", "removed"])
def test_a_raw_file_that_is_not_the_measured_one_is_refused(
    tmp_path: Path, change: str
) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    before = conversion_count(raw)
    if change == "content":
        _ = write_read_file(raw, value=2.0)
    else:
        raw.unlink()

    message = _refusal(measured.ref)

    assert str(raw) in message
    cause = "has changed" if change == "content" else "cannot be read"
    assert cause in message
    assert message.index(SCAN) < message.index(CONVERT)
    assert conversion_count(raw) == before


@pytest.mark.parametrize("change", ["changed", "added", "removed"])
def test_a_companion_that_is_not_the_measured_one_is_refused(
    tmp_path: Path, change: str
) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    companion = companion_of(raw)
    if change != "added":
        _ = companion.write_text("3.0", encoding="utf-8")
    measured = _convert(tmp_path, "read__companion")
    before = conversion_count(raw)
    if change == "removed":
        companion.unlink()
    else:
        _ = companion.write_text("4.0", encoding="utf-8")

    message = _refusal(measured.ref)

    assert f"{change}: {companion.name}" in message
    assert message.index(SCAN) < message.index(CONVERT)
    assert conversion_count(raw) == before


def test_a_changed_side_file_that_a_param_names_is_refused(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    side = tmp_path / "side.txt"
    _ = side.write_text("5.0", encoding="utf-8")
    measured = _convert(tmp_path, "read__side_file", {"side": str(side)})
    _ = side.write_text("6.0", encoding="utf-8")

    message = _refusal(measured.ref)

    assert "other values" in message
    assert "--overwrite" in _command(message)
    assert "--store table" in message


def test_a_converter_that_is_not_deterministic_is_refused(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__unsteady")

    assert "other values" in _refusal(measured.ref)


def test_another_converter_version_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    before = conversion_count(raw)
    monkeypatch.setattr(CompanionReadConverter, "version", "0.2")

    message = _refusal(measured.ref)

    assert "version 0.1" in message
    assert "version 0.2" in message
    assert "A stored table survives a converter upgrade" in message
    assert CONVERT in message
    assert conversion_count(raw) == before


def test_a_converter_that_is_not_installed_is_refused(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    _ = TRACK_CONVERTERS.pop("read__companion")

    message = _refusal(measured.ref)

    assert "read__companion" in message
    assert "not installed" in message
    assert CONVERT in message


def test_a_known_problem_is_raised_before_anything_is_read(tmp_path: Path) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    before = conversion_count(raw)
    assert measured.ref.plan is not None
    plan = replace(measured.ref.plan, problem="the media changed")
    raw.unlink()

    message = _refusal(replace(measured.ref, plan=plan))

    assert "the media changed" in message
    assert "--overwrite" in _command(message)
    assert conversion_count(raw) == before


def test_a_reference_that_was_not_prepared_is_a_defect(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    with (
        pytest.raises(RuntimeError, match="Dataset.prepared_tables") as raised,
        replace(measured.ref, plan=None).opened(),
    ):
        pass

    assert not isinstance(raised.value, SourceReadFailed)


def test_a_failed_conversion_is_a_failed_read(tmp_path: Path) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    assert measured.ref.plan is not None
    broken = tmp_path / "broken"
    _ = broken.write_text("torn", encoding="utf-8")
    plan = replace(measured.ref.plan, input_file=broken)
    assert raw.is_file()

    message = _refusal(replace(measured.ref, plan=plan))

    assert "the conversion failed" in message
    assert CONVERT in message


def test_the_bounds_of_the_plan_hold_at_a_read(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path), value=50.0)
    measured = _convert(tmp_path, "read__companion")
    assert measured.ref.plan is not None
    plan = replace(measured.ref.plan, bounds=ConversionBounds(width=10))

    assert "past 10.5" in _refusal(replace(measured.ref, plan=plan))


# --- an enumerable format ---


def test_an_enumerable_file_is_read_under_the_group_it_records(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path), group="lab")
    measured = _convert(tmp_path, "read__listed")

    with measured.ref.opened() as path:
        table = pd.read_parquet(path)

    pd.testing.assert_frame_equal(table, measured.stored)
    assert set(table["group"]) == {GROUP}


def test_the_listed_group_is_the_hint_of_a_read(tmp_path: Path) -> None:
    """The stored conversion was hinted the row's group, so these values differ."""
    _ = write_read_file(_raw_file(tmp_path), group="lab")
    measured = _convert(tmp_path, "read__group_valued")

    assert "other values" in _refusal(measured.ref)


def test_an_enumerable_file_that_holds_several_sequences_now_is_refused(
    tmp_path: Path,
) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__listed")
    _ = write_read_file(raw, sequences=("seq", "other"))

    message = _refusal(measured.ref)

    assert "has changed" in message
    assert SCAN in message


def test_the_row_of_an_entry_that_its_file_no_longer_holds_can_be_dropped(
    tmp_path: Path,
) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__listed")
    _ = write_read_file(raw, sequences=("other",))

    message = _refusal(measured.ref)

    assert "no longer holds" in message
    assert run_drop_commands(message) == 1
    assert read_tracks_index(measured.ds).empty


def test_a_listing_that_raises_fails_the_read(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__unlistable")

    message = _refusal(measured.ref)

    assert "records no list of sequences" in message
    assert message.index(SCAN) < message.index(CONVERT)


def test_a_listing_of_several_sequences_fails_the_read(tmp_path: Path) -> None:
    raw = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__listed")
    _ = write_read_file(raw, sequences=("seq", "other"))
    assert measured.ref.plan is not None
    plan = replace(measured.ref.plan, source_md5=md5_of(raw))

    message = _refusal(replace(measured.ref, plan=plan))

    assert "holds 2 sequences" in message
    assert message.index(SCAN) < message.index(CONVERT)


@pytest.mark.parametrize(
    ("recorded", "sequences", "entry", "expected"),
    [
        pytest.param("lab", ("s",), ("lab", "s"), ("lab", "s"), id="unnamed-row"),
        pytest.param("lab", ("s",), ("cage", "s"), ("lab", "s"), id="other-group"),
        pytest.param("lab", ("t",), ("cage", "s"), ("cage", "s"), id="other-name"),
    ],
)
def test_the_hints_of_a_read(
    tmp_path: Path,
    recorded: str,
    sequences: tuple[str, ...],
    entry: tuple[str, str],
    expected: tuple[str, str],
) -> None:
    path = write_read_file(tmp_path / "f.rt", group=recorded, sequences=sequences)

    assert read_hints(get_track_converter("read__listed"), path, entry) == expected


@pytest.mark.parametrize("sequences", [("s", "t"), ()])
def test_hints_need_a_file_of_one_sequence(
    tmp_path: Path, sequences: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    converter = get_track_converter("read__listed")
    listed = [("", sequence) for sequence in sequences]

    def several(_path: Path) -> list[tuple[str, str]]:
        return listed

    monkeypatch.setattr(converter, "enumerate_sequences", several)

    with pytest.raises(ValueError, match=f"holds {len(sequences)} sequences"):
        _ = read_hints(converter, tmp_path / "f.rt", ("", "s"))


# --- the state of a source ---


def test_the_state_of_a_source_holds_the_digest_of_each_file(tmp_path: Path) -> None:
    raw = write_read_file(tmp_path / "files" / "f.rt")
    companion = companion_of(raw)
    _ = companion.write_text("2.0", encoding="utf-8")
    link = tmp_path / "link.rt"
    link.symlink_to(raw)

    digest, companions = source_state(link, get_track_converter("read__companion"))

    assert digest == md5_of(raw)
    assert companions == (SourceCompanion(companion.name, md5_of(companion)),)


def test_a_listed_companion_that_is_absent_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = write_read_file(tmp_path / "f.rt")
    converter = get_track_converter("read__companion")

    def absent(path: Path) -> tuple[Path, ...]:
        return (path.with_name("gone"),)

    monkeypatch.setattr(converter, "companion_files", absent)

    assert source_state(raw, converter) == (md5_of(raw), ())


# --- the params of a measured variant ---


def test_the_recorded_params_must_mint_the_variant_again(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    side = tmp_path / "side.txt"
    _ = side.write_text("5.0", encoding="utf-8")
    measured = _convert(tmp_path, "read__side_file", {"side": str(side)})
    variant = measured.ref.variant
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), variant)
    assert sidecar is not None

    _converter, params = recorded_params(
        variant,
        "read__side_file",
        sidecar,
        {"strict_schema": True},
        entry=ENTRY,
        manifest=measured.ds.manifest_path,
    )
    assert params.model_dump() == {"side": str(side), "strict_schema": True}

    edited = sidecar.model_copy(update={"params": {"params": {"side": "other"}}})
    for recorded, unhashed in ((edited, {}), (sidecar, {"side": "other"})):
        with pytest.raises(ValueError, match=variant):
            _ = recorded_params(
                variant,
                "read__side_file",
                recorded,
                unhashed,
                entry=ENTRY,
                manifest=measured.ds.manifest_path,
            )
    with pytest.raises(ValueError, match="params.json"):
        _ = recorded_params(
            variant,
            "read__side_file",
            None,
            {},
            entry=ENTRY,
            manifest=measured.ds.manifest_path,
        )
    with pytest.raises(ValueError, match="params"):
        _ = recorded_params(
            variant,
            "read__side_file",
            sidecar,
            {"unknown": 1},
            entry=ENTRY,
            manifest=measured.ds.manifest_path,
        )


def test_the_recorded_params_name_a_converter_that_cannot_read_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    variant = measured.ref.variant
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), variant)
    assert sidecar is not None

    monkeypatch.setattr(CompanionReadConverter, "version", "0.2")
    with pytest.raises(ValueError, match="A stored table survives"):
        _ = recorded_params(
            variant,
            "read__companion",
            sidecar,
            {},
            entry=ENTRY,
            manifest=measured.ds.manifest_path,
        )

    _ = TRACK_CONVERTERS.pop("read__companion")
    with pytest.raises(ValueError, match="not installed"):
        _ = recorded_params(
            variant,
            "read__companion",
            sidecar,
            {},
            entry=ENTRY,
            manifest=measured.ds.manifest_path,
        )


# --- the frame and the scratch table ---


def _watched[**P](
    function: Callable[P, pd.DataFrame], returned: list[weakref.ref[pd.DataFrame]]
) -> Callable[P, pd.DataFrame]:
    """*function*, keeping a weak reference to each frame that it returns."""

    def watched(*args: P.args, **kwargs: P.kwargs) -> pd.DataFrame:
        table = function(*args, **kwargs)
        returned.append(weakref.ref(table))
        return table

    return watched


def test_the_converted_frame_is_released_before_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    returned: list[weakref.ref[pd.DataFrame]] = []
    monkeypatch.setattr(
        CompanionReadConverter,
        "convert",
        _watched(CompanionReadConverter.convert, returned),
    )
    monkeypatch.setattr(
        entry_conversion,
        "convert_entry_table",
        _watched(entry_conversion.convert_entry_table, returned),
    )

    with measured.ref.opened():
        assert [each() is None for each in returned] == [True, True]


# --- the command of a remedy ---


@pytest.mark.parametrize(
    ("group", "stem"),
    [
        pytest.param(GROUP, "seq", id="grouped"),
        pytest.param("", "seq", id="no-group"),
        pytest.param("cage 1", "it's a seq", id="space-and-quote"),
        pytest.param(GROUP, "corrected.rev1", id="promoted-correction"),
    ],
)
def test_the_command_of_a_refusal_measures_the_entry_again(
    tmp_path: Path, group: str, stem: str
) -> None:
    raw = write_read_file(tmp_path / "ds" / "raw" / f"{stem}.rt")
    side = tmp_path / "side of the run.txt"
    _ = side.write_text("5.0", encoding="utf-8")
    measured = _convert(
        tmp_path, "read__side_file", {"side": str(side)}, raw=raw, group=group
    )
    _ = side.write_text("6.0", encoding="utf-8")

    command = _command(_refusal(measured.ref))

    assert _option(command, "--entries") == f"{group}:{stem}"
    assert _option(command, "--source-format") == "read__side_file"
    assert json.loads(_option(command, "--params")) == {"side": str(side)}
    before = conversion_count(raw)
    _ = invoke_ok([*command[1:], "--manifest", str(measured.ds.manifest_path)])

    assert conversion_count(raw) == before + 1
    assert list(read_tracks_index(measured.ds)["storage"]) == ["source"]
    again = _reference(measured.ds, "read__side_file")
    assert again.variant == measured.ref.variant
    assert read_x(again) == [7.0, 8.0, 9.0]


def test_the_command_keeps_a_frame_rate_that_was_not_filled(tmp_path: Path) -> None:
    """A dataset that gained an ``fps_default`` would fill one that is not named."""
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__timed")
    assert measured.ref.plan is not None
    measured.ds.meta["fps_default"] = 25.0
    measured.ds.save()
    plan = replace(measured.ref.plan, problem="the record is torn")

    command = _command(_refusal(replace(measured.ref, plan=plan)))

    assert json.loads(_option(command, "--params")) == {"fallback_fps": None}
    _ = invoke_ok([*command[1:], "--manifest", str(measured.ds.manifest_path)])
    assert list(read_tracks_index(measured.ds)["storage"]) == ["source"]
    again = _reference(measured.ds, "read__timed")
    assert again.variant == measured.ref.variant
    assert read_x(again) == [1.0, 2.0, 3.0]


def test_a_command_of_default_params_names_none(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__unsteady")

    assert "--params" not in _command(_refusal(measured.ref))


def test_the_command_of_a_converter_that_is_not_installed_names_every_param(
    tmp_path: Path,
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    side = tmp_path / "side.txt"
    _ = side.write_text("5.0", encoding="utf-8")
    measured = _convert(tmp_path, "read__side_file", {"side": str(side)})
    _ = TRACK_CONVERTERS.pop("read__side_file")

    command = _command(_refusal(measured.ref))

    assert json.loads(_option(command, "--params")) == {
        "side": str(side),
        "strict_schema": False,
    }


def test_the_command_of_a_converter_that_is_not_installed_keeps_a_null(
    tmp_path: Path,
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__timed")
    _ = TRACK_CONVERTERS.pop("read__timed")

    command = _command(_refusal(measured.ref))

    assert json.loads(_option(command, "--params")) == {
        "fallback_fps": None,
        "fps": None,
        "strict_schema": False,
    }


def test_the_default_remedy_of_a_plan_without_params_points_to_them(
    tmp_path: Path,
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    plan = ConversionPlan(
        "read__companion",
        "0.1",
        measured.ds.manifest_path,
        problem="the record is torn",
    )

    message = _refusal(replace(measured.ref, plan=plan))

    assert "--params" not in _command(message)
    assert f"params.json of variant {measured.ref.variant}" in message


def test_a_command_without_recorded_params_fills_in_none(tmp_path: Path) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__timed")
    plan = ConversionPlan(
        "read__timed", "0.1", measured.ds.manifest_path, problem="the record is torn"
    )

    assert "--params" not in _command(_refusal(replace(measured.ref, plan=plan)))


@pytest.mark.parametrize("reason", ["version", "not-installed", "no-command"])
def test_a_plan_with_a_remedy_ends_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), measured.ref.variant)
    problem, remedy = "its row is reached through a link", "Convert it here."
    if reason == "version":
        monkeypatch.setattr(CompanionReadConverter, "version", "0.2")
    elif reason == "not-installed":
        _ = TRACK_CONVERTERS.pop("read__companion")
    if reason != "no-command":
        with pytest.raises(RecordRefused) as raised:
            _ = recorded_params(
                measured.ref.variant,
                "read__companion",
                sidecar,
                {},
                entry=ENTRY,
                manifest=measured.ds.manifest_path,
            )
        problem, remedy = raised.value.cause, raised.value.remedy
    plan = ConversionPlan(
        "read__companion",
        "0.1",
        measured.ds.manifest_path,
        problem=problem,
        remedy=remedy,
    )

    message = _refusal(replace(measured.ref, plan=plan))

    assert message.endswith(f"(variant {measured.ref.variant}). {remedy}")


@pytest.mark.parametrize("reason", ["version", "not-installed"])
def test_a_refused_record_gives_the_message_of_the_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    side = tmp_path / "side.txt"
    _ = side.write_text("5.0", encoding="utf-8")
    measured = _convert(tmp_path, "read__side_file", {"side": str(side)})
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), measured.ref.variant)
    assert sidecar is not None
    assert measured.ref.plan is not None
    if reason == "version":
        converter = type(get_track_converter("read__side_file"))
        monkeypatch.setattr(converter, "version", "0.2")
    else:
        _ = TRACK_CONVERTERS.pop("read__side_file")
    direct = _refusal(measured.ref)

    with pytest.raises(RecordRefused) as raised:
        _ = recorded_params(
            measured.ref.variant,
            "read__side_file",
            sidecar,
            {"strict_schema": False},
            entry=ENTRY,
            manifest=measured.ds.manifest_path,
        )
    plan = replace(
        measured.ref.plan, problem=raised.value.cause, remedy=raised.value.remedy
    )

    assert _refusal(replace(measured.ref, plan=plan)) == direct
    restored: RecordRefused = pickle.loads(pickle.dumps(raised.value))
    assert (restored.cause, restored.remedy) == (
        raised.value.cause,
        raised.value.remedy,
    )


# --- errors of the steps of a read ---


@pytest.mark.parametrize("step", ["digest", "listing", "conversion", "write"])
def test_memory_that_runs_out_ends_the_read_as_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    src_format = "read__listed" if step == "listing" else "read__companion"
    measured = _convert(tmp_path, src_format)

    def exhausted(*_args: object) -> NoReturn:
        raise MemoryError

    owner, name = {
        "digest": (CompanionReadConverter, "companion_files"),
        "listing": (ListedConverter, "enumerate_sequences"),
        "conversion": (CompanionReadConverter, "convert"),
        "write": (writers, "write_parquet_atomic"),
    }[step]
    monkeypatch.setattr(owner, name, exhausted)

    with pytest.raises(MemoryError), measured.ref.opened():
        pass


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (KeyError("poseX"), "the conversion failed: KeyError: 'poseX' (variant"),
        (AssertionError(), "the conversion failed: AssertionError (variant"),
        (ValueError("It is torn."), "failed: ValueError: It is torn (variant"),
    ],
)
def test_the_cause_names_the_type_of_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, cause: str
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__companion")

    def broken(*_args: object) -> NoReturn:
        raise error

    monkeypatch.setattr(CompanionReadConverter, "convert", broken)

    assert cause in _refusal(measured.ref)


# --- a worker, and other records ---


def test_a_spawned_worker_converts_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = write_read_file(_raw_file(tmp_path), value=4.0)
    measured = _convert(tmp_path, "read__companion")
    install_read_converters(monkeypatch, tmp_path / "installed")
    before = conversion_count(raw)

    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        values = pool.submit(read_x, measured.ref).result()

    assert values == [4.0, 5.0, 6.0]
    assert conversion_count(raw) == before + 1


def test_the_params_of_a_promoted_correction_name_its_variant(tmp_path: Path) -> None:
    raw = write_read_file(tmp_path / "ds" / "raw" / "corrected.rev1.rt")
    measured = _convert(tmp_path, "read__companion", raw=raw)
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), measured.ref.variant)
    assert sidecar is not None
    assert sidecar.correction == 1

    _converter, params = recorded_params(
        measured.ref.variant,
        "read__companion",
        sidecar,
        {},
        entry=measured.ref.entry,
        manifest=measured.ds.manifest_path,
    )

    assert params.model_dump() == {"strict_schema": False}
    assert read_x(measured.ref) == [1.0, 2.0, 3.0]


def test_the_params_hold_the_frame_rate_that_the_dataset_filled(
    tmp_path: Path,
) -> None:
    _ = write_read_file(_raw_file(tmp_path))
    measured = _convert(tmp_path, "read__timed", fps_default=25.0)
    sidecar = read_tracks_variant(measured.ds.get_root("tracks"), measured.ref.variant)
    assert sidecar is not None

    _converter, params = recorded_params(
        measured.ref.variant,
        "read__timed",
        sidecar,
        {},
        entry=ENTRY,
        manifest=measured.ds.manifest_path,
    )

    assert params.model_dump()["fallback_fps"] == 25.0
    with measured.ref.opened() as path:
        pd.testing.assert_frame_equal(pd.read_parquet(path), measured.stored)


def test_an_unnamed_raw_row_is_read_under_the_group_its_file_records(
    tmp_path: Path,
) -> None:
    _ = write_read_file(_raw_file(tmp_path), group="lab")
    measured = _convert(tmp_path, "read__group_valued", unnamed=True)
    assert measured.ref.entry == ENTRY

    with measured.ref.opened() as path:
        table = pd.read_parquet(path)

    pd.testing.assert_frame_equal(table, measured.stored)
    assert list(table["X"]) == [4.0, 5.0, 6.0]
    assert set(table["group"]) == {GROUP}
