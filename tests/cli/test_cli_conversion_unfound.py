"""A conversion names what its files turned out not to hold, and exits 1.

A file that holds several sequences lists them only when it is read, so
``mosaic convert-tracks`` and ``mosaic run --kind convert-tracks`` accept a name
such a file may hold. After the conversion they report the names that are still not
held. A pipeline step and a Python caller do not.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline._utils import new_execution_id
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.pipeline.job import run_log_dir
from mosaic.core.pipeline.ops import ScopeRefused, run_op
from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
from mosaic.core.pipeline.promotion import promote_correction
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.pipeline.tracks_raw_index import load_tracks_raw_index_frame
from mosaic.core.scope import Scope
from mosaic.core.selections import save_selection
from mosaic.runlog import DroppedEntry, RunLogSnapshot, read_run
from tests.helpers import (
    MediaClip,
    calms21_dataset,
    fail_calms21_sequence,
    make_dataset,
    synthetic_dataset,
    write_calms21_npy,
    write_commit_log,
    write_media_index,
    write_trex_npz,
    write_window_spec,
)

runner = CliRunner()

PARAMS: dict[str, object] = {"source_format": "calms21_npy"}
NOTHING: dict[str, list[str]] = {"entries": [], "groups": [], "sequences": []}
BOTH = {("train", "s1"), ("train", "s2")}
COMMANDS = ["convert-tracks", "run"]


def _scan(ds: Dataset) -> Dataset:
    """Scan the files of ``raw`` as holding several sequences, with a blank group."""
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.npy"],
        src_format="calms21_npy",
        multi_sequences_per_file=True,
    )
    return ds


@pytest.fixture
def blank(tmp_path: Path) -> Dataset:
    """One file, indexed with a blank group, that holds ``train:s1`` and ``train:s2``."""
    ds = make_dataset(tmp_path / "blank")
    write_calms21_npy(
        ds.base_dir / "raw" / "data.npy", {"train": {"s1": 30, "s2": 30}}, seed=1
    )
    return _scan(ds)


def _command(ds: Dataset, command: str, *flags: str) -> Result:
    """Run either conversion command over the CalMS21 files of *ds*."""
    arguments = [command, *flags, "--manifest", str(ds.manifest_path)]
    if command == "run":
        arguments += ["--kind", "convert-tracks"]
        if "--params" not in flags:
            arguments += ["--params", json.dumps(PARAMS)]
    return runner.invoke(app, arguments)


def _tables(ds: Dataset) -> set[tuple[str, str]]:
    frame = tracks_rows(ds)
    return set(zip(frame["group"], frame["sequence"], strict=True))


def _report(result: Result, exit_code: int = 1) -> dict[str, object]:
    """The one JSON document on standard output of *result*."""
    assert result.exit_code == exit_code, result.stdout + result.stderr
    report: dict[str, object] = json.loads(result.stdout)
    return report


def _envelope(result: Result) -> ErrorEnvelope:
    assert result.exit_code == 1, result.stdout + result.stderr
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "not_found"
    return envelope


def _attempt(ds: Dataset, *flags: str) -> tuple[Result, RunLogSnapshot]:
    """Run ``mosaic run`` and return the result with the attempt's run-log."""
    execution_id = new_execution_id()
    result = _command(ds, "run", *flags, "--execution-id", execution_id, "--json")
    snapshot = read_run(run_log_dir(ds.base_dir), execution_id)
    assert snapshot is not None, result.stdout + result.stderr
    return result, snapshot


@pytest.mark.parametrize(
    ("flags", "kind", "name", "held"),
    [
        (
            ("--entries", "train:s1", "--entries", "nope:x"),
            "entries",
            "nope:x",
            {("train", "s1")},
        ),
        (("--groups", "train", "--groups", "nope"), "groups", "nope", BOTH),
        (
            ("--sequences", "s1", "--sequences", "nope"),
            "sequences",
            "nope",
            {("train", "s1")},
        ),
    ],
)
def test_convert_tracks_reports_a_name_no_file_holds(
    blank: Dataset,
    flags: tuple[str, ...],
    kind: str,
    name: str,
    held: set[tuple[str, str]],
) -> None:
    report = _report(_command(blank, "convert-tracks", *flags, "--json"))

    assert report["not_found"] == {**NOTHING, kind: [name]}
    assert report["status"] == "partial"
    assert report["converted"] == len(held)
    assert report["failed_entries"] == []
    assert report["variants"]
    assert _tables(blank) == held


def test_convert_tracks_reports_no_name_when_every_one_is_held(blank: Dataset) -> None:
    result = _command(blank, "convert-tracks", "--entries", "train:s1", "--json")

    report = _report(result, exit_code=0)

    assert report["not_found"] == NOTHING
    assert report["status"] == "ok"


@pytest.mark.parametrize("command", COMMANDS)
def test_a_group_and_a_sequence_of_another_group_are_both_held(
    tmp_path: Path, command: str
) -> None:
    """``b`` is in the file, though none of its entries is converted."""
    ds = make_dataset(tmp_path / "cross")
    write_calms21_npy(
        ds.base_dir / "raw" / "data.npy", {"a": {"s1": 30}, "b": {"s2": 30}}, seed=1
    )
    _ = _scan(ds)
    flags = ("--groups", "a", "--groups", "b", "--sequences", "s1")

    result = _command(ds, command, *flags, "--json")

    assert result.exit_code == 0, result.stdout + result.stderr
    assert _tables(ds) == {("a", "s1")}


def test_convert_tracks_names_five_missing_names_on_standard_error(
    blank: Dataset,
) -> None:
    flags = [part for index in range(7) for part in ("--entries", f"nope:x{index}")]

    result = _command(blank, "convert-tracks", "--entries", "train:s1", *flags)

    assert result.exit_code == 1
    assert "Converted 1 sequence(s): 1 written, 0 current." in result.stdout
    assert "0 failed" not in result.stdout + result.stderr
    assert "7 of the entries are not in the dataset: " in result.stderr
    assert "nope:x4 and 2 more." in result.stderr
    assert "nope:x5" not in result.stderr
    assert "Convert it first" not in result.stderr


def test_convert_tracks_with_only_missing_names_prints_its_report(
    blank: Dataset,
) -> None:
    result = _command(blank, "convert-tracks", "--entries", "nope:x", "--json")

    report = _report(result)

    assert report["status"] == "failed"
    assert report["converted"] == 0
    assert report["not_found"] == {**NOTHING, "entries": ["nope:x"]}
    assert _tables(blank) == set()


def test_convert_tracks_reports_a_missing_name_when_all_is_current(
    blank: Dataset,
) -> None:
    assert _command(blank, "convert-tracks").exit_code == 0
    flags = ("--entries", "train:s1", "--entries", "nope:x")

    report = _report(_command(blank, "convert-tracks", *flags, "--json"))

    assert report["current"] == 1
    assert report["written"] == 0
    assert report["not_found"] == {**NOTHING, "entries": ["nope:x"]}


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    ("group_from", "group"), [("filename", "train"), ("infile", "a")]
)
def test_a_missing_sequence_is_reported_under_each_group_policy(
    tmp_path: Path, command: str, group_from: str, group: str
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 30, "s2": 30}}}, seed=1
    )
    params = json.dumps({**PARAMS, "group_from": group_from})
    policy = ("--params", params) if command == "run" else ("--group-from", group_from)
    flags = ("--entries", f"{group}:s1", "--entries", f"{group}:nope")

    result = _command(ds, command, *policy, *flags, "--json")

    if command == "run":
        assert _envelope(result).detail == {"entries": [f"{group}:nope"]}
    else:
        assert _report(result)["not_found"] == {
            **NOTHING,
            "entries": [f"{group}:nope"],
        }
    assert _tables(ds) == {(group, "s1")}


def test_convert_tracks_reports_a_missing_name_of_one_source_format(
    blank: Dataset,
) -> None:
    flags = ("--entries", "train:s1", "--entries", "nope:x")

    result = _command(
        blank, "convert-tracks", *flags, "--source-format", "calms21_npy", "--json"
    )

    assert _report(result)["not_found"] == {**NOTHING, "entries": ["nope:x"]}


@pytest.mark.parametrize(
    "flags",
    [
        ("--entries", "train:s1", "--entries", "nope:x"),
        ("--scope", '{"entries": [["train", "s1"], ["nope", "x"]]}'),
    ],
)
def test_a_conversion_run_fails_over_a_name_no_file_holds(
    blank: Dataset, flags: tuple[str, ...]
) -> None:
    result, snapshot = _attempt(blank, *flags)

    envelope = _envelope(result)
    assert envelope.detail == {"entries": ["nope:x"]}
    assert "nope:x" in envelope.message
    assert "nope:x" in result.stderr
    assert snapshot["status"] == "failed"
    assert "UnknownScopeNames" in snapshot["error_json"]
    assert snapshot["entries_written"] == 1
    assert not snapshot["cache_hit"]
    assert _tables(blank) == {("train", "s1")}


@pytest.mark.parametrize(
    ("flags", "kind"),
    [
        (("--groups", "train", "--groups", "nope"), "groups"),
        (("--sequences", "s1", "--sequences", "nope"), "sequences"),
    ],
)
def test_a_conversion_run_reports_a_missing_group_or_sequence(
    blank: Dataset, flags: tuple[str, ...], kind: str
) -> None:
    result = _command(blank, "run", *flags, "--json")

    assert _envelope(result).detail == {kind: ["nope"]}


def test_a_conversion_run_without_json_says_what_it_did_not_find(
    blank: Dataset,
) -> None:
    result = _command(blank, "run", "--entries", "train:s1", "--entries", "nope:x")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "nope:x" in result.stderr


def test_a_conversion_run_with_only_missing_names_fails_as_not_found(
    blank: Dataset,
) -> None:
    result, snapshot = _attempt(blank, "--entries", "nope:x")

    assert _envelope(result).detail == {"entries": ["nope:x"]}
    assert snapshot["status"] == "failed"
    assert "UnknownScopeNames" in snapshot["error_json"]


def test_a_corrected_rerun_finds_the_tables_current(blank: Dataset) -> None:
    flags = ("--entries", "train:s1", "--entries", "nope:x")
    assert _command(blank, "run", *flags).exit_code == 1

    result, snapshot = _attempt(blank, "--entries", "train:s1")

    assert result.exit_code == 0, result.stderr
    assert snapshot["cache_hit"]


def test_a_conversion_run_in_attempt_mode_holds_what_it_converted(
    blank: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index has no row of the table until the batch is committed."""
    monkeypatch.setenv("MOSAIC_ROWS_BATCH", "b-1")

    result = _command(blank, "run", "--entries", "train:s1")

    assert result.exit_code == 0, result.stdout + result.stderr


@pytest.mark.parametrize("command", COMMANDS)
def test_a_selection_is_named_with_what_it_holds_no_more(
    blank: Dataset, command: str
) -> None:
    clips = [
        MediaClip(group="train", sequence="s1", filename="s1.mp4"),
        MediaClip(group="nope", sequence="gone", filename="g.mp4"),
    ]
    write_media_index(blank, clips)
    _ = save_selection(blank, "day1", [("train", "s1"), ("nope", "gone")])
    write_media_index(blank, [])

    result = _command(blank, command, "--entries", "@day1", "--json")

    assert result.exit_code == 1, result.stdout + result.stderr
    assert "Selection 'day1': 1 of the entries" in result.stderr
    assert "nope:gone" in result.stderr


@pytest.mark.parametrize("command", COMMANDS)
def test_a_failed_sequence_is_not_reported_as_missing(
    blank: Dataset, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    fail_calms21_sequence(monkeypatch, "s2")
    flags = ("--entries", "train:s1", "--entries", "train:s2")

    report = _report(_command(blank, command, *flags, "--json"), exit_code=0)

    assert report["status"] == "partial"
    if command == "convert-tracks":
        assert report["not_found"] == NOTHING


def test_a_missing_name_is_reported_beside_a_run_that_converted_nothing(
    blank: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_calms21_sequence(monkeypatch, "s1")
    flags = ("--entries", "train:s1", "--entries", "nope:x")

    report = _report(_command(blank, "convert-tracks", *flags, "--json"))
    result, snapshot = _attempt(blank, *flags)

    assert report["status"] == "failed"
    assert report["failed"] == 1
    assert report["not_found"] == {**NOTHING, "entries": ["nope:x"]}
    # convert-tracks records no attempt, so it has no run-log to name.
    said = _command(blank, "convert-tracks", *flags).stderr
    assert "nope:x" in said
    assert "run-log" not in said
    assert "failed to convert, and the run-log names each" in _envelope(result).message
    assert snapshot["status"] == "failed"
    assert snapshot["entries_failed"] == 1


@pytest.mark.parametrize("command", COMMANDS)
def test_a_name_an_unreadable_file_could_hold_is_not_reported(
    blank: Dataset, command: str
) -> None:
    """A file with a blank group may hold any name."""
    _ = (blank.base_dir / "raw" / "bad.npy").write_bytes(b"not an array")
    _ = _scan(blank)
    flags = ("--entries", "train:s1", "--entries", "nope:x")

    report = _report(_command(blank, command, *flags, "--json"), exit_code=0)

    assert report["status"] == "partial"
    if command == "convert-tracks":
        assert report["not_found"] == NOTHING


@pytest.mark.parametrize("command", COMMANDS)
def test_a_name_no_unreadable_file_could_hold_is_reported(
    tmp_path: Path, command: str
) -> None:
    """Under the file names' groups, ``test.npy`` cannot hold an entry of ``train``."""
    pairs = {"train": {"a": {"s1": 30}}, "test": {"a": {"s9": 30}}}
    ds = calms21_dataset(tmp_path / "ds", pairs, seed=1)
    _ = (ds.base_dir / "raw" / "test.npy").write_bytes(b"not an array")
    flags = ("--entries", "train:s1", "--entries", "train:nope", "--entries", "test:s9")

    result = _command(ds, command, *flags, "--json")

    if command == "run":
        assert _envelope(result).detail == {"entries": ["train:nope"]}
    else:
        report = _report(result)
        assert report["not_found"] == {**NOTHING, "entries": ["train:nope"]}
        assert report["failed"] == 1


@pytest.mark.parametrize("command", COMMANDS)
def test_a_name_that_only_another_format_may_hold_is_not_called_absent(
    blank: Dataset, command: str
) -> None:
    """The window file holds ``win:w1`` and ``win:w2``, and is not read."""
    spec = write_window_spec(
        blank.base_dir / "raw2" / "w.toml",
        source=blank.base_dir / "source" / "dataset.yaml",
        tracks_run_id="0.1-0000000000",
        windows=[{"sequence": "s", "as_group": "win", "as_sequence": "w1"}]
        + [{"sequence": "s", "as_group": "win", "as_sequence": "w2"}],
    )
    _ = blank.index_tracks_raw(
        [spec.parent],
        patterns=["*.toml"],
        src_format="window_mosaic_v1",
        multi_sequences_per_file=True,
    )
    only = () if command == "run" else ("--source-format", "calms21_npy")
    flags = ("--entries", "train:s1", "--entries", "win:w1")

    result = _command(blank, command, *only, *flags, "--json")

    assert result.exit_code == 1, result.stdout + result.stderr
    assert (
        "1 of the entries were not found by the conversion of format calms21_npy: "
        "win:w1. It did not read 1 scanned tracks file (w.toml) of another format"
    ) in result.stderr
    assert "not in the dataset" not in result.stderr
    assert _tables(blank) == {("train", "s1")}


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    ("converted", "missing"),
    [(("w1",), "win:w2"), (("w1", "w2"), "nope:x")],
    ids=["converted in part", "converted whole"],
)
def test_a_converted_file_of_another_format_does_not_make_a_name_absent(
    blank: Dataset,
    tmp_path: Path,
    command: str,
    converted: tuple[str, ...],
    missing: str,
) -> None:
    """A table from a file does not say that the file's other entries are listed."""
    source = synthetic_dataset(tmp_path / "source", ["a"])
    assert source.convert_all_tracks().failed == 0
    spec = write_window_spec(
        blank.base_dir / "raw2" / "w.toml",
        source=source.manifest_path,
        tracks_run_id=source.track_conversion_variant("synthetic"),
        windows=[{"sequence": "a", "as_group": "win", "as_sequence": "w1"}]
        + [{"sequence": "a", "as_group": "win", "as_sequence": "w2"}],
    )
    _ = blank.index_tracks_raw(
        [spec.parent],
        patterns=["*.toml"],
        src_format="window_mosaic_v1",
        multi_sequences_per_file=True,
    )
    window_flags = ["--source-format", "window_mosaic_v1"]
    window_flags += ["--params", json.dumps({"carries_tracklets": True})]
    for sequence in converted:
        window_flags += ["--entries", f"win:{sequence}"]
    windows = _command(blank, "convert-tracks", *window_flags)
    assert windows.exit_code == 0, windows.stdout + windows.stderr
    only = () if command == "run" else ("--source-format", "calms21_npy")
    flags = ("--entries", "train:s1", "--entries", missing)

    result = _command(blank, command, *only, *flags, "--json")

    assert result.exit_code == 1, result.stdout + result.stderr
    assert (
        "1 of the entries were not found by the conversion of format calms21_npy: "
        f"{missing}. It did not read 1 scanned tracks file (w.toml) of another "
        "format, which names no sequence before conversion. Entries of that file "
        "that are not converted yet are not listed."
    ) in result.stderr
    assert "not in the dataset" not in result.stderr
    assert _tables(blank) == {("train", "s1")} | {("win", name) for name in converted}


@pytest.mark.parametrize("command", COMMANDS)
def test_a_failed_sequence_is_held_under_the_runs_group_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Under ``infile`` the file's own group holds it, not the file's name."""
    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 30, "s2": 30}}}, seed=1
    )
    fail_calms21_sequence(monkeypatch, "s2")
    params = json.dumps({**PARAMS, "group_from": "infile"})
    policy = ("--params", params) if command == "run" else ("--group-from", "infile")
    flags = ("--entries", "a:s1", "--entries", "a:s2", "--entries", "a:nope")

    result = _command(ds, command, *policy, *flags, "--json")

    if command == "run":
        assert _envelope(result).detail == {"entries": ["a:nope"]}
    else:
        assert _report(result)["not_found"] == {**NOTHING, "entries": ["a:nope"]}


def test_a_conversion_run_holds_the_entry_a_parents_commit_dropped(
    blank: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run reports it as dropped, so it is not also missing."""
    _ = write_commit_log(
        blank.base_dir,
        "b-1",
        "started",
        "committed",
        "finished",
        dropped=[DroppedEntry("tracks/index.csv", "", ("nope", "x"))],
    )
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "b-1")

    result = _command(blank, "run", "--entries", "train:s1", "--entries", "nope:x")

    assert result.exit_code == 0, result.stdout + result.stderr
    assert _tables(blank) == {("train", "s1")}


def _promoted(ds: Dataset) -> None:
    """Promote a TRex correction of the entry ``C:corr``."""
    correction = ds.base_dir / "fix" / "corr_fish0.npz"
    write_trex_npz(correction)
    assert promote_correction(
        ds, "C", "corr", correction, src_format="trex_npz", apply=True
    ).applied


def _of_the_correction(command: str) -> tuple[str, str]:
    params = json.dumps({"source_format": "trex_npz"})
    return ("--params", params) if command == "run" else ("--source-format", "trex_npz")


@pytest.mark.parametrize("command", COMMANDS)
def test_an_entry_that_a_correction_names_is_held(blank: Dataset, command: str) -> None:
    _promoted(blank)
    flags = ("--entries", "C:corr", "--entries", "nope:x")

    result = _command(blank, command, *_of_the_correction(command), *flags, "--json")

    assert result.exit_code == 1, result.stdout + result.stderr
    assert "1 of the entries are not in the dataset: nope:x." in result.stderr


@pytest.mark.parametrize("command", COMMANDS)
def test_a_correction_that_fails_to_convert_is_not_reported_as_missing(
    blank: Dataset, command: str
) -> None:
    """The tracks index then holds no row of the corrected entry."""
    _promoted(blank)
    rows = load_tracks_raw_index_frame(
        blank.get_root("tracks_raw") / "index.csv"
    ).query("src_format == 'trex_npz'")
    for stored in rows["abs_path"]:
        _ = blank.resolve_path(str(stored)).write_bytes(b"not an archive")
    flags = ("--entries", "C:corr")

    result = _command(blank, command, *_of_the_correction(command), *flags, "--json")

    assert result.exit_code == 1, result.stdout + result.stderr
    assert "of the entries" not in result.stdout + result.stderr
    assert _tables(blank) == set()


def test_a_python_run_of_the_op_checks_no_name(blank: Dataset) -> None:
    scope = Scope(entries=[("train", "s1"), ("nope", "x")])

    assert run_op(blank, "convert-tracks", PARAMS, scope=scope)
    assert _tables(blank) == {("train", "s1")}
    with pytest.raises(ScopeRefused):
        _ = run_op(blank, "convert-tracks", PARAMS, scope=Scope(entries=[("n", "x")]))


def test_a_pipeline_step_checks_no_name(blank: Dataset) -> None:
    convert = {
        "id": "convert",
        "type": "op",
        "kind": "convert-tracks",
        "params": PARAMS,
    }
    speed = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "convert"},
    }
    recipe = {"schema_version": 1, "name": "from-raw", "steps": [convert, speed]}

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--recipe",
            json.dumps(recipe),
            "--entry",
            "train:s1",
            "--entry",
            "nope:x",
            "--manifest",
            str(blank.manifest_path),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.stdout + result.stderr
    assert "not_found" not in result.stdout
    assert any(blank.get_root("features").rglob("*.parquet"))
