"""``mosaic convert-tracks`` and ``mosaic convert-labels`` report what they did."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
import mosaic.core.pipeline.parallelism as parallelism
from mosaic.core.dataset import ConversionOutcome, Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.parallelism import ParallelSettings
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.selections import save_selection
from tests.helpers import (
    MediaClip,
    copy_dataset,
    calms21_dataset,
    fail_calms21_sequence,
    failed_entries,
    invoke_json,
    invoke_ok,
    registered_read_converters,
    scanned_read_dataset,
    make_dataset,
    read_raw_file,
    tracks_index_rows,
    tree_bytes,
    write_calms21_npy,
    write_media_index,
    write_read_file,
    write_trex_npz,
)


def test_convert_labels_json_reports_variant_and_counts(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    planned = ds.label_conversion_variant("behavior", "calms21_npy")

    payload = invoke_json(
        [
            "convert-labels",
            "-m",
            str(ds.manifest_path),
            "--source-format",
            "calms21_npy",
            "--json",
        ]
    )

    assert payload == {
        "status": "ok",
        "variant": planned,
        "written": 2,
        "skipped": 0,
        "reconverted": 0,
        "unchecked": 0,
        "failed": 0,
        "failed_entries": [],
    }


def test_convert_tracks_json_reports_variants(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    planned = ds.track_conversion_variant("calms21_npy")

    payload = invoke_json(
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--source-format",
            "calms21_npy",
            "--json",
        ]
    )

    assert payload == {
        "status": "ok",
        "converted": 1,
        "written": 1,
        "current": 0,
        "failed": 0,
        "failed_entries": [],
        "variants": [planned],
        "not_found": {"entries": [], "groups": [], "sequences": []},
    }


def test_convert_tracks_names_the_written_and_the_current_entries(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    args = ["convert-tracks", "-m", str(ds.manifest_path), "--source-format"]
    args.append("calms21_npy")
    first = CliRunner().invoke(app, args)
    assert first.stdout.strip() == "Converted 1 sequence(s): 1 written, 0 current."
    raw = ds.base_dir / "raw"
    write_calms21_npy(raw / "test.npy", {"a": {"s2": 4}})
    ds.scan_tracks()

    second = CliRunner().invoke(app, [*args, "--json"])

    payload = json.loads(second.stdout)
    assert (payload["converted"], payload["written"], payload["current"]) == (2, 1, 1)
    text = CliRunner().invoke(app, args)
    assert text.stdout.strip() == "Converted 2 sequence(s): 0 written, 2 current."


def _trex_dataset(
    tmp_path: Path, good: tuple[str, ...], bad: tuple[str, ...]
) -> Dataset:
    """A dataset indexing a TRex file for each name, the *bad* ones unreadable."""
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    for name in good:
        write_trex_npz(raw / f"{name}_fish0.npz")
    for name in bad:
        raw.mkdir(parents=True, exist_ok=True)
        _ = (raw / f"{name}_fish0.npz").write_bytes(b"not an npz")
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    return ds


def test_convert_tracks_fails_when_every_entry_fails(tmp_path: Path) -> None:
    ds = _trex_dataset(tmp_path, good=(), bad=("a", "b"))

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--json"]
    )

    assert result.exit_code != 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert (payload["converted"], payload["failed"]) == (0, 2)


def test_convert_tracks_reports_partial_and_exits_zero_when_some_entries_convert(
    tmp_path: Path,
) -> None:
    ds = _trex_dataset(tmp_path, good=("good",), bad=("bad",))

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--json"]
    )

    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert (payload["converted"], payload["failed"]) == (1, 1)
    (failure,) = payload["failed_entries"]
    assert failure["key"] == make_entry_key("", "bad")
    assert failure["source"] == str(ds.base_dir / "raw" / "bad_fish0.npz")
    assert failure["entry"] == {"group": "", "sequence": "bad"}
    assert failure["error"]


def test_a_failed_conversion_says_so_in_text_and_exits_non_zero(
    tmp_path: Path,
) -> None:
    ds = _trex_dataset(tmp_path, good=(), bad=("a",))

    result = CliRunner().invoke(app, ["convert-tracks", "-m", str(ds.manifest_path)])

    assert result.exit_code != 0
    assert "failed" in result.stderr


def test_convert_tracks_reports_partial_when_a_sequence_of_a_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4, "s3": 4}}})
    fail_calms21_sequence(monkeypatch, "s2")

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--json"]
    )

    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert (payload["converted"], payload["failed"]) == (2, 1)
    (failure,) = payload["failed_entries"]
    assert failure["key"] == "train__s2"
    assert failure["entry"] == {"group": "train", "sequence": "s2"}
    assert "sequence s2 cannot be converted" in failure["error"]


def test_convert_tracks_names_each_failed_file_in_raw_index_order(
    tmp_path: Path,
) -> None:
    ds = _trex_dataset(tmp_path, good=("good",), bad=("b", "a"))

    payload = invoke_json(["convert-tracks", "-m", str(ds.manifest_path), "--json"])

    failures = failed_entries(payload)
    assert payload["failed"] == len(failures) == 2
    named = [Path(str(failure["source"])).name for failure in failures]
    order = [Path(row["abs_path"]).name for row in ds.read_tracks_raw_index()]
    assert sorted(named) == ["a_fish0.npz", "b_fish0.npz"]
    assert named == sorted(named, key=order.index)
    assert sorted(str(failure["key"]) for failure in failures) == [
        make_entry_key("", "a"),
        make_entry_key("", "b"),
    ]


class _Stopped(Exception):
    """Ends the conversion at its call, after the arguments are seen."""


def _stop_at_conversion(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace the conversion with one that records its keyword arguments and stops."""
    seen: dict[str, object] = {}

    def convert_all_tracks(
        self: Dataset, *_args: object, **kwargs: object
    ) -> ConversionOutcome:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(Dataset, "convert_all_tracks", convert_all_tracks)
    return seen


def test_convert_tracks_hands_its_worker_flags_to_the_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    seen = _stop_at_conversion(monkeypatch)
    monkeypatch.setattr(parallelism, "host_cpus", lambda: 8)

    _ = CliRunner().invoke(
        app,
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--workers",
            "4",
            "--parallel-mode",
            "process",
            "--min-free-memory-fraction",
            "0.2",
            "--admission-margin",
            "1.5",
        ],
    )

    assert seen["parallel"] == ParallelSettings(
        workers=4,
        mode="process",
        min_free_memory_fraction=0.2,
        admission_margin=1.5,
    )


def test_convert_tracks_without_worker_flags_converts_in_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    seen = _stop_at_conversion(monkeypatch)

    _ = CliRunner().invoke(app, ["convert-tracks", "-m", str(ds.manifest_path)])

    assert seen["parallel"] == ParallelSettings()


def test_convert_tracks_with_one_worker_refuses_a_parallel_knob(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})

    result = CliRunner().invoke(
        app,
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--workers",
            "1",
            "--parallel-mode",
            "process",
        ],
    )

    assert result.exit_code == 1
    assert "more than one worker" in result.stderr


def test_convert_tracks_with_workers_writes_what_one_worker_writes(
    tmp_path: Path,
) -> None:
    files = {f"g{index}": {"a": {"s1": 4, "s2": 3}} for index in range(6)}
    base = calms21_dataset(tmp_path / "base", files)
    alone = copy_dataset(base, tmp_path / "alone")
    together = copy_dataset(base, tmp_path / "together")
    command = ["convert-tracks", "--source-format", "calms21_npy", "--json"]

    first = invoke_json([*command, "-m", str(alone.manifest_path)])
    second = invoke_json(
        [
            *command,
            "-m",
            str(together.manifest_path),
            "--workers",
            "4",
            "--parallel-mode",
            "thread",
        ]
    )

    assert second == first
    assert tracks_index_rows(together) == tracks_index_rows(alone)
    assert tree_bytes(together.get_root("tracks")) == tree_bytes(
        alone.get_root("tracks")
    )


# --- the scope options ------------------------------------------------------


def _scoped_dataset(tmp_path: Path) -> Dataset:
    """Three entries in two groups: ``train`` holds s1 and s2, ``test`` holds s3."""
    return calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}, "test": {"a": {"s3": 4}}}
    )


def _converted_entries(ds: Dataset) -> list[tuple[str, str]]:
    index = read_tracks_index(ds)
    return sorted(zip(index["group"], index["sequence"], strict=True))


def test_convert_tracks_entries_converts_only_the_entries_it_names(
    tmp_path: Path,
) -> None:
    ds = _scoped_dataset(tmp_path)

    payload = invoke_json(
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--entries",
            "train:s2",
            "--entries",
            "test:s3",
            "--json",
        ]
    )

    assert payload["status"] == "ok"
    assert payload["converted"] == 2
    assert _converted_entries(ds) == [("test", "s3"), ("train", "s2")]


def test_convert_tracks_groups_converts_every_entry_of_the_group(
    tmp_path: Path,
) -> None:
    ds = _scoped_dataset(tmp_path)

    payload = invoke_json(
        ["convert-tracks", "-m", str(ds.manifest_path), "--groups", "train", "--json"]
    )

    assert payload["converted"] == 2
    assert _converted_entries(ds) == [("train", "s1"), ("train", "s2")]


def test_convert_tracks_sequences_converts_the_sequence_of_every_group(
    tmp_path: Path,
) -> None:
    ds = _scoped_dataset(tmp_path)

    payload = invoke_json(
        ["convert-tracks", "-m", str(ds.manifest_path), "--sequences", "s3", "--json"]
    )

    assert payload["converted"] == 1
    assert _converted_entries(ds) == [("test", "s3")]


def test_convert_tracks_takes_a_saved_selection(tmp_path: Path) -> None:
    """A selection holds converted entries only, so the run overwrites what it names."""
    ds = _scoped_dataset(tmp_path)
    assert ds.convert_all_tracks().converted == 3
    _ = save_selection(ds, "pair", [("train", "s1"), ("test", "s3")])

    payload = invoke_json(
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--entries",
            "@pair",
            "--overwrite",
            "--json",
        ]
    )

    assert (payload["converted"], payload["written"]) == (2, 2)


@pytest.mark.parametrize(
    ("scope", "said"),
    [
        # The files name no sequence, so either may hold the name until read.
        (["--entries", "train:nope"], "not in the dataset: train:nope."),
        (["--sequences", "nope"], "not in the dataset: nope."),
        (["--groups", "test", "--sequences", "s1"], "names no entry"),
    ],
    ids=["entries", "sequences", "cross-product"],
)
def test_convert_tracks_refuses_a_selection_that_names_no_raw_row(
    tmp_path: Path, scope: list[str], said: str
) -> None:
    ds = _scoped_dataset(tmp_path)

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), *scope]
    )

    assert result.exit_code != 0
    assert said in result.stderr
    assert not (ds.get_root("tracks") / "index.csv").exists()


def test_convert_tracks_json_reports_a_selection_of_no_raw_row_as_an_envelope(
    tmp_path: Path,
) -> None:
    ds = _scoped_dataset(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--groups",
            "test",
            "--sequences",
            "s1",
            "--json",
        ],
    )

    assert result.exit_code == 1
    envelope = json.loads(result.stdout)
    assert envelope["kind"] == "invalid"
    assert "The scope names no entry" in envelope["message"]
    assert "--entries" in envelope["message"]
    assert "--scope" not in envelope["message"]


def test_convert_tracks_refuses_an_unknown_saved_selection(tmp_path: Path) -> None:
    ds = _scoped_dataset(tmp_path)

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--entries", "@missing"]
    )

    assert result.exit_code != 0
    assert "missing" in result.stderr


def test_a_scoped_conversion_does_not_call_the_entries_it_left_out_superseded(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}})
    base = ["convert-tracks", "-m", str(ds.manifest_path)]
    _ = invoke_json([*base, "--json"])
    write_calms21_npy(ds.base_dir / "raw" / "train.npy", {"a": {"s1": 4}})
    _ = ds.scan_tracks()

    scoped = CliRunner().invoke(app, [*base, "--entries", "train:s1"])
    whole = CliRunner().invoke(app, base)

    assert "claimed by no current raw source" not in scoped.stderr
    assert "claimed by no current raw source" in whole.stderr


def test_convert_tracks_reports_partial_for_an_entry_past_its_frame_bound(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.meta["fps_default"] = 30.0
    clips = [
        MediaClip(sequence=name, filename=f"{name}.mp4", frame_count=6)
        for name in ("fits", "toolong")
    ]
    write_media_index(ds, clips)
    raw = ds.base_dir / "raw"
    write_trex_npz(raw / "fits_fish0.npz", n=6)
    write_trex_npz(raw / "toolong_fish0.npz", n=12)
    _ = ds.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--json"]
    )

    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert (payload["converted"], payload["failed"]) == (1, 1)
    (failure,) = payload["failed_entries"]
    assert failure["entry"] == {"group": "", "sequence": "toolong"}
    assert "recorded 6 frames" in failure["error"]
    assert _converted_entries(ds) == [("", "fits")]


# --- the storage of the tables -----------------------------------------------------


def _storages(ds: Dataset) -> list[str]:
    return sorted(str(cell) for cell in read_tracks_index(ds)["storage"])


def _convert(ds: Dataset, *flags: str) -> dict[str, object]:
    return invoke_json(
        ["convert-tracks", "-m", str(ds.manifest_path), *flags, "--json"]
    )


def test_convert_tracks_keeps_the_storage_asked_and_then_the_rows_own(
    tmp_path: Path,
) -> None:
    with registered_read_converters():
        ds = scanned_read_dataset(tmp_path / "ds", ("s1", "s2"))
        tracks = ds.get_root("tracks")

        payload = _convert(ds, "--store", "source")

        assert payload["written"] == 2
        assert _storages(ds) == ["source", "source"]
        assert not list(tracks.rglob("*.parquet"))
        assert _convert(ds)["current"] == 2
        assert _storages(ds) == ["source", "source"]

        assert _convert(ds, "--store", "table")["written"] == 2

        assert _storages(ds) == ["", ""]
        assert len(list(tracks.rglob("*.parquet"))) == 2
        assert _convert(ds, "--store", "source")["current"] == 2
        assert _storages(ds) == ["", ""]


def test_convert_tracks_refuses_another_storage(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})

    result = CliRunner().invoke(
        app, ["convert-tracks", "-m", str(ds.manifest_path), "--store", "sauce"]
    )

    assert result.exit_code != 0
    assert "'sauce'" in result.stderr
    assert not tracks_index_rows(ds)


def test_run_of_the_conversion_takes_the_storage_from_its_params(
    tmp_path: Path,
) -> None:
    with registered_read_converters():
        ds = scanned_read_dataset(tmp_path / "ds", ("s1", "s2"))
        params = {"source_format": "read__companion", "store": "source"}

        _ = invoke_ok(
            [
                "run",
                "--manifest",
                str(ds.manifest_path),
                "--kind",
                "convert-tracks",
                "--params",
                json.dumps(params),
            ]
        )

        assert _storages(ds) == ["source", "source"]
        assert not list(ds.get_root("tracks").rglob("*.parquet"))


REMEDY = (
    "Convert with `--store table` for mosaic convert-tracks, "
    'store="table" in Python, or store: "table" in the params of a recipe step.'
)
"""What a refusal of a conversion that keeps no table says to do."""


def _one_file_of_two_sequences(root: Path) -> Dataset:
    ds = make_dataset(root.resolve())
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("s1", "s2"))
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format="read__listed",
        group_from_path=lambda _path: "g",
        multi_sequences_per_file=True,
    )
    return ds


def _one_file_per_sequence(root: Path) -> Dataset:
    return scanned_read_dataset(root, ("s1",))


@pytest.mark.parametrize(
    ("build", "flags"),
    [
        (_one_file_per_sequence, ["--store", "source", "--merge-per-sequence"]),
        (_one_file_of_two_sequences, ["--store", "source"]),
    ],
    ids=["merge", "several sequences"],
)
def test_convert_tracks_names_its_option_where_it_refuses_to_keep_no_table(
    tmp_path: Path, build: Callable[[Path], Dataset], flags: list[str]
) -> None:
    with registered_read_converters():
        ds = build(tmp_path / "ds")

        result = CliRunner().invoke(
            app, ["convert-tracks", "-m", str(ds.manifest_path), *flags]
        )

        assert result.exit_code == 1
        assert REMEDY in result.stderr
