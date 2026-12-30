"""``mosaic clocks build`` and ``mosaic clocks report``.

The stores are directory stores written by hand, and the videos are stubs with
full facts in the media index. Nothing here needs ffmpeg.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.clock_index import ClockMissing
from tests.helpers import (
    originals_index_path,
    add_track_sequences,
    add_videos,
    assert_tree_unchanged,
    clock_dataset,
    clock_files,
    clock_rows,
    declare_source,
    frame_times,
    frametimes_views,
    invoke_json,
    invoke_ok,
    make_dataset,
    rate_views,
    stores_dir,
    tree_snapshot,
    view_clip,
    views_dir,
    write_clocked_store,
    write_store_chunk,
    write_view_frametimes,
)

_OBJECTS = TypeAdapter(list[dict[str, object]])
_UNCLOCKED = "no clock source, or not built since it was declared"
_EMPTY_BUILD: dict[str, list[object]] = {
    "built": [],
    "unchanged": [],
    "dropped": [],
    "undeclared": [],
    "failed": [],
    "notes": [],
    "unused_declarations": [],
}
_DECREASING = [0, 1, 2, 3, 4, 3, 6, 7, 8, 9]


def _clocks(ds: Dataset, verb: str, *arguments: str) -> list[str]:
    return ["clocks", verb, "-m", str(ds.manifest_path), *arguments]


def _run(command: list[str]) -> Result:
    return CliRunner().invoke(app, command)


def _entry(sequence: str) -> dict[str, object]:
    return {"group": "", "sequence": sequence}


def _stores(
    folder: Path,
    recording: str,
    serials: Sequence[str] = ("A", "B"),
    numbers: Sequence[int] | None = None,
) -> None:
    for serial in serials:
        _ = write_clocked_store(
            folder, serial, frame_times(10), numbers, recording=recording
        )


def _report(ds: Dataset, *arguments: str) -> list[dict[str, object]]:
    payload = invoke_json(_clocks(ds, "report", *arguments, "--json"))
    assert list(payload) == ["entries"]
    return _OBJECTS.validate_python(payload["entries"])


def _one_entry(ds: Dataset, *arguments: str) -> dict[str, object]:
    (entry,) = _report(ds, *arguments)
    return entry


def _listed(entry: dict[str, object], key: str) -> list[dict[str, object]]:
    return _OBJECTS.validate_python(entry[key])


def _refusal(entry: dict[str, object]) -> str:
    refusal = TypeAdapter(dict[str, str]).validate_python(entry["refusal"])
    assert sorted(refusal) == ["message", "reason"]
    assert refusal["reason"] == "clock_missing"
    for key in ("cameras", "without_clock", "pairs", "notes"):
        assert entry[key] == []
    return refusal["message"]


# --- build ------------------------------------------------------------------------


def test_build_of_an_entry_leaves_the_other_entries(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _stores(folder, "one")
    _stores(folder, "two")
    _stores(folder, "solo", ("A",))
    ds.index_media([folder])

    every = invoke_json(_clocks(ds, "build", "--json"))

    assert every == {**_EMPTY_BUILD, "built": [_entry("one"), _entry("two")]}
    assert sorted(clock_rows(ds)) == [
        ("one", "A"),
        ("one", "B"),
        ("two", "A"),
        ("two", "B"),
    ]
    before = clock_files(ds)
    for recording in ("one", "two"):
        write_store_chunk(
            folder / f"{recording}.A", 1, frame_times(5, start=0.6), range(5, 10)
        )

    one = invoke_json(_clocks(ds, "build", "--entry", ":one", "--json"))

    assert one == {**_EMPTY_BUILD, "built": [_entry("one")]}
    after = clock_files(ds)
    assert after["one/A.parquet"] != before["one/A.parquet"]
    assert after["two/A.parquet"] == before["two/A.parquet"]

    solo = invoke_ok(_clocks(ds, "build", "--entry", "solo"))

    assert "clocks: 1 built, 0 unchanged, 0 dropped, 0 undeclared, 0 failed" in (
        solo.stdout
    )
    assert ("solo", "A") in clock_rows(ds)


def test_build_of_a_group_names_no_entry(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("x", group="g"), view_clip("y", group="g"))

    payload = invoke_json(_clocks(ds, "build", "--group", "g", "--json"))

    assert payload["undeclared"] == [
        {"group": "g", "sequence": "rec", "cameras": ["x", "y"]}
    ]


def _three_entries(tmp_path: Path) -> Dataset:
    """Entries ``videos`` (undeclared), ``rec`` (a store beside a video) and ``good``."""
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _stores(folder, "rec", ("A",))
    _stores(folder, "good")
    declare_source(ds, folder)
    ds.index_media([folder])
    add_videos(
        ds,
        view_clip("x", sequence="videos"),
        view_clip("y", sequence="videos"),
        view_clip("v"),
    )
    return ds


def test_a_named_entry_without_a_clock_source_exits_one(tmp_path: Path) -> None:
    ds = _three_entries(tmp_path)
    command = _clocks(ds, "build", "--entry", "videos", "--entry", "good")

    for arguments in ([], ["--json"]):
        result = _run([*command, *arguments])

        assert result.exit_code == 1
        assert "'videos'" in result.stderr
        assert "Declare a `clock`" in result.stderr
    assert sorted(clock_rows(ds)) == [("good", "A"), ("good", "B")]


def test_a_named_entry_that_no_media_row_lists_exits_one(tmp_path: Path) -> None:
    ds = _three_entries(tmp_path)

    result = _run(_clocks(ds, "build", "--entry", "nowhere"))

    assert result.exit_code == 1
    assert "'nowhere'" in result.stderr


def test_a_store_beside_an_undeclared_video_is_listed(tmp_path: Path) -> None:
    ds = _three_entries(tmp_path)

    result = invoke_ok(_clocks(ds, "build", "--entry", "rec"))

    assert "1 built" in result.stdout
    assert "1 undeclared" in result.stdout
    assert "camera 'v'" in result.stderr


def test_build_without_a_selector_exits_one_only_for_a_failure(
    tmp_path: Path,
) -> None:
    ds = _three_entries(tmp_path)
    assert _run(_clocks(ds, "build")).exit_code == 0
    folder = stores_dir(tmp_path)
    _stores(folder, "bad", ("A",))
    _stores(folder, "bad", ("B",), _DECREASING)
    ds.index_media([folder])
    add_videos(
        ds,
        view_clip("x", sequence="videos"),
        view_clip("y", sequence="videos"),
        view_clip("v"),
    )

    plain = _run(_clocks(ds, "build"))
    result = _run(_clocks(ds, "build", "--json"))

    assert plain.exit_code == result.exit_code == 1
    assert "1 failed" in plain.stdout
    assert "'bad'" in plain.stderr
    payload = TypeAdapter(dict[str, object]).validate_json(result.stdout)
    assert list(payload) == list(_EMPTY_BUILD)
    assert payload["undeclared"] == [
        {**_entry("rec"), "cameras": ["v"]},
        {**_entry("videos"), "cameras": ["x", "y"]},
    ]
    (failed,) = _OBJECTS.validate_python(payload["failed"])
    message = failed["message"]
    assert failed == {
        **_entry("bad"),
        "camera": "B",
        "source": folder.name,
        "message": message,
    }


def test_a_failure_of_two_cameras_together_names_neither(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10))
    _ = write_clocked_store(folder, "B", frame_times(10))
    declare_source(ds, folder, clock={"kind": "timestamps", "clock_id": "rig"})
    ds.index_media([folder])
    assert _run(_clocks(ds, "build")).exit_code == 0
    write_store_chunk(folder / "rec.B", 0, frame_times(5, start=1.7e9), range(5))
    write_store_chunk(
        folder / "rec.B", 1, frame_times(5, start=1.7e9 + 1), range(5, 10)
    )

    result = _run(_clocks(ds, "build", "--json"))

    assert result.exit_code == 1
    payload = TypeAdapter(dict[str, object]).validate_json(result.stdout)
    (failed,) = _OBJECTS.validate_python(payload["failed"])
    assert (failed["camera"], failed["source"]) == (None, None)
    assert payload["dropped"] == []
    assert clock_rows(ds) == {}


# --- report -----------------------------------------------------------------------


def _dropped_pair(tmp_path: Path) -> Dataset:
    """Two stores of 20 slots at 10 fps, ``left`` without 3 and 4, ``right`` without 7."""
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    for serial, missing in (("left", {3, 4}), ("right", {7})):
        times = [slot * 0.1 for slot in range(20) if slot not in missing]
        _ = write_clocked_store(
            folder, serial, times, recording="trial", sync="timestamp"
        )
    ds.index_media([folder])
    _ = ds.build_clocks()
    return ds


def test_report_counts_the_pairs_of_a_recording_with_drops(tmp_path: Path) -> None:
    ds = _dropped_pair(tmp_path)

    entry = _one_entry(ds)

    assert list(entry) == [
        "group",
        "sequence",
        "refusal",
        "cameras",
        "without_clock",
        "pairs",
        "notes",
    ]
    assert (entry["group"], entry["sequence"], entry["refusal"]) == ("", "trial", None)
    assert entry["without_clock"] == []
    assert entry["notes"] == []
    left, right = _listed(entry, "cameras")
    assert left == {
        "camera": "left",
        "kind": "timestamps",
        "provenance": "measured",
        "clock_id": "motif:timestamp:relative",
        "period_s": pytest.approx(0.1),
        "n_frames": 18,
        "n_gaps": 1,
        "max_gap_s": pytest.approx(0.3),
        "residual_s": None,
        "last_counter": None,
    }
    assert (right["camera"], right["n_frames"]) == ("right", 19)
    assert right["max_gap_s"] == pytest.approx(0.2)
    (pair,) = _listed(entry, "pairs")
    assert pair == {
        "camera_a": "left",
        "camera_b": "right",
        "tolerance_s": pytest.approx(0.05),
        "paired": 17,
        "unpaired_a": 1,
        "unpaired_b": 2,
        "median_offset_s": pytest.approx(0.0),
        "p99_offset_s": pytest.approx(0.0),
        "drift": None,
    }

    plain = invoke_ok(_clocks(ds, "report")).stdout

    assert "17 paired, 1 and 2 unpaired" in plain
    assert "18 frames, 1 hole (longest 0.3 s)" in plain
    assert "trial" in plain


def test_the_tolerance_narrows_the_pairs(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10), sync="timestamp")
    _ = write_clocked_store(folder, "B", frame_times(10, start=0.02), sync="timestamp")
    ds.index_media([folder])
    _ = ds.build_clocks()

    (wide,) = _listed(_one_entry(ds), "pairs")
    (narrow,) = _listed(_one_entry(ds, "--tolerance-s", "0.01"), "pairs")

    assert wide["paired"] == 10
    assert (narrow["paired"], narrow["unpaired_a"], narrow["unpaired_b"]) == (0, 10, 10)
    assert narrow["tolerance_s"] == 0.01
    assert narrow["median_offset_s"] is None
    assert narrow["p99_offset_s"] is None


def test_an_entry_without_clocks_has_a_refusal(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    _stores(stores_dir(tmp_path), "rec")
    ds.index_media([stores_dir(tmp_path)])

    message = _refusal(_one_entry(ds))

    assert "mosaic clocks build" in message
    assert "clock_missing" in invoke_ok(_clocks(ds, "report")).stdout


def _companions(tmp_path: Path) -> Dataset:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(20)}, "timestamps"
    )
    _ = ds.build_clocks()
    return ds


@pytest.mark.parametrize("change", ["edited", "deleted"])
def test_a_changed_companion_file_is_a_refusal(tmp_path: Path, change: str) -> None:
    ds = _companions(tmp_path)
    path = write_view_frametimes(ds, "a", frame_times(21))
    if change == "deleted":
        path.unlink()

    message = _refusal(_one_entry(ds))

    assert str(path) in message
    assert "mosaic clocks build" in message


@pytest.mark.parametrize("declared", ["folder", "symlink"])
def test_a_companion_below_a_missing_source_path_is_not_compared(
    tmp_path: Path, declared: str
) -> None:
    ds = _companions(tmp_path)
    if declared == "symlink":
        link = tmp_path / "link"
        link.symlink_to(views_dir(ds))
        clock = {"kind": "timestamps", "reader": "frametimes_npy"}
        declare_source(ds, link, clock=clock)
        ds.remove_scan_source("media", views_dir(ds).name)
        _ = ds.build_clocks()
    _ = views_dir(ds).rename(tmp_path / "unmounted")

    entry = _one_entry(ds)

    assert entry["refusal"] is None
    assert len(_listed(entry, "cameras")) == 2


def test_cameras_that_are_not_placed_together_are_one_pair_without_counts(
    tmp_path: Path,
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10))
    _ = write_clocked_store(folder, "B", frame_times(10), sync="timestamp")
    ds.index_media([folder])
    _ = ds.build_clocks()

    (pair,) = _listed(_one_entry(ds), "pairs")

    assert pair == {
        "camera_a": "A",
        "camera_b": "B",
        "tolerance_s": None,
        "paired": None,
        "unpaired_a": None,
        "unpaired_b": None,
        "median_offset_s": None,
        "p99_offset_s": None,
        "drift": None,
    }
    assert "not placed on one session time" in invoke_ok(_clocks(ds, "report")).stdout


def test_a_missed_first_trigger_shows_in_the_last_counter(tmp_path: Path) -> None:
    ds = frametimes_views(
        tmp_path, {"a": frame_times(20), "b": frame_times(19)}, "frame_number"
    )
    _ = ds.build_clocks()

    entry = _one_entry(ds)

    assert [camera["last_counter"] for camera in _listed(entry, "cameras")] == [19, 18]
    (pair,) = _listed(entry, "pairs")
    assert (pair["paired"], pair["unpaired_a"], pair["unpaired_b"]) == (19, 1, 0)
    assert pair["drift"] is None


@pytest.mark.parametrize(
    ("kind", "numbers", "clock", "expected"),
    [
        ("frame_number", (100, 102), None, [9, 11]),
        (
            "frame_number_offset",
            (100, 102),
            {"kind": "frame_number_offset", "frame_number_offset": {"A": 0, "B": 2}},
            [9, 9],
        ),
    ],
)
def test_the_last_counter_is_counted_from_the_smallest_of_its_clock(
    tmp_path: Path,
    kind: str,
    numbers: tuple[int, int],
    clock: dict[str, object] | None,
    expected: list[int],
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    for serial, first in zip("AB", numbers, strict=True):
        _ = write_clocked_store(
            folder, serial, frame_times(10), range(first, first + 10)
        )
    if clock is not None:
        declare_source(ds, folder, clock=clock)
    ds.index_media([folder])
    _ = ds.build_clocks()

    cameras = _listed(_one_entry(ds), "cameras")

    assert [camera["kind"] for camera in cameras] == [kind, kind]
    assert [camera["last_counter"] for camera in cameras] == expected


@pytest.mark.parametrize(
    ("second_fps", "drift"), [(30, "checked"), (50, "not_checked")]
)
def test_the_drift_of_two_companions_is_marked(
    tmp_path: Path, second_fps: int, drift: str
) -> None:
    ds = frametimes_views(
        tmp_path,
        {
            "a": frame_times(30, period=1 / 30),
            "b": frame_times(second_fps, period=1 / second_fps),
        },
        "timestamps",
        fps=40.0,
    )
    _ = ds.build_clocks()

    entry = _one_entry(ds)

    (pair,) = _listed(entry, "pairs")
    assert pair["drift"] == drift
    assert entry["notes"] == []
    words = "drift checked" if drift == "checked" else "drift not checked"
    assert words in invoke_ok(_clocks(ds, "report")).stdout


def test_an_undeclared_video_beside_a_store_is_without_a_clock(
    tmp_path: Path,
) -> None:
    ds = _three_entries(tmp_path)
    assert _run(_clocks(ds, "build")).exit_code == 0

    entry = _one_entry(ds, "--entry", "rec")

    assert [camera["camera"] for camera in _listed(entry, "cameras")] == ["A"]
    assert entry["without_clock"] == ["v"]
    assert entry["pairs"] == []
    plain = invoke_ok(_clocks(ds, "report", "--entry", "rec")).stdout
    assert f"'v'  {_UNCLOCKED}" in plain


@pytest.mark.parametrize(
    "clock",
    [
        {"kind": "rate_offset", "offset_s": {"A": 0.0, "B": 0.0}},
        {"kind": "timestamps", "reader": "frametimes_npy"},
    ],
    ids=["rate_offset", "reader"],
)
def test_a_store_that_is_not_timed_as_declared_has_its_note(
    tmp_path: Path, clock: dict[str, object]
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _stores(folder, "rec")
    declare_source(ds, folder, clock=clock)
    ds.index_media([folder])
    built = ds.build_clocks()

    notes = TypeAdapter(list[str]).validate_python(_one_entry(ds)["notes"])

    assert notes == list(built.notes[("", "rec")])
    assert len(notes) == 2
    assert notes[0].startswith("camera 'A'")


def test_a_video_that_is_timed_as_declared_has_no_note(tmp_path: Path) -> None:
    ds = rate_views(tmp_path, view_clip("x"), view_clip("y"))
    _ = ds.build_clocks()

    assert _one_entry(ds)["notes"] == []
    assert _one_entry(_companions(tmp_path / "other"))["notes"] == []


def test_clocks_without_a_common_time_are_noted(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10))
    _ = write_clocked_store(folder, "B", frame_times(10, start=100.0), sync="timestamp")
    declare_source(
        ds, folder, clock={"kind": "timestamps", "offset_s": {"A": 0.0, "B": 0.0}}
    )
    ds.index_media([folder])
    _ = ds.build_clocks()

    (note,) = TypeAdapter(list[str]).validate_python(_one_entry(ds)["notes"])

    assert "'A'" in note
    assert "'B'" in note
    assert "do not overlap" in note
    assert f"note: {note}" in invoke_ok(_clocks(ds, "report")).stdout


def test_report_lists_multi_camera_entries_and_entries_with_a_row(
    tmp_path: Path,
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _stores(folder, "pair")
    _stores(folder, "built", ("A",))
    _stores(folder, "unbuilt", ("A",))
    ds.index_media([folder])
    _ = ds.build_clocks([("", "built")])

    listed = _report(ds)

    assert [entry["sequence"] for entry in listed] == ["built", "pair"]
    (named,) = _report(ds, "--entry", "unbuilt")
    assert named["sequence"] == "unbuilt"


def test_report_of_a_group_lists_its_entries(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(
        ds,
        view_clip("x", group="g"),
        view_clip("y", group="g"),
        view_clip("x", group="h"),
    )

    assert [entry["group"] for entry in _report(ds, "--group", "g")] == ["g"]


@pytest.mark.parametrize("arguments", [[], ["--entry", "rec"]])
def test_report_writes_nothing_where_the_clocks_root_is_absent(
    tmp_path: Path, arguments: list[str]
) -> None:
    ds = clock_dataset(tmp_path)
    add_videos(ds, view_clip("x"), view_clip("y"))
    ds.get_root("clocks").rmdir()
    before = tree_snapshot(ds.base_dir)

    _ = invoke_ok(_clocks(ds, "report", *arguments, "--json"))

    assert_tree_unchanged(ds.base_dir, before)


@pytest.mark.parametrize("verb", ["build", "report"])
@pytest.mark.parametrize("groups", [["typo"], ["g", "typo"]])
def test_a_group_without_media_is_refused_before_anything_is_done(
    tmp_path: Path, verb: str, groups: list[str]
) -> None:
    ds = rate_views(tmp_path, view_clip("x", group="g"), view_clip("y", group="g"))
    selector = [argument for group in groups for argument in ("--group", group)]
    clocks = ds.get_root("clocks")
    before = tree_snapshot(clocks)

    plain = _run(_clocks(ds, verb, *selector))
    as_json = _run(_clocks(ds, verb, *selector, "--json"))

    for result in (plain, as_json):
        assert result.exit_code == 1
        assert "media index: 'typo'" in result.stderr
        assert "'g'" not in result.stderr
    assert plain.stdout == ""
    envelope = TypeAdapter(dict[str, object]).validate_json(as_json.stdout)
    assert envelope["kind"] == "not_found"
    assert envelope["detail"] == {"groups": ["typo"]}
    assert_tree_unchanged(clocks, before)


def test_a_nameless_group_is_reported_under_the_labels_of_its_files(
    tmp_path: Path,
) -> None:
    ds = rate_views(
        tmp_path,
        view_clip("x", sequence="", part=0),
        view_clip("y", sequence="", part=1),
    )
    _ = invoke_ok(_clocks(ds, "build", "--group", ""))

    entries = _report(ds, "--group", "")

    assert [(entry["group"], entry["sequence"]) for entry in entries] == [
        ("", "0"),
        ("", "1"),
    ]
    for entry in entries:
        assert entry["refusal"] is None
        assert len(_listed(entry, "cameras")) == 1


_DAMAGED = "the index is damaged"


@pytest.mark.parametrize(
    "error",
    [
        OSError(_DAMAGED),
        ValueError(_DAMAGED),
        RuntimeError(_DAMAGED),
        ClockMissing(("", "rec"), "", _DAMAGED),
    ],
    ids=["os", "value", "runtime", "classified"],
)
def test_a_failure_of_a_build_is_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    ds = clock_dataset(tmp_path)

    def build(*_arguments: object) -> NoReturn:
        raise error

    monkeypatch.setattr(Dataset, "build_clocks", build)

    result = _run(_clocks(ds, "build"))

    assert result.exit_code == 1
    assert result.stderr == f"clocks build failed: {_DAMAGED}\n"


@pytest.mark.parametrize("error", [TypeError, KeyError])
def test_a_programming_error_of_a_build_keeps_its_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    ds = clock_dataset(tmp_path)

    def build(*_arguments: object) -> NoReturn:
        raise error("unexpected")

    monkeypatch.setattr(Dataset, "build_clocks", build)

    result = _run(_clocks(ds, "build"))

    assert isinstance(result.exception, error)
    assert "clocks build failed" not in result.stderr


def test_a_build_of_a_linked_entry_points_to_the_linked_dataset(
    tmp_path: Path,
) -> None:
    library = make_dataset(tmp_path / "library", name="library")
    add_track_sequences(library, "rec")
    ds = make_dataset(
        tmp_path / "reader",
        name="reader",
        roots=("media_raw", "media", "tracks", "clocks"),
    )
    ds.add_link(
        DatasetLink(id="library", path=str(library.base_dir), provides=("tracks",))
    )
    add_videos(
        ds,
        view_clip("x", sequence="other"),
        view_clip("y", sequence="other"),
    )

    result = _run(_clocks(ds, "build", "--entry", "rec"))

    assert result.exit_code == 1
    assert "through the link 'library'" in result.stderr
    assert str(library.base_dir) in result.stderr
    assert "Declare a `clock`" not in result.stderr


def test_a_damaged_tracks_index_of_a_link_leaves_one_line_per_named_entry(
    tmp_path: Path,
) -> None:
    library = make_dataset(tmp_path / "library", name="library")
    add_track_sequences(library, "rec", "rec_2")
    ds = make_dataset(
        tmp_path / "reader",
        name="reader",
        roots=("media_raw", "media", "tracks", "clocks"),
    )
    ds.add_link(
        DatasetLink(id="library", path=str(library.base_dir), provides=("tracks",))
    )
    add_videos(
        ds,
        view_clip("x", sequence="other"),
        view_clip("y", sequence="other"),
    )
    index = library.get_root("tracks") / "index.csv"
    _ = index.write_text(index.read_text() + '"')

    result = _run(_clocks(ds, "build", "--entry", "rec", "--entry", "rec_2"))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    lines = result.stderr.splitlines()
    assert [line.split(":")[0] for line in lines] == ["no clock", "no clock"]
    assert "'rec'" in lines[0]
    assert "'rec_2'" in lines[1]


@pytest.mark.parametrize("tolerance", ["nan", "inf", "-inf"])
def test_report_refuses_a_tolerance_that_is_not_a_number(
    tmp_path: Path, tolerance: str
) -> None:
    ds = clock_dataset(tmp_path)

    result = _run(_clocks(ds, "report", "--tolerance-s", tolerance, "--json"))

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "--tolerance-s" in result.stderr


@pytest.mark.parametrize("verb", ["build", "report"])
def test_a_group_of_an_unreadable_media_index_is_one_line(
    tmp_path: Path, verb: str
) -> None:
    ds = clock_dataset(tmp_path)
    index = originals_index_path(ds)
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(b"\xff\xfe\x00")

    result = _run(_clocks(ds, verb, "--group", "g"))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.stderr.startswith("the groups cannot be listed: ")
    assert result.stderr.count("\n") == 1
