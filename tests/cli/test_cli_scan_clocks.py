"""``mosaic scan`` reports the clocks that it built.

The stores are directory stores written by hand, and the video beside them is a
small H.264 file.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter

from tests.helpers import (
    clock_dataset,
    clock_rows,
    declare_source,
    frame_times,
    invoke_json,
    invoke_ok,
    stores_dir,
    write_clocked_store,
    write_h264_mp4,
)

EMPTY: dict[str, list[object]] = {
    "built": [],
    "unchanged": [],
    "dropped": [],
    "undeclared": [],
    "failed": [],
    "notes": [],
    "unused_declarations": [],
}
REC: dict[str, object] = {"group": "", "sequence": "rec"}
_FINDINGS = TypeAdapter(list[dict[str, object]])
_FAILURES = TypeAdapter(dict[str, list[dict[str, str | None]]])


def test_a_decreasing_counter_is_a_finding_and_exit_zero(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10))
    _ = write_clocked_store(
        folder, "B", frame_times(10), [0, 1, 2, 3, 4, 3, 6, 7, 8, 9]
    )
    declare_source(ds, folder)
    command = ["scan", "-m", str(ds.manifest_path), "--kind", "media"]

    plain = invoke_ok(command)

    assert "clock" in plain.stderr
    assert "camera 'B'" in plain.stderr
    assert "clocks: 0 built, 0 unchanged, 0 dropped, 0 undeclared, 1 failed" in (
        plain.stdout
    )
    payload = invoke_json([*command, "--json"])
    findings = _FINDINGS.validate_python(payload["findings"])
    assert [finding["problem"] for finding in findings] == ["clock_failed"]
    (failed,) = _FAILURES.validate_python(payload["clocks"])["failed"]
    message = failed["message"] or ""
    assert failed == {**REC, "camera": "B", "source": folder.name, "message": message}
    assert "camera 'B'" in message
    assert clock_rows(ds) == {}


def test_an_undeclared_video_beside_stores_is_counted(
    tmp_path: Path, requires_ffmpeg: None
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    for serial in "AB":
        _ = write_clocked_store(folder, serial, frame_times(10))
    write_h264_mp4(folder / "rec_v.mp4")
    declare_source(ds, folder, entry_pattern=r"(?P<sequence>rec)_(?P<camera>v)\.mp4")
    command = ["scan", "-m", str(ds.manifest_path), "--kind", "media"]

    for expected in ("built", "unchanged"):
        payload = invoke_json([*command, "--json"])

        assert payload["findings"] == []
        assert payload["clocks"] == {
            **EMPTY,
            expected: [REC],
            "undeclared": [{**REC, "cameras": ["v"]}],
        }
        assert sorted(clock_rows(ds)) == [("rec", "A"), ("rec", "B")]

    plain = invoke_ok(command)

    assert "clocks: 0 built, 1 unchanged, 0 dropped, 1 undeclared, 0 failed" in (
        plain.stdout
    )


def test_an_unused_declaration_and_a_note_go_to_stderr(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    _ = write_clocked_store(folder, "A", frame_times(10), sync="timestamp")
    _ = write_clocked_store(folder, "B", frame_times(10, start=100.0), sync=None)
    declare_source(ds, folder, clock={"kind": "rate_offset", "offset_s": {}})
    command = ["scan", "-m", str(ds.manifest_path), "--kind", "media"]

    plain = invoke_ok(command)

    assert f"media source {folder.name!r}" in plain.stderr
    assert "timed no camera" in plain.stderr
    assert "clock note: 'rec': " in plain.stderr
    payload = invoke_json([*command, "--json"])
    clocks = payload["clocks"]
    assert isinstance(clocks, dict)
    assert clocks["unused_declarations"] == [folder.name]


def test_a_damaged_clocks_index_is_a_finding_and_the_scan_goes_on(
    tmp_path: Path,
) -> None:
    ds = clock_dataset(tmp_path)
    folder = stores_dir(tmp_path)
    for serial in "AB":
        _ = write_clocked_store(folder, serial, frame_times(10))
    declare_source(ds, folder)
    tracks = tmp_path / "trex"
    tracks.mkdir()
    ds.set_root("tracks_raw", "tracks_raw")
    ds.save()
    add = ["sources", "add", "-m", str(ds.manifest_path), "--kind", "tracks"]
    _ = invoke_ok([*add, "--id", "t", "--path", str(tracks), "--patterns", "*.npz"])
    _ = invoke_ok(["scan", "-m", str(ds.manifest_path)])
    index = ds.get_root("clocks") / "index.csv"
    damaged = index.read_text().replace(",10,", ",ten,", 1)
    _ = index.write_text(damaged)

    payload = invoke_json(["scan", "-m", str(ds.manifest_path), "--json"])

    (finding,) = [
        finding
        for finding in _FINDINGS.validate_python(payload["findings"])
        if finding["problem"] == "clock_failed"
    ]
    message = str(finding["message"])
    assert "n_frames" in message and "'ten'" in message
    assert finding["source"] == ""
    assert payload["clocks"] == EMPTY
    assert "tracks" in str(payload)
    assert (ds.get_root("tracks_raw") / "index.csv").exists()
    assert index.read_text() == damaged


def test_a_scan_of_no_media_reports_empty_lists(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    folder = tmp_path / "tracks_raw"
    folder.mkdir(parents=True)
    ds.set_root("tracks_raw", "tracks_raw")
    ds.save()
    command = ["sources", "add", "-m", str(ds.manifest_path), "--kind", "tracks"]
    _ = invoke_ok([*command, "--id", "t", "--path", str(folder), "--patterns", "*.npz"])

    payload = invoke_json(["scan", "-m", str(ds.manifest_path), "--json"])

    assert payload["clocks"] == EMPTY
