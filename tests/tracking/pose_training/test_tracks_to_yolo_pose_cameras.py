"""``tracks_to_yolo_pose`` labels the frames of a video with its own camera's tracks.

The clips of the cameras here share a file name, and the keypoint of each camera's
tracks lies at an x of its own, so a label tells which camera's row it came from.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink, LinkedKind
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.tracking.frame_extraction import ExtractFramesParams, extract_frames
from mosaic.tracking.pose_training.prep import tracks_to_yolo_pose
from tests.helpers import add_tracks_row, make_dataset, write_h264_mp4

pytestmark = pytest.mark.media

_WIDTH = 64
_FRAMES = 6
_EXTRACTED = 3
_X = {"left": 8, "right": 40, "": 24}
_LEFT = "convert-left.0.1-1111111111"
_RIGHT = "convert-right.0.1-2222222222"


def _dataset(
    tmp_path: Path,
    cameras: Sequence[str] = ("left", "right"),
    groups: Sequence[str] = ("",),
    stem: str = "s",
) -> Dataset:
    """The entry ``s`` of each of *groups*, a clip per camera, and its frames."""
    ds = make_dataset(tmp_path / "ds")
    scopes: list[MediaIndexScope] = []
    for group in groups:
        for camera in cameras:
            directory = ds.get_root("media_raw") / (group or "g") / (camera or "only")
            directory.mkdir(parents=True, exist_ok=True)
            write_h264_mp4(directory / f"{stem}.mp4", frames=_FRAMES)
            scopes.append(
                MediaIndexScope(
                    directory=directory, group=group, sequence="s", camera=camera
                )
            )
    _ = ds.write_media_index(scopes, extensions=(".mp4",))
    _ = extract_frames(ds, ExtractFramesParams(method="uniform", n_frames=_EXTRACTED))
    return ds


def _add_row(
    ds: Dataset,
    variant: str,
    camera: str,
    *,
    x: int,
    group: str = "",
    sequence: str = "s",
) -> None:
    """Write tracks of *sequence* into *variant*, recording *camera*."""
    frames = np.arange(_FRAMES, dtype=np.int64)
    table = pd.DataFrame(
        {
            "frame": frames,
            "time": frames / 30.0,
            "id": np.zeros(_FRAMES, dtype=np.int64),
            "group": [group] * _FRAMES,
            "sequence": [sequence] * _FRAMES,
            "X": np.full(_FRAMES, float(x)),
            "Y": np.full(_FRAMES, 20.0),
            "poseX0": np.full(_FRAMES, float(x)),
            "poseY0": np.full(_FRAMES, 20.0),
        }
    )
    add_tracks_row(ds, variant, table, group=group, sequence=sequence, camera=camera)


def _convert(ds: Dataset, out: Path, stem_map: dict[str, str] | None = None) -> Path:
    return tracks_to_yolo_pose(
        ds,
        "uniform",
        1,
        out,
        split=(0.4, 0.4, 0.2),
        video_stem_to_sequence=stem_map,
    )


def _labeled_x(merged: Path) -> dict[str, set[int]]:
    """Per video prefix of the merged labels, the keypoint x of its labels."""
    found: dict[str, set[int]] = {}
    counts: dict[str, int] = {}
    for label in sorted(merged.glob("*/labels/*.txt")):
        video = label.name.split("__frame_")[0]
        x = float(label.read_text().split()[5]) * _WIDTH
        found.setdefault(video, set()).add(round(x))
        counts[video] = counts.get(video, 0) + 1
        assert (label.parent.parent / "images" / f"{label.stem}.png").is_file()
    assert set(counts.values()) <= {_EXTRACTED}
    return found


def _labeled_sources(out: Path) -> dict[str, set[int]]:
    """Per frames directory, ``<entry>/<camera>``, the keypoint x of its labels."""
    found: dict[str, set[int]] = {}
    for label in sorted((out / "_per_video").glob("*/*/labels/*.txt")):
        image = label.parent.parent / "images" / f"{label.stem}.png"
        parts = image.resolve().parent.parts
        source = "/".join(parts[parts.index("uniform") + 2 :])
        x = float(label.read_text().split()[5]) * _WIDTH
        found.setdefault(source, set()).add(round(x))
    return found


def _set_frames_camera(ds: Dataset, camera: str) -> None:
    """Rewrite the camera cell of every row of the frames index."""
    index = ds.get_root("frames") / "uniform" / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows["camera"] = camera
    rows.to_csv(index, index=False)


def _misplace_frames_row(ds: Dataset, camera: str) -> None:
    """Point the frames row of *camera* away from its directory, as a moved run."""
    index = ds.get_root("frames") / "uniform" / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["camera"] == camera, "abs_path"] = "frames/uniform/elsewhere"
    rows.to_csv(index, index=False)


@pytest.mark.parametrize("order", [("left", "right"), ("right", "left")])
def test_each_video_is_labeled_from_the_row_of_its_camera(
    tmp_path: Path, order: tuple[str, str]
) -> None:
    ds = _dataset(tmp_path)
    for camera in order:
        _add_row(ds, {"left": _LEFT, "right": _RIGHT}[camera], camera, x=_X[camera])

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s_left": {8}, "s_right": {40}}


def test_an_explicit_mapping_is_paired_by_camera_too(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, stem="clip0")
    _add_row(ds, _LEFT, "left", x=_X["left"])
    _add_row(ds, _RIGHT, "right", x=_X["right"])

    merged = _convert(ds, tmp_path / "out", {"clip0": "s"})

    assert _labeled_x(merged) == {"clip0_left": {8}, "clip0_right": {40}}


def test_a_camera_without_tracks_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"])

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s": {8}}
    refused = capsys.readouterr().err
    assert "right/s.mp4" in refused
    assert "no tracks row of s from camera 'right'" in refused
    assert "camera=right" in refused


def test_rows_of_unknown_camera_are_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "", x=_X[""])

    with pytest.raises(RuntimeError, match="mosaic reconcile") as refusal:
        _ = _convert(ds, tmp_path / "out")

    assert "left/s.mp4" in str(refusal.value)
    assert "right/s.mp4" in str(refusal.value)
    assert not (tmp_path / "out" / "_per_video").exists()


def test_frames_of_unknown_camera_are_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"])
    _add_row(ds, _RIGHT, "right", x=_X["right"])
    _set_frames_camera(ds, "")

    with pytest.raises(RuntimeError, match="extract the frames again") as refusal:
        _ = _convert(ds, tmp_path / "out")

    assert "left/s.mp4" in str(refusal.value)


def test_frames_without_an_index_row_are_refused_on_several_cameras(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"])
    _add_row(ds, _RIGHT, "right", x=_X["right"])
    _misplace_frames_row(ds, "left")

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s": {40}}
    refused = capsys.readouterr().err
    assert "left/s.mp4" in refused
    assert "extract the frames again" in refused


def test_another_group_of_the_same_sequence_name_does_not_lend_its_row(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, groups=("a", "b"))
    for group, shift in (("a", 0), ("b", 4)):
        _add_row(ds, _LEFT, "left", x=_X["left"] + shift, group=group)
        _add_row(ds, _RIGHT, "right", x=_X["right"] + shift, group=group)

    merged = _convert(ds, tmp_path / "out")

    assert sorted(x for found in _labeled_x(merged).values() for x in found) == [
        8,
        12,
        40,
        44,
    ]
    assert len(_labeled_x(merged)) == 4


def test_one_camera_left_of_two_tracked_takes_its_own_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, cameras=("left",))
    _add_row(ds, _RIGHT, "right", x=_X["right"])
    _add_row(ds, _LEFT, "left", x=_X["left"])

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s": {8}}


@pytest.mark.parametrize(
    ("stem_map", "expected"), [(None, 8), ({"s": "s"}, 40)], ids=["auto", "explicit"]
)
def test_two_variants_of_one_camera_keep_the_selection_by_index_order(
    tmp_path: Path, stem_map: dict[str, str] | None, expected: int
) -> None:
    ds = _dataset(tmp_path, cameras=("",))
    _add_row(ds, _LEFT, "", x=_X["left"])
    _add_row(ds, _RIGHT, "", x=_X["right"])

    merged = _convert(ds, tmp_path / "out", stem_map)

    assert _labeled_x(merged) == {"s": {expected}}


def test_one_camera_without_a_frames_index_row_is_converted(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, cameras=("",))
    _add_row(ds, _LEFT, "", x=_X["left"])
    _misplace_frames_row(ds, "")

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s": {8}}
    assert (tmp_path / "out" / "_per_video" / "s").is_dir()


@pytest.mark.parametrize("stem_map", [None, {"s": "s"}], ids=["auto", "explicit"])
def test_a_group_without_tracks_takes_no_row_of_the_other_group(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> None:
    ds = _dataset(tmp_path, groups=("a", "b"))
    _add_row(ds, _LEFT, "left", x=_X["left"], group="b")
    _add_row(ds, _RIGHT, "right", x=_X["right"], group="b")

    merged = _convert(ds, tmp_path / "out", stem_map)

    assert sorted(x for found in _labeled_x(merged).values() for x in found) == [8, 40]
    refused = capsys.readouterr().err
    assert "no tracks row of a__s from camera 'left'" in refused
    assert "no tracks row of a__s from camera 'right'" in refused


def test_frames_of_a_camera_that_the_media_no_longer_lists_keep_their_rows(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _RIGHT, "right", x=_X["right"])
    _add_row(ds, _LEFT, "left", x=_X["left"])
    index = ds.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["camera"] != "left"].to_csv(index, index=False)

    merged = _convert(ds, tmp_path / "out")

    assert _labeled_x(merged) == {"s_left": {8}, "s_right": {40}}


def test_a_mapping_to_another_sequence_takes_the_row_of_the_video_s_camera(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"], sequence="imported")
    _add_row(ds, _RIGHT, "right", x=_X["right"], sequence="imported")

    merged = _convert(ds, tmp_path / "out", {"s": "imported"})

    assert _labeled_x(merged) == {"s_left": {8}, "s_right": {40}}


Clip = tuple[str, str, str, str]
"""The group, sequence, camera and file stem of one video."""


def _write_media(ds: Dataset, clips: Sequence[Clip]) -> None:
    scopes: list[MediaIndexScope] = []
    for group, sequence, camera, stem in clips:
        directory = (
            ds.get_root("media_raw") / (group or "g") / sequence / (camera or "only")
        )
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / f"{stem}.mp4").exists():
            write_h264_mp4(directory / f"{stem}.mp4", frames=_FRAMES)
        scopes.append(
            MediaIndexScope(
                directory=directory, group=group, sequence=sequence, camera=camera
            )
        )
    _ = ds.write_media_index(scopes, extensions=(".mp4",))


def _build(tmp_path: Path, clips: Sequence[Clip]) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    _write_media(ds, clips)
    _ = extract_frames(ds, ExtractFramesParams(method="uniform", n_frames=_EXTRACTED))
    return ds


def _convert_or_refuse(
    ds: Dataset,
    out: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> tuple[dict[str, set[int]], str]:
    """The labels of each frames directory, and the reasons for those left out."""
    try:
        _ = _convert(ds, out, stem_map)
    except RuntimeError as refusal:
        return {}, str(refusal)
    return _labeled_sources(out), capsys.readouterr().err


def _reason(refused: str, video: str) -> str:
    """The reason that *refused* gives for the video whose path ends in *video*."""
    for line in refused.splitlines():
        if f"{video}: " in line:
            return line.split(f"{video}: ", 1)[1]
    return ""


@pytest.mark.parametrize("stem_map", [None, {"s": "s"}], ids=["auto", "explicit"])
def test_two_groups_of_one_camera_each_take_their_own_rows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "s"), ("b", "s", "", "s")])
    _add_row(ds, _LEFT, "", x=8, group="a")
    _add_row(ds, _LEFT, "", x=40, group="b")

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {"a__s": {8}, "b__s": {40}}


@pytest.mark.parametrize("stem_map", [None, {"s": "s"}], ids=["auto", "explicit"])
@pytest.mark.parametrize("extracted", [("a", "b"), ("b",)], ids=["both", "b-only"])
def test_a_group_without_tracks_takes_no_row_of_a_group_of_one_camera(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
    extracted: tuple[str, ...],
) -> None:
    clips = [("a", "s", "", "s"), ("b", "s", "", "s")]
    ds = _build(tmp_path, [clip for clip in clips if clip[0] in extracted])
    _write_media(ds, clips)
    _add_row(ds, _LEFT, "", x=8, group="a")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == ({"a__s": {8}} if "a" in extracted else {})
    assert "no tracks row of b__s" in refused


def test_a_mapped_stem_of_two_sessions_does_not_lend_the_mapped_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(
        tmp_path, [("", q, c, c) for q in ("s1", "s2") for c in ("left", "right")]
    )
    for sequence, shift in (("s1", 0), ("s2", 4)):
        _add_row(ds, _LEFT, "left", x=8 + shift, sequence=sequence)
        _add_row(ds, _RIGHT, "right", x=40 + shift, sequence=sequence)

    found, refused = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"left": "s1", "right": "s1"}
    )

    assert found == {"s1/left": {8}, "s1/right": {40}}
    assert "another video named 'left'" in _reason(refused, "s2/left/left.mp4")
    assert "another video named 'right'" in _reason(refused, "s2/right/right.mp4")


@pytest.mark.parametrize(
    "stem_map", [{"left": "s_left", "right": "s_right"}, None], ids=["explicit", "auto"]
)
def test_tracks_imported_as_a_sequence_per_camera_pair_by_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> None:
    stems = {c: c if stem_map else f"s_{c}" for c in ("left", "right")}
    ds = _build(tmp_path, [("", "s", c, stem) for c, stem in stems.items()])
    _add_row(ds, _LEFT, "", x=8, sequence="s_left")
    _add_row(ds, _LEFT, "", x=40, sequence="s_right")

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {"s/left": {8}, "s/right": {40}}


def test_a_row_imported_under_another_sequence_of_another_camera_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("", "s", c, f"s_{c}") for c in ("left", "right")])
    _add_row(ds, _RIGHT, "right", x=40, sequence="s_left")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    reason = _reason(refused, "s_left.mp4")
    assert "no tracks row of s from camera 'left'" in reason
    assert "several cameras" not in reason


@pytest.mark.parametrize("listed", ["none", "right"])
def test_a_blank_row_is_refused_when_the_frames_index_lists_two_cameras(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], listed: str
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "", x=_X[""])
    index = ds.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    if listed == "none":
        index.unlink()
    else:
        rows[rows["camera"] == listed].to_csv(index, index=False)

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "no camera is known for the tracks rows" in refused
    assert camera_run_clause(camera="left") in refused


@pytest.mark.parametrize("stem_map", [None, {"s": "s"}], ids=["auto", "explicit"])
def test_a_second_conversion_keeps_no_video_of_the_first(
    tmp_path: Path, stem_map: dict[str, str] | None
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"])
    _ = _convert(ds, tmp_path / "out", stem_map)
    (tmp_path / "out" / "notes.txt").write_text("kept")
    index = ds.get_root("tracks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[:0].to_csv(index, index=False)
    _add_row(ds, _RIGHT, "right", x=_X["right"])

    merged = _convert(ds, tmp_path / "out", stem_map)

    assert _labeled_sources(tmp_path / "out") == {"s/right": {40}}
    assert _labeled_x(merged) == {"s": {40}}
    assert (tmp_path / "out" / "notes.txt").read_text() == "kept"


@pytest.mark.parametrize("sequence", ["s", "imported"])
def test_a_mapping_takes_the_row_of_the_video_s_own_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], sequence: str
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "v"), ("b", "s", "", "w")])
    _add_row(ds, _LEFT, "", x=8, group="a", sequence=sequence)
    _add_row(ds, _LEFT, "", x=40, group="b", sequence=sequence)

    found, _ = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"v": sequence, "w": sequence}
    )

    assert found == {"a__s": {8}, "b__s": {40}}


def test_the_own_entry_precedes_an_entry_of_its_group_listed_before_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("", "s", "", "s")])
    _add_row(ds, _LEFT, "", x=40, sequence="copy")
    _add_row(ds, _LEFT, "", x=8, sequence="s")
    # An index written by an earlier release can name a sequence with a slash.
    index = ds.get_root("tracks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["sequence"] == "copy", "sequence"] = "copy/s"
    rows.to_csv(index, index=False)

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"s": {8}}


def test_a_manifest_without_a_video_path_leaves_out_that_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    _add_row(ds, _LEFT, "left", x=_X["left"])
    _add_row(ds, _RIGHT, "right", x=_X["right"])
    frames = ds.get_root("frames") / "uniform"
    [manifest] = frames.glob("*/s/left/run_info.json")
    data = json.loads(manifest.read_text())
    del data["video_path"]
    _ = manifest.write_text(json.dumps(data))

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"s/right": {40}}
    assert "records no video_path" in refused
    assert "s/left" in refused


@pytest.mark.parametrize("media", ["listed", "gone"])
def test_two_videos_of_one_name_without_a_frames_row_share_no_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], media: str
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "s"), ("b", "s", "", "s")])
    _add_row(ds, _LEFT, "", x=8, group="a")
    _misplace_frames_row(ds, "")
    if media == "gone":
        (ds.get_root("media_raw") / "index.csv").unlink()

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "extract the frames again" in refused


@pytest.mark.parametrize("media", ["listed", "gone"])
@pytest.mark.parametrize(
    "stem_map", [None, {"trial1": "trial1"}], ids=["auto", "explicit"]
)
def test_a_video_takes_no_row_of_a_recording_under_another_file_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
    media: str,
) -> None:
    ds = _build(
        tmp_path, [("a", "trial1", "", "camera"), ("b", "trial1", "", "trial1")]
    )
    _add_row(ds, _LEFT, "", x=8, group="a", sequence="trial1")
    if media == "gone":
        (ds.get_root("media_raw") / "index.csv").unlink()

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {}
    assert "no tracks row of b__trial1" in refused


def _drop_frames_of(ds: Dataset, group: str) -> None:
    """Remove the frames of *group*, as when they were never extracted."""
    method = ds.get_root("frames") / "uniform"
    for directory in method.glob(f"*/{group}__s"):
        shutil.rmtree(directory)
    index = method / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["group"] != group].to_csv(index, index=False)


def test_a_mapped_row_is_not_taken_when_another_entry_has_the_file_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "v"), ("b", "s", "", "v")])
    _add_row(ds, _LEFT, "", x=8, sequence="imported")
    _drop_frames_of(ds, "a")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "imported"})

    assert found == {}
    assert "another video named 'v'" in refused


def test_a_video_without_a_frames_row_is_not_guessed_between_two_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "s"), ("b", "s", "", "s")])
    _add_row(ds, _LEFT, "", x=8, group="a")
    _drop_frames_of(ds, "a")
    _misplace_frames_row(ds, "")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "extract the frames again" in refused


def test_a_mapping_to_another_name_is_honored_for_a_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("", "s", "", "v"), ("", "t", "", "u")])
    _add_row(ds, _LEFT, "", x=8, sequence="t")

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "t"})

    assert found == {"s": {8}}


def test_two_file_names_mapped_to_one_sequence_both_take_its_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("", "s", "", "v"), ("", "t", "", "u")])
    _add_row(ds, _LEFT, "", x=8, sequence="imported")

    found, _ = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"v": "imported", "u": "imported"}
    )

    assert found == {"s": {8}, "t": {8}}


@pytest.mark.parametrize(
    ("row_sequence", "stem_map"),
    [("imported", {"s": "imported"}), ("s", None)],
    ids=["explicit", "auto"],
)
def test_a_name_that_two_cameras_record_identifies_no_row_without_a_camera(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    row_sequence: str,
    stem_map: dict[str, str] | None,
) -> None:
    ds = _build(tmp_path, [("b", "s", camera, "s") for camera in ("left", "right")])
    _add_row(ds, _LEFT, "", x=8, sequence=row_sequence)
    index = ds.get_root("frames") / "uniform" / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    [directory] = index.parent.glob("*/b__s/right")
    shutil.rmtree(directory)
    rows[rows["camera"] != "right"].to_csv(index, index=False)

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {}
    assert "no camera is known for the tracks rows" in refused


RowCamera = Literal["same", "other", "blank"]


def _expected(
    own_rows: bool,
    frames_known: bool,
    row: RowCamera,
    several: bool,
    shared: bool,
) -> str | None:
    """Why the video of camera ``left`` is left out, or ``None`` when it is labeled.

    Without rows of its own entry, and with another video of its name from
    another entry, the video takes no row. A video of its name from its own
    entry is one of another camera, so only a row of camera ``left`` serves it.
    """
    extract, reconcile = "extract the frames again", "mosaic reconcile"
    missing = "from camera 'left'"
    if not own_rows and shared and not several:
        return "another video named 'v'"
    # A blank row of another entry that no other video takes needs no camera.
    lone = not own_rows and not shared
    if lone and row == "blank":
        return None
    if several:
        if not frames_known:
            return extract
        if row == "blank":
            return reconcile
    if row == "other":
        return missing
    return None


@pytest.mark.parametrize("shared", [False, True], ids=["unique", "shared"])
@pytest.mark.parametrize("several", [False, True], ids=["one", "several"])
@pytest.mark.parametrize("row", ["same", "other", "blank"])
@pytest.mark.parametrize("frames_known", [True, False], ids=["frames", "noframes"])
@pytest.mark.parametrize("mapped", [False, True], ids=["auto", "mapped"])
@pytest.mark.parametrize("own_rows", [True, False], ids=["own", "other-entry"])
def test_the_row_of_a_video(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    own_rows: bool,
    mapped: bool,
    frames_known: bool,
    row: RowCamera,
    several: bool,
    shared: bool,
) -> None:
    # An automatic name is the row's sequence, so the video's own entry is
    # named ``v`` when its rows are to be selected.
    own = "v" if own_rows and not mapped else "s"
    row_sequence = own if own_rows else ("x" if mapped else "v")
    clips: list[Clip] = [("", own, "left", "v")]
    if several:
        clips.append(("", own, "right", "v" if shared else "w"))
    elif shared:
        clips.append(("", "t", "left", "v"))
    ds = _build(tmp_path, clips)
    camera = {"same": "left", "other": "right", "blank": ""}[row]
    _add_row(ds, _LEFT, camera, x=8, sequence=row_sequence)
    if not frames_known:
        _set_frames_camera(ds, "")

    found, refused = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"v": row_sequence} if mapped else None
    )

    reason = _expected(own_rows, frames_known, row, several, shared)
    if reason is None:
        assert found.get(f"{own}/left") == {8}
    else:
        assert f"{own}/left" not in found
        assert reason in _reason(refused, f"{own}/left/v.mp4")


@pytest.mark.parametrize(
    "stem_map", [None, {"trial1": "trial1"}], ids=["auto", "explicit"]
)
def test_rows_of_two_other_entries_of_one_name_are_not_guessed_between(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> None:
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _add_row(ds, _LEFT, "", x=8, group="g1", sequence="trial1")
    _add_row(ds, _LEFT, "", x=40, group="g2", sequence="trial1")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {}
    assert "g1__trial1, g2__trial1" in refused


@pytest.mark.parametrize(
    "stem_map", [None, {"trial1": "trial1"}], ids=["auto", "explicit"]
)
def test_tracks_imported_under_groups_of_ungrouped_media_are_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stem_map: dict[str, str] | None,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    videos = ds.get_root("media_raw") / "videos"
    videos.mkdir(parents=True)
    write_h264_mp4(videos / "trial1.mp4", frames=_FRAMES)
    _ = ds.index_media([videos], extensions=(".mp4",))
    _ = extract_frames(ds, ExtractFramesParams(method="uniform", n_frames=_EXTRACTED))
    raw = tmp_path / "raw"
    for group, x in (("g1", 8), ("g2", 40)):
        (raw / group).mkdir(parents=True)
        lines = [
            "scorer,s,s,s",
            "bodyparts,nose,nose,nose",
            "coords,x,y,likelihood",
            *(f"{frame},{x}.0,20.0,0.9" for frame in range(_FRAMES)),
        ]
        _ = (raw / group / "trial1.csv").write_text("\n".join(lines) + "\n")
    _ = ds.index_tracks_raw(
        [raw],
        patterns=["*.csv"],
        src_format="deeplabcut",
        group_path_pattern=r"(g\d)/",
        group_path_root=raw,
    )
    ds.convert_all_tracks(params={"fps": 30.0})

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, stem_map)

    assert found == {}
    assert "g1__trial1, g2__trial1" in refused


def test_two_variants_of_one_other_entry_are_one_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _add_row(ds, _LEFT, "", x=8, group="g1", sequence="trial1")
    _add_row(ds, _RIGHT, "", x=40, group="g1", sequence="trial1")

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"trial1": {8}}


def _linking(tmp_path: Path, base: Dataset) -> Dataset:
    """A dataset without data of its own that links *base*."""
    ds = make_dataset(tmp_path / "linking")
    _link(ds, base)
    return ds


def test_a_linking_dataset_reads_the_recordings_of_its_links(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _build(tmp_path, [("a", "s", "", "s"), ("b", "s", "", "s")])
    _add_row(base, _LEFT, "", x=8, group="a")

    found, refused = _convert_or_refuse(
        _linking(tmp_path, base), tmp_path / "out", capsys, None
    )

    assert found == {"a__s": {8}}
    assert "no tracks row of b__s" in refused


def test_a_linking_dataset_takes_no_row_of_a_linked_recording(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _build(tmp_path, [("a", "s", "", "s"), ("b", "s", "", "s")])
    _add_row(base, _LEFT, "", x=8, group="a")
    _drop_frames_of(base, "a")

    found, refused = _convert_or_refuse(
        _linking(tmp_path, base), tmp_path / "out", capsys, None
    )

    assert found == {}
    assert "no tracks row of b__s" in refused


def test_a_linking_dataset_reads_the_cameras_of_its_links(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _dataset(tmp_path)
    _add_row(base, _LEFT, "", x=40)
    method = base.get_root("frames") / "uniform"
    for directory in method.glob("*/s/left"):
        shutil.rmtree(directory)
    index = method / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["camera"] != "left"].to_csv(index, index=False)

    found, refused = _convert_or_refuse(
        _linking(tmp_path, base), tmp_path / "out", capsys, None
    )

    assert found == {}
    assert "several cameras (left, right)" in refused


def test_an_unreachable_link_does_not_stop_a_conversion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(tmp_path, [("a", "s", "", "s")])
    _add_row(ds, _LEFT, "", x=8, group="a")
    other = make_dataset(tmp_path / "other")
    manifest = next(Path(other.base_dir).glob("*.yaml"))
    _ = ds.add_link(DatasetLink(id="other", path=str(manifest)))
    shutil.rmtree(other.base_dir)

    found, _ = _convert_or_refuse(
        Dataset(ds.manifest_path).load(), tmp_path / "out", capsys, None
    )

    assert found == {"a__s": {8}}


@pytest.mark.parametrize("groups", [("a",), ("a", "b")], ids=["one", "two"])
def test_frames_of_an_unknown_entry_are_refused_as_such(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    groups: tuple[str, ...],
) -> None:
    """The media index lists the recordings under other file names, as derivatives."""
    ds = _build(tmp_path, [(group, "s", "", "s") for group in groups])
    for group in groups:
        _add_row(ds, _LEFT, "", x=8, group=group)
    _misplace_frames_row(ds, "")
    index = ds.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows["abs_path"] = rows["abs_path"].str.replace("s.mp4", "original.mp4")
    rows.to_csv(index, index=False)

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "the frames index records no entry" in refused
    assert "extract the frames again" in refused
    assert "no tracks row of" not in refused


def test_a_video_that_reads_no_row_does_not_claim_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(
        tmp_path,
        [
            ("a", "s", "left", "v"),
            ("a", "s", "right", "other"),
            ("c", "s", "", "w"),
        ],
    )
    _add_row(ds, _LEFT, "", x=40, group="b", sequence="imported")
    _add_row(ds, _LEFT, "", x=8, group="a", sequence="imported")

    found, refused = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"v": "imported", "w": "imported"}
    )

    assert found == {"a__s/left": {8}}
    assert "a__imported, b__imported" in refused


def test_a_blank_row_that_another_video_reads_serves_no_video_of_several_cameras(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(
        tmp_path,
        [
            ("a", "s", "left", "v"),
            ("a", "s", "right", "other"),
            ("c", "s", "", "w"),
        ],
    )
    _add_row(ds, _LEFT, "", x=8, sequence="imported")

    found, refused = _convert_or_refuse(
        ds, tmp_path / "out", capsys, {"v": "imported", "w": "imported"}
    )

    assert found == {"c__s": {8}}
    assert "several cameras (left, right)" in refused


def test_a_mapped_entry_of_several_cameras_is_not_guessed_for_an_unnamed_camera(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _build(
        tmp_path,
        [("a", "s", "", "v"), ("b", "t", "left", "l"), ("b", "t", "right", "r")],
    )
    _add_row(ds, _LEFT, "left", x=8, group="b", sequence="t")
    _add_row(ds, _RIGHT, "right", x=40, group="b", sequence="t")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "t"})

    assert found == {}
    assert "b__t has several cameras (left, right)" in refused


def _link(ds: Dataset, other: Dataset, *provides: LinkedKind) -> None:
    """Link *other* into *ds*, for *provides*, or for every kind when none."""
    manifest = next(Path(other.base_dir).glob("*.yaml"))
    link = DatasetLink(id="other", path=str(manifest))
    if provides:
        link = link.model_copy(update={"provides": provides})
    _ = ds.add_link(link)


@pytest.mark.parametrize(
    "provides", [("models",), ("tracks",), ()], ids=["models", "tracks", "all"]
)
@pytest.mark.parametrize("cameras", [("left", "right"), ("top",)], ids=["two", "one"])
def test_a_linked_entry_of_the_same_name_names_no_camera_of_an_own_video(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cameras: tuple[str, ...],
    provides: tuple[LinkedKind, ...],
) -> None:
    other = _build(tmp_path / "base", [("", "trial1", c, "trial1") for c in cameras])
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _add_row(ds, _LEFT, "", x=8, sequence="trial1")
    _link(ds, other, *provides)

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"trial1": {8}}


@pytest.mark.parametrize("provides", ["models", "tracks"])
def test_a_link_without_the_row_records_no_video_of_an_imported_row_s_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], provides: LinkedKind
) -> None:
    other = _build(tmp_path / "base", [("x", "other", "", "v")])
    ds = _build(tmp_path, [("", "s", "", "v")])
    _add_row(ds, _LEFT, "", x=8, sequence="v")
    _link(ds, other, provides)

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"s": {8}}


def test_a_models_link_of_another_uuid_is_not_opened(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("", "q", "", "q")])
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _add_row(ds, _LEFT, "", x=8, sequence="trial1")
    _link(ds, other, "models")
    replacement = make_dataset(tmp_path / "replacement")
    _ = shutil.copy(
        next(Path(replacement.base_dir).glob("*.yaml")),
        next(Path(other.base_dir).glob("*.yaml")),
    )

    found, _ = _convert_or_refuse(
        Dataset(ds.manifest_path).load(), tmp_path / "out", capsys, None
    )

    assert found == {"trial1": {8}}


def test_a_linked_row_that_names_its_camera_serves_an_unnamed_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("", "trial1", "top", "trial1")])
    _add_row(other, _LEFT, "top", x=8, sequence="trial1")
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _link(ds, other)

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {"trial1": {8}}


def test_a_linked_row_is_judged_by_the_cameras_of_its_own_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(
        tmp_path / "base",
        [("", "trial1", "left", "trial1"), ("", "trial1", "right", "trial1")],
    )
    _add_row(other, _LEFT, "", x=8, sequence="trial1")
    ds = _build(tmp_path, [("", "trial1", "", "trial1")])
    _link(ds, other, "tracks")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "several cameras (left, right)" in refused


def test_a_linked_row_of_a_linked_recording_serves_no_other_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("x", "other", "", "v")])
    _add_row(other, _LEFT, "", x=8, group="x", sequence="other")
    ds = _build(tmp_path, [("", "s", "", "v")])
    _link(ds, other, "tracks")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "other"})

    assert found == {}
    assert "may be those of another video named 'v'" in refused


def test_a_video_without_a_frames_row_is_of_a_recording_of_its_rows_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("x", "other", "", "v")])
    _add_row(other, _LEFT, "", x=8, group="x", sequence="other")
    ds = _build(tmp_path, [("", "s", "", "v")])
    _misplace_frames_row(ds, "")
    (ds.get_root("media_raw") / "index.csv").unlink()
    _link(ds, other, "tracks")

    found, _ = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "other"})

    assert list(found.values()) == [{8}]


def test_linked_frames_without_a_frames_row_are_judged_by_their_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("a", "s", "", "v"), ("b", "s", "", "v")])
    _drop_frames_of(other, "b")
    _misplace_frames_row(other, "")
    ds = make_dataset(tmp_path / "linking")
    _add_row(ds, _LEFT, "", x=8, group="a")
    _link(ds, other, "frames")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, {"v": "s"})

    assert found == {}
    assert "extract the frames again" in refused


def test_a_linked_row_is_refused_for_the_cameras_of_an_own_video(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = _build(tmp_path / "base", [("", "s", "", "s")])
    _add_row(other, _LEFT, "", x=8)
    ds = _dataset(tmp_path)
    _link(ds, other, "tracks")

    found, refused = _convert_or_refuse(ds, tmp_path / "out", capsys, None)

    assert found == {}
    assert "several cameras (left, right)" in refused
