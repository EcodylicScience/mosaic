"""The ``sleap_slp`` converter reads a SLEAP labels file through ``sleap_io``.

The test writes each file with ``sleap_io.save_slp``. None is recorded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pandas as pd
import pytest

from mosaic.core.pipeline.tracks_raw_index import (
    RawEntryNamedTwice,
    read_tracks_raw_index,
)
from mosaic.core.track_converter import (
    EntryHints,
    FrameRateUnknownError,
    get_track_converter,
)
from mosaic.core.track_library.conformance import converter_problems
from mosaic.core.track_library.sleap_slp import (
    SleapSlpConverter,
    SleapSlpParams,
    _video_name,  # pyright: ignore[reportPrivateUsage]
    keypoint_names,
    load_slp,
    slp_sequence_from_stem,
    track_ids,
)
from tests.helpers import (
    SlpInstance,
    make_dataset,
    slp_labels,
    write_pkg_slp,
    write_slp,
)
from tests.helpers.slp_labels import ImageFormat

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from sleap_io.model.labels import Labels
    from sleap_io.model.video import Video

pytest.importorskip("sleap_io")

NAN = math.nan
NODES = ("nose", "tail", "ear")
TRACKS = ("mouse1", "mouse2", "mouse3")
PRECISE = 100.123456789
"""A coordinate that float32 cannot hold, to show the points are read at float64."""


def _user(track: str | None, *points: tuple[float, float]) -> SlpInstance:
    return SlpInstance(track, points)


def _predicted(
    track: str | None, *points: tuple[float, float], scores: tuple[float, ...] = ()
) -> SlpInstance:
    return SlpInstance(track, points, predicted=True, scores=scores or None)


def _file(
    tmp_path: Path,
    frames: dict[int, list[SlpInstance]],
    *,
    provenance: dict[str, object] | None = None,
) -> Path:
    labels = slp_labels(frames, nodes=NODES, tracks=TRACKS, provenance=provenance)
    return write_slp(tmp_path / "clip.slp", labels)


def _convert(
    path: Path,
    params: Mapping[str, object] | None = None,
    *,
    hints: EntryHints | None = None,
) -> pd.DataFrame:
    parsed = SleapSlpParams.model_validate({"fps": 10.0, **(params or {})})
    return SleapSlpConverter().convert(path, parsed, hints or EntryHints())


def _basic_frames() -> dict[int, list[SlpInstance]]:
    return {
        2: [
            _user("mouse1", (PRECISE, 20.0), (30.0, 40.0), (50.0, 60.0)),
            _user("mouse2", (1.0, 2.0), (3.0, 4.0), (5.0, 6.0)),
        ],
        5: [
            _user("mouse1", (10.0, 11.0), (NAN, NAN), (14.0, 15.0)),
            _predicted(
                "mouse2",
                (7.0, 8.0),
                (9.0, 10.0),
                (11.0, 12.0),
                scores=(0.9, 0.8, 0.7),
            ),
        ],
        7: [],
        9: [_user("mouse1", (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))],
    }


def _rows(table: pd.DataFrame, track: int) -> pd.DataFrame:
    return table[table["id"] == track].reset_index(drop=True)


def _cell(table: pd.DataFrame, row: int, column: str) -> float:
    return float(table[column].to_numpy(dtype=np.float64)[row])


def test_points_are_float64_and_ids_are_track_indices(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path, _basic_frames()))

    first = _rows(table, 0)
    assert first["frame"].tolist() == [2, 5, 9]
    assert first["poseX0"].dtype == np.float64
    assert _cell(first, 0, "poseX0") == PRECISE
    assert _cell(first, 0, "poseY2") == 60.0
    assert set(table["track_name"]) == {"mouse1", "mouse2"}
    assert _rows(table, 1)["track_name"].unique().tolist() == ["mouse2"]
    assert sorted(table["id"].unique()) == [0, 1]


def test_a_missing_keypoint_is_nan_and_x_y_average_the_rest(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path, _basic_frames()))

    second = _rows(table, 0)
    assert math.isnan(_cell(second, 1, "poseX1"))
    assert math.isnan(_cell(second, 1, "poseY1"))
    assert _cell(second, 1, "X") == 12.0
    assert _cell(second, 1, "Y") == 13.0


def test_a_frame_without_instances_has_no_row(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path, _basic_frames()))

    assert 7 not in set(table["frame"])
    assert table["time"].tolist() == [f / 10.0 for f in table["frame"]]


def test_scores_are_nan_where_the_file_has_none(tmp_path: Path) -> None:
    table = _convert(_file(tmp_path, _basic_frames()))

    predicted = _rows(table, 1)
    assert [_cell(predicted, 1, f"poseP{k}") for k in range(3)] == [0.9, 0.8, 0.7]
    assert table.loc[table["frame"] == 2, "poseP0"].isna().all()


def test_a_file_without_a_labeled_instance_gives_an_empty_table(
    tmp_path: Path,
) -> None:
    table = _convert(_file(tmp_path, {3: []}))

    assert len(table) == 0
    assert {"frame", "time", "id", "group", "sequence"} <= set(table.columns)


def test_group_and_sequence_come_from_the_hints(tmp_path: Path) -> None:
    path = _file(tmp_path, _basic_frames())

    named = _convert(path, hints=EntryHints(group="lab", sequence="v1"))
    unnamed = _convert(path)

    assert set(named["group"]) == {"lab"}
    assert set(named["sequence"]) == {"v1"}
    assert set(unnamed["sequence"]) == {"clip"}


# --- keypoints and aliases -------------------------------------------------


def test_unset_keypoints_write_the_skeleton_in_order(tmp_path: Path) -> None:
    path = _file(tmp_path, _basic_frames())

    table = _convert(path)

    assert [c for c in table.columns if c.startswith("poseX")] == [
        "poseX0",
        "poseX1",
        "poseX2",
    ]
    assert keypoint_names(load_slp(path), SleapSlpParams()) == list(NODES)


def test_keypoints_select_in_their_order_and_a_missing_node_is_nan(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, _basic_frames())
    params: dict[str, object] = {"keypoints": ["ear", "nose", "wing"]}

    table = _convert(path, params)

    first = _rows(table, 0)
    assert (_cell(first, 0, "poseX0"), _cell(first, 0, "poseX1")) == (50.0, PRECISE)
    assert math.isnan(_cell(first, 0, "poseX2"))
    assert math.isnan(_cell(first, 0, "poseP2"))
    assert _cell(first, 0, "X") == (50.0 + PRECISE) / 2
    assert keypoint_names(load_slp(path), SleapSlpParams.model_validate(params)) == [
        "ear",
        "nose",
        "wing",
    ]


def test_aliases_rename_a_node_before_the_selection(tmp_path: Path) -> None:
    path = _file(tmp_path, _basic_frames())
    params: dict[str, object] = {
        "keypoints": ["ear_left", "nose"],
        "aliases": {"ear": "ear_left"},
    }

    table = _convert(path, params)

    assert _cell(_rows(table, 0), 0, "poseX0") == 50.0
    assert keypoint_names(load_slp(path), SleapSlpParams.model_validate(params)) == [
        "ear_left",
        "nose",
    ]


def test_aliases_without_keypoints_name_the_whole_skeleton(tmp_path: Path) -> None:
    path = _file(tmp_path, _basic_frames())
    params = SleapSlpParams(aliases={"nose": "snout"})

    assert keypoint_names(load_slp(path), params) == ["snout", "tail", "ear"]


def test_aliases_that_give_two_nodes_one_name_are_refused(tmp_path: Path) -> None:
    path = _file(tmp_path, _basic_frames())

    with pytest.raises(ValueError, match="nose"):
        _ = _convert(path, {"aliases": {"ear": "nose"}})


def test_repeated_keypoints_are_refused() -> None:
    with pytest.raises(ValueError, match="nose"):
        _ = SleapSlpParams(keypoints=["nose", "nose"])


# --- instances policy ------------------------------------------------------


def _both_kinds() -> dict[int, list[SlpInstance]]:
    return {
        4: [
            _predicted("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
            _user("mouse1", (2.0, 2.0), (2.0, 2.0), (2.0, 2.0)),
        ],
        6: [_predicted("mouse1", (3.0, 3.0), (3.0, 3.0), (3.0, 3.0))],
        8: [_user("mouse1", (4.0, 4.0), (4.0, 4.0), (4.0, 4.0))],
    }


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("user", [2.0, 3.0, 4.0]), ("predicted", [1.0, 3.0, 4.0])],
)
def test_instances_chooses_between_a_user_and_a_predicted_instance(
    tmp_path: Path, policy: str, expected: list[float]
) -> None:
    table = _convert(_file(tmp_path, _both_kinds()), {"instances": policy})

    assert table["frame"].tolist() == [4, 6, 8]
    assert table["poseX0"].tolist() == expected


def test_instances_refuse_names_the_frame_and_the_track(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"frame 4.*mouse1"):
        _ = _convert(_file(tmp_path, _both_kinds()), {"instances": "refuse"})


def test_instances_refuse_accepts_a_file_with_one_kind_per_slot(
    tmp_path: Path,
) -> None:
    frames = {k: v for k, v in _both_kinds().items() if k != 4}

    table = _convert(_file(tmp_path, frames), {"instances": "refuse"})

    assert table["frame"].tolist() == [6, 8]


def test_two_instances_of_one_track_on_a_frame_are_refused(tmp_path: Path) -> None:
    twice = {
        3: [
            _user("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
            _user("mouse1", (2.0, 2.0), (2.0, 2.0), (2.0, 2.0)),
        ]
    }

    with pytest.raises(ValueError, match=r"frame 3.*mouse1"):
        _ = _convert(_file(tmp_path, twice))


# --- the rate ladder -------------------------------------------------------


def _times(
    path: Path,
    params: Mapping[str, object] | None = None,
    hints: EntryHints | None = None,
) -> list[float]:
    parsed = SleapSlpParams.model_validate(params or {})
    table = SleapSlpConverter().convert(path, parsed, hints or EntryHints())
    return table["time"].tolist()


def _rate_file(tmp_path: Path, provenance: dict[str, object]) -> Path:
    return _file(
        tmp_path,
        {20: [_user("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0))]},
        provenance=provenance,
    )


def test_the_rate_is_fps_then_the_provenance_key_then_the_media_then_the_fallback(
    tmp_path: Path,
) -> None:
    path = _rate_file(tmp_path, {"frames_per_second": 40.0})
    hints = EntryHints(fps=30.0)
    key = {"rate_key": "frames_per_second", "fallback_fps": 2.0}

    assert _times(path, {**key, "fps": 5.0}, hints) == [4.0]
    assert _times(path, key, hints) == [0.5]
    assert _times(path, {"fallback_fps": 2.0}, hints) == [20 / 30.0]
    assert _times(path, {"fallback_fps": 2.0}) == [10.0]
    assert _times(path, {**key, "rate_key": "absent"}, hints) == [20 / 30.0]


def test_a_conversion_with_no_rate_is_refused(tmp_path: Path) -> None:
    path = _rate_file(tmp_path, {"frames_per_second": 40.0})

    with pytest.raises(FrameRateUnknownError):
        _ = _times(path)


@pytest.mark.parametrize("value", ["fast", 0.0, -3.0, True])
def test_a_provenance_rate_that_is_no_positive_number_is_refused(
    tmp_path: Path, value: object
) -> None:
    path = _rate_file(tmp_path, {"frames_per_second": value})

    with pytest.raises(ValueError, match="frames_per_second"):
        _ = _times(path, {"rate_key": "frames_per_second"})


# --- empty frames and frames_read -----------------------------------------


def test_keep_empty_frames_writes_every_track_on_every_frame(tmp_path: Path) -> None:
    frames = {
        2: [_user("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0))],
        4: [],
        6: [_user("mouse2", (2.0, 2.0), (2.0, 2.0), (2.0, 2.0))],
    }
    path = _file(tmp_path, frames)

    table = _convert(path, {"keep_empty_frames": True})

    assert len(table) == 3 * 7
    for track in (0, 1, 2):
        assert _rows(table, track)["frame"].tolist() == list(range(7))
    absent = _rows(table, 2)
    assert absent["poseX0"].isna().all()
    assert absent["X"].isna().all()
    assert absent["poseP0"].isna().all()
    assert _cell(_rows(table, 0), 2, "poseX0") == 1.0
    assert math.isnan(_cell(_rows(table, 0), 3, "poseX0"))


def test_frames_read_is_the_highest_frame_index_plus_one(tmp_path: Path) -> None:
    converter = SleapSlpConverter()
    frames = {2: [_user("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0))], 9: []}

    assert converter.frames_read(_file(tmp_path, frames)) == 10


def test_frames_read_of_a_file_with_no_labeled_frame_is_zero(tmp_path: Path) -> None:
    assert SleapSlpConverter().frames_read(_file(tmp_path, {})) == 0


# --- refusals --------------------------------------------------------------


def _labels_of_two_videos() -> Labels:
    from sleap_io.model.instance import Instance
    from sleap_io.model.labeled_frame import LabeledFrame
    from sleap_io.model.video import Video

    labels = slp_labels(_basic_frames(), nodes=NODES, tracks=TRACKS)
    other = Video(filename="other.mp4", open_backend=False)
    labels.videos.append(other)
    points = np.asarray([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)])
    instance = Instance.from_numpy(points, labels.skeletons[0], track=labels.tracks[0])
    labels.append(LabeledFrame(other, 0, [instance]))
    return labels


def test_a_file_with_several_videos_is_refused_with_their_names(
    tmp_path: Path,
) -> None:
    path = write_slp(tmp_path / "two.slp", _labels_of_two_videos())

    with pytest.raises(ValueError, match="2 videos") as refused:
        _ = _convert(path)

    message = str(refused.value)
    assert str(path) in message
    assert "video.mp4" in message
    assert "other.mp4" in message
    assert "one video per file" in message
    assert "file of their own" in message


def test_a_package_with_several_videos_is_refused_with_their_names(
    tmp_path: Path,
) -> None:
    path = write_pkg_slp(tmp_path / "two.pkg.slp", _labels_of_two_videos(), "png")

    with pytest.raises(ValueError, match="2 videos") as refused:
        _ = _convert(path)

    message = str(refused.value)
    assert "video_frames" in message
    assert "other_frames" in message


def test_a_video_is_named_by_its_file_name() -> None:
    from sleap_io.model.video import Video

    video = Video(filename="/data/a/video.mp4", open_backend=False)

    assert _video_name(video, 0) == "video.mp4"


def test_an_image_sequence_is_named_by_the_folder_of_its_first_image() -> None:
    from sleap_io.model.video import Video

    video = Video(
        filename=["/data/frames/000000.png", "/data/frames/000001.png"],
        open_backend=False,
    )

    assert _video_name(video, 0) == "frames"


def _embedded(source: Video | None) -> Video:
    from sleap_io.model.video import Video

    return Video(
        filename="/data/a/clip.pkg.slp", source_video=source, open_backend=False
    )


def test_an_embedded_video_is_named_by_its_source_video() -> None:
    from sleap_io.model.video import Video

    source = Video(filename="/data/a/original.mp4", open_backend=False)

    assert _video_name(_embedded(source), 0) == "original.mp4"


def test_an_embedded_video_without_a_source_is_named_by_its_index() -> None:
    assert _video_name(_embedded(None), 0) == "embedded video 0"
    assert _video_name(_embedded(None), 2) == "embedded video 2"


def test_a_file_with_several_skeletons_is_refused(tmp_path: Path) -> None:
    from sleap_io.model.skeleton import Node, Skeleton

    labels = slp_labels(_basic_frames(), nodes=NODES, tracks=TRACKS)
    labels.skeletons.append(Skeleton([Node("other")]))
    path = write_slp(tmp_path / "two.slp", labels)

    with pytest.raises(ValueError, match="2 skeletons"):
        _ = _convert(path)


def test_two_tracks_with_one_name_are_refused(tmp_path: Path) -> None:
    from sleap_io.model.instance import Track

    labels = slp_labels(_basic_frames(), nodes=NODES, tracks=TRACKS)
    labels.tracks.append(Track("mouse1"))
    path = write_slp(tmp_path / "twin.slp", labels)

    with pytest.raises(ValueError, match="mouse1"):
        _ = _convert(path)


def test_an_untracked_instance_is_refused_unless_it_is_dropped(tmp_path: Path) -> None:
    frames = {
        3: [
            _user("mouse1", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)),
            _user(None, (2.0, 2.0), (2.0, 2.0), (2.0, 2.0)),
        ]
    }
    path = _file(tmp_path, frames)

    with pytest.raises(ValueError, match=r"frame 3.*track"):
        _ = _convert(path)
    dropped = _convert(path, {"untracked": "drop"})

    assert dropped["id"].tolist() == [0]


def test_track_ids_are_the_positions_in_the_file(tmp_path: Path) -> None:
    labels = load_slp(_file(tmp_path, _basic_frames()))

    assert track_ids(labels) == {"mouse1": 0, "mouse2": 1, "mouse3": 2}


# --- identity and conformance ---------------------------------------------


def test_the_run_id_moves_with_keypoints_and_aliases(tmp_path: Path) -> None:
    ds = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))

    def variant(**params: object) -> str:
        return ds.track_conversion_variant("sleap_slp", params)

    plain = variant()
    assert variant() == plain
    assert variant(keypoints=["nose"]) != plain
    assert variant(keypoints=["nose"]) != variant(keypoints=["tail"])
    assert variant(keypoints=["nose", "tail"]) != variant(keypoints=["tail", "nose"])
    assert variant(aliases={"nose": "snout"}) != plain


def test_the_converter_is_registered_and_conforms(tmp_path: Path) -> None:
    sample = _file(tmp_path, _basic_frames())

    assert isinstance(get_track_converter("sleap_slp"), SleapSlpConverter)
    assert converter_problems(SleapSlpConverter, sample, SleapSlpParams(fps=10.0)) == []


def test_a_slp_file_converts_through_a_dataset(tmp_path: Path) -> None:
    ds = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))
    raw = ds.base_dir / "raw"
    raw.mkdir()
    _ = write_slp(
        raw / "clip.slp",
        slp_labels(_basic_frames(), nodes=NODES, tracks=TRACKS),
    )

    ds.index_tracks_raw([raw], patterns=["*.slp"], src_format="sleap_slp")
    ds.convert_all_tracks(params={"fps": 10.0})

    parquets = sorted(ds.get_root("tracks").rglob("*.parquet"))
    assert [p.stem for p in parquets] == ["clip"]
    assert set(pd.read_parquet(parquets[0])["track_name"]) == {"mouse1", "mouse2"}


# --- a package that sleap-io wrote ----------------------------------------

PACKAGE_FRAMES = {
    3: [
        _user("mouse1", (1.0, 2.0), (3.0, 4.0), (5.0, 6.0)),
        _predicted(
            "mouse2", (7.0, 8.0), (9.0, 10.0), (11.0, 12.0), scores=(0.9, 0.8, 0.7)
        ),
    ],
    7: [_user("mouse1", (10.0, 11.0), (12.0, 13.0), (14.0, 15.0))],
}
"""The frames of a package: a user and a predicted instance, and the last frame at 7."""


def _package(tmp_path: Path, image_format: ImageFormat) -> Path:
    labels = slp_labels(PACKAGE_FRAMES, nodes=NODES, tracks=TRACKS)
    return write_pkg_slp(tmp_path / "clip.pkg.slp", labels, image_format)


@pytest.mark.parametrize("image_format", ["png", "hdf5"])
def test_a_package_stores_its_frames_in_the_requested_format(
    tmp_path: Path, image_format: ImageFormat
) -> None:
    path = _package(tmp_path, image_format)

    with h5py.File(path, "r") as handle:
        stored = handle["video0/video"].attrs["format"]
        assert (
            stored.decode() if isinstance(stored, bytes) else stored
        ) == image_format
        assert "video0/frame_numbers" in handle
        assert (
            "json" in handle["video0/source_video"].attrs
            or "video0/source_video/json" in handle
        )


@pytest.mark.parametrize("image_format", ["png", "hdf5"])
def test_a_package_converts_as_the_slp_it_packages(
    tmp_path: Path, image_format: ImageFormat
) -> None:
    plain = write_slp(
        tmp_path / "clip.slp",
        slp_labels(PACKAGE_FRAMES, nodes=NODES, tracks=TRACKS),
    )
    package = _package(tmp_path, image_format)
    hints = EntryHints(sequence="clip")

    expected = _convert(plain, hints=hints)
    table = _convert(package, hints=hints)

    pd.testing.assert_frame_equal(table, expected)
    assert sorted(table["frame"].unique()) == [3, 7]


@pytest.mark.parametrize("image_format", ["png", "hdf5"])
def test_frames_read_of_a_package_is_the_highest_frame_index_plus_one(
    tmp_path: Path, image_format: ImageFormat
) -> None:
    assert SleapSlpConverter().frames_read(_package(tmp_path, image_format)) == 8


# --- the entry a package names ---------------------------------------------


@pytest.mark.parametrize(
    ("stem", "sequence"),
    [
        ("clip.pkg", "clip"),
        ("clip", "clip"),
        ("clip.v2", "clip.v2"),
        ("clip.pkg.pkg", "clip.pkg"),
        (".pkg", ".pkg"),
    ],
)
def test_a_package_stem_names_its_sequence_without_pkg(
    stem: str, sequence: str
) -> None:
    assert slp_sequence_from_stem(stem) == sequence
    assert SleapSlpConverter().sequence_from_stem(stem) == sequence


def _raw_dataset(tmp_path: Path) -> tuple[Dataset, Path]:
    ds = make_dataset((tmp_path / "ds").resolve(), roots=("tracks_raw", "tracks"))
    raw = ds.base_dir / "raw"
    raw.mkdir()
    return ds, raw


def test_a_package_scans_as_the_entry_without_pkg_and_converts(
    tmp_path: Path,
) -> None:
    ds, raw = _raw_dataset(tmp_path)
    _ = write_pkg_slp(
        raw / "clip.pkg.slp",
        slp_labels(PACKAGE_FRAMES, nodes=NODES, tracks=TRACKS),
        "png",
    )

    index = ds.index_tracks_raw([raw], patterns=["*.slp"], src_format="sleap_slp")
    ds.convert_all_tracks(params={"fps": 10.0})

    rows = read_tracks_raw_index(index)
    assert [(row["group"], row["sequence"]) for row in rows] == [("", "clip")]
    parquets = sorted(ds.get_root("tracks").rglob("*.parquet"))
    assert [p.stem for p in parquets] == ["clip"]


def test_a_labels_file_beside_its_package_is_refused_before_the_index_is_written(
    tmp_path: Path,
) -> None:
    ds, raw = _raw_dataset(tmp_path)
    labels = slp_labels(PACKAGE_FRAMES, nodes=NODES, tracks=TRACKS)
    _ = write_slp(raw / "clip.slp", labels)
    _ = write_pkg_slp(raw / "clip.pkg.slp", labels, "png")

    with pytest.raises(RawEntryNamedTwice):
        _ = ds.index_tracks_raw([raw], patterns=["*.slp"], src_format="sleap_slp")

    index = ds.index_tracks_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp",
        exclude_patterns=["*.pkg.slp"],
    )
    assert [row["sequence"] for row in read_tracks_raw_index(index)] == ["clip"]


def test_a_package_converted_with_no_hints_is_named_without_pkg(
    tmp_path: Path,
) -> None:
    package = _package(tmp_path, "png")

    table = _convert(package)

    assert set(table["sequence"]) == {"clip"}
