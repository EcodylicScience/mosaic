"""The SLEAP labels-file reader refuses a file it cannot read safely."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.safe_load import (
    LIMIT_VARIABLE,
    TRUST_VARIABLE,
    UnsafeRawFileError,
)
from mosaic.core.track_library.sleap_slp import (
    SleapSlpConverter,
    SleapSlpParams,
    load_slp,
)
from tests.helpers import SlpInstance, slp_labels, write_pkg_slp, write_slp
from tests.helpers.slp_labels import ImageFormat

pytest.importorskip("sleap_io")

NODES = ("nose", "tail")
TRACKS = ("a", "b")


@pytest.fixture(autouse=True)
def untrusted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each case without the trust flag that the suite sets."""
    monkeypatch.delenv(TRUST_VARIABLE, raising=False)


def _instance(track: str, *, predicted: bool = False) -> SlpInstance:
    return SlpInstance(track, ((1.0, 2.0), (3.0, 4.0)), predicted=predicted)


def _file(tmp_path: Path, frames: dict[int, list[SlpInstance]]) -> Path:
    labels = slp_labels(frames, nodes=NODES, tracks=TRACKS)
    return write_slp(tmp_path / "clip.slp", labels)


def _convert(path: Path) -> None:
    _ = SleapSlpConverter().convert(
        path, SleapSlpParams(fps=10.0), EntryHints(group="g", sequence="s")
    )


def test_a_frame_index_that_needs_a_table_past_the_limit_is_refused(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, {2_000_000_000: [_instance("a")]})

    with pytest.raises(UnsafeRawFileError, match="as arrays and a table"):
        _convert(path)


DENSE_BYTES = 1000 * 2 * (6 * 2 + 8) * 8
"""1000 frames, 2 tracks, 2 keypoints: 6 * keypoints + 8 values of 8 bytes."""


def test_the_dense_table_fits_a_limit_at_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(tmp_path, {999: [_instance("a")]})
    monkeypatch.setenv(LIMIT_VARIABLE, str(DENSE_BYTES))

    _convert(path)


def test_the_dense_table_counts_every_track_and_keypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(tmp_path, {999: [_instance("a")]})
    monkeypatch.setenv(LIMIT_VARIABLE, str(DENSE_BYTES - 1))

    with pytest.raises(UnsafeRawFileError, match="as arrays and a table"):
        _convert(path)


def test_a_huge_frame_index_has_a_frame_count(tmp_path: Path) -> None:
    path = _file(tmp_path, {2_000_000_000: [_instance("a")]})

    assert SleapSlpConverter().frames_read(path) == 2_000_000_001


@pytest.mark.parametrize("member", ["points", "pred_points", "frames", "tracks_json"])
def test_a_member_linked_to_another_file_is_refused(
    tmp_path: Path, member: str
) -> None:
    path = _file(tmp_path, {3: [_instance("a"), _instance("b", predicted=True)]})
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as handle:
        _ = handle.create_dataset(member, data=[0])
    with h5py.File(path, "a") as handle:
        del handle[member]
        handle[member] = h5py.ExternalLink(str(other), f"/{member}")

    with pytest.raises(UnsafeRawFileError, match="link") as caught:
        _ = load_slp(path)

    assert caught.value.member == member


def test_every_reader_of_a_file_refuses_a_linked_member(tmp_path: Path) -> None:
    path = _file(tmp_path, {3: [_instance("a")]})
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as handle:
        _ = handle.create_dataset("points", data=[0])
    with h5py.File(path, "a") as handle:
        del handle["points"]
        handle["points"] = h5py.ExternalLink(str(other), "/points")

    with pytest.raises(UnsafeRawFileError, match="link"):
        _convert(path)
    with pytest.raises(UnsafeRawFileError, match="link"):
        _ = SleapSlpConverter().frames_read(path)


def test_an_oversized_member_is_refused_unread(tmp_path: Path) -> None:
    path = _file(tmp_path, {3: [_instance("a")]})
    with h5py.File(path, "a") as handle:
        del handle["instances"]
        _ = handle.create_dataset(
            "instances", shape=(2**20, 2**20), dtype="<f8", chunks=(1, 1024)
        )

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = load_slp(path)


def test_a_file_with_events_and_json_members_passes_the_guards(
    tmp_path: Path,
) -> None:
    from sleap_io.model.event import UserEvent

    labels = slp_labels({3: [_instance("a")]}, nodes=NODES, tracks=TRACKS)
    labels.events.append(
        UserEvent("approach", labels.videos[0], 3, 4, subject=labels.tracks[0])
    )
    path = write_slp(tmp_path / "events.slp", labels)

    assert len(load_slp(path).events) == 1


def _embedded_video(path: Path) -> None:
    with h5py.File(path, "a") as handle:
        _ = handle.create_dataset(
            "video0/video",
            shape=(1,),
            dtype=np.dtype("O", metadata={"vlen": np.dtype("uint8")}),
        )


def test_an_embedded_video_member_passes_the_guards(tmp_path: Path) -> None:
    path = _file(tmp_path, {3: [_instance("a")]})
    _embedded_video(path)

    assert len(load_slp(path).labeled_frames) == 1


def test_a_link_inside_an_embedded_video_is_refused(tmp_path: Path) -> None:
    path = _file(tmp_path, {3: [_instance("a")]})
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as handle:
        _ = handle.create_dataset("source", data=[0])
    with h5py.File(path, "a") as handle:
        handle["video0/source_video"] = h5py.ExternalLink(str(other), "/source")

    with pytest.raises(UnsafeRawFileError, match="link") as caught:
        _ = load_slp(path)

    assert caught.value.member == "video0/source_video"


def test_an_oversized_source_video_member_of_an_embedded_video_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(tmp_path, {3: [_instance("a")]})
    _embedded_video(path)
    with h5py.File(path, "a") as handle:
        handle["video0/source_video/json"] = np.bytes_(b" " * 200_000)
    monkeypatch.setenv(LIMIT_VARIABLE, "60000")

    with pytest.raises(UnsafeRawFileError, match=LIMIT_VARIABLE):
        _ = load_slp(path)


@pytest.mark.parametrize("image_format", ["png", "hdf5"])
def test_a_package_that_sleap_io_wrote_passes_the_guards(
    tmp_path: Path, image_format: ImageFormat
) -> None:
    labels = slp_labels(
        {3: [_instance("a")], 7: [_instance("b", predicted=True)]},
        nodes=NODES,
        tracks=TRACKS,
    )
    path = write_pkg_slp(tmp_path / "clip.pkg.slp", labels, image_format)

    assert len(load_slp(path).labeled_frames) == 2
