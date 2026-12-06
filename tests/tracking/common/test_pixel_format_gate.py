"""Test the refusal of a file whose pixel format a tool's decoder does not read.

TRex opens video through ffmpeg with hardware acceleration, and NVDEC decodes H.264
only as 8-bit 4:2:0. A 4:4:4 file opens, fails on its first frame, and TRex then
reads zero frames and stops with an error about segmentation. The check reads the
file's header, so no test here needs a GPU or a TRex environment.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.tracking_roots import (
    TRACKING_ROOTS,
    ToolCodecError,
    ToolDecoder,
)
from mosaic.tracking.common.tool_input import refuse_undecodable_codec

from tests.helpers import CHILD_TIMEOUT_SECONDS, make_dataset

_TREX_KINDS = ("trex", "trex-convert")


def _write_h264(path: Path, pixel_format: str) -> Path:
    """Write a short H.264 clip in *pixel_format*, and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = "high444" if pixel_format == "yuv444p" else "high10"
    arguments = ["-profile:v", profile] if pixel_format != "yuv420p" else []
    _ = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x48:r=5:d=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            pixel_format,
            *arguments,
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    return path


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.mark.parametrize("kind", _TREX_KINDS)
def test_trex_is_refused_a_4_4_4_h264_file_with_its_format_and_the_remedy(
    kind: str, tmp_path: Path, ds: Dataset
) -> None:
    clip = _write_h264(tmp_path / "clip444.mp4", "yuv444p")

    with pytest.raises(ToolCodecError) as refused:
        refuse_undecodable_codec(ds, clip, kind=kind, group="g", sequence="s")

    message = str(refused.value)
    assert f"[{kind}] (g, s) resolves to clip444.mp4" in message
    assert "yuv444p" in message
    assert "h264" in message
    assert "yuv420p" in message
    assert "MOSAIC_ALLOW_TOOL_PIXEL_FORMATS=yuv444p" in message


def test_trex_is_refused_a_10_bit_h264_file(tmp_path: Path, ds: Dataset) -> None:
    clip = _write_h264(tmp_path / "clip10.mp4", "yuv420p10le")

    with pytest.raises(ToolCodecError, match="yuv420p10le"):
        refuse_undecodable_codec(ds, clip, kind="trex", group="g", sequence="s")


@pytest.mark.parametrize("kind", _TREX_KINDS)
def test_trex_is_handed_an_8_bit_4_2_0_h264_file(
    kind: str, tmp_path: Path, ds: Dataset
) -> None:
    clip = _write_h264(tmp_path / "clip420.mp4", "yuv420p")

    refuse_undecodable_codec(ds, clip, kind=kind, group="g", sequence="s")


@pytest.mark.parametrize("kind", ["ultralytics", "infer-pose", "sleap", "litpose"])
def test_a_tool_that_declares_no_pixel_formats_is_handed_a_4_4_4_file(
    kind: str, tmp_path: Path, ds: Dataset
) -> None:
    """Software decoders read it, as the Ultralytics tracker does on these videos."""
    clip = _write_h264(tmp_path / "clip444.mp4", "yuv444p")

    refuse_undecodable_codec(ds, clip, kind=kind, group="g", sequence="s")


def test_the_override_hands_trex_a_4_4_4_file(
    tmp_path: Path, ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TRex environment that decodes in software reads the file."""
    clip = _write_h264(tmp_path / "clip444.mp4", "yuv444p")
    monkeypatch.setenv("MOSAIC_ALLOW_TOOL_PIXEL_FORMATS", "YUV444P, gbrp")

    refuse_undecodable_codec(ds, clip, kind="trex", group="g", sequence="s")


def test_the_codec_override_does_not_hand_over_a_pixel_format(
    tmp_path: Path, ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = _write_h264(tmp_path / "clip444.mp4", "yuv444p")
    monkeypatch.setenv("MOSAIC_ALLOW_TOOL_CODECS", "h264")

    with pytest.raises(ToolCodecError, match="yuv444p"):
        refuse_undecodable_codec(ds, clip, kind="trex", group="g", sequence="s")


def test_a_file_whose_header_does_not_read_is_handed_to_trex(
    tmp_path: Path, ds: Dataset
) -> None:
    clip = tmp_path / "broken.mp4"
    _ = clip.write_bytes(b"not a video")

    refuse_undecodable_codec(ds, clip, kind="trex", group="g", sequence="s")


def test_only_the_trex_roots_declare_pixel_formats() -> None:
    declared = {
        kind: root.decoder.pixel_formats
        for kind, root in TRACKING_ROOTS.items()
        if root.decoder.pixel_formats
    }
    assert set(declared) == set(_TREX_KINDS)
    assert declared["trex"] == {"h264": frozenset({"yuv420p", "yuvj420p"})}
    assert declared["trex-convert"] == declared["trex"]


def test_a_codec_declared_with_no_pixel_format_is_refused() -> None:
    with pytest.raises(ValueError, match="no pixel format"):
        _ = ToolDecoder(stack="a decoder", pixel_formats={"h264": frozenset()})
