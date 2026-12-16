"""The writer of an interaction crop, one codec on every host.

Both the color and the gray crop go through OpenCV's ``mp4v``. A host whose
OpenCV cannot open that encoder refuses the crop and names it, in place of
writing another codec under the same run id.
"""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from mosaic.behavior.visualization_library import helpers, interaction_crop

_SIZE = 32
_FRAMES = 6


def _codec_of(path: Path) -> str:
    with av.open(str(path)) as container:
        return container.streams.video[0].codec_context.name


def _write(writer: cv2.VideoWriter, *, color: bool) -> None:
    shape = (_SIZE, _SIZE, 3) if color else (_SIZE, _SIZE)
    frame = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    for _ in range(_FRAMES):
        _ = writer.write(frame)
    writer.release()


@pytest.mark.parametrize("color", [True, False])
def test_a_crop_is_written_as_mp4v(tmp_path: Path, color: bool) -> None:
    path = tmp_path / "crop.mp4"

    writer = interaction_crop.crop_writer(path, _SIZE, _SIZE, 10.0, color=color)
    _write(writer, color=color)

    assert _codec_of(path) == "mpeg4"


def test_a_color_crop_does_not_ask_for_an_av1_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mosaic_media.io as media_io

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("av1_nvenc probe failed")

    monkeypatch.setattr(media_io, "FFmpegVideoWriter", refuse)
    path = tmp_path / "crop.mp4"

    writer = interaction_crop.crop_writer(path, _SIZE, _SIZE, 10.0, color=True)
    _write(writer, color=True)

    assert _codec_of(path) == "mpeg4"


@pytest.mark.parametrize("color", [True, False])
def test_a_host_without_the_mp4v_encoder_refuses_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, color: bool
) -> None:
    class _Closed:
        def __init__(self, *args: object, **kwargs: object) -> None: ...

        def isOpened(self) -> bool:
            return False

    monkeypatch.setattr(helpers.cv2, "VideoWriter", _Closed)

    with pytest.raises(RuntimeError, match="mp4v"):
        _ = interaction_crop.crop_writer(
            tmp_path / "crop.mp4", _SIZE, _SIZE, 10.0, color=color
        )
