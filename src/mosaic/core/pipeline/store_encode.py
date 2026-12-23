"""Decode an imgstore's frames and encode them into one video file.

The encode that ``export-store`` and the playback transcode of a store share. Both
read the store through :func:`~mosaic.core.media.video_io.open_frame_reader` and
write AV1 through mosaic-media's ``FFmpegVideoWriter``, each with its own rate
settings. Where the file is staged and how it is published is the caller's.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic_media import MediaFacts

from mosaic.core.media.store_division import StoreWindow
from mosaic.core.media.video_io import FFmpegVideoWriter, open_frame_reader

_REPORT_EVERY: Final = 25
"""Frames between the calls of *on_frames*."""


@dataclass(frozen=True, slots=True)
class EncodedStore:
    """What one encode of a store wrote.

    Attributes:
        encoder: The encoder that wrote the file.
        written: The frames written.
        expected: The frames that the store reports, of the window when one was given.
    """

    encoder: str
    written: int
    expected: int


def encode_store(
    store: Path,
    dest: Path,
    *,
    facts: MediaFacts | None,
    window: StoreWindow | None,
    av1_crf: int,
    av1_preset: int,
    on_frames: Callable[[int, int], None],
    keyframe_interval: int | None = None,
    faststart: bool = False,
) -> EncodedStore:
    """Decode every frame of *store* in order and encode it into *dest*.

    Frames go out in the reader's order with nothing dropped, duplicated or
    resampled, at the store's own frame rate. Frame *i* of *dest* is frame *i* of
    the store, or of *window* when one is given.

    *keyframe_interval* and *faststart* are the writer's, for a file that a browser
    seeks and starts to play before it has all of it.

    *on_frames* is called with the frames written and the frames expected, every
    few frames. A caller checks for a cancel and reports progress there.

    The caller compares ``written`` with ``expected``. An encode that raises can
    leave a partial *dest*, which is the caller's.
    """
    # A frame read is a raw read. The store branch of open_frame_reader calls no
    # gate at all -- target is the caller's declaration of intent -- and a
    # store's verdict carries nothing to gate on.
    reader = open_frame_reader(store, facts=facts, target="raw", window=window)
    written = 0
    try:
        total = reader.frame_count
        with FFmpegVideoWriter(
            dest,
            width=reader.width,
            height=reader.height,
            fps=reader.fps,
            av1_crf=av1_crf,
            av1_preset=av1_preset,
            keyframe_interval=keyframe_interval,
            faststart=faststart,
        ) as writer:
            # Read inside the block: the writer resolves its encoder when it
            # opens, and the value is what goes in the derivative's index cell.
            encoder_name = writer.encoder_name
            for _, frame in reader:
                writer.write(frame)
                written += 1
                if total and written % _REPORT_EVERY == 0:
                    on_frames(written, total)
    finally:
        reader.close()
    return EncodedStore(
        encoder=encoder_name, written=written, expected=reader.frame_count
    )
