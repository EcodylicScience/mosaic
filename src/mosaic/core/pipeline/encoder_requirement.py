"""Refuse an encode that the ffmpeg on ``PATH`` cannot do, naming the encoder.

An op that encodes with a named ffmpeg encoder asks :func:`require_encoder` before
it decodes or writes anything. Without the check, a build that lacks the encoder
fails in the middle of the encode with ffmpeg's own text, which says
``Unknown encoder`` or ``Unrecognized option 'crf'`` and not what to install.
"""

from __future__ import annotations

from typing import Final

from mosaic_media.hwaccel import encoder_available
from mosaic_media.transcode import TranscodeError

__all__ = ["require_encoder"]

_GPL_ENCODERS: Final = frozenset({"libx264", "libx265"})
"""The encoders that no LGPL build of ffmpeg includes."""


def require_encoder(encoder: str, *, reason: str, advice: str = "") -> None:
    """Refuse the encode when ffmpeg does not list *encoder*.

    Args:
        encoder: The ffmpeg encoder name, such as ``libx264``.
        reason: What needs the encoder, as a clause that the message continues
            after a comma.
        advice: Any alternative that spares the caller the encoder, a sentence
            placed before the instruction to install one.

    Raises:
        TranscodeError: If ffmpeg is not on ``PATH``, or does not list *encoder*.
    """
    if encoder_available(encoder):
        return
    message = (
        f"{reason}, and the ffmpeg on PATH is missing or built without {encoder}. "
        f"{advice + ' ' if advice else ''}Install an ffmpeg that includes {encoder}."
    )
    if encoder in _GPL_ENCODERS:
        message += " An LGPL build of ffmpeg never includes libx264 or libx265."
    raise TranscodeError(message)
