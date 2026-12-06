"""A stand-in for the ffmpeg build's list of encoders."""

from __future__ import annotations

from collections.abc import Callable

__all__ = ["encoders_listed"]


def encoders_listed(*names: str) -> Callable[[str], bool]:
    """Return an ``encoder_available`` that lists only *names*."""

    def available(name: str) -> bool:
        return name in names

    return available
