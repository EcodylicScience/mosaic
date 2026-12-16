"""Clocks a test substitutes for ``datetime`` in the module under test."""

from __future__ import annotations

from datetime import datetime, timezone


class NoonClock:
    """A clock that reads the same second every time."""

    @staticmethod
    def now(tz: timezone) -> datetime:
        return datetime(2026, 11, 27, 12, 0, 0, tzinfo=tz)
