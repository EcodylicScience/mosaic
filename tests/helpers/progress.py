"""A progress callback that keeps what an op reports."""

from __future__ import annotations

from typing import override

from mosaic.core.pipeline.progress import NullProgressCallback

__all__ = ["PhaseLines"]


class PhaseLines(NullProgressCallback):
    """Every phase message an op emits, in order, in :attr:`lines`."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    @override
    def on_phase(self, phase: str, message: str) -> None:
        self.lines.append(message)
