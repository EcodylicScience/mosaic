"""Stub features that read their series across a recording, and what they were handed.

``WidthReader`` reads ``width`` frames on each side of an entry under
``series: "recording"`` and writes, for each row of its entry, what its window
held: the first and last frame handed over, the window's own range and whether it
stopped at the part's end. ``UntilBreakReader`` declares a context that reads
until a break. Under ``series: "entry"`` both are computed by ``apply`` alone,
which marks its rows. Each is built as ``cls(inputs, params)`` so that a process
worker can build it.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from mosaic.core.pipeline.types import (
    Inputs,
    Result,
    SeriesContext,
    SeriesWindow,
    TrackInput,
)
from tests.helpers.pair_inputs import StubFeature

__all__ = ["UntilBreakReader", "WidthReader"]


class WidthReader(StubFeature):
    """A stub that reads ``width`` frames beside its entry under ``series: "recording"``."""

    name = "test-width-reader"
    accepts_overlap = True

    class Inputs(Inputs[Result | TrackInput]):
        pass

    class Params(StubFeature.Params):
        series: Literal["entry", "recording"] = "entry"
        width: int = 3

    def __init__(
        self, inputs: WidthReader.Inputs, params: dict[str, object] | None = None
    ) -> None:
        super().__init__(params)
        self.inputs: WidthReader.Inputs = inputs

    @property
    def _own(self) -> WidthReader.Params:
        assert isinstance(self.params, WidthReader.Params)
        return self.params

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["frame", "id"]].copy()
        out["via_apply"] = True
        return out

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        if self._own.series == "entry":
            return None
        return SeriesContext(width=self._own.width, rate=30.0)

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        out = df[["frame", "id"]].copy()
        out["rows"] = len(df)
        out["seen_first"] = int(df["frame"].min())
        out["seen_last"] = int(df["frame"].max())
        out["window_first"] = window.window_first
        out["window_last"] = window.window_last
        out["first_at_end"] = window.first_at_part_end
        out["last_at_end"] = window.last_at_part_end
        return out


class UntilBreakReader(WidthReader):
    """A stub that reads each series until it breaks."""

    name = "test-until-break-reader"

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        if self._own.series == "entry":
            return None
        return SeriesContext(until_break=True, breaks_on=("X",))
