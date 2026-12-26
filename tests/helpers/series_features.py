"""Stub features that read their series across a recording, and what they were handed.

``WidthReader`` reads ``width`` frames on each side of an entry under
``series: "recording"`` and writes, for each row of its entry, what its window
held: the first and last frame handed over, the window's own range and whether it
stopped at the part's end. ``UntilBreakReader`` declares a context that reads
until a break and writes, for each row of each run it is handed, the run's first
and last frame and its length. Under ``series: "entry"`` both are computed by
``apply`` alone, which marks its rows. Each is built as ``cls(inputs, params)``
so that a process worker can build it.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
import pandas as pd

from mosaic.core.individuals import iter_series
from mosaic.core.pipeline.series_context import run_bounds
from mosaic.core.pipeline.types import (
    Inputs,
    Result,
    SeriesContext,
    SeriesWalk,
    SeriesWindow,
    TrackInput,
)
from mosaic.core.timebase import frame_step
from tests.helpers.pair_inputs import StubFeature

__all__ = ["UntilBreakReader", "WidthReader", "run_states"]


def run_states(rows: pd.DataFrame, column: str = "X") -> pd.DataFrame:
    """Give each row of each run of *rows* the run's first and last frame and length.

    A run is consecutive frames of one series on which *column* is finite, read
    at the step of *rows*. A row in no run has no output row, and rows with no
    run give an empty table of the same columns.
    """
    step = frame_step(rows["frame"].to_numpy(dtype=np.float64))
    decoded: list[pd.DataFrame] = []
    for _, series in iter_series(rows):
        frames = series["frame"].to_numpy(dtype=np.float64)
        finite = np.isfinite(series[column].to_numpy(dtype=np.float64))
        starts, ends = run_bounds(frames, finite, step)
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
            decoded.append(
                series.iloc[start:end][["frame", "id", "group", "sequence"]].assign(
                    run_first=int(frames[start]),
                    run_last=int(frames[end - 1]),
                    run_rows=end - start,
                )
            )
    if not decoded:
        return (
            rows[["frame", "id", "group", "sequence"]]
            .iloc[:0]
            .assign(run_first=0, run_last=0, run_rows=0)
        )
    return pd.concat(decoded, ignore_index=True)


class WidthReader(StubFeature):
    """A stub that reads ``width`` frames beside its entry under ``series: "recording"``."""

    name = "test-width-reader"
    accepts_overlap = True
    series_walk: ClassVar[SeriesWalk] = "width"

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
    """A stub that reads each series until a non-finite ``column`` breaks it."""

    name = "test-until-break-reader"
    series_walk: ClassVar[SeriesWalk] = "until_break"

    class Params(WidthReader.Params):
        column: str = "X"

    @property
    def _breaking(self) -> UntilBreakReader.Params:
        assert isinstance(self.params, UntilBreakReader.Params)
        return self.params

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        if self._own.series == "entry":
            return None
        return SeriesContext(until_break=True, breaks_on=(self._breaking.column,))

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        return run_states(df, self._breaking.column)
