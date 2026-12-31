"""Temporal stacking feature.

Builds temporal context windows over the series of each individual or pair by
stacking Gaussian-smoothed frames at time offsets and optional pooled statistics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from scipy.ndimage import gaussian_filter1d

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.column_contract import (
    META_COLUMNS_KEPT,
    Column,
    ParamColumn,
    ParamIs,
    Payload,
    Provides,
    Requirement,
    When,
)
from mosaic.core.pipeline.memory_need import (
    MemoryNeed,
    StepInput,
    UnknownMemoryNeed,
)
from mosaic.core.pipeline.types import (
    COLUMNS as C,
    DependencyLookup,
    Inputs,
    InputStream,
    NNResult,
    Result,
    resolve_order_col,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params
from mosaic.core.timebase import uniform_grid_rate

from .helpers import (
    check_memory_headroom,
    chosen_payload_columns,
    gaussian_radius,
    iter_series_positions,
    meta_columns,
    payload_columns_of_footer,
)
from ._pair_filter_descriptions import PAIR_FILTER_DESCRIPTION
from .registry import register_feature
from .types import PAYLOAD_COLUMNS_DESCRIPTION, PayloadColumnNames

# --- Computation helpers ---

_POOL_SUFFIXES = {"mean": "pool_mean", "variance": "pool_var", "std": "pool_std"}
"""The column suffix of each pooled statistic, in the order of the output columns."""


def _offsets(half: int, skip: int) -> range:
    """The time offsets of the stack, in frames."""
    return range(-half, half + 1, skip)


def _stacked_names(
    params: TemporalStackingFeature.Params, base_names: list[str]
) -> list[str]:
    """The output columns of :func:`_temporal_stack` over *base_names*, in order."""
    names = (
        [
            f"{name}__t{offset:+03d}"
            for offset in _offsets(params.half, params.skip)
            for name in base_names
        ]
        if params.use_temporal_stack
        else list(base_names)
    )
    if params.add_pool:
        for stat, suffix in _POOL_SUFFIXES.items():
            if stat in params.pool_stats:
                names.extend(f"{name}__{suffix}" for name in base_names)
    return names


def _temporal_stack(
    base: np.ndarray,
    half: int,
    skip: int,
    sigma_stack: float,
    use_stack: bool,
    add_pool: bool,
    pool_stats: tuple[str, ...],
    sigma_pool: float,
    rate: float | None,
    win_sec: float,
) -> np.ndarray:
    """Compute temporal stacking and pooled stats on the rows of one series.

    Args:
        base: Input feature matrix, shape (T, D), its rows in time order.

    Returns:
        A float32 array of shape (T, D_out), whose columns
        :func:`_stacked_names` names.
    """
    offsets = _offsets(half, skip)
    parts: list[np.ndarray] = []

    # Temporal stack: smoothed copies at each time offset
    if use_stack:
        smoothed = base
        if sigma_stack > 0:
            smoothed = gaussian_filter1d(
                base, sigma=sigma_stack, axis=0, mode="nearest"
            )
        if half > 0:
            padded = np.pad(smoothed, ((half, half), (0, 0)), mode="edge")
            idx = np.arange(len(base)) + half
            stack = np.concatenate([padded[idx + off] for off in offsets], axis=1)
        else:
            stack = np.tile(smoothed, (1, len(offsets)))
        parts.append(stack)
    else:
        parts.append(base)

    # Pooled statistics
    if add_pool and pool_stats:
        if rate is None:
            raise ValueError("pooled statistics need the frame rate of the table")
        parts.extend(_pooled_stats(base, pool_stats, sigma_pool, rate, win_sec))

    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def _pools(params: TemporalStackingFeature.Params) -> bool:
    """Whether the params ask for a pooled statistic that ``apply`` computes."""
    return params.add_pool and any(stat in _POOL_SUFFIXES for stat in params.pool_stats)


def _pool_window(sigma: float, fps: float, win_sec: float) -> tuple[float, float]:
    """The sigma and truncation of the pooling Gaussian, in frames."""
    if sigma <= 0:
        sigma = max(1.0, win_sec * fps / 6.0)
    win_frames = max(1, int(round(win_sec * fps)))
    truncate = max(1.0, win_frames / (2.0 * sigma)) if sigma > 0 else 4.0
    return sigma, truncate


def _pooled_stats(
    base: np.ndarray,
    stats: tuple[str, ...],
    sigma: float,
    fps: float,
    win_sec: float,
) -> list[np.ndarray]:
    """Compute pooled statistics over a sliding Gaussian window.

    The statistics come in the order of :data:`_POOL_SUFFIXES`.
    """
    sigma, truncate = _pool_window(sigma, fps, win_sec)
    mean_vals = gaussian_filter1d(
        base,
        sigma=sigma,
        axis=0,
        mode="nearest",
        truncate=truncate,
    )
    outputs: list[np.ndarray] = []
    if "mean" in stats:
        outputs.append(mean_vals)
    if "std" in stats or "variance" in stats:
        second = gaussian_filter1d(
            base**2,
            sigma=sigma,
            axis=0,
            mode="nearest",
            truncate=truncate,
        )
        var = np.clip(second - mean_vals**2, 0.0, None)
        if "variance" in stats:
            outputs.append(var)
        if "std" in stats:
            outputs.append(np.sqrt(var))
    return outputs


# --- Feature class ---

_HALF_DESCRIPTION = (
    "Half-width of the temporal window. The full window spans -half to "
    "+half around each row."
)

_SKIP_DESCRIPTION = "The step between time offsets in the stacking window."

_USE_TEMPORAL_STACK_DESCRIPTION = (
    "Concatenate Gaussian-smoothed copies of each feature column at "
    "every offset in the window. False passes through the input "
    "feature columns unchanged."
)

_SIGMA_STACK_DESCRIPTION = (
    "The Gaussian smoothing sigma applied before stacking. 0 disables smoothing."
)

_ADD_POOL_DESCRIPTION = (
    "Append pooled statistics computed over a sliding Gaussian window."
)

_POOL_STATS_DESCRIPTION = (
    "Which pooled statistics to compute over the sliding Gaussian "
    "window. Known values are mean, std and variance, matched "
    "case-insensitively. Any other value is ignored."
)

_SIGMA_POOL_DESCRIPTION = (
    "The Gaussian sigma for the pooling window. Non-positive computes "
    "it from win_sec and the frame rate measured from the time column."
)

_FPS_DESCRIPTION = (
    "The frame rate that converts win_sec into a frame count. Unset, it is "
    "measured from the time column as the frame span over the time span, a "
    "table without one is refused, and a table whose steps are uneven is "
    "warned about, because the window reads its rows as evenly spaced."
)

_WIN_SEC_DESCRIPTION = (
    "The width of the pooling window, centered on the frame. A positive "
    "sigma_pool is the standard deviation, and the window reaches at least that "
    "far to each side, so a width up to twice sigma_pool changes nothing. A "
    "non-positive sigma_pool takes the standard deviation from this width, a "
    "sixth of it in frames and at least one frame."
)


@final
@register_feature
class TemporalStackingFeature:
    """Build temporal context windows over the series of each individual or pair.

    The rows of one individual, or of one perspective of a pair, are stacked in
    frame order without reading another's. A table with neither is one series in
    the order of its rows. The rows of a table of individuals keep their order, and
    a row with a missing ``id`` keeps its place with every output value missing.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.temporal_stacking.TemporalStackingFeature.Params`.
    """

    category = "per-frame"
    name = "temporal-stack"
    # 0.5: ``nn_id`` and ``attention_target_id``, track ids, are neither
    # stacked nor carried (``BOOKKEEPING_COLS``).
    # 0.7: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are neither stacked nor carried (``BOOKKEEPING_COLS``).
    # 0.8: each individual of a table with ``id`` is stacked alone.
    # 0.9: a pair filter covers an overlap neighbor that is not an entry of the run.
    version = "0.9"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # ``apply`` also sorts a pair input, one with ``id1`` and ``id2``, by
    # ``frame``, and each individual of an input with ``id`` by ``frame`` or
    # ``time``. A requirement cannot depend on the input's other columns.
    # ``apply`` refuses each named column that the input lacks.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Payload(),
        ParamColumn("columns"),
        When(
            Column(C.time_col),
            (ParamIs("add_pool"), ParamIs("fps", negated=True)),
        ),
    )
    # ``apply`` reads every payload column, or those that ``columns`` names. Each
    # is written as ``<column>__t<offset>`` per offset, or unchanged without the
    # stack, and as ``<column>__pool_mean``, ``__pool_var`` or ``__pool_std``
    # per pooled statistic. The other payload columns and the bookkeeping
    # columns are dropped. A declared family cannot depend on ``columns``, and
    # validation expects one per payload column.
    provides: ClassVar[Provides] = Provides(
        conditional=META_COLUMNS_KEPT, payload_families=True
    )

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "half",
            "skip",
            "sigma_stack",
        )

        half: Annotated[
            int,
            Declared(
                _HALF_DESCRIPTION,
                unit="frames",
                descriptive_name="Half-width of window",
            ),
        ] = Field(default=60, ge=0)
        skip: Annotated[
            int,
            Declared(
                _SKIP_DESCRIPTION,
                unit="frames",
                descriptive_name="Step between time offsets",
            ),
        ] = Field(default=5, ge=1)
        use_temporal_stack: Annotated[
            bool,
            Declared(
                _USE_TEMPORAL_STACK_DESCRIPTION,
                descriptive_name="Stack columns over time",
            ),
        ] = True
        sigma_stack: Annotated[
            float,
            Declared(
                _SIGMA_STACK_DESCRIPTION,
                unit="frames",
                descriptive_name="Smoothing standard deviation",
            ),
        ] = 30.0
        add_pool: Annotated[
            bool,
            Declared(_ADD_POOL_DESCRIPTION, descriptive_name="Add pooled statistics"),
        ] = True
        pool_stats: Annotated[
            tuple[str, ...],
            Declared(
                _POOL_STATS_DESCRIPTION,
                examples=[("mean",), ("mean", "std", "variance")],
                descriptive_name="Pooled statistics to compute",
            ),
        ] = ("mean",)
        sigma_pool: Annotated[
            float,
            Declared(
                _SIGMA_POOL_DESCRIPTION,
                unit="frames",
                descriptive_name="Pooling window standard deviation",
            ),
        ] = 30.0
        fps: Annotated[
            float | None,
            Declared(_FPS_DESCRIPTION, unit="fps", descriptive_name="Frame rate"),
        ] = Field(default=None, gt=0)
        win_sec: Annotated[
            float,
            Declared(
                _WIN_SEC_DESCRIPTION, unit="s", descriptive_name="Pooling window width"
            ),
        ] = Field(default=0.5, gt=0)
        pair_filter: Annotated[
            NNResult | None,
            Declared(
                PAIR_FILTER_DESCRIPTION, descriptive_name="Nearest-neighbor pair filter"
            ),
        ] = None
        columns: Annotated[
            PayloadColumnNames | None,
            Declared(PAYLOAD_COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None

        @model_validator(mode="before")
        @classmethod
        def _normalize_pool_stats(cls, data: dict[str, object]) -> dict[str, object]:
            if isinstance(data, dict):
                ps = data.get("pool_stats")
                if isinstance(ps, str):
                    data["pool_stats"] = (ps.lower(),)
                elif ps is not None:
                    data["pool_stats"] = tuple(str(s).lower() for s in ps)
            return data

    def __init__(
        self,
        inputs: TemporalStackingFeature.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- Protocol ---

    @staticmethod
    def temporal_reach(params: TemporalStackingFeature.Params) -> int | None:
        """Frames on each side that one row reads, or ``None`` with pooled statistics.

        The stack reaches ``half`` frames, and the Gaussian smoothing of each copy
        reads ``int(4 * sigma_stack + 0.5)`` more (scipy's default truncation).
        Rows are taken to be consecutive frames. The pooled statistics read a
        Gaussian window that is ``win_sec`` seconds wide, which is a number of
        frames only at a frame rate. With ``fps`` set the window is bounded, and
        without it the rate is the one the input's ``time`` column gives, so no
        params bound the reach.
        """
        reach = 0
        if params.use_temporal_stack:
            smoothing = (
                gaussian_radius(params.sigma_stack, 4.0)
                if params.sigma_stack > 0
                else 0
            )
            reach = params.half + smoothing
        if _pools(params):
            if params.fps is None:
                return None
            sigma, truncate = _pool_window(
                params.sigma_pool, params.fps, params.win_sec
            )
            reach = max(reach, gaussian_radius(sigma, truncate))
        return reach

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        cols = chosen_payload_columns(df, self.params.columns, self.name)
        if not cols:
            msg = "[temporal-stack] No feature columns found in input"
            raise ValueError(msg)

        has_pairs = "id1" in df.columns and "id2" in df.columns
        # The window of the pooled statistics is in seconds, so it needs the rate.
        rate = None
        if _pools(self.params):
            fps = self.params.fps
            rate = fps if fps is not None else uniform_grid_rate(df, self.name)
        if has_pairs:
            return self._apply_pairs(df, cols, rate)
        return self._apply_single(df, cols, rate)

    def memory_need(self, step: StepInput) -> MemoryNeed | UnknownMemoryNeed:
        """The memory that stacking the largest entry still to compute takes.

        The check counts the rows of the merged, filtered table, and each pair
        perspective of a pair table on its own. The rows that a footer records
        are those only for a single unfiltered input of individuals, loaded
        without neighbor rows.
        """
        if step.several_inputs:
            return UnknownMemoryNeed(
                "the step merges more than one input, so the rows of the merged "
                "table are not known"
            )
        if self.params.pair_filter is not None:
            return UnknownMemoryNeed(
                "pair_filter drops rows, so the rows of the input are not known"
            )
        if step.filtered:
            return UnknownMemoryNeed(
                "a frame or time filter drops rows, so the rows of the input are "
                "not known"
            )
        if step.neighbor_rows:
            return UnknownMemoryNeed(
                "neighbor rows are loaded with each entry and are not counted"
            )
        largest = step.largest_entry()
        if isinstance(largest, UnknownMemoryNeed):
            return largest
        if {"id1", "id2"} <= {column.name for column in largest.columns}:
            return UnknownMemoryNeed(
                "the input is a pair table, stacked one pair perspective at a time"
            )
        payload = payload_columns_of_footer(largest.columns)
        cols = payload if self.params.columns is None else list(self.params.columns)
        missing = [name for name in cols if name not in payload]
        if missing:
            return UnknownMemoryNeed(
                "columns names what is no payload column of the input: "
                f"{', '.join(missing)}"
            )
        if not cols:
            return UnknownMemoryNeed("the input has no payload column to stack")
        return self._stacking_need(
            largest.rows, cols, _stacked_names(self.params, cols)
        )

    # --- Internals ---

    def _apply_single(
        self,
        df: pd.DataFrame,
        cols: list[str],
        rate: float | None,
    ) -> pd.DataFrame:
        """Stack each individual of *df* alone, or all of its rows without an ``id``."""
        names = _stacked_names(self.params, cols)
        # The output array covers every individual.
        self._check_headroom(len(df), cols, names)
        base = df[cols].to_numpy(dtype=np.float32)
        if "id" in df.columns:
            # A row with a missing id is in no series, and stays NaN.
            stacked = np.full((len(df), len(names)), np.nan, dtype=np.float32)
            for positions in iter_series_positions(df, resolve_order_col(df)):
                stacked[positions] = self._stack(base[positions], rate)
        else:
            stacked = self._stack(base, rate)
        result = pd.DataFrame(stacked, columns=names, index=df.index)
        for col in meta_columns(df):
            result[col] = df[col].values
        return result

    def _apply_pairs(
        self,
        df: pd.DataFrame,
        cols: list[str],
        rate: float | None,
    ) -> pd.DataFrame:
        meta = meta_columns(df)
        names = _stacked_names(self.params, cols)
        parts: list[pd.DataFrame] = []
        for _, sub in df.groupby(self._pair_keys(df), sort=False):
            sub = sub.sort_values("frame").reset_index(drop=True)
            self._check_headroom(len(sub), cols, names)
            base = sub[cols].to_numpy(dtype=np.float32)
            stacked = self._stack(base, rate)
            part = pd.DataFrame(stacked, columns=names, index=sub.index)
            for col in meta:
                part[col] = sub[col].values
            parts.append(part)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)

    @staticmethod
    def _pair_keys(df: pd.DataFrame) -> list[str]:
        """The columns that separate one pair's time series from another's.

        ``perspective`` is one of them wherever it is present. Grouping on
        ``id1``/``id2`` alone puts both perspectives of a pair in one block, where
        sorting by frame interleaves them -- so the smoothing and the offset stack
        read across the two, and a row's own value and both of its neighbours come
        from the wrong perspective.
        """
        keys = ["id1", "id2"]
        if "perspective" in df.columns:
            keys.append("perspective")
        return keys

    def _stacking_need(
        self, num_rows: int, cols: list[str], names: list[str]
    ) -> MemoryNeed:
        """The memory of the output array *names* of *cols* over *num_rows* rows."""
        return MemoryNeed(
            n_bytes=num_rows * len(names) * np.dtype(np.float32).itemsize,
            what=f"stacking {len(cols)} columns over {num_rows:,} rows",
            advice="Narrow the input, or lower half or pool_stats.",
            bound="about",
        )

    def _check_headroom(self, num_rows: int, cols: list[str], names: list[str]) -> None:
        """Refuse to stack *cols* over *num_rows* rows where *names* do not fit in memory."""
        need = self._stacking_need(num_rows, cols, names)
        check_memory_headroom(need.n_bytes, self.name, need.what, need.advice)

    def _stack(self, base: np.ndarray, rate: float | None) -> np.ndarray:
        params = self.params
        return _temporal_stack(
            base,
            half=params.half,
            skip=params.skip,
            sigma_stack=params.sigma_stack,
            use_stack=params.use_temporal_stack,
            add_pool=params.add_pool,
            pool_stats=params.pool_stats,
            sigma_pool=params.sigma_pool,
            rate=rate,
            win_sec=params.win_sec,
        )
