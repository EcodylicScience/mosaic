"""
Shared helper functions for feature implementations.

This module contains utility functions used across multiple features in the
feature_library to avoid code duplication.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import pandas as pd

from mosaic.byte_sizes import format_size
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.individuals import (
    id_arenas,
    individual_pairs,
    iter_individuals,
    iter_series,
    series_columns,
)
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.memory_limit import (
    exceeds_memory_share,
    usable_memory_bytes,
)
from mosaic.core.pipeline.series_context import run_bounds
from mosaic.core.pipeline.types import (
    COLUMNS,
    META_COLS,
    NON_PAYLOAD_COLS,
    resolve_order_col,
)
from mosaic.core.schema import ARENA_COLUMN

from .types import Dimensions, InterpolationConfig

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt
    from pandas._typing import Scalar

    from mosaic.core.pipeline.parquet_reader import FooterColumn

__all__ = [
    "BodyFrame",
    "ExcludeScope",
    "Run",
    "RunExclusions",
    "ID_TRACKED_COLUMNS",
    "SeriesRuns",
    "TRACKED_A",
    "TRACKED_B",
    "apply_exclude_cols",
    "block_rows",
    "body_frame",
    "check_memory_headroom",
    "chosen_payload_columns",
    "clean_animal_track",
    "clean_tracks_grouped",
    "cv_block_assignment",
    "cv_block_bounds",
    "cv_fold_assignment",
    "ego_rotate",
    "ensure_columns",
    "entries_of_templates",
    "entry_identity",
    "exclude_mask",
    "farthest_first",
    "feature_columns",
    "gaussian_radius",
    "finite_keypoints",
    "finite_rows",
    "gradient_along",
    "identity_columns",
    "iter_runs",
    "join_pair_tracks",
    "iter_series_positions",
    "label_individuals",
    "label_rows",
    "label_series",
    "meta_columns",
    "no_labels",
    "one_row_per_frame_and_id",
    "out_of_fold_choice",
    "pair_sample_times",
    "pairwise_median_distance",
    "payload_columns_of_footer",
    "proportional_shares",
    "refuse_dimension_mismatch",
    "refuse_repeated_series_rows",
    "report_pair_frames",
    "row_max",
    "row_median",
    "row_quantile",
    "scored_entry",
    "smooth_1d",
    "sort_nan_last",
    "train_entries_and_labeled_rows_of_templates",
    "track_frames",
    "train_labeled_frames_of_templates",
    "unwrap_diff",
    "with_frame_times",
    "with_source_time",
    "without_tracklets",
    "wrap_angle",
    "write_bundle",
]


def gaussian_radius(sigma: float, truncate: float) -> int:
    """Frames on each side that ``gaussian_filter1d`` reads: ``int(truncate * sigma + 0.5)``."""
    return int(truncate * sigma + 0.5)


ExcludeScope = Literal["row", "frame"]
"""What one truthy exclusion flag drops: its own row, or its whole frame.

``"frame"`` drops every row of the flagged row's frame and arena (every row of
the frame when the table has no ``arena``).
"""


def exclude_mask(
    df: pd.DataFrame,
    exclude_cols: Sequence[str] | None,
    scope: ExcludeScope = "row",
) -> npt.NDArray[np.bool_]:
    """Return which rows of *df* the truthy *exclude_cols* flags exclude.

    A row is flagged when any of the *exclude_cols* present in *df* is truthy.
    Names absent from *df* are skipped. Under ``"frame"`` scope a flag excludes
    every row that shares the flagged row's order column value and, when *df*
    has an ``arena`` column, its arena.
    """
    present = [c for c in exclude_cols or () if c in df.columns]
    if not present:
        return np.zeros(len(df), dtype=bool)
    flagged = df[present].any(axis=1)
    if scope == "row":
        return flagged.to_numpy(dtype=bool)
    keys = [resolve_order_col(df)]
    if ARENA_COLUMN in df.columns:
        keys.append(ARENA_COLUMN)
    spread = flagged.groupby([df[key] for key in keys], dropna=False).transform("any")
    return spread.to_numpy(dtype=bool)


def apply_exclude_cols(
    df: pd.DataFrame,
    exclude_cols: Sequence[str] | None,
    scope: ExcludeScope = "row",
) -> pd.DataFrame:
    """Drop the rows that :func:`exclude_mask` excludes.

    Returns *df* unchanged when no exclusion column is present.
    """
    excluded = exclude_mask(df, exclude_cols, scope)
    if not excluded.any():
        return df
    return df[~excluded]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the sorted list of numeric feature column names in *df*.

    Excludes the identity columns (``META_COLS``) and the non-identity bookkeeping
    ones (``BOOKKEEPING_COLS``), which is ``NON_PAYLOAD_COLS``: the numeric
    payload that a ``Payload`` requirement names. Together with
    :func:`meta_columns` this partitions *df* by construction, which is the point:
    a feature that asks both questions cannot answer them with two different sets.
    """
    return sorted(set(df.select_dtypes(include="number").columns) - NON_PAYLOAD_COLS)


def payload_columns_of_footer(columns: Sequence[FooterColumn]) -> list[str]:
    """Return the names that :func:`feature_columns` gives, from a parquet footer.

    An unnamed index that the file stores is no column of the frame.
    """
    numeric = {
        column.name
        for column in columns
        if column.kind in ("integer", "floating")
        and not column.name.startswith("__index_level_")
    }
    return sorted(numeric - NON_PAYLOAD_COLS)


def chosen_payload_columns(
    df: pd.DataFrame, columns: Sequence[str] | None, feature: str
) -> list[str]:
    """Return the payload columns of *df* that a step reads.

    Args:
        df: The step's merged input.
        columns: The names that the step's ``columns`` param lists. ``None``
            reads every payload column, as :func:`feature_columns` returns them.
        feature: The step's feature name, which the error names.

    Returns:
        *columns* in their order, or every payload column when it is ``None``.

    Raises:
        ValueError: A name is an identity or bookkeeping column, or is not a
            numeric column of *df*. The message lists the payload columns of
            *df*.
    """
    payload = feature_columns(df)
    if columns is None:
        return payload
    not_payload = [name for name in columns if name in NON_PAYLOAD_COLS]
    not_found = [
        name for name in columns if name not in NON_PAYLOAD_COLS and name not in payload
    ]
    if not_payload or not_found:
        reasons: list[str] = []
        if not_payload:
            reasons.append(f"Identity or bookkeeping columns: {not_payload}.")
        if not_found:
            reasons.append(f"Not a numeric column of the input: {not_found}.")
        listed = " ".join(reasons)
        msg = (
            f"[{feature}] columns may name only payload columns. {listed} "
            f"The input's payload columns: {payload}."
        )
        raise ValueError(msg)
    return list(columns)


def finite_rows(matrix: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the rows of *matrix* that are finite in every column.

    A global model reads a row as one vector, and a clustering or embedding
    library refuses a vector holding NaN or infinity. Its fit and its apply both
    read only the rows this mask keeps.
    """
    return np.isfinite(matrix).all(axis=1)


def _finite_squared_distances(pool: np.ndarray, row: int) -> np.ndarray:
    """The squared distance of each row of *pool* from *row*, over the columns finite in both."""
    difference = pool - pool[row]
    return np.where(np.isfinite(difference), difference**2, 0.0).sum(axis=1)


def farthest_first(
    pool: np.ndarray, n_select: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to *n_select* distinct rows of *pool* by greedy farthest-point sampling.

    *rng* draws the first row from the rows with a finite value. Each next row
    is the unselected one farthest from the rows selected so far, by the
    squared distance over the columns finite in both rows. A non-finite value
    counts as missing, and a row containing one is compared on its other
    columns. A row with no finite value is at distance 0 from every row. It is
    selected only when every unselected row is at distance 0.

    Returns:
        The selected rows and their indices, for subsetting parallel arrays
        such as the entry labels.
    """
    n_rows = int(pool.shape[0])
    with_finite_value = np.flatnonzero(np.isfinite(pool).any(axis=1))
    candidates = with_finite_value if with_finite_value.size else np.arange(n_rows)
    first = int(candidates[rng.integers(0, candidates.size)])
    selected: list[int] = [first]
    distances = _finite_squared_distances(pool, first)
    distances[first] = -np.inf
    while len(selected) < min(n_select, n_rows):
        farthest = int(np.argmax(distances))
        selected.append(farthest)
        distances = np.minimum(distances, _finite_squared_distances(pool, farthest))
        distances[farthest] = -np.inf
    indices = np.array(selected)
    return pool[indices], indices


def proportional_shares[Key: Hashable](
    counts: Mapping[Key, int], quota: int
) -> dict[Key, int]:
    """Split *quota* across entries in proportion to the rows each has.

    The largest-remainder method on integers: each entry takes the floor of its
    exact share, and the rows still owed go one each to the entries with the
    largest remainders, the earlier entry in *counts* first on a tie. The shares
    add to *quota*, or to the total where *quota* exceeds it. No entry's
    share exceeds its rows.

    Args:
        counts: The rows each entry has, keyed by entry.
        quota: The rows to draw. At or above ``sum(counts.values())`` each entry
            gives every row.

    Returns:
        The rows each entry draws, keyed as *counts* is.
    """
    total = sum(counts.values())
    if quota >= total:
        return dict(counts)
    shares = {entry: quota * rows // total for entry, rows in counts.items()}
    owed = quota - sum(shares.values())
    by_remainder = sorted(counts, key=lambda entry: -(quota * counts[entry] % total))
    for entry in by_remainder[:owed]:
        shares[entry] += 1
    return shares


def label_individuals(
    df: pd.DataFrame,
    label: Callable[[Scalar | None, pd.DataFrame], npt.ArrayLike],
    column: str = "syllable",
) -> pd.DataFrame:
    """Label each individual's rows of *df*, as :func:`iter_individuals` yields them.

    Args:
        df: The rows to label. Left unchanged.
        label: Called with each individual's id and rows. It returns one label
            per row.
        column: The column of the labels.

    Returns:
        The frame and the label of each individual's rows, and the id when *df*
        has an id column. The individuals come in the order of
        :func:`iter_individuals`, each in frame order.
    """
    labeled: list[pd.DataFrame] = []
    for individual, rows in iter_individuals(df):
        result = pd.DataFrame(
            {
                COLUMNS.frame_col: rows[COLUMNS.frame_col].to_numpy(),
                column: label(individual, rows),
            }
        )
        if individual is not None:
            result[COLUMNS.id_col] = individual
        labeled.append(result)
    return pd.concat(labeled, ignore_index=True)


@dataclass
class RunExclusions:
    """The rows that :func:`iter_runs` leaves out of every run, by reason.

    Attributes:
        nonfinite: Rows with a non-finite model input.
        short_run: Rows of the runs of ``n_lags`` rows or fewer after
            ``downsample_rate``, counted before it.
        short_runs: The number of those runs.
    """

    nonfinite: int = 0
    short_run: int = 0
    short_runs: int = 0


@dataclass(frozen=True)
class Run:
    """One run of consecutive samples of a series.

    Attributes:
        key: The series' key, as :func:`iter_series` yields it.
        rows: Every row of the run in frame order, indexed from 0, before
            ``downsample_rate`` subsamples it. A caller that gives each row of
            the run a value from the sampled ones reads the run's length here.
        sampled: Every ``downsample_rate``-th row of *rows* from the first,
            indexed from 0. It is *rows* when no downsampling is asked.
    """

    key: tuple[Scalar, ...]
    rows: pd.DataFrame
    sampled: pd.DataFrame


class SeriesRuns:
    """The runs of consecutive samples of each series, with the rows left out.

    Iterating yields a :class:`Run` per run, as :func:`iter_runs` documents.
    :attr:`excluded` counts the rows that the pass left out, and is complete once
    the pass has ended. Each pass counts afresh.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        columns: Sequence[str],
        step: float,
        n_lags: int,
        downsample_rate: int | None,
        sort_ids: bool,
    ) -> None:
        self._df = df
        self._columns = list(columns)
        self._step = step
        self._n_lags = n_lags
        self._rate = downsample_rate if downsample_rate and downsample_rate > 1 else 1
        self._sort_ids = sort_ids
        self.excluded = RunExclusions()

    def __iter__(self) -> Iterator[Run]:
        self.excluded = RunExclusions()
        for key, rows in iter_series(self._df, sort_ids=self._sort_ids):
            finite = np.isfinite(rows[self._columns].to_numpy(dtype=np.float64)).all(
                axis=1
            )
            self.excluded.nonfinite += int((~finite).sum())
            frames = rows[COLUMNS.frame_col].to_numpy(dtype=np.float64)
            starts, ends = run_bounds(frames, finite, self._step)
            for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
                run = rows.iloc[start:end].reset_index(drop=True)
                sampled = run.iloc[:: self._rate].reset_index(drop=True)
                if len(sampled) <= self._n_lags:
                    self.excluded.short_run += len(run)
                    self.excluded.short_runs += 1
                    continue
                yield Run(key=key, rows=run, sampled=sampled)


def iter_runs(
    df: pd.DataFrame,
    columns: Sequence[str],
    step: float,
    n_lags: int,
    downsample_rate: int | None,
    *,
    sort_ids: bool = False,
) -> SeriesRuns:
    """Return the runs of consecutive samples of each series of *df*.

    A run is a maximal stretch of one series' consecutive rows
    (:func:`~mosaic.core.pipeline.series_context.run_bounds`) whose *columns* are
    all finite. A missing frame and a non-finite value each end a run, and a row
    with a non-finite value is in no run. *downsample_rate* then samples every
    n-th row of each run, from the run's own first row. A run whose sampled rows
    number *n_lags* or fewer is left out.

    Args:
        df: The rows to split, with a ``frame`` column. Left unchanged.
        columns: The model inputs, whose non-finite value ends a run.
        step: The table's sample step, as ``frame_step`` measures it.
        n_lags: The lag of the model, which a run must exceed.
        downsample_rate: Keep every n-th row of each run, or ``None`` for every row.
        sort_ids: Order the runs of a table with an ``id`` by id, as
            :func:`iter_series` does with its *sort_ids*, so that the order does
            not depend on where each individual's rows first appear.

    Returns:
        An iterable of a :class:`Run` per run, in the order of
        :func:`iter_series` and then of frame. A run holds its full rows and
        its sampled rows, so a caller can give every row of the run a value
        from the sampled ones. The iterable's ``excluded`` attribute holds the
        rows left out, by reason, once the iteration has ended.
    """
    return SeriesRuns(df, columns, step, n_lags, downsample_rate, sort_ids)


def iter_series_positions(
    df: pd.DataFrame, order_col: str = COLUMNS.frame_col
) -> Iterator[npt.NDArray[np.intp]]:
    """Yield the row positions of each series in *df*, ordered by *order_col*.

    The positional counterpart of :func:`iter_series`, for a caller that writes a
    result back to the rows it came from. The positions index *df* as it is, so
    ``df.iloc[positions]`` is a series in time order and an array filled at
    ``positions`` lines up with the input.

    Args:
        df: The rows to split. Left unchanged.
        order_col: The column that orders each series' rows.

    Yields:
        The positions of one series, sorted by *order_col* and, among equal
        values, by position. A table with neither ``id`` nor pair columns is
        one series. The series come sorted by their key, and a row whose key is
        missing is in none.
    """
    keys = series_columns(df)
    if keys:
        groups = [
            np.asarray(rows, dtype=np.intp)
            for rows in df.groupby(keys, sort=True).indices.values()
        ]
    else:
        groups = [np.arange(len(df), dtype=np.intp)]
    order = df[order_col].to_numpy()
    for rows in groups:
        yield rows[np.argsort(order[rows], kind="stable")]


def _label_keys(df: pd.DataFrame) -> list[str]:
    """The columns that a labeled row carries beside its frame and label."""
    return [
        *series_columns(df),
        *(c for c in (COLUMNS.group_col, COLUMNS.seq_col) if c in df.columns),
    ]


def label_rows(
    rows: pd.DataFrame, labels: npt.ArrayLike, column: str = "syllable"
) -> pd.DataFrame:
    """Return one series' *rows* with a label each, as :func:`label_series` writes them.

    Args:
        rows: One series' rows, in frame order.
        labels: One label per row.
        column: The column of the labels.

    Returns:
        The frame and the label of each row, the columns of
        :func:`series_columns`, and the ``group`` and ``sequence`` of *rows* when
        it has them.
    """
    result = pd.DataFrame(
        {COLUMNS.frame_col: rows[COLUMNS.frame_col].to_numpy(), column: labels}
    )
    for name in _label_keys(rows):
        result[name] = rows[name].to_numpy()
    return result


def no_labels(df: pd.DataFrame, column: str = "syllable") -> pd.DataFrame:
    """Return the result of labeling no row of *df*.

    The frame and key columns keep the dtypes they have in *df*, and the label
    column is ``int64``, so that concatenating it with another result keeps their
    dtypes.
    """
    empty = df.iloc[:0][[COLUMNS.frame_col, *_label_keys(df)]].reset_index(drop=True)
    empty.insert(1, column, np.empty(0, dtype=np.int64))
    return empty


def label_series(
    df: pd.DataFrame,
    label: Callable[[tuple[Scalar, ...], pd.DataFrame], npt.ArrayLike | None],
    column: str = "syllable",
) -> pd.DataFrame:
    """Label each series' rows of *df*, as :func:`iter_series` yields them.

    Args:
        df: The rows to label. Left unchanged.
        label: Called with each series' key and rows. It returns one label per
            row, or ``None`` to leave the series out of the result.
        column: The column of the labels.

    Returns:
        The frame and the label of each series' rows, the columns of
        :func:`series_columns`, so that the labels join back to the rows they
        describe, and the ``group`` and ``sequence`` of *df* when it has them, as
        the output of any other feature names its entry. The series come in the
        order of :func:`iter_series`, each in frame order. When no series is
        labeled the result has no rows, as :func:`no_labels` gives it.
    """
    labeled: list[pd.DataFrame] = []
    for key, rows in iter_series(df):
        labels = label(key, rows)
        if labels is None:
            continue
        labeled.append(label_rows(rows, labels, column))
    if not labeled:
        return no_labels(df, column)
    return pd.concat(labeled, ignore_index=True)


def refuse_repeated_series_rows(
    df: pd.DataFrame, who: str, order_col: str = COLUMNS.frame_col
) -> None:
    """Refuse *df* when a series has two rows of one *order_col* value.

    The series are those of :func:`iter_series`. The two perspectives of a pair
    at one frame are two series, and not a repeat.

    Args:
        df: The rows to check.
        who: The feature that the refusal names.
        order_col: The column that orders each series' rows.

    Raises:
        ValueError: Naming *who*, the first repeated *order_col* value and its
            series.
    """
    keys = series_columns(df)
    read = df.dropna(subset=keys) if keys else df
    repeated = np.flatnonzero(read.duplicated([order_col, *keys]).to_numpy())
    if repeated.size == 0:
        return
    first = int(repeated[0])
    where = f"{order_col} {read[order_col].iloc[first]}"
    if keys:
        series = ", ".join(f"{name} {read[name].iloc[first]}" for name in keys)
        where += f" of {series}"
    msg = f"{who}: {where} appears in more than one row"
    raise ValueError(msg)


def entry_identity(df: pd.DataFrame) -> tuple[str, str]:
    """Return the group and the sequence of *df*'s first row, as text.

    A table without the column, or without rows, has ``""`` for it.
    """
    group = ""
    sequence = ""
    if not df.empty:
        if COLUMNS.group_col in df.columns:
            group = str(df[COLUMNS.group_col].iloc[0])
        if COLUMNS.seq_col in df.columns:
            sequence = str(df[COLUMNS.seq_col].iloc[0])
    return group, sequence


def without_tracklets(
    table: pd.DataFrame, by_entry: Mapping[Entry, bool | None]
) -> npt.NDArray[np.bool_]:
    """Return, per row of *table*, whether its entry's tracks carry no tracklets.

    *by_entry* is the map that ``set_tracklets`` takes. A row is flagged only
    where its entry's answer is ``False``. A table without a ``group`` or a
    ``sequence`` column has no flagged row.
    """
    rows = len(table)
    columns = {COLUMNS.group_col, COLUMNS.seq_col}
    if False not in by_entry.values() or not columns <= set(table.columns):
        return np.zeros(rows, dtype=bool)
    return np.fromiter(
        (
            by_entry.get((text_cell(group), text_cell(sequence))) is False
            for group, sequence in zip(
                table[COLUMNS.group_col].to_numpy(),
                table[COLUMNS.seq_col].to_numpy(),
                strict=True,
            )
        ),
        dtype=bool,
        count=rows,
    )


def identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return the identity columns of *df* as a new table with *df*'s index.

    ``frame``, ``time``, ``group``, ``sequence`` and ``id`` are copied where *df*
    has them. A missing ``group`` or ``sequence`` is filled from the entry
    (:func:`entry_identity`), and a missing ``id`` is NaN. The base a feature
    that attaches columns to each row of its input writes them onto.
    """
    group, sequence = entry_identity(df)
    out = pd.DataFrame(index=df.index)
    for column in (
        COLUMNS.frame_col,
        COLUMNS.time_col,
        COLUMNS.group_col,
        COLUMNS.seq_col,
        COLUMNS.id_col,
    ):
        if column in df.columns:
            out[column] = df[column]
    if COLUMNS.group_col not in df.columns:
        out[COLUMNS.group_col] = group
    if COLUMNS.seq_col not in df.columns:
        out[COLUMNS.seq_col] = sequence
    if COLUMNS.id_col not in df.columns:
        out[COLUMNS.id_col] = np.nan
    return out


def meta_columns(df: pd.DataFrame) -> list[str]:
    """Return the sorted identity columns present in *df*.

    What a feature that rebuilds its output carries through unchanged. The
    complement of :func:`feature_columns` over the identity half, read from the
    pipeline's own ``META_COLS`` rather than spelled per feature -- five features
    spelled it separately and three of the spellings disagreed.
    """
    return sorted(META_COLS & set(df.columns))


# What to say when a missing column has a known producer. A tracks table records
# what the tracker measured; a heading is derived from keypoints, so no tracker
# reports one and no table carries it until a feature puts it there. Without this
# the error named the column and stopped, which is unhelpful precisely when the
# reason is "this moved out of the converters" rather than "your data is broken".
_PRODUCER_HINTS: dict[str, str] = {
    COLUMNS.orientation_col: (
        "no tracker reports a heading -- it is derived from keypoints. Run the "
        "'heading' feature first (choosing method='two_point' with front_idx/"
        "rear_idx, or method='pca'), or point orientation_col= at a column this "
        "table already has"
    ),
    "SPEED": (
        "speed is derived from position, not measured. Run the 'speed-angvel' "
        "feature first"
    ),
}


def ensure_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Raise ValueError if any required columns are missing from *df*.

    Names the feature that produces a missing column when there is one, so a
    table that simply has not had a step run against it says so, rather than
    reading as a malformed table.
    """
    missing = sorted(set(required) - set(df.columns))
    if not missing:
        return
    lines = [f"Missing required columns: {missing}"]
    lines.extend(
        f"  {column}: {_PRODUCER_HINTS[column]}."
        for column in missing
        if column in _PRODUCER_HINTS
    )
    raise ValueError("\n".join(lines))


def refuse_dimension_mismatch(
    columns: Iterable[str],
    dimensions: Dimensions,
    z_columns: Sequence[str],
    *,
    feature: str,
) -> None:
    """Raise ValueError when a table's axes disagree with the feature's *dimensions*.

    A world-frame table carries a ``Z`` column and one height column per
    keypoint. Measured at 2 it would silently project onto the plane, and a
    planar table measured at 3 has no heights to read.

    Args:
        columns: The table's columns.
        dimensions: The number of axes the feature measures in.
        z_columns: The height columns the feature reads at 3 dimensions.
        feature: The feature's name, for the message.

    Raises:
        ValueError: At 2, when the table has a ``Z`` column; at 3, when it lacks
            ``Z`` or any of *z_columns*.
    """
    present = set(columns)
    if dimensions == 2:
        if "Z" in present:
            raise ValueError(
                f"[{feature}] The table has a Z column, so it is a world-frame "
                "table that dimensions: 2 would flatten onto the plane. "
                "Set dimensions: 3 to measure it in 3D."
            )
        return
    missing = [name for name in ("Z", *z_columns) if name not in present]
    if missing:
        raise ValueError(
            f"[{feature}] dimensions: 3 needs the columns {missing}, which "
            "the table lacks. Set dimensions: 2 for a planar table."
        )


def refuse_unlabeled_templates(templates: pd.DataFrame, feature: str) -> None:
    """Raise when a labeled templates table holds a row with a negative label.

    ``-1`` marks an unlabeled row (``mosaic.core.helpers.UNLABELED``), which a
    classifier would otherwise learn as a class of its own. extract-labeled-templates
    0.4 never samples one, so such a row comes from an older run or a table built by
    hand.

    Args:
        templates: The table, with a ``label`` column.
        feature: The consuming feature's name, for the message.
    """
    labels = templates["label"].to_numpy()
    n_unlabeled = int((labels < 0).sum())
    if n_unlabeled:
        msg = (
            f"[{feature}] {n_unlabeled} template rows have a negative label, which "
            f"marks a row with no label; rerun extract-labeled-templates (0.4 or "
            f"later), which samples labeled rows only"
        )
        raise ValueError(msg)


def _provenance_rows(
    templates_path: Path,
    split: Literal["train", "test"],
    required: tuple[str, ...] = (),
) -> pd.DataFrame | None:
    """Return the rows of one split of the provenance beside *templates_path*.

    Args:
        templates_path: The ``templates.parquet`` of an ``extract-labeled-templates`` run.
        split: The split whose rows to return.
        required: Columns the provenance must have.

    Returns:
        The rows the run assigned to *split*, or ``None`` when the run left no
        ``template_provenance.parquet`` beside the templates or the file lacks one of
        *required*.
    """
    path = templates_path.parent / "template_provenance.parquet"
    if not path.exists():
        return None
    provenance = pd.read_parquet(path)
    if not set(required) <= set(provenance.columns):
        return None
    return provenance[provenance["split"] == split]


def _entries_of(rows: pd.DataFrame) -> list[tuple[str, str]]:
    """Return the ``(group, sequence)`` of each provenance row."""
    return [(str(g), str(s)) for g, s in zip(rows["group"], rows["sequence"])]


def entries_of_templates(
    templates_path: Path, split: Literal["train", "test"]
) -> list[tuple[str, str]] | None:
    """Return the entries of one split of the run that wrote *templates_path*.

    The provenance lists every entry the run saw, one that drew no template row
    included, which is why a fit that deals the entries reads it and not the rows.

    Args:
        templates_path: The ``templates.parquet`` of an ``extract-labeled-templates`` run.
        split: The split whose entries to return.

    Returns:
        The ``(group, sequence)`` of each entry the run assigned to *split*, or
        ``None`` when the run left no ``template_provenance.parquet`` beside the
        templates.
    """
    rows = _provenance_rows(templates_path, split)
    return None if rows is None else _entries_of(rows)


def train_labeled_frames_of_templates(
    templates_path: Path,
) -> dict[tuple[str, str], tuple[int, int]] | None:
    """Return the labeled frames of each train entry of the run that wrote *templates_path*.

    A classifier that cross-validates by block cuts these frames into blocks, the
    same frames that ``sequence-classifier`` reads from its own labeled input.

    Args:
        templates_path: The ``templates.parquet`` of an ``extract-labeled-templates`` run.

    Returns:
        The ``(first, stop)`` of each train entry that has a labeled frame: the first
        frame of any of its series that a label covers, and one past the last. An
        entry with no label has none. ``None`` when the run left no provenance
        beside the templates, or a provenance from before ``extract-labeled-templates``
        0.7, which does not record them.
    """
    rows = _provenance_rows(
        templates_path, "train", required=("labeled_start", "labeled_stop")
    )
    if rows is None:
        return None
    rows = rows[rows["labeled_start"].notna()]
    return {
        (str(g), str(s)): (int(first), int(stop))
        for g, s, first, stop in zip(
            rows["group"],
            rows["sequence"],
            rows["labeled_start"],
            rows["labeled_stop"],
            strict=True,
        )
    }


def train_entries_and_labeled_rows_of_templates(
    templates_path: Path,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int] | None] | None:
    """Return the train entries of the run that wrote *templates_path*, and their labeled rows.

    One read of the provenance gives both, for a fit that deals the entries and checks
    its memory on the rows they label.

    Args:
        templates_path: The ``templates.parquet`` of an ``extract-labeled-templates`` run.

    Returns:
        ``None`` when the run left no provenance beside the templates. Otherwise the
        ``(group, sequence)`` of each train entry, and the rows of each that its labels
        cover, counted over every series of the entry (an entry with no label has
        none). The second is ``None`` for a provenance from before
        ``extract-labeled-templates`` 0.8, which does not count them.
    """
    rows = _provenance_rows(templates_path, "train")
    if rows is None:
        return None
    entries = _entries_of(rows)
    if "labeled_rows" not in rows.columns:
        return entries, None
    labeled = rows[rows["labeled_rows"] > 0]
    return entries, {
        (str(g), str(s)): int(count)
        for g, s, count in zip(
            labeled["group"], labeled["sequence"], labeled["labeled_rows"], strict=True
        )
    }


# --- Shared helpers for per-sequence features ---


def clean_animal_track(
    g: pd.DataFrame,
    data_cols: list[str],
    order_col: str,
    config: InterpolationConfig,
) -> pd.DataFrame:
    """Sort, interpolate, fill, and drop rows with excessive missing data."""
    g = g.sort_values(order_col).copy()
    g = g.set_index(order_col)
    g[data_cols] = g[data_cols].replace([np.inf, -np.inf], np.nan)
    g[data_cols] = g[data_cols].interpolate(
        method="linear",
        limit=config.linear_interp_limit,
        limit_direction="both",
    )
    # pandas refuses a limit of 0, which here means no fill.
    if config.edge_fill_limit > 0:
        g[data_cols] = g[data_cols].ffill(limit=config.edge_fill_limit)
        g[data_cols] = g[data_cols].bfill(limit=config.edge_fill_limit)
    miss_frac = g[data_cols].isna().mean(axis=1)
    g = g.loc[miss_frac <= config.max_missing_fraction].copy()
    if g[data_cols].isna().any().any():
        med = g[data_cols].median()
        g[data_cols] = g[data_cols].fillna(med)
    g = g.reset_index()
    return g


def clean_tracks_grouped(
    df: pd.DataFrame,
    group_cols: list[str],
    data_cols: list[str],
    order_col: str,
    config: InterpolationConfig,
) -> pd.DataFrame:
    """Clean tracks per group, preserving group columns in the result.

    Pandas 3.0 excludes group columns from ``groupby().apply()`` results.
    This wrapper uses ``group_keys=True`` and resets the index to restore them.
    """
    return (
        df.groupby(group_cols, group_keys=True)
        .apply(
            lambda g: clean_animal_track(g, data_cols, order_col, config),
            include_groups=False,
        )
        .reset_index(level=group_cols)
        .reset_index(drop=True)
    )


TRACKED_A: Final = "tracked_A"
"""The column of :func:`join_pair_tracks` that is 1 where animal A is tracked."""

TRACKED_B: Final = "tracked_B"
"""The column of :func:`join_pair_tracks` that is 1 where animal B is tracked."""

ID_TRACKED_COLUMNS: Final[tuple[str, str]] = ("id1_tracked", "id2_tracked")
"""Whether the focal animal (``id1``) and the other animal (``id2``) are tracked.

Written beside the ``id1`` and ``id2`` of a pair table while its feature keeps the
frames where one animal is untracked: 1 where the animal is tracked and 0 where
the frame holds its interpolated values.
"""


def join_pair_tracks(
    track_a: pd.DataFrame,
    track_b: pd.DataFrame,
    *,
    on: str,
    keep_untracked: bool,
    carried: Sequence[str] = (),
    angles: Sequence[str] = (),
    angle_period: float = 2 * np.pi,
) -> pd.DataFrame:
    """Join the cleaned tracks of two animals on *on*, the frame of each row.

    Each track holds *on*, the *carried* columns and the same value columns, which
    the result names with an ``_A`` and a ``_B`` suffix. A carried column, such as
    ``time``, is one column in the result.

    Without *keep_untracked* the join is inner: a frame that either animal lacks
    has no row. With it the join is outer, so a frame that either animal is
    tracked in has a row. The values of the animal that lacks the frame are
    interpolated linearly in *on* between its tracked frames, and held at its
    nearest tracked value before its first frame and after its last. A median fill
    would put a false jump into every velocity beside the gap. A carried column
    comes from the animal that is tracked, the first when both are.
    :data:`TRACKED_A` and :data:`TRACKED_B` say which animals are.

    An *angles* column is interpolated along the shorter way round: the tracked
    samples of each animal are unwrapped before the fill, and the filled values are
    wrapped back into ``(-period / 2, period / 2]``. A heading that crosses the
    seam inside a gap would otherwise sweep a full turn.

    Args:
        track_a: The first animal's cleaned rows, sorted by *on*, one row a frame.
        track_b: The second animal's, with the columns of *track_a*.
        on: The column the two tracks join on.
        keep_untracked: Whether to keep a frame while one animal is tracked.
        carried: The columns that name the frame rather than measure an animal.
        angles: The value columns that hold a heading, a subset of the columns
            the tracks share.
        angle_period: The turn in the unit of the *angles* columns, ``2 * pi`` for
            radians and 360 for degrees.

    Returns:
        The joined rows, sorted by *on*.
    """
    values = [
        column for column in track_a.columns if column != on and column not in carried
    ]
    first = track_a[[on, *carried, *values]]
    if not keep_untracked:
        return first.merge(track_b[[on, *values]], on=on, suffixes=("_A", "_B"))
    second = track_b[[on, *carried, *values]]
    joined = first.merge(
        second, on=on, how="outer", suffixes=("_A", "_B"), sort=True
    ).reset_index(drop=True)
    measured = [f"{column}_{side}" for side in ("A", "B") for column in values]
    headings = [f"{column}_{side}" for side in ("A", "B") for column in angles]
    samples = joined.set_index(on)[measured]
    straightened = samples.copy()
    for heading in headings:
        known = samples[heading].notna()
        straightened.loc[known, heading] = np.unwrap(
            samples.loc[known, heading].to_numpy(dtype=np.float64), period=angle_period
        )
    filled = straightened.interpolate(method="index", limit_direction="both")
    half_turn = angle_period / 2
    for heading in headings:
        filled[heading] = filled[heading] - angle_period * np.ceil(
            (filled[heading] - half_turn) / angle_period
        )
    joined[measured] = samples.where(samples.notna(), filled).to_numpy()
    for column in carried:
        joined[column] = joined[f"{column}_A"].fillna(joined[f"{column}_B"])
        joined = joined.drop(columns=[f"{column}_A", f"{column}_B"])
    joined[TRACKED_A] = joined[on].isin(first[on]).astype(np.int8)
    joined[TRACKED_B] = joined[on].isin(second[on]).astype(np.int8)
    return joined


_LARGEST_LOSSES_SHOWN = 3


@dataclass(frozen=True)
class PairFrames:
    """The frames of one pair that both animals' tracks span, and the frames written.

    Attributes:
        sequence: The sequence of the pair.
        id_a: The first animal.
        id_b: The second animal.
        spanned: The frames of either animal's track between the later of the two
            first frames and the earlier of the two last frames.
        written: The frames of the pair that the feature wrote a row for.
    """

    sequence: str
    id_a: int
    id_b: int
    spanned: int
    written: int


def track_frames(
    df: pd.DataFrame, order_col: str
) -> dict[tuple[str, int], npt.NDArray[np.generic]]:
    """Return the sorted frames of each animal's track in *df*, before any cleaning.

    Args:
        df: The tracks, with ``sequence`` and ``id`` columns.
        order_col: The column that orders the frames.

    Returns:
        The distinct values of *order_col* of each ``(sequence, id)``, ascending.
    """
    tracks: dict[tuple[str, int], npt.NDArray[np.generic]] = {}
    sequences = df[COLUMNS.seq_col].astype(str).to_numpy()
    animals = df[COLUMNS.id_col].to_numpy(dtype=np.int64)
    order = df[order_col].to_numpy()
    for sequence in np.unique(sequences):
        in_sequence = sequences == sequence
        for animal in np.unique(animals[in_sequence]):
            mine = in_sequence & (animals == animal)
            tracks[(str(sequence), int(animal))] = np.unique(order[mine])
    return tracks


def _count_pair(
    tracks: Mapping[tuple[str, int], npt.NDArray[np.generic]],
    sequence: str,
    id_a: int,
    id_b: int,
    written: npt.NDArray[np.generic] | None,
) -> PairFrames:
    """Count the frames that the tracks of one pair span, with the frames written.

    A frame an animal has no row for is spanned when the other animal's track
    brackets it. A written frame outside what the tracks span counts for nothing:
    a kept frame that only one animal's track reaches is no frame the pair lacked.
    """
    frames_a = tracks.get((sequence, id_a))
    frames_b = tracks.get((sequence, id_b))
    if frames_a is None or frames_b is None:
        return PairFrames(sequence, id_a, id_b, 0, 0)
    first = max(frames_a[0], frames_b[0])
    last = min(frames_a[-1], frames_b[-1])
    union = np.union1d(frames_a, frames_b)
    within = (union >= first) & (union <= last)
    spanned = int(np.count_nonzero(within))
    if written is None:
        return PairFrames(sequence, id_a, id_b, spanned, 0)
    kept = np.count_nonzero((written >= first) & (written <= last))
    return PairFrames(sequence, id_a, id_b, spanned, int(kept))


def report_pair_frames(
    who: str,
    df: pd.DataFrame,
    tracks: Mapping[tuple[str, int], npt.NDArray[np.generic]],
    written: Mapping[tuple[str, int, int], npt.NDArray[np.generic]],
    *,
    keep_untracked: bool = False,
) -> None:
    """Log how many of the frames that both animals span a pair feature wrote.

    The pairs are those of the animals the tracks name before cleaning, so a pair
    whose animal cleaning removed counts as written 0. A loss is a warning, and it
    names the pairs that lost the most. A table that lost none is an info line.
    A frame the span holds that a feature wrote a row for counts as written, and a
    row that only one animal's track reaches, outside the span, counts for nothing.

    Args:
        who: The feature, which the message names.
        df: The entry's table, which names its group and sequences and its arenas.
        tracks: The frames of each animal's track before cleaning, from
            :func:`track_frames`.
        written: The frames the feature wrote a row for, by ``(sequence, id_a,
            id_b)``. A pair that is absent wrote none.
        keep_untracked: Whether the feature keeps a frame while one animal is
            tracked, which the warning says.
    """
    sequences = sorted({sequence for sequence, _ in tracks})
    arenas = id_arenas(df)
    counts = [
        _count_pair(
            tracks,
            sequence,
            int(id_a),
            int(id_b),
            written.get((sequence, id_a, id_b)),
        )
        for sequence in sequences
        for id_a, id_b in individual_pairs(
            sorted(animal for name, animal in tracks if name == sequence), arenas
        )
    ]
    if not counts:
        return
    entry = _entry_label(df, sequences)
    spanned = sum(count.spanned for count in counts)
    total = sum(count.written for count in counts)
    lost = spanned - total
    share = 100.0 * lost / spanned if spanned else 0.0
    summary = (
        f"entry {entry}: {total} of {spanned} frames that both animals' tracks "
        f"span have a row ({lost} lost, {share:.1f}%)"
    )
    if lost <= 0:
        log.info("[%s] %s", who, summary)
        return
    worst = sorted(counts, key=lambda count: count.written - count.spanned)[
        :_LARGEST_LOSSES_SHOWN
    ]
    pairs = "; ".join(
        f"sequence {count.sequence}, ids {count.id_a} and {count.id_b}: "
        f"{count.written} of {count.spanned}"
        for count in worst
        if count.spanned > count.written
    )
    rule = (
        "A frame where neither animal has a row after cleaning gets none"
        if keep_untracked
        else "A frame where either animal has no row after cleaning gets none"
    )
    log.warning("[%s] %s. %s. Largest losses: %s", who, summary, rule, pairs)


def _entry_label(df: pd.DataFrame, sequences: Sequence[str]) -> str:
    """The ``group/sequence`` of each sequence of *df*, joined by commas."""
    if COLUMNS.group_col not in df.columns:
        return ", ".join(sequences)
    groups = df.groupby(df[COLUMNS.seq_col].astype(str))[COLUMNS.group_col].first()
    return ", ".join(f"{groups[sequence]}/{sequence}" for sequence in sequences)


def smooth_1d(x: np.ndarray, win: int) -> np.ndarray:
    """Moving average with reflected padding."""
    if win is None or win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, pad_width=pad, mode="reflect")
    ker = np.ones(win, dtype=float) / float(win)
    return np.convolve(xp, ker, mode="valid")


def gradient_along(
    values: np.ndarray, sample_times: np.ndarray | None = None
) -> np.ndarray:
    """Central-difference derivative of *values*, NaN for a series under 2 samples.

    ``np.gradient`` raises on one sample, which would fail a whole recording
    for one short fragment. Without *sample_times* the derivative is per
    sample, and a caller scales it by the frame rate. With them it is per unit
    of their time, so unevenly spaced samples are differenced over their real
    spacing.
    """
    if len(values) >= 2:
        if sample_times is None:
            return np.gradient(values)
        return np.gradient(values, sample_times)
    return np.full(len(values), np.nan)


def with_frame_times(
    out: pd.DataFrame, source: pd.DataFrame, order_col: str
) -> pd.DataFrame:
    """*out* with the ``time`` of each of its ``frame`` rows, read off *source*.

    A pair feature writes rows keyed by frame and joined to nothing that could
    supply their time, and a later step that measures a frame rate (the wavelets,
    ``temporal-stack``) needs it. The time of a frame is the first *source* time
    recorded for it. When *order_col* is ``time``, the output's ``frame`` column
    holds the seconds, which are copied. Left as it is when *source* has no
    ``time`` or *out* is empty.
    """
    if out.empty or COLUMNS.time_col in out.columns:
        return out
    frame = out[COLUMNS.frame_col]
    if order_col == COLUMNS.time_col:
        return out.assign(**{COLUMNS.time_col: frame.to_numpy(dtype=np.float64)})
    if COLUMNS.time_col not in source.columns:
        return out
    first = source.drop_duplicates(order_col).set_index(order_col)[COLUMNS.time_col]
    return out.assign(**{COLUMNS.time_col: frame.map(first).to_numpy(dtype=np.float64)})


def with_source_time(out: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """*out* with the ``time`` of each of its frames, read off the *source* it came from.

    :func:`with_frame_times` for a feature whose output is keyed by ``frame`` and
    whose order column is the source's own. Left as it is when *out* is empty or has
    no ``frame``, or *source* has no order column.
    """
    if out.empty or COLUMNS.frame_col not in out.columns:
        return out
    try:
        order_col = resolve_order_col(source)
    except ValueError:
        return out
    return with_frame_times(out, source, order_col)


def pair_sample_times(joined: pd.DataFrame, order_col: str) -> np.ndarray:
    """The seconds of each row of a pair's joined series, from the first partner's ``time``.

    The series is joined on the order column, renamed ``frame``. When that column
    is the ``time`` itself, its values are the seconds.
    """
    column = COLUMNS.frame_col if order_col == COLUMNS.time_col else COLUMNS.time_col
    return joined[column].to_numpy(dtype=np.float64)


def unwrap_diff(theta: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    """Angular velocity per second of the angles at *sample_times*, NaN for one angle."""
    return gradient_along(np.unwrap(theta), sample_times)


def wrap_angle(x: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


def ego_rotate(
    dx: np.ndarray, dy: np.ndarray, heading: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate world-frame deltas into ego frame (heading aligned with +x)."""
    ct = np.cos(heading)
    st = np.sin(heading)
    dx_ego = dx * ct + dy * st
    dy_ego = -dx * st + dy * ct
    return dx_ego, dy_ego


@dataclass(frozen=True)
class BodyFrame:
    """An individual's body frame on each row, set by its neck and tail base.

    Attributes:
        heading: The angle in radians of the tail-to-neck vector in the XY
            plane, NaN on a row where the frame is undefined.
        center_x: The X of the midpoint of neck and tail base, NaN where the
            frame is undefined.
        center_y: The Y of that midpoint, NaN where the frame is undefined.
    """

    heading: npt.NDArray[np.float64]
    center_x: npt.NDArray[np.float64]
    center_y: npt.NDArray[np.float64]


def body_frame(
    neck: npt.NDArray[np.float64], tail: npt.NDArray[np.float64]
) -> BodyFrame:
    """The body frame on each row, from ``(n_rows, n_axes)`` positions.

    With :func:`ego_rotate`, the frame maps a world vector to its component
    along the heading and its component along the heading's left-hand normal.
    On a 3D table the heading is the tail-to-neck vector projected on the XY
    plane, so the rotation is about the vertical Z axis.

    The frame is undefined on a row where either keypoint has a coordinate that
    is not finite, or where the two coincide in the XY plane.
    """
    forward = neck[:, :2] - tail[:, :2]
    length = np.hypot(forward[:, 0], forward[:, 1])
    present = np.isfinite(neck).all(axis=1) & np.isfinite(tail).all(axis=1)
    undefined = ~present | ~(length > 0)
    heading = np.arctan2(forward[:, 1], forward[:, 0])
    center = (neck[:, :2] + tail[:, :2]) / 2
    heading[undefined] = np.nan
    center[undefined] = np.nan
    return BodyFrame(heading=heading, center_x=center[:, 0], center_y=center[:, 1])


# --- Row-wise statistics over an individual's keypoints ---
#
# A feature that measures each (frame, id) by its keypoints computes every row at
# once on ``(n_rows, n_keypoints)`` arrays. A keypoint that is missing is NaN in
# both coordinates, so the statistics below read a sorted row, NaN last, and the
# count of entries before the NaN.

# Floats held in one block of rows, so that the temporaries of a block (a few arrays
# of that size) stay in the tens of megabytes however long the entry is.
_BLOCK_CELLS = 1 << 20


def block_rows(width: int) -> int:
    """Return how many rows of *width* floats to compute at once."""
    return max(1, _BLOCK_CELLS // max(width, 1))


def one_row_per_frame_and_id(df: pd.DataFrame) -> pd.DataFrame:
    """Return the first row of each ``(frame, id)`` of *df*, ordered by frame, then id.

    A feature that measures an individual in a frame reads one row of it. The
    tracks guarantee one, and a repeat is ignored rather than averaged. A row
    with no frame or no id belongs to no individual and is left out.
    """
    keys = df[[COLUMNS.frame_col, COLUMNS.id_col]]
    first = ~keys.duplicated() & keys.notna().all(axis=1)
    return df[first].sort_values([COLUMNS.frame_col, COLUMNS.id_col], kind="stable")


def finite_keypoints(
    rows: pd.DataFrame, pose_pairs: Sequence[tuple[str, str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the x and y of every keypoint of *rows*, NaN in both where either is not finite.

    Args:
        rows: A table with the pose columns.
        pose_pairs: The ``(x_column, y_column)`` pairs, in keypoint order, as
            ``pose_column_pairs`` returns them.

    Returns:
        Two ``(len(rows), len(pose_pairs))`` float64 arrays. A keypoint with one
        coordinate missing is missing as a whole.
    """
    x = rows[[x_col for x_col, _ in pose_pairs]].to_numpy(dtype=float)
    y = rows[[y_col for _, y_col in pose_pairs]].to_numpy(dtype=float)
    missing = ~(np.isfinite(x) & np.isfinite(y))
    return np.where(missing, np.nan, x), np.where(missing, np.nan, y)


def sort_nan_last(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort each row of *values* ascending, NaN last, and count the entries that are not NaN."""
    ordered = np.sort(values, axis=1)
    return ordered, np.count_nonzero(~np.isnan(ordered), axis=1)


def _row_entry(ordered: np.ndarray, index: np.ndarray) -> np.ndarray:
    return np.take_along_axis(ordered, index[:, None], axis=1)[:, 0]


def row_max(ordered: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Return the largest of the first *count* entries of each sorted row, NaN for none."""
    return _row_entry(ordered, np.maximum(count - 1, 0))


def row_median(ordered: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Return the median of the first *count* entries of each sorted row, NaN for none."""
    last = np.maximum(count - 1, 0)
    middle = (_row_entry(ordered, last // 2) + _row_entry(ordered, (last + 1) // 2)) / 2
    return np.where(count > 0, middle, np.nan)


def row_quantile(ordered: np.ndarray, count: np.ndarray, q: float) -> np.ndarray:
    """Return the *q* quantile of the first *count* entries of each sorted row, NaN for none.

    Interpolates linearly between neighbours, as ``np.quantile`` does.

    Raises:
        ValueError: *q* is outside ``[0, 1]``.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("Quantiles must be in the range [0, 1]")
    last = np.maximum(count - 1, 0)
    position = last * q
    below = np.floor(position).astype(np.intp)
    low = _row_entry(ordered, below)
    high = _row_entry(ordered, np.minimum(below + 1, last))
    gap = position - below
    step = high - low
    value = np.where(gap >= 0.5, high - step * (1 - gap), low + step * gap)
    return np.where(count > 0, value, np.nan)


def point_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the Euclidean distance between corresponding points.

    Args:
        a: Points with the coordinate axis last.
        b: Points with the coordinate axis last, broadcastable against *a*.

    Returns:
        The distances, with the broadcast shape of *a* and *b* less the
        coordinate axis.
    """
    return np.sqrt(((a - b) ** 2).sum(axis=-1))


def pairwise_median_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return, for each row, the median distance between its keypoints.

    Args:
        x: ``(n_rows, n_keypoints)`` x coordinates, NaN where a keypoint is
            missing, as :func:`finite_keypoints` returns them.
        y: The same for y.

    Returns:
        The ``(n_rows,)`` medians over the keypoints present, NaN for a row with
        fewer than two.
    """
    n_rows, n_keypoints = x.shape
    median = np.full(n_rows, np.nan)
    first, second = np.triu_indices(n_keypoints, k=1)
    step = block_rows(first.size)
    for lo in range(0, n_rows if first.size else 0, step):
        dx = x[lo : lo + step, first] - x[lo : lo + step, second]
        dy = y[lo : lo + step, first] - y[lo : lo + step, second]
        ordered, count = sort_nan_last(np.sqrt(dx * dx + dy * dy))
        median[lo : lo + step] = row_median(ordered, count)
    return median


# --- Memory preflight for a fit that holds its training set ---


def check_memory_headroom(
    estimated_bytes: int, feature: str, what: str, advice: str
) -> None:
    """Raise when *estimated_bytes* would leave less than a fifth of the available memory.

    A fit that holds its whole training set, and copies of it, fails late and
    takes the host with it. This asks first, against the memory left under a
    container's limit or else the host's available memory. Where no memory is
    reported, as without ``psutil``, it passes.

    Args:
        estimated_bytes: The peak the work adds to what the process holds.
        feature: The feature that refuses, which the message names.
        what: What the estimate is of, such as ``"fitting 6 models on 143,000
            rows"``.
        advice: What the user can change, in a sentence that ends the message.

    Raises:
        MemoryError: The estimate exceeds 80% of the available memory.
    """
    _, available = usable_memory_bytes()
    if not exceeds_memory_share(estimated_bytes, available):
        return
    msg = (
        f"[{feature}] {what} would take about {format_size(estimated_bytes)} "
        f"at its peak, and only {format_size(available)} of memory is "
        f"available. {advice}"
    )
    raise MemoryError(msg)


# --- Cross-validation by sequence ---
#
# A classifier that holds each training sequence out of the model that scores it deals
# the sequences into folds once, at its fit, and chooses a fold's model for each entry it
# scores. The two halves live here so that every classifier deals and chooses alike.


def _cv_entry_key(seed: int, group: str, sequence: str) -> str:
    """Return the sort key of an entry: the sha256 of the JSON text ``[seed, group, sequence]``.

    JSON keeps a group and a sequence apart (``("a", "bc")`` and ``("ab", "c")``
    differ, and a blank group stays a blank string), and unlike ``hash()`` it is
    the same in every process.
    """
    text = json.dumps([seed, group, sequence], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cv_fold_assignment(
    entries: Iterable[Entry],
    n_folds: int,
    seed: int = 0,
    ties: Mapping[Entry, Hashable] | None = None,
) -> dict[Entry, int]:
    """Deal entries into *n_folds* folds, balanced in their count, keeping each tie in one fold.

    A tie is the entries that *ties* gives one value, and an entry absent from it
    is a tie by itself. The ties are ordered by descending size, then by the
    smallest sha256 of ``[seed, group, sequence]`` among their entries, and each
    goes to the fold with the fewest entries so far, the lowest index on a tie.
    With every entry a tie by itself, entry ``rank`` goes to fold
    ``rank % n_folds``, and folds differ by at most one entry. The result depends
    on the entries, the ties and the seed alone: not on the order they arrive in,
    the process, or the rows each drew.

    Args:
        entries: The ``(group, sequence)`` of every entry to deal. A repeated
            entry is dealt once.
        n_folds: The number of folds, at least 2 and at most the number of
            ties.
        seed: Changes the folds and nothing else.
        ties: The tie of each entry, such as a component of entries that share
            an animal or the divisions of one recording. Unset, every entry is
            a tie by itself.

    Returns:
        The fold, from 0, of each entry.

    Raises:
        ValueError: *n_folds* is below 2 or above the number of ties.
    """
    unique = sorted(set(entries))
    if n_folds < 2:
        msg = f"cross-validation needs at least 2 folds, not {n_folds}"
        raise ValueError(msg)
    members: dict[tuple[bool, Hashable], list[Entry]] = {}
    for entry in unique:
        tie = (
            (True, ties[entry])
            if ties is not None and entry in ties
            else (False, entry)
        )
        members.setdefault(tie, []).append(entry)
    if n_folds > len(members):
        tied = "" if ties is None else f", tied into {len(members)} ties,"
        msg = (
            f"cannot deal {len(unique)} train entries{tied} into {n_folds} folds. "
            f"Lower the number of folds to at most {len(members)}"
        )
        raise ValueError(msg)
    ordered = sorted(
        members.values(),
        key=lambda tie: (-len(tie), min(_cv_entry_key(seed, *entry) for entry in tie)),
    )
    sizes = [0] * n_folds
    fold_of: dict[Entry, int] = {}
    for tie in ordered:
        fold = sizes.index(min(sizes))
        sizes[fold] += len(tie)
        fold_of.update(dict.fromkeys(tie, fold))
    return fold_of


def cv_block_bounds(first: int, stop: int, n_blocks: int) -> list[tuple[int, int, int]]:
    """Cut the frames ``first`` up to ``stop`` into *n_blocks* contiguous, near-equal blocks.

    Block ``i`` of ``n_blocks`` spans ``first + i * span // n_blocks`` up to
    ``first + (i + 1) * span // n_blocks``, with ``span = stop - first``, so the
    blocks tile the range exactly and differ in length by at most one frame. A range
    shorter than *n_blocks* has fewer non-empty blocks: an empty one is left out, and
    the others keep their index.

    Args:
        first: The first frame of the range.
        stop: One past the last frame of the range.
        n_blocks: The number of blocks, at least 1.

    Returns:
        ``(index, start, stop)`` of each non-empty block, in order, half-open in
        the frame number.
    """
    span = stop - first
    edges = [first + (i * span) // n_blocks for i in range(n_blocks)] + [stop]
    return [
        (index, edges[index], edges[index + 1])
        for index in range(n_blocks)
        if edges[index + 1] > edges[index]
    ]


def _cv_block_key(seed: int, group: str, sequence: str, block: int) -> str:
    """Return the sort key of a block: the sha256 of the JSON text ``[seed, group, sequence, block]``."""
    text = json.dumps([seed, group, sequence, block], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cv_block_assignment(
    blocks: Iterable[tuple[str, str, int]], n_folds: int, seed: int = 0
) -> dict[tuple[str, str, int], int]:
    """Deal blocks into *n_folds* folds, balanced in their count.

    The block counterpart of :func:`cv_fold_assignment`: the blocks are ordered by the
    sha256 of ``[seed, group, sequence, block]`` and dealt out in turn, so block
    ``rank`` goes to fold ``rank % n_folds``. A dataset with one training sequence
    therefore still has *n_folds* folds, and the result depends on the blocks and the
    seed alone, not on the order they arrive in or the process.

    Args:
        blocks: The ``(group, sequence, block index)`` of every block to deal. A
            repeated block is dealt once.
        n_folds: The number of folds, at least 2 and at most the number of blocks.
        seed: Changes the folds and nothing else.

    Returns:
        The fold, from 0, of each block.

    Raises:
        ValueError: *n_folds* is below 2 or above the number of blocks.
    """
    unique = sorted(set(blocks))
    if n_folds < 2:
        msg = f"cross-validation needs at least 2 folds, not {n_folds}"
        raise ValueError(msg)
    if n_folds > len(unique):
        msg = (
            f"cannot deal {len(unique)} blocks into {n_folds} folds. Lower the "
            f"number of folds to at most {len(unique)}, or cut each sequence "
            "into more blocks"
        )
        raise ValueError(msg)
    ranked = sorted(unique, key=lambda block: _cv_block_key(seed, *block))
    return {block: rank % n_folds for rank, block in enumerate(ranked)}


def scored_entry(df: pd.DataFrame, feature: str) -> tuple[str, str]:
    """Return the ``(group, sequence)`` of the one entry that *df* holds, for cross-validation.

    The entry is read from the ``group`` and ``sequence`` columns by
    :func:`entry_identity`, the function that names an entry in the templates. A
    table without those columns would read as the entry ``("", "")``, which is in
    no fold, and would be scored by the full model that was fitted on its own
    sequence. It is refused instead.

    Args:
        df: One entry's table.
        feature: The feature that scores, which the message names.

    Raises:
        ValueError: *df* lacks ``group`` or ``sequence``, or holds more than one entry.
    """
    missing = [
        column for column in (COLUMNS.group_col, COLUMNS.seq_col) if column not in df
    ]
    if missing:
        msg = (
            f"[{feature}] cross-validation names the fold of an entry by its "
            f"group and sequence, and the input lacks {missing}"
        )
        raise ValueError(msg)
    if len(df[[COLUMNS.group_col, COLUMNS.seq_col]].drop_duplicates()) > 1:
        msg = (
            f"[{feature}] cross-validation scores one entry at a time, and the "
            "input holds more than one entry"
        )
        raise ValueError(msg)
    return entry_identity(df)


def out_of_fold_choice(
    df: pd.DataFrame, fold_of: Mapping[tuple[str, str], int], feature: str
) -> int | None:
    """Return the fold whose model scores the entry *df* holds, ``None`` for the full model.

    An entry in a fold is scored by the model that was fitted without it. Any other
    entry, such as one of a test group, was in no fold's training rows and no
    model's, so the full model scores it. The entry is named by :func:`scored_entry`.

    Args:
        df: One entry's table.
        fold_of: The fold of each ``(group, sequence)`` that was dealt.
        feature: The feature that scores, which the message names.

    Raises:
        ValueError: *df* lacks ``group`` or ``sequence``, or holds more than one entry.
    """
    return fold_of.get(scored_entry(df, feature))


def write_bundle(path: Path, bundle: object) -> None:
    """Write a fitted state's bundle to *path* atomically.

    A feature's ``load_state`` tests for one file and takes the state to be whole
    when it is there, so that file is written last, after the files that belong
    to it. A bundle of several models takes a while to write, and a kill or a
    second invocation of the run must not leave ``load_state`` a partial file.
    """
    import joblib

    atomic_write(path, lambda temporary: joblib.dump(bundle, temporary))
