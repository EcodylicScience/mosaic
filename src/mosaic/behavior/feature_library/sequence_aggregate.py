"""
SequenceAggregate -- one summary row per entry.

Consumes any feature output (or raw tracks) and reduces every row of an entry
to one row by applying each chosen aggregation (mean/median/min/max/std/sum/
count/duration/share) to each chosen column, over all its frames and all its
ids. The optional pre-aggregation steps of ``frame-aggregate`` apply here too:
``transform="abs"`` for magnitudes, and ``threshold=X`` with ``"mean"`` in
``aggs`` for the fraction of rows that exceed it. ``duration`` sums the seconds
of the rows, and ``share`` gives the fraction of the seconds that a column holds
each of its values. Both read the input's ``time`` column. An input with an
``arena`` column gives one row per arena, and ``subgroup_col`` one row per value
of that column, or per combination of values when it lists several. ``bin_s``
gives one row per entry and time bin of that many seconds, anchored at time 0.

The class docstring states which rows of a pair table sum, count and duration read.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, final

import pandas as pd

from mosaic.core.pipeline.column_contract import (
    Conditional,
    Column,
    ParamColumn,
    ParamIs,
    Provides,
    Requirement,
    When,
    kept,
)
from mosaic.core.pipeline.types import (
    COLUMNS as C,
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.feature_levels import RelatesLevel

from mosaic.core.pipeline.types.data_config import BIN_END, BIN_START
from mosaic.core.schema import ARENA_COLUMN
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .aggregate_common import (
    BIN_SUFFIX,
    SUBSET,
    PairAggregateParams,
    blank_rows,
    reduce_column,
    split_keys,
)
from .registry import register_feature


@final
@register_feature
class SequenceAggregate:
    """
    Per-sequence feature reducing the rows of an entry to one row per group.

    Output columns (one row per entry, arena, subgroup, subset, value bin and bin):
      - group, sequence: the entry, copied from the frame
      - arena: when the input has it
      - <subgroup_col>: when set
      - subset: the subset's name, when ``subsets`` is set
      - <column>_bin: the 0-based bin of each ``value_bins`` column, a nullable
        integer
      - bin_start, bin_end: the bin in seconds, when ``bin_s`` is set
      - <keep_columns>: each kept column, with its one value per row
      - <column>_<agg>: the aggregated value, for each column and aggregation
      - <column>_share_<value>: for ``share``, in place of ``<column>_share``,
        one column per value of the column

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.sequence_aggregate.SequenceAggregate.Params`.

    Notes:
        A pair table holds each pair once per perspective. For sum/count/duration,
        ``pairs="once"`` keeps the ``perspective == 0`` rows when the input has a
        ``perspective`` column, so each pair counts once, and
        ``pairs="each_perspective"`` reads every row. Under ``auto`` a recipe's plan
        writes ``once`` for a column that the features behind it declare symmetric over
        mirrored rows, with no ``filter_expr``, no ``subsets`` and no ``value_bins``
        column that is not symmetric too, and every other ``auto`` reads every row. A
        run outside a plan (``mosaic run --feature``) reads every row under ``auto``;
        set ``pairs="once"``, or ``filter_expr="perspective == 0"``, to count each pair
        once there. For mean/median/min/max/std/share every row is read under any rule.

        An entry whose ``filter_expr`` keeps no row still writes its row, with 0 for
        ``sum``, ``count`` and ``duration`` and NaN for every other aggregation, so that
        every entry of a run has the same columns. ``share`` is NaN in each column of
        ``categories``, and writes none when that is unset. With ``bin_s`` the entry has
        that row for each bin that a row of its group starts in before the filter, so a
        step that joins this output by its bins finds a row in each bin; a group none of
        whose rows has a time has no row.

        With ``subsets``, each subset that keeps no row of the entry writes that blank
        row too, for every group of the entry, so that every entry has a row for each
        subset. With ``value_bins``, a blank row has a null ``<column>_bin``, and with
        ``dense`` it is the full grid of bins for each group of the entry, in each of
        its time bins.

        This feature does not filter ``bad_frame`` automatically. Either consume
        upstream output that has already filtered them, or pass
        ``filter_expr="~bad_frame"`` (when the column is present).
    """

    category = "summary"
    name = "sequence-aggregate"
    # 0.3: an entry whose filter keeps no row writes a row of zero counts and NaN.
    # 0.4: the duration and share aggregations write seconds and time fractions.
    # 0.5: a blank row of a binned entry has the bins its group's rows start in.
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    # One row per entry, which a neighbor's rows would change.
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        ParamColumn("columns"),
        ParamColumn("subgroup_col"),
        ParamColumn("keep_columns"),
        ParamColumn("value_bins", key="column"),
        Column(C.group_col),
        Column(C.seq_col),
        When(Column(C.time_col), (ParamIs("aggs", equals="duration"),)),
        When(Column(C.time_col), (ParamIs("aggs", equals="share"),)),
        When(Column(C.time_col), (ParamIs("bin_s"),)),
        When(ParamColumn("order_col"), (ParamIs("aggs", equals="first_pass"),)),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.group_col),
            Column(C.seq_col),
            ParamColumn("subgroup_col"),
            ParamColumn("keep_columns"),
            ParamColumn("value_bins", key="column", suffix=BIN_SUFFIX),
            ParamColumn(
                "columns",
                suffixes="aggs",
                families=("share",),
                members="categories",
                open_families=("quantile",),
            ),
        ),
        conditional=(
            *kept(ARENA_COLUMN),
            Conditional(Column(BIN_START), when_param="bin_s"),
            Conditional(Column(BIN_END), when_param="bin_s"),
            Conditional(Column(SUBSET), when_param="subsets"),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    pair_rule_column: ClassVar[str] = "columns"

    class Params(PairAggregateParams):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "columns",
            "aggs",
            "bin_s",
            "subgroup_col",
        )

        pass

    def __init__(
        self,
        inputs: SequenceAggregate.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- State protocol (stateless) ---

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

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        keys = [C.group_col, C.seq_col, *split_keys(df, self.params)]
        reduced = reduce_column(
            df, self.params, keys=keys, who=self.name, pairs=self.params.pair_read()
        )
        return blank_rows(df, self.params, keys, reduced)
