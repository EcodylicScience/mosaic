"""
IndividualAggregate -- one summary row per individual of an entry.

Consumes any feature output (or raw tracks) and reduces the rows of each
individual to one row by applying each chosen aggregation
(mean/median/min/max/std/sum/count/duration/share) to each chosen column, over
all its frames. The optional pre-aggregation steps of ``frame-aggregate`` apply
here too: ``transform="abs"`` for magnitudes, and ``threshold=X`` with ``"mean"``
in ``aggs`` for the fraction of an individual's rows that exceed it.
``duration`` sums the seconds of the rows, and ``share`` gives the fraction of
the seconds that a column holds each of its values. Both read the input's
``time`` column. An input with an ``arena`` column keys each row by its arena
too, and ``subgroup_col`` splits an individual's rows by that column's value, or
by each column's when it lists several.
``bin_s`` gives one row per individual and time bin of that many seconds,
anchored at time 0.

Individual input is grouped by ``id``, and pair input by the focal ``id1``,
which the output names ``id``. The class docstring states why pair input reads
every perspective row.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, final

import pandas as pd

from mosaic.core.pipeline.column_contract import (
    Conditional,
    AnyOf,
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
    AggregateParams,
    blank_rows,
    reduce_column,
    split_keys,
)
from .registry import register_feature

_FOCAL_ID = "id1"


@final
@register_feature
class IndividualAggregate:
    """
    Per-sequence feature reducing the rows of each individual to one row.

    Output columns (one row per individual, subgroup, subset, value bin and bin):
      - group, sequence: the entry, copied from the frame
      - id: the individual, or the focal ``id1`` of pair input
      - arena: when the input has it
      - <subgroup_col>: when set
      - subset: the subset's name, when ``subsets`` is set; a subset that keeps
        no row of the entry has a blank row for each individual, and one that
        keeps rows of other individuals but none of this one has no row for it
      - <column>_bin: the 0-based bin of each ``value_bins`` column, a nullable
        integer; ``dense`` writes every bin of each individual
      - bin_start, bin_end: the bin in seconds, when ``bin_s`` is set
      - <keep_columns>: each kept column, with its one value per row
      - <column>_<agg>: the aggregated value, for each column and aggregation
      - <column>_share_<value>: for ``share``, in place of ``<column>_share``,
        one column per value of the column

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.individual_aggregate.IndividualAggregate.Params`.

    Notes:
        An entry whose ``filter_expr`` keeps no row still writes a row for each
        individual, with 0 for ``sum``, ``count`` and ``duration`` and NaN for every
        other aggregation, so that every entry of a run has the same columns.
        ``share`` is NaN in each column of ``categories``, and writes none when that
        is unset. With ``bin_s`` the individual has that row for each bin that a row
        of it starts in before the filter.

        Pair input is reduced over every perspective row grouped by ``id1``. Each
        ordered pair row is one focal's view of the pair, so a directional column
        such as ``A_speed`` belongs to its focal, and ``perspective == 0`` would
        drop every row whose focal is the higher id. Every aggregation reads all of
        a focal's rows; the params have no ``pairs`` field.

        This feature does not filter ``bad_frame`` automatically. Either consume
        upstream output that has already filtered them, or pass
        ``filter_expr="~bad_frame"`` (when the column is present).
    """

    category = "summary"
    name = "individual-aggregate"
    # 0.3: the duration and share aggregations write seconds and time fractions.
    # 0.4: an entry whose filter keeps no row writes a row of zero counts and NaN.
    version = "0.4"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    # One row per individual of the entry, which a neighbor's rows would change.
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        ParamColumn("columns"),
        ParamColumn("subgroup_col"),
        ParamColumn("keep_columns"),
        ParamColumn("value_bins", key="column"),
        AnyOf((Column(C.id_col), Column(_FOCAL_ID))),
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
            Column(C.id_col),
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

    class Params(AggregateParams):
        focus_parameters: ClassVar[tuple[str, ...]] = ("columns", "aggs", "bin_s")

        pass

    def __init__(
        self,
        inputs: IndividualAggregate.Inputs = Inputs(("tracks",)),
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
        # The filter reads the input's own names, so pair input keeps id1 until
        # the rows are reduced.
        focal = C.id_col if C.id_col in df.columns else _FOCAL_ID
        keys = [C.group_col, C.seq_col, focal, *split_keys(df, self.params)]
        reduced = reduce_column(
            df, self.params, keys=keys, who=self.name, pairs="each_perspective"
        )
        result = blank_rows(df, self.params, keys, reduced)
        return result.rename(columns={focal: C.id_col})
