from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    AnyOf,
    Column,
    Derived,
    ParamColumn,
    ParamIs,
    Provides,
    Requirement,
    When,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params

from .helpers import apply_exclude_cols
from .registry import register_feature

_NBINS_DESCRIPTION = (
    "The count of bin edges spanning -binmax to binmax. The "
    "two-dimensional y axis takes one more edge than this."
)

_BINMAX_DESCRIPTION = (
    "Maximum absolute neighbor offset spanned by a bin edge, in position units."
)

_MAX_FOR_AVG_DESCRIPTION = (
    "Maximum neighbor offset, in position units, used to select rows for "
    "the turn response, keeping neighbor_x between 0 and max_for_avg. The "
    "speed response uses half this value, keeping neighbor_y within plus "
    "or minus max_for_avg / 2."
)

_ANTISYMM_DESCRIPTION = (
    "Duplicate each row of the turn (dangle) response with its y offset "
    "and its dangle negated, which folds that response left-right. The "
    "speed (dspeed) response never reads this flag. Its one-dimensional "
    "bins select a symmetric band of y offsets, and its two-dimensional "
    "bins mirror-duplicate every row with the dspeed value unchanged."
)

_FOCAL_CATEGORY_COL_DESCRIPTION = (
    "The column recording the focal animal's category flag. Unset, rows "
    "are not split by the focal's category: every row is binned together, "
    "with center_category null, and no category column is required."
)

_NEIGHBOR_CATEGORY_COL_DESCRIPTION = (
    "The column recording the neighbor's category flag."
)

_GROUP_SIZE_COL_DESCRIPTION = "The column recording the group size."

_EXP_COL_DESCRIPTION = "The column recording the experimental condition identifier."

_TRIAL_COL_DESCRIPTION = "The column recording the trial identifier."

_CATEGORY_SPECS_DESCRIPTION = (
    "Specs for derived category columns, each a dict with source_col, "
    "new_col, quantile (default 0.75) and op, adding a boolean column "
    "comparing source_col against its quantile. Any op value other than "
    "<= is treated as >, without raising. The specs run in list order "
    "before the category columns are read, and a spec may write "
    "focal_category_col or neighbor_category_col. A run refuses an entry "
    "whose table lacks the source_col of a spec, unless an earlier spec "
    "writes it."
)

_EXCLUDE_COLS_DESCRIPTION = (
    "Column names whose truthy rows are dropped before computation. A "
    "name absent from the table is skipped rather than raising."
)

_START_TIME_DESCRIPTION = (
    "Bin only rows whose time is at or after this, a window such as the "
    "dark half of a light-dark recording. Read from the time column, which "
    "the input must then carry. Unset, from the start."
)

_END_TIME_DESCRIPTION = (
    "Bin only rows whose time is before this. Read from the time column, "
    "which the input must then carry. Unset, to the end."
)

_NONFOCAL_FLAG_COL_DESCRIPTION = (
    "Name of the column flagging nonfocal animals, read only when "
    "focal_category_col is unset or absent from the table."
)

_NONFOCAL_FLAG_VALUE_DESCRIPTION = (
    "The value in nonfocal_flag_col marking an animal as nonfocal, read "
    "under the same condition as nonfocal_flag_col."
)


_UNSPLIT_CENTER = "__center_unsplit__"
"""The stand-in center category column while ``focal_category_col`` is unset."""

_RESPONSE_COLUMNS: tuple[str, ...] = ("neighbor_x", "neighbor_y", "dangle", "dspeed")
"""The nn-delta-response columns that every bin is computed from."""


def _binned_mean_fast(
    xvals: np.ndarray, values: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    if len(xvals) == 0:
        return np.full(len(edges) - 1, np.nan)
    bins = np.digitize(xvals, edges) - 1
    mask = (bins >= 0) & (bins < len(edges) - 1) & np.isfinite(values)
    if not mask.any():
        return np.full(len(edges) - 1, np.nan)
    bins = bins[mask]
    values = values[mask]
    counts = np.bincount(bins, minlength=len(edges) - 1)
    sums = np.bincount(bins, weights=values, minlength=len(edges) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / counts
    means[counts == 0] = np.nan
    return means


def _mean_binned_force(
    dfsel: pd.DataFrame, edges: np.ndarray, max_for_avg: float, antisymm: bool
):
    """
    Compute 1D binned means for turn (dangle) and speed (dspeed) responses.
    Mirrors the original get1Dhists behavior with symmetry handling.
    """
    if dfsel.empty:
        n_bins = len(edges) - 1
        return (np.full(n_bins, np.nan), np.full(n_bins, np.nan))

    # Turn (front/back symmetry)
    dfturn = dfsel[(dfsel["neighbor_x"] >= 0) & (dfsel["neighbor_x"] <= max_for_avg)]
    if antisymm:
        y_data_turn = np.concatenate(
            [dfturn["neighbor_y"].to_numpy(), -dfturn["neighbor_y"].to_numpy()]
        )
        dangle_values_turn = np.concatenate(
            [dfturn["dangle"].to_numpy(), -dfturn["dangle"].to_numpy()]
        )
    else:
        y_data_turn = dfturn["neighbor_y"].to_numpy()
        dangle_values_turn = dfturn["dangle"].to_numpy()

    # Speed (left/right symmetry already captured)
    dfspeed = dfsel[np.abs(dfsel["neighbor_y"]) <= max_for_avg / 2]
    x_data_speed = dfspeed["neighbor_x"].to_numpy()
    dspeed_values_speed = dfspeed["dspeed"].to_numpy()

    turnforces = _binned_mean_fast(y_data_turn, dangle_values_turn, edges)
    speedforces = _binned_mean_fast(x_data_speed, dspeed_values_speed, edges)
    return turnforces, speedforces


def _maybe_make_category(df: pd.DataFrame, spec: dict) -> pd.Series:
    """
    Optional helper to derive a category column from a source column and a quantile threshold.
    spec:
      - source_col: column name in df
      - new_col: name to create
      - quantile: float in (0,1)
      - op: '>' or '<=' (default '>')
    Returns the created series (or an empty Series if skipped).
    """
    source_col = spec.get("source_col")
    new_col = spec.get("new_col")
    if not source_col or not new_col or source_col not in df.columns:
        return pd.Series(dtype=float)
    q = float(spec.get("quantile", 0.75))
    op = str(spec.get("op", ">")).strip()
    thresh = df[source_col].quantile(q)
    if op == "<=":
        series = df[source_col] <= thresh
    else:
        series = df[source_col] > thresh
    return series.rename(new_col)


@final
@register_feature
class NearestNeighborDeltaBins:
    """
    Bin nearest-neighbor response fields (dangle, dspeed) over neighbor position.

    Inputs: expect outputs from nn-delta-response or neighbor-delta-response
    (neighbor_x/neighbor_y in ego frame, dangle, dspeed, group_size, and
    focal/neighbor category columns).

    Outputs: tidy DataFrame with mean turn/speed per bin for focal role and neighbor role:
      columns: [group, sequence, exp, trial, role, category, group_size, metric, bin_idx, value]

    The two-dimensional rows carry three metrics. ``turn`` and ``speed`` hold
    the sum and count of the response in each bin, mirrored as ``antisymm``
    says. ``occupancy`` counts the neighbor positions in each bin, unmirrored,
    with ``value`` the fraction of the binned rows that fell in it: the map of
    where neighbors sit.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.nn_delta_bins.NearestNeighborDeltaBins.Params`.
    """

    category = "summary"
    keywords: ClassVar[tuple[str, ...]] = ("social force", "force map")
    name = "nn-delta-bins"
    # 0.2: the two-dimensional output gained the occupancy metric, so a
    # default-params run writes rows a 0.1 run did not.
    version = "0.2"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-blind"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"
    follows_ids: bool = False
    # In the order apply reads them. The response columns come first. The
    # category specs then derive their columns, which may be the category
    # columns. Rows are written per focal category, or else per neighbor
    # category, and a frame with neither column bins nothing.
    requires: ClassVar[tuple[Requirement, ...]] = (
        *(Column(name) for name in _RESPONSE_COLUMNS),
        Derived("category_specs", name_key="new_col", source_key="source_col"),
        When(
            AnyOf(
                (
                    ParamColumn("focal_category_col"),
                    ParamColumn("neighbor_category_col"),
                )
            ),
            (ParamIs("focal_category_col"),),
        ),
        When(Column(C.time_col), (ParamIs("start_time"),)),
        When(Column(C.time_col), (ParamIs("end_time"),)),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column("dim"),
            ParamColumn("exp_col"),
            ParamColumn("trial_col"),
            Column("center_category"),
            Column("neighbor_category"),
            ParamColumn("group_size_col", fallback="group_size"),
            Column("metric"),
            Column("bin_idx"),
            Column("value"),
            Column("bin_x"),
            Column("bin_y"),
            Column("sum_value"),
            Column("count"),
        ),
        conditional=kept(C.group_col, C.seq_col),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        nbins: Annotated[
            int, Declared(_NBINS_DESCRIPTION, descriptive_name="Number of bin edges")
        ] = Field(default=45, gt=0)
        binmax: Annotated[
            float,
            Declared(_BINMAX_DESCRIPTION, descriptive_name="Maximum offset for bins"),
        ] = Field(default=14.0, gt=0)
        max_for_avg: Annotated[
            float,
            Declared(
                _MAX_FOR_AVG_DESCRIPTION, descriptive_name="Maximum offset for averages"
            ),
        ] = Field(default=5.0, gt=0)
        antisymm: Annotated[
            bool,
            Declared(
                _ANTISYMM_DESCRIPTION, descriptive_name="Mirror the turn response"
            ),
        ] = True
        focal_category_col: Annotated[
            str | None,
            Declared(
                _FOCAL_CATEGORY_COL_DESCRIPTION,
                descriptive_name="Focal category column",
            ),
        ] = "Focal_fish"
        neighbor_category_col: Annotated[
            str,
            Declared(
                _NEIGHBOR_CATEGORY_COL_DESCRIPTION,
                descriptive_name="Neighbor category column",
            ),
        ] = "neighbor_focal"
        group_size_col: Annotated[
            str,
            Declared(_GROUP_SIZE_COL_DESCRIPTION, descriptive_name="Group size column"),
        ] = "group_size"
        exp_col: Annotated[
            str,
            Declared(
                _EXP_COL_DESCRIPTION, descriptive_name="Experimental condition column"
            ),
        ] = "Exp"
        trial_col: Annotated[
            str, Declared(_TRIAL_COL_DESCRIPTION, descriptive_name="Trial column")
        ] = "Trial"
        category_specs: Annotated[
            list,
            Declared(
                _CATEGORY_SPECS_DESCRIPTION, descriptive_name="Derived category columns"
            ),
        ] = Field(default_factory=list)
        exclude_cols: Annotated[
            list[str],
            Declared(
                _EXCLUDE_COLS_DESCRIPTION,
                descriptive_name="Columns flagging excluded rows",
            ),
        ] = Field(default_factory=list)
        start_time: Annotated[
            float | None,
            Declared(_START_TIME_DESCRIPTION, unit="s", descriptive_name="Start time"),
        ] = None
        end_time: Annotated[
            float | None,
            Declared(_END_TIME_DESCRIPTION, unit="s", descriptive_name="End time"),
        ] = None
        nonfocal_flag_col: Annotated[
            str,
            Declared(
                _NONFOCAL_FLAG_COL_DESCRIPTION, descriptive_name="Nonfocal flag column"
            ),
        ] = "Focal_fish"
        nonfocal_flag_value: Annotated[
            bool,
            Declared(
                _NONFOCAL_FLAG_VALUE_DESCRIPTION, descriptive_name="Nonfocal flag value"
            ),
        ] = False

    def __init__(
        self,
        inputs: NearestNeighborDeltaBins.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # ----------------------- State protocol -----------------------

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

    # ----------------------- Core logic --------------------------

    def _in_time_window(self, df: pd.DataFrame) -> pd.DataFrame:
        """The rows inside ``[start_time, end_time)``, or every row when neither is set."""
        p = self.params
        if p.start_time is None and p.end_time is None:
            return df
        if C.time_col not in df.columns:
            raise ValueError(
                f"{self.name}: start_time/end_time select rows by "
                f"{C.time_col!r}, and this table does not carry it."
            )
        time = pd.to_numeric(df[C.time_col], errors="coerce")
        keep = time.notna()
        if p.start_time is not None:
            keep &= time >= p.start_time
        if p.end_time is not None:
            keep &= time < p.end_time
        return df.loc[keep]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        p = self.params

        # Drop rows where any exclude column is truthy (e.g., bad_frame)
        df = apply_exclude_cols(df, p.exclude_cols)
        df = self._in_time_window(df)
        if df.empty:
            return pd.DataFrame()

        required = list(_RESPONSE_COLUMNS)

        # helper to coalesce suffix-split columns (e.g., focal_fish_x, focal_fish_y)
        def _coalesce_column(base: str):
            if base in df.columns:
                return
            cand = [c for c in df.columns if c.startswith(base + "_")]
            if not cand:
                return
            series = None
            for c in cand:
                if series is None:
                    series = df[c]
                else:
                    series = series.combine_first(df[c])
            if series is not None:
                df[base] = series

        # Coalesce focal/neighbor/group_size if needed before checks
        focal_col = p.focal_category_col
        if focal_col is None:
            # One center category for every row. The column is a stand-in the
            # grouping below reads and the output never carries.
            focal_col = _UNSPLIT_CENTER
            df = df.assign(**{_UNSPLIT_CENTER: pd.NA})
        neighbor_col = p.neighbor_category_col
        group_size_col = p.group_size_col
        if focal_col:
            _coalesce_column(focal_col)
        if neighbor_col:
            _coalesce_column(neighbor_col)
        if group_size_col:
            _coalesce_column(group_size_col)

        # Drop rows missing required numeric inputs
        df = df.dropna(subset=required)
        if df.empty:
            return pd.DataFrame()

        # Optionally derive category columns from specs
        category_specs: Sequence[dict] = p.category_specs or []
        for spec in category_specs:
            series = _maybe_make_category(df, spec)
            if not series.empty:
                df[series.name] = series

        nbins = p.nbins
        binmax = p.binmax
        max_for_avg = p.max_for_avg
        antisymm = p.antisymm
        edges = np.linspace(-binmax, binmax, nbins)

        exp_col = p.exp_col
        trial_col = p.trial_col

        # Build identifiers
        exp_val = df[exp_col] if exp_col in df.columns else ""
        trial_val = df[trial_col] if trial_col in df.columns else ""

        # Ensure group_size exists
        if group_size_col not in df.columns:
            group_sizes = ["all"]
        else:
            group_sizes = sorted(
                [g for g in df[group_size_col].dropna().unique().tolist() if g != ""]
            )
            group_sizes = ["all"] + group_sizes

        results = []

        def _clean_cat(val):
            if pd.isna(val):
                return None
            if isinstance(val, (bool, np.bool_)):
                return int(val)
            if isinstance(val, (int, np.integer)):
                return int(val)
            if isinstance(val, (float, np.floating)) and val in (0.0, 1.0):
                return int(val)
            return val

        def _clean_neighbor(val):
            if val == "all":
                return "all"
            if pd.isna(val):
                return "all"
            if isinstance(val, (bool, np.bool_)):
                return int(val)
            if isinstance(val, (int, np.integer)):
                return int(val)
            if isinstance(val, (float, np.floating)) and val in (0.0, 1.0):
                return int(val)
            return val

        def _clean_group_size(val):
            if pd.isna(val):
                return "all"
            if isinstance(val, (float, np.floating)) and val.is_integer():
                return int(val)
            return val

        def _hist2d_sum_count(
            xvals, yvals, weights, x_edges: np.ndarray, y_edges: np.ndarray
        ):
            xvals = np.asarray(xvals, dtype=float)
            yvals = np.asarray(yvals, dtype=float)
            weights = np.asarray(weights, dtype=float)
            w_sum, _, _ = np.histogram2d(
                xvals, yvals, bins=[x_edges, y_edges], weights=weights
            )
            count, _, _ = np.histogram2d(xvals, yvals, bins=[x_edges, y_edges])
            return w_sum, count

        def _append_rows(subdf: pd.DataFrame, role: str, center_cat, neighbor_cat):
            turnforces, speedforces = _mean_binned_force(
                subdf, edges, max_for_avg, antisymm
            )
            cat_center = _clean_cat(center_cat)
            cat_neighbor = _clean_neighbor(neighbor_cat)
            for metric, forces in (("turn", turnforces), ("speed", speedforces)):
                for bin_idx, val in enumerate(forces):
                    results.append(
                        {
                            "dim": "1d",
                            exp_col: exp_val.iloc[0]
                            if isinstance(exp_val, pd.Series) and not exp_val.empty
                            else "",
                            trial_col: trial_val.iloc[0]
                            if isinstance(trial_val, pd.Series) and not trial_val.empty
                            else "",
                            "center_category": cat_center,
                            "neighbor_category": cat_neighbor,
                            group_size_col
                            if group_size_col
                            else "group_size": _clean_group_size(current_group_size),
                            "metric": metric,
                            "bin_idx": bin_idx,
                            "value": val,
                            "bin_x": np.nan,
                            "bin_y": np.nan,
                            "sum_value": np.nan,
                            "count": np.nan,
                        }
                    )
            # 2D bins (sum and count, no normalization)
            x_edges = np.linspace(-binmax, binmax, nbins)
            y_edges = np.linspace(-binmax, binmax, nbins + 1)
            x_base = np.asarray(subdf["neighbor_x"], dtype=float)
            y_base = np.asarray(subdf["neighbor_y"], dtype=float)
            dangle = np.asarray(subdf["dangle"], dtype=float)
            dspeed = np.asarray(subdf["dspeed"], dtype=float)
            base_mask = np.isfinite(x_base) & np.isfinite(y_base)
            x_base = x_base[base_mask]
            y_base = y_base[base_mask]
            dangle = dangle[base_mask]
            dspeed = dspeed[base_mask]

            # turn (antisymmetric option)
            if antisymm:
                x_turn = np.concatenate([x_base, x_base])
                y_turn = np.concatenate([y_base, -y_base])
                w_turn = np.concatenate([dangle, -dangle])
            else:
                x_turn, y_turn, w_turn = x_base, y_base, dangle
            turn_sum, turn_count = _hist2d_sum_count(
                x_turn, y_turn, w_turn, x_edges, y_edges
            )

            # speed (symmetric duplication)
            x_speed = np.concatenate([x_base, x_base])
            y_speed = np.concatenate([y_base, -y_base])
            w_speed = np.concatenate([dspeed, dspeed])
            speed_sum, speed_count = _hist2d_sum_count(
                x_speed, y_speed, w_speed, x_edges, y_edges
            )

            # occupancy: where the neighbors are, counted once each, unmirrored
            occupancy, _ = _hist2d_sum_count(
                x_base, y_base, np.ones_like(x_base), x_edges, y_edges
            )
            n_binned = occupancy.sum()

            for metric, sum_arr, cnt_arr in (
                ("turn", turn_sum, turn_count),
                ("speed", speed_sum, speed_count),
                ("occupancy", occupancy, occupancy),
            ):
                for ix in range(sum_arr.shape[0]):
                    for iy in range(sum_arr.shape[1]):
                        results.append(
                            {
                                "dim": "2d",
                                exp_col: exp_val.iloc[0]
                                if isinstance(exp_val, pd.Series) and not exp_val.empty
                                else "",
                                trial_col: trial_val.iloc[0]
                                if isinstance(trial_val, pd.Series)
                                and not trial_val.empty
                                else "",
                                "center_category": cat_center,
                                "neighbor_category": cat_neighbor,
                                group_size_col
                                if group_size_col
                                else "group_size": _clean_group_size(
                                    current_group_size
                                ),
                                "metric": metric,
                                "bin_idx": np.nan,
                                "value": (
                                    sum_arr[ix, iy] / n_binned
                                    if metric == "occupancy" and n_binned > 0
                                    else np.nan
                                ),
                                "bin_x": ix,
                                "bin_y": iy,
                                "sum_value": sum_arr[ix, iy],
                                "count": cnt_arr[ix, iy],
                            }
                        )

        # Focal role
        if focal_col and focal_col in df.columns:
            grouped_center = (
                df.groupby([focal_col, group_size_col], dropna=False)
                if group_size_col in df.columns
                else df.groupby(focal_col, dropna=False)
            )
            for keys, df_group in grouped_center:
                if group_size_col in df.columns:
                    center_cat, current_group_size = keys
                else:
                    center_cat, current_group_size = keys, "all"
                if (
                    current_group_size != "all"
                    and current_group_size not in group_sizes
                ):
                    continue
                # all neighbors (None to keep dtype numeric/nullable)
                _append_rows(df_group, "focal", center_cat, None)
                # per-neighbor category
                if neighbor_col in df_group.columns:
                    for neighbor_cat, df_neigh in df_group.groupby(
                        neighbor_col, dropna=False
                    ):
                        _append_rows(df_neigh, "focal", center_cat, neighbor_cat)

        # Neighbor-role binning was originally used to represent "nonfocal response" separately.
        # With unified center/neighbor categories (no explicit role column), this is redundant
        # when focal_col is present (it duplicates the center=0 rows). Only run it if we lack
        # a focal_col; otherwise skip to avoid duplicate entries.
        if not (focal_col and focal_col in df.columns):
            nf_flag_col = p.nonfocal_flag_col
            nf_flag_val = p.nonfocal_flag_value
            neighbor_df = df
            if nf_flag_col in df.columns:
                neighbor_df = df[df[nf_flag_col] == nf_flag_val]

            if neighbor_col in neighbor_df.columns:
                if focal_col and focal_col in neighbor_df.columns:
                    grouped_n = (
                        neighbor_df.groupby(
                            [focal_col, neighbor_col, group_size_col], dropna=False
                        )
                        if group_size_col in neighbor_df.columns
                        else neighbor_df.groupby(
                            [focal_col, neighbor_col], dropna=False
                        )
                    )
                    for keys, df_group in grouped_n:
                        if group_size_col in neighbor_df.columns:
                            center_cat, neighbor_cat, current_group_size = keys
                        else:
                            center_cat, neighbor_cat = keys
                            current_group_size = "all"
                        if (
                            current_group_size != "all"
                            and current_group_size not in group_sizes
                        ):
                            continue
                        _append_rows(df_group, "neighbor", center_cat, neighbor_cat)
                else:
                    grouped_n = (
                        neighbor_df.groupby(
                            [neighbor_col, group_size_col], dropna=False
                        )
                        if group_size_col in neighbor_df.columns
                        else neighbor_df.groupby(neighbor_col, dropna=False)
                    )
                    for keys, df_group in grouped_n:
                        if group_size_col in neighbor_df.columns:
                            neighbor_cat, current_group_size = keys
                        else:
                            neighbor_cat, current_group_size = keys, "all"
                        if (
                            current_group_size != "all"
                            and current_group_size not in group_sizes
                        ):
                            continue
                        _append_rows(df_group, "neighbor", None, neighbor_cat)

        if not results:
            return pd.DataFrame()

        out_df = pd.DataFrame(results)
        if "neighbor_category" in out_df.columns:
            out_df["neighbor_category"] = (
                out_df["neighbor_category"]
                .fillna("all")
                .astype(
                    "string"
                )  # keep homogeneous type for parquet (mix of ints/strings otherwise fails)
            )
        # Normalize category dtypes to nullable ints where possible
        if "center_category" in out_df.columns:
            out_df["center_category"] = pd.to_numeric(
                out_df["center_category"], errors="coerce"
            ).astype("Int64")
        for meta_col in (C.group_col, C.seq_col):
            if meta_col in df.columns and meta_col not in out_df.columns:
                out_df[meta_col] = (
                    df[meta_col].iloc[0] if not df[meta_col].empty else ""
                )
        return out_df
