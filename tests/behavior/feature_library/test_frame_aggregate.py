"""Tests for the generic FrameAggregate feature."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.column_contract import Column
from mosaic.core.pipeline.run_matrix import load_run_matrix
from tests.helpers import (
    MIXED,
    STEADY,
    add_track_sequences,
    make_dataset,
    run_over_labeled_tracks,
)


def _make_df(
    values_per_frame: dict[int, list[float]],
    extra_cols: dict[str, list] | None = None,
    seq: str = "S1",
    group: str = "G",
) -> pd.DataFrame:
    """Build a tracks-shaped DataFrame.

    values_per_frame[frame] is the list of per-id values that frame.
    """
    rows = []
    for frame, vals in values_per_frame.items():
        for i, v in enumerate(vals):
            rows.append(
                {
                    "frame": int(frame),
                    "time": float(frame) * 0.02,
                    "id": i,
                    "value": v,
                    "sequence": seq,
                    "group": group,
                }
            )
    df = pd.DataFrame(rows)
    if extra_cols:
        for k, vs in extra_cols.items():
            assert len(vs) == len(df)
            df[k] = vs
    return df


def _apply(params: dict, df: pd.DataFrame) -> pd.DataFrame:
    feat = FrameAggregate(params=params)
    return feat.apply(df)


# ---------------------------------------------------------------------------
# Aggregation modes
# ---------------------------------------------------------------------------


def test_mean():
    df = _make_df({0: [1.0, 2.0, 3.0], 1: [4.0, 5.0, 6.0], 2: [10.0, 20.0, 30.0]})
    out = _apply({"columns": ["value"], "aggs": ["mean"]}, df)
    assert list(out["frame"]) == [0, 1, 2]
    np.testing.assert_allclose(out["value_mean"], [2.0, 5.0, 20.0])
    assert {name: str(dtype) for name, dtype in out.dtypes.items()} == {
        "frame": "int64",
        "time": "float64",
        "value_mean": "float64",
        "sequence": "str",
        "group": "str",
    }
    assert list(out.columns) == ["frame", "time", "value_mean", "sequence", "group"]


def test_median():
    df = _make_df({0: [1.0, 2.0, 100.0], 1: [4.0, 5.0, 6.0]})
    out = _apply({"columns": ["value"], "aggs": ["median"]}, df)
    np.testing.assert_allclose(out["value_median"], [2.0, 5.0])


@pytest.mark.parametrize(
    "agg,expected",
    [
        ("min", [1.0, 4.0]),
        ("max", [3.0, 6.0]),
        ("sum", [6.0, 15.0]),
        ("count", [3, 3]),
    ],
)
def test_min_max_sum_count(agg, expected):
    df = _make_df({0: [1.0, 2.0, 3.0], 1: [4.0, 5.0, 6.0]})
    out = _apply({"columns": ["value"], "aggs": [agg]}, df)
    np.testing.assert_allclose(out[f"value_{agg}"], expected)


def test_std():
    df = _make_df({0: [1.0, 2.0, 3.0]})
    out = _apply({"columns": ["value"], "aggs": ["std"]}, df)
    np.testing.assert_allclose(out["value_std"], [np.std([1.0, 2.0, 3.0], ddof=1)])


# ---------------------------------------------------------------------------
# Transforms / threshold
# ---------------------------------------------------------------------------


def test_transform_abs():
    df = _make_df({0: [-1.0, -2.0, 3.0], 1: [-4.0, 5.0, -6.0]})
    out = _apply({"columns": ["value"], "aggs": ["mean"], "transform": "abs"}, df)
    np.testing.assert_allclose(out["value_mean"], [2.0, 5.0])


def test_threshold_mean():
    # Boolean fraction-of-ids-exceeding-threshold
    df = _make_df({0: [1.0, 1.5, 2.0, 3.0], 1: [0.5, 0.7, 0.9, 1.1]})
    out = _apply({"columns": ["value"], "aggs": ["mean"], "threshold": 1.0}, df)
    # frame 0: 3 of 4 > 1.0 = 0.75 ; frame 1: 1 of 4 > 1.0 = 0.25
    np.testing.assert_allclose(out["value_mean"], [0.75, 0.25])


@pytest.mark.parametrize(
    ("op", "share"),
    [(">", 1 / 3), (">=", 2 / 3), ("<", 1 / 3), ("<=", 2 / 3)],
)
def test_threshold_op_picks_the_comparison(op: str, share: float):
    df = _make_df({0: [1.0, 2.0, 3.0]})
    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["mean"],
            "threshold": 2.0,
            "threshold_op": op,
        },
        df,
    )
    np.testing.assert_allclose(out["value_mean"], [share])


def test_threshold_op_defaults_to_greater_than():
    df = _make_df({0: [1.0, 2.0, 3.0]})
    out = _apply({"columns": ["value"], "aggs": ["mean"], "threshold": 2.0}, df)
    np.testing.assert_allclose(out["value_mean"], [1 / 3])


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
def test_a_missing_float_stays_missing_under_a_threshold(op: str):
    df = _make_df({0: [1.0, np.nan, 3.0]})
    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["mean", "count"],
            "threshold": 2.0,
            "threshold_op": op,
        },
        df,
    )
    # The NaN is neither above nor below: the mean is over the two values.
    assert out["value_mean"].tolist() == [0.5]
    assert out["value_count"].tolist() == [2]


def test_a_missing_int64_stays_missing_under_a_threshold():
    df = _make_df({0: [1.0, np.nan, 3.0]})
    df["value"] = df["value"].astype("Int64")
    out = _apply(
        {"columns": ["value"], "aggs": ["mean", "count"], "threshold": 2.0}, df
    )
    assert out["value_mean"].tolist() == [0.5]
    assert out["value_count"].tolist() == [2]


# ---------------------------------------------------------------------------
# filter_expr
# ---------------------------------------------------------------------------


def test_filter_expr_perspective_dedup_gives_the_same_sum_as_once():
    """``once`` keeps perspective 0, so the explicit filter is the same sum and is
    not applied twice."""
    # 2 pairs (a,b) and (a,c) with mirrored perspectives, frame 0 only.
    df = pd.DataFrame(
        {
            "frame": [0, 0, 0, 0],
            "time": [0.0, 0.0, 0.0, 0.0],
            "perspective": [0, 1, 0, 1],
            "AB_dist": [3.0, 3.0, 5.0, 5.0],  # mirror values
            "sequence": "S1",
            "group": "G",
        }
    )
    out_once = _apply({"columns": ["AB_dist"], "aggs": ["sum"], "pairs": "once"}, df)
    out_filtered = _apply(
        {
            "columns": ["AB_dist"],
            "aggs": ["sum"],
            "pairs": "once",
            "filter_expr": "perspective == 0",
        },
        df,
    )
    assert float(out_once["AB_dist_sum"].iloc[0]) == pytest.approx(8.0)
    assert float(out_filtered["AB_dist_sum"].iloc[0]) == pytest.approx(8.0)


def _pair_table() -> pd.DataFrame:
    """Two pairs over two frames, each pair emitted once per perspective."""
    rows: list[dict[str, float | int | str]] = []
    for frame in (0, 1):
        for perspective in (0, 1):
            for base in (3.0, 5.0):
                rows.append(
                    {
                        "frame": frame,
                        "time": frame * 0.02,
                        "perspective": perspective,
                        "AB_dist": base + frame,
                        "sequence": "S1",
                        "group": "G",
                    }
                )
    return pd.DataFrame(rows)


def test_sum_over_pair_input_counts_each_pair_once():
    out = _apply(
        {"columns": ["AB_dist"], "aggs": ["sum"], "pairs": "once"}, _pair_table()
    )
    assert list(out["frame"]) == [0, 1]
    # Each pair counts once: (3 + 5) at frame 0 and (4 + 6) at frame 1.
    np.testing.assert_allclose(out["AB_dist_sum"], [8.0, 10.0])


def test_count_over_pair_input_counts_each_pair_once():
    out = _apply(
        {"columns": ["AB_dist"], "aggs": ["count"], "pairs": "once"}, _pair_table()
    )
    np.testing.assert_allclose(out["AB_dist_count"], [2, 2])


def test_auto_over_pair_input_reads_every_row():
    """Outside a plan nothing resolves ``auto``, and it reads both perspectives."""
    total = _apply({"columns": ["AB_dist"], "aggs": ["sum"]}, _pair_table())
    count = _apply({"columns": ["AB_dist"], "aggs": ["count"]}, _pair_table())
    np.testing.assert_allclose(total["AB_dist_sum"], [16.0, 20.0])
    np.testing.assert_allclose(count["AB_dist_count"], [4, 4])


def test_each_perspective_reads_every_row():
    out = _apply(
        {"columns": ["AB_dist"], "aggs": ["sum"], "pairs": "each_perspective"},
        _pair_table(),
    )
    np.testing.assert_allclose(out["AB_dist_sum"], [16.0, 20.0])


def test_mean_over_pair_input_is_unchanged():
    out = _apply({"columns": ["AB_dist"], "aggs": ["mean"]}, _pair_table())
    np.testing.assert_allclose(out["AB_dist_mean"], [4.0, 5.0])


@pytest.mark.parametrize(
    "agg,expected",
    [
        ("median", [4.0, 5.0]),
        ("min", [3.0, 4.0]),
        ("max", [5.0, 6.0]),
        ("std", [float(np.std([3.0, 3.0, 5.0, 5.0], ddof=1))] * 2),
    ],
)
def test_the_other_aggregations_over_pair_input_read_every_row(
    agg: str, expected: list[float]
):
    out = _apply({"columns": ["AB_dist"], "aggs": [agg]}, _pair_table())
    np.testing.assert_allclose(out[f"AB_dist_{agg}"], expected)


def test_input_without_perspective_is_unchanged():
    df = _make_df({0: [1.0, 2.0, 3.0], 1: [4.0, 5.0, 6.0]})
    out_sum = _apply({"columns": ["value"], "aggs": ["sum"]}, df)
    out_count = _apply({"columns": ["value"], "aggs": ["count"]}, df)
    np.testing.assert_allclose(out_sum["value_sum"], [6.0, 15.0])
    np.testing.assert_allclose(out_count["value_count"], [3, 3])


def test_a_pair_input_filtered_to_one_perspective_is_not_filtered_twice():
    out = _apply(
        {"columns": ["AB_dist"], "aggs": ["sum"], "filter_expr": "perspective == 0"},
        _pair_table(),
    )
    np.testing.assert_allclose(out["AB_dist_sum"], [8.0, 10.0])


def test_filter_expr_drops_rows():
    df = _make_df({0: [1.0, 2.0, 3.0, 4.0], 1: [10.0, 20.0, 30.0, 40.0]})
    out = _apply({"columns": ["value"], "aggs": ["mean"], "filter_expr": "id < 2"}, df)
    # Only ids 0,1 keep -> mean is [(1+2)/2, (10+20)/2]
    np.testing.assert_allclose(out["value_mean"], [1.5, 15.0])


# ---------------------------------------------------------------------------
# Metadata / output_column / empty
# ---------------------------------------------------------------------------


def test_metadata_attached():
    df = _make_df({0: [1.0, 2.0]}, seq="OCI_1", group="OCI")
    out = _apply({"columns": ["value"], "aggs": ["mean"]}, df)
    assert (out["sequence"] == "OCI_1").all()
    assert (out["group"] == "OCI").all()
    assert "time" in out.columns
    np.testing.assert_allclose(out["time"], [0.0])


def test_a_table_without_frames_is_aggregated_by_its_time():
    """The time orders the rows and keys the result, and is not aggregated twice."""
    df = _make_df({0: [1.0, 3.0], 1: [4.0, 6.0]}).drop(columns="frame")
    out = _apply({"columns": ["value"], "aggs": ["mean"]}, df)
    assert list(out.columns) == ["time", "value_mean", "sequence", "group"]
    np.testing.assert_allclose(out["time"], [0.0, 0.02])
    np.testing.assert_allclose(out["value_mean"], [2.0, 5.0])


def test_an_arena_column_gives_one_row_per_frame_and_arena():
    df = _make_df(
        {0: [1.0, 3.0, 10.0], 1: [4.0, 6.0, 20.0]},
        extra_cols={"arena": ["a", "a", "b", "a", "a", "b"]},
    )
    out = _apply({"columns": ["value"], "aggs": ["mean", "count"]}, df)
    assert list(out.columns) == [
        "frame",
        "arena",
        "time",
        "value_mean",
        "value_count",
        "sequence",
        "group",
    ]
    assert out["arena"].tolist() == ["a", "b", "a", "b"]
    np.testing.assert_allclose(out["value_mean"], [2.0, 10.0, 5.0, 20.0])
    np.testing.assert_allclose(out["value_count"], [2, 1, 2, 1])


def test_empty_input():
    df = pd.DataFrame()
    out = _apply({"columns": ["value"], "aggs": ["mean"]}, df)
    assert out.empty


def test_a_filter_that_keeps_no_row_writes_a_blank_row_for_each_frame():
    df = _make_df({0: [1.0, 2.0], 1: [3.0, 4.0]})
    params = {"columns": ["value"], "aggs": ["count", "sum", "mean"]}

    kept = _apply(params, df)
    blank = _apply({**params, "filter_expr": "id > 100"}, df)

    assert list(blank.columns) == list(kept.columns)
    assert blank["frame"].tolist() == [0, 1]
    assert blank["time"].tolist() == pytest.approx([0.0, 0.02])
    assert blank["value_count"].tolist() == [0, 0]
    assert blank["value_sum"].tolist() == [0.0, 0.0]
    assert blank["value_mean"].isna().all()
    assert blank["sequence"].tolist() == ["S1", "S1"]
    assert blank["group"].tolist() == ["G", "G"]


def test_a_blank_row_has_the_columns_of_a_kept_row_with_keep_columns_and_subgroups():
    df = _make_df(
        {0: [1.0, 2.0], 1: [3.0, 4.0]},
        extra_cols={
            "strain": ["w"] * 4,
            "tag": ["a", "b", "a", "b"],
        },
    )
    params = {
        "columns": ["value"],
        "aggs": ["count", "max"],
        "keep_columns": ["strain"],
        "subgroup_col": "tag",
    }

    kept = _apply(params, df)
    blank = _apply({**params, "filter_expr": "id > 100"}, df)

    assert list(blank.columns) == list(kept.columns)
    assert blank[["frame", "tag"]].values.tolist() == [
        [0, "a"],
        [0, "b"],
        [1, "a"],
        [1, "b"],
    ]
    assert blank["strain"].tolist() == ["w"] * 4
    assert blank["value_count"].tolist() == [0] * 4
    assert blank["value_max"].isna().all()


def test_a_blank_row_has_the_columns_of_a_kept_row_with_subsets_and_value_bins():
    df = _make_df({0: [1.0, 2.0], 1: [3.0, 4.0]})
    params = {
        "columns": ["value"],
        "aggs": ["count"],
        "subsets": {"all": "value > 0"},
        "value_bins": [{"column": "value", "edges": [0, 2.5, 5]}],
    }

    kept = _apply(params, df)
    blank = _apply({**params, "filter_expr": "id > 100"}, df)

    assert list(blank.columns) == list(kept.columns)
    assert blank["frame"].tolist() == [0, 1]
    assert blank["time"].tolist() == pytest.approx([0.0, 0.02])


def test_the_blank_rows_follow_the_frames_before_the_filter():
    df = _make_df({0: [1.0, 2.0], 5: [3.0, 4.0]})

    out = _apply(
        {"columns": ["value"], "aggs": ["count"], "filter_expr": "frame > 100"}, df
    )

    assert out["frame"].tolist() == [0, 5]


# ---------------------------------------------------------------------------
# keep_columns
# ---------------------------------------------------------------------------


def _kept(**overrides: object) -> dict[str, object]:
    return {
        "columns": ["value"],
        "aggs": ["mean"],
        "keep_columns": ["strain"],
    } | overrides


def test_a_kept_label_is_written_after_time_with_its_value() -> None:
    df = _make_df({0: [1.0, 2.0], 1: [3.0, 4.0]}, {"strain": ["wild"] * 4})

    out = _apply(_kept(), df)

    assert list(out.columns) == [
        "frame",
        "time",
        "strain",
        "value_mean",
        "sequence",
        "group",
    ]
    assert out["strain"].tolist() == ["wild", "wild"]


def test_a_kept_label_may_differ_between_frames() -> None:
    df = _make_df({0: [1.0, 2.0], 1: [3.0, 4.0]}, {"strain": ["a", "a", "b", "b"]})

    out = _apply(_kept(), df)

    assert out["strain"].tolist() == ["a", "b"]


@pytest.mark.parametrize(
    ("strain", "values"),
    [
        (["a", "b", "a", "a"], "'a', 'b'"),
        (["a", None, "a", "a"], "'a', null"),
    ],
    ids=["two values", "a value and a null"],
)
def test_a_kept_label_that_varies_within_a_frame_is_refused(
    strain: list[str | None], values: str
) -> None:
    df = _make_df({0: [1.0, 2.0], 1: [3.0, 4.0]}, {"strain": strain})

    with pytest.raises(ValueError) as refused:
        _ = _apply(_kept(), df)

    message = str(refused.value)
    assert "'strain'" in message
    assert "frame=0" in message
    assert values in message


def test_a_kept_label_the_input_lacks_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="'strain'.*not in the input"):
        _ = _apply(_kept(), _make_df({0: [1.0, 2.0]}))


def test_an_entry_whose_label_varies_is_lost_and_the_other_is_written(
    tmp_path: Path,
) -> None:
    run = run_over_labeled_tracks(
        tmp_path, FrameAggregate(params=_kept(columns=["feat_a"]))
    )

    assert run.result.failed_entries == (make_entry_key(*MIXED),)
    assert run.written == [make_entry_key(*STEADY)]
    (error,) = run.errors
    assert error["key"] == make_entry_key(*MIXED)
    assert "'strain'" in error["message"]


# ---------------------------------------------------------------------------
# NaN handling
# ---------------------------------------------------------------------------


def test_nan_skipped_in_mean():
    df = _make_df({0: [1.0, np.nan, 3.0], 1: [np.nan, np.nan, 6.0]})
    out = _apply({"columns": ["value"], "aggs": ["mean"]}, df)
    # mean of [1, NaN, 3] = 2.0 ; mean of [NaN, NaN, 6] = 6.0
    np.testing.assert_allclose(out["value_mean"], [2.0, 6.0])


def test_count_excludes_nan():
    df = _make_df({0: [1.0, np.nan, 3.0]})
    out = _apply({"columns": ["value"], "aggs": ["count"]}, df)
    assert int(out["value_count"].iloc[0]) == 2


def test_duration_is_refused_and_names_the_aggregates_that_read_it() -> None:
    with pytest.raises(ValueError, match="duration") as refused:
        _ = FrameAggregate(params={"columns": ["value"], "aggs": ["mean", "duration"]})

    assert "sequence-aggregate" in str(refused.value)
    assert "individual-aggregate" in str(refused.value)


def test_share_is_refused_and_names_the_aggregates_that_read_it() -> None:
    with pytest.raises(ValueError, match="share") as refused:
        _ = FrameAggregate(params={"columns": ["value"], "aggs": ["share"]})

    assert "sequence-aggregate" in str(refused.value)
    assert "individual-aggregate" in str(refused.value)


def test_a_frame_aggregate_without_duration_still_validates() -> None:
    feature = FrameAggregate(params={"columns": ["value"], "aggs": ["sum", "count"]})

    assert feature.params.aggs == ["sum", "count"]


def test_bin_s_is_refused_because_a_frames_rows_are_one_frame_each():
    with pytest.raises(ValueError, match="frame-aggregate does not take bin_s"):
        _ = FrameAggregate(params={"columns": ["value"], "bin_s": 60})


def test_two_subgroup_columns_give_one_row_per_frame_and_pair_of_values() -> None:
    df = _make_df(
        {0: [1.0, 2.0, 4.0, 8.0], 1: [16.0, 32.0, 64.0, 128.0]},
        extra_cols={
            "tag": ["x", "x", "y", None, "x", "y", "y", "y"],
            "phase": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, np.nan, 1.0],
        },
    )

    out = _apply(
        {"columns": ["value"], "aggs": ["sum"], "subgroup_col": ["tag", "phase"]}, df
    )

    columns = list(out.columns)
    assert columns.index("phase") == columns.index("tag") + 1
    assert out[["frame", "tag", "phase"]].values.tolist() == [
        [0, "x", 1.0],
        [0, "y", 1.0],
        [1, "x", 1.0],
        [1, "y", 1.0],
    ]
    np.testing.assert_array_equal(out["value_sum"], [3.0, 4.0, 16.0, 32.0 + 128.0])


def test_each_subset_is_one_row_per_frame_after_the_subgroup_columns() -> None:
    df = _make_df(
        {0: [1.0, 2.0, 4.0, 8.0], 1: [16.0, 32.0, 64.0, 128.0]},
        extra_cols={"tag": ["x", "x", "y", "y", "x", "x", "y", "y"]},
    )

    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["sum", "count"],
            "subgroup_col": "tag",
            "subsets": {"big": "value >= 4", "all": "value > 0"},
        },
        df,
    )

    assert list(out.columns)[:4] == ["frame", "tag", "subset", "time"]
    assert out[["frame", "tag", "subset"]].values.tolist() == [
        [0, "x", "all"],
        [0, "y", "all"],
        [0, "y", "big"],
        [1, "x", "all"],
        [1, "x", "big"],
        [1, "y", "all"],
        [1, "y", "big"],
    ]
    np.testing.assert_array_equal(
        out["value_sum"], [3.0, 12.0, 12.0, 48.0, 48.0, 192.0, 192.0]
    )
    np.testing.assert_array_equal(out["value_count"], [2, 2, 2, 2, 2, 2, 2])


def test_a_subset_that_keeps_no_row_of_a_frame_has_no_row_for_it() -> None:
    df = _make_df({0: [1.0, 2.0], 1: [10.0, 20.0], 2: [3.0, 4.0]})

    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["sum"],
            "subsets": {"high": "value > 5", "low": "value < 3.5"},
        },
        df,
    )

    assert out[["frame", "subset"]].values.tolist() == [
        [0, "low"],
        [1, "high"],
        [2, "low"],
    ]
    np.testing.assert_array_equal(out["value_sum"], [3.0, 30.0, 3.0])


def test_a_subset_that_keeps_no_row_of_the_entry_has_a_blank_row_for_each_frame() -> (
    None
):
    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["count", "mean"],
            "subsets": {"high": "value > 5", "none": "value > 100"},
        },
        _make_df({0: [1.0, 2.0], 1: [10.0, 20.0]}),
    )

    assert out[["frame", "subset"]].values.tolist() == [
        [0, "none"],
        [1, "high"],
        [1, "none"],
    ]
    assert out["value_count"].tolist() == [0, 2, 0]
    assert out["time"].tolist() == pytest.approx([0.0, 0.02, 0.02])
    assert out["value_mean"].isna().tolist() == [True, False, True]


def test_subsets_that_keep_no_row_at_all_write_blank_rows() -> None:
    out = _apply(
        {"columns": ["value"], "subsets": {"none": "value > 100"}},
        _make_df({0: [1.0, 2.0]}),
    )

    assert out[["frame", "subset"]].values.tolist() == [[0, "none"]]
    assert out["value_mean"].isna().all()


def test_subset_is_refused_as_a_kept_or_split_name_with_subsets() -> None:
    subsets = {"all": "value > 0"}
    with pytest.raises(ValueError, match="subset.*writes itself"):
        _ = FrameAggregate(
            params={
                "columns": ["value"],
                "subsets": subsets,
                "keep_columns": ["subset"],
            }
        )
    with pytest.raises(ValueError, match="subgroup_col.*subset"):
        _ = FrameAggregate(
            params={"columns": ["value"], "subsets": subsets, "subgroup_col": "subset"}
        )


def test_an_input_with_a_subset_column_fails_the_entry_when_subsets_is_set() -> None:
    df = _make_df({0: [1.0, 2.0]}, extra_cols={"subset": ["x", "y"]})

    with pytest.raises(ValueError, match="'subset'"):
        _ = _apply({"columns": ["value"], "subsets": {"all": "value > 0"}}, df)


def test_the_subset_column_is_provided_only_when_subsets_is_set() -> None:
    assert any(
        entry.when_param == "subsets" and entry.column == Column("subset")
        for entry in FrameAggregate.provides.conditional
    )
    plain = FrameAggregate(params={"columns": ["value"]}).params
    split = FrameAggregate(
        params={"columns": ["value"], "subsets": {"all": "value > 0"}}
    ).params
    assert "subsets" not in plain.identity_dump()
    assert split.identity_dump()["subsets"] == {"all": "value > 0"}


def test_dense_value_bins_write_every_bin_for_each_frame() -> None:
    df = _make_df({0: [1.0, 5.0], 1: [1.5, 1.6], 2: [5.0, 5.5]})
    params = {
        "columns": ["value"],
        "aggs": ["count", "mean"],
        "value_bins": [{"column": "value", "edges": [0.0, 3.0, 6.0]}],
    }

    sparse = _apply(params, df)
    dense = _apply({**params, "dense": True}, df)

    assert list(dense.columns)[:3] == ["frame", "value_bin", "time"]
    assert sparse[["frame", "value_bin"]].values.tolist() == [
        [0, 0],
        [0, 1],
        [1, 0],
        [2, 1],
    ]
    assert dense[["frame", "value_bin"]].values.tolist() == [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1],
    ]
    assert dense["value_count"].tolist() == [1, 1, 2, 0, 0, 2]
    assert dense["time"].tolist() == [0.0, 0.0, 0.02, 0.02, 0.04, 0.04]
    assert dense["value_mean"].isna().tolist() == [
        False,
        False,
        False,
        True,
        True,
        False,
    ]


def test_an_entry_the_filter_empties_loads_beside_one_it_keeps(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "filtered")
    add_track_sequences(dataset, ("", "seq_a"), ("", "seq_b"), n_rows=10, n_ids=2)
    aggregate = FrameAggregate(
        params={
            "columns": ["X"],
            "aggs": ["count", "mean"],
            "filter_expr": "sequence == 'seq_a'",
        }
    )

    result = dataset.run_feature(aggregate)
    matrix = load_run_matrix(dataset, result)

    assert "X_count" in matrix.columns
    count = list(matrix.columns).index("X_count")
    mean = list(matrix.columns).index("X_mean")
    sequences = matrix.index["sequence"].to_numpy()
    assert (matrix.values[sequences == "seq_a", count] == 2).all()
    assert (matrix.values[sequences == "seq_b", count] == 0).all()
    assert np.isfinite(matrix.values[sequences == "seq_a", mean]).all()
    assert np.isnan(matrix.values[sequences == "seq_b", mean]).all()
    assert (sequences == "seq_b").sum() == 10


# ---------------------------------------------------------------------------
# Two cameras in one table
# ---------------------------------------------------------------------------


def _two_cameras() -> pd.DataFrame:
    """Two frames in which cameras A and B each see the same three animals."""
    both = _make_df({0: [1.0] * 6, 1: [2.0] * 6})
    return both.assign(camera=["A", "A", "A", "B", "B", "B"] * 2)


def test_two_cameras_are_refused_without_a_camera_partition():
    params = {"columns": ["value"], "aggs": ["count"]}
    with pytest.raises(ValueError, match=r"frame-aggregate.*'camera'"):
        _apply(params, _two_cameras())
    with pytest.raises(ValueError, match=r"frame-aggregate.*'camera'"):
        _apply({**params, "subgroup_col": "event"}, _two_cameras().assign(event=0))


def test_two_cameras_are_counted_per_camera_under_a_camera_partition():
    out = _apply(
        {"columns": ["value"], "aggs": ["count"], "subgroup_col": "camera"},
        _two_cameras(),
    )

    assert sorted(out["camera"].unique()) == ["A", "B"]
    assert list(out["value_count"]) == [3, 3, 3, 3]


def test_a_filter_to_one_camera_is_accepted():
    out = _apply(
        {"columns": ["value"], "aggs": ["count"], "filter_expr": "camera == 'A'"},
        _two_cameras(),
    )

    assert list(out["value_count"]) == [3, 3]


def test_subsets_that_each_keep_one_camera_are_accepted():
    out = _apply(
        {
            "columns": ["value"],
            "aggs": ["count"],
            "subsets": {"a": "camera == 'A'", "b": "camera == 'B'"},
        },
        _two_cameras(),
    )

    assert list(out["value_count"]) == [3, 3, 3, 3]


def test_a_subset_that_keeps_two_cameras_is_refused():
    with pytest.raises(ValueError, match=r"frame-aggregate.*'camera'"):
        _apply(
            {"columns": ["value"], "aggs": ["count"], "subsets": {"all": "value > 0"}},
            _two_cameras(),
        )
