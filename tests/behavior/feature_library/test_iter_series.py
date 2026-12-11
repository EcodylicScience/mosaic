"""One series of rows at a time: an individual, an ordered pair, or the whole table.

A model that reads rows in order must not read one animal's rows after another's.
``iter_series`` splits a table where its identity columns say to, and
``label_series`` writes the labels back with those columns so that they join to the
rows they describe.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import (
    Run,
    RunExclusions,
    iter_runs,
    label_individuals,
    label_series,
    refuse_repeated_series_rows,
)
from mosaic.core.individuals import iter_individuals, iter_series, series_columns


def _pairs() -> pd.DataFrame:
    """Two frames of the pair (4, 9), the rows of the perspectives interleaved.

    The rows come in the order a merge of two inputs can produce: by frame, and
    the perspective 1 row of a frame before the perspective 0 row of the next.
    """
    return pd.DataFrame(
        {
            "frame": [2, 2, 1, 1],
            "perspective": [1, 0, 1, 0],
            "id1": [9, 4, 9, 4],
            "id2": [4, 9, 4, 9],
            "value": [92, 42, 91, 41],
        }
    )


def _individuals() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame": [2, 1, 2, 1],
            "id": [7, 7, 3, 3],
            "value": [72, 71, 32, 31],
        }
    )


# --- Which columns key a series ---


def test_an_id_column_keys_the_series() -> None:
    assert series_columns(_individuals()) == ["id"]


def test_the_id_wins_over_the_pair_columns() -> None:
    assert series_columns(_individuals().assign(id1=0, id2=1, perspective=0)) == ["id"]


def test_the_pair_columns_key_a_table_without_an_id() -> None:
    assert series_columns(_pairs()) == ["id1", "id2", "perspective"]


def test_a_table_keeps_only_the_pair_columns_it_has() -> None:
    """A pair-level table may carry the perspective without the ids."""
    assert series_columns(_pairs().drop(columns=["id1", "id2"])) == ["perspective"]


def test_a_table_without_identity_is_one_series() -> None:
    assert series_columns(_pairs()[["frame", "value"]]) == []


# --- Iterating ---


def test_pair_series_come_sorted_by_their_key_with_frame_ordered_rows() -> None:
    series = dict(iter_series(_pairs()))

    assert list(series) == [(4, 9, 0), (9, 4, 1)]
    assert series[(4, 9, 0)]["value"].tolist() == [41, 42]
    assert series[(9, 4, 1)]["value"].tolist() == [91, 92]
    assert series[(4, 9, 0)].index.tolist() == [0, 1]


def test_the_row_order_of_a_pair_table_decides_nothing() -> None:
    rows = _pairs()
    shuffled = rows.iloc[[3, 0, 2, 1]]

    for (key, expected), (shuffled_key, actual) in zip(
        iter_series(rows), iter_series(shuffled), strict=True
    ):
        assert shuffled_key == key
        pd.testing.assert_frame_equal(actual, expected)


def test_an_id_table_is_split_exactly_as_its_individuals_are() -> None:
    """kpms and vame read individuals, and a series of ids is the same split."""
    rows = _individuals()

    series = list(iter_series(rows))
    individuals = list(iter_individuals(rows))

    assert [key for key, _ in series] == [(7,), (3,)]
    for (_, from_series), (_, from_individuals) in zip(
        series, individuals, strict=True
    ):
        pd.testing.assert_frame_equal(from_series, from_individuals)


def test_an_id_table_is_split_by_sorted_id_on_request() -> None:
    rows = _individuals()

    series = list(iter_series(rows, sort_ids=True))

    assert [key for key, _ in series] == [(3,), (7,)]
    for key, from_series in series:
        pd.testing.assert_frame_equal(from_series, dict(iter_individuals(rows))[key[0]])


def test_a_table_without_identity_is_yielded_whole_in_frame_order() -> None:
    [(key, rows)] = list(iter_series(_pairs()[["frame", "value"]]))

    assert key == ()
    assert rows["frame"].tolist() == [1, 1, 2, 2]
    assert rows.index.tolist() == [0, 1, 2, 3]


def test_another_column_can_order_the_rows() -> None:
    rows = _pairs().assign(time=[0.1, 0.2, 0.3, 0.4])

    series = dict(iter_series(rows, order_col="time"))

    assert series[(4, 9, 0)]["value"].tolist() == [42, 41]


def test_a_row_missing_part_of_its_pair_key_belongs_to_no_series() -> None:
    rows = _pairs().astype({"id2": float})
    rows.loc[0, "id2"] = np.nan

    series = dict(iter_series(rows))

    assert list(series) == [(4.0, 9.0, 0), (9.0, 4.0, 1)]
    assert sum(len(found) for found in series.values()) == 3


def test_the_table_is_left_as_it_was() -> None:
    rows = _pairs()
    before = rows.copy()

    _ = list(iter_series(rows))

    pd.testing.assert_frame_equal(rows, before)


# --- Labeling ---


def test_each_pair_series_is_labeled_and_carries_its_key() -> None:
    asked: list[object] = []

    def label(key: object, rows: pd.DataFrame) -> npt.NDArray[np.int64]:
        asked.append(key)
        return rows["value"].to_numpy() * 10

    labeled = label_series(_pairs(), label)

    assert asked == [(4, 9, 0), (9, 4, 1)]
    expected = pd.DataFrame(
        {
            "frame": [1, 2, 1, 2],
            "syllable": [410, 420, 910, 920],
            "id1": [4, 4, 9, 9],
            "id2": [9, 9, 4, 4],
            "perspective": [0, 0, 1, 1],
        }
    )
    pd.testing.assert_frame_equal(labeled, expected)


def test_a_series_with_no_label_is_left_out() -> None:
    """A label of None leaves the series' rows out of the result."""

    def label(key: object, rows: pd.DataFrame) -> npt.NDArray[np.int64] | None:
        return None if key == (4, 9, 0) else np.zeros(len(rows), dtype=np.int64)

    labeled = label_series(_pairs(), label)

    assert labeled["perspective"].tolist() == [1, 1]


def test_the_labels_join_back_to_the_rows_they_describe() -> None:
    rows = _pairs()

    labeled = label_series(rows, lambda key, series: series["value"].to_numpy())

    joined = rows.merge(
        labeled,
        on=["frame", "id1", "id2", "perspective"],
        how="outer",
        validate="one_to_one",
    )
    assert len(joined) == len(rows)
    assert (joined["syllable"] == joined["value"]).all()


def test_the_key_columns_keep_their_dtype() -> None:
    rows = _pairs().astype({"id1": "int32", "id2": "int32", "perspective": "int8"})

    labeled = label_series(rows, lambda key, series: np.zeros(len(series), dtype=int))

    assert labeled["id1"].dtype == np.int32
    assert labeled["perspective"].dtype == np.int8


def test_an_id_table_is_labeled_as_label_individuals_labels_it() -> None:
    rows = _individuals()

    def label(key: object, series: pd.DataFrame) -> npt.NDArray[np.int64]:
        return series["value"].to_numpy() * 10

    pd.testing.assert_frame_equal(
        label_series(rows, label),
        label_individuals(rows, label),
    )


def test_a_table_without_identity_is_labeled_with_its_frame_alone() -> None:
    rows = pd.DataFrame({"frame": [1, 0], "value": [1, 0]})

    labeled = label_series(
        rows, lambda key, series: series["value"].to_numpy(), column="state"
    )

    pd.testing.assert_frame_equal(
        labeled, pd.DataFrame({"frame": [0, 1], "state": [0, 1]})
    )


def test_a_table_with_no_series_is_labeled_with_no_rows() -> None:
    empty = _pairs().iloc[:0]

    labeled = label_series(empty, lambda key, series: np.zeros(len(series), dtype=int))

    assert labeled.empty
    assert list(labeled.columns) == ["frame", "syllable", "id1", "id2", "perspective"]


def test_a_result_with_no_rows_keeps_the_dtypes_that_a_concatenation_needs() -> None:
    """An object column of no rows turns an integer column to object when concatenated."""
    rows = _pairs().astype({"id1": "int32", "id2": "int32", "perspective": "int8"})
    nothing = label_series(rows, lambda key, series: None)
    something = label_series(rows, lambda key, series: np.zeros(len(series), dtype=int))

    assert nothing.empty
    assert nothing.dtypes.to_dict() == {
        "frame": np.dtype("int64"),
        "syllable": np.dtype("int64"),
        "id1": np.dtype("int32"),
        "id2": np.dtype("int32"),
        "perspective": np.dtype("int8"),
    }
    pd.testing.assert_series_equal(
        pd.concat([something, nothing], ignore_index=True).dtypes,
        something.dtypes,
    )


# --- Repeated rows ---


def test_the_perspectives_of_one_frame_are_not_repeated_rows() -> None:
    refuse_repeated_series_rows(_pairs(), "feature")
    refuse_repeated_series_rows(_individuals(), "feature")


def test_a_repeated_frame_of_a_pair_series_is_named_with_its_key() -> None:
    rows = pd.concat([_pairs(), _pairs().iloc[[1]]], ignore_index=True)

    with pytest.raises(
        ValueError,
        match=(
            r"^feature: frame 2 of id1 4, id2 9, perspective 0 "
            r"appears in more than one row$"
        ),
    ):
        refuse_repeated_series_rows(rows, "feature")


@pytest.mark.parametrize(
    ("rows", "where"),
    [
        (
            pd.DataFrame({"frame": [1, 2, 2, 2], "id": ["a", "a", "b", "a"]}),
            "frame 2 of id a",
        ),
        (pd.DataFrame({"frame": [3, 1, 3]}), "frame 3"),
    ],
    ids=["id", "none"],
)
def test_a_repeated_frame_is_named_as_the_individuals_rule_names_it(
    rows: pd.DataFrame, where: str
) -> None:
    with pytest.raises(
        ValueError, match=rf"^feature: {where} appears in more than one row$"
    ):
        refuse_repeated_series_rows(rows, "feature")


def test_a_row_in_no_series_repeats_nothing() -> None:
    """Two rows missing their key are read in no series, so no frame repeats."""
    rows = pd.DataFrame(
        {
            "frame": [1, 1, 2],
            "id1": [np.nan, np.nan, 4.0],
            "id2": [9, 9, 9],
            "perspective": [0, 0, 0],
        }
    )

    refuse_repeated_series_rows(rows, "feature")


# --- Runs ---


def _walk(
    rows: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    step: float = 1.0,
    n_lags: int = 1,
    downsample_rate: int | None = None,
) -> tuple[list[Run], RunExclusions]:
    """Return the runs the walk yielded, and the exclusions it counted."""
    walk = iter_runs(rows, columns or ["value"], step, n_lags, downsample_rate)
    return list(walk), walk.excluded


def _shown(runs: list[Run]) -> list[tuple[tuple[object, ...], list[int]]]:
    """Each run's key and the frames of its full rows."""
    return [(run.key, run.rows["frame"].tolist()) for run in runs]


def _sampled(runs: list[Run]) -> list[list[int]]:
    """The frames of each run's sampled rows."""
    return [run.sampled["frame"].tolist() for run in runs]


def _series_rows(
    frames: list[int], values: list[float], identity: int = 1
) -> pd.DataFrame:
    return pd.DataFrame({"frame": frames, "id": identity, "value": values})


def test_a_gap_in_the_frames_splits_an_individual_into_runs() -> None:
    rows = _series_rows([0, 1, 2, 5, 6, 7], [1.0] * 6)

    runs, excluded = _walk(rows)

    assert _shown(runs) == [((1,), [0, 1, 2]), ((1,), [5, 6, 7])]
    assert excluded == RunExclusions(nonfinite=0, short_run=0, short_runs=0)


def test_each_individual_forms_its_own_runs_in_the_order_of_iter_series() -> None:
    rows = pd.concat(
        [
            _series_rows([0, 1, 2], [1.0] * 3, identity=7),
            _series_rows([0, 1, 3, 4], [1.0] * 4, identity=3),
        ]
    )

    runs, _ = _walk(rows)

    assert _shown(runs) == [((7,), [0, 1, 2]), ((3,), [0, 1]), ((3,), [3, 4])]


def test_a_pair_table_forms_runs_per_ordered_pair_and_perspective() -> None:
    rows = _pairs().assign(frame=[2, 2, 1, 1], value=[92.0, 42.0, 91.0, 41.0])

    runs, _ = _walk(rows)

    assert _shown(runs) == [((4, 9, 0), [1, 2]), ((9, 4, 1), [1, 2])]


def test_a_non_finite_input_ends_a_run_and_is_counted() -> None:
    rows = _series_rows([0, 1, 2, 3, 4], [1.0, 1.0, np.nan, 1.0, 1.0])

    runs, excluded = _walk(rows)

    assert _shown(runs) == [((1,), [0, 1]), ((1,), [3, 4])]
    assert excluded == RunExclusions(nonfinite=1, short_run=0, short_runs=0)


def test_a_row_is_non_finite_when_any_of_the_columns_is() -> None:
    rows = _series_rows([0, 1, 2], [1.0, 1.0, 1.0]).assign(other=[1.0, np.inf, 1.0])

    runs, excluded = _walk(rows, columns=["value", "other"], n_lags=0)

    assert _shown(runs) == [((1,), [0]), ((1,), [2])]
    assert excluded.nonfinite == 1


def test_a_column_the_model_does_not_read_ends_no_run() -> None:
    rows = _series_rows([0, 1, 2], [1.0, 1.0, 1.0]).assign(other=[1.0, np.nan, 1.0])

    runs, excluded = _walk(rows, columns=["value"])

    assert _shown(runs) == [((1,), [0, 1, 2])]
    assert excluded.nonfinite == 0


def test_a_run_of_n_lags_rows_or_fewer_is_excluded_and_counted() -> None:
    rows = _series_rows([0, 1, 2, 3, 6, 7, 10], [1.0] * 7)

    runs, excluded = _walk(rows, n_lags=2)

    assert _shown(runs) == [((1,), [0, 1, 2, 3])]
    assert excluded == RunExclusions(nonfinite=0, short_run=3, short_runs=2)


def test_a_run_longer_than_n_lags_is_kept() -> None:
    rows = _series_rows([0, 1, 2], [1.0] * 3)

    runs, excluded = _walk(rows, n_lags=2)

    assert _shown(runs) == [((1,), [0, 1, 2])]
    assert excluded.short_runs == 0


def test_a_step_of_two_reads_a_decimated_table_as_consecutive() -> None:
    rows = _series_rows([0, 2, 4, 8, 10], [1.0] * 5)

    runs, _ = _walk(rows, step=2.0)

    assert _shown(runs) == [((1,), [0, 2, 4]), ((1,), [8, 10])]


def test_downsampling_keeps_every_nth_row_of_a_run_from_its_first_row() -> None:
    rows = _series_rows([0, 1, 2, 3, 4, 5, 6, 7], [1.0] * 8)

    runs, _ = _walk(rows, downsample_rate=3)

    assert _shown(runs) == [((1,), [0, 1, 2, 3, 4, 5, 6, 7])]
    assert _sampled(runs) == [[0, 3, 6]]


def test_downsampling_restarts_at_each_run() -> None:
    """The second run starts at frame 5, so its first row is kept, not frame 6."""
    rows = _series_rows([0, 1, 2, 5, 6, 7, 8, 9], [1.0] * 8)

    runs, _ = _walk(rows, downsample_rate=2)

    assert _shown(runs) == [((1,), [0, 1, 2]), ((1,), [5, 6, 7, 8, 9])]
    assert _sampled(runs) == [[0, 2], [5, 7, 9]]


def test_a_run_that_downsampling_shortens_to_n_lags_rows_is_excluded() -> None:
    rows = _series_rows([0, 1, 2, 3], [1.0] * 4)

    runs, excluded = _walk(rows, n_lags=2, downsample_rate=2)

    assert runs == []
    assert excluded == RunExclusions(nonfinite=0, short_run=4, short_runs=1)


def test_a_downsample_rate_of_one_or_none_keeps_every_row() -> None:
    rows = _series_rows([0, 1, 2], [1.0] * 3)

    for rate in (None, 1):
        runs, _ = _walk(rows, downsample_rate=rate)

        assert _shown(runs) == [((1,), [0, 1, 2])]
        assert _sampled(runs) == [[0, 1, 2]]


def test_a_run_and_its_sampled_rows_are_indexed_from_zero() -> None:
    rows = _series_rows([0, 1, 2, 5, 6, 7], [1.0] * 6)

    runs, _ = _walk(rows, downsample_rate=2)

    for run in runs:
        assert run.rows.index.tolist() == list(range(len(run.rows)))
        assert run.sampled.index.tolist() == list(range(len(run.sampled)))


def test_the_sampled_rows_are_every_nth_row_of_the_full_run() -> None:
    rows = _series_rows([0, 1, 2, 3, 4], [10.0, 11.0, 12.0, 13.0, 14.0])

    [run], _ = _walk(rows, downsample_rate=2)

    assert run.rows["value"].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert run.sampled["value"].tolist() == [10.0, 12.0, 14.0]


def test_the_exclusions_add_up_over_individuals() -> None:
    rows = pd.concat(
        [
            _series_rows([0, 1, 2], [1.0, np.nan, 1.0], identity=1),
            _series_rows([0, 1, 2], [1.0, np.nan, 1.0], identity=2),
        ]
    )

    _, excluded = _walk(rows, n_lags=1)

    assert excluded == RunExclusions(nonfinite=2, short_run=4, short_runs=4)


def test_a_second_pass_over_the_runs_counts_its_exclusions_afresh() -> None:
    rows = _series_rows([0, 1, 2], [1.0, np.nan, 1.0])
    walk = iter_runs(rows, ["value"], 1.0, 1, None)

    _ = list(walk)
    _ = list(walk)

    assert walk.excluded == RunExclusions(nonfinite=1, short_run=2, short_runs=2)
