"""What the global classifiers share: the output, the standardizer, the folds and the bundle.

``xgboost``, ``lightning-action`` and ``sequence-classifier`` assemble their output,
standardize, deal their cross-validation folds and write their bundle through this
module. Their own suites cover the models. These tests cover the shared parts on
their own, so that a classifier built on them inherits the guarantees.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, NoReturn

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from pydantic import TypeAdapter

from mosaic.behavior.feature_library.classifier_common import (
    input_fold_table_path,
    input_run_roots,
    label_controls_in_play,
    pooled_class_scores,
    refuse_unpredicted_classes,
    CvBlock,
    CvGroupBy,
    FitReporting,
    FoldFitInputs,
    FoldLookup,
    RunningMoments,
    assemble_prediction,
    balanced_class_weights,
    block_fold_table,
    block_list,
    block_rows,
    check_cross_validation,
    check_folds,
    collect_out_of_fold_rows,
    deal_blocks,
    deal_folds,
    drop_unused_cv_settings,
    fold_map,
    fold_rows,
    fold_table,
    fold_table_categories,
    head_probabilities,
    head_rows,
    held_out_frames,
    member_column_sets,
    predicted_labels,
    probability_classes,
    read_fold_table,
    refuse_entries_outside_scope,
    refuse_head_selection,
    standardize,
    write_feature_csv,
)
from mosaic.behavior.feature_library.helpers import (
    gaussian_radius,
    iter_series_positions,
    write_bundle,
)
from mosaic.core.evaluation import classification_scores
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.progress import NullProgressCallback
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    InputStream,
)
from tests.helpers import write_sparse_labels

# --- Prediction ---

CLASSES = [0, 2, 5]


def _probs(*rows: list[float]) -> npt.NDArray[np.float64]:
    return np.array(rows, dtype=np.float64)


def test_without_a_threshold_a_row_takes_its_highest_probability() -> None:
    probs = _probs([0.1, 0.7, 0.2], [0.5, 0.2, 0.3], [0.1, 0.1, 0.8])

    labels = predicted_labels(probs, CLASSES, None, default_class=0)

    assert labels.tolist() == [2, 0, 5]


def test_a_row_with_a_nan_probability_takes_the_default_class_in_both_modes() -> None:
    probs = _probs([0.1, 0.7, 0.2], [np.nan, np.nan, np.nan], [0.1, np.nan, 0.8])

    assert predicted_labels(probs, CLASSES, None, default_class=5).tolist() == [2, 5, 5]
    assert predicted_labels(probs, CLASSES, 0.5, default_class=5).tolist() == [2, 5, 5]


def test_a_threshold_zeroes_a_probability_under_it_and_defaults_an_empty_row() -> None:
    probs = _probs([0.3, 0.4, 0.3], [0.2, 0.9, 0.1], [0.6, 0.2, 0.2])

    labels = predicted_labels(probs, CLASSES, 0.5, default_class=5)

    assert labels.tolist() == [5, 2, 0]


def test_a_threshold_per_class_reads_a_class_it_omits_as_zero() -> None:
    probs = _probs([0.3, 0.4, 0.3], [0.2, 0.1, 0.1])

    # Class 0 needs 0.35 and class 2 needs 0.5. Class 5 is not listed, so it has no bar.
    labels = predicted_labels(probs, CLASSES, {0: 0.35, 2: 0.5}, default_class=9)

    assert labels.tolist() == [5, 5]


def test_the_prediction_carries_the_identity_of_the_rows_it_describes() -> None:
    df = pd.DataFrame(
        {
            "frame": [0, 1, 0, 1],
            "id1": [3, 3, 3, 3],
            "id2": [4, 4, 4, 4],
            "perspective": [0, 0, 1, 1],
            "feature": [1.0, 2.0, 3.0, 4.0],
        }
    )
    probs = _probs([0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.7, 0.2, 0.1])

    result = assemble_prediction(df, probs, CLASSES, None, default_class=0)

    assert list(result.columns) == [
        "frame",
        "id1",
        "id2",
        "perspective",
        "prob_0",
        "prob_2",
        "prob_5",
        "predicted_label",
    ]
    assert result["perspective"].tolist() == [0, 0, 1, 1]
    assert result["predicted_label"].tolist() == [0, 2, 5, 0]
    assert result["prob_2"].tolist() == [0.05, 0.8, 0.2, 0.2]


def test_the_classes_of_the_probability_columns_are_listed_ascending() -> None:
    columns = ["frame", "prob_2", "prob_0", "prob_-1", "prob_0__1", "prob_a", "xprob_1"]

    assert probability_classes(columns) == [-1, 0, 2]


def test_the_classes_do_not_repeat_and_are_read_from_any_column_labels() -> None:
    assert probability_classes(pd.Index(["prob_1", 3, "prob_1"])) == [1]


def test_a_table_without_probability_columns_has_no_classes() -> None:
    assert probability_classes(["frame", "X"]) == []


# --- Parameters ---


def test_cross_validation_needs_folds_for_a_seed_and_templates_for_folds() -> None:
    check_cross_validation(None, 0, model_given=False)
    check_cross_validation(None, 0, model_given=True)
    check_cross_validation(5, 3, model_given=False)

    with pytest.raises(ValueError, match="cv_seed.*cv_folds"):
        check_cross_validation(None, 3, model_given=False)
    with pytest.raises(ValueError, match="cv_folds.*templates.*model"):
        check_cross_validation(5, 0, model_given=True)


def test_the_block_settings_resolve_to_the_blocks_a_fit_cuts() -> None:
    assert check_cross_validation(None, 0, model_given=False) is None
    assert check_cross_validation(4, 0, model_given=False) is None
    assert check_cross_validation(4, 0, model_given=False, cv_unit="block") == 4, (
        "unset blocks default to one per fold"
    )
    assert (
        check_cross_validation(
            4, 0, model_given=False, cv_unit="block", cv_blocks_per_sequence=9
        )
        == 9
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"cv_folds": None, "cv_unit": "block"}, "cv_unit cut the folds of cv_folds"),
        (
            {"cv_folds": None, "cv_gap_frames": 3},
            "cv_gap_frames cut the folds of cv_folds",
        ),
        (
            {"cv_folds": None, "cv_blocks_per_sequence": 3},
            "cv_blocks_per_sequence cut the folds",
        ),
        (
            {"cv_folds": 3, "cv_gap_frames": 3},
            "cv_gap_frames only apply with cv_unit block",
        ),
        (
            {"cv_folds": 3, "cv_blocks_per_sequence": 3},
            "cv_blocks_per_sequence only apply with cv_unit block",
        ),
    ],
)
def test_block_settings_that_the_unit_or_the_folds_ignore_are_refused(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        check_cross_validation(
            kwargs.pop("cv_folds"),  # pyright: ignore[reportArgumentType]
            0,
            model_given=False,
            **kwargs,  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parametrize(
    "cv_folds, model_given, cv_unit, message",
    [
        (
            None,
            False,
            "sequence",
            "cv_group_by ties entries into the folds of cv_folds",
        ),
        (None, True, "sequence", "cv_group_by ties entries into the folds of cv_folds"),
        (3, True, "sequence", "cv_folds.*templates.*model"),
        (3, False, "block", "cv_group_by ties whole entries.*cv_unit block"),
    ],
)
def test_a_tie_mapping_without_folds_beside_a_model_or_by_block_is_refused(
    cv_folds: int | None,
    model_given: bool,
    cv_unit: Literal["sequence", "block"],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        check_cross_validation(
            cv_folds,
            0,
            model_given=model_given,
            cv_unit=cv_unit,
            cv_group_by={"s0": ["a"]},
        )


def test_a_tie_mapping_with_folds_by_sequence_is_accepted() -> None:
    assert (
        check_cross_validation(3, 0, model_given=False, cv_group_by={"s0": ["a"]})
        is None
    )


# --- Standardization ---


def test_moments_added_in_pieces_equal_the_moments_of_the_whole() -> None:
    rng = np.random.default_rng(1)
    matrix = rng.normal(loc=3.0, scale=2.0, size=(500, 4))
    matrix[::7, 1] = np.nan
    moments = RunningMoments(4)

    for piece in np.array_split(matrix, [37, 190, 330]):
        moments.add(piece)
    mean, std = moments.standardizer()

    np.testing.assert_allclose(mean, np.nanmean(matrix, axis=0))
    np.testing.assert_allclose(std, np.nanstd(matrix, axis=0))


def test_a_column_without_values_or_spread_standardizes_without_dividing_by_zero() -> (
    None
):
    matrix = np.column_stack([np.full(10, np.nan), np.full(10, 4.0), np.arange(10.0)])
    moments = RunningMoments(3)
    moments.add(matrix)

    mean, std = moments.standardizer()

    assert mean[0] == 0.0 and std[0] == 1.0
    assert mean[1] == 4.0 and std[1] == 1.0
    standardized = standardize(matrix, mean, std)
    assert np.isfinite(standardized).all()
    assert standardized[:, 0].tolist() == [0.0] * 10


def test_a_missing_value_standardizes_to_the_mean_and_a_clip_bounds_the_rest() -> None:
    mean = np.array([10.0, 0.0])
    std = np.array([2.0, 1.0])
    matrix = np.array([[np.nan, 50.0], [12.0, -50.0], [10.0, 0.5]])

    plain = standardize(matrix, mean, std)
    clipped = standardize(matrix, mean, std, clip=10.0)

    assert plain[0, 0] == 0.0
    assert plain[:, 1].tolist() == [50.0, -50.0, 0.5]
    assert clipped[:, 1].tolist() == [10.0, -10.0, 0.5]
    assert clipped[1, 0] == 1.0


def _pandas_feature_csv(
    matrix: npt.NDArray[np.float64], columns: list[str], path: Path
) -> bytes:
    pd.DataFrame(matrix, columns=columns).to_csv(
        path, index=True, float_format="%.7g", lineterminator="\n"
    )
    return path.read_bytes()


@pytest.mark.parametrize("rows", [0, 1, 255, 256, 257, 700])
def test_a_feature_csv_is_the_byte_for_byte_text_pandas_writes(
    rows: int, tmp_path: Path
) -> None:
    generator = np.random.default_rng(rows)
    matrix = generator.standard_normal((rows, 5)) * 10.0 ** generator.integers(
        -12, 12, size=5
    )
    columns = [f"c{i}" for i in range(5)]

    write_feature_csv(matrix, columns, tmp_path / "ours.csv")

    assert (tmp_path / "ours.csv").read_bytes() == _pandas_feature_csv(
        matrix, columns, tmp_path / "pandas.csv"
    )


def test_a_feature_csv_quotes_a_column_name_as_pandas_does(tmp_path: Path) -> None:
    matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    columns = ["dist(a,b)", 'q"x', "line\nbreak"]

    write_feature_csv(matrix, columns, tmp_path / "ours.csv")

    expected = _pandas_feature_csv(matrix, columns, tmp_path / "pandas.csv")
    assert (tmp_path / "ours.csv").read_bytes() == expected
    assert list(pd.read_csv(tmp_path / "ours.csv", index_col=0).columns) == columns


def test_a_feature_csv_writes_special_values_as_pandas_does(tmp_path: Path) -> None:
    matrix = np.array(
        [[0.0, -0.0, 1.0], [1e-300, 123456789.0, -2.5e-8], [1 / 3, 2.0**60, -1e22]]
    )
    columns = ["a", "b", "c"]

    write_feature_csv(matrix, columns, tmp_path / "ours.csv")

    assert (tmp_path / "ours.csv").read_bytes() == _pandas_feature_csv(
        matrix, columns, tmp_path / "pandas.csv"
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_feature_csv_refuses_a_value_that_is_not_finite(
    bad: float, tmp_path: Path
) -> None:
    matrix = np.array([[0.0, 1.0], [bad, 2.0]])

    with pytest.raises(ValueError, match="not finite"):
        write_feature_csv(matrix, ["a", "b"], tmp_path / "out.csv")


def test_a_column_under_the_minimum_spread_standardizes_by_one() -> None:
    matrix = np.column_stack([np.arange(10.0), 1e-9 * np.arange(10.0)])
    moments = RunningMoments(2)
    moments.add(matrix)

    _, default = moments.standardizer()
    _, floored = moments.standardizer(min_std=1e-6)

    assert default[1] == pytest.approx(np.std(matrix[:, 1]))
    assert floored[1] == 1.0
    assert floored[0] == default[0]


# --- Class weights and entries ---


def test_balanced_weights_are_the_inverse_of_a_classs_share_and_zero_for_an_absent_class() -> (
    None
):
    counts = np.array([10, 30, 0, 60], dtype=np.intp)

    weights = balanced_class_weights(counts)

    np.testing.assert_allclose(
        weights, [100 / (4 * 10), 100 / (4 * 30), 0.0, 100 / (4 * 60)]
    )


def test_a_fit_with_every_labeled_entry_of_its_set_is_not_refused() -> None:
    expected = [("g", "a"), ("g", "b"), ("g", "c")]
    labeled = {("g", "a"), ("g", "b")}

    # "c" has no labels, so a stream without it loses nothing.
    refuse_entries_outside_scope(
        "clf",
        "train entries",
        expected,
        labeled,
        {("g", "a"), ("g", "b")},
        consequence="C.",
        remedy="R.",
    )


def test_a_fit_that_is_missing_a_labeled_entry_of_its_set_is_refused() -> None:
    expected = [("g", "a"), ("g", "b"), ("g", "c"), ("g", "d")]
    labeled = {("g", "a"), ("g", "b"), ("g", "c")}

    with pytest.raises(ValueError) as caught:
        refuse_entries_outside_scope(
            "clf",
            "train entries",
            expected,
            labeled,
            {("g", "a"), ("g", "d")},
            consequence="Only a.",
            remedy="Fix it.",
        )

    assert str(caught.value) == (
        "[clf] 2 train entries have labels and are not in this step's scope: "
        "g/b, g/c. Only a. Fix it."
    )


# --- Folds ---

TRAIN = [("g", f"s{i}") for i in range(6)]


def test_dealing_names_the_classifier_in_a_refusal() -> None:
    assert sorted(deal_folds("clf", TRAIN, 3, 0).values()) == [0, 0, 1, 1, 2, 2]

    with pytest.raises(ValueError, match=r"^\[clf\] .*6 train entries into 7"):
        deal_folds("clf", TRAIN, 7, 0)


def _shared(*entries: tuple[str, str]) -> bool:
    return len({FOLDS_OF_TIED[entry] for entry in entries}) == 1


GROUP_BY: dict[str, str | list[str]] = {
    "g:s0": "mouse-a",
    "g:s1": ["mouse-a", "day-1"],
    "g:s2": "day-1",
    "g:s3": "mouse-b",
    "g:s4": "mouse-b",
}
FOLDS_OF_TIED = deal_folds("clf", TRAIN, 3, 0, GROUP_BY)


def test_entries_that_share_a_key_directly_or_through_a_third_share_a_fold() -> None:
    assert _shared(("g", "s0"), ("g", "s1"), ("g", "s2"))
    assert _shared(("g", "s3"), ("g", "s4"))
    assert sorted(FOLDS_OF_TIED.values()) == [0, 0, 0, 1, 1, 2]


def test_the_order_of_the_mapping_and_of_its_values_changes_nothing() -> None:
    reordered: dict[str, str | list[str]] = {
        key: value[::-1] if isinstance(value, list) else value
        for key, value in reversed(GROUP_BY.items())
    }

    assert deal_folds("clf", TRAIN[::-1], 3, 0, reordered) == FOLDS_OF_TIED


def test_a_test_entry_does_not_tie_two_train_entries() -> None:
    group_by: dict[str, str | list[str]] = {
        "g:s0": "a",
        "test:t": ["a", "b"],
        "g:s1": "b",
    }

    assert deal_folds("clf", TRAIN, 6, 0, group_by) == deal_folds("clf", TRAIN, 6, 0)


def test_a_key_outside_the_train_entries_is_counted_in_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)

    _ = deal_folds("clf", TRAIN, 3, 0, {"test:t": "a", "g:other": "a", "g:s0": "a"})

    assert "[clf] cv_group_by names 2 entries outside the train entries" in (
        caplog.text
    )


def test_a_mapping_of_every_entry_to_its_own_key_deals_as_without_one() -> None:
    own: dict[str, str | list[str]] = {f"g:{s}": s for _, s in TRAIN}

    assert deal_folds("clf", TRAIN, 3, 5, own) == deal_folds("clf", TRAIN, 3, 5)


def test_more_folds_than_ties_is_refused_naming_the_classifier() -> None:
    with pytest.raises(
        ValueError,
        match=r"^\[clf\] cannot deal 6 train entries, tied into 3 ties, into 4 folds",
    ):
        deal_folds("clf", TRAIN, 4, 0, GROUP_BY)


RECORDING = [("rec", f"h{i}") for i in range(4)]
WITH_RECORDING = TRAIN + RECORDING


def test_the_sequences_of_a_continuous_group_share_a_fold() -> None:
    for seed in range(5):
        folds = deal_folds("clf", WITH_RECORDING, 3, seed, None, ("rec",))

        assert len({folds[entry] for entry in RECORDING}) == 1
        assert set(folds) == set(WITH_RECORDING)


def test_a_dataset_without_continuous_entries_keeps_its_folds() -> None:
    plain = deal_folds("clf", TRAIN, 3, 4)

    assert deal_folds("clf", TRAIN, 3, 4, None, ("rec",)) == plain
    assert deal_folds("clf", TRAIN, 3, 4, GROUP_BY, ("rec",)) == deal_folds(
        "clf", TRAIN, 3, 4, GROUP_BY
    )


def test_a_tie_by_key_reaches_the_whole_recording() -> None:
    group_by: dict[str, str | list[str]] = {"rec:h0": "mouse-a", "g:s0": "mouse-a"}

    folds = deal_folds("clf", WITH_RECORDING, 3, 0, group_by, ("rec",))

    assert len({folds[entry] for entry in [*RECORDING, ("g", "s0")]}) == 1


def test_the_folds_of_a_recording_do_not_depend_on_the_order_of_the_entries() -> None:
    folds = deal_folds("clf", WITH_RECORDING, 3, 2, None, ("rec",))

    assert deal_folds("clf", WITH_RECORDING[::-1], 3, 2, None, ("rec",)) == folds


def test_a_recording_counts_once_toward_the_folds_that_can_be_dealt() -> None:
    assert (
        len(set(deal_folds("clf", WITH_RECORDING, 7, 0, None, ("rec",)).values())) == 7
    )

    with pytest.raises(
        ValueError, match=r"^\[clf\] cannot deal 10 train entries, tied into 7 ties"
    ):
        deal_folds("clf", WITH_RECORDING, 8, 0, None, ("rec",))


def test_a_mapping_is_read_in_one_canonical_spelling() -> None:
    adapter: TypeAdapter[dict[str, str | list[str]] | None] = TypeAdapter(CvGroupBy)

    read = adapter.validate_python(
        {"s2": ["b", "a", "b"], ":s1": "x", "g:s0": "y", "s1": ["w"]}
    )

    assert read == {"g:s0": ["y"], "s1": ["w", "x"], "s2": ["a", "b"]}
    assert list(read or {}) == ["g:s0", "s1", "s2"]
    assert adapter.validate_python({}) is None
    assert adapter.validate_python(None) is None


def test_the_fold_of_each_entry_survives_a_bundle_round_trip() -> None:
    folds = deal_folds("clf", TRAIN, 3, 4)

    rows = fold_rows(folds)

    assert rows == sorted(rows)
    assert fold_map(rows) == folds


def _counts(per_entry: dict[tuple[str, str], dict[int, int]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_dict(per_entry, orient="index").fillna(0).astype(int)
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["group", "sequence"])
    return frame


def test_the_fold_table_lists_every_dealt_entry_with_its_rows_per_class() -> None:
    fold_of = {("g", "a"): 0, ("g", "b"): 1, ("g", "c"): 0}
    counts = _counts({("g", "a"): {0: 5, 2: 1}, ("g", "b"): {0: 4}})

    table = fold_table(fold_of, counts, [0, 2, 5])

    assert list(table.columns) == [
        "group",
        "sequence",
        "fold",
        "n_rows",
        "rows_0",
        "rows_2",
        "rows_5",
    ]
    assert table["sequence"].tolist() == ["a", "b", "c"]
    assert table["fold"].tolist() == [0, 1, 0]
    assert table["n_rows"].tolist() == [6, 4, 0]
    assert table["rows_5"].tolist() == [0, 0, 0]
    assert all(table[name].dtype == np.int64 for name in table.columns[2:])


def _four_entry_table(rows_in_fold_one: dict[int, int]) -> pd.DataFrame:
    fold_of = {("g", "a"): 0, ("g", "b"): 0, ("g", "c"): 1, ("g", "d"): 1}
    counts = _counts(
        {
            ("g", "a"): {0: 10, 1: 10},
            ("g", "b"): {0: 10, 1: 10},
            ("g", "c"): rows_in_fold_one,
            ("g", "d"): rows_in_fold_one,
        }
    )
    return fold_table(fold_of, counts, [0, 1])


def test_a_fold_whose_training_rows_hold_one_class_is_refused() -> None:
    table = _four_entry_table({0: 10})

    with pytest.raises(
        ValueError, match=r"^\[clf\] cv_folds=2: .*fold 0 hold 1 of the 2 classes"
    ):
        check_folds("clf", 2, table, [0, 1], rows="template rows")


def test_a_check_of_the_classifiers_own_runs_after_the_class_count_of_each_fold() -> (
    None
):
    table = _four_entry_table({0: 10, 1: 10})
    seen: list[tuple[int, list[int], list[int]]] = []

    def record(
        fold: int, present: npt.NDArray[np.intp], counts: npt.NDArray[np.intp]
    ) -> None:
        seen.append((fold, present.tolist(), counts.tolist()))

    check_folds("clf", 2, table, [0, 1], rows="template rows", per_fold=record)

    assert seen == [(0, [0, 1], [20, 20]), (1, [0, 1], [20, 20])]


def test_a_class_in_fewer_sequences_than_folds_is_reported_with_the_rows_it_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fold_of = {("g", "a"): 0, ("g", "b"): 1, ("g", "c"): 2}
    counts = _counts(
        {("g", "a"): {0: 9, 1: 9}, ("g", "b"): {0: 9, 1: 9}, ("g", "c"): {0: 9}}
    )
    table = fold_table(fold_of, counts, [0, 1])
    caplog.set_level(logging.WARNING)

    check_folds("clf", 3, table, [0, 1], rows="labeled frames")

    assert (
        "class 1 has labeled frames in 2 sequences, fewer than cv_folds=3"
        in caplog.text
    )


def test_a_class_absent_from_every_sequence_is_not_reported_as_thin(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A warm start keeps a class of its source that its own runs lack."""
    fold_of = {("g", "a"): 0, ("g", "b"): 1, ("g", "c"): 2}
    counts = _counts(
        {
            ("g", "a"): {0: 9, 1: 9},
            ("g", "b"): {0: 9, 1: 9},
            ("g", "c"): {0: 9, 1: 9},
        }
    )
    table = fold_table(fold_of, counts, [0, 1, 2])
    caplog.set_level(logging.WARNING)

    check_folds("clf", 3, table, [0, 1, 2], rows="labeled frames")

    assert "give it probability 0 there" not in caplog.text


def test_a_fold_that_leaves_under_half_of_a_class_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fold_of = {("g", "a"): 0, ("g", "b"): 1, ("g", "c"): 1}
    counts = _counts(
        {
            ("g", "a"): {0: 10, 1: 90},
            ("g", "b"): {0: 10, 1: 5},
            ("g", "c"): {0: 10, 1: 5},
        }
    )
    table = fold_table(fold_of, counts, [0, 1])
    caplog.set_level(logging.WARNING)

    check_folds("clf", 2, table, [0, 1], rows="template rows")

    assert "under half of" in caplog.text
    assert "fold 0 class 1 (10 of 100)" in caplog.text


# --- Fitting and saving ---


class _Recorder(NullProgressCallback):
    def __init__(self) -> None:
        self.phases: list[tuple[str, str]] = []
        self.epochs: list[tuple[int, int]] = []

    def on_phase(self, phase: str, message: str) -> None:
        self.phases.append((phase, message))

    def on_epoch_end(
        self, epoch: int, total_epochs: int, metrics: dict[str, float]
    ) -> None:
        self.epochs.append((epoch, total_epochs))


class _Fitter(FitReporting):
    """A classifier's fit loop, reduced to the calls it makes around each model."""

    def fit_all(self, total: int) -> None:
        for done in range(total):
            self._before_fit(done, total, whole="all runs")
            self._after_fit(done + 1, total)


def test_a_fit_names_each_fold_and_then_all_rows_and_counts_them_done() -> None:
    fitter = _Fitter()
    recorder = _Recorder()
    fitter.progress_callback = recorder

    fitter.fit_all(3)

    assert recorder.phases == [
        ("fit", "fold 1 of 2"),
        ("fit", "fold 2 of 2"),
        ("fit", "all runs"),
    ]
    assert recorder.epochs == [(0, 3), (1, 3), (2, 3)]


def test_a_single_fit_reports_nothing_and_a_cancel_stops_before_the_next() -> None:
    fitter = _Fitter()
    recorder = _Recorder()
    fitter.progress_callback = recorder
    fitter.fit_all(1)
    assert recorder.phases == []

    token = CancelToken()
    fitter.cancel_token = token
    token.cancel()
    with pytest.raises(Cancelled):
        fitter.fit_all(4)
    assert recorder.phases == []


def test_a_bundle_is_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run" / "model.joblib"
    write_bundle(path, {"version": "1"})
    assert joblib.load(path) == {"version": "1"}

    def fail(value: object, filename: object) -> None:
        Path(str(filename)).write_bytes(b"partial")
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(joblib, "dump", fail)
    with pytest.raises(OSError, match="disk full"):
        write_bundle(path, {"version": "2"})

    monkeypatch.undo()
    assert joblib.load(path) == {"version": "1"}
    assert sorted(p.name for p in path.parent.iterdir()) == ["model.joblib"]


# --- Series positions ---


def test_the_positions_of_a_pair_table_come_by_series_and_by_frame() -> None:
    df = pd.DataFrame(
        {
            "frame": [2, 2, 1, 1],
            "perspective": [1, 0, 1, 0],
            "id1": [9, 4, 9, 4],
            "id2": [4, 9, 4, 9],
        }
    )

    series = [positions.tolist() for positions in iter_series_positions(df)]

    # (4, 9, 0) first: frame 1 is row 3 and frame 2 is row 1. Then (9, 4, 1).
    assert series == [[3, 1], [2, 0]]


def test_equal_frames_keep_their_row_order_and_a_row_without_a_key_is_in_no_series() -> (
    None
):
    df = pd.DataFrame(
        {
            "frame": [1, 1, 0, 0],
            "id": [7.0, 7.0, 7.0, np.nan],
        }
    )

    series = [positions.tolist() for positions in iter_series_positions(df)]

    assert series == [[2, 0, 1]]


def test_a_table_without_identity_is_one_series() -> None:
    df = pd.DataFrame({"frame": [3, 1, 2]})

    series = [positions.tolist() for positions in iter_series_positions(df)]

    assert series == [[1, 2, 0]]


# --- Block cross-validation ---


RANGES = {("g", "a"): (10, 70), ("g", "b"): (0, 45)}


def test_dealing_blocks_cuts_every_entry_and_names_the_classifier_in_a_refusal() -> (
    None
):
    blocks = deal_blocks("clf", RANGES, 3, 2, 0)

    assert [(b.group, b.sequence, b.block) for b in blocks] == sorted(
        (b.group, b.sequence, b.block) for b in blocks
    )
    assert [(b.start, b.stop) for b in blocks if b.sequence == "a"] == [
        (10, 30),
        (30, 50),
        (50, 70),
    ]
    assert [(b.start, b.stop) for b in blocks if b.sequence == "b"] == [
        (0, 15),
        (15, 30),
        (30, 45),
    ]
    assert {b.fold for b in blocks} == {0, 1}
    assert blocks == deal_blocks("clf", dict(reversed(RANGES.items())), 3, 2, 0)

    with pytest.raises(ValueError, match=r"^\[clf\] cannot deal 6 blocks into 7"):
        deal_blocks("clf", RANGES, 3, 7, 0)


def test_the_blocks_survive_a_bundle_round_trip() -> None:
    blocks = deal_blocks("clf", RANGES, 3, 3, 1)

    rows = block_rows(blocks)

    assert rows == sorted(rows)
    assert block_list(rows) == blocks


def test_a_fold_holds_out_its_blocks_and_the_gap_on_each_side() -> None:
    blocks = [
        CvBlock("g", "a", 0, 0, 20, 0),
        CvBlock("g", "a", 1, 20, 40, 1),
        CvBlock("g", "a", 2, 40, 60, 0),
        CvBlock("g", "b", 0, 5, 25, 1),
    ]

    assert held_out_frames(blocks, 0, 4) == {("g", "a"): [(-4, 24), (36, 64)]}
    assert held_out_frames(blocks, 1, 0) == {
        ("g", "a"): [(20, 40)],
        ("g", "b"): [(5, 25)],
    }


def test_the_block_table_lists_every_block_with_its_frames_and_rows_per_class() -> None:
    blocks = [
        CvBlock("g", "a", 0, 0, 20, 1),
        CvBlock("g", "a", 1, 20, 40, 0),
        CvBlock("g", "b", 0, 5, 25, 0),
    ]
    counts = pd.DataFrame(
        {0: [5, 7], 2: [1, 0]},
        index=pd.MultiIndex.from_tuples(
            [("g", "a", 0), ("g", "a", 1)], names=["group", "sequence", "block"]
        ),
    )

    table = block_fold_table(blocks, counts, [0, 2, 5])

    assert list(table.columns) == [
        "group",
        "sequence",
        "block",
        "start",
        "stop",
        "fold",
        "n_rows",
        "rows_0",
        "rows_2",
        "rows_5",
    ]
    assert table[["start", "stop", "fold", "n_rows"]].values.tolist() == [
        [0, 20, 1, 6],
        [20, 40, 0, 7],
        [5, 25, 0, 0],
    ]
    assert all(table[name].dtype == np.int64 for name in table.columns[2:])


def test_the_fold_columns_a_blend_compares_hold_the_bounds_only_for_blocks(
    tmp_path: Path,
) -> None:
    blocks = [CvBlock("g", "b", 0, 5, 25, 0), CvBlock("g", "a", 0, 0, 20, 1)]
    counts = pd.DataFrame(
        {0: [4, 4]},
        index=pd.MultiIndex.from_tuples(
            [("g", "a", 0), ("g", "b", 0)], names=["group", "sequence", "block"]
        ),
    )
    block_file = tmp_path / "block.parquet"
    block_fold_table(sorted(blocks), counts, [0]).to_parquet(block_file)
    entry_file = tmp_path / "entry.parquet"
    fold_table({("g", "a"): 1}, _counts({("g", "a"): {0: 3}}), [0]).to_parquet(
        entry_file
    )

    assert list(read_fold_table(block_file).columns) == [
        "group",
        "sequence",
        "fold",
        "start",
        "stop",
    ]
    assert list(read_fold_table(entry_file).columns) == ["group", "sequence", "fold"]


def test_a_lookup_by_block_gives_a_row_the_fold_of_the_block_its_frame_is_in() -> None:
    lookup = FoldLookup.by_block(
        block_rows(
            [
                CvBlock("g", "a", 0, 10, 20, 1),
                CvBlock("g", "a", 1, 20, 30, 0),
                CvBlock("g", "a", 2, 40, 50, 2),
            ]
        )
    )

    folds = lookup.folds(("g", "a"), [45, 5, 10, 19, 20, 29, 30, 35, 49, 50])

    assert folds.tolist() == [2, -1, 1, 1, 0, 0, -1, -1, 2, -1]
    assert lookup.folds(("g", "zz"), [10, 20]).tolist() == [-1, -1]
    assert lookup.entries == {("g", "a")}


def test_a_lookup_by_entry_gives_every_row_of_an_entry_one_fold() -> None:
    lookup = FoldLookup.by_entry({("g", "a"): 2})

    assert lookup.folds(("g", "a"), [0, 99]).tolist() == [2, 2]
    assert lookup.folds(("g", "b"), [0]).tolist() == [-1]
    assert lookup.entries == {("g", "a")}


def test_a_lookup_reads_the_table_that_the_fold_file_holds() -> None:
    by_block = pd.DataFrame(
        {
            "group": ["g", "g"],
            "sequence": ["a", "a"],
            "fold": [1, 0],
            "start": [0, 10],
            "stop": [10, 20],
        }
    )
    by_entry = by_block[["group", "sequence", "fold"]].iloc[:1]

    assert FoldLookup.from_table(by_block).folds(("g", "a"), [3, 12]).tolist() == [1, 0]
    assert FoldLookup.from_table(by_entry).folds(("g", "a"), [3, 12]).tolist() == [1, 1]


def test_a_lookup_scores_the_one_entry_of_a_table_by_frame() -> None:
    lookup = FoldLookup.by_block([("g", "a", 0, 0, 5, 1)])
    frame = pd.DataFrame({"frame": [2, 8], "group": ["g", "g"], "sequence": ["a", "a"]})

    assert lookup.scoring_folds(frame, "clf").tolist() == [1, -1]

    two = pd.concat([frame, frame.assign(sequence="b")])
    with pytest.raises(ValueError, match=r"^\[clf\] .*more than one entry"):
        lookup.scoring_folds(two, "clf")


def test_blocks_name_themselves_in_the_two_class_refusal_of_a_fold() -> None:
    blocks = [CvBlock("g", "a", 0, 0, 10, 0), CvBlock("g", "a", 1, 10, 20, 1)]
    counts = pd.DataFrame(
        {0: [5, 5], 1: [5, 0]},
        index=pd.MultiIndex.from_tuples(
            [("g", "a", 0), ("g", "a", 1)], names=["group", "sequence", "block"]
        ),
    )
    table = block_fold_table(blocks, counts, [0, 1])

    with pytest.raises(ValueError, match="label each class in more of the blocks"):
        check_folds("clf", 2, table, [0, 1], rows="labeled frames", unit="block")


def test_the_block_settings_leave_the_identity_of_the_sequence_unit() -> None:
    def dumped() -> dict[str, object]:
        return {
            "cv_folds": 3,
            "cv_unit": "block",
            "cv_blocks_per_sequence": 3,
            "cv_gap_frames": 5,
            "cv_group_by": None,
            "cv_continuous_groups": (),
        }

    block = dumped()
    del block["cv_group_by"]
    del block["cv_continuous_groups"]
    assert drop_unused_cv_settings(dumped(), "sequence", None) == {"cv_folds": 3}
    assert drop_unused_cv_settings(dumped(), "block", None) == block


def test_an_unset_tie_mapping_leaves_the_identity_and_a_set_one_stays() -> None:
    def dumped(group_by: dict[str, list[str]] | None) -> dict[str, object]:
        return {
            "cv_folds": 3,
            "cv_unit": "sequence",
            "cv_blocks_per_sequence": None,
            "cv_gap_frames": 0,
            "cv_group_by": group_by,
            "cv_continuous_groups": (),
        }

    assert drop_unused_cv_settings(dumped(None), "sequence", None) == {"cv_folds": 3}
    mapping = {"s0": ["a"]}
    assert drop_unused_cv_settings(dumped(mapping), "sequence", mapping) == {
        "cv_folds": 3,
        "cv_group_by": mapping,
    }


def test_no_continuous_groups_leave_the_identity_and_named_ones_stay() -> None:
    def dumped(groups: tuple[str, ...]) -> dict[str, object]:
        return {
            "cv_folds": 3,
            "cv_unit": "sequence",
            "cv_blocks_per_sequence": None,
            "cv_gap_frames": 0,
            "cv_group_by": None,
            "cv_continuous_groups": groups,
        }

    assert drop_unused_cv_settings(dumped(()), "sequence", None, ()) == {"cv_folds": 3}
    assert drop_unused_cv_settings(dumped(("rec",)), "sequence", None, ("rec",)) == {
        "cv_folds": 3,
        "cv_continuous_groups": ("rec",),
    }


# --- Truth classes the input cannot predict ---


def test_a_truth_class_the_input_lacks_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"\[2\].*remap.*mask"):
        refuse_unpredicted_classes("tune-threshold", [0, 1, 2], [0, 1])


def test_truth_classes_the_input_predicts_pass() -> None:
    refuse_unpredicted_classes("tune-threshold", [0, 1], [0, 1, 2])


def test_the_input_run_roots_are_the_parents_of_each_input_lookup(
    tmp_path: Path,
) -> None:
    first = tmp_path / "features" / "a" / "0.1-aaaaaaaaaa"
    second = tmp_path / "features" / "b" / "0.1-bbbbbbbbbb"
    lookups: dict[str, DependencyLookup] = {
        "labels": {("g", "s"): tmp_path / "labels" / "s.npz"},
        "_input_1": {("g", "s"): second / "s.parquet"},
        "_input_0": {("g", "s"): first / "s.parquet"},
        "_input_2": {},
    }
    assert input_run_roots(lookups) == [first, second]


def test_controls_are_in_play_from_the_step_or_from_its_inputs(
    tmp_path: Path,
) -> None:
    root = tmp_path / "features" / "sequence-classifier" / "0.1-aaaaaaaaaa"
    root.mkdir(parents=True)
    lookups: dict[str, DependencyLookup] = {
        "_input_0": {("g", "s"): root / "s.parquet"}
    }
    plain = GroundTruthLabelsSource()
    assert not label_controls_in_play(plain, lookups)
    assert label_controls_in_play(GroundTruthLabelsSource(mask=[2]), lookups)
    (root / "params.json").write_text(
        '{"_params": {"labels": {"kind": "behavior", "mask": [2]}}}'
    )
    assert label_controls_in_play(plain, lookups)
    assert label_controls_in_play(None, lookups)


def test_the_fold_table_of_an_input_is_the_one_beside_its_outputs(
    tmp_path: Path,
) -> None:
    run = tmp_path / "features" / "xgboost" / "0.4-aaaaaaaaaa"
    run.mkdir(parents=True)
    lookup: DependencyLookup = {("g", "s"): run / "g__s.parquet"}
    assert input_fold_table_path(lookup) is None
    (run / "cv_folds.parquet").write_bytes(b"")
    assert input_fold_table_path(lookup) == run / "cv_folds.parquet"
    assert input_fold_table_path({}) is None


@pytest.mark.parametrize(("sigma", "radius"), [(0.1, 0), (1.0, 4), (2.0, 8), (2.6, 10)])
def test_the_gaussian_radius_is_the_one_scipy_reads(sigma: float, radius: int) -> None:
    assert gaussian_radius(sigma, 4.0) == radius


def test_pooled_class_scores_give_the_kappa_of_the_rows() -> None:
    rng = np.random.default_rng(4)
    labels = [3, 5, 8]
    truth = rng.integers(0, 3, size=500).astype(np.intp)
    predicted = np.where(
        rng.random(500) < 0.6, truth, rng.integers(0, 3, size=500)
    ).astype(np.intp)

    pooled = pooled_class_scores(truth, predicted, labels, None)

    rows = classification_scores(
        np.asarray(labels)[truth], np.asarray(labels)[predicted], classes=labels
    )
    assert pooled["kappa"] == rows["kappa"]
    assert 0.0 < pooled["kappa"] < 1.0


def test_pooled_class_scores_of_one_shared_class_have_no_kappa() -> None:
    truth = np.zeros(4, dtype=np.intp)

    assert np.isnan(pooled_class_scores(truth, truth, [3, 5], None)["kappa"])


# --- A head of a multi-head classifier ---


def _two_kinds_of_row() -> pd.DataFrame:
    """Two pair rows that score ``attack`` and two self rows that score ``groom``."""
    return pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "group": "alpha-train",
            "sequence": "a1",
            "id1": [0, 0, 0, 0],
            "id2": [1, 1, -1, -1],
            "perspective": [0, 0, -1, -1],
            "category": "alpha",
            "prob_attack": [0.9, 0.2, np.nan, np.nan],
            "prob_groom": [np.nan, np.nan, 0.7, 0.1],
        }
    )


def test_the_rows_of_a_head_are_the_rows_that_hold_its_probability() -> None:
    table = _two_kinds_of_row()

    pair = head_rows(table, "attack", "category", None, feature="clf")
    own = head_rows(table, "groom", "category", None, feature="clf")

    assert pair["frame"].tolist() == [0, 1]
    assert own["frame"].tolist() == [2, 3]
    assert own.index.tolist() == [2, 3]
    assert list(pair.columns) == list(table.columns)


def test_a_head_category_keeps_the_rows_of_that_category_only() -> None:
    table = _two_kinds_of_row()

    other = head_rows(table, "attack", "category", "beta", feature="clf")
    same = head_rows(table, "attack", "category", "alpha", feature="clf")
    unfiltered = head_rows(
        table.drop(columns="category"), "attack", "category", None, feature="clf"
    )

    assert other.empty
    assert list(other.columns) == list(table.columns)
    assert same["frame"].tolist() == [0, 1]
    assert unfiltered["frame"].tolist() == [0, 1]


def test_a_table_without_the_probability_of_the_head_is_refused_naming_its_columns() -> (
    None
):
    table = _two_kinds_of_row().drop(columns="prob_attack")

    with pytest.raises(ValueError, match=r"^\[clf\] .*head 'attack'.*'prob_groom'"):
        head_rows(table, "attack", "category", None, feature="clf")


def test_a_head_category_on_a_table_without_a_category_is_refused() -> None:
    table = _two_kinds_of_row().drop(columns="category")

    with pytest.raises(
        ValueError, match=r"^\[clf\] .*head_category 'alpha'.*'category'"
    ):
        head_rows(table, "attack", "category", "alpha", feature="clf")


def test_a_category_that_changes_within_a_table_is_refused_naming_its_values() -> None:
    table = _two_kinds_of_row().assign(category=["alpha", "alpha", "beta", "beta"])

    with pytest.raises(ValueError, match=r"^\[clf\] .*'category'.*'alpha'.*'beta'"):
        head_rows(table, "attack", "category", None, feature="clf")


def test_the_probabilities_of_a_head_are_those_of_class_zero_and_class_one() -> None:
    table = head_rows(_two_kinds_of_row(), "attack", "category", None, feature="clf")

    probabilities = head_probabilities(table, "attack")

    assert probabilities.shape == (2, 2)
    assert probabilities[:, 1].tolist() == [0.9, 0.2]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_a_fold_table_gives_the_category_of_each_entry(tmp_path: Path) -> None:
    path = tmp_path / "cv_folds.parquet"
    pd.DataFrame(
        {
            "group": ["alpha-train", "beta-train"],
            "sequence": ["a1", "b1"],
            "fold": [0, 1],
            "category": ["alpha", "beta"],
            "n_rows": [40, 40],
        }
    ).to_parquet(path)

    assert fold_table_categories(path) == {
        ("alpha-train", "a1"): "alpha",
        ("beta-train", "b1"): "beta",
    }


def test_a_fold_table_without_a_category_is_refused_naming_the_column(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cv_folds.parquet"
    pd.DataFrame({"group": ["g"], "sequence": ["s"], "fold": [0]}).to_parquet(path)

    with pytest.raises(ValueError, match=r"cv_folds\.parquet.*no 'category' column"):
        fold_table_categories(path)


# --- The columns of a member's outputs ---


def _output(root: Path, entry: tuple[str, str], columns: list[str], rows: int) -> Path:
    """A parquet output of *entry* with *rows* rows of the named columns."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{entry[0]}__{entry[1]}.parquet"
    pd.DataFrame({name: np.zeros(rows) for name in columns}).to_parquet(path)
    return path


def test_the_columns_of_a_member_are_those_of_its_outputs(tmp_path: Path) -> None:
    first = ["frame", "prob_attack", "category"]
    second = ["frame", "prob_attack", "prob_groom"]
    lookups: list[DependencyLookup] = [
        {
            ("g", "a"): _output(tmp_path / "m0", ("g", "a"), first, 3),
            ("g", "b"): _output(tmp_path / "m0", ("g", "b"), first, 2),
        },
        {("g", "a"): _output(tmp_path / "m1", ("g", "a"), second, 3)},
    ]

    sets = member_column_sets(lookups, feature="ens")

    assert sets == [frozenset(first), frozenset(second)]


def test_an_output_without_rows_is_skipped_and_the_others_give_the_columns(
    tmp_path: Path,
) -> None:
    columns = ["frame", "prob_attack"]
    lookup: DependencyLookup = {
        ("g", "a"): _output(tmp_path, ("g", "a"), ["frame"], 0),
        ("g", "b"): _output(tmp_path, ("g", "b"), columns, 4),
    }

    assert member_column_sets([lookup], feature="ens") == [frozenset(columns)]


def test_a_member_with_no_output_that_has_rows_has_no_columns(tmp_path: Path) -> None:
    empty: DependencyLookup = {("g", "a"): _output(tmp_path, ("g", "a"), ["frame"], 0)}

    assert member_column_sets([empty, {}], feature="ens") == [frozenset(), frozenset()]


def test_outputs_with_rows_that_differ_are_refused_naming_the_first_entry(
    tmp_path: Path,
) -> None:
    same = ["frame", "prob_attack"]
    steady: DependencyLookup = {
        ("g", "a"): _output(tmp_path / "m0", ("g", "a"), same, 2),
        ("g", "b"): _output(tmp_path / "m0", ("g", "b"), same, 2),
    }
    differing: DependencyLookup = {
        ("g", "c"): _output(tmp_path / "m1", ("g", "c"), ["frame", "other"], 2),
        ("g", "b"): _output(tmp_path / "m1", ("g", "b"), ["frame", "other"], 2),
        ("g", "a"): _output(tmp_path / "m1", ("g", "a"), same, 2),
    }

    with pytest.raises(
        ValueError, match=r"^\[ens\] input 1 .*g/b.*g/a.*one set of columns"
    ):
        _ = member_column_sets([steady, differing], feature="ens")


# --- The selection of a head ---


@pytest.mark.parametrize("feature", ["tune-threshold", "probability-ensemble"])
def test_a_head_category_without_a_head_is_refused_naming_the_step(
    feature: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^\[{feature}\] head_category 'alpha' is set and head is unset",
    ):
        refuse_head_selection(None, "alpha", 0, feature=feature)


@pytest.mark.parametrize("feature", ["tune-threshold", "probability-ensemble"])
def test_a_head_with_a_default_class_other_than_zero_is_refused_naming_the_step(
    feature: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^\[{feature}\] default_class 2 cannot go with head 'attack'",
    ):
        refuse_head_selection("attack", None, 2, feature=feature)


def test_the_selections_of_a_binary_head_and_of_no_head_pass() -> None:
    refuse_head_selection("attack", "alpha", 0, feature="clf")
    refuse_head_selection("attack", None, None, feature="clf")
    refuse_head_selection(None, None, 3, feature="clf")


# --- Out-of-fold rows ---


def _out_of_fold_table(
    entry: tuple[str, str], probs: list[list[float]]
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "frame": np.arange(len(probs)),
            "id": 0,
            "group": entry[0],
            "sequence": entry[1],
        }
    )
    values = _probs(*probs)
    for column in range(values.shape[1]):
        table[f"prob_{column}"] = values[:, column]
    return table


def _refuse_columns(columns: list[object]) -> NoReturn:
    msg = f"no class columns in {columns}"
    raise ValueError(msg)


def test_the_out_of_fold_rows_pool_in_entry_order_whatever_order_entries_stream_in(
    tmp_path: Path,
) -> None:
    first, second, outside = ("g", "a"), ("g", "b"), ("g", "z")
    tables = {
        first: _out_of_fold_table(first, [[0.9, 0.1], [0.2, 0.8]]),
        second: _out_of_fold_table(second, [[0.6, 0.4], [np.nan, np.nan]]),
        outside: _out_of_fold_table(outside, [[0.5, 0.5]]),
    }
    label_files: DependencyLookup = {
        entry: write_sparse_labels(
            tmp_path / f"{entry[1]}.npz",
            [(frame, 0, -1, frame % 2) for frame in range(len(table))],
        )
        for entry, table in tables.items()
    }
    folds = FoldLookup.by_entry({first: 0, second: 1})
    fit_inputs = FoldFitInputs(None, None, folds, label_files, controls_in_play=False)

    def collect(
        order: list[tuple[str, str]], *, finite_only: bool
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], int]:
        items = [(f"{g}__{s}", tables[(g, s)]) for g, s in order]
        rows = collect_out_of_fold_rows(
            "calibrate-probabilities",
            InputStream(lambda: iter(items), n_entries=len(items)),
            folds,
            fit_inputs,
            GroundTruthLabelsSource(),
            refuse_columns=_refuse_columns,
            consequence="Fewer entries.",
            finite_only=finite_only,
        )
        return rows.probabilities, rows.fold, rows.n_entries

    forward = collect([first, second, outside], finite_only=False)
    backward = collect([outside, second, first], finite_only=False)
    np.testing.assert_array_equal(forward[0], backward[0])
    assert forward[1].tolist() == [0, 0, 1, 1]
    assert forward[2] == 2
    assert np.isnan(forward[0]).any()
    assert np.isfinite(collect([second, first], finite_only=True)[0]).all()
