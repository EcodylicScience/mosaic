"""``probability-ensemble``: averaging and blending the probabilities of classifier runs.

The step reads classifier runs through ``inputs``, so these tests build the merged
table that the engine would hand it, from real parquet files and the engine's own
merge. The torch-free parts of a recipe that fits it end to end are in
``test_probability_ensemble_pipeline.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.probability_ensemble import (
    MAX_GRID_POINTS,
    ProbabilityEnsembleFeature,
    member_probability_column,
    simplex_grid,
)
from mosaic.behavior.feature_library.classifier_common import (
    THRESHOLDS_FILE,
    predicted_labels,
    probability_classes,
)
from mosaic.core.evaluation import classification_scores
from mosaic.core.pipeline.column_contract import param_values
from mosaic.core.pipeline.fit_scope import reported_fit_entries
from mosaic.core.pipeline.graph import ColumnSet
from mosaic.core.pipeline.graph.columns import output_columns
from mosaic.core.pipeline.loading import load_entry_data
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    ParquetLoadSpec,
    Result,
    path_lookup,
)
from tests.helpers import (
    Event,
    write_multi_label_labels,
    write_sparse_labels,
    write_tuned_run,
)

GROUP = "g"
CLASSES = [0, 1, 2]
Entry = tuple[str, str]


def _inputs(members: int) -> ProbabilityEnsembleFeature.Inputs:
    return ProbabilityEnsembleFeature.Inputs(
        tuple(
            Result(feature="classifier", run_id=f"0.1-{position:010d}")
            for position in range(members)
        )
    )


def _feature(members: int = 2, **params: object) -> ProbabilityEnsembleFeature:
    return ProbabilityEnsembleFeature(
        _inputs(members), params={"default_class": 0, **params}
    )


def _member(
    probs: npt.NDArray[np.float64],
    *,
    sequence: str = "s0",
    classes: Sequence[int] = CLASSES,
) -> pd.DataFrame:
    """One classifier's output for one entry: identity, ``prob_<class>``, ``predicted_label``."""
    table = pd.DataFrame(
        {
            "frame": np.arange(len(probs)),
            "id": 0,
            "group": GROUP,
            "sequence": sequence,
        }
    )
    for column, label in enumerate(classes):
        table[f"prob_{label}"] = probs[:, column]
    table["predicted_label"] = np.asarray(classes)[np.argmax(probs, axis=1)]
    return table


def _merged(members: Sequence[pd.DataFrame], directory: Path) -> pd.DataFrame:
    """The tables of *members* merged as the engine merges the inputs of a step."""
    directory.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[Path, ParquetLoadSpec]] = []
    for position, table in enumerate(members):
        path = directory / f"{position}.parquet"
        table.to_parquet(path)
        specs.append((path, ParquetLoadSpec()))
    merged = load_entry_data(list(specs))
    assert merged is not None
    return merged


def _unread() -> Iterator[tuple[str, pd.DataFrame]]:
    raise AssertionError("the stream was read")


_UNREAD = InputStream(_unread, n_entries=0)


def _probs(*rows: list[float]) -> npt.NDArray[np.float64]:
    return np.array(rows, dtype=np.float64)


def _fitted(
    feature: ProbabilityEnsembleFeature, tmp_path: Path
) -> ProbabilityEnsembleFeature:
    """Fit *feature* where it reads no stream, so that apply has its weights."""
    assert not feature.load_state(tmp_path / "run", {}, {})
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    return feature


# --- Column names ---------------------------------------------------------------


def test_the_columns_of_a_merge_are_the_ones_the_helper_names(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    members = [_member(rng.dirichlet(np.ones(3), size=6)) for _ in range(3)]

    merged = _merged(members, tmp_path)

    assert probability_classes(merged.columns) == CLASSES
    for position in range(3):
        for label in CLASSES:
            assert member_probability_column(label, position) in merged.columns
    # A later member also contributes a label column, which the step does not read.
    assert "predicted_label__2" in merged.columns


def test_a_table_without_probabilities_is_refused(tmp_path: Path) -> None:
    feature = _fitted(_feature(2), tmp_path)

    with pytest.raises(ValueError, match="no prob_<class> columns"):
        feature.apply(pd.DataFrame({"frame": [0, 1], "X": [0.0, 1.0]}))


# --- Apply ----------------------------------------------------------------------


def test_uniform_weights_average_the_members_and_keep_the_identity(
    tmp_path: Path,
) -> None:
    first = _probs([0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.5, 0.4, 0.1])
    second = _probs([0.2, 0.7, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8])
    merged = _merged([_member(first), _member(second)], tmp_path / "in")
    feature = _fitted(_feature(2), tmp_path)

    result = feature.apply(merged)

    assert list(result.columns) == [
        "frame",
        "group",
        "id",
        "sequence",
        "prob_0",
        "prob_1",
        "prob_2",
        "predicted_label",
    ]
    mean = (first + second) / 2
    np.testing.assert_allclose(result[["prob_0", "prob_1", "prob_2"]].to_numpy(), mean)
    assert result["predicted_label"].tolist() == [1, 2, 2]


def test_listed_weights_are_scaled_to_sum_to_one(tmp_path: Path) -> None:
    first = _probs([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    second = _probs([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    merged = _merged([_member(first), _member(second)], tmp_path / "in")
    feature = _fitted(_feature(2, weights=[3.0, 1.0]), tmp_path)

    result = feature.apply(merged)

    np.testing.assert_allclose(result["prob_0"].to_numpy(), [0.75, 0.0])
    np.testing.assert_allclose(result["prob_2"].to_numpy(), [0.25, 0.25])


def test_a_member_without_weight_decides_no_row_whatever_it_holds(
    tmp_path: Path,
) -> None:
    first = _probs([0.7, 0.2, 0.1], [0.1, 0.8, 0.1])
    second = _probs([np.nan, np.nan, np.nan], [0.3, 0.3, 0.4])
    merged = _merged([_member(first), _member(second)], tmp_path / "in")
    feature = _fitted(_feature(2, weights=[1.0, 0.0]), tmp_path)

    result = feature.apply(merged)

    assert result["predicted_label"].tolist() == [0, 1]
    np.testing.assert_allclose(result[["prob_0", "prob_1", "prob_2"]].to_numpy(), first)


def test_a_row_a_member_has_no_probabilities_for_takes_the_default_class(
    tmp_path: Path,
) -> None:
    first = _probs([0.7, 0.2, 0.1], [0.1, 0.8, 0.1])
    second = _probs([0.6, 0.3, 0.1], [np.nan, np.nan, np.nan])
    merged = _merged([_member(first), _member(second)], tmp_path / "in")
    feature = _fitted(_feature(2, default_class=2), tmp_path)

    result = feature.apply(merged)

    assert result["predicted_label"].tolist() == [0, 2]
    assert result["prob_0"].isna().tolist() == [False, True]


def test_a_decision_threshold_leaves_a_row_no_class_clears_at_the_default_class(
    tmp_path: Path,
) -> None:
    first = _probs([0.4, 0.3, 0.3], [0.1, 0.8, 0.1])
    merged = _merged([_member(first), _member(first)], tmp_path / "in")
    feature = _fitted(_feature(2, default_class=2, decision_threshold=0.5), tmp_path)

    assert feature.apply(merged)["predicted_label"].tolist() == [2, 1]


def test_members_that_write_other_classes_are_refused(tmp_path: Path) -> None:
    first = _probs([0.6, 0.3, 0.1], [0.2, 0.2, 0.6])
    second = _probs([0.7, 0.3], [0.4, 0.6])
    merged = _merged([_member(first), _member(second, classes=[0, 1])], tmp_path / "in")
    feature = _fitted(_feature(2), tmp_path)

    with pytest.raises(ValueError, match=r"member 1 \(prob_2__1\)"):
        feature.apply(merged)


# --- Parameters -----------------------------------------------------------------


def test_listed_weights_name_every_input() -> None:
    with pytest.raises(ValueError, match="lists 3 weights and the step has 2 inputs"):
        _feature(2, weights=[1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([], "lists no weight"),
        ([1.0, -0.5], "finite and not negative"),
        ([1.0, math.inf], "finite and not negative"),
        ([0.0, 0.0], "not all be 0"),
    ],
)
def test_listed_weights_are_finite_non_negative_and_not_all_zero(
    weights: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _feature(max(len(weights), 1), weights=weights)


def test_only_fit_takes_labels_score_classes_and_a_grid_step() -> None:
    with pytest.raises(ValueError, match="labels is required with weights fit"):
        _feature(2, weights="fit")
    labels = {"kind": "behavior"}
    for name, value in (
        ("labels", labels),
        ("score_classes", [0, 1]),
        ("grid_step", 0.1),
    ):
        with pytest.raises(ValueError, match=f"{name} only apply with weights fit"):
            _feature(2, **{name: value})


def test_no_mode_hashes_the_scope_and_only_a_fit_fits() -> None:
    fit = _feature(2, weights="fit", labels={"kind": "behavior"})

    assert ProbabilityEnsembleFeature.scope_dependent is False
    assert ProbabilityEnsembleFeature.fit_set_pinned_by == "inputs"
    assert _feature(2).scope_dependent is False
    assert _feature(2, weights=[1.0, 2.0]).scope_dependent is False
    assert fit.scope_dependent is False
    assert fit.fits is True
    assert _feature(2).fits is False
    assert _feature(2, weights=[1.0, 2.0]).fits is False


# --- The weight grid ------------------------------------------------------------


def test_the_grid_splits_the_units_in_lexicographic_order() -> None:
    grid = list(simplex_grid(3, 4))

    assert len(grid) == math.comb(4 + 2, 2)
    assert all(sum(point) == 4 for point in grid)
    assert grid == sorted(grid)
    assert grid[0] == (0, 0, 4) and grid[-1] == (4, 0, 0)
    assert list(simplex_grid(1, 5)) == [(5,)]


def test_a_grid_over_the_limit_is_refused_before_the_stream_is_read() -> None:
    feature = _feature(6, weights="fit", labels={"kind": "behavior"}, grid_step=0.01)

    with pytest.raises(ValueError, match=rf"over the limit of {MAX_GRID_POINTS:,}"):
        feature.fit(_UNREAD)


def test_a_grid_step_must_divide_one() -> None:
    feature = _feature(2, weights="fit", labels={"kind": "behavior"}, grid_step=0.3)

    with pytest.raises(ValueError, match="grid_step 0.3 does not divide 1"):
        feature.fit(_UNREAD)


# --- Fold tables ----------------------------------------------------------------

TRAIN: list[Entry] = [(GROUP, f"s{i}") for i in range(4)]


def _fold_table(
    folds: dict[Entry, int], *, scale: int = 1, extra: dict[str, int] | None = None
) -> pd.DataFrame:
    """A ``cv_folds.parquet``, with the counts of a classifier that counts *scale* per row."""
    return pd.DataFrame(
        [
            {
                "group": group,
                "sequence": sequence,
                "fold": fold,
                "n_rows": 10 * scale,
                "rows_0": 4 * scale,
                "rows_1": 6 * scale,
                **(extra or {}),
            }
            for (group, sequence), fold in sorted(folds.items())
        ]
    )


def _run(
    root: Path, name: str, table: pd.DataFrame | None, entries: Sequence[Entry] = TRAIN
) -> DependencyLookup:
    """A classifier's run root: one output per entry, and its fold table if it has one."""
    run = root / name
    run.mkdir(parents=True)
    lookup: DependencyLookup = {}
    for group, sequence in entries:
        output = run / f"{group}__{sequence}.parquet"
        output.write_bytes(b"")
        lookup[(group, sequence)] = output
    if table is not None:
        table.to_parquet(run / "cv_folds.parquet")
    return lookup


FOLDS: dict[Entry, int] = {entry: index % 2 for index, entry in enumerate(TRAIN)}


def _ensemble_run(
    root: Path, name: str, lookups: Sequence[DependencyLookup], **params: object
) -> tuple[Path, DependencyLookup]:
    """Run the ensemble over *lookups* and return its run root and output lookup."""
    feature = _feature(len(lookups), **params)
    run = root / name
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}
    assert not feature.load_state(run, {}, dependency_lookups)
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    feature.save_state(run)
    output = run / f"{GROUP}__s0.parquet"
    output.write_bytes(b"")
    return run, {(GROUP, "s0"): output}


def test_members_without_a_fold_table_leave_the_blend_without_one(
    tmp_path: Path,
) -> None:
    lookups = [_run(tmp_path, "a", None), _run(tmp_path, "b", None)]

    run, _ = _ensemble_run(tmp_path, "blend", lookups)

    assert not (run / "cv_folds.parquet").exists()
    assert (run / "ensemble.json").exists()


def test_members_that_deal_one_set_of_folds_pass_the_fold_table_on(
    tmp_path: Path,
) -> None:
    # One member counts sampled rows and the other labeled frames, so the count
    # columns differ and only the folds are compared.
    lookups = [
        _run(tmp_path, "a", _fold_table(FOLDS)),
        _run(tmp_path, "b", _fold_table(FOLDS, scale=250, extra={"rows_2": 3})),
    ]

    run, _ = _ensemble_run(tmp_path, "blend", lookups)

    table = pd.read_parquet(run / "cv_folds.parquet")
    assert list(table.columns) == ["group", "sequence", "fold"]
    assert dict(zip(zip(table["group"], table["sequence"]), table["fold"])) == FOLDS


def test_fitted_weights_refuse_members_of_which_some_have_a_fold_table(
    tmp_path: Path,
) -> None:
    lookups = [_run(tmp_path, "a", _fold_table(FOLDS)), _run(tmp_path, "b", None)]
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}

    with pytest.raises(
        ValueError, match="inputs 1 write no cv_folds.parquet and the others do"
    ):
        feature.load_state(tmp_path / "blend", {}, dependency_lookups)


def test_fitted_weights_refuse_members_that_deal_different_folds(
    tmp_path: Path,
) -> None:
    other = {entry: 1 - fold for entry, fold in FOLDS.items()} | {TRAIN[0]: 5}
    lookups = [
        _run(tmp_path, "a", _fold_table(FOLDS)),
        _run(tmp_path, "b", _fold_table(other)),
    ]
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}

    with pytest.raises(ValueError, match="input 1 deals its cross-validation folds"):
        feature.load_state(tmp_path / "blend", {}, dependency_lookups)


BLOCKS: dict[tuple[Entry, int], tuple[int, int, int]] = {
    (TRAIN[0], 0): (0, 50, 1),
    (TRAIN[0], 1): (50, 100, 0),
    (TRAIN[1], 0): (10, 60, 0),
    (TRAIN[1], 1): (60, 110, 1),
}
"""The blocks of two entries as ``(start, stop, fold)``, which a block run's fold table lists."""


def _block_table(
    blocks: dict[tuple[Entry, int], tuple[int, int, int]],
    *,
    scale: int = 1,
) -> pd.DataFrame:
    """A ``cv_folds.parquet`` by block, with the counts of a classifier that counts *scale* per row."""
    return pd.DataFrame(
        [
            {
                "group": group,
                "sequence": sequence,
                "block": block,
                "start": start,
                "stop": stop,
                "fold": fold,
                "n_rows": 10 * scale,
                "rows_0": 4 * scale,
                "rows_1": 6 * scale,
            }
            for ((group, sequence), block), (start, stop, fold) in sorted(
                blocks.items()
            )
        ]
    )


def test_members_that_cut_and_deal_the_same_blocks_pass_the_fold_table_on(
    tmp_path: Path,
) -> None:
    """The count columns differ, as an ``xgboost`` run's sampled rows and a network's labeled frames do."""
    lookups = [
        _run(tmp_path, "a", _block_table(BLOCKS), entries=TRAIN[:2]),
        _run(tmp_path, "b", _block_table(BLOCKS, scale=250), entries=TRAIN[:2]),
    ]

    run, _ = _ensemble_run(tmp_path, "blend", lookups)

    table = pd.read_parquet(run / "cv_folds.parquet")
    assert list(table.columns) == ["group", "sequence", "fold", "start", "stop"]
    assert table[["start", "stop", "fold"]].values.tolist() == [
        [0, 50, 1],
        [50, 100, 0],
        [10, 60, 0],
        [60, 110, 1],
    ]


@pytest.mark.parametrize(
    "other",
    [
        {**BLOCKS, (TRAIN[0], 1): (50, 99, 0)},
        {**BLOCKS, (TRAIN[1], 0): (11, 60, 0)},
        {**BLOCKS, (TRAIN[0], 0): (0, 50, 0)},
    ],
    ids=["stop", "start", "fold"],
)
def test_fitted_weights_refuse_members_that_cut_or_deal_their_blocks_differently(
    tmp_path: Path, other: dict[tuple[Entry, int], tuple[int, int, int]]
) -> None:
    lookups = [
        _run(tmp_path, "a", _block_table(BLOCKS), entries=TRAIN[:2]),
        _run(tmp_path, "b", _block_table(other), entries=TRAIN[:2]),
    ]
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}

    with pytest.raises(ValueError, match="input 1 deals its cross-validation folds"):
        feature.load_state(tmp_path / "blend", {}, dependency_lookups)


def test_a_member_by_block_and_a_member_by_sequence_are_not_pooled(
    tmp_path: Path,
) -> None:
    by_sequence = {TRAIN[0]: 0, TRAIN[1]: 1}
    lookups = [
        _run(tmp_path, "a", _block_table(BLOCKS), entries=TRAIN[:2]),
        _run(tmp_path, "b", _fold_table(by_sequence), entries=TRAIN[:2]),
    ]
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}

    with pytest.raises(ValueError, match="input 1 deals its cross-validation folds"):
        feature.load_state(tmp_path / "blend", {}, dependency_lookups)

    run, _ = _ensemble_run(tmp_path, "average", lookups)
    assert not (run / "cv_folds.parquet").exists()


def test_fitted_weights_say_so_when_an_input_resolved_no_output(
    tmp_path: Path,
) -> None:
    """An empty member lookup is not a member that writes no fold table."""
    lookups = [_run(tmp_path, "a", _fold_table(FOLDS)), {}]
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    dependency_lookups = {f"_input_{i}": lookup for i, lookup in enumerate(lookups)}

    with pytest.raises(ValueError, match="inputs 1 resolved no output entry"):
        feature.load_state(tmp_path / "blend", {}, dependency_lookups)


@pytest.mark.parametrize("weights", ["uniform", [3.0, 1.0]])
def test_fixed_weights_average_members_of_which_some_have_a_fold_table(
    tmp_path: Path, weights: str | list[float]
) -> None:
    """Fixed weights need no fold table, so mixed members are averaged without one."""
    lookups = [_run(tmp_path, "a", _fold_table(FOLDS)), _run(tmp_path, "b", None)]

    run, _ = _ensemble_run(tmp_path, "blend", lookups, weights=weights)

    assert (run / "ensemble.json").exists()
    assert not (run / "cv_folds.parquet").exists()


def test_fixed_weights_average_members_that_deal_different_folds(
    tmp_path: Path,
) -> None:
    other = {entry: 1 - fold for entry, fold in FOLDS.items()} | {TRAIN[0]: 5}
    lookups = [
        _run(tmp_path, "a", _fold_table(FOLDS)),
        _run(tmp_path, "b", _fold_table(other)),
    ]

    run, _ = _ensemble_run(tmp_path, "blend", lookups)

    assert (run / "ensemble.json").exists()
    assert not (run / "cv_folds.parquet").exists()


def test_fixed_weights_over_an_input_that_resolved_no_output_fit_nothing(
    tmp_path: Path,
) -> None:
    lookups = [_run(tmp_path, "a", _fold_table(FOLDS)), {}]

    run, _ = _ensemble_run(tmp_path, "blend", lookups)

    assert (run / "ensemble.json").exists()
    assert not (run / "cv_folds.parquet").exists()


def test_an_ensemble_of_ensembles_finds_the_fold_table_where_a_classifier_has_it(
    tmp_path: Path,
) -> None:
    first = [
        _run(tmp_path, "a", _fold_table(FOLDS)),
        _run(tmp_path, "b", _fold_table(FOLDS)),
    ]
    second = [
        _run(tmp_path, "c", _fold_table(FOLDS)),
        _run(tmp_path, "d", _fold_table(FOLDS)),
    ]
    _, average_one = _ensemble_run(tmp_path, "average-one", first)
    _, average_two = _ensemble_run(tmp_path, "average-two", second)

    run, _ = _ensemble_run(tmp_path, "blend", [average_one, average_two])

    table = pd.read_parquet(run / "cv_folds.parquet")
    assert dict(zip(zip(table["group"], table["sequence"]), table["fold"])) == FOLDS


def test_a_cached_run_gives_its_weights_back_without_a_fit(tmp_path: Path) -> None:
    lookups = [_run(tmp_path, "a", None), _run(tmp_path, "b", None)]
    run, _ = _ensemble_run(tmp_path, "blend", lookups, weights=[3.0, 1.0])
    first = _probs([1.0, 0.0, 0.0])
    second = _probs([0.0, 0.0, 1.0])
    merged = _merged([_member(first), _member(second)], tmp_path / "in")

    again = _feature(2, weights=[3.0, 1.0])
    assert again.load_state(run, {}, {})

    np.testing.assert_allclose(again.apply(merged)["prob_0"].to_numpy(), [0.75])
    assert json.loads((run / "ensemble_report.json").read_text())["weights_used"] == [
        0.75,
        0.25,
    ]


# --- Fitted weights -------------------------------------------------------------

FRAMES = 40
EPSILON = 1e-12


def _truth(sequence: int) -> npt.NDArray[np.int64]:
    """The labels of an entry: the classes in turn, in runs of three frames."""
    return np.asarray(
        [CLASSES[(frame // 3 + sequence) % 3] for frame in range(FRAMES)],
        dtype=np.int64,
    )


def _members_for(
    sequence: int, *, accuracy: tuple[float, float], seed: int
) -> list[pd.DataFrame]:
    """Two members that name the true class with the given accuracies, else another."""
    rng = np.random.default_rng(seed + sequence)
    truth = _truth(sequence)
    members: list[pd.DataFrame] = []
    for hit in accuracy:
        probs = rng.dirichlet(np.ones(3), size=FRAMES) * 0.5
        wrong = rng.random(FRAMES) >= hit
        named = np.where(wrong, (truth + rng.integers(1, 3, FRAMES)) % 3, truth)
        probs[np.arange(FRAMES), named] += 0.5
        members.append(_member(probs, sequence=f"s{sequence}"))
    return members


class _Study:
    """Train entries with labels and members, a fold table, and the lookups of a fit."""

    def __init__(self, root: Path, *, entries: int = 4, seed: int = 3) -> None:
        self.root = root
        self.tables: dict[Entry, pd.DataFrame] = {}
        self.files: DependencyLookup = {}
        for sequence in range(entries):
            entry = (GROUP, f"s{sequence}")
            members = _members_for(sequence, accuracy=(0.75, 0.6), seed=seed)
            self.tables[entry] = _merged(members, root / "merged" / entry[1])
            events: list[Event] = [
                (frame, 0, -1, int(label))
                for frame, label in enumerate(_truth(sequence))
            ]
            self.files[entry] = write_sparse_labels(
                root / "labels" / f"{entry[1]}.npz", events
            )
        self.folds = {entry: index % 2 for index, entry in enumerate(self.tables)}

    def lookups(self, fold_table: bool = True) -> dict[str, DependencyLookup]:
        table = _fold_table(self.folds) if fold_table else None
        entries = list(self.tables)
        return {
            "_input_0": _run(self.root, "member-0", table, entries),
            "_input_1": _run(self.root, "member-1", table, entries),
            "labels": self.files,
        }

    def stream(self, order: Sequence[Entry] | None = None) -> InputStream:
        keys = list(self.tables) if order is None else list(order)
        items = [(f"{g}__{s}", self.tables[(g, s)]) for g, s in keys]
        return InputStream(lambda: iter(items), n_entries=len(items))


def _fit_feature(
    study: _Study, **params: object
) -> tuple[ProbabilityEnsembleFeature, Path]:
    feature = _feature(
        2, weights="fit", labels={"kind": "behavior"}, score_classes=[0, 1, 2], **params
    )
    run = study.root / "fit-run"
    assert not feature.load_state(run, {}, study.lookups())
    return feature, run


def _oracle(study: _Study, grid_step: float = 0.05) -> tuple[list[float], float]:
    """The weights that a brute-force search over the grid scores highest."""
    truth = np.concatenate([_truth(i) for i in range(len(study.tables))])
    stacked = np.stack(
        [
            np.concatenate(
                [
                    study.tables[(GROUP, f"s{i}")][
                        [member_probability_column(c, position) for c in CLASSES]
                    ].to_numpy()
                    for i in range(len(study.tables))
                ]
            )
            for position in range(2)
        ]
    )
    parts = round(1 / grid_step)
    best, best_score = [0.0, 1.0], -1.0
    for units in simplex_grid(2, parts):
        weights = np.asarray(units) / parts
        predicted = np.asarray(CLASSES)[
            np.argmax(np.tensordot(weights, stacked, 1), axis=1)
        ]
        value = classification_scores(
            truth, predicted, classes=CLASSES, average_over=CLASSES
        )["macro_f1"]
        if value > best_score + EPSILON:
            best, best_score = weights.tolist(), value
    return best, best_score


def test_the_fit_chooses_the_weights_a_brute_force_search_scores_highest(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    feature, run = _fit_feature(study)

    feature.fit(study.stream())
    feature.save_state(run)

    expected, expected_score = _oracle(study)
    report = json.loads((run / "ensemble_report.json").read_text())
    np.testing.assert_allclose(report["weights_used"], expected)
    assert report["objective"] == pytest.approx(expected_score)
    assert report["objective"] >= max(report["member_objectives"])
    assert report["n_entries"] == 4 and report["n_frames"] == 4 * FRAMES
    assert 0.0 < report["weights_used"][0] < 1.0


def test_a_tie_between_weights_goes_to_the_first_in_the_grid(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    for entry, table in study.tables.items():
        copy = table.copy()
        for label in CLASSES:
            copy[member_probability_column(label, 1)] = copy[
                member_probability_column(label, 0)
            ]
        study.tables[entry] = copy
    feature, _ = _fit_feature(study)

    feature.fit(study.stream())

    # Every weight vector blends two equal members into the same predictions.
    run = tmp_path / "tie"
    feature.save_state(run)
    report = json.loads((run / "ensemble_report.json").read_text())
    assert report["weights_used"] == [0.0, 1.0]


def test_the_weights_do_not_depend_on_the_order_entries_arrive_in(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    forward, forward_run = _fit_feature(study)
    forward.fit(study.stream())
    forward.save_state(forward_run)
    study.root = tmp_path / "second"
    study.root.mkdir()
    backward, backward_run = _fit_feature(study)
    backward.fit(study.stream(list(reversed(study.tables))))
    backward.save_state(backward_run)

    first = json.loads((forward_run / "ensemble_report.json").read_text())
    second = json.loads((backward_run / "ensemble_report.json").read_text())
    assert first["weights_used"] == second["weights_used"]


def test_entries_outside_the_fold_table_do_not_choose_the_weights(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    plain, plain_run = _fit_feature(study)
    plain.fit(study.stream())
    plain.save_state(plain_run)
    # A test entry whose members are wrong about everything, labeled all the same.
    test_entry = ("test", "t0")
    truth = np.zeros(FRAMES, dtype=np.int64)
    adversarial = [
        _member(np.tile([0.0, 1.0, 0.0], (FRAMES, 1)), sequence="t0"),
        _member(np.tile([0.0, 0.0, 1.0], (FRAMES, 1)), sequence="t0"),
    ]
    adversarial[0]["group"] = adversarial[1]["group"] = "test"
    study.tables[test_entry] = _merged(adversarial, tmp_path / "merged" / "t0")
    study.files[test_entry] = write_sparse_labels(
        tmp_path / "labels" / "t0.npz",
        [(frame, 0, -1, int(label)) for frame, label in enumerate(truth)],
    )
    study.root = tmp_path / "with-test"
    study.root.mkdir()
    wider, wider_run = _fit_feature(study)

    wider.fit(study.stream())
    wider.save_state(wider_run)

    first = json.loads((plain_run / "ensemble_report.json").read_text())
    second = json.loads((wider_run / "ensemble_report.json").read_text())
    assert first["weights_used"] == second["weights_used"]


def test_a_fit_over_members_without_fold_tables_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature(2, weights="fit", labels={"kind": "behavior"})
    assert not feature.load_state(tmp_path / "run", {}, study.lookups(fold_table=False))

    with pytest.raises(ValueError, match="no input writes cv_folds.parquet"):
        feature.fit(study.stream())


def test_a_fold_entry_that_is_not_in_the_scope_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature, _ = _fit_feature(study)
    kept = [entry for entry in study.tables if entry != (GROUP, "s3")]

    with pytest.raises(ValueError, match=r"1 entries of the members' folds.*g/s3"):
        feature.fit(study.stream(kept))


def _fit_over_blocks(
    study: _Study, name: str, blocks: dict[tuple[Entry, int], tuple[int, int, int]]
) -> dict[str, object]:
    """Fit the weights over members whose fold table is *blocks*, and read the report."""
    table = _block_table(blocks)
    entries = list(study.tables)
    lookups = {
        "_input_0": _run(study.root, f"{name}-member-0", table, entries),
        "_input_1": _run(study.root, f"{name}-member-1", table, entries),
        "labels": study.files,
    }
    feature = _feature(
        2, weights="fit", labels={"kind": "behavior"}, score_classes=[0, 1, 2]
    )
    run = study.root / name
    assert not feature.load_state(run, {}, lookups)
    feature.fit(study.stream())
    feature.save_state(run)
    return json.loads((run / "ensemble_report.json").read_text())


def test_fitted_weights_pool_the_rows_inside_the_blocks_and_no_others(
    tmp_path: Path,
) -> None:
    half = FRAMES // 2
    blocks = {
        (entry, 0): (0, half, index % 2)
        for index, entry in enumerate(_Study(tmp_path / "probe").tables)
    }
    clean = _Study(tmp_path / "clean")
    poisoned = _Study(tmp_path / "poisoned")
    for entry, table in poisoned.tables.items():
        copy = table.copy()
        # Past the block, the members are certain of the wrong class.
        for position in range(2):
            for column, label in enumerate(CLASSES):
                copy.loc[
                    copy["frame"] >= half, member_probability_column(label, position)
                ] = 1.0 if column == 0 else 0.0
        poisoned.tables[entry] = copy

    wanted = _fit_over_blocks(clean, "fit", blocks)
    got = _fit_over_blocks(poisoned, "fit", blocks)

    assert got["weights_used"] == wanted["weights_used"]
    assert got["objective"] == wanted["objective"]
    assert got["n_frames"] == 4 * half
    whole = _fit_over_blocks(
        _Study(tmp_path / "whole"),
        "fit",
        {(entry, 0): (0, FRAMES, 0) for entry in TRAIN},
    )
    assert whole["n_frames"] == 4 * FRAMES


# --- Label controls -------------------------------------------------------------


def _fit_report(study: _Study, **labels: object) -> dict[str, object]:
    feature = _feature(
        2,
        weights="fit",
        labels={"kind": "behavior", **labels},
        score_classes=[0, 1],
    )
    run = study.root / "fit-run"
    assert not feature.load_state(run, {}, study.lookups())
    feature.fit(study.stream())
    feature.save_state(run)
    report: dict[str, object] = json.loads((run / "ensemble_report.json").read_text())
    return report


def _rewrite_labels(study: _Study, relabel: dict[int, int | None]) -> None:
    """Rewrite the label files of *study*: a class to its target, or dropped."""
    for index, entry in enumerate(study.tables):
        events: list[Event] = [
            (frame, 0, -1, target)
            for frame, label in enumerate(_truth(index))
            if (target := relabel.get(int(label), int(label))) is not None
        ]
        study.files[entry] = write_sparse_labels(
            study.root / "relabeled" / f"{entry[1]}.npz", events
        )


@pytest.mark.parametrize(
    ("labels", "relabel"),
    [({"remap": {2: 1}}, {2: 1}), ({"mask": [2]}, {2: None})],
    ids=["remap", "mask"],
)
def test_the_fit_reads_the_labels_through_their_controls(
    tmp_path: Path, labels: dict[str, object], relabel: dict[int, int | None]
) -> None:
    controlled = _fit_report(_Study(tmp_path / "controlled"), **labels)
    rewritten = _Study(tmp_path / "rewritten")
    _rewrite_labels(rewritten, relabel)
    expected = _fit_report(rewritten)

    for key in ("weights_used", "objective", "n_frames"):
        assert controlled[key] == expected[key], key


def _members_without_class_two(study: _Study) -> _Study:
    """*study* with members that write no ``prob_2``, as members fitted with 2 masked."""
    for sequence, entry in enumerate(list(study.tables)):
        members = [
            member.drop(columns=["prob_2"])
            for member in _members_for(sequence, accuracy=(0.75, 0.6), seed=3)
        ]
        study.tables[entry] = _merged(members, study.root / "narrow" / entry[1])
    return study


def test_a_mask_on_the_members_and_not_here_is_refused_by_class(
    tmp_path: Path,
) -> None:
    study = _members_without_class_two(_Study(tmp_path))
    lookups = study.lookups()
    member = next(iter(path_lookup(lookups["_input_0"]).values())).parent
    (member / "params.json").write_text(
        json.dumps({"_params": {"labels": {"kind": "behavior", "mask": [2]}}})
    )
    feature = _feature(
        2, weights="fit", labels={"kind": "behavior"}, score_classes=[0, 1]
    )
    assert not feature.load_state(study.root / "fit-run", {}, lookups)

    with pytest.raises(ValueError, match=r"classes \[2\].*remap and mask"):
        feature.fit(study.stream())


def test_without_controls_members_missing_a_class_still_fit(tmp_path: Path) -> None:
    study = _members_without_class_two(_Study(tmp_path))

    report = _fit_report(study)

    assert report["n_frames"] == 4 * FRAMES


def test_a_fitted_blend_reports_the_entries_of_the_members_fold_table(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    kept = [(GROUP, "s3"), (GROUP, "s0"), (GROUP, "s2")]
    study.folds = {entry: study.folds[entry] for entry in kept}
    feature, _ = _fit_feature(study)

    assert reported_fit_entries(feature) == (
        (GROUP, "s0"),
        (GROUP, "s2"),
        (GROUP, "s3"),
    )


def test_a_blend_with_fixed_weights_reports_no_fit_entries(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature(2, weights=[3.0, 1.0])

    assert not feature.load_state(tmp_path / "run", {}, study.lookups())

    assert reported_fit_entries(feature) is None


def test_a_saved_blend_reports_no_fit_entries_after_a_load_that_asked_for_a_fit(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    lookups = study.lookups()
    params: dict[str, object] = {
        "weights": "fit",
        "labels": {"kind": "behavior"},
        "score_classes": [0, 1, 2],
    }
    feature = _feature(2, **params)
    run = tmp_path / "blend"
    assert not feature.load_state(run, {}, lookups)
    assert reported_fit_entries(feature) is not None
    feature.fit(study.stream())
    feature.save_state(run)
    again = _feature(2, **params)

    assert again.load_state(run, {}, lookups)

    assert reported_fit_entries(again) is None


# --- One head of a multi-head classifier ----------------------------------------

ALPHA_ENTRY: Entry = ("alpha-train", "a1")
ALPHA_OTHER: Entry = ("alpha-train", "a2")
BETA_ENTRY: Entry = ("beta-train", "b1")
HEAD_FRAMES = 40


def _head_table(
    entry: Entry,
    attack: Sequence[float] | npt.NDArray[np.float64],
    groom: Sequence[float] | npt.NDArray[np.float64] | None = None,
    *,
    category: str | None = "alpha",
) -> pd.DataFrame:
    """A multi-head output: pair rows that score ``attack``, self rows that score ``groom``."""
    frames = np.arange(len(attack))
    own = np.full(len(attack), np.nan) if groom is None else np.asarray(groom)
    pair = pd.DataFrame(
        {
            "frame": frames,
            "group": entry[0],
            "sequence": entry[1],
            "id1": 0,
            "id2": 1,
            "perspective": 0,
            "prob_attack": attack,
            "prob_groom": np.nan,
        }
    )
    single = pair.assign(id2=-1, perspective=-1, prob_attack=np.nan, prob_groom=own)
    table = pd.concat([pair, single], ignore_index=True)
    if category is not None:
        table["category"] = category
    return table


def _head_fold_table(categories: dict[Entry, str] | None) -> pd.DataFrame:
    """The fold table of a multi-head classifier: its folds, and each entry's category."""
    table = pd.DataFrame(
        [
            {"group": g, "sequence": s, "fold": index % 2, "n_rows": 10}
            for index, (g, s) in enumerate(sorted(categories or {}))
        ]
    )
    if categories is not None:
        table["category"] = [categories[(g, s)] for g, s in sorted(categories)]
    return table


def _head_run(
    root: Path,
    name: str,
    tables: dict[Entry, pd.DataFrame],
    folds: pd.DataFrame | None = None,
) -> DependencyLookup:
    """A member run that holds each of *tables* as the output of its entry."""
    run = root / name
    run.mkdir(parents=True)
    lookup: DependencyLookup = {}
    for (group, sequence), table in tables.items():
        output = run / f"{group}__{sequence}.parquet"
        table.to_parquet(output)
        lookup[(group, sequence)] = output
    if folds is not None:
        folds.to_parquet(run / "cv_folds.parquet")
    return lookup


def _head_lookups(
    root: Path, members: Sequence[pd.DataFrame], entry: Entry = ALPHA_ENTRY
) -> dict[str, DependencyLookup]:
    return {
        f"_input_{position}": _head_run(root, f"member-{position}", {entry: table})
        for position, table in enumerate(members)
    }


def _head_feature(members: int, **params: object) -> ProbabilityEnsembleFeature:
    return _feature(members, head="attack", **params)


def _head_apply(
    root: Path,
    members: Sequence[pd.DataFrame],
    entry: Entry = ALPHA_ENTRY,
    **params: object,
) -> pd.DataFrame:
    """The output of a step that reads the head ``attack`` of *members*, for one entry."""
    feature = _head_feature(len(members), **params)
    assert not feature.load_state(
        root / "run", {}, _head_lookups(root / "runs", members, entry)
    )
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    return feature.apply(_merged(members, root / "in"))


def _load_head(
    root: Path, members: Sequence[pd.DataFrame], **params: object
) -> ProbabilityEnsembleFeature:
    feature = _head_feature(len(members), **params)
    _ = feature.load_state(root / "run", {}, _head_lookups(root / "runs", members))
    return feature


def test_a_head_blends_the_probability_of_the_head_on_its_own_rows(
    tmp_path: Path,
) -> None:
    first = _head_table(ALPHA_ENTRY, [0.2, 0.8, 0.6], [0.5, 0.5, 0.5])
    second = _head_table(ALPHA_ENTRY, [0.4, 0.6, 0.0], [0.1, 0.1, 0.1])

    result = _head_apply(tmp_path, [first, second])

    assert result["frame"].tolist() == [0, 1, 2]
    assert result["perspective"].tolist() == [0, 0, 0]
    np.testing.assert_allclose(result["prob_1"].to_numpy(), [0.3, 0.7, 0.3])
    np.testing.assert_allclose(result["prob_0"].to_numpy(), [0.7, 0.3, 0.7])
    assert result["predicted_label"].tolist() == [0, 1, 0]
    assert list(result.columns) == [
        "frame",
        "group",
        "id1",
        "id2",
        "perspective",
        "sequence",
        "prob_0",
        "prob_1",
        "predicted_label",
        "category",
    ]
    assert set(result["category"]) == {"alpha"}


def test_the_self_rows_of_the_members_are_joined_and_blended(tmp_path: Path) -> None:
    first = _head_table(ALPHA_ENTRY, [0.2, 0.8], [0.9, 0.1])
    second = _head_table(ALPHA_ENTRY, [0.4, 0.6], [0.5, 0.3])
    feature = _feature(2, head="groom")
    assert not feature.load_state(
        tmp_path / "run", {}, _head_lookups(tmp_path / "runs", [first, second])
    )
    feature.fit(InputStream(lambda: iter(()), n_entries=0))

    result = feature.apply(_merged([first, second], tmp_path / "in"))

    assert result["id2"].tolist() == [-1, -1]
    assert result["perspective"].tolist() == [-1, -1]
    np.testing.assert_allclose(result["prob_1"].to_numpy(), [0.7, 0.2])


def test_a_row_that_only_some_members_leave_empty_is_a_row_of_the_head(
    tmp_path: Path,
) -> None:
    first = _head_table(ALPHA_ENTRY, [0.9, 0.8])
    second = _head_table(ALPHA_ENTRY, [np.nan, 0.6])

    result = _head_apply(tmp_path, [first, second], default_class=0)

    assert result["frame"].tolist() == [0, 1]
    assert np.isnan(result["prob_1"].iloc[0])
    assert result["predicted_label"].tolist() == [0, 1]
    np.testing.assert_allclose(result["prob_1"].iloc[1], 0.7)


def test_a_member_without_weight_does_not_make_a_row_a_row_of_the_head(
    tmp_path: Path,
) -> None:
    first = _head_table(ALPHA_ENTRY, [np.nan, 0.8])
    second = _head_table(ALPHA_ENTRY, [0.9, 0.6])

    result = _head_apply(tmp_path, [first, second], weights=[1.0, 0.0])

    assert result["frame"].tolist() == [1]
    np.testing.assert_allclose(result["prob_1"].to_numpy(), [0.8])


def test_a_head_category_keeps_the_rows_of_that_category(tmp_path: Path) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]

    kept = _head_apply(tmp_path / "kept", members, head_category="alpha")
    other = _head_apply(tmp_path / "other", members, head_category="beta")

    assert kept["frame"].tolist() == [0, 1]
    assert other.empty
    assert {"prob_0", "prob_1", "predicted_label"} <= set(other.columns)


def test_the_category_is_written_when_every_member_has_it_and_not_otherwise(
    tmp_path: Path,
) -> None:
    plain = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], category=None),
        _head_table(ALPHA_ENTRY, [0.4, 0.6], category=None),
    ]

    result = _head_apply(tmp_path, plain)

    assert "category" not in result.columns
    assert result["frame"].tolist() == [0, 1]


@pytest.mark.parametrize("first_has_it", [True, False])
def test_members_of_which_only_some_have_a_category_are_refused(
    tmp_path: Path, first_has_it: bool
) -> None:
    members = [
        _head_table(
            ALPHA_ENTRY, [0.2, 0.8], category="alpha" if first_has_it else None
        ),
        _head_table(
            ALPHA_ENTRY, [0.4, 0.6], category=None if first_has_it else "alpha"
        ),
    ]
    without = "1" if first_has_it else "0"

    with pytest.raises(
        ValueError,
        match=rf"^\[probability-ensemble\] .*'category'.*input {without}.*all or none",
    ):
        _ = _load_head(tmp_path, members)


def test_a_head_category_needs_a_category_in_the_members(tmp_path: Path) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], category=None),
        _head_table(ALPHA_ENTRY, [0.4, 0.6], category=None),
    ]

    with pytest.raises(ValueError, match=r"head_category 'alpha'.*'category'"):
        _ = _head_apply(tmp_path, members, head_category="alpha")


def test_members_that_name_different_categories_for_a_row_are_refused(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], category="alpha"),
        _head_table(ALPHA_ENTRY, [0.4, 0.6], category="beta"),
    ]

    with pytest.raises(
        ValueError,
        match=r"^\[probability-ensemble\] .*input 1.*'beta'.*input 0.*'alpha'",
    ):
        _ = _head_apply(tmp_path, members)


def test_a_member_without_the_probability_of_the_head_is_refused_naming_its_columns(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]).drop(columns="prob_attack"),
    ]

    with pytest.raises(
        ValueError,
        match=r"^\[probability-ensemble\] .*input 1.*'prob_attack'.*\['prob_groom'\]",
    ):
        _ = _load_head(tmp_path, members)


def test_three_members_are_numbered_by_their_place_and_blended(tmp_path: Path) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.9, 0.0]),
        _head_table(ALPHA_ENTRY, [0.3, 0.6]),
        _head_table(ALPHA_ENTRY, [0.0, 0.3]),
    ]

    result = _head_apply(tmp_path, members)

    np.testing.assert_allclose(result["prob_1"].to_numpy(), [0.4, 0.3])


def test_a_member_that_reads_by_another_name_than_the_merge_gives_is_refused(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    feature = _load_head(tmp_path, members)
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    merged = _merged(members, tmp_path / "in").drop(columns="prob_attack__1")

    with pytest.raises(ValueError, match=r"'prob_attack__1'.*input 1"):
        _ = feature.apply(merged)


def test_the_columns_of_a_member_are_read_from_the_outputs_that_have_rows(
    tmp_path: Path,
) -> None:
    rows = _head_table(ALPHA_ENTRY, [0.2, 0.8])
    members = [rows, _head_table(ALPHA_ENTRY, [0.4, 0.6])]
    lookups = _head_lookups(tmp_path / "runs", members)
    stray = tmp_path / "runs" / "member-0" / "alpha-train__a0.parquet"
    rows.iloc[:0].drop(columns=["category", "prob_attack"]).to_parquet(stray)
    lookups["_input_0"][("alpha-train", "a0")] = stray
    feature = _head_feature(2)

    assert not feature.load_state(tmp_path / "run", {}, lookups)

    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    result = feature.apply(_merged(members, tmp_path / "in"))
    np.testing.assert_allclose(result["prob_1"].to_numpy(), [0.3, 0.7])


def test_a_member_whose_outputs_differ_in_their_columns_is_refused(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    lookups = _head_lookups(tmp_path / "runs", members)
    second = tmp_path / "runs" / "member-1" / "alpha-train__a2.parquet"
    members[1].drop(columns="category").to_parquet(second)
    lookups["_input_1"][ALPHA_OTHER] = second

    with pytest.raises(ValueError, match=r"input 1.*alpha-train/a2.*alpha-train/a1"):
        _ = _head_feature(2).load_state(tmp_path / "run", {}, lookups)


def test_a_member_with_no_output_that_has_rows_is_refused_under_a_head(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    lookups = _head_lookups(tmp_path / "runs", members)
    only = tmp_path / "runs" / "member-1" / "alpha-train__a1.parquet"
    members[1].iloc[:0].to_parquet(only)

    with pytest.raises(
        ValueError,
        match=r"^\[probability-ensemble\] input 1 has no output with rows.*head 'attack'",
    ):
        _ = _head_feature(2).load_state(tmp_path / "run", {}, lookups)


def test_a_member_with_no_output_that_has_rows_runs_without_a_head(
    tmp_path: Path,
) -> None:
    lookups = {"_input_0": _run(tmp_path, "a", None), "_input_1": {}}

    assert not _feature(2).load_state(tmp_path / "run", {}, lookups)


def _fit_study() -> tuple[dict[Entry, pd.DataFrame], dict[Entry, pd.DataFrame]]:
    """Two members' ``attack`` probabilities over three entries of two categories.

    The first member is right on the alpha entries and wrong on the beta entry, where
    the second is right.
    """
    categories = {ALPHA_ENTRY: "alpha", ALPHA_OTHER: "alpha", BETA_ENTRY: "beta"}
    truth = np.zeros(HEAD_FRAMES)
    truth[10:20] = 1.0
    rng = np.random.default_rng(5)
    firsts: dict[Entry, pd.DataFrame] = {}
    seconds: dict[Entry, pd.DataFrame] = {}
    for entry, category in categories.items():
        right = np.clip(
            0.2 + 0.6 * truth + 0.15 * rng.standard_normal(HEAD_FRAMES), 0.01, 0.99
        )
        noise = np.clip(0.5 + 0.4 * rng.standard_normal(HEAD_FRAMES), 0.01, 0.99)
        first, second = (right, noise) if category == "alpha" else (1.0 - right, right)
        firsts[entry] = _head_table(entry, first, category=category)
        seconds[entry] = _head_table(entry, second, category=category)
    return firsts, seconds


def _fit_labels(root: Path) -> DependencyLookup:
    files: DependencyLookup = {}
    for entry in (ALPHA_ENTRY, ALPHA_OTHER, BETA_ENTRY):
        files[entry] = write_multi_label_labels(
            root / "labels" / f"{entry[1]}.npz",
            [(0, 1, 0, 10, 20)],
            [(0, 1, 0, 0, HEAD_FRAMES)],
            names=("attack", "groom"),
            group=entry[0],
            sequence=entry[1],
        )
    return files


def _head_weights(root: Path, **params: object) -> list[float]:
    firsts, seconds = _fit_study()
    categories = {
        entry: str(table["category"].iloc[0]) for entry, table in firsts.items()
    }
    lookups = {
        "_input_0": _head_run(root, "m0", firsts, _head_fold_table(categories)),
        "_input_1": _head_run(root, "m1", seconds, _head_fold_table(categories)),
        "labels": _fit_labels(root),
    }
    feature = _head_feature(
        2,
        weights="fit",
        labels={"kind": "behavior", "behavior": "attack"},
        score_classes=[1],
        **params,
    )
    run = root / "fit-run"
    assert not feature.load_state(run, {}, lookups)
    items = [
        (f"{g}__{s}", _merged([firsts[(g, s)], seconds[(g, s)]], root / "in" / s))
        for g, s in firsts
    ]
    feature.fit(InputStream(lambda: iter(items), n_entries=len(items)))
    feature.save_state(run)
    report = json.loads((run / "ensemble_report.json").read_text())
    return [float(w) for w in report["weights_used"]]


def _head_oracle(entries: Sequence[Entry], root: Path) -> list[float]:
    """The weights a brute-force search scores highest on the head rows of *entries*."""
    firsts, seconds = _fit_study()
    truth = np.zeros(HEAD_FRAMES)
    truth[10:20] = 1.0
    stacked = np.stack(
        [
            np.concatenate(
                [table[e]["prob_attack"].dropna().to_numpy() for e in entries]
            )
            for table in (firsts, seconds)
        ]
    )
    pooled = np.tile(truth, len(entries)).astype(np.int64)
    best, best_score = [0.0, 1.0], -1.0
    for units in simplex_grid(2, 20):
        weights = np.asarray(units) / 20
        predicted = (np.tensordot(weights, stacked, 1) > 0.5).astype(np.int64)
        value = classification_scores(
            pooled, predicted, classes=[0, 1], average_over=[1]
        )["macro_f1"]
        if value > best_score + EPSILON:
            best, best_score = weights.tolist(), value
    return best


def test_the_fit_scores_the_rows_of_the_head_in_the_category(tmp_path: Path) -> None:
    got = _head_weights(tmp_path / "got", head_category="alpha")

    expected = _head_oracle([ALPHA_ENTRY, ALPHA_OTHER], tmp_path / "expected")
    everywhere = _head_oracle(
        [ALPHA_ENTRY, ALPHA_OTHER, BETA_ENTRY], tmp_path / "everywhere"
    )
    assert expected != everywhere
    np.testing.assert_allclose(got, expected)


_TUNED_RUN: dict[str, object] = {
    "feature": "tune-threshold",
    "run_id": "0.1-0123456789",
    "pattern": THRESHOLDS_FILE,
}


_TUNED_CUTS: dict[int, float] = {0: 1.0, 1: 0.4}
_ENSEMBLE_READS = [("classifier", f"0.1-{position:010d}") for position in range(2)]


def _tuned_head(head: str | None, head_category: str | None) -> dict[str, object]:
    """The params a ``tune-threshold`` run of one head records."""
    return {"head": head, "head_category": head_category}


def _thresholded(
    root: Path, tuned: Path, **params: object
) -> ProbabilityEnsembleFeature:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    feature = _head_feature(2, decision_threshold=_TUNED_RUN, **params)
    _ = feature.load_state(
        root / "run",
        {"decision_threshold": tuned},
        _head_lookups(root / "runs", members),
    )
    return feature


def test_the_thresholds_tuned_on_the_same_head_and_category_apply(
    tmp_path: Path,
) -> None:
    tuned = write_tuned_run(
        tmp_path, _TUNED_CUTS, _ENSEMBLE_READS, _tuned_head("attack", "alpha")
    )
    feature = _thresholded(tmp_path, tuned, head_category="alpha")
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    members = [
        _head_table(ALPHA_ENTRY, [0.3, 0.45, 0.9]),
        _head_table(ALPHA_ENTRY, [0.3, 0.45, 0.9]),
    ]

    result = feature.apply(_merged(members, tmp_path / "in"))

    expected = predicted_labels(
        result[["prob_0", "prob_1"]].to_numpy(), [0, 1], {0: 1.0, 1: 0.4}, 0
    )
    assert result["predicted_label"].tolist() == expected.tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    ("tuned", "match"),
    [
        (
            ("attack", "beta"),
            r"tuned head 'attack' of category 'beta'.*reads head "
            r"'attack' of category 'alpha'",
        ),
        (
            ("avoid", "alpha"),
            r"tuned head 'avoid' of category 'alpha'.*reads head "
            r"'attack' of category 'alpha'",
        ),
        (
            ("attack", None),
            r"tuned head 'attack' of every category.*reads head "
            r"'attack' of category 'alpha'",
        ),
        ((None, None), r"tuned no head.*reads head 'attack' of category 'alpha'"),
    ],
)
def test_thresholds_tuned_on_another_head_or_category_are_refused(
    tmp_path: Path, tuned: tuple[str | None, str | None], match: str
) -> None:
    path = write_tuned_run(tmp_path, _TUNED_CUTS, _ENSEMBLE_READS, _tuned_head(*tuned))

    with pytest.raises(ValueError, match=match):
        _ = _thresholded(tmp_path, path, head_category="alpha")


def test_thresholds_tuned_on_a_head_are_refused_by_a_step_that_reads_none(
    tmp_path: Path,
) -> None:
    path = write_tuned_run(
        tmp_path, _TUNED_CUTS, _ENSEMBLE_READS, _tuned_head("attack", None)
    )
    feature = _feature(2, decision_threshold=_TUNED_RUN)

    with pytest.raises(ValueError, match=r"tuned head 'attack'.*reads no head"):
        _ = feature.load_state(tmp_path / "run", {"decision_threshold": path}, {})


def test_thresholds_tuned_on_no_head_apply_to_a_step_that_reads_none(
    tmp_path: Path,
) -> None:
    path = write_tuned_run(
        tmp_path, _TUNED_CUTS, _ENSEMBLE_READS, _tuned_head(None, None)
    )
    feature = _feature(2, decision_threshold=_TUNED_RUN)

    assert not feature.load_state(tmp_path / "run", {"decision_threshold": path}, {})


# --- The fold tables of members that carry a category ---------------------------

CATEGORIES: dict[Entry, str] = {ALPHA_ENTRY: "alpha", BETA_ENTRY: "beta"}


def _folded(
    root: Path, *tables: pd.DataFrame | None, **params: object
) -> ProbabilityEnsembleFeature:
    """A step over members whose fold tables are *tables*, loaded."""
    feature = _feature(len(tables), **params)
    lookups = {
        f"_input_{position}": _head_run(
            root,
            f"member-{position}",
            {ALPHA_ENTRY: _head_table(ALPHA_ENTRY, [0.5])},
            table,
        )
        for position, table in enumerate(tables)
    }
    _ = feature.load_state(root / "run", {}, lookups)
    return feature


def test_members_that_agree_on_each_entrys_category_pass_it_on_in_the_fold_table(
    tmp_path: Path,
) -> None:
    table = _head_fold_table(CATEGORIES)
    feature = _folded(tmp_path, table, table.assign(n_rows=99))
    feature.fit(InputStream(lambda: iter(()), n_entries=0))

    feature.save_state(tmp_path / "saved")

    written = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    assert list(written.columns) == ["group", "sequence", "fold", "category"]
    assert (
        dict(zip(zip(written["group"], written["sequence"]), written["category"]))
        == CATEGORIES
    )


def test_members_that_disagree_on_the_category_of_an_entry_are_refused(
    tmp_path: Path,
) -> None:
    other = _head_fold_table({ALPHA_ENTRY: "alpha", BETA_ENTRY: "gamma"})

    with pytest.raises(
        ValueError,
        match=r"^\[probability-ensemble\] input 1 .*beta-train/b1.*'gamma'.*'beta'",
    ):
        _ = _folded(tmp_path, _head_fold_table(CATEGORIES), other)


@pytest.mark.parametrize("first_has_it", [True, False])
def test_fold_tables_of_which_only_some_have_a_category_are_refused(
    tmp_path: Path, first_has_it: bool
) -> None:
    with_category = _head_fold_table(CATEGORIES)
    without = with_category.drop(columns="category")
    tables = (with_category, without) if first_has_it else (without, with_category)

    with pytest.raises(
        ValueError, match=r"^\[probability-ensemble\] .*cv_folds.parquet.*'category'"
    ):
        _ = _folded(tmp_path, *tables)


# --- Blend by behavior ----------------------------------------------------------


def _behaviors_feature(members: int, **params: object) -> ProbabilityEnsembleFeature:
    """A step that blends the behaviors of *members*, with no ``default_class``."""
    return ProbabilityEnsembleFeature(
        _inputs(members), params={"blend": "behaviors", **params}
    )


def _behaviors_load(
    root: Path, members: Sequence[pd.DataFrame], **params: object
) -> ProbabilityEnsembleFeature:
    feature = _behaviors_feature(len(members), **params)
    _ = feature.load_state(root / "run", {}, _head_lookups(root / "runs", members))
    return feature


def _behaviors_apply(
    root: Path, members: Sequence[pd.DataFrame], **params: object
) -> pd.DataFrame:
    """The output of a step that blends every behavior of *members*, for one entry."""
    feature = _behaviors_load(root, members, **params)
    feature.fit(InputStream(lambda: iter(()), n_entries=0))
    return feature.apply(_merged(members, root / "in"))


def test_behaviors_are_blended_one_by_one_with_nan_kept_and_no_label(
    tmp_path: Path,
) -> None:
    first = _head_table(ALPHA_ENTRY, [0.2, 0.8, 0.6], [0.5, 0.5, 0.5])
    second = _head_table(ALPHA_ENTRY, [0.4, np.nan, 0.0], [0.1, 0.1, 0.1])

    result = _behaviors_apply(tmp_path, [first, second])

    assert list(result.columns) == [
        "frame",
        "group",
        "id1",
        "id2",
        "perspective",
        "sequence",
        "prob_attack",
        "prob_groom",
        "category",
    ]
    assert result["perspective"].tolist() == [0, 0, 0, -1, -1, -1]
    np.testing.assert_allclose(
        result["prob_attack"].to_numpy(), [0.3, np.nan, 0.3, np.nan, np.nan, np.nan]
    )
    np.testing.assert_allclose(
        result["prob_groom"].to_numpy(), [np.nan, np.nan, np.nan, 0.3, 0.3, 0.3]
    )
    assert set(result["category"]) == {"alpha"}


def test_the_behaviors_are_not_normalized_across_each_other(tmp_path: Path) -> None:
    first = _head_table(ALPHA_ENTRY, [0.9, 0.9], [0.8, 0.8])
    second = _head_table(ALPHA_ENTRY, [0.7, 0.7], [0.6, 0.6])

    result = _behaviors_apply(tmp_path, [first, second])

    np.testing.assert_allclose(result["prob_attack"].to_numpy()[:2], [0.8, 0.8])
    np.testing.assert_allclose(result["prob_groom"].to_numpy()[2:], [0.7, 0.7])


def test_listed_weights_blend_the_behaviors_and_a_weightless_member_is_left_out(
    tmp_path: Path,
) -> None:
    first = _head_table(ALPHA_ENTRY, [0.2, 0.8], [0.4, 0.4])
    second = _head_table(ALPHA_ENTRY, [0.6, 0.0], [0.8, 0.8])
    holes = _head_table(ALPHA_ENTRY, [np.nan, np.nan], [np.nan, np.nan])

    listed = _behaviors_apply(tmp_path / "listed", [first, second], weights=[3.0, 1.0])
    left_out = _behaviors_apply(
        tmp_path / "left-out", [first, second, holes], weights=[3.0, 1.0, 0.0]
    )

    np.testing.assert_allclose(listed["prob_attack"].to_numpy()[:2], [0.3, 0.6])
    np.testing.assert_allclose(listed["prob_groom"].to_numpy()[2:], [0.5, 0.5])
    pd.testing.assert_frame_equal(left_out, listed)


def test_the_behaviors_come_in_the_order_of_the_first_member(tmp_path: Path) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], [0.4, 0.4]),
        _head_table(ALPHA_ENTRY, [0.6, 0.0], [0.8, 0.8]),
    ]
    flipped = members[0].rename(
        columns={"prob_attack": "prob_groom", "prob_groom": "prob_attack"}
    )

    result = _behaviors_apply(tmp_path, [flipped, members[1]])

    assert [c for c in result.columns if c.startswith("prob_")] == [
        "prob_groom",
        "prob_attack",
    ]


def test_three_members_are_blended_by_behavior_whatever_the_merge_numbers(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.1, 0.2], [0.3, 0.3]),
        _head_table(ALPHA_ENTRY, [0.4, 0.5], [0.6, 0.6]),
        _head_table(ALPHA_ENTRY, [0.7, 0.8], [0.9, 0.9]),
    ]

    result = _behaviors_apply(tmp_path, members)

    np.testing.assert_allclose(result["prob_attack"].to_numpy()[:2], [0.4, 0.5])
    np.testing.assert_allclose(result["prob_groom"].to_numpy()[2:], [0.6, 0.6])


@pytest.mark.parametrize("first_has_it", [True, False])
def test_members_of_which_only_some_have_a_category_are_refused_under_behaviors(
    tmp_path: Path, first_has_it: bool
) -> None:
    members = [
        _head_table(
            ALPHA_ENTRY, [0.2, 0.8], category="alpha" if first_has_it else None
        ),
        _head_table(
            ALPHA_ENTRY, [0.4, 0.6], category=None if first_has_it else "alpha"
        ),
    ]
    without = "1" if first_has_it else "0"

    with pytest.raises(
        ValueError,
        match=rf"^\[probability-ensemble\] .*'category'.*input {without}.*all or none",
    ):
        _ = _behaviors_load(tmp_path, members)


def test_members_without_a_category_blend_to_an_output_without_one(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], category=None),
        _head_table(ALPHA_ENTRY, [0.4, 0.6], category=None),
    ]

    result = _behaviors_apply(tmp_path, members)

    assert "category" not in result.columns


def test_members_that_name_different_categories_for_a_row_are_refused_by_behavior(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8], category="alpha"),
        _head_table(ALPHA_ENTRY, [0.4, 0.6], category="beta"),
    ]

    with pytest.raises(
        ValueError,
        match=r"^\[probability-ensemble\] .*input 1.*'beta'.*input 0.*'alpha'",
    ):
        _ = _behaviors_apply(tmp_path, members)


def test_a_behaviors_blend_passes_the_category_on_in_its_fold_table(
    tmp_path: Path,
) -> None:
    table = _head_fold_table(CATEGORIES)
    feature = _folded(
        tmp_path, table, table.assign(n_rows=99), blend="behaviors", default_class=None
    )
    feature.fit(InputStream(lambda: iter(()), n_entries=0))

    feature.save_state(tmp_path / "saved")

    written = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    assert list(written.columns) == ["group", "sequence", "fold", "category"]


def test_members_with_other_behaviors_are_refused_naming_the_difference(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]).drop(columns="prob_groom"),
    ]

    with pytest.raises(
        ValueError,
        match=(
            r"^\[probability-ensemble\] input 1 writes the behaviors \['attack'\].*"
            r"input 0.*\['attack', 'groom'\].*lacks \['groom'\]"
        ),
    ):
        _ = _behaviors_load(tmp_path, members)


def test_a_member_with_an_extra_behavior_is_refused_naming_it(tmp_path: Path) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]).drop(columns="prob_groom"),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]

    with pytest.raises(ValueError, match=r"input 1.*adds \['groom'\]"):
        _ = _behaviors_load(tmp_path, members)


@pytest.mark.parametrize("position", [0, 1])
def test_an_integer_class_member_is_refused_under_behaviors_naming_its_column(
    tmp_path: Path, position: int
) -> None:
    classes = _head_table(ALPHA_ENTRY, [0.2, 0.8]).rename(
        columns={"prob_attack": "prob_0", "prob_groom": "prob_1"}
    )
    behaviors = _head_table(ALPHA_ENTRY, [0.4, 0.6])
    members = [classes, behaviors] if position == 0 else [behaviors, classes]

    with pytest.raises(
        ValueError,
        match=(
            rf"^\[probability-ensemble\] input {position} writes the integer-class "
            r"column 'prob_0'.*blend 'behaviors'.*'classes'"
        ),
    ):
        _ = _behaviors_load(tmp_path, members)


def test_a_member_with_no_behavior_column_is_refused_under_behaviors(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]).drop(
            columns=["prob_attack", "prob_groom"]
        ),
    ]

    with pytest.raises(
        ValueError, match=r"^\[probability-ensemble\] input 1 writes no prob_<behavior>"
    ):
        _ = _behaviors_load(tmp_path, members)


def test_a_member_with_no_output_that_has_rows_is_refused_under_behaviors(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    lookups = _head_lookups(tmp_path / "runs", members)
    only = tmp_path / "runs" / "member-1" / "alpha-train__a1.parquet"
    members[1].iloc[:0].to_parquet(only)

    with pytest.raises(
        ValueError,
        match=(
            r"^\[probability-ensemble\] input 1 has no output with rows.*"
            r"blend 'behaviors'"
        ),
    ):
        _ = _behaviors_feature(2).load_state(tmp_path / "run", {}, lookups)


@pytest.mark.parametrize(
    ("field", "params"),
    [
        ("head", {"head": "attack"}),
        ("weights", {"weights": "fit", "labels": {"kind": "behavior"}}),
        ("decision_threshold", {"decision_threshold": 0.5}),
        ("default_class", {"default_class": 0}),
    ],
)
def test_a_setting_that_reads_one_head_is_refused_under_behaviors(
    field: str, params: dict[str, object]
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            rf"{field} .*cannot go with blend 'behaviors'.*"
            r"head.*blend 'classes'"
        ),
    ):
        _ = _behaviors_feature(2, **params)


def test_members_of_behavior_names_are_refused_under_the_blend_of_classes(
    tmp_path: Path,
) -> None:
    members = [
        _head_table(ALPHA_ENTRY, [0.2, 0.8]),
        _head_table(ALPHA_ENTRY, [0.4, 0.6]),
    ]
    feature = _fitted(_feature(2), tmp_path)

    with pytest.raises(
        ValueError,
        match=(
            r"^\[probability-ensemble\] the input writes one prob_ column per "
            r"behavior.*Set head to the behavior to blend.*blend to 'behaviors'"
        ),
    ):
        _ = feature.apply(_merged(members, tmp_path / "in"))


@pytest.mark.parametrize("params", [{}, {"default_class": None}])
def test_the_default_class_is_required_under_the_blend_of_classes(
    params: dict[str, object],
) -> None:
    with pytest.raises(
        ValueError, match=r"default_class is required with blend 'classes'"
    ):
        _ = ProbabilityEnsembleFeature(_inputs(2), params=params)


def test_the_blend_of_classes_without_a_head_runs_as_before_and_writes_no_category(
    tmp_path: Path,
) -> None:
    plain = _member(_probs([0.2, 0.3, 0.5], [0.6, 0.2, 0.2]))
    carrying = _member(_probs([0.4, 0.3, 0.3], [0.2, 0.6, 0.2])).assign(
        category="alpha"
    )
    members = {"_input_0": plain, "_input_1": carrying}
    lookups = {
        name: _head_run(tmp_path / "runs", name, {ALPHA_ENTRY: table})
        for name, table in members.items()
    }
    feature = _feature(2)
    assert not feature.load_state(tmp_path / "run", {}, lookups)
    feature.fit(InputStream(lambda: iter(()), n_entries=0))

    result = feature.apply(_merged([plain, carrying], tmp_path / "in"))

    assert "category" not in result.columns
    assert {"prob_0", "prob_1", "prob_2", "predicted_label"} <= set(result.columns)
    np.testing.assert_allclose(result["prob_0"].to_numpy(), [0.3, 0.4])


@pytest.mark.parametrize(
    ("overrides", "guaranteed"),
    [
        ({"default_class": 0}, True),
        ({"default_class": 0, "blend": "classes"}, True),
        ({"blend": "behaviors"}, False),
    ],
    ids=["unwritten", "classes", "behaviors"],
)
def test_the_label_is_guaranteed_unless_the_blend_is_by_behavior(
    overrides: dict[str, object], guaranteed: bool
) -> None:
    params = ProbabilityEnsembleFeature.Params.from_overrides(overrides)

    output = output_columns(
        ProbabilityEnsembleFeature.provides,
        ColumnSet(),
        param_values(params, ["blend"]),
    )

    assert ("predicted_label" in output.guaranteed) is guaranteed
    assert output.admits("predicted_label") is guaranteed


# --- The identity ---------------------------------------------------------------


def test_the_head_selectors_join_the_identity_only_when_set() -> None:
    plain = _feature(2).params.identity_dump()

    assert "head" not in plain
    assert "head_category" not in plain
    assert _head_feature(2).params.identity_dump() != plain
    assert (
        _head_feature(2, head_category="alpha").params.identity_dump()
        != _head_feature(2).params.identity_dump()
    )
    assert _head_feature(2).params.identity_dump()["head"] == "attack"


def test_a_head_category_needs_a_head() -> None:
    with pytest.raises(ValueError, match=r"head_category 'alpha'.*head is unset"):
        _ = _feature(2, head_category="alpha")


def test_a_head_is_blended_with_the_default_class_zero() -> None:
    with pytest.raises(
        ValueError, match=r"default_class 1 cannot go with head 'attack'"
    ):
        _ = _head_feature(2, default_class=1)


def test_the_blend_joins_the_identity_only_when_it_is_by_behavior() -> None:
    plain = _feature(2).params.identity_dump()
    by_behavior = _behaviors_feature(2).params.identity_dump()

    assert plain["default_class"] == 0
    assert "blend" not in plain
    assert _feature(2, blend="classes").params.identity_dump() == plain
    assert by_behavior["blend"] == "behaviors"
    assert "default_class" not in by_behavior
    assert by_behavior != plain
