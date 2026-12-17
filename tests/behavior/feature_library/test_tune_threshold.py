"""``tune-threshold``: choosing a classifier's decision thresholds from out-of-fold probabilities.

The step reads one classifier run through ``inputs``, so these tests build the
table the engine would hand it from real parquet files, and a fold table and
label files beside the outputs. The recipe that fits a classifier, tunes it and
applies the thresholds is in ``test_tune_threshold_pipeline.py``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.classifier_common import (
    THRESHOLDS_FILE,
    ThresholdsArtifact,
    predicted_labels,
    read_thresholds,
)
from mosaic.behavior.feature_library.probability_ensemble import (
    ProbabilityEnsembleFeature,
)
from mosaic.behavior.feature_library.tune_threshold import (
    DEFAULT_GRID,
    REPORT_FILE,
    TuneThresholdFeature,
)
from mosaic.core.pipeline.fit_scope import reported_fit_entries
from mosaic.core.pipeline.types import DependencyLookup, InputStream, Result
from tests.helpers import (
    Event,
    Interval,
    write_lineage_run,
    write_multi_label_labels,
    write_sparse_labels,
)

GROUP = "g"
FRAMES = 240
Entry = tuple[str, str]


def _inputs() -> TuneThresholdFeature.Inputs:
    return TuneThresholdFeature.Inputs((Result(feature="xgboost", run_id="0.4-aaa"),))


def _feature(**params: object) -> TuneThresholdFeature:
    return TuneThresholdFeature(_inputs(), params={"default_class": 0, **params})


def _output(probs: npt.NDArray[np.float64], group: str, sequence: str) -> pd.DataFrame:
    """One classifier's output for one entry: identity, ``prob_<class>``, ``predicted_label``."""
    table = pd.DataFrame(
        {"frame": np.arange(len(probs)), "id": 0, "group": group, "sequence": sequence}
    )
    for column in range(probs.shape[1]):
        table[f"prob_{column}"] = probs[:, column]
    table["predicted_label"] = np.argmax(probs, axis=1)
    return table


def _binary(rng: np.random.Generator) -> tuple[npt.NDArray[np.float64], np.ndarray]:
    """A rare positive class that the classifier scores low: the best cut is well under 0.5."""
    truth = (rng.random(FRAMES) < 0.15).astype(np.int64)
    positive = np.where(truth == 1, rng.beta(4, 6, FRAMES), rng.beta(1, 8, FRAMES))
    return np.column_stack([1.0 - positive, positive]), truth


def _three_classes(
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], np.ndarray]:
    """Class 0 is common and classes 1 and 2 are rare and scored low."""
    truth = rng.choice(3, size=FRAMES, p=[0.7, 0.18, 0.12]).astype(np.int64)
    logits = rng.normal(0.0, 1.0, (FRAMES, 3))
    logits[np.arange(FRAMES), truth] += np.array([2.2, 1.4, 1.4])[truth]
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True), truth


class _Study:
    """Entries with probabilities, labels and a fold table, as the engine would hand them."""

    def __init__(
        self,
        root: Path,
        *,
        entries: int = 6,
        folds: int = 3,
        classes: int = 2,
        seed: int = 5,
    ) -> None:
        self.root = root
        self.tables: dict[Entry, pd.DataFrame] = {}
        self.truth: dict[Entry, np.ndarray] = {}
        self.files: dict[Entry, Path] = {}
        rng = np.random.default_rng(seed)
        make = _binary if classes == 2 else _three_classes
        for index in range(entries):
            entry = (GROUP, f"s{index}")
            probs, truth = make(rng)
            self.tables[entry] = _output(probs, *entry)
            self.truth[entry] = truth
            events: list[Event] = [
                (frame, 0, -1, int(label)) for frame, label in enumerate(truth)
            ]
            self.files[entry] = write_sparse_labels(
                root / "labels" / f"{entry[1]}.npz", events
            )
        self.folds = {entry: index % folds for index, entry in enumerate(self.tables)}

    def add(
        self, entry: Entry, probs: npt.NDArray[np.float64], truth: np.ndarray
    ) -> None:
        """Add an entry that is not in the fold table."""
        self.tables[entry] = _output(probs, *entry)
        self.truth[entry] = truth
        events: list[Event] = [(f, 0, -1, int(label)) for f, label in enumerate(truth)]
        self.files[entry] = write_sparse_labels(
            self.root / "labels" / f"{entry[1]}.npz", events
        )

    def lookups(
        self,
        *,
        fold_table: bool = True,
        blocks: Sequence[tuple[int, int, int]] | None = None,
        run: Path | None = None,
    ) -> dict[str, DependencyLookup]:
        """The lookups of the input, with a fold table of entries or of *blocks*.

        *blocks* are ``(start, stop, fold)`` cut out of every entry: a table of
        blocks is what a classifier fitted with ``cv_unit="block"`` writes. *run*
        is the input's run directory, ``classifier`` under the root by default.
        """
        run = self.root / "classifier" if run is None else run
        run.mkdir(parents=True, exist_ok=True)
        lookup: DependencyLookup = {}
        for group, sequence in self.tables:
            output = run / f"{group}__{sequence}.parquet"
            output.write_bytes(b"")
            lookup[(group, sequence)] = output
        if fold_table and blocks is not None:
            pd.DataFrame(
                [
                    {
                        "group": g,
                        "sequence": s,
                        "start": start,
                        "stop": stop,
                        "fold": fold,
                        "n_rows": stop - start,
                    }
                    for g, s in sorted(self.tables)
                    for start, stop, fold in blocks
                ]
            ).to_parquet(run / "cv_folds.parquet")
        elif fold_table:
            pd.DataFrame(
                [
                    {"group": g, "sequence": s, "fold": fold, "n_rows": FRAMES}
                    for (g, s), fold in sorted(self.folds.items())
                ]
            ).to_parquet(run / "cv_folds.parquet")
        return {"_input_0": lookup, "labels": {**self.files}}

    def stream(self, order: Sequence[Entry] | None = None) -> InputStream:
        keys = list(self.tables) if order is None else list(order)
        items = [(f"{g}__{s}", self.tables[(g, s)]) for g, s in keys]
        return InputStream(lambda: iter(items), n_entries=len(items))

    def rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The probabilities, truth and fold of every fold entry, pooled."""
        entries = sorted(self.folds)
        probs = np.concatenate(
            [
                self.tables[e][
                    [c for c in self.tables[e].columns if c.startswith("prob_")]
                ]
                for e in entries
            ]
        )
        truth = np.concatenate([self.truth[e] for e in entries])
        fold = np.concatenate([np.full(FRAMES, self.folds[e]) for e in entries])
        return probs, truth, fold


def _tuned(
    study: _Study,
    name: str = "run",
    blocks: Sequence[tuple[int, int, int]] | None = None,
    **params: object,
) -> tuple[TuneThresholdFeature, Path]:
    """Fit a step over *study* and save its state under ``study.root / name``."""
    feature = _feature(**params)
    run = study.root / name
    assert not feature.load_state(run, {}, study.lookups(blocks=blocks))
    feature.fit(study.stream())
    feature.save_state(run)
    return feature, run


def _report(run: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((run / REPORT_FILE).read_text())
    return report


def _binary_f1(truth: np.ndarray, positive: np.ndarray) -> float:
    hits = int(((truth == 1) & positive).sum())
    predicted, support = int(positive.sum()), int((truth == 1).sum())
    if hits == 0:
        return 0.0
    precision, recall = hits / predicted, hits / support
    return 2 * precision * recall / (precision + recall)


def _best_cut(probs1: np.ndarray, truth: np.ndarray, grid: Sequence[float]) -> float:
    """The first grid threshold of the highest F1 of the positive class, by brute force."""
    best, best_value = grid[0], -1.0
    for limit in grid:
        value = _binary_f1(truth, probs1 >= limit)
        if value > best_value:
            best, best_value = limit, value
    return best


# --- The grid and the rule ------------------------------------------------------


def test_the_positive_class_of_a_binary_problem_gets_the_cut_a_brute_force_search_picks(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, run = _tuned(study, metric="pooled_f1", classes=[1])

    probs, truth, _ = study.rows()
    expected = _best_cut(probs[:, 1], truth, DEFAULT_GRID)
    assert read_thresholds(run / THRESHOLDS_FILE) == {0: 1.0, 1: expected}
    assert expected < 0.5, "the problem is built so that argmax is the wrong cut"
    report = _report(run)
    plain = report["plain"]
    assert plain["value"] == pytest.approx(_binary_f1(truth, probs[:, 1] >= expected))
    assert plain["value"] > _binary_f1(truth, probs[:, 1] > probs[:, 0])


def test_a_tie_goes_to_the_lowest_threshold(tmp_path: Path) -> None:
    """Every cut between the two scores gives the same predictions, so the lowest wins."""
    study = _Study(tmp_path)
    for entry, table in study.tables.items():
        positive = study.truth[entry] == 1
        table["prob_1"] = np.where(positive, 0.9, 0.1)
        table["prob_0"] = 1.0 - table["prob_1"]

    _, run = _tuned(study, metric="pooled_f1", classes=[1])

    assert read_thresholds(run / THRESHOLDS_FILE)[1] == 0.15


def test_a_grid_point_is_tried_and_the_curve_is_reported(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    grid = [0.1, 0.2, 0.3, 0.4, 0.5]

    _, run = _tuned(study, metric="pooled_f1", classes=[1], grid=grid)

    plain = _report(run)["plain"]
    curve = plain["curves"]["1"]
    probs, truth, _ = study.rows()
    assert [point["threshold"] for point in curve] == grid
    for point in curve:
        assert point["value"] == pytest.approx(
            _binary_f1(truth, probs[:, 1] >= point["threshold"])
        )
    assert plain["value"] == max(point["value"] for point in curve)


def test_the_default_class_keeps_out_of_the_competition_and_an_unlisted_class_gets_zero(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)

    _, run = _tuned(study, classes=[1])

    thresholds = read_thresholds(run / THRESHOLDS_FILE)
    assert thresholds[0] == 1.0
    assert thresholds[2] == 0.0
    assert thresholds[1] in DEFAULT_GRID
    report = _report(run)
    assert report["classes_tuned"] == [1]


def test_every_class_but_the_default_is_tuned_when_none_are_listed(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)

    _, run = _tuned(study)

    thresholds = read_thresholds(run / THRESHOLDS_FILE)
    assert thresholds[0] == 1.0
    assert thresholds[1] in DEFAULT_GRID and thresholds[2] in DEFAULT_GRID
    assert _report(run)["classes_tuned"] == [1, 2]


def test_several_classes_do_no_worse_than_the_best_shared_threshold(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    _, run = _tuned(study, average_over=[1, 2], nested=False)

    probs, truth, _ = study.rows()

    def macro(limits: dict[int, float]) -> float:
        predicted = predicted_labels(probs, [0, 1, 2], limits, 0)
        scores = [
            2
            * ((predicted == c) & (truth == c)).sum()
            / max(int((predicted == c).sum() + (truth == c).sum()), 1)
            for c in (1, 2)
        ]
        return float(np.mean(scores))

    shared = max(macro({0: 1.0, 1: t, 2: t}) for t in DEFAULT_GRID)
    chosen = read_thresholds(run / THRESHOLDS_FILE)
    plain = _report(run)["plain"]
    assert plain["value"] == pytest.approx(macro(chosen))
    assert plain["value"] >= shared - 1e-12


def test_the_thresholds_do_not_depend_on_the_order_entries_arrive_in(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    _, forward_run = _tuned(study, "forward")
    backward = _feature()
    backward_run = tmp_path / "backward"
    assert not backward.load_state(backward_run, {}, study.lookups())
    backward.fit(study.stream(list(reversed(study.tables))))
    backward.save_state(backward_run)

    assert read_thresholds(forward_run / THRESHOLDS_FILE) == read_thresholds(
        backward_run / THRESHOLDS_FILE
    )
    assert _report(forward_run) == _report(backward_run)


# --- Plain and nested estimates -------------------------------------------------


def _noise(root: Path) -> _Study:
    """Probabilities that say nothing about the labels, so any threshold is luck."""
    study = _Study(root, entries=6, folds=3, seed=11)
    rng = np.random.default_rng(2)
    for table in study.tables.values():
        table["prob_1"] = rng.random(FRAMES)
        table["prob_0"] = 1.0 - table["prob_1"]
    return study


def test_the_nested_estimate_is_the_score_of_each_fold_under_thresholds_from_the_others(
    tmp_path: Path,
) -> None:
    study = _noise(tmp_path)

    _, run = _tuned(study, metric="pooled_f1", classes=[1])

    probs, truth, fold = study.rows()
    positive = np.zeros(len(truth), dtype=bool)
    chosen: dict[int, float] = {}
    for k in sorted(set(fold)):
        cut = _best_cut(probs[fold != k, 1], truth[fold != k], DEFAULT_GRID)
        chosen[int(k)] = cut
        positive[fold == k] = probs[fold == k, 1] >= cut
    report = _report(run)
    nested = report["nested"]
    assert nested["value"] == pytest.approx(_binary_f1(truth, positive))
    assert {f["fold"]: f["thresholds"]["1"] for f in nested["folds"]} == chosen


def test_the_plain_estimate_flatters_a_threshold_chosen_on_noise(
    tmp_path: Path,
) -> None:
    study = _noise(tmp_path)

    _, run = _tuned(study, metric="pooled_f1", classes=[1])

    report = _report(run)
    plain, nested = report["plain"], report["nested"]
    assert plain["value"] > nested["value"]


def test_without_nested_the_report_has_the_plain_estimate_only(tmp_path: Path) -> None:
    study = _Study(tmp_path)

    _, run = _tuned(study, nested=False)

    report = _report(run)
    assert report["nested"] is None
    assert "value" in report["plain"]


def test_the_report_names_what_neither_estimate_corrects(tmp_path: Path) -> None:
    _, run = _tuned(_Study(tmp_path))

    assert "hyperparameters" in str(_report(run)["caveat"])


# --- Rows with no probability ---------------------------------------------------


def test_a_labeled_row_with_no_probability_is_scored_as_the_default_class(
    tmp_path: Path,
) -> None:
    """The consumer assigns it default_class and evaluate-labels counts it, so it counts here."""
    study = _Study(tmp_path)
    for table in study.tables.values():
        table.loc[table["frame"] % 6 == 0, ["prob_0", "prob_1"]] = np.nan

    _, run = _tuned(study, metric="pooled_f1", classes=[1], nested=False)

    probs, truth, _ = study.rows()
    thresholds = read_thresholds(run / THRESHOLDS_FILE)
    predicted = predicted_labels(probs, [0, 1], thresholds, 0)
    report = _report(run)
    assert report["n_rows"] == len(truth)
    assert report["plain"]["value"] == pytest.approx(_binary_f1(truth, predicted == 1))
    # The cut that is best over every labeled row, the unscored ones included.
    best = max(
        DEFAULT_GRID,
        key=lambda limit: (
            _binary_f1(
                truth, predicted_labels(probs, [0, 1], {0: 1.0, 1: limit}, 0) == 1
            ),
            -limit,
        ),
    )
    assert thresholds[1] == best


def test_the_plain_estimate_is_what_the_consumer_output_scores_with_missing_rows(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    for table in study.tables.values():
        table.loc[table["frame"] < 40, ["prob_0", "prob_1"]] = np.nan
    feature, run = _tuned(study, metric="pooled_f1", classes=[1], nested=False)

    truth = np.concatenate([study.truth[e] for e in sorted(study.folds)])
    applied = np.concatenate(
        [
            feature.apply(study.tables[e])["predicted_label"].to_numpy()
            for e in sorted(study.folds)
        ]
    )

    assert _report(run)["plain"]["value"] == pytest.approx(
        _binary_f1(truth, applied == 1)
    )


# --- Labeled rows with no row in the input ---------------------------------------


def _drop_half_the_positives(study: _Study) -> np.ndarray:
    """Remove the even-framed positive rows from every table.

    Returns:
        Whether each pooled row of ``study.rows()`` stays in its table.
    """
    kept: list[np.ndarray] = []
    for entry in sorted(study.folds):
        drop = (study.truth[entry] == 1) & (np.arange(FRAMES) % 2 == 0)
        kept.append(~drop)
        table = study.tables[entry]
        dropped = table["frame"].isin(np.flatnonzero(drop))
        study.tables[entry] = table.loc[~dropped].reset_index(drop=True)
    return np.concatenate(kept)


def _best_cut_with_misses(
    probs1: np.ndarray, truth: np.ndarray, kept: np.ndarray
) -> float:
    """The first grid threshold of the highest F1 when a row not *kept* is never positive."""
    best, best_value = DEFAULT_GRID[0], -1.0
    for limit in DEFAULT_GRID:
        value = _binary_f1(truth, (probs1 >= limit) & kept)
        if value > best_value:
            best, best_value = limit, value
    return best


def test_a_labeled_row_the_input_lacks_is_a_fixed_miss_at_every_threshold(
    tmp_path: Path,
) -> None:
    study = _noise(tmp_path)
    probs, truth, _ = study.rows()
    kept = _drop_half_the_positives(study)

    _, run = _tuned(study, metric="pooled_f1", classes=[1], nested=False)

    expected = _best_cut_with_misses(probs[:, 1], truth, kept)
    report = _report(run)
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == expected
    assert report["n_rows"] == len(truth)
    assert report["n_unpredicted"] == int((~kept).sum())
    assert report["plain"]["value"] == pytest.approx(
        _binary_f1(truth, (probs[:, 1] >= expected) & kept)
    )


def test_the_nested_estimate_scores_a_fold_s_missed_rows_too(tmp_path: Path) -> None:
    study = _noise(tmp_path)
    probs, truth, fold = study.rows()
    kept = _drop_half_the_positives(study)

    _, run = _tuned(study, metric="pooled_f1", classes=[1])

    positive = np.zeros(len(truth), dtype=bool)
    for k in sorted(set(fold)):
        train = fold != k
        cut = _best_cut_with_misses(probs[train, 1], truth[train], kept[train])
        positive[fold == k] = (probs[fold == k, 1] >= cut) & kept[fold == k]
    nested = _report(run)["nested"]
    assert nested["n_rows"] == len(truth)
    assert nested["value"] == pytest.approx(_binary_f1(truth, positive))


def test_skip_tunes_on_the_rows_the_input_holds(tmp_path: Path) -> None:
    study = _noise(tmp_path)
    probs, truth, _ = study.rows()
    kept = _drop_half_the_positives(study)

    _, run = _tuned(
        study, metric="pooled_f1", classes=[1], nested=False, unpredicted="skip"
    )

    expected = _best_cut(probs[kept, 1], truth[kept], DEFAULT_GRID)
    report = _report(run)
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == expected
    assert (report["n_rows"], report["n_unpredicted"]) == (int(kept.sum()), 0)
    assert report["plain"]["value"] == pytest.approx(
        _binary_f1(truth[kept], probs[kept, 1] >= expected)
    )


def test_a_missed_row_lowers_the_value_a_skipped_one_flatters(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    _ = _drop_half_the_positives(study)

    _, missed = _tuned(study, "miss", metric="pooled_f1", classes=[1])
    _, skipped = _tuned(
        study, "skip", metric="pooled_f1", classes=[1], unpredicted="skip"
    )

    assert _report(missed)["plain"]["value"] < _report(skipped)["plain"]["value"]
    assert _report(missed)["nested"]["value"] < _report(skipped)["nested"]["value"]


def test_macro_f1_counts_the_missed_rows_against_their_class(tmp_path: Path) -> None:
    study = _Study(tmp_path, classes=3)
    _ = _drop_half_the_positives(study)

    _, missed = _tuned(study, "miss", nested=False)
    _, skipped = _tuned(study, "skip", nested=False, unpredicted="skip")

    assert _report(missed)["n_unpredicted"] > 0
    assert _report(missed)["plain"]["value"] < _report(skipped)["plain"]["value"]


def test_only_the_missed_rows_of_a_fold_block_count(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    for entry, table in study.tables.items():
        study.tables[entry] = table.loc[
            ~table["frame"].isin(list(range(50, 60)) + list(range(110, 120)))
        ].reset_index(drop=True)

    _, run = _tuned(study, blocks=BLOCKS, metric="pooled_f1", classes=[1], nested=False)

    report = _report(run)
    assert report["n_unpredicted"] == 6 * 10
    assert report["n_rows"] == 6 * 160


def _pairs(study: _Study) -> None:
    """Rewrite each entry as pair rows of 0 and 1 in both directions, labeled each way."""
    for entry, table in list(study.tables.items()):
        forward = table.drop(columns="id").assign(id1=0, id2=1, perspective=0)
        backward = table.drop(columns="id").assign(id1=1, id2=0, perspective=1)
        study.tables[entry] = pd.concat([forward, backward]).reset_index(drop=True)
        events: list[Event] = []
        for frame, label in enumerate(study.truth[entry]):
            events.append((frame, 0, 1, int(label)))
            events.append((frame, 1, 0, int(label)))
        study.files[entry] = write_sparse_labels(
            study.root / "labels" / f"{entry[1]}.npz", events
        )


def test_a_perspective_counts_the_missed_rows_of_its_direction(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    _pairs(study)
    for entry, table in study.tables.items():
        study.tables[entry] = table.loc[~table["frame"].between(10, 29)].reset_index(
            drop=True
        )

    _, one = _tuned(
        study, "one", metric="pooled_f1", classes=[1], nested=False, perspective=0
    )
    _, both = _tuned(study, "both", metric="pooled_f1", classes=[1], nested=False)

    assert _report(one)["n_unpredicted"] == 6 * 20
    assert _report(one)["n_rows"] == 6 * FRAMES
    assert _report(both)["n_unpredicted"] == 6 * 40
    assert _report(both)["n_rows"] == 6 * 2 * FRAMES


def test_a_projected_behavior_counts_its_dropped_scored_frames_as_misses(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _pairs(study)
    for entry, table in study.tables.items():
        positive = np.flatnonzero(study.truth[entry] == 1)
        study.files[entry] = write_multi_label_labels(
            tmp_path / "labels" / f"{entry[1]}.npz",
            [(0, 1, 0, int(frame), int(frame) + 1) for frame in positive],
            [(0, 1, 0, 0, FRAMES)],
            names=["attack"],
            group=entry[0],
            sequence=entry[1],
        )
        study.tables[entry] = table.loc[~table["frame"].between(10, 29)].reset_index(
            drop=True
        )
    labels = {"kind": "behavior", "behavior": "attack"}

    _, missed = _tuned(
        study,
        "miss",
        metric="pooled_f1",
        classes=[1],
        nested=False,
        perspective=0,
        labels=labels,
    )
    _, skipped = _tuned(
        study,
        "skip",
        metric="pooled_f1",
        classes=[1],
        nested=False,
        perspective=0,
        labels=labels,
        unpredicted="skip",
    )

    assert _report(missed)["n_unpredicted"] == 6 * 20
    assert _report(missed)["n_rows"] == 6 * FRAMES
    assert _report(skipped)["n_unpredicted"] == 0


def test_the_version_names_the_rule_that_counts_missed_rows() -> None:
    assert TuneThresholdFeature.version == "0.2"
    assert _feature().params.unpredicted == "miss"


# --- The edge of the grid ---------------------------------------------------------


def test_a_threshold_on_the_lowest_grid_point_is_reported_as_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    study = _Study(tmp_path)
    caplog.set_level("WARNING")

    # The best cut of this problem is under 0.4, so the grid's edge wins.
    _, run = _tuned(study, metric="pooled_f1", classes=[1], grid=[0.4, 0.5, 0.6])

    assert read_thresholds(run / THRESHOLDS_FILE)[1] == 0.4
    (warning,) = _report(run)["warnings"]
    assert "class 1 is 0.4, the lowest value of grid" in warning
    assert "below it" in warning
    assert warning in caplog.text


def test_a_threshold_on_the_highest_grid_point_is_reported_as_a_warning(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    for entry, table in study.tables.items():
        positive = study.truth[entry] == 1
        table["prob_1"] = np.where(positive, 0.99, 0.5)
        table["prob_0"] = 1.0 - table["prob_1"]

    _, run = _tuned(study, metric="pooled_f1", classes=[1], grid=[0.1, 0.3, 0.6])

    # Every cut up to 0.5 keeps the negatives that score 0.5, and only a higher
    # one separates the classes, so the answer is the top of the grid.
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == 0.6
    (warning,) = _report(run)["warnings"]
    assert "the highest value of grid" in warning
    assert "above it" in warning


def test_a_threshold_inside_the_grid_is_not_a_warning(tmp_path: Path) -> None:
    _, run = _tuned(_Study(tmp_path), metric="pooled_f1", classes=[1])

    assert _report(run)["warnings"] == []


def test_a_one_point_grid_has_no_edge(tmp_path: Path) -> None:
    _, run = _tuned(_Study(tmp_path), metric="pooled_f1", classes=[1], grid=[0.3])

    assert _report(run)["warnings"] == []


# --- Block folds -----------------------------------------------------------------

BLOCKS = [(0, 100, 0), (140, 200, 1)]
"""Two blocks of each entry, in different folds, with frames 100-139 and 200+ in none."""


def _in_blocks(frames: np.ndarray) -> np.ndarray:
    return np.isin(frames, np.arange(0, 100)) | np.isin(frames, np.arange(140, 200))


def test_a_fold_table_of_blocks_tunes_on_the_rows_inside_a_block(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    # Outside every block the positives score lowest: a row that leaked in
    # would pull the cut to where it is wrong.
    for entry, table in study.tables.items():
        outside = ~_in_blocks(table["frame"].to_numpy())
        positive = study.truth[entry] == 1
        table.loc[outside, "prob_1"] = np.where(positive[outside], 0.0, 0.99)
        table["prob_0"] = 1.0 - table["prob_1"]

    _, run = _tuned(study, blocks=BLOCKS, metric="pooled_f1", classes=[1])

    kept = np.concatenate(
        [_in_blocks(study.tables[e]["frame"].to_numpy()) for e in sorted(study.tables)]
    )
    probs, truth, _ = study.rows()
    expected = _best_cut(probs[kept, 1], truth[kept], DEFAULT_GRID)
    report = _report(run)
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == expected
    assert report["n_rows"] == int(kept.sum()) == 6 * 160
    assert report["plain"]["value"] == pytest.approx(
        _binary_f1(truth[kept], probs[kept, 1] >= expected)
    )


def test_the_nested_estimate_leaves_out_the_blocks_of_the_fold_it_scores(
    tmp_path: Path,
) -> None:
    study = _noise(tmp_path)

    _, run = _tuned(study, blocks=BLOCKS, metric="pooled_f1", classes=[1])

    probs, truth, _ = study.rows()
    frame = np.concatenate([np.arange(FRAMES)] * len(study.tables))
    fold = np.where(frame < 100, 0, np.where((frame >= 140) & (frame < 200), 1, -1))
    kept = fold >= 0
    positive = np.zeros(len(truth), dtype=bool)
    for k in (0, 1):
        train = kept & (fold != k)
        cut = _best_cut(probs[train, 1], truth[train], DEFAULT_GRID)
        positive[fold == k] = probs[fold == k, 1] >= cut
    nested = _report(run)["nested"]
    assert nested["n_rows"] == int(kept.sum())
    assert nested["value"] == pytest.approx(_binary_f1(truth[kept], positive[kept]))
    assert sorted(f["fold"] for f in nested["folds"]) == [0, 1]


# --- Entries -------------------------------------------------------------------


def test_an_entry_outside_the_fold_table_does_not_choose_the_thresholds(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, plain_run = _tuned(study, "plain")
    # A test entry on which every cut is wrong: the positives score lowest.
    rng = np.random.default_rng(0)
    truth = (rng.random(FRAMES) < 0.5).astype(np.int64)
    positive = np.where(truth == 1, 0.02, 0.95)
    study.add(("test", "t0"), np.column_stack([1.0 - positive, positive]), truth)

    _, wider_run = _tuned(study, "wider")

    assert read_thresholds(wider_run / THRESHOLDS_FILE) == read_thresholds(
        plain_run / THRESHOLDS_FILE
    )
    assert _report(wider_run) == _report(plain_run)


def test_a_fold_entry_that_is_not_in_the_scope_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups())
    kept = [entry for entry in study.tables if entry != (GROUP, "s3")]

    with pytest.raises(ValueError, match=r"1 entries of the input's folds.*g/s3"):
        feature.fit(study.stream(kept))


def test_an_input_without_a_fold_table_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups(fold_table=False))

    with pytest.raises(ValueError, match="input writes no cv_folds.parquet"):
        feature.fit(study.stream())


def test_only_the_rows_of_the_chosen_perspective_are_tuned_on(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    probs, truth, _ = study.rows()
    for entry, table in list(study.tables.items()):
        # A second perspective whose probabilities are wrong about everything.
        mirror = table.copy()
        mirror["prob_1"] = 1.0 - table["prob_1"]
        mirror["prob_0"] = 1.0 - mirror["prob_1"]
        study.tables[entry] = pd.concat(
            [table.assign(perspective=0), mirror.assign(perspective=1)]
        ).reset_index(drop=True)
        events: list[Event] = [
            (frame, 0, -1, int(label)) for frame, label in enumerate(study.truth[entry])
        ]
        study.files[entry] = write_sparse_labels(
            tmp_path / "labels" / f"{entry[1]}.npz", events
        )

    _, run = _tuned(study, metric="pooled_f1", classes=[1], perspective=0)

    expected = _best_cut(probs[:, 1], truth, DEFAULT_GRID)
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == expected


# --- State and apply ------------------------------------------------------------


def test_apply_assigns_each_row_by_the_rule_a_consumer_would_apply(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    feature, run = _tuned(study)
    thresholds = read_thresholds(run / THRESHOLDS_FILE)
    table = study.tables[(GROUP, "s0")]

    result = feature.apply(table)

    probs = table[["prob_0", "prob_1", "prob_2"]].to_numpy()
    expected = predicted_labels(probs, [0, 1, 2], thresholds, 0)
    assert result["predicted_label"].tolist() == expected.tolist()
    assert set(result.columns) == set(table.columns)


def test_a_saved_run_is_a_cache_that_applies_the_same_thresholds(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    feature, run = _tuned(study)
    again = _feature()

    assert again.load_state(run, {}, study.lookups())

    table = study.tables[(GROUP, "s1")]
    pd.testing.assert_frame_equal(again.apply(table), feature.apply(table))


def test_apply_refuses_an_input_without_probabilities(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature, _ = _tuned(study)
    bare = study.tables[(GROUP, "s0")].drop(columns=["prob_0", "prob_1"])

    with pytest.raises(ValueError, match="no prob_<class> columns"):
        feature.apply(bare)


def test_apply_refuses_an_input_with_other_classes(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature, _ = _tuned(study)
    other = study.tables[(GROUP, "s0")].assign(prob_2=0.0)

    with pytest.raises(ValueError, match="tuned for classes"):
        feature.apply(other)


def test_the_thresholds_are_written_last(tmp_path: Path) -> None:
    """The thresholds' presence is what makes the run a cache, so the report is first."""
    study = _Study(tmp_path)
    _, run = _tuned(study)

    assert (run / REPORT_FILE).stat().st_mtime_ns <= (
        run / THRESHOLDS_FILE
    ).stat().st_mtime_ns


# --- Parameters -----------------------------------------------------------------


def test_the_step_reads_one_run() -> None:
    with pytest.raises(ValueError, match="reads one classifier run"):
        TuneThresholdFeature.Inputs(
            (
                Result(feature="xgboost", run_id="0.4-aaa"),
                Result(feature="xgboost", run_id="0.4-bbb"),
            )
        )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"grid": []}, "lists no threshold"),
        ({"grid": [0.5, 0.2]}, "strictly ascending"),
        ({"grid": [0.2, 0.2]}, "strictly ascending"),
        ({"grid": [0.5, 1.5]}, "between 0 and 1"),
        ({"classes": []}, "lists no class"),
        ({"classes": [1, 1]}, "twice"),
        ({"classes": [0, 1]}, "default_class 0"),
        ({"metric": "pooled_f1", "classes": [1, 2]}, "exactly one"),
        ({"metric": "pooled_f1", "average_over": [1]}, "only applies with metric"),
    ],
)
def test_a_choice_that_cannot_be_searched_is_refused(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _feature(**params)


def test_pooled_f1_needs_one_class_to_tune(tmp_path: Path) -> None:
    study = _Study(tmp_path, classes=3)
    feature = _feature(metric="pooled_f1")
    assert not feature.load_state(tmp_path / "run", {}, study.lookups())

    with pytest.raises(ValueError, match="pooled_f1 scores one class"):
        feature.fit(study.stream())


def test_a_listed_class_the_input_does_not_write_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature(classes=[4])
    assert not feature.load_state(tmp_path / "run", {}, study.lookups())

    with pytest.raises(ValueError, match=r"lists \[4\], which the input does not"):
        feature.fit(study.stream())


def test_the_step_fits_once_and_hashes_no_scope() -> None:
    feature = _feature()

    assert TuneThresholdFeature.scope_dependent is False
    assert TuneThresholdFeature.fit_set_pinned_by == "inputs"
    assert feature.fits is True
    assert feature.scope_dependent is False


# --- The consumer ---------------------------------------------------------------


def _ensemble(**params: object) -> ProbabilityEnsembleFeature:
    return ProbabilityEnsembleFeature(
        ProbabilityEnsembleFeature.Inputs(
            (Result(feature="xgboost", run_id="0.4-aaa"),)
        ),
        params={"default_class": 0, **params},
    )


_THRESHOLDS_REFERENCE: dict[str, object] = {
    "feature": "tune-threshold",
    "run_id": "0.1-0123456789",
    "pattern": THRESHOLDS_FILE,
}


def test_an_ensemble_applies_the_thresholds_of_a_tuned_run(tmp_path: Path) -> None:
    study = _Study(tmp_path, classes=3)
    _, run = _tuned(study)
    ensemble = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)
    assert isinstance(ensemble.params.decision_threshold, ThresholdsArtifact)
    paths = {"decision_threshold": run / THRESHOLDS_FILE}
    assert not ensemble.load_state(tmp_path / "ensemble", paths, {})
    ensemble.fit(InputStream(lambda: iter(()), n_entries=0))
    table = study.tables[(GROUP, "s2")]

    result = ensemble.apply(table)

    probs = table[["prob_0", "prob_1", "prob_2"]].to_numpy()
    expected = predicted_labels(
        probs, [0, 1, 2], read_thresholds(run / THRESHOLDS_FILE), 0
    )
    assert result["predicted_label"].tolist() == expected.tolist()


def test_an_ensemble_cached_with_its_weights_still_reads_the_thresholds(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, run = _tuned(study)
    paths = {"decision_threshold": run / THRESHOLDS_FILE}
    first = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)
    assert not first.load_state(tmp_path / "ensemble", paths, {})
    first.fit(InputStream(lambda: iter(()), n_entries=0))
    first.save_state(tmp_path / "ensemble")
    second = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)

    assert second.load_state(tmp_path / "ensemble", paths, {})

    table = study.tables[(GROUP, "s0")]
    pd.testing.assert_frame_equal(second.apply(table), first.apply(table))


def test_an_ensemble_naming_a_run_with_no_thresholds_does_not_fall_back_to_the_argmax(
    tmp_path: Path,
) -> None:
    ensemble = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)

    with pytest.raises(FileNotFoundError, match="holds no 'thresholds.parquet'"):
        ensemble.load_state(tmp_path / "ensemble", {}, {})


def test_an_ensemble_whose_default_class_the_tuning_tuned_as_a_class_is_refused(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    _, run = _tuned(study)
    ensemble = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE, default_class=1)

    with pytest.raises(ValueError, match="has the tuned threshold"):
        ensemble.load_state(
            tmp_path / "ensemble", {"decision_threshold": run / THRESHOLDS_FILE}, {}
        )


def _recorded_inputs(run: Path, *inputs: tuple[str, str]) -> None:
    """Write the ``params.json`` that ``run_feature`` leaves beside a run's state."""
    document = {"_inputs": [{"feature": f, "run_id": r} for f, r in inputs]}
    (run / "params.json").write_text(json.dumps(document))


def test_an_ensemble_over_the_run_that_was_tuned_applies_its_thresholds(
    tmp_path: Path,
) -> None:
    _, run = _tuned(_Study(tmp_path))
    _recorded_inputs(run, ("xgboost", "0.4-aaa"))
    ensemble = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)

    assert not ensemble.load_state(
        tmp_path / "ensemble", {"decision_threshold": run / THRESHOLDS_FILE}, {}
    )


def test_an_ensemble_of_other_runs_than_the_tuned_one_is_refused(
    tmp_path: Path,
) -> None:
    """The estimates of the report describe the output of what was tuned, not a blend."""
    _, run = _tuned(_Study(tmp_path))
    _recorded_inputs(run, ("xgboost", "0.4-bbb"))
    ensemble = _ensemble(decision_threshold=_THRESHOLDS_REFERENCE)

    with pytest.raises(ValueError, match=r"tuned the thresholds on xgboost 0.4-bbb"):
        ensemble.load_state(
            tmp_path / "ensemble", {"decision_threshold": run / THRESHOLDS_FILE}, {}
        )


def test_an_ensemble_blending_more_than_the_tuned_run_is_refused(
    tmp_path: Path,
) -> None:
    _, run = _tuned(_Study(tmp_path))
    _recorded_inputs(run, ("xgboost", "0.4-aaa"))
    blend = ProbabilityEnsembleFeature(
        ProbabilityEnsembleFeature.Inputs(
            (
                Result(feature="xgboost", run_id="0.4-aaa"),
                Result(feature="xgboost", run_id="0.4-bbb"),
            )
        ),
        params={"default_class": 0, "decision_threshold": _THRESHOLDS_REFERENCE},
    )

    with pytest.raises(ValueError, match="blends xgboost 0.4-aaa, xgboost 0.4-bbb"):
        blend.load_state(
            tmp_path / "ensemble", {"decision_threshold": run / THRESHOLDS_FILE}, {}
        )


def test_an_ensemble_still_takes_a_float_and_a_mapping() -> None:
    assert _ensemble(decision_threshold=0.3).params.decision_threshold == 0.3
    mapping = _ensemble(decision_threshold={"0": 1.0, "1": 0.2}).params
    assert mapping.decision_threshold == {0: 1.0, 1: 0.2}


# --- Label controls -------------------------------------------------------------


def _relabeled(study: _Study, relabel: dict[int, int | None]) -> _Study:
    """*study* with each label file rewritten: a class to its target, or dropped."""
    for entry, truth in study.truth.items():
        events: list[Event] = [
            (frame, 0, -1, target)
            for frame, label in enumerate(truth)
            if (target := relabel.get(int(label), int(label))) is not None
        ]
        study.files[entry] = write_sparse_labels(
            study.root / "relabeled" / f"{entry[1]}.npz", events
        )
    return study


@pytest.mark.parametrize(
    ("labels", "relabel"),
    [({"remap": {2: 1}}, {2: 1}), ({"mask": [2]}, {2: None})],
    ids=["remap", "mask"],
)
def test_the_labels_are_read_through_their_controls(
    tmp_path: Path, labels: dict[str, object], relabel: dict[int, int | None]
) -> None:
    controlled = _Study(tmp_path / "controlled", classes=3)
    _, run = _tuned(
        controlled, labels={"kind": "behavior", **labels}, classes=[1], nested=False
    )
    rewritten = _relabeled(_Study(tmp_path / "rewritten", classes=3), relabel)
    _, expected = _tuned(rewritten, classes=[1], nested=False)

    assert read_thresholds(run / THRESHOLDS_FILE) == read_thresholds(
        expected / THRESHOLDS_FILE
    )
    assert _report(run)["n_rows"] == _report(expected)["n_rows"]


def _without_class_two(study: _Study) -> _Study:
    """*study* as a classifier fitted with class 2 masked writes it: no ``prob_2``."""
    study.tables = {
        entry: table.drop(columns=["prob_2"]) for entry, table in study.tables.items()
    }
    return study


def _smoothed_masked_classifier(features: Path) -> Path:
    """A classifier fitted with class 2 masked, then smoothed, as an input run."""
    _ = write_lineage_run(
        features,
        "sequence-classifier",
        "0.1-aaaaaaaaaa",
        {"labels": {"kind": "behavior", "mask": [2]}},
    )
    return write_lineage_run(
        features,
        "smooth-probabilities",
        "0.1-bbbbbbbbbb",
        {"window": 5},
        upstream=[("sequence-classifier", "0.1-aaaaaaaaaa")],
    )


def _tuned_over(
    study: _Study, input_run: Path, **params: object
) -> tuple[TuneThresholdFeature, Path]:
    feature = _feature(nested=False, **params)
    run = study.root / "run"
    assert not feature.load_state(run, {}, study.lookups(run=input_run))
    feature.fit(study.stream())
    feature.save_state(run)
    return feature, run


def test_a_mask_upstream_of_the_input_and_not_here_is_refused_by_class(
    tmp_path: Path,
) -> None:
    study = _without_class_two(_Study(tmp_path, classes=3))
    smoothed = _smoothed_masked_classifier(tmp_path / "features")

    with pytest.raises(ValueError, match=r"classes \[2\].*remap and mask"):
        _ = _tuned_over(study, smoothed)


def test_the_same_mask_here_tunes(tmp_path: Path) -> None:
    study = _without_class_two(_Study(tmp_path, classes=3))
    smoothed = _smoothed_masked_classifier(tmp_path / "features")

    _, run = _tuned_over(study, smoothed, labels={"kind": "behavior", "mask": [2]})

    assert sorted(read_thresholds(run / THRESHOLDS_FILE)) == [0, 1]


def test_without_controls_a_class_the_input_lacks_is_tuned_as_misses(
    tmp_path: Path,
) -> None:
    study = _without_class_two(_Study(tmp_path, classes=3))
    plain = write_lineage_run(
        tmp_path / "features",
        "xgboost",
        "0.4-aaaaaaaaaa",
        {"templates": {"feature": "extract-labeled-templates"}},
    )

    _, run = _tuned_over(study, plain)

    assert sorted(read_thresholds(run / THRESHOLDS_FILE)) == [0, 1]


def test_a_load_that_asks_for_a_fit_reports_the_entries_of_the_fold_table(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, entries=4)
    kept = [(GROUP, "s3"), (GROUP, "s0"), (GROUP, "s2")]
    study.folds = {entry: study.folds[entry] for entry in kept}
    feature = _feature()

    assert not feature.load_state(tmp_path / "run", {}, study.lookups())

    assert reported_fit_entries(feature) == (
        (GROUP, "s0"),
        (GROUP, "s2"),
        (GROUP, "s3"),
    )


def test_an_input_without_a_fold_table_reports_no_fit_entries(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature()

    assert not feature.load_state(tmp_path / "run", {}, study.lookups(fold_table=False))

    assert reported_fit_entries(feature) is None


def test_a_saved_run_reports_no_fit_entries_after_a_load_that_asked_for_a_fit(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, run = _tuned(study)
    feature = _feature()
    assert not feature.load_state(tmp_path / "other", {}, study.lookups())
    assert reported_fit_entries(feature) is not None

    assert feature.load_state(run, {}, study.lookups())

    assert reported_fit_entries(feature) is None


# --- One head of a multi-head classifier ----------------------------------------

HEAD_NAMES = ("attack", "chase", "groom")
ALPHA_ENTRIES: tuple[Entry, ...] = (("alpha-train", "a1"), ("alpha-train", "a2"))
BETA_ENTRY: Entry = ("beta-train", "b1")


def _runs(truth: np.ndarray) -> list[tuple[int, int]]:
    """The ``(start, end)`` of each run of ones in *truth*."""
    edges = np.diff(np.concatenate([[0], truth, [0]]))
    return list(
        zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist())
    )


class _Heads:
    """Entries of two categories with a multi-head output, its labels and its fold table.

    Each entry holds, for two mice, the rows of both pair directions, which score
    ``attack`` and leave ``groom`` NaN, and the self rows of each mouse
    (``id2`` and ``perspective`` of -1), which score ``groom`` and leave ``attack``
    NaN. ``chase`` is scored on no row. The two ``alpha`` entries are in folds 0 and
    1, and the ``beta`` entry in fold 0.
    """

    def __init__(self, root: Path, *, seed: int = 11) -> None:
        self.root = root
        self.category: dict[Entry, str] = {
            **dict.fromkeys(ALPHA_ENTRIES, "alpha"),
            BETA_ENTRY: "beta",
        }
        self.fold = {("alpha-train", "a1"): 0, ("alpha-train", "a2"): 1, BETA_ENTRY: 0}
        self.tables: dict[Entry, pd.DataFrame] = {}
        self.files: dict[Entry, Path] = {}
        self.positive: dict[tuple[Entry, str], np.ndarray] = {}
        self.truth: dict[tuple[Entry, str], np.ndarray] = {}
        rng = np.random.default_rng(seed)
        frames = np.arange(FRAMES)
        for entry in self.category:
            blocks: list[pd.DataFrame] = []
            bouts: list[Interval] = []
            scored: list[Interval] = []
            probabilities: dict[str, list[np.ndarray]] = {"attack": [], "groom": []}
            truths: dict[str, list[np.ndarray]] = {"attack": [], "groom": []}
            for mouse in (0, 1):
                probs, truth = _binary(rng)
                blocks.append(
                    pd.DataFrame(
                        {
                            "frame": frames,
                            "id1": mouse,
                            "id2": 1 - mouse,
                            "perspective": mouse,
                            "prob_attack": probs[:, 1],
                            "prob_chase": rng.random(FRAMES),
                            "prob_groom": np.nan,
                        }
                    )
                )
                bouts += [(mouse, 1 - mouse, 0, a, b) for a, b in _runs(truth)]
                scored.append((mouse, 1 - mouse, 0, 0, FRAMES))
                probabilities["attack"].append(probs[:, 1])
                truths["attack"].append(truth)
            for mouse in (0, 1):
                probs, truth = _binary(rng)
                blocks.append(
                    pd.DataFrame(
                        {
                            "frame": frames,
                            "id1": mouse,
                            "id2": -1,
                            "perspective": -1,
                            "prob_attack": np.nan,
                            "prob_chase": np.nan,
                            "prob_groom": probs[:, 1],
                        }
                    )
                )
                bouts += [(mouse, -1, 2, a, b) for a, b in _runs(truth)]
                scored.append((mouse, -1, 2, 0, FRAMES))
                probabilities["groom"].append(probs[:, 1])
                truths["groom"].append(truth)
            table = pd.concat(blocks, ignore_index=True)
            table["group"], table["sequence"] = entry
            table["category"] = self.category[entry]
            self.tables[entry] = table
            self.files[entry] = write_multi_label_labels(
                root / "labels" / f"{entry[1]}.npz",
                bouts,
                scored,
                names=HEAD_NAMES,
                group=entry[0],
                sequence=entry[1],
            )
            for head in ("attack", "groom"):
                self.positive[(entry, head)] = np.concatenate(probabilities[head])
                self.truth[(entry, head)] = np.concatenate(truths[head])

    def pooled(
        self, head: str, entries: Sequence[Entry]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The probabilities of class 1 and the truth of *head* over *entries*."""
        return (
            np.concatenate([self.positive[(e, head)] for e in entries]),
            np.concatenate([self.truth[(e, head)] for e in entries]),
        )

    def lookups(
        self, *, categories: Mapping[Entry, str] | None = None, category: bool = True
    ) -> dict[str, DependencyLookup]:
        """The lookups of the input, its fold table naming *categories* (the study's by default)."""
        named = self.category if categories is None else categories
        run = self.root / "classifier"
        run.mkdir(parents=True, exist_ok=True)
        lookup: DependencyLookup = {}
        for group, sequence in self.tables:
            output = run / f"{group}__{sequence}.parquet"
            output.write_bytes(b"")
            lookup[(group, sequence)] = output
        table = pd.DataFrame(
            [
                {"group": g, "sequence": s, "fold": fold, "n_rows": FRAMES}
                for (g, s), fold in sorted(self.fold.items())
            ]
        )
        if category:
            table["category"] = [named[(g, s)] for g, s in sorted(self.fold)]
        table.to_parquet(run / "cv_folds.parquet")
        return {"_input_0": lookup, "labels": {**self.files}}

    def stream(self) -> InputStream:
        items = [(f"{g}__{s}", table) for (g, s), table in self.tables.items()]
        return InputStream(lambda: iter(items), n_entries=len(items))


def _on_behavior(params: Mapping[str, object]) -> dict[str, object]:
    """*params* with labels that score the behavior of its ``head``, unless it sets them."""
    head = params.get("head")
    labels = {} if head is None else {"labels": {"kind": "behavior", "behavior": head}}
    return {**labels, **params}


def _tuned_head(
    heads: _Heads,
    name: str = "run",
    *,
    lookups: dict[str, DependencyLookup] | None = None,
    **params: object,
) -> tuple[TuneThresholdFeature, Path]:
    """Fit a step over *heads* with the one-class F1 of the positive class."""
    feature = _feature(
        metric="pooled_f1", classes=[1], nested=False, **_on_behavior(params)
    )
    run = heads.root / name
    assert not feature.load_state(
        run, {}, heads.lookups() if lookups is None else lookups
    )
    feature.fit(heads.stream())
    feature.save_state(run)
    return feature, run


def test_a_head_is_tuned_as_a_binary_problem_on_its_own_rows(tmp_path: Path) -> None:
    heads = _Heads(tmp_path)

    _, run = _tuned_head(heads, head="attack")

    probs, truth = heads.pooled("attack", [*ALPHA_ENTRIES, BETA_ENTRY])
    expected = _best_cut(probs, truth, DEFAULT_GRID)
    assert read_thresholds(run / THRESHOLDS_FILE) == {0: 1.0, 1: expected}
    assert expected < 0.5, "the problem is built so that argmax is the wrong cut"
    report = _report(run)
    assert report["head"] == "attack"
    assert report["n_entries"] == 3
    assert report["n_rows"] == 3 * 2 * FRAMES
    assert report["n_unpredicted"] == 0


def test_a_self_head_tuned_with_no_perspective_reads_only_the_self_rows(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)

    _, run = _tuned_head(heads, head="groom")

    probs, truth = heads.pooled("groom", [*ALPHA_ENTRIES, BETA_ENTRY])
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == _best_cut(
        probs, truth, DEFAULT_GRID
    )
    report = _report(run)
    assert report["n_rows"] == 3 * 2 * FRAMES, (
        "a pair row is labeled with its mouse's grooming, so keeping one adds rows"
    )
    assert report["n_unpredicted"] == 0


def test_rows_with_no_probability_are_dropped_and_their_labeled_rows_are_misses(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    for table in heads.tables.values():
        dropped = (table["perspective"] == 0) & table["frame"].between(10, 29)
        table.loc[dropped, "prob_attack"] = np.nan

    _, missed = _tuned_head(heads, "miss", head="attack")
    _, skipped = _tuned_head(heads, "skip", head="attack", unpredicted="skip")

    assert _report(missed)["n_unpredicted"] == 3 * 20
    assert _report(missed)["n_rows"] == 3 * 2 * FRAMES
    assert _report(skipped)["n_unpredicted"] == 0
    assert _report(skipped)["n_rows"] == 3 * (2 * FRAMES - 20)


def test_a_head_category_tunes_on_the_entries_the_fold_table_gives_it(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    # The other category's entry would read as a miss for each of its labeled rows,
    # and its label file cannot be read: neither is reached.
    heads.tables[BETA_ENTRY] = heads.tables[BETA_ENTRY].iloc[:10].reset_index(drop=True)
    _ = heads.files[BETA_ENTRY].write_bytes(b"not a label file")

    _, run = _tuned_head(heads, head="attack", head_category="alpha")

    probs, truth = heads.pooled("attack", ALPHA_ENTRIES)
    assert read_thresholds(run / THRESHOLDS_FILE)[1] == _best_cut(
        probs, truth, DEFAULT_GRID
    )
    report = _report(run)
    assert report["head_category"] == "alpha"
    assert report["n_entries"] == 2
    assert report["n_rows"] == 2 * 2 * FRAMES
    assert report["n_unpredicted"] == 0


def test_the_category_of_an_entry_is_the_fold_table_s_and_not_its_rows(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    heads.tables[BETA_ENTRY] = heads.tables[BETA_ENTRY].assign(category="alpha")
    _ = heads.files[BETA_ENTRY].write_bytes(b"not a label file")

    _, run = _tuned_head(heads, head="attack", head_category="alpha")

    assert _report(run)["n_entries"] == 2


def test_an_entry_of_the_category_with_no_row_of_the_head_misses_every_labeled_row(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    first = ALPHA_ENTRIES[0]
    heads.tables[first] = heads.tables[first].assign(prob_attack=np.nan)

    _, run = _tuned_head(heads, head="attack", head_category="alpha")

    report = _report(run)
    assert report["n_unpredicted"] == 2 * FRAMES
    assert report["n_rows"] == 2 * 2 * FRAMES


def test_rows_of_another_category_than_the_fold_table_s_are_refused(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    first = ALPHA_ENTRIES[0]
    heads.tables[first] = heads.tables[first].assign(category="beta")

    with pytest.raises(ValueError, match=r"alpha-train/a1.*'beta'.*'alpha'"):
        _tuned_head(heads, head="attack", head_category="alpha")


def test_a_fold_table_without_a_category_is_refused_under_a_head_category(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)

    with pytest.raises(ValueError, match=r"no 'category' column"):
        _tuned_head(
            heads,
            head="attack",
            head_category="alpha",
            lookups=heads.lookups(category=False),
        )


def test_a_fold_table_without_a_category_serves_a_head_with_no_category(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)

    _, run = _tuned_head(heads, head="attack", lookups=heads.lookups(category=False))

    assert _report(run)["n_entries"] == 3


def test_a_category_that_changes_within_an_entry_is_refused(tmp_path: Path) -> None:
    heads = _Heads(tmp_path)
    first = ALPHA_ENTRIES[0]
    table = heads.tables[first].copy()
    table.loc[table["frame"] > 20, "category"] = "beta"
    heads.tables[first] = table

    with pytest.raises(ValueError, match=r"'category'.*'alpha'.*'beta'"):
        _tuned_head(heads, head="attack")


def test_an_input_without_the_probability_of_the_head_is_refused_naming_its_columns(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)

    with pytest.raises(ValueError, match=r"head 'jump'.*'prob_attack'.*'prob_groom'"):
        _tuned_head(heads, head="jump")


def test_an_input_of_behaviors_read_without_a_head_is_refused_naming_head(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)

    with pytest.raises(ValueError, match=r"behavior.*'prob_attack'.*Set head"):
        _tuned_head(heads)


def test_apply_without_a_head_refuses_an_input_of_behaviors(tmp_path: Path) -> None:
    heads = _Heads(tmp_path)
    feature, _ = _tuned(_Study(tmp_path / "plain"))

    with pytest.raises(ValueError, match=r"behavior.*'prob_attack'.*Set head"):
        feature.apply(heads.tables[ALPHA_ENTRIES[0]])


def test_apply_writes_the_rows_of_the_head_with_their_classes_and_category(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    feature, run = _tuned_head(heads, head="attack", head_category="alpha")
    thresholds = read_thresholds(run / THRESHOLDS_FILE)
    table = heads.tables[ALPHA_ENTRIES[0]]

    result = feature.apply(table)

    pair = table.loc[table["id2"] >= 0]
    assert result["frame"].tolist() == pair["frame"].tolist()
    assert result["id1"].tolist() == pair["id1"].tolist()
    assert result["perspective"].tolist() == pair["perspective"].tolist()
    assert set(result["category"]) == {"alpha"}
    assert "prob_attack" not in result.columns
    np.testing.assert_allclose(result["prob_1"], pair["prob_attack"])
    np.testing.assert_allclose(result["prob_0"], 1.0 - pair["prob_attack"])
    probs = result[["prob_0", "prob_1"]].to_numpy()
    assert result["predicted_label"].tolist() == (
        predicted_labels(probs, [0, 1], thresholds, 0).tolist()
    )


def test_apply_writes_an_empty_table_for_an_entry_of_another_category(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    feature, _ = _tuned_head(heads, head="attack", head_category="alpha")

    result = feature.apply(heads.tables[BETA_ENTRY])

    assert result.empty
    assert {"prob_0", "prob_1", "predicted_label", "category"} <= set(result.columns)


def test_a_head_category_needs_a_head() -> None:
    with pytest.raises(ValueError, match=r"head_category 'alpha'.*head is unset"):
        _feature(head_category="alpha")


def test_a_head_is_tuned_with_the_default_class_zero() -> None:
    with pytest.raises(ValueError, match=r"default_class 1.*head 'attack'.*0"):
        _feature(head="attack", default_class=1)


def test_a_head_and_its_category_join_the_identity_only_when_set() -> None:
    plain = set(_feature().params.identity_dump())

    assert set(_feature(head="attack").params.identity_dump()) == plain | {"head"}
    assert set(
        _feature(head="attack", head_category="alpha").params.identity_dump()
    ) == plain | {"head", "head_category"}
    assert TuneThresholdFeature.version == "0.2"


def test_a_cached_head_run_is_applied_with_its_head_and_category(
    tmp_path: Path,
) -> None:
    heads = _Heads(tmp_path)
    feature, run = _tuned_head(heads, head="attack", head_category="alpha")
    again = _feature(**_on_behavior({"head": "attack", "head_category": "alpha"}))

    assert again.load_state(run, {}, heads.lookups())

    table = heads.tables[ALPHA_ENTRIES[1]]
    pd.testing.assert_frame_equal(again.apply(table), feature.apply(table))
