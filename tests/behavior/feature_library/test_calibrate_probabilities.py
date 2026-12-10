"""``calibrate-probabilities``: calibrating a classifier's out-of-fold probabilities.

The step reads one classifier run through ``inputs``, so these tests build the
table the engine would hand it from real parquet files, and a fold table and
label files beside the outputs. The probabilities are written from a known
miscalibration: the model's logit is a multiple of the true logit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.calibrate_probabilities import (
    CALIBRATION_REPORT_FILE,
    CalibrateProbabilitiesFeature,
)
from mosaic.behavior.feature_library.classifier_common import FOLD_TABLE_FILE
from mosaic.behavior.feature_library.probability_ensemble import (
    ProbabilityEnsembleFeature,
)
from mosaic.behavior.feature_library.smooth_probabilities import (
    SmoothProbabilitiesFeature,
)
from mosaic.behavior.feature_library.tune_threshold import TuneThresholdFeature
from mosaic.core.pipeline.fit_scope import reported_fit_entries
from mosaic.core.pipeline.types import DependencyLookup, InputStream, Result
from tests.helpers import Event, write_sparse_labels

GROUP = "g"
FRAMES = 600
GAIN = 3.0
"""How many times the model's logit exceeds the true logit: it is overconfident."""
Entry = tuple[str, str]
METHODS = ("platt", "isotonic")


def _inputs() -> CalibrateProbabilitiesFeature.Inputs:
    return CalibrateProbabilitiesFeature.Inputs(
        (Result(feature="xgboost", run_id="0.4-aaa"),)
    )


def _feature(**params: object) -> CalibrateProbabilitiesFeature:
    return CalibrateProbabilitiesFeature(
        _inputs(), params={"default_class": 0, **params}
    )


def _softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def _miscalibrated(
    rng: np.random.Generator, classes: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The model's probabilities and the truth drawn from the true ones.

    The true logits spread widely, and the model reports ``GAIN`` times them.
    """
    true_logits = rng.normal(0.0, 1.2, (FRAMES, classes))
    true_probs = _softmax(true_logits)
    cumulative = true_probs.cumsum(axis=1)
    draw = rng.random((FRAMES, 1))
    truth = (draw > cumulative).sum(axis=1).astype(np.int64)
    return _softmax(true_logits * GAIN), np.minimum(truth, classes - 1)


def _output(probs: npt.NDArray[np.float64], entry: Entry) -> pd.DataFrame:
    """One classifier's output for one entry: identity, ``prob_<class>``, ``predicted_label``."""
    table = pd.DataFrame(
        {
            "frame": np.arange(len(probs)),
            "id": 0,
            "group": entry[0],
            "sequence": entry[1],
        }
    )
    for column in range(probs.shape[1]):
        table[f"prob_{column}"] = probs[:, column]
    table["predicted_label"] = np.argmax(probs, axis=1)
    return table


class _Study:
    """Entries with probabilities, labels and a fold table, as the engine would hand them."""

    def __init__(
        self,
        root: Path,
        *,
        entries: int = 6,
        folds: int = 3,
        classes: int = 2,
        seed: int = 11,
        flip_fold: int | None = None,
    ) -> None:
        self.root = root
        self.classes = classes
        self.tables: dict[Entry, pd.DataFrame] = {}
        self.truth: dict[Entry, npt.NDArray[np.int64]] = {}
        self.files: DependencyLookup = {}
        rng = np.random.default_rng(seed)
        for index in range(entries):
            entry = (GROUP, f"s{index}")
            probs, truth = _miscalibrated(rng, classes)
            if flip_fold is not None and index % folds == flip_fold:
                truth = (classes - 1 - truth).astype(np.int64)
            self.add(entry, probs, truth)
        self.folds = {entry: index % folds for index, entry in enumerate(self.tables)}

    def add(
        self, entry: Entry, probs: npt.NDArray[np.float64], truth: npt.NDArray[np.int64]
    ) -> None:
        """Add an entry's table and labels. The fold table is dealt in ``__init__``."""
        self.tables[entry] = _output(probs, entry)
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
        folds: dict[Entry, int] | None = None,
    ) -> dict[str, DependencyLookup]:
        """The lookups of the input, with a fold table of entries or of *blocks*."""
        run = self.root / "classifier" if run is None else run
        run.mkdir(parents=True, exist_ok=True)
        lookup: DependencyLookup = {}
        for group, sequence in self.tables:
            output = run / f"{group}__{sequence}.parquet"
            output.write_bytes(b"")
            lookup[(group, sequence)] = output
        fold_of = self.folds if folds is None else folds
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
                    for g, s in sorted(fold_of)
                    for start, stop, fold in blocks
                ]
            ).to_parquet(run / FOLD_TABLE_FILE)
        elif fold_table:
            pd.DataFrame(
                [
                    {"group": g, "sequence": s, "fold": fold, "n_rows": FRAMES}
                    for (g, s), fold in sorted(fold_of.items())
                ]
            ).to_parquet(run / FOLD_TABLE_FILE)
        return {"_input_0": lookup, "labels": self.files}

    def stream(self, order: Sequence[Entry] | None = None) -> InputStream:
        keys = list(self.tables) if order is None else list(order)
        items = [(f"{g}__{s}", self.tables[(g, s)]) for g, s in keys]
        return InputStream(lambda: iter(items), n_entries=len(items))


def _fitted(
    study: _Study,
    name: str = "run",
    lookups: dict[str, DependencyLookup] | None = None,
    **params: object,
) -> tuple[CalibrateProbabilitiesFeature, Path]:
    """Fit a step over *study* and save its state under ``study.root / name``."""
    feature = _feature(**params)
    run = study.root / name
    given = study.lookups() if lookups is None else lookups
    assert not feature.load_state(run, {}, given)
    feature.fit(study.stream())
    feature.save_state(run)
    return feature, run


def _calibrated(
    feature: CalibrateProbabilitiesFeature, study: _Study
) -> dict[Entry, pd.DataFrame]:
    return {entry: feature.apply(table.copy()) for entry, table in study.tables.items()}


def _probabilities(table: pd.DataFrame) -> npt.NDArray[np.float64]:
    columns = sorted(c for c in table.columns if c.startswith("prob_"))
    return table[columns].to_numpy(dtype=np.float64)


def _brier(probs: npt.NDArray[np.float64], truth: npt.NDArray[np.int64]) -> float:
    """The mean over rows of the squared distance to the one-hot truth."""
    onehot = np.eye(probs.shape[1])[truth]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def _pooled_brier(
    tables: dict[Entry, pd.DataFrame],
    truth: dict[Entry, npt.NDArray[np.int64]],
    entries: Sequence[Entry],
) -> float:
    probs = np.concatenate([_probabilities(tables[e]) for e in entries])
    return _brier(probs, np.concatenate([truth[e] for e in entries]))


def _report(run: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((run / CALIBRATION_REPORT_FILE).read_text())
    return report


# --- The Brier score --------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("classes", [2, 3])
def test_calibrated_probabilities_have_a_lower_brier_score_than_the_model_writes(
    tmp_path: Path, method: str, classes: int
) -> None:
    study = _Study(tmp_path, classes=classes)
    feature, _ = _fitted(study, method=method)

    after = _calibrated(feature, study)

    entries = sorted(study.folds)
    raw = _pooled_brier(study.tables, study.truth, entries)
    calibrated = _pooled_brier(after, study.truth, entries)
    assert calibrated < raw - 0.02, (raw, calibrated)


@pytest.mark.parametrize("method", METHODS)
def test_an_entry_outside_the_fold_table_is_calibrated_by_the_map_of_every_fold(
    tmp_path: Path, method: str
) -> None:
    study = _Study(tmp_path)
    outside = (GROUP, "new")
    probs, truth = _miscalibrated(np.random.default_rng(99), 2)
    study.add(outside, probs, truth)
    feature, _ = _fitted(study, method=method, lookups=study.lookups())

    after = _calibrated(feature, study)

    assert _brier(_probabilities(after[outside]), truth) < _brier(probs, truth) - 0.02


def test_a_platt_map_recovers_a_known_logit_scale(tmp_path: Path) -> None:
    """Probabilities that are the true logit divided by 2 come back as the true logit."""
    rng = np.random.default_rng(3)
    study = _Study(tmp_path, entries=0)
    for index in range(3):
        true = rng.normal(0.0, 1.5, 4000)
        positive = 1.0 / (1.0 + np.exp(-true))
        truth = (rng.random(true.size) < positive).astype(np.int64)
        seen = 1.0 / (1.0 + np.exp(-true / 2.0))
        study.add((GROUP, f"s{index}"), np.column_stack([1 - seen, seen]), truth)
    study.folds = {entry: index for index, entry in enumerate(study.tables)}
    feature, _ = _fitted(study, normalize=False)

    out = feature.apply(study.tables[(GROUP, "s0")].copy())

    seen = study.tables[(GROUP, "s0")]["prob_1"].to_numpy()
    logit = np.log(seen / (1.0 - seen))
    expected = 1.0 / (1.0 + np.exp(-2.0 * logit))
    assert np.abs(out["prob_1"].to_numpy() - expected).max() < 0.04


# --- A row is calibrated by a map that did not see it ----------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_row_is_calibrated_by_a_map_fitted_without_its_fold(
    tmp_path: Path, method: str
) -> None:
    """Flipping every label of fold 0 leaves fold 0's calibrated rows as they were."""
    plain = _Study(tmp_path / "plain")
    flipped = _Study(tmp_path / "flipped", flip_fold=0)
    left, _ = _fitted(plain, method=method)
    right, _ = _fitted(flipped, method=method)

    a, b = _calibrated(left, plain), _calibrated(right, flipped)

    for entry, fold in plain.folds.items():
        same = np.array_equal(_probabilities(a[entry]), _probabilities(b[entry]))
        assert same == (fold == 0), (entry, fold)


@pytest.mark.parametrize("method", METHODS)
def test_a_block_table_gives_each_row_the_map_of_its_block(
    tmp_path: Path, method: str
) -> None:
    """Flipping the labels of block 0 leaves block 0's calibrated rows as they were."""
    blocks = [(0, 200, 0), (200, 400, 1), (400, 600, 2)]
    plain = _Study(tmp_path / "plain")
    flipped = _Study(tmp_path / "flipped")
    for entry, truth in plain.truth.items():
        changed = truth.copy()
        changed[:200] = 1 - changed[:200]
        flipped.truth[entry] = changed
        events: list[Event] = [(f, 0, -1, int(v)) for f, v in enumerate(changed)]
        flipped.files[entry] = write_sparse_labels(
            flipped.root / "labels" / f"{entry[1]}.npz", events
        )
    left, _ = _fitted(plain, method=method, lookups=plain.lookups(blocks=blocks))
    right, _ = _fitted(flipped, method=method, lookups=flipped.lookups(blocks=blocks))

    a, b = _calibrated(left, plain), _calibrated(right, flipped)

    for entry in plain.tables:
        assert np.array_equal(
            _probabilities(a[entry])[:200], _probabilities(b[entry])[:200]
        ), "block 0 is calibrated without a label of block 0"
        assert not np.array_equal(
            _probabilities(a[entry])[200:], _probabilities(b[entry])[200:]
        )


# --- Determinism ------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_the_same_params_and_inputs_give_the_same_outputs_in_any_entry_order(
    tmp_path: Path, method: str
) -> None:
    study = _Study(tmp_path)
    first, run = _fitted(study, method=method)
    second = _feature(method=method)
    assert not second.load_state(tmp_path / "again", {}, study.lookups())
    second.fit(study.stream(order=sorted(study.tables, reverse=True)))
    second.save_state(tmp_path / "again")

    a, b = _calibrated(first, study), _calibrated(second, study)

    for entry in study.tables:
        pd.testing.assert_frame_equal(a[entry], b[entry])
    assert _report(run) == _report(tmp_path / "again")


def test_the_run_id_is_the_same_for_the_same_params() -> None:
    assert _feature().params.identity_dump() == _feature().params.identity_dump()
    assert (
        _feature(method="isotonic").params.identity_dump()
        != _feature().params.identity_dump()
    )


def test_a_saved_run_loads_as_a_cache_and_calibrates_alike(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    fitted, run = _fitted(study, method="isotonic")

    loaded = _feature(method="isotonic")
    assert loaded.load_state(run, {}, study.lookups())

    for table in study.tables.values():
        pd.testing.assert_frame_equal(
            fitted.apply(table.copy()), loaded.apply(table.copy())
        )


# --- The output ---------------------------------------------------------------------


def test_the_output_holds_the_identity_the_classes_and_the_label(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    feature, run = _fitted(study)
    entry = (GROUP, "s0")

    out = feature.apply(study.tables[entry].copy())

    assert set(out.columns) == set(study.tables[entry].columns)
    assert (out["frame"] == study.tables[entry]["frame"]).all()
    expected = np.argmax(_probabilities(out), axis=1)
    assert (out["predicted_label"].to_numpy() == expected).all()
    assert np.allclose(_probabilities(out).sum(axis=1), 1.0)
    saved = pd.read_parquet(run / FOLD_TABLE_FILE)
    given = pd.read_parquet(tmp_path / "classifier" / FOLD_TABLE_FILE)
    pd.testing.assert_frame_equal(saved, given[list(saved.columns)])


def test_the_rows_keep_their_class_sum_only_while_they_are_normalized(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path, classes=3)
    kept, _ = _fitted(study, normalize=False, name="loose")
    summed, _ = _fitted(study, normalize=True, name="tight")
    table = study.tables[(GROUP, "s0")]

    loose = _probabilities(kept.apply(table.copy())).sum(axis=1)
    tight = _probabilities(summed.apply(table.copy())).sum(axis=1)

    assert np.allclose(tight, 1.0)
    assert not np.allclose(loose, 1.0)


def test_a_row_with_no_probability_stays_without_one_and_takes_the_default_class(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    feature, _ = _fitted(study, default_class=1)
    table = study.tables[(GROUP, "s0")].copy()
    table.loc[3, ["prob_0", "prob_1"]] = np.nan

    out = feature.apply(table)

    probs = _probabilities(out)
    assert np.isnan(probs[3]).all()
    assert out["predicted_label"].to_numpy()[3] == 1
    assert np.isfinite(np.delete(probs, 3, axis=0)).all()


def test_the_report_gives_the_brier_score_before_and_after_by_class(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, run = _fitted(study)

    report = _report(run)

    assert report["method"] == "platt"
    assert report["n_entries"] == len(study.folds)
    assert report["n_rows"] == len(study.folds) * FRAMES
    assert report["brier"]["calibrated"] < report["brier"]["raw"]
    assert set(report["per_class"]) == {"0", "1"}
    for row in report["per_class"].values():
        assert row["brier_calibrated"] < row["brier_raw"]


# --- What the step refuses ---------------------------------------------------------


def test_a_fit_without_a_fold_table_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups(fold_table=False))

    with pytest.raises(ValueError, match=r"cv_folds"):
        feature.fit(study.stream())


def test_a_single_fold_has_no_other_fold_to_fit_on(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    one = dict.fromkeys(study.folds, 0)
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups(folds=one))

    with pytest.raises(ValueError, match=r"at least two folds"):
        feature.fit(study.stream())


def test_a_class_without_a_positive_row_out_of_fold_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    for entry, truth in study.truth.items():
        study.truth[entry] = np.zeros_like(truth)
        events: list[Event] = [(f, 0, -1, 0) for f in range(len(truth))]
        study.files[entry] = write_sparse_labels(
            tmp_path / "labels" / f"{entry[1]}.npz", events
        )
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups())

    with pytest.raises(ValueError, match=r"no labeled out-of-fold row"):
        feature.fit(study.stream())


def test_a_scope_that_misses_a_fold_entry_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, study.lookups())
    kept = sorted(study.tables)[:-1]

    with pytest.raises(ValueError, match=r"not in this step's scope"):
        feature.fit(study.stream(order=kept))


def test_one_probability_column_per_behavior_is_refused(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature, _ = _fitted(study)
    table = study.tables[(GROUP, "s0")].rename(
        columns={"prob_0": "prob_attack", "prob_1": "prob_mount"}
    )

    with pytest.raises(ValueError, match=r"one prob_ column per behavior"):
        feature.apply(table)


def test_the_step_takes_one_input() -> None:
    with pytest.raises(ValueError, match=r"reads one classifier run"):
        _ = CalibrateProbabilitiesFeature.Inputs(
            (
                Result(feature="xgboost", run_id="0.4-aaa"),
                Result(feature="xgboost", run_id="0.4-bbb"),
            )
        )


def test_the_step_pins_its_fit_to_the_entries_of_the_fold_table(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    feature, _ = _fitted(study)

    assert CalibrateProbabilitiesFeature.scope_dependent is False
    assert CalibrateProbabilitiesFeature.fit_set_pinned_by == "inputs"
    assert reported_fit_entries(feature) == tuple(sorted(study.folds))


# --- Downstream steps take its output as they take a classifier's --------------------


def test_tune_threshold_reads_the_calibrated_run_and_its_fold_table(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    feature, run = _fitted(study)
    calibrated = _Study(tmp_path / "calibrated")
    calibrated.tables = _calibrated(feature, study)
    calibrated.truth = study.truth
    calibrated.files = study.files
    calibrated.folds = study.folds
    tuner = TuneThresholdFeature(
        TuneThresholdFeature.Inputs(
            (Result(feature="calibrate-probabilities", run_id="0.1-a"),)
        ),
        params={"default_class": 0, "metric": "pooled_f1", "classes": [1]},
    )
    lookups = calibrated.lookups(run=run)
    lookups["_input_0"] = {
        entry: run / f"{entry[0]}__{entry[1]}.parquet" for entry in study.tables
    }

    assert not tuner.load_state(tmp_path / "tuned", {}, lookups)
    tuner.fit(calibrated.stream())

    assert tuner.fitted_entries == tuple(sorted(study.folds))


def test_smooth_probabilities_finds_the_fold_table_of_the_calibrated_run(
    tmp_path: Path,
) -> None:
    study = _Study(tmp_path)
    _, run = _fitted(study)
    smoother = SmoothProbabilitiesFeature(
        SmoothProbabilitiesFeature.Inputs(
            (Result(feature="calibrate-probabilities", run_id="0.1-a"),)
        ),
        params={"default_class": 0},
    )
    lookups: dict[str, DependencyLookup] = {
        "_input_0": {
            entry: run / f"{entry[0]}__{entry[1]}.parquet" for entry in study.tables
        }
    }

    assert not smoother.load_state(tmp_path / "smooth", {}, lookups)
    smoother.save_state(tmp_path / "smooth")

    given = pd.read_parquet(run / FOLD_TABLE_FILE)
    saved = pd.read_parquet(tmp_path / "smooth" / FOLD_TABLE_FILE)
    pd.testing.assert_frame_equal(given, saved)


def test_probability_ensemble_blends_calibrated_runs(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    feature, _ = _fitted(study)
    entry = (GROUP, "s0")
    out = feature.apply(study.tables[entry].copy())
    ensemble = ProbabilityEnsembleFeature(
        ProbabilityEnsembleFeature.Inputs(
            (
                Result(feature="calibrate-probabilities", run_id="0.1-a"),
                Result(feature="calibrate-probabilities", run_id="0.1-b"),
            )
        ),
        params={"default_class": 0},
    )
    merged = out.copy()
    merged["prob_0__1"] = out["prob_0"]
    merged["prob_1__1"] = out["prob_1"]

    assert not ensemble.load_state(tmp_path / "blend", {}, {})
    ensemble.fit(InputStream(lambda: iter([]), n_entries=0))
    blended = ensemble.apply(merged)

    assert np.allclose(blended["prob_1"], out["prob_1"])
