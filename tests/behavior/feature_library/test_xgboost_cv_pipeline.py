"""`xgboost` cross-validation as recipe steps: screening on the training groups, then the test groups.

The screening request scopes the classifier to the training groups, and one
`evaluate-labels` step over them is the pooled out-of-fold score. The final request
widens the same step to the test groups, which is the same run, so the model is a cache
hit and only the added entries are computed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sklearn.metrics import f1_score  # pyright: ignore[reportUnknownVariableType]
from xgboost import XGBClassifier

from mosaic.behavior.feature_library.helpers import entry_identity
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.dataset import Dataset
from mosaic.core.evaluation import (
    LABEL_COLUMN,
    PREDICTION_COLUMN,
    EvaluationReport,
    align_predictions_to_labels,
)
from mosaic.core.pipeline.graph import PipelineRun, Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.types import ResultColumn
from mosaic.core.scope import Scope
from tests.helpers import CONVERT_LABELS_STEP, CONVERT_TRACKS_STEP, calms21_dataset

TRAIN, TEST = Scope(groups=["train"]), Scope(groups=["test"])
BOTH = Scope(groups=["train", "test"])
TRAIN_ENTRIES = [("train", f"s{i}") for i in range(1, 7)]
TEST_ENTRIES = [("test", "t1"), ("test", "t2")]


def dataset(base: Path) -> Dataset:
    return calms21_dataset(
        base,
        {
            "train": {"a": {name: 240 for _, name in TRAIN_ENTRIES}},
            "test": {"a": {name: 240 for _, name in TEST_ENTRIES}},
        },
        seed=11,
        n_classes=3,
    )


def recipe(**classifier: object) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "cross-validated",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                {
                    "id": "heading",
                    "type": "feature",
                    "feature": "heading",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                    "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
                },
                {
                    "id": "pairs",
                    "type": "feature",
                    "feature": "pair-position",
                    "inputs": ["tracks", {"step": "heading"}],
                    "tracks": {"step": "tracks"},
                },
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "pairs"}],
                    "params": {
                        "labels": {"step": "labels"},
                        "n_total": 300,
                        "test_fraction": 0.0,
                    },
                },
                {
                    "id": "classifier",
                    "type": "feature",
                    "feature": "xgboost",
                    "inputs": [{"step": "pairs"}],
                    "params": {
                        "templates": {"step": "labeled"},
                        "default_class": 0,
                        "n_estimators": 5,
                        "n_jobs": 1,
                        "cv_folds": 3,
                        **classifier,
                    },
                },
                {
                    "id": "evaluate",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "classifier"}],
                    "params": {
                        "labels": {"step": "labels"},
                        "perspective": 0,
                        "average_over": [0, 1, 2],
                    },
                },
            ],
        }
    )


SCREENING = {"labeled": TRAIN, "classifier": TRAIN, "evaluate": TRAIN}
FINAL = {"labeled": TRAIN, "classifier": BOTH, "evaluate": TEST}


@pytest.fixture
def fit_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per `XGBClassifier.fit`."""
    calls: list[int] = []
    original = XGBClassifier.fit

    def spy(self: XGBClassifier, X: Any, y: Any, **kwargs: Any) -> XGBClassifier:
        calls.append(len(calls))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(XGBClassifier, "fit", spy)
    return calls


@pytest.fixture
def fit_invocations(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per `XgboostFeature.fit`."""
    calls: list[int] = []
    original = XgboostFeature.fit

    def spy(self: XgboostFeature, inputs: Any) -> None:
        calls.append(len(calls))
        original(self, inputs)

    monkeypatch.setattr(XgboostFeature, "fit", spy)
    return calls


@pytest.fixture
def scored(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The entry of every `XgboostFeature.apply`."""
    entries: list[tuple[str, str]] = []
    original = XgboostFeature.apply

    def spy(self: XgboostFeature, df: pd.DataFrame) -> pd.DataFrame:
        entries.append(entry_identity(df))
        return original(self, df)

    monkeypatch.setattr(XgboostFeature, "apply", spy)
    return entries


def classifier_root(ds: Dataset, run: PipelineRun) -> Path:
    outcome = next(o for o in run.outcomes if o.step_id == "classifier")
    planned = plan_pipeline(ds, recipe(), step_scopes=SCREENING).step("classifier")
    return ds.get_root("features") / planned.storage_name / str(outcome.run_id)


def test_the_screening_run_fits_the_folds_and_the_full_model_in_one_fit(
    tmp_path: Path,
    fit_calls: list[int],
    fit_invocations: list[int],
    scored: list[tuple[str, str]],
) -> None:
    ds = dataset(tmp_path / "ds")

    run = run_pipeline(ds, recipe(), step_scopes=SCREENING)

    assert [outcome.state for outcome in run.outcomes] == ["ran"] * 7
    assert len(fit_invocations) == 1
    assert len(fit_calls) == 3 + 1
    assert sorted(scored) == sorted(TRAIN_ENTRIES)
    folds = pd.read_parquet(classifier_root(ds, run) / "cv_folds.parquet")
    assert sorted(zip(folds["group"], folds["sequence"])) == sorted(TRAIN_ENTRIES)
    assert sorted(folds["fold"].value_counts().tolist()) == [2, 2, 2]


def test_a_rerun_fits_nothing_and_keeps_its_run_id(
    tmp_path: Path, fit_calls: list[int], fit_invocations: list[int]
) -> None:
    ds = dataset(tmp_path / "ds")
    first = run_pipeline(ds, recipe(), step_scopes=SCREENING)
    fitted = len(fit_calls)

    again = run_pipeline(ds, recipe(), step_scopes=SCREENING)

    assert len(fit_invocations) == 1
    assert len(fit_calls) == fitted
    assert [o.run_id for o in again.outcomes] == [o.run_id for o in first.outcomes]


def test_widening_to_the_test_groups_keeps_the_run_and_computes_only_the_added_entries(
    tmp_path: Path, fit_calls: list[int], scored: list[tuple[str, str]]
) -> None:
    ds = dataset(tmp_path / "ds")
    first = run_pipeline(ds, recipe(), step_scopes=SCREENING)
    fitted, applied = len(fit_calls), len(scored)

    widened = run_pipeline(ds, recipe(), step_scopes=FINAL)

    run_id = {o.step_id: o.run_id for o in first.outcomes}["classifier"]
    assert {o.step_id: o.run_id for o in widened.outcomes}["classifier"] == run_id
    assert len(fit_calls) == fitted
    assert sorted(scored[applied:]) == sorted(TEST_ENTRIES)
    planned = plan_pipeline(ds, recipe(), step_scopes=FINAL).step("classifier")
    rows = feature_index(feature_index_path(ds, planned.storage_name)).read(
        run_id=run_id
    )
    assert sorted(zip(rows["group"], rows["sequence"])) == sorted(
        TRAIN_ENTRIES + TEST_ENTRIES
    )


def test_an_invocation_over_the_test_groups_alone_applies_the_cached_model(
    tmp_path: Path, fit_calls: list[int], scored: list[tuple[str, str]]
) -> None:
    ds = dataset(tmp_path / "ds")
    first = run_pipeline(ds, recipe(), step_scopes=SCREENING)
    fitted, applied = len(fit_calls), len(scored)

    later = run_pipeline(
        ds, recipe(), step_scopes={**SCREENING, "classifier": TEST, "evaluate": TEST}
    )

    ids = {o.step_id: o.run_id for o in first.outcomes}
    assert {o.step_id: o.run_id for o in later.outcomes}["classifier"] == ids[
        "classifier"
    ]
    assert len(fit_calls) == fitted
    assert sorted(scored[applied:]) == sorted(TEST_ENTRIES)


def test_the_pooled_out_of_fold_score_is_the_f1_of_the_concatenated_predictions(
    tmp_path: Path,
) -> None:
    ds = dataset(tmp_path / "ds")
    run = run_pipeline(ds, recipe(), step_scopes=SCREENING)
    outcomes = {o.step_id: o for o in run.outcomes}
    planned = plan_pipeline(ds, recipe(), step_scopes=SCREENING)
    features = ds.get_root("features")
    evaluate = features / planned.step("evaluate").storage_name
    report = EvaluationReport.model_validate_json(
        (evaluate / str(outcomes["evaluate"].run_id) / "metrics.json").read_text()
    )

    aligned = align_predictions_to_labels(
        ds,
        ResultColumn(
            feature=planned.step("classifier").storage_name,
            column="predicted_label",
            run_id=str(outcomes["classifier"].run_id),
        ),
        scope=TRAIN,
        perspective=0,
    )

    assert report.n_entries == len(TRAIN_ENTRIES)
    assert report.n_scored == len(aligned.frame)
    pooled = f1_score(
        aligned.frame[LABEL_COLUMN],
        aligned.frame[PREDICTION_COLUMN],
        labels=[0, 1, 2],
        average="macro",
    )
    assert report.macro_f1 == pytest.approx(pooled)


@pytest.mark.parametrize(
    "changed",
    [
        {"cv_folds": 4},
        {"cv_folds": 3, "cv_seed": 1},
        {"cv_folds": 3, "random_state": 7},
    ],
    ids=["folds", "seed", "random_state"],
)
def test_the_folds_and_their_seed_are_part_of_the_run_id(
    tmp_path: Path, changed: dict[str, object]
) -> None:
    ds = dataset(tmp_path / "ds")
    _ = run_pipeline(ds, recipe(), step_scopes=SCREENING)

    base = plan_pipeline(ds, recipe(), step_scopes=SCREENING).step("classifier")
    other = plan_pipeline(ds, recipe(**changed), step_scopes=SCREENING).step(
        "classifier"
    )

    assert base.run_id is not None
    assert other.run_id != base.run_id


def test_a_run_recorded_before_the_folds_is_reported_by_reconcile_and_left_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mosaic reconcile` rebuilds a run from its `params.json`, which names no `cv_folds`.

    The rebuilt feature now hashes `cv_folds` and `cv_seed` at their defaults, so a 0.2
    run no longer reproduces its own identifier. The pass reports it, as it does any
    run whose feature gained a hashed field, and moves nothing: the run keeps its
    directory and its 0.2 prefix, and no run of 0.3 shares its name.
    """
    import json

    ds = dataset(tmp_path / "ds")
    base = recipe().model_dump(mode="json")
    for step in base["steps"]:
        if step["id"] == "classifier":
            del step["params"]["cv_folds"]
    without_folds = Recipe.model_validate(base)
    dump = XgboostFeature.Params.identity_dump

    def as_of_0_2(self: XgboostFeature.Params) -> dict[str, object]:
        record = dump(self)
        for field in ("cv_folds", "cv_seed"):
            del record[field]
        return record

    monkeypatch.setattr(XgboostFeature, "version", "0.2")
    monkeypatch.setattr(XgboostFeature.Params, "identity_dump", as_of_0_2)
    run = run_pipeline(ds, without_folds, step_scopes=SCREENING)
    monkeypatch.undo()
    run_id = str({o.step_id: o for o in run.outcomes}["classifier"].run_id)
    storage = (
        plan_pipeline(ds, without_folds, step_scopes=SCREENING)
        .step("classifier")
        .storage_name
    )
    root = ds.get_root("features") / storage / run_id
    recorded = json.loads((root / "params.json").read_text())
    for field in ("cv_folds", "cv_seed", "n_jobs", "device"):
        del recorded["_params"][field]
    (root / "params.json").write_text(json.dumps(recorded))

    report = ds.reconcile(only=("features",), apply=True)

    finding = next(f for f in report.findings if f.old_address == run_id)
    assert (finding.verdict, finding.action) == (
        "unresolvable_pre_provenance",
        "reported",
    )
    assert root.exists()
    assert sorted(p.name for p in root.parent.iterdir() if p.is_dir()) == [run_id]


def single_sequence_dataset(base: Path) -> Dataset:
    """One training sequence, so that holding sequences out leaves nothing to fit."""
    return calms21_dataset(
        base,
        {"train": {"a": {"s1": 600}}, "test": {"a": {"t1": 240}}},
        seed=11,
        n_classes=3,
    )


def test_one_training_sequence_has_a_cross_validated_score_by_block(
    tmp_path: Path, fit_calls: list[int], scored: list[tuple[str, str]]
) -> None:
    """`cv_unit="block"` cuts the sequence, so each block is scored by a model that never saw it."""
    ds = single_sequence_dataset(tmp_path / "ds")
    by_block = recipe(cv_unit="block", cv_blocks_per_sequence=6, cv_gap_frames=5)

    with pytest.raises(ValueError, match="1 train entries into 3"):
        run_pipeline(ds, recipe(), step_scopes=SCREENING)

    run = run_pipeline(ds, by_block, step_scopes=SCREENING)

    outcomes = {o.step_id: o for o in run.outcomes}
    assert [outcomes[step].state for step in ("classifier", "evaluate")] == ["ran"] * 2
    assert len(fit_calls) == 3 + 1
    assert scored == [("train", "s1")]
    planned = plan_pipeline(ds, by_block, step_scopes=SCREENING)
    root = (
        ds.get_root("features")
        / planned.step("classifier").storage_name
        / str(outcomes["classifier"].run_id)
    )
    folds = pd.read_parquet(root / "cv_folds.parquet")
    assert len(folds) == 6
    assert set(folds["fold"]) == {0, 1, 2}
    assert folds["start"].is_monotonic_increasing
    templates_root = (
        ds.get_root("features")
        / planned.step("labeled").storage_name
        / str(outcomes["labeled"].run_id)
    )
    provenance = pd.read_parquet(templates_root / "template_provenance.parquet")
    assert provenance.loc[0, "labeled_start"] == folds["start"].min()
    assert provenance.loc[0, "labeled_stop"] == folds["stop"].max()
    report = EvaluationReport.model_validate_json(
        (
            ds.get_root("features")
            / planned.step("evaluate").storage_name
            / str(outcomes["evaluate"].run_id)
            / "metrics.json"
        ).read_text()
    )
    assert report.n_entries == 1
    assert report.n_scored > 0


RECORDING = [("rec", f"r{i}") for i in range(1, 5)]
SOLO = [("solo", "s1"), ("solo", "s2"), ("solo", "s3")]
RECORDED = Scope(groups=["rec", "solo"])
RECORDED_SCOPES = {"labeled": RECORDED, "classifier": RECORDED, "evaluate": RECORDED}


def divided_dataset(base: Path, *, declared: bool) -> Dataset:
    """Four sequences of group `rec` and two of group `solo`, `rec` declared continuous."""
    ds = calms21_dataset(
        base,
        {
            "rec": {"a": {name: 240 for _, name in RECORDING}},
            "solo": {"a": {name: 240 for _, name in SOLO}},
        },
        seed=11,
        n_classes=3,
    )
    if declared:
        ds.set_continuous_groups(["rec"])
    return ds


def folds_of(ds: Dataset, run: PipelineRun) -> dict[tuple[str, str], int]:
    outcome = next(o for o in run.outcomes if o.step_id == "classifier")
    planned = plan_pipeline(ds, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)
    root = ds.get_root("features") / planned.step("classifier").storage_name
    table = pd.read_parquet(root / str(outcome.run_id) / "cv_folds.parquet")
    return dict(zip(zip(table["group"], table["sequence"]), table["fold"]))


def classifier_run_id(run: PipelineRun) -> str:
    return str(next(o for o in run.outcomes if o.step_id == "classifier").run_id)


def test_the_sequences_of_a_divided_recording_fall_in_one_fold(tmp_path: Path) -> None:
    ds = divided_dataset(tmp_path / "ds", declared=True)

    run = run_pipeline(ds, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)

    fold_of = folds_of(ds, run)
    assert sorted(fold_of) == sorted(RECORDING + SOLO)
    assert len({fold_of[entry] for entry in RECORDING}) == 1
    assert {fold_of[entry] for entry in SOLO} == {1 - fold_of[RECORDING[0]]}


def test_an_undeclared_recording_is_dealt_by_sequence_under_another_run_id(
    tmp_path: Path,
) -> None:
    declared = divided_dataset(tmp_path / "declared", declared=True)
    plain = divided_dataset(tmp_path / "plain", declared=False)

    divided = run_pipeline(declared, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)
    undivided = run_pipeline(plain, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)

    assert len({folds_of(plain, undivided)[entry] for entry in RECORDING}) == 2
    assert classifier_run_id(divided) != classifier_run_id(undivided)


def test_a_training_set_without_a_divided_recording_keeps_its_run_id(
    tmp_path: Path,
) -> None:
    solo = Scope(groups=["solo"])
    scopes = {"labeled": solo, "classifier": solo, "evaluate": solo}
    declared = divided_dataset(tmp_path / "declared", declared=True)
    plain = divided_dataset(tmp_path / "plain", declared=False)

    with_recording = run_pipeline(declared, recipe(cv_folds=2), step_scopes=scopes)
    without = run_pipeline(plain, recipe(cv_folds=2), step_scopes=scopes)

    assert classifier_run_id(with_recording) == classifier_run_id(without)


def test_the_planned_run_id_is_the_run_id_of_the_run(tmp_path: Path) -> None:
    ds = divided_dataset(tmp_path / "ds", declared=True)
    run = run_pipeline(ds, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)

    planned = plan_pipeline(ds, recipe(cv_folds=2), step_scopes=RECORDED_SCOPES)

    assert planned.step("classifier").run_id == classifier_run_id(run)
