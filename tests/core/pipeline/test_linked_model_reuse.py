"""A classifier fitted in one dataset scores the recordings of another through a link.

The source dataset runs the guide's XGBoost recipe. The target holds other
recordings, links the source and runs the guide's recipe for another dataset,
which names the source's scaler and classifier by run id. The two datasets
share no recording.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Final, NamedTuple

import pandas as pd
import pytest

from mosaic.behavior.feature_library.extract_labeled_templates import (
    ExtractLabeledTemplates,
)
from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_scaler import GlobalScaler
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.artifact_kinds import LINKED_KINDS, LinkedKind
from mosaic.core.pipeline.graph import (
    PlannedStep,
    Recipe,
    Step,
    plan_pipeline,
    run_pipeline,
)
from mosaic.core.pipeline.index import feature_rows
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.types import Feature, InputStream
from mosaic.core.scope import Scope
from mosaic.runlog import run_log_dir
from tests.helpers import (
    GUIDE_CLASSES,
    assert_tree_unchanged,
    calms21_dataset,
    guide_recipe,
    tree_snapshot,
    with_params,
)

SOURCE_SEQUENCES: Final = ("s1", "s2", "s3")
TARGET_SEQUENCES: Final = ("z1", "z2")
TARGET_SCOPE: Final = Scope(groups=["zest"])

FEATURES_ONLY: Final[tuple[LinkedKind, ...]] = ("features",)
link_kinds = pytest.mark.parametrize(
    ("provides", "scope"),
    [(LINKED_KINDS, TARGET_SCOPE), (FEATURES_ONLY, None)],
    ids=["every-kind-scoped", "features-only"],
)


def _source_recipe() -> Recipe:
    """The guide's XGBoost recipe, at sizes that fit a few seconds of tracks."""
    return with_params(
        guide_recipe("supervised"),
        {
            "templates": {"n_templates": 60},
            "labeled": {"n_per_class": 30},
            "classifier": {"n_estimators": 8, "n_jobs": 1, "random_state": 1},
        },
    )


class Fitted(NamedTuple):
    """The source dataset with its fits, and what they give on the target's recordings.

    Attributes:
        source: The dataset that fitted the scaler and the classifier.
        target_recipe: The guide's recipe for another dataset, naming those two runs.
        expected: The classifier's table of each target recording, made by the
            source's own models.
    """

    source: Dataset
    target_recipe: Recipe
    expected: dict[str, pd.DataFrame]


def _recordings(
    directory: Path, group: str, sequences: tuple[str, ...], seed: int
) -> Dataset:
    return calms21_dataset(
        directory,
        {group: {"a": {sequence: 120 for sequence in sequences}}},
        seed=seed,
        n_classes=GUIDE_CLASSES,
    )


def _target_recordings(directory: Path) -> Dataset:
    return _recordings(directory, "zest", TARGET_SEQUENCES, seed=41)


def _named(recipe: Recipe, fits: dict[str, PlannedStep]) -> Recipe:
    """*recipe* with each ``model`` naming the run of the same step in *fits*.

    The guide gives a run id as a placeholder. Its feature storage name is kept, so
    that a wrong one fails here.
    """
    updates: dict[str, dict[str, JsonValue]] = {}
    for step in recipe.steps:
        model = step.params.get("model")
        if model is None:
            continue
        assert isinstance(model, dict)
        assert model["feature"] == fits[step.id].storage_name
        updates[step.id] = {"model": {**model, "run_id": fits[step.id].run_id}}
    assert set(updates) == {"scaler", "classifier"}
    return with_params(recipe, updates)


def _tables(ds: Dataset, step: PlannedStep) -> dict[str, pd.DataFrame]:
    """The tables of *step*'s run over the target's recordings, by sequence."""
    rows = feature_rows(ds, step.storage_name, run_id=step.run_id)
    return {
        sequence: pd.read_parquet(ds.resolve_path(cell))
        for sequence, cell in zip(
            rows["sequence"].astype(str), rows["abs_path"].astype(str), strict=True
        )
        if sequence in TARGET_SEQUENCES
    }


def _probabilities(table: pd.DataFrame) -> pd.DataFrame:
    columns = sorted(c for c in table.columns if str(c).startswith("prob_"))
    assert len(columns) == GUIDE_CLASSES
    return table[columns].reset_index(drop=True)


def _largest_difference(
    tables: dict[str, pd.DataFrame], expected: dict[str, pd.DataFrame]
) -> float:
    assert sorted(tables) == sorted(expected) == list(TARGET_SEQUENCES)
    return max(
        float(
            (_probabilities(tables[key]) - _probabilities(expected[key]))
            .abs()
            .to_numpy()
            .max()
        )
        for key in expected
    )


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fitted]:
    base = tmp_path_factory.mktemp("reuse")
    source = _recordings(base / "source", "train", SOURCE_SEQUENCES, seed=5)
    _ = run_pipeline(source, _source_recipe())
    plan = plan_pipeline(source, _source_recipe())
    fits = {step: plan.step(step) for step in ("scaler", "classifier")}
    target_recipe = _named(guide_recipe("supervised-elsewhere"), fits)

    # What the source's own models give on the target's recordings, computed in
    # the source and then removed from it, so that it shares no recording.
    kept = base / "kept"
    _ = shutil.copytree(source.base_dir, kept)
    other = _target_recordings(base / "other")
    _ = shutil.copy(other.base_dir / "raw" / "zest.npy", source.base_dir / "raw")
    _ = source.scan_tracks()
    _ = source.scan_labels()
    _ = run_pipeline(source, target_recipe, scope=TARGET_SCOPE)
    step = plan_pipeline(source, target_recipe, scope=TARGET_SCOPE).step("classifier")
    expected = _tables(source, step)
    shutil.rmtree(source.base_dir)
    _ = kept.rename(base / "source")
    yield Fitted(
        Dataset(manifest_path=source.manifest_path).load(), target_recipe, expected
    )


def _target(
    fitted: Fitted, directory: Path, provides: tuple[LinkedKind, ...]
) -> Dataset:
    target = _target_recordings(directory)
    target.add_link(
        DatasetLink(id="source", path=str(fitted.source.base_dir), provides=provides)
    )
    return Dataset(manifest_path=target.manifest_path).load()


@pytest.fixture
def fits_run(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each feature of the recipes that fitted in this process."""
    fits: list[str] = []

    def spy(cls: type[Feature]) -> None:
        fit = cls.fit

        def spied(self: Feature, inputs: InputStream) -> None:
            fits.append(cls.name)
            fit(self, inputs)

        monkeypatch.setattr(cls, "fit", spied)

    spy(ExtractTemplates)
    spy(GlobalScaler)
    spy(ExtractLabeledTemplates)
    spy(XgboostFeature)
    return fits


@link_kinds
def test_a_linked_target_applies_the_sources_fits_and_fits_nothing(
    fitted: Fitted,
    fits_run: list[str],
    tmp_path: Path,
    provides: tuple[LinkedKind, ...],
    scope: Scope | None,
) -> None:
    target = _target(fitted, tmp_path / "target", provides)
    before = tree_snapshot(fitted.source.base_dir)

    plan = plan_pipeline(target, fitted.target_recipe, scope=scope)
    _ = run_pipeline(target, fitted.target_recipe, scope=scope)

    assert plan.problems == ()
    assert fits_run == []
    assert_tree_unchanged(fitted.source.base_dir, before)
    classifier = plan.step("classifier")
    rows = feature_rows(target, classifier.storage_name, run_id=classifier.run_id)
    assert sorted(rows["sequence"]) == list(TARGET_SEQUENCES)
    assert set(rows["link_id"]) == {""}
    assert _largest_difference(_tables(target, classifier), fitted.expected) == 0.0


def test_a_link_of_every_kind_without_a_scope_also_scores_the_sources_recordings(
    fitted: Fitted, tmp_path: Path
) -> None:
    target = _target(fitted, tmp_path / "target", LINKED_KINDS)

    _ = run_pipeline(target, fitted.target_recipe)

    classifier = plan_pipeline(target, fitted.target_recipe).step("classifier")
    rows = feature_rows(target, classifier.storage_name, run_id=classifier.run_id)
    assert sorted(rows["sequence"]) == [*SOURCE_SEQUENCES, *TARGET_SEQUENCES]


@link_kinds
def test_a_scaler_left_unnamed_is_fitted_again_without_an_error(
    fitted: Fitted,
    fits_run: list[str],
    tmp_path: Path,
    provides: tuple[LinkedKind, ...],
    scope: Scope | None,
) -> None:
    fitting = {step.id: step for step in _source_recipe().steps}
    steps: list[Step] = []
    for step in fitted.target_recipe.steps:
        if step.id == "scaler":
            steps += [fitting["templates"], fitting["scaler"]]
        else:
            steps.append(step)
    recipe = fitted.target_recipe.model_copy(update={"steps": steps})
    target = _target(fitted, tmp_path / "target", provides)
    before = tree_snapshot(fitted.source.base_dir)

    plan = plan_pipeline(target, recipe, scope=scope)
    _ = run_pipeline(target, recipe, scope=scope)

    assert plan.problems == ()
    assert fits_run == ["extract-templates", "global-scaler"]
    assert_tree_unchanged(fitted.source.base_dir, before)
    # The plan made before the run cannot say which run a new fit writes.
    after = plan_pipeline(target, recipe, scope=scope)
    tables = _tables(target, after.step("classifier"))
    assert _largest_difference(tables, fitted.expected) > 0.01


def test_a_missing_column_is_named_in_the_run_log_alone(
    fitted: Fitted, tmp_path: Path
) -> None:
    tracks, classifier = (
        step.model_dump(mode="json")
        for step in fitted.target_recipe.steps
        if step.id in ("tracks", "classifier")
    )
    speed = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
    }
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "wrong-columns",
            "steps": [tracks, speed, {**classifier, "inputs": [{"step": "speed"}]}],
        }
    )
    target = _target(fitted, tmp_path / "target", FEATURES_ONLY)

    assert plan_pipeline(target, recipe).problems == ()
    with pytest.raises(AllEntriesFailed) as caught:
        _ = run_pipeline(target, recipe)

    assert "Missing required columns" not in str(caught.value)
    logs = "".join(
        path.read_text()
        for path in run_log_dir(target.base_dir).rglob("*")
        if path.is_file()
    )
    assert "Missing required columns" in logs
