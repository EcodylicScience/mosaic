"""The recipes of the classifier guide, and of lined-up cameras, run as written.

The guide's JSON and shell blocks are read from its pages. A recipe that no longer
validates, plans or runs fails here before a reader copies it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.graph.validate import check_recipe
from mosaic.tracking import register_ops
from tests.helpers import (
    ENTRIES,
    LA_WINDOW,
    REPO_ROOT,
    TEST_ENTRY,
    guide_blocks,
    guide_commands,
    guide_dataset,
    guide_recipe,
    install_lightning_action_stub,
    lined_study,
    run_ids,
    step_scopes,
    step_states,
)

register_ops()

FEATURES_PAGE = REPO_ROOT / "docs" / "guides" / "analysis" / "features.md"


@pytest.fixture(scope="module")
def supervised() -> dict[str, Any]:
    (block,) = [b for b in guide_blocks("json") if '"name": "supervised"' in b]
    recipe: dict[str, Any] = json.loads(block)
    return recipe


@pytest.fixture(scope="module")
def sequence() -> dict[str, Any]:
    (block,) = [
        b for b in guide_blocks("json") if '"name": "lightning-action-sequence"' in b
    ]
    recipe: dict[str, Any] = json.loads(block)
    return recipe


@pytest.fixture(scope="module")
def cross_validated(supervised: dict[str, Any]) -> dict[str, Any]:
    """The supervised recipe, with the two steps that the cross-validation section changes."""
    (block,) = [
        b
        for b in guide_blocks("json")
        if '"xgboost"' in b
        and '"cv_folds"' in b
        and '"cv_unit"' not in b
        and '"cv_group_by"' not in b
    ]
    changed: dict[str, dict[str, Any]] = {
        step["id"]: step for step in json.loads(f"[{block}]")
    }
    steps: list[dict[str, Any]] = supervised["steps"]
    return {
        **supervised,
        "name": "cross-validated",
        "steps": [changed.get(step["id"], step) for step in steps],
    }


def _guide_steps(marker: str) -> list[dict[str, Any]]:
    """The steps of the one JSON block that holds *marker*, which the guide gives bare."""
    (block,) = [b for b in guide_blocks("json") if marker in b]
    steps: list[dict[str, Any]] = json.loads(f"[{block}]")
    return steps


def _replaced(
    recipe: dict[str, Any], name: str, steps: list[dict[str, Any]]
) -> dict[str, Any]:
    """*recipe* with *steps* in place of the steps of the same id, new ones before the last."""
    changed = {step["id"]: step for step in steps}
    old: list[dict[str, Any]] = copy.deepcopy(recipe["steps"])
    kept = [changed.pop(step["id"], step) for step in old]
    return {**recipe, "name": name, "steps": [*kept[:-1], *changed.values(), kept[-1]]}


def _shrunk(recipe: dict[str, Any]) -> dict[str, Any]:
    """The recipe with the block settings that fit the fixture's six 60-frame sequences.

    The guide's ``cv_blocks_per_sequence``, ``cv_gap_frames`` and ``cv_folds`` suit a
    recording: laid over a sequence of two seconds they leave a fold with no training
    rows of a class, and the fit refuses it.
    """
    shrunk = copy.deepcopy(recipe)
    (classifier,) = [s for s in shrunk["steps"] if s["id"] == "classifier"]
    classifier["params"].update(cv_blocks_per_sequence=3, cv_gap_frames=2, cv_folds=3)
    return shrunk


@pytest.fixture(scope="module")
def block_validated(cross_validated: dict[str, Any]) -> dict[str, Any]:
    """The cross-validated recipe with the classifier the block section gives."""
    steps = _guide_steps('"cv_unit": "block"')
    return _shrunk(_replaced(cross_validated, "block-validated", steps))


@pytest.fixture(scope="module")
def grouped(cross_validated: dict[str, Any]) -> dict[str, Any]:
    """The cross-validated recipe with the classifier that ties entries into one fold."""
    return _replaced(cross_validated, "grouped", _guide_steps('"cv_group_by"'))


@pytest.fixture(scope="module")
def tuned(block_validated: dict[str, Any]) -> dict[str, Any]:
    """The block-validated recipe with the two steps of the threshold section.

    ``evaluate`` reads the step that applies the cuts, as a reader who wants the tuned
    score does.
    """
    recipe = _replaced(block_validated, "tuned", _guide_steps('"id": "tune"'))
    (evaluate,) = [s for s in recipe["steps"] if s["id"] == "evaluate"]
    evaluate["inputs"] = [{"step": "apply"}]
    return recipe


@pytest.fixture(scope="module")
def smoothed(block_validated: dict[str, Any]) -> dict[str, Any]:
    """The block-validated recipe with the steps of the smoothing section.

    ``evaluate`` reads the step that applies the tuned cuts and merges bouts.
    """
    recipe = _replaced(
        block_validated, "smoothed", _guide_steps('"feature": "smooth-probabilities"')
    )
    (evaluate,) = [s for s in recipe["steps"] if s["id"] == "evaluate"]
    evaluate["inputs"] = [{"step": "smooth-apply"}]
    return recipe


@pytest.fixture(scope="module")
def calibrated(block_validated: dict[str, Any]) -> dict[str, Any]:
    """The block-validated recipe with the steps of the calibration section.

    ``evaluate`` reads the tuning step, which writes ``predicted_label`` over the
    calibrated probabilities.
    """
    recipe = _replaced(
        block_validated,
        "calibrated",
        _guide_steps('"feature": "calibrate-probabilities"'),
    )
    (evaluate,) = [s for s in recipe["steps"] if s["id"] == "evaluate"]
    evaluate["inputs"] = [{"step": "tune_calibrated"}]
    return recipe


def _command(recipe_file: str, *, scored: bool) -> str:
    """Return the one command that runs ``@<recipe_file>``, chosen by its classifier scope.

    A screening command scopes the classifier step to the train group alone. A scored
    command includes the test group, whose sequences ``evaluate`` scores.
    """
    (command,) = [
        c
        for c in guide_commands(recipe_file)
        if ("test" in (step_scopes(c)["classifier"].groups or [])) == scored
    ]
    return command


def test_the_supervised_recipe_trains_and_scores_as_written(
    tmp_path: Path, supervised: dict[str, Any]
) -> None:
    run = run_pipeline(
        guide_dataset(tmp_path / "ds"),
        Recipe.model_validate(supervised),
        step_scopes=step_scopes(_command("supervised.json", scored=True)),
    )

    assert set(step_states(run).values()) == {"ran"}
    assert "evaluate" in step_states(run)


def test_the_cross_validation_commands_screen_and_then_score_the_test_groups(
    tmp_path: Path, cross_validated: dict[str, Any]
) -> None:
    ds = guide_dataset(tmp_path / "ds")
    recipe = Recipe.model_validate(cross_validated)

    screening = run_pipeline(
        ds, recipe, step_scopes=step_scopes(_command("cv.json", scored=False))
    )
    final = run_pipeline(
        ds, recipe, step_scopes=step_scopes(_command("cv.json", scored=True))
    )

    assert set(step_states(screening).values()) == {"ran"}
    assert run_ids(final)["classifier"] == run_ids(screening)["classifier"]
    assert step_states(final)["evaluate"] == "ran"


def test_the_block_validated_classifier_trains_and_scores_as_written(
    tmp_path: Path, block_validated: dict[str, Any]
) -> None:
    run = run_pipeline(
        guide_dataset(tmp_path / "ds"),
        Recipe.model_validate(block_validated),
        step_scopes=step_scopes(_command("cv.json", scored=False)),
    )

    assert set(step_states(run).values()) == {"ran"}
    assert "classifier" in step_states(run)


def test_the_grouped_classifier_holds_the_tied_sequences_out_together(
    tmp_path: Path, grouped: dict[str, Any]
) -> None:
    ds = guide_dataset(tmp_path / "ds")
    recipe = Recipe.model_validate(grouped)
    scopes = step_scopes(_command("cv.json", scored=False))

    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert set(step_states(run).values()) == {"ran"}
    root = (
        ds.get_root("features")
        / plan_pipeline(ds, recipe, step_scopes=scopes).step("classifier").storage_name
        / run_ids(run)["classifier"]
    )
    folds = pd.read_parquet(root / "cv_folds.parquet")
    fold_of = dict(zip(folds["sequence"], folds["fold"], strict=True))
    assert fold_of["s1"] == fold_of["s2"] == fold_of["s3"]
    assert len(set(fold_of.values())) == 3


def test_the_tuned_thresholds_are_chosen_on_the_train_groups_and_applied_to_the_test_groups(
    tmp_path: Path, tuned: dict[str, Any]
) -> None:
    ds = guide_dataset(tmp_path / "ds")
    recipe = Recipe.model_validate(tuned)
    # The final command of the cross-validation section, which widens the classifier to
    # the test groups and scores only them, with the two steps of the threshold section.
    scopes = {
        **step_scopes(_command("cv.json", scored=True)),
        **step_scopes(
            '--step-scope \'tune={"groups": ["train"]}\' '
            '--step-scope \'apply={"groups": ["train", "test"]}\''
        ),
    }

    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert set(step_states(run).values()) == {"ran"}
    assert {"tune", "apply", "evaluate"} <= set(step_states(run))


def test_the_smoothed_thresholds_are_chosen_on_the_smoothed_train_groups_and_applied_with_bouts_merged(
    tmp_path: Path, smoothed: dict[str, Any]
) -> None:
    ds = guide_dataset(tmp_path / "ds")
    recipe = Recipe.model_validate(smoothed)
    scopes = {
        **step_scopes(_command("cv.json", scored=True)),
        **step_scopes(
            '--step-scope \'smooth={"groups": ["train", "test"]}\' '
            '--step-scope \'smooth-tune={"groups": ["train"]}\' '
            '--step-scope \'smooth-apply={"groups": ["train", "test"]}\''
        ),
    }

    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert set(step_states(run).values()) == {"ran"}
    assert {"smooth", "smooth-tune", "smooth-apply", "evaluate"} <= set(
        step_states(run)
    )
    plan = plan_pipeline(ds, recipe, step_scopes=scopes)
    ids = run_ids(run)
    roots = {
        step: ds.get_root("features") / plan.step(step).storage_name / ids[step]
        for step in ("smooth", "classifier")
    }
    pd.testing.assert_frame_equal(
        pd.read_parquet(roots["smooth"] / "cv_folds.parquet"),
        pd.read_parquet(roots["classifier"] / "cv_folds.parquet"),
    )


def test_the_calibrated_probabilities_are_fitted_over_the_train_groups_and_applied_to_every_group(
    tmp_path: Path, calibrated: dict[str, Any]
) -> None:
    ds = guide_dataset(tmp_path / "ds")
    recipe = Recipe.model_validate(calibrated)
    scopes = {
        **step_scopes(_command("cv.json", scored=True)),
        **step_scopes(
            '--step-scope \'calibrated={"groups": ["train", "test"]}\' '
            '--step-scope \'tune_calibrated={"groups": ["train", "test"]}\''
        ),
    }

    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert set(step_states(run).values()) == {"ran"}
    assert {"calibrated", "tune_calibrated", "evaluate"} <= set(step_states(run))
    plan = plan_pipeline(ds, recipe, step_scopes=scopes)
    ids = run_ids(run)
    roots = {
        step: ds.get_root("features") / plan.step(step).storage_name / ids[step]
        for step in ("calibrated", "classifier")
    }
    kept = pd.read_parquet(roots["calibrated"] / "cv_folds.parquet")
    given = pd.read_parquet(roots["classifier"] / "cv_folds.parquet")
    pd.testing.assert_frame_equal(kept, given[list(kept.columns)])


@pytest.mark.usefixtures("fresh_catalogs")
def test_the_sequence_recipe_trains_on_the_train_group_and_predicts_every_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sequence: dict[str, Any],
) -> None:
    package = install_lightning_action_stub(monkeypatch)
    recipe = copy.deepcopy(sequence)
    (classifier,) = [s for s in recipe["steps"] if s["id"] == "classifier"]
    # The guide's sizes suit a recording, not the two minutes of the fixture. The
    # stub trains on windows of its own length.
    classifier["params"].update(
        sequence_length=LA_WINDOW,
        num_epochs=1,
        num_layers=1,
        num_lags=1,
        device="cpu",
    )
    (command,) = guide_commands("sequence.json")

    run = run_pipeline(
        guide_dataset(tmp_path / "ds"),
        Recipe.model_validate(recipe),
        step_scopes=step_scopes(command),
    )

    assert set(step_states(run).values()) == {"ran"}
    # One resident-focal run of each of the six training sequences, and no test group.
    assert package.trainings == 1
    assert len(package.trained) == 6


def test_the_external_predictions_recipe_validates_as_written() -> None:
    assert check_recipe(guide_recipe("external-predictions")) == ()


def test_the_feral_recipe_validates_as_written() -> None:
    """FERAL is not installed here, so its availability is ignored and its wiring checked."""
    recipe = guide_recipe("feral-crops")
    assert check_recipe(recipe, ignore_unavailable=True) == ()


def test_the_recipe_over_lined_up_cameras_trains_and_scores_as_written(
    tmp_path: Path,
) -> None:
    (block,) = [
        b
        for b in guide_blocks("json", (FEATURES_PAGE,))
        if '"name": "lined-up-classifier"' in b
    ]
    (command,) = guide_commands("lined.json", (FEATURES_PAGE,))
    ds = lined_study(tmp_path / "study", dict.fromkeys(ENTRIES, "ab"))
    recipe = Recipe.model_validate_json(block)
    scopes = step_scopes(command)

    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert {"lined", "classify", "evaluate"} <= set(step_states(run))
    plan = plan_pipeline(ds, recipe, step_scopes=scopes)
    assert {step.status for step in plan.steps} == {"complete"}
    root = ds.get_root("features") / plan.step("lined").storage_name
    table = pd.read_parquet(
        root / run_ids(run)["lined"] / f"{make_entry_key(*TEST_ENTRY)}.parquet"
    )
    assert {"paired__b", "speed_mean__a", "speed_mean__b"} <= set(table.columns)
