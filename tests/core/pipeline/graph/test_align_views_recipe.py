"""Recipes from the tracks of two cameras to a classifier, over lined-up features.

Each entry is filmed by two cameras and holds two animals. Camera ``b`` drops one
frame, so from there on its frame numbers are one behind those of camera ``a``. The
labels name no camera and are numbered as the frames of camera ``a`` are. Only the
speed that camera ``b`` sees follows the labels, and the speed of camera ``a`` is
noise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter

from mosaic import runlog
from mosaic.core.annotations.behavior_events import (
    BehaviorCategory,
    BehaviorEthogram,
    BehaviorEvent,
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    PlannedStep,
    Recipe,
    RecipeRefused,
    ScoreAnswers,
    ScoreProtocol,
    ScoreRefused,
    ScoreResult,
    plan_pipeline,
    run_pipeline,
    run_status_wire,
    score_heldout,
)
from mosaic.core.pipeline.graph import failures
from mosaic.core.pipeline.graph.run import CoverageShortfall, PipelineRun
from mosaic.core.pipeline.graph.validate import RecipeInvalid
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.loading import labels_for_rows
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.behavior.feature_library.align_views import AlignViews
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.types import GroundTruthLabelsSource
from mosaic.core.scope import Scope
from mosaic.runlog import run_log_dir
from mosaic.tracking import register_ops
from tests.helpers import (
    DROPPED,
    ENTRIES,
    FRAMES,
    PERIOD,
    TEST_ENTRY,
    TRAIN_ENTRIES,
    lined_labels,
    lined_moments,
    lined_study,
    lined_tracks,
    CONVERT_LABELS_STEP,
    MediaClip,
    TREX_STEP,
    TREX_STEP_PARAMS,
    add_tracks_table,
    add_videos,
    declare_source,
    frame_times,
    invoke_json,
    make_dataset,
    problem_places,
    recipe_of,
    run_log_names,
    stores_dir,
    transcode_view,
    trex_step_variant,
    view_clip,
    write_lineage_run,
    write_revision,
    views_dir,
    views_step,
    write_view_frametimes,
)

register_ops()

ALIGN: Final = "align-views"
TRAIN: Final = Scope(groups=["train"])
SCOPES: Final = {"labeled": TRAIN}
"""The step scopes of :data:`CLASSIFIED`."""
BOTH_SCOPES: Final = {**SCOPES, "labeled_a": TRAIN}
PROTOCOL: Final = ScoreProtocol(average_over=[0, 1])
CAUTION: Final = "read on the frames of the reference camera"
ONE_CAMERA_ADVICE: Final = (
    "Read the score only if the labels were made on the frames of that camera"
)
CAMERAS_ADVICE: Final = (
    "Read the score only if the labels that each step reads were made on the frames "
    "of the camera that its rows are lined up on"
)


def _both(*entries: Entry) -> dict[Entry, str]:
    return dict.fromkeys(entries or ENTRIES, "ab")


# --- Recipes ----------------------------------------------------------------------


def _speed(step_id: str, tracker: str) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": tracker},
    }


def _aggregate(step_id: str, speed: str) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": [{"step": speed}],
        "params": {"columns": ["speed"], "aggs": ["mean"]},
    }


def _lined(
    views: JsonValue,
    *,
    reference: str = "a",
    step_id: str = "lined",
    ids: str = "per_view",
) -> dict[str, JsonValue]:
    step = views_step(views, step_id=step_id, feature=ALIGN, reference_camera=reference)
    params = step["params"]
    assert isinstance(params, dict)
    return {**step, "params": {**params, "ids": ids}}


ALL_AGGREGATES: Final[JsonValue] = {"step": "agg", "cameras": "all"}


def _classifier(suffix: str, rows: str) -> list[dict[str, JsonValue]]:
    """Labeled templates over the step *rows*, a classifier and its evaluation."""
    return [
        {
            "id": f"labeled{suffix}",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": rows}],
            "params": {"labels": {"step": "labels"}, "n_total": 1000},
        },
        {
            "id": f"classify{suffix}",
            "type": "feature",
            "feature": "xgboost",
            "inputs": [{"step": rows}],
            "params": {
                "templates": {"step": f"labeled{suffix}"},
                "default_class": 0,
                "n_estimators": 20,
                "n_jobs": 1,
                "random_state": 1,
            },
        },
        {
            "id": f"evaluate{suffix}",
            "type": "feature",
            "feature": "evaluate-labels",
            "inputs": [{"step": f"classify{suffix}"}],
            "params": {"labels": {"step": "labels"}},
        },
    ]


AGGREGATED: Final = (TREX_STEP, _speed("speed", "trex"), _aggregate("agg", "speed"))
CLASSIFIED: Final = recipe_of(
    *AGGREGATED,
    CONVERT_LABELS_STEP,
    _lined(ALL_AGGREGATES),
    *_classifier("", "lined"),
)
"""The classifier over the lined-up features of every camera."""
NAMED: Final = recipe_of(
    *AGGREGATED,
    CONVERT_LABELS_STEP,
    _lined({"step": "agg", "cameras": ["a", "b"]}),
    *_classifier("", "lined"),
)
"""The classifier over cameras ``a`` and ``b``, whatever other cameras there are."""


def _with_one_camera() -> Recipe:
    """:data:`CLASSIFIED` and a second classifier over camera ``a`` alone."""
    tracker: dict[str, JsonValue] = {
        **TREX_STEP,
        "id": "trex_a",
        "params": {"detect_type": "background_subtraction", "camera": "a"},
    }
    return recipe_of(
        *CLASSIFIED.model_dump(mode="json")["steps"],
        tracker,
        _speed("speed_a", "trex_a"),
        _aggregate("agg_a", "speed_a"),
        *_classifier("_a", "agg_a"),
    )


# --- Readers ----------------------------------------------------------------------


def _step(plan: Plan, step_id: str) -> PlannedStep:
    return plan.step(step_id)


def _output(ds: Dataset, step: PlannedStep, entry: Entry) -> pd.DataFrame:
    assert step.run_id is not None
    root = feature_run_root(ds, step.storage_name, step.run_id)
    return pd.read_parquet(root / f"{make_entry_key(*entry)}.parquet")


def _execution(ran: PipelineRun, step_id: str) -> str:
    [found] = [each for each in ran.outcomes if each.step_id == step_id]
    return found.execution_id


@dataclass(frozen=True)
class _Ran:
    """A study that ran the recipe of two classifiers, and its scoring."""

    study: Dataset
    recipe: Recipe
    ran: PipelineRun
    plan: Plan
    scored: ScoreResult


@pytest.fixture(scope="module")
def classified(tmp_path_factory: pytest.TempPathFactory) -> _Ran:
    base = tmp_path_factory.mktemp("classified")
    ds = lined_study(base / "study", _both())
    recipe = _with_one_camera()
    ran = run_pipeline(ds, recipe, step_scopes=BOTH_SCOPES)
    plan = plan_pipeline(ds, recipe, step_scopes=BOTH_SCOPES)
    scored = score_heldout(
        ds,
        recipe,
        answers=ScoreAnswers(models={"both": ["classify"], "alone": ["classify_a"]}),
        heldout="test",
        out=base / "out",
        protocol=PROTOCOL,
        step_scopes=BOTH_SCOPES,
    )
    return _Ran(ds, recipe, ran, plan, scored)


# --- From cameras to a classifier -------------------------------------------------


def test_the_recipe_plans_the_lined_step_once_and_finishes(classified: _Ran) -> None:
    planned = [step.step_id for step in classified.plan.steps]

    assert [name for name in planned if name.startswith("lined")] == ["lined"]
    assert {step.status for step in classified.plan.steps} == {"complete"}
    assert all(outcome.run_id for outcome in classified.ran.outcomes)


def test_the_model_reads_the_columns_of_each_camera(classified: _Ran) -> None:
    ds, plan = classified.study, classified.plan
    templates = _step(plan, "labeled")
    assert templates.run_id is not None
    root = feature_run_root(ds, templates.storage_name, templates.run_id)
    sample = pd.read_parquet(root / "templates.parquet")

    assert {"speed_mean__a", "speed_mean__b"} <= set(sample.columns)
    # One frame of camera a in each training entry has no frame of camera b, and
    # the first frame of each camera has no speed.
    assert int(sample["speed_mean__b"].isna().sum()) == 2 * len(TRAIN_ENTRIES)
    lined = _output(ds, _step(plan, "lined"), TEST_ENTRY)
    assert lined.loc[~lined["paired__b"], "frame"].tolist() == [DROPPED]


def test_the_camera_that_sees_the_label_raises_the_score(classified: _Ran) -> None:
    scores = {model.name: model.macro_f1_mean for model in classified.scored.models}
    both, alone = scores["both"], scores["alone"]

    assert both is not None and alone is not None
    assert both > alone + 0.2


# --- The scoring warning ----------------------------------------------------------


def _reference_warnings(scored: ScoreResult) -> list[str]:
    return [warning for warning in scored.warnings if CAUTION in warning]


def test_a_score_over_lined_rows_names_the_reference_camera(classified: _Ran) -> None:
    items = [
        (model.name, model.camera)
        for model in classified.scored.models
        if model.name == "both"
    ]

    [warning] = _reference_warnings(classified.scored)

    assert items == [("both", None)]
    assert warning.startswith("both is scored ")
    assert "The labels name no camera" in warning
    assert "camera 'a'" in warning
    assert warning.endswith(ONE_CAMERA_ADVICE)


@pytest.mark.parametrize(
    ("reference", "pinned", "named"),
    [
        ("b", True, "the reference cameras, 'a' and 'b'"),
        ("b", False, "the reference cameras, 'a' and 'b'"),
        ("a", True, "the reference camera, camera 'a'"),
    ],
    ids=["pinned", "unpinned", "one-reference"],
)
def test_a_score_names_each_camera_that_is_a_reference_behind_it(
    classified: _Ran, tmp_path: Path, reference: str, pinned: bool, named: str
) -> None:
    """A step stands between the lined rows and the classifier, which applies a fit
    of rows on the frames of camera a."""
    ds = classified.study
    fit = _step(classified.plan, "classify")
    derived: dict[str, JsonValue] = {
        "id": "derived",
        "type": "feature",
        "feature": "derive-columns",
        "inputs": [{"step": "lined"}],
        "params": {"columns": [{"name": "doubled", "expr": "2 * speed_mean__b"}]},
    }
    applied: dict[str, JsonValue] = {
        "id": "applied",
        "type": "feature",
        "feature": "xgboost",
        "inputs": [{"step": "derived"}],
        "params": {
            "model": {
                "feature": fit.storage_name,
                "run_id": fit.run_id if pinned else None,
            },
            "default_class": 0,
        },
    }
    recipe = recipe_of(
        *AGGREGATED,
        CONVERT_LABELS_STEP,
        _lined(ALL_AGGREGATES, reference=reference),
        derived,
        applied,
    )

    scored = score_heldout(
        ds,
        recipe,
        answers=ScoreAnswers(models={"carried": ["applied"]}),
        heldout="test",
        out=tmp_path / "out",
        protocol=PROTOCOL,
        dry_run=True,
    )

    [warning] = _reference_warnings(scored)
    assert warning.startswith("carried is scored ")
    assert named in warning
    advice = CAMERAS_ADVICE if " and " in named else ONE_CAMERA_ADVICE
    assert warning.endswith(advice)


def test_a_score_names_the_reference_camera_of_a_linked_fit(
    classified: _Ran, tmp_path: Path
) -> None:
    """The fit and the lined rows it read are in a linked dataset."""
    ds = lined_study(tmp_path / "study", _both())
    link = DatasetLink(id="fitted", path=str(classified.study.base_dir))
    _ = ds.add_link(link)
    fit = _step(classified.plan, "classify")
    applied: dict[str, JsonValue] = {
        "id": "applied",
        "type": "feature",
        "feature": "xgboost",
        "inputs": [{"step": "lined"}],
        "params": {
            "model": {"feature": fit.storage_name, "run_id": fit.run_id},
            "default_class": 0,
        },
    }
    recipe = recipe_of(
        *AGGREGATED,
        CONVERT_LABELS_STEP,
        _lined(ALL_AGGREGATES, reference="b"),
        applied,
    )

    scored = score_heldout(
        ds,
        recipe,
        answers=ScoreAnswers(models={"carried": ["applied"]}),
        heldout="test",
        out=tmp_path / "out",
        protocol=PROTOCOL,
        dry_run=True,
    )

    [warning] = _reference_warnings(scored)
    assert "the reference cameras, 'a' and 'b'" in warning


LACKING: Final[Entry] = ("test", "t2")


def _score_named(
    ds: Dataset,
    out: Path,
    *,
    dry_run: bool = False,
    step_scopes: Mapping[str, Scope] = SCOPES,
) -> ScoreResult:
    """Score the classifier of :data:`NAMED` on the group ``test``."""
    return score_heldout(
        ds,
        NAMED,
        answers=ScoreAnswers(models={"both": ["classify"]}),
        heldout="test",
        out=out,
        protocol=PROTOCOL,
        step_scopes=step_scopes,
        dry_run=dry_run,
    )


def test_a_held_out_entry_without_a_camera_is_named_and_gives_no_score(
    tmp_path: Path,
) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ac"})
    reason = "the media index lists no camera 'b' of test:t2"

    planned = _score_named(ds, tmp_path / "dry", dry_run=True)
    with pytest.raises(CoverageShortfall) as refused:
        _ = _score_named(ds, tmp_path / "out")

    [warning] = [line for line in planned.warnings if "test:t2" in line]
    assert reason in warning
    assert "score held-out data without the entry" in warning
    message = str(refused.value)
    assert "('test', 't2')" in message
    assert reason in message
    assert "score held-out data without the entry" in message
    assert "allow_partial" not in message
    copy = Dataset(manifest_path=tmp_path / "out" / ds.manifest_path.name).load()
    assert any(
        "view_missing" in line and "test__t2" in line
        for line in _entry_errors(copy, set())
    )


def test_a_held_out_entry_of_one_camera_is_left_out_with_a_warning(
    tmp_path: Path,
) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "a"})

    planned = _score_named(ds, tmp_path / "dry", dry_run=True)
    scored = _score_named(ds, tmp_path / "out")

    for result in (planned, scored):
        [warning] = [line for line in result.warnings if "test:t2" in line]
        assert warning.startswith("both is not scored on test:t2")
        assert "it has one camera" in warning
        assert "covers the other held-out entries" in warning
    [model] = scored.models
    [member] = model.members
    assert [group.n_entries for group in member.per_group.values()] == [1]


def test_a_scoring_short_of_an_entry_offers_no_option_of_a_run(
    tmp_path: Path,
) -> None:
    """A held-out entry whose clock rows are gone, with both of its cameras."""
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ab"})
    index = ds.get_root("clocks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != LACKING[1]].to_csv(index, index=False)

    with pytest.raises(CoverageShortfall) as refused:
        _ = _score_named(ds, tmp_path / "out")

    message = str(refused.value)
    assert "('test', 't2')" in message
    assert "Complete the steps above it, or score held-out data" in message
    assert "allow_partial" not in message


def test_a_step_scope_does_not_leave_a_held_out_entry_out_of_a_scoring(
    tmp_path: Path,
) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ac"})
    kept = Scope(entries=list(ENTRIES))
    scopes = {**SCOPES, "lined": kept, "classify": kept, "evaluate": kept}

    with pytest.raises(ScoreRefused) as refused:
        _ = _score_named(ds, tmp_path / "dry", dry_run=True, step_scopes=scopes)

    message = str(refused.value)
    assert "test__classify" in message
    assert "'classify'. A scoring sets the scope of its evaluations itself" in message
    assert "a step scope cannot leave an entry out of one" in message
    assert "Score held-out data without the entry" in message


def _with_a_lined_branch(*, read: bool) -> Recipe:
    """:data:`NAMED` beside a classifier over camera ``a`` alone.

    Args:
        read: Whether a classifier reads the lined-up rows of every entry. Without
            one, only the labeled templates of the training entries read them.
    """
    branch = [
        step
        for step in _with_one_camera().model_dump(mode="json")["steps"]
        if step["id"] == "trex_a" or str(step["id"]).endswith("_a")
    ]
    lined = [
        step
        for step in NAMED.model_dump(mode="json")["steps"]
        if read or step["id"] not in ("classify", "evaluate")
    ]
    return recipe_of(*lined, *branch)


def _score_alone(
    ds: Dataset, recipe: Recipe, out: Path, *, dry_run: bool = False
) -> ScoreResult:
    """Score the classifier over camera ``a`` alone on the group ``test``."""
    return score_heldout(
        ds,
        recipe,
        answers=ScoreAnswers(models={"alone": ["classify_a"]}),
        heldout="test",
        out=out,
        protocol=PROTOCOL,
        step_scopes=BOTH_SCOPES,
        dry_run=dry_run,
    )


def test_a_lacked_camera_that_no_score_reads_is_not_said_to_cost_one(
    tmp_path: Path,
) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ac"})
    recipe = _with_a_lined_branch(read=False)

    planned = _score_alone(ds, recipe, tmp_path / "dry", dry_run=True)
    scored = _score_alone(ds, recipe, tmp_path / "out")

    for result in (planned, scored):
        [warning] = [line for line in result.warnings if "test:t2" in line]
        assert "the scores do not read it" in warning
        assert "no score" not in warning
    [model] = scored.models
    [member] = model.members
    assert [group.n_entries for group in member.per_group.values()] == [2]


def test_a_lacked_camera_under_an_unscored_step_costs_every_score(
    tmp_path: Path,
) -> None:
    """A guard: the step that reads the lined-up rows stops the scoring."""
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ac"})
    recipe = _with_a_lined_branch(read=True)

    planned = _score_alone(ds, recipe, tmp_path / "dry", dry_run=True)
    with pytest.raises(CoverageShortfall) as refused:
        _ = _score_alone(ds, recipe, tmp_path / "out")

    [warning] = [line for line in planned.warnings if "test:t2" in line]
    assert "get no score" in warning
    assert "no camera 'b' of test:t2" in str(refused.value)


def test_a_scoring_per_camera_loses_no_score_to_an_unscored_step(
    tmp_path: Path,
) -> None:
    held = dict.fromkeys(ENTRIES, "abc")
    ds = lined_study(tmp_path / "study", {**held, LACKING: "ab"})
    recipe = recipe_of(
        *AGGREGATED,
        CONVERT_LABELS_STEP,
        _lined({"step": "agg", "cameras": ["a", "c"]}),
        *_classifier("", "lined"),
        *_classifier("_each", "agg"),
    )
    scopes = {"labeled": TRAIN, "labeled_each": TRAIN}

    results = [
        score_heldout(
            ds,
            recipe,
            answers=ScoreAnswers(models={"each": ["classify_each"]}),
            heldout="test",
            out=tmp_path / name,
            protocol=PROTOCOL,
            step_scopes=scopes,
            dry_run=name == "dry",
        )
        for name in ("dry", "out")
    ]

    for result in results:
        [warning] = [line for line in result.warnings if "no camera 'c'" in line]
        assert "the scores do not read it" in warning
    assert [model.camera for model in results[1].models] == ["a", "b", "c"]


@pytest.mark.parametrize("read", [False, True], ids=["unread", "read"])
def test_a_scoring_in_which_the_lined_step_fails_as_a_whole_is_said_to_end(
    tmp_path: Path, read: bool
) -> None:
    """The recipe has run on the training group, which leaves ``lined`` the one
    held-out entry to compute, and that entry lacks a camera."""
    ds = lined_study(tmp_path / "study", {**_both(), TEST_ENTRY: "ac"})
    recipe = _with_a_lined_branch(read=read)
    _ = run_pipeline(ds, recipe, scope=TRAIN, step_scopes=BOTH_SCOPES)

    planned = _score_alone(ds, recipe, tmp_path / "dry", dry_run=True)
    with pytest.raises(AllEntriesFailed, match="test__t1"):
        _ = _score_alone(ds, recipe, tmp_path / "out")

    [warning] = [line for line in planned.warnings if "test:t1" in line]
    assert "no camera 'b' of test:t1" in warning
    assert "the step fails as a whole" in warning
    assert "the scoring ends without a score" in warning
    assert "score held-out data without the entry" in warning
    assert "do not read it" not in warning


def test_a_scoring_in_which_the_lined_step_computes_an_entry_goes_on(
    tmp_path: Path,
) -> None:
    """A guard: the step has a second held-out entry with both cameras."""
    ds = lined_study(tmp_path / "study", {**_both(), LACKING: "ac"})
    recipe = _with_a_lined_branch(read=False)
    _ = run_pipeline(ds, recipe, scope=TRAIN, step_scopes=BOTH_SCOPES)

    planned = _score_alone(ds, recipe, tmp_path / "dry", dry_run=True)
    scored = _score_alone(ds, recipe, tmp_path / "out")

    for result in (planned, scored):
        [warning] = [line for line in result.warnings if "test:t2" in line]
        assert "the scores do not read it" in warning
        assert "fails as a whole" not in warning
    assert [model.name for model in scored.models] == ["alone"]


@pytest.mark.parametrize("over_lined", [False, True], ids=["beside", "scored"])
def test_a_scoring_per_camera_says_which_scores_a_whole_failure_takes(
    tmp_path: Path, over_lined: bool
) -> None:
    """``lined`` fails as a whole. The scores per camera are written all the
    same, without the one over the lined-up rows."""
    held = dict.fromkeys(ENTRIES, "abc")
    ds = lined_study(tmp_path / "study", {**held, TEST_ENTRY: "ab"})
    recipe = recipe_of(
        *AGGREGATED,
        CONVERT_LABELS_STEP,
        _lined({"step": "agg", "cameras": ["a", "c"]}),
        *_classifier("", "lined"),
        *_classifier("_each", "agg"),
    )
    scopes = {"labeled": TRAIN, "labeled_each": TRAIN}
    _ = run_pipeline(ds, recipe, scope=TRAIN, step_scopes=scopes)
    models = {"each": ["classify_each"]}
    if over_lined:
        models["lined"] = ["classify"]

    results = [
        score_heldout(
            ds,
            recipe,
            answers=ScoreAnswers(models=models),
            heldout="test",
            out=tmp_path / name,
            protocol=PROTOCOL,
            step_scopes=scopes,
            dry_run=name == "dry",
        )
        for name in ("dry", "out")
    ]

    for result in results:
        [warning] = [line for line in result.warnings if "no camera 'c'" in line]
        lost = "no score that is computed from it is written" in warning
        assert lost == over_lined
        assert ("the scores do not read it" in warning) != over_lined
        assert "the scoring ends" not in warning
    assert {model.name for model in results[1].models} == {"each"}


OUTSIDE: Final[Entry] = ("train", "s3")
"""A training entry without camera ``b``."""


def _narrowed_readers() -> dict[str, Scope]:
    """Step scopes that keep every reader of the lined-up rows off :data:`OUTSIDE`."""
    kept = Scope(entries=list(ENTRIES))
    return {
        "labeled": Scope(entries=list(TRAIN_ENTRIES)),
        "classify": kept,
        "evaluate": kept,
    }


@pytest.mark.parametrize(
    ("first", "raised"),
    [(None, AllEntriesFailed), (TRAIN, CoverageShortfall)],
    ids=["every-entry-run", "training-run"],
)
def test_a_dry_run_names_a_training_entry_that_ends_the_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: Scope | None,
    raised: type[Exception],
) -> None:
    """The recipe has run under ``allow_partial``. Its lined-up step still has the
    training entry without a camera to compute, and the scoring runs it."""
    # A failed entry is not attempted again for a while.
    monkeypatch.setattr(failures, "BACKOFF_SECONDS", 0.0)
    ds = lined_study(tmp_path / "study", {**_both(), OUTSIDE: "ac"})
    _ = run_pipeline(ds, NAMED, scope=first, step_scopes=SCOPES, allow_partial=True)

    planned = _score_named(ds, tmp_path / "dry", dry_run=True)
    with pytest.raises(raised):
        _ = _score_named(ds, tmp_path / "out")

    [warning] = [line for line in planned.warnings if "train:s3" in line]
    assert warning.startswith(
        "step 'lined' cannot read an entry outside the held-out data: "
    )
    assert "no camera 'b' of train:s3" in warning
    assert "the scoring ends without a score" in warning
    assert "narrow the step and every step that reads it" in warning


def test_a_scoring_narrowed_to_the_entries_with_every_camera_scores_without_warning(
    tmp_path: Path,
) -> None:
    """The remedy of the warning about a training entry."""
    ds = lined_study(tmp_path / "study", {**_both(), OUTSIDE: "ac"})
    _ = run_pipeline(ds, NAMED, step_scopes=SCOPES, allow_partial=True)
    scopes = {**_narrowed_readers(), "lined": Scope(entries=list(ENTRIES))}

    planned = _score_named(ds, tmp_path / "dry", dry_run=True, step_scopes=scopes)
    scored = _score_named(ds, tmp_path / "out", step_scopes=scopes)

    for result in (planned, scored):
        assert not [line for line in result.warnings if "train:s3" in line]
    assert [model.name for model in scored.models] == ["both"]


def test_a_training_entry_that_no_step_reads_is_not_said_to_end_the_scoring(
    tmp_path: Path,
) -> None:
    """A guard: the lined-up step also has held-out entries to compute, and no step
    reads the rows of the entry that it fails."""
    ds = lined_study(tmp_path / "study", {**_both(), OUTSIDE: "ac"})
    scopes = _narrowed_readers()
    _ = run_pipeline(ds, NAMED, scope=TRAIN, step_scopes=scopes, allow_partial=True)

    planned = _score_named(ds, tmp_path / "dry", dry_run=True, step_scopes=scopes)
    scored = _score_named(ds, tmp_path / "out", step_scopes=scopes)

    for result in (planned, scored):
        assert not [line for line in result.warnings if "train:s3" in line]
    assert [model.name for model in scored.models] == ["both"]


@pytest.mark.parametrize(
    ("first", "lost"),
    [(None, TRAIN_ENTRIES[0]), (TRAIN, TRAIN_ENTRIES[0]), (None, TEST_ENTRY)],
    ids=["training", "training-beside-held-out-work", "held-out"],
)
def test_a_scoring_names_no_camera_that_a_computed_entry_has_since_lost(
    tmp_path: Path, first: Scope | None, lost: Entry
) -> None:
    """The lined-up rows of the entry exist, and the scoring reuses them."""
    ds = lined_study(tmp_path / "study", {**_both(), lost: "abc"})
    _ = run_pipeline(ds, NAMED, scope=first, step_scopes=SCOPES)
    _unlist_camera_b(ds, lost)

    planned = _score_named(ds, tmp_path / "dry", dry_run=True)
    scored = _score_named(ds, tmp_path / "out")

    for result in (planned, scored):
        assert not [line for line in result.warnings if "no camera 'b'" in line]
    assert [model.name for model in scored.models] == ["both"]


def _unlist_camera_b(ds: Dataset, entry: Entry) -> None:
    """Remove the media index row of camera ``b`` of *entry*."""
    index = ds.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    gone = (rows["sequence"] == entry[1]) & (rows["camera"] == "b")
    assert int(gone.sum()) == 1
    rows[~gone].to_csv(index, index=False)


def _with_a_changed_offset(
    base: Path,
    lost: Entry,
    built: Sequence[Entry],
    *,
    outside: bool = False,
) -> Dataset:
    """A study that ran :data:`NAMED`, whose entry *lost* then lost camera ``b``.

    The offset of camera ``b`` changed in between, and the clocks of *built* were built
    again, so the lined-up rows of those entries are of other frames than a run writes.
    Under *outside* the study and its run also hold :data:`OUTSIDE`, with both cameras,
    and no reader of the lined-up rows covers it.
    """
    also: dict[Entry, str] = {OUTSIDE: "ab"} if outside else {}
    ds = lined_study(
        base / "study",
        {**_both(), **also, lost: "abc"},
        offsets=dict.fromkeys("abc", 0.0),
    )
    _ = run_pipeline(ds, NAMED, step_scopes=_narrowed_readers() if outside else SCOPES)
    offsets: dict[str, JsonValue] = {"a": 0.0, "b": PERIOD, "c": 0.0}
    declare_source(
        ds,
        stores_dir(base / "study-recorded"),
        clock={"kind": "rate_offset", "offset_s": offsets},
    )
    assert not ds.build_clocks(list(built)).failed
    _unlist_camera_b(ds, lost)
    return ds


@pytest.mark.parametrize("outside", [False, True], ids=["all-read", "one-outside"])
def test_a_drifted_entry_without_a_camera_that_is_alone_to_compute_ends_the_scoring(
    tmp_path: Path, outside: bool
) -> None:
    lost = TRAIN_ENTRIES[0]
    built = [lost, OUTSIDE] if outside else [lost]
    ds = _with_a_changed_offset(tmp_path, lost, built, outside=outside)
    scopes = SCOPES
    if outside:
        scopes = {**_narrowed_readers(), "lined": Scope(entries=list(ENTRIES))}

    planned = _score_named(ds, tmp_path / "dry", dry_run=True, step_scopes=scopes)
    with pytest.raises(AllEntriesFailed, match="train__s1"):
        _ = _score_named(ds, tmp_path / "out", step_scopes=scopes)

    [warning] = [line for line in planned.warnings if "no camera 'b'" in line]
    assert "the step fails as a whole" not in warning
    assert "the scoring ends without a score" in warning


@pytest.mark.parametrize(
    ("lost", "warned"),
    [(TRAIN_ENTRIES[0], False), (TEST_ENTRY, True)],
    ids=["training", "held-out"],
)
def test_a_drifted_entry_without_a_camera_beside_others_costs_no_score(
    tmp_path: Path, lost: Entry, warned: bool
) -> None:
    """The run fails the entry, and its earlier rows are read."""
    ds = _with_a_changed_offset(tmp_path, lost, ENTRIES)

    planned = _score_named(ds, tmp_path / "dry", dry_run=True)
    scored = _score_named(ds, tmp_path / "out")

    for result in (planned, scored):
        lines = [line for line in result.warnings if "no camera 'b'" in line]
        assert len(lines) == int(warned)
        assert all("keeps its earlier result" in line for line in lines)
    assert [model.name for model in scored.models] == ["both"]


def test_a_shortfall_names_no_camera_that_no_step_reads(tmp_path: Path) -> None:
    """An entry without its clock rows, beside a views step that nothing reads."""
    held = dict.fromkeys(ENTRIES, "abc")
    ds = lined_study(tmp_path / "study", {**held, LACKING: "ab"})
    index = ds.get_root("clocks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != LACKING[1]].to_csv(index, index=False)
    recipe = recipe_of(
        *NAMED.model_dump(mode="json")["steps"],
        _lined({"step": "agg", "cameras": ["a", "c"]}, step_id="beside"),
    )

    with pytest.raises(CoverageShortfall) as refused:
        _ = score_heldout(
            ds,
            recipe,
            answers=ScoreAnswers(models={"both": ["classify"]}),
            heldout="test",
            out=tmp_path / "out",
            protocol=PROTOCOL,
            step_scopes=SCOPES,
        )

    message = str(refused.value)
    assert "Complete the steps above it, or score held-out data" in message
    assert "no camera 'c'" not in message


def test_the_remedy_of_a_refused_plan_is_a_sentence_of_its_own(
    tmp_path: Path,
) -> None:
    """The one held-out entry has one camera, so its evaluation selects nothing."""
    ds = lined_study(tmp_path / "study", {**_both(), TEST_ENTRY: "a"})

    with pytest.raises(ScoreRefused) as refused:
        _ = _score_named(ds, tmp_path / "dry", dry_run=True)

    assert "the dataset holds. A scoring sets the scope" in str(refused.value)


# --- Clocks -----------------------------------------------------------------------


def test_an_entry_without_a_camera_is_refused_below(tmp_path: Path) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), ("train", "s3"): "ac"})
    before = run_log_names(ds)

    with pytest.raises(CoverageShortfall) as shortfall:
        _ = run_pipeline(ds, NAMED, step_scopes=SCOPES)

    [refused] = [line for line in _entry_errors(ds, before) if "view_missing" in line]
    assert "train__s3" in refused
    assert shortfall.value.step_id == "labeled"
    kept = Scope(entries=list(ENTRIES))
    without = {
        "lined": kept,
        "labeled": Scope(entries=list(TRAIN_ENTRIES)),
        "classify": kept,
        "evaluate": kept,
    }
    ran = run_pipeline(ds, NAMED, step_scopes=without)
    assert all(outcome.run_id for outcome in ran.outcomes)


def test_a_partial_run_goes_on_below_an_entry_without_a_camera(tmp_path: Path) -> None:
    ds = lined_study(tmp_path / "study", {**_both(), ("train", "s3"): "ac"})

    ran = run_pipeline(ds, NAMED, step_scopes=SCOPES, allow_partial=True)

    assert all(outcome.run_id for outcome in ran.outcomes)
    plan = plan_pipeline(ds, NAMED, step_scopes=SCOPES)
    assert ("train", "s3") not in _step(plan, "classify").coverage.present


def _entry_errors(ds: Dataset, before: set[str]) -> list[str]:
    """The ``entry_error`` lines of the run logs written after *before*."""
    return [
        line
        for name in sorted(run_log_names(ds) - before)
        for line in (run_log_dir(ds.base_dir) / name).read_text().splitlines()
        if '"entry_error"' in line
    ]


def test_a_changed_offset_names_the_lined_entries_and_the_next_run_computes_below(
    tmp_path: Path,
) -> None:
    """A step below the lined rows is named as changed only once they are computed."""
    ds = lined_study(tmp_path / "study", _both(), offsets={"a": 0.0, "b": 0.0})
    _ = run_pipeline(ds, CLASSIFIED, step_scopes=SCOPES)
    before = plan_pipeline(ds, CLASSIFIED, step_scopes=SCOPES)
    old = _output(ds, _step(before, "lined"), TEST_ENTRY).set_index("frame")
    folder = stores_dir(tmp_path / "study-recorded")

    declare_source(
        ds, folder, clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": PERIOD}}
    )
    assert not ds.build_clocks(list(ENTRIES)).failed
    after = plan_pipeline(ds, CLASSIFIED, step_scopes=SCOPES)
    ran = run_pipeline(ds, CLASSIFIED, step_scopes=SCOPES)

    assert set(_step(after, "lined").drift) == set(ENTRIES)
    assert [_step(after, step).drift for step in ("labeled", "classify")] == [()] * 2
    for step_id in ("lined", "labeled", "classify"):
        assert _step(after, step_id).run_id == _step(before, step_id).run_id
    states = {outcome.step_id: outcome.state for outcome in ran.outcomes}
    assert [states[step] for step in ("lined", "labeled", "classify")] == ["ran"] * 3
    settled = plan_pipeline(ds, CLASSIFIED, step_scopes=SCOPES)
    assert settled.is_complete
    # Camera b is one period later, so each of its frames meets the next one of a.
    new = _output(ds, _step(settled, "lined"), TEST_ENTRY).set_index("frame")
    np.testing.assert_allclose(
        new.loc[1 : FRAMES - 1, "speed_mean__b"].to_numpy(),
        old.loc[0 : FRAMES - 2, "speed_mean__b"].to_numpy(),
        equal_nan=True,
    )


OVER_TRACKS: Final = recipe_of(
    TREX_STEP, _lined({"step": "trex", "cameras": "all"}, ids="shared")
)
"""The tracks of the cameras, lined up."""


def test_an_entry_without_a_clock_fails_alone_until_a_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failed entry is not attempted again for a while.
    monkeypatch.setattr(failures, "BACKOFF_SECONDS", 0.0)
    ds = lined_study(tmp_path / "study", _both(TRAIN_ENTRIES[0], TEST_ENTRY))
    index = ds.get_root("clocks") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != TEST_ENTRY[1]].to_csv(index, index=False)
    before = run_log_names(ds)

    ran = run_pipeline(ds, OVER_TRACKS, allow_partial=True)

    [refused] = _entry_errors(ds, before)
    assert "clock_missing" in refused and "test__t1" in refused
    status = run_status_wire(ds.base_dir, _execution(ran, "lined"))
    assert status is not None and status.outcome == "partial"
    lined = plan_pipeline(ds, OVER_TRACKS).step("lined")
    assert set(lined.coverage.present) == {TRAIN_ENTRIES[0]}

    built = invoke_json(["clocks", "build", "-m", str(ds.manifest_path), "--json"])
    assert built
    _ = run_pipeline(ds, OVER_TRACKS)
    assert len(_output(ds, _step(plan_pipeline(ds, OVER_TRACKS), "lined"), TEST_ENTRY))


VIDEO_ENTRY: Final[Entry] = ("train", "rec")


def _clip(camera: str) -> MediaClip:
    return view_clip(camera, group=VIDEO_ENTRY[0], codec="mjpeg")


def _tracked(ds: Dataset, entry: Entry, camera: str, frames: int) -> None:
    """Track *camera* over the *frames* frames of its video, as a tracker records it."""
    variant = trex_step_variant(ds, entry, camera=camera)
    add_tracks_table(
        ds,
        variant,
        lined_tracks(entry, camera, frames),
        carries_tracklets=True,
        camera=camera,
        media_frames=frames,
    )
    index = tracks_index_path(ds)
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    named = (rows["run_id"] == variant) & (rows["camera"] == camera)
    composition = media_compositions_for(ds, ds.media_entries())[entry]
    rows.loc[named, "consumed_media_composition"] = composition
    rows.to_csv(index, index=False)


def _videos(base: Path, frames: Mapping[str, int] | None = None) -> Dataset:
    """A dataset of a video and a tracks table per camera, on a declared rate.

    *frames* names the cameras whose video is transcoded to another length before
    the clocks are built.
    """
    ds = make_dataset(
        base / "ds", roots=("media_raw", "media", "tracks", "clocks", "features")
    )
    add_videos(ds, _clip("a"), _clip("b"))
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": {"a": 0, "b": 0}}
    )
    counts = {"a": 20, "b": 20, **(frames or {})}
    for camera in frames or {}:
        _ = transcode_view(ds, _clip(camera), frames=counts[camera])
    assert not ds.build_clocks([VIDEO_ENTRY]).failed
    for camera, count in counts.items():
        _tracked(ds, VIDEO_ENTRY, camera, count)
    return ds


def _named(ds: Dataset) -> tuple[Entry, ...]:
    """The entries that a plan names for the lined step."""
    return _step(plan_pipeline(ds, OVER_TRACKS), "lined").drift


def _refusal(ds: Dataset, recipe: Recipe) -> str:
    before = run_log_names(ds)
    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(ds, recipe)
    [refused] = _entry_errors(ds, before)
    return refused


def _overwrite(ds: Dataset) -> None:
    """Compute the lined step again over its written entry, as ``--overwrite`` does."""
    plan = plan_pipeline(ds, OVER_TRACKS)
    views = {camera: _step(plan, f"trex@{camera}").run_id for camera in "ab"}
    params: dict[str, object] = {
        "views": views,
        "reference_camera": "a",
        "ids": "shared",
    }
    _ = run_feature(ds, AlignViews(params=params), overwrite=True)


def _lined_table(ds: Dataset) -> pd.DataFrame:
    step = _step(plan_pipeline(ds, OVER_TRACKS), "lined")
    return _output(ds, step, VIDEO_ENTRY).reset_index(drop=True)


def test_a_derivative_of_the_same_length_and_rate_changes_nothing(
    tmp_path: Path,
) -> None:
    ds = _videos(tmp_path)
    _ = run_pipeline(ds, OVER_TRACKS)
    written = _lined_table(ds)

    _ = transcode_view(ds, _clip("b"), frames=20)

    assert _named(ds) == ()
    _overwrite(ds)
    pd.testing.assert_frame_equal(_lined_table(ds), written)


def test_a_shorter_derivative_is_refused_until_a_build_and_a_tracking(
    tmp_path: Path,
) -> None:
    ds = _videos(tmp_path / "moved")
    _ = transcode_view(ds, _clip("b"), frames=15)

    assert "clock_missing" in _refusal(ds, OVER_TRACKS)

    assert not ds.build_clocks([VIDEO_ENTRY]).failed
    assert "made from a file of 20 frames" in _refusal(ds, OVER_TRACKS)
    _tracked(ds, VIDEO_ENTRY, "b", 15)
    _ = run_pipeline(ds, OVER_TRACKS)
    fresh = _videos(tmp_path / "fresh", {"b": 15})
    _ = run_pipeline(fresh, OVER_TRACKS)
    pd.testing.assert_frame_equal(_lined_table(ds), _lined_table(fresh))


def test_a_written_entry_is_named_only_after_a_build(tmp_path: Path) -> None:
    ds = _videos(tmp_path / "moved")
    _ = run_pipeline(ds, OVER_TRACKS)
    written = _lined_table(ds)
    _ = transcode_view(ds, _clip("b"), frames=15)

    _ = run_pipeline(ds, OVER_TRACKS)

    assert _named(ds) == ()
    pd.testing.assert_frame_equal(_lined_table(ds), written)
    before = run_log_names(ds)
    with pytest.raises(AllEntriesFailed):
        _overwrite(ds)
    [refused] = _entry_errors(ds, before)
    assert "clock_missing" in refused

    assert not ds.build_clocks([VIDEO_ENTRY]).failed

    assert _named(ds) == (VIDEO_ENTRY,)
    assert "made from a file of 20 frames" in _refusal(ds, OVER_TRACKS)
    _tracked(ds, VIDEO_ENTRY, "b", 15)
    _ = run_pipeline(ds, OVER_TRACKS)
    fresh = _videos(tmp_path / "fresh", {"b": 15})
    _ = run_pipeline(fresh, OVER_TRACKS)
    pd.testing.assert_frame_equal(_lined_table(ds), _lined_table(fresh))


def test_frame_times_of_a_longer_file_stay_refused_after_a_build(
    tmp_path: Path,
) -> None:
    """The frame times are a file of the camera's, which a transcode does not cut."""
    ds = make_dataset(
        tmp_path / "ds", roots=("media_raw", "media", "tracks", "clocks", "features")
    )
    add_videos(ds, _clip("a"), _clip("b"))
    for camera in "ab":
        _ = write_view_frametimes(ds, camera, frame_times(20))
    declare_source(
        ds, views_dir(ds), clock={"kind": "timestamps", "reader": "frametimes_npy"}
    )
    assert not ds.build_clocks([VIDEO_ENTRY]).failed
    for camera in "ab":
        _tracked(ds, VIDEO_ENTRY, camera, 20)
    _ = transcode_view(ds, _clip("b"), frames=15)
    assert "clock_missing" in _refusal(ds, OVER_TRACKS)

    built = ds.build_clocks([VIDEO_ENTRY])

    assert built.failed
    assert "clock_missing" in _refusal(ds, OVER_TRACKS)


# --- The other shapes of a recipe -------------------------------------------------


@pytest.mark.parametrize("reference", ["a", "c"])
def test_the_counts_of_a_run_are_those_of_the_clock_report(
    tmp_path: Path, reference: str
) -> None:
    ds = lined_study(tmp_path / "study", {TRAIN_ENTRIES[0]: "abc"})
    recipe = recipe_of(*AGGREGATED, _lined(ALL_AGGREGATES, reference=reference))

    ran = run_pipeline(ds, recipe)

    execution = _execution(ran, "lined")
    [record] = runlog.read_views_unpaired(run_log_dir(ds.base_dir), execution)["items"]
    payload = invoke_json(["clocks", "report", "-m", str(ds.manifest_path), "--json"])
    [entry] = TypeAdapter(list[dict[str, object]]).validate_python(payload["entries"])
    reported = {
        frozenset((pair["camera_a"], pair["camera_b"])): pair
        for pair in TypeAdapter(list[dict[str, object]]).validate_python(entry["pairs"])
    }
    assert len(reported) == 3
    assert len(record["pairs"]) == 2
    for pair in record["pairs"]:
        found = reported[frozenset((pair["camera_a"], pair["camera_b"]))]
        assert found["tolerance_s"] == pytest.approx(pair["tolerance_s"])
        assert found["paired"] == pair["paired"]
        unpaired = {
            found["camera_a"]: found["unpaired_a"],
            found["camera_b"]: found["unpaired_b"],
        }
        assert unpaired == {
            pair["camera_a"]: pair["unpaired_a"],
            pair["camera_b"]: pair["unpaired_b"],
        }
    status = run_status_wire(ds.base_dir, execution)
    assert status is not None
    assert status.entries_views_unpaired == 1


ALL_SPEEDS: Final[JsonValue] = {"step": "speed", "cameras": "all"}


def test_shared_ids_line_up_the_animals_of_each_camera(tmp_path: Path) -> None:
    ds = lined_study(tmp_path / "study", _both(TEST_ENTRY))
    speed = (TREX_STEP, _speed("speed", "trex"))
    shared = recipe_of(*speed, _lined(ALL_SPEEDS, ids="shared"))

    _ = run_pipeline(ds, shared)

    lined = _output(ds, _step(plan_pipeline(ds, shared), "lined"), TEST_ENTRY)
    assert lined.groupby("frame")["id"].agg(list).tolist() == [[0, 1]] * FRAMES
    assert {"speed__a", "speed__b"} <= set(lined.columns)
    before = run_log_names(ds)
    with pytest.raises(RecipeRefused, match="ids='shared'"):
        _ = run_pipeline(ds, recipe_of(*speed, _lined(ALL_SPEEDS)))
    assert run_log_names(ds) == before


def test_lined_up_tracks_feed_a_column_across_cameras(tmp_path: Path) -> None:
    ds = lined_study(tmp_path / "study", _both(TEST_ENTRY))
    recipe = recipe_of(
        TREX_STEP,
        _lined({"step": "trex", "cameras": "all"}, ids="shared"),
        {
            "id": "apart",
            "type": "feature",
            "feature": "derive-columns",
            "inputs": [{"step": "lined"}],
            "params": {"columns": [{"name": "apart", "expr": "X__a - X__b"}]},
        },
    )

    _ = run_pipeline(ds, recipe)

    found = _output(ds, _step(plan_pipeline(ds, recipe), "apart"), TEST_ENTRY)
    seen = {
        camera: lined_tracks(TEST_ENTRY, camera).set_index(["time", "id"])["X"]
        for camera in "ab"
    }
    expected = (seen["a"] - seen["b"]).to_numpy()
    np.testing.assert_allclose(
        found.sort_values(["frame", "id"])["apart"], expected, equal_nan=True
    )


def _joined(speed: str, reference: str) -> dict[str, JsonValue]:
    """The step ``joined``, over the lined rows and the speeds of the step *speed*.

    The rows are on the frames of camera *reference*.
    """
    own = f"speed - speed_mean__{reference}"
    return {
        "id": "joined",
        "type": "feature",
        "feature": "derive-columns",
        "inputs": [{"step": "lined"}, {"step": speed}],
        "params": {"columns": [{"name": "own", "expr": own}]},
    }


@pytest.mark.parametrize("reference", ["a", "b"])
def test_a_lined_table_merges_with_a_table_of_its_reference_camera(
    tmp_path: Path, reference: str
) -> None:
    ds = lined_study(tmp_path / "study", _both(TEST_ENTRY))
    tracker: dict[str, JsonValue] = {
        **TREX_STEP,
        "id": "trex_one",
        "params": {"detect_type": "background_subtraction", "camera": reference},
    }
    head = (*AGGREGATED, _lined(ALL_AGGREGATES, reference=reference))
    joined = _joined("speed_one", reference)
    one = recipe_of(*head, tracker, _speed("speed_one", "trex_one"), joined)

    plan = plan_pipeline(ds, one)
    _ = run_pipeline(ds, one)

    assert plan.problems == ()
    found = _output(ds, _step(plan_pipeline(ds, one), "joined"), TEST_ENTRY)
    frames = len(lined_moments(reference, FRAMES))
    assert len(found) == 2 * frames
    own = found.groupby("frame")["own"].mean().dropna()
    assert len(own) == frames - 1
    np.testing.assert_allclose(own, 0.0, atol=1e-9)

    expanded = recipe_of(*head, _joined("speed", reference))
    refused = plan_pipeline(ds, expanded, refuse=False)
    other = "b" if reference == "a" else "a"
    assert f"joined@{other}" in {step for step, _ in problem_places(refused)}
    before = run_log_names(ds)
    with pytest.raises(RecipeInvalid):
        _ = run_pipeline(ds, expanded)
    assert run_log_names(ds) == before


@pytest.mark.parametrize("reference", ["a", "b"])
def test_labels_are_read_on_the_frames_of_the_reference_camera(
    tmp_path: Path, reference: str
) -> None:
    """Labels made on camera ``a`` are wrong on the frames of ``b`` after a drop."""
    ds = lined_study(tmp_path / "study", _both(TEST_ENTRY))
    recipe = recipe_of(
        *AGGREGATED,
        CONVERT_LABELS_STEP,
        _lined(ALL_AGGREGATES, reference=reference),
    )
    _ = run_pipeline(ds, recipe)
    lined = _output(ds, _step(plan_pipeline(ds, recipe), "lined"), TEST_ENTRY)
    [path] = ds.get_root("labels").rglob(f"{make_entry_key(*TEST_ENTRY)}.npz")

    read = labels_for_rows(path, lined, GroundTruthLabelsSource())

    moments = np.rint(lined["time"].to_numpy() / PERIOD).astype(int)
    right = lined_labels(TEST_ENTRY)[moments]
    wrong = lined.loc[read != right, "frame"].tolist()
    shifted = [
        frame
        for frame in range(DROPPED, FRAMES - 1)
        if lined_labels(TEST_ENTRY)[frame] != lined_labels(TEST_ENTRY)[frame + 1]
    ]
    assert wrong == ([] if reference == "a" else shifted)
    assert shifted


# --- A scoring revision over rows of two tracks variants ------------------------

SCORING: Final[JsonValue] = {"kind": "behavior", "revisions": [{"key": "7"}]}
JOINED: Final = "reads more than one tracks variant"
PER_CAMERA_REMEDY: Final = (
    "one classifier for each camera and align-views over the classifiers"
)


def _score(ds: Dataset, *cameras: str) -> None:
    """Save the labels of each entry as a scoring linked in the variants of *cameras*."""
    rows = pd.read_csv(tracks_index_path(ds), dtype=str, keep_default_na=False)
    variants: list[str] = []
    for camera in cameras:
        [variant] = set(rows[rows["camera"] == camera]["run_id"])
        variants.append(variant)
    sequences: list[BehaviorSequence] = []
    for entry in sorted(ENTRIES):
        edges = np.diff(np.r_[0, lined_labels(entry), 0])
        bouts = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        events = tuple(
            BehaviorEvent(
                individual=individual,
                partner=None,
                category=1,
                point=False,
                start_frame=int(start),
                end_frame=int(stop),
                modifiers={},
            )
            for start, stop in bouts
            for individual in (1, 2)
        )
        individuals = tuple(
            BehaviorIndividual(
                id=identity + 1,
                links={variant: (identity,) for variant in variants},
                scored=(0, FRAMES),
            )
            for identity in range(2)
        )
        sequences.append(BehaviorSequence(*entry, 10.0, individuals, events))
    run = BehaviorCategory(id=1, name="run", type="interval", scope="individual")
    ethogram = BehaviorEthogram(id=3, categories=(run,), modifiers=())
    _ = write_revision(ds, "7", BehaviorEventSet(ethogram, tuple(sequences)))


def _scored(suffix: str, *rows: str) -> list[dict[str, JsonValue]]:
    """:func:`_classifier` over the steps *rows*, reading the scoring :data:`SCORING`."""
    labeled, classify, evaluate = _classifier(suffix, rows[0])
    for step in (labeled, classify):
        step["inputs"] = [{"step": row} for row in rows]
    for step in (labeled, evaluate):
        params = step["params"]
        assert isinstance(params, dict)
        step["params"] = {**params, "labels": SCORING}
    return [labeled, classify, evaluate]


def _variant_readers(plan: Plan) -> list[tuple[str, str]]:
    """Each step and field of a problem of *plan* that names two tracks variants."""
    return [(each.step, each.where) for each in plan.problems if JOINED in each.message]


ONE_CAMERA: Final = (
    {**TREX_STEP, "id": "trex_a", "params": {**TREX_STEP_PARAMS, "camera": "a"}},
    {**TREX_STEP, "id": "trex_b", "params": {**TREX_STEP_PARAMS, "camera": "b"}},
    _speed("speed_a", "trex_a"),
    _speed("speed_b", "trex_b"),
)
"""A tracker step and a speed step of each of the cameras ``a`` and ``b``."""


@pytest.mark.parametrize("rows", ["speed", "trex"], ids=["runs", "variants"])
def test_a_scoring_over_lined_rows_is_a_problem_before_and_after_they_exist(
    tmp_path: Path, rows: str
) -> None:
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    steps = (*AGGREGATED, _lined({"step": rows, "cameras": "all"}, ids="shared"))
    recipe = recipe_of(*steps, *_scored("", "lined"))
    # ``evaluate`` reads a step below the refused one, which leaves it unresolved.
    expected = [("labeled", "params.labels")]

    before = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)
    with pytest.raises(RecipeInvalid):
        _ = run_pipeline(ds, recipe, step_scopes=SCOPES)
    written = [_step(before, "lined").storage_name]
    assert not any((ds.get_root("features") / name).exists() for name in written)
    _ = run_pipeline(ds, recipe_of(*steps))
    after = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)

    assert _variant_readers(before) == expected
    assert _variant_readers(after) == expected
    assert [each.message for each in before.problems] == [
        each.message for each in after.problems
    ]
    [message] = [each.message for each in before.problems if JOINED in each.message]
    assert PER_CAMERA_REMEDY in message
    assert "converted labels" in message


def test_a_scoring_read_per_camera_is_lined_up_over_the_classifiers(
    tmp_path: Path,
) -> None:
    """The remedy that the refusal names."""
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    labeled, classify, _ = _scored("", "speed")
    lined = _lined({"step": "classify", "cameras": "all"}, ids="shared")
    recipe = recipe_of(TREX_STEP, _speed("speed", "trex"), labeled, classify, lined)

    _ = run_pipeline(ds, recipe, step_scopes=SCOPES)

    plan = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)
    table = _output(ds, _step(plan, "lined"), TEST_ENTRY)
    assert {"predicted_label__a", "predicted_label__b"} <= set(table.columns)


def test_a_scoring_over_two_inputs_of_other_variants_is_a_problem(
    tmp_path: Path,
) -> None:
    """No step over views: a step reads the speeds of both cameras."""
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    recipe = recipe_of(*ONE_CAMERA, *_scored("", "speed_a", "speed_b"))

    plan = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)

    assert ("labeled", "params.labels") in _variant_readers(plan)


def test_a_scoring_over_one_variant_is_no_problem(tmp_path: Path) -> None:
    """A guard: two inputs of the same camera."""
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    aggregate = _aggregate("agg_a", "speed_a")
    recipe = recipe_of(*ONE_CAMERA, aggregate, *_scored("", "speed_a", "agg_a"))

    plan = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)

    assert _variant_readers(plan) == []


def test_converted_labels_over_lined_rows_are_no_problem(tmp_path: Path) -> None:
    """A guard."""
    ds = lined_study(tmp_path / "study", _both())
    lined = _lined({"step": "speed", "cameras": "all"}, ids="shared")
    recipe = recipe_of(
        *AGGREGATED, CONVERT_LABELS_STEP, lined, *_classifier("", "lined")
    )

    plan = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)

    assert plan.problems == ()


def test_a_bound_or_unread_reader_of_lined_rows_is_no_problem(tmp_path: Path) -> None:
    """``classify`` is bound, so ``labeled`` is unread and neither is computed."""
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    lined = _lined({"step": "speed", "cameras": "all"}, ids="shared")
    labeled, classify, _ = _scored("", "lined")
    recipe = recipe_of(*AGGREGATED, lined, labeled, classify)
    planned = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)
    assert _variant_readers(planned) == [("labeled", "params.labels")]
    storage = _step(planned, "classify").storage_name
    _ = write_lineage_run(ds.get_root("features"), storage, "0.1-bound", {})

    plan = plan_pipeline(
        ds,
        recipe,
        step_scopes=SCOPES,
        bind={"classify": BoundRef(feature=storage, run_id="0.1-bound")},
        refuse=False,
    )

    assert _step(plan, "labeled").unread
    assert plan.problems == ()


def test_a_scoring_behind_templates_of_another_variant_is_a_problem(
    tmp_path: Path,
) -> None:
    """The clusters read camera ``a``, and their templates camera ``b``."""
    ds = lined_study(tmp_path / "study", _both())
    _score(ds, "a", "b")
    recipe = recipe_of(
        *ONE_CAMERA,
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed_b"}],
            "params": {"n_templates": 20},
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "speed_a"}],
            "params": {"templates": {"step": "templates"}, "k": 2},
        },
        *_scored("", "kmeans"),
    )

    plan = plan_pipeline(ds, recipe, step_scopes=SCOPES, refuse=False)

    assert ("labeled", "params.labels") in _variant_readers(plan)


def test_a_plan_refuses_literal_views_of_swapped_cameras(tmp_path: Path) -> None:
    ds = lined_study(tmp_path / "study", _both())
    a, b = (trex_step_variant(ds, camera=camera) for camera in "ab")

    swapped = recipe_of(_lined({"a": b, "b": a}, ids="shared"))
    planned = plan_pipeline(ds, swapped, refuse=False)

    [problem] = planned.problems
    assert (problem.step, problem.where) == ("lined", "params.views")
    assert "names camera 'b', listed under camera 'a'" in problem.message
