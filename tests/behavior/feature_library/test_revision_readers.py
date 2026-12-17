"""The eleven features that read a scoring revision, run on a CalMS21-shaped dataset.

A scoring is saved as a revision of the ``behavior`` series, and each reader names it
in its ``labels`` field. The dataset's tracks are converted first, because a revision
links each scored individual to the objects of one tracks variant. ``feral`` and
``label-predictions`` take a labels source too and refuse ``revisions``, and a run of
a reader that names no revision keeps its identifier and its cached entries.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.evaluate_labels import METRICS_FILE, EvaluateLabels
from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.behavior.feature_library.feral_feature import FeralFeature
from mosaic.behavior.feature_library.label_predictions import (
    LabelPredictions,
    PredictionsLabelsSource,
)
from mosaic.core.annotations.behavior_events import (
    BehaviorCategory,
    BehaviorEthogram,
    BehaviorEvent,
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
)
from mosaic.core.dataset import Dataset
from mosaic.core.evaluation import EvaluationReport
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.graph import PipelineRun, Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.inventory.params import ScopeBlock, read_run_params
from mosaic.core.pipeline.labels_source import (
    RevisionsSourceRefused,
    resolve_labels_source,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Feature, GroundTruthLabelsSource, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    calms21_dataset,
    write_revision,
)

KEY: Final = "7"
FRAMES: Final = 120
ATTACK, CHASE, GROOM = 1, 2, 3
TRAIN_ENTRIES: Final = [("train", f"s{number}") for number in range(1, 5)]
TEST_ENTRIES: Final = [("test", "t1"), ("test", "t2")]
TRAIN: Final = Scope(groups=["train"])
BOTH: Final = Scope(groups=["train", "test"])
ETHOGRAM: Final = BehaviorEthogram(
    id=4,
    categories=(
        BehaviorCategory(id=ATTACK, name="attack", type="interval", scope="directed"),
        BehaviorCategory(id=CHASE, name="chase", type="interval", scope="directed"),
        BehaviorCategory(id=GROOM, name="groom", type="interval", scope="individual"),
    ),
    modifiers=(),
)

type Step = dict[str, JsonValue]


def _event(
    individual: int, partner: int | None, category: int, start: int, end: int
) -> BehaviorEvent:
    return BehaviorEvent(
        individual=individual,
        partner=partner,
        category=category,
        point=False,
        start_frame=start,
        end_frame=end,
        modifiers={},
    )


def _sequence(entry: tuple[str, str], variant: str, shift: int) -> BehaviorSequence:
    """One scored sequence: two mice, linked to objects 0 and 1 of *variant*."""
    return BehaviorSequence(
        group=entry[0],
        sequence=entry[1],
        fps=30.0,
        individuals=(
            BehaviorIndividual(id=21, links={variant: (0,)}, scored=(0, FRAMES - 1)),
            BehaviorIndividual(id=22, links={variant: (1,)}, scored=(0, FRAMES - 1)),
        ),
        events=(
            _event(21, 22, ATTACK, 10 + shift, 30 + shift),
            _event(22, 21, CHASE, 40, 55 + shift),
            _event(21, None, GROOM, 60, 80 + shift),
            _event(21, 22, ATTACK, 90, 105),
        ),
    )


def _dataset(base: Path) -> Dataset:
    """Two groups of CalMS21 sequences, converted, with one scoring saved as revision 1."""
    ds = calms21_dataset(
        base,
        {
            "train": {"a": {name: FRAMES for _, name in TRAIN_ENTRIES}},
            "test": {"a": {name: FRAMES for _, name in TEST_ENTRIES}},
        },
        seed=11,
        n_classes=3,
    )
    converted = run_pipeline(
        ds,
        Recipe.model_validate(
            {"schema_version": 1, "name": "tracks", "steps": [CONVERT_TRACKS_STEP]}
        ),
    )
    variant = converted.outcomes[0].run_id
    sequences = tuple(
        _sequence(entry, variant, shift)
        for shift, entry in enumerate([*TRAIN_ENTRIES, *TEST_ENTRIES])
    )
    _ = write_revision(
        ds, KEY, BehaviorEventSet(ethogram=ETHOGRAM, sequences=sequences)
    )
    return ds


def _revisions(**controls: JsonValue) -> dict[str, JsonValue]:
    """A labels source that reads the saved scoring's latest revision."""
    return {"kind": "behavior", "revisions": [{"key": KEY}], **controls}


def _pair_labels() -> dict[str, JsonValue]:
    """The pair reading: the two directed categories, which a pair row's ids match."""
    return _revisions(categories=[ATTACK, CHASE])


def _steps(*steps: Step) -> list[Step]:
    return [
        CONVERT_TRACKS_STEP,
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
        *steps,
    ]


def _recipe(*steps: Step) -> Recipe:
    return Recipe.model_validate(
        {"schema_version": 1, "name": "revisions", "steps": _steps(*steps)}
    )


def _labeled(labels: Mapping[str, JsonValue]) -> Step:
    return {
        "id": "labeled",
        "type": "feature",
        "feature": "extract-labeled-templates",
        "inputs": [{"step": "pairs"}],
        "params": {"labels": dict(labels), "n_total": 300, "test_fraction": 0.0},
    }


def _classifier() -> Step:
    return {
        "id": "clf",
        "type": "feature",
        "feature": "xgboost",
        "inputs": [{"step": "pairs"}],
        "params": {
            "templates": {"step": "labeled"},
            "default_class": 0,
            "n_estimators": 5,
            "n_jobs": 1,
            "random_state": 1,
            "cv_folds": 3,
        },
    }


def _root(
    ds: Dataset,
    recipe: Recipe,
    run: PipelineRun,
    step: str,
    scopes: Mapping[str, Scope],
) -> Path:
    outcome = next(o for o in run.outcomes if o.step_id == step)
    planned = plan_pipeline(ds, recipe, step_scopes=scopes).step(step)
    return ds.get_root("features") / planned.storage_name / str(outcome.run_id)


def _scope_block(root: Path) -> ScopeBlock:
    read = read_run_params(root)
    assert read.params is not None
    return read.params.scope


@pytest.fixture(scope="module")
def revision_dataset(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Dataset]:
    yield _dataset(tmp_path_factory.mktemp("revisions") / "ds")


# --- A run over a revision --------------------------------------------------------

LABELED_SCOPES: Final = {"labeled": TRAIN, "clf": TRAIN, "statistics": BOTH}


def _single_label_recipe() -> Recipe:
    return _recipe(
        _labeled(_pair_labels()),
        _classifier(),
        {
            "id": "statistics",
            "type": "feature",
            "feature": "label-statistics",
            "inputs": ["tracks"],
            "tracks": {"step": "tracks"},
            "params": {"labels": _revisions()},
        },
    )


@pytest.fixture(scope="module")
def single_label_run(revision_dataset: Dataset) -> PipelineRun:
    return run_pipeline(
        revision_dataset, _single_label_recipe(), step_scopes=LABELED_SCOPES
    )


def _step_root(ds: Dataset, run: PipelineRun, step: str) -> Path:
    return _root(ds, _single_label_recipe(), run, step, LABELED_SCOPES)


def test_the_templates_the_classifier_and_the_statistics_run_over_a_revision(
    single_label_run: PipelineRun,
) -> None:
    states = {o.step_id: o.state for o in single_label_run.outcomes}
    assert {step: state for step, state in states.items() if step != "tracks"} == {
        step: "ran" for step in states if step != "tracks"
    }


def test_the_templates_hold_the_classes_of_the_revision(
    revision_dataset: Dataset, single_label_run: PipelineRun
) -> None:
    root = _step_root(revision_dataset, single_label_run, "labeled")

    templates = pd.read_parquet(root / "templates.parquet")

    assert set(templates["label"]) == {0, ATTACK, CHASE}


@pytest.mark.parametrize("step", ["labeled", "statistics"])
def test_a_run_over_a_revision_records_the_behavior_root_and_its_read(
    revision_dataset: Dataset, single_label_run: PipelineRun, step: str
) -> None:
    scope = _scope_block(_step_root(revision_dataset, single_label_run, step))

    assert scope.consumed_roots == [BEHAVIOR_ROOT]
    assert scope.behavior_reads


def test_the_statistics_count_the_frames_of_each_scored_category(
    revision_dataset: Dataset, single_label_run: PipelineRun
) -> None:
    root = _step_root(revision_dataset, single_label_run, "statistics")

    table = pd.read_parquet(root / "train__s1.parquet").set_index("id")

    assert table.loc[0, "usage__attack"] == pytest.approx((21 + 16) / FRAMES)
    assert table.loc[0, "usage__groom"] == pytest.approx(21 / FRAMES)
    assert table.loc[1, "usage__chase"] == pytest.approx(16 / FRAMES)
    assert table.loc[1, "usage__attack"] == 0.0


def test_evaluate_labels_misses_the_selected_entries_that_its_input_lacks(
    revision_dataset: Dataset, single_label_run: PipelineRun
) -> None:
    ds = revision_dataset
    outcome = next(o for o in single_label_run.outcomes if o.step_id == "clf")
    planned = plan_pipeline(
        ds, _single_label_recipe(), step_scopes=LABELED_SCOPES
    ).step("clf")
    evaluate = EvaluateLabels(
        EvaluateLabels.Inputs(
            (Result(feature=planned.storage_name, run_id=outcome.run_id),)
        ),
        {
            "labels": _pair_labels(),
            "perspective": 0,
            "average_over": [0, ATTACK, CHASE],
            "unpredicted": "miss",
        },
    )

    result = run_feature(ds, evaluate, scope=BOTH)

    [metrics] = ds.get_root("features").glob(
        f"evaluate-labels*/{result.run_id}/{METRICS_FILE}"
    )
    report = EvaluationReport.model_validate_json(metrics.read_text())
    assert report.n_entries == len(TRAIN_ENTRIES) + len(TEST_ENTRIES)
    assert report.n_unpredicted_entries == len(TEST_ENTRIES)
    assert report.n_unpredicted > 0


# --- The multi-label reading ------------------------------------------------------

MULTI_SCOPES: Final = {"labeled": TRAIN, "classifier": TRAIN}


def _multi_label_recipe() -> Recipe:
    return _recipe(
        _labeled(_pair_labels()),
        {
            "id": "classifier",
            "type": "feature",
            "feature": "multi-head-classifier",
            "inputs": [{"step": "pairs"}],
            "params": {
                "templates": {"step": "labeled"},
                "labels": _revisions(),
                "device": "cpu",
                "head": "tcn",
                "head_config": {"hidden": 8, "blocks": 2},
                "batch_size": 4,
                "crop_length": 40,
                "min_run": 8,
                "learning_rate": 0.02,
                "steps": 30,
                "cv_folds": 2,
            },
        },
    )


@pytest.fixture(scope="module")
def multi_label_run(revision_dataset: Dataset) -> PipelineRun:
    _ = pytest.importorskip("torch")
    return run_pipeline(
        revision_dataset, _multi_label_recipe(), step_scopes=MULTI_SCOPES
    )


def test_the_multi_head_classifier_runs_over_a_revision(
    revision_dataset: Dataset, multi_label_run: PipelineRun
) -> None:
    root = _root(
        revision_dataset,
        _multi_label_recipe(),
        multi_label_run,
        "classifier",
        MULTI_SCOPES,
    )

    scored = pd.read_parquet(root / "train__s1.parquet")
    assert {"prob_attack", "prob_chase", "prob_groom"} <= set(scored.columns)
    assert _scope_block(root).consumed_roots == [BEHAVIOR_ROOT]


# --- The two readers that refuse ---------------------------------------------------


def _refusal(
    ds: Dataset, feature: Feature, field: str, source: GroundTruthLabelsSource
) -> RevisionsSourceRefused:
    scope = ResolvedScope(entries=set(TRAIN_ENTRIES), tracks_variants=("variant",))
    with pytest.raises(RevisionsSourceRefused) as refused:
        _ = resolve_labels_source(ds, feature, field, source, scope=scope)
    return refused.value


def test_feral_refuses_revisions_and_names_the_root(revision_dataset: Dataset) -> None:
    source = GroundTruthLabelsSource.model_validate(_revisions())
    feature = FeralFeature(
        FeralFeature.Inputs((Result(feature="upstream"),)),
        {
            "templates": {"feature": "extract-labeled-templates", "run_id": "0.8-abc"},
            "labels": _revisions(),
            "training": {},
        },
    )

    refused = _refusal(revision_dataset, feature, "labels", source)

    assert refused.field == "labels"
    assert f"'{BEHAVIOR_ROOT}' in consumed_roots" in str(refused)
    assert str(refused).startswith("feral:")


def test_label_predictions_refuses_revisions_and_names_the_root(
    revision_dataset: Dataset,
) -> None:
    predictions = {**_revisions(), "kind": "behavior"}
    source = PredictionsLabelsSource.model_validate(predictions)
    feature = LabelPredictions(
        LabelPredictions.Inputs(("tracks",)), {"predictions": predictions}
    )

    refused = _refusal(revision_dataset, feature, "predictions", source)

    assert refused.field == "predictions"
    assert f"'{BEHAVIOR_ROOT}' in consumed_roots" in str(refused)
    assert str(refused).startswith("label-predictions:")


# --- A run made before the declaration ---------------------------------------------

INDEX_SCOPES: Final = {
    "labeled": TRAIN,
    "clf": TRAIN,
    "tune": TRAIN,
    "evaluate": TRAIN,
    "statistics": BOTH,
}
DECLARING: Final = (
    "extract-labeled-templates",
    "tune-threshold",
    "evaluate-labels",
    "label-statistics",
)


def _index_recipe() -> Recipe:
    """The readers over the labels index, a conversion's variant, with no revision."""
    index: dict[str, JsonValue] = {"step": "labels"}
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "index",
            "steps": [
                CONVERT_LABELS_STEP,
                *_steps(
                    _labeled(index),
                    _classifier(),
                    {
                        "id": "tune",
                        "type": "feature",
                        "feature": "tune-threshold",
                        "inputs": [{"step": "clf"}],
                        "params": {
                            "labels": index,
                            "default_class": 0,
                            "average_over": [0, 1, 2],
                        },
                    },
                    {
                        "id": "evaluate",
                        "type": "feature",
                        "feature": "evaluate-labels",
                        "inputs": [{"step": "clf"}],
                        "params": {
                            "labels": index,
                            "perspective": 0,
                            "average_over": [0, 1, 2],
                        },
                    },
                    {
                        "id": "statistics",
                        "type": "feature",
                        "feature": "label-statistics",
                        "inputs": ["tracks"],
                        "tracks": {"step": "tracks"},
                        "params": {"labels": index},
                    },
                ),
            ],
        }
    )


def test_a_run_made_before_the_declaration_keeps_its_id_and_its_cached_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = calms21_dataset(
        tmp_path / "ds",
        {
            "train": {"a": {name: FRAMES for _, name in TRAIN_ENTRIES}},
            "test": {"a": {name: FRAMES for _, name in TEST_ENTRIES}},
        },
        seed=11,
        n_classes=3,
    )
    readers = [cls for cls in FEATURES.values() if cls.name in DECLARING]
    assert len(readers) == len(DECLARING)
    with monkeypatch.context() as undeclared:
        for reader in readers:
            undeclared.setattr(reader, "consumed_roots", ())
        before = run_pipeline(ds, _index_recipe(), step_scopes=INDEX_SCOPES)

    after = run_pipeline(ds, _index_recipe(), step_scopes=INDEX_SCOPES)

    assert {o.state for o in before.outcomes} == {"ran"}
    assert {o.state for o in after.outcomes} == {"cached"}
    assert [o.run_id for o in after.outcomes] == [o.run_id for o in before.outcomes]
