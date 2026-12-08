"""``multi-head-classifier`` and the head selectors as recipe steps, on the CalMS21 shape.

One classifier is fitted over four training entries of two categories, ``alpha`` and
``beta``, and the two test entries are ``alpha``'s. A head is then read in four steps:
``tune-threshold`` tunes it on the entries of its category, a one-member
``probability-ensemble`` applies the thresholds, and ``evaluate-labels`` scores the
test entries. A pair behavior is scored in both directions, and a self behavior once
per mouse. The labels are ``multi_label_v1`` files, which score each behavior only
for the animals and frames a person looked at.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.classifier_common import read_thresholds
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import PipelineRun, Recipe, plan_pipeline, run_pipeline
from mosaic.core.scope import Scope
from tests.helpers import (
    CONVERT_TRACKS_STEP,
    MULTI_HEAD_NAMES,
    Interval,
    add_multi_label_labels,
    calms21_dataset,
)

pytestmark = pytest.mark.identity

FRAMES = 80
TRAIN = Scope(groups=["alpha-train", "beta-train"])
TEST = Scope(groups=["alpha-test"])
BOTH = Scope(groups=["alpha-train", "beta-train", "alpha-test"])
TRAIN_ENTRIES = [
    ("alpha-train", "a1"),
    ("alpha-train", "a2"),
    ("beta-train", "b1"),
    ("beta-train", "b2"),
]
TEST_ENTRIES = [("alpha-test", "t1"), ("alpha-test", "t2")]
HEADS = ("attack", "groom")
STEP_SCOPES = {
    "labeled": TRAIN,
    "classifier": BOTH,
    **{f"tune_{head}": TRAIN for head in HEADS},
    **{f"apply_{head}": TEST for head in HEADS},
    **{f"evaluate_{head}": TEST for head in HEADS},
    "classifier_other_seed": BOTH,
    "seeds": BOTH,
    "tune_seeds": TRAIN,
    "apply_seeds": TEST,
}


def _intervals(shift: int) -> tuple[list[Interval], list[Interval]]:
    """The bouts and scored ranges of an entry: ``attack`` between the mice, ``groom`` of one."""
    bouts: list[Interval] = [
        (0, 1, 1, 10 + shift, 30 + shift),
        (1, 0, 1, 40, 55 + shift),
        (0, -1, 2, 20, 45 + shift),
        (1, -1, 2, 5, 25),
    ]
    scored: list[Interval] = [
        (0, 1, 1, 0, FRAMES),
        (1, 0, 1, 0, FRAMES),
        (0, -1, 2, 0, FRAMES),
        (1, -1, 2, 0, FRAMES),
    ]
    return bouts, scored


def _dataset(base: Path) -> Dataset:
    ds = calms21_dataset(
        base,
        {
            "alpha-train": {"a": {name: FRAMES for _, name in TRAIN_ENTRIES[:2]}},
            "beta-train": {"a": {name: FRAMES for _, name in TRAIN_ENTRIES[2:]}},
            "alpha-test": {"a": {name: FRAMES for _, name in TEST_ENTRIES}},
        },
        seed=11,
    )
    for shift, (group, sequence) in enumerate([*TRAIN_ENTRIES, *TEST_ENTRIES]):
        bouts, scored = _intervals(shift)
        _ = add_multi_label_labels(
            ds, group, sequence, bouts, scored, names=MULTI_HEAD_NAMES
        )
    return ds


def _labels(behavior: str) -> dict[str, JsonValue]:
    return {"kind": "behavior", "behavior": behavior}


def _head_steps(head: str, **evaluate: JsonValue) -> list[dict[str, JsonValue]]:
    """The tune, apply and evaluate steps of *head* of the category ``alpha``."""
    selector: dict[str, JsonValue] = {
        "head": head,
        "head_category": "alpha",
        "default_class": 0,
    }
    return [
        {
            "id": f"tune_{head}",
            "type": "feature",
            "feature": "tune-threshold",
            "inputs": [{"step": "classifier"}],
            "params": {
                **selector,
                "labels": _labels(head),
                "metric": "pooled_f1",
                "classes": [1],
                "nested": False,
                "unpredicted": "miss",
            },
        },
        {
            "id": f"apply_{head}",
            "type": "feature",
            "feature": "probability-ensemble",
            "inputs": [{"step": "classifier"}],
            "params": {**selector, "decision_threshold": {"step": f"tune_{head}"}},
        },
        {
            "id": f"evaluate_{head}",
            "type": "feature",
            "feature": "evaluate-labels",
            "inputs": [{"step": f"apply_{head}"}],
            "params": {
                "labels": _labels(head),
                "classes": [1],
                "unpredicted": "miss",
                **evaluate,
            },
        },
    ]


_CLASSIFIER_PARAMS: dict[str, JsonValue] = {
    "templates": {"step": "labeled"},
    "labels": {"kind": "behavior"},
    "device": "cpu",
    "head": "tcn",
    "head_config": {"hidden": 8, "blocks": 2},
    "batch_size": 4,
    "crop_length": 40,
    "min_run": 8,
    "learning_rate": 0.02,
    "steps": 30,
    "cv_folds": 2,
}


def _seed_average_steps() -> list[dict[str, JsonValue]]:
    """A second classifier seed, the blend of the two by behavior, and the head ``attack``."""
    selector: dict[str, JsonValue] = {
        "head": "attack",
        "head_category": "alpha",
        "default_class": 0,
    }
    return [
        {
            "id": "classifier_other_seed",
            "type": "feature",
            "feature": "multi-head-classifier",
            "inputs": [{"step": "pairs"}],
            "params": {**_CLASSIFIER_PARAMS, "random_state": 7},
        },
        {
            "id": "seeds",
            "type": "feature",
            "feature": "probability-ensemble",
            "inputs": [{"step": "classifier"}, {"step": "classifier_other_seed"}],
            "params": {"blend": "behaviors"},
        },
        {
            "id": "tune_seeds",
            "type": "feature",
            "feature": "tune-threshold",
            "inputs": [{"step": "seeds"}],
            "params": {
                **selector,
                "labels": _labels("attack"),
                "metric": "pooled_f1",
                "classes": [1],
                "nested": False,
                "unpredicted": "miss",
            },
        },
        {
            "id": "apply_seeds",
            "type": "feature",
            "feature": "probability-ensemble",
            "inputs": [{"step": "seeds"}],
            "params": {**selector, "decision_threshold": {"step": "tune_seeds"}},
        },
    ]


def _recipe() -> Recipe:
    steps: list[dict[str, JsonValue]] = [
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
        {
            "id": "labeled",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": "pairs"}],
            "params": {
                "labels": _labels("attack"),
                "n_total": 300,
                "test_fraction": 0.0,
            },
        },
        {
            "id": "classifier",
            "type": "feature",
            "feature": "multi-head-classifier",
            "inputs": [{"step": "pairs"}],
            "params": _CLASSIFIER_PARAMS,
        },
        *_head_steps("attack", perspective="pooled"),
        *_head_steps("groom"),
        *_seed_average_steps(),
    ]
    return Recipe.model_validate({"schema_version": 1, "name": "heads", "steps": steps})


def _root(
    ds: Dataset, run: PipelineRun, step: str, scopes: Mapping[str, Scope]
) -> Path:
    outcome = next(o for o in run.outcomes if o.step_id == step)
    planned = plan_pipeline(ds, _recipe(), step_scopes=scopes).step(step)
    return ds.get_root("features") / planned.storage_name / str(outcome.run_id)


@pytest.fixture(scope="module")
def heads(tmp_path_factory: pytest.TempPathFactory) -> tuple[Dataset, PipelineRun]:
    _ = pytest.importorskip("torch")
    ds = _dataset(tmp_path_factory.mktemp("heads") / "ds")
    return ds, run_pipeline(ds, _recipe(), step_scopes=STEP_SCOPES)


def test_every_step_of_the_four_steps_of_two_heads_runs(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    _, run = heads

    assert {o.state for o in run.outcomes} == {"ran"}


def test_a_head_is_tuned_on_the_entries_of_its_category_alone(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads

    for head in HEADS:
        tune = _root(ds, run, f"tune_{head}", STEP_SCOPES)
        report = json.loads((tune / "tune_report.json").read_text())
        assert report["head"] == head
        assert report["head_category"] == "alpha"
        assert report["n_entries"] == 2
        thresholds = read_thresholds(tune / "thresholds.parquet")
        assert sorted(thresholds) == [0, 1]
        assert thresholds[0] == 1.0


def test_the_classifier_writes_each_entrys_category_and_fold_table_category(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads
    root = _root(ds, run, "classifier", STEP_SCOPES)

    folds = pd.read_parquet(root / "cv_folds.parquet")
    categories = dict(zip(zip(folds["group"], folds["sequence"]), folds["category"]))
    assert categories == {
        ("alpha-train", "a1"): "alpha",
        ("alpha-train", "a2"): "alpha",
        ("beta-train", "b1"): "beta",
        ("beta-train", "b2"): "beta",
    }
    scored = pd.read_parquet(root / "alpha-test__t1.parquet")
    assert set(scored["category"]) == {"alpha"}


def test_the_pair_head_is_scored_in_both_directions_and_the_self_head_once_per_mouse(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads

    pair = pd.read_parquet(
        _root(ds, run, "apply_attack", STEP_SCOPES) / "alpha-test__t1.parquet"
    )
    own = pd.read_parquet(
        _root(ds, run, "apply_groom", STEP_SCOPES) / "alpha-test__t1.parquet"
    )

    assert sorted(pair["perspective"].unique().tolist()) == [0, 1]
    assert len(pair) == 2 * FRAMES
    assert set(own["perspective"]) == {-1}
    assert own["id1"].value_counts().to_dict() == {0: FRAMES, 1: FRAMES}
    for table in (pair, own):
        assert {"prob_0", "prob_1", "predicted_label", "category"} <= set(table.columns)


def test_the_scores_count_every_labeled_row_of_the_head_of_the_test_entries(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads

    for head, rows in (("attack", 2 * FRAMES), ("groom", 2 * FRAMES)):
        root = _root(ds, run, f"evaluate_{head}", STEP_SCOPES)
        metrics = json.loads((root / "metrics.json").read_text())
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert metrics["n_scored"] == rows * len(TEST_ENTRIES)


def _keyed(table: pd.DataFrame) -> pd.DataFrame:
    return table.set_index(["frame", "id1", "id2", "perspective"]).sort_index()


def test_a_seed_average_is_blended_behavior_by_behavior_and_keeps_the_category(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads
    file = "alpha-test__t1.parquet"

    def read(step: str) -> pd.DataFrame:
        return _keyed(pd.read_parquet(_root(ds, run, step, STEP_SCOPES) / file))

    first, second, seeds = (
        read("classifier"),
        read("classifier_other_seed"),
        read("seeds"),
    )

    assert "predicted_label" not in seeds.columns
    assert set(seeds["category"]) == {"alpha"}
    assert not first["prob_attack"].equals(second["prob_attack"])
    for behavior in MULTI_HEAD_NAMES:
        column = f"prob_{behavior}"
        np.testing.assert_allclose(
            seeds[column].to_numpy(),
            (first[column].to_numpy() + second[column].to_numpy()) / 2,
        )
    folds = pd.read_parquet(_root(ds, run, "seeds", STEP_SCOPES) / "cv_folds.parquet")
    assert set(folds["category"]) == {"alpha", "beta"}


def test_a_head_of_the_seed_average_is_tuned_and_its_threshold_applied(
    heads: tuple[Dataset, PipelineRun],
) -> None:
    ds, run = heads

    tune = _root(ds, run, "tune_seeds", STEP_SCOPES)
    report = json.loads((tune / "tune_report.json").read_text())
    thresholds = read_thresholds(tune / "thresholds.parquet")
    applied = pd.read_parquet(
        _root(ds, run, "apply_seeds", STEP_SCOPES) / "alpha-test__t1.parquet"
    )

    assert (report["head"], report["head_category"]) == ("attack", "alpha")
    assert report["n_entries"] == 2
    assert sorted(thresholds) == [0, 1]
    assert set(applied["category"]) == {"alpha"}
    assert len(applied) == 2 * FRAMES
    expected = (applied["prob_1"] >= thresholds[1]).astype(int)
    assert applied["predicted_label"].tolist() == expected.tolist()
