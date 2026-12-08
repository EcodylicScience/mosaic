"""``remap``, ``mask`` and ``behavior`` on a ground-truth labels source.

A remap maps a class id of the label file to the id every reader sees, and a
mask makes the frames of the listed ids unlabeled. A behavior picks one
behavior of a ``multi_label_v1`` file to read as a binary label. The source
validates and canonicalizes the controls, relabels an aligned array, and leaves
a run's identity where it was while all are unset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library.classifier_common import probability_classes
from mosaic.cli._features import feature_class_for_slug
from mosaic.core.dataset import Dataset
from mosaic.core.evaluation import EvaluationReport
from mosaic.core.helpers import UNLABELED
from mosaic.core.json_value import JsonValue
from mosaic.core.multi_label import MultiLabelRefused
from mosaic.core.params import Params
from mosaic.core.pipeline.graph import PipelineRun, Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.loading import label_class_names, labels_for_rows
from mosaic.core.pipeline.types import GroundTruthLabelsSource, LabelsSource
from mosaic.core.scope import Scope
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    calms21_dataset,
    write_multi_label_labels,
    write_sparse_labels,
)

# --- relabel ---


def test_a_masked_id_becomes_unlabeled() -> None:
    source = GroundTruthLabelsSource(mask=[2])
    assert source.relabel(np.array([0, 2, 1, 2])).tolist() == [0, -1, 1, -1]


def test_a_masked_id_takes_the_sentinel_given() -> None:
    source = GroundTruthLabelsSource(mask=[2])
    sentinel = np.iinfo(np.int64).min
    relabeled = source.relabel(np.array([0, 2]), unlabeled=sentinel)
    assert relabeled.tolist() == [0, sentinel]


def test_a_remap_applies_every_pair_at_once() -> None:
    source = GroundTruthLabelsSource(remap={1: 2, 2: 1})
    assert source.relabel(np.array([0, 1, 2, 1])).tolist() == [0, 2, 1, 2]


def test_the_unlabeled_value_stays() -> None:
    source = GroundTruthLabelsSource(remap={0: 1}, mask=[2])
    assert source.relabel(np.array([-1, 0, 2])).tolist() == [-1, 1, -1]


def test_relabel_returns_a_new_int64_array() -> None:
    labels = np.array([0, 1, 2], dtype=np.int32)
    relabeled = GroundTruthLabelsSource(remap={1: 0}, mask=[2]).relabel(labels)
    assert labels.tolist() == [0, 1, 2]
    assert relabeled.dtype == np.int64
    assert relabeled.tolist() == [0, 0, -1]


def test_relabel_without_controls_copies() -> None:
    labels = np.array([0, 1], dtype=np.int64)
    relabeled = GroundTruthLabelsSource().relabel(labels)
    assert relabeled.tolist() == [0, 1]
    assert relabeled is not labels


def test_masked_flags_the_masked_ids() -> None:
    source = GroundTruthLabelsSource(mask=[1, 3])
    assert source.masked(np.array([0, 1, 2, 3])).tolist() == [
        False,
        True,
        False,
        True,
    ]
    assert not GroundTruthLabelsSource().masked(np.array([0, 1])).any()


# --- validation ---


@pytest.mark.parametrize(
    "fields",
    [{"remap": {-1: 0}}, {"remap": {0: -2}}, {"mask": [-1]}],
    ids=["remap-key", "remap-target", "mask"],
)
def test_a_negative_id_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _ = GroundTruthLabelsSource.model_validate(fields)


def test_an_id_both_masked_and_remapped_is_refused() -> None:
    with pytest.raises(ValidationError, match="2"):
        _ = GroundTruthLabelsSource(remap={2: 0}, mask=[2])


def test_a_json_key_validates_as_an_id() -> None:
    source = GroundTruthLabelsSource.model_validate({"remap": {"2": 0}})
    assert source.remap == {2: 0}


def test_the_controls_are_canonical() -> None:
    source = GroundTruthLabelsSource(remap={3: 0, 1: 1, 2: 0}, mask=[5, 4, 5])
    assert source.remap is not None
    assert list(source.remap.items()) == [(2, 0), (3, 0)]
    assert source.mask == [4, 5]


@pytest.mark.parametrize(
    "fields",
    [{"remap": {}}, {"remap": {1: 1}}, {"mask": []}],
    ids=["empty-remap", "identity-pairs", "empty-mask"],
)
def test_controls_that_change_nothing_become_none(fields: dict[str, object]) -> None:
    source = GroundTruthLabelsSource.model_validate(fields)
    assert (source.remap, source.mask) == (None, None)


# --- the one aligner ---

_NAMES = ("attack", "investigation", "mount", "other")


def _rows(frames: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame": np.arange(frames),
            "id1": np.zeros(frames, dtype=np.int64),
            "id2": np.ones(frames, dtype=np.int64),
        }
    )


def test_the_aligner_relabels_a_ground_truth_source(tmp_path: Path) -> None:
    path = write_sparse_labels(
        tmp_path / "labels.npz",
        [(0, 0, 1, 1), (1, 0, 1, 2)],
        names=_NAMES,
        background_id=3,
    )
    plain = labels_for_rows(path, _rows(3), GroundTruthLabelsSource())
    assert plain.tolist() == [1, 2, 3]
    controlled = GroundTruthLabelsSource(remap={3: 0}, mask=[2])
    assert labels_for_rows(path, _rows(3), controlled).tolist() == [1, -1, 0]


def test_the_aligner_leaves_another_labels_source_alone(tmp_path: Path) -> None:
    path = write_sparse_labels(
        tmp_path / "labels.npz", [(0, 0, 1, 2)], names=_NAMES, background_id=-1
    )
    rows = _rows(2)
    assert labels_for_rows(path, rows, LabelsSource(kind="behavior")).tolist() == [
        2,
        -1,
    ]


# --- one behavior of a multi_label_v1 file ---

_BEHAVIORS = ("attack", "chase", "mount")

_ATTACK = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
_CHASE = [UNLABELED, UNLABELED, 0, 0, 1, 1, 1, 1, 0, 0]
_MOUNT = [0, 0, 0, 0, 0, 0, UNLABELED, UNLABELED, UNLABELED, UNLABELED]
_ATTACK_OR_CHASE = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
"""What each behavior of :func:`_behavior_file` reads as on frames 0 to 9."""


def _behavior_file(tmp_path: Path) -> Path:
    """Mouse 0 on mouse 1: attack scored on 0 to 9 and held on 2 to 4, chase scored
    on 2 to 9 and held on 4 to 7, mount scored on 0 to 5 and never held."""
    return write_multi_label_labels(
        tmp_path / "behaviors.npz",
        [(0, 1, 0, 2, 5), (0, 1, 1, 4, 8)],
        [(0, 1, 0, 0, 10), (0, 1, 1, 2, 10), (0, 1, 2, 0, 6)],
        names=_BEHAVIORS,
        group="g",
        sequence="s",
    )


def _projected(
    path: Path, source: GroundTruthLabelsSource, rows: pd.DataFrame | None = None
) -> list[int]:
    frame = _rows(10) if rows is None else rows
    return labels_for_rows(path, frame, source).tolist()


def test_a_behavior_reads_as_one_zero_or_unlabeled(tmp_path: Path) -> None:
    path = _behavior_file(tmp_path)

    assert _projected(path, GroundTruthLabelsSource(behavior="attack")) == _ATTACK
    assert _projected(path, GroundTruthLabelsSource(behavior="chase")) == _CHASE
    assert _projected(path, GroundTruthLabelsSource(behavior="mount")) == _MOUNT


def test_a_projected_label_is_one_int64_per_row(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack")

    labels = labels_for_rows(_behavior_file(tmp_path), _rows(10), source)

    assert labels.dtype == np.int64
    assert labels.shape == (10,)


def test_a_row_of_another_pair_is_unlabeled(tmp_path: Path) -> None:
    rows = _rows(3).assign(id1=2, id2=0)
    source = GroundTruthLabelsSource(behavior="attack")

    assert _projected(_behavior_file(tmp_path), source, rows) == [UNLABELED] * 3


def test_a_mask_of_another_behavior_changes_nothing(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack", mask=[2])

    assert _projected(_behavior_file(tmp_path), source) == _ATTACK


def test_a_masked_behavior_is_refused_listing_the_names_left(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="chase", mask=[1])

    with pytest.raises(ValueError, match=r"'chase'.*\['attack', 'mount'\]"):
        _ = _projected(_behavior_file(tmp_path), source)


def test_a_remap_merges_behaviors_positive_and_scored_where_either_is(
    tmp_path: Path,
) -> None:
    path = _behavior_file(tmp_path)

    into_attack = GroundTruthLabelsSource(behavior="attack", remap={1: 0})
    into_chase = GroundTruthLabelsSource(behavior="chase", remap={0: 1})

    assert _projected(path, into_attack) == _ATTACK_OR_CHASE
    assert _projected(path, into_chase) == _ATTACK_OR_CHASE


def test_a_remapped_behavior_keeps_no_column_of_its_own(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="chase", remap={1: 0})

    with pytest.raises(ValueError, match=r"'chase'.*\['attack', 'mount'\]"):
        _ = _projected(_behavior_file(tmp_path), source)


def test_a_swap_gives_each_behavior_the_cells_of_the_other(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack", remap={0: 1, 1: 0})

    assert _projected(_behavior_file(tmp_path), source) == _CHASE


def test_a_masked_target_holds_the_cells_sent_to_it_alone(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack", remap={1: 0}, mask=[0])

    assert _projected(_behavior_file(tmp_path), source) == _CHASE


def test_a_remap_target_outside_the_label_ids_is_refused(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack", remap={0: 7})

    with pytest.raises(
        ValueError,
        match=r"behaviors\.npz: remap target 7.*\[0, 1, 2\].*Remap onto an id the "
        r"file holds, or fix the file",
    ):
        _ = _projected(_behavior_file(tmp_path), source)


def test_a_behavior_the_file_lacks_is_refused_listing_its_names(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="fight")

    with pytest.raises(ValueError, match=r"'fight'.*\['attack', 'chase', 'mount'\]"):
        _ = _projected(_behavior_file(tmp_path), source)


@pytest.mark.parametrize(
    "labels",
    [GroundTruthLabelsSource(), LabelsSource(kind="behavior")],
    ids=["ground-truth", "another-source"],
)
def test_a_projected_read_without_behavior_is_refused_listing_the_behaviors(
    tmp_path: Path, labels: LabelsSource
) -> None:
    with pytest.raises(
        MultiLabelRefused,
        match=r"multi_label_v1.*labels_for_rows.*Set `behavior` on the labels "
        r"source to one of \['attack', 'chase', 'mount'\]\.",
    ):
        _ = labels_for_rows(_behavior_file(tmp_path), _rows(10), labels)


def test_a_default_label_is_refused_for_the_format(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="attack")

    with pytest.raises(ValueError, match=r"default_label is 0.*Leave `default_label`"):
        _ = labels_for_rows(
            _behavior_file(tmp_path), _rows(10), source, default_label=0
        )


def test_a_behavior_is_refused_on_another_format(tmp_path: Path) -> None:
    path = write_sparse_labels(tmp_path / "events.npz", [(0, 0, 1, 1)], names=_NAMES)
    source = GroundTruthLabelsSource(behavior="attack")

    with pytest.raises(
        ValueError,
        match=r"labels\.behavior is 'attack'.*multi_label_v1.*"
        r"individual_pair_v1.*Leave `behavior` unset\.",
    ):
        _ = labels_for_rows(path, _rows(3), source)


def test_an_empty_behavior_is_refused() -> None:
    with pytest.raises(ValidationError, match="behavior"):
        _ = GroundTruthLabelsSource(behavior="")


def test_the_identity_of_a_source_without_a_behavior_is_what_it_was() -> None:
    expected: dict[str, object] = {
        "kind": "behavior",
        "source": "labels",
        "load": {"kind": "npz", "key": "labels", "transpose": False},
        "pattern": None,
    }

    assert GroundTruthLabelsSource().identity_dump() == expected
    assert GroundTruthLabelsSource(behavior=None).identity_dump() == expected


def test_a_behavior_enters_the_identity_by_name() -> None:
    dumped = GroundTruthLabelsSource(behavior="attack").identity_dump()

    assert dumped["behavior"] == "attack"


def test_a_projected_file_has_the_names_none_and_its_behavior(tmp_path: Path) -> None:
    source = GroundTruthLabelsSource(behavior="chase")

    assert label_class_names(_behavior_file(tmp_path), source) == {
        0: "none",
        1: "chase",
    }


def test_another_file_has_its_vocabulary_as_it_records_it(tmp_path: Path) -> None:
    path = write_sparse_labels(tmp_path / "events.npz", [(0, 0, 1, 1)], names=_NAMES)

    names = label_class_names(path, GroundTruthLabelsSource())

    assert names == dict(enumerate(_NAMES))


def test_the_names_of_a_projected_file_need_a_behavior(tmp_path: Path) -> None:
    with pytest.raises(
        MultiLabelRefused,
        match=r"multi_label_v1.*label_class_names.*Set `behavior` on the labels "
        r"source to one of \['attack', 'chase', 'mount'\]\.",
    ):
        _ = label_class_names(_behavior_file(tmp_path), GroundTruthLabelsSource())


# --- identity ---

_TEMPLATES: dict[str, object] = {
    "feature": "extract-templates",
    "pattern": "templates.parquet",
    "load": {"kind": "parquet"},
}

_CONSUMERS: dict[str, dict[str, object]] = {
    "extract-labeled-templates": {"n_total": 10},
    "sequence-classifier": {"templates": _TEMPLATES, "default_class": 0},
    "lightning-action": {"templates": _TEMPLATES, "default_class": 0},
    "evaluate-labels": {},
    "tune-threshold": {"default_class": 0},
    "probability-ensemble": {"default_class": 0, "weights": "fit"},
    "fit-label-map": {},
    "label-statistics": {},
}
"""Every feature that reads ground-truth labels, with the params it needs."""


def _identity(slug: str, labels: dict[str, object]) -> dict[str, object]:
    """The identity of *slug*'s params, built without the feature's optional packages."""
    feature = feature_class_for_slug(slug)
    model: object = getattr(feature, "Params", None)
    assert isinstance(model, type) and issubclass(model, Params)
    given = {**_CONSUMERS[slug], "labels": {"kind": "behavior", **labels}}
    return model.from_overrides(given).identity_dump()


@pytest.mark.parametrize("slug", sorted(_CONSUMERS))
@pytest.mark.parametrize(
    "labels",
    [
        {},
        {"remap": None, "mask": None},
        {"remap": {}, "mask": []},
        {"remap": {1: 1, "2": 2}},
        {"behavior": None},
    ],
    ids=["omitted", "none", "empty", "identity-pairs", "no-behavior"],
)
def test_controls_that_change_nothing_leave_the_identity(
    slug: str, labels: dict[str, object]
) -> None:
    assert _identity(slug, labels) == _identity(slug, {})


@pytest.mark.parametrize("slug", sorted(_CONSUMERS))
@pytest.mark.parametrize(
    "labels", [{"remap": {2: 0}}, {"mask": [3]}], ids=["remap", "mask"]
)
def test_either_control_changes_the_identity(
    slug: str, labels: dict[str, object]
) -> None:
    assert _identity(slug, labels) != _identity(slug, {})


@pytest.mark.parametrize("slug", sorted(set(_CONSUMERS) - {"label-statistics"}))
def test_a_behavior_changes_the_identity_of_a_feature_that_reads_it(slug: str) -> None:
    assert _identity(slug, {"behavior": "attack"}) != _identity(slug, {})


@pytest.mark.parametrize("slug", sorted(_CONSUMERS))
def test_spellings_of_one_control_give_one_identity(slug: str) -> None:
    assert _identity(slug, {"remap": {"2": 0}}) == _identity(slug, {"remap": {2: 0}})
    assert _identity(slug, {"mask": [3, 1, 3]}) == _identity(slug, {"mask": [1, 3]})


def test_params_json_keeps_every_control_field() -> None:
    source = GroundTruthLabelsSource()
    assert {"remap", "mask", "behavior"} <= set(source.model_dump())


# --- a chain whose steps control the labels ---

_TRAIN_ENTRIES = [("train", f"s{i}") for i in range(1, 5)]
_TRAIN = Scope(groups=["train"])
_SHARED_STEPS: list[dict[str, JsonValue]] = [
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
]


def _chain_dataset(base: Path) -> Dataset:
    """Three classes, with the labels converted before any step reads them."""
    ds = calms21_dataset(
        base,
        {"train": {"a": {name: 240 for _, name in _TRAIN_ENTRIES}}},
        seed=11,
        n_classes=3,
    )
    prepared = Recipe.model_validate(
        {"schema_version": 1, "name": "prepared", "steps": _SHARED_STEPS}
    )
    _ = run_pipeline(ds, prepared)
    return ds


def _chain(
    templates: dict[str, JsonValue],
    evaluate: dict[str, JsonValue],
    **template_params: JsonValue,
) -> Recipe:
    """Templates, ``xgboost`` and ``evaluate-labels``, each labels source given whole.

    The sources are literal rather than step references, so that each carries
    its own controls.
    """
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "controlled",
            "steps": [
                *_SHARED_STEPS,
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "pairs"}],
                    "params": {
                        "labels": {"kind": "behavior", **templates},
                        "test_fraction": 0.0,
                        **(template_params or {"n_total": 300}),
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
                    },
                },
                {
                    "id": "evaluate",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "classifier"}],
                    "params": {
                        "labels": {"kind": "behavior", **evaluate},
                        "perspective": 0,
                    },
                },
            ],
        }
    )


def _steps_scoped() -> dict[str, Scope]:
    return {"labeled": _TRAIN, "classifier": _TRAIN, "evaluate": _TRAIN}


def _report(ds: Dataset, recipe: Recipe) -> EvaluationReport:
    run = run_pipeline(ds, recipe, step_scopes=_steps_scoped())
    root = _step_root(ds, recipe, run, "evaluate")
    return EvaluationReport.model_validate_json((root / "metrics.json").read_text())


def _step_root(ds: Dataset, recipe: Recipe, run: PipelineRun, step: str) -> Path:
    outcome = next(o for o in run.outcomes if o.step_id == step)
    planned = plan_pipeline(ds, recipe, step_scopes=_steps_scoped()).step(step)
    return ds.get_root("features") / planned.storage_name / str(outcome.run_id)


def test_a_mask_on_the_templates_alone_is_refused_two_steps_down(
    tmp_path: Path,
) -> None:
    ds = _chain_dataset(tmp_path / "ds")

    with pytest.raises(Exception, match=r"classes \[2\]"):
        _ = run_pipeline(ds, _chain({"mask": [2]}, {}), step_scopes=_steps_scoped())


def test_the_same_mask_on_every_labels_source_scores(tmp_path: Path) -> None:
    ds = _chain_dataset(tmp_path / "ds")

    report = _report(ds, _chain({"mask": [2]}, {"mask": [2]}))

    assert 2 not in report.classes
    assert report.n_scored > 0


def test_a_remap_on_the_templates_leaves_the_classifier_without_its_source_class(
    tmp_path: Path,
) -> None:
    ds = _chain_dataset(tmp_path / "ds")
    recipe = _chain({"remap": {"2": 0}}, {"remap": {"2": 0}})

    run = run_pipeline(ds, recipe, step_scopes=_steps_scoped())

    root = _step_root(ds, recipe, run, "classifier")
    columns = pd.read_parquet(next(root.glob("*.parquet"))).columns
    assert probability_classes(columns) == [0, 1]
    report = EvaluationReport.model_validate_json(
        (_step_root(ds, recipe, run, "evaluate") / "metrics.json").read_text()
    )
    assert 2 not in report.classes


def test_a_class_the_templates_leave_out_without_controls_scores_as_misses(
    tmp_path: Path,
) -> None:
    ds = _chain_dataset(tmp_path / "ds")

    report = _report(ds, _chain({}, {}, n_per_class={"0": 50, "2": 50}))

    assert 1 in report.classes
    one = next(score for score in report.per_class if score.label == 1)
    assert one.support > 0
    assert one.predicted == 0
