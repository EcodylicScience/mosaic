"""The worked recipe and its plan, pinned so a rename is a visible diff.

The identity tests beside this one assert that a plan agrees with execution,
which is the property that matters and says nothing about the *shape* of the
answer. This corpus is the other half: every field a plan hands to whatever runs
it, written down, so a renamed field or a re-derived identifier shows up as a
line in a review rather than as a downstream surprise.

Same conventions as ``op_identity_golden.json`` -- one flat map of case id to
value, regenerated under ``MOSAIC_UPDATE_GOLDEN=1``, with a test that refuses a
stale entry. A moved digest during a refactor should always mean a mistake.

The dataset underneath is fixed on purpose: the tracks variant is a constant, the
entries are two named sequences, and the media rows carry pinned ``video_uuid``
cells -- so the only thing that can move a value here is a change to how mosaic
names things.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import Plan, Recipe, plan_pipeline, recipe_digest
from mosaic.core.scope import Scope
from tests.helpers import (
    UPDATE_GOLDEN_ENV,
    WORKED_RECIPE,
    add_tracks_table,
    add_tracks_variant,
    golden_path,
    make_dataset,
    read_string_golden,
    regenerate_command,
    track_table,
    updating_golden,
    write_cameras,
    write_golden,
    write_media_index,
)

GOLDEN = "pipeline_plan_golden.json"

VARIANT = "convert-trex.0.2-1111111111"
"""The tracks recipe the fixture's tables answer to."""

TRAINING_DATA_YAML = """\
train: images/train
val: images/val
names:
  0: bee
kpt_shape: [4, 3]
"""
"""What the ``train`` step fingerprints.

Written into the fixture so the step resolves an identity rather than deferring
one. The split roots need not exist -- the fingerprint lists whatever is under
them -- and the absolute ``path`` key is left out because a location is not
part of what a model was trained on.
"""


@pytest.fixture
def worked_dataset(tmp_path: Path) -> Dataset:
    """Two tracked sequences and the media they came from, all pinned."""
    return _worked(tmp_path / "worked")


def _worked(base: Path) -> Dataset:
    dataset = make_dataset(base)
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    write_media_index(
        dataset, ["seq_a", "seq_b"], uids={"seq_a": "uuid-a", "seq_b": "uuid-b"}
    )
    training = dataset.base_dir / "training"
    training.mkdir(parents=True, exist_ok=True)
    _ = (training / "data.yaml").write_text(TRAINING_DATA_YAML)
    return dataset


SCOPED_RECIPE: Final[dict[str, object]] = {
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
            "scope": {"roles": ["train"]},
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "speed"}],
            "params": {"templates": {"step": "templates"}, "k": 2},
        },
    ],
}
"""A recipe whose fit is scoped to the groups of the role ``train``."""


@pytest.fixture
def roled_dataset(tmp_path: Path) -> Dataset:
    """The worked sequences in two groups with a role, which the empty group of
    the worked dataset cannot hold."""
    dataset = make_dataset(tmp_path / "roled")
    for group, sequence in (("day1", "seq_a"), ("day2", "seq_b")):
        add_tracks_table(
            dataset,
            VARIANT,
            track_table(group, sequence, n_rows=40, n_ids=2),
            std_format="mosaic_v1",
        )
    dataset.set_splits("train", ["day1"])
    dataset.set_splits("test", ["day2"])
    return dataset


CAMERA_RECIPE: Final[dict[str, object]] = {
    "steps": [
        {
            "id": "trex",
            "type": "op",
            "kind": "trex",
            "params": {"detect_type": "background_subtraction"},
        },
        {
            "id": "speed-angvel",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "trex"},
        },
    ],
}
"""A tracker and a feature over its tracks, planned once per camera."""

CAMERA_STEPS: Final = ("trex@a", "trex@b", "speed-angvel@a", "speed-angvel@b")


@pytest.fixture
def two_camera_dataset(tmp_path: Path) -> Dataset:
    """The worked dataset, with the media of ``seq_a`` from two cameras."""
    dataset = _worked(tmp_path / "two-cameras")
    write_cameras(dataset, {("", "seq_a"): ["a", "b"]})
    return dataset


def _case_values(plan: Plan, recipe: Recipe) -> dict[str, str]:
    """Every pinned value, keyed by what it describes."""
    values: dict[str, str] = {"recipe/digest": recipe_digest(recipe)}
    for planned in plan.steps:
        values[f"{planned.step_id}/run_id"] = planned.run_id or ""
        values[f"{planned.step_id}/storage_name"] = planned.storage_name
        values[f"{planned.step_id}/tracks_variant"] = planned.tracks_variant
        values[f"{planned.step_id}/lane"] = planned.lane
        values[f"{planned.step_id}/entries"] = ";".join(
            f"{group}:{sequence}"
            for group, sequence in sorted(planned.spec.entries.entry_pairs or ())
        )
    return values


def _resolved(dataset: Dataset) -> dict[str, str]:
    recipe = Recipe.model_validate(WORKED_RECIPE)
    return _case_values(plan_pipeline(dataset, recipe), recipe)


def _scoped_values(dataset: Dataset) -> dict[str, str]:
    """The digest of :data:`SCOPED_RECIPE` and the run of each of its steps."""
    recipe = Recipe.model_validate(SCOPED_RECIPE)
    plan = plan_pipeline(dataset, recipe)
    return {
        "scoped/recipe/digest": recipe_digest(recipe),
        **{
            f"scoped/{planned.step_id}/run_id": planned.run_id or ""
            for planned in plan.steps
        },
    }


def _camera_run_ids(dataset: Dataset) -> dict[str, str]:
    """The run of each planned step of :data:`CAMERA_RECIPE`, over ``seq_a``."""
    plan = plan_pipeline(
        dataset,
        Recipe.model_validate(CAMERA_RECIPE),
        scope=Scope(entries=[("", "seq_a")]),
    )
    return {planned.step_id: planned.run_id or "" for planned in plan.steps}


def _load_golden() -> dict[str, str]:
    if not golden_path(GOLDEN).exists():
        pytest.fail(
            f"No golden corpus at {golden_path(GOLDEN)}. Run "
            f"`{regenerate_command(__name__)}`."
        )
    return read_string_golden(GOLDEN)


def test_the_worked_plan_matches_golden(
    worked_dataset: Dataset, two_camera_dataset: Dataset, roled_dataset: Dataset
) -> None:
    """Every field of every step, byte for byte."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating, see test_regenerate_golden")

    golden = _load_golden()
    cameras = _camera_run_ids(two_camera_dataset)
    assert cameras == {step_id: golden[step_id] for step_id in CAMERA_STEPS}
    scoped = _scoped_values(roled_dataset)
    assert {**_resolved(worked_dataset), **cameras, **scoped} == golden


def test_regenerate_golden(
    worked_dataset: Dataset, two_camera_dataset: Dataset, roled_dataset: Dataset
) -> None:
    """Rewrite the golden file. Runs only under the update environment variable."""
    if not updating_golden():
        pytest.skip(f"set {UPDATE_GOLDEN_ENV}=1 to regenerate")
    fresh = {
        **_resolved(worked_dataset),
        **_camera_run_ids(two_camera_dataset),
        **_scoped_values(roled_dataset),
    }
    write_golden(GOLDEN, fresh)
    assert fresh


def test_the_plan_is_the_same_on_a_second_call(worked_dataset: Dataset) -> None:
    """Planning is pure, so two calls over one dataset cannot disagree.

    Cheap, and it is what would notice an identity term picking up wall clock or
    iteration order -- the suite runs under a randomized hash seed, so an
    unordered term yields a different name per process rather than per call.
    """
    assert _resolved(worked_dataset) == _resolved(worked_dataset)


def test_a_tracker_setting_written_as_an_integral_float_names_the_run_of_its_integer(
    worked_dataset: Dataset,
) -> None:
    """A passthrough setting is free JSON, so only the recipe can make 15.0 be 15."""

    def trex_of(threshold: float) -> tuple[str, str]:
        document = json.loads(json.dumps(WORKED_RECIPE))
        document["steps"][1]["params"]["track_extra_settings"] = {
            "track_threshold": threshold
        }
        plan = plan_pipeline(worked_dataset, Recipe.model_validate(document))
        trex = next(step for step in plan.steps if step.step_id == "trex")
        return trex.run_id or "", trex.tracks_variant

    assert trex_of(15.0) == trex_of(15)
