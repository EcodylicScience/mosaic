"""Sizing a step of a request that names a feature definition."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import current_scope, definition_scope
from mosaic.core.pipeline.definitions.store import (
    DefinitionReferenceMissing,
    FeatureDefinitionsNotAllowed,
)
from mosaic.core.pipeline.graph import (
    Recipe,
    RecipeInvalid,
    plan_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.digest import recipe_digest
from mosaic.core.pipeline.graph.input_size import step_entry_sizes, step_input_size
from mosaic.core.pipeline.graph.store import save_recipe
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.input_size import manifest_input_sizes
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.types import Inputs
from mosaic.core.scope import Scope
from tests.helpers import (
    MINIMAL_NAME,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    MINIMAL_SOURCE,
    Bout,
    add_track_sequences,
    defined_dataset,
    make_dataset,
    tree_snapshot,
    write_events,
)

SLUG: Final = f"def:{MINIMAL_NAME}"
SECOND_SOURCE: Final = MINIMAL_SOURCE.replace(
    "scale: float = 1.0", "scale: float = 2.0"
).replace('version = "1"', 'version = "2"')
"""A second version of ``MINIMAL_SOURCE``, of another default and version."""
ENTRIES: Final = [("g", "s1"), ("g", "s2")]


def _recipe() -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": SLUG,
                    "inputs": ["tracks"],
                }
            ],
        }
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})


def _rows(dataset: Dataset) -> int:
    """The footer rows of the tracks of both entries."""
    manifest, _ = build_manifest(dataset, Inputs(("tracks",)), Scope(entries=ENTRIES))
    return sum(size.rows for size in manifest_input_sizes(manifest).values())


def test_a_step_is_sized_against_the_version_its_request_pinned(
    dataset: Dataset,
) -> None:
    submitted = submit_request(dataset, _recipe())
    _ = define_feature(dataset, MINIMAL_NAME, SECOND_SOURCE)
    assert current_scope() is None
    moved = plan_pipeline(dataset, _recipe()).step("d").run_id
    assert moved != submitted.plan.step("d").run_id

    report = step_input_size(dataset, submitted.request, "d")

    assert report.inputs_ready, report.reason
    assert report.run_id == submitted.plan.step("d").run_id
    assert report.entries == 2
    assert [row.token for row in report.entries_to_compute_by_rows] == [
        "g:s1",
        "g:s2",
    ]
    assert report.rows == report.rows_to_compute == _rows(dataset)
    assert current_scope() is None


@pytest.fixture(params=["no-dataset", "same-dataset", "another-dataset"])
def disabled(
    request: pytest.FixtureRequest, dataset: Dataset, tmp_path: Path
) -> Dataset | None:
    """The dataset a disabled scope is entered for."""
    other = make_dataset(tmp_path / "other")
    add_track_sequences(other, ("g", "s1"))
    return {"no-dataset": None, "same-dataset": dataset, "another-dataset": other}[
        request.param
    ]


def test_sizing_inside_a_disabled_scope_keeps_it_disabled(
    dataset: Dataset, disabled: Dataset | None
) -> None:
    submitted = submit_request(dataset, _recipe())

    with definition_scope(disabled, load=False, allowed=False) as outer:
        with pytest.raises(FeatureDefinitionsNotAllowed) as sized:
            _ = step_input_size(dataset, submitted.request, "d")
        assert current_scope() is outer

    assert sized.value.error_reason() == "feature_definitions_not_allowed"
    assert sized.value.slug == SLUG


def _in_bout_recipe(bouts: dict[str, object]) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{IN_BOUT_NAME}",
                    "inputs": ["tracks"],
                    "params": {"bouts": bouts},
                }
            ],
        }
    )


def test_sizing_a_saved_recipe_with_an_unpinned_reference_refuses_the_recipe(
    tmp_path: Path,
) -> None:
    ds = defined_dataset(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    events = write_events(ds, {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]})
    pinned = _in_bout_recipe({"feature": events.feature, "run_id": events.run_id})
    unpinned = _in_bout_recipe({"feature": events.feature})
    _ = save_recipe(ds.base_dir, unpinned)
    request = submit_request(ds, pinned).request.model_copy(
        update={"recipe_digest": recipe_digest(unpinned)}
    )

    with pytest.raises(RecipeInvalid) as caught:
        _ = step_input_size(ds, request, "d")

    assert [(found.step, found.where) for found in caught.value.problems] == [
        ("d", "params.bouts")
    ]


def test_sizing_refuses_an_unpinned_reference_with_the_runs_it_could_name(
    tmp_path: Path,
) -> None:
    ds = defined_dataset(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    events = write_events(ds, {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]})
    recipe = _in_bout_recipe({"feature": events.feature, "run_id": events.run_id})
    planned = plan_pipeline(ds, recipe).step("d")
    with definition_scope(ds, load=True):
        unpinned = build_feature(
            f"def:{IN_BOUT_NAME}", None, {"bouts": {"feature": events.feature}}
        )
    before = tree_snapshot(ds.get_root("features"))

    with pytest.raises(DefinitionReferenceMissing) as caught:
        _ = step_entry_sizes(ds, planned, ENTRIES, feature=unpinned)

    assert caught.value.reason == "unpinned"
    assert caught.value.candidates == (events.run_id,)
    assert tree_snapshot(ds.get_root("features")) == before
