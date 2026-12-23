"""``plan_recipe`` and ``submit_pipeline`` refuse a name the dataset lacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.outputs import PlanPage
from mosaic.agent.mcp.spec import call_tool
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from tests.helpers import (
    SPEED_RECIPE,
    RecordingStarter,
    add_track_sequences,
    add_tracks_variant,
    make_dataset,
    tree_snapshot,
)


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "tracked", name="tracked")
    add_tracks_variant(
        ds, "convert-trex.0.2-1111111111", "seq_a", std_format="mosaic_v1"
    )
    return ds


@pytest.mark.parametrize("tool", ["plan_recipe", "submit_pipeline"])
@pytest.mark.parametrize(
    "arguments",
    [
        {"entries": [["", "seq_a"], ["", "typo"]]},
        {"entries": {"groups": ["typo"]}},
        {"step_entries": {"speed": [["", "typo"]]}},
    ],
)
def test_a_name_the_dataset_lacks_is_refused(
    dataset: Dataset, tool: str, arguments: dict[str, object]
) -> None:
    starter = RecordingStarter()
    backend = LocalBackend([dataset.manifest_path], warm=False, start_driver=starter)
    before = tree_snapshot(dataset.base_dir)

    answered = call_tool(
        backend,
        tool,
        {"dataset": dataset.manifest.uuid, "recipe": SPEED_RECIPE, **arguments},
    )

    assert isinstance(answered, ErrorEnvelope), answered
    assert answered.kind == "not_found"
    assert "typo" in answered.message
    assert tree_snapshot(dataset.base_dir) == before


def test_a_plan_takes_an_assumed_group_as_held(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "grouped", name="grouped")
    add_track_sequences(dataset, ("held", "seq_a"))
    backend = LocalBackend([dataset.manifest_path], warm=False)

    answered = call_tool(
        backend,
        "plan_recipe",
        {
            "dataset": dataset.manifest.uuid,
            "recipe": SPEED_RECIPE,
            "entries": {"groups": ["held", "later"]},
            "assume_added": ["later"],
        },
    )

    assert isinstance(answered, PlanPage), answered
