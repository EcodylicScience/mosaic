"""The id of a recipe step that a plan expands per camera: ``<step>@<camera>``."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline.graph import (
    EXPANSION_SEPARATOR,
    Recipe,
    RecipeInvalid,
    expanded_step_id,
    plan_pipeline,
    split_step_id,
)
from tests.helpers import make_dataset


def test_an_expanded_id_names_its_step_and_camera() -> None:
    expanded = expanded_step_id("track", "23739656")

    assert expanded == "track@23739656"
    assert EXPANSION_SEPARATOR == "@"
    assert split_step_id(expanded) == ("track", "23739656")


def test_an_id_with_no_separator_has_no_camera() -> None:
    assert split_step_id("track") == ("track", "")


def test_a_camera_name_may_hold_the_separator() -> None:
    assert split_step_id(expanded_step_id("track", "a@b")) == ("track", "a@b")


def test_a_plan_refuses_a_step_id_holding_the_separator(tmp_path: Path) -> None:
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "a@b",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                }
            ]
        }
    )

    with pytest.raises(RecipeInvalid, match="a@b"):
        _ = plan_pipeline(make_dataset(tmp_path / "bare"), recipe)
