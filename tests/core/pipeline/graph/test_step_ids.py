"""The id of a recipe step that a plan expands per camera: ``<step>@<camera>``."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.entry import Entry
from mosaic.core.pipeline.graph import (
    EXPANSION_SEPARATOR,
    Recipe,
    RecipeInvalid,
    check_recipe,
    declaration_catalog,
    expanded_step_id,
    plan_pipeline,
    split_step_id,
)
from mosaic.core.pipeline.graph.step_ids import (
    id_is_named,
    step_scope_keys,
    step_scope_of,
)
from mosaic.core.pipeline.graph.validate import check_planned_steps
from mosaic.core.scope import Scope
from tests.helpers import make_dataset

A1: Entry = ("a", "s1")
A2: Entry = ("a", "s2")
B1: Entry = ("b", "s1")
ENTRIES = (A1, A2, B1)


def test_an_expanded_id_names_its_step_and_camera() -> None:
    expanded = expanded_step_id("track", "23739656")

    assert expanded == "track@23739656"
    assert EXPANSION_SEPARATOR == "@"
    assert split_step_id(expanded) == ("track", "23739656")


def test_an_id_with_no_separator_has_no_camera() -> None:
    assert split_step_id("track") == ("track", "")


def test_a_camera_name_may_hold_the_separator() -> None:
    assert split_step_id(expanded_step_id("track", "a@b")) == ("track", "a@b")


def _speed_recipe(step_id: str) -> Recipe:
    return Recipe.model_validate(
        {
            "steps": [
                {
                    "id": step_id,
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                }
            ]
        }
    )


def test_a_plan_refuses_a_step_id_holding_the_separator(tmp_path: Path) -> None:
    with pytest.raises(RecipeInvalid, match="a@b"):
        _ = plan_pipeline(make_dataset(tmp_path / "bare"), _speed_recipe("a@b"))


def test_only_the_steps_of_a_plan_are_checked_with_a_camera_in_their_id() -> None:
    recipe = _speed_recipe("speed@a")

    (problem,) = check_recipe(recipe)

    assert (problem.step, problem.where) == ("speed@a", "id")
    assert check_planned_steps(recipe, declaration_catalog(), tracks={}) == ()


def test_a_scope_under_either_key_narrows_an_expanded_id() -> None:
    first, second = Scope(entries=[A1]), Scope(groups=["b"])

    assert step_scope_of({"fit": first}, "fit@a") == first
    assert step_scope_of({"fit@a": second}, "fit@a") == second
    assert step_scope_of({"fit@a": second}, "fit@b") is None
    assert step_scope_of({}, "fit@a") is None


def test_a_recipe_step_reads_no_scope_of_one_camera() -> None:
    assert step_scope_of({"fit@a": Scope(entries=[A1])}, "fit") is None


@pytest.mark.parametrize(
    ("bare", "expanded", "selected"),
    [
        (Scope(entries=[A1, B1]), Scope(groups=["a"]), [A1]),
        (Scope(groups=["a"]), Scope(entries=[A2, B1]), [A2]),
        (Scope(groups=["a", "b"]), Scope(groups=["b"]), [B1]),
        (Scope(groups=["a"]), Scope(sequences=["s1"]), [A1]),
        (Scope(), Scope(sequences=["s2"]), [A2]),
        (Scope(entries=[A1]), Scope(entries=[B1]), []),
        (Scope(entries=[A1]), Scope(groups=["b"]), []),
        (Scope(groups=["a"]), Scope(groups=["b"]), []),
        (Scope(sequences=["s1"]), Scope(sequences=["s2"]), []),
    ],
)
def test_two_scopes_narrow_an_expanded_id_to_what_both_select(
    bare: Scope, expanded: Scope, selected: list[Entry]
) -> None:
    both = step_scope_of({"fit": bare, "fit@a": expanded}, "fit@a")

    assert both is not None and not both.is_unset
    assert [entry for entry in ENTRIES if both.selects(entry)] == selected


def test_the_keys_of_an_expanded_id_name_its_own_first() -> None:
    scope = Scope(entries=[A1])

    assert step_scope_keys({"fit": scope, "fit@a": scope}, "fit@a") == ("fit@a", "fit")
    assert step_scope_keys({"fit": scope}, "fit@a") == ("fit",)
    assert step_scope_keys({"fit@a": scope}, "fit") == ()


def test_an_id_that_a_run_stands_in_for_reads_its_own_scope_alone() -> None:
    scopes = {"fit": Scope(entries=[A1]), "fit@a": Scope(groups=["b"])}

    assert step_scope_of(scopes, "fit@a", held=["fit@a"]) == scopes["fit@a"]
    assert step_scope_of({"fit": Scope(entries=[A1])}, "fit@a", held=["fit@a"]) is None
    assert step_scope_keys(scopes, "fit@b", held=["fit@a"]) == ("fit",)


def test_a_recipe_step_names_each_of_its_ids() -> None:
    assert id_is_named(["fit"], "fit@a")
    assert id_is_named(["fit@a"], "fit@a")
    assert not id_is_named(["fit@a"], "fit@b")
    assert not id_is_named(["fit@a"], "fit")
