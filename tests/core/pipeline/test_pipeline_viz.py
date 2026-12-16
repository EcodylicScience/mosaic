"""A step named like the tree's root label is drawn below it, not as its own parent."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.figure
import matplotlib.pyplot as plt
import pytest

from mosaic.core.pipeline.graph import Recipe
from mosaic.core.pipeline.pipeline import CallbackStep, FeatureStep, Pipeline
from mosaic.core.pipeline.viz import (
    show_pipeline_diagram,
    show_pipeline_tree,
    show_recipe_diagram,
)

matplotlib.use("Agg")


class _Smooth:
    category = "per-frame"


class _Speed:
    category = "per-frame"


def _convert(_dataset: object, _results: object) -> None:
    return None


def _pipeline_with_a_step_named_tracks() -> Pipeline:
    """The recipe shape every CalMS21 analysis has: a convert step with the id ``tracks``."""
    pipe = Pipeline()
    pipe.add(CallbackStep(name="tracks", fn=_convert))
    pipe.add(FeatureStep(name="smooth", feature_cls=_Smooth, input_names=["tracks"]))
    pipe.add(FeatureStep(name="speed", feature_cls=_Speed, input_names=["smooth"]))
    pipe.add(FeatureStep(name="free", feature_cls=_Speed))
    return pipe


def test_the_tree_of_a_step_named_tracks_is_finite() -> None:
    text = show_pipeline_tree(_pipeline_with_a_step_named_tracks(), return_string=True)

    assert text == "\n".join(
        ["tracks", "├─ [tracks]", "│  └─ smooth", "│     └─ speed", "└─ free"]
    )


def test_the_tree_labels_its_root_as_asked() -> None:
    text = show_pipeline_tree(
        _pipeline_with_a_step_named_tracks(), root_label="root", return_string=True
    )

    assert text is not None
    assert text.splitlines()[0] == "root"


def test_the_diagram_of_a_step_named_tracks_draws_every_step() -> None:
    drawn = show_pipeline_diagram(_pipeline_with_a_step_named_tracks(), return_fig=True)

    assert drawn is not None
    fig, ax = drawn
    texts = {text.get_text() for text in ax.texts}
    assert {"[tracks]", "smooth", "speed", "free"} <= texts
    plt.close(fig)


@pytest.mark.parametrize(
    ("stop_at", "last_line"), [("tracks", "└─ [tracks]"), ("speed", "      └─ speed")]
)
def test_a_focal_step_keeps_its_ancestors(stop_at: str, last_line: str) -> None:
    text = show_pipeline_tree(
        _pipeline_with_a_step_named_tracks(), stop_at=stop_at, return_string=True
    )

    assert text is not None
    lines = text.splitlines()
    assert lines[:2] == ["tracks", "└─ [tracks]"]
    assert lines[-1].strip() == last_line.strip()
    assert "free" not in text


def _recipe_with_a_step_named_tracks() -> Recipe:
    """A convert op with the id ``tracks``, a feature below it and a feature with no input."""
    return Recipe.model_validate(
        {
            "steps": [
                {"id": "tracks", "type": "op", "kind": "convert-points"},
                {
                    "id": "smooth",
                    "type": "feature",
                    "feature": "trajectory-smooth",
                    "inputs": [{"step": "tracks"}],
                },
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": [{"step": "smooth"}],
                },
                {"id": "free", "type": "feature", "feature": "speed-angvel"},
            ]
        }
    )


def _drawn_texts(fig: matplotlib.figure.Figure) -> list[str]:
    return [text.get_text() for text in fig.axes[0].texts]


def test_a_recipe_diagram_draws_every_step_and_names_ops_by_kind() -> None:
    fig = show_recipe_diagram(_recipe_with_a_step_named_tracks())

    texts = _drawn_texts(fig)
    assert {"tracks", "smooth", "speed", "free"} <= set(texts)
    assert "(convert-points)" in texts
    assert "(trajectory-smooth)" in texts
    assert not any("callback" in text for text in texts)


def test_a_recipe_diagram_draws_a_step_named_tracks_below_the_root() -> None:
    fig = show_recipe_diagram(_recipe_with_a_step_named_tracks())

    positions = {
        text.get_text(): text.get_position()
        for text in fig.axes[0].texts
        if text.get_text() in {"tracks", "smooth", "speed", "free"}
    }
    root = next(
        text for text in fig.axes[0].texts if text.get_text() == "dataset tracks"
    )
    step = positions["tracks"]
    assert step[0] > root.get_position()[0]
    assert positions["smooth"][0] > step[0]
    assert positions["speed"][0] > positions["smooth"][0]
    assert positions["free"][0] == step[0]


def test_a_recipe_diagram_saves_a_png(tmp_path: Path) -> None:
    target = tmp_path / "recipe.png"

    _ = show_recipe_diagram(_recipe_with_a_step_named_tracks(), save_path=target)

    assert target.read_bytes().startswith(b"\x89PNG")


def test_a_recipe_diagram_colors_an_unknown_feature_as_other() -> None:
    recipe = Recipe.model_validate(
        {"steps": [{"id": "x", "type": "feature", "feature": "no-such-feature"}]}
    )

    fig = show_recipe_diagram(recipe)

    assert "(no-such-feature)" in _drawn_texts(fig)


def test_a_recipe_diagram_colors_a_pinned_feature_by_its_category() -> None:
    def step_color(slug: str) -> object:
        recipe = Recipe.model_validate(
            {"steps": [{"id": "x", "type": "feature", "feature": slug}]}
        )
        fig = show_recipe_diagram(recipe)
        return next(
            text.get_color() for text in fig.axes[0].texts if text.get_text() == "x"
        )

    assert step_color("speed-angvel@0.3") == step_color("speed-angvel")
    assert step_color("speed-angvel") != step_color("no-such-feature")
