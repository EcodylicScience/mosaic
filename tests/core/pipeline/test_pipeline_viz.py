"""A step named like the tree's root label is drawn below it, not as its own parent."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import pytest

from mosaic.core.pipeline.pipeline import CallbackStep, FeatureStep, Pipeline
from mosaic.core.pipeline.viz import show_pipeline_diagram, show_pipeline_tree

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
