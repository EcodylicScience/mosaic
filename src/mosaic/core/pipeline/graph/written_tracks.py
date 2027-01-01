"""The columns of the tracks that a recipe's own steps write, along explicit references.

A feature step reads tracks, and validation describes them from the registered
schemas alone (:func:`~mosaic.core.pipeline.graph.columns.tracks_columns`): the
tracks may come from any converter. A feature that names the step writing its
tracks (``tracks``) knows more. When that step converts tracks, the converter's
declared schema and ``writes_keypoints`` say which columns it always writes, and
an op that copies its source's columns passes them on.

The description follows only references the recipe states: a feature's
``tracks``, and the field of a copying op that its ``tracks_reference`` declares.
A feature that names none reads whichever variant each entry holds at run time,
and an op whose source is a variant id and not a step ends the chain. Neither is
guessed at, and each reads the tracks as the registered schemas describe them.
"""

from __future__ import annotations

from typing import Final

from .columns import ColumnSet, converter_tracks_columns
from .compatibility import DeclarationCatalog
from .model import FeatureStepSpec, OpStepSpec, Recipe, params_step_refs
from .resolve import tracks_reference_field

__all__ = ["written_tracks_columns"]

_CONVERT_TRACKS: Final = "convert-tracks"
"""The op kind that converts raw tracks files into a tracks variant."""

_COPYING_OPS: Final = frozenset(
    {"assign-arenas", "assign-identities", "resample-tracks"}
)
"""The op kinds that write their source's columns again, and add none it lacks.

Validation's own list, beside ``TRACK_WRITING_OPS`` in ``topo``: an op is not
asked, so a new copying op is added here.
"""


def written_tracks_columns(
    recipe: Recipe, catalog: DeclarationCatalog
) -> dict[str, ColumnSet]:
    """The columns of the tracks that each feature step reads, where the recipe states them.

    A feature step is left out when its ``tracks`` is unset, or its chain of
    references ends anywhere but at a ``convert-tracks`` step whose converter is
    registered.

    Args:
        recipe: The recipe, with its repeats expanded.
        catalog: The declarations the tracks are described against.
    """
    found: dict[str, ColumnSet] = {}
    for step in recipe.steps:
        if not isinstance(step, FeatureStepSpec) or step.tracks is None:
            continue
        described = described_tracks_columns(recipe, step.tracks.step, catalog)
        if described is not None:
            found[step.id] = described
    return found


def described_tracks_columns(
    recipe: Recipe, producer: str, catalog: DeclarationCatalog
) -> ColumnSet | None:
    """The columns of the tracks of step *producer*, or ``None`` past a broken chain."""
    seen: set[str] = set()
    while producer not in seen:
        seen.add(producer)
        step = next((step for step in recipe.steps if step.id == producer), None)
        if not isinstance(step, OpStepSpec):
            return None
        if step.kind == _CONVERT_TRACKS:
            return _converted(step, catalog)
        if step.kind not in _COPYING_OPS:
            return None
        try:
            field_name = tracks_reference_field(step.kind)
            source = params_step_refs(step.params).get(field_name)
        except ValueError:
            return None
        if source is None:
            return None
        producer = source.step
    return None


def _converted(step: OpStepSpec, catalog: DeclarationCatalog) -> ColumnSet | None:
    """What the converter that a ``convert-tracks`` step names always writes."""
    from mosaic.core.track_converter import get_track_converter

    source_format = step.params.get("source_format")
    if not isinstance(source_format, str):
        return None
    try:
        converter = get_track_converter(source_format)
    except ValueError:
        return None
    return converter_tracks_columns(
        catalog, converter.output_schema, converter.writes_keypoints
    )
