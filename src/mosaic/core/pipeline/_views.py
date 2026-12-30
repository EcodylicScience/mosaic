"""What a run of a feature over several cameras adds to a run over inputs.

Such a feature has one :class:`~.types.views.CameraViews` field and implements
``apply_views`` (:class:`~.types.feature.AppliesViews`). It reads the table of
each camera of an entry and no ``inputs``.

A worker imports this module, so it imports no index module when it is loaded.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from .loading import EntryRowsMissing, named_pair_filter
from .refusal import Refusal
from .types.feature import AppliesViews
from .types.results import Result, is_reference
from .types.views import CameraViews, is_stand_in

if TYPE_CHECKING:
    from .types import Feature

__all__ = [
    "ViewMissing",
    "feature_references",
    "is_view_edge",
    "reads_no_entries",
    "unnamed_view",
    "unpinned_cameras",
    "view_camera",
    "views_of",
    "views_refusals",
]

_VIEW_EDGE = "views["
"""How the ``where`` of a view's reference starts."""


class ViewMissing(Refusal, EntryRowsMissing):
    """An entry holds no rows for a camera that the views of a feature name.

    A :class:`~.loading.EntryRowsMissing`, so the run records it as the entry's
    loss and computes the other entries.
    """

    def __init__(self, entry_key: str, cameras: Sequence[str]) -> None:
        """Refuse the entry *entry_key*, which lacks a table of *cameras*."""
        named = ", ".join(repr(camera) for camera in cameras)
        message = (
            f"entry {entry_key!r} holds no rows for camera {named}, which the views "
            f"name. Track or compute that camera for the entry, or leave the entry "
            f"out of the scope."
        )
        super().__init__(
            message,
            reason="view_missing",
            detail={"entry": entry_key, "cameras": [*cameras]},
        )


def _views_fields(feature: Feature) -> list[tuple[str, CameraViews]]:
    """Each ``CameraViews`` field of *feature*'s params that holds a value."""
    params = feature.params
    found: list[tuple[str, CameraViews]] = []
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if isinstance(value, CameraViews):
            found.append((field_name, value))
    return found


def views_of(feature: Feature) -> CameraViews | None:
    """The views that *feature* reads, ``None`` for a feature without any.

    :func:`views_refusals` refuses a second field, so a run has at most one.
    """
    found = _views_fields(feature)
    return found[0][1] if found else None


def reads_no_entries(feature: Feature) -> bool:
    """Whether *feature* reads neither inputs nor views, and so has no entries."""
    return feature.inputs.is_empty and views_of(feature) is None


def feature_references(feature: Feature) -> Iterator[tuple[str, Result[str]]]:
    """Each run reference of *feature*, with where it lives.

    The ``Result`` inputs as ``inputs[<i>]``, then the top-level params that are a
    ``Result`` as ``params.<field>``, then each view over a run as
    ``views[<camera>]`` in sorted camera order.
    """
    for position, item in enumerate(feature.inputs.root):
        # The other member of the union is the "tracks" literal.
        if isinstance(item, Result):
            yield f"inputs[{position}]", item
    params = feature.params
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if is_reference(value):
            yield f"params.{field_name}", value
    views = views_of(feature)
    if views is not None:
        for camera, view in views.ordered():
            if is_reference(view):
                yield f"{_VIEW_EDGE}{camera}]", view


def is_view_edge(where: str) -> bool:
    """Whether *where*, of :func:`feature_references`, names a view."""
    return where.startswith(_VIEW_EDGE)


def view_camera(where: str) -> str:
    """The camera of *where*, for which :func:`is_view_edge` holds."""
    return where.removeprefix(_VIEW_EDGE).removesuffix("]")


def unpinned_cameras(views: CameraViews) -> Iterator[tuple[str, Result[str]]]:
    """Each camera, in order, whose view is a run that names no run id.

    Such a view would be pinned to the latest run of its feature, which is the
    same run for every camera.
    """
    for camera, view in views.ordered():
        if isinstance(view, Result) and not view.run_id:
            yield camera, view


def unnamed_view(feature: Feature) -> tuple[str, str] | None:
    """The first view over a run that names no run id, as ``(where, message)``.

    ``None`` when every view names its run (:func:`unpinned_cameras`).
    """
    for field_name, views in _views_fields(feature):
        for camera, view in unpinned_cameras(views):
            message = (
                f"view {camera!r} names feature {view.feature!r} and names no "
                f"run id. The latest run of the feature would be the same run "
                f"for every camera, so name the run of camera {camera!r}"
            )
            return f"params.{field_name}", message
    return None


def views_refusals(
    feature: Feature,
    *,
    tracks_run_id: str | None = None,
    overlap_frames: int = 0,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
) -> list[tuple[str, str]]:
    """Why *feature* cannot run over its views with these arguments.

    These are the checks of the feature and the arguments alone, which read no
    dataset.

    Returns:
        Each refusal as ``(where, message)``, where *where* names the field or the
        argument. Empty for a feature without views.
    """
    found = _views_fields(feature)
    if not found:
        return []
    # Imported here, because labels_source imports the manifest, which imports
    # this module.
    from .labels_source import labels_sources, reads_revisions

    name = feature.name
    field_name = found[0][0]
    where = f"params.{field_name}"
    refusals: list[tuple[str, str]] = []
    if len(found) > 1:
        fields = ", ".join(repr(one) for one, _ in found)
        message = (
            f"{name} has the CameraViews fields {fields}, and a feature reads one "
            f"mapping of cameras"
        )
        refusals.append((where, message))
    if not isinstance(feature, AppliesViews):
        message = (
            f"{name} has the CameraViews field {field_name!r} and no apply_views to "
            f"read it with"
        )
        refusals.append((where, message))
    if not feature.inputs.is_empty:
        message = (
            f"{name} reads the cameras of {field_name!r}, so it takes no inputs "
            f"beside them"
        )
        refusals.append(("inputs", message))
    if getattr(type(feature), "fits", False) is True:
        message = (
            f"{name} declares fits, and a feature over several cameras fits no model"
        )
        refusals.append((where, message))
    for one, value in found:
        if is_stand_in(value):
            message = (
                f"{one!r} stands for cameras that are not known yet. Name a tracks "
                f"variant or a run for each camera"
            )
            refusals.append((f"params.{one}", message))
        elif set(value.root) == {"step", "cameras"} and value.root["cameras"] == "all":
            message = (
                f"{one!r} holds a recipe's reference that nothing resolved. Run the "
                f"recipe, or name a tracks variant or a run for each camera"
            )
            refusals.append((f"params.{one}", message))
    for source_field, source in labels_sources(feature):
        if reads_revisions(source):
            message = (
                f"{source_field!r} reads a revision of the behavior series, whose "
                f"links name one tracks variant, and {name} reads several cameras"
            )
            refusals.append((f"params.{source_field}", message))
    if tracks_run_id is not None:
        message = (
            f"tracks_run_id reaches a tracks input alone, and {name} reads the "
            f"cameras of {field_name!r}. Name the variants in the mapping"
        )
        refusals.append(("tracks_run_id", message))
    if named_pair_filter(feature.params) is not None:
        message = (
            f"pair_filter does not reach the tables of the cameras that {name} "
            f"reads. Filter in the step before"
        )
        refusals.append(("params.pair_filter", message))
    if overlap_frames > 0:
        message = (
            f"overlap_frames would be cut on each camera's own frames, so {name}, "
            f"which reads several cameras, refuses it"
        )
        refusals.append(("overlap_frames", message))
    filters = {
        "filter_start_frame": filter_start_frame,
        "filter_end_frame": filter_end_frame,
        "filter_start_time": filter_start_time,
        "filter_end_time": filter_end_time,
    }
    for argument, bound in filters.items():
        if bound is None:
            continue
        message = (
            f"{argument} would cut each camera's table on that camera's own frames "
            f"and times, so {name}, which reads several cameras, refuses it. Filter "
            f"in the step before, which writes the tables of the views, or in the "
            f"step after, which reads this run's output"
        )
        refusals.append((argument, message))
    return refusals
