"""Several camera variants of one sequence, named as one mapping.

A recipe can ask for every camera of a step, and the cameras are known only
against a dataset. A recipe read without one therefore takes a stand-in mapping
(:func:`stand_in_views`), whose two keys hold a slash, which no camera's name may.

The module is a leaf: it imports pydantic, :mod:`mosaic.core.entry` and the
result reference types.
"""

from __future__ import annotations

from typing import Final, Self

from pydantic import ModelWrapValidatorHandler, RootModel, model_validator

from mosaic.core.entry import validate_entry_name
from mosaic.core.pipeline.types.results import Result

__all__ = ["STAND_IN_CAMERAS", "CameraViews", "is_stand_in", "stand_in_views"]

STAND_IN_CAMERAS: Final = ("camera/1", "camera/2")
"""The keys of a stand-in mapping. Each holds a slash, so no camera has its name."""


class CameraViews(RootModel[dict[str, str] | dict[str, Result[str]]]):
    """What a feature over several cameras reads for each of them.

    A mapping from camera to a tracks variant, or from camera to a feature run.
    All values are of one kind, and there are at least two cameras. A run is a
    plain ``Result``, not one of its subclasses. A camera's name is an entry name
    that is not blank, because a tracks row with a blank camera cell can be of
    any camera.

    The order of the mapping carries no meaning. The identity digest sorts keys,
    and :meth:`ordered` gives the views to whoever reads them.

    A run refuses a view over a run that names no run id.

    Examples:
        CameraViews({"left": "trex.4-0a1b2c3d4e", "right": "trex.4-5f6a7b8c9d"})
        CameraViews(
            {
                "left": Result(feature="speed", run_id="0.1-0a1b2c3d4e"),
                "right": Result(feature="speed", run_id="0.1-5f6a7b8c9d"),
            }
        )
    """

    @model_validator(mode="wrap")
    @classmethod
    def _validate(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        # A params model hands the stand-in it was given through unchecked. A
        # mapping with the same keys that is not one yet is checked as any other.
        if isinstance(data, cls) and is_stand_in(data):
            return data
        views = handler(data)
        views._check()
        return views

    def _check(self) -> None:
        if len(self.root) < 2:
            msg = f"name at least two cameras, not {sorted(self.root)}"
            raise ValueError(msg)
        for camera, view in self.ordered():
            if not camera.strip():
                msg = f"a view names a blank camera: {camera!r}"
                raise ValueError(msg)
            _ = validate_entry_name(camera, "camera")
            if isinstance(view, str) and not view.strip():
                msg = f"camera {camera!r} names an empty variant"
                raise ValueError(msg)
            if isinstance(view, Result) and type(view) is not Result[str]:
                msg = (
                    f"camera {camera!r} names a {type(view).__name__}; pass a "
                    "plain Result of the feature and run id"
                )
                raise ValueError(msg)

    def ordered(self) -> list[tuple[str, str | Result[str]]]:
        """Each camera with its view, in sorted camera order."""
        return sorted(self.root.items(), key=lambda item: item[0])


def stand_in_views(view: str | Result[str]) -> CameraViews:
    """The mapping that stands for every camera of a step, each reading *view*."""
    first, second = STAND_IN_CAMERAS
    # One branch for each kind of value the root holds, which keeps each mapping
    # of one kind.
    if isinstance(view, str):
        return CameraViews.model_construct(root={first: view, second: view})
    return CameraViews.model_construct(root={first: view, second: view})


def is_stand_in(views: CameraViews) -> bool:
    """Whether *views* stands for cameras that are not known yet."""
    return set(views.root) == set(STAND_IN_CAMERAS)
