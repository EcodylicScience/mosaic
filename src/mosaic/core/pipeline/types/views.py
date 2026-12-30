"""Several camera variants of one sequence, named as one mapping.

The module is a leaf: it imports pydantic, :mod:`mosaic.core.entry` and the
result reference types.
"""

from __future__ import annotations

from typing import Self

from pydantic import RootModel, model_validator

from mosaic.core.entry import validate_entry_name
from mosaic.core.pipeline.types.results import Result

__all__ = ["CameraViews"]


class CameraViews(RootModel[dict[str, str] | dict[str, Result[str]]]):
    """What a feature over several cameras reads for each of them.

    A mapping from camera to a tracks variant, or from camera to a feature run.
    All values are of one kind, and there are at least two cameras. A run is a
    plain ``Result``, not one of its subclasses. A camera's name is an entry name
    that is not blank, because a tracks row with a blank camera cell can be of
    any camera.

    The order of the mapping carries no meaning. The identity digest sorts keys,
    and :meth:`ordered` gives the views to whoever reads them.

    Examples:
        CameraViews({"left": "trex.4-0a1b2c3d4e", "right": "trex.4-5f6a7b8c9d"})
        CameraViews({"left": Result(feature="speed"), "right": Result(feature="speed")})
    """

    @model_validator(mode="after")
    def _validate(self) -> Self:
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
        return self

    def ordered(self) -> list[tuple[str, str | Result[str]]]:
        """Each camera with its view, in sorted camera order."""
        return sorted(self.root.items(), key=lambda item: item[0])
