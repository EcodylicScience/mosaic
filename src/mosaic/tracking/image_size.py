"""The image size, in pixels, at which a run predicts with a pose or points model.

The size is the first of these that applies:

1. A stated number.
2. :data:`DEFAULT_IMAGE_SIZE` for a model of a training kind that does not read
   ``imgsz``.
3. ``params.imgsz`` in the ``training.json`` of the registered training run.
4. :data:`DEFAULT_IMAGE_SIZE`, for a weights path and a training without a usable
   record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeIs

from mosaic.core.narrowing import value_at
from mosaic.core.pipeline.models import TRAINING_PROVENANCE_FILENAME
from mosaic.tracking.model_refs import registered_run_root

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.tracking.common.detection_params import ImageSize

__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "SIZED_TRAINING_KINDS",
    "resolve_image_size",
]

SIZED_TRAINING_KINDS: Final = ("train-pose", "train-points")
"""The training kinds whose models read ``imgsz`` and record the size they used."""

DEFAULT_IMAGE_SIZE: Final = 640
"""The size, in pixels, for a model without a recorded size."""


def _is_size(value: object) -> TypeIs[int]:
    """Return whether *value* is an ``int`` above 0 and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _recorded_size(run_root: Path) -> int | None:
    """Return ``params.imgsz`` of the training record in *run_root*, or ``None``.

    ``None`` when the record is missing, does not read or decode, or holds no
    size.
    """
    path = run_root / TRAINING_PROVENANCE_FILENAME
    try:
        document: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    size = value_at(document, "params", "imgsz")
    return size if _is_size(size) else None


def resolve_image_size(ds: Dataset, ref: str, kind: str, stated: ImageSize) -> int:
    """Return the image size, in pixels, for a run over the model that *ref* names.

    The first of these that applies decides:

    1. *stated*, returned as given without a lookup when it is a number.
    2. :data:`DEFAULT_IMAGE_SIZE` for a *kind* outside
       :data:`SIZED_TRAINING_KINDS`, without a lookup.
    3. ``params.imgsz`` in the ``training.json`` of a registered training run.
    4. :data:`DEFAULT_IMAGE_SIZE`, for a weights path and a training without a
       usable record.

    A recorded size is an ``int`` above 0. The weights are not opened.

    Args:
        ds: The dataset that the run belongs to. Its links are searched as
            :func:`~mosaic.tracking.model_refs.resolve_model` searches them.
        ref: A training run id, or a path to the weights.
        kind: The training kind of the model, as
            :func:`~mosaic.tracking.model_refs.model_kind_for` returns it. A
            reference that is not an existing path is looked up in the model
            index of this kind.
        stated: The ``imgsz`` of the settings, a number or ``"auto"``. ``"auto"``
            resolves to the size in the model's training record, and to
            :data:`DEFAULT_IMAGE_SIZE` without one.

    Returns:
        The image size in pixels.

    Raises:
        ModelNotFoundError: *ref* is neither an existing path nor registered in
            a reachable index of *kind*. Its ``model_kind`` is *kind*.
        LinkMismatchError: A link that provides models names another dataset.
    """
    if isinstance(stated, int):
        return stated
    if kind not in SIZED_TRAINING_KINDS:
        return DEFAULT_IMAGE_SIZE
    run_root = registered_run_root(ds, ref, kind)
    recorded = None if run_root is None else _recorded_size(run_root)
    return DEFAULT_IMAGE_SIZE if recorded is None else recorded
