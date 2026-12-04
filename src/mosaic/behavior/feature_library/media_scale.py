"""The scale a per-entry feature reads from the media calibration.

A calibration is recorded per video with
:meth:`~mosaic.core.dataset.Dataset.set_media_calibration` and read for one entry,
from the camera that a tracker reads of it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.core.pipeline.types import COLUMNS as C

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset

__all__ = ["entry_cm_per_pixel"]


def entry_cm_per_pixel(
    ds: Dataset | None, df: pd.DataFrame, *, feature: str, override: str
) -> float:
    """The centimeters per pixel recorded for the one entry that *df* covers.

    Args:
        ds: The dataset the feature is bound to, or ``None`` before it is.
        df: One entry's rows, with the ``group`` and ``sequence`` columns.
        feature: The feature's name, for the messages.
        override: How a caller states the scale instead, such as
            ``cm_per_pixel=``, which a message offers beside recording one.

    Returns:
        The scale of the camera that a tracker reads of the entry.

    Raises:
        ValueError: If *ds* is ``None``, *df* spans several entries or lacks the
            columns that name one, or the entry records no scale. A missing scale
            is not taken as ``1.0``: that is a scale, not an absence.
    """
    group, sequence = _entry(df, feature)
    if ds is None:
        raise ValueError(
            f"{feature} reads the scale from the dataset's media index and was "
            f"not bound to a dataset. Run it through run_feature, or pass "
            f"{override} explicitly."
        )
    scale = ds.media_calibration(
        group, sequence, camera=_consumed_camera(ds, (group, sequence))
    )
    if scale is None:
        raise ValueError(
            f"{feature}: sequence ({group!r}, {sequence!r}) has no recorded "
            "cm_per_pixel, so there is no way to say how far a pixel is. Record "
            f"one with Dataset.set_media_calibration(...), or pass {override} "
            "to state it for this run. It is not assumed to be 1.0: that is a "
            "scale, not an absence."
        )
    return scale


def _entry(df: pd.DataFrame, feature: str) -> tuple[str, str]:
    """The single ``(group, sequence)`` that *df* covers."""
    names = {str(name) for name in df.columns}
    if not {C.group_col, C.seq_col} <= names:
        raise ValueError(
            f"{feature} needs {C.group_col!r} and {C.seq_col!r} to find this "
            "sequence's calibration, and this table carries neither."
        )
    groups = {str(value) for value in df[C.group_col].unique()}
    sequences = {str(value) for value in df[C.seq_col].unique()}
    if len(groups) != 1 or len(sequences) != 1:
        raise ValueError(
            f"{feature} expects one sequence per call, and got "
            f"{sorted(groups)} x {sorted(sequences)}. A calibration is "
            "per-recording, so a frame spanning several has no single scale."
        )
    return next(iter(groups)), next(iter(sequences))


def _consumed_camera(ds: Dataset, entry: tuple[str, str]) -> str | None:
    """Return the camera of *entry* that a tracker reads, ``None`` without one.

    An entry whose media does not resolve has none, and ``None`` reads every
    camera's scale, which must then agree.
    """
    from mosaic.core.pipeline.consumed_camera import (
        consumed_cameras,
        first_cameras,
        resolve_entry_media,
    )

    consumed = first_cameras(
        consumed_cameras(
            "media-scale", resolve_entry_media(ds, [entry]), report_skipped=False
        )
    )
    media = consumed.get(entry)
    return None if media is None or isinstance(media, Exception) else media.camera
