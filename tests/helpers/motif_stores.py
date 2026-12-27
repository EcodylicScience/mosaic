"""Motif stores without a sync uuid, and the scan that indexes them.

A store has the serial of its camera and nothing that names the recording. The
helpers write one, declare its folder a media source with or without a camera set,
and read the media index that a scan left.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaDivision, MediaScanSource
from tests.helpers.media import MakeStore

__all__ = [
    "cameras_by_name",
    "declare_media_source",
    "edit_media_rows",
    "media_index_bytes",
    "motif_store",
    "old_rows",
    "placed_media",
    "redeclare_media_source",
]


def motif_store(
    make_imgstore: MakeStore,
    store: Path,
    serial: str,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Write the store *store* of camera *serial*, without a sync uuid."""
    extra: dict[str, object] = {"camera_serial": serial} if serial else {}
    extra.update(metadata or {})
    _ = make_imgstore(name=store.name, parent=store.parent, extra_metadata=extra)
    return store


def declare_media_source(
    dataset: Dataset,
    path: Path,
    *,
    camera_sets: tuple[tuple[str, ...], ...] = (),
    division: MediaDivision | None = None,
) -> None:
    """Declare *path* a media source of *dataset*, named by its folder."""
    dataset.add_scan_source(
        MediaScanSource(
            id=path.name, path=str(path), camera_sets=camera_sets, division=division
        )
    )


def redeclare_media_source(
    dataset: Dataset, path: Path, *, camera_sets: tuple[tuple[str, ...], ...] = ()
) -> None:
    """Declare the source *path* again, with *camera_sets* in place of its sets."""
    _ = dataset.remove_scan_source("media", path.name)
    declare_media_source(dataset, path, camera_sets=camera_sets)


def placed_media(dataset: Dataset) -> list[tuple[str, str, str, str]]:
    """Each media row's group, sequence, camera and order, sorted."""
    return sorted(
        (row["group"], row["sequence"], row["camera"], row["video_order"])
        for row in dataset.read_media_index()
    )


def media_index_bytes(dataset: Dataset) -> bytes:
    """The media index of *dataset*."""
    return (dataset.get_root("media_raw") / "index.csv").read_bytes()


def cameras_by_name(dataset: Dataset) -> dict[str, tuple[str, str]]:
    """The sequence and camera of each media row, by its path in the sources."""
    return {
        "/".join(Path(row["abs_path"]).parts[-2:]).removeprefix("stores/"): (
            row["sequence"],
            row["camera"],
        )
        for row in dataset.read_media_index()
    }


def edit_media_rows(dataset: Dataset, **cells: str) -> None:
    """Set *cells* in every row of the media index, as another release wrote them."""
    path = dataset.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column, value in cells.items():
        rows[column] = value
    rows.to_csv(path, index=False)


def old_rows(dataset: Dataset) -> None:
    """Give every store its serial as its camera, as an earlier release did."""
    path = dataset.get_root("media_raw") / "index.csv"
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    stored = rows["media_type"] == "imgstore"
    rows.loc[stored, "camera"] = rows.loc[stored, "camera_serial"]
    rows.to_csv(path, index=False)
