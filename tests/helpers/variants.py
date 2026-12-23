"""Write media variant files, index rows and recipes, as the ``preprocess`` op does.

A consumer of a variant's row reads its path, its placement and its compositions, and
does not read its pixels. The file here is a placeholder. The row is built by the
index's builder from facts that a test can state, and a test that is not about encoding
does not run the encoder.

A consumer reads the originals index, the variant index and the recorded
compositions once per call over its whole scope. :func:`count_index_reads`
counts those reads for a test to assert.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from mosaic_media import MediaFacts, MediaProbeError

from mosaic.core.dataset import Dataset, MediaRows, ResolvedScopeEntry
from mosaic.core.entry import Entry
from mosaic.core.media.facts_columns import store_facts
from mosaic.core.media.preprocess import Placement
from mosaic.core.pipeline import preprocess_index, sequence_index
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.preprocess import PreprocessParams, preprocess_identity
from mosaic.core.pipeline.preprocess_index import (
    MediaVariantRow,
    media_variant_index,
    build_media_variant_row,
    write_media_variant_row,
)
from mosaic.core.pipeline.preprocess_layout import (
    media_variant_index_path,
    media_variant_path,
    media_variant_recipe_path,
)

from tests.helpers.media import (
    EVEN_STORE_TIMING,
    paint_frame_code,
    write_h264_mp4,
)

_SIZE = (64, 48)
_FRAMES = 12
_FPS = 30.0


def add_media_variant(
    ds: Dataset,
    run_id: str,
    sequence: str,
    *,
    group: str = "",
    camera: str = "",
    composition: str = "",
    upstream: str = "",
    placement: Placement | None = None,
    facts: MediaFacts | None = None,
) -> MediaVariantRow:
    """Write one entry's variant file and then its row, the order that the op uses.

    The file contains the bytes ``b"variant"``. *composition* is recorded as the
    entry's media composition when the file was written, and an empty one as not
    establishable.

    Args:
        ds: The dataset.
        run_id: The variant.
        sequence: The entry's sequence.
        group: The entry's group.
        camera: The camera that the variant was made from.
        composition: The entry's media composition to record.
        upstream: The variant that this one was made from, or ``""``.
        placement: The file's placement in its source, or the identity
            placement of a small file when not given.
        facts: The file's probed facts. When not given, the facts of that
            small file, naming a ``video_uuid`` unique to the run, entry and
            camera.

    Returns:
        The row written.
    """
    path = media_variant_path(ds, run_id, group, sequence, camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"variant")
    width, height = _SIZE
    row = build_media_variant_row(
        ds,
        path=path,
        run_id=run_id,
        group=group,
        sequence=sequence,
        camera=camera,
        upstream=upstream,
        upstream_video_uuid="",
        placement=(
            Placement.identity(width, height, _FRAMES, _FPS)
            if placement is None
            else placement
        ),
        facts=(
            store_facts(
                width,
                height,
                _FPS,
                _FRAMES,
                "av1",
                _FRAMES / _FPS,
                f"uuid-{run_id}-{group}-{sequence}-{camera}",
                "",
                **EVEN_STORE_TIMING,
            )
            if facts is None
            else facts
        ),
        encoder="libsvtav1",
        consumed_media_composition=composition,
        output_digest=file_digest(path),
    )
    write_media_variant_row(ds, row)
    return row


def finish_media_variant(ds: Dataset, run_id: str) -> None:
    """Record that variant *run_id* finished, as the op does when its run ends."""
    media_variant_index(media_variant_index_path(ds)).mark_finished(run_id)


CAMERA_CODE_BASES: Final = {"left": 0, "right": 100}
"""The frame code of each camera's first frame in :func:`write_two_camera_entry`."""


def write_two_camera_entry(
    ds: Dataset, *, right_width: int = 64, sequences: Sequence[str] = ("s",)
) -> None:
    """Write and index each of *sequences* with a clip for ``left`` and ``right``.

    Each clip has 6 coded frames, its own in every sequence. The clips are 48 pixels
    high, and 64 wide unless *right_width* narrows those of ``right``, for a recipe
    that one camera does not fit.
    """
    media_raw = ds.get_root("media_raw")
    for position, sequence in enumerate(sequences):
        for camera, width in (("left", 64), ("right", right_width)):
            base = CAMERA_CODE_BASES[camera] + 1000 * position

            def paint(
                frame: int, first: int = base, size: tuple[int, int] = (width, 48)
            ) -> npt.NDArray[np.uint8]:
                return paint_frame_code(first + frame, size)

            path = media_raw / sequence / camera / "clip0.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_h264_mp4(path, frames=6, fps=30.0, size=(width, 48), paint=paint)
    _ = ds.write_media_index(
        [
            MediaIndexScope(
                directory=media_raw / sequence / camera,
                group="",
                sequence=sequence,
                camera=camera,
            )
            for sequence in sequences
            for camera in CAMERA_CODE_BASES
        ],
        extensions=(".mp4",),
    )


def camera_variant_file(ds: Dataset, run_id: str, camera: str) -> Path:
    """The variant file of one camera of the entry of :func:`write_two_camera_entry`."""
    return media_variant_path(ds, run_id, "", "s", camera)


def keep_first_camera_of_variant(ds: Dataset, run_id: str) -> None:
    """Take ``right`` out of a variant, which leaves what a run of one camera wrote."""
    camera_variant_file(ds, run_id, "right").unlink()
    index = media_variant_index_path(ds)
    lines = index.read_text().splitlines(keepends=True)
    kept = [line for line in lines if f"{run_id}/s/right.mp4" not in line]
    assert len(kept) == len(lines) - 1
    _ = index.write_text("".join(kept))


def record_variant_recipe(ds: Dataset, recipe: PreprocessParams) -> str:
    """Save *recipe* where its variant's runs save it, and return the variant."""
    variant = preprocess_identity(recipe).run_id
    path = media_variant_recipe_path(ds, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(recipe.model_dump_json(indent=2))
    return variant


@dataclass
class IndexReads:
    """Counts of the reads of each index that a media variant's consumers read.

    Attributes:
        media_scopes: Resolutions of a media scope, each a read of the
            originals index.
        media_rows: Reads of the originals index for the rows of files
            (``Dataset.read_media_rows``). A lookup of files' rows
            (``Dataset.media_rows_of``) reads the index when it changed since the
            dataset's last read.
        variant_indexes: Reads of the media variant index.
        compositions: Reads of the recorded media compositions.
    """

    media_scopes: int = 0
    media_rows: int = 0
    variant_indexes: int = 0
    compositions: int = 0


def count_index_reads(monkeypatch: pytest.MonkeyPatch) -> IndexReads:
    """Count every read of the three indexes from now on, and return the counts."""
    reads = IndexReads()
    resolve_media_scope = Dataset.resolve_media_scope
    read_media_rows = Dataset.read_media_rows
    read_variants = preprocess_index.read_media_variant_index
    read_compositions = sequence_index.read_entry_compositions

    def scope(
        ds: Dataset,
        entries: Iterable[Entry] | None,
        index_filename: str = "index.csv",
        *,
        errors: dict[Entry, MediaProbeError] | None = None,
        shared: dict[Entry, FileNotFoundError] | None = None,
    ) -> list[ResolvedScopeEntry]:
        reads.media_scopes += 1
        return resolve_media_scope(
            ds, entries, index_filename, errors=errors, shared=shared
        )

    def rows(ds: Dataset, index_filename: str = "index.csv") -> MediaRows:
        reads.media_rows += 1
        return read_media_rows(ds, index_filename)

    def variants(ds: Dataset) -> pd.DataFrame:
        reads.variant_indexes += 1
        return read_variants(ds)

    def compositions(
        ds: Dataset,
        entries: Iterable[tuple[str, str]],
        roots: Iterable[str] | None = None,
    ) -> dict[tuple[str, str], dict[str, str]]:
        reads.compositions += 1
        return read_compositions(ds, entries, roots)

    monkeypatch.setattr(Dataset, "resolve_media_scope", scope)
    monkeypatch.setattr(Dataset, "read_media_rows", rows)
    monkeypatch.setattr(preprocess_index, "read_media_variant_index", variants)
    monkeypatch.setattr(sequence_index, "read_entry_compositions", compositions)
    return reads
