"""The readers of a dataset's indexes go through the verified view.

A child plans from the indexes of its dataset. When one of them regresses after the
process verified it, because a stalled writer's late rename put an older generation
back, every reader of that index still reads the verified frame.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.label_converter import LABEL_CONVERTERS
from mosaic.core.media.reprobe import ReprobeReport, reprobe_media
from mosaic.core.pipeline.entry_keys import index_entries
from mosaic.core.pipeline.generations import GenerationBuild
from mosaic.core.pipeline.index import feature_index, feature_rows
from mosaic.core.pipeline.inventory import InventoryCache
from mosaic.core.pipeline.inventory.scan import entry_universe
from mosaic.core.pipeline.labels_index import labels_index_path, read_labels_index
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.media_index import load_media_index_frame, read_media_index
from mosaic.core.pipeline.preprocess_index import read_media_variant_index
from mosaic.core.pipeline.preprocess_layout import media_variant_index_path
from mosaic.core.pipeline.sequence_index import (
    read_sequence_index,
    sequence_index_path,
)
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracklets_by_entry,
    tracks_index_path,
)
from mosaic.core.pipeline.tracks_raw_index import (
    load_tracks_raw_index_frame,
    read_tracks_raw_index,
)
from mosaic.core.pipeline.types import Inputs
from mosaic.core.pipeline.graph import Recipe, plan_pipeline
from mosaic.core.pipeline.promotion import promote_correction
from mosaic.core.pipeline.verified_view import process_view
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    ListedEntries,
    SteppedClock,
    commit_over,
    make_dataset,
    record_numbers,
    regress_cells,
    replace_file,
    track_table,
)

RUN: Final = "convert-x.0.1-aaaaaaaaaa"
NEWER: Final = ("a", "b")


@pytest.fixture(autouse=True)
def a_short_visibility_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")


@dataclass(frozen=True, slots=True)
class Adding:
    """A ``build`` that appends one row for each of *sequences*."""

    sequences: Sequence[str]
    directory: Path

    def __call__(self, base: pd.DataFrame) -> GenerationBuild[None]:
        added = pd.DataFrame(
            [
                {
                    "run_id": RUN,
                    "group": "",
                    "sequence": sequence,
                    "abs_path": str(self.directory / f"{sequence}.parquet"),
                }
                for sequence in self.sequences
            ],
            dtype=str,
        )
        return GenerationBuild(pd.concat([base, added], ignore_index=True), None)


def commit_sequences(
    ds: Dataset, index: Path, sequences: Sequence[str], directory: Path
) -> bytes:
    """Commit a generation of *index* that adds *sequences*, and return the file."""
    commit_over(
        OS_VIEW, ds.base_dir, index, Adding(sequences, directory), SteppedClock()
    )
    return index.read_bytes()


def regress(ds: Dataset, index: Path, *, directory: Path | None = None) -> None:
    """Verify the newer generation of *index* and put the older one back in its file."""
    where = ds.base_dir if directory is None else directory
    older = commit_sequences(ds, index, ["a"], where)
    _ = commit_sequences(ds, index, ["b"], where)
    _ = process_view().verify(index, generation=record_numbers(ds.base_dir, index)[-1])
    replace_file(index, older)
    assert index.read_bytes() == older


def sequences_of(rows: pd.DataFrame | Sequence[Mapping[str, str]]) -> list[str]:
    cells = (
        rows["sequence"]
        if isinstance(rows, pd.DataFrame)
        else [row["sequence"] for row in rows]
    )
    return sorted(str(cell) for cell in cells)


@dataclass(frozen=True, slots=True)
class Reader:
    """One reader of an index: where its index lies and how it reads the sequences."""

    name: str
    index: Callable[[Dataset], Path]
    read: Callable[[Dataset], list[str]]


def _tracks_raw(ds: Dataset) -> Path:
    return ds.base_dir / "tracks_raw" / "index.csv"


def _media(ds: Dataset) -> Path:
    return ds.base_dir / "media" / "index.csv"


def _originals(ds: Dataset) -> Path:
    return ds.get_root(ds.resolve_media_root()) / "index.csv"


def _routed_sequences(ds: Dataset) -> list[str]:
    _, derivatives = ds.media_routing_context()
    assert derivatives is not None
    return sequences_of(derivatives)


def _reprobed(ds: Dataset) -> ReprobeReport:
    """A dry-run re-probe of the originals index, leaving the rows of missing media alone."""
    index = _originals(ds)
    return reprobe_media(
        index,
        derivative_index_path=None,
        media_raw_root=index.parent,
        base_directory=ds.base_dir,
        apply=False,
        skip_unreadable=True,
    )


def _reprobed_sequences(ds: Dataset) -> list[str]:
    return sorted(Path(missing).stem for missing in _reprobed(ds).missing)


def _entries(ds: Dataset, path: Path) -> list[str]:
    return sorted(sequence for _group, sequence in index_entries(path))


READERS: Final = (
    Reader(
        "tracks",
        tracks_index_path,
        lambda ds: sequences_of(read_tracks_index(ds)),
    ),
    Reader(
        "labels",
        lambda ds: labels_index_path(ds, "kind"),
        lambda ds: sequences_of(read_labels_index(ds, "kind")),
    ),
    Reader(
        "features",
        lambda ds: ds.base_dir / "features" / "speed" / "index.csv",
        lambda ds: sequences_of(
            feature_index(ds.base_dir / "features" / "speed" / "index.csv").read()
        ),
    ),
    Reader(
        "feature-rows",
        lambda ds: ds.base_dir / "features" / "speed" / "index.csv",
        lambda ds: sequences_of(feature_rows(ds, "speed")),
    ),
    Reader(
        "tracks-raw-records",
        _tracks_raw,
        lambda ds: sequences_of(read_tracks_raw_index(_tracks_raw(ds))),
    ),
    Reader(
        "tracks-raw-frame",
        _tracks_raw,
        lambda ds: sequences_of(load_tracks_raw_index_frame(_tracks_raw(ds))),
    ),
    Reader(
        "media-records",
        _media,
        lambda ds: sequences_of(read_media_index(_media(ds))),
    ),
    Reader(
        "media-frame",
        _media,
        lambda ds: sequences_of(load_media_index_frame(_media(ds))),
    ),
    Reader(
        "sequence-index",
        lambda ds: sequence_index_path(ds, "media_raw"),
        lambda ds: sequences_of(read_sequence_index(ds, "media_raw")),
    ),
    Reader(
        "media-variants",
        media_variant_index_path,
        lambda ds: sequences_of(read_media_variant_index(ds)),
    ),
    Reader(
        "dataset-media-match",
        _originals,
        lambda ds: [
            sequence
            for sequence in NEWER
            if not ds.match_media_rows("", sequence).empty
        ],
    ),
    Reader(
        "dataset-media-routing",
        lambda ds: ds.get_root("media") / "index.csv",
        lambda ds: _routed_sequences(ds),
    ),
    Reader(
        "reprobe-media",
        _originals,
        _reprobed_sequences,
    ),
    Reader(
        "entry-keys",
        _media,
        lambda ds: _entries(ds, _media(ds)),
    ),
)


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.mark.parametrize("reader", READERS, ids=lambda reader: reader.name)
def test_a_regressed_index_reads_the_verified_frame(
    ds: Dataset, reader: Reader
) -> None:
    regress(ds, reader.index(ds))

    assert reader.read(ds) == list(NEWER)


def test_a_regressed_media_index_gives_a_reprobe_the_verified_header(
    ds: Dataset,
) -> None:
    older = {"group": "", "sequence": "a", "abs_path": "gone/a.mp4"}
    newer = {**older, "sequence": "b", "abs_path": "gone/b.mp4", "video_uuid": "u"}
    regress_cells(ds.base_dir, _originals(ds), [older], [newer])
    assert (
        "video_uuid" not in _originals(ds).read_text(encoding="utf-8").splitlines()[0]
    )

    report = _reprobed(ds)

    assert report.rows_total == len(NEWER)
    assert "video_uuid" not in report.schema_columns_added


def test_a_regressed_tracks_index_gives_the_verified_entry_universe(
    ds: Dataset,
) -> None:
    directory = ds.get_root("tracks")
    directory.mkdir(parents=True, exist_ok=True)
    for sequence in NEWER:
        track_table("", sequence, n_rows=20).to_parquet(
            directory / f"{sequence}.parquet"
        )
    regress(ds, tracks_index_path(ds), directory=directory)

    assert sorted(sequence for _group, sequence in entry_universe(ds)) == list(NEWER)


def test_a_regressed_tracks_index_gives_the_verified_tracklet_answers(
    ds: Dataset,
) -> None:
    regress(ds, tracks_index_path(ds))
    wanted: set[Entry] = {("", sequence) for sequence in NEWER}

    answered = tracklets_by_entry(ds, [RUN], wanted)

    assert sorted(sequence for _group, sequence in answered) == list(NEWER)


def test_a_regressed_tracks_index_gives_the_verified_manifest(ds: Dataset) -> None:
    directory = ds.get_root("tracks")
    directory.mkdir(parents=True, exist_ok=True)
    for sequence in NEWER:
        track_table("", sequence, n_rows=20).to_parquet(
            directory / f"{sequence}.parquet"
        )
    regress(ds, tracks_index_path(ds), directory=directory)

    _, resolved = build_manifest(ds, Inputs(("tracks",)))

    assert sorted(sequence for _group, sequence in resolved.entries) == list(NEWER)


def test_a_held_inventory_reads_the_verified_frame_after_a_regress(
    ds: Dataset,
) -> None:
    index = tracks_index_path(ds)
    older = commit_sequences(ds, index, ["a"], ds.base_dir)
    cache = InventoryCache(ds)
    _ = cache.get(kinds=["tracks-variant"])
    _ = commit_sequences(ds, index, ["b"], ds.base_dir)
    _ = process_view().verify(index, generation=record_numbers(ds.base_dir, index)[-1])
    replace_file(index, older)

    report = cache.revalidate()
    (record,) = cache.get().records

    assert index in report.changed
    assert sorted(str(entry[1]) for entry in record.rows) == list(NEWER)


def test_a_regressed_raw_index_gives_the_verified_conversion_formats(
    ds: Dataset,
) -> None:
    older = [{"group": "", "sequence": "a", "src_format": "older_format"}]
    newer = [{"group": "", "sequence": "b", "src_format": "trex_npz"}]
    regress_cells(ds.base_dir, _tracks_raw(ds), older, newer)
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "convert",
                    "type": "op",
                    "kind": "convert-tracks",
                    "params": {"source_format": "trex_npz"},
                }
            ]
        }
    )

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert [p for p in plan.problems if p.where == "params.source_format"] == []


def test_a_regressed_labels_raw_index_gives_the_verified_rows_to_convert(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    converter = ListedEntries
    monkeypatch.setitem(LABEL_CONVERTERS, (converter.src_format, "behavior"), converter)
    older = [{"abs_path": "f1.npy", "src_format": converter.src_format}]
    newer = [{"abs_path": "f2.npy", "src_format": converter.src_format}]
    regress_cells(ds.base_dir, ds.get_root("labels_raw") / "index.csv", older, newer)

    rows = ds.label_rows_to_convert("behavior", converter.src_format)

    assert sorted(Path(str(path)).name for path in rows["abs_path"]) == [
        "f1.npy",
        "f2.npy",
    ]


def test_a_regressed_tracker_index_gives_the_verified_variant_of_a_run(
    ds: Dataset, tmp_path: Path
) -> None:
    run = "ultralytics.0.2-aaaaaaaaaa"
    older = [{"run_id": run, "group": "", "sequence": "a", "media": ""}]
    newer = [
        {"run_id": run, "group": "", "sequence": "a", "media": "preprocess.0.1-bb"}
    ]
    regress_cells(ds.base_dir, ds.get_root("ultralytics") / "index.csv", older, newer)
    corrected = tmp_path / "corrected.npz"
    _ = corrected.write_bytes(b"x")

    with pytest.raises(ValueError, match="media variant"):
        _ = promote_correction(
            ds, "", "a", corrected, src_format="trex_npz", derived_from=run
        )
