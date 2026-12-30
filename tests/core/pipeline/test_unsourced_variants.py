"""The helper that writes the record of a chained run that named no source."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    recorded_source,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index

from tests.helpers import (
    CHAINED_KINDS,
    ChainedKind,
    chain_dataset,
    chained_test_params,
    unsourced_variant_id,
    write_unsourced_variant,
)

_WRITTEN: dict[tuple[ChainedKind, bool], tuple[str, str]] = {
    ("resample-tracks", True): (
        "resample-tracks.0.4-42c8076929",
        "resample-tracks.0.4-42c8076929",
    ),
    ("resample-tracks", False): (
        "resample-tracks.0.4-814033b0b7",
        "resample-tracks.0.4-814033b0b7",
    ),
    ("assign-arenas", True): (
        "assign-arenas.0.1-5339927190",
        "assign-arenas.0.1-f7c64dab89",
    ),
    ("assign-arenas", False): (
        "assign-arenas.0.1-aaf8b46a27",
        "assign-arenas.0.1-887d1b86d4",
    ),
}
"""The variant and run id of a run without a source over ``chain_dataset``."""


@pytest.mark.parametrize("labeled", [True, False], ids=["labeled", "unlabeled"])
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_it_writes_the_record_of_a_run_without_a_source(
    tmp_path: Path, kind: ChainedKind, labeled: bool
) -> None:
    ds, source = chain_dataset(tmp_path / "written", labeled=labeled)

    written = write_unsourced_variant(ds, kind, source, chained_test_params(kind))

    index = read_tracks_index(ds)
    rows = index[index["run_id"] != source]
    variant, run_id = _WRITTEN[kind, labeled]
    assert written == variant
    assert set(rows["run_id"]) == {variant}
    assert set(rows["producer_run_id"]) == {run_id}
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    assert recorded_source(sidecar) is None


@pytest.mark.parametrize(
    ("kind", "source", "variant"),
    [
        (
            "resample-tracks",
            "convert-trex_npz.0.2-aaaaaaaaaa",
            "resample-tracks.0.4-730bd96918",
        ),
        ("resample-tracks", "trex.0.4-bbbbbbbbbb", "resample-tracks.0.4-2fd213e23e"),
        (
            "assign-arenas",
            "convert-trex_npz.0.2-aaaaaaaaaa",
            "assign-arenas.0.1-2887891943",
        ),
    ],
)
def test_the_variant_of_a_run_without_a_source_keeps_its_id(
    kind: ChainedKind, source: str, variant: str
) -> None:
    params = {"target_fps": 30.0} if kind == "resample-tracks" else {}

    assert unsourced_variant_id(kind, source, params) == variant
