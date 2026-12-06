"""A feature's own ``check_output`` runs on every candidate cache hit of a run."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.run import run_feature
from tests.helpers import (
    RaisingSidecarFeature,
    SidecarFeature,
    add_tracks_variant,
    copy_of,
    make_dataset,
    result_run_root,
    tree_snapshot,
)

VARIANT = "convert-trex.0.2-3333333333"


def _tracked(base: Path, *sequences: str) -> Dataset:
    """A saved dataset at *base* with tracks of *sequences*."""
    dataset = make_dataset(base, name="source")
    add_tracks_variant(dataset, VARIANT, *sequences, std_format="mosaic_v1")
    return dataset


def test_a_valid_output_is_a_cache_hit_on_the_default_path(tmp_path: Path) -> None:
    ds = _tracked(tmp_path, "s1")
    first = run_feature(ds, SidecarFeature())
    parquet = result_run_root(ds, first) / "s1.parquet"
    modified = os.path.getmtime(parquet)

    second = run_feature(ds, SidecarFeature())

    assert second.cache_hit
    assert os.path.getmtime(parquet) == modified


def test_a_raising_validator_recomputes_on_the_default_path(tmp_path: Path) -> None:
    ds = _tracked(tmp_path, "s1")
    _ = run_feature(ds, RaisingSidecarFeature())
    RaisingSidecarFeature.computed.clear()

    _ = run_feature(ds, RaisingSidecarFeature())

    assert RaisingSidecarFeature.computed == ["s1"]


def test_check_output_true_runs_both_checks(tmp_path: Path) -> None:
    ds = _tracked(tmp_path, "s1", "s2")
    first = run_feature(ds, SidecarFeature())
    run_root = result_run_root(ds, first)
    other = os.path.getmtime(run_root / "s2.parquet")
    # The flag exists, so only the full parquet read can fail s1.
    _ = (run_root / "s1.parquet").write_bytes(b"PAR1 not a valid parquet PAR1")
    SidecarFeature.computed.clear()

    _ = run_feature(ds, SidecarFeature(), check_output=True)

    assert SidecarFeature.computed == ["s1"]
    assert not pd.read_parquet(run_root / "s1.parquet").empty
    assert os.path.getmtime(run_root / "s2.parquet") == other


def test_a_linked_output_missing_its_flag_is_computed_into_the_own_run_root(
    tmp_path: Path,
) -> None:
    source = _tracked(tmp_path / "source", "s1", "s2")
    computed = run_feature(source, SidecarFeature())
    source_root = result_run_root(source, computed)
    (source_root / "s1.flag").unlink()
    copy = copy_of(source, tmp_path / "copy")
    before = tree_snapshot(source.base_dir)
    SidecarFeature.checked_roots.clear()
    SidecarFeature.computed.clear()

    result = run_feature(copy, SidecarFeature())

    assert result.run_id == computed.run_id
    assert set(SidecarFeature.checked_roots) == {source_root}
    assert SidecarFeature.computed == ["s1"]
    own_root = result_run_root(copy, result)
    assert sorted(path.name for path in own_root.glob("*.parquet")) == ["s1.parquet"]
    assert (own_root / "s1.flag").exists()
    assert not (own_root / "s2.flag").exists()
    assert tree_snapshot(source.base_dir) == before
