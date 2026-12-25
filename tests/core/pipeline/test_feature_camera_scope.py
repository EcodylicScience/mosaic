"""A feature run refuses a scope that names a camera.

A feature's output is keyed by ``(group, sequence)``, so no camera of an entry
can be computed alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.ops import ScopeRefused
from mosaic.core.pipeline.run import run_feature
from mosaic.core.scope import Scope, camera_scope_refusal
from mosaic.runlog import read_runs, run_log_dir
from tests.helpers import add_tracks_table, make_dataset, track_table

STORAGE = "speed-angvel__from__tracks"


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_table(dataset, "convert.v1", track_table("g", "s", n_rows=20))
    return dataset


def test_a_camera_addressed_scope_is_refused_before_anything_is_written(
    tracked: Dataset,
) -> None:
    scope = Scope(entries=[("g", "s", "cam0")])

    with pytest.raises(ScopeRefused) as caught:
        _ = run_feature(tracked, SpeedAngvel(), scope=scope)

    assert str(caught.value) == camera_scope_refusal("speed-angvel", scope, "refuses")
    assert not feature_index_path(tracked, STORAGE).exists()
    assert read_runs(run_log_dir(tracked.base_dir), kind="feature") == []


def test_a_pair_scope_runs(tracked: Dataset) -> None:
    result = run_feature(tracked, SpeedAngvel(), scope=Scope(entries=[("g", "s")]))

    assert result.feature == STORAGE
    assert feature_index_path(tracked, STORAGE).exists()
