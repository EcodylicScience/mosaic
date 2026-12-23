"""What a process worker may touch on disk while it builds its feature."""

from __future__ import annotations

import shutil
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.run import FeatureBuild, process_worker_base
from tests.helpers import ParallelFeature, make_dataset


class BindingFeature(ParallelFeature):
    """A feature that declares ``bind_dataset`` and keeps the dataset it is handed."""

    name = "test-binding-feature"
    bound: Dataset | None = None

    def bind_dataset(self, ds: Dataset) -> None:
        type(self).bound = ds


def test_a_process_worker_that_binds_its_dataset_creates_no_root(
    tmp_path: Path,
) -> None:
    BindingFeature.bound = None
    ds = make_dataset(tmp_path / "ds")
    removed = ds.get_root("features")
    shutil.rmtree(removed)
    build = FeatureBuild.of(
        BindingFeature(),
        state_root=tmp_path / "run",
        artifact_paths={},
        dependency_lookups={},
        manifest_path=ds.manifest_path,
        tracklets=None,
        tracks_cameras={},
    )

    process_worker_base(build)

    assert BindingFeature.bound is not None
    assert not removed.exists()
