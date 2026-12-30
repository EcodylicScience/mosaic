"""A built-in feature that names a run in its params records nothing about it.

The index column ``consumed_param_runs``, the ``_run_references`` of
``params.json`` and the ``reference_inputs`` of ``fit_scope.json`` belong to
feature definitions. Each built-in here names a run in its params, fits or
computes over it, and leaves the three blank or absent.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.body_length import BodyLength
from mosaic.behavior.feature_library.body_scale import BodyScaleFeature
from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_kmeans import GlobalKMeansClustering
from mosaic.behavior.feature_library.global_ward import GlobalWardClustering
from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.label_statistics import LabelStatistics
from mosaic.behavior.feature_library.local_order_metrics import LocalOrderMetrics
from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.behavior.feature_library.orientation_relative import (
    OrientationRelativeFeature,
)
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.behavior.feature_library.scale_to_bl import ScaleToBodyLength
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index import (
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import (
    BodyScaleResult,
    Feature,
    Result,
    ResultColumn,
)
from tests.helpers import add_tracks_variant, make_dataset


class _Built(NamedTuple):
    feature: Feature
    named: Result
    """The run that the params of ``feature`` name."""


def _ran(ds: Dataset, feature: Feature) -> Result[str]:
    result = run_feature(ds, feature, track=False)
    assert not result.failed_entries, result.failed_entries
    return Result(feature=result.feature, run_id=result.run_id)


def _named(result: Result) -> dict[str, object]:
    return {"feature": result.feature, "run_id": result.run_id}


def _pairs_and_neighbors(ds: Dataset) -> tuple[Result[str], Result[str]]:
    return _ran(ds, PairPositionFeatures()), _ran(ds, NearestNeighbor())


def _templates(ds: Dataset, pairs: Result) -> dict[str, object]:
    templates = _ran(
        ds,
        ExtractTemplates(
            inputs=ExtractTemplates.Inputs((pairs,)), params={"n_templates": 8}
        ),
    )
    return {**_named(templates), "pattern": "templates.parquet"}


def _extract_templates(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = ExtractTemplates(
        inputs=ExtractTemplates.Inputs((pairs,)),
        params={"n_templates": 8, "pair_filter": _named(neighbors)},
    )
    return _Built(feature, neighbors)


def _global_kmeans(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = GlobalKMeansClustering(
        inputs=GlobalKMeansClustering.Inputs((pairs,)),
        params={
            "templates": _templates(ds, pairs),
            "pair_filter": _named(neighbors),
            "k": 2,
            "n_init": 1,
        },
    )
    return _Built(feature, neighbors)


def _global_ward(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = GlobalWardClustering(
        inputs=GlobalWardClustering.Inputs((pairs,)),
        params={
            "templates": _templates(ds, pairs),
            "pair_filter": _named(neighbors),
            "n_clusters": 2,
        },
    )
    return _Built(feature, neighbors)


def _temporal_stack(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = TemporalStackingFeature(
        inputs=TemporalStackingFeature.Inputs((pairs,)),
        params={
            "half": 2,
            "skip": 1,
            "add_pool": False,
            "pair_filter": _named(neighbors),
        },
    )
    return _Built(feature, neighbors)


def _label_statistics(ds: Dataset) -> _Built:
    clusters = _ran(ds, _global_kmeans(ds).feature)
    feature = LabelStatistics(
        LabelStatistics.Inputs((clusters,)),
        params={"labels": ResultColumn(column="cluster").from_result(clusters)},
    )
    return _Built(feature, clusters)


def _local_order_metrics(ds: Dataset) -> _Built:
    scale = _ran(ds, BodyScaleFeature())
    feature = LocalOrderMetrics(
        params={
            "radius": 3.0,
            "radius_units": "body_scale",
            "body_scale": BodyScaleResult(feature=scale.feature, run_id=scale.run_id),
        }
    )
    return _Built(feature, scale)


def _orientation_rel(ds: Dataset) -> _Built:
    scale = _ran(ds, BodyScaleFeature())
    heading = _ran(ds, HeadingFeature())
    feature = OrientationRelativeFeature(
        inputs=OrientationRelativeFeature.Inputs(("tracks", heading)),
        params={"scale": _named(scale)},
    )
    return _Built(feature, scale)


def _scale_to_bl(ds: Dataset) -> _Built:
    lengths = _ran(ds, BodyLength())
    feature = ScaleToBodyLength(params={"body_length": _named(lengths)})
    return _Built(feature, lengths)


class _Case(NamedTuple):
    build: Callable[[Dataset], _Built]
    fits: bool
    """Whether a run of the feature writes ``fit_scope.json``."""


_CASES: Final = {
    "extract-templates": _Case(_extract_templates, fits=True),
    "global-kmeans": _Case(_global_kmeans, fits=True),
    "global-ward": _Case(_global_ward, fits=True),
    "temporal-stack": _Case(_temporal_stack, fits=False),
    "label-statistics": _Case(_label_statistics, fits=True),
    "local-order-metrics": _Case(_local_order_metrics, fits=False),
    "orientation-rel": _Case(_orientation_rel, fits=False),
    "scale-to-bl": _Case(_scale_to_bl, fits=False),
}


def _tracked(tmp_path: Path) -> Dataset:
    """Two sequences of two individuals, with the heading that pair rows need."""
    ds = make_dataset(tmp_path / "dataset")
    add_tracks_variant(ds, "v1", "a", "b", std_format="mosaic_v1")
    for path in ds.get_root("tracks").rglob("*.parquet"):
        table = pd.read_parquet(path)
        table["ANGLE"] = np.sin(table["frame"].to_numpy() / 7.0)
        table.to_parquet(path)
    return ds


@pytest.mark.parametrize("name", _CASES)
def test_a_built_in_that_names_a_run_records_nothing_about_it(
    tmp_path: Path, name: str
) -> None:
    ds = _tracked(tmp_path)
    case = _CASES[name]
    built = case.build(ds)

    result = run_feature(ds, built.feature, track=False)

    assert built.feature.name == name
    assert not result.failed_entries, result.failed_entries
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    cells = [
        str(cell)
        for cell in rows[rows["run_id"] == result.run_id]["consumed_param_runs"]
    ]
    assert cells and set(cells) == {""}
    root = feature_run_root(ds, result.feature, str(result.run_id))
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    # The params do name the run, so there is a reference to leave unrecorded.
    assert str(built.named.run_id) in json.dumps(params)
    assert "_run_references" not in params
    assert (root / "fit_scope.json").exists() == case.fits
    if case.fits:
        record = json.loads((root / "fit_scope.json").read_text(encoding="utf-8"))
        assert "reference_inputs" not in record
