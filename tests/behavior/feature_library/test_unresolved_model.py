"""A template-fed fitter given a ``model`` that resolved to no file refuses the run."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.behavior.feature_library.global_kmeans import GlobalKMeansClustering
from mosaic.behavior.feature_library.global_scaler import GlobalScaler
from mosaic.behavior.feature_library.global_tsne import GlobalTSNE
from mosaic.behavior.feature_library.global_ward import GlobalWardClustering
from mosaic.behavior.feature_library.lightning_action_feature import (
    LightningActionFeature,
)
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.pipeline.types import Result

_RUN_ID = "0.1-aaaaaaaaaa"

type _Feature = (
    GlobalKMeansClustering
    | GlobalScaler
    | GlobalWardClustering
    | GlobalTSNE
    | XgboostFeature
    | LightningActionFeature
)


def _model(name: str) -> dict[str, object]:
    return {"feature": name, "run_id": _RUN_ID}


def _kmeans() -> _Feature:
    return GlobalKMeansClustering(
        inputs=GlobalKMeansClustering.Inputs(()),
        params={"model": _model("global-kmeans")},
    )


def _scaler() -> _Feature:
    return GlobalScaler(
        inputs=GlobalScaler.Inputs(()), params={"model": _model("global-scaler")}
    )


def _ward() -> _Feature:
    return GlobalWardClustering(
        inputs=GlobalWardClustering.Inputs(()),
        params={"model": _model("global-ward")},
    )


def _tsne() -> _Feature:
    return GlobalTSNE(
        inputs=GlobalTSNE.Inputs(()), params={"model": _model("global-tsne")}
    )


def _xgboost() -> _Feature:
    return XgboostFeature(
        XgboostFeature.Inputs((Result(feature="upstream"),)),
        params={"model": _model("xgboost"), "default_class": 0},
    )


def _lightning_action() -> _Feature:
    return LightningActionFeature(
        LightningActionFeature.Inputs((Result(feature="temporal-stack"),)),
        params={"model": _model("lightning-action"), "default_class": 0},
    )


@pytest.mark.parametrize(
    "make_feature",
    [_kmeans, _scaler, _ward, _tsne, _xgboost, _lightning_action],
    ids=[
        "global-kmeans",
        "global-scaler",
        "global-ward",
        "global-tsne",
        "xgboost",
        "lightning-action",
    ],
)
def test_a_model_that_resolved_to_no_file_is_refused_not_refitted(
    make_feature: Callable[[], _Feature], tmp_path: Path
) -> None:
    feature = make_feature()

    with pytest.raises(FileNotFoundError, match=_RUN_ID):
        _ = feature.load_state(tmp_path, {}, {})
    assert not list(tmp_path.iterdir())
